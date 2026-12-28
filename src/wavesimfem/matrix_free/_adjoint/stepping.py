"""Forward/adjoint RK4 stage operators and checkpointed time-stepping loops."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from wavesimfem.errors import NonFiniteStateError
from wavesimfem.gpu.graphs import check_arrays_finite_gpu


def _arrays_finite(is_cuda: bool, *arrays: Any) -> bool:
    """Return ``True`` iff every non-``None``, non-empty array is finite."""
    if is_cuda:
        return check_arrays_finite_gpu(*arrays)
    return all(
        bool(np.isfinite(a).all()) for a in arrays if a is not None and getattr(a, "size", 0) > 0
    )


# ------------------------------------------------------------------
# Physical Forward & Adjoint RK4 Stage Operators
# ------------------------------------------------------------------
def _zeros_state(self: Any) -> list[Any]:
    xp = self.backend.xp
    dt = self.backend.dtype
    # Compact state tuple: [u1, u2, u3, v1, v2, v3, p, w] (None for absent phase)
    s = (
        [xp.zeros((self.Ny_s, self.Nz, self.Nx), dtype=dt) for _ in range(6)]
        if self.has_solid
        else [None] * 6
    )
    f = (
        [xp.zeros((self.Ny_f, self.Nz, self.Nx), dtype=dt) for _ in range(2)]
        if self.has_fluid
        else [None, None]
    )
    return s + f


def _copy_state(self: Any, st: list[Any]) -> list[Any]:
    return [a.copy() if a is not None else None for a in st]


def _rhs_forward(
    self: Any, tctx: dict[str, Any], st: list[Any], c0: float, c2: float
) -> tuple[list[Any], tuple[Any, Any, Any] | None, Any | None]:
    dt_s = self.backend.dtype.type
    u1, u2, u3, v1, v2, v3, p, w = st
    dz: list[Any] = [None] * 8
    a_u: tuple[Any, Any, Any] | None = None
    a_p: Any | None = None

    if self.has_solid:
        dz[0], dz[1], dz[2] = v1, v2, v3
        r1, r2, r3 = self._apply_solid_op(
            tctx, u1, u2, u3, v1, v2, v3, include_k=True, include_d=True
        )
        rs1 = -r1
        rs2 = -r2
        rs3 = -r3
        ms_a = tctx["ms_alpha"]
        if ms_a is not None:
            rs1 -= ms_a * v1
            rs2 -= ms_a * v2
            rs3 -= ms_a * v3
        if c0 != 0.0:
            sc0 = dt_s(c0)
            fs1_d = tctx.get("fs1_d", self._fs1_d)
            fs2_d = tctx.get("fs2_d", self._fs2_d)
            fs3_d = tctx.get("fs3_d", self._fs3_d)
            if fs1_d is not None:
                rs1 += sc0 * fs1_d
            if fs2_d is not None:
                rs2 += sc0 * fs2_d
            if fs3_d is not None:
                rs3 += sc0 * fs3_d
        if self.has_fluid and self.model.n_ifaces > 0:
            for _, s_row, f_row, sign, _ in self.model.interfaces:
                rs2[s_row] -= dt_s(sign) * self._wzx_d * p[f_row]
        inv_ms = tctx["inv_ms"]
        a1 = inv_ms * rs1
        a2 = inv_ms * rs2
        a3 = inv_ms * rs3
        if self.model.has_s_dir:
            a1 *= self._s_mask_d[0]
            a2 *= self._s_mask_d[1]
            a3 *= self._s_mask_d[2]
        dz[3], dz[4], dz[5] = a1, a2, a3
        a_u = (a1, a2, a3)

    if self.has_fluid:
        dz[6] = w
        rp = -self._apply_fluid_op(tctx, p, w, include_k=True, include_d=True)
        f_dd = tctx["f_d_diag"]
        if f_dd is not None:
            rp -= f_dd * w
        fp0_d = tctx.get("fp0_d", self._fp0_d)
        if c0 != 0.0 and fp0_d is not None:
            rp += dt_s(c0) * fp0_d
        if c2 != 0.0 and self._fpd_d is not None:
            rp += dt_s(c2) * self._fpd_d
        if a_u is not None and self.model.n_ifaces > 0:
            a2 = a_u[1]
            for _, s_row, f_row, sign, _ in self.model.interfaces:
                rp[f_row] += dt_s(sign) * self._wzx_d * a2[s_row]
        a_p = tctx["inv_mp"] * rp * self._f_mask_d
        dz[7] = a_p

    return dz, a_u, a_p


def _rk4_step_forward(
    self: Any,
    tctx: dict[str, Any],
    st: list[Any],
    p_int: Any | None,
    src_step: np.ndarray,
    *,
    record_stages: bool = False,
    save_au: bool = True,
    save_ap: bool = True,
) -> tuple[list[Any], Any | None, list[tuple[list[Any], Any, Any]] | None]:
    dt_s = self.backend.dtype.type
    dt = self.dt
    h_vals = (dt_s(0.5 * dt), dt_s(0.5 * dt), dt_s(dt), dt_s(0.0))
    weights = (dt_s(1.0), dt_s(2.0), dt_s(2.0), dt_s(1.0))
    dt6 = dt_s(dt / 6.0)

    stages: list[tuple[list[Any], Any, Any]] | None = [] if record_stages else None
    cur = st
    z_tot: list[Any] = [None] * 8
    I_tot = None
    for j in range(4):
        c0 = float(src_step[j, 0])
        c2 = float(src_step[j, 1]) if src_step.shape[1] > 1 else 0.0
        k_j, a_u, a_p = self._rhs_forward(tctx, cur, c0, c2)
        if stages is not None:
            stages.append(
                (
                    self._copy_state(cur) if j == 0 else cur,
                    a_u if save_au else None,
                    a_p if save_ap else None,
                )
            )
        if j == 0:
            z_tot = [a.copy() if a is not None else None for a in k_j]
            if p_int is not None:
                I_tot = cur[6].copy()
        else:
            wj = weights[j]
            for idx in range(8):
                if k_j[idx] is not None:
                    z_tot[idx] += wj * k_j[idx]
            if p_int is not None and I_tot is not None:
                I_tot += wj * cur[6]
        if j < 3:
            hj = h_vals[j]
            cur = [(st[idx] + hj * k_j[idx]) if st[idx] is not None else None for idx in range(8)]

    st_next = [(st[idx] + dt6 * z_tot[idx]) if st[idx] is not None else None for idx in range(8)]
    I_next = (p_int + dt6 * I_tot) if (p_int is not None and I_tot is not None) else None
    return st_next, I_next, stages


def _rhs_adjoint(
    self: Any, tctx: dict[str, Any], k_bar: list[Any]
) -> tuple[list[Any], tuple[Any, Any, Any] | None, Any | None]:
    """Exact reversed-coupling adjoint operator ``G^T k_bar`` in physical coordinates."""
    dt_s = self.backend.dtype.type
    ku1, ku2, ku3, kv1, kv2, kv3, kp, kw = k_bar
    s_bar = self._zeros_state()
    nu_v: tuple[Any, Any, Any] | None = None
    nu_w: Any | None = None

    if self.has_fluid:
        nu_w = tctx["inv_mp"] * kw * self._f_mask_d

    if self.has_solid:
        kv2_eff = kv2.copy() if (self.has_fluid and self.model.n_ifaces > 0) else kv2
        if self.has_fluid and self.model.n_ifaces > 0:
            assert nu_w is not None
            for _, s_row, f_row, sign, _ in self.model.interfaces:
                kv2_eff[s_row] += dt_s(sign) * self._wzx_d * nu_w[f_row]
        inv_ms = tctx["inv_ms"]
        nv1 = inv_ms * kv1
        nv2 = inv_ms * kv2_eff
        nv3 = inv_ms * kv3
        if self.model.has_s_dir:
            nv1 *= self._s_mask_d[0]
            nv2 *= self._s_mask_d[1]
            nv3 *= self._s_mask_d[2]
        nu_v = (nv1, nv2, nv3)

        ku_r1, ku_r2, ku_r3 = self._apply_solid_op(
            tctx, nv1, nv2, nv3, None, None, None, include_k=True, include_d=False
        )
        s_bar[0] = -ku_r1
        s_bar[1] = -ku_r2
        s_bar[2] = -ku_r3
        dv_r1, dv_r2, dv_r3 = self._apply_solid_op(
            tctx, None, None, None, nv1, nv2, nv3, include_k=False, include_d=True
        )
        sv1 = ku1 - dv_r1
        sv2 = ku2 - dv_r2
        sv3 = ku3 - dv_r3
        ms_a = tctx["ms_alpha"]
        if ms_a is not None:
            sv1 -= ms_a * nv1
            sv2 -= ms_a * nv2
            sv3 -= ms_a * nv3
        if self.model.has_s_dir:
            s_bar[0] *= self._s_mask_d[0]
            s_bar[1] *= self._s_mask_d[1]
            s_bar[2] *= self._s_mask_d[2]
            sv1 *= self._s_mask_d[0]
            sv2 *= self._s_mask_d[1]
            sv3 *= self._s_mask_d[2]
        s_bar[3], s_bar[4], s_bar[5] = sv1, sv2, sv3

    if self.has_fluid:
        assert nu_w is not None
        sp_b = -self._apply_fluid_op(tctx, nu_w, None, include_k=True, include_d=False)
        if nu_v is not None and self.model.n_ifaces > 0:
            nv2 = nu_v[1]
            for _, s_row, f_row, sign, _ in self.model.interfaces:
                sp_b[f_row] -= dt_s(sign) * self._wzx_d * nv2[s_row]
        sw_b = kp - self._apply_fluid_op(tctx, None, nu_w, include_k=False, include_d=True)
        f_dd = tctx["f_d_diag"]
        if f_dd is not None:
            sw_b -= f_dd * nu_w
        s_bar[6] = sp_b * self._f_mask_d
        s_bar[7] = sw_b * self._f_mask_d

    return s_bar, nu_v, nu_w


# ------------------------------------------------------------------
# Forward & Backward Core (Matching DifferentiableWaveSolver API)
# ------------------------------------------------------------------
def _run_forward_core(
    self: Any,
    basis_weights: np.ndarray,
    density_scale: np.ndarray,
    damping_scale: np.ndarray,
    fluid_bulk_scale: np.ndarray,
    fluid_density_scale: np.ndarray,
    src_table: np.ndarray,
) -> tuple[Any, list[tuple[list[Any], Any | None]]]:
    xp = self.backend.xp
    dt = self.backend.dtype
    tctx = self._prepare_trial_ctx(
        basis_weights, density_scale, damping_scale, fluid_bulk_scale, fluid_density_scale
    )
    inv_sens_rho_d = self._sensor_inv_rho_dev(fluid_density_scale)
    out_dev = xp.zeros(self._out_shape, dtype=dt)
    st = self._zeros_state()
    p_int = xp.zeros((self.Ny_f, self.Nz, self.Nx), dtype=dt) if self.need_p_int else None
    out_dev[0] = self._sample_row_dev(st, p_int, 0, inv_sens_rho_d)

    ckpts: list[tuple[list[Any], Any | None]] = []
    K = self.checkpoint_every
    rep = max(50, self.n_steps // 10)
    for step_idx in range(self.n_steps):
        if step_idx % K == 0:
            ckpts.append((self._copy_state(st), p_int.copy() if p_int is not None else None))
        st, p_int, _ = self._rk4_step_forward(
            tctx, st, p_int, src_table[step_idx], record_stages=False
        )
        step = step_idx + 1
        if step % self.sample_every == 0:
            out_dev[step // self.sample_every] = self._sample_row_dev(
                st, p_int, step, inv_sens_rho_d
            )
        if step % rep == 0 or step == self.n_steps:
            extra = (out_dev,) if step == self.n_steps else ()
            if not _arrays_finite(self.is_cuda, *st, p_int, *extra):
                raise NonFiniteStateError(
                    f"Non-finite adjoint forward state at step {step}/{self.n_steps}"
                )
    return out_dev, ckpts


def _run_backward_core(
    self: Any,
    grad_out_dev: Any,
    ckpts: list[tuple[list[Any], Any | None]],
    basis_weights: np.ndarray,
    density_scale: np.ndarray,
    damping_scale: np.ndarray,
    fluid_bulk_scale: np.ndarray,
    fluid_density_scale: np.ndarray,
    src_table: np.ndarray,
    *,
    need_stiff: bool,
    need_basis: bool,
    need_basis_mask: np.ndarray | None,
    need_dens: bool,
    need_damp: bool,
    need_fbulk: bool,
    need_fdens: bool,
    need_src: bool,
) -> dict[str, np.ndarray | None]:
    bk = self.backend
    xp = bk.xp
    dt = bk.dtype
    dt_s = dt.type
    tctx = self._prepare_trial_ctx(
        basis_weights, density_scale, damping_scale, fluid_bulk_scale, fluid_density_scale
    )
    inv_sens_rho_d = self._sensor_inv_rho_dev(fluid_density_scale)

    g_y = grad_out_dev.reshape(self._out_shape)
    if not _arrays_finite(self.is_cuda, g_y):
        raise NonFiniteStateError("Non-finite grad_output passed to adjoint backward")
    g_stiff_d = xp.zeros(self.n_solid_regions, dtype=xp.float64) if need_stiff else None
    g_basis_d = (
        xp.zeros((self.n_solid_regions, self._n_k_basis), dtype=xp.float64) if need_basis else None
    )
    g_dens_d = xp.zeros(self.n_solid_regions, dtype=xp.float64) if need_dens else None
    g_damp_d = xp.zeros(self.n_solid_regions, dtype=xp.float64) if need_damp else None
    g_fbulk_d = xp.zeros(self.n_fluid_regions, dtype=xp.float64) if need_fbulk else None
    g_fdens_d = xp.zeros(self.n_fluid_regions, dtype=xp.float64) if need_fdens else None
    g_src_d = xp.zeros((self.n_steps, 4), dtype=xp.float64) if need_src else None

    fbulk_inv2 = (
        [1.0 / (float(fluid_bulk_scale[r]) ** 2) for r in range(self.n_fluid_regions)]
        if need_fbulk
        else []
    )
    fbulk_rad_w = (
        [
            0.5
            / (
                float(fluid_bulk_scale[r])
                * math.sqrt(float(fluid_bulk_scale[r]) * float(fluid_density_scale[r]))
            )
            for r in range(self.n_fluid_regions)
        ]
        if need_fbulk
        else []
    )
    fdens_inv2 = (
        [1.0 / (float(fluid_density_scale[r]) ** 2) for r in range(self.n_fluid_regions)]
        if need_fdens
        else []
    )
    fdens_rad_w = (
        [
            0.5
            / (
                float(fluid_density_scale[r])
                * math.sqrt(float(fluid_bulk_scale[r]) * float(fluid_density_scale[r]))
            )
            for r in range(self.n_fluid_regions)
        ]
        if need_fdens
        else []
    )
    fdens_inv2_d = xp.asarray(fdens_inv2, dtype=xp.float64) if need_fdens else None

    lam = self._zeros_state()
    lam_I = xp.zeros((self.Ny_f, self.Nz, self.Nx), dtype=dt) if self.need_p_int else None
    dt6 = dt_s(self.dt / 6.0)
    w_st = (dt_s(1.0), dt_s(2.0), dt_s(2.0), dt_s(1.0))
    a_prev = (dt_s(0.0), dt_s(0.5 * self.dt), dt_s(0.5 * self.dt), dt_s(self.dt))
    K = self.checkpoint_every
    alpha_sp = self.model.alpha_sp

    # Solid/fluid parameterization mode for strain kernel
    basis_param_mode = 1 if self.parameterization == "isotropic" else 2
    rep = max(50, self.n_steps // 10)

    for seg_idx in range(len(ckpts) - 1, -1, -1):
        seg_start = seg_idx * K
        seg_end = min(self.n_steps, seg_start + K)
        st_cur, I_cur = ckpts[seg_idx]
        st_cur = self._copy_state(st_cur)
        I_cur = I_cur.copy() if I_cur is not None else None

        seg_stages: list[list[tuple[list[Any], Any, Any]]] = []
        seg_end_I: list[Any | None] = []
        for s_idx_step in range(seg_start, seg_end):
            st_cur, I_cur, st_list = self._rk4_step_forward(
                tctx,
                st_cur,
                I_cur,
                src_table[s_idx_step],
                record_stages=True,
                save_au=need_dens,
                save_ap=need_fbulk,
            )
            assert st_list is not None
            seg_stages.append(st_list)
            seg_end_I.append(I_cur)

        for loc in range(seg_end - seg_start - 1, -1, -1):
            step_idx = seg_start + loc
            step = step_idx + 1
            stages = seg_stages.pop()
            end_I = seg_end_I.pop()
            if step % self.sample_every == 0:
                self._inject_sensor(
                    lam,
                    lam_I,
                    g_y[step // self.sample_every],
                    end_I,
                    step,
                    inv_sens_rho_d,
                    fluid_density_scale,
                    g_fdens_d,
                )
            z_bar = self._copy_state(lam)
            k_bar = [(dt6 * a) if a is not None else None for a in lam]
            for j in (3, 2, 1, 0):
                s_j, a_u_j, a_p_j = stages[j]
                s_bar, nu_v, nu_w = self._rhs_adjoint(tctx, k_bar)
                if self.need_p_int and lam_I is not None:
                    s_bar[6] += (dt6 * w_st[j]) * lam_I * self._f_mask_d

                if nu_v is not None:
                    nv1, nv2, nv3 = nu_v
                    su1, su2, su3, sv1, sv2, sv3 = (
                        s_j[0],
                        s_j[1],
                        s_j[2],
                        s_j[3],
                        s_j[4],
                        s_j[5],
                    )
                    if g_stiff_d is not None:
                        self._accum_solid_strain_grad(
                            su1, su2, su3, nv1, nv2, nv3, g_stiff_d, param_mode=0, weight_mode=0
                        )
                        if self._has_s_beta:
                            self._accum_solid_strain_grad(
                                sv1,
                                sv2,
                                sv3,
                                nv1,
                                nv2,
                                nv3,
                                g_stiff_d,
                                param_mode=0,
                                weight_mode=1,
                            )
                    if g_basis_d is not None:
                        self._accum_solid_strain_grad(
                            su1,
                            su2,
                            su3,
                            nv1,
                            nv2,
                            nv3,
                            g_basis_d,
                            param_mode=basis_param_mode,
                            weight_mode=0,
                        )
                        if self._has_s_beta:
                            self._accum_solid_strain_grad(
                                sv1,
                                sv2,
                                sv3,
                                nv1,
                                nv2,
                                nv3,
                                g_basis_d,
                                param_mode=basis_param_mode,
                                weight_mode=1,
                            )
                    if g_dens_d is not None and a_u_j is not None:
                        au1, au2, au3 = a_u_j
                        # Collapse (Nz, Nx) weighted by wz*wx -> 1D (Ny_s,) vector!
                        wzx_f64 = self._wzx_d.astype(xp.float64)
                        prod_a = (
                            nv1.astype(xp.float64) * au1.astype(xp.float64)
                            + nv2.astype(xp.float64) * au2.astype(xp.float64)
                            + nv3.astype(xp.float64) * au3.astype(xp.float64)
                        )
                        y_a = xp.sum(prod_a * wzx_f64[None, :, :], axis=(1, 2))
                        y_sp = None
                        if alpha_sp != 0.0:
                            prod_v = (
                                nv1.astype(xp.float64) * sv1.astype(xp.float64)
                                + nv2.astype(xp.float64) * sv2.astype(xp.float64)
                                + nv3.astype(xp.float64) * sv3.astype(xp.float64)
                            )
                            y_sp = xp.sum(
                                prod_v
                                * (alpha_sp * self._s_g_tot_d.astype(xp.float64))
                                * wzx_f64[None, :, :],
                                axis=(1, 2),
                            )
                        for r in range(self.n_solid_regions):
                            wyr = self._wy_s_reg_d[r].astype(xp.float64)
                            acc_d = xp.dot(wyr, y_a)
                            if y_sp is not None:
                                acc_d = acc_d + xp.dot(wyr, y_sp)
                            g_dens_d[r] -= acc_d
                    if g_damp_d is not None and any(self._s_reg_has_visco):
                        self._accum_solid_strain_grad(
                            sv1, sv2, sv3, nv1, nv2, nv3, g_damp_d, param_mode=3, weight_mode=0
                        )
                    if g_src_d is not None:
                        s_acc = xp.zeros((), dtype=xp.float64)
                        if self._fs1_d is not None:
                            s_acc = s_acc + xp.sum(
                                nv1.astype(xp.float64) * self._fs1_d.astype(xp.float64)
                            )
                        if self._fs2_d is not None:
                            s_acc = s_acc + xp.sum(
                                nv2.astype(xp.float64) * self._fs2_d.astype(xp.float64)
                            )
                        if self._fs3_d is not None:
                            s_acc = s_acc + xp.sum(
                                nv3.astype(xp.float64) * self._fs3_d.astype(xp.float64)
                            )
                        g_src_d[step_idx, j] += s_acc

                if nu_w is not None:
                    sp_j, sw_j = s_j[6], s_j[7]
                    nw_f64 = nu_w.astype(xp.float64)
                    sw_f64 = sw_j.astype(xp.float64)
                    wzx_f64 = self._wzx_d.astype(xp.float64)
                    # Shared radiation contractions <nu_w, D_rad_r w> when needed
                    rad_dots: list[Any] | None = None
                    if (g_fbulk_d is not None or g_fdens_d is not None) and self.model.has_f_rad:
                        rad_dots = []
                        nw_sw = nw_f64 * sw_f64
                        y_face = xp.sum(nw_sw * wzx_f64[None, :, :], axis=(1, 2))
                        y_xl = xp.sum(
                            nw_sw[:, :, 0] * self._wz_d.astype(xp.float64)[None, :], axis=1
                        )
                        y_xr = xp.sum(
                            nw_sw[:, :, -1] * self._wz_d.astype(xp.float64)[None, :], axis=1
                        )
                        y_zb = xp.sum(
                            nw_sw[:, 0, :] * self._wx_d.astype(xp.float64)[None, :], axis=1
                        )
                        y_zf = xp.sum(
                            nw_sw[:, -1, :] * self._wx_d.astype(xp.float64)[None, :], axis=1
                        )
                        for r in range(self.n_fluid_regions):
                            rd = (
                                xp.dot(self._rad_y_reg_d[r].astype(xp.float64), y_face)
                                + xp.dot(self._rad_xl_reg_d[r].astype(xp.float64), y_xl)
                                + xp.dot(self._rad_xr_reg_d[r].astype(xp.float64), y_xr)
                                + xp.dot(self._rad_zb_reg_d[r].astype(xp.float64), y_zb)
                                + xp.dot(self._rad_zf_reg_d[r].astype(xp.float64), y_zf)
                            )
                            rad_dots.append(rd)

                    if g_fbulk_d is not None and a_p_j is not None:
                        y_ap = xp.sum(
                            nw_f64 * a_p_j.astype(xp.float64) * wzx_f64[None, :, :], axis=(1, 2)
                        )
                        y_fsp = (
                            xp.sum(
                                nw_f64
                                * sw_f64
                                * (alpha_sp * self._f_g_tot_d.astype(xp.float64))
                                * wzx_f64[None, :, :],
                                axis=(1, 2),
                            )
                            if alpha_sp != 0.0
                            else None
                        )
                        for r in range(self.n_fluid_regions):
                            wyr = self._wy_p_reg_d[r].astype(xp.float64)
                            acc_k = xp.dot(wyr, y_ap)
                            if y_fsp is not None:
                                acc_k = acc_k + xp.dot(wyr, y_fsp)
                            g_fbulk_d[r] += fbulk_inv2[r] * acc_k
                            if rad_dots is not None:
                                g_fbulk_d[r] += fbulk_rad_w[r] * rad_dots[r]

                    if g_fdens_d is not None:
                        assert fdens_inv2_d is not None
                        self._accum_fluid_grad_op(
                            sp_j, nu_w, g_fdens_d, fdens_inv2_d, weight_mode=0
                        )
                        if self._has_f_beta:
                            self._accum_fluid_grad_op(
                                sw_j, nu_w, g_fdens_d, fdens_inv2_d, weight_mode=1
                            )
                        if rad_dots is not None:
                            for r in range(self.n_fluid_regions):
                                g_fdens_d[r] += fdens_rad_w[r] * rad_dots[r]

                    if g_src_d is not None and self._fp0_d is not None:
                        g_src_d[step_idx, j] += xp.sum(nw_f64 * self._fp0_d.astype(xp.float64))

                for idx in range(8):
                    if z_bar[idx] is not None:
                        z_bar[idx] += s_bar[idx]
                if j > 0:
                    c_lam = dt6 * w_st[j - 1]
                    c_prev = a_prev[j]
                    k_bar = [
                        (c_lam * lam[idx] + c_prev * s_bar[idx]) if lam[idx] is not None else None
                        for idx in range(8)
                    ]
            lam = z_bar
            bwd_step = self.n_steps - step_idx
            if (
                bwd_step % rep == 0
                and bwd_step < self.n_steps
                and not _arrays_finite(
                    self.is_cuda,
                    *lam,
                    lam_I,
                    g_stiff_d,
                    g_basis_d,
                    g_dens_d,
                    g_damp_d,
                    g_fbulk_d,
                    g_fdens_d,
                    g_src_d,
                )
            ):
                raise NonFiniteStateError(
                    f"Non-finite adjoint backward state or gradient at step {step}/{self.n_steps}"
                )

    if (
        g_fdens_d is not None
        and self.observable == "particle_velocity"
        and self._sens_by_fregion_d
        and self._sens_pg_d is not None
        and self._pres_I_steps is not None
        and float(self._pres_I_steps[0]) != 0.0
    ):
        I0 = float(self._pres_I_steps[0])
        gy0_f64 = g_y[0].astype(xp.float64)
        pg_f64 = self._sens_pg_d.astype(xp.float64)
        for r, s_idx_d in self._sens_by_fregion_d:
            inv_rf = 1.0 / float(fluid_density_scale[r])
            g_fdens_d[r] -= (inv_rf * inv_rf) * I0 * xp.sum(gy0_f64[s_idx_d] * pg_f64[s_idx_d])

    if g_basis_d is not None and need_basis_mask is not None:
        g_basis_d = g_basis_d * bk.from_host(need_basis_mask.astype(np.float64))

    if not _arrays_finite(
        self.is_cuda,
        *lam,
        lam_I,
        g_stiff_d,
        g_basis_d,
        g_dens_d,
        g_damp_d,
        g_fbulk_d,
        g_fdens_d,
        g_src_d,
    ):
        raise NonFiniteStateError("Non-finite adjoint backward state or accumulated gradient")

    return {
        "stiffness_scale": bk.to_host(g_stiff_d) if g_stiff_d is not None else None,
        "basis_eff": bk.to_host(g_basis_d) if g_basis_d is not None else None,
        "density_scale": bk.to_host(g_dens_d) if g_dens_d is not None else None,
        "damping_scale": bk.to_host(g_damp_d) if g_damp_d is not None else None,
        "fluid_bulk_scale": bk.to_host(g_fbulk_d) if g_fbulk_d is not None else None,
        "fluid_density_scale": bk.to_host(g_fdens_d) if g_fdens_d is not None else None,
        "source_waveform": bk.to_host(g_src_d) if g_src_d is not None else None,
    }
