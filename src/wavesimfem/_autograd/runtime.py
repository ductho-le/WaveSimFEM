"""Checkpointed discrete RK4 backward core and PyTorch forward bridge."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from wavesimfem._autograd.helpers import (
    StabilityBoundError,
    _import_torch,
    _wrap_torch_cuda_stream,
)
from wavesimfem.errors import NonFiniteStateError
from wavesimfem.gpu.graphs import check_arrays_finite_gpu


def run_backward_core(
    self: Any,
    grad_out_dev: Any,
    ckpts: list[tuple[Any, Any | None]],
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
    if self._mf is not None:
        bwd_out: dict[str, np.ndarray | None] = self._mf._run_backward_core(
            grad_out_dev,
            ckpts,
            basis_weights,
            density_scale,
            damping_scale,
            fluid_bulk_scale,
            fluid_density_scale,
            src_table,
            need_stiff=need_stiff,
            need_basis=need_basis,
            need_basis_mask=need_basis_mask,
            need_dens=need_dens,
            need_damp=need_damp,
            need_fbulk=need_fbulk,
            need_fdens=need_fdens,
            need_src=need_src,
        )
        return bwd_out
    bk = self.backend
    xp = bk.xp
    dt_s = bk.dtype.type
    dt = self.dt
    ns, np_ = self.ns, self.np_
    K = self.checkpoint_every

    inv_ms, K_s_d, D_s_d, inv_mp, K_p_d, D_p_d = self._activate_device_ops(
        basis_weights, density_scale, damping_scale, fluid_bulk_scale, fluid_density_scale
    )
    inv_sens_row_d = self._sensor_inv_rho_row_dev(fluid_density_scale)

    g_y = grad_out_dev.reshape(self.n_samples, self._S_h.shape[0])
    if not check_arrays_finite_gpu(g_y):
        raise NonFiniteStateError("Non-finite grad_output passed to CSR adjoint backward")
    rep = max(50, self.n_steps // 10)

    # Accumulate all parameter gradients on-device (ZERO CPU-GPU sync stalls inside loop!)
    g_stiff_d = xp.zeros(self.n_solid_regions, dtype=xp.float64) if need_stiff else None
    g_basis_d = (
        xp.zeros((self.n_solid_regions, self._n_k_basis), dtype=xp.float64) if need_basis else None
    )
    g_dens_d = xp.zeros(self.n_solid_regions, dtype=xp.float64) if need_dens else None
    g_damp_d = xp.zeros(self.n_solid_regions, dtype=xp.float64) if need_damp else None
    g_fbulk_d = xp.zeros(self.n_fluid_regions, dtype=xp.float64) if need_fbulk else None
    g_fdens_d = xp.zeros(self.n_fluid_regions, dtype=xp.float64) if need_fdens else None
    g_src_d = xp.zeros((self.n_steps, 4), dtype=xp.float64) if need_src else None

    lam = xp.zeros(self.n_total, dtype=bk.dtype)
    lam_I = xp.zeros(np_, dtype=bk.dtype) if self.need_p_int else None

    dt6 = dt_s(dt / 6.0)
    w_st = (dt_s(1.0), dt_s(2.0), dt_s(2.0), dt_s(1.0))
    a_prev = (dt_s(0.0), dt_s(0.5 * dt), dt_s(0.5 * dt), dt_s(dt))

    # Precompute fluid chain-rule scalar weights on host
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

    def _inject_sensor(row: int, p_int_at_step: Any | None, step: int) -> None:
        if self._ST_d is None:
            return
        gy_r = g_y[row]
        if self.observable == "displacement":
            lam[:ns] += bk.spmv(self._ST_d, gy_r)
        elif self.observable == "velocity":
            lam[ns : 2 * ns] += bk.spmv(self._ST_d, gy_r)
        elif self.observable == "pressure":
            lam[2 * ns : 2 * ns + np_] += bk.spmv(self._ST_d, gy_r)
        else:
            assert lam_I is not None
            gy_scaled = gy_r * inv_sens_row_d if inv_sens_row_d is not None else gy_r
            lam_I[:] += bk.spmv(self._ST_d, gy_scaled)
            if g_fdens_d is not None and p_int_at_step is not None and self._sens_rows_by_fregion_d:
                base_out = bk.spmv(self._S_d, p_int_at_step)
                if self._s_pres_d is not None and self._pres_I_steps is not None:
                    Ik = float(self._pres_I_steps[step])
                    if Ik != 0.0:
                        base_out = base_out + dt_s(Ik) * self._s_pres_d
                for r, rows_d in self._sens_rows_by_fregion_d:
                    inv_rf = 1.0 / float(fluid_density_scale[r])
                    g_fdens_d[r] -= (inv_rf * inv_rf) * xp.dot(gy_r[rows_d], base_out[rows_d])

    # Single forward replay per checkpoint segment storing stages directly (2x forward total!)
    for seg_idx in range(len(ckpts) - 1, -1, -1):
        seg_start = seg_idx * K
        seg_end = min(self.n_steps, seg_start + K)
        z_cur, I_cur = ckpts[seg_idx]
        z_cur = z_cur.copy()
        I_cur = I_cur.copy() if I_cur is not None else None

        seg_stages: list[list[tuple[Any, Any, Any]]] = []
        seg_end_I: list[Any | None] = []
        for s_idx_step in range(seg_start, seg_end):
            z_cur, I_cur, st_list = self._rk4_step_forward(
                z_cur,
                I_cur,
                src_table[s_idx_step],
                inv_ms,
                K_s_d,
                D_s_d,
                inv_mp,
                K_p_d,
                D_p_d,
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
                _inject_sensor(step // self.sample_every, end_I, step)
            z_bar = lam.copy()
            k_bar = dt6 * lam  # stage 3 (weight 1)
            for j in (3, 2, 1, 0):
                s_j, a_u_j, a_p_j = stages[j]
                s_bar, nu_v, nu_w = self._rhs_adjoint(
                    k_bar, inv_ms, K_s_d, D_s_d, inv_mp, K_p_d, D_p_d
                )
                if self.need_p_int and lam_I is not None:
                    s_bar[2 * ns : 2 * ns + np_] += (dt6 * w_st[j]) * lam_I

                # Exact on-device parameter inner products for stage j (zero syncs!)
                if nu_v is not None:
                    su_j = s_j[:ns]
                    sv_j = s_j[ns : 2 * ns]
                    if g_stiff_d is not None:
                        for r in range(self.n_solid_regions):
                            sd = self._solid_dev[r]
                            if sd["K"] is not None:
                                g_stiff_d[r] -= xp.dot(nu_v, bk.spmv(sd["K"], su_j))
                            if sd["D_ksponge"] is not None:
                                g_stiff_d[r] -= xp.dot(nu_v, bk.spmv(sd["D_ksponge"], sv_j))
                    if g_basis_d is not None:
                        for r in range(self.n_solid_regions):
                            sd = self._solid_dev[r]
                            kv = sd["K_voigt"]
                            dksv = sd["D_ksponge_voigt"]
                            for c in range(self._n_k_basis):
                                if need_basis_mask is not None and not need_basis_mask[r, c]:
                                    continue
                                if kv[c] is not None:
                                    g_basis_d[r, c] -= xp.dot(nu_v, bk.spmv(kv[c], su_j))
                                if dksv is not None and dksv[c] is not None:
                                    g_basis_d[r, c] -= xp.dot(nu_v, bk.spmv(dksv[c], sv_j))
                    if g_dens_d is not None and a_u_j is not None:
                        for r in range(self.n_solid_regions):
                            sd = self._solid_dev[r]
                            g_dens_d[r] -= xp.dot(nu_v, sd["M_L"] * a_u_j)
                            if sd["D_msponge"] is not None:
                                g_dens_d[r] -= xp.dot(nu_v, bk.spmv(sd["D_msponge"], sv_j))
                    if g_damp_d is not None:
                        for r in range(self.n_solid_regions):
                            sd = self._solid_dev[r]
                            if sd["D_visc"] is not None:
                                g_damp_d[r] -= xp.dot(nu_v, bk.spmv(sd["D_visc"], sv_j))
                    if g_src_d is not None and self._fs_d is not None:
                        g_src_d[step_idx, j] += xp.dot(nu_v, self._fs_d)

                if nu_w is not None:
                    sp_j = s_j[2 * ns : 2 * ns + np_]
                    sw_j = s_j[2 * ns + np_ :]
                    if g_fbulk_d is not None and a_p_j is not None:
                        for r in range(self.n_fluid_regions):
                            fd = self._fluid_dev[r]
                            acc_k = xp.dot(nu_w, fd["M_L"] * a_p_j)
                            if fd["D_msponge"] is not None:
                                acc_k = acc_k + xp.dot(nu_w, bk.spmv(fd["D_msponge"], sw_j))
                            g_fbulk_d[r] += fbulk_inv2[r] * acc_k
                            if fd["D_rad"] is not None:
                                g_fbulk_d[r] += fbulk_rad_w[r] * xp.dot(
                                    nu_w, bk.spmv(fd["D_rad"], sw_j)
                                )
                    if g_fdens_d is not None:
                        for r in range(self.n_fluid_regions):
                            fd = self._fluid_dev[r]
                            acc_r = None
                            if fd["K"] is not None:
                                acc_r = xp.dot(nu_w, bk.spmv(fd["K"], sp_j))
                            if fd["D_ksponge"] is not None:
                                t_ks = xp.dot(nu_w, bk.spmv(fd["D_ksponge"], sw_j))
                                acc_r = t_ks if acc_r is None else (acc_r + t_ks)
                            if acc_r is not None:
                                g_fdens_d[r] += fdens_inv2[r] * acc_r
                            if fd["D_rad"] is not None:
                                g_fdens_d[r] += fdens_rad_w[r] * xp.dot(
                                    nu_w, bk.spmv(fd["D_rad"], sw_j)
                                )
                    if g_src_d is not None and self._fp0_d is not None:
                        g_src_d[step_idx, j] += xp.dot(nu_w, self._fp0_d)

                z_bar += s_bar
                if j > 0:
                    k_bar = (dt6 * w_st[j - 1]) * lam + a_prev[j] * s_bar

            lam = z_bar
            bwd_step = self.n_steps - step_idx
            if (
                bwd_step % rep == 0
                and bwd_step < self.n_steps
                and not check_arrays_finite_gpu(
                    lam,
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
                    f"Non-finite CSR adjoint backward state or gradient at step {step}/{self.n_steps}"
                )

    if (
        g_fdens_d is not None
        and self.observable == "particle_velocity"
        and self._sens_rows_by_fregion_d
        and self._s_pres_d is not None
        and self._pres_I_steps is not None
        and float(self._pres_I_steps[0]) != 0.0
    ):
        I0 = float(self._pres_I_steps[0])
        for r, rows_d in self._sens_rows_by_fregion_d:
            inv_rf = 1.0 / float(fluid_density_scale[r])
            g_fdens_d[r] -= (inv_rf * inv_rf) * I0 * xp.dot(g_y[0, rows_d], self._s_pres_d[rows_d])

    if not check_arrays_finite_gpu(
        lam,
        lam_I,
        g_stiff_d,
        g_basis_d,
        g_dens_d,
        g_damp_d,
        g_fbulk_d,
        g_fdens_d,
        g_src_d,
    ):
        raise NonFiniteStateError("Non-finite CSR adjoint backward state or accumulated gradient")

    return {
        "stiffness_scale": bk.to_host(g_stiff_d) if g_stiff_d is not None else None,
        "basis_eff": bk.to_host(g_basis_d) if g_basis_d is not None else None,
        "density_scale": bk.to_host(g_dens_d) if g_dens_d is not None else None,
        "damping_scale": bk.to_host(g_damp_d) if g_damp_d is not None else None,
        "fluid_bulk_scale": bk.to_host(g_fbulk_d) if g_fbulk_d is not None else None,
        "fluid_density_scale": bk.to_host(g_fdens_d) if g_fdens_d is not None else None,
        "source_waveform": bk.to_host(g_src_d) if g_src_d is not None else None,
    }


def forward_differentiable(
    self: Any,
    *,
    stiffness_scale: Any | None = None,
    lame_scale: Any | None = None,
    lame_params: Any | None = None,
    voigt_scale: Any | None = None,
    voigt_C: Any | None = None,
    density_scale: Any | None = None,
    damping_scale: Any | None = None,
    fluid_bulk_scale: Any | None = None,
    fluid_density_scale: Any | None = None,
    source_waveform: Any | None = None,
) -> Any:
    """Evaluate differentiable sensor histories with exact checkpointed RK4 adjoint."""
    torch = _import_torch()
    stiff_args = sum(
        x is not None for x in (stiffness_scale, lame_scale, lame_params, voigt_scale, voigt_C)
    )
    if stiff_args > 1:
        raise ValueError(
            "Pass at most one of stiffness_scale, lame_scale, lame_params, voigt_scale, or voigt_C"
        )
    if (lame_scale is not None or lame_params is not None) and (
        self.parameterization != "isotropic"
    ):
        raise ValueError(
            "lame_scale / lame_params require parameterization='isotropic' "
            f"(current parameterization={self.parameterization!r})"
        )
    if (voigt_scale is not None or voigt_C is not None) and (self.parameterization != "voigt"):
        raise ValueError(
            "voigt_scale / voigt_C require parameterization='voigt' "
            f"(current parameterization={self.parameterization!r})"
        )
    if self._has_pres_field and (
        fluid_bulk_scale is not None
        or fluid_density_scale is not None
        or source_waveform is not None
    ):
        raise ValueError(
            "Differentiating fluid material scales or source_waveform with a Dirichlet-lifted "
            "acoustic_pressure source is not supported; use acoustic_volume or "
            "acoustic_normal_acceleration."
        )

    solver = self

    if TYPE_CHECKING:

        class _AutogradFunctionBase:
            @staticmethod
            def apply(*args: Any, **kwargs: Any) -> Any: ...
    else:
        _AutogradFunctionBase = torch.autograd.Function

    class _WaveRK4AdjointFn(_AutogradFunctionBase):
        @staticmethod
        def forward(
            ctx: Any,
            stiff_t: Any,
            lame_sc_t: Any,
            lame_p_t: Any,
            voigt_sc_t: Any,
            voigt_c_t: Any,
            dens_t: Any,
            damp_t: Any,
            fbulk_t: Any,
            fdens_t: Any,
            src_t: Any,
        ) -> Any:
            # Extract numpy parameter vectors on host
            def _vec_np(t: Any, n: int, default: float) -> np.ndarray:
                if t is None:
                    return np.full(n, default, dtype=np.float64)
                arr = t.detach().to(device="cpu", dtype=torch.float64).numpy().reshape(-1)
                if len(arr) != n:
                    raise ValueError(f"Expected parameter length {n}, got {len(arr)}")
                out: np.ndarray = arr.copy()
                return out

            b_base = solver._basis_base
            if stiff_t is not None:
                sc = _vec_np(stiff_t, solver.n_solid_regions, 1.0)
                basis_w = sc[:, None] * b_base
            elif lame_sc_t is not None:
                ls = lame_sc_t.detach().to(device="cpu", dtype=torch.float64).numpy()
                if ls.shape != (solver.n_solid_regions, 2):
                    raise ValueError(
                        f"Expected lame_scale shape {(solver.n_solid_regions, 2)}, got {ls.shape}"
                    )
                basis_w = ls * b_base
            elif lame_p_t is not None:
                lp = lame_p_t.detach().to(device="cpu", dtype=torch.float64).numpy()
                if lp.shape != (solver.n_solid_regions, 2):
                    raise ValueError(
                        f"Expected lame_params shape {(solver.n_solid_regions, 2)}, got {lp.shape}"
                    )
                basis_w = lp.copy()
            elif voigt_sc_t is not None:
                vs = voigt_sc_t.detach().to(device="cpu", dtype=torch.float64).numpy()
                if vs.shape != (solver.n_solid_regions, solver._n_voigt):
                    raise ValueError(
                        f"Expected voigt_scale shape {(solver.n_solid_regions, solver._n_voigt)}, "
                        f"got {vs.shape}"
                    )
                basis_w = vs * b_base
            elif voigt_c_t is not None:
                vc = voigt_c_t.detach().to(device="cpu", dtype=torch.float64).numpy()
                if vc.shape != (solver.n_solid_regions, solver._n_voigt):
                    raise ValueError(
                        f"Expected voigt_C shape {(solver.n_solid_regions, solver._n_voigt)}, "
                        f"got {vc.shape}"
                    )
                basis_w = vc.copy()
            else:
                basis_w = b_base.copy()

            dens = _vec_np(dens_t, solver.n_solid_regions, 1.0)
            damp = _vec_np(damp_t, solver.n_solid_regions, 1.0)
            fbulk = _vec_np(fbulk_t, solver.n_fluid_regions, 1.0)
            fdens = _vec_np(fdens_t, solver.n_fluid_regions, 1.0)

            src_ndim = 0
            if src_t is not None:
                src_np = src_t.detach().to(device="cpu", dtype=torch.float64).numpy()
                if src_np.shape == (solver.n_steps, 4):
                    src_ndim = 2
                    src_table = src_np[:, :, None].copy()
                elif src_np.shape == (solver.n_steps,):
                    src_ndim = 1
                    src_table = np.broadcast_to(
                        src_np[:, None, None], (solver.n_steps, 4, 1)
                    ).copy()
                else:
                    raise ValueError(
                        f"Expected source_waveform shape {(solver.n_steps, 4)} or "
                        f"{(solver.n_steps,)}, got {src_np.shape}"
                    )
            else:
                src_table = solver._default_src_table

            # Verify finiteness of source_waveform and Proposition 1 stability on trial parameters
            err_msg = (
                "Non-finite source_waveform"
                if not np.all(np.isfinite(src_table))
                else solver._validate_trial_stability(basis_w, dens, damp, fbulk, fdens)
            )
            t_dtype = (
                torch.float32 if solver.backend.dtype == np.dtype(np.float32) else torch.float64
            )
            t_dev = (
                torch.device(f"cuda:{solver.device_id}") if solver.is_cuda else torch.device("cpu")
            )
            all_in = (
                stiff_t,
                lame_sc_t,
                lame_p_t,
                voigt_sc_t,
                voigt_c_t,
                dens_t,
                damp_t,
                fbulk_t,
                fdens_t,
                src_t,
            )
            if err_msg is not None:
                if solver.out_of_box_mode == "raise":
                    raise StabilityBoundError(err_msg)
                ctx.invalid_trial = True
                ctx.oob_mode = solver.out_of_box_mode
                ctx.input_metas = [
                    (x.shape, x.dtype, x.device) if x is not None else None for x in all_in
                ]
                fill_val = float("inf") if solver.out_of_box_mode == "inf" else float("nan")
                return torch.full(solver._out_shape, fill_val, dtype=t_dtype, device=t_dev)

            ctx.invalid_trial = False
            ctx.saved_params = (
                basis_w,
                dens,
                damp,
                fbulk,
                fdens,
                src_table,
                src_ndim,
                b_base,
            )
            ctx.input_metas = [
                (x.shape, x.dtype, x.device) if x is not None else None for x in all_in
            ]

            if solver.is_cuda:
                import cupy as cp

                with solver.backend.context():
                    t_stream = torch.cuda.current_stream(solver.device_id)
                    cp_stream = _wrap_torch_cuda_stream(cp, t_stream, solver.device_id)
                    with cp_stream:
                        out_dev, ckpts = solver._run_forward_core(
                            basis_w, dens, damp, fbulk, fdens, src_table
                        )
                        out_t = torch.from_dlpack(cp.ascontiguousarray(out_dev))
            else:
                out_dev, ckpts = solver._run_forward_core(
                    basis_w, dens, damp, fbulk, fdens, src_table
                )
                out_t = torch.from_numpy(np.ascontiguousarray(out_dev)).clone()

            ctx.ckpts = ckpts
            return out_t

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> tuple[Any, ...]:
            metas = ctx.input_metas
            needs = ctx.needs_input_grad
            if getattr(ctx, "invalid_trial", False):
                g_fill = 0.0 if getattr(ctx, "oob_mode", "nan") == "inf" else float("nan")
                return tuple(
                    (
                        torch.full(m[0], g_fill, dtype=m[1], device=m[2])
                        if (m is not None and needs[i])
                        else None
                    )
                    for i, m in enumerate(metas)
                )

            basis_w, dens, damp, fbulk, fdens, src_table, src_ndim, b_base = ctx.saved_params
            ckpts = ctx.ckpts
            t_dtype = (
                torch.float32 if solver.backend.dtype == np.dtype(np.float32) else torch.float64
            )

            need_stiff = bool(needs[0] and metas[0] is not None)
            need_lame_sc = bool(needs[1] and metas[1] is not None)
            need_lame_p = bool(needs[2] and metas[2] is not None)
            need_voigt_sc = bool(needs[3] and metas[3] is not None)
            need_voigt_c = bool(needs[4] and metas[4] is not None)
            need_basis = need_lame_sc or need_lame_p or need_voigt_sc or need_voigt_c
            need_basis_mask = (
                (b_base != 0.0)
                if ((need_lame_sc or need_voigt_sc) and not (need_lame_p or need_voigt_c))
                else None
            )
            need_dens = bool(needs[5] and metas[5] is not None)
            need_damp = bool(needs[6] and metas[6] is not None)
            need_fbulk = bool(needs[7] and metas[7] is not None)
            need_fdens = bool(needs[8] and metas[8] is not None)
            need_src = bool(needs[9] and metas[9] is not None)

            if solver.is_cuda:
                import cupy as cp

                g_t = (
                    grad_output.detach()
                    .to(device=torch.device(f"cuda:{solver.device_id}"), dtype=t_dtype)
                    .contiguous()
                )
                with solver.backend.context():
                    t_stream = torch.cuda.current_stream(solver.device_id)
                    cp_stream = _wrap_torch_cuda_stream(cp, t_stream, solver.device_id)
                    with cp_stream:
                        grad_dev = cp.from_dlpack(g_t)
                        grads = solver._run_backward_core(
                            grad_dev,
                            ckpts,
                            basis_w,
                            dens,
                            damp,
                            fbulk,
                            fdens,
                            src_table,
                            need_stiff=need_stiff,
                            need_basis=need_basis,
                            need_basis_mask=need_basis_mask,
                            need_dens=need_dens,
                            need_damp=need_damp,
                            need_fbulk=need_fbulk,
                            need_fdens=need_fdens,
                            need_src=need_src,
                        )
            else:
                grad_np = grad_output.detach().to(device="cpu", dtype=t_dtype).contiguous().numpy()
                grads = solver._run_backward_core(
                    grad_np,
                    ckpts,
                    basis_w,
                    dens,
                    damp,
                    fbulk,
                    fdens,
                    src_table,
                    need_stiff=need_stiff,
                    need_basis=need_basis,
                    need_basis_mask=need_basis_mask,
                    need_dens=need_dens,
                    need_damp=need_damp,
                    need_fbulk=need_fbulk,
                    need_fdens=need_fdens,
                    need_src=need_src,
                )

            def _pack(arr: np.ndarray | None, idx: int) -> Any:
                if arr is None or not needs[idx] or metas[idx] is None:
                    return None
                shape, dtype, dev = metas[idx]
                return torch.as_tensor(arr, dtype=dtype, device=dev).reshape(shape)

            g_basis = grads["basis_eff"]
            g_lame_sc = (
                (g_basis * b_base) if (g_basis is not None and metas[1] is not None) else None
            )
            g_lame_p = g_basis if (g_basis is not None and metas[2] is not None) else None
            g_voigt_sc = (
                (g_basis * b_base) if (g_basis is not None and metas[3] is not None) else None
            )
            g_voigt_c = g_basis if (g_basis is not None and metas[4] is not None) else None
            g_src = grads["source_waveform"]
            if g_src is not None and src_ndim == 1:
                g_src = np.sum(g_src, axis=1)

            return (
                _pack(grads["stiffness_scale"], 0),
                _pack(g_lame_sc, 1),
                _pack(g_lame_p, 2),
                _pack(g_voigt_sc, 3),
                _pack(g_voigt_c, 4),
                _pack(grads["density_scale"], 5),
                _pack(grads["damping_scale"], 6),
                _pack(grads["fluid_bulk_scale"], 7),
                _pack(grads["fluid_density_scale"], 8),
                _pack(g_src, 9),
            )

    return _WaveRK4AdjointFn.apply(
        stiffness_scale,
        lame_scale,
        lame_params,
        voigt_scale,
        voigt_C,
        density_scale,
        damping_scale,
        fluid_bulk_scale,
        fluid_density_scale,
        source_waveform,
    )
