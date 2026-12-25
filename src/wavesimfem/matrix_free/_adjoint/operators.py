"""Physical spatial operators, gradient inner products, and sensor ops for 3D adjoint."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from wavesimfem.matrix_free._adjoint.kernels import _VOIGT21_PAIRS
from wavesimfem.matrix_free.model_3d import (
    _apply_fluid_phys_op_3d,
    _apply_solid_phys_op_3d,
    _gather_cell_axis_indices,
)


# ------------------------------------------------------------------
# Physical Matrix-Free Spatial Operators (CPU & 8-Color CUDA)
# ------------------------------------------------------------------
def _apply_solid_op(
    self: Any,
    tctx: dict[str, Any],
    u1: Any,
    u2: Any,
    u3: Any,
    v1: Any | None,
    v2: Any | None,
    v3: Any | None,
    *,
    include_k: bool,
    include_d: bool,
) -> tuple[Any, Any, Any]:
    """Apply physical ``K_s u`` and/or non-diagonal ``D_s v`` (visco + beta-sponge)."""
    bk = self.backend
    xp = bk.xp
    dt = bk.dtype
    m = self.model
    if not self.is_cuda:
        if tctx.get("cell_hetero", False):
            res: tuple[Any, Any, Any] = self._apply_solid_cell_hetero_cpu(
                tctx,
                u1,
                u2,
                u3,
                v1,
                v2,
                v3,
                include_k=include_k,
                include_d=include_d,
            )
            return res
        tm = tctx["model"]
        r1 = np.zeros((self.Ny_s, self.Nz, self.Nx), dtype=np.float64)
        r2 = np.zeros_like(r1)
        r3 = np.zeros_like(r1)
        if include_k:
            k1, k2, k3 = _apply_solid_phys_op_3d(
                tm,
                u1.astype(np.float64, copy=False),
                u2.astype(np.float64, copy=False),
                u3.astype(np.float64, copy=False),
                include_k=True,
                include_d=False,
            )
            r1 += k1
            r2 += k2
            r3 += k3
        if include_d and tctx["s_has_d_nondiag"] and v1 is not None:
            assert v2 is not None and v3 is not None
            # Temporarily disable alpha_sp since alpha diagonal is applied nodally
            tm_no_a = copy.copy(tm)
            tm_no_a.alpha_sp = 0.0
            d1, d2, d3 = _apply_solid_phys_op_3d(
                tm_no_a,
                v1.astype(np.float64, copy=False),
                v2.astype(np.float64, copy=False),
                v3.astype(np.float64, copy=False),
                include_k=False,
                include_d=True,
            )
            r1 += d1
            r2 += d2
            r3 += d3
        return r1.astype(dt, copy=False), r2.astype(dt, copy=False), r3.astype(dt, copy=False)

    # 8-color zero-atomic CUDA spatial operator with unit inv_sqrt -> pure physical K/D!
    sc = dt.type
    r1 = xp.zeros((self.Ny_s, self.Nz, self.Nx), dtype=dt)
    r2 = xp.zeros_like(r1)
    r3 = xp.zeros_like(r1)
    do_d = bool(include_d and tctx["s_has_d_nondiag"] and v1 is not None)
    if not include_k and not do_d:
        return r1, r2, r3
    mode = 2 if (include_k and do_d) else (0 if include_k else 1)
    u1a = u1 if include_k else np.uint64(0)
    u2a = u2 if include_k else np.uint64(0)
    u3a = u3 if include_k else np.uint64(0)
    v1a = v1 if do_d else np.uint64(0)
    v2a = v2 if do_d else np.uint64(0)
    v3a = v3 if do_d else np.uint64(0)
    is_hetero = bool(tctx.get("cell_hetero", False))
    k_fn = self._get_cuda_hetero_solid_op() if is_hetero else self._k_s_op
    for cy in range(2):
        d_ey = self._d_s_ey_colors[cy]
        ny_c = int(d_ey.size)
        if ny_c == 0:
            continue
        for cz in range(2):
            nz_c = (m.nz - cz + 1) // 2
            if nz_c <= 0:
                continue
            for cx in range(2):
                nx_c = (m.nx - cx + 1) // 2
                if nx_c <= 0:
                    continue
                n_cells = ny_c * nz_c * nx_c
                grid = ((n_cells + self._kc - 1) // self._kc,)
                k_fn(
                    grid,
                    (self._op_blk,),
                    (
                        u1a,
                        u2a,
                        u3a,
                        v1a,
                        v2a,
                        v3a,
                        r1,
                        r2,
                        r3,
                        np.int32(mode),
                        np.int32(cx),
                        np.int32(cz),
                        np.int32(nx_c),
                        np.int32(nz_c),
                        np.int32(ny_c),
                        d_ey,
                        np.int32(self.Nx),
                        np.int32(self.Nz),
                        np.int32(self.Ny_s),
                        sc(m.hx),
                        sc(m.hz),
                        sc(m.beta_sp),
                        self._d_ones_x,
                        self._d_ones_z,
                        self._d_ones_ys,
                        self._d_free_ux,
                        self._d_free_uy,
                        self._d_free_uz,
                        self._gx_d,
                        self._gz_d,
                        self._s_gy_d,
                        self._d_s_nb,
                        self._d_s_hy,
                        self._d_s_reg,
                        tctx["d_s_D"],
                        tctx["d_s_Dv"],
                        tctx["d_s_visco"],
                    ),
                )
    return r1, r2, r3


def _apply_fluid_op(
    self: Any,
    tctx: dict[str, Any],
    p: Any,
    w: Any | None,
    *,
    include_k: bool,
    include_d: bool,
) -> Any:
    """Apply physical ``K_p p`` and/or non-diagonal beta-sponge ``D_p w``."""
    bk = self.backend
    xp = bk.xp
    dt = bk.dtype
    m = self.model
    if not self.is_cuda:
        tm = tctx["model"]
        rp = np.zeros((self.Ny_f, self.Nz, self.Nx), dtype=np.float64)
        if include_k:
            rp += _apply_fluid_phys_op_3d(
                tm, p.astype(np.float64, copy=False), include_k=True, include_d=False
            )
        if include_d and self._has_f_beta and w is not None:
            tm_no_diag = copy.copy(tm)
            tm_no_diag.alpha_sp = 0.0
            tm_no_diag.has_f_rad = False
            rp += _apply_fluid_phys_op_3d(
                tm_no_diag, w.astype(np.float64, copy=False), include_k=False, include_d=True
            )
        return rp.astype(dt, copy=False)

    sc = dt.type
    rp = xp.zeros((self.Ny_f, self.Nz, self.Nx), dtype=dt)
    do_d = bool(include_d and self._has_f_beta and w is not None)
    if not include_k and not do_d:
        return rp
    mode = 2 if (include_k and do_d) else (0 if include_k else 1)
    pa = p if include_k else np.uint64(0)
    wa = w if do_d else np.uint64(0)
    for cy in range(2):
        d_ey = self._d_f_ey_colors[cy]
        ny_c = int(d_ey.size)
        if ny_c == 0:
            continue
        for cz in range(2):
            nz_c = (m.nz - cz + 1) // 2
            if nz_c <= 0:
                continue
            for cx in range(2):
                nx_c = (m.nx - cx + 1) // 2
                if nx_c <= 0:
                    continue
                n_cells = ny_c * nz_c * nx_c
                grid = ((n_cells + self._kc - 1) // self._kc,)
                self._k_f_op(
                    grid,
                    (self._op_blk,),
                    (
                        pa,
                        wa,
                        rp,
                        np.int32(mode),
                        np.int32(cx),
                        np.int32(cz),
                        np.int32(nx_c),
                        np.int32(nz_c),
                        np.int32(ny_c),
                        d_ey,
                        np.int32(self.Nx),
                        np.int32(self.Nz),
                        sc(m.hx),
                        sc(m.hz),
                        sc(m.beta_sp),
                        self._d_ones_x,
                        self._d_ones_z,
                        self._d_ones_yf,
                        self._d_free_p_i8,
                        self._gx_d,
                        self._gz_d,
                        self._f_gy_d,
                        self._d_f_nb,
                        self._d_f_hy,
                        tctx["d_f_irho"],
                    ),
                )
    return rp


# ------------------------------------------------------------------
# Element-Level Adjoint Parameter Inner Products (Zero CSR!)
# ------------------------------------------------------------------
def _accum_solid_strain_grad(
    self: Any,
    u1: Any,
    u2: Any,
    u3: Any,
    nv1: Any,
    nv2: Any,
    nv3: Any,
    g_out: Any,
    *,
    param_mode: int,
    weight_mode: int,
) -> None:
    """Accumulate ``- <nu_v, d(K_s or D_s)/d(param) u>`` across all solid cells."""
    m = self.model
    if weight_mode == 1 and not self._has_s_beta:
        return
    if self.is_cuda:
        import cupy as cp

        sc = self.backend.dtype.type
        total_cells = m.ny_s_cells * m.nz * m.nx
        grid = ((total_cells + self._kc - 1) // self._kc,)
        reg_mat = self._d_s_reg_Dv_base if param_mode == 3 else self._d_s_reg_D_base
        if param_mode == 4:
            k_out = g_out
        else:
            n_p = 1 if param_mode in (0, 3) else (2 if param_mode == 1 else 21)
            k_out = self._d_s_grad_scratch.get(n_p)
            if k_out is None:
                buf_shape = (
                    (m.ny_s_cells, m.nz * m.nx) if n_p == 1 else (m.ny_s_cells, m.nz * m.nx, n_p)
                )
                k_out = cp.empty(buf_shape, dtype=cp.float64)
                self._d_s_grad_scratch[n_p] = k_out
        self._k_s_grad(
            grid,
            (self._op_blk,),
            (
                u1,
                u2,
                u3,
                nv1,
                nv2,
                nv3,
                k_out,
                np.int32(param_mode),
                np.int32(weight_mode),
                np.int32(m.nx),
                np.int32(m.nz),
                np.int32(m.ny_s_cells),
                np.int32(self.Nx),
                np.int32(self.Nz),
                np.int32(self.Ny_s),
                sc(m.hx),
                sc(m.hz),
                sc(m.beta_sp),
                self._d_free_ux,
                self._d_free_uy,
                self._d_free_uz,
                self._gx_d,
                self._gz_d,
                self._s_gy_d,
                self._d_s_nb,
                self._d_s_hy,
                self._d_s_reg,
                reg_mat,
            ),
        )
        if param_mode != 4:
            ey_sums = k_out.sum(axis=1)
            for r, ey_sl in enumerate(self._s_reg_ey_slices):
                g_out[r] += ey_sums[ey_sl].sum(axis=0)
        return

    # Vectorized NumPy CPU oracle (matches CUDA kernel bit-for-bit to < 1e-13)
    deg = m.degree
    p1 = deg + 1
    d1 = self._d1
    d1_t = d1.T
    w3 = self._w3
    idx_x = _gather_cell_axis_indices(m.nx, deg, self.Nx, m.periodic_x)
    idx_z = _gather_cell_axis_indices(m.nz, deg, self.Nz, m.periodic_z)
    inv_hx, inv_hz = 1.0 / m.hx, 1.0 / m.hz
    gx_c = m.gx_node[idx_x]
    gz_c = m.gz_node[idx_z]
    u1f, u2f, u3f = (
        u1.astype(np.float64, copy=False),
        u2.astype(np.float64, copy=False),
        u3.astype(np.float64, copy=False),
    )
    n1f, n2f, n3f = (
        nv1.astype(np.float64, copy=False),
        nv2.astype(np.float64, copy=False),
        nv3.astype(np.float64, copy=False),
    )

    def _strains(
        f1: np.ndarray, f2: np.ndarray, f3: np.ndarray, yb_arg: int, inv_hy_arg: float
    ) -> tuple[np.ndarray, ...]:
        c1 = f1[yb_arg : yb_arg + p1][:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)
        c2 = f2[yb_arg : yb_arg + p1][:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)
        c3 = f3[yb_arg : yb_arg + p1][:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)
        e0 = (c1 @ d1_t) * inv_hx
        e1 = np.einsum("qb,efbzk->efqzk", d1, c2) * inv_hy_arg
        e2 = np.einsum("qb,efybj->efyqj", d1, c3) * inv_hz
        e3 = (
            np.einsum("qb,efybj->efyqj", d1, c2) * inv_hz
            + np.einsum("qb,efbzk->efqzk", d1, c3) * inv_hy_arg
        )
        e4 = np.einsum("qb,efybj->efyqj", d1, c1) * inv_hz + (c3 @ d1_t) * inv_hx
        e5 = np.einsum("qb,efbzk->efqzk", d1, c1) * inv_hy_arg + (c2 @ d1_t) * inv_hx
        return e0, e1, e2, e3, e4, e5

    for ey in range(m.ny_s_cells):
        reg = int(self._s_cell_reg[ey])
        if param_mode == 3 and not self._s_reg_has_visco[reg]:
            continue
        yb = int(m.s_cell_node_base[ey])
        hy = float(m.s_cell_hy[ey])
        inv_hy = 1.0 / hy
        vol = m.hx * hy * m.hz
        if weight_mode == 1:
            gy_c = m.s_gy_node[yb : yb + p1]
            g_sp = (
                gy_c[None, None, :, None, None]
                + gz_c[:, None, None, :, None]
                + gx_c[None, :, None, None, :]
            )
            if not np.any(g_sp != 0.0):
                continue
            wq = (w3 * (vol * m.beta_sp)) * g_sp
        else:
            wq = w3 * vol

        eu = _strains(u1f, u2f, u3f, yb, inv_hy)
        en = _strains(n1f, n2f, n3f, yb, inv_hy)
        if param_mode in (0, 3):
            D = self._s_reg_Dv_base[reg] if param_mode == 3 else self._s_reg_D_base[reg]
            acc = 0.0
            for idx_m, (a, b) in enumerate(_VOIGT21_PAIRS):
                dm = float(D[idx_m])
                if dm == 0.0:
                    continue
                term = (en[a] * eu[a]) if a == b else (en[a] * eu[b] + en[b] * eu[a])
                acc += dm * float(np.sum(wq * term))
            g_out[reg] -= acc
        elif param_mode == 1:
            tr_u = eu[0] + eu[1] + eu[2]
            tr_n = en[0] + en[1] + en[2]
            g_out[reg, 0] -= float(np.sum(wq * tr_n * tr_u))
            g_out[reg, 1] -= float(
                np.sum(
                    wq
                    * (
                        2.0 * (en[0] * eu[0] + en[1] * eu[1] + en[2] * eu[2])
                        + en[3] * eu[3]
                        + en[4] * eu[4]
                        + en[5] * eu[5]
                    )
                )
            )
        elif param_mode == 4:
            tr_u = eu[0] + eu[1] + eu[2]
            tr_n = en[0] + en[1] + en[2]
            g_out[ey, :, :, 0] -= np.sum(wq * tr_n * tr_u, axis=(2, 3, 4))
            g_out[ey, :, :, 1] -= np.sum(
                wq
                * (
                    2.0 * (en[0] * eu[0] + en[1] * eu[1] + en[2] * eu[2])
                    + en[3] * eu[3]
                    + en[4] * eu[4]
                    + en[5] * eu[5]
                ),
                axis=(2, 3, 4),
            )
        else:
            for idx_m, (a, b) in enumerate(_VOIGT21_PAIRS):
                term = (en[a] * eu[a]) if a == b else (en[a] * eu[b] + en[b] * eu[a])
                g_out[reg, idx_m] -= float(np.sum(wq * term))


def _accum_fluid_grad_op(
    self: Any,
    p_in: Any,
    nw_in: Any,
    g_fdens_d: Any,
    freg_scale_d: Any,
    *,
    weight_mode: int,
) -> None:
    """Accumulate ``+ (1/rho_sc^2) <nu_w, (K_p or D_ksponge) p_in>`` per fluid region."""
    m = self.model
    if weight_mode == 1 and not self._has_f_beta:
        return
    if self.is_cuda:
        import cupy as cp

        sc = self.backend.dtype.type
        total_cells = m.ny_f_cells * m.nz * m.nx
        grid = ((total_cells + self._kc - 1) // self._kc,)
        if self._d_f_grad_scratch is None:
            self._d_f_grad_scratch = cp.empty((m.ny_f_cells, m.nz * m.nx), dtype=cp.float64)
        self._k_f_grad(
            grid,
            (self._op_blk,),
            (
                p_in,
                nw_in,
                self._d_f_grad_scratch,
                np.int32(weight_mode),
                np.int32(m.nx),
                np.int32(m.nz),
                np.int32(m.ny_f_cells),
                np.int32(self.Nx),
                np.int32(self.Nz),
                sc(m.hx),
                sc(m.hz),
                sc(m.beta_sp),
                self._d_free_p_i8,
                self._gx_d,
                self._gz_d,
                self._f_gy_d,
                self._d_f_nb,
                self._d_f_hy,
                self._d_f_reg,
                self._d_f_irho_base,
                freg_scale_d,
            ),
        )
        ey_sums = self._d_f_grad_scratch.sum(axis=1)
        for r, ey_sl in enumerate(self._f_reg_ey_slices):
            g_fdens_d[r] += ey_sums[ey_sl].sum(axis=0)
        return

    deg = m.degree
    p1 = deg + 1
    d1 = self._d1
    d1_t = d1.T
    w3 = self._w3
    idx_x = _gather_cell_axis_indices(m.nx, deg, self.Nx, m.periodic_x)
    idx_z = _gather_cell_axis_indices(m.nz, deg, self.Nz, m.periodic_z)
    inv_hx, inv_hz = 1.0 / m.hx, 1.0 / m.hz
    gx_c = m.gx_node[idx_x]
    gz_c = m.gz_node[idx_z]
    pf = p_in.astype(np.float64, copy=False) * self._f_mask_h
    nf = nw_in.astype(np.float64, copy=False) * self._f_mask_h
    for ey in range(m.ny_f_cells):
        freg = int(self._f_cell_reg[ey])
        yb = int(m.f_cell_node_base[ey])
        hy = float(m.f_cell_hy[ey])
        inv_hy = 1.0 / hy
        vol = m.hx * hy * m.hz * float(m.f_cell_inv_rho[ey])
        if weight_mode == 1:
            gy_c = m.f_gy_node[yb : yb + p1]
            g_sp = (
                gy_c[None, None, :, None, None]
                + gz_c[:, None, None, :, None]
                + gx_c[None, :, None, None, :]
            )
            if not np.any(g_sp != 0.0):
                continue
            wq = (w3 * (vol * m.beta_sp)) * g_sp
        else:
            wq = w3 * vol
        cp_c = pf[yb : yb + p1][:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)
        cn_c = nf[yb : yb + p1][:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)
        dp_x, dn_x = (cp_c @ d1_t) * inv_hx, (cn_c @ d1_t) * inv_hx
        dp_y = np.einsum("qb,efbzk->efqzk", d1, cp_c) * inv_hy
        dn_y = np.einsum("qb,efbzk->efqzk", d1, cn_c) * inv_hy
        dp_z = np.einsum("qb,efybj->efyqj", d1, cp_c) * inv_hz
        dn_z = np.einsum("qb,efybj->efyqj", d1, cn_c) * inv_hz
        dot_g = dp_x * dn_x + dp_y * dn_y + dp_z * dn_z
        g_fdens_d[freg] += float(freg_scale_d[freg]) * float(np.sum(wq * dot_g))


# ------------------------------------------------------------------
# Sensor Evaluation & Adjoint Sensor Injection (Zero CSR!)
# ------------------------------------------------------------------
def _sample_field_patch(self: Any, field: Any) -> Any:
    # Gather (n_sensors, P1_y, P1_z, P1_x) from (Ny, Nz, Nx)
    return field[
        self._sens_yi_d[:, :, None, None],
        self._sens_zi_d[:, None, :, None],
        self._sens_xi_d[:, None, None, :],
    ]


def _sensor_inv_rho_dev(self: Any, fluid_density_scale: np.ndarray) -> Any | None:
    """Per-sensor ``1 / fluid_density_scale[r(k)]`` column vector ``(n_sensors, 1)``."""
    if self.observable != "particle_velocity" or not self._sens_freg_indices:
        return None
    inv_arr = np.array(
        [1.0 / float(fluid_density_scale[r]) for r in self._sens_freg_indices],
        dtype=np.float64,
    )
    if np.all(inv_arr == 1.0):
        return None
    return self.backend.from_host(inv_arr)[:, None]


def _sample_row_dev(
    self: Any, st: list[Any], p_int: Any | None, step: int, inv_sens_rho_d: Any | None
) -> Any:
    xp = self.backend.xp
    dt = self.backend.dtype
    dt_s = dt.type
    if self.n_sensors == 0:
        return xp.empty((0,) if self.observable == "pressure" else (0, 3), dtype=dt)

    if self.observable in ("displacement", "velocity"):
        f1, f2, f3 = (
            (st[0], st[1], st[2]) if self.observable == "displacement" else (st[3], st[4], st[5])
        )
        w3 = self._sens_w3_d
        o1 = xp.sum(w3 * self._sample_field_patch(f1), axis=(1, 2, 3))
        o2 = xp.sum(w3 * self._sample_field_patch(f2), axis=(1, 2, 3))
        o3 = xp.sum(w3 * self._sample_field_patch(f3), axis=(1, 2, 3))
        return xp.stack([o1, o2, o3], axis=1)

    if self.observable == "pressure":
        out = xp.sum(self._sens_w3_d * self._sample_field_patch(st[6]), axis=(1, 2, 3))
        if self._sens_pv_d is not None and self._pres_g_steps is not None:
            gk = float(self._pres_g_steps[step])
            if gk != 0.0:
                out = out + dt_s(gk) * self._sens_pv_d
        return out

    assert p_int is not None
    patch = self._sample_field_patch(p_int)
    vx = xp.sum(self._sens_dw3x_d * patch, axis=(1, 2, 3))
    vy = xp.sum(self._sens_dw3y_d * patch, axis=(1, 2, 3))
    vz = xp.sum(self._sens_dw3z_d * patch, axis=(1, 2, 3))
    out = xp.stack([vx, vy, vz], axis=1)
    if self._sens_pg_d is not None and self._pres_I_steps is not None:
        Ik = float(self._pres_I_steps[step])
        if Ik != 0.0:
            out = out + dt_s(Ik) * self._sens_pg_d
    if inv_sens_rho_d is not None:
        out = out * inv_sens_rho_d
    return out


def _inject_sensor(
    self: Any,
    lam: list[Any],
    lam_I: Any | None,
    gy_row: Any,
    p_int_at_step: Any | None,
    step: int,
    inv_sens_rho_d: Any | None,
    fluid_density_scale: np.ndarray | None,
    g_fdens_d: Any | None,
) -> None:
    if self.n_sensors == 0:
        return
    xp = self.backend.xp

    def _scatter(target: Any, vals: Any) -> None:
        for yi_g, zi_g, xi_g, g_idx in self._sens_group_idx_d:
            target[yi_g, zi_g, xi_g] += vals[g_idx]

    if self.observable in ("displacement", "velocity"):
        off = 0 if self.observable == "displacement" else 3
        w3 = self._sens_w3_d
        for c in range(3):
            _scatter(lam[off + c], gy_row[:, c, None, None, None] * w3)
    elif self.observable == "pressure":
        _scatter(lam[6], gy_row[:, None, None, None] * self._sens_w3_d)
    else:
        assert lam_I is not None
        gy_sc = gy_row * inv_sens_rho_d if inv_sens_rho_d is not None else gy_row
        vals = (
            gy_sc[:, 0, None, None, None] * self._sens_dw3x_d
            + gy_sc[:, 1, None, None, None] * self._sens_dw3y_d
            + gy_sc[:, 2, None, None, None] * self._sens_dw3z_d
        )
        _scatter(lam_I, vals)
        if (
            g_fdens_d is not None
            and p_int_at_step is not None
            and fluid_density_scale is not None
            and self._sens_by_fregion_d
        ):
            base_out = self._sample_row_dev([None] * 8, p_int_at_step, step, None)
            gy_f64 = gy_row.astype(xp.float64)
            base_f64 = base_out.astype(xp.float64)
            for r, s_idx_d in self._sens_by_fregion_d:
                inv_rf = 1.0 / float(fluid_density_scale[r])
                g_fdens_d[r] -= (inv_rf * inv_rf) * xp.sum(gy_f64[s_idx_d] * base_f64[s_idx_d])
