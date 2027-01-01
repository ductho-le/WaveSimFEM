"""GLL operator launches, energy evaluation, and Lanczos matvecs for 2D CUDA matrix-free."""

from __future__ import annotations

from typing import Any

import numpy as np

from wavesimfem.matrix_free._cuda.common import _null_or_arr


def gll_fluid_ey_for_range(self: Any, cp: Any, r_lo: int, r_hi: int) -> tuple[list[Any], list[int]]:
    """Precompute 2-color y-cell lists for fluid cells overlapping ``[r_lo, r_hi)``."""
    m = self.model
    deg = m.degree
    even: list[int] = []
    odd: list[int] = []
    for slab in m.fluid_slabs:
        c0, c1 = slab.cell_row_start, slab.cell_row_end
        for ey in range(c0, c1):
            yb = int(m.f_cell_node_base[ey])
            if yb + deg >= r_lo and yb < r_hi:
                if ((ey - c0) & 1) == 0:
                    even.append(ey)
                else:
                    odd.append(ey)
    arrs = [
        self._to_dev(cp, np.asarray(even, dtype=np.int32), np.int32) if even else None,
        self._to_dev(cp, np.asarray(odd, dtype=np.int32), np.int32) if odd else None,
    ]
    return arrs, [len(even), len(odd)]


def launch_gll_solid_op(
    self: Any,
    U1_in: Any,
    U2_in: Any,
    V1_in: Any,
    V2_in: Any,
    R1_acc: Any,
    R2_acc: Any,
    mode: int,
) -> None:
    m = self.model
    sc = self._scalar
    kc, blk = self._sem_kc, self._sem_blk
    for cy in (0, 1):
        n_y_c = self._s_ny_by_cy[cy]
        if n_y_c <= 0:
            continue
        d_ey = self._d_s_ey_by_cy[cy]
        for cx in (0, 1):
            n_x_c = (m.nx - cx + 1) // 2
            if n_x_c <= 0:
                continue
            n_cells_c = n_x_c * n_y_c
            grid = ((n_cells_c + kc - 1) // kc,)
            self._k_sem_solid_op(
                grid,
                (blk,),
                (
                    _null_or_arr(U1_in),
                    _null_or_arr(U2_in),
                    _null_or_arr(V1_in),
                    _null_or_arr(V2_in),
                    R1_acc,
                    R2_acc,
                    np.int32(mode),
                    np.int32(cx),
                    np.int32(n_x_c),
                    np.int32(n_y_c),
                    d_ey,
                    np.int32(m.Nx),
                    sc(m.hx),
                    sc(m.beta_sp),
                    self._d_inv_sqrt_wx,
                    self._d_inv_sqrt_wy_s,
                    self._d_gx_node,
                    self._d_s_gy_node,
                    self._d_s_cell_node_base,
                    self._d_s_cell_hy,
                    self._d_s_cell_D,
                    self._d_s_cell_Dv,
                    self._d_s_cell_has_visco,
                ),
            )


def launch_gll_fluid_op(
    self: Any,
    P_in: Any,
    W_in: Any,
    R_acc: Any,
    mode: int,
    *,
    r_lo: int = 0,
    r_hi: int | None = None,
    ey_spec: tuple[list[Any], list[int]] | None = None,
) -> None:
    m = self.model
    sc = self._scalar
    kc, blk = self._sem_kc, self._sem_blk
    r_hi_use = m.Ny_f if r_hi is None else int(r_hi)
    d_ey_arrs, ny_counts = (
        ey_spec if ey_spec is not None else (self._d_f_ey_by_cy, self._f_ny_by_cy)
    )
    for cy in (0, 1):
        n_y_c = ny_counts[cy]
        if n_y_c <= 0:
            continue
        d_ey = d_ey_arrs[cy]
        for cx in (0, 1):
            n_x_c = (m.nx - cx + 1) // 2
            if n_x_c <= 0:
                continue
            n_cells_c = n_x_c * n_y_c
            grid = ((n_cells_c + kc - 1) // kc,)
            self._k_sem_fluid_op(
                grid,
                (blk,),
                (
                    _null_or_arr(P_in),
                    _null_or_arr(W_in),
                    R_acc,
                    np.int32(mode),
                    np.int32(cx),
                    np.int32(n_x_c),
                    np.int32(n_y_c),
                    d_ey,
                    np.int32(r_lo),
                    np.int32(r_hi_use),
                    np.int32(m.Nx),
                    sc(m.hx),
                    sc(m.beta_sp),
                    self._d_inv_sqrt_wx,
                    self._d_inv_sqrt_wy_p,
                    self._d_free_p,
                    self._d_gx_node,
                    self._d_f_gy_node,
                    self._d_f_cell_node_base,
                    self._d_f_cell_hy,
                    self._d_f_cell_inv_rho,
                ),
            )


def launch_energy_eval(
    self: Any,
    P: Any,
    P_int: Any,
    d_pres_g_hist: Any,
    d_pres_I_hist: Any,
    d_energy_ring: Any,
    d_row: Any,
    d_sample_idx: Any,
    row_offset: int,
) -> None:
    m = self.model
    sc = self._scalar
    if self._energy_n_blocks <= 0:
        return
    pass1_args = (
        P,
        P_int,
        self._d_inv_sqrt_wx,
        self._d_inv_sqrt_wy_p,
        _null_or_arr(self._d_pres_field),
        _null_or_arr(d_pres_g_hist),
        _null_or_arr(d_pres_I_hist),
        self._d_f_cell_node_base,
        self._d_f_cell_hy,
        self._d_f_cell_inv_K,
        self._d_f_cell_inv_rho,
        self._d_energy_block_buf,
        d_sample_idx,
        np.int32(row_offset),
        np.int32(m.Nx),
        np.int32(m.nx),
        np.int32(m.ny_f_cells),
        sc(m.hx),
    )
    if self._is_gll:
        grid = (self._energy_n_blocks,)
        self._k_sem_energy(grid, (self._sem_blk,), pass1_args)
    else:
        energy_grid = ((m.nx + 31) // 32, (m.ny_f_cells + 7) // 8)
        self._k_energy(energy_grid, self._block_2d, pass1_args)
    self._k_energy_reduce(
        (1,),
        (256,),
        (
            self._d_energy_block_buf,
            np.int32(self._energy_n_blocks),
            d_energy_ring,
            d_row,
            np.int32(row_offset),
        ),
    )


def scaled_solid_matvec(self: Any, x_flat: Any, *, mode: int) -> Any:
    import cupy as cp

    m = self.model
    n = m.Ny_s * m.Nx
    sc = self._scalar
    with self.device_context():
        x1 = cp.ascontiguousarray(x_flat[:n], dtype=self.dtype)
        x2 = cp.ascontiguousarray(x_flat[n:], dtype=self.dtype)
        y1 = cp.empty(n, dtype=self.dtype)
        y2 = cp.empty(n, dtype=self.dtype)
        if self._is_gll:
            r1 = cp.zeros(n, dtype=self.dtype)
            r2 = cp.zeros(n, dtype=self.dtype)
            if mode == 0:
                self._launch_gll_solid_op(x1, x2, None, None, r1, r2, mode=0)
            elif self._s_has_nondiag_damp:
                self._launch_gll_solid_op(None, None, x1, x2, r1, r2, mode=1)
            self._k_sem_fin_solid(
                ((n + 255) // 256,),
                self._block_1d,
                (
                    x1,
                    x2,
                    r1,
                    r2,
                    y1,
                    y2,
                    np.int32(mode),
                    np.int32(m.Nx),
                    np.int32(m.Ny_s),
                    sc(m.alpha_sp),
                    self._d_inv_sqrt_wx,
                    self._d_inv_sqrt_wy_s,
                    self._d_gx_node,
                    self._d_s_gy_node,
                ),
            )
            return cp.concatenate([y1, y2])
        self._k_solid_mv(
            self._grid_s,
            self._block_s,
            (
                x1,
                x2,
                y1,
                y2,
                np.int32(mode),
                np.int32(m.Nx),
                np.int32(m.Ny_s),
                np.int32(m.nx),
                sc(m.hx),
                sc(m.alpha_sp),
                sc(m.beta_sp),
                self._d_inv_sqrt_wx,
                self._d_inv_sqrt_wy_s,
                self._d_s_cell_lo,
                self._d_s_cell_hi,
                self._d_s_cell_node_base,
                self._d_s_cell_hy,
                self._d_s_cell_rho,
                self._d_s_cell_D,
                self._d_s_cell_Dv,
                self._d_s_cell_has_visco,
                self._d_s_cell_has_gy,
                self._d_s_sy_m,
                self._d_s_sy_k,
                self._d_s_sy_g,
                self._d_col_has_gx,
                self._d_sx_m,
                self._d_sx_k,
                self._d_sx_g,
            ),
        )
        return cp.concatenate([y1, y2])


def scaled_fluid_matvec(self: Any, x_flat: Any, *, mode: int) -> Any:
    import cupy as cp

    m = self.model
    n = m.Ny_f * m.Nx
    sc = self._scalar
    with self.device_context():
        x = cp.ascontiguousarray(x_flat, dtype=self.dtype)
        y = cp.empty(n, dtype=self.dtype)
        if self._is_gll:
            rp = cp.zeros(n, dtype=self.dtype)
            if mode == 0:
                self._launch_gll_fluid_op(x, None, rp, mode=0)
            elif self._f_has_nondiag_damp:
                self._launch_gll_fluid_op(None, x, rp, mode=1)
            self._k_sem_fin_fluid(
                ((n + 255) // 256,),
                self._block_1d,
                (
                    x,
                    rp,
                    y,
                    np.int32(mode),
                    np.int32(m.Nx),
                    np.int32(m.Ny_f),
                    sc(m.alpha_sp),
                    self._d_inv_sqrt_wx,
                    self._d_inv_sqrt_wy_p,
                    self._d_free_p,
                    self._d_gx_node,
                    self._d_f_gy_node,
                    self._d_rad_horiz_diag,
                    self._d_rad_left_diag,
                    self._d_rad_right_diag,
                ),
            )
            return y
        self._k_fluid_mv(
            self._grid_f,
            self._block_f,
            (
                x,
                y,
                np.int32(mode),
                np.int32(m.Nx),
                np.int32(m.Ny_f),
                np.int32(m.nx),
                sc(m.hx),
                sc(m.alpha_sp),
                sc(m.beta_sp),
                self._d_inv_sqrt_wx,
                self._d_inv_sqrt_wy_p,
                self._d_free_p,
                self._d_f_cell_lo,
                self._d_f_cell_hi,
                self._d_f_cell_node_base,
                self._d_f_cell_hy,
                self._d_f_cell_inv_K,
                self._d_f_cell_inv_rho,
                self._d_f_cell_has_gy,
                self._d_f_sy_m,
                self._d_f_sy_k,
                self._d_col_has_gx,
                self._d_sx_m,
                self._d_sx_k,
                self._d_rad_horiz,
                self._d_rad_left,
                self._d_rad_right,
            ),
        )
        return y
