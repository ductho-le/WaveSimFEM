"""Certified Gershgorin, matrix-free Lanczos, and Jury central-difference stability bounds."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from wavesimfem.materials import _element_integrands, _voigt_stiffness
from wavesimfem.matrix_free.model import (
    StructuredWaveModel,
    _ref_1d_basis,
)
from wavesimfem.numerics import RK4_STABILITY_RADIUS, coupled_spectral_radius

if TYPE_CHECKING:
    from wavesimfem.matrix_free.cuda import MatrixFreeCUDAExecutor

__all__ = [
    "matrix_free_gershgorin_bounds",
    "matrix_free_lanczos_bounds",
]


def _central_diff_dt_limit(bounds: Mapping[str, float], *, coupled: bool) -> float:
    """Certified Jury stability limit for explicit leapfrog / central difference.

    Solves ``w0^2 * dt^2 + 2 * (d_max + g) * dt <= 4``, where ``w0 = sqrt(k_max)``,
    ``d_max`` is the spectral damping bound, and ``g`` is the fluid-solid
    interface coupling norm ``||M_{s,L}^{-1/2} C M_{p,L}^{-1/2}||_2`` when
    ``coupled=True``. This remains strictly stable even when damping and
    coupling act simultaneously.

    Notes
    -----
    Explicit lagged-velocity damping preserves this Jury stability certificate
    through ``CFL <= 1`` but is 2nd-order accurate (``O(dt^2)``) on undamped
    regions and 1st-order accurate (``O(dt)``) where damping is active. Use
    ``rk4`` or ``rkl2_split`` when higher-order accuracy is required in damped
    viscoelastic or sponge regions.
    """
    k_max = float(bounds["stiffness"])
    d_max = float(bounds["damping"])
    g = float(bounds.get("coupling", 0.0)) if coupled else 0.0
    w0 = math.sqrt(max(0.0, k_max))
    dg = d_max + g
    denom = math.hypot(w0, 0.5 * dg) + 0.5 * dg
    return float(2.0 / denom) if denom > 0.0 else float("inf")


# ---------------------------------------------------------------------------
# Exact Matrix-Free Gershgorin Bounds (Matches CSR row sums to < 1e-13 in < 2 ms)
# ---------------------------------------------------------------------------
def _solid_cell_stiffness_batch(
    mx_r: np.ndarray,
    kx_r: np.ndarray,
    gx_r: np.ndarray,
    gxt_r: np.ndarray,
    my_r: np.ndarray,
    ky_r: np.ndarray,
    gy_r: np.ndarray,
    gyt_r: np.ndarray,
    hx: float,
    hy: float,
    D: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized ``(M, P1, P1)`` solid local test-row blocks for ``M`` columns simultaneously.

    ``mx_r, kx_r, gx_r, gxt_r`` have shape ``(M, P1)``; ``my_r, ky_r, gy_r, gyt_r`` have shape ``(P1,)``.
    """
    hy_hx = hy / hx
    hx_hy = hx / hy
    km = hy_hx * (my_r[None, :, None] * kx_r[:, None, :])
    mk = hx_hy * (ky_r[None, :, None] * mx_r[:, None, :])
    gtg = gy_r[None, :, None] * gxt_r[:, None, :]
    ggt = gyt_r[None, :, None] * gx_r[:, None, :]

    D11, D12, D16, D22, D26, D66 = (float(D[k]) for k in range(6))
    b11 = D11 * km + D66 * mk
    b12 = D12 * gtg + D66 * ggt
    b21 = D12 * ggt + D66 * gtg
    b22 = D66 * km + D22 * mk
    if D16 != 0.0 or D26 != 0.0:
        b11 = b11 + D16 * (gtg + ggt)
        b12 = b12 + D16 * km + D26 * mk
        b21 = b21 + D16 * km + D26 * mk
        b22 = b22 + D26 * (gtg + ggt)
    return b11, b12, b21, b22


def _group_x_columns(
    x_cols: np.ndarray, deg: int, nx: int, Nx: int
) -> list[tuple[np.ndarray, list[tuple[np.ndarray, int, int]]]]:
    """Partition ``x_cols`` into at most 4 groups sharing identical touching-cell geometry.

    Each group returns ``(gi_arr, [(ex_arr, ax, dx0), ...])`` where every entry in
    ``gi_arr`` touches the same number of x-cells with fixed local index ``ax`` and
    stencil x-offset ``dx0 = (ex * deg - gi) + deg``.
    """
    groups: list[tuple[np.ndarray, list[tuple[np.ndarray, int, int]]]] = []
    # 1. Left boundary gi == 0
    g0 = x_cols[x_cols == 0]
    if len(g0):
        groups.append((g0, [(np.zeros(len(g0), dtype=np.intp), 0, deg)]))
    # 2. Right boundary gi == Nx - 1
    g_end = x_cols[x_cols == Nx - 1]
    if len(g_end):
        groups.append((g_end, [(np.full(len(g_end), nx - 1, dtype=np.intp), deg, 0)]))
    # 3. Interior vertices: 0 < gi < Nx - 1 and gi % deg == 0 (touch 2 x-cells)
    mid_mask = (x_cols > 0) & (x_cols < Nx - 1)
    g_vtx = x_cols[mid_mask & ((x_cols % deg) == 0)]
    if len(g_vtx):
        ex_r = (g_vtx // deg).astype(np.intp)
        ex_l = ex_r - 1
        groups.append((g_vtx, [(ex_l, deg, 0), (ex_r, 0, deg)]))
    # 4. Interior cell nodes: ax = 1 .. deg - 1 (each touches 1 x-cell)
    for ax in range(1, deg):
        g_int = x_cols[mid_mask & ((x_cols % deg) == ax)]
        if len(g_int):
            ex_m = (g_int // deg).astype(np.intp)
            groups.append((g_int, [(ex_m, ax, deg - ax)]))
    return groups


def _distinct_x_columns(model: StructuredWaveModel, *, include_sponge: bool) -> np.ndarray:
    """Minimal subset of x-columns guaranteed to achieve every distinct stencil row sum."""
    deg = model.degree
    Nx = model.Nx
    cols: set[int] = set()
    for gi in range(min(Nx, deg + 2)):
        cols.add(gi)
    for gi in range(max(0, Nx - deg - 2), Nx):
        cols.add(gi)
    if include_sponge:
        for ex in np.flatnonzero(model.col_has_gx):
            for a in range(deg + 1):
                cols.add(int(ex * deg + a))
    # Ensure at least one interior vertex and every interior GLL offset (1 .. deg - 1)
    mid = Nx // 2
    vtx = mid - (mid % deg)
    if 0 <= vtx < Nx:
        cols.add(vtx)
    for ax in range(1, deg):
        if vtx + ax < Nx:
            cols.add(vtx + ax)
    return np.array(sorted(cols), dtype=np.int32)


def _distinct_y_rows_solid(model: StructuredWaveModel, *, include_sponge: bool) -> np.ndarray:
    """Minimal subset of solid node rows guaranteed to achieve every distinct stencil row sum."""
    deg = model.degree
    Ny = model.Ny_s
    rows: set[int] = set()
    for rs in model.regions:
        if rs.is_fluid:
            continue
        r0, r1 = rs.node_row_start, rs.node_row_end
        for gj in range(r0, min(r1 + 1, r0 + deg + 2)):
            rows.add(gj)
        for gj in range(max(r0, r1 - deg - 1), r1 + 1):
            rows.add(gj)
        mid = (r0 + r1) // 2
        vtx = r0 + ((mid - r0) // deg) * deg
        if r0 <= vtx <= r1:
            rows.add(vtx)
        for ay in range(1, deg):
            if vtx + ay <= r1:
                rows.add(vtx + ay)
    if include_sponge:
        for ey in np.flatnonzero(model.s_cell_has_gy):
            base = int(model.s_cell_node_base[ey])
            for a in range(deg + 1):
                rows.add(base + a)
    return np.array(sorted(r for r in rows if 0 <= r < Ny), dtype=np.int32)


def _distinct_y_rows_fluid(model: StructuredWaveModel, *, include_sponge: bool) -> np.ndarray:
    """Minimal subset of fluid node rows guaranteed to achieve every distinct stencil row sum."""
    deg = model.degree
    Ny = model.Ny_f
    rows: set[int] = set()
    for rs in model.regions:
        if not rs.is_fluid:
            continue
        r0, r1 = rs.node_row_start, rs.node_row_end
        for gj in range(r0, min(r1 + 1, r0 + deg + 2)):
            rows.add(gj)
        for gj in range(max(r0, r1 - deg - 1), r1 + 1):
            rows.add(gj)
        mid = (r0 + r1) // 2
        vtx = r0 + ((mid - r0) // deg) * deg
        if r0 <= vtx <= r1:
            rows.add(vtx)
        for ay in range(1, deg):
            if vtx + ay <= r1:
                rows.add(vtx + ay)
    if include_sponge:
        for ey in np.flatnonzero(model.f_cell_has_gy):
            base = int(model.f_cell_node_base[ey])
            for a in range(deg + 1):
                rows.add(base + a)
    for gj_rad in np.flatnonzero(model.rad_horiz != 0.0):
        rows.add(int(gj_rad))
    return np.array(sorted(r for r in rows if 0 <= r < Ny), dtype=np.int32)


def matrix_free_gershgorin_bounds(model: StructuredWaveModel) -> dict[str, float]:
    """Exact row-sum Gershgorin spectral bounds without assembling global matrices.

    Vectorized across x-column groups so even 1M-DOF meshes with wide sponges
    complete in milliseconds while matching :func:`wavesimfem.numerics.operator_bound`
    and :func:`wavesimfem.sparse_ops.coupled_bounds_from_sparse` to ``< 1e-13``.
    """
    deg = model.degree
    p1 = deg + 1
    sten = 2 * deg + 1
    nx, Nx, hx = model.nx, model.Nx, model.hx
    _, _, m1, k1, g1 = _ref_1d_basis(deg, model.quadrature)
    alpha, beta = model.alpha_sp, model.beta_sp

    # --- Solid Ks & Ds bounds (vectorized over x-column groups) ---
    bk_s = 0.0
    bd_s = 0.0
    if model.Ny_s > 0:
        for is_damping in (False, True):
            if is_damping and not model.solid_has_damping:
                continue
            y_rows = _distinct_y_rows_solid(model, include_sponge=is_damping)
            x_cols = _distinct_x_columns(model, include_sponge=is_damping)
            x_groups = _group_x_columns(x_cols, deg, nx, Nx)
            best = 0.0
            for gj in y_rows:
                ey_lo = int(model.s_cell_lo[gj])
                ey_hi = int(model.s_cell_hi[gj])
                wy_j = float(model.wy_s[gj])
                for gi_arr, cell_specs in x_groups:
                    m_len = len(gi_arr)
                    s11 = np.zeros((m_len, sten, sten), dtype=np.float64)
                    s12 = np.zeros((m_len, sten, sten), dtype=np.float64)
                    s21 = np.zeros((m_len, sten, sten), dtype=np.float64)
                    s22 = np.zeros((m_len, sten, sten), dtype=np.float64)
                    for ey in range(ey_lo, ey_hi + 1):
                        ybase = int(model.s_cell_node_base[ey])
                        ay = int(gj - ybase)
                        dy0 = (ybase - int(gj)) + deg
                        hy = float(model.s_cell_hy[ey])
                        rho = float(model.s_cell_rho[ey])
                        D = model.s_cell_D[ey]
                        ys = slice(dy0, dy0 + p1)
                        my_r, ky_r, gy_r, gyt_r = m1[ay], k1[ay], g1[ay], g1[:, ay]
                        has_visco = bool(model.s_cell_has_visco[ey])
                        has_gy = bool(model.s_cell_has_gy[ey])
                        if is_damping and has_gy:
                            mys_r = model.s_sy_m[ey, ay]
                            kys_r = model.s_sy_k[ey, ay]
                            gys_r = model.s_sy_g[ey, ay]
                            gyts_r = model.s_sy_g[ey, :, ay]

                        for ex_arr, ax, dx0 in cell_specs:
                            xs = slice(dx0, dx0 + p1)
                            mx_r = np.broadcast_to(m1[ax], (m_len, p1))
                            kx_r = np.broadcast_to(k1[ax], (m_len, p1))
                            gx_r = np.broadcast_to(g1[ax], (m_len, p1))
                            gxt_r = np.broadcast_to(g1[:, ax], (m_len, p1))
                            if not is_damping:
                                b11, b12, b21, b22 = _solid_cell_stiffness_batch(
                                    mx_r, kx_r, gx_r, gxt_r, my_r, ky_r, gy_r, gyt_r, hx, hy, D
                                )
                                s11[:, ys, xs] += b11
                                s12[:, ys, xs] += b12
                                s21[:, ys, xs] += b21
                                s22[:, ys, xs] += b22
                            else:
                                if has_visco:
                                    b11, b12, b21, b22 = _solid_cell_stiffness_batch(
                                        mx_r,
                                        kx_r,
                                        gx_r,
                                        gxt_r,
                                        my_r,
                                        ky_r,
                                        gy_r,
                                        gyt_r,
                                        hx,
                                        hy,
                                        model.s_cell_Dv[ey],
                                    )
                                    s11[:, ys, xs] += b11
                                    s12[:, ys, xs] += b12
                                    s21[:, ys, xs] += b21
                                    s22[:, ys, xs] += b22
                                gx_mask = model.col_has_gx[ex_arr] != 0
                                if np.any(gx_mask):
                                    ex_sp = ex_arr[gx_mask]
                                    if alpha != 0.0:
                                        mm = (alpha * rho * hx * hy) * (
                                            my_r[None, :, None]
                                            * model.sx_m[ex_sp, ax, :][:, None, :]
                                        )
                                        s11[gx_mask, ys, xs] += mm
                                        s22[gx_mask, ys, xs] += mm
                                    if beta != 0.0:
                                        b11, b12, b21, b22 = _solid_cell_stiffness_batch(
                                            model.sx_m[ex_sp, ax, :],
                                            model.sx_k[ex_sp, ax, :],
                                            model.sx_g[ex_sp, ax, :],
                                            model.sx_g[ex_sp, :, ax],
                                            my_r,
                                            ky_r,
                                            gy_r,
                                            gyt_r,
                                            hx,
                                            hy,
                                            beta * D,
                                        )
                                        s11[gx_mask, ys, xs] += b11
                                        s12[gx_mask, ys, xs] += b12
                                        s21[gx_mask, ys, xs] += b21
                                        s22[gx_mask, ys, xs] += b22
                                if has_gy:
                                    if alpha != 0.0:
                                        mm = (alpha * rho * hx * hy) * (
                                            mys_r[None, :, None] * mx_r[:, None, :]
                                        )
                                        s11[:, ys, xs] += mm
                                        s22[:, ys, xs] += mm
                                    if beta != 0.0:
                                        b11, b12, b21, b22 = _solid_cell_stiffness_batch(
                                            mx_r,
                                            kx_r,
                                            gx_r,
                                            gxt_r,
                                            mys_r,
                                            kys_r,
                                            gys_r,
                                            gyts_r,
                                            hx,
                                            hy,
                                            beta * D,
                                        )
                                        s11[:, ys, xs] += b11
                                        s12[:, ys, xs] += b12
                                        s21[:, ys, xs] += b21
                                        s22[:, ys, xs] += b22
                    mass_vals = wy_j * model.wx[gi_arr]
                    row_sum_1 = (
                        np.abs(s11).sum(axis=(1, 2)) + np.abs(s12).sum(axis=(1, 2))
                    ) / mass_vals
                    row_sum_2 = (
                        np.abs(s21).sum(axis=(1, 2)) + np.abs(s22).sum(axis=(1, 2))
                    ) / mass_vals
                    best = max(best, float(np.max(row_sum_1)), float(np.max(row_sum_2)))
            if not is_damping:
                bk_s = best
            else:
                bd_s = best

    # --- Fluid Kp & Dp bounds (vectorized over x-column groups, free rows & columns!) ---
    bk_p = 0.0
    bd_p = 0.0
    if model.Ny_f > 0 and model.n_fluid_dofs > 0:
        free = model.free_p_mask
        # Pad free_p_mask with deg zeros on all sides so stencil mask lookup is a single slice!
        free_pad = np.pad(free, ((deg, deg), (deg, deg)), mode="constant", constant_values=0)
        for is_damping in (False, True):
            if is_damping and not model.fluid_has_damping:
                continue
            y_rows = _distinct_y_rows_fluid(model, include_sponge=is_damping)
            x_cols = _distinct_x_columns(model, include_sponge=is_damping)
            x_groups = _group_x_columns(x_cols, deg, nx, Nx)
            best = 0.0
            for gj in y_rows:
                ey_lo = int(model.f_cell_lo[gj])
                ey_hi = int(model.f_cell_hi[gj])
                wy_j = float(model.wy_p[gj])
                # Row-slice of padded free mask: shape (sten, Nx + 2*deg)
                f_row_band = free_pad[int(gj) : int(gj) + sten, :]
                for gi_arr, cell_specs in x_groups:
                    keep_row = free[gj, gi_arr] != 0
                    if not np.any(keep_row):
                        continue
                    gi_act = gi_arr[keep_row]
                    m_len = len(gi_act)
                    st = np.zeros((m_len, sten, sten), dtype=np.float64)
                    for ey in range(ey_lo, ey_hi + 1):
                        ybase = int(model.f_cell_node_base[ey])
                        ay = int(gj - ybase)
                        dy0 = (ybase - int(gj)) + deg
                        hy = float(model.f_cell_hy[ey])
                        inv_K = float(model.f_cell_inv_K[ey])
                        inv_rho = float(model.f_cell_inv_rho[ey])
                        hy_hx_ir = (hy / hx) * inv_rho
                        hx_hy_ir = (hx / hy) * inv_rho
                        ys = slice(dy0, dy0 + p1)
                        my_r, ky_r = m1[ay], k1[ay]
                        has_gy = bool(model.f_cell_has_gy[ey])
                        if is_damping and has_gy:
                            mys_r = model.f_sy_m[ey, ay]
                            kys_r = model.f_sy_k[ey, ay]
                        for ex_arr_full, ax, dx0 in cell_specs:
                            ex_arr = ex_arr_full[keep_row]
                            xs = slice(dx0, dx0 + p1)
                            if not is_damping:
                                st[:, ys, xs] += (
                                    hy_hx_ir * np.outer(my_r, k1[ax])
                                    + hx_hy_ir * np.outer(ky_r, m1[ax])
                                )[None, :, :]
                            else:
                                gx_mask = model.col_has_gx[ex_arr] != 0
                                if np.any(gx_mask):
                                    ex_sp = ex_arr[gx_mask]
                                    if alpha != 0.0:
                                        st[gx_mask, ys, xs] += (alpha * inv_K * hx * hy) * (
                                            my_r[None, :, None]
                                            * model.sx_m[ex_sp, ax, :][:, None, :]
                                        )
                                    if beta != 0.0:
                                        st[gx_mask, ys, xs] += (beta * hy_hx_ir) * (
                                            my_r[None, :, None]
                                            * model.sx_k[ex_sp, ax, :][:, None, :]
                                        ) + (beta * hx_hy_ir) * (
                                            ky_r[None, :, None]
                                            * model.sx_m[ex_sp, ax, :][:, None, :]
                                        )
                                if has_gy:
                                    if alpha != 0.0:
                                        st[:, ys, xs] += (alpha * inv_K * hx * hy) * np.outer(
                                            mys_r, m1[ax]
                                        )[None, :, :]
                                    if beta != 0.0:
                                        st[:, ys, xs] += (
                                            (beta * hy_hx_ir) * np.outer(mys_r, k1[ax])
                                            + (beta * hx_hy_ir) * np.outer(kys_r, m1[ax])
                                        )[None, :, :]
                        if is_damping:
                            if model.rad_left[ey] != 0.0 and gi_act[0] == 0:
                                st[0, ys, deg] += model.rad_left[ey] * hy * my_r
                            if model.rad_right[ey] != 0.0 and gi_act[-1] == Nx - 1:
                                st[-1, ys, deg] += model.rad_right[ey] * hy * my_r
                    if is_damping and model.rad_horiz[gj] != 0.0:
                        for _, ax, dx0 in cell_specs:
                            st[:, deg, dx0 : dx0 + p1] += (model.rad_horiz[gj] * hx) * m1[ax][
                                None, :
                            ]
                    # Extract exact (m_len, sten, sten) free-column mask from padded band
                    x_offsets = gi_act[:, None] + np.arange(sten)[None, :]
                    free_patches = f_row_band[:, x_offsets].transpose(1, 0, 2)
                    row_sums = (np.abs(st) * free_patches).sum(axis=(1, 2)) / (
                        wy_j * model.wx[gi_act]
                    )
                    best = max(best, float(np.max(row_sums)))
            if not is_damping:
                bk_p = best
            else:
                bd_p = best

    # --- Coupling bound g = sqrt(||C_tilde||_1 * ||C_tilde||_inf) ---
    g_coupling = 0.0
    if model.n_ifaces > 0 and model.n_solid_dofs > 0 and model.n_fluid_dofs > 0:
        norm_inf = 0.0
        norm_1 = 0.0
        inv_sx = model.inv_sqrt_wx
        # Build 1D consistent mass stencils along x once
        # For each interface row, C_tilde[i, j] = scale * inv_sx[i] * M1D[i, j] * inv_sx[j] * free[f_row, j]
        for _, s_row, f_row, _ in model.interfaces:
            scale = float(model.inv_sqrt_wy_s[s_row] * model.inv_sqrt_wy_p[f_row])
            free_row = model.free_p_mask[f_row].astype(np.float64)
            if not np.any(free_row):
                continue
            row_sums = np.zeros(Nx, dtype=np.float64)
            col_sums = np.zeros(Nx, dtype=np.float64)
            # Accumulate exact banded entries cell-by-cell into offset diagonals (-deg..+deg)
            diags = np.zeros((sten, Nx), dtype=np.float64)
            for a in range(p1):
                for b in range(p1):
                    val = hx * float(m1[a, b])
                    d_idx = (b - a) + deg
                    rows_i = np.arange(a, a + deg * nx, deg)
                    diags[d_idx, rows_i] += val
            for d_idx in range(sten):
                offset = d_idx - deg
                i_lo = max(0, -offset)
                i_hi = min(Nx, Nx - offset)
                if i_lo >= i_hi:
                    continue
                ii = np.arange(i_lo, i_hi)
                jj = ii + offset
                entries = np.abs(scale * inv_sx[ii] * diags[d_idx, ii] * inv_sx[jj]) * free_row[jj]
                row_sums[ii] += entries
                col_sums[jj] += entries
            norm_inf = max(norm_inf, float(np.max(row_sums)))
            norm_1 = max(norm_1, float(np.max(col_sums)))
        g_coupling = float(math.sqrt(norm_1 * norm_inf))

    k_max = max(bk_s, bk_p)
    d_max = max(bd_s, bd_p)
    radius = coupled_spectral_radius(k_max, d_max, g_coupling)
    dt_limit = float(RK4_STABILITY_RADIUS / radius) if radius > 0.0 else float("inf")
    return {
        "stiffness": float(k_max),
        "stiffness_solid": float(bk_s),
        "stiffness_fluid": float(bk_p),
        "damping": float(d_max),
        "damping_solid": float(bd_s),
        "damping_fluid": float(bd_p),
        "coupling": float(g_coupling),
        "radius": float(radius),
        "dt_limit": dt_limit,
    }


# ---------------------------------------------------------------------------
# Optional Tight Matrix-Free Lanczos Spectral-Norm Bound (CPU + GPU)
# ---------------------------------------------------------------------------
def _lanczos_max_eig(
    matvec: Callable[[Any], Any],
    v0: Any,
    xp: Any,
    gershgorin_cap: float,
    *,
    max_iter: int = 64,
    tol: float = 1e-6,
    safety: float = 1.01,
) -> float:
    """Symmetric Lanczos Ritz estimate of ``lambda_max(A)``, capped by ``gershgorin_cap``.

    Uses a 3-term recurrence with Ritz residual buffer ``theta_max + beta_m * |u_m|``
    multiplied by ``safety`` and clamped to ``<= gershgorin_cap``. A small residual
    only identifies a nearby eigenvalue; ``matrix_free_lanczos_bounds`` uses
    independent certified element and interface bounds directly.
    """
    if gershgorin_cap <= 0.0:
        return 0.0
    n = int(v0.size)
    if n == 0:
        return 0.0
    m_lim = min(max_iter, n)
    q_curr = v0.astype(np.float64, copy=True)
    nrm = float(xp.linalg.norm(q_curr))
    if nrm == 0.0 or not math.isfinite(nrm):
        return gershgorin_cap
    q_curr /= nrm
    q_prev = xp.zeros_like(q_curr)

    alphas: list[float] = []
    betas: list[float] = []
    beta_prev = 0.0
    best_upper = gershgorin_cap

    for k in range(m_lim):
        w = matvec(q_curr)
        if k > 0:
            w -= beta_prev * q_prev
        alpha_k = float(xp.vdot(q_curr, w).real)
        if not math.isfinite(alpha_k):
            return gershgorin_cap
        w -= alpha_k * q_curr
        beta_k = float(xp.linalg.norm(w))
        if not math.isfinite(beta_k):
            return gershgorin_cap
        alphas.append(alpha_k)
        if k > 0:
            betas.append(beta_prev)

        scale_floor = 1e-12 * gershgorin_cap
        if k >= 15 or k == m_lim - 1 or beta_k <= 1e-14 * max(scale_floor, abs(alpha_k)):
            m_now = len(alphas)
            T = np.diag(alphas)
            if m_now > 1:
                off = np.asarray(betas, dtype=np.float64)
                T += np.diag(off, 1) + np.diag(off, -1)
            eigvals, eigvecs = np.linalg.eigh(T)
            theta_max = float(max(0.0, eigvals[-1]))
            res_bound = float(beta_k * abs(eigvecs[-1, -1]))
            breakdown = beta_k <= 1e-14 * max(scale_floor, theta_max)
            if breakdown and theta_max <= scale_floor:
                # Starting vector fell into a zero invariant subspace; keep the safe Gershgorin cap.
                return gershgorin_cap
            best_upper = min(gershgorin_cap, safety * (theta_max + res_bound))
            if breakdown:
                break
            if k >= 24 and res_bound <= tol * max(scale_floor, theta_max):
                break

        q_prev = q_curr
        q_curr = w / beta_k
        beta_prev = beta_k

    return float(min(gershgorin_cap, max(0.0, best_upper)))


def _coupling_norm_bound(model: StructuredWaveModel, gershgorin_g: float) -> float:
    """Bound the interface norm without iteration, including constrained end nodes.

    For exact-GL Q1/Q2 the consistent line mass is dominated by the diagonal GLL
    mass (their difference is positive semidefinite), and for collocated GLL
    Q1-Q5 the line mass is already diagonal. Hence the symmetrically scaled line
    mass has norm one, attained on constants. Restricting pressure columns
    cannot increase it. Distinct interfaces share neither field row.
    """
    if gershgorin_g <= 0.0:
        return 0.0
    scale = max(
        (
            float(model.inv_sqrt_wy_s[s] * model.inv_sqrt_wy_p[f])
            for _, s, f, _ in model.interfaces
            if np.any(model.free_p_mask[f])
        ),
        default=0.0,
    )
    return min(gershgorin_g, scale)


def _validate_lanczos_options(max_iter: int, tol: float, safety: float) -> None:
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if isinstance(tol, (bool, np.bool_)) or not math.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    if isinstance(safety, (bool, np.bool_)) or not math.isfinite(safety) or safety < 1:
        raise ValueError("safety must be finite and >= 1")


def _element_spectral_bounds(model: StructuredWaveModel) -> tuple[float, float, float, float]:
    """Bound assembled spectra by the largest local Rayleigh quotients.

    If K_e <= k M_e,lumped for every element, summing the quadratic forms
    proves the same inequality globally, also after Dirichlet elimination.
    Only one cell per material is needed on a layered grid (at most 18 DOFs).
    Each sponge axis contributes at most alpha M_lumped + beta K. A radiation
    edge contributes its consistent line mass divided by impedance, bounded
    by the GLL line mass. The endpoint weight gives its ratio to volume mass.
    """
    ks = ds = kp = dp = 0.0
    hx = model.hx
    _, gll, *_ = _ref_1d_basis(model.degree, model.quadrature)
    lateral = int(np.any(model.col_has_gx))
    for rs in model.regions:
        if rs.is_fluid and not model.n_fluid_dofs:
            continue
        reg = rs.region
        hy = rs.hy
        w, _, B = _element_integrands(hx, hy, model.degree, quadrature=model.quadrature)
        m = hx * hy * np.outer(gll, gll).ravel()
        rows = slice(rs.cell_row_start, rs.cell_row_end)
        if rs.is_fluid:
            m /= float(reg["K"])
            B = np.stack((B[:, 0, 0::2], B[:, 1, 1::2]), axis=1)
            tensor = np.eye(2) / float(reg["rho"])
            vertical = np.any(model.f_cell_has_gy[rows])
        else:
            m = np.repeat(m * float(reg["rho"]), 2)
            tensor = _voigt_stiffness(reg)
            vertical = np.any(model.s_cell_has_gy[rows])
        scaled = B / np.sqrt(m)[None, None, :]
        stiffness = np.einsum("q,qai,ab,qbj->ij", w, scaled, tensor, scaled)
        k = float(np.linalg.eigvalsh(stiffness)[-1])
        axes = lateral + int(vertical)
        d = axes * (model.alpha_sp + model.beta_sp * k)
        if rs.is_fluid:
            side = bool(np.any(model.rad_left[rows]) or np.any(model.rad_right[rows]))
            end = bool(np.any(model.rad_horiz[rs.node_row_start : rs.node_row_end + 1]))
            d += float(reg["c_fluid"]) * (side / hx + end / hy) / gll[0]
            kp, dp = max(kp, k), max(dp, d)
        else:
            if reg.get("Cv_mat") is not None:
                visc = np.einsum("q,qai,ab,qbj->ij", w, scaled, reg["Cv_mat"], scaled)
                d += float(np.linalg.eigvalsh(visc)[-1])
            ks, ds = max(ks, k), max(ds, d)
    return ks, ds, kp, dp


def matrix_free_lanczos_bounds(
    model: StructuredWaveModel,
    *,
    cuda_executor: MatrixFreeCUDAExecutor | None = None,
    max_iter: int = 64,
    tol: float = 1e-6,
    safety: float = 1.01,
) -> dict[str, float]:
    """Certified element-level spectral bounds capped by Gershgorin.

    Computes local element spectra and an analytic interface-coupling bound,
    each capped by the row-sum Gershgorin certificate, without iterative
    Krylov matvecs. The legacy ``cuda_executor``, ``max_iter``, ``tol``, and
    ``safety`` arguments are accepted and validated for API compatibility.
    """
    del cuda_executor
    _validate_lanczos_options(max_iter, tol, safety)
    gersh = matrix_free_gershgorin_bounds(model)
    local = _element_spectral_bounds(model)
    keys = ("stiffness_solid", "damping_solid", "stiffness_fluid", "damping_fluid")
    bk_s, bd_s, bk_p, bd_p = (
        min(gersh[key], bound * (1.0 + 1e-12)) for key, bound in zip(keys, local, strict=True)
    )
    g_coupling = _coupling_norm_bound(model, gersh["coupling"])
    k_max = max(bk_s, bk_p)
    d_max = max(bd_s, bd_p)
    radius = coupled_spectral_radius(k_max, d_max, g_coupling)
    dt_limit = float(RK4_STABILITY_RADIUS / radius) if radius > 0.0 else float("inf")
    return {
        "stiffness": float(k_max),
        "stiffness_solid": float(bk_s),
        "stiffness_fluid": float(bk_p),
        "damping": float(d_max),
        "damping_solid": float(bd_s),
        "damping_fluid": float(bd_p),
        "coupling": float(g_coupling),
        "radius": float(radius),
        "dt_limit": dt_limit,
        "gershgorin_dt_limit": gersh["dt_limit"],
    }


def _batched_lanczos_max_eig(
    matvec: Callable[[Any], Any],
    v0_batch: Any,
    cp: Any,
    gersh_caps: list[float],
    *,
    max_iter: int = 64,
    tol: float = 1e-6,
    safety: float = 1.01,
) -> list[float]:
    """Vectorized GPU symmetric Lanczos upper bound for ``B`` models simultaneously."""
    B = int(v0_batch.shape[0])
    n = int(v0_batch.shape[1]) if v0_batch.ndim >= 2 else 0
    best_upper = [float(c) for c in gersh_caps]
    if B == 0 or n == 0 or all(c <= 0.0 for c in gersh_caps):
        return [0.0 if c <= 0.0 else float(c) for c in gersh_caps]

    m_lim = min(max_iter, n)
    q_curr = v0_batch.astype(cp.float64, copy=True)
    nrms = cp.asnumpy(cp.linalg.norm(q_curr, axis=1))
    done = [False] * B
    for b in range(B):
        if gersh_caps[b] <= 0.0:
            best_upper[b] = 0.0
            done[b] = True
        elif nrms[b] == 0.0 or not math.isfinite(float(nrms[b])):
            done[b] = True
    if all(done):
        return best_upper

    done_init = np.asarray(done, dtype=bool)
    safe_nrm = np.where((nrms > 0.0) & np.isfinite(nrms) & (~done_init), nrms, 1.0)
    q_curr = cp.where(
        cp.asarray(done_init)[:, None],
        0.0,
        q_curr / cp.asarray(safe_nrm, dtype=cp.float64)[:, None],
    )
    q_prev = cp.zeros_like(q_curr)

    alphas_all: list[list[float]] = [[] for _ in range(B)]
    betas_all: list[list[float]] = [[] for _ in range(B)]
    beta_prev = np.zeros(B, dtype=np.float64)

    for k in range(m_lim):
        w = matvec(q_curr)
        if k > 0:
            w -= cp.asarray(beta_prev, dtype=cp.float64)[:, None] * q_prev
        alpha_k_h = cp.asnumpy(cp.sum(q_curr * w, axis=1))
        w -= (
            cp.asarray(np.where(np.isfinite(alpha_k_h), alpha_k_h, 0.0), dtype=cp.float64)[:, None]
            * q_curr
        )
        beta_k_h = cp.asnumpy(cp.linalg.norm(w, axis=1))

        for b in range(B):
            if done[b]:
                continue
            ak = float(alpha_k_h[b])
            bk = float(beta_k_h[b])
            if not (math.isfinite(ak) and math.isfinite(bk)):
                best_upper[b] = float(gersh_caps[b])
                done[b] = True
                continue
            alphas_all[b].append(ak)
            if k > 0:
                betas_all[b].append(float(beta_prev[b]))

            scale_floor = 1e-12 * float(gersh_caps[b])
            if k >= 15 or k == m_lim - 1 or bk <= 1e-14 * max(scale_floor, abs(ak)):
                al = alphas_all[b]
                m_now = len(al)
                T = np.diag(al)
                if m_now > 1:
                    off = np.asarray(betas_all[b], dtype=np.float64)
                    T += np.diag(off, 1) + np.diag(off, -1)
                eigvals, eigvecs = np.linalg.eigh(T)
                theta_max = float(max(0.0, eigvals[-1]))
                res_bound = float(bk * abs(eigvecs[-1, -1]))
                breakdown = bk <= 1e-14 * max(scale_floor, theta_max)
                if breakdown and theta_max <= scale_floor:
                    best_upper[b] = float(gersh_caps[b])
                    done[b] = True
                else:
                    best_upper[b] = min(float(gersh_caps[b]), safety * (theta_max + res_bound))
                    if breakdown or (k >= 24 and res_bound <= tol * max(scale_floor, theta_max)):
                        done[b] = True

        if all(done):
            break

        done_arr = np.asarray(done, dtype=bool)
        safe_beta = np.where((beta_k_h > 0.0) & np.isfinite(beta_k_h) & (~done_arr), beta_k_h, 1.0)
        q_prev = q_curr
        q_curr = cp.where(
            cp.asarray(done_arr)[:, None],
            0.0,
            w / cp.asarray(safe_beta, dtype=cp.float64)[:, None],
        )
        beta_prev = np.where(done_arr, 0.0, beta_k_h)

    return [float(min(gersh_caps[b], max(0.0, best_upper[b]))) for b in range(B)]
