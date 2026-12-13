"""Certified Gershgorin, matrix-free Lanczos, and Jury central-difference stability bounds."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from wavesimfem.matrix_free.model import (
    StructuredWaveModel,
    _apply_1d_mass_x,
    _apply_fluid_phys_op,
    _apply_solid_phys_op,
    _ref_1d_basis,
)
from wavesimfem.numerics import RK4_STABILITY_RADIUS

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
    # 4. Q2 midpoints: gi % deg == 1 (touch 1 x-cell)
    if deg == 2:
        g_mid = x_cols[mid_mask & ((x_cols % deg) != 0)]
        if len(g_mid):
            ex_m = (g_mid // deg).astype(np.intp)
            groups.append((g_mid, [(ex_m, 1, deg - 1)]))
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
    # Ensure at least one interior vertex and one interior midpoint (Q2)
    mid = Nx // 2
    vtx = mid - (mid % deg)
    if 0 <= vtx < Nx:
        cols.add(vtx)
    if deg == 2 and vtx + 1 < Nx:
        cols.add(vtx + 1)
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
        if deg == 2 and vtx + 1 <= r1:
            rows.add(vtx + 1)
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
        if deg == 2 and vtx + 1 <= r1:
            rows.add(vtx + 1)
    if include_sponge:
        for ey in np.flatnonzero(model.f_cell_has_gy):
            base = int(model.f_cell_node_base[ey])
            for a in range(deg + 1):
                rows.add(base + a)
    for gj in np.flatnonzero(model.rad_horiz != 0.0):
        rows.add(int(gj))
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
    _, _, m1, k1, g1 = _ref_1d_basis(deg)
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
    if g_coupling == 0.0:
        # Uncoupled formula (Proposition 1: max(sqrt(B_K), B_D))
        radius = max(math.sqrt(k_max), d_max)
    else:
        radius = 0.5 * (d_max + g_coupling + math.hypot(d_max + g_coupling, 2.0 * math.sqrt(k_max)))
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
    """Symmetric Lanczos upper estimate of ``lambda_max(A)``, capped by ``gershgorin_cap``.

    Uses a 3-term recurrence with Ritz residual error bound ``theta_max + beta_m * |u_m|``
    multiplied by ``safety`` and clamped to ``<= gershgorin_cap``.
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


def _exact_1d_coupling_spectral_norm(model: StructuredWaveModel, gershgorin_g: float) -> float:
    """Tight spectral norm ``||M_{s,L}^{-1/2} C M_{p,L}^{-1/2}||_2`` via 1D Lanczos on ``C^T C``."""
    if model.n_ifaces == 0 or gershgorin_g <= 0.0:
        return 0.0
    deg, nx, Nx, hx = model.degree, model.nx, model.Nx, model.hx
    inv_sx = model.inv_sqrt_wx
    rng = np.random.default_rng(20250103)
    base_v = rng.standard_normal(Nx) + 0.5 * ((-1.0) ** np.arange(Nx))
    best_sigma = 0.0
    for _, s_row, f_row, _ in model.interfaces:
        scale = float(model.inv_sqrt_wy_s[s_row] * model.inv_sqrt_wy_p[f_row])
        free_row = model.free_p_mask[f_row].astype(np.float64)
        if not np.any(free_row):
            continue
        v0 = base_v * free_row
        if not np.any(v0 != 0.0):
            continue

        def _ctc(x: np.ndarray, sc: float = scale, fr: np.ndarray = free_row) -> np.ndarray:
            y = sc * inv_sx * _apply_1d_mass_x((x * fr) * inv_sx, deg, nx, hx)
            z = sc * fr * inv_sx * _apply_1d_mass_x(y * inv_sx, deg, nx, hx)
            return z

        lam = _lanczos_max_eig(_ctc, v0, np, gershgorin_g * gershgorin_g, max_iter=40, safety=1.005)
        best_sigma = max(best_sigma, math.sqrt(max(0.0, lam)))
    return float(min(gershgorin_g, best_sigma))


def matrix_free_lanczos_bounds(
    model: StructuredWaveModel,
    *,
    cuda_executor: MatrixFreeCUDAExecutor | None = None,
    max_iter: int = 64,
    tol: float = 1e-6,
    safety: float = 1.01,
) -> dict[str, float]:
    """Tight matrix-free symmetric Lanczos spectral estimates capped by Gershgorin.

    Runs on GPU via ``cuda_executor`` when provided, otherwise on CPU in pure NumPy.
    Uses a safety-buffered Ritz residual estimate capped at the certified Gershgorin
    bound and plugs into the half-disk stability formula.
    """
    gersh = matrix_free_gershgorin_bounds(model)
    rng = np.random.default_rng(20250101)

    def _init_vec_2d(ny: int, nx_nodes: int) -> np.ndarray:
        # Mix pseudorandom + checkerboard high-frequency modes across every slab/row
        y_alt = (-1.0) ** np.arange(ny, dtype=np.float64)[:, None]
        x_alt = (-1.0) ** np.arange(nx_nodes, dtype=np.float64)[None, :]
        return rng.standard_normal((ny, nx_nodes)) + 0.5 * (y_alt * x_alt)

    # Solid stiffness & damping bounds
    bk_s = 0.0
    bd_s = 0.0
    if model.Ny_s > 0:
        v0_s = np.stack(
            [_init_vec_2d(model.Ny_s, model.Nx), _init_vec_2d(model.Ny_s, model.Nx)], axis=0
        )
        if cuda_executor is not None:
            import cupy as cp

            is_fp32 = cuda_executor.dtype == np.dtype(np.float32)
            tol_gpu = max(tol, 1e-4) if is_fp32 else tol

            def _gpu_solid_mv(x: Any, *, mode: int) -> Any:
                y = cuda_executor._scaled_solid_matvec(x, mode=mode)
                return y.astype(cp.float64, copy=False) if is_fp32 else y

            with cuda_executor.device_context():
                v0_dev = cp.asarray(v0_s.ravel(), dtype=cp.float64)
                bk_s = _lanczos_max_eig(
                    lambda x: _gpu_solid_mv(x, mode=0),
                    v0_dev,
                    cp,
                    gersh["stiffness_solid"],
                    max_iter=max_iter,
                    tol=tol_gpu,
                    safety=safety,
                )
                if model.solid_has_damping and gersh["damping_solid"] > 0.0:
                    bd_s = _lanczos_max_eig(
                        lambda x: _gpu_solid_mv(x, mode=1),
                        v0_dev,
                        cp,
                        gersh["damping_solid"],
                        max_iter=max_iter,
                        tol=tol_gpu,
                        safety=safety,
                    )
        else:
            inv_s = model.inv_sqrt_wy_s[:, None] * model.inv_sqrt_wx[None, :]

            def _solid_mv(x_flat: np.ndarray, *, damp: bool) -> np.ndarray:
                x = x_flat.reshape(2, model.Ny_s, model.Nx)
                r1, r2 = _apply_solid_phys_op(
                    model, x[0] * inv_s, x[1] * inv_s, include_k=not damp, include_d=damp
                )
                return np.concatenate([(r1 * inv_s).ravel(), (r2 * inv_s).ravel()])

            bk_s = _lanczos_max_eig(
                lambda x: _solid_mv(x, damp=False),
                v0_s.ravel(),
                np,
                gersh["stiffness_solid"],
                max_iter=max_iter,
                tol=tol,
                safety=safety,
            )
            if model.solid_has_damping and gersh["damping_solid"] > 0.0:
                bd_s = _lanczos_max_eig(
                    lambda x: _solid_mv(x, damp=True),
                    v0_s.ravel(),
                    np,
                    gersh["damping_solid"],
                    max_iter=max_iter,
                    tol=tol,
                    safety=safety,
                )

    # Fluid stiffness & damping bounds
    bk_p = 0.0
    bd_p = 0.0
    if model.Ny_f > 0 and model.n_fluid_dofs > 0:
        free_f = model.free_p_mask.astype(np.float64)
        v0_f = _init_vec_2d(model.Ny_f, model.Nx) * free_f
        if cuda_executor is not None:
            import cupy as cp

            is_fp32 = cuda_executor.dtype == np.dtype(np.float32)
            tol_gpu = max(tol, 1e-4) if is_fp32 else tol

            def _gpu_fluid_mv(x: Any, *, mode: int) -> Any:
                y = cuda_executor._scaled_fluid_matvec(x, mode=mode)
                return y.astype(cp.float64, copy=False) if is_fp32 else y

            with cuda_executor.device_context():
                v0_dev = cp.asarray(v0_f.ravel(), dtype=cp.float64)
                bk_p = _lanczos_max_eig(
                    lambda x: _gpu_fluid_mv(x, mode=0),
                    v0_dev,
                    cp,
                    gersh["stiffness_fluid"],
                    max_iter=max_iter,
                    tol=tol_gpu,
                    safety=safety,
                )
                if model.fluid_has_damping and gersh["damping_fluid"] > 0.0:
                    bd_p = _lanczos_max_eig(
                        lambda x: _gpu_fluid_mv(x, mode=1),
                        v0_dev,
                        cp,
                        gersh["damping_fluid"],
                        max_iter=max_iter,
                        tol=tol_gpu,
                        safety=safety,
                    )
        else:
            inv_p = model.inv_sqrt_wy_p[:, None] * model.inv_sqrt_wx[None, :]

            def _fluid_mv(x_flat: np.ndarray, *, damp: bool) -> np.ndarray:
                x = x_flat.reshape(model.Ny_f, model.Nx) * free_f
                r = _apply_fluid_phys_op(model, x * inv_p, include_k=not damp, include_d=damp)
                return ((r * free_f) * inv_p).ravel()

            bk_p = _lanczos_max_eig(
                lambda x: _fluid_mv(x, damp=False),
                v0_f.ravel(),
                np,
                gersh["stiffness_fluid"],
                max_iter=max_iter,
                tol=tol,
                safety=safety,
            )
            if model.fluid_has_damping and gersh["damping_fluid"] > 0.0:
                bd_p = _lanczos_max_eig(
                    lambda x: _fluid_mv(x, damp=True),
                    v0_f.ravel(),
                    np,
                    gersh["damping_fluid"],
                    max_iter=max_iter,
                    tol=tol,
                    safety=safety,
                )

    g_coupling = _exact_1d_coupling_spectral_norm(model, gersh["coupling"])
    k_max = max(bk_s, bk_p)
    d_max = max(bd_s, bd_p)
    if g_coupling == 0.0:
        radius = max(math.sqrt(k_max), d_max)
    else:
        radius = 0.5 * (d_max + g_coupling + math.hypot(d_max + g_coupling, 2.0 * math.sqrt(k_max)))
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
