"""Pure-NumPy 2D reference 1D Lagrange basis and physical-coordinate matrix-free operators.

Extracted from :mod:`wavesimfem.matrix_free.model` to keep module sizes bounded
while preserving identical numerical behavior and re-exports.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from wavesimfem.materials import _gll_1d, resolve_quadrature

if TYPE_CHECKING:
    from wavesimfem.matrix_free.model import StructuredWaveModel

__all__ = [
    "_apply_1d_mass_x",
    "_apply_1d_mass_y_slab",
    "_apply_fluid_phys_op",
    "_apply_solid_phys_op",
    "_fluid_cells_contract",
    "_mass_cells_contract",
    "_ref_1d_basis",
    "_scatter_slab_cells",
    "_solid_cells_contract",
]


# ---------------------------------------------------------------------------
# Reference 1D Lagrange Basis (Exact GL for Q1/Q2, Collocated GLL for Q1-Q5)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=16)
def _ref_1d_basis(
    degree: int, quadrature: str = "exact"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(nodes, gll_w, M1, K1, G1)`` on ``[0, 1]`` for Q1-Q5.

    ``M1[a, b] = int L_a L_b``, ``K1[a, b] = int L_a' L_b'``,
    ``G1[a, b] = int L_a L_b'`` (test ``a``, trial ``b``).
    For ``quadrature='gll'``, ``M1 = diag(gll_w)`` while ``K1`` and ``G1`` are
    evaluated with collocated GLL weights and differentiation matrix ``D1``.
    """
    quad = resolve_quadrature(degree, quadrature)
    if quad == "gll":
        nodes, gll_w, d1 = _gll_1d(degree)
        nodes = np.array(nodes, dtype=np.float64, copy=True)
        gll_w = np.array(gll_w, dtype=np.float64, copy=True)
        m1 = np.diag(gll_w)
        k1 = (d1.T * gll_w) @ d1
        g1 = gll_w[:, None] * d1
    elif degree == 1:
        nodes = np.array([0.0, 1.0], dtype=np.float64)
        gll_w = np.array([0.5, 0.5], dtype=np.float64)
        m1 = np.array([[1.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 1.0 / 3.0]], dtype=np.float64)
        k1 = np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.float64)
        g1 = np.array([[-0.5, 0.5], [-0.5, 0.5]], dtype=np.float64)
    elif degree == 2:
        nodes = np.array([0.0, 0.5, 1.0], dtype=np.float64)
        gll_w = np.array([1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0], dtype=np.float64)
        m1 = (
            np.array(
                [[4.0, 2.0, -1.0], [2.0, 16.0, 2.0], [-1.0, 2.0, 4.0]],
                dtype=np.float64,
            )
            / 30.0
        )
        k1 = (
            np.array(
                [[7.0, -8.0, 1.0], [-8.0, 16.0, -8.0], [1.0, -8.0, 7.0]],
                dtype=np.float64,
            )
            / 3.0
        )
        g1 = (
            np.array(
                [[-3.0, 4.0, -1.0], [-4.0, 0.0, 4.0], [1.0, -4.0, 3.0]],
                dtype=np.float64,
            )
            / 6.0
        )
    else:
        raise ValueError(f"Exact Gauss-Legendre basis supports Q1 and Q2 only, got degree={degree}")
    for arr in (nodes, gll_w, m1, k1, g1):
        arr.setflags(write=False)
    return nodes, gll_w, m1, k1, g1


# ---------------------------------------------------------------------------
# Physical-Coordinate Matrix-Free Operator Primitives (used for lifting + CPU)
# ---------------------------------------------------------------------------
def _solid_cells_contract(
    u1_c: np.ndarray,
    u2_c: np.ndarray,
    mx: np.ndarray,
    kx: np.ndarray,
    gx: np.ndarray,
    my: np.ndarray,
    ky: np.ndarray,
    gy: np.ndarray,
    hx: float,
    hy: np.ndarray,
    D: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Contract ``(ny, nx, P1, P1)`` displacement/velocity cells into ``(ny, nx, P1, P1)`` residuals.

    Uses direct batched BLAS ``@`` matmul (zero ``np.einsum`` parsing overhead):
    ``mx, kx, gx`` have shape ``(P1, P1)`` or ``(nx, P1, P1)`` (``gx[a, b] = int L_a L_b'``),
    ``my, ky, gy`` have shape ``(P1, P1)`` or ``(ny, P1, P1)``,
    ``hy`` has shape ``(ny,)``, and ``D`` has shape ``(ny, 6)``.
    """
    if mx.ndim == 2:
        mx_t, kx_t, gx_t, gxt_t = mx.T, kx.T, gx.T, gx
    else:
        mx_t = mx.swapaxes(-1, -2)
        kx_t = kx.swapaxes(-1, -2)
        gx_t = gx.swapaxes(-1, -2)
        gxt_t = gx

    xm1 = u1_c @ mx_t
    xk1 = u1_c @ kx_t
    xg1 = u1_c @ gx_t
    xgt1 = u1_c @ gxt_t
    xm2 = u2_c @ mx_t
    xk2 = u2_c @ kx_t
    xg2 = u2_c @ gx_t
    xgt2 = u2_c @ gxt_t

    if my.ndim == 2:
        my_l, ky_l, gy_l, gyt_l = my, ky, gy, gy.T
    else:
        my_l = my[:, None]
        ky_l = ky[:, None]
        gy_l = gy[:, None]
        gyt_l = gy.swapaxes(-1, -2)[:, None]

    km1 = my_l @ xk1
    mk1 = ky_l @ xm1
    gtg1 = gy_l @ xgt1
    ggt1 = gyt_l @ xg1
    km2 = my_l @ xk2
    mk2 = ky_l @ xm2
    gtg2 = gy_l @ xgt2
    ggt2 = gyt_l @ xg2

    hy_hx = (hy / hx)[:, None, None, None]
    hx_hy = (hx / hy)[:, None, None, None]
    km1 *= hy_hx
    mk1 *= hx_hy
    km2 *= hy_hx
    mk2 *= hx_hy

    D11 = D[:, 0, None, None, None]
    D12 = D[:, 1, None, None, None]
    D16 = D[:, 2, None, None, None]
    D22 = D[:, 3, None, None, None]
    D26 = D[:, 4, None, None, None]
    D66 = D[:, 5, None, None, None]

    r1 = D11 * km1 + D66 * mk1 + D12 * gtg2 + D66 * ggt2
    r2 = D66 * km2 + D22 * mk2 + D12 * ggt1 + D66 * gtg1
    if np.any(D[:, 2] != 0.0) or np.any(D[:, 4] != 0.0):
        r1 = r1 + D16 * (gtg1 + ggt1 + km2) + D26 * mk2
        r2 = r2 + D16 * km1 + D26 * (mk1 + gtg2 + ggt2)
    return r1, r2


def _fluid_cells_contract(
    p_c: np.ndarray,
    mx: np.ndarray,
    kx: np.ndarray,
    my: np.ndarray,
    ky: np.ndarray,
    hx: float,
    hy: np.ndarray,
    inv_rho: np.ndarray,
) -> np.ndarray:
    """Contract ``(ny, nx, P1, P1)`` fluid cells into ``(ny, nx, P1, P1)`` stiffness residuals."""
    mx_t = mx.T if mx.ndim == 2 else mx.swapaxes(-1, -2)
    kx_t = kx.T if kx.ndim == 2 else kx.swapaxes(-1, -2)
    xm = p_c @ mx_t
    xk = p_c @ kx_t

    my_l = my if my.ndim == 2 else my[:, None]
    ky_l = ky if ky.ndim == 2 else ky[:, None]
    km = my_l @ xk
    mk = ky_l @ xm

    hy_hx_ir = ((hy / hx) * inv_rho)[:, None, None, None]
    hx_hy_ir = ((hx / hy) * inv_rho)[:, None, None, None]
    out: np.ndarray = hy_hx_ir * km + hx_hy_ir * mk
    return out


def _mass_cells_contract(
    f_c: np.ndarray,
    mx: np.ndarray,
    my: np.ndarray,
    coeff: np.ndarray,
) -> np.ndarray:
    """Contract ``(ny, nx, P1, P1)`` mass term ``coeff[ey] * (my kron mx) f``."""
    mx_t = mx.T if mx.ndim == 2 else mx.swapaxes(-1, -2)
    my_l = my if my.ndim == 2 else my[:, None]
    mm = my_l @ (f_c @ mx_t)
    out: np.ndarray = coeff[:, None, None, None] * mm
    return out


def _scatter_slab_cells(
    out_slab: np.ndarray,
    cell_res: np.ndarray,
    degree: int,
    ny_slab: int,
    nx: int,
) -> None:
    """Accumulate ``(ny_slab, nx, P1, P1)`` cell residuals into ``out_slab`` without atomics."""
    p1 = degree + 1
    y_span = degree * ny_slab
    x_span = degree * nx
    for ay in range(p1):
        for ax in range(p1):
            out_slab[ay : ay + y_span : degree, ax : ax + x_span : degree] += cell_res[:, :, ay, ax]


def _apply_1d_mass_x(
    vec: np.ndarray, degree: int, nx: int, hx: float, *, quadrature: str = "exact"
) -> np.ndarray:
    """Apply 1D mass matrix ``hx * M_1D`` to a length-``Nx`` row vector."""
    _, _, m1, _, _ = _ref_1d_basis(degree, quadrature)
    p1 = degree + 1
    cells = sliding_window_view(vec, p1)[::degree]  # (nx, P1)
    res = hx * (cells @ m1.T)
    out = np.zeros_like(vec)
    span = degree * nx
    for a in range(p1):
        out[a : a + span : degree] += res[:, a]
    return out


def _apply_1d_mass_y_slab(
    col: np.ndarray, weights: np.ndarray, degree: int, ny_slab: int, *, quadrature: str = "exact"
) -> np.ndarray:
    """Apply weighted 1D mass along a slab column ``weights[ey] * M_1D``."""
    _, _, m1, _, _ = _ref_1d_basis(degree, quadrature)
    p1 = degree + 1
    cells = sliding_window_view(col, p1)[::degree]  # (ny_slab, P1)
    res = weights[:, None] * (cells @ m1.T)
    out = np.zeros_like(col)
    span = degree * ny_slab
    for a in range(p1):
        out[a : a + span : degree] += res[:, a]
    return out


def _apply_fluid_phys_op(
    model: StructuredWaveModel,
    field: np.ndarray,
    *,
    include_k: bool,
    include_d: bool,
) -> np.ndarray:
    """Apply physical-coordinate ``K_p`` and/or ``D_p`` (including sponges & radiation) to ``field``."""
    deg = model.degree
    quad = model.quadrature
    p1 = deg + 1
    nx = model.nx
    hx = model.hx
    _, _, m1, k1, _ = _ref_1d_basis(deg, quad)
    out = np.zeros_like(field)
    if model.Ny_f == 0:
        return out

    has_gx = bool(np.any(model.col_has_gx))
    gx_cols = np.flatnonzero(model.col_has_gx) if has_gx else np.empty(0, dtype=np.intp)
    alpha, beta = model.alpha_sp, model.beta_sp

    for slab in model.fluid_slabs:
        c0, c1 = slab.cell_row_start, slab.cell_row_end
        r0, r1 = slab.node_row_start, slab.node_row_end + 1
        ny_s = c1 - c0
        f_slab = field[r0:r1, :]
        o_slab = out[r0:r1, :]
        hy = model.f_cell_hy[c0:c1]
        inv_K = model.f_cell_inv_K[c0:c1]
        inv_rho = model.f_cell_inv_rho[c0:c1]
        cells = sliding_window_view(f_slab, (p1, p1))[::deg, ::deg]  # (ny_s, nx, P1, P1)

        if include_k:
            rk = _fluid_cells_contract(cells, m1, k1, m1, k1, hx, hy, inv_rho)
            _scatter_slab_cells(o_slab, rk, deg, ny_s, nx)

        if include_d:
            # Lateral sponge columns only (sparse subset of nx!)
            if has_gx and (alpha != 0.0 or beta != 0.0):
                sub_c = cells[:, gx_cols, :, :]
                sm_x = model.sx_m[gx_cols]
                sk_x = model.sx_k[gx_cols]
                rd_x = np.zeros_like(sub_c)
                if alpha != 0.0:
                    rd_x += _mass_cells_contract(sub_c, sm_x, m1, alpha * inv_K * hx * hy)
                if beta != 0.0:
                    rd_x += _fluid_cells_contract(sub_c, sm_x, sk_x, m1, k1, hx, hy, beta * inv_rho)
                for ay in range(p1):
                    y_slice = slice(ay, ay + deg * ny_s, deg)
                    for ax in range(p1):
                        o_slab[y_slice, gx_cols * deg + ax] += rd_x[:, :, ay, ax]

            # Vertical sponge rows only
            gy_local = np.flatnonzero(model.f_cell_has_gy[c0:c1])
            if len(gy_local) > 0 and (alpha != 0.0 or beta != 0.0):
                gy_global = c0 + gy_local
                sub_c = cells[gy_local, :, :, :]
                sm_y = model.f_sy_m[gy_global]
                sk_y = model.f_sy_k[gy_global]
                hy_sub = hy[gy_local]
                inv_K_sub = inv_K[gy_local]
                inv_rho_sub = inv_rho[gy_local]
                rd_y = np.zeros_like(sub_c)
                if alpha != 0.0:
                    rd_y += _mass_cells_contract(sub_c, m1, sm_y, alpha * inv_K_sub * hx * hy_sub)
                if beta != 0.0:
                    rd_y += _fluid_cells_contract(
                        sub_c, m1, k1, sm_y, sk_y, hx, hy_sub, beta * inv_rho_sub
                    )
                for ay in range(p1):
                    rows = gy_local * deg + ay
                    for ax in range(p1):
                        o_slab[rows, ax : ax + deg * nx : deg] += rd_y[:, :, ay, ax]

            # Vertical radiation BCs on left/right edges of this slab
            rl = model.rad_left[c0:c1]
            if np.any(rl != 0.0):
                o_slab[:, 0] += _apply_1d_mass_y_slab(
                    f_slab[:, 0], rl * hy, deg, ny_s, quadrature=quad
                )
            rr = model.rad_right[c0:c1]
            if np.any(rr != 0.0):
                o_slab[:, -1] += _apply_1d_mass_y_slab(
                    f_slab[:, -1], rr * hy, deg, ny_s, quadrature=quad
                )

    if include_d:
        for gj in np.flatnonzero(model.rad_horiz != 0.0):
            out[gj, :] += model.rad_horiz[gj] * _apply_1d_mass_x(
                field[gj, :], deg, nx, hx, quadrature=quad
            )

    return out


def _apply_solid_phys_op(
    model: StructuredWaveModel,
    u1: np.ndarray,
    u2: np.ndarray,
    *,
    include_k: bool,
    include_d: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply physical-coordinate ``K_s`` and/or ``D_s`` (visco + sponges) to ``(u1, u2)``."""
    deg = model.degree
    quad = model.quadrature
    p1 = deg + 1
    nx = model.nx
    hx = model.hx
    _, _, m1, k1, g1 = _ref_1d_basis(deg, quad)
    r1_out = np.zeros_like(u1)
    r2_out = np.zeros_like(u2)
    if model.Ny_s == 0:
        return r1_out, r2_out

    has_gx = bool(np.any(model.col_has_gx))
    gx_cols = np.flatnonzero(model.col_has_gx) if has_gx else np.empty(0, dtype=np.intp)
    alpha, beta = model.alpha_sp, model.beta_sp

    for slab in model.solid_slabs:
        c0, c1 = slab.cell_row_start, slab.cell_row_end
        r0, r1 = slab.node_row_start, slab.node_row_end + 1
        ny_s = c1 - c0
        u1_slab = u1[r0:r1, :]
        u2_slab = u2[r0:r1, :]
        o1_slab = r1_out[r0:r1, :]
        o2_slab = r2_out[r0:r1, :]
        hy = model.s_cell_hy[c0:c1]
        rho = model.s_cell_rho[c0:c1]
        D = model.s_cell_D[c0:c1]
        c1_arr = sliding_window_view(u1_slab, (p1, p1))[::deg, ::deg]
        c2_arr = sliding_window_view(u2_slab, (p1, p1))[::deg, ::deg]

        if include_k:
            rk1, rk2 = _solid_cells_contract(c1_arr, c2_arr, m1, k1, g1, m1, k1, g1, hx, hy, D)
            _scatter_slab_cells(o1_slab, rk1, deg, ny_s, nx)
            _scatter_slab_cells(o2_slab, rk2, deg, ny_s, nx)

        if include_d:
            # Viscoelasticity
            v_local = np.flatnonzero(model.s_cell_has_visco[c0:c1])
            if len(v_local) > 0:
                v_global = c0 + v_local
                rv1, rv2 = _solid_cells_contract(
                    c1_arr[v_local],
                    c2_arr[v_local],
                    m1,
                    k1,
                    g1,
                    m1,
                    k1,
                    g1,
                    hx,
                    hy[v_local],
                    model.s_cell_Dv[v_global],
                )
                for ay in range(p1):
                    rows = v_local * deg + ay
                    for ax in range(p1):
                        o1_slab[rows, ax : ax + deg * nx : deg] += rv1[:, :, ay, ax]
                        o2_slab[rows, ax : ax + deg * nx : deg] += rv2[:, :, ay, ax]

            # Lateral sponge
            if has_gx and (alpha != 0.0 or beta != 0.0):
                sub1 = c1_arr[:, gx_cols, :, :]
                sub2 = c2_arr[:, gx_cols, :, :]
                sm_x = model.sx_m[gx_cols]
                sk_x = model.sx_k[gx_cols]
                sg_x = model.sx_g[gx_cols]
                rd1 = np.zeros_like(sub1)
                rd2 = np.zeros_like(sub2)
                if alpha != 0.0:
                    coeff = alpha * rho * hx * hy
                    rd1 += _mass_cells_contract(sub1, sm_x, m1, coeff)
                    rd2 += _mass_cells_contract(sub2, sm_x, m1, coeff)
                if beta != 0.0:
                    b1, b2 = _solid_cells_contract(
                        sub1, sub2, sm_x, sk_x, sg_x, m1, k1, g1, hx, hy, beta * D
                    )
                    rd1 += b1
                    rd2 += b2
                for ay in range(p1):
                    y_slice = slice(ay, ay + deg * ny_s, deg)
                    for ax in range(p1):
                        o1_slab[y_slice, gx_cols * deg + ax] += rd1[:, :, ay, ax]
                        o2_slab[y_slice, gx_cols * deg + ax] += rd2[:, :, ay, ax]

            # Vertical sponge
            gy_local = np.flatnonzero(model.s_cell_has_gy[c0:c1])
            if len(gy_local) > 0 and (alpha != 0.0 or beta != 0.0):
                gy_global = c0 + gy_local
                sub1 = c1_arr[gy_local]
                sub2 = c2_arr[gy_local]
                sm_y = model.s_sy_m[gy_global]
                sk_y = model.s_sy_k[gy_global]
                sg_y = model.s_sy_g[gy_global]
                hy_sub = hy[gy_local]
                rho_sub = rho[gy_local]
                D_sub = D[gy_local]
                rd1 = np.zeros_like(sub1)
                rd2 = np.zeros_like(sub2)
                if alpha != 0.0:
                    coeff = alpha * rho_sub * hx * hy_sub
                    rd1 += _mass_cells_contract(sub1, m1, sm_y, coeff)
                    rd2 += _mass_cells_contract(sub2, m1, sm_y, coeff)
                if beta != 0.0:
                    b1, b2 = _solid_cells_contract(
                        sub1, sub2, m1, k1, g1, sm_y, sk_y, sg_y, hx, hy_sub, beta * D_sub
                    )
                    rd1 += b1
                    rd2 += b2
                for ay in range(p1):
                    rows = gy_local * deg + ay
                    for ax in range(p1):
                        o1_slab[rows, ax : ax + deg * nx : deg] += rd1[:, :, ay, ax]
                        o2_slab[rows, ax : ax + deg * nx : deg] += rd2[:, :, ay, ax]

    return r1_out, r2_out
