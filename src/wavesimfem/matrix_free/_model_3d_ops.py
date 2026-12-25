"""Pure-NumPy 3D collocated GLL operators, coordinate helpers, and load integrators.

Extracted from :mod:`wavesimfem.matrix_free.model_3d` to keep module sizes bounded
while preserving identical numerical behavior and re-exports.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from wavesimfem.constitutive_3d import lame_voigt_3d, matrix_to_voigt21
from wavesimfem.materials import _gll_1d
from wavesimfem.matrix_free.model import _eval_lagrange_1d

if TYPE_CHECKING:
    from wavesimfem.matrix_free.model_3d import StructuredWaveModel3D

__all__ = [
    "_accum_voigt21",
    "_apply_fluid_phys_op_3d",
    "_apply_solid_phys_op_3d",
    "_build_1d_gaussian_load_nonuniform",
    "_build_2d_piston_load",
    "_cell_gll_coords_1d",
    "_gather_cell_axis_indices",
    "_voigt21",
    "node_coordinates_3d",
]


def _voigt21(region: Mapping[str, Any]) -> np.ndarray:
    if "C_mat" in region:
        return matrix_to_voigt21(np.asarray(region["C_mat"], dtype=np.float64))
    return matrix_to_voigt21(lame_voigt_3d(float(region["lmbda"]), float(region["mu"])))


def _cell_gll_coords_1d(
    degree: int,
    n_cells: int,
    h: float,
    *,
    start: float = 0.0,
    periodic: bool = False,
    e0: int = 0,
) -> np.ndarray:
    """1D physical GLL node coordinates for uniform cells ``[e0, e0 + n_cells)``."""
    gll_x, _, _ = _gll_1d(degree)
    n_nodes = degree * n_cells if periodic else degree * n_cells + 1
    coords = np.empty(n_nodes, dtype=np.float64)
    for e in range(n_cells):
        base = e * degree
        eg = e0 + e
        for a in range(degree):
            coords[base + a] = start + (eg + gll_x[a]) * h
    if not periodic:
        coords[-1] = start + (e0 + n_cells) * h
    return coords


def node_coordinates_3d(
    model: StructuredWaveModel3D,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return 1D coordinate vectors ``(x_coords, y_solid, y_fluid, z_coords)`` for a 3D model."""
    gll_x, _, _ = _gll_1d(model.degree)
    deg = model.degree
    x_coords = _cell_gll_coords_1d(deg, model.nx, model.hx, periodic=model.periodic_x)
    z_coords = _cell_gll_coords_1d(deg, model.nz, model.hz, periodic=model.periodic_z)

    y_solid = np.empty(model.Ny_s, dtype=np.float64)
    for rs in model.regions:
        if rs.is_fluid:
            continue
        for e in range(rs.ny):
            base = rs.node_row_start + e * deg
            y0 = rs.y_bot + e * rs.hy
            y_solid[base : base + deg + 1] = y0 + gll_x * rs.hy

    y_fluid = np.empty(model.Ny_f, dtype=np.float64)
    for rs in model.regions:
        if not rs.is_fluid:
            continue
        for e in range(rs.ny):
            base = rs.node_row_start + e * deg
            y0 = rs.y_bot + e * rs.hy
            y_fluid[base : base + deg + 1] = y0 + gll_x * rs.hy

    return x_coords, y_solid, y_fluid, z_coords


def _build_1d_gaussian_load_nonuniform(
    degree: int,
    cell_starts: np.ndarray,
    cell_widths: np.ndarray,
    center: float,
    sigma: float,
    *,
    normalized: bool = False,
    nq: int | None = None,
) -> np.ndarray:
    """Integrate 1D Gaussian against Lagrange basis over contiguous non-uniform cells."""
    n_cells = len(cell_starts)
    n_quad = (4 + degree) if nq is None else int(nq)
    xi_q, w_q = leggauss(n_quad)
    tq = 0.5 * (1.0 + xi_q)
    wq = 0.5 * w_q
    basis, _ = _eval_lagrange_1d(degree, tq)
    out = np.zeros(degree * n_cells + 1, dtype=np.float64)
    pref = 1.0 / math.sqrt(2.0 * math.pi * sigma * sigma) if normalized else 1.0
    for e in range(n_cells):
        h = float(cell_widths[e])
        s_q = float(cell_starts[e]) + tq * h
        vals = pref * np.exp(-0.5 * ((s_q - center) / sigma) ** 2)
        base = e * degree
        out[base : base + degree + 1] += h * (basis.T @ (wq * vals))
    return out


def _build_2d_piston_load(
    degree: int,
    na: int,
    ha: float,
    nb: int,
    hb: float,
    center_a: float,
    center_b: float,
    radius: float,
    *,
    start_a: float = 0.0,
    start_b: float = 0.0,
    periodic_a: bool = False,
    periodic_b: bool = False,
    ea0: int = 0,
    eb0: int = 0,
    na_glob: int | None = None,
    nb_glob: int | None = None,
    global_periodic_a: bool | None = None,
    global_periodic_b: bool | None = None,
) -> np.ndarray:
    """Integrate circular piston indicator ``r <= radius`` on a 2D face window ``(Nb, Na)``."""
    n_quad = max(8, 2 * degree + 2)
    xi_q, w_q = leggauss(n_quad)
    tq = 0.5 * (1.0 + xi_q)
    wq = 0.5 * w_q
    basis, _ = _eval_lagrange_1d(degree, tq)  # (nq, P1)
    Na = degree * na if periodic_a else degree * na + 1
    Nb = degree * nb if periodic_b else degree * nb + 1
    g_per_a = periodic_a if global_periodic_a is None else bool(global_periodic_a)
    g_per_b = periodic_b if global_periodic_b is None else bool(global_periodic_b)
    La = (na if na_glob is None else int(na_glob)) * ha
    Lb = (nb if nb_glob is None else int(nb_glob)) * hb
    out = np.zeros((Nb, Na), dtype=np.float64)
    p1 = degree + 1
    r2 = radius * radius

    for eb in range(nb):
        b_q = start_b + (eb0 + eb + tq) * hb
        db = b_q - center_b
        if g_per_b and Lb > 0.0:
            db = db - Lb * np.round(db / Lb)
        if float(np.min(db * db)) > r2:
            continue
        for ea in range(na):
            a_q = start_a + (ea0 + ea + tq) * ha
            da = a_q - center_a
            if g_per_a and La > 0.0:
                da = da - La * np.round(da / La)
            dist2 = db[:, None] ** 2 + da[None, :] ** 2
            if not np.any(dist2 <= r2):
                continue
            ind = (dist2 <= r2).astype(np.float64)
            w_ind = (ha * hb) * (wq[:, None] * wq[None, :] * ind)
            loc = basis.T @ w_ind @ basis  # (P1, P1)
            for ib in range(p1):
                gb = (eb * degree + ib) % Nb if periodic_b else eb * degree + ib
                for ia in range(p1):
                    ga = (ea * degree + ia) % Na if periodic_a else ea * degree + ia
                    out[gb, ga] += loc[ib, ia]
    return out


# ---------------------------------------------------------------------------
# Pure-NumPy Collocated GLL 3D Physical Operators (Used by CPU + Lifting)
# ---------------------------------------------------------------------------
def _gather_cell_axis_indices(
    n_cells: int, degree: int, n_nodes: int, periodic: bool
) -> np.ndarray:
    """Return ``(n_cells, P1)`` intp global node index table along one axis."""
    e = np.arange(n_cells, dtype=np.intp)[:, None]
    a = np.arange(degree + 1, dtype=np.intp)[None, :]
    idx = e * degree + a
    return idx % n_nodes if periodic else idx


def _accum_voigt21(
    v21: np.ndarray,
    weight: np.ndarray | float,
    e0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    e3: np.ndarray,
    e4: np.ndarray,
    e5: np.ndarray,
    acc: list[np.ndarray],
) -> None:
    (
        c00,
        c01,
        c02,
        c03,
        c04,
        c05,
        c11,
        c12,
        c13,
        c14,
        c15,
        c22,
        c23,
        c24,
        c25,
        c33,
        c34,
        c35,
        c44,
        c45,
        c55,
    ) = (float(x) for x in v21)
    acc[0] = acc[0] + weight * (c00 * e0 + c01 * e1 + c02 * e2 + c03 * e3 + c04 * e4 + c05 * e5)
    acc[1] = acc[1] + weight * (c01 * e0 + c11 * e1 + c12 * e2 + c13 * e3 + c14 * e4 + c15 * e5)
    acc[2] = acc[2] + weight * (c02 * e0 + c12 * e1 + c22 * e2 + c23 * e3 + c24 * e4 + c25 * e5)
    acc[3] = acc[3] + weight * (c03 * e0 + c13 * e1 + c23 * e2 + c33 * e3 + c34 * e4 + c35 * e5)
    acc[4] = acc[4] + weight * (c04 * e0 + c14 * e1 + c24 * e2 + c34 * e3 + c44 * e4 + c45 * e5)
    acc[5] = acc[5] + weight * (c05 * e0 + c15 * e1 + c25 * e2 + c35 * e3 + c45 * e4 + c55 * e5)


def _apply_solid_phys_op_3d(
    model: StructuredWaveModel3D,
    u1: np.ndarray,
    u2: np.ndarray,
    u3: np.ndarray,
    *,
    include_k: bool,
    include_d: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply physical-coordinate collocated GLL 3D solid ``K_s`` and/or ``D_s`` (visco + sponge).

    Operates cell-row-by-cell-row along ``y`` to keep intermediate memory O(nz * nx * P1^3).
    """
    deg = model.degree
    p1 = deg + 1
    _, gll_w, d1 = _gll_1d(deg)
    d1_t = d1.T
    w3 = np.einsum("a,b,c->abc", gll_w, gll_w, gll_w)  # (P1, P1, P1) in (y, z, x)

    r1_out = np.zeros_like(u1)
    r2_out = np.zeros_like(u2)
    r3_out = np.zeros_like(u3)
    if model.Ny_s == 0:
        return r1_out, r2_out, r3_out

    idx_x = _gather_cell_axis_indices(model.nx, deg, model.Nx, model.periodic_x)  # (nx, P1)
    idx_z = _gather_cell_axis_indices(model.nz, deg, model.Nz, model.periodic_z)  # (nz, P1)
    hx, hz = model.hx, model.hz
    inv_hx, inv_hz = 1.0 / hx, 1.0 / hz
    alpha, beta = model.alpha_sp, model.beta_sp

    # Diagonal alpha-sponge is exact pointwise in collocated GLL
    if include_d and alpha != 0.0:
        g_tot = (
            model.s_gy_node[:, None, None]
            + model.gz_node[None, :, None]
            + model.gx_node[None, None, :]
        )
        m_diag = model.wy_s[:, None, None] * model.wz[None, :, None] * model.wx[None, None, :]
        a_m = alpha * g_tot * m_diag
        r1_out += a_m * u1
        r2_out += a_m * u2
        r3_out += a_m * u3

    # Non-diagonal stiffness / viscoelasticity / beta-sponge loop over cell rows ey
    need_beta = (
        include_d
        and beta != 0.0
        and (
            bool(np.any(model.col_has_gx))
            or bool(np.any(model.col_has_gz))
            or bool(np.any(model.s_cell_has_gy))
        )
    )
    gx_c = model.gx_node[idx_x]  # (nx, P1)
    gz_c = model.gz_node[idx_z]  # (nz, P1)

    for ey in range(model.ny_s_cells):
        has_v = bool(include_d and model.s_cell_has_visco[ey])
        if not include_k and not has_v and not need_beta:
            continue
        yb = int(model.s_cell_node_base[ey])
        hy = float(model.s_cell_hy[ey])
        inv_hy = 1.0 / hy
        vol = hx * hy * hz
        # Gather (nz, nx, P1_y, P1_z, P1_x)
        # First slice y: (P1_y, Nz, Nx), then index z and x
        s1_y = u1[yb : yb + p1]
        s2_y = u2[yb : yb + p1]
        s3_y = u3[yb : yb + p1]
        # Shape: (nz, P1_z, nx, P1_x, P1_y) -> transpose to (nz, nx, P1_y, P1_z, P1_x)
        c1 = s1_y[:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)
        c2 = s2_y[:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)
        c3 = s3_y[:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)

        # Derivatives along x (axis -1), z (axis -2), y (axis -3)
        du1_x = (c1 @ d1_t) * inv_hx
        du2_x = (c2 @ d1_t) * inv_hx
        du3_x = (c3 @ d1_t) * inv_hx
        du1_z = np.einsum("qb,efybj->efyqj", d1, c1) * inv_hz
        du2_z = np.einsum("qb,efybj->efyqj", d1, c2) * inv_hz
        du3_z = np.einsum("qb,efybj->efyqj", d1, c3) * inv_hz
        du1_y = np.einsum("qb,efbzk->efqzk", d1, c1) * inv_hy
        du2_y = np.einsum("qb,efbzk->efqzk", d1, c2) * inv_hy
        du3_y = np.einsum("qb,efbzk->efqzk", d1, c3) * inv_hy

        # IEEE-176 strains: [exx, eyy, ezz, gyz, gxz, gxy]
        e0 = du1_x
        e1 = du2_y
        e2 = du3_z
        e3 = du2_z + du3_y
        e4 = du1_z + du3_x
        e5 = du1_y + du2_x

        s_acc = [np.zeros_like(e0) for _ in range(6)]
        if include_k:
            _accum_voigt21(model.s_cell_D[ey], w3 * vol, e0, e1, e2, e3, e4, e5, s_acc)
        if has_v:
            _accum_voigt21(model.s_cell_Dv[ey], w3 * vol, e0, e1, e2, e3, e4, e5, s_acc)
        if need_beta:
            gy_c = model.s_gy_node[yb : yb + p1]  # (P1_y,)
            g_sp = (
                gy_c[None, None, :, None, None]
                + gz_c[:, None, None, :, None]
                + gx_c[None, :, None, None, :]
            )
            if np.any(g_sp != 0.0):
                _accum_voigt21(
                    model.s_cell_D[ey], (w3 * (vol * beta)) * g_sp, e0, e1, e2, e3, e4, e5, s_acc
                )
        w_s0, w_s1, w_s2, w_s3, w_s4, w_s5 = s_acc

        # Transpose contractions: r = B^T (w * sigma)
        r1_c = (
            (w_s0 @ d1) * inv_hx
            + np.einsum("qb,efqzk->efbzk", d1, w_s5) * inv_hy
            + np.einsum("qb,efyqj->efybj", d1, w_s4) * inv_hz
        )
        r2_c = (
            (w_s5 @ d1) * inv_hx
            + np.einsum("qb,efqzk->efbzk", d1, w_s1) * inv_hy
            + np.einsum("qb,efyqj->efybj", d1, w_s3) * inv_hz
        )
        r3_c = (
            (w_s4 @ d1) * inv_hx
            + np.einsum("qb,efqzk->efbzk", d1, w_s3) * inv_hy
            + np.einsum("qb,efyqj->efybj", d1, w_s2) * inv_hz
        )

        # Scatter without atomics using small loop over (iy, iz, ix)
        for iy in range(p1):
            gj = yb + iy
            for iz in range(p1):
                z_ids = idx_z[:, iz]
                for ix in range(p1):
                    x_ids = idx_x[:, ix]
                    r1_out[gj, z_ids[:, None], x_ids[None, :]] += r1_c[:, :, iy, iz, ix]
                    r2_out[gj, z_ids[:, None], x_ids[None, :]] += r2_c[:, :, iy, iz, ix]
                    r3_out[gj, z_ids[:, None], x_ids[None, :]] += r3_c[:, :, iy, iz, ix]

    return r1_out, r2_out, r3_out


def _apply_fluid_phys_op_3d(
    model: StructuredWaveModel3D,
    field: np.ndarray,
    *,
    include_k: bool,
    include_d: bool,
    cell_rows: Sequence[int] | None = None,
) -> np.ndarray:
    """Apply physical-coordinate collocated GLL 3D fluid ``K_p`` and/or ``D_p``."""
    deg = model.degree
    p1 = deg + 1
    _, gll_w, d1 = _gll_1d(deg)
    d1_t = d1.T
    w3 = np.einsum("a,b,c->abc", gll_w, gll_w, gll_w)

    out = np.zeros_like(field)
    if model.Ny_f == 0:
        return out

    idx_x = _gather_cell_axis_indices(model.nx, deg, model.Nx, model.periodic_x)
    idx_z = _gather_cell_axis_indices(model.nz, deg, model.Nz, model.periodic_z)
    hx, hz = model.hx, model.hz
    inv_hx, inv_hz = 1.0 / hx, 1.0 / hz
    alpha, beta = model.alpha_sp, model.beta_sp

    # Diagonal alpha-sponge & radiation BCs (exact in collocated GLL)
    if include_d:
        m_diag = model.wy_p[:, None, None] * model.wz[None, :, None] * model.wx[None, None, :]
        if alpha != 0.0:
            g_tot = (
                model.f_gy_node[:, None, None]
                + model.gz_node[None, :, None]
                + model.gx_node[None, None, :]
            )
            out += (alpha * g_tot * m_diag) * field
        if model.has_f_rad:
            if np.any(model.rad_y_diag != 0.0):
                out += (model.rad_y_diag[:, None, None] * m_diag) * field
            if np.any(model.rad_left_diag != 0.0):
                out[:, :, 0] += (model.rad_left_diag[:, None] * m_diag[:, :, 0]) * field[:, :, 0]
            if np.any(model.rad_right_diag != 0.0):
                out[:, :, -1] += (model.rad_right_diag[:, None] * m_diag[:, :, -1]) * field[
                    :, :, -1
                ]
            if np.any(model.rad_back_diag != 0.0):
                out[:, 0, :] += (model.rad_back_diag[:, None] * m_diag[:, 0, :]) * field[:, 0, :]
            if np.any(model.rad_front_diag != 0.0):
                out[:, -1, :] += (model.rad_front_diag[:, None] * m_diag[:, -1, :]) * field[
                    :, -1, :
                ]

    need_beta = (
        include_d
        and beta != 0.0
        and (
            bool(np.any(model.col_has_gx))
            or bool(np.any(model.col_has_gz))
            or bool(np.any(model.f_cell_has_gy))
        )
    )
    if not include_k and not need_beta:
        return out

    gx_c = model.gx_node[idx_x]
    gz_c = model.gz_node[idx_z]

    rows = range(model.ny_f_cells) if cell_rows is None else cell_rows
    for ey in rows:
        yb = int(model.f_cell_node_base[ey])
        hy = float(model.f_cell_hy[ey])
        inv_hy = 1.0 / hy
        inv_rho = float(model.f_cell_inv_rho[ey])
        vol = hx * hy * hz
        fy = field[yb : yb + p1]
        c = fy[:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)

        dp_x = (c @ d1_t) * inv_hx
        dp_z = np.einsum("qb,efybj->efyqj", d1, c) * inv_hz
        dp_y = np.einsum("qb,efbzk->efqzk", d1, c) * inv_hy

        w_scale = np.zeros_like(c)
        if include_k:
            w_scale = w_scale + w3 * (vol * inv_rho)
        if need_beta:
            gy_c = model.f_gy_node[yb : yb + p1]
            g_sp = (
                gy_c[None, None, :, None, None]
                + gz_c[:, None, None, :, None]
                + gx_c[None, :, None, None, :]
            )
            if np.any(g_sp != 0.0):
                w_scale = w_scale + (w3 * (vol * inv_rho * beta)) * g_sp

        r_c = (
            ((w_scale * dp_x) @ d1) * inv_hx
            + np.einsum("qb,efqzk->efbzk", d1, w_scale * dp_y) * inv_hy
            + np.einsum("qb,efyqj->efybj", d1, w_scale * dp_z) * inv_hz
        )
        for iy in range(p1):
            gj = yb + iy
            for iz in range(p1):
                z_ids = idx_z[:, iz]
                for ix in range(p1):
                    x_ids = idx_x[:, ix]
                    out[gj, z_ids[:, None], x_ids[None, :]] += r_c[:, :, iy, iz, ix]

    return out
