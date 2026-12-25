"""Structured 3D collocated Gauss-Lobatto-Legendre (GLL) wave model (Q1-Q5).

Memory layout & conventions
---------------------------
* Right-handed axes matching 2D WaveSimFEM:
  ``x`` in ``[0, L_x]`` (propagation), ``y`` in ``[y_min, y_max]`` (vertical stacking),
  ``z`` in ``[0, L_z]`` (transverse width).
* Nodal 3D fields are stored C-contiguous as ``(Ny, Nz, Nx)`` so ``x`` is fastest
  for coalesced GPU memory access and ``y`` is outermost so regions, slabs, and
  horizontal fluid-solid interfaces are contiguous ``(Nz, Nx)`` planes.
* Collocated GLL quadrature renders all volume mass matrices, mass-proportional
  ALID sponges, exterior fluid radiation boundaries, and horizontal fluid-solid
  interface coupling strictly diagonal in the nodal basis.
* Periodic ``x`` (``left/right``) and/or ``z`` (``back/front``) axes require even
  element counts (validated in :mod:`wavesimfem.config`), giving ``N = n * degree``
  unique nodes with wrap indexing ``(e * degree + a) % N`` and doubled seam mass.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.constitutive_3d import lame_voigt_3d, matrix_to_voigt21
from wavesimfem.materials import (
    MeshLayout,
    _gll_1d,
    compute_mesh_layout,
    mesh_vertical_tolerance,
    resolve_quadrature,
    structure_from_config,
)
from wavesimfem.matrix_free.model import (
    RegionSlice,
    SlabSlice,
    _build_slab_maps,
    _eval_lagrange_1d,
    _partition_structured_regions,
    _uses_field_layout_mf,
)
from wavesimfem.spec import (
    BoundarySpec,
    eval_axis_sponge_1d,
    eval_vertical_sponge_1d,
    locate_axis_cells_1d,
    resolve_structured_boundaries,
    resolve_structured_sensors,
    resolve_structured_source,
)

__all__ = [
    "MAX_CONST_REGIONS_3D",
    "StructuredWaveModel3D",
    "_apply_fluid_phys_op_3d",
    "_apply_solid_phys_op_3d",
    "build_matrix_free_model_3d",
    "node_coordinates_3d",
]

#: Maximum number of distinct solid regions stored in CUDA ``__constant__`` Voigt tables
#: (64 * 2 * 21 * 8 B = 21.5 KB FP64, safely inside CUDA's 64 KB constant-memory limit).
MAX_CONST_REGIONS_3D = 64


@dataclass
class StructuredWaveModel3D:
    """Pure-NumPy structured 3D collocated GLL Q1-Q5 wave model."""

    cfg: dict[str, Any]
    summary: dict[str, Any]
    layout: MeshLayout
    field_layout: bool
    degree: int
    quadrature: str  # "gll"
    dim: int  # 3

    # Grid topology
    nx: int
    nz: int
    Nx: int
    Nz: int
    hx: float
    hz: float
    periodic_x: bool
    periodic_z: bool
    Ny_s: int
    Ny_f: int
    ny_s_cells: int
    ny_f_cells: int
    n_solid_dofs: int
    n_fluid_dofs: int
    n_fluid_all_dofs: int
    regions: list[RegionSlice]
    solid_slabs: list[SlabSlice]
    fluid_slabs: list[SlabSlice]

    # Rank-1 pre-elimination lumped masses: M_L[gj, gk, gi] = wy[gj] * wz[gk] * wx[gi]
    wx: np.ndarray  # (Nx,)
    wz: np.ndarray  # (Nz,)
    wy_s: np.ndarray  # (Ny_s,)
    wy_p: np.ndarray  # (Ny_f,)
    inv_sqrt_wx: np.ndarray  # (Nx,)
    inv_sqrt_wz: np.ndarray  # (Nz,)
    inv_sqrt_wy_s: np.ndarray  # (Ny_s,)
    inv_sqrt_wy_p: np.ndarray  # (Ny_f,)

    # Solid cell tables & region Voigt21 broadcast tables
    s_cell_lo: np.ndarray  # (Ny_s,) int32
    s_cell_hi: np.ndarray  # (Ny_s,) int32
    s_cell_node_base: np.ndarray  # (ny_s_cells,) int32
    s_cell_hy: np.ndarray  # (ny_s_cells,) float64
    s_cell_rho: np.ndarray  # (ny_s_cells,) float64
    s_cell_reg: np.ndarray  # (ny_s_cells,) int32 index into s_reg_D/Dv
    s_cell_D: np.ndarray  # (ny_s_cells, 21) float64
    s_cell_Dv: np.ndarray  # (ny_s_cells, 21) float64
    s_cell_has_visco: np.ndarray  # (ny_s_cells,) int8
    s_reg_D: np.ndarray  # (n_solid_regions, 21) float64
    s_reg_Dv: np.ndarray  # (n_solid_regions, 21) float64
    s_reg_has_visco: np.ndarray  # (n_solid_regions,) int8

    # Rank-1 factored 3D solid Dirichlet face masks: free_u[c](j, k, i) = uy[c,j] & uz[c,k] & ux[c,i]
    free_ux: np.ndarray  # (3, Nx) int8
    free_uy: np.ndarray  # (3, Ny_s) int8
    free_uz: np.ndarray  # (3, Nz) int8
    has_s_dir: bool

    # Fluid cell tables & exterior BCs
    f_cell_lo: np.ndarray  # (Ny_f,) int32
    f_cell_hi: np.ndarray  # (Ny_f,) int32
    f_cell_node_base: np.ndarray  # (ny_f_cells,) int32
    f_cell_hy: np.ndarray  # (ny_f_cells,) float64
    f_cell_inv_K: np.ndarray  # (ny_f_cells,) float64
    f_cell_inv_rho: np.ndarray  # (ny_f_cells,) float64
    free_p_mask: np.ndarray  # (Ny_f, Nz, Nx) int8
    has_f_dir: bool
    # Exact collocated GLL energy-scaled diagonal radiation damping rates [1/s]
    rad_y_diag: np.ndarray  # (Ny_f,) float64 (top/bottom faces)
    rad_left_diag: np.ndarray  # (Ny_f,) float64 (gi == 0)
    rad_right_diag: np.ndarray  # (Ny_f,) float64 (gi == Nx - 1)
    rad_back_diag: np.ndarray  # (Ny_f,) float64 (gk == 0)
    rad_front_diag: np.ndarray  # (Ny_f,) float64 (gk == Nz - 1)
    has_f_rad: bool

    # Pointwise ALID sponge profiles (exact diagonal for alpha, collocated GLL for beta)
    alpha_sp: float
    beta_sp: float
    gx_node: np.ndarray  # (Nx,) float64
    gz_node: np.ndarray  # (Nz,) float64
    s_gy_node: np.ndarray  # (Ny_s,) float64
    f_gy_node: np.ndarray  # (Ny_f,) float64
    col_has_gx: np.ndarray  # (nx,) int8
    col_has_gz: np.ndarray  # (nz,) int8
    s_cell_has_gy: np.ndarray  # (ny_s_cells,) int8
    f_cell_has_gy: np.ndarray  # (ny_f_cells,) int8
    solid_has_damping: bool
    fluid_has_damping: bool

    # Exact diagonal horizontal fluid-solid interfaces
    n_ifaces: int
    s_iface_fluid_row: np.ndarray  # (Ny_s,) int32 (-1 if none)
    s_iface_c: np.ndarray  # (Ny_s,) float64 = sign / sqrt(wy_s[s_row] * wy_p[f_row])
    f_iface_solid_row: np.ndarray  # (Ny_f,) int32 (-1 if none)
    f_iface_c: np.ndarray  # (Ny_f,) float64 = sign / sqrt(wy_s[s_row] * wy_p[f_row])
    interfaces: list[tuple[int, int, int, float, float]]  # (slot, s_row, f_row, sign, c_hat)

    # Energy-scaled spatial forcing (already multiplied by inv_sqrt_m; None if identically 0)
    load_u1: np.ndarray | None  # (Ny_s, Nz, Nx)
    load_u2: np.ndarray | None  # (Ny_s, Nz, Nx)
    load_u3: np.ndarray | None  # (Ny_s, Nz, Nx)
    load_p0: np.ndarray | None  # (Ny_f, Nz, Nx)
    load_dp: np.ndarray | None  # (Ny_f, Nz, Nx)
    pres_field: np.ndarray | None  # (Ny_f, Nz, Nx) physical prescribed p_D (unit amplitude)
    load_y: float

    # Sensors
    sensor_x: np.ndarray  # (n_sensors,)
    sensor_y: float | np.ndarray  # float for 1D line; (n_sensors,) for general 3D layouts
    sensor_z: float | np.ndarray  # float for 1D line; (n_sensors,) for general 3D layouts
    sensor_coords: np.ndarray  # (n_sensors, 3)
    sensor_grid_shape: tuple[int, int] | None
    sensor_region: dict[str, Any]
    observable: str
    sens_xbase: np.ndarray  # (n_sensors,) int32
    sens_ybase: np.ndarray  # (n_sensors,) int32
    sens_zbase: np.ndarray  # (n_sensors,) int32
    sens_wx: np.ndarray  # (n_sensors, P1) float64
    sens_wy: np.ndarray  # (n_sensors, P1) float64
    sens_wz: np.ndarray  # (n_sensors, P1) float64
    sens_dwx: np.ndarray | None  # (n_sensors, P1) = (-1/(rho_f * hx)) * L'_x
    sens_dwy: np.ndarray | None  # (n_sensors, P1) = (-1/(rho_f * hy)) * L'_y
    sens_dwz: np.ndarray | None  # (n_sensors, P1) = (-1/(rho_f * hz)) * L'_z
    sens_pres_val: np.ndarray | None  # (n_sensors,)
    sens_pres_grad_x: np.ndarray | None  # (n_sensors,)
    sens_pres_grad_y: np.ndarray | None  # (n_sensors,)
    sens_pres_grad_z: np.ndarray | None  # (n_sensors,)
    sensor_regions: tuple[str, ...] = ()

    @property
    def n_solid_all_dofs(self) -> int:
        return 3 * self.Ny_s * self.Nz * self.Nx

    @property
    def free_s_idx(self) -> np.ndarray:
        if self.Ny_s == 0:
            return np.empty(0, dtype=np.int64)
        if not self.has_s_dir:
            return np.arange(self.n_solid_all_dofs, dtype=np.int64)
        mask = (
            self.free_uy[:, :, None, None].astype(bool)
            & self.free_uz[:, None, :, None].astype(bool)
            & self.free_ux[:, None, None, :].astype(bool)
        ).transpose(1, 2, 3, 0)
        return np.flatnonzero(mask.ravel()).astype(np.int64)

    @property
    def ndofs_global(self) -> int:
        return self.n_solid_dofs + self.n_fluid_dofs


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


def _build_1d_gaussian_load_periodic(
    degree: int,
    n_cells: int,
    h: float,
    center: float,
    sigma: float,
    *,
    start: float = 0.0,
    periodic: bool = False,
    normalized: bool = False,
    nq: int | None = None,
    e0: int = 0,
    n_glob: int | None = None,
    global_periodic: bool | None = None,
) -> np.ndarray:
    """Integrate ``N_i(s) * exp(-(s - center)^2 / (2 sigma^2))`` on a uniform 1D mesh window."""
    n_quad = (4 + degree) if nq is None else int(nq)
    xi_q, w_q = leggauss(n_quad)
    tq = 0.5 * (1.0 + xi_q)
    wq = 0.5 * w_q
    basis, _ = _eval_lagrange_1d(degree, tq)  # (nq, P1)
    n_nodes = degree * n_cells if periodic else degree * n_cells + 1
    out = np.zeros(n_nodes, dtype=np.float64)
    g_per = periodic if global_periodic is None else bool(global_periodic)
    length = (n_cells if n_glob is None else int(n_glob)) * h
    pref = 1.0 / math.sqrt(2.0 * math.pi * sigma * sigma) if normalized else 1.0
    p1 = degree + 1
    for e in range(n_cells):
        s_q = start + (e0 + e + tq) * h
        diff = s_q - center
        if g_per and length > 0.0:
            diff = diff - length * np.round(diff / length)
        vals = pref * np.exp(-0.5 * (diff / sigma) ** 2)
        loc = h * (basis.T @ (wq * vals))
        base = e * degree
        if periodic:
            for a in range(p1):
                out[(base + a) % n_nodes] += loc[a]
        else:
            out[base : base + p1] += loc
    return out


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


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Builder: Pure-NumPy Structured 3D Model Construction (Single-Rank & MPI Window)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _HorizontalWindow3D:
    """Horizontal element window for full-domain (``model_3d``) or rank-local (``mpi_3d``) builds."""

    ex0: int
    nx_loc: int
    nx_glob: int
    ez0: int
    nz_loc: int
    nz_glob: int
    local_periodic_x: bool
    local_periodic_z: bool
    global_periodic_x: bool
    global_periodic_z: bool
    owns_left: bool
    owns_right: bool
    owns_back: bool
    owns_front: bool
    has_xm_nbr: bool = False
    has_xp_nbr: bool = False
    has_zm_nbr: bool = False
    has_zp_nbr: bool = False
    is_global_domain: bool = True


def _build_structured_model_3d_window(
    cfg_dict: dict[str, Any],
    summary_dict: dict[str, Any],
    layout: MeshLayout,
    boundary_spec: BoundarySpec,
    window: _HorizontalWindow3D,
    *,
    degree: int,
    quadrature: str,
    halo_add: Callable[[np.ndarray], None] | None = None,
) -> tuple[StructuredWaveModel3D, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble a ``StructuredWaveModel3D`` on a horizontal element window.

    Used directly by both :func:`build_matrix_free_model_3d` (full-domain window)
    and :func:`wavesimfem.matrix_free.mpi_3d.build_local_submodel_3d` (rank-local
    window with additive seam halo exchange) so all BC, sponge, source, and sensor
    rules come from one shared implementation.
    """
    field_layout = _uses_field_layout_mf(cfg_dict, summary_dict)
    tol = mesh_vertical_tolerance(cfg_dict, summary_dict)
    regions_raw = summary_dict["all_regions"]

    sbcs = boundary_spec.solid_boundaries
    abcs = boundary_spec.fluid_boundaries
    nx = window.nx_loc
    nz = window.nz_loc
    loc_px = window.local_periodic_x
    loc_pz = window.local_periodic_z
    glob_px = window.global_periodic_x
    glob_pz = window.global_periodic_z
    Nx = degree * nx if loc_px else degree * nx + 1
    Nz = degree * nz if loc_pz else degree * nz + 1
    hx = float(layout.h_x)
    hz = float(layout.h_z)
    p1 = degree + 1
    gll_x, gll_w, _ = _gll_1d(degree)

    # 1. Partition vertical regions into contiguous solid slabs and fluid slabs
    regions, solid_slabs, fluid_slabs, Ny_s, Ny_f, ny_s_cells, ny_f_cells = (
        _partition_structured_regions(regions_raw, layout, degree)
    )
    s_cell_lo, s_cell_hi, s_cell_node_base = _build_slab_maps(solid_slabs, Ny_s, ny_s_cells, degree)
    f_cell_lo, f_cell_hi, f_cell_node_base = _build_slab_maps(fluid_slabs, Ny_f, ny_f_cells, degree)

    s_cell_hy = np.zeros(ny_s_cells, dtype=np.float64)
    s_cell_y0 = np.zeros(ny_s_cells, dtype=np.float64)
    s_cell_rho = np.zeros(ny_s_cells, dtype=np.float64)
    s_cell_reg = np.zeros(ny_s_cells, dtype=np.int32)
    s_cell_D = np.zeros((ny_s_cells, 21), dtype=np.float64)
    s_cell_Dv = np.zeros((ny_s_cells, 21), dtype=np.float64)
    s_cell_has_visco = np.zeros(ny_s_cells, dtype=np.int8)
    s_reg_D_list: list[np.ndarray] = []
    s_reg_Dv_list: list[np.ndarray] = []
    s_reg_visco_list: list[int] = []

    f_cell_hy = np.zeros(ny_f_cells, dtype=np.float64)
    f_cell_y0 = np.zeros(ny_f_cells, dtype=np.float64)
    f_cell_inv_K = np.zeros(ny_f_cells, dtype=np.float64)
    f_cell_inv_rho = np.zeros(ny_f_cells, dtype=np.float64)

    for rs in regions:
        c0, c1 = rs.cell_row_start, rs.cell_row_end
        y_starts = rs.y_bot + np.arange(rs.ny, dtype=np.float64) * rs.hy
        if rs.is_fluid:
            f_cell_hy[c0:c1] = rs.hy
            f_cell_y0[c0:c1] = y_starts
            f_cell_inv_K[c0:c1] = 1.0 / float(rs.region["K"])
            f_cell_inv_rho[c0:c1] = 1.0 / float(rs.region["rho"])
        else:
            reg_id = len(s_reg_D_list)
            d21 = _voigt21(rs.region)
            if rs.region["material_model"] == "viscoelastic":
                dv21 = matrix_to_voigt21(np.asarray(rs.region["Cv_mat"], dtype=np.float64))
                has_v = 1
            else:
                dv21 = np.zeros(21, dtype=np.float64)
                has_v = 0
            s_reg_D_list.append(d21)
            s_reg_Dv_list.append(dv21)
            s_reg_visco_list.append(has_v)
            s_cell_hy[c0:c1] = rs.hy
            s_cell_y0[c0:c1] = y_starts
            s_cell_rho[c0:c1] = float(rs.region["rho"])
            s_cell_reg[c0:c1] = reg_id
            s_cell_D[c0:c1] = d21
            s_cell_Dv[c0:c1] = dv21
            s_cell_has_visco[c0:c1] = has_v

    s_reg_D = np.asarray(s_reg_D_list, dtype=np.float64) if s_reg_D_list else np.zeros((0, 21))
    s_reg_Dv = np.asarray(s_reg_Dv_list, dtype=np.float64) if s_reg_Dv_list else np.zeros((0, 21))
    s_reg_has_visco = np.asarray(s_reg_visco_list, dtype=np.int8)

    # 2. Rank-1 lumped masses (exact collocated GLL, with doubled periodic & MPI seam mass)
    wx_own = np.zeros(Nx, dtype=np.float64)
    for e in range(nx):
        for a in range(p1):
            gi = (e * degree + a) % Nx if loc_px else e * degree + a
            wx_own[gi] += hx * gll_w[a]
    wx = wx_own.copy()
    if window.has_xm_nbr:
        wx[0] += hx * gll_w[-1]
    if window.has_xp_nbr:
        wx[-1] += hx * gll_w[0]
    inv_sqrt_wx = 1.0 / np.sqrt(wx)

    wz_own = np.zeros(Nz, dtype=np.float64)
    for e in range(nz):
        for a in range(p1):
            gk = (e * degree + a) % Nz if loc_pz else e * degree + a
            wz_own[gk] += hz * gll_w[a]
    wz = wz_own.copy()
    if window.has_zm_nbr:
        wz[0] += hz * gll_w[-1]
    if window.has_zp_nbr:
        wz[-1] += hz * gll_w[0]
    inv_sqrt_wz = 1.0 / np.sqrt(wz)

    wy_s = np.zeros(Ny_s, dtype=np.float64)
    for ey in range(ny_s_cells):
        base = int(s_cell_node_base[ey])
        wy_s[base : base + p1] += s_cell_rho[ey] * s_cell_hy[ey] * gll_w
    inv_sqrt_wy_s = 1.0 / np.sqrt(wy_s) if Ny_s > 0 else np.empty(0, dtype=np.float64)

    wy_p = np.zeros(Ny_f, dtype=np.float64)
    for ey in range(ny_f_cells):
        base = int(f_cell_node_base[ey])
        wy_p[base : base + p1] += f_cell_inv_K[ey] * f_cell_hy[ey] * gll_w
    inv_sqrt_wy_p = 1.0 / np.sqrt(wy_p) if Ny_f > 0 else np.empty(0, dtype=np.float64)

    # 3. Pointwise quintic ALID sponge profiles evaluated at exact global coordinates
    L_abs_x = boundary_spec.absorb_length
    L_abs_z = boundary_spec.absorb_width
    plate_len = boundary_spec.plate_length
    plate_wid = boundary_spec.plate_width
    alpha_sp = boundary_spec.alpha_sp
    beta_sp = boundary_spec.beta_sp
    bot_depth = boundary_spec.bot_absorb_depth
    top_depth = boundary_spec.top_absorb_depth

    x_nodes = _cell_gll_coords_1d(degree, nx, hx, periodic=loc_px, e0=window.ex0)
    z_nodes = _cell_gll_coords_1d(degree, nz, hz, periodic=loc_pz, e0=window.ez0)
    gx_node = eval_axis_sponge_1d(x_nodes, plate_len, L_abs_x, periodic=glob_px)
    gz_node = eval_axis_sponge_1d(z_nodes, plate_wid, L_abs_z, periodic=glob_pz)

    s_gy_node = np.zeros(Ny_s, dtype=np.float64)
    for rs in regions:
        if not rs.is_fluid:
            for e in range(rs.ny):
                b = rs.node_row_start + e * degree
                s_gy_node[b : b + p1] = eval_vertical_sponge_1d(
                    rs.y_bot + (e + gll_x) * rs.hy, boundary_spec
                )

    f_gy_node = np.zeros(Ny_f, dtype=np.float64)
    for rs in regions:
        if rs.is_fluid:
            for e in range(rs.ny):
                b = rs.node_row_start + e * degree
                f_gy_node[b : b + p1] = eval_vertical_sponge_1d(
                    rs.y_bot + (e + gll_x) * rs.hy, boundary_spec
                )

    idx_x_c = _gather_cell_axis_indices(nx, degree, Nx, loc_px)
    idx_z_c = _gather_cell_axis_indices(nz, degree, Nz, loc_pz)
    col_has_gx = np.any(gx_node[idx_x_c] != 0.0, axis=1).astype(np.int8)
    col_has_gz = np.any(gz_node[idx_z_c] != 0.0, axis=1).astype(np.int8)
    s_cell_has_gy = np.array(
        [np.any(s_gy_node[b : b + p1] != 0.0) for b in s_cell_node_base], dtype=np.int8
    )
    f_cell_has_gy = np.array(
        [np.any(f_gy_node[b : b + p1] != 0.0) for b in f_cell_node_base], dtype=np.int8
    )

    # 4. 6-face solid Dirichlet masks (lateral faces only where window owns the exterior face)
    free_ux = np.ones((3, Nx), dtype=np.int8)
    free_uy = np.ones((3, Ny_s), dtype=np.int8)
    free_uz = np.ones((3, Nz), dtype=np.int8)
    if Ny_s > 0:

        def _constrain(arr: np.ndarray, idx: int, kind: str) -> None:
            if kind == "fixed":
                arr[:, idx] = 0
            elif kind == "roller_x":
                arr[0, idx] = 0
            elif kind == "roller_y":
                arr[1, idx] = 0
            elif kind == "roller_z":
                arr[2, idx] = 0

        if not glob_px:
            if window.owns_left:
                _constrain(free_ux, 0, sbcs["left"])
            if window.owns_right:
                _constrain(free_ux, Nx - 1, sbcs["right"])
        if not glob_pz:
            if window.owns_back:
                _constrain(free_uz, 0, sbcs["back"])
            if window.owns_front:
                _constrain(free_uz, Nz - 1, sbcs["front"])
        if not regions[0].is_fluid:
            _constrain(free_uy, 0, sbcs["bottom"])
        if not regions[-1].is_fluid:
            _constrain(free_uy, Ny_s - 1, sbcs["top"])

    has_s_dir = bool(
        Ny_s > 0 and (np.any(free_ux == 0) or np.any(free_uy == 0) or np.any(free_uz == 0))
    )
    n_solid_dofs = (
        int(
            sum(
                int(np.count_nonzero(free_uy[c]))
                * int(np.count_nonzero(free_uz[c]))
                * int(np.count_nonzero(free_ux[c]))
                for c in range(3)
            )
        )
        if Ny_s > 0
        else 0
    )

    # 5. Fluid-solid horizontal interfaces (exact collocated diagonal c_hat)
    s_iface_fluid_row = np.full(Ny_s, -1, dtype=np.int32)
    s_iface_c = np.zeros(Ny_s, dtype=np.float64)
    f_iface_solid_row = np.full(Ny_f, -1, dtype=np.int32)
    f_iface_c = np.zeros(Ny_f, dtype=np.float64)
    interfaces: list[tuple[int, int, int, float, float]] = []

    for low, high in pairwise(regions):
        if low.is_fluid != high.is_fluid:
            slot = len(interfaces)
            if not low.is_fluid and high.is_fluid:
                s_row, f_row, sign = low.node_row_end, high.node_row_start, 1.0
            else:
                s_row, f_row, sign = high.node_row_start, low.node_row_end, -1.0
            c_hat = sign * float(inv_sqrt_wy_s[s_row] * inv_sqrt_wy_p[f_row])
            s_iface_fluid_row[s_row] = f_row
            s_iface_c[s_row] = c_hat
            f_iface_solid_row[f_row] = s_row
            f_iface_c[f_row] = c_hat
            interfaces.append((slot, s_row, f_row, sign, c_hat))

    # 6. 6-face exterior acoustic BCs (pressure_release & exact collocated diagonal radiation)
    free_p_mask = np.ones((Ny_f, Nz, Nx), dtype=np.int8)
    rad_y_diag = np.zeros(Ny_f, dtype=np.float64)
    rad_left_diag = np.zeros(Ny_f, dtype=np.float64)
    rad_right_diag = np.zeros(Ny_f, dtype=np.float64)
    rad_back_diag = np.zeros(Ny_f, dtype=np.float64)
    rad_front_diag = np.zeros(Ny_f, dtype=np.float64)

    if Ny_f > 0:
        if regions[0].is_fluid:
            bc_bot = abcs["bottom"]
            if bc_bot == "pressure_release":
                free_p_mask[0, :, :] = 0
            elif bc_bot == "radiation":
                imp = 1.0 / (float(regions[0].region["rho"]) * float(regions[0].region["c_fluid"]))
                rad_y_diag[0] = imp / wy_p[0]
        if regions[-1].is_fluid:
            bc_top = abcs["top"]
            if bc_top == "pressure_release":
                free_p_mask[Ny_f - 1, :, :] = 0
            elif bc_top == "radiation":
                imp = 1.0 / (
                    float(regions[-1].region["rho"]) * float(regions[-1].region["c_fluid"])
                )
                rad_y_diag[Ny_f - 1] = imp / wy_p[Ny_f - 1]

        bc_left, bc_right = abcs["left"], abcs["right"]
        bc_back, bc_front = abcs["back"], abcs["front"]
        wy_imp = np.zeros(Ny_f, dtype=np.float64)
        for rs in regions:
            if not rs.is_fluid:
                continue
            imp = 1.0 / (float(rs.region["rho"]) * float(rs.region["c_fluid"]))
            if not glob_px:
                if window.owns_left and bc_left == "pressure_release":
                    free_p_mask[rs.node_row_start : rs.node_row_end + 1, :, 0] = 0
                if window.owns_right and bc_right == "pressure_release":
                    free_p_mask[rs.node_row_start : rs.node_row_end + 1, :, Nx - 1] = 0
            if not glob_pz:
                if window.owns_back and bc_back == "pressure_release":
                    free_p_mask[rs.node_row_start : rs.node_row_end + 1, 0, :] = 0
                if window.owns_front and bc_front == "pressure_release":
                    free_p_mask[rs.node_row_start : rs.node_row_end + 1, Nz - 1, :] = 0
            for e in range(rs.ny):
                b = rs.node_row_start + e * degree
                wy_imp[b : b + p1] += imp * rs.hy * gll_w

        if not glob_px:
            if window.owns_left and bc_left == "radiation":
                rad_left_diag = wy_imp / (wy_p * wx[0])
            if window.owns_right and bc_right == "radiation":
                rad_right_diag = wy_imp / (wy_p * wx[-1])
        if not glob_pz:
            if window.owns_back and bc_back == "radiation":
                rad_back_diag = wy_imp / (wy_p * wz[0])
            if window.owns_front and bc_front == "radiation":
                rad_front_diag = wy_imp / (wy_p * wz[-1])

    has_f_rad = bool(
        Ny_f > 0
        and (
            np.any(rad_y_diag != 0.0)
            or np.any(rad_left_diag != 0.0)
            or np.any(rad_right_diag != 0.0)
            or np.any(rad_back_diag != 0.0)
            or np.any(rad_front_diag != 0.0)
        )
    )
    if window.is_global_domain:
        solid_has_damping = bool(
            np.any(s_cell_has_visco)
            or (
                (alpha_sp > 0.0 or beta_sp > 0.0)
                and (np.any(col_has_gx) or np.any(col_has_gz) or np.any(s_cell_has_gy))
            )
        )
        fluid_has_damping = bool(
            (
                (alpha_sp > 0.0 or beta_sp > 0.0)
                and (np.any(col_has_gx) or np.any(col_has_gz) or np.any(f_cell_has_gy))
            )
            or has_f_rad
        )
    else:
        has_any_sponge = (
            (not glob_px and L_abs_x > 0.0)
            or (not glob_pz and L_abs_z > 0.0)
            or bot_depth > 0.0
            or top_depth > 0.0
        )
        solid_has_damping = bool(
            Ny_s > 0
            and (np.any(s_cell_has_visco) or ((alpha_sp > 0.0 or beta_sp > 0.0) and has_any_sponge))
        )
        fluid_has_damping = bool(
            Ny_f > 0
            and (
                ((alpha_sp > 0.0 or beta_sp > 0.0) and has_any_sponge)
                or has_f_rad
                or any(
                    abcs[side] == "radiation"
                    for side in ("top", "bottom", "left", "right", "back", "front")
                )
            )
        )

    model = StructuredWaveModel3D(
        cfg=cfg_dict,
        summary=summary_dict,
        layout=layout,
        field_layout=field_layout,
        degree=degree,
        quadrature=quadrature,
        dim=3,
        nx=nx,
        nz=nz,
        Nx=Nx,
        Nz=Nz,
        hx=hx,
        hz=hz,
        periodic_x=loc_px,
        periodic_z=loc_pz,
        Ny_s=Ny_s,
        Ny_f=Ny_f,
        ny_s_cells=ny_s_cells,
        ny_f_cells=ny_f_cells,
        n_solid_dofs=n_solid_dofs,
        n_fluid_dofs=0,
        n_fluid_all_dofs=Ny_f * Nz * Nx,
        regions=regions,
        solid_slabs=solid_slabs,
        fluid_slabs=fluid_slabs,
        wx=wx,
        wz=wz,
        wy_s=wy_s,
        wy_p=wy_p,
        inv_sqrt_wx=inv_sqrt_wx,
        inv_sqrt_wz=inv_sqrt_wz,
        inv_sqrt_wy_s=inv_sqrt_wy_s,
        inv_sqrt_wy_p=inv_sqrt_wy_p,
        s_cell_lo=s_cell_lo,
        s_cell_hi=s_cell_hi,
        s_cell_node_base=s_cell_node_base,
        s_cell_hy=s_cell_hy,
        s_cell_rho=s_cell_rho,
        s_cell_reg=s_cell_reg,
        s_cell_D=s_cell_D,
        s_cell_Dv=s_cell_Dv,
        s_cell_has_visco=s_cell_has_visco,
        s_reg_D=s_reg_D,
        s_reg_Dv=s_reg_Dv,
        s_reg_has_visco=s_reg_has_visco,
        free_ux=free_ux,
        free_uy=free_uy,
        free_uz=free_uz,
        has_s_dir=has_s_dir,
        f_cell_lo=f_cell_lo,
        f_cell_hi=f_cell_hi,
        f_cell_node_base=f_cell_node_base,
        f_cell_hy=f_cell_hy,
        f_cell_inv_K=f_cell_inv_K,
        f_cell_inv_rho=f_cell_inv_rho,
        free_p_mask=free_p_mask,
        has_f_dir=False,
        rad_y_diag=rad_y_diag,
        rad_left_diag=rad_left_diag,
        rad_right_diag=rad_right_diag,
        rad_back_diag=rad_back_diag,
        rad_front_diag=rad_front_diag,
        has_f_rad=has_f_rad,
        alpha_sp=alpha_sp,
        beta_sp=beta_sp,
        gx_node=gx_node,
        gz_node=gz_node,
        s_gy_node=s_gy_node,
        f_gy_node=f_gy_node,
        col_has_gx=col_has_gx,
        col_has_gz=col_has_gz,
        s_cell_has_gy=s_cell_has_gy,
        f_cell_has_gy=f_cell_has_gy,
        solid_has_damping=solid_has_damping,
        fluid_has_damping=fluid_has_damping,
        n_ifaces=len(interfaces),
        s_iface_fluid_row=s_iface_fluid_row,
        s_iface_c=s_iface_c,
        f_iface_solid_row=f_iface_solid_row,
        f_iface_c=f_iface_c,
        interfaces=interfaces,
        load_u1=None,
        load_u2=None,
        load_u3=None,
        load_p0=None,
        load_dp=None,
        pres_field=None,
        load_y=0.0,
        sensor_x=np.empty(0),
        sensor_y=0.0,
        sensor_z=0.0,
        sensor_coords=np.empty((0, 3)),
        sensor_grid_shape=None,
        sensor_region=regions_raw[-1],
        observable="displacement",
        sens_xbase=np.empty(0, dtype=np.int32),
        sens_ybase=np.empty(0, dtype=np.int32),
        sens_zbase=np.empty(0, dtype=np.int32),
        sens_wx=np.empty((0, p1)),
        sens_wy=np.empty((0, p1)),
        sens_wz=np.empty((0, p1)),
        sens_dwx=None,
        sens_dwy=None,
        sens_dwz=None,
        sens_pres_val=None,
        sens_pres_grad_x=None,
        sens_pres_grad_y=None,
        sens_pres_grad_z=None,
    )

    # 7. Exact 3D spatial sources & acoustic_pressure Dirichlet lifting
    source_spec = resolve_structured_source(cfg_dict, summary_dict, boundary_spec, regions, tol)
    source_kind = source_spec.kind
    source_face = source_spec.face
    load_y = source_spec.load_y
    sigma = source_spec.sigma
    source_x = source_spec.source_x
    source_z = source_spec.source_z
    profile = source_spec.profile
    piston_r = source_spec.piston_radius
    reg_by_name = {rs.name: rs for rs in regions}
    eligible = [reg_by_name[name] for name in source_spec.eligible_region_names]

    raw_ls1 = np.zeros((Ny_s, Nz, Nx), dtype=np.float64)
    raw_ls2 = np.zeros((Ny_s, Nz, Nx), dtype=np.float64)
    raw_ls3 = np.zeros((Ny_s, Nz, Nx), dtype=np.float64)
    raw_lp = np.zeros((Ny_f, Nz, Nx), dtype=np.float64)
    raw_lp_dp = np.zeros((Ny_f, Nz, Nx), dtype=np.float64)
    pres_field: np.ndarray | None = None

    def _region_y_unit_load(rs: RegionSlice) -> np.ndarray:
        n_rows = rs.node_row_end - rs.node_row_start + 1
        wy_reg = np.zeros(n_rows, dtype=np.float64)
        for a in range(p1):
            wy_reg[a : a + degree * rs.ny : degree] += rs.hy * gll_w[a]
        return wy_reg

    def _region_y_nodes(rs: RegionSlice) -> np.ndarray:
        y_rs = np.empty(rs.node_row_end - rs.node_row_start + 1, dtype=np.float64)
        for e in range(rs.ny):
            y_rs[e * degree : e * degree + p1] = rs.y_bot + (e + gll_x) * rs.hy
        return y_rs

    def _gx_load(*, normalized: bool = False) -> np.ndarray:
        return _build_1d_gaussian_load_periodic(
            degree,
            nx,
            hx,
            source_x,
            sigma,
            periodic=loc_px,
            normalized=normalized,
            e0=window.ex0,
            n_glob=window.nx_glob,
            global_periodic=glob_px,
        )

    def _gz_load(*, normalized: bool = False) -> np.ndarray:
        return _build_1d_gaussian_load_periodic(
            degree,
            nz,
            hz,
            source_z,
            sigma,
            periodic=loc_pz,
            normalized=normalized,
            e0=window.ez0,
            n_glob=window.nz_glob,
            global_periodic=glob_pz,
        )

    def _xz_face_load() -> np.ndarray:
        """Return element-owned ``(Nz, Nx)`` integrated face load for top/bottom/interface faces."""
        if profile == "uniform":
            return wz_own[:, None] * wx_own[None, :]
        if profile == "line_z":
            return wz_own[:, None] * _gx_load()[None, :]
        if profile == "piston":
            return _build_2d_piston_load(
                degree,
                nx,
                hx,
                nz,
                hz,
                source_x,
                source_z,
                piston_r,
                periodic_a=loc_px,
                periodic_b=loc_pz,
                ea0=window.ex0,
                eb0=window.ez0,
                na_glob=window.nx_glob,
                nb_glob=window.nz_glob,
                global_periodic_a=glob_px,
                global_periodic_b=glob_pz,
            )
        return _gz_load()[:, None] * _gx_load()[None, :]

    def _yz_face_load(rs: RegionSlice) -> np.ndarray:
        """Return element-owned ``(Ny_rs, Nz)`` integrated face load for left/right faces."""
        wy_reg = _region_y_unit_load(rs)
        if profile in ("uniform", "line_z"):
            return wy_reg[:, None] * wz_own[None, :]
        if profile == "piston":
            return _build_2d_piston_load(
                degree,
                nz,
                hz,
                rs.ny,
                rs.hy,
                source_z,
                load_y,
                piston_r,
                start_b=rs.y_bot,
                periodic_a=loc_pz,
                ea0=window.ez0,
                na_glob=window.nz_glob,
                global_periodic_a=glob_pz,
            )
        return wy_reg[:, None] * _gz_load()[None, :]

    def _yx_face_load(rs: RegionSlice) -> np.ndarray:
        """Return element-owned ``(Ny_rs, Nx)`` integrated face load for back/front faces."""
        wy_reg = _region_y_unit_load(rs)
        if profile == "uniform":
            return wy_reg[:, None] * wx_own[None, :]
        if profile == "piston":
            return _build_2d_piston_load(
                degree,
                nx,
                hx,
                rs.ny,
                rs.hy,
                source_x,
                load_y,
                piston_r,
                start_b=rs.y_bot,
                periodic_a=loc_px,
                ea0=window.ex0,
                na_glob=window.nx_glob,
                global_periodic_a=glob_px,
            )
        return wy_reg[:, None] * _gx_load()[None, :]

    if source_kind == "acoustic_volume":
        rs = eligible[0]
        sl = slice(rs.node_row_start, rs.node_row_end + 1)
        if profile == "uniform":
            wy_reg = _region_y_unit_load(rs)
            vol_reg = (rs.y_top - rs.y_bot) * plate_len * plate_wid
            raw_lp[sl] += (
                wy_reg[:, None, None] * wz_own[None, :, None] * wx_own[None, None, :]
            ) / vol_reg
        elif profile == "line_z":
            wy_reg = _region_y_unit_load(rs)
            raw_lp[sl] += wy_reg[:, None, None] * wz_own[None, :, None] * _gx_load()[None, None, :]
        else:
            # Exact 3D Gaussian monopole: (2*pi*sigma^2)^(-3/2) * exp(-|x - x_s|^2 / (2 sigma^2))
            gx = _gx_load(normalized=True)
            gz = _gz_load(normalized=True)
            y_starts = rs.y_bot + np.arange(rs.ny, dtype=np.float64) * rs.hy
            y_widths = np.full(rs.ny, rs.hy, dtype=np.float64)
            gy = _build_1d_gaussian_load_nonuniform(
                degree, y_starts, y_widths, load_y, sigma, normalized=True
            )
            raw_lp[sl] += gy[:, None, None] * gz[None, :, None] * gx[None, None, :]
        if halo_add is not None:
            halo_add(raw_lp)
    elif source_kind == "traction":
        dx_n, dy_n, dz_n = source_spec.direction
        if source_face in ("top", "bottom", "interface"):
            rs = eligible[0]
            s_row = (
                rs.node_row_end
                if np.isclose(load_y, rs.y_top, atol=tol, rtol=0)
                else rs.node_row_start
            )
            fl = _xz_face_load()
            raw_ls1[s_row] += dx_n * fl
            raw_ls2[s_row] += dy_n * fl
            raw_ls3[s_row] += dz_n * fl
        elif source_face in ("left", "right"):
            if (source_face == "left" and window.owns_left) or (
                source_face == "right" and window.owns_right
            ):
                col = 0 if source_face == "left" else Nx - 1
                for rs in eligible:
                    sl = slice(rs.node_row_start, rs.node_row_end + 1)
                    fl = _yz_face_load(rs)
                    raw_ls1[sl, :, col] += dx_n * fl
                    raw_ls2[sl, :, col] += dy_n * fl
                    raw_ls3[sl, :, col] += dz_n * fl
        else:
            if (source_face == "back" and window.owns_back) or (
                source_face == "front" and window.owns_front
            ):
                z_idx = 0 if source_face == "back" else Nz - 1
                for rs in eligible:
                    sl = slice(rs.node_row_start, rs.node_row_end + 1)
                    fl = _yx_face_load(rs)
                    raw_ls1[sl, z_idx, :] += dx_n * fl
                    raw_ls2[sl, z_idx, :] += dy_n * fl
                    raw_ls3[sl, z_idx, :] += dz_n * fl
        if halo_add is not None:
            halo_add(raw_ls1)
            halo_add(raw_ls2)
            halo_add(raw_ls3)
    elif source_kind == "acoustic_normal_acceleration":
        if source_face in ("top", "bottom"):
            rs = eligible[0]
            f_row = rs.node_row_end if source_face == "top" else rs.node_row_start
            raw_lp[f_row] += _xz_face_load()
        elif source_face in ("left", "right"):
            if (source_face == "left" and window.owns_left) or (
                source_face == "right" and window.owns_right
            ):
                col = 0 if source_face == "left" else Nx - 1
                for rs in eligible:
                    raw_lp[rs.node_row_start : rs.node_row_end + 1, :, col] += _yz_face_load(rs)
        else:
            if (source_face == "back" and window.owns_back) or (
                source_face == "front" and window.owns_front
            ):
                z_idx = 0 if source_face == "back" else Nz - 1
                for rs in eligible:
                    raw_lp[rs.node_row_start : rs.node_row_end + 1, z_idx, :] += _yx_face_load(rs)
        if halo_add is not None:
            halo_add(raw_lp)
    else:
        # acoustic_pressure: Dirichlet boundary lifting
        pres_field = np.zeros((Ny_f, Nz, Nx), dtype=np.float64)
        drive = np.zeros((Ny_f, Nz, Nx), dtype=bool)
        if source_face in ("top", "bottom"):
            rs = eligible[0]
            f_row = rs.node_row_end if source_face == "top" else rs.node_row_start
            drive[f_row, :, :] = True
            if profile == "uniform":
                pres_field[f_row] = 1.0
            elif profile == "line_z":
                dx = x_nodes - source_x
                if glob_px and plate_len > 0.0:
                    dx = dx - plate_len * np.round(dx / plate_len)
                pres_field[f_row] = np.exp(-0.5 * (dx / sigma) ** 2)[None, :]
            elif profile == "piston":
                dx = x_nodes - source_x
                dz = z_nodes - source_z
                if glob_px and plate_len > 0.0:
                    dx = dx - plate_len * np.round(dx / plate_len)
                if glob_pz and plate_wid > 0.0:
                    dz = dz - plate_wid * np.round(dz / plate_wid)
                pres_field[f_row] = ((dz[:, None] ** 2 + dx[None, :] ** 2) <= piston_r**2).astype(
                    np.float64
                )
            else:
                dx = x_nodes - source_x
                dz = z_nodes - source_z
                if glob_px and plate_len > 0.0:
                    dx = dx - plate_len * np.round(dx / plate_len)
                if glob_pz and plate_wid > 0.0:
                    dz = dz - plate_wid * np.round(dz / plate_wid)
                pres_field[f_row] = np.exp(
                    -0.5 * ((dz[:, None] ** 2 + dx[None, :] ** 2) / (sigma * sigma))
                )
        elif source_face in ("left", "right"):
            if (source_face == "left" and window.owns_left) or (
                source_face == "right" and window.owns_right
            ):
                col = 0 if source_face == "left" else Nx - 1
                dz = z_nodes - source_z
                if glob_pz and plate_wid > 0.0:
                    dz = dz - plate_wid * np.round(dz / plate_wid)
                for rs in eligible:
                    sl = slice(rs.node_row_start, rs.node_row_end + 1)
                    drive[sl, :, col] = True
                    if profile in ("uniform", "line_z"):
                        pres_field[sl, :, col] = 1.0
                    elif profile == "piston":
                        dy = _region_y_nodes(rs) - load_y
                        pres_field[sl, :, col] = (
                            (dy[:, None] ** 2 + dz[None, :] ** 2) <= piston_r**2
                        ).astype(np.float64)
                    else:
                        pres_field[sl, :, col] = np.exp(-0.5 * (dz / sigma) ** 2)[None, :]
        else:
            if (source_face == "back" and window.owns_back) or (
                source_face == "front" and window.owns_front
            ):
                z_idx = 0 if source_face == "back" else Nz - 1
                dx = x_nodes - source_x
                if glob_px and plate_len > 0.0:
                    dx = dx - plate_len * np.round(dx / plate_len)
                for rs in eligible:
                    sl = slice(rs.node_row_start, rs.node_row_end + 1)
                    drive[sl, z_idx, :] = True
                    if profile == "uniform":
                        pres_field[sl, z_idx, :] = 1.0
                    elif profile == "piston":
                        dy = _region_y_nodes(rs) - load_y
                        pres_field[sl, z_idx, :] = (
                            (dy[:, None] ** 2 + dx[None, :] ** 2) <= piston_r**2
                        ).astype(np.float64)
                    else:
                        pres_field[sl, z_idx, :] = np.exp(-0.5 * (dx / sigma) ** 2)[None, :]

        if np.any(drive & (free_p_mask == 0)):
            raise ValueError(
                "Driven pressure intersects a pressure-release boundary; "
                "prescribe compatible boundary data on shared nodes"
            )
        free_p_mask[drive] = 0
        # Lift C * p_D into solid u2 (exact collocated diagonal M_xz * p_D)
        m_xz = wz[:, None] * wx[None, :]
        for _, s_row, f_row, sign, _ in interfaces:
            if np.any(pres_field[f_row] != 0.0):
                raw_ls2[s_row] -= sign * m_xz * pres_field[f_row]
        lift_kp = _apply_fluid_phys_op_3d(model, pres_field, include_k=True, include_d=False)
        if halo_add is not None:
            halo_add(lift_kp)
        raw_lp -= lift_kp
        if fluid_has_damping:
            if halo_add is None:
                raw_lp_dp = _apply_fluid_phys_op_3d(
                    model, pres_field, include_k=False, include_d=True
                )
            else:
                # Diagonal damping is already exact globally; only beta-sponge needs seam exchange.
                lift_dp_all = _apply_fluid_phys_op_3d(
                    model, pres_field, include_k=False, include_d=True
                )
                m_diag = wy_p[:, None, None] * wz[None, :, None] * wx[None, None, :]
                diag_part = np.zeros_like(pres_field)
                if alpha_sp != 0.0:
                    g_tot = (
                        f_gy_node[:, None, None] + gz_node[None, :, None] + gx_node[None, None, :]
                    )
                    diag_part += (alpha_sp * g_tot * m_diag) * pres_field
                if has_f_rad:
                    if np.any(rad_y_diag != 0.0):
                        diag_part += (rad_y_diag[:, None, None] * m_diag) * pres_field
                    if np.any(rad_left_diag != 0.0):
                        diag_part[:, :, 0] += (
                            rad_left_diag[:, None] * m_diag[:, :, 0]
                        ) * pres_field[:, :, 0]
                    if np.any(rad_right_diag != 0.0):
                        diag_part[:, :, -1] += (
                            rad_right_diag[:, None] * m_diag[:, :, -1]
                        ) * pres_field[:, :, -1]
                    if np.any(rad_back_diag != 0.0):
                        diag_part[:, 0, :] += (
                            rad_back_diag[:, None] * m_diag[:, 0, :]
                        ) * pres_field[:, 0, :]
                    if np.any(rad_front_diag != 0.0):
                        diag_part[:, -1, :] += (
                            rad_front_diag[:, None] * m_diag[:, -1, :]
                        ) * pres_field[:, -1, :]
                beta_part = lift_dp_all - diag_part
                halo_add(beta_part)
                raw_lp_dp = diag_part + beta_part

    model.load_y = float(load_y)
    model.has_f_dir = bool(Ny_f > 0 and np.any(free_p_mask == 0))
    model.n_fluid_dofs = int(np.count_nonzero(free_p_mask))
    if window.is_global_domain and model.ndofs_global == 0:
        raise ValueError("The configured 3D wave system has no active unknowns")
    model.pres_field = pres_field

    if Ny_s > 0:
        inv_ms_3d = (
            inv_sqrt_wy_s[:, None, None] * inv_sqrt_wz[None, :, None] * inv_sqrt_wx[None, None, :]
        )
        lu1 = raw_ls1 * inv_ms_3d
        lu2 = raw_ls2 * inv_ms_3d
        lu3 = raw_ls3 * inv_ms_3d
        if has_s_dir:
            lu1 *= free_uy[0, :, None, None] * free_uz[0, None, :, None] * free_ux[0, None, None, :]
            lu2 *= free_uy[1, :, None, None] * free_uz[1, None, :, None] * free_ux[1, None, None, :]
            lu3 *= free_uy[2, :, None, None] * free_uz[2, None, :, None] * free_ux[2, None, None, :]
        model.load_u1 = lu1 if np.any(lu1 != 0.0) else None
        model.load_u2 = lu2 if np.any(lu2 != 0.0) else None
        model.load_u3 = lu3 if np.any(lu3 != 0.0) else None

    if Ny_f > 0:
        inv_mp_3d = (
            inv_sqrt_wy_p[:, None, None] * inv_sqrt_wz[None, :, None] * inv_sqrt_wx[None, None, :]
        )
        lp0 = (raw_lp * free_p_mask) * inv_mp_3d
        ldp = (raw_lp_dp * free_p_mask) * inv_mp_3d
        model.load_p0 = lp0 if np.any(lp0 != 0.0) else None
        model.load_dp = ldp if np.any(ldp != 0.0) else None

    # 8. Exact 3D sensor interpolation weights (all 4 observables, 1D line or arbitrary 3D layout)
    sensor_spec = resolve_structured_sensors(
        cfg_dict,
        summary_dict,
        regions,
        tol,
        dim=3,
        field_layout=field_layout,
        load_y=load_y,
        plate_width=plate_wid,
    )
    pts_all = sensor_spec.coords
    n_sensors_global = len(pts_all)
    observable = sensor_spec.observable
    model.sensor_grid_shape = sensor_spec.grid_shape
    model.sensor_region = dict(sensor_spec.primary_region)
    model.observable = observable
    model.sensor_y = sensor_spec.sensor_y
    assert sensor_spec.sensor_z is not None
    model.sensor_z = sensor_spec.sensor_z

    if n_sensors_global > 0:
        sx_all = pts_all[:, 0]
        sz_all = pts_all[:, 2]
        ex_all, xi_all = locate_axis_cells_1d(sx_all, hx, window.nx_glob)
        ez_all, zeta_all = locate_axis_cells_1d(sz_all, hz, window.nz_glob)

        if window.is_global_domain:
            local_sensor_ids = np.arange(n_sensors_global, dtype=np.int64)
        else:
            owned_mask = (
                (ex_all >= window.ex0)
                & (ex_all < window.ex0 + nx)
                & (ez_all >= window.ez0)
                & (ez_all < window.ez0 + nz)
            )
            local_sensor_ids = np.flatnonzero(owned_mask).astype(np.int64)
    else:
        ex_all = ez_all = np.empty(0, dtype=np.int64)
        xi_all = zeta_all = np.empty(0, dtype=np.float64)
        local_sensor_ids = np.empty(0, dtype=np.int64)

    n_loc_s = len(local_sensor_ids)
    model.sensor_coords = (
        pts_all
        if window.is_global_domain
        else (pts_all[local_sensor_ids] if n_loc_s > 0 else np.empty((0, 3)))
    )
    model.sensor_x = (
        sensor_spec.sensor_x
        if window.is_global_domain
        else (model.sensor_coords[:, 0].copy() if n_loc_s > 0 else np.empty(0))
    )

    if n_loc_s > 0:
        ex_l = ex_all[local_sensor_ids]
        ez_l = ez_all[local_sensor_ids]
        xi_s = xi_all[local_sensor_ids]
        zeta_s = zeta_all[local_sensor_ids]
        eta_s = sensor_spec.eta[local_sensor_ids]
        hy_s = sensor_spec.hy[local_sensor_ids]
        rho_s = sensor_spec.densities[local_sensor_ids]
        reg_idx_l = sensor_spec.region_indices[local_sensor_ids]
        y_elem_l = sensor_spec.y_element_local[local_sensor_ids]

        sens_xbase = ((ex_l - window.ex0) * degree).astype(np.int32)
        sens_zbase = ((ez_l - window.ez0) * degree).astype(np.int32)
        sens_ybase = np.array(
            [
                regions[int(ri)].node_row_start + int(ey) * degree
                for ri, ey in zip(reg_idx_l, y_elem_l, strict=True)
            ],
            dtype=np.int32,
        )

        wx_s, dwx_ref = _eval_lagrange_1d(degree, xi_s)
        wy_s_arr, dwy_ref = _eval_lagrange_1d(degree, eta_s)
        wz_s, dwz_ref = _eval_lagrange_1d(degree, zeta_s)

        model.sensor_regions = tuple(sensor_spec.region_names[int(i)] for i in local_sensor_ids)
        model.sens_xbase = sens_xbase
        model.sens_ybase = sens_ybase
        model.sens_zbase = sens_zbase
        model.sens_wx = wx_s
        model.sens_wy = wy_s_arr
        model.sens_wz = wz_s

        if observable == "particle_velocity":
            inv_rho_f = -1.0 / rho_s
            dwx_s = (inv_rho_f / hx)[:, None] * dwx_ref
            dwy_s = (inv_rho_f / hy_s)[:, None] * dwy_ref
            dwz_s = (inv_rho_f / hz)[:, None] * dwz_ref
            model.sens_dwx = dwx_s
            model.sens_dwy = dwy_s
            model.sens_dwz = dwz_s
            if pres_field is not None:
                pgx = np.zeros(n_loc_s, dtype=np.float64)
                pgy = np.zeros(n_loc_s, dtype=np.float64)
                pgz = np.zeros(n_loc_s, dtype=np.float64)
                for k in range(n_loc_s):
                    xi_idx = (
                        (sens_xbase[k] + np.arange(p1)) % Nx
                        if loc_px
                        else sens_xbase[k] + np.arange(p1)
                    )
                    zi_idx = (
                        (sens_zbase[k] + np.arange(p1)) % Nz
                        if loc_pz
                        else sens_zbase[k] + np.arange(p1)
                    )
                    yi_idx = sens_ybase[k] + np.arange(p1)
                    patch = pres_field[np.ix_(yi_idx, zi_idx, xi_idx)]
                    pgx[k] = float(np.einsum("i,j,k,ijk->", wy_s_arr[k], wz_s[k], dwx_s[k], patch))
                    pgy[k] = float(np.einsum("i,j,k,ijk->", dwy_s[k], wz_s[k], wx_s[k], patch))
                    pgz[k] = float(np.einsum("i,j,k,ijk->", wy_s_arr[k], dwz_s[k], wx_s[k], patch))
                if np.any(pgx != 0.0) or np.any(pgy != 0.0) or np.any(pgz != 0.0):
                    model.sens_pres_grad_x = pgx
                    model.sens_pres_grad_y = pgy
                    model.sens_pres_grad_z = pgz
        elif observable == "pressure" and pres_field is not None:
            pval = np.zeros(n_loc_s, dtype=np.float64)
            for k in range(n_loc_s):
                xi_idx = (
                    (sens_xbase[k] + np.arange(p1)) % Nx
                    if loc_px
                    else sens_xbase[k] + np.arange(p1)
                )
                zi_idx = (
                    (sens_zbase[k] + np.arange(p1)) % Nz
                    if loc_pz
                    else sens_zbase[k] + np.arange(p1)
                )
                yi_idx = sens_ybase[k] + np.arange(p1)
                patch = pres_field[np.ix_(yi_idx, zi_idx, xi_idx)]
                pval[k] = float(np.einsum("i,j,k,ijk->", wy_s_arr[k], wz_s[k], wx_s[k], patch))
            if np.any(pval != 0.0):
                model.sens_pres_val = pval

    return model, local_sensor_ids, pts_all, x_nodes, z_nodes


def build_matrix_free_model_3d(
    cfg: Mapping[str, Any], summary: Mapping[str, Any] | None = None
) -> StructuredWaveModel3D:
    """Construct a :class:`StructuredWaveModel3D` directly from resolved config in pure NumPy."""
    cfg_dict = dict(cfg) if "_config_source" in cfg else parse_and_resolve_config(custom_cfg=cfg)
    if int(cfg_dict.get("dimension", 2)) != 3:
        raise ValueError("build_matrix_free_model_3d requires geometry.dimension=3")
    if str(cfg_dict.get("mesh_source", "layered")).strip().lower() != "layered":
        raise ValueError("StructuredWaveModel3D supports structured layered meshes only")
    summary_dict = dict(summary) if summary is not None else structure_from_config(cfg_dict)
    degree = int(cfg_dict["degree"])
    if degree not in (1, 2, 3, 4, 5):
        raise ValueError(f"StructuredWaveModel3D supports Q1-Q5 elements; got degree={degree}")
    quadrature = resolve_quadrature(degree, cfg_dict.get("quadrature", "auto"), dim=3)
    if quadrature != "gll":
        raise ValueError(
            "StructuredWaveModel3D requires collocated GLL quadrature ('gll' or 'auto')"
        )

    layout = compute_mesh_layout(cfg_dict, summary_dict)
    boundary_spec = resolve_structured_boundaries(cfg_dict, summary_dict, layout)
    nx, nz = int(layout.nx), int(layout.nz)
    window = _HorizontalWindow3D(
        ex0=0,
        nx_loc=nx,
        nx_glob=nx,
        ez0=0,
        nz_loc=nz,
        nz_glob=nz,
        local_periodic_x=boundary_spec.periodic_x,
        local_periodic_z=boundary_spec.periodic_z,
        global_periodic_x=boundary_spec.periodic_x,
        global_periodic_z=boundary_spec.periodic_z,
        owns_left=True,
        owns_right=True,
        owns_back=True,
        owns_front=True,
        is_global_domain=True,
    )
    model, _, _, _, _ = _build_structured_model_3d_window(
        cfg_dict,
        summary_dict,
        layout,
        boundary_spec,
        window,
        degree=degree,
        quadrature=quadrature,
        halo_add=None,
    )
    return model
