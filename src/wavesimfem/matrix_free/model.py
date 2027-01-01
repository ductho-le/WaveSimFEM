"""Structured Q1-Q5 finite-element / GLL spectral-element model, 1D Lagrange tables, forcing, and physical operators."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.materials import (
    MeshLayout,
    _gll_1d,
    compute_mesh_layout,
    mesh_vertical_tolerance,
    resolve_quadrature,
    structure_from_config,
)
from wavesimfem.matrix_free._model_2d_ops import (
    _apply_1d_mass_x as _apply_1d_mass_x,
)
from wavesimfem.matrix_free._model_2d_ops import (
    _apply_1d_mass_y_slab as _apply_1d_mass_y_slab,
)
from wavesimfem.matrix_free._model_2d_ops import (
    _apply_fluid_phys_op as _apply_fluid_phys_op,
)
from wavesimfem.matrix_free._model_2d_ops import (
    _apply_solid_phys_op as _apply_solid_phys_op,
)
from wavesimfem.matrix_free._model_2d_ops import (
    _fluid_cells_contract as _fluid_cells_contract,
)
from wavesimfem.matrix_free._model_2d_ops import (
    _mass_cells_contract as _mass_cells_contract,
)
from wavesimfem.matrix_free._model_2d_ops import (
    _ref_1d_basis as _ref_1d_basis,
)
from wavesimfem.matrix_free._model_2d_ops import (
    _scatter_slab_cells as _scatter_slab_cells,
)
from wavesimfem.matrix_free._model_2d_ops import (
    _solid_cells_contract as _solid_cells_contract,
)
from wavesimfem.numerics import check_grid_index_bounds
from wavesimfem.sources import acoustic_waveform_vec, source_signal
from wavesimfem.spec import (
    eval_axis_sponge_1d,
    eval_vertical_sponge_1d,
    locate_axis_cells_1d,
    resolve_structured_boundaries,
    resolve_structured_sensors,
    resolve_structured_source,
)

_acoustic_waveform_vec = acoustic_waveform_vec

__all__ = [
    "RegionSlice",
    "SlabSlice",
    "StructuredWaveModel",
    "build_matrix_free_model",
]


# ---------------------------------------------------------------------------
# 1D GLL Coordinates, Lagrange Evaluation, and Weighted Quadrature Tables
# ---------------------------------------------------------------------------
def _cell_gll_coords_1d(
    degree: int, cell_starts: np.ndarray, cell_widths: np.ndarray
) -> np.ndarray:
    """Exact 1D physical GLL node coordinates along a contiguous cell sequence."""
    n_cells = len(cell_starts)
    if n_cells == 0:
        return np.empty(0, dtype=np.float64)
    nodes, _, _ = _gll_1d(degree)
    coords = np.empty(degree * n_cells + 1, dtype=np.float64)
    for a in range(degree):
        coords[a : degree * n_cells : degree] = cell_starts + cell_widths * nodes[a]
    coords[-1] = cell_starts[-1] + cell_widths[-1]
    return coords


def _eval_lagrange_1d(degree: int, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 1D GLL Lagrange basis ``L`` and derivatives ``dL/dxi`` at ``xi`` on ``[0, 1]``."""
    xi_arr = np.asarray(xi, dtype=np.float64)
    if degree == 1:
        L = np.stack([1.0 - xi_arr, xi_arr], axis=-1)
        dL = np.stack([-np.ones_like(xi_arr), np.ones_like(xi_arr)], axis=-1)
        return L, dL
    if degree == 2:
        L0 = (1.0 - xi_arr) * (1.0 - 2.0 * xi_arr)
        L1 = 4.0 * xi_arr * (1.0 - xi_arr)
        L2 = xi_arr * (2.0 * xi_arr - 1.0)
        dL0 = 4.0 * xi_arr - 3.0
        dL1 = 4.0 - 8.0 * xi_arr
        dL2 = 4.0 * xi_arr - 1.0
        return np.stack([L0, L1, L2], axis=-1), np.stack([dL0, dL1, dL2], axis=-1)
    if degree < 1:
        raise ValueError(f"Element degree must be >= 1, got degree={degree}")
    nodes, _, _ = _gll_1d(degree)
    n1 = len(nodes)
    L = np.ones((*xi_arr.shape, n1), dtype=np.float64)
    dL = np.zeros((*xi_arr.shape, n1), dtype=np.float64)
    for i in range(n1):
        for j in range(n1):
            if j != i:
                L[..., i] *= (xi_arr - nodes[j]) / (nodes[i] - nodes[j])
        for k in range(n1):
            if k == i:
                continue
            prod = np.full(xi_arr.shape, 1.0 / (nodes[i] - nodes[k]), dtype=np.float64)
            for j in range(n1):
                if j != i and j != k:
                    prod *= (xi_arr - nodes[j]) / (nodes[i] - nodes[j])
            dL[..., i] += prod
    return L, dL


@lru_cache(maxsize=16)
def _quadrature_1d(degree: int, nq: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gauss-Legendre rule on ``[0, 1]``: ``(tq, wq, L_q, dL_q)`` (read-only cached arrays)."""
    xi_ref, w_ref = leggauss(nq)
    tq = 0.5 * (1.0 + xi_ref)
    wq = 0.5 * w_ref
    L_q, dL_q = _eval_lagrange_1d(degree, tq)
    for arr in (tq, wq, L_q, dL_q):
        arr.setflags(write=False)
    return tq, wq, L_q, dL_q


def _build_1d_weighted_tables(
    degree: int,
    cell_starts: np.ndarray,
    cell_widths: np.ndarray,
    weight_fn: Callable[[np.ndarray], np.ndarray],
    *,
    quadrature: str = "exact",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-cell ``(has_w, sm, sk, sg)`` using exact GL or collocated GLL quadrature.

    Returns
    -------
    has_w : (n_cells,) int8
    sm, sk, sg : (n_cells, P1, P1) float64
        ``sm[e, a, b] = int_0^1 w(x_e(xi)) L_a L_b dxi``,
        ``sk[e, a, b] = int_0^1 w(x_e(xi)) L_a' L_b' dxi``,
        ``sg[e, a, b] = int_0^1 w(x_e(xi)) L_a L_b' dxi``.
    """
    n_cells = len(cell_starts)
    p1 = degree + 1
    if n_cells == 0:
        empty = np.zeros((0, p1, p1), dtype=np.float64)
        return np.zeros(0, dtype=np.int8), empty, empty.copy(), empty.copy()

    quad = resolve_quadrature(degree, quadrature)
    if quad == "gll":
        nodes, wq, d1 = _gll_1d(degree)
        x_q = cell_starts[:, None] + cell_widths[:, None] * nodes[None, :]
        val_q = np.asarray(weight_fn(x_q), dtype=np.float64)
        active = np.any(val_q != 0.0, axis=1)
        has_w = active.astype(np.int8)
        sm = np.zeros((n_cells, p1, p1), dtype=np.float64)
        sk = np.zeros((n_cells, p1, p1), dtype=np.float64)
        sg = np.zeros((n_cells, p1, p1), dtype=np.float64)
        if np.any(active):
            w_eff = val_q[active] * wq[None, :]  # (n_active, p1)
            idx = np.arange(p1)
            sm_act = np.zeros((w_eff.shape[0], p1, p1), dtype=np.float64)
            sm_act[:, idx, idx] = w_eff
            sm[active] = sm_act
            sk[active] = np.einsum("eq,qa,qb->eab", w_eff, d1, d1)
            sg[active] = w_eff[:, :, None] * d1[None, :, :]
        return has_w, sm, sk, sg

    nq = 4 + degree
    tq, wq, L_q, dL_q = _quadrature_1d(degree, nq)
    # Physical quadrature points: (n_cells, nq)
    x_q = cell_starts[:, None] + cell_widths[:, None] * tq[None, :]
    val_q = np.asarray(weight_fn(x_q), dtype=np.float64)
    active = np.any(val_q != 0.0, axis=1)
    has_w = active.astype(np.int8)

    sm = np.zeros((n_cells, p1, p1), dtype=np.float64)
    sk = np.zeros((n_cells, p1, p1), dtype=np.float64)
    sg = np.zeros((n_cells, p1, p1), dtype=np.float64)
    if np.any(active):
        w_eff = val_q[active] * wq[None, :]  # (n_active, nq)
        sm[active] = np.einsum("eq,qa,qb->eab", w_eff, L_q, L_q)
        sk[active] = np.einsum("eq,qa,qb->eab", w_eff, dL_q, dL_q)
        sg[active] = np.einsum("eq,qa,qb->eab", w_eff, L_q, dL_q)
    return has_w, sm, sk, sg


def _build_1d_gaussian_load(
    degree: int, nx: int, hx: float, source_x: float, sigma: float, *, nq: int | None = None
) -> np.ndarray:
    """Exact 1D FE load vector ``int_0^L exp(-(x - x0)^2 / (2 sigma^2)) L_i(x) dx``."""
    nq_use = (4 + degree) if nq is None else int(nq)
    tq, wq, L_q, _ = _quadrature_1d(degree, nq_use)
    starts = np.arange(nx, dtype=np.float64) * hx
    x_q = starts[:, None] + hx * tq[None, :]
    prof = np.exp(-((x_q - source_x) ** 2) / (2.0 * sigma * sigma))
    elem_load = (prof * (hx * wq[None, :])) @ L_q  # (nx, P1)
    Nx = degree * nx + 1
    out = np.zeros(Nx, dtype=np.float64)
    for a in range(degree + 1):
        out[a : a + degree * nx : degree] += elem_load[:, a]
    return out


# ---------------------------------------------------------------------------
# Pure-NumPy Source Waveforms (vectorized implementation lives in sources.py)
# ---------------------------------------------------------------------------
def _precompute_source_table(
    cfg: Mapping[str, Any],
    dt: float,
    n_steps: int,
    field_layout: bool,
    *,
    n_stages: int = 4,
    impulse_mode: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Precompute ``(src_table, pres_g_steps, pres_I_steps)`` for explicit stepping.

    When ``impulse_mode=False`` (standard RK4 / central_diff):
      - ``acoustic_pressure`` stores ``(amp * g, -amp * g')`` (2 columns).
      - All other source kinds store ``(amp * g,)`` (1 column).

    When ``impulse_mode=True`` (Proposition 2 pressure-impulse ``rkl2_split``):
      - ``traction`` / ``body_force`` stores ``(amp * g,)`` (1 column).
      - ``acoustic_volume`` / ``acoustic_normal_acceleration`` stores
        ``(amp * g, amp * I_g)`` (2 columns; fluid uses col 1).
      - ``acoustic_pressure`` stores ``(amp * g, amp * I_g, -amp * (g - g(0)))``
        (3 columns; solid uses col 0, fluid ``load_p0`` uses col 1, fluid
        ``load_dp`` uses col 2), where ``I_g(t) = int_0^t g(tau) dtau`` is
        integrated per half-step with 4-point Gauss-Legendre quadrature.
    """
    steps = np.arange(n_steps, dtype=np.float64)
    c_stage = (
        np.array([0.0, 0.5, 0.5, 1.0], dtype=np.float64)
        if n_stages == 4
        else np.array([0.0], dtype=np.float64)
    )
    t_stages = (steps[:, None] + c_stage[None, :]) * dt  # (n_steps, n_stages)
    source_kind = cfg.get("source_kind", "traction")

    if not field_layout or source_kind in ("traction", "body_force"):
        amp = float(cfg["traction_max"])
        if amp == 0.0:
            g = np.zeros_like(t_stages)
        else:
            g = amp * np.asarray(
                source_signal(t_stages, cfg["source_type"], cfg["f_center"], cfg.get("n_cycles")),
                dtype=np.float64,
            )
        return g[:, :, None], None, None

    amp = float(cfg["source_amplitude"])

    def _cumulative_halfstep_integral() -> np.ndarray:
        """Exact 4-point GL integral of ``amp * g(tau)`` at every ``0.5 * m * dt``."""
        out = np.zeros(2 * n_steps + 1, dtype=np.float64)
        if amp == 0.0 or n_steps == 0:
            return out
        xi_gl, w_gl = leggauss(4)
        tq = 0.5 * (1.0 + xi_gl)
        wq = 0.5 * w_gl
        h = 0.5 * dt
        starts = np.arange(2 * n_steps, dtype=np.float64) * h
        t_quad = starts[:, None] + h * tq[None, :]  # (2*n_steps, 4)
        g_quad, _, _ = _acoustic_waveform_vec(t_quad, cfg)
        inc = (amp * h) * (g_quad @ wq)
        out[1:] = np.cumsum(inc)
        return out

    if impulse_mode:
        I_half = _cumulative_halfstep_integral()
        if n_stages == 4:
            I_stages = np.stack(
                [I_half[0:-2:2], I_half[1:-1:2], I_half[1:-1:2], I_half[2::2]], axis=1
            )
        else:
            I_stages = I_half[0:-1:2][:, None]
        if source_kind != "acoustic_pressure":
            table = np.zeros((n_steps, n_stages, 2), dtype=np.float64)
            if amp != 0.0:
                g, _, _ = _acoustic_waveform_vec(t_stages, cfg)
                table[:, :, 0] = amp * g
                table[:, :, 1] = I_stages
            return table, None, None

        table = np.zeros((n_steps, n_stages, 3), dtype=np.float64)
        t_nodes = np.arange(n_steps + 1, dtype=np.float64) * dt
        if amp != 0.0:
            g, _, _ = _acoustic_waveform_vec(t_stages, cfg)
            g_nodes = amp * _acoustic_waveform_vec(t_nodes, cfg)[0]
            g0 = float(g_nodes[0])
            table[:, :, 0] = amp * g
            table[:, :, 1] = I_stages
            table[:, :, 2] = -(amp * g - g0)
        else:
            g_nodes = np.zeros(n_steps + 1, dtype=np.float64)
        pres_I = I_half[0::2].copy()
        return table, g_nodes, pres_I

    if source_kind != "acoustic_pressure":
        table = np.zeros((n_steps, n_stages, 1), dtype=np.float64)
        if amp != 0.0:
            g, _, _ = _acoustic_waveform_vec(t_stages, cfg)
            table[:, :, 0] = amp * g
        return table, None, None

    table = np.zeros((n_steps, n_stages, 2), dtype=np.float64)
    if amp != 0.0:
        g, dg, _ = _acoustic_waveform_vec(t_stages, cfg)
        table[:, :, 0] = amp * g
        table[:, :, 1] = -amp * dg

    # Exact Simpson boundary integral matching acoustics.py:
    #   I[k+1] = I[k] + amp * dt/6 * (g(k*dt) + 4*g((k+0.5)*dt) + g((k+1)*dt))
    t_nodes = np.arange(n_steps + 1, dtype=np.float64) * dt
    g_nodes = amp * _acoustic_waveform_vec(t_nodes, cfg)[0] if amp != 0.0 else np.zeros(n_steps + 1)
    if n_stages == 4:
        g_mid = table[:, 1, 0]  # amp * g((k + 0.5) * dt)
    else:
        t_mid = (steps + 0.5) * dt
        g_mid = amp * _acoustic_waveform_vec(t_mid, cfg)[0] if amp != 0.0 else np.zeros(n_steps)
    increments = (dt / 6.0) * (g_nodes[:-1] + 4.0 * g_mid + g_nodes[1:])
    pres_I = np.zeros(n_steps + 1, dtype=np.float64)
    pres_I[1:] = np.cumsum(increments)
    return table, g_nodes, pres_I


def _normalize_precision(precision: str) -> str:
    """Validate and normalize precision string to ``'double'`` or ``'single'``."""
    prec = str(precision).lower().strip()
    if prec not in ("double", "single"):
        raise ValueError(f"precision must be 'double' or 'single', got {precision!r}")
    return prec


# ---------------------------------------------------------------------------
# Structured Model Representation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RegionSlice:
    """Index extents of one physical material region within its field grid."""

    index: int
    name: str
    is_fluid: bool
    y_bot: float
    y_top: float
    ny: int
    hy: float
    slab_id: int
    cell_row_start: int
    cell_row_end: int
    node_row_start: int
    node_row_end: int  # inclusive
    region: Mapping[str, Any]


@dataclass(frozen=True)
class SlabSlice:
    """Contiguous run of same-field regions sharing nodal rows."""

    slab_id: int
    is_fluid: bool
    cell_row_start: int
    cell_row_end: int
    node_row_start: int
    node_row_end: int  # inclusive


@dataclass
class StructuredWaveModel:
    """Complete matrix-free representation of a structured Q1-Q5 layered model."""

    cfg: dict[str, Any]
    summary: dict[str, Any]
    layout: MeshLayout
    field_layout: bool
    degree: int
    quadrature: str  # "exact" or "gll"
    nx: int
    Nx: int
    hx: float
    Ny_s: int
    Ny_f: int
    ny_s_cells: int
    ny_f_cells: int
    n_solid_dofs: int
    n_fluid_dofs: int  # free pressure DOFs (after Dirichlet elimination)
    n_fluid_all_dofs: int  # all active fluid nodes (including Dirichlet)

    regions: list[RegionSlice]
    solid_slabs: list[SlabSlice]
    fluid_slabs: list[SlabSlice]

    # Rank-1 pre-elimination lumped mass factors
    wx: np.ndarray  # (Nx,)
    wy_s: np.ndarray  # (Ny_s,)
    wy_p: np.ndarray  # (Ny_f,)
    inv_sqrt_wx: np.ndarray  # (Nx,)
    inv_sqrt_wy_s: np.ndarray  # (Ny_s,)
    inv_sqrt_wy_p: np.ndarray  # (Ny_f,)

    # Solid cell / row mappings & properties
    s_cell_lo: np.ndarray  # (Ny_s,) int32
    s_cell_hi: np.ndarray  # (Ny_s,) int32
    s_cell_node_base: np.ndarray  # (ny_s_cells,) int32
    s_cell_hy: np.ndarray  # (ny_s_cells,) float64
    s_cell_rho: np.ndarray  # (ny_s_cells,) float64
    s_cell_D: np.ndarray  # (ny_s_cells, 6) float64 [D11, D12, D16, D22, D26, D66]
    s_cell_Dv: np.ndarray  # (ny_s_cells, 6) float64
    s_cell_has_visco: np.ndarray  # (ny_s_cells,) int8
    s_cell_has_gy: np.ndarray  # (ny_s_cells,) int8
    s_sy_m: np.ndarray  # (ny_s_cells, P1, P1)
    s_sy_k: np.ndarray  # (ny_s_cells, P1, P1)
    s_sy_g: np.ndarray  # (ny_s_cells, P1, P1)

    # Fluid cell / row mappings & properties
    f_cell_lo: np.ndarray  # (Ny_f,) int32
    f_cell_hi: np.ndarray  # (Ny_f,) int32
    f_cell_node_base: np.ndarray  # (ny_f_cells,) int32
    f_cell_hy: np.ndarray  # (ny_f_cells,) float64
    f_cell_inv_K: np.ndarray  # (ny_f_cells,) float64
    f_cell_inv_rho: np.ndarray  # (ny_f_cells,) float64
    f_cell_has_gy: np.ndarray  # (ny_f_cells,) int8
    f_sy_m: np.ndarray  # (ny_f_cells, P1, P1)
    f_sy_k: np.ndarray  # (ny_f_cells, P1, P1)
    free_p_mask: np.ndarray  # (Ny_f, Nx) int8 (1=free, 0=constrained)
    rad_horiz: np.ndarray  # (Ny_f,) float64
    rad_left: np.ndarray  # (ny_f_cells,) float64
    rad_right: np.ndarray  # (ny_f_cells,) float64

    # Shared x-direction ALID sponge tables
    alpha_sp: float
    beta_sp: float
    col_has_gx: np.ndarray  # (nx,) int8
    sx_m: np.ndarray  # (nx, P1, P1)
    sx_k: np.ndarray  # (nx, P1, P1)
    sx_g: np.ndarray  # (nx, P1, P1)
    gx_node: np.ndarray  # (Nx,) float64 pointwise sponge indicator at GLL x-nodes
    s_gy_node: np.ndarray  # (Ny_s,) float64 pointwise sponge indicator at solid GLL y-nodes
    f_gy_node: np.ndarray  # (Ny_f,) float64 pointwise sponge indicator at fluid GLL y-nodes
    solid_has_damping: bool
    fluid_has_damping: bool

    # Fluid-solid horizontal interfaces
    n_ifaces: int
    s_iface_fluid_row: np.ndarray  # (Ny_s,) int32 (-1 if none)
    s_iface_slot: np.ndarray  # (Ny_s,) int32 (-1 if none)
    s_iface_sign: np.ndarray  # (Ny_s,) float64 (0, +1, -1)
    f_iface_slot: np.ndarray  # (Ny_f,) int32 (-1 if none)
    f_iface_sign: np.ndarray  # (Ny_f,) float64 (0, +1, -1)
    interfaces: list[tuple[int, int, int, float]]  # (slot, s_row, f_row, sign)

    # Energy-scaled spatial forcing (already multiplied by inv_sqrt_m; None if identically 0)
    load_u1: np.ndarray | None  # (Ny_s, Nx)
    load_u2: np.ndarray | None  # (Ny_s, Nx)
    load_p0: np.ndarray | None  # (Ny_f, Nx)
    load_dp: np.ndarray | None  # (Ny_f, Nx)
    pres_field: np.ndarray | None  # (Ny_f, Nx) physical prescribed pressure p_D (unit amplitude)
    load_y: float

    # Sensors
    sensor_x: np.ndarray
    sensor_y: float
    sensor_region: dict[str, Any]
    observable: str  # "displacement", "velocity", "pressure", "particle_velocity"
    sens_xbase: np.ndarray  # (n_sensors,) int32
    sens_ybase: np.ndarray  # (n_sensors,) int32
    sens_wx: np.ndarray  # (n_sensors, P1) float64
    sens_wy: np.ndarray  # (n_sensors, P1) float64
    sens_dwx: np.ndarray | None  # (n_sensors, P1) float64 = (-1/(rho_f * hx)) * L'_x
    sens_dwy: np.ndarray | None  # (n_sensors, P1) float64 = (-1/(rho_f * hy)) * L'_y
    sens_pres_val: np.ndarray | None  # (n_sensors,) float64
    sens_pres_grad_x: np.ndarray | None  # (n_sensors,) float64
    sens_pres_grad_y: np.ndarray | None  # (n_sensors,) float64

    @property
    def ndofs_global(self) -> int:
        return self.n_solid_dofs + self.n_fluid_dofs


def _uses_field_layout_mf(cfg: Mapping[str, Any], summary: Mapping[str, Any]) -> bool:
    """Identical dispatch predicate to :func:`wavesimfem.solvers._uses_field_layout`."""
    return bool(
        summary.get("has_acoustic")
        or cfg.get("sensor_observable", "auto") not in ("auto", "displacement")
        or cfg.get("source_boundary", "auto") != "auto"
        or cfg.get("source_region") is not None
        or cfg.get("sensor_region") is not None
        or cfg.get("source_y") is not None
    )


def _voigt6(region: Mapping[str, Any]) -> np.ndarray:
    """Return ``[D11, D12, D16, D22, D26, D66]`` for any solid or regularized-elastic region."""
    if "C" in region:
        return np.asarray(region["C"], dtype=np.float64)
    lam = float(region["lmbda"])
    mu = float(region["mu"])
    return np.array([lam + 2.0 * mu, lam, 0.0, lam + 2.0 * mu, 0.0, mu], dtype=np.float64)


def _partition_structured_regions(
    regions_raw: list[dict[str, Any]],
    layout: MeshLayout,
    degree: int,
) -> tuple[list[RegionSlice], list[SlabSlice], list[SlabSlice], int, int, int, int]:
    """Partition vertical layered regions into contiguous solid slabs and fluid slabs."""
    regions: list[RegionSlice] = []
    solid_slabs: list[SlabSlice] = []
    fluid_slabs: list[SlabSlice] = []

    s_cell_cursor = 0
    s_node_cursor = 0
    f_cell_cursor = 0
    f_node_cursor = 0

    prev_is_fluid: bool | None = None
    cur_slab_cell_start = 0
    cur_slab_node_start = 0

    def _close_slab(is_fluid: bool) -> None:
        if is_fluid:
            fluid_slabs.append(
                SlabSlice(
                    slab_id=len(fluid_slabs),
                    is_fluid=True,
                    cell_row_start=cur_slab_cell_start,
                    cell_row_end=f_cell_cursor,
                    node_row_start=cur_slab_node_start,
                    node_row_end=f_node_cursor - 1,
                )
            )
        else:
            solid_slabs.append(
                SlabSlice(
                    slab_id=len(solid_slabs),
                    is_fluid=False,
                    cell_row_start=cur_slab_cell_start,
                    cell_row_end=s_cell_cursor,
                    node_row_start=cur_slab_node_start,
                    node_row_end=s_node_cursor - 1,
                )
            )

    for idx, (reg, ny_r, hy_r) in enumerate(
        zip(regions_raw, layout.ny_per_region, layout.h_y_per_region, strict=True)
    ):
        is_fl = bool(reg.get("fluid_formulation") == "acoustic")
        if prev_is_fluid is not None and is_fl != prev_is_fluid:
            _close_slab(prev_is_fluid)
        starting_new_slab = prev_is_fluid is None or is_fl != prev_is_fluid

        if is_fl:
            if starting_new_slab:
                cur_slab_cell_start = f_cell_cursor
                cur_slab_node_start = f_node_cursor
                node_start = f_node_cursor
                f_node_cursor += degree * ny_r + 1
            else:
                node_start = f_node_cursor - 1
                f_node_cursor += degree * ny_r
            cell_start = f_cell_cursor
            f_cell_cursor += ny_r
            slab_id = len(fluid_slabs)
            node_end = f_node_cursor - 1
            cell_end = f_cell_cursor
        else:
            if starting_new_slab:
                cur_slab_cell_start = s_cell_cursor
                cur_slab_node_start = s_node_cursor
                node_start = s_node_cursor
                s_node_cursor += degree * ny_r + 1
            else:
                node_start = s_node_cursor - 1
                s_node_cursor += degree * ny_r
            cell_start = s_cell_cursor
            s_cell_cursor += ny_r
            slab_id = len(solid_slabs)
            node_end = s_node_cursor - 1
            cell_end = s_cell_cursor

        regions.append(
            RegionSlice(
                index=idx,
                name=str(reg["name"]),
                is_fluid=is_fl,
                y_bot=float(reg["y_bot"]),
                y_top=float(reg["y_top"]),
                ny=int(ny_r),
                hy=float(hy_r),
                slab_id=slab_id,
                cell_row_start=cell_start,
                cell_row_end=cell_end,
                node_row_start=node_start,
                node_row_end=node_end,
                region=reg,
            )
        )
        prev_is_fluid = is_fl

    if prev_is_fluid is not None:
        _close_slab(prev_is_fluid)

    return (
        regions,
        solid_slabs,
        fluid_slabs,
        s_node_cursor,
        f_node_cursor,
        s_cell_cursor,
        f_cell_cursor,
    )


def _build_slab_maps(
    slabs: list[SlabSlice], n_nodes: int, n_cells: int, degree: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build node-to-adjacent-cell-row and cell-to-base-node-row index maps."""
    cell_lo = np.zeros(n_nodes, dtype=np.int32)
    cell_hi = np.zeros(n_nodes, dtype=np.int32)
    cell_node_base = np.zeros(n_cells, dtype=np.int32)
    for slab in slabs:
        c0, c1 = slab.cell_row_start, slab.cell_row_end
        r0 = slab.node_row_start
        ny_slab = c1 - c0
        for e_loc in range(ny_slab):
            cell_node_base[c0 + e_loc] = r0 + e_loc * degree
        for j_loc in range(degree * ny_slab + 1):
            gj = r0 + j_loc
            e_loc = j_loc // degree
            if j_loc % degree == 0:
                cell_lo[gj] = c0 + max(0, e_loc - 1)
                cell_hi[gj] = c0 + min(ny_slab - 1, e_loc)
            else:
                cell_lo[gj] = c0 + e_loc
                cell_hi[gj] = c0 + e_loc
    return cell_lo, cell_hi, cell_node_base


# ---------------------------------------------------------------------------
# Builder: Pure-NumPy Structured Model Construction
# ---------------------------------------------------------------------------
def build_matrix_free_model(
    cfg: Mapping[str, Any], summary: Mapping[str, Any] | None = None
) -> StructuredWaveModel:
    """Construct a :class:`StructuredWaveModel` directly from resolved config in pure NumPy."""
    cfg_dict = (
        dict(cfg) if "_config_source" in cfg else parse_and_resolve_config(custom_cfg=dict(cfg))
    )
    if int(cfg_dict.get("dimension", 2)) != 2:
        raise ValueError(
            "build_matrix_free_model supports 2D models only; use build_matrix_free_model_3d"
        )
    if str(cfg_dict.get("mesh_source", "layered")).strip().lower() != "layered":
        raise ValueError("engine='matrix_free' supports structured layered meshes only")
    summary_dict = dict(summary) if summary is not None else structure_from_config(cfg_dict)
    if summary_dict.get("has_poroelastic", False):
        raise ValueError(
            "build_matrix_free_model does not support poroelastic regions; "
            "use build_problem() or wavesimfem._poro.model.build_poro_model()."
        )
    degree = int(cfg_dict["degree"])
    if degree not in (1, 2, 3, 4, 5):
        raise ValueError(
            f"engine='matrix_free' supports Q1-Q5 elements (degree 1..5); got degree={degree}"
        )
    quadrature = resolve_quadrature(degree, cfg_dict.get("quadrature", "auto"))

    layout = compute_mesh_layout(cfg_dict, summary_dict)
    boundary_spec = resolve_structured_boundaries(cfg_dict, summary_dict, layout)
    field_layout = _uses_field_layout_mf(cfg_dict, summary_dict)
    tol = mesh_vertical_tolerance(cfg_dict, summary_dict)
    regions_raw = summary_dict["all_regions"]
    nx = layout.nx
    Nx = degree * nx + 1
    hx = layout.h_x
    p1 = degree + 1
    _, gll_w, _, _, _ = _ref_1d_basis(degree, quadrature)

    # 1. Partition regions into contiguous solid slabs and fluid slabs
    regions, solid_slabs, fluid_slabs, Ny_s, Ny_f, ny_s_cells, ny_f_cells = (
        _partition_structured_regions(regions_raw, layout, degree)
    )
    n_dofs_all = 2 * Ny_s * Nx + Ny_f * Nx
    check_grid_index_bounds(
        nx=nx,
        ny=ny_s_cells + ny_f_cells,
        degree=degree,
        dim=2,
        n_dofs=n_dofs_all,
        buffer_bytes=n_dofs_all * 8,
        context="build_matrix_free_model",
    )

    # 2. Build cell-row / node-row mappings & material arrays
    s_cell_lo, s_cell_hi, s_cell_node_base = _build_slab_maps(solid_slabs, Ny_s, ny_s_cells, degree)
    f_cell_lo, f_cell_hi, f_cell_node_base = _build_slab_maps(fluid_slabs, Ny_f, ny_f_cells, degree)

    s_cell_hy = np.zeros(ny_s_cells, dtype=np.float64)
    s_cell_y0 = np.zeros(ny_s_cells, dtype=np.float64)
    s_cell_rho = np.zeros(ny_s_cells, dtype=np.float64)
    s_cell_D = np.zeros((ny_s_cells, 6), dtype=np.float64)
    s_cell_Dv = np.zeros((ny_s_cells, 6), dtype=np.float64)
    s_cell_has_visco = np.zeros(ny_s_cells, dtype=np.int8)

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
            s_cell_hy[c0:c1] = rs.hy
            s_cell_y0[c0:c1] = y_starts
            s_cell_rho[c0:c1] = float(rs.region["rho"])
            s_cell_D[c0:c1] = _voigt6(rs.region)
            if rs.region["material_model"] == "viscoelastic":
                s_cell_Dv[c0:c1] = np.asarray(rs.region["Cv"], dtype=np.float64)
                s_cell_has_visco[c0:c1] = 1

    # 3. Rank-1 pre-elimination lumped masses
    wx = np.zeros(Nx, dtype=np.float64)
    for a in range(p1):
        wx[a : a + degree * nx : degree] += hx * gll_w[a]
    inv_sqrt_wx = 1.0 / np.sqrt(wx)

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

    # 4. Exact additive quintic ALID sponge tables (nq = 4 + degree)
    L_abs = boundary_spec.absorb_length
    plate_len = boundary_spec.plate_length
    alpha_sp = boundary_spec.alpha_sp
    beta_sp = boundary_spec.beta_sp

    def _gx_fn(xq: np.ndarray) -> np.ndarray:
        return eval_axis_sponge_1d(xq, plate_len, L_abs, periodic=False)

    def _gy_fn(yq: np.ndarray) -> np.ndarray:
        return eval_vertical_sponge_1d(yq, boundary_spec)

    x_cell_starts = np.arange(nx, dtype=np.float64) * hx
    x_cell_widths = np.full(nx, hx, dtype=np.float64)
    col_has_gx, sx_m, sx_k, sx_g = _build_1d_weighted_tables(
        degree, x_cell_starts, x_cell_widths, _gx_fn, quadrature=quadrature
    )
    s_cell_has_gy, s_sy_m, s_sy_k, s_sy_g = _build_1d_weighted_tables(
        degree, s_cell_y0, s_cell_hy, _gy_fn, quadrature=quadrature
    )
    f_cell_has_gy, f_sy_m, f_sy_k, _ = _build_1d_weighted_tables(
        degree, f_cell_y0, f_cell_hy, _gy_fn, quadrature=quadrature
    )
    x_nodes_phys = _cell_gll_coords_1d(degree, x_cell_starts, x_cell_widths)
    gx_node = _gx_fn(x_nodes_phys)
    s_gy_node = np.zeros(Ny_s, dtype=np.float64)
    for slab in solid_slabs:
        c0, c1 = slab.cell_row_start, slab.cell_row_end
        r0, r1 = slab.node_row_start, slab.node_row_end + 1
        s_gy_node[r0:r1] = _gy_fn(_cell_gll_coords_1d(degree, s_cell_y0[c0:c1], s_cell_hy[c0:c1]))
    f_gy_node = np.zeros(Ny_f, dtype=np.float64)
    for slab in fluid_slabs:
        c0, c1 = slab.cell_row_start, slab.cell_row_end
        r0, r1 = slab.node_row_start, slab.node_row_end + 1
        f_gy_node[r0:r1] = _gy_fn(_cell_gll_coords_1d(degree, f_cell_y0[c0:c1], f_cell_hy[c0:c1]))

    # 5. Fluid-solid interfaces
    s_iface_fluid_row = np.full(Ny_s, -1, dtype=np.int32)
    s_iface_slot = np.full(Ny_s, -1, dtype=np.int32)
    s_iface_sign = np.zeros(Ny_s, dtype=np.float64)
    f_iface_slot = np.full(Ny_f, -1, dtype=np.int32)
    f_iface_sign = np.zeros(Ny_f, dtype=np.float64)
    interfaces: list[tuple[int, int, int, float]] = []

    for low, high in pairwise(regions):
        if low.is_fluid != high.is_fluid:
            slot = len(interfaces)
            if not low.is_fluid and high.is_fluid:
                s_row, f_row, sign = low.node_row_end, high.node_row_start, 1.0
            else:
                s_row, f_row, sign = high.node_row_start, low.node_row_end, -1.0
            s_iface_fluid_row[s_row] = f_row
            s_iface_slot[s_row] = slot
            s_iface_sign[s_row] = sign
            f_iface_slot[f_row] = slot
            f_iface_sign[f_row] = sign
            interfaces.append((slot, s_row, f_row, sign))

    # 6. Exterior acoustic BCs (pressure_release & radiation)
    free_p_mask = np.ones((Ny_f, Nx), dtype=np.int8)
    rad_horiz = np.zeros(Ny_f, dtype=np.float64)
    rad_left = np.zeros(ny_f_cells, dtype=np.float64)
    rad_right = np.zeros(ny_f_cells, dtype=np.float64)

    abcs = boundary_spec.fluid_boundaries
    if Ny_f > 0:
        if regions[0].is_fluid:
            bc_bot = abcs.get("bottom", "rigid")
            if bc_bot == "pressure_release":
                free_p_mask[0, :] = 0
            elif bc_bot == "radiation":
                rad_horiz[0] = 1.0 / (
                    float(regions[0].region["rho"]) * float(regions[0].region["c_fluid"])
                )
        if regions[-1].is_fluid:
            bc_top = abcs.get("top", "rigid")
            if bc_top == "pressure_release":
                free_p_mask[Ny_f - 1, :] = 0
            elif bc_top == "radiation":
                rad_horiz[Ny_f - 1] = 1.0 / (
                    float(regions[-1].region["rho"]) * float(regions[-1].region["c_fluid"])
                )
        bc_left = abcs.get("left", "rigid")
        bc_right = abcs.get("right", "rigid")
        for rs in regions:
            if not rs.is_fluid:
                continue
            imp = 1.0 / (float(rs.region["rho"]) * float(rs.region["c_fluid"]))
            if bc_left == "pressure_release":
                free_p_mask[rs.node_row_start : rs.node_row_end + 1, 0] = 0
            elif bc_left == "radiation":
                rad_left[rs.cell_row_start : rs.cell_row_end] = imp
            if bc_right == "pressure_release":
                free_p_mask[rs.node_row_start : rs.node_row_end + 1, Nx - 1] = 0
            elif bc_right == "radiation":
                rad_right[rs.cell_row_start : rs.cell_row_end] = imp

    solid_has_damping = bool(
        Ny_s > 0
        and (
            np.any(s_cell_has_visco)
            or ((alpha_sp > 0.0 or beta_sp > 0.0) and (np.any(col_has_gx) or np.any(s_cell_has_gy)))
        )
    )
    fluid_has_damping = bool(
        Ny_f > 0
        and (
            ((alpha_sp > 0.0 or beta_sp > 0.0) and (np.any(col_has_gx) or np.any(f_cell_has_gy)))
            or np.any(rad_horiz != 0.0)
            or np.any(rad_left != 0.0)
            or np.any(rad_right != 0.0)
        )
    )

    # Assemble temporary model container before load/lifting & sensor computation so
    # prescribed-pressure Dirichlet lifting can reuse _apply_fluid_phys_op cleanly!
    model = StructuredWaveModel(
        cfg=cfg_dict,
        summary=summary_dict,
        layout=layout,
        field_layout=field_layout,
        degree=degree,
        quadrature=quadrature,
        nx=nx,
        Nx=Nx,
        hx=hx,
        Ny_s=Ny_s,
        Ny_f=Ny_f,
        ny_s_cells=ny_s_cells,
        ny_f_cells=ny_f_cells,
        n_solid_dofs=2 * Ny_s * Nx,
        n_fluid_dofs=0,
        n_fluid_all_dofs=Ny_f * Nx,
        regions=regions,
        solid_slabs=solid_slabs,
        fluid_slabs=fluid_slabs,
        wx=wx,
        wy_s=wy_s,
        wy_p=wy_p,
        inv_sqrt_wx=inv_sqrt_wx,
        inv_sqrt_wy_s=inv_sqrt_wy_s,
        inv_sqrt_wy_p=inv_sqrt_wy_p,
        s_cell_lo=s_cell_lo,
        s_cell_hi=s_cell_hi,
        s_cell_node_base=s_cell_node_base,
        s_cell_hy=s_cell_hy,
        s_cell_rho=s_cell_rho,
        s_cell_D=s_cell_D,
        s_cell_Dv=s_cell_Dv,
        s_cell_has_visco=s_cell_has_visco,
        s_cell_has_gy=s_cell_has_gy,
        s_sy_m=s_sy_m,
        s_sy_k=s_sy_k,
        s_sy_g=s_sy_g,
        f_cell_lo=f_cell_lo,
        f_cell_hi=f_cell_hi,
        f_cell_node_base=f_cell_node_base,
        f_cell_hy=f_cell_hy,
        f_cell_inv_K=f_cell_inv_K,
        f_cell_inv_rho=f_cell_inv_rho,
        f_cell_has_gy=f_cell_has_gy,
        f_sy_m=f_sy_m,
        f_sy_k=f_sy_k,
        free_p_mask=free_p_mask,
        rad_horiz=rad_horiz,
        rad_left=rad_left,
        rad_right=rad_right,
        alpha_sp=alpha_sp,
        beta_sp=beta_sp,
        col_has_gx=col_has_gx,
        sx_m=sx_m,
        sx_k=sx_k,
        sx_g=sx_g,
        gx_node=gx_node,
        s_gy_node=s_gy_node,
        f_gy_node=f_gy_node,
        solid_has_damping=solid_has_damping,
        fluid_has_damping=fluid_has_damping,
        n_ifaces=len(interfaces),
        s_iface_fluid_row=s_iface_fluid_row,
        s_iface_slot=s_iface_slot,
        s_iface_sign=s_iface_sign,
        f_iface_slot=f_iface_slot,
        f_iface_sign=f_iface_sign,
        interfaces=interfaces,
        load_u1=None,
        load_u2=None,
        load_p0=None,
        load_dp=None,
        pres_field=None,
        load_y=0.0,
        sensor_x=np.empty(0),
        sensor_y=0.0,
        sensor_region=regions_raw[-1],
        observable="displacement",
        sens_xbase=np.empty(0, dtype=np.int32),
        sens_ybase=np.empty(0, dtype=np.int32),
        sens_wx=np.empty((0, p1)),
        sens_wy=np.empty((0, p1)),
        sens_dwx=None,
        sens_dwy=None,
        sens_pres_val=None,
        sens_pres_grad_x=None,
        sens_pres_grad_y=None,
    )

    # 7. Exact spatial loads + Dirichlet prescribed-pressure lifting
    source_spec = resolve_structured_source(cfg_dict, summary_dict, boundary_spec, regions, tol)
    source_kind = source_spec.kind
    source_face = source_spec.face
    load_y = source_spec.load_y
    sigma = source_spec.sigma
    source_x = source_spec.source_x
    want_fluid = source_kind in (
        "acoustic_volume",
        "acoustic_pressure",
        "acoustic_normal_acceleration",
    )
    eligible_names = set(source_spec.eligible_region_names)
    eligible = [
        rs
        for rs in regions
        if rs.is_fluid == want_fluid
        and rs.name in eligible_names
        and (
            source_kind == "acoustic_volume"
            or source_face in ("left", "right")
            or (rs.y_bot - tol <= load_y <= rs.y_top + tol)
        )
    ]
    g_x_load = _build_1d_gaussian_load(degree, nx, hx, source_x, sigma)

    raw_ls1 = np.zeros((Ny_s, Nx), dtype=np.float64)
    raw_ls2 = np.zeros((Ny_s, Nx), dtype=np.float64)
    raw_lp = np.zeros((Ny_f, Nx), dtype=np.float64)
    raw_lp_dp = np.zeros((Ny_f, Nx), dtype=np.float64)
    pres_field: np.ndarray | None = None

    def _region_y_unit_load(rs: RegionSlice) -> np.ndarray:
        n_rows = rs.node_row_end - rs.node_row_start + 1
        wy_reg = np.zeros(n_rows, dtype=np.float64)
        for a in range(p1):
            wy_reg[a : a + degree * rs.ny : degree] += rs.hy * gll_w[a]
        return wy_reg

    if source_kind == "acoustic_volume":
        prof_2d = str(cfg_dict.get("spatial_profile") or "gaussian").strip().lower()
        if prof_2d == "piston":
            raise ValueError(
                "spatial_profile='piston' is not supported for source_kind='acoustic_volume'; "
                "use 'gaussian' or 'uniform'."
            )
        if prof_2d not in ("gaussian", "uniform"):
            raise ValueError(
                f"Unsupported 2D spatial_profile={prof_2d!r} for source_kind='acoustic_volume'; "
                "use 'gaussian' or 'uniform'."
            )
        rs = eligible[0]
        wy_reg = _region_y_unit_load(rs)
        g_x_vol = (
            wx
            if prof_2d == "uniform"
            else _build_1d_gaussian_load(degree, nx, hx, source_x, sigma, nq=3 + degree)
        )
        raw_lp[rs.node_row_start : rs.node_row_end + 1, :] += wy_reg[:, None] * g_x_vol[None, :]
    elif source_kind == "traction":
        dx_n, dy_n, _ = source_spec.direction
        if source_face in ("top", "bottom", "interface"):
            rs = eligible[0]
            s_row = (
                rs.node_row_end
                if np.isclose(load_y, rs.y_top, atol=tol, rtol=0)
                else rs.node_row_start
            )
            raw_ls1[s_row, :] += dx_n * g_x_load
            raw_ls2[s_row, :] += dy_n * g_x_load
        else:
            col = 0 if source_face == "left" else Nx - 1
            for rs in eligible:
                wy_reg = _region_y_unit_load(rs)
                sl = slice(rs.node_row_start, rs.node_row_end + 1)
                raw_ls1[sl, col] += dx_n * wy_reg
                raw_ls2[sl, col] += dy_n * wy_reg
    elif source_kind == "acoustic_normal_acceleration":
        if source_face in ("top", "bottom"):
            rs = eligible[0]
            f_row = rs.node_row_end if source_face == "top" else rs.node_row_start
            raw_lp[f_row, :] += g_x_load
        else:
            col = 0 if source_face == "left" else Nx - 1
            for rs in eligible:
                wy_reg = _region_y_unit_load(rs)
                raw_lp[rs.node_row_start : rs.node_row_end + 1, col] += wy_reg
    elif source_kind == "acoustic_pressure":
        # acoustic_pressure: Dirichlet boundary lifting
        pres_field = np.zeros((Ny_f, Nx), dtype=np.float64)
        drive = np.zeros((Ny_f, Nx), dtype=bool)
        x_nodes = x_nodes_phys
        if source_face in ("top", "bottom"):
            rs = eligible[0]
            f_row = rs.node_row_end if source_face == "top" else rs.node_row_start
            drive[f_row, :] = True
            pres_field[f_row, :] = np.exp(-((x_nodes - source_x) ** 2) / (2.0 * sigma * sigma))
        else:
            col = 0 if source_face == "left" else Nx - 1
            for rs in eligible:
                drive[rs.node_row_start : rs.node_row_end + 1, col] = True
            pres_field[drive] = 1.0
        if np.any(drive & (free_p_mask == 0)):
            raise ValueError(
                "Driven pressure intersects a pressure-release boundary; "
                "prescribe compatible boundary data on shared nodes"
            )
        free_p_mask[drive] = 0
        # Lift C * p_D into solid u2, Kp * p_D into fluid p0, Dp * p_D into fluid dp.
        for _, s_row, f_row, sign in interfaces:
            if np.any(pres_field[f_row, :] != 0.0):
                raw_ls2[s_row, :] -= sign * _apply_1d_mass_x(
                    pres_field[f_row, :], degree, nx, hx, quadrature=quadrature
                )
        lift_kp = _apply_fluid_phys_op(model, pres_field, include_k=True, include_d=False)
        raw_lp -= lift_kp
        if fluid_has_damping:
            raw_lp_dp = _apply_fluid_phys_op(model, pres_field, include_k=False, include_d=True)
    else:
        raise ValueError(
            f"Unsupported source_kind {source_kind!r} for 2D structured matrix-free model"
        )

    model.load_y = float(load_y)
    model.n_fluid_dofs = int(np.count_nonzero(free_p_mask))
    if model.ndofs_global == 0:
        raise ValueError("The configured wave system has no active unknowns")
    model.pres_field = pres_field

    if Ny_s > 0:
        inv_ms_2d = inv_sqrt_wy_s[:, None] * inv_sqrt_wx[None, :]
        lu1 = raw_ls1 * inv_ms_2d
        lu2 = raw_ls2 * inv_ms_2d
        if np.any(lu1 != 0.0) or np.any(lu2 != 0.0):
            model.load_u1 = lu1 if np.any(lu1 != 0.0) else None
            model.load_u2 = lu2 if np.any(lu2 != 0.0) else None
    if Ny_f > 0:
        inv_mp_2d = inv_sqrt_wy_p[:, None] * inv_sqrt_wx[None, :]
        lp0 = (raw_lp * free_p_mask) * inv_mp_2d
        ldp = (raw_lp_dp * free_p_mask) * inv_mp_2d
        model.load_p0 = lp0 if np.any(lp0 != 0.0) else None
        model.load_dp = ldp if np.any(ldp != 0.0) else None

    # 8. Exact sensor interpolation weights (all 4 observables)
    sensor_spec = resolve_structured_sensors(
        cfg_dict,
        summary_dict,
        regions,
        tol,
        dim=2,
        field_layout=field_layout,
        load_y=load_y,
    )
    sensor_x = sensor_spec.sensor_x
    observable = sensor_spec.observable
    selected_reg = sensor_spec.primary_region
    n_sensors = len(sensor_x)
    model.sensor_x = sensor_x
    model.sensor_y = float(sensor_spec.sensor_y)
    model.sensor_region = dict(selected_reg)
    model.observable = observable

    if n_sensors > 0:
        sel_rs = regions[int(sensor_spec.region_indices[0])]
        ex_s, xi_s = locate_axis_cells_1d(sensor_x, hx, nx)
        ey_loc = int(sensor_spec.y_element_local[0])
        eta_val = float(sensor_spec.eta[0])

        sens_xbase = (ex_s * degree).astype(np.int32)
        sens_ybase = np.full(n_sensors, sel_rs.node_row_start + ey_loc * degree, dtype=np.int32)
        wx_s, dwx_ref = _eval_lagrange_1d(degree, xi_s)
        wy_1, dwy_1 = _eval_lagrange_1d(degree, np.array([eta_val], dtype=np.float64))
        wy_s_arr = np.broadcast_to(wy_1, (n_sensors, p1)).copy()

        model.sens_xbase = sens_xbase
        model.sens_ybase = sens_ybase
        model.sens_wx = wx_s
        model.sens_wy = wy_s_arr

        if observable == "particle_velocity":
            inv_rho_f = -1.0 / float(selected_reg["rho"])
            dwx_s = (inv_rho_f / hx) * dwx_ref
            dwy_s = np.broadcast_to((inv_rho_f / sel_rs.hy) * dwy_1, (n_sensors, p1)).copy()
            model.sens_dwx = dwx_s
            model.sens_dwy = dwy_s
            if pres_field is not None:
                pgx = np.zeros(n_sensors, dtype=np.float64)
                pgy = np.zeros(n_sensors, dtype=np.float64)
                for k in range(n_sensors):
                    patch = pres_field[
                        sens_ybase[k] : sens_ybase[k] + p1, sens_xbase[k] : sens_xbase[k] + p1
                    ]
                    pgx[k] = float(wy_s_arr[k] @ patch @ dwx_s[k])
                    pgy[k] = float(dwy_s[k] @ patch @ wx_s[k])
                if np.any(pgx != 0.0) or np.any(pgy != 0.0):
                    model.sens_pres_grad_x = pgx
                    model.sens_pres_grad_y = pgy
        elif observable == "pressure" and pres_field is not None:
            pval = np.zeros(n_sensors, dtype=np.float64)
            for k in range(n_sensors):
                patch = pres_field[
                    sens_ybase[k] : sens_ybase[k] + p1, sens_xbase[k] : sens_xbase[k] + p1
                ]
                pval[k] = float(wy_s_arr[k] @ patch @ wx_s[k])
            if np.any(pval != 0.0):
                model.sens_pres_val = pval

    return model
