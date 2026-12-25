"""Structured Q1-Q5 finite-element / GLL spectral-element model, 1D Lagrange tables, forcing, and physical operators."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.polynomial.legendre import leggauss

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.materials import (
    MeshLayout,
    _gll_1d,
    compute_mesh_layout,
    mesh_vertical_tolerance,
    resolve_quadrature,
    resolve_sensor_region,
    structure_from_config,
)
from wavesimfem.sources import acoustic_waveform_vec as _acoustic_waveform_vec
from wavesimfem.sources import source_signal

__all__ = [
    "RegionSlice",
    "SlabSlice",
    "StructuredWaveModel",
    "build_matrix_free_model",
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
        m1 = np.diag(gll_w)
        k1 = (d1.T * gll_w) @ d1
        g1 = gll_w[:, None] * d1
        return nodes, gll_w, m1, k1, g1
    if degree == 1:
        nodes = np.array([0.0, 1.0], dtype=np.float64)
        gll_w = np.array([0.5, 0.5], dtype=np.float64)
        m1 = np.array([[1.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 1.0 / 3.0]], dtype=np.float64)
        k1 = np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.float64)
        g1 = np.array([[-0.5, 0.5], [-0.5, 0.5]], dtype=np.float64)
        return nodes, gll_w, m1, k1, g1
    if degree == 2:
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
        return nodes, gll_w, m1, k1, g1
    raise ValueError(f"Exact Gauss-Legendre basis supports Q1 and Q2 only, got degree={degree}")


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
    """Gauss-Legendre rule on ``[0, 1]``: ``(tq, wq, L_q, dL_q)``."""
    xi_ref, w_ref = leggauss(nq)
    tq = 0.5 * (1.0 + xi_ref)
    wq = 0.5 * w_ref
    L_q, dL_q = _eval_lagrange_1d(degree, tq)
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
    return hy_hx_ir * km + hx_hy_ir * mk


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
    return coeff[:, None, None, None] * mm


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


# ---------------------------------------------------------------------------
# Builder: Pure-NumPy Structured Model Construction
# ---------------------------------------------------------------------------
def build_matrix_free_model(
    cfg: Mapping[str, Any], summary: Mapping[str, Any] | None = None
) -> StructuredWaveModel:
    """Construct a :class:`StructuredWaveModel` directly from resolved config in pure NumPy."""
    cfg_dict = dict(cfg) if "_config_source" in cfg else parse_and_resolve_config(custom_cfg=cfg)
    if int(cfg_dict.get("dimension", 2)) != 2:
        raise ValueError(
            "build_matrix_free_model supports 2D models only; use build_matrix_free_model_3d"
        )
    if str(cfg_dict.get("mesh_source", "layered")).strip().lower() != "layered":
        raise ValueError("engine='matrix_free' supports structured layered meshes only")
    summary_dict = dict(summary) if summary is not None else structure_from_config(cfg_dict)
    degree = int(cfg_dict["degree"])
    if degree not in (1, 2, 3, 4, 5):
        raise ValueError(
            f"engine='matrix_free' supports Q1-Q5 elements (degree 1..5); got degree={degree}"
        )
    quadrature = resolve_quadrature(degree, cfg_dict.get("quadrature", "auto"))

    layout = compute_mesh_layout(cfg_dict, summary_dict)
    field_layout = _uses_field_layout_mf(cfg_dict, summary_dict)
    tol = mesh_vertical_tolerance(cfg_dict, summary_dict)
    regions_raw = summary_dict["all_regions"]
    nx = layout.nx
    Nx = degree * nx + 1
    hx = layout.h_x
    p1 = degree + 1
    _, gll_w, _, _, _ = _ref_1d_basis(degree, quadrature)

    # 1. Partition regions into contiguous solid slabs and fluid slabs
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
                node_start = f_node_cursor - 1  # shared row with previous fluid region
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
                node_start = s_node_cursor - 1  # shared row with previous solid region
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

    Ny_s = s_node_cursor
    Ny_f = f_node_cursor
    ny_s_cells = s_cell_cursor
    ny_f_cells = f_cell_cursor

    # 2. Build cell-row / node-row mappings & material arrays
    def _build_slab_maps(
        slabs: list[SlabSlice], n_nodes: int, n_cells: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
                if j_loc % degree == 0:
                    e_loc = j_loc // degree
                    cell_lo[gj] = c0 + max(0, e_loc - 1)
                    cell_hi[gj] = c0 + min(ny_slab - 1, e_loc)
                else:
                    e_loc = j_loc // degree
                    cell_lo[gj] = c0 + e_loc
                    cell_hi[gj] = c0 + e_loc
        return cell_lo, cell_hi, cell_node_base

    s_cell_lo, s_cell_hi, s_cell_node_base = _build_slab_maps(solid_slabs, Ny_s, ny_s_cells)
    f_cell_lo, f_cell_hi, f_cell_node_base = _build_slab_maps(fluid_slabs, Ny_f, ny_f_cells)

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
    L_abs = float(cfg_dict["absorb_length"])
    plate_len = layout.plate_length
    alpha_sp = float(cfg_dict["absorb_alpha"])
    beta_sp = float(cfg_dict["absorb_beta"])

    def _gx_fn(xq: np.ndarray) -> np.ndarray:
        out = np.zeros_like(xq)
        if L_abs > 0.0:
            x_right = plate_len - L_abs
            left = xq < L_abs
            right = xq > x_right
            if np.any(left):
                out[left] += ((L_abs - xq[left]) / L_abs) ** 5
            if np.any(right):
                out[right] += ((xq[right] - x_right) / L_abs) ** 5
        return out

    has_bot_hs = bool(summary_dict["has_bottom_halfspace"])
    has_top_hs = bool(summary_dict["has_top_halfspace"])
    bot_depth = float(summary_dict["bottom_halfspace"]["absorb_depth"]) if has_bot_hs else 0.0
    top_depth = float(summary_dict["top_halfspace"]["absorb_depth"]) if has_top_hs else 0.0
    y_min = float(summary_dict["y_min"])
    y_max = float(summary_dict["y_max"])

    def _gy_fn(yq: np.ndarray) -> np.ndarray:
        out = np.zeros_like(yq)
        if has_bot_hs and bot_depth > 0.0:
            edge = y_min + bot_depth
            mask = yq < edge
            if np.any(mask):
                out[mask] += ((edge - yq[mask]) / bot_depth) ** 5
        if has_top_hs and top_depth > 0.0:
            edge = y_max - top_depth
            mask = yq > edge
            if np.any(mask):
                out[mask] += ((yq[mask] - edge) / top_depth) ** 5
        return out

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

    abcs = cfg_dict.get("acoustic_boundaries", {})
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
        np.any(s_cell_has_visco)
        or ((alpha_sp > 0.0 or beta_sp > 0.0) and (np.any(col_has_gx) or np.any(s_cell_has_gy)))
    )
    fluid_has_damping = bool(
        ((alpha_sp > 0.0 or beta_sp > 0.0) and (np.any(col_has_gx) or np.any(f_cell_has_gy)))
        or np.any(rad_horiz != 0.0)
        or np.any(rad_left != 0.0)
        or np.any(rad_right != 0.0)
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
    source_kind = cfg_dict.get("source_kind", "traction")
    source_face = cfg_dict.get("source_boundary", "auto")
    if source_face == "auto":
        source_face = "interface" if source_kind == "traction" and has_top_hs else "top"
    source_y_cfg = cfg_dict.get("source_y")
    if source_face == "interface":
        load_y = float(summary_dict["H_plate"] if source_y_cfg is None else source_y_cfg)
        if not any(np.isclose(load_y, r.y_top, atol=tol, rtol=0) for r in regions[:-1]):
            raise ValueError("source_y must identify an internal material interface")
        if source_kind != "traction":
            raise ValueError(
                "Internal coupled interfaces accept solid traction sources; "
                "acoustic boundary drives must be exterior"
            )
    elif source_face in ("bottom", "top", "left", "right"):
        face_y_map = {"bottom": y_min, "top": y_max}
        if source_y_cfg is not None and (
            source_face in ("left", "right")
            or not np.isclose(float(source_y_cfg), face_y_map[source_face], atol=tol, rtol=0)
        ):
            raise ValueError(
                f"source_y={float(source_y_cfg):g} m does not apply to source_boundary {source_face!r}; "
                "use source_boundary: interface for an internal load or remove source_y"
            )
        load_y = (
            float(face_y_map[source_face]) if source_face in face_y_map else 0.5 * (y_min + y_max)
        )
    else:
        raise ValueError(f"Unknown source_boundary {source_face!r}")

    source_region_name = cfg_dict.get("source_region")
    target_regions = [
        rs for rs in regions if source_region_name is None or rs.name == source_region_name
    ]
    if not target_regions:
        raise ValueError(f"Unknown source_region {source_region_name!r}")

    def _touching(want_fluid: bool) -> list[RegionSlice]:
        return [
            rs
            for rs in target_regions
            if rs.is_fluid == want_fluid
            and (source_face in ("left", "right") or (rs.y_bot - tol <= load_y <= rs.y_top + tol))
        ]

    sigma = float(cfg_dict["excitation_width"]) / 3.0
    source_x = float(cfg_dict["source_x"])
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
        if source_region_name is None or len(target_regions) != 1 or not target_regions[0].is_fluid:
            raise ValueError("acoustic_volume requires an acoustic source_region")
        rs = target_regions[0]
        load_y = 0.5 * (rs.y_bot + rs.y_top)
        wy_reg = _region_y_unit_load(rs)
        g_x_vol = _build_1d_gaussian_load(degree, nx, hx, source_x, sigma, nq=3 + degree)
        raw_lp[rs.node_row_start : rs.node_row_end + 1, :] += wy_reg[:, None] * g_x_vol[None, :]
    elif source_kind == "traction":
        eligible = _touching(want_fluid=False)
        if not eligible:
            raise ValueError(
                "A traction source must act on a solid or explicitly regularized_elastic region; "
                "choose an acoustic source_kind for fluid"
            )
        fx, fy = float(cfg_dict["source_fx"]), float(cfg_dict["source_fy"])
        norm = float(math.hypot(fx, fy))
        if not math.isfinite(norm) or norm <= 0.0:
            raise ValueError("source_fx and source_fy must not both be zero")
        dx_n, dy_n = fx / norm, fy / norm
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
    elif source_kind in ("acoustic_pressure", "acoustic_normal_acceleration"):
        eligible = _touching(want_fluid=True)
        if not eligible:
            raise ValueError("Acoustic boundary source does not touch an acoustic fluid")
        if abcs.get(source_face, "rigid") != "rigid":
            raise ValueError(
                "A driven pressure face must not also specify pressure_release or radiation"
                if source_kind == "acoustic_pressure"
                else "A prescribed normal-acceleration face cannot also specify pressure release or radiation"
            )
        if source_kind == "acoustic_normal_acceleration":
            if source_face in ("top", "bottom"):
                rs = eligible[0]
                f_row = rs.node_row_end if source_face == "top" else rs.node_row_start
                raw_lp[f_row, :] += g_x_load
            else:
                col = 0 if source_face == "left" else Nx - 1
                for rs in eligible:
                    wy_reg = _region_y_unit_load(rs)
                    raw_lp[rs.node_row_start : rs.node_row_end + 1, col] += wy_reg
        else:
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
        raise ValueError(f"Unknown source_kind {source_kind!r}")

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
    n_sensors = int(cfg_dict["n_sensors"])
    sensor_x = (
        float(cfg_dict["source_x"])
        + float(cfg_dict["sensor_offset"])
        + np.arange(n_sensors, dtype=np.float64) * float(cfg_dict["sensor_pitch"])
    )
    if field_layout:
        sensor_y, observable, selected_reg = resolve_sensor_region(cfg_dict, summary_dict)
    else:
        sensor_y = float(
            cfg_dict["sensor_y"]
            if cfg_dict.get("sensor_y") is not None
            else (summary_dict["H_plate"] if has_top_hs else y_max)
        )
        observable = "displacement"
        _, _, selected_reg = resolve_sensor_region(
            {**cfg_dict, "sensor_y": sensor_y, "sensor_observable": "displacement"}, summary_dict
        )

    sel_rs = next(rs for rs in regions if rs.region is selected_reg)
    model.sensor_x = sensor_x
    model.sensor_y = float(sensor_y)
    model.sensor_region = dict(selected_reg)
    model.observable = observable

    if n_sensors > 0:
        # Locate cell along x and y inside selected_reg using lower-index
        # cell tie-breaking whenever a sensor falls on an exact internal cell face.
        u_x = sensor_x / hx
        ex_s = np.floor(u_x).astype(np.int64)
        on_x_face = (ex_s >= 1) & np.isclose(u_x, ex_s, rtol=0.0, atol=1e-12)
        ex_s = np.clip(np.where(on_x_face, ex_s - 1, ex_s), 0, nx - 1)
        xi_s = np.clip((sensor_x - ex_s * hx) / hx, 0.0, 1.0)

        u_y = (sensor_y - sel_rs.y_bot) / sel_rs.hy
        ey_loc = math.floor(u_y)
        if ey_loc >= 1 and math.isclose(u_y, ey_loc, rel_tol=0.0, abs_tol=1e-12):
            ey_loc -= 1
        ey_loc = int(np.clip(ey_loc, 0, sel_rs.ny - 1))
        eta_val = float(
            np.clip((sensor_y - (sel_rs.y_bot + ey_loc * sel_rs.hy)) / sel_rs.hy, 0.0, 1.0)
        )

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
