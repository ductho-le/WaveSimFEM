"""Structured Q1/Q2 matrix-free explicit wave engine for CPU (NumPy) and CUDA (CuPy + Graphs).

Overview
--------
WaveSimFEM discretizes layered 2D waveguides on tensor-product rectangular
``Q1``/``Q2`` grids aligned with every horizontal material interface. Exploiting
this exact structure eliminates global sparse matrix assembly (``Ks``, ``Ds``,
``Kp``, ``Dp``, ``C``, ``Mp``) and reduces explicit RK4 memory traffic by an
order of magnitude while preserving machine-precision algebraic parity
(``~1e-13`` in FP64) with the DOLFINx UFL weak forms:

1. **Zero DOLFINx/PETSc setup**: mesh topology, rank-1 pre-elimination lumped
   masses, exact ``nq = 4 + degree`` Gauss-Legendre sponge/load tables,
   Dirichlet lifting, and sensor interpolation weights are built in milliseconds
   in pure NumPy.
2. **Exact operator parity**: supports isotropic, orthotropic, general
   anisotropic (``D16, D26 != 0``), Kelvin-Voigt viscoelasticity, additively
   separable quintic ALID sponges (all 4 sides + corners), scalar acoustic
   fluids, flat horizontal fluid-solid ``(u, p)`` coupling across arbitrary
   multi-slab stacks, radiation / pressure-release / prescribed-pressure BCs,
   all 4 source kinds, all 4 sensor observables (including on-device
   ``particle_velocity = -(1/rho_f) grad(I)``), and exact consistent fluid
   energy (``0.5 p^T M_p p``, ``0.5 I^T K_p I``) with zero CSR matrices.
3. **Fused CUDA kernels + CUDA Graphs**: compiles degree- and dtype-specialized
   gather-only shared-memory kernels (4 kernels/step solid or pure fluid; 8
   kernels/step coupled) and captures multi-step recording blocks into CUDA
   Graphs to eliminate Python/driver launch latency on high-throughput GPUs.
4. **Certified Gershgorin and optional tight Lanczos step bounds**: exact
   matrix-free Gershgorin bounds match ``operator_bound`` / ``coupled_rk4_bounds``
   to ``< 1e-13``; optional ``step_bound="lanczos"`` computes tight symmetric
   spectral norms capped by Gershgorin for 1.25-2.2x larger explicit steps on
   ``Q2`` meshes.
5. **Batched sweep API** (:func:`run_batched_sweep`): runs parameter/waveform
   sweeps reusing compiled kernels with zero FEM re-assembly.

Heavy dependencies (``cupy``, ``matplotlib``) are imported lazily; ``dolfinx``,
``petsc4py``, and ``mpi4py`` are never imported by this module.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import math
import os
import platform
import tempfile
import time as pytime
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.polynomial.legendre import leggauss

from wavesimfem.config import dump_config, flatten_config, parse_and_resolve_config
from wavesimfem.device import CPU_DEVICE, DeviceInfo, select_device
from wavesimfem.materials import (
    MeshLayout,
    compute_mesh_layout,
    mesh_vertical_tolerance,
    preflight_estimate,
    resolve_sensor_region,
    sampled_time_grid,
    structure_from_config,
)
from wavesimfem.numerics import RK4_STABILITY_RADIUS
from wavesimfem.reporting import format_banner_box, log, print_structure_table, warn
from wavesimfem.sources import _resolve_n_cycles, describe_source, source_signal
from wavesimfem.storage import (
    HISTORY_CHUNK_BYTES,
    HistoryStore,
    _output_mode,
    all_finite_history,
    atomic_output,
)
from wavesimfem.units import fmt_length, fmt_time

__all__ = [
    "BatchedMatrixFreeCUDAExecutor",
    "MatrixFreeAcousticResult",
    "MatrixFreeCPUExecutor",
    "MatrixFreeCUDAExecutor",
    "MatrixFreeSolveResult",
    "RegionSlice",
    "StructuredWaveModel",
    "build_matrix_free_model",
    "matrix_free_gershgorin_bounds",
    "matrix_free_lanczos_bounds",
    "run_batched_sweep",
    "run_matrix_free_simulation",
    "solve_matrix_free",
]

PACKAGE_DIR = Path(__file__).resolve().parent
DAMPING_LIMITED_RATIO = 2.0
ELASTIC_ARCHIVE_SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# Reference 1D Lagrange Basis and Exact FFCx Gauss-Legendre Quadrature
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4)
def _ref_1d_basis(degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(nodes, gll_w, M1, K1, G1)`` on ``[0, 1]`` for Q1 or Q2.

    ``M1[a, b] = int L_a L_b``, ``K1[a, b] = int L_a' L_b'``,
    ``G1[a, b] = int L_a L_b'`` (test ``a``, trial ``b``).
    """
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
    raise ValueError(f"Matrix-free engine supports Q1 and Q2 elements only, got degree={degree}")


def _eval_lagrange_1d(degree: int, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 1D Lagrange basis ``L`` and derivatives ``dL/dxi`` at ``xi`` on ``[0, 1]``."""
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
    raise ValueError(f"Matrix-free engine supports Q1 and Q2 elements only, got degree={degree}")


@lru_cache(maxsize=8)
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-cell ``(has_w, sm, sk, sg)`` using exact FFCx ``nq = 4 + degree`` GL quadrature.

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
# Pure-NumPy Source Waveforms (zero DOLFINx/PETSc imports)
# ---------------------------------------------------------------------------
def _acoustic_waveform_vec(
    t: np.ndarray, cfg: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact match to :func:`wavesimfem.acoustics.acoustic_waveform`."""
    f = float(cfg["f_center"])
    t_arr = np.asarray(t, dtype=np.float64)
    source_type = cfg["source_type"]

    if source_type == "tone_burst":
        n = _resolve_n_cycles(cfg.get("n_cycles"))
        t_end = n / f
        inside = (t_arr >= 0.0) & (t_arr <= t_end)
        ts = np.where(inside, t_arr, 0.0)
        w = 2.0 * math.pi * f
        a = w / n
        cos_at = np.cos(a * ts)
        sin_at = np.sin(a * ts)
        env = 0.5 * (1.0 - cos_at)
        de = 0.5 * a * sin_at
        dde = 0.5 * a * a * cos_at
        s = np.sin(w * ts)
        c = np.cos(w * ts)
        g = np.where(inside, env * s, 0.0)
        dg = np.where(inside, de * s + env * w * c, 0.0)
        ddg = np.where(inside, dde * s + 2.0 * de * w * c - env * w * w * s, 0.0)
        return g, dg, ddg

    if source_type != "ricker":
        raise ValueError(
            f"Unknown source_type {source_type!r}. Choose from: ('ricker', 'tone_burst')"
        )
    nonneg = t_arr >= 0.0
    ts = np.where(nonneg, t_arr, 0.0)
    a = math.pi * f
    a2 = a * a
    x = a * (ts - 1.5 / f)
    x2 = x * x
    e = np.exp(-x2)
    g = (1.0 - 2.0 * x2) * e
    dg = a * (4.0 * x2 - 6.0) * x * e
    ddg = a2 * (-8.0 * x2 * x2 + 24.0 * x2 - 6.0) * e

    ramp = 0.25 / f
    in_ramp = nonneg & (ts < ramp)
    if np.any(in_ramp):
        z = np.where(in_ramp, ts / ramp, 0.0)
        z2 = z * z
        r = z2 * z * (10.0 - 15.0 * z + 6.0 * z2)
        dr = z2 * (30.0 - 60.0 * z + 30.0 * z2) / ramp
        ddr = z * (60.0 - 180.0 * z + 120.0 * z2) / (ramp * ramp)
        g_r = r * g
        dg_r = dr * g + r * dg
        ddg_r = ddr * g + 2.0 * dr * dg + r * ddg
        g = np.where(in_ramp, g_r, g)
        dg = np.where(in_ramp, dg_r, dg)
        ddg = np.where(in_ramp, ddg_r, ddg)

    g = np.where(nonneg, g, 0.0)
    dg = np.where(nonneg, dg, 0.0)
    ddg = np.where(nonneg, ddg, 0.0)
    return g, dg, ddg


def _precompute_source_table(
    cfg: Mapping[str, Any], dt: float, n_steps: int, field_layout: bool, *, n_stages: int = 4
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Precompute ``(src_table, pres_g_steps, pres_I_steps)`` for explicit stepping.

    When ``n_stages == 4`` (RK4), ``src_table`` has shape ``(n_steps, 4, 3)``
    (or ``(n_steps, 4, 1)`` for pure elastic runs) evaluated at
    ``(step + c_s) * dt`` for ``c_s = (0, 0.5, 0.5, 1.0)``.
    When ``n_stages == 1`` (central difference / leapfrog), ``src_table`` has
    shape ``(n_steps, 1, 3)`` (or ``(n_steps, 1, 1)``) evaluated at ``step * dt``.

    For ``source_kind == 'acoustic_pressure'``, ``pres_g_steps`` and
    ``pres_I_steps`` (length ``n_steps + 1``) store ``amp * g(k*dt)`` and its
    exact Simpson time integral matching :func:`wavesimfem.acoustics.solve_acoustic`.
    """
    steps = np.arange(n_steps, dtype=np.float64)
    c_stage = (
        np.array([0.0, 0.5, 0.5, 1.0], dtype=np.float64)
        if n_stages == 4
        else np.array([0.0], dtype=np.float64)
    )
    t_stages = (steps[:, None] + c_stage[None, :]) * dt  # (n_steps, n_stages)
    source_kind = cfg.get("source_kind", "traction")

    if not field_layout or source_kind == "traction":
        amp = float(cfg["traction_max"])
        if amp == 0.0:
            g = np.zeros_like(t_stages)
        else:
            g = amp * np.asarray(
                source_signal(t_stages, cfg["source_type"], cfg["f_center"], cfg.get("n_cycles")),
                dtype=np.float64,
            )
        if not field_layout:
            return g[:, :, None], None, None
        table = np.zeros((n_steps, n_stages, 3), dtype=np.float64)
        table[:, :, 0] = g
        return table, None, None

    amp = float(cfg["source_amplitude"])
    table = np.zeros((n_steps, n_stages, 3), dtype=np.float64)
    if amp != 0.0:
        g, dg, ddg = _acoustic_waveform_vec(t_stages, cfg)
        table[:, :, 0] = amp * g
        table[:, :, 1] = -amp * ddg
        table[:, :, 2] = -amp * dg

    if source_kind != "acoustic_pressure":
        return table, None, None

    # Exact Simpson boundary integral matching acoustics.py:1374-1381:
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
    """Complete matrix-free representation of a structured Q1/Q2 layered model."""

    cfg: dict[str, Any]
    summary: dict[str, Any]
    layout: MeshLayout
    field_layout: bool
    degree: int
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


def _apply_1d_mass_x(vec: np.ndarray, degree: int, nx: int, hx: float) -> np.ndarray:
    """Apply consistent 1D mass matrix ``hx * M_1D`` to a length-``Nx`` row vector."""
    _, _, m1, _, _ = _ref_1d_basis(degree)
    p1 = degree + 1
    cells = sliding_window_view(vec, p1)[::degree]  # (nx, P1)
    res = hx * (cells @ m1.T)
    out = np.zeros_like(vec)
    span = degree * nx
    for a in range(p1):
        out[a : a + span : degree] += res[:, a]
    return out


def _apply_1d_mass_y_slab(
    col: np.ndarray, weights: np.ndarray, degree: int, ny_slab: int
) -> np.ndarray:
    """Apply weighted consistent 1D mass along a slab column ``weights[ey] * M_1D``."""
    _, _, m1, _, _ = _ref_1d_basis(degree)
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
    p1 = deg + 1
    nx = model.nx
    hx = model.hx
    _, _, m1, k1, _ = _ref_1d_basis(deg)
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
                o_slab[:, 0] += _apply_1d_mass_y_slab(f_slab[:, 0], rl * hy, deg, ny_s)
            rr = model.rad_right[c0:c1]
            if np.any(rr != 0.0):
                o_slab[:, -1] += _apply_1d_mass_y_slab(f_slab[:, -1], rr * hy, deg, ny_s)

    if include_d:
        for gj in np.flatnonzero(model.rad_horiz != 0.0):
            out[gj, :] += model.rad_horiz[gj] * _apply_1d_mass_x(field[gj, :], deg, nx, hx)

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
    p1 = deg + 1
    nx = model.nx
    hx = model.hx
    _, _, m1, k1, g1 = _ref_1d_basis(deg)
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
# Builder: Pure-NumPy Structured Model Construction (Zero DOLFINx)
# ---------------------------------------------------------------------------
def build_matrix_free_model(
    cfg: Mapping[str, Any], summary: Mapping[str, Any] | None = None
) -> StructuredWaveModel:
    """Construct a :class:`StructuredWaveModel` directly from resolved config in pure NumPy."""
    cfg_dict = dict(cfg) if "_config_source" in cfg else parse_and_resolve_config(custom_cfg=cfg)
    summary_dict = dict(summary) if summary is not None else structure_from_config(cfg_dict)
    degree = int(cfg_dict["degree"])
    if degree not in (1, 2):
        raise ValueError(
            f"engine='matrix_free' supports Q1 and Q2 elements (degree 1 or 2); got degree={degree}"
        )

    layout = compute_mesh_layout(cfg_dict, summary_dict)
    field_layout = _uses_field_layout_mf(cfg_dict, summary_dict)
    tol = mesh_vertical_tolerance(cfg_dict, summary_dict)
    regions_raw = summary_dict["all_regions"]
    nx = layout.nx
    Nx = degree * nx + 1
    hx = layout.h_x
    p1 = degree + 1
    _, gll_w, _, _, _ = _ref_1d_basis(degree)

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

    col_has_gx, sx_m, sx_k, sx_g = _build_1d_weighted_tables(
        degree, np.arange(nx, dtype=np.float64) * hx, np.full(nx, hx), _gx_fn
    )
    s_cell_has_gy, s_sy_m, s_sy_k, s_sy_g = _build_1d_weighted_tables(
        degree, s_cell_y0, s_cell_hy, _gy_fn
    )
    f_cell_has_gy, f_sy_m, f_sy_k, _ = _build_1d_weighted_tables(
        degree, f_cell_y0, f_cell_hy, _gy_fn
    )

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
            x_nodes = np.linspace(0.0, plate_len, Nx)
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
                        pres_field[f_row, :], degree, nx, hx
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
        # Locate cell along x and y inside selected_reg, matching DOLFINx lower-index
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


# ---------------------------------------------------------------------------
# Exact Matrix-Free Gershgorin Bounds (Matches DOLFINx to < 1e-13 in < 2 ms)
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
    and :func:`wavesimfem.acoustic_time.coupled_rk4_bounds` to ``< 1e-13``.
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
    if not model.field_layout:
        # Dedicated elastic formula (Proposition 1 uncoupled: max(sqrt(B_K), B_D))
        radius = max(math.sqrt(bk_s), bd_s)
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
            best_upper = min(gershgorin_cap, safety * (theta_max + res_bound))
            if beta_k <= 1e-14 * max(scale_floor, theta_max):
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
    """Tight matrix-free symmetric Lanczos spectral bounds capped by exact Gershgorin.

    Runs on GPU via ``cuda_executor`` when provided, otherwise on CPU in pure NumPy.
    Always satisfies ``rho(A) <= lanczos_bound <= gershgorin_bound`` and plugs
    into the exact half-disk stability formula.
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
    if not model.field_layout:
        radius = max(math.sqrt(bk_s), bd_s)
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


# ---------------------------------------------------------------------------
# Vectorized CPU Matrix-Free Executor (Exact Reference + Fast CPU Backend)
# ---------------------------------------------------------------------------
class MatrixFreeCPUExecutor:
    """Vectorized NumPy matrix-free RK4 executor (FP64 or FP32)."""

    def __init__(self, model: StructuredWaveModel, precision: str = "double") -> None:
        self.model = model
        prec = _normalize_precision(precision)
        self.dtype = np.dtype(np.float32 if prec == "single" else np.float64)
        self.precision = prec
        self.engine_name = "matrix_free_cpu"
        self.used_cuda_graphs = False

        # Precompute 2D scaling factors in working precision
        self._inv_s = (
            (model.inv_sqrt_wy_s[:, None] * model.inv_sqrt_wx[None, :]).astype(self.dtype)
            if model.Ny_s > 0
            else None
        )
        self._inv_p = (
            (model.inv_sqrt_wy_p[:, None] * model.inv_sqrt_wx[None, :]).astype(self.dtype)
            if model.Ny_f > 0
            else None
        )
        self._free_p = model.free_p_mask.astype(self.dtype) if model.Ny_f > 0 else None
        self._load_u1 = model.load_u1.astype(self.dtype) if model.load_u1 is not None else None
        self._load_u2 = model.load_u2.astype(self.dtype) if model.load_u2 is not None else None
        self._load_p0 = model.load_p0.astype(self.dtype) if model.load_p0 is not None else None
        self._load_dp = model.load_dp.astype(self.dtype) if model.load_dp is not None else None

        # Validate precision finiteness (matching solvers_gpu / CoupledArrayRK4)
        for name, arr in (
            ("solid mass scaling", self._inv_s),
            ("fluid mass scaling", self._inv_p),
            ("solid load u1", self._load_u1),
            ("solid load u2", self._load_u2),
            ("fluid load p0", self._load_p0),
            ("fluid load dp", self._load_dp),
        ):
            if arr is not None and not np.isfinite(arr).all():
                raise ValueError(
                    f"Matrix-free {name} exceeds the requested floating-point precision ({self.precision})"
                )

    def _stage_rhs(
        self,
        u1: np.ndarray | None,
        u2: np.ndarray | None,
        v1: np.ndarray | None,
        v2: np.ndarray | None,
        p: np.ndarray | None,
        w: np.ndarray | None,
        s_row: np.ndarray,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Compute energy-scaled accelerations ``(a1, a2, ap)`` for one RK4 stage."""
        m = self.model
        self.used_cuda_graphs = False
        dt_t = self.dtype
        a1 = a2 = ap = None
        au2_phys_ifaces: dict[int, np.ndarray] = {}

        if m.Ny_s > 0:
            assert u1 is not None and u2 is not None and v1 is not None and v2 is not None
            assert self._inv_s is not None
            inv_s = self._inv_s
            u1_ph = (u1 * inv_s).astype(np.float64, copy=False)
            u2_ph = (u2 * inv_s).astype(np.float64, copy=False)
            r1, r2 = _apply_solid_phys_op(m, u1_ph, u2_ph, include_k=True, include_d=False)
            if m.solid_has_damping:
                v1_ph = (v1 * inv_s).astype(np.float64, copy=False)
                v2_ph = (v2 * inv_s).astype(np.float64, copy=False)
                d1, d2 = _apply_solid_phys_op(m, v1_ph, v2_ph, include_k=False, include_d=True)
                r1 += d1
                r2 += d2
            if m.n_ifaces > 0 and p is not None and self._inv_p is not None:
                for _, s_r, f_r, sign in m.interfaces:
                    p_row_ph = (p[f_r] * self._inv_p[f_r]).astype(np.float64, copy=False)
                    r2[s_r] += sign * _apply_1d_mass_x(p_row_ph, m.degree, m.nx, m.hx)
            a1 = (-r1.astype(dt_t, copy=False)) * inv_s
            a2 = (-r2.astype(dt_t, copy=False)) * inv_s
            sf = dt_t.type(s_row[0])
            if sf != 0.0:
                if self._load_u1 is not None:
                    a1 = a1 + sf * self._load_u1
                if self._load_u2 is not None:
                    a2 = a2 + sf * self._load_u2
            for slot, s_r, _, _ in m.interfaces:
                au2_phys_ifaces[slot] = (a2[s_r] * inv_s[s_r]).astype(np.float64, copy=False)

        if m.Ny_f > 0:
            assert (
                p is not None
                and w is not None
                and self._inv_p is not None
                and self._free_p is not None
            )
            inv_p = self._inv_p
            p_ph = (p * inv_p).astype(np.float64, copy=False)
            rp = _apply_fluid_phys_op(m, p_ph, include_k=True, include_d=False)
            if m.fluid_has_damping:
                w_ph = (w * inv_p).astype(np.float64, copy=False)
                rp += _apply_fluid_phys_op(m, w_ph, include_k=False, include_d=True)
            for slot, _, f_r, sign in m.interfaces:
                if slot in au2_phys_ifaces:
                    rp[f_r] -= sign * _apply_1d_mass_x(au2_phys_ifaces[slot], m.degree, m.nx, m.hx)
            ap = ((-rp.astype(dt_t, copy=False)) * inv_p) * self._free_p
            s0 = dt_t.type(s_row[0])
            if self._load_p0 is not None and s0 != 0.0:
                ap = ap + s0 * self._load_p0
            if len(s_row) > 2 and self._load_dp is not None:
                s2 = dt_t.type(s_row[2])
                if s2 != 0.0:
                    ap = ap + s2 * self._load_dp
            ap *= self._free_p

        return a1, a2, ap

    def sample_sensors(
        self,
        u1: np.ndarray | None,
        u2: np.ndarray | None,
        v1: np.ndarray | None,
        v2: np.ndarray | None,
        p: np.ndarray | None,
        p_int: np.ndarray | None,
        pres_g: float,
        pres_I: float,
    ) -> list[np.ndarray]:
        """Sample configured sensors directly from energy-scaled state arrays."""
        m = self.model
        n_s = len(m.sensor_x)
        ncomp = 1 if m.observable == "pressure" else 2
        if n_s == 0:
            return [np.empty(0, dtype=self.dtype) for _ in range(ncomp)]
        p1 = m.degree + 1
        xb = m.sens_xbase
        yb = m.sens_ybase
        wx = m.sens_wx
        wy = m.sens_wy

        if m.observable in ("displacement", "velocity"):
            f1 = u1 if m.observable == "displacement" else v1
            f2 = u2 if m.observable == "displacement" else v2
            assert f1 is not None and f2 is not None and self._inv_s is not None
            out1 = np.zeros(n_s, dtype=self.dtype)
            out2 = np.zeros(n_s, dtype=self.dtype)
            inv_s = self._inv_s
            for by in range(p1):
                gy = yb + by
                wy_b = wy[:, by]
                for bx in range(p1):
                    gx = xb + bx
                    w_tot = (wy_b * wx[:, bx]).astype(self.dtype) * inv_s[gy, gx]
                    out1 += w_tot * f1[gy, gx]
                    out2 += w_tot * f2[gy, gx]
            return [out1, out2]

        if m.observable == "pressure":
            assert p is not None and self._inv_p is not None
            out_p = np.zeros(n_s, dtype=self.dtype)
            inv_p = self._inv_p
            for by in range(p1):
                gy = yb + by
                wy_b = wy[:, by]
                for bx in range(p1):
                    gx = xb + bx
                    w_tot = (wy_b * wx[:, bx]).astype(self.dtype) * inv_p[gy, gx]
                    out_p += w_tot * p[gy, gx]
            if m.sens_pres_val is not None and pres_g != 0.0:
                out_p += self.dtype.type(pres_g) * m.sens_pres_val.astype(self.dtype)
            return [out_p]

        # particle_velocity = -(1/rho_f) * grad(I)
        assert p_int is not None and self._inv_p is not None
        assert m.sens_dwx is not None and m.sens_dwy is not None
        vx = np.zeros(n_s, dtype=self.dtype)
        vy = np.zeros(n_s, dtype=self.dtype)
        inv_p = self._inv_p
        dwx = m.sens_dwx
        dwy = m.sens_dwy
        for by in range(p1):
            gy = yb + by
            wy_b = wy[:, by]
            dwy_b = dwy[:, by]
            for bx in range(p1):
                gx = xb + bx
                val = p_int[gy, gx] * inv_p[gy, gx]
                vx += (wy_b * dwx[:, bx]).astype(self.dtype) * val
                vy += (dwy_b * wx[:, bx]).astype(self.dtype) * val
        if m.sens_pres_grad_x is not None and m.sens_pres_grad_y is not None and pres_I != 0.0:
            vx += self.dtype.type(pres_I) * m.sens_pres_grad_x.astype(self.dtype)
            vy += self.dtype.type(pres_I) * m.sens_pres_grad_y.astype(self.dtype)
        return [vx, vy]

    def fluid_energy(
        self, p: np.ndarray | None, p_int: np.ndarray | None, pres_g: float, pres_I: float
    ) -> tuple[float, float]:
        """Exact matrix-free consistent fluid energy ``(0.5 p^T M_p p, 0.5 I^T K_p I)``."""
        m = self.model
        if m.Ny_f == 0 or p is None or p_int is None:
            return 0.0, 0.0
        inv_p = m.inv_sqrt_wy_p[:, None] * m.inv_sqrt_wx[None, :]
        p_ph = p.astype(np.float64) * inv_p
        I_ph = p_int.astype(np.float64) * inv_p
        if m.pres_field is not None:
            if pres_g != 0.0:
                p_ph = p_ph + pres_g * m.pres_field
            if pres_I != 0.0:
                I_ph = I_ph + pres_I * m.pres_field

        deg = m.degree
        p1 = deg + 1
        hx = m.hx
        _, _, m1, k1, _ = _ref_1d_basis(deg)
        ep = 0.0
        ek = 0.0
        for slab in m.fluid_slabs:
            c0, c1 = slab.cell_row_start, slab.cell_row_end
            r0, r1 = slab.node_row_start, slab.node_row_end + 1
            hy = m.f_cell_hy[c0:c1]
            inv_K = m.f_cell_inv_K[c0:c1]
            inv_rho = m.f_cell_inv_rho[c0:c1]

            p_cells = sliding_window_view(p_ph[r0:r1], (p1, p1))[::deg, ::deg]
            mp_cells = _mass_cells_contract(p_cells, m1, m1, inv_K * hx * hy)
            ep += 0.5 * float(np.sum(p_cells * mp_cells))

            I_cells = sliding_window_view(I_ph[r0:r1], (p1, p1))[::deg, ::deg]
            kp_cells = _fluid_cells_contract(I_cells, m1, k1, m1, k1, hx, hy, inv_rho)
            ek += 0.5 * float(np.sum(I_cells * kp_cells))
        return ep, ek

    def run(
        self,
        dt: float,
        n_steps: int,
        stride: int,
        *,
        integrator: str = "rk4",
        record_energy: bool = True,
        history_store: HistoryStore | None = None,
        report_every: int | None = None,
        log_func: Callable[[str], None] | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        """Run explicit time integration (``'rk4'`` or ``'central_diff'``) on CPU."""
        if integrator == "central_diff":
            return self._run_central_diff(
                dt,
                n_steps,
                stride,
                record_energy=record_energy,
                history_store=history_store,
                report_every=report_every,
                log_func=log_func,
            )
        if integrator != "rk4":
            raise ValueError(f"Unknown integrator {integrator!r}; choose 'rk4' or 'central_diff'")
        m = self.model
        self.used_cuda_graphs = False
        dt_t = self.dtype
        dt_s = dt_t.type(dt)
        half_dt = dt_t.type(0.5 * dt)
        dt6 = dt_t.type(dt / 6.0)
        two = dt_t.type(2.0)

        src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=4
        )
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 2
        n_sensors = len(m.sensor_x)
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        u1 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        u2 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        v1 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        v2 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        p = np.zeros((m.Ny_f, m.Nx), dtype=dt_t) if m.Ny_f > 0 else None
        w = np.zeros((m.Ny_f, m.Nx), dtype=dt_t) if m.Ny_f > 0 else None
        p_int = np.zeros((m.Ny_f, m.Nx), dtype=dt_t) if m.Ny_f > 0 else None

        # Initial sample t = 0
        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
        init_vals = self.sample_sensors(u1, u2, v1, v2, p, p_int, g0, I0)
        for c_i in range(ncomp):
            histories[c_i][0] = init_vals[c_i]
        if record_energy and m.Ny_f > 0:
            fluid_energy[0] = self.fluid_energy(p, p_int, g0, I0)

        rep = report_every if report_every is not None else max(1, n_steps // 10)
        t_loop = pytime.perf_counter()

        for step_idx in range(n_steps):
            st = src_table[step_idx]
            # Stage 1
            a1_1, a2_1, ap_1 = self._stage_rhs(u1, u2, v1, v2, p, w, st[0])
            if m.Ny_s > 0:
                acc_u1 = v1.copy()
                acc_u2 = v2.copy()
                acc_v1 = a1_1.copy()
                acc_v2 = a2_1.copy()
                tu1 = u1 + half_dt * v1
                tu2 = u2 + half_dt * v2
                tv1 = v1 + half_dt * a1_1
                tv2 = v2 + half_dt * a2_1
            else:
                tu1 = tu2 = tv1 = tv2 = None
            if m.Ny_f > 0:
                acc_p = w.copy()
                acc_w = ap_1.copy()
                acc_I = p.copy()
                tp = p + half_dt * w
                tw = w + half_dt * ap_1
            else:
                tp = tw = None

            # Stage 2
            a1_2, a2_2, ap_2 = self._stage_rhs(tu1, tu2, tv1, tv2, tp, tw, st[1])
            if m.Ny_s > 0:
                acc_u1 += two * tv1
                acc_u2 += two * tv2
                acc_v1 += two * a1_2
                acc_v2 += two * a2_2
                tu1 = u1 + half_dt * tv1
                tu2 = u2 + half_dt * tv2
                tv1 = v1 + half_dt * a1_2
                tv2 = v2 + half_dt * a2_2
            if m.Ny_f > 0:
                acc_p += two * tw
                acc_w += two * ap_2
                acc_I += two * tp
                tp = p + half_dt * tw
                tw = w + half_dt * ap_2

            # Stage 3
            a1_3, a2_3, ap_3 = self._stage_rhs(tu1, tu2, tv1, tv2, tp, tw, st[2])
            if m.Ny_s > 0:
                acc_u1 += two * tv1
                acc_u2 += two * tv2
                acc_v1 += two * a1_3
                acc_v2 += two * a2_3
                tu1 = u1 + dt_s * tv1
                tu2 = u2 + dt_s * tv2
                tv1 = v1 + dt_s * a1_3
                tv2 = v2 + dt_s * a2_3
            if m.Ny_f > 0:
                acc_p += two * tw
                acc_w += two * ap_3
                acc_I += two * tp
                tp = p + dt_s * tw
                tw = w + dt_s * ap_3

            # Stage 4
            a1_4, a2_4, ap_4 = self._stage_rhs(tu1, tu2, tv1, tv2, tp, tw, st[3])
            if m.Ny_s > 0:
                u1 += dt6 * (acc_u1 + tv1)
                u2 += dt6 * (acc_u2 + tv2)
                v1 += dt6 * (acc_v1 + a1_4)
                v2 += dt6 * (acc_v2 + a2_4)
            if m.Ny_f > 0:
                p += dt6 * (acc_p + tw)
                w += dt6 * (acc_w + ap_4)
                p_int += dt6 * (acc_I + tp)

            step = step_idx + 1
            if step % stride == 0:
                row = step // stride
                gk = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
                Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
                vals = self.sample_sensors(u1, u2, v1, v2, p, p_int, gk, Ik)
                for c_i in range(ncomp):
                    histories[c_i][row] = vals[c_i]
                if record_energy and m.Ny_f > 0:
                    fluid_energy[row] = self.fluid_energy(p, p_int, gk, Ik)

            if step % rep == 0 or step == n_steps:
                for arr in (u1, u2, v1, v2, p, w, p_int):
                    if arr is not None and not np.isfinite(arr).all():
                        raise FloatingPointError(f"Non-finite state at step {step}/{n_steps}")
                if log_func is not None and step % rep == 0:
                    elapsed = pytime.perf_counter() - t_loop
                    eta = elapsed / step * (n_steps - step)
                    log_func(
                        f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps}  "
                        f"elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                    )

        loop_seconds = pytime.perf_counter() - t_loop
        return times, histories, fluid_energy, loop_seconds

    def _run_central_diff(
        self,
        dt: float,
        n_steps: int,
        stride: int,
        *,
        record_energy: bool = True,
        history_store: HistoryStore | None = None,
        report_every: int | None = None,
        log_func: Callable[[str], None] | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        """Run 2nd-order leapfrog / central-difference time integration on CPU."""
        m = self.model
        self.used_cuda_graphs = False
        dt_t = self.dtype
        dt_s = dt_t.type(dt)
        half_dt = dt_t.type(0.5 * dt)
        c15 = dt_t.type(1.5)
        c05 = dt_t.type(-0.5)
        c20 = dt_t.type(2.0)

        src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=1
        )
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 2
        n_sensors = len(m.sensor_x)
        do_energy = bool(record_energy and m.Ny_f > 0)
        need_p_int = bool(m.Ny_f > 0 and (m.observable == "particle_velocity" or do_energy))
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        u1 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        u2 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        v1 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        v2 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        v1_prev = (
            np.zeros((m.Ny_s, m.Nx), dtype=dt_t)
            if (m.Ny_s > 0 and m.observable == "velocity")
            else None
        )
        v2_prev = (
            np.zeros((m.Ny_s, m.Nx), dtype=dt_t)
            if (m.Ny_s > 0 and m.observable == "velocity")
            else None
        )
        p = np.zeros((m.Ny_f, m.Nx), dtype=dt_t) if m.Ny_f > 0 else None
        w = np.zeros((m.Ny_f, m.Nx), dtype=dt_t) if m.Ny_f > 0 else None
        p_int = np.zeros((m.Ny_f, m.Nx), dtype=dt_t) if need_p_int else None

        # Initial sample t = 0
        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
        init_vals = self.sample_sensors(u1, u2, v1, v2, p, p_int, g0, I0)
        for c_i in range(ncomp):
            histories[c_i][0] = init_vals[c_i]
        if do_energy:
            fluid_energy[0] = self.fluid_energy(p, p_int, g0, I0)

        rep = report_every if report_every is not None else max(1, n_steps // 10)
        t_loop = pytime.perf_counter()

        for step_idx in range(n_steps):
            dt_v = half_dt if step_idx == 0 else dt_s
            a1, a2, ap = self._stage_rhs(u1, u2, v1, v2, p, w, src_table[step_idx, 0])
            if m.Ny_s > 0:
                if v1_prev is not None and v2_prev is not None:
                    v1_prev[:] = v1
                    v2_prev[:] = v2
                v1 = v1 + dt_v * a1
                v2 = v2 + dt_v * a2
                u1 = u1 + dt_s * v1
                u2 = u2 + dt_s * v2
            if m.Ny_f > 0:
                p_old = p
                w = w + dt_v * ap
                p = p_old + dt_s * w
                if p_int is not None:
                    p_int += half_dt * (p_old + p)

            step = step_idx + 1
            if step % stride == 0:
                row = step // stride
                gk = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
                Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
                if m.observable == "velocity" and v1 is not None and v2 is not None:
                    if step == 1:
                        sv1, sv2 = c20 * v1, c20 * v2
                    else:
                        assert v1_prev is not None and v2_prev is not None
                        sv1 = c15 * v1 + c05 * v1_prev
                        sv2 = c15 * v2 + c05 * v2_prev
                    vals = self.sample_sensors(u1, u2, sv1, sv2, p, p_int, gk, Ik)
                else:
                    vals = self.sample_sensors(u1, u2, v1, v2, p, p_int, gk, Ik)
                for c_i in range(ncomp):
                    histories[c_i][row] = vals[c_i]
                if do_energy:
                    fluid_energy[row] = self.fluid_energy(p, p_int, gk, Ik)

            if step % rep == 0 or step == n_steps:
                for arr in (u1, u2, v1, v2, p, w, p_int):
                    if arr is not None and not np.isfinite(arr).all():
                        raise FloatingPointError(f"Non-finite state at step {step}/{n_steps}")
                if log_func is not None and step % rep == 0:
                    elapsed = pytime.perf_counter() - t_loop
                    eta = elapsed / step * (n_steps - step)
                    log_func(
                        f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps}  "
                        f"elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                    )

        loop_seconds = pytime.perf_counter() - t_loop
        return times, histories, fluid_energy, loop_seconds


# ---------------------------------------------------------------------------
# Fused CUDA + CUDA-Graph Matrix-Free Executor
# ---------------------------------------------------------------------------
def _null_or_arr(arr: Any) -> Any:
    """Return CuPy array or 64-bit NULL pointer scalar (never Python ``None``)."""
    return arr if arr is not None else np.uint64(0)


class MatrixFreeCUDAExecutor:
    """Fused shared-memory CUDA matrix-free RK4 executor with CUDA Graph capture."""

    def __init__(
        self,
        model: StructuredWaveModel,
        device_info: DeviceInfo,
        precision: str = "double",
        *,
        cuda_graphs: bool = True,
        tile_thin: bool | tuple[bool, bool] | None = None,
    ) -> None:
        import cupy as cp

        from wavesimfem._mf_cuda_kernels import (
            BLOCK_THREADS,
            block_threads,
            compile_cuda_module,
            tile_dims,
        )

        self.model = model
        self.device_info = device_info
        self.device_id = (
            int(device_info.device.split(":", 1)[1]) if ":" in device_info.device else 0
        )
        prec = _normalize_precision(precision)
        self.dtype = np.dtype(np.float32 if prec == "single" else np.float64)
        self.precision = prec
        self.engine_name = "matrix_free_cuda"
        self.cuda_graphs_requested = bool(cuda_graphs)
        self.used_cuda_graphs = False
        self._block_2d = (BLOCK_THREADS,)
        self._sm_count = int(
            cp.cuda.runtime.getDeviceProperties(self.device_id)["multiProcessorCount"]
        )

        def _auto_tile_thin(ny_nodes: int, ny_cells: int) -> bool:
            if ny_nodes <= 0 or ny_cells <= 0:
                return False
            bx0, by0 = tile_dims(model.degree, tile_thin=False)
            std_blocks = ((model.Nx + bx0 - 1) // bx0) * ((ny_nodes + by0 - 1) // by0)
            return bool(std_blocks < self._sm_count)

        if tile_thin is None:
            self._tile_thin_s = _auto_tile_thin(model.Ny_s, model.ny_s_cells)
            self._tile_thin_f = _auto_tile_thin(model.Ny_f, model.ny_f_cells)
        elif isinstance(tile_thin, tuple):
            self._tile_thin_s = bool(tile_thin[0])
            self._tile_thin_f = bool(tile_thin[1])
        else:
            self._tile_thin_s = bool(tile_thin)
            self._tile_thin_f = bool(tile_thin)

        self._tile_bx_s, self._tile_by_s = tile_dims(model.degree, tile_thin=self._tile_thin_s)
        self._tile_bx_f, self._tile_by_f = tile_dims(model.degree, tile_thin=self._tile_thin_f)
        self._tile_bx, self._tile_by = self._tile_bx_s, self._tile_by_s
        self._block_s = (block_threads(tile_thin=self._tile_thin_s),)
        self._block_f = (block_threads(tile_thin=self._tile_thin_f),)

        self._scalar = np.float32 if self.dtype == np.dtype(np.float32) else np.float64
        has_sp_coeff = bool(model.alpha_sp > 0.0 or model.beta_sp > 0.0)
        has_s_visco = bool(model.Ny_s > 0 and np.any(model.s_cell_has_visco))
        has_s_gx = bool(model.Ny_s > 0 and has_sp_coeff and np.any(model.col_has_gx))
        has_s_gy = bool(model.Ny_s > 0 and has_sp_coeff and np.any(model.s_cell_has_gy))
        has_s_mono = bool(
            model.Ny_s > 0
            and (
                np.any(model.s_cell_D[:, 2] != 0.0)
                or np.any(model.s_cell_D[:, 4] != 0.0)
                or np.any(model.s_cell_Dv[:, 2] != 0.0)
                or np.any(model.s_cell_Dv[:, 4] != 0.0)
            )
        )
        has_f_dir = bool(model.Ny_f > 0 and np.any(model.free_p_mask == 0))
        has_f_rad = bool(
            model.Ny_f > 0
            and (
                np.any(model.rad_horiz != 0.0)
                or np.any(model.rad_left != 0.0)
                or np.any(model.rad_right != 0.0)
            )
        )
        mod_kwargs = {
            "has_s_visco": has_s_visco,
            "has_s_gx": has_s_gx,
            "has_s_gy": has_s_gy,
            "has_s_mono": has_s_mono,
            "has_f_dir": has_f_dir,
            "has_f_rad": has_f_rad,
            "has_iface": bool(model.n_ifaces > 0),
        }
        if model.Ny_s > 0 and model.Ny_f > 0 and self._tile_thin_s != self._tile_thin_f:
            self._mod_s = compile_cuda_module(
                model.degree,
                self.dtype.name,
                self.device_id,
                tile_thin=self._tile_thin_s,
                **mod_kwargs,
            )
            self._mod_f = compile_cuda_module(
                model.degree,
                self.dtype.name,
                self.device_id,
                tile_thin=self._tile_thin_f,
                **mod_kwargs,
            )
            self._mod = self._mod_f
        else:
            active_thin = self._tile_thin_s if model.Ny_s > 0 else self._tile_thin_f
            self._mod = compile_cuda_module(
                model.degree, self.dtype.name, self.device_id, tile_thin=active_thin, **mod_kwargs
            )
            self._mod_s = self._mod
            self._mod_f = self._mod

        self._k_solid = self._mod_s.get_function("solid_rk4_stage")
        self._k_fluid = self._mod_f.get_function("fluid_rk4_stage")
        self._k_solid_cd2 = self._mod_s.get_function("solid_cd2_step")
        self._k_fluid_cd2 = self._mod_f.get_function("fluid_cd2_step")
        self._k_solid_mv = self._mod_s.get_function("solid_scaled_matvec")
        self._k_fluid_mv = self._mod_f.get_function("fluid_scaled_matvec")
        self._k_sample = self._mod.get_function("sample_sensors_kernel")
        self._k_sample_vel = self._mod.get_function("sample_velocity_blend_kernel")
        self._k_energy = self._mod.get_function("fluid_energy_cells_kernel")
        self._k_bump = self._mod.get_function("bump_int_kernel")
        self._k_bump_all = self._mod.get_function("bump_counters_kernel")
        self._k_zero_e = self._mod.get_function("zero_energy_row_kernel")

        with self.device_context():
            self._upload_static(cp)

    def device_context(self) -> Any:
        import cupy as cp

        return cp.cuda.Device(self.device_id)

    def _to_dev(self, cp: Any, arr: np.ndarray | None, dtype: Any | None = None) -> Any:
        if arr is None:
            return None
        target = self.dtype if dtype is None else dtype
        out = cp.asarray(np.ascontiguousarray(arr, dtype=target))
        if np.issubdtype(out.dtype, np.floating) and not bool(cp.isfinite(out).all()):
            raise ValueError(
                f"Matrix-free device array exceeds requested floating-point precision ({self.precision})"
            )
        return out

    def _upload_static(self, cp: Any) -> None:
        m = self.model
        dt = self.dtype
        self._d_inv_sqrt_wx = self._to_dev(cp, m.inv_sqrt_wx, dt)
        self._d_inv_sqrt_wy_s = self._to_dev(cp, m.inv_sqrt_wy_s, dt) if m.Ny_s > 0 else None
        self._d_inv_sqrt_wy_p = self._to_dev(cp, m.inv_sqrt_wy_p, dt) if m.Ny_f > 0 else None

        self._d_col_has_gx = self._to_dev(cp, m.col_has_gx, np.int8)
        self._d_sx_m = self._to_dev(cp, m.sx_m, dt)
        self._d_sx_k = self._to_dev(cp, m.sx_k, dt)
        self._d_sx_g = self._to_dev(cp, m.sx_g, dt)

        def _compact_load_pair(
            a: np.ndarray | None, b: np.ndarray | None
        ) -> tuple[Any, Any, int, int]:
            nz_mask: np.ndarray | None = None
            for arr in (a, b):
                if arr is not None:
                    row_nz = np.any(arr != 0.0, axis=1)
                    nz_mask = row_nz if nz_mask is None else (nz_mask | row_nz)
            if nz_mask is None or not np.any(nz_mask):
                return None, None, 0, -1
            nz_rows = np.flatnonzero(nz_mask)
            lo, hi = int(nz_rows[0]), int(nz_rows[-1])
            da = self._to_dev(cp, a[lo : hi + 1, :], dt) if a is not None else None
            db = self._to_dev(cp, b[lo : hi + 1, :], dt) if b is not None else None
            return da, db, lo, hi

        # Solid static arrays
        if m.Ny_s > 0:
            self._d_s_cell_lo = self._to_dev(cp, m.s_cell_lo, np.int32)
            self._d_s_cell_hi = self._to_dev(cp, m.s_cell_hi, np.int32)
            self._d_s_cell_node_base = self._to_dev(cp, m.s_cell_node_base, np.int32)
            self._d_s_cell_hy = self._to_dev(cp, m.s_cell_hy, dt)
            self._d_s_cell_rho = self._to_dev(cp, m.s_cell_rho, dt)
            self._d_s_cell_D = self._to_dev(cp, m.s_cell_D, dt)
            self._d_s_cell_Dv = self._to_dev(cp, m.s_cell_Dv, dt)
            self._d_s_cell_has_visco = self._to_dev(cp, m.s_cell_has_visco, np.int8)
            self._d_s_cell_has_gy = self._to_dev(cp, m.s_cell_has_gy, np.int8)
            self._d_s_sy_m = self._to_dev(cp, m.s_sy_m, dt)
            self._d_s_sy_k = self._to_dev(cp, m.s_sy_k, dt)
            self._d_s_sy_g = self._to_dev(cp, m.s_sy_g, dt)
            self._d_s_iface_frow = self._to_dev(cp, m.s_iface_fluid_row, np.int32)
            self._d_s_iface_slot = self._to_dev(cp, m.s_iface_slot, np.int32)
            self._d_s_iface_sign = self._to_dev(cp, m.s_iface_sign, dt)
            (
                self._d_load_u1,
                self._d_load_u2,
                self._s_load_row_lo,
                self._s_load_row_hi,
            ) = _compact_load_pair(m.load_u1, m.load_u2)
            self._grid_s = (
                (m.Nx + self._tile_bx_s - 1) // self._tile_bx_s,
                (m.Ny_s + self._tile_by_s - 1) // self._tile_by_s,
            )

        # Fluid static arrays
        if m.Ny_f > 0:
            self._d_free_p = self._to_dev(cp, m.free_p_mask, np.int8)
            self._d_f_cell_lo = self._to_dev(cp, m.f_cell_lo, np.int32)
            self._d_f_cell_hi = self._to_dev(cp, m.f_cell_hi, np.int32)
            self._d_f_cell_node_base = self._to_dev(cp, m.f_cell_node_base, np.int32)
            self._d_f_cell_hy = self._to_dev(cp, m.f_cell_hy, dt)
            self._d_f_cell_inv_K = self._to_dev(cp, m.f_cell_inv_K, dt)
            self._d_f_cell_inv_rho = self._to_dev(cp, m.f_cell_inv_rho, dt)
            self._d_f_cell_has_gy = self._to_dev(cp, m.f_cell_has_gy, np.int8)
            self._d_f_sy_m = self._to_dev(cp, m.f_sy_m, dt)
            self._d_f_sy_k = self._to_dev(cp, m.f_sy_k, dt)
            self._d_rad_horiz = self._to_dev(cp, m.rad_horiz, dt)
            self._d_rad_left = self._to_dev(cp, m.rad_left, dt)
            self._d_rad_right = self._to_dev(cp, m.rad_right, dt)
            self._d_f_iface_slot = self._to_dev(cp, m.f_iface_slot, np.int32)
            self._d_f_iface_sign = self._to_dev(cp, m.f_iface_sign, dt)
            (
                self._d_load_p0,
                self._d_load_dp,
                self._f_load_row_lo,
                self._f_load_row_hi,
            ) = _compact_load_pair(m.load_p0, m.load_dp)
            self._d_pres_field = self._to_dev(cp, m.pres_field, dt)
            self._grid_f = (
                (m.Nx + self._tile_bx_f - 1) // self._tile_bx_f,
                (m.Ny_f + self._tile_by_f - 1) // self._tile_by_f,
            )

        # Sensors
        n_s = len(m.sensor_x)
        if n_s > 0:
            self._d_sens_xbase = self._to_dev(cp, m.sens_xbase, np.int32)
            self._d_sens_ybase = self._to_dev(cp, m.sens_ybase, np.int32)
            self._d_sens_wx = self._to_dev(cp, m.sens_wx, dt)
            self._d_sens_wy = self._to_dev(cp, m.sens_wy, dt)
            self._d_sens_dwx = self._to_dev(cp, m.sens_dwx, dt)
            self._d_sens_dwy = self._to_dev(cp, m.sens_dwy, dt)
            self._d_sens_pres_val = self._to_dev(cp, m.sens_pres_val, dt)
            self._d_sens_pres_gx = self._to_dev(cp, m.sens_pres_grad_x, dt)
            self._d_sens_pres_gy = self._to_dev(cp, m.sens_pres_grad_y, dt)

    def _scaled_solid_matvec(self, x_flat: Any, *, mode: int) -> Any:
        import cupy as cp

        m = self.model
        n = m.Ny_s * m.Nx
        x1 = cp.ascontiguousarray(x_flat[:n], dtype=self.dtype)
        x2 = cp.ascontiguousarray(x_flat[n:], dtype=self.dtype)
        y1 = cp.empty(n, dtype=self.dtype)
        y2 = cp.empty(n, dtype=self.dtype)
        sc = self._scalar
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

    def _scaled_fluid_matvec(self, x_flat: Any, *, mode: int) -> Any:
        import cupy as cp

        m = self.model
        n = m.Ny_f * m.Nx
        x = cp.ascontiguousarray(x_flat, dtype=self.dtype)
        y = cp.empty(n, dtype=self.dtype)
        sc = self._scalar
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

    def run(
        self,
        dt: float,
        n_steps: int,
        stride: int,
        *,
        integrator: str = "rk4",
        record_energy: bool = True,
        history_store: HistoryStore | None = None,
        report_every: int | None = None,
        log_func: Callable[[str], None] | None = None,
        stream: Any | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        """Run fused RK4 or central-difference integration on CUDA (with CUDA Graphs)."""
        if integrator == "central_diff":
            return self._run_central_diff(
                dt,
                n_steps,
                stride,
                record_energy=record_energy,
                history_store=history_store,
                report_every=report_every,
                log_func=log_func,
                stream=stream,
            )
        if integrator != "rk4":
            raise ValueError(f"Unknown integrator {integrator!r}; choose 'rk4' or 'central_diff'")
        import cupy as cp

        m = self.model
        self.used_cuda_graphs = False
        dt_t = self.dtype
        sc = self._scalar
        src_table_h, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=4
        )
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 2
        n_sensors = len(m.sensor_x)
        obs_mode = (
            0
            if m.observable in ("displacement", "velocity")
            else (1 if m.observable == "pressure" else 2)
        )
        do_energy = bool(record_energy and m.Ny_f > 0)
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        sample_cols = ncomp * n_sensors
        sample_bytes = max(1, sample_cols * dt_t.itemsize + (16 if do_energy else 0))
        chunk_rows = int(min(max(1, n_samples - 1), max(1, HISTORY_CHUNK_BYTES // sample_bytes)))

        with self.device_context():
            active_stream = stream if stream is not None else cp.cuda.Stream(non_blocking=True)
            with active_stream:
                d_src_table = self._to_dev(cp, src_table_h, dt_t)
                src_stride_terms = int(src_table_h.shape[2])

                # Sample-indexed prescribed pressure / integral histories on device
                d_pres_g_hist = None
                d_pres_I_hist = None
                if pres_g_steps is not None and pres_I_steps is not None:
                    sample_steps = np.arange(n_samples, dtype=np.int64) * stride
                    d_pres_g_hist = self._to_dev(cp, pres_g_steps[sample_steps], dt_t)
                    d_pres_I_hist = self._to_dev(cp, pres_I_steps[sample_steps], dt_t)

                # Allocate state & RK4 stage buffers
                ns = m.Ny_s * m.Nx
                nf = m.Ny_f * m.Nx
                if m.Ny_s > 0:
                    U1, U2, V1, V2 = (cp.zeros(ns, dtype=dt_t) for _ in range(4))
                    U1_a, U2_a, V1_a, V2_a = (cp.zeros(ns, dtype=dt_t) for _ in range(4))
                    U1_b, U2_b, V1_b, V2_b = (cp.zeros(ns, dtype=dt_t) for _ in range(4))
                    acc_u1, acc_u2, acc_v1, acc_v2 = (cp.zeros(ns, dtype=dt_t) for _ in range(4))
                    solid_state_vecs = (U1, U2, V1, V2)
                else:
                    U1 = U2 = V1 = V2 = None
                    U1_a = U2_a = V1_a = V2_a = None
                    U1_b = U2_b = V1_b = V2_b = None
                    acc_u1 = acc_u2 = acc_v1 = acc_v2 = None
                    solid_state_vecs = ()

                need_p_int = bool(m.Ny_f > 0 and (m.observable == "particle_velocity" or do_energy))
                if m.Ny_f > 0:
                    P, W = (cp.zeros(nf, dtype=dt_t) for _ in range(2))
                    P_a, W_a = (cp.zeros(nf, dtype=dt_t) for _ in range(2))
                    P_b, W_b = (cp.zeros(nf, dtype=dt_t) for _ in range(2))
                    acc_p, acc_w = (cp.zeros(nf, dtype=dt_t) for _ in range(2))
                    if need_p_int:
                        P_int = cp.zeros(nf, dtype=dt_t)
                        acc_I = cp.zeros(nf, dtype=dt_t)
                        fluid_state_vecs = (P, W, P_int)
                    else:
                        P_int = None
                        acc_I = None
                        fluid_state_vecs = (P, W)
                else:
                    P = W = P_int = P_a = W_a = P_b = W_b = acc_p = acc_w = acc_I = None
                    fluid_state_vecs = ()

                d_au2_iface = cp.zeros(m.n_ifaces * m.Nx, dtype=dt_t) if m.n_ifaces > 0 else None
                d_ring = cp.zeros((chunk_rows, max(1, sample_cols)), dtype=dt_t)
                d_energy_ring = cp.zeros((chunk_rows, 2), dtype=cp.float64) if do_energy else None

                d_step = cp.zeros(1, dtype=cp.int32)
                d_row = cp.zeros(1, dtype=cp.int32)
                d_sample_idx = cp.zeros(1, dtype=cp.int32)

                # Helper closures emitting the exact kernel sequence onto active_stream
                def _launch_bump(step_d: int, row_d: int, sidx_d: int) -> None:
                    self._k_bump_all(
                        (1,),
                        (1,),
                        (
                            d_step if step_d else np.uint64(0),
                            np.int32(step_d),
                            d_row if row_d else np.uint64(0),
                            np.int32(row_d),
                            d_sample_idx if sidx_d else np.uint64(0),
                            np.int32(sidx_d),
                        ),
                    )

                def _launch_zero_energy(row_offset: int, count: int) -> None:
                    zgrid = ((count + 127) // 128,)
                    self._k_zero_e(
                        zgrid,
                        (128,),
                        (d_energy_ring, d_row, np.int32(row_offset), np.int32(count)),
                    )

                def _launch_stage(stage_idx: int, step_offset: int = 0) -> None:
                    if stage_idx == 0:
                        su_in = (U1, U2, V1, V2)
                        su_out = (U1_a, U2_a, V1_a, V2_a)
                        fp_in = (P, W)
                        fp_out = (P_a, W_a, P_int)
                    elif stage_idx == 1:
                        su_in = (U1_a, U2_a, V1_a, V2_a)
                        su_out = (U1_b, U2_b, V1_b, V2_b)
                        fp_in = (P_a, W_a)
                        fp_out = (P_b, W_b, P_int)
                    elif stage_idx == 2:
                        su_in = (U1_b, U2_b, V1_b, V2_b)
                        su_out = (U1_a, U2_a, V1_a, V2_a)
                        fp_in = (P_b, W_b)
                        fp_out = (P_a, W_a, P_int)
                    else:
                        su_in = (U1_a, U2_a, V1_a, V2_a)
                        su_out = (U1, U2, V1, V2)
                        fp_in = (P_a, W_a)
                        fp_out = (P, W, P_int)

                    if m.Ny_s > 0:
                        self._k_solid(
                            self._grid_s,
                            self._block_s,
                            (
                                U1,
                                U2,
                                V1,
                                V2,
                                su_in[0],
                                su_in[1],
                                su_in[2],
                                su_in[3],
                                su_out[0],
                                su_out[1],
                                su_out[2],
                                su_out[3],
                                acc_u1,
                                acc_u2,
                                acc_v1,
                                acc_v2,
                                _null_or_arr(fp_in[0]),
                                _null_or_arr(d_au2_iface),
                                _null_or_arr(self._d_load_u1),
                                _null_or_arr(self._d_load_u2),
                                np.int32(self._s_load_row_lo),
                                np.int32(self._s_load_row_hi),
                                d_src_table,
                                d_step,
                                np.int32(step_offset),
                                np.int32(src_stride_terms),
                                np.int32(stage_idx),
                                sc(dt),
                                np.int32(m.Nx),
                                np.int32(m.Ny_s),
                                np.int32(m.nx),
                                sc(m.hx),
                                sc(m.alpha_sp),
                                sc(m.beta_sp),
                                self._d_inv_sqrt_wx,
                                self._d_inv_sqrt_wy_s,
                                _null_or_arr(self._d_inv_sqrt_wy_p),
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
                                self._d_s_iface_frow,
                                self._d_s_iface_slot,
                                self._d_s_iface_sign,
                                np.int32(1 if m.solid_has_damping else 0),
                                sc(0.0),
                            ),
                        )

                    if m.Ny_f > 0:
                        self._k_fluid(
                            self._grid_f,
                            self._block_f,
                            (
                                P,
                                W,
                                _null_or_arr(P_int),
                                fp_in[0],
                                fp_in[1],
                                fp_out[0],
                                fp_out[1],
                                _null_or_arr(fp_out[2]),
                                acc_p,
                                acc_w,
                                _null_or_arr(acc_I),
                                _null_or_arr(d_au2_iface),
                                _null_or_arr(self._d_load_p0),
                                _null_or_arr(self._d_load_dp),
                                np.int32(self._f_load_row_lo),
                                np.int32(self._f_load_row_hi),
                                d_src_table,
                                d_step,
                                np.int32(step_offset),
                                np.int32(src_stride_terms),
                                np.int32(stage_idx),
                                sc(dt),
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
                                self._d_f_iface_slot,
                                self._d_f_iface_sign,
                                np.int32(1 if m.fluid_has_damping else 0),
                                sc(0.0),
                                sc(0.0),
                            ),
                        )

                def _launch_one_step(step_offset: int = 0, *, bump: bool = False) -> None:
                    for s_i in range(4):
                        _launch_stage(s_i, step_offset)
                    if bump:
                        _launch_bump(1, 0, 0)

                # Sensor + energy launch helper
                if obs_mode == 0:
                    f1_sens = U1 if m.observable == "displacement" else V1
                    f2_sens = U2 if m.observable == "displacement" else V2
                    inv_wy_sens = self._d_inv_sqrt_wy_s
                    pres_hist_sens = None
                elif obs_mode == 1:
                    f1_sens = P
                    f2_sens = None
                    inv_wy_sens = self._d_inv_sqrt_wy_p
                    pres_hist_sens = d_pres_g_hist
                else:
                    f1_sens = P_int
                    f2_sens = None
                    inv_wy_sens = self._d_inv_sqrt_wy_p
                    pres_hist_sens = d_pres_I_hist

                sens_grid = ((n_sensors + 127) // 128,) if n_sensors > 0 else (1,)
                energy_grid = ((m.nx + 31) // 32, (m.ny_f_cells + 7) // 8) if do_energy else (1, 1)

                def _launch_record(
                    row_offset: int = 0,
                    *,
                    zero_energy: bool = True,
                    bump: bool = False,
                ) -> None:
                    if n_sensors > 0:
                        self._k_sample(
                            sens_grid,
                            (128,),
                            (
                                f1_sens,
                                _null_or_arr(f2_sens),
                                self._d_inv_sqrt_wx,
                                inv_wy_sens,
                                self._d_sens_xbase,
                                self._d_sens_ybase,
                                self._d_sens_wx,
                                self._d_sens_wy,
                                _null_or_arr(self._d_sens_dwx),
                                _null_or_arr(self._d_sens_dwy),
                                _null_or_arr(self._d_sens_pres_val),
                                _null_or_arr(self._d_sens_pres_gx),
                                _null_or_arr(self._d_sens_pres_gy),
                                _null_or_arr(pres_hist_sens),
                                d_ring,
                                d_row,
                                d_sample_idx,
                                np.int32(row_offset),
                                np.int32(m.Nx),
                                np.int32(n_sensors),
                                np.int32(obs_mode),
                            ),
                        )
                    if do_energy:
                        if zero_energy:
                            _launch_zero_energy(row_offset, 1)
                        self._k_energy(
                            energy_grid,
                            self._block_2d,
                            (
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
                                d_energy_ring,
                                d_row,
                                d_sample_idx,
                                np.int32(row_offset),
                                np.int32(m.Nx),
                                np.int32(m.nx),
                                np.int32(m.ny_f_cells),
                                sc(m.hx),
                            ),
                        )
                    if bump:
                        _launch_bump(0, 1, 1)

                # Record initial t = 0 state into row 0 (also warms up sample & energy kernels!)
                _launch_record(0, zero_energy=True, bump=True)
                active_stream.synchronize()
                if n_sensors > 0:
                    init_host = cp.asnumpy(d_ring[0, :sample_cols])
                    if ncomp == 1:
                        histories[0][0] = init_host
                    else:
                        histories[0][0] = init_host[0::2]
                        histories[1][0] = init_host[1::2]
                if do_energy:
                    fluid_energy[0] = cp.asnumpy(d_energy_ring[0])

                if n_steps == 0:
                    return times, histories, fluid_energy, 0.0

                # Warm up RK4 kernels once, then reset state to exact zeros before graph capture
                _launch_one_step(0, bump=True)
                active_stream.synchronize()
                for vec in (*solid_state_vecs, *fluid_state_vecs):
                    vec.fill(0)
                d_step.fill(0)
                d_row.fill(0)
                d_sample_idx.fill(1)
                active_stream.synchronize()

                # Capture CUDA Graphs with exact capture-time step/row offsets and ONE counter bump
                sample_graph = None
                batch_graph = None
                batch_samples = 1
                total_rec_samples = n_samples - 1
                kernels_per_step = 4 * ((1 if m.Ny_s > 0 else 0) + (1 if m.Ny_f > 0 else 0))
                if (
                    self.cuda_graphs_requested
                    and total_rec_samples > 0
                    and stride * max(1, kernels_per_step) <= 4096
                ):
                    capturing = False
                    try:
                        # Target ~256 steps per batch graph launch, bounded by chunk_rows, run length, and node cap
                        target_steps = int(getattr(self, "_rk4_graph_target_steps", 256))
                        max_batch_nodes = max(1, 4096 // max(1, stride * max(1, kernels_per_step)))
                        target_batch = max(
                            1,
                            min(
                                chunk_rows,
                                total_rec_samples,
                                target_steps // max(1, stride),
                                max_batch_nodes,
                            ),
                        )
                        active_stream.begin_capture()
                        capturing = True
                        if do_energy:
                            _launch_zero_energy(0, 1)
                        for s_off in range(stride):
                            _launch_one_step(s_off, bump=False)
                        _launch_record(0, zero_energy=False, bump=False)
                        _launch_bump(stride, 1, 1)
                        sample_graph = active_stream.end_capture()
                        capturing = False

                        if target_batch > 1:
                            batch_samples = target_batch
                            active_stream.begin_capture()
                            capturing = True
                            if do_energy:
                                _launch_zero_energy(0, batch_samples)
                            for r_off in range(batch_samples):
                                base_off = r_off * stride
                                for k in range(stride):
                                    _launch_one_step(base_off + k, bump=False)
                                _launch_record(r_off, zero_energy=False, bump=False)
                            _launch_bump(batch_samples * stride, batch_samples, batch_samples)
                            batch_graph = active_stream.end_capture()
                            capturing = False
                        self.used_cuda_graphs = True
                    except Exception as exc:
                        if capturing:
                            with contextlib.suppress(Exception):
                                active_stream.end_capture()
                        warn(
                            f"CUDA Graph capture unavailable ({exc}); "
                            "falling back to direct matrix-free CUDA kernel launches."
                        )
                        sample_graph = None
                        batch_graph = None
                        batch_samples = 1
                        self.used_cuda_graphs = False

                # Main time-marching loop
                rep = report_every if report_every is not None else max(1, n_steps // 10)
                next_report = rep
                samples_done = 0
                pending = 0
                write_cursor = 1

                def _flush_ring() -> None:
                    nonlocal pending, write_cursor
                    if pending == 0:
                        return
                    active_stream.synchronize()
                    if n_sensors > 0:
                        vals_h = cp.asnumpy(d_ring[:pending, :sample_cols])
                        end = write_cursor + pending
                        if ncomp == 1:
                            histories[0][write_cursor:end] = vals_h
                        else:
                            histories[0][write_cursor:end] = vals_h[:, 0::2]
                            histories[1][write_cursor:end] = vals_h[:, 1::2]
                    if do_energy:
                        fluid_energy[write_cursor : write_cursor + pending] = cp.asnumpy(
                            d_energy_ring[:pending]
                        )
                    write_cursor += pending
                    pending = 0
                    d_row.fill(0)

                def _check_finite(step_now: int) -> None:
                    for vec in (*solid_state_vecs, *fluid_state_vecs):
                        if not bool(cp.isfinite(vec).all()):
                            raise FloatingPointError(
                                f"Non-finite GPU matrix-free state at step {step_now}/{n_steps}"
                            )

                t_loop = pytime.perf_counter()
                while samples_done < total_rec_samples:
                    remaining_total = total_rec_samples - samples_done
                    remaining_ring = chunk_rows - pending
                    if (
                        batch_graph is not None
                        and remaining_total >= batch_samples
                        and remaining_ring >= batch_samples
                    ):
                        batch_graph.launch(stream=active_stream)
                        samples_done += batch_samples
                        pending += batch_samples
                    elif sample_graph is not None:
                        sample_graph.launch(stream=active_stream)
                        samples_done += 1
                        pending += 1
                    else:
                        for s_off in range(stride):
                            _launch_one_step(s_off, bump=False)
                        _launch_record(0, zero_energy=True, bump=False)
                        _launch_bump(stride, 1, 1)
                        samples_done += 1
                        pending += 1

                    step_now = samples_done * stride
                    if pending >= chunk_rows:
                        _flush_ring()
                    if step_now >= next_report or samples_done == total_rec_samples:
                        _flush_ring()
                        _check_finite(step_now)
                        if log_func is not None and step_now >= next_report:
                            elapsed = pytime.perf_counter() - t_loop
                            eta = elapsed / step_now * (n_steps - step_now)
                            log_func(
                                f"  [{100.0 * step_now / n_steps:5.1f}%]  "
                                f"step {step_now}/{n_steps}  elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                            )
                            while next_report <= step_now:
                                next_report += rep

                # Handle any tail steps if n_steps is not a multiple of stride (sampled_time_grid rounds, so normally 0)
                tail_steps = n_steps - total_rec_samples * stride
                for t_off in range(tail_steps):
                    _launch_one_step(t_off, bump=False)
                if tail_steps > 0:
                    _launch_bump(tail_steps, 0, 0)
                    active_stream.synchronize()
                    _check_finite(n_steps)
                _flush_ring()
                active_stream.synchronize()
                loop_seconds = pytime.perf_counter() - t_loop

        return times, histories, fluid_energy, loop_seconds

    def _run_central_diff(
        self,
        dt: float,
        n_steps: int,
        stride: int,
        *,
        record_energy: bool = True,
        history_store: HistoryStore | None = None,
        report_every: int | None = None,
        log_func: Callable[[str], None] | None = None,
        stream: Any | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        """Run 2nd-order leapfrog / central-difference integration on CUDA with CUDA Graphs."""
        import cupy as cp

        m = self.model
        self.used_cuda_graphs = False
        dt_t = self.dtype
        sc = self._scalar
        src_table_h, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=1
        )
        src_table_2d = src_table_h[:, 0, :]
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 2
        n_sensors = len(m.sensor_x)
        obs_mode = (
            0
            if m.observable in ("displacement", "velocity")
            else (1 if m.observable == "pressure" else 2)
        )
        is_vel_obs = m.observable == "velocity"
        do_energy = bool(record_energy and m.Ny_f > 0)
        need_p_int = bool(m.Ny_f > 0 and (m.observable == "particle_velocity" or do_energy))
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        sample_cols = ncomp * n_sensors
        sample_bytes = max(1, sample_cols * dt_t.itemsize + (16 if do_energy else 0))
        chunk_rows = int(min(max(1, n_samples - 1), max(1, HISTORY_CHUNK_BYTES // sample_bytes)))

        with self.device_context():
            active_stream = stream if stream is not None else cp.cuda.Stream(non_blocking=True)
            with active_stream:
                d_src_table = self._to_dev(cp, src_table_2d, dt_t)
                src_stride_terms = int(src_table_2d.shape[1])

                d_pres_g_hist = None
                d_pres_I_hist = None
                if pres_g_steps is not None and pres_I_steps is not None:
                    sample_steps = np.arange(n_samples, dtype=np.int64) * stride
                    d_pres_g_hist = self._to_dev(cp, pres_g_steps[sample_steps], dt_t)
                    d_pres_I_hist = self._to_dev(cp, pres_I_steps[sample_steps], dt_t)

                # Period-2 ping-pong state buffers (only 8 solid / 4 fluid arrays!)
                ns = m.Ny_s * m.Nx
                nf = m.Ny_f * m.Nx
                if m.Ny_s > 0:
                    s_bufs = [
                        tuple(cp.zeros(ns, dtype=dt_t) for _ in range(4)),
                        tuple(cp.zeros(ns, dtype=dt_t) for _ in range(4)),
                    ]
                    solid_state_vecs = (*s_bufs[0], *s_bufs[1])
                else:
                    s_bufs = [(None, None, None, None), (None, None, None, None)]
                    solid_state_vecs = ()

                if m.Ny_f > 0:
                    f_bufs = [
                        tuple(cp.zeros(nf, dtype=dt_t) for _ in range(2)),
                        tuple(cp.zeros(nf, dtype=dt_t) for _ in range(2)),
                    ]
                    P_int = cp.zeros(nf, dtype=dt_t) if need_p_int else None
                    fluid_state_vecs = (
                        (*f_bufs[0], *f_bufs[1], P_int)
                        if P_int is not None
                        else (*f_bufs[0], *f_bufs[1])
                    )
                else:
                    f_bufs = [(None, None), (None, None)]
                    P_int = None
                    fluid_state_vecs = ()

                d_au2_iface = cp.zeros(m.n_ifaces * m.Nx, dtype=dt_t) if m.n_ifaces > 0 else None
                d_ring = cp.zeros((chunk_rows, max(1, sample_cols)), dtype=dt_t)
                d_energy_ring = cp.zeros((chunk_rows, 2), dtype=cp.float64) if do_energy else None

                d_step = cp.zeros(1, dtype=cp.int32)
                d_row = cp.zeros(1, dtype=cp.int32)
                d_sample_idx = cp.zeros(1, dtype=cp.int32)

                def _launch_bump(step_d: int, row_d: int, sidx_d: int) -> None:
                    self._k_bump_all(
                        (1,),
                        (1,),
                        (
                            d_step if step_d else np.uint64(0),
                            np.int32(step_d),
                            d_row if row_d else np.uint64(0),
                            np.int32(row_d),
                            d_sample_idx if sidx_d else np.uint64(0),
                            np.int32(sidx_d),
                        ),
                    )

                def _launch_zero_energy(row_offset: int, count: int) -> None:
                    zgrid = ((count + 127) // 128,)
                    self._k_zero_e(
                        zgrid,
                        (128,),
                        (d_energy_ring, d_row, np.int32(row_offset), np.int32(count)),
                    )

                def _launch_cd2_step(
                    in_p: int,
                    out_p: int,
                    dt_v_val: float,
                    step_offset: int = 0,
                    *,
                    bump: bool = False,
                ) -> None:
                    su_in = s_bufs[in_p]
                    su_out = s_bufs[out_p]
                    fp_in = f_bufs[in_p]
                    fp_out = f_bufs[out_p]
                    if m.Ny_s > 0:
                        self._k_solid_cd2(
                            self._grid_s,
                            self._block_s,
                            (
                                su_in[0],
                                su_in[1],
                                su_in[2],
                                su_in[3],
                                su_out[0],
                                su_out[1],
                                su_out[2],
                                su_out[3],
                                _null_or_arr(fp_in[0]),
                                _null_or_arr(d_au2_iface),
                                _null_or_arr(self._d_load_u1),
                                _null_or_arr(self._d_load_u2),
                                np.int32(self._s_load_row_lo),
                                np.int32(self._s_load_row_hi),
                                d_src_table,
                                d_step,
                                np.int32(step_offset),
                                np.int32(src_stride_terms),
                                sc(dt_v_val),
                                sc(dt),
                                np.int32(m.Nx),
                                np.int32(m.Ny_s),
                                np.int32(m.nx),
                                sc(m.hx),
                                sc(m.alpha_sp),
                                sc(m.beta_sp),
                                self._d_inv_sqrt_wx,
                                self._d_inv_sqrt_wy_s,
                                _null_or_arr(self._d_inv_sqrt_wy_p),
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
                                self._d_s_iface_frow,
                                self._d_s_iface_slot,
                                self._d_s_iface_sign,
                                np.int32(1 if m.solid_has_damping else 0),
                            ),
                        )
                    if m.Ny_f > 0:
                        self._k_fluid_cd2(
                            self._grid_f,
                            self._block_f,
                            (
                                fp_in[0],
                                fp_in[1],
                                fp_out[0],
                                fp_out[1],
                                _null_or_arr(P_int),
                                _null_or_arr(d_au2_iface),
                                _null_or_arr(self._d_load_p0),
                                _null_or_arr(self._d_load_dp),
                                np.int32(self._f_load_row_lo),
                                np.int32(self._f_load_row_hi),
                                d_src_table,
                                d_step,
                                np.int32(step_offset),
                                np.int32(src_stride_terms),
                                sc(dt_v_val),
                                sc(dt),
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
                                self._d_f_iface_slot,
                                self._d_f_iface_sign,
                                np.int32(1 if m.fluid_has_damping else 0),
                            ),
                        )
                    if bump:
                        _launch_bump(1, 0, 0)

                sens_grid = ((n_sensors + 127) // 128,) if n_sensors > 0 else (1,)
                energy_grid = ((m.nx + 31) // 32, (m.ny_f_cells + 7) // 8) if do_energy else (1, 1)

                def _launch_record(
                    cur_p: int,
                    *,
                    vel_mode: str = "steady",
                    row_offset: int = 0,
                    zero_energy: bool = True,
                    bump: bool = False,
                ) -> None:
                    prev_p = 1 - cur_p
                    if n_sensors > 0:
                        if is_vel_obs:
                            if vel_mode == "init":
                                c_curr, c_prev = 1.0, 0.0
                                v1p = v2p = None
                            elif vel_mode == "step1":
                                c_curr, c_prev = 2.0, 0.0
                                v1p = v2p = None
                            else:
                                c_curr, c_prev = 1.5, -0.5
                                v1p, v2p = s_bufs[prev_p][2], s_bufs[prev_p][3]
                            self._k_sample_vel(
                                sens_grid,
                                (128,),
                                (
                                    s_bufs[cur_p][2],
                                    s_bufs[cur_p][3],
                                    _null_or_arr(v1p),
                                    _null_or_arr(v2p),
                                    sc(c_curr),
                                    sc(c_prev),
                                    self._d_inv_sqrt_wx,
                                    self._d_inv_sqrt_wy_s,
                                    self._d_sens_xbase,
                                    self._d_sens_ybase,
                                    self._d_sens_wx,
                                    self._d_sens_wy,
                                    d_ring,
                                    d_row,
                                    np.int32(row_offset),
                                    np.int32(m.Nx),
                                    np.int32(n_sensors),
                                ),
                            )
                        else:
                            if obs_mode == 0:
                                f1_s, f2_s = s_bufs[cur_p][0], s_bufs[cur_p][1]
                                iwy_s, ph_s = self._d_inv_sqrt_wy_s, None
                            elif obs_mode == 1:
                                f1_s, f2_s = f_bufs[cur_p][0], None
                                iwy_s, ph_s = self._d_inv_sqrt_wy_p, d_pres_g_hist
                            else:
                                f1_s, f2_s = P_int, None
                                iwy_s, ph_s = self._d_inv_sqrt_wy_p, d_pres_I_hist
                            self._k_sample(
                                sens_grid,
                                (128,),
                                (
                                    f1_s,
                                    _null_or_arr(f2_s),
                                    self._d_inv_sqrt_wx,
                                    iwy_s,
                                    self._d_sens_xbase,
                                    self._d_sens_ybase,
                                    self._d_sens_wx,
                                    self._d_sens_wy,
                                    _null_or_arr(self._d_sens_dwx),
                                    _null_or_arr(self._d_sens_dwy),
                                    _null_or_arr(self._d_sens_pres_val),
                                    _null_or_arr(self._d_sens_pres_gx),
                                    _null_or_arr(self._d_sens_pres_gy),
                                    _null_or_arr(ph_s),
                                    d_ring,
                                    d_row,
                                    d_sample_idx,
                                    np.int32(row_offset),
                                    np.int32(m.Nx),
                                    np.int32(n_sensors),
                                    np.int32(obs_mode),
                                ),
                            )
                    if do_energy:
                        if zero_energy:
                            _launch_zero_energy(row_offset, 1)
                        self._k_energy(
                            energy_grid,
                            self._block_2d,
                            (
                                f_bufs[cur_p][0],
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
                                d_energy_ring,
                                d_row,
                                d_sample_idx,
                                np.int32(row_offset),
                                np.int32(m.Nx),
                                np.int32(m.nx),
                                np.int32(m.ny_f_cells),
                                sc(m.hx),
                            ),
                        )
                    if bump:
                        _launch_bump(0, 1, 1)

                # Record initial t = 0 state into row 0
                _launch_record(0, vel_mode="init", row_offset=0, zero_energy=True, bump=True)
                active_stream.synchronize()
                if n_sensors > 0:
                    init_host = cp.asnumpy(d_ring[0, :sample_cols])
                    if ncomp == 1:
                        histories[0][0] = init_host
                    else:
                        histories[0][0] = init_host[0::2]
                        histories[1][0] = init_host[1::2]
                if do_energy:
                    fluid_energy[0] = cp.asnumpy(d_energy_ring[0])

                if n_steps == 0:
                    return times, histories, fluid_energy, 0.0

                # Warm up CD2 kernels once, then reset state to exact zeros before graph capture
                _launch_cd2_step(0, 1, 0.5 * dt, step_offset=0, bump=True)
                active_stream.synchronize()
                for vec in (*solid_state_vecs, *fluid_state_vecs):
                    vec.fill(0)
                d_step.fill(0)
                d_row.fill(0)
                d_sample_idx.fill(1)
                active_stream.synchronize()

                # Capture steady-state CUDA Graphs aligned to post-sample-1 parity (stride & 1)
                total_rec_samples = n_samples - 1
                unit_graph = None
                batch_graph = None
                graph_unit_samples = 1 if (stride % 2 == 0) else 2
                batch_samples = graph_unit_samples
                aligned_parity = stride & 1
                self.used_cuda_graphs = False
                kernels_per_step = (1 if m.Ny_s > 0 else 0) + (1 if m.Ny_f > 0 else 0)
                unit_nodes = graph_unit_samples * stride * max(1, kernels_per_step)
                if (
                    self.cuda_graphs_requested
                    and (total_rec_samples - 1) >= graph_unit_samples
                    and chunk_rows >= graph_unit_samples
                    and unit_nodes <= 4096
                ):
                    capturing = False
                    try:

                        def _emit_units(n_units: int) -> None:
                            total_s = n_units * graph_unit_samples
                            if do_energy:
                                _launch_zero_energy(0, total_s)
                            p_cur = aligned_parity
                            for r_off in range(total_s):
                                base_off = r_off * stride
                                for k in range(stride):
                                    p_nxt = 1 - p_cur
                                    _launch_cd2_step(
                                        p_cur, p_nxt, dt, step_offset=base_off + k, bump=False
                                    )
                                    p_cur = p_nxt
                                _launch_record(
                                    p_cur,
                                    vel_mode="steady",
                                    row_offset=r_off,
                                    zero_energy=False,
                                    bump=False,
                                )
                            _launch_bump(total_s * stride, total_s, total_s)

                        active_stream.begin_capture()
                        capturing = True
                        _emit_units(1)
                        unit_graph = active_stream.end_capture()
                        capturing = False

                        cd2_target_steps = int(getattr(self, "_cd2_graph_target_steps", 256))
                        max_units_nodes = max(1, 4096 // max(1, unit_nodes))
                        target_units = max(
                            1,
                            min(
                                chunk_rows // graph_unit_samples,
                                (total_rec_samples - 1) // graph_unit_samples,
                                cd2_target_steps // max(1, graph_unit_samples * stride),
                                max_units_nodes,
                            ),
                        )
                        if target_units > 1:
                            batch_samples = target_units * graph_unit_samples
                            active_stream.begin_capture()
                            capturing = True
                            _emit_units(target_units)
                            batch_graph = active_stream.end_capture()
                            capturing = False
                        self.used_cuda_graphs = True
                    except Exception as exc:
                        if capturing:
                            with contextlib.suppress(Exception):
                                active_stream.end_capture()
                        warn(
                            f"CUDA Graph capture unavailable ({exc}); "
                            "falling back to direct matrix-free CUDA kernel launches."
                        )
                        unit_graph = None
                        batch_graph = None
                        batch_samples = graph_unit_samples
                        self.used_cuda_graphs = False

                rep = report_every if report_every is not None else max(1, n_steps // 10)
                next_report = rep
                samples_done = 0
                pending = 0
                write_cursor = 1

                def _flush_ring() -> None:
                    nonlocal pending, write_cursor
                    if pending == 0:
                        return
                    active_stream.synchronize()
                    if n_sensors > 0:
                        vals_h = cp.asnumpy(d_ring[:pending, :sample_cols])
                        end = write_cursor + pending
                        if ncomp == 1:
                            histories[0][write_cursor:end] = vals_h
                        else:
                            histories[0][write_cursor:end] = vals_h[:, 0::2]
                            histories[1][write_cursor:end] = vals_h[:, 1::2]
                    if do_energy:
                        fluid_energy[write_cursor : write_cursor + pending] = cp.asnumpy(
                            d_energy_ring[:pending]
                        )
                    write_cursor += pending
                    pending = 0
                    d_row.fill(0)

                def _check_finite(step_now: int) -> None:
                    for vec in (*solid_state_vecs, *fluid_state_vecs):
                        if not bool(cp.isfinite(vec).all()):
                            raise FloatingPointError(
                                f"Non-finite GPU matrix-free state at step {step_now}/{n_steps}"
                            )

                t_loop = pytime.perf_counter()

                # Step 0 (half-step velocity startup) + alignment to sample 1 (or n_steps if < stride)
                _launch_cd2_step(0, 1, 0.5 * dt, step_offset=0, bump=False)
                cur_parity = 1
                steps_exec = 1
                if total_rec_samples > 0:
                    while steps_exec < stride:
                        nxt = 1 - cur_parity
                        _launch_cd2_step(cur_parity, nxt, dt, step_offset=steps_exec, bump=False)
                        cur_parity = nxt
                        steps_exec += 1
                    _launch_record(
                        cur_parity,
                        vel_mode="step1" if stride == 1 else "steady",
                        row_offset=0,
                        zero_energy=True,
                        bump=False,
                    )
                    _launch_bump(stride, 1, 1)
                    samples_done = 1
                    pending = 1
                    if pending >= chunk_rows:
                        _flush_ring()
                    if steps_exec >= next_report or samples_done == total_rec_samples:
                        _flush_ring()
                        _check_finite(steps_exec)
                        if log_func is not None and steps_exec >= next_report:
                            elapsed = pytime.perf_counter() - t_loop
                            eta = elapsed / steps_exec * (n_steps - steps_exec)
                            log_func(
                                f"  [{100.0 * steps_exec / n_steps:5.1f}%]  "
                                f"step {steps_exec}/{n_steps}  elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                            )
                            while next_report <= steps_exec:
                                next_report += rep
                else:
                    _launch_bump(1, 0, 0)

                # Steady-state loop (aligned to aligned_parity == cur_parity!)
                while samples_done < total_rec_samples:
                    remaining_total = total_rec_samples - samples_done
                    remaining_ring = chunk_rows - pending
                    if (
                        batch_graph is not None
                        and cur_parity == aligned_parity
                        and remaining_total >= batch_samples
                        and remaining_ring >= batch_samples
                    ):
                        batch_graph.launch(stream=active_stream)
                        samples_done += batch_samples
                        pending += batch_samples
                    elif (
                        unit_graph is not None
                        and cur_parity == aligned_parity
                        and remaining_total >= graph_unit_samples
                        and remaining_ring >= graph_unit_samples
                    ):
                        unit_graph.launch(stream=active_stream)
                        samples_done += graph_unit_samples
                        pending += graph_unit_samples
                    else:
                        for s_off in range(stride):
                            nxt = 1 - cur_parity
                            _launch_cd2_step(cur_parity, nxt, dt, step_offset=s_off, bump=False)
                            cur_parity = nxt
                        _launch_record(
                            cur_parity,
                            vel_mode="steady",
                            row_offset=0,
                            zero_energy=True,
                            bump=False,
                        )
                        _launch_bump(stride, 1, 1)
                        samples_done += 1
                        pending += 1

                    step_now = samples_done * stride
                    if pending >= chunk_rows:
                        _flush_ring()
                    if step_now >= next_report or samples_done == total_rec_samples:
                        _flush_ring()
                        _check_finite(step_now)
                        if log_func is not None and step_now >= next_report:
                            elapsed = pytime.perf_counter() - t_loop
                            eta = elapsed / step_now * (n_steps - step_now)
                            log_func(
                                f"  [{100.0 * step_now / n_steps:5.1f}%]  "
                                f"step {step_now}/{n_steps}  elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                            )
                            while next_report <= step_now:
                                next_report += rep

                steps_exec = max(steps_exec, total_rec_samples * stride)
                tail_steps = n_steps - steps_exec
                for t_off in range(tail_steps):
                    nxt = 1 - cur_parity
                    _launch_cd2_step(cur_parity, nxt, dt, step_offset=t_off, bump=False)
                    cur_parity = nxt
                if tail_steps > 0:
                    _launch_bump(tail_steps, 0, 0)
                    active_stream.synchronize()
                    _check_finite(n_steps)
                _flush_ring()
                active_stream.synchronize()
                loop_seconds = pytime.perf_counter() - t_loop

        return times, histories, fluid_energy, loop_seconds


# ---------------------------------------------------------------------------
# High-Level Results, Solvers, Archive Publishing, and Batched Sweep API
# ---------------------------------------------------------------------------
@dataclass
class MatrixFreeSolveResult:
    """Elastic result dataclass compatible with :class:`wavesimfem.solvers.SolveResult`."""

    times: np.ndarray
    sensor_data_x: np.ndarray
    sensor_data_y: np.ndarray
    dt: float
    n_steps: int
    setup_seconds: float
    loop_seconds: float
    runtime: dict[str, Any] = field(default_factory=dict)


@dataclass
class MatrixFreeAcousticResult:
    """Field-aware result dataclass compatible with :class:`wavesimfem.acoustics.AcousticSolveResult`."""

    times: np.ndarray
    histories: dict[str, np.ndarray]
    dt: float
    n_steps: int
    setup_seconds: float
    loop_seconds: float
    runtime: dict[str, Any]
    fluid_energy: np.ndarray


def _resolve_mf_device(
    cfg: Mapping[str, Any],
    device: DeviceInfo | str | None,
    *,
    quiet: bool = False,
) -> DeviceInfo:
    if isinstance(device, DeviceInfo):
        return device
    req = cfg.get("device", "auto") if device is None else device
    if req == "cpu":
        return CPU_DEVICE
    return select_device(str(req), log_func=None if quiet else log)


def solve_matrix_free(
    model: StructuredWaveModel,
    *,
    device: DeviceInfo | str | None = None,
    history_store: HistoryStore | None = None,
    quiet: bool = False,
    stream: Any | None = None,
    _precomputed_bounds: Mapping[str, float] | None = None,
) -> MatrixFreeSolveResult | MatrixFreeAcousticResult:
    """Solve a :class:`StructuredWaveModel` using explicit lumped-mass RK4 or central_diff on CPU or CUDA."""
    cfg = model.cfg
    if cfg.get("write_vtx", False):
        raise ValueError(
            "write_vtx=True is not supported by engine='matrix_free'; "
            "use engine='csr' or engine='auto' for ParaView VTX export."
        )
    dev = _resolve_mf_device(cfg, device, quiet=quiet)
    precision = _normalize_precision(str(cfg.get("precision", "double")))
    integrator = str(cfg.get("integrator", "rk4")).lower().strip().replace("-", "_")
    if integrator not in ("rk4", "central_diff"):
        raise ValueError(f"Unknown integrator {integrator!r}; choose 'rk4' or 'central_diff'")
    step_bound = str(cfg.get("step_bound", "gershgorin")).lower().strip()
    record_energy = bool(cfg.get("record_energy", True))
    cuda_graphs = bool(cfg.get("cuda_graphs", True))

    t_setup = pytime.perf_counter()
    executor: MatrixFreeCPUExecutor | MatrixFreeCUDAExecutor
    if dev.is_gpu:
        executor = MatrixFreeCUDAExecutor(model, dev, precision=precision, cuda_graphs=cuda_graphs)
    else:
        executor = MatrixFreeCPUExecutor(model, precision=precision)

    if _precomputed_bounds is not None:
        bounds = {k: float(v) for k, v in _precomputed_bounds.items()}
    elif step_bound == "lanczos":
        bounds = matrix_free_lanczos_bounds(
            model,
            cuda_executor=executor if isinstance(executor, MatrixFreeCUDAExecutor) else None,
        )
    elif step_bound == "gershgorin":
        bounds = matrix_free_gershgorin_bounds(model)
    else:
        raise ValueError(f"Unknown step_bound {step_bound!r}; choose 'gershgorin' or 'lanczos'")

    if integrator == "central_diff":
        dt_limit = _central_diff_dt_limit(bounds, coupled=bool(model.field_layout))
    else:
        dt_limit = float(bounds["dt_limit"])
    requested_dt = float(cfg["dt"] or float(cfg["CFL"]) * dt_limit)
    if requested_dt > dt_limit * (1.0 + 1e-12):
        integ_label = "central-difference" if integrator == "central_diff" else "RK4"
        raise ValueError(
            f"Requested dt={requested_dt:g} exceeds the {integ_label} stability limit {dt_limit:g}"
        )
    dt_val, n_steps, stride = sampled_time_grid(cfg, model.layout, requested_dt)
    setup_seconds = pytime.perf_counter() - t_setup

    omega_max = math.sqrt(bounds["stiffness"])
    damping_bound = bounds["damping"]
    if not quiet:
        if model.field_layout:
            log(f"  Active DOFs: {model.n_solid_dofs} solid, {model.n_fluid_dofs} pressure")
            log(
                f"  Sensor observable: {model.observable}; material side: {model.sensor_region['name']}"
            )
            log(
                f"  Source: {cfg['source_kind']} at y={model.load_y:g} m; sensors at y={model.sensor_y:g} m"
            )
            log(
                f"  Coupled bounds ({step_bound}, {integrator}): ω_max={omega_max:.2e} rad/s, "
                f"damping={damping_bound:.2e} 1/s, coupling={bounds['coupling']:.2e} 1/s, "
                f"dt_limit={fmt_time(dt_limit)}"
            )
        else:
            log(f"  Frequency upper bound ({step_bound}) = {omega_max:.2e} rad/s")
            log(f"  Damping spectral bound = {damping_bound:.2e} 1/s")
            lim_label = (
                "CD2 stability limit  " if integrator == "central_diff" else "RK4 stability limit  "
            )
            log(f"  {lim_label} = {fmt_time(dt_limit)}")
            step_control = f"user dt={fmt_time(cfg['dt'])}" if cfg["dt"] else f"CFL={cfg['CFL']}"
            log(f"  Δt ({step_control}) = {fmt_time(dt_val)}")
        if omega_max > 0.0 and damping_bound > DAMPING_LIMITED_RATIO * omega_max:
            warn(
                f"Damping limits the explicit step {damping_bound / omega_max:.0f}x below "
                "the wave-speed limit. Reduce absorbing_boundaries.beta (stiffness-"
                "proportional sponge damping) or viscous Cv, or use the implicit solver."
            )
        log(f"  Time step: {dt_val:.6g} s; steps: {n_steps}; record stride: {stride}")
        log(
            f"\n{'═' * 58}\n  Starting MATRIX-FREE EXPLICIT ({integrator}) time-stepping on "
            f"{dev.summary()} ({n_steps} steps)\n{'═' * 58}"
        )

    run_kwargs: dict[str, Any] = {
        "integrator": integrator,
        "record_energy": record_energy,
        "history_store": history_store,
        "report_every": max(1, n_steps // (10 if model.field_layout else 20)),
        "log_func": None if quiet else log,
    }
    if isinstance(executor, MatrixFreeCUDAExecutor) and stream is not None:
        run_kwargs["stream"] = stream
    times, raw_histories, fluid_energy, loop_seconds = executor.run(
        dt_val, n_steps, stride, **run_kwargs
    )

    if not all(all_finite_history(h) for h in raw_histories) or not np.isfinite(fluid_energy).all():
        raise FloatingPointError("Non-finite sensor histories: matrix-free simulation failed")

    runtime: dict[str, Any] = {
        "integrator": "central_diff" if integrator == "central_diff" else "RK4",
        "engine": executor.engine_name,
        "device": dev.device,
        "precision": executor.dtype.name,
        "step_bound": step_bound,
        "cuda_graphs": bool(executor.used_cuda_graphs),
        "record_energy": record_energy,
        "stiffness_bound": float(bounds["stiffness"]),
        "damping_bound": float(bounds["damping"]),
        "dt_limit": dt_limit,
        "sample_stride": stride,
    }

    if not model.field_layout:
        return MatrixFreeSolveResult(
            times=times,
            sensor_data_x=raw_histories[0],
            sensor_data_y=raw_histories[1],
            dt=dt_val,
            n_steps=n_steps,
            setup_seconds=setup_seconds,
            loop_seconds=loop_seconds,
            runtime=runtime,
        )

    keys = {
        "pressure": ("sensor_data_pressure",),
        "displacement": ("sensor_data_x", "sensor_data_y"),
        "velocity": ("sensor_data_vx", "sensor_data_vy"),
        "particle_velocity": ("sensor_data_vx", "sensor_data_vy"),
    }[model.observable]
    runtime.update(
        coupling_bound=float(bounds["coupling"]),
        fluid_formulation=(
            "acoustic"
            if model.summary.get("has_acoustic")
            else ("regularized_elastic" if model.summary.get("has_fluid") else "none")
        ),
        solid_dofs=model.n_solid_dofs,
        pressure_dofs=model.n_fluid_dofs,
    )
    return MatrixFreeAcousticResult(
        times=times,
        histories=dict(zip(keys, raw_histories, strict=True)),
        dt=dt_val,
        n_steps=n_steps,
        setup_seconds=setup_seconds,
        loop_seconds=loop_seconds,
        runtime=runtime,
        fluid_energy=fluid_energy,
    )


def _material_fields_mf(region: Mapping[str, Any]) -> dict[str, Any]:
    model = region["material_model"]
    if model == "isotropic":
        return {"E": region["E"], "nu": region["nu"]}
    if model == "fluid":
        return {"c_fluid": region["c_fluid"], "K": region["K"]}
    fields: dict[str, Any] = {"C_ij": region["C_mat"]}
    if model == "viscoelastic":
        fields["Cv_ij"] = region["Cv_mat"]
    return fields


def _archive_fields_mf(model: StructuredWaveModel) -> dict[str, Any]:
    """Identical archive metadata to :func:`wavesimfem.solvers._archive_fields`."""
    cfg, s = model.cfg, model.summary
    plate, regions = s["plate_layers"], s["all_regions"]
    mode = s["structure_mode"]
    top = plate[-1] if plate else s["bottom_halfspace"]
    n_plate = len(plate)
    fields: dict[str, Any] = {
        "sensor_x": model.sensor_x,
        "sensor_y": model.sensor_y,
        "sensor_coords": np.column_stack(
            [model.sensor_x, np.full_like(model.sensor_x, model.sensor_y)]
        ),
        "load_y": model.load_y,
        "f_center": cfg["f_center"],
        "f_centers": np.array([cfg["f_center"]]),
        "plate_length": model.layout.plate_length,
        "plate_thickness": s["H_plate"],
        "rho": s["rho_plate_top"],
        "c_L": s["c_L_plate_top"],
        "c_T": s["c_T_plate_top"],
        "has_fluid": s["has_fluid"],
        "is_fluid_top": bool(top.get("is_fluid", False)),
        "structure_mode": mode,
        "material_model": (
            f"{mode} ({n_plate} plate layers)"
            if n_plate > 1 or mode != "1_layer"
            else plate[0]["material_model"]
        ),
        "n_layers": n_plate,
        "layers_names": np.array([r["name"] for r in plate], dtype="U"),
        "layers_thicknesses": np.array([r["thickness"] for r in plate]),
        "layers_rhos": np.array([r["rho"] for r in plate]),
        "layers_models": np.array([r["material_model"] for r in plate], dtype="U"),
        "all_regions_names": np.array([r["name"] for r in regions], dtype="U"),
        "all_regions_thicknesses": np.array([r["thickness"] for r in regions]),
        "all_regions_roles": np.array([r["role"] for r in regions], dtype="U"),
        "all_regions_models": np.array([r["material_model"] for r in regions], dtype="U"),
        "fluid_formulations": np.array(
            [r.get("fluid_formulation", "") for r in regions], dtype="U"
        ),
        "has_acoustic": s.get("has_acoustic", False),
        "has_legacy_fluid": s.get("has_legacy_fluid", s["has_fluid"]),
        "has_bottom_halfspace": s["has_bottom_halfspace"],
        "has_top_halfspace": s["has_top_halfspace"],
        "y_min": s["y_min"],
        "y_max": s["y_max"],
        "source_x": cfg["source_x"],
        "sensor_offset": cfg["sensor_offset"],
        "sensor_pitch": cfg["sensor_pitch"],
        "source_type": cfg["source_type"],
        "n_cycles": int(cfg.get("n_cycles") or 0),
        "disp_f_min": cfg["disp_f_min"],
        "disp_f_max": cfg["disp_f_max"],
        "disp_k_min": cfg["disp_k_min"],
        "disp_k_max": cfg["disp_k_max"],
        "config_source": str(cfg.get("_config_source", "")),
    }
    if fields["c_T"] is None:
        del fields["c_T"]
    if s.get("c_fluid_min") is not None:
        fields["c_fluid"] = s["c_fluid_min"]
    if n_plate == 1:
        fields.update(_material_fields_mf(plate[0]))
    elif mode == "halfspace":
        hs = s["bottom_halfspace"]
        if hs.get("c_R") is not None:
            fields["c_R"] = hs["c_R"]
        fields.update(_material_fields_mf(hs))
        fields.update(
            total_depth=s["H_domain"],
            halfspace_depth=s["H_domain"] - hs["absorb_depth"],
            absorb_depth_bottom=hs["absorb_depth"],
        )
    return fields


def _runtime_record_mf(
    model: StructuredWaveModel,
    result: MatrixFreeSolveResult | MatrixFreeAcousticResult,
) -> dict[str, Any]:
    from wavesimfem import __version__

    source_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(PACKAGE_DIR.glob("*.py"))
    }
    try:
        dolfinx_ver = importlib.metadata.version("fenics-dolfinx")
    except importlib.metadata.PackageNotFoundError:
        dolfinx_ver = "not_installed"
    return {
        "wavesimfem": __version__,
        "dt": result.dt,
        "steps": result.n_steps,
        "duration": result.n_steps * result.dt,
        "nx": model.layout.nx,
        "ny_per_region": model.layout.ny_per_region,
        "h_x": model.layout.h_x,
        "h_y_per_region": model.layout.h_y_per_region,
        "ndofs": model.ndofs_global,
        "mpi_ranks": 1,
        "history_storage": model.cfg["history_storage"],
        "run_id": str(uuid.uuid4()),
        "mesh_frequency": model.layout.mesh_frequency,
        **result.runtime,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "dolfinx": dolfinx_ver,
        "source_sha256": source_hashes,
    }


def _publish_results_mf(cfg: dict[str, Any], archive: dict[str, Any], out_dir: str) -> str:
    """Atomic archive + YAML sidecar publication matching :func:`wavesimfem.solvers._publish_results`."""
    os.makedirs(out_dir, exist_ok=True)
    saved_npz = os.path.join(out_dir, "sensor_data.npz")
    saved_cfg = os.path.join(out_dir, "simulation_config.yaml")
    with tempfile.TemporaryDirectory(prefix=".wavesim-output-", dir=out_dir) as staging:
        staged_cfg = os.path.join(staging, "simulation_config.yaml")
        staged_npz = os.path.join(staging, "sensor_data.npz")
        dump_config(cfg, staged_cfg)
        with open(staged_cfg, encoding="utf-8") as stream:
            config_text = stream.read()
        complete = {**archive, "simulation_config_yaml": config_text}
        with atomic_output(staged_npz, binary=True) as stream:
            writer = np.savez_compressed if cfg["compress_output"] else np.savez
            writer(stream, **complete)
        os.chmod(staged_npz, _output_mode(Path(saved_npz)))
        os.chmod(staged_cfg, _output_mode(Path(saved_cfg)))
        os.replace(staged_npz, saved_npz)
        try:
            os.replace(staged_cfg, saved_cfg)
        except OSError as exc:
            warn(
                f"Sensor archive committed, but configuration sidecar could not be updated: {exc}. "
                "Use the archive's simulation_config_yaml for this run."
            )
        else:
            log(f"  Saved simulation configuration: {saved_cfg}")
    log(f"  Saved simulation sensor data: {saved_npz}")
    return saved_npz


def run_matrix_free_simulation(
    cfg: Mapping[str, Any],
    summary: Mapping[str, Any] | None = None,
    *,
    device: DeviceInfo | str | None = None,
) -> tuple[str, str]:
    """Run one complete simulation on the matrix-free engine without importing DOLFINx/PETSc."""
    cfg_dict = dict(cfg) if "_config_source" in cfg else parse_and_resolve_config(custom_cfg=cfg)
    if cfg_dict["solver_type"] != "explicit":
        raise ValueError("engine='matrix_free' supports solver.type='explicit' only")
    if int(cfg_dict["degree"]) not in (1, 2):
        raise ValueError(
            f"engine='matrix_free' supports Q1 and Q2 elements (degree 1 or 2); "
            f"got degree={int(cfg_dict['degree'])}"
        )
    if cfg_dict.get("write_vtx", False):
        raise ValueError(
            "write_vtx=True is not supported by engine='matrix_free'; "
            "use engine='csr' or engine='auto' for ParaView VTX export."
        )
    out_dir = cfg_dict.get("output_dir") or f"results_wavesim_{cfg_dict['solver_type']}"
    cfg_dict["output_dir"] = out_dir
    summary_dict = dict(summary) if summary is not None else structure_from_config(cfg_dict)
    dev = _resolve_mf_device(cfg_dict, device)

    wall_t0 = pytime.perf_counter()
    log(
        format_banner_box(
            [
                f"WaveSimFEM solver: EXPLICIT (matrix-free, {dev.device})",
                f"Mode: {summary_dict['structure_mode']}",
                f"Config: {cfg_dict.get('_config_source', 'Defaults')}",
            ]
        )
    )
    print_structure_table(summary_dict, rank=0, f0=cfg_dict["f_center"])
    preflight_estimate({**cfg_dict, "engine": "matrix_free", "device": dev.device}, rank=0)

    t_build = pytime.perf_counter()
    model = build_matrix_free_model(cfg_dict, summary_dict)
    build_seconds = pytime.perf_counter() - t_build
    layout = model.layout
    log(f"  Excitation: {describe_source(cfg_dict['source_type'], cfg_dict.get('n_cycles'))}")
    log(f"  Element size dx = {fmt_length(layout.h_x)}")
    log(f"  Element sizes dy by region = {', '.join(fmt_length(h) for h in layout.h_y_per_region)}")
    log(f"  Mesh: {layout.nx} × {layout.ny} elements, ny_per_region = {layout.ny_per_region}")
    log(f"  DOFs: {model.ndofs_global} global (matrix-free build {build_seconds * 1e3:.1f} ms)")
    if len(model.sensor_x) > 0:
        log(
            f"  Sensors: {len(model.sensor_x)} at y = {fmt_length(model.sensor_y)}, "
            f"x = {fmt_length(model.sensor_x[0])} … {fmt_length(model.sensor_x[-1])}; "
            f"load at y = {fmt_length(model.load_y)}, x = {fmt_length(cfg_dict['source_x'])}"
        )
    os.makedirs(out_dir, exist_ok=True)

    with HistoryStore(cfg_dict["history_storage"], directory=out_dir) as histories:
        result = solve_matrix_free(model, device=dev, history_store=histories)
        result.setup_seconds += build_seconds

        wall = pytime.perf_counter() - wall_t0
        loop = max(result.loop_seconds, 1e-12)
        tag = "EXPLICIT, matrix-free" + (", acoustic" if model.field_layout else "")
        log(f"\n{'═' * 58}\n  Performance Summary ({tag})\n{'═' * 58}")
        log(f"  Total wall time:     {wall:.2f} s")
        log(f"  ├─ Setup / bounds:   {result.setup_seconds:.3f} s")
        log(f"  ├─ Time-step loop:   {result.loop_seconds:.2f} s")
        log(f"  └─ Per-step average: {loop / max(1, result.n_steps) * 1e3:.3f} ms/step")
        log(f"  Throughput:          {result.n_steps / loop:.0f} steps/s\n{'═' * 58}")

        cfg_dict["sensor_y"] = float(model.sensor_y)
        cfg_dict["load_y"] = float(model.load_y)
        cfg_dict["runtime"] = _runtime_record_mf(model, result)

        if not model.field_layout:
            assert isinstance(result, MatrixFreeSolveResult)
            archive = {
                "schema_version": ELASTIC_ARCHIVE_SCHEMA_VERSION,
                "times": result.times,
                "dt": result.dt,
                "sample_stride": result.runtime["sample_stride"],
                "sensor_data_x": result.sensor_data_x,
                "sensor_data_y": result.sensor_data_y,
                "run_id": cfg_dict["runtime"]["run_id"],
                **_archive_fields_mf(model),
            }
            saved_npz = _publish_results_mf(cfg_dict, archive, out_dir)
            if cfg_dict["quick_plot"] and cfg_dict["run_postprocess"]:
                from wavesimfem.analysis import plot_quick_overview

                plot_quick_overview(
                    result.times,
                    model.sensor_x,
                    result.sensor_data_y,
                    cfg_dict["f_center"],
                    cfg_dict["source_x"],
                    os.path.join(out_dir, "quick_results.png"),
                    source_type=cfg_dict["source_type"],
                    n_cycles=cfg_dict.get("n_cycles"),
                    usetex=cfg_dict["usetex"],
                )
            return saved_npz, out_dir

        assert isinstance(result, MatrixFreeAcousticResult)
        unit = {
            "pressure": "Pa",
            "displacement": "m",
            "velocity": "m/s",
            "particle_velocity": "m/s",
        }[model.observable]
        cfg_dict["sensor_region"] = model.sensor_region["name"]
        cfg_dict["sensor_observable"] = model.observable
        archive = {
            **_archive_fields_mf(model),
            **result.histories,
            "schema_version": 2,
            "times": result.times,
            "dt": result.dt,
            "sample_stride": result.runtime["sample_stride"],
            "run_id": cfg_dict["runtime"]["run_id"],
            "sensor_observable": model.observable,
            "sensor_units": unit,
            "sensor_region": model.sensor_region["name"],
            "sensor_components": np.array(
                ["pressure"] if model.observable == "pressure" else ["x", "y"]
            ),
            "source_kind": cfg_dict["source_kind"],
            "source_units": cfg_dict.get("source_units", "Pa"),
            "initial_state": "rest",
            "fluid_pressure_energy": result.fluid_energy[:, 0],
            "fluid_kinetic_energy": result.fluid_energy[:, 1],
            "energy_units": "J/m",
            "energy_description": (
                "Physical acoustic pressure and particle-velocity energy per unit out-of-plane "
                "length; velocity integrated from rest. Sponge-domain energy is affected by "
                "numerical truncation."
                if cfg_dict.get("record_energy", True)
                else "Fluid energy diagnostics disabled (solver.record_energy: false); arrays are zero."
            ),
        }
        saved_npz = _publish_results_mf(cfg_dict, archive, out_dir)
        if cfg_dict["quick_plot"] and cfg_dict["run_postprocess"]:
            from wavesimfem.analysis import plot_quick_overview

            plot_quick_overview(
                result.times,
                model.sensor_x,
                list(result.histories.values())[-1],
                cfg_dict["f_center"],
                cfg_dict["source_x"],
                os.path.join(out_dir, "quick_results.png"),
                source_type=cfg_dict["source_type"],
                n_cycles=cfg_dict.get("n_cycles"),
                usetex=cfg_dict["usetex"],
                observable=model.observable,
            )
        return saved_npz, out_dir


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
                best_upper[b] = min(float(gersh_caps[b]), safety * (theta_max + res_bound))
                if bk <= 1e-14 * max(scale_floor, theta_max) or (
                    k >= 24 and res_bound <= tol * max(scale_floor, theta_max)
                ):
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


class BatchedMatrixFreeCUDAExecutor:
    """Concurrent 3D-grid (``blockIdx.z``) CUDA executor for ``B`` topology-compatible models."""

    def __init__(
        self,
        models: Sequence[StructuredWaveModel],
        device_info: DeviceInfo,
        precision: str = "double",
        *,
        cuda_graphs: bool = True,
    ) -> None:
        import cupy as cp

        from wavesimfem._mf_cuda_kernels import (
            BLOCK_THREADS,
            block_threads,
            compile_cuda_module,
            tile_dims,
        )

        if not models:
            raise ValueError("BatchedMatrixFreeCUDAExecutor requires at least one model")
        self.models = list(models)
        self.B = len(self.models)
        self.m0 = self.models[0]
        m0 = self.m0
        for idx_m, m in enumerate(self.models[1:], start=1):
            if (
                m.degree != m0.degree
                or m.nx != m0.nx
                or m.Ny_s != m0.Ny_s
                or m.Ny_f != m0.Ny_f
                or m.ny_s_cells != m0.ny_s_cells
                or m.ny_f_cells != m0.ny_f_cells
                or bool(m.field_layout) != bool(m0.field_layout)
                or m.observable != m0.observable
                or len(m.sensor_x) != len(m0.sensor_x)
                or tuple(m.interfaces) != tuple(m0.interfaces)
                or not np.array_equal(m.s_cell_node_base, m0.s_cell_node_base)
                or not np.array_equal(m.f_cell_node_base, m0.f_cell_node_base)
            ):
                raise ValueError(
                    f"BatchedMatrixFreeCUDAExecutor model[{idx_m}] does not share topology, "
                    "slab layout, interfaces, or sensor observable with model[0]"
                )
        self.device_info = device_info
        self.device_id = (
            int(device_info.device.split(":", 1)[1]) if ":" in device_info.device else 0
        )
        prec = _normalize_precision(precision)
        self.dtype = np.dtype(np.float32 if prec == "single" else np.float64)
        self.precision = prec
        self.engine_name = "matrix_free_cuda"
        self.cuda_graphs_requested = bool(cuda_graphs)
        self.used_cuda_graphs = False
        self._scalar = np.float32 if self.dtype == np.dtype(np.float32) else np.float64
        self._block_2d = (BLOCK_THREADS,)
        dev_props = cp.cuda.runtime.getDeviceProperties(self.device_id)
        self._sm_count = int(dev_props["multiProcessorCount"])
        self._max_grid_z = int(dev_props["maxGridSize"][2])
        if len(self.models) > self._max_grid_z:
            raise ValueError(f"Batch size {self.B} exceeds CUDA maxGridSize.z ({self._max_grid_z})")

        def _auto_tile_thin(ny_nodes: int, ny_cells: int) -> bool:
            if ny_nodes <= 0 or ny_cells <= 0:
                return False
            bx0, by0 = tile_dims(m0.degree, tile_thin=False)
            std_blocks = ((m0.Nx + bx0 - 1) // bx0) * ((ny_nodes + by0 - 1) // by0) * self.B
            return bool(std_blocks < self._sm_count)

        self._tile_thin_s = _auto_tile_thin(m0.Ny_s, m0.ny_s_cells)
        self._tile_thin_f = _auto_tile_thin(m0.Ny_f, m0.ny_f_cells)
        self._tile_bx_s, self._tile_by_s = tile_dims(m0.degree, tile_thin=self._tile_thin_s)
        self._tile_bx_f, self._tile_by_f = tile_dims(m0.degree, tile_thin=self._tile_thin_f)
        self._block_s = (block_threads(tile_thin=self._tile_thin_s),)
        self._block_f = (block_threads(tile_thin=self._tile_thin_f),)

        has_s_visco = any(bool(m.Ny_s > 0 and np.any(m.s_cell_has_visco)) for m in self.models)
        has_s_gx = any(
            bool(m.Ny_s > 0 and (m.alpha_sp > 0.0 or m.beta_sp > 0.0) and np.any(m.col_has_gx))
            for m in self.models
        )
        has_s_gy = any(
            bool(m.Ny_s > 0 and (m.alpha_sp > 0.0 or m.beta_sp > 0.0) and np.any(m.s_cell_has_gy))
            for m in self.models
        )
        has_s_mono = any(
            bool(
                m.Ny_s > 0
                and (
                    np.any(m.s_cell_D[:, 2] != 0.0)
                    or np.any(m.s_cell_D[:, 4] != 0.0)
                    or np.any(m.s_cell_Dv[:, 2] != 0.0)
                    or np.any(m.s_cell_Dv[:, 4] != 0.0)
                )
            )
            for m in self.models
        )
        has_f_dir = any(bool(m.Ny_f > 0 and np.any(m.free_p_mask == 0)) for m in self.models)
        has_f_rad = any(
            bool(
                m.Ny_f > 0
                and (
                    np.any(m.rad_horiz != 0.0)
                    or np.any(m.rad_left != 0.0)
                    or np.any(m.rad_right != 0.0)
                )
            )
            for m in self.models
        )
        self._solid_has_damping = any(m.solid_has_damping for m in self.models)
        self._fluid_has_damping = any(m.fluid_has_damping for m in self.models)
        mod_kwargs = {
            "has_s_visco": has_s_visco,
            "has_s_gx": has_s_gx,
            "has_s_gy": has_s_gy,
            "has_s_mono": has_s_mono,
            "has_f_dir": has_f_dir,
            "has_f_rad": has_f_rad,
            "has_iface": bool(m0.n_ifaces > 0),
            "batched": True,
        }
        if m0.Ny_s > 0 and m0.Ny_f > 0 and self._tile_thin_s != self._tile_thin_f:
            self._mod_s = compile_cuda_module(
                m0.degree,
                self.dtype.name,
                self.device_id,
                tile_thin=self._tile_thin_s,
                **mod_kwargs,
            )
            self._mod_f = compile_cuda_module(
                m0.degree,
                self.dtype.name,
                self.device_id,
                tile_thin=self._tile_thin_f,
                **mod_kwargs,
            )
            self._mod = self._mod_f
        else:
            active_thin = self._tile_thin_s if m0.Ny_s > 0 else self._tile_thin_f
            self._mod = compile_cuda_module(
                m0.degree, self.dtype.name, self.device_id, tile_thin=active_thin, **mod_kwargs
            )
            self._mod_s = self._mod
            self._mod_f = self._mod

        self._k_solid = self._mod_s.get_function("solid_rk4_stage")
        self._k_fluid = self._mod_f.get_function("fluid_rk4_stage")
        self._k_solid_cd2 = self._mod_s.get_function("solid_cd2_step")
        self._k_fluid_cd2 = self._mod_f.get_function("fluid_cd2_step")
        self._k_solid_mv = self._mod_s.get_function("solid_scaled_matvec")
        self._k_fluid_mv = self._mod_f.get_function("fluid_scaled_matvec")
        self._k_sample = self._mod.get_function("sample_sensors_kernel")
        self._k_sample_vel = self._mod.get_function("sample_velocity_blend_kernel")
        self._k_energy = self._mod.get_function("fluid_energy_cells_kernel")
        self._k_bump_all = self._mod.get_function("bump_counters_kernel")
        self._k_zero_e = self._mod.get_function("zero_energy_row_kernel")

        with self.device_context():
            self._upload_static(cp)

    def device_context(self) -> Any:
        import cupy as cp

        return cp.cuda.Device(self.device_id)

    def _to_dev(self, cp: Any, arr: np.ndarray | None, dtype: Any | None = None) -> Any:
        if arr is None:
            return None
        target = self.dtype if dtype is None else dtype
        out = cp.asarray(np.ascontiguousarray(arr, dtype=target))
        if np.issubdtype(out.dtype, np.floating) and not bool(cp.isfinite(out).all()):
            raise ValueError(
                f"Batched matrix-free device array exceeds requested precision ({self.precision})"
            )
        return out

    def _stack_opt(
        self,
        cp: Any,
        arrs: list[np.ndarray | None],
        shape: tuple[int, ...],
        dtype: Any | None = None,
    ) -> Any:
        if all(a is None for a in arrs):
            return None
        target = self.dtype if dtype is None else dtype
        buf = np.zeros((self.B, *shape), dtype=target)
        for b, a in enumerate(arrs):
            if a is not None:
                buf[b] = a
        return self._to_dev(cp, buf, target)

    def _upload_static(self, cp: Any) -> None:
        m0 = self.m0
        ms = self.models
        dt = self.dtype

        self._d_hx = self._to_dev(cp, np.array([m.hx for m in ms], dtype=np.float64), dt)
        self._d_alpha_sp = self._to_dev(
            cp, np.array([m.alpha_sp for m in ms], dtype=np.float64), dt
        )
        self._d_beta_sp = self._to_dev(cp, np.array([m.beta_sp for m in ms], dtype=np.float64), dt)
        self._d_inv_sqrt_wx = self._to_dev(cp, np.stack([m.inv_sqrt_wx for m in ms], axis=0), dt)
        self._d_inv_sqrt_wy_s = (
            self._to_dev(cp, np.stack([m.inv_sqrt_wy_s for m in ms], axis=0), dt)
            if m0.Ny_s > 0
            else None
        )
        self._d_inv_sqrt_wy_p = (
            self._to_dev(cp, np.stack([m.inv_sqrt_wy_p for m in ms], axis=0), dt)
            if m0.Ny_f > 0
            else None
        )
        self._d_col_has_gx = self._to_dev(cp, np.stack([m.col_has_gx for m in ms], axis=0), np.int8)
        self._d_sx_m = self._to_dev(cp, np.stack([m.sx_m for m in ms], axis=0), dt)
        self._d_sx_k = self._to_dev(cp, np.stack([m.sx_k for m in ms], axis=0), dt)
        self._d_sx_g = self._to_dev(cp, np.stack([m.sx_g for m in ms], axis=0), dt)

        def _compact_batched_loads(
            pairs: list[tuple[np.ndarray | None, np.ndarray | None]], ny: int
        ) -> tuple[Any, Any, int, int]:
            nz_mask = np.zeros(ny, dtype=bool)
            for a, b in pairs:
                if a is not None:
                    nz_mask |= np.any(a != 0.0, axis=1)
                if b is not None:
                    nz_mask |= np.any(b != 0.0, axis=1)
            if not np.any(nz_mask):
                return None, None, 0, -1
            nz_rows = np.flatnonzero(nz_mask)
            lo, hi = int(nz_rows[0]), int(nz_rows[-1])
            band = hi - lo + 1
            da = self._stack_opt(
                cp,
                [a[lo : hi + 1, :] if a is not None else None for a, _ in pairs],
                (band, m0.Nx),
                dt,
            )
            db = self._stack_opt(
                cp,
                [b[lo : hi + 1, :] if b is not None else None for _, b in pairs],
                (band, m0.Nx),
                dt,
            )
            return da, db, lo, hi

        if m0.Ny_s > 0:
            self._d_s_cell_lo = self._to_dev(cp, m0.s_cell_lo, np.int32)
            self._d_s_cell_hi = self._to_dev(cp, m0.s_cell_hi, np.int32)
            self._d_s_cell_node_base = self._to_dev(cp, m0.s_cell_node_base, np.int32)
            self._d_s_iface_frow = self._to_dev(cp, m0.s_iface_fluid_row, np.int32)
            self._d_s_iface_slot = self._to_dev(cp, m0.s_iface_slot, np.int32)
            self._d_s_iface_sign = self._to_dev(cp, m0.s_iface_sign, dt)

            self._d_s_cell_hy = self._to_dev(cp, np.stack([m.s_cell_hy for m in ms], axis=0), dt)
            self._d_s_cell_rho = self._to_dev(cp, np.stack([m.s_cell_rho for m in ms], axis=0), dt)
            self._d_s_cell_D = self._to_dev(cp, np.stack([m.s_cell_D for m in ms], axis=0), dt)
            self._d_s_cell_Dv = self._to_dev(cp, np.stack([m.s_cell_Dv for m in ms], axis=0), dt)
            self._d_s_cell_has_visco = self._to_dev(
                cp, np.stack([m.s_cell_has_visco for m in ms], axis=0), np.int8
            )
            self._d_s_cell_has_gy = self._to_dev(
                cp, np.stack([m.s_cell_has_gy for m in ms], axis=0), np.int8
            )
            self._d_s_sy_m = self._to_dev(cp, np.stack([m.s_sy_m for m in ms], axis=0), dt)
            self._d_s_sy_k = self._to_dev(cp, np.stack([m.s_sy_k for m in ms], axis=0), dt)
            self._d_s_sy_g = self._to_dev(cp, np.stack([m.s_sy_g for m in ms], axis=0), dt)
            (
                self._d_load_u1,
                self._d_load_u2,
                self._s_load_row_lo,
                self._s_load_row_hi,
            ) = _compact_batched_loads([(m.load_u1, m.load_u2) for m in ms], m0.Ny_s)
            self._grid_s = (
                (m0.Nx + self._tile_bx_s - 1) // self._tile_bx_s,
                (m0.Ny_s + self._tile_by_s - 1) // self._tile_by_s,
                self.B,
            )

        if m0.Ny_f > 0:
            self._d_f_cell_lo = self._to_dev(cp, m0.f_cell_lo, np.int32)
            self._d_f_cell_hi = self._to_dev(cp, m0.f_cell_hi, np.int32)
            self._d_f_cell_node_base = self._to_dev(cp, m0.f_cell_node_base, np.int32)
            self._d_f_iface_slot = self._to_dev(cp, m0.f_iface_slot, np.int32)
            self._d_f_iface_sign = self._to_dev(cp, m0.f_iface_sign, dt)

            self._d_free_p = self._to_dev(
                cp, np.stack([m.free_p_mask for m in ms], axis=0), np.int8
            )
            self._d_f_cell_hy = self._to_dev(cp, np.stack([m.f_cell_hy for m in ms], axis=0), dt)
            self._d_f_cell_inv_K = self._to_dev(
                cp, np.stack([m.f_cell_inv_K for m in ms], axis=0), dt
            )
            self._d_f_cell_inv_rho = self._to_dev(
                cp, np.stack([m.f_cell_inv_rho for m in ms], axis=0), dt
            )
            self._d_f_cell_has_gy = self._to_dev(
                cp, np.stack([m.f_cell_has_gy for m in ms], axis=0), np.int8
            )
            self._d_f_sy_m = self._to_dev(cp, np.stack([m.f_sy_m for m in ms], axis=0), dt)
            self._d_f_sy_k = self._to_dev(cp, np.stack([m.f_sy_k for m in ms], axis=0), dt)
            self._d_rad_horiz = self._to_dev(cp, np.stack([m.rad_horiz for m in ms], axis=0), dt)
            self._d_rad_left = self._to_dev(cp, np.stack([m.rad_left for m in ms], axis=0), dt)
            self._d_rad_right = self._to_dev(cp, np.stack([m.rad_right for m in ms], axis=0), dt)
            (
                self._d_load_p0,
                self._d_load_dp,
                self._f_load_row_lo,
                self._f_load_row_hi,
            ) = _compact_batched_loads([(m.load_p0, m.load_dp) for m in ms], m0.Ny_f)
            self._d_pres_field = self._stack_opt(
                cp, [m.pres_field for m in ms], (m0.Ny_f, m0.Nx), dt
            )
            self._grid_f = (
                (m0.Nx + self._tile_bx_f - 1) // self._tile_bx_f,
                (m0.Ny_f + self._tile_by_f - 1) // self._tile_by_f,
                self.B,
            )

        n_s = len(m0.sensor_x)
        p1 = m0.degree + 1
        if n_s > 0:
            self._d_sens_xbase = self._to_dev(
                cp, np.stack([m.sens_xbase for m in ms], axis=0), np.int32
            )
            self._d_sens_ybase = self._to_dev(
                cp, np.stack([m.sens_ybase for m in ms], axis=0), np.int32
            )
            self._d_sens_wx = self._to_dev(cp, np.stack([m.sens_wx for m in ms], axis=0), dt)
            self._d_sens_wy = self._to_dev(cp, np.stack([m.sens_wy for m in ms], axis=0), dt)
            self._d_sens_dwx = self._stack_opt(cp, [m.sens_dwx for m in ms], (n_s, p1), dt)
            self._d_sens_dwy = self._stack_opt(cp, [m.sens_dwy for m in ms], (n_s, p1), dt)
            self._d_sens_pres_val = self._stack_opt(cp, [m.sens_pres_val for m in ms], (n_s,), dt)
            self._d_sens_pres_gx = self._stack_opt(cp, [m.sens_pres_grad_x for m in ms], (n_s,), dt)
            self._d_sens_pres_gy = self._stack_opt(cp, [m.sens_pres_grad_y for m in ms], (n_s,), dt)

    def _batched_solid_matvec(self, x_batch: Any, *, mode: int) -> Any:
        import cupy as cp

        m0 = self.m0
        ns = m0.Ny_s * m0.Nx
        x1 = cp.ascontiguousarray(x_batch[:, :ns], dtype=self.dtype)
        x2 = cp.ascontiguousarray(x_batch[:, ns:], dtype=self.dtype)
        y1 = cp.empty((self.B, ns), dtype=self.dtype)
        y2 = cp.empty((self.B, ns), dtype=self.dtype)
        self._k_solid_mv(
            self._grid_s,
            self._block_s,
            (
                x1,
                x2,
                y1,
                y2,
                np.int32(mode),
                np.int32(m0.Nx),
                np.int32(m0.Ny_s),
                np.int32(m0.nx),
                self._d_hx,
                self._d_alpha_sp,
                self._d_beta_sp,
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
                np.int32(m0.ny_s_cells),
            ),
        )
        out = cp.concatenate([y1, y2], axis=1)
        return out.astype(cp.float64, copy=False) if self.dtype == np.dtype(np.float32) else out

    def _batched_fluid_matvec(self, x_batch: Any, *, mode: int) -> Any:
        import cupy as cp

        m0 = self.m0
        nf = m0.Ny_f * m0.Nx
        x = cp.ascontiguousarray(x_batch, dtype=self.dtype)
        y = cp.empty((self.B, nf), dtype=self.dtype)
        self._k_fluid_mv(
            self._grid_f,
            self._block_f,
            (
                x,
                y,
                np.int32(mode),
                np.int32(m0.Nx),
                np.int32(m0.Ny_f),
                np.int32(m0.nx),
                self._d_hx,
                self._d_alpha_sp,
                self._d_beta_sp,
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
                np.int32(m0.ny_f_cells),
            ),
        )
        return y.astype(cp.float64, copy=False) if self.dtype == np.dtype(np.float32) else y

    def compute_lanczos_bounds(
        self,
        *,
        max_iter: int = 64,
        tol: float = 1e-6,
        safety: float = 1.01,
    ) -> list[dict[str, float]]:
        """Compute certified Lanczos spectral bounds for all ``B`` models concurrently on GPU."""
        import cupy as cp

        m0 = self.m0
        gersh_list = [matrix_free_gershgorin_bounds(m) for m in self.models]
        rng = np.random.default_rng(20250101)
        is_fp32 = self.dtype == np.dtype(np.float32)
        tol_gpu = max(tol, 1e-4) if is_fp32 else tol

        def _init_vec_2d(ny: int, nx_nodes: int) -> np.ndarray:
            y_alt = (-1.0) ** np.arange(ny, dtype=np.float64)[:, None]
            x_alt = (-1.0) ** np.arange(nx_nodes, dtype=np.float64)[None, :]
            return rng.standard_normal((ny, nx_nodes)) + 0.5 * (y_alt * x_alt)

        bk_s = [0.0] * self.B
        bd_s = [0.0] * self.B
        bk_p = [0.0] * self.B
        bd_p = [0.0] * self.B

        with self.device_context():
            if m0.Ny_s > 0:
                v0_s_1 = np.stack(
                    [_init_vec_2d(m0.Ny_s, m0.Nx), _init_vec_2d(m0.Ny_s, m0.Nx)], axis=0
                ).ravel()
                v0_s_dev = cp.broadcast_to(
                    cp.asarray(v0_s_1, dtype=cp.float64)[None, :], (self.B, v0_s_1.size)
                ).copy()
                bk_s = _batched_lanczos_max_eig(
                    lambda x: self._batched_solid_matvec(x, mode=0),
                    v0_s_dev,
                    cp,
                    [g["stiffness_solid"] for g in gersh_list],
                    max_iter=max_iter,
                    tol=tol_gpu,
                    safety=safety,
                )
                if self._solid_has_damping and any(g["damping_solid"] > 0.0 for g in gersh_list):
                    bd_s = _batched_lanczos_max_eig(
                        lambda x: self._batched_solid_matvec(x, mode=1),
                        v0_s_dev,
                        cp,
                        [
                            g["damping_solid"] if m.solid_has_damping else 0.0
                            for m, g in zip(self.models, gersh_list, strict=True)
                        ],
                        max_iter=max_iter,
                        tol=tol_gpu,
                        safety=safety,
                    )

            if m0.Ny_f > 0 and any(m.n_fluid_dofs > 0 for m in self.models):
                base_f = _init_vec_2d(m0.Ny_f, m0.Nx)
                v0_f_h = np.stack(
                    [(base_f * m.free_p_mask.astype(np.float64)).ravel() for m in self.models],
                    axis=0,
                )
                v0_f_dev = cp.asarray(v0_f_h, dtype=cp.float64)
                bk_p = _batched_lanczos_max_eig(
                    lambda x: self._batched_fluid_matvec(x, mode=0),
                    v0_f_dev,
                    cp,
                    [g["stiffness_fluid"] for g in gersh_list],
                    max_iter=max_iter,
                    tol=tol_gpu,
                    safety=safety,
                )
                if self._fluid_has_damping and any(g["damping_fluid"] > 0.0 for g in gersh_list):
                    bd_p = _batched_lanczos_max_eig(
                        lambda x: self._batched_fluid_matvec(x, mode=1),
                        v0_f_dev,
                        cp,
                        [
                            g["damping_fluid"] if m.fluid_has_damping else 0.0
                            for m, g in zip(self.models, gersh_list, strict=True)
                        ],
                        max_iter=max_iter,
                        tol=tol_gpu,
                        safety=safety,
                    )

        out: list[dict[str, float]] = []
        for b, (m, g) in enumerate(zip(self.models, gersh_list, strict=True)):
            g_c = _exact_1d_coupling_spectral_norm(m, g["coupling"]) if m.n_ifaces > 0 else 0.0
            k_max = max(bk_s[b], bk_p[b])
            d_max = max(bd_s[b], bd_p[b])
            if not m.field_layout:
                radius = max(math.sqrt(bk_s[b]), bd_s[b])
            else:
                radius = 0.5 * (d_max + g_c + math.hypot(d_max + g_c, 2.0 * math.sqrt(k_max)))
            dt_lim = float(RK4_STABILITY_RADIUS / radius) if radius > 0.0 else float("inf")
            out.append(
                {
                    "stiffness": float(k_max),
                    "stiffness_solid": float(bk_s[b]),
                    "stiffness_fluid": float(bk_p[b]),
                    "damping": float(d_max),
                    "damping_solid": float(bd_s[b]),
                    "damping_fluid": float(bd_p[b]),
                    "coupling": float(g_c),
                    "radius": float(radius),
                    "dt_limit": dt_lim,
                    "gershgorin_dt_limit": float(g["dt_limit"]),
                }
            )
        return out

    def _prepare_batched_sources(
        self,
        cp: Any,
        dt: float,
        n_steps: int,
        stride: int,
        n_samples: int,
        *,
        n_stages: int,
    ) -> tuple[Any, int, int, Any, Any, int]:
        dt_t = self.dtype
        tables: list[np.ndarray] = []
        pg_list: list[np.ndarray | None] = []
        pi_list: list[np.ndarray | None] = []
        sample_steps = np.arange(n_samples, dtype=np.int64) * stride
        for m in self.models:
            st, pg, pi = _precompute_source_table(
                m.cfg, dt, n_steps, m.field_layout, n_stages=n_stages
            )
            tables.append(st[:, 0, :] if n_stages == 1 else st)
            if pg is not None and pi is not None:
                pg_list.append(pg[sample_steps])
                pi_list.append(pi[sample_steps])
            else:
                pg_list.append(None)
                pi_list.append(None)

        max_terms = max(int(t.shape[-1]) for t in tables)
        if n_stages == 1:
            stacked = np.zeros((self.B, max(n_steps, 1), max_terms), dtype=dt_t)
            for b, t in enumerate(tables):
                if n_steps > 0:
                    stacked[b, :n_steps, : t.shape[-1]] = t
            src_b_stride = max(n_steps, 1) * max_terms
        else:
            stacked = np.zeros((self.B, max(n_steps, 1), n_stages, max_terms), dtype=dt_t)
            for b, t in enumerate(tables):
                if n_steps > 0:
                    stacked[b, :n_steps, :, : t.shape[-1]] = t
            src_b_stride = max(n_steps, 1) * n_stages * max_terms

        d_src_table = self._to_dev(cp, stacked, dt_t)
        d_pg = self._stack_opt(cp, pg_list, (n_samples,), dt_t)
        d_pi = self._stack_opt(cp, pi_list, (n_samples,), dt_t)
        return d_src_table, max_terms, src_b_stride, d_pg, d_pi, n_samples

    def run(
        self,
        dt: float,
        n_steps: int,
        stride: int,
        *,
        integrator: str = "rk4",
        record_energy: bool = True,
    ) -> tuple[np.ndarray, list[list[np.ndarray]], list[np.ndarray], float]:
        """Run all ``B`` models concurrently on GPU with CUDA Graphs."""
        if integrator == "central_diff":
            return self._run_central_diff(dt, n_steps, stride, record_energy=record_energy)
        if integrator != "rk4":
            raise ValueError(f"Unknown integrator {integrator!r}; choose 'rk4' or 'central_diff'")
        import cupy as cp

        m0 = self.m0
        self.used_cuda_graphs = False
        B = self.B
        dt_t = self.dtype
        sc = self._scalar
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m0.observable == "pressure" else 2
        n_sensors = len(m0.sensor_x)
        obs_mode = (
            0
            if m0.observable in ("displacement", "velocity")
            else (1 if m0.observable == "pressure" else 2)
        )
        do_energy = bool(record_energy and m0.Ny_f > 0)
        histories = [
            [np.zeros((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)] for _ in range(B)
        ]
        fluid_energies = [np.zeros((n_samples, 2), dtype=np.float64) for _ in range(B)]

        sample_cols = ncomp * n_sensors
        sample_bytes = max(1, B * (sample_cols * dt_t.itemsize + (16 if do_energy else 0)))
        chunk_rows = int(min(max(1, n_samples - 1), max(1, HISTORY_CHUNK_BYTES // sample_bytes)))

        with self.device_context():
            active_stream = cp.cuda.Stream(non_blocking=True)
            with active_stream:
                (
                    d_src_table,
                    src_stride_terms,
                    src_b_stride,
                    d_pres_g_hist,
                    d_pres_I_hist,
                    pres_hist_b_stride,
                ) = self._prepare_batched_sources(cp, dt, n_steps, stride, n_samples, n_stages=4)

                ns = m0.Ny_s * m0.Nx
                nf = m0.Ny_f * m0.Nx
                if m0.Ny_s > 0:
                    U1, U2, V1, V2 = (cp.zeros((B, ns), dtype=dt_t) for _ in range(4))
                    U1_a, U2_a, V1_a, V2_a = (cp.zeros((B, ns), dtype=dt_t) for _ in range(4))
                    U1_b, U2_b, V1_b, V2_b = (cp.zeros((B, ns), dtype=dt_t) for _ in range(4))
                    acc_u1, acc_u2, acc_v1, acc_v2 = (
                        cp.zeros((B, ns), dtype=dt_t) for _ in range(4)
                    )
                    solid_state_vecs = (U1, U2, V1, V2)
                else:
                    U1 = U2 = V1 = V2 = None
                    U1_a = U2_a = V1_a = V2_a = None
                    U1_b = U2_b = V1_b = V2_b = None
                    acc_u1 = acc_u2 = acc_v1 = acc_v2 = None
                    solid_state_vecs = ()

                need_p_int = bool(
                    m0.Ny_f > 0 and (m0.observable == "particle_velocity" or do_energy)
                )
                if m0.Ny_f > 0:
                    P, W = (cp.zeros((B, nf), dtype=dt_t) for _ in range(2))
                    P_a, W_a = (cp.zeros((B, nf), dtype=dt_t) for _ in range(2))
                    P_b, W_b = (cp.zeros((B, nf), dtype=dt_t) for _ in range(2))
                    acc_p, acc_w = (cp.zeros((B, nf), dtype=dt_t) for _ in range(2))
                    if need_p_int:
                        P_int = cp.zeros((B, nf), dtype=dt_t)
                        acc_I = cp.zeros((B, nf), dtype=dt_t)
                        fluid_state_vecs = (P, W, P_int)
                    else:
                        P_int = None
                        acc_I = None
                        fluid_state_vecs = (P, W)
                else:
                    P = W = P_int = P_a = W_a = P_b = W_b = acc_p = acc_w = acc_I = None
                    fluid_state_vecs = ()

                d_au2_iface = (
                    cp.zeros((B, m0.n_ifaces * m0.Nx), dtype=dt_t) if m0.n_ifaces > 0 else None
                )
                d_ring = cp.zeros((B, chunk_rows, max(1, sample_cols)), dtype=dt_t)
                d_energy_ring = (
                    cp.zeros((B, chunk_rows, 2), dtype=cp.float64) if do_energy else None
                )
                d_step = cp.zeros(1, dtype=cp.int32)
                d_row = cp.zeros(1, dtype=cp.int32)
                d_sample_idx = cp.zeros(1, dtype=cp.int32)

                def _launch_bump(step_d: int, row_d: int, sidx_d: int) -> None:
                    self._k_bump_all(
                        (1,),
                        (1,),
                        (
                            d_step if step_d else np.uint64(0),
                            np.int32(step_d),
                            d_row if row_d else np.uint64(0),
                            np.int32(row_d),
                            d_sample_idx if sidx_d else np.uint64(0),
                            np.int32(sidx_d),
                        ),
                    )

                def _launch_zero_energy(row_offset: int, count: int) -> None:
                    zgrid = ((count + 127) // 128, 1, B)
                    self._k_zero_e(
                        zgrid,
                        (128,),
                        (
                            d_energy_ring,
                            d_row,
                            np.int32(row_offset),
                            np.int32(count),
                            np.int32(chunk_rows),
                        ),
                    )

                def _launch_stage(stage_idx: int, step_offset: int = 0) -> None:
                    if stage_idx == 0:
                        su_in, su_out = (U1, U2, V1, V2), (U1_a, U2_a, V1_a, V2_a)
                        fp_in, fp_out = (P, W), (P_a, W_a, P_int)
                    elif stage_idx == 1:
                        su_in, su_out = (U1_a, U2_a, V1_a, V2_a), (U1_b, U2_b, V1_b, V2_b)
                        fp_in, fp_out = (P_a, W_a), (P_b, W_b, P_int)
                    elif stage_idx == 2:
                        su_in, su_out = (U1_b, U2_b, V1_b, V2_b), (U1_a, U2_a, V1_a, V2_a)
                        fp_in, fp_out = (P_b, W_b), (P_a, W_a, P_int)
                    else:
                        su_in, su_out = (U1_a, U2_a, V1_a, V2_a), (U1, U2, V1, V2)
                        fp_in, fp_out = (P_a, W_a), (P, W, P_int)

                    if m0.Ny_s > 0:
                        self._k_solid(
                            self._grid_s,
                            self._block_s,
                            (
                                U1,
                                U2,
                                V1,
                                V2,
                                su_in[0],
                                su_in[1],
                                su_in[2],
                                su_in[3],
                                su_out[0],
                                su_out[1],
                                su_out[2],
                                su_out[3],
                                acc_u1,
                                acc_u2,
                                acc_v1,
                                acc_v2,
                                _null_or_arr(fp_in[0]),
                                _null_or_arr(d_au2_iface),
                                _null_or_arr(self._d_load_u1),
                                _null_or_arr(self._d_load_u2),
                                np.int32(self._s_load_row_lo),
                                np.int32(self._s_load_row_hi),
                                d_src_table,
                                d_step,
                                np.int32(step_offset),
                                np.int32(src_stride_terms),
                                np.int32(stage_idx),
                                sc(dt),
                                np.int32(m0.Nx),
                                np.int32(m0.Ny_s),
                                np.int32(m0.nx),
                                self._d_hx,
                                self._d_alpha_sp,
                                self._d_beta_sp,
                                self._d_inv_sqrt_wx,
                                self._d_inv_sqrt_wy_s,
                                _null_or_arr(self._d_inv_sqrt_wy_p),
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
                                self._d_s_iface_frow,
                                self._d_s_iface_slot,
                                self._d_s_iface_sign,
                                np.int32(1 if self._solid_has_damping else 0),
                                sc(0.0),
                                np.int32(m0.Ny_f),
                                np.int32(m0.ny_s_cells),
                                np.int32(m0.n_ifaces),
                                np.int64(src_b_stride),
                            ),
                        )

                    if m0.Ny_f > 0:
                        self._k_fluid(
                            self._grid_f,
                            self._block_f,
                            (
                                P,
                                W,
                                _null_or_arr(P_int),
                                fp_in[0],
                                fp_in[1],
                                fp_out[0],
                                fp_out[1],
                                _null_or_arr(fp_out[2]),
                                acc_p,
                                acc_w,
                                _null_or_arr(acc_I),
                                _null_or_arr(d_au2_iface),
                                _null_or_arr(self._d_load_p0),
                                _null_or_arr(self._d_load_dp),
                                np.int32(self._f_load_row_lo),
                                np.int32(self._f_load_row_hi),
                                d_src_table,
                                d_step,
                                np.int32(step_offset),
                                np.int32(src_stride_terms),
                                np.int32(stage_idx),
                                sc(dt),
                                np.int32(m0.Nx),
                                np.int32(m0.Ny_f),
                                np.int32(m0.nx),
                                self._d_hx,
                                self._d_alpha_sp,
                                self._d_beta_sp,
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
                                self._d_f_iface_slot,
                                self._d_f_iface_sign,
                                np.int32(1 if self._fluid_has_damping else 0),
                                sc(0.0),
                                sc(0.0),
                                np.int32(m0.ny_f_cells),
                                np.int32(m0.n_ifaces),
                                np.int64(src_b_stride),
                            ),
                        )

                def _launch_one_step(step_offset: int = 0, *, bump: bool = False) -> None:
                    for s_i in range(4):
                        _launch_stage(s_i, step_offset)
                    if bump:
                        _launch_bump(1, 0, 0)

                if obs_mode == 0:
                    f1_sens = U1 if m0.observable == "displacement" else V1
                    f2_sens = U2 if m0.observable == "displacement" else V2
                    inv_wy_sens = self._d_inv_sqrt_wy_s
                    pres_hist_sens = None
                    ny_field_sens = m0.Ny_s
                elif obs_mode == 1:
                    f1_sens, f2_sens = P, None
                    inv_wy_sens = self._d_inv_sqrt_wy_p
                    pres_hist_sens = d_pres_g_hist
                    ny_field_sens = m0.Ny_f
                else:
                    f1_sens, f2_sens = P_int, None
                    inv_wy_sens = self._d_inv_sqrt_wy_p
                    pres_hist_sens = d_pres_I_hist
                    ny_field_sens = m0.Ny_f

                sens_grid = ((n_sensors + 127) // 128, 1, B) if n_sensors > 0 else (1, 1, 1)
                energy_grid = (
                    ((m0.nx + 31) // 32, (m0.ny_f_cells + 7) // 8, B) if do_energy else (1, 1, 1)
                )

                def _launch_record(
                    row_offset: int = 0, *, zero_energy: bool = True, bump: bool = False
                ) -> None:
                    if n_sensors > 0:
                        self._k_sample(
                            sens_grid,
                            (128,),
                            (
                                f1_sens,
                                _null_or_arr(f2_sens),
                                self._d_inv_sqrt_wx,
                                inv_wy_sens,
                                self._d_sens_xbase,
                                self._d_sens_ybase,
                                self._d_sens_wx,
                                self._d_sens_wy,
                                _null_or_arr(self._d_sens_dwx),
                                _null_or_arr(self._d_sens_dwy),
                                _null_or_arr(self._d_sens_pres_val),
                                _null_or_arr(self._d_sens_pres_gx),
                                _null_or_arr(self._d_sens_pres_gy),
                                _null_or_arr(pres_hist_sens),
                                d_ring,
                                d_row,
                                d_sample_idx,
                                np.int32(row_offset),
                                np.int32(m0.Nx),
                                np.int32(n_sensors),
                                np.int32(obs_mode),
                                np.int32(ny_field_sens),
                                np.int32(chunk_rows),
                                np.int32(pres_hist_b_stride),
                            ),
                        )
                    if do_energy:
                        if zero_energy:
                            _launch_zero_energy(row_offset, 1)
                        self._k_energy(
                            energy_grid,
                            self._block_2d,
                            (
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
                                d_energy_ring,
                                d_row,
                                d_sample_idx,
                                np.int32(row_offset),
                                np.int32(m0.Nx),
                                np.int32(m0.nx),
                                np.int32(m0.ny_f_cells),
                                self._d_hx,
                                np.int32(m0.Ny_f),
                                np.int32(chunk_rows),
                                np.int32(pres_hist_b_stride),
                            ),
                        )
                    if bump:
                        _launch_bump(0, 1, 1)

                # Record initial t = 0
                _launch_record(0, zero_energy=True, bump=True)
                active_stream.synchronize()
                if n_sensors > 0:
                    init_h = cp.asnumpy(d_ring[:, 0, :sample_cols])
                    for b in range(B):
                        if ncomp == 1:
                            histories[b][0][0] = init_h[b]
                        else:
                            histories[b][0][0] = init_h[b, 0::2]
                            histories[b][1][0] = init_h[b, 1::2]
                if do_energy:
                    e_init = cp.asnumpy(d_energy_ring[:, 0, :])
                    for b in range(B):
                        fluid_energies[b][0] = e_init[b]

                if n_steps == 0:
                    return times, histories, fluid_energies, 0.0

                # Warmup + reset
                _launch_one_step(0, bump=True)
                active_stream.synchronize()
                for vec in (*solid_state_vecs, *fluid_state_vecs):
                    vec.fill(0)
                d_step.fill(0)
                d_row.fill(0)
                d_sample_idx.fill(1)
                active_stream.synchronize()

                sample_graph = None
                batch_graph = None
                batch_samples = 1
                total_rec_samples = n_samples - 1
                kernels_per_step = 4 * ((1 if m0.Ny_s > 0 else 0) + (1 if m0.Ny_f > 0 else 0))
                if (
                    self.cuda_graphs_requested
                    and total_rec_samples > 0
                    and stride * max(1, kernels_per_step) <= 4096
                ):
                    capturing = False
                    try:
                        max_batch_nodes = max(1, 4096 // max(1, stride * max(1, kernels_per_step)))
                        target_batch = max(
                            1,
                            min(
                                chunk_rows,
                                total_rec_samples,
                                256 // max(1, stride),
                                max_batch_nodes,
                            ),
                        )
                        active_stream.begin_capture()
                        capturing = True
                        if do_energy:
                            _launch_zero_energy(0, 1)
                        for s_off in range(stride):
                            _launch_one_step(s_off, bump=False)
                        _launch_record(0, zero_energy=False, bump=False)
                        _launch_bump(stride, 1, 1)
                        sample_graph = active_stream.end_capture()
                        capturing = False

                        if target_batch > 1:
                            batch_samples = target_batch
                            active_stream.begin_capture()
                            capturing = True
                            if do_energy:
                                _launch_zero_energy(0, batch_samples)
                            for r_off in range(batch_samples):
                                base_off = r_off * stride
                                for k in range(stride):
                                    _launch_one_step(base_off + k, bump=False)
                                _launch_record(r_off, zero_energy=False, bump=False)
                            _launch_bump(batch_samples * stride, batch_samples, batch_samples)
                            batch_graph = active_stream.end_capture()
                            capturing = False
                        self.used_cuda_graphs = True
                    except Exception as exc:
                        if capturing:
                            with contextlib.suppress(Exception):
                                active_stream.end_capture()
                        warn(f"Batched CUDA Graph capture unavailable ({exc}); falling back.")
                        sample_graph = None
                        batch_graph = None
                        batch_samples = 1
                        self.used_cuda_graphs = False

                samples_done = 0
                pending = 0
                write_cursor = 1

                def _flush_ring() -> None:
                    nonlocal pending, write_cursor
                    if pending == 0:
                        return
                    active_stream.synchronize()
                    end = write_cursor + pending
                    if n_sensors > 0:
                        vals_h = cp.asnumpy(d_ring[:, :pending, :sample_cols])
                        for b in range(B):
                            if ncomp == 1:
                                histories[b][0][write_cursor:end] = vals_h[b]
                            else:
                                histories[b][0][write_cursor:end] = vals_h[b, :, 0::2]
                                histories[b][1][write_cursor:end] = vals_h[b, :, 1::2]
                    if do_energy:
                        e_h = cp.asnumpy(d_energy_ring[:, :pending, :])
                        for b in range(B):
                            fluid_energies[b][write_cursor:end] = e_h[b]
                    write_cursor = end
                    pending = 0
                    d_row.fill(0)

                def _check_finite(step_now: int) -> None:
                    for vec in (*solid_state_vecs, *fluid_state_vecs):
                        if not bool(cp.isfinite(vec).all()):
                            raise FloatingPointError(
                                f"Non-finite batched GPU state at step {step_now}/{n_steps}"
                            )

                t_loop = pytime.perf_counter()
                check_stride = max(1, total_rec_samples // 10)
                next_check = check_stride
                while samples_done < total_rec_samples:
                    rem_tot = total_rec_samples - samples_done
                    rem_ring = chunk_rows - pending
                    if (
                        batch_graph is not None
                        and rem_tot >= batch_samples
                        and rem_ring >= batch_samples
                    ):
                        batch_graph.launch(stream=active_stream)
                        samples_done += batch_samples
                        pending += batch_samples
                    elif sample_graph is not None:
                        sample_graph.launch(stream=active_stream)
                        samples_done += 1
                        pending += 1
                    else:
                        for s_off in range(stride):
                            _launch_one_step(s_off, bump=False)
                        _launch_record(0, zero_energy=True, bump=False)
                        _launch_bump(stride, 1, 1)
                        samples_done += 1
                        pending += 1

                    if pending >= chunk_rows:
                        _flush_ring()
                    if samples_done >= next_check or samples_done == total_rec_samples:
                        _flush_ring()
                        _check_finite(samples_done * stride)
                        while next_check <= samples_done:
                            next_check += check_stride

                tail_steps = n_steps - total_rec_samples * stride
                for t_off in range(tail_steps):
                    _launch_one_step(t_off, bump=False)
                if tail_steps > 0:
                    _launch_bump(tail_steps, 0, 0)
                    active_stream.synchronize()
                    _check_finite(n_steps)
                _flush_ring()
                active_stream.synchronize()
                loop_seconds = pytime.perf_counter() - t_loop

        return times, histories, fluid_energies, loop_seconds

    def _run_central_diff(
        self,
        dt: float,
        n_steps: int,
        stride: int,
        *,
        record_energy: bool = True,
    ) -> tuple[np.ndarray, list[list[np.ndarray]], list[np.ndarray], float]:
        import cupy as cp

        m0 = self.m0
        self.used_cuda_graphs = False
        B = self.B
        dt_t = self.dtype
        sc = self._scalar
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m0.observable == "pressure" else 2
        n_sensors = len(m0.sensor_x)
        obs_mode = (
            0
            if m0.observable in ("displacement", "velocity")
            else (1 if m0.observable == "pressure" else 2)
        )
        is_vel_obs = m0.observable == "velocity"
        do_energy = bool(record_energy and m0.Ny_f > 0)
        need_p_int = bool(m0.Ny_f > 0 and (m0.observable == "particle_velocity" or do_energy))
        histories = [
            [np.zeros((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)] for _ in range(B)
        ]
        fluid_energies = [np.zeros((n_samples, 2), dtype=np.float64) for _ in range(B)]

        sample_cols = ncomp * n_sensors
        sample_bytes = max(1, B * (sample_cols * dt_t.itemsize + (16 if do_energy else 0)))
        chunk_rows = int(min(max(1, n_samples - 1), max(1, HISTORY_CHUNK_BYTES // sample_bytes)))

        with self.device_context():
            active_stream = cp.cuda.Stream(non_blocking=True)
            with active_stream:
                (
                    d_src_table,
                    src_stride_terms,
                    src_b_stride,
                    d_pres_g_hist,
                    d_pres_I_hist,
                    pres_hist_b_stride,
                ) = self._prepare_batched_sources(cp, dt, n_steps, stride, n_samples, n_stages=1)

                ns = m0.Ny_s * m0.Nx
                nf = m0.Ny_f * m0.Nx
                if m0.Ny_s > 0:
                    s_bufs = [
                        tuple(cp.zeros((B, ns), dtype=dt_t) for _ in range(4)),
                        tuple(cp.zeros((B, ns), dtype=dt_t) for _ in range(4)),
                    ]
                    solid_state_vecs = (*s_bufs[0], *s_bufs[1])
                else:
                    s_bufs = [(None, None, None, None), (None, None, None, None)]
                    solid_state_vecs = ()

                if m0.Ny_f > 0:
                    f_bufs = [
                        tuple(cp.zeros((B, nf), dtype=dt_t) for _ in range(2)),
                        tuple(cp.zeros((B, nf), dtype=dt_t) for _ in range(2)),
                    ]
                    P_int = cp.zeros((B, nf), dtype=dt_t) if need_p_int else None
                    fluid_state_vecs = (
                        (*f_bufs[0], *f_bufs[1], P_int)
                        if P_int is not None
                        else (*f_bufs[0], *f_bufs[1])
                    )
                else:
                    f_bufs = [(None, None), (None, None)]
                    P_int = None
                    fluid_state_vecs = ()

                d_au2_iface = (
                    cp.zeros((B, m0.n_ifaces * m0.Nx), dtype=dt_t) if m0.n_ifaces > 0 else None
                )
                d_ring = cp.zeros((B, chunk_rows, max(1, sample_cols)), dtype=dt_t)
                d_energy_ring = (
                    cp.zeros((B, chunk_rows, 2), dtype=cp.float64) if do_energy else None
                )
                d_step = cp.zeros(1, dtype=cp.int32)
                d_row = cp.zeros(1, dtype=cp.int32)
                d_sample_idx = cp.zeros(1, dtype=cp.int32)

                def _launch_bump(step_d: int, row_d: int, sidx_d: int) -> None:
                    self._k_bump_all(
                        (1,),
                        (1,),
                        (
                            d_step if step_d else np.uint64(0),
                            np.int32(step_d),
                            d_row if row_d else np.uint64(0),
                            np.int32(row_d),
                            d_sample_idx if sidx_d else np.uint64(0),
                            np.int32(sidx_d),
                        ),
                    )

                def _launch_zero_energy(row_offset: int, count: int) -> None:
                    zgrid = ((count + 127) // 128, 1, B)
                    self._k_zero_e(
                        zgrid,
                        (128,),
                        (
                            d_energy_ring,
                            d_row,
                            np.int32(row_offset),
                            np.int32(count),
                            np.int32(chunk_rows),
                        ),
                    )

                def _launch_cd2_step(
                    in_p: int,
                    out_p: int,
                    dt_v_val: float,
                    step_offset: int = 0,
                    *,
                    bump: bool = False,
                ) -> None:
                    su_in, su_out = s_bufs[in_p], s_bufs[out_p]
                    fp_in, fp_out = f_bufs[in_p], f_bufs[out_p]
                    if m0.Ny_s > 0:
                        self._k_solid_cd2(
                            self._grid_s,
                            self._block_s,
                            (
                                su_in[0],
                                su_in[1],
                                su_in[2],
                                su_in[3],
                                su_out[0],
                                su_out[1],
                                su_out[2],
                                su_out[3],
                                _null_or_arr(fp_in[0]),
                                _null_or_arr(d_au2_iface),
                                _null_or_arr(self._d_load_u1),
                                _null_or_arr(self._d_load_u2),
                                np.int32(self._s_load_row_lo),
                                np.int32(self._s_load_row_hi),
                                d_src_table,
                                d_step,
                                np.int32(step_offset),
                                np.int32(src_stride_terms),
                                sc(dt_v_val),
                                sc(dt),
                                np.int32(m0.Nx),
                                np.int32(m0.Ny_s),
                                np.int32(m0.nx),
                                self._d_hx,
                                self._d_alpha_sp,
                                self._d_beta_sp,
                                self._d_inv_sqrt_wx,
                                self._d_inv_sqrt_wy_s,
                                _null_or_arr(self._d_inv_sqrt_wy_p),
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
                                self._d_s_iface_frow,
                                self._d_s_iface_slot,
                                self._d_s_iface_sign,
                                np.int32(1 if self._solid_has_damping else 0),
                                np.int32(m0.Ny_f),
                                np.int32(m0.ny_s_cells),
                                np.int32(m0.n_ifaces),
                                np.int64(src_b_stride),
                            ),
                        )
                    if m0.Ny_f > 0:
                        self._k_fluid_cd2(
                            self._grid_f,
                            self._block_f,
                            (
                                fp_in[0],
                                fp_in[1],
                                fp_out[0],
                                fp_out[1],
                                _null_or_arr(P_int),
                                _null_or_arr(d_au2_iface),
                                _null_or_arr(self._d_load_p0),
                                _null_or_arr(self._d_load_dp),
                                np.int32(self._f_load_row_lo),
                                np.int32(self._f_load_row_hi),
                                d_src_table,
                                d_step,
                                np.int32(step_offset),
                                np.int32(src_stride_terms),
                                sc(dt_v_val),
                                sc(dt),
                                np.int32(m0.Nx),
                                np.int32(m0.Ny_f),
                                np.int32(m0.nx),
                                self._d_hx,
                                self._d_alpha_sp,
                                self._d_beta_sp,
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
                                self._d_f_iface_slot,
                                self._d_f_iface_sign,
                                np.int32(1 if self._fluid_has_damping else 0),
                                np.int32(m0.ny_f_cells),
                                np.int32(m0.n_ifaces),
                                np.int64(src_b_stride),
                            ),
                        )
                    if bump:
                        _launch_bump(1, 0, 0)

                sens_grid = ((n_sensors + 127) // 128, 1, B) if n_sensors > 0 else (1, 1, 1)
                energy_grid = (
                    ((m0.nx + 31) // 32, (m0.ny_f_cells + 7) // 8, B) if do_energy else (1, 1, 1)
                )

                def _launch_record(
                    cur_p: int,
                    *,
                    vel_mode: str = "steady",
                    row_offset: int = 0,
                    zero_energy: bool = True,
                    bump: bool = False,
                ) -> None:
                    prev_p = 1 - cur_p
                    if n_sensors > 0:
                        if is_vel_obs:
                            if vel_mode == "init":
                                c_curr, c_prev, v1p, v2p = 1.0, 0.0, None, None
                            elif vel_mode == "step1":
                                c_curr, c_prev, v1p, v2p = 2.0, 0.0, None, None
                            else:
                                c_curr, c_prev = 1.5, -0.5
                                v1p, v2p = s_bufs[prev_p][2], s_bufs[prev_p][3]
                            self._k_sample_vel(
                                sens_grid,
                                (128,),
                                (
                                    s_bufs[cur_p][2],
                                    s_bufs[cur_p][3],
                                    _null_or_arr(v1p),
                                    _null_or_arr(v2p),
                                    sc(c_curr),
                                    sc(c_prev),
                                    self._d_inv_sqrt_wx,
                                    self._d_inv_sqrt_wy_s,
                                    self._d_sens_xbase,
                                    self._d_sens_ybase,
                                    self._d_sens_wx,
                                    self._d_sens_wy,
                                    d_ring,
                                    d_row,
                                    np.int32(row_offset),
                                    np.int32(m0.Nx),
                                    np.int32(n_sensors),
                                    np.int32(m0.Ny_s),
                                    np.int32(chunk_rows),
                                ),
                            )
                        else:
                            if obs_mode == 0:
                                f1_s, f2_s = s_bufs[cur_p][0], s_bufs[cur_p][1]
                                iwy_s, ph_s, ny_fs = self._d_inv_sqrt_wy_s, None, m0.Ny_s
                            elif obs_mode == 1:
                                f1_s, f2_s = f_bufs[cur_p][0], None
                                iwy_s, ph_s, ny_fs = self._d_inv_sqrt_wy_p, d_pres_g_hist, m0.Ny_f
                            else:
                                f1_s, f2_s = P_int, None
                                iwy_s, ph_s, ny_fs = self._d_inv_sqrt_wy_p, d_pres_I_hist, m0.Ny_f
                            self._k_sample(
                                sens_grid,
                                (128,),
                                (
                                    f1_s,
                                    _null_or_arr(f2_s),
                                    self._d_inv_sqrt_wx,
                                    iwy_s,
                                    self._d_sens_xbase,
                                    self._d_sens_ybase,
                                    self._d_sens_wx,
                                    self._d_sens_wy,
                                    _null_or_arr(self._d_sens_dwx),
                                    _null_or_arr(self._d_sens_dwy),
                                    _null_or_arr(self._d_sens_pres_val),
                                    _null_or_arr(self._d_sens_pres_gx),
                                    _null_or_arr(self._d_sens_pres_gy),
                                    _null_or_arr(ph_s),
                                    d_ring,
                                    d_row,
                                    d_sample_idx,
                                    np.int32(row_offset),
                                    np.int32(m0.Nx),
                                    np.int32(n_sensors),
                                    np.int32(obs_mode),
                                    np.int32(ny_fs),
                                    np.int32(chunk_rows),
                                    np.int32(pres_hist_b_stride),
                                ),
                            )
                    if do_energy:
                        if zero_energy:
                            _launch_zero_energy(row_offset, 1)
                        self._k_energy(
                            energy_grid,
                            self._block_2d,
                            (
                                f_bufs[cur_p][0],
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
                                d_energy_ring,
                                d_row,
                                d_sample_idx,
                                np.int32(row_offset),
                                np.int32(m0.Nx),
                                np.int32(m0.nx),
                                np.int32(m0.ny_f_cells),
                                self._d_hx,
                                np.int32(m0.Ny_f),
                                np.int32(chunk_rows),
                                np.int32(pres_hist_b_stride),
                            ),
                        )
                    if bump:
                        _launch_bump(0, 1, 1)

                _launch_record(0, vel_mode="init", row_offset=0, zero_energy=True, bump=True)
                active_stream.synchronize()
                if n_sensors > 0:
                    init_h = cp.asnumpy(d_ring[:, 0, :sample_cols])
                    for b in range(B):
                        if ncomp == 1:
                            histories[b][0][0] = init_h[b]
                        else:
                            histories[b][0][0] = init_h[b, 0::2]
                            histories[b][1][0] = init_h[b, 1::2]
                if do_energy:
                    e_init = cp.asnumpy(d_energy_ring[:, 0, :])
                    for b in range(B):
                        fluid_energies[b][0] = e_init[b]

                if n_steps == 0:
                    return times, histories, fluid_energies, 0.0

                _launch_cd2_step(0, 1, 0.5 * dt, step_offset=0, bump=True)
                active_stream.synchronize()
                for vec in (*solid_state_vecs, *fluid_state_vecs):
                    vec.fill(0)
                d_step.fill(0)
                d_row.fill(0)
                d_sample_idx.fill(1)
                active_stream.synchronize()

                total_rec_samples = n_samples - 1
                unit_graph = None
                batch_graph = None
                graph_unit_samples = 1 if (stride % 2 == 0) else 2
                batch_samples = graph_unit_samples
                aligned_parity = stride & 1
                self.used_cuda_graphs = False
                kernels_per_step = (1 if m0.Ny_s > 0 else 0) + (1 if m0.Ny_f > 0 else 0)
                unit_nodes = graph_unit_samples * stride * max(1, kernels_per_step)
                if (
                    self.cuda_graphs_requested
                    and (total_rec_samples - 1) >= graph_unit_samples
                    and chunk_rows >= graph_unit_samples
                    and unit_nodes <= 4096
                ):
                    capturing = False
                    try:

                        def _emit_units(n_units: int) -> None:
                            total_s = n_units * graph_unit_samples
                            if do_energy:
                                _launch_zero_energy(0, total_s)
                            p_cur = aligned_parity
                            for r_off in range(total_s):
                                base_off = r_off * stride
                                for k in range(stride):
                                    p_nxt = 1 - p_cur
                                    _launch_cd2_step(
                                        p_cur, p_nxt, dt, step_offset=base_off + k, bump=False
                                    )
                                    p_cur = p_nxt
                                _launch_record(
                                    p_cur,
                                    vel_mode="steady",
                                    row_offset=r_off,
                                    zero_energy=False,
                                    bump=False,
                                )
                            _launch_bump(total_s * stride, total_s, total_s)

                        active_stream.begin_capture()
                        capturing = True
                        _emit_units(1)
                        unit_graph = active_stream.end_capture()
                        capturing = False

                        max_units_nodes = max(1, 4096 // max(1, unit_nodes))
                        target_units = max(
                            1,
                            min(
                                chunk_rows // graph_unit_samples,
                                (total_rec_samples - 1) // graph_unit_samples,
                                256 // max(1, graph_unit_samples * stride),
                                max_units_nodes,
                            ),
                        )
                        if target_units > 1:
                            batch_samples = target_units * graph_unit_samples
                            active_stream.begin_capture()
                            capturing = True
                            _emit_units(target_units)
                            batch_graph = active_stream.end_capture()
                            capturing = False
                        self.used_cuda_graphs = True
                    except Exception as exc:
                        if capturing:
                            with contextlib.suppress(Exception):
                                active_stream.end_capture()
                        warn(f"Batched CD2 CUDA Graph capture unavailable ({exc}); falling back.")
                        unit_graph = None
                        batch_graph = None
                        batch_samples = graph_unit_samples
                        self.used_cuda_graphs = False

                samples_done = 0
                pending = 0
                write_cursor = 1

                def _flush_ring() -> None:
                    nonlocal pending, write_cursor
                    if pending == 0:
                        return
                    active_stream.synchronize()
                    end = write_cursor + pending
                    if n_sensors > 0:
                        vals_h = cp.asnumpy(d_ring[:, :pending, :sample_cols])
                        for b in range(B):
                            if ncomp == 1:
                                histories[b][0][write_cursor:end] = vals_h[b]
                            else:
                                histories[b][0][write_cursor:end] = vals_h[b, :, 0::2]
                                histories[b][1][write_cursor:end] = vals_h[b, :, 1::2]
                    if do_energy:
                        e_h = cp.asnumpy(d_energy_ring[:, :pending, :])
                        for b in range(B):
                            fluid_energies[b][write_cursor:end] = e_h[b]
                    write_cursor = end
                    pending = 0
                    d_row.fill(0)

                def _check_finite(step_now: int) -> None:
                    for vec in (*solid_state_vecs, *fluid_state_vecs):
                        if not bool(cp.isfinite(vec).all()):
                            raise FloatingPointError(
                                f"Non-finite batched CD2 GPU state at step {step_now}/{n_steps}"
                            )

                t_loop = pytime.perf_counter()
                check_stride = max(1, total_rec_samples // 10)
                next_check = check_stride

                _launch_cd2_step(0, 1, 0.5 * dt, step_offset=0, bump=False)
                cur_parity = 1
                steps_exec = 1
                if total_rec_samples > 0:
                    while steps_exec < stride:
                        nxt = 1 - cur_parity
                        _launch_cd2_step(cur_parity, nxt, dt, step_offset=steps_exec, bump=False)
                        cur_parity = nxt
                        steps_exec += 1
                    _launch_record(
                        cur_parity,
                        vel_mode="step1" if stride == 1 else "steady",
                        row_offset=0,
                        zero_energy=True,
                        bump=False,
                    )
                    _launch_bump(stride, 1, 1)
                    samples_done = 1
                    pending = 1
                    if pending >= chunk_rows:
                        _flush_ring()
                    if samples_done >= next_check or samples_done == total_rec_samples:
                        _flush_ring()
                        _check_finite(steps_exec)
                        while next_check <= samples_done:
                            next_check += check_stride
                else:
                    _launch_bump(1, 0, 0)

                while samples_done < total_rec_samples:
                    rem_tot = total_rec_samples - samples_done
                    rem_ring = chunk_rows - pending
                    if (
                        batch_graph is not None
                        and cur_parity == aligned_parity
                        and rem_tot >= batch_samples
                        and rem_ring >= batch_samples
                    ):
                        batch_graph.launch(stream=active_stream)
                        samples_done += batch_samples
                        pending += batch_samples
                    elif (
                        unit_graph is not None
                        and cur_parity == aligned_parity
                        and rem_tot >= graph_unit_samples
                        and rem_ring >= graph_unit_samples
                    ):
                        unit_graph.launch(stream=active_stream)
                        samples_done += graph_unit_samples
                        pending += graph_unit_samples
                    else:
                        for s_off in range(stride):
                            nxt = 1 - cur_parity
                            _launch_cd2_step(cur_parity, nxt, dt, step_offset=s_off, bump=False)
                            cur_parity = nxt
                        _launch_record(
                            cur_parity,
                            vel_mode="steady",
                            row_offset=0,
                            zero_energy=True,
                            bump=False,
                        )
                        _launch_bump(stride, 1, 1)
                        samples_done += 1
                        pending += 1

                    if pending >= chunk_rows:
                        _flush_ring()
                    if samples_done >= next_check or samples_done == total_rec_samples:
                        _flush_ring()
                        _check_finite(samples_done * stride)
                        while next_check <= samples_done:
                            next_check += check_stride

                steps_exec = max(steps_exec, total_rec_samples * stride)
                tail_steps = n_steps - steps_exec
                for t_off in range(tail_steps):
                    nxt = 1 - cur_parity
                    _launch_cd2_step(cur_parity, nxt, dt, step_offset=t_off, bump=False)
                    cur_parity = nxt
                if tail_steps > 0:
                    _launch_bump(tail_steps, 0, 0)
                    active_stream.synchronize()
                    _check_finite(n_steps)
                _flush_ring()
                active_stream.synchronize()
                loop_seconds = pytime.perf_counter() - t_loop

        return times, histories, fluid_energies, loop_seconds


def _model_batch_compat_key(
    model: StructuredWaveModel,
    precision: str,
    integrator: str,
    step_bound: str,
    record_energy: bool,
    cuda_graphs: bool,
) -> tuple[Any, ...]:
    """Hashable compatibility signature for concurrent 3D-grid GPU batching."""
    cfg = model.cfg
    return (
        int(model.degree),
        int(model.nx),
        tuple(int(v) for v in model.layout.ny_per_region),
        tuple(bool(rs.is_fluid) for rs in model.regions),
        bool(model.field_layout),
        str(model.observable),
        len(model.sensor_x),
        int(model.n_ifaces),
        tuple(model.interfaces),
        str(precision),
        str(integrator),
        str(step_bound),
        bool(record_energy),
        bool(cuda_graphs),
        f"{float(model.layout.duration):.12e}",
        f"{float(model.layout.mesh_frequency):.12e}",
        cfg.get("sensor_sample_rate"),
        bool(cfg.get("run_postprocess", False)),
    )


def _batched_chunk_time_grid(
    chunk_models: Sequence[StructuredWaveModel], dt_batch_req: float
) -> tuple[float, int, int]:
    """Compute a shared chunk time grid using the strictest Nyquist band across all models."""
    f_max_chunk = max(
        max(
            float(m.cfg.get("disp_f_max") or 2.0 * float(m.cfg["f_center"])),
            3.0 * float(m.cfg["f_center"]),
            float(m.layout.mesh_frequency),
        )
        for m in chunk_models
    )
    grid_cfg = {**chunk_models[0].cfg, "disp_f_max": f_max_chunk}
    return sampled_time_grid(grid_cfg, chunk_models[0].layout, dt_batch_req)


def _estimate_batch_sample_bytes(
    model: StructuredWaveModel,
    precision: str,
    integrator: str,
    record_energy: bool,
    step_bound: str = "gershgorin",
) -> int:
    itemsize = 4 if precision == "single" else 8
    ns = model.Ny_s * model.Nx
    nf = model.Ny_f * model.Nx
    do_energy = bool(record_energy and model.Ny_f > 0)
    need_p_int = bool(model.Ny_f > 0 and (model.observable == "particle_velocity" or do_energy))
    if integrator == "central_diff":
        s_vecs = 8 if model.Ny_s > 0 else 0
        f_vecs = (4 + (1 if need_p_int else 0)) if model.Ny_f > 0 else 0
    else:
        s_vecs = 16 if model.Ny_s > 0 else 0
        f_vecs = (8 + (2 if need_p_int else 0)) if model.Ny_f > 0 else 0
    state_bytes = (s_vecs * ns + f_vecs * nf) * itemsize
    lanczos_bytes = (4 * max(2 * ns, nf) * 8) if step_bound == "lanczos" else 0
    peak_work_bytes = max(state_bytes, lanczos_bytes)
    static_bytes = (
        (2 * model.n_ifaces * model.Nx + 4 * model.Nx) * itemsize
        + (nf * (1 + itemsize) if model.Ny_f > 0 else 0)
        + 4 * 1024 * 1024  # small per-sample metadata + source table + ring headroom
    )
    return int(1.25 * (peak_work_bytes + static_bytes))


def _package_mf_result(
    model: StructuredWaveModel,
    dev: DeviceInfo,
    dtype: np.dtype,
    *,
    times: np.ndarray,
    raw_histories: list[np.ndarray],
    fluid_energy: np.ndarray,
    dt_val: float,
    n_steps: int,
    stride: int,
    setup_seconds: float,
    loop_seconds: float,
    integrator: str,
    step_bound: str,
    record_energy: bool,
    used_cuda_graphs: bool,
    bounds: dict[str, float],
    dt_limit: float,
    batched: bool,
    batch_size: int,
) -> MatrixFreeSolveResult | MatrixFreeAcousticResult:
    if not all(all_finite_history(h) for h in raw_histories) or not np.isfinite(fluid_energy).all():
        raise FloatingPointError("Non-finite sensor histories: matrix-free simulation failed")
    runtime: dict[str, Any] = {
        "integrator": "central_diff" if integrator == "central_diff" else "RK4",
        "engine": "matrix_free_cuda",
        "device": dev.device,
        "precision": dtype.name,
        "step_bound": step_bound,
        "cuda_graphs": bool(used_cuda_graphs),
        "record_energy": bool(record_energy),
        "stiffness_bound": float(bounds["stiffness"]),
        "damping_bound": float(bounds["damping"]),
        "dt_limit": float(dt_limit),
        "sample_stride": int(stride),
        "batched": bool(batched),
        "batch_size": int(batch_size),
    }
    if not model.field_layout:
        return MatrixFreeSolveResult(
            times=times,
            sensor_data_x=raw_histories[0],
            sensor_data_y=raw_histories[1],
            dt=dt_val,
            n_steps=n_steps,
            setup_seconds=setup_seconds,
            loop_seconds=loop_seconds,
            runtime=runtime,
        )
    keys = {
        "pressure": ("sensor_data_pressure",),
        "displacement": ("sensor_data_x", "sensor_data_y"),
        "velocity": ("sensor_data_vx", "sensor_data_vy"),
        "particle_velocity": ("sensor_data_vx", "sensor_data_vy"),
    }[model.observable]
    runtime.update(
        coupling_bound=float(bounds["coupling"]),
        fluid_formulation=(
            "acoustic"
            if model.summary.get("has_acoustic")
            else ("regularized_elastic" if model.summary.get("has_fluid") else "none")
        ),
        solid_dofs=model.n_solid_dofs,
        pressure_dofs=model.n_fluid_dofs,
    )
    return MatrixFreeAcousticResult(
        times=times,
        histories=dict(zip(keys, raw_histories, strict=True)),
        dt=dt_val,
        n_steps=n_steps,
        setup_seconds=setup_seconds,
        loop_seconds=loop_seconds,
        runtime=runtime,
        fluid_energy=fluid_energy,
    )


def run_batched_sweep(
    configs: Sequence[Mapping[str, Any]],
    *,
    device: str | DeviceInfo = "auto",
    precision: str | None = None,
    integrator: str | None = None,
    step_bound: str | None = None,
    record_energy: bool | None = None,
    cuda_graphs: bool | None = None,
    batch_size: int | str = "auto",
    quiet: bool = True,
) -> list[MatrixFreeSolveResult | MatrixFreeAcousticResult]:
    """Run a batch of explicit parameter/material/waveform configs with zero DOLFINx setup.

    Each configuration is built into a lightweight :class:`StructuredWaveModel`
    and solved in memory without writing intermediate files, reusing compiled
    CUDA kernel modules across all samples in the sweep.

    When running on CUDA with ``batch_size="auto"`` (or ``batch_size > 1``),
    topology-compatible configurations are executed concurrently on 3D CUDA
    grids (``blockIdx.z``) with CUDA Graphs and certified shared batch time
    steps; incompatible or single-sample groups transparently fall back to the
    single-run path.
    """
    if not configs:
        return []
    if isinstance(batch_size, str):
        if batch_size.lower().strip() != "auto":
            raise ValueError(f"batch_size must be 'auto' or a positive integer, got {batch_size!r}")
        bs_mode: int | str = "auto"
    elif isinstance(batch_size, (int, np.integer)) and not isinstance(batch_size, bool):
        if int(batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
        bs_mode = int(batch_size)
    else:
        raise ValueError(f"batch_size must be 'auto' or a positive integer, got {batch_size!r}")

    dev = _resolve_mf_device({"device": "auto"}, device, quiet=quiet)

    # Resolve configs & build lightweight pure-NumPy models first
    built_models: list[StructuredWaveModel] = []
    build_times: list[float] = []
    run_opts: list[tuple[str, str, str, bool, bool]] = []
    for raw in configs:
        merged = flatten_config(raw)
        if precision is not None:
            merged["precision"] = precision
        if integrator is not None:
            merged["integrator"] = integrator
        if step_bound is not None:
            merged["step_bound"] = step_bound
        if record_energy is not None:
            merged["record_energy"] = record_energy
        if cuda_graphs is not None:
            merged["cuda_graphs"] = cuda_graphs
        merged["run_postprocess"] = False
        merged["quick_plot"] = False
        resolved = parse_and_resolve_config(custom_cfg=merged)
        if resolved["solver_type"] != "explicit":
            raise ValueError("run_batched_sweep supports solver.type='explicit' only")
        if resolved.get("write_vtx", False):
            raise ValueError(
                "write_vtx=True is not supported by engine='matrix_free'; "
                "use engine='csr' or engine='auto' for ParaView VTX export."
            )
        t0 = pytime.perf_counter()
        model = build_matrix_free_model(resolved)
        build_times.append(pytime.perf_counter() - t0)
        built_models.append(model)
        prec_i = str(resolved.get("precision", "double"))
        integ_i = str(resolved.get("integrator", "rk4")).lower().strip().replace("-", "_")
        sb_i = str(resolved.get("step_bound", "gershgorin")).lower().strip()
        rec_e_i = bool(resolved.get("record_energy", True))
        cg_i = bool(resolved.get("cuda_graphs", True))
        run_opts.append((prec_i, integ_i, sb_i, rec_e_i, cg_i))

    # Sequential path for CPU or explicit batch_size == 1 or single config
    if (not dev.is_gpu) or bs_mode == 1 or len(configs) == 1:
        results_seq: list[MatrixFreeSolveResult | MatrixFreeAcousticResult] = []
        for model, build_s in zip(built_models, build_times, strict=True):
            res = solve_matrix_free(model, device=dev, quiet=quiet)
            res.setup_seconds += build_s
            res.runtime.setdefault("batched", False)
            res.runtime.setdefault("batch_size", 1)
            results_seq.append(res)
        return results_seq

    import cupy as cp

    # Group compatible CUDA configs while preserving original output order
    groups: dict[tuple[Any, ...], list[int]] = {}
    for idx, (model, opts) in enumerate(zip(built_models, run_opts, strict=True)):
        key = _model_batch_compat_key(model, *opts)
        groups.setdefault(key, []).append(idx)

    results: list[MatrixFreeSolveResult | MatrixFreeAcousticResult | None] = [None] * len(configs)
    dev_id = int(dev.device.split(":", 1)[1]) if ":" in dev.device else 0

    for idxs in groups.values():
        if len(idxs) == 1:
            i0 = idxs[0]
            res = solve_matrix_free(built_models[i0], device=dev, quiet=quiet)
            res.setup_seconds += build_times[i0]
            res.runtime.setdefault("batched", False)
            res.runtime.setdefault("batch_size", 1)
            results[i0] = res
            continue

        prec_g, integ_g, sb_g, rec_e_g, cg_g = run_opts[idxs[0]]
        if integ_g not in ("rk4", "central_diff"):
            raise ValueError(f"Unknown integrator {integ_g!r}; choose 'rk4' or 'central_diff'")
        if sb_g not in ("gershgorin", "lanczos"):
            raise ValueError(f"Unknown step_bound {sb_g!r}; choose 'gershgorin' or 'lanczos'")

        # Query VRAM and gridDim.z budgets safely
        with cp.cuda.Device(dev_id):
            free_b, _ = cp.cuda.runtime.memGetInfo()
            avail_b = int(free_b) + int(cp.get_default_memory_pool().free_bytes())
            max_grid_z = int(cp.cuda.runtime.getDeviceProperties(dev_id)["maxGridSize"][2])
        per_sample_b = _estimate_batch_sample_bytes(
            built_models[idxs[0]], prec_g, integ_g, rec_e_g, sb_g
        )
        b_vram = max(1, int(0.60 * avail_b // max(per_sample_b, 1)))
        b_cap = (
            min(len(idxs), b_vram, max_grid_z)
            if bs_mode == "auto"
            else min(len(idxs), int(bs_mode), b_vram, max_grid_z)
        )
        if b_cap <= 1:
            for i0 in idxs:
                res = solve_matrix_free(built_models[i0], device=dev, quiet=quiet)
                res.setup_seconds += build_times[i0]
                res.runtime.setdefault("batched", False)
                res.runtime.setdefault("batch_size", 1)
                results[i0] = res
            continue

        # Compute per-sample certified bounds (batched GPU Lanczos in VRAM-safe chunks!)
        t_bounds0 = pytime.perf_counter()
        bounds_map: dict[int, dict[str, float]] = {}
        dt_lim_map: dict[int, float] = {}
        dt_req_map: dict[int, float] = {}
        pre_exec: BatchedMatrixFreeCUDAExecutor | None = None
        if sb_g == "gershgorin":
            for i in idxs:
                bounds_map[i] = matrix_free_gershgorin_bounds(built_models[i])
        else:
            # Reuse batched executor when the whole group fits in one chunk!
            if len(idxs) <= b_cap and b_cap >= 2:
                pre_exec = BatchedMatrixFreeCUDAExecutor(
                    [built_models[i] for i in idxs], dev, precision=prec_g, cuda_graphs=cg_g
                )
                b_list = pre_exec.compute_lanczos_bounds()
                for i, bnd in zip(idxs, b_list, strict=True):
                    bounds_map[i] = bnd
            else:
                for start in range(0, len(idxs), max(1, b_cap)):
                    sub = idxs[start : start + max(1, b_cap)]
                    if len(sub) == 1:
                        ex1 = MatrixFreeCUDAExecutor(
                            built_models[sub[0]], dev, precision=prec_g, cuda_graphs=cg_g
                        )
                        bounds_map[sub[0]] = matrix_free_lanczos_bounds(
                            built_models[sub[0]], cuda_executor=ex1
                        )
                        del ex1
                    else:
                        ex_b = BatchedMatrixFreeCUDAExecutor(
                            [built_models[i] for i in sub], dev, precision=prec_g, cuda_graphs=cg_g
                        )
                        for i, bnd in zip(sub, ex_b.compute_lanczos_bounds(), strict=True):
                            bounds_map[i] = bnd
                        del ex_b
        bounds_elapsed = pytime.perf_counter() - t_bounds0
        reuse_exec = pre_exec
        pre_exec = None

        for i in idxs:
            m = built_models[i]
            bnd = bounds_map[i]
            dt_lim = (
                _central_diff_dt_limit(bnd, coupled=bool(m.field_layout))
                if integ_g == "central_diff"
                else float(bnd["dt_limit"])
            )
            dt_req = float(m.cfg["dt"] or float(m.cfg["CFL"]) * dt_lim)
            if dt_req > dt_lim * (1.0 + 1e-12):
                integ_label = "central-difference" if integ_g == "central_diff" else "RK4"
                raise ValueError(
                    f"Requested dt={dt_req:g} exceeds the {integ_label} stability limit {dt_lim:g}"
                )
            dt_lim_map[i] = dt_lim
            dt_req_map[i] = dt_req

        # Bucket by requested dt so samples differing by > 2x never slow down softer samples
        sorted_idxs = sorted(idxs, key=lambda i: dt_req_map[i])
        buckets: list[list[int]] = []
        for i in sorted_idxs:
            if not buckets or dt_req_map[i] > 2.0 * dt_req_map[buckets[-1][0]]:
                buckets.append([i])
            else:
                buckets[-1].append(i)

        # If everything stayed in a single bucket matching the pre-built batched executor, reuse it!
        can_reuse_all = (
            reuse_exec is not None
            and len(buckets) == 1
            and len(buckets[0]) == len(idxs)
            and len(idxs) <= b_cap
        )
        if not can_reuse_all and reuse_exec is not None:
            del reuse_exec
            reuse_exec = None

        for bucket in buckets:
            for start in range(0, len(bucket), max(1, b_cap)):
                chunk = idxs if can_reuse_all else bucket[start : start + max(1, b_cap)]
                if len(chunk) == 1:
                    i0 = chunk[0]
                    res = solve_matrix_free(
                        built_models[i0],
                        device=dev,
                        quiet=quiet,
                        _precomputed_bounds=bounds_map[i0],
                    )
                    res.setup_seconds += build_times[i0] + bounds_elapsed / len(idxs)
                    res.runtime.setdefault("batched", False)
                    res.runtime.setdefault("batch_size", 1)
                    results[i0] = res
                    continue

                chunk_models = [built_models[i] for i in chunk]
                dt_batch_req = min(dt_req_map[i] for i in chunk)
                dt_val, n_steps, stride = _batched_chunk_time_grid(chunk_models, dt_batch_req)
                t_ex0 = pytime.perf_counter()
                if can_reuse_all and reuse_exec is not None:
                    exec_b = reuse_exec
                    reuse_exec = None
                    can_reuse_all = False
                else:
                    exec_b = BatchedMatrixFreeCUDAExecutor(
                        chunk_models, dev, precision=prec_g, cuda_graphs=cg_g
                    )
                exec_setup_s = pytime.perf_counter() - t_ex0
                times, hist_list, energy_list, loop_s = exec_b.run(
                    dt_val,
                    n_steps,
                    stride,
                    integrator=integ_g,
                    record_energy=rec_e_g,
                )
                used_cg = bool(exec_b.used_cuda_graphs)
                dt_dtype = exec_b.dtype
                del exec_b

                B_now = len(chunk)
                shared_setup = (bounds_elapsed * (B_now / len(idxs)) + exec_setup_s) / B_now
                for k_local, orig_i in enumerate(chunk):
                    results[orig_i] = _package_mf_result(
                        built_models[orig_i],
                        dev,
                        dt_dtype,
                        times=times.copy(),
                        raw_histories=hist_list[k_local],
                        fluid_energy=energy_list[k_local],
                        dt_val=dt_val,
                        n_steps=n_steps,
                        stride=stride,
                        setup_seconds=build_times[orig_i] + shared_setup,
                        loop_seconds=loop_s,
                        integrator=integ_g,
                        step_bound=sb_g,
                        record_energy=rec_e_g,
                        used_cuda_graphs=used_cg,
                        bounds=bounds_map[orig_i],
                        dt_limit=dt_lim_map[orig_i],
                        batched=True,
                        batch_size=B_now,
                    )

    return [r for r in results if r is not None]
