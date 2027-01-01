"""Unified 2D/3D layered and unstructured Biot poroelastic FEM model and operator builder.

Constructs a single :class:`PoroWaveModel` supporting:
  - 2D and 3D structured layered grids (Q1-Q5, GLL/exact, periodic x/z, ALID sponges)
  - 2D and 3D unstructured Gmsh/CAD/parametric meshes (Tri3/6/7, Quad4/9, Tet4/10/15, Hex8/27/64/125)
  - Coupled elastic, Kelvin-Voigt viscoelastic, isotropic/anisotropic/graded poroelastic,
    and acoustic fluid subdomains
  - Exact Deresiewicz-Skalak pore interfaces (open, sealed, imperfect kappa_s)
  - High-frequency JKD/JCA dynamic tortuosity via deduplicated passive pole groups
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp

from wavesimfem._materials.layout import (
    MeshLayout,
    _gll_1d,
    compute_mesh_layout,
    mesh_vertical_tolerance,
)
from wavesimfem._poro.physics import (
    JCAThermalPoleFit,
    JKDPoleFit,
    eval_graded_poro_at_s,
    eval_poro_params_at_coords,
    fit_jca_thermal_poles,
    fit_jkd_poles,
    resolve_pore_interface_spec,
)
from wavesimfem._unstructured.assembly import (
    build_sponge_evaluator,
    compute_element_lumped_mass,
    resolve_lumping,
)
from wavesimfem._unstructured.types import UnstructuredLayout, _DimOps
from wavesimfem.errors import ConfigError, MeshError
from wavesimfem.matrix_free.model import (
    SlabSlice,
    _cell_gll_coords_1d,
    _eval_lagrange_1d,
)
from wavesimfem.spec import (
    eval_axis_sponge_1d,
    eval_vertical_sponge_1d,
    locate_points_in_mesh_cells,
    resolve_structured_boundaries,
    resolve_structured_sensors,
    resolve_structured_source,
    resolve_unstructured_layout_params,
    resolve_unstructured_regions,
)


@dataclass(frozen=True)
class PoroJKDGroup:
    """Deduplicated passive JKD diffusive-memory pole set."""

    weights: np.ndarray  # (L,) float64 > 0
    poles: np.ndarray  # (L,) float64 > 0 [rad/s]


@dataclass(frozen=True)
class PoroThermalGroup:
    """Deduplicated passive Champoux-Allard thermal relaxation pole set."""

    weights: np.ndarray  # (L_t,) float64 > 0
    poles: np.ndarray  # (L_t,) float64 > 0 [rad/s]


@dataclass
class PoroStructuredMFData:
    """Compact structured tensor-product GLL data for matrix-free 2D/3D CPU & CUDA kernels."""

    dim: int
    degree: int
    nx: int
    nz: int
    hx: float
    hz: float
    periodic_x: bool
    periodic_z: bool
    Nx: int
    Nz: int
    Ny_s: int
    Ny_f: int
    gll_nodes: np.ndarray  # (P1,)
    gll_weights: np.ndarray  # (P1,)
    gll_D1: np.ndarray  # (P1, P1)

    # Per-solid-cell-row arrays (n_s_rows,)
    s_row_node_base: np.ndarray  # (n_s_rows,) int32
    s_row_p_node_base: np.ndarray  # (n_s_rows,) int32 (-1 if pure elastic)
    s_row_hy: np.ndarray  # (n_s_rows,) float64
    s_row_C: np.ndarray  # (n_s_rows, P1, nv, nv) float64
    s_row_Cv: np.ndarray | None  # (n_s_rows, P1, nv, nv) float64 or None
    s_row_alpha_B: np.ndarray  # (n_s_rows, P1) float64
    s_row_rho: np.ndarray  # (n_s_rows, P1) float64
    s_row_gy: np.ndarray  # (n_s_rows, P1) float64

    # Per-pressure-cell-row arrays (n_p_rows,) covering both poroelastic and acoustic fluid
    p_row_node_base: np.ndarray  # (n_p_rows,) int32
    p_row_s_node_base: np.ndarray  # (n_p_rows,) int32 (-1 if acoustic fluid)
    p_row_hy: np.ndarray  # (n_p_rows,) float64
    p_row_is_poro: np.ndarray  # (n_p_rows,) bool
    p_row_rho_f: np.ndarray  # (n_p_rows, P1) float64 (0 for acoustic fluid in solid coupling)
    p_row_m: np.ndarray  # (n_p_rows, P1) float64 (m_biot on poro, rho_f on fluid)
    p_row_b: np.ndarray  # (n_p_rows, P1) float64 (Rf on poro, 0 on fluid)
    p_row_inv_M: np.ndarray  # (n_p_rows, P1) float64 (1/M on poro, 1/Kf on fluid)
    p_row_alpha_B: np.ndarray  # (n_p_rows, P1) float64 (alpha_B on poro, 0 on fluid)
    p_row_jkd_idx: np.ndarray  # (n_p_rows, P1) int32 (0 = none, 1..G = jkd_groups[g-1])
    p_row_gy: np.ndarray  # (n_p_rows, P1) float64

    # Horizontal ALID sponge values at GLL nodes
    gx_cell: np.ndarray  # (nx, P1) float64
    gz_cell: np.ndarray | None  # (nz, P1) float64 or None
    alpha_sp: float
    beta_sp: float

    # Interfaces
    sf_interfaces: tuple[tuple[int, int, float], ...]  # (s_row, p_row, sign_outward_y)
    imp_interfaces: tuple[tuple[int, int, float], ...]  # (p_row_a, p_row_b, kappa_s)

    # Diagonal masks & lumped masses on full structured grids
    free_s_grid: np.ndarray  # (Ny_s, [Nz,] Nx, dim) float64 (0 or 1)
    free_p_grid: np.ndarray  # (Ny_f, [Nz,] Nx) float64 (0 or 1)
    M_p_lump_grid: np.ndarray  # (Ny_f, [Nz,] Nx) float64
    D_p_diag_grid: np.ndarray  # (Ny_f, [Nz,] Nx) float64 (sponge + radiation)

    # Optional gas-saturated JCA thermal relaxation & anisotropic pore/Biot-Willis data
    M_p_th_by_grp: np.ndarray | None = None  # (G_th, n_pressure_nodes) float64 or None
    p_row_m_vec: np.ndarray | None = None  # (n_p_rows, P1, dim) float64 or None
    p_row_b_vec: np.ndarray | None = None  # (n_p_rows, P1, dim) float64 or None
    p_row_jkd_idx_vec: np.ndarray | None = None  # (n_p_rows, P1, dim) int32 or None
    p_row_pore_R: np.ndarray | None = None  # (n_p_rows, dim, dim) float64 or None
    s_row_alpha_B_voigt: np.ndarray | None = None  # (n_s_rows, P1, nv) float64 or None
    p_row_alpha_B_voigt: np.ndarray | None = None  # (n_p_rows, P1, nv) float64 or None


@dataclass
class PoroSparseOperators:
    """Assembled global sparse operators on full nodal spaces (for CSR explicit & implicit Newmark)."""

    K_u: sp.csr_matrix  # (N_u_all, N_u_all) drained stiffness
    D_u_visc: sp.csr_matrix  # (N_u_all, N_u_all) Kelvin-Voigt + stiffness-sponge damping
    B_tot: sp.csr_matrix  # (N_u_all, N_p_all) Q_alpha - C_if
    G_p: tuple[sp.csr_matrix, ...]  # dim matrices, each (N_q_pts, N_p_all): p -> (grad p)_d
    M_u_lump: np.ndarray  # (N_u_all,) bulk density lumped mass (repeated per component)
    M_u_sp_diag: np.ndarray  # (N_u_all,) alpha_sp * rho lumped mass sponge
    M_p_lump: np.ndarray  # (N_p_all,) lumped storage mass (1/M or 1/Kf)
    D_p_diag: np.ndarray  # (N_p_all,) lumped sponge + radiation pressure damping

    # Element-local nodal-point arrays (N_q_pts,) for Darcy / fluid velocity q
    q_vol: np.ndarray  # (N_q_pts,) strictly positive geometric nodal volume V_{e,a}
    q_s_node: np.ndarray  # (N_q_pts,) int64 solid node index or -1
    q_p_node: np.ndarray  # (N_q_pts,) int64 pressure node index
    q_rho_f: np.ndarray  # (N_q_pts,) rho_f on poro, 0 on fluid
    q_m: np.ndarray  # (N_q_pts,) m_biot on poro, rho_f on fluid
    q_b: np.ndarray  # (N_q_pts,) Rf on poro, 0 on fluid
    q_alpha_sp: np.ndarray  # (N_q_pts,) sponge damping rate alpha_sp * g(x)
    q_jkd_idx: np.ndarray  # (N_q_pts,) int32 (0 = none, 1..G = jkd_groups[g-1])

    # Imperfect membrane node pairs (M_imp,)
    imp_idx_a: np.ndarray  # (M_imp,) int64 pressure node A
    imp_idx_b: np.ndarray  # (M_imp,) int64 pressure node B
    imp_w_kappa: np.ndarray  # (M_imp,) float64 kappa_s * boundary_weight

    # Optional thermal JCA & anisotropic pore transport arrays
    M_p_th_by_grp: np.ndarray | None = None  # (G_th, N_p_all) float64 or None
    q_m_vec: np.ndarray | None = None  # (N_q_pts, dim) float64 or None
    q_b_vec: np.ndarray | None = None  # (N_q_pts, dim) float64 or None
    q_jkd_idx_vec: np.ndarray | None = None  # (N_q_pts, dim) int32 or None
    q_pore_R: np.ndarray | None = None  # (N_q_pts, dim, dim) float64 or None


@dataclass
class PoroWaveModel:
    """Unified 2D/3D layered or unstructured poroelastic wave model."""

    cfg: dict[str, Any]
    summary: dict[str, Any]
    layout: MeshLayout | UnstructuredLayout
    dim: int
    degree: int
    is_unstructured: bool
    is_poroelastic: bool = True
    field_layout: bool = True

    # Global nodal DOF counts (full and free)
    n_solid_nodes: int = 0
    n_pressure_nodes: int = 0
    n_solid_all_dofs: int = 0
    n_solid_dofs: int = 0
    n_fluid_all_dofs: int = 0
    n_fluid_dofs: int = 0
    free_s_idx: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    free_p_idx: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    free_s_mask: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    free_p_mask: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))

    # Deduplicated JKD & thermal JCA diffusive memory pole groups (index 0 = none)
    jkd_groups: tuple[PoroJKDGroup, ...] = ()
    thermal_groups: tuple[PoroThermalGroup, ...] = ()
    has_anisotropic_pores: bool = False
    has_aniso_alpha_B: bool = False
    has_frame_visco: bool = False
    has_stiffness_sponge: bool = False

    # Structured metadata (VTK & matrix-free)
    Nx: int = 1
    Ny_s: int = 0
    Ny_f: int = 0
    Nz: int = 1
    x_coords: np.ndarray | None = None
    y_solid: np.ndarray | None = None
    y_fluid: np.ndarray | None = None
    z_coords: np.ndarray | None = None
    solid_slabs: tuple[SlabSlice, ...] = ()
    fluid_slabs: tuple[SlabSlice, ...] = ()
    periodic_x: bool = False
    periodic_z: bool = False
    mf_data: PoroStructuredMFData | None = None

    # Unstructured metadata (VTK & archive)
    spec: Any | None = None
    mesh: Any | None = None
    solid_node_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    fluid_node_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    global_to_solid: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    solid_cells: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    fluid_cells: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    fluid_cell_conn: np.ndarray | None = None  # (N_p_cells, n_loc) local pressure node IDs

    # Forcing (unit-amplitude spatial vectors on full nodal spaces)
    F_u_vec: np.ndarray | None = None  # (N_u_all,) multiplied by source(t)
    F_p_vec: np.ndarray | None = None  # (N_p_all,) multiplied by source_p(t)
    p_source_integrate: bool = False  # True for acoustic_normal_acceleration / acoustic_volume
    pres_dir_idx: np.ndarray | None = None  # (N_dir,) pressure node indices driven by Dirichlet p_D
    pres_dir_vals: np.ndarray | None = None  # (N_dir,) unit-amplitude spatial weights

    # Sensors & observables
    observable: str = "displacement"
    sensor_coords: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.float64))
    sensor_x: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    sensor_y: float | np.ndarray = 0.0
    sensor_z: float | np.ndarray | None = None
    sensor_region: dict[str, Any] = field(default_factory=dict)
    sensor_regions: tuple[str, ...] = ()
    load_y: float = 0.0
    S_u: sp.csr_matrix | None = None  # (dim*n_sens, N_u_all) for displacement / velocity
    S_p: sp.csr_matrix | None = None  # (n_sens, N_p_all) for pressure
    # For darcy_velocity / particle_velocity: sparse interpolation from element-local q points
    # S_q_pts: (n_sens, N_q_pts) applied component-wise to q[:, d]
    S_q_pts: sp.csr_matrix | None = None
    sensor_phi: np.ndarray | None = (
        None  # (n_sens,) porosity for poro particle_velocity = v + q/phi
    )
    sensor_is_poro: np.ndarray | None = None  # (n_sens,) bool

    # Sparse operators (always present for unstructured; built lazily for structured)
    sparse_ops: PoroSparseOperators | None = None

    @property
    def ndofs_global(self) -> int:
        return self.n_solid_dofs + self.n_fluid_dofs

    def ensure_sparse_operators(self) -> PoroSparseOperators:
        """Return assembled global sparse operators (building on demand for structured models)."""
        if self.sparse_ops is None:
            assert self.mf_data is not None
            self.sparse_ops = _assemble_sparse_from_structured(self)
        return self.sparse_ops


# ---------------------------------------------------------------------------
# JKD Pole Registry Helper
# ---------------------------------------------------------------------------
class _JKDRegistry:
    """Deduplicates JKD diffusive pole fits across homogeneous and graded elements.

    Piecewise-homogeneous regions preserve exact ``omega_v`` values without
    quantization drift, while graded or high-cardinality spatially varying
    fields bucket ``log10(omega_v)`` to 0.05 decades so pole groups stay compact.
    """

    def __init__(
        self,
        f_center: float,
        max_freq: float | None = None,
        *,
        max_exact_groups: int = 32,
    ) -> None:
        self.f_center = float(f_center)
        self.max_freq = float(max_freq) if max_freq is not None else 3.0 * float(f_center)
        self._max_exact_groups = int(max_exact_groups)
        self._exact_cache: dict[tuple[float, int, float, float], int] = {}
        self._quant_cache: dict[tuple[int, int, float, float], int] = {}
        self.groups: list[PoroJKDGroup] = []

    def get_group_idx(
        self,
        inv_omega_v: float,
        n_poles: int,
        f_band: tuple[float, float] | None = None,
        *,
        quantize: bool = False,
    ) -> int:
        """Return 0 if JKD inactive, else 1-based group index into ``self.groups``."""
        if not math.isfinite(inv_omega_v) or inv_omega_v <= 0.0 or n_poles <= 0:
            return 0
        omega_v = 1.0 / inv_omega_v
        if f_band is not None:
            f_lo, f_hi = float(f_band[0]), float(f_band[1])
        else:
            f_lo = max(0.1 * self.f_center, 1.0)
            f_hi = max(1.5 * self.max_freq, 4.0 * self.f_center)
        f_lo_r = round(math.log10(f_lo), 9)
        f_hi_r = round(math.log10(f_hi), 9)
        if not quantize:
            exact_key = (round(math.log10(omega_v), 12), int(n_poles), f_lo_r, f_hi_r)
            cached = self._exact_cache.get(exact_key)
            if cached is not None:
                return cached
            if len(self._exact_cache) < self._max_exact_groups:
                fit: JKDPoleFit = fit_jkd_poles(omega_v, f_lo, f_hi, n_poles=n_poles)
                if len(fit.poles) == 0:
                    self._exact_cache[exact_key] = 0
                else:
                    self.groups.append(PoroJKDGroup(weights=fit.weights, poles=fit.poles))
                    self._exact_cache[exact_key] = len(self.groups)
                return self._exact_cache[exact_key]
        # Quantize log10(omega_v) to 0.05 decades so graded layers reuse ~20 compact pole sets
        q_bin = round(math.log10(omega_v) * 20.0)
        q_key = (q_bin, int(n_poles), f_lo_r, f_hi_r)
        if q_key not in self._quant_cache:
            w_rep = 10.0 ** (q_bin / 20.0)
            fit = fit_jkd_poles(w_rep, f_lo, f_hi, n_poles=n_poles)
            if len(fit.poles) == 0:
                self._quant_cache[q_key] = 0
            else:
                self.groups.append(PoroJKDGroup(weights=fit.weights, poles=fit.poles))
                self._quant_cache[q_key] = len(self.groups)
        return self._quant_cache[q_key]


class _ThermalRegistry:
    """Deduplicates Champoux-Allard thermal relaxation pole fits across gas-saturated regions.

    Piecewise-homogeneous regions preserve exact ``omega_t`` values without
    quantization drift, while high-cardinality spatially varying fields fall
    back to 0.01-decade bucketing.
    """

    def __init__(
        self,
        f_center: float,
        max_freq: float | None = None,
        *,
        max_exact_groups: int = 32,
    ) -> None:
        self.f_center = float(f_center)
        self.max_freq = float(max_freq) if max_freq is not None else 3.0 * float(f_center)
        self._max_exact_groups = int(max_exact_groups)
        self._exact_cache: dict[tuple[float, int, float, float, float], int] = {}
        self._quant_cache: dict[tuple[int, int, float, float, float], int] = {}
        self.groups: list[PoroThermalGroup] = []

    def get_group_idx(
        self,
        inv_omega_t: float,
        n_poles: int,
        gamma: float = 1.4,
        f_band: tuple[float, float] | None = None,
        *,
        quantize: bool = False,
    ) -> int:
        """Return 0 if thermal JCA inactive, else 1-based group index into ``self.groups``."""
        if not math.isfinite(inv_omega_t) or inv_omega_t <= 0.0 or n_poles <= 0:
            return 0
        omega_t = 1.0 / inv_omega_t
        if f_band is not None:
            f_lo, f_hi = float(f_band[0]), float(f_band[1])
        else:
            f_lo = max(0.1 * self.f_center, 1.0)
            f_hi = max(1.5 * self.max_freq, 4.0 * self.f_center)
        f_lo_r = round(math.log10(f_lo), 9)
        f_hi_r = round(math.log10(f_hi), 9)
        gamma_r = round(float(gamma), 6)
        if not quantize:
            exact_key = (round(math.log10(omega_t), 12), int(n_poles), gamma_r, f_lo_r, f_hi_r)
            cached = self._exact_cache.get(exact_key)
            if cached is not None:
                return cached
            if len(self._exact_cache) < self._max_exact_groups:
                fit: JCAThermalPoleFit = fit_jca_thermal_poles(
                    omega_t, f_lo, f_hi, n_poles=n_poles, gamma=gamma
                )
                if len(fit.poles) == 0:
                    self._exact_cache[exact_key] = 0
                else:
                    self.groups.append(PoroThermalGroup(weights=fit.weights, poles=fit.poles))
                    self._exact_cache[exact_key] = len(self.groups)
                return self._exact_cache[exact_key]
        q_bin = round(math.log10(omega_t) * 100.0)
        q_key = (q_bin, int(n_poles), gamma_r, f_lo_r, f_hi_r)
        if q_key not in self._quant_cache:
            w_rep = 10.0 ** (q_bin / 100.0)
            fit = fit_jca_thermal_poles(w_rep, f_lo, f_hi, n_poles=n_poles, gamma=gamma)
            if len(fit.poles) == 0:
                self._quant_cache[q_key] = 0
            else:
                self.groups.append(PoroThermalGroup(weights=fit.weights, poles=fit.poles))
                self._quant_cache[q_key] = len(self.groups)
        return self._quant_cache[q_key]


# ---------------------------------------------------------------------------
# 2D & 3D Voigt Helpers
# ---------------------------------------------------------------------------
def _region_C_mat(region: Mapping[str, Any], dim: int) -> np.ndarray:
    if "C_mat" in region:
        return np.asarray(region["C_mat"], dtype=np.float64)
    lam, mu = float(region["lmbda"]), float(region["mu"])
    if dim == 3:
        from wavesimfem.constitutive_3d import lame_voigt_3d

        return lame_voigt_3d(lam, mu)
    return np.array(
        [[lam + 2.0 * mu, lam, 0.0], [lam, lam + 2.0 * mu, 0.0], [0.0, 0.0, mu]],
        dtype=np.float64,
    )


def _region_Cv_mat(region: Mapping[str, Any]) -> np.ndarray | None:
    cv = region.get("Cv_mat")
    return None if cv is None else np.asarray(cv, dtype=np.float64)


# ---------------------------------------------------------------------------
# Structured 2D / 3D Layered Builder
# ---------------------------------------------------------------------------
def _build_structured_poro_model(
    cfg: dict[str, Any],
    summary: dict[str, Any],
    *,
    decomp: Any | None = None,
) -> PoroWaveModel:
    dim = int(cfg.get("dimension", 2))
    deg = int(cfg.get("degree", 2))
    layout = compute_mesh_layout(cfg, summary)
    tol = mesh_vertical_tolerance(cfg, summary)
    regions = summary["all_regions"]
    bc_spec = resolve_structured_boundaries(cfg, summary, layout)
    src_spec = resolve_structured_source(cfg, summary, bc_spec, regions, tol)
    sens_spec = resolve_structured_sensors(
        cfg,
        summary,
        regions,
        tol,
        dim=dim,
        field_layout=True,
        load_y=float(src_spec.load_y),
        plate_width=float(bc_spec.plate_width),
        layout=layout,
    )

    # Always use collocated GLL nodal quadrature for poroelastic structured grids
    gll_nodes, gll_w, gll_D1 = _gll_1d(deg)
    p1 = deg + 1

    hx = layout.h_x
    hz = float(layout.h_z) if dim == 3 and layout.h_z is not None else 1.0
    if decomp is not None:
        nx = int(decomp.nx_loc)
        nz = int(decomp.nz_loc)
        ex0 = int(decomp.ex0)
        ez0 = int(decomp.ez0)
        per_x = bool(decomp.local_periodic_x)
        per_z = bool(decomp.local_periodic_z)
        glob_per_x = bool(decomp.periodic_x)
        glob_per_z = bool(decomp.periodic_z)
        owns_left = bool(decomp.rx == 0)
        owns_right = bool(decomp.rx == decomp.px - 1)
        owns_back = bool(decomp.rz == 0)
        owns_front = bool(decomp.rz == decomp.pz - 1)
    else:
        nx = layout.nx
        nz = layout.nz if dim == 3 else 1
        ex0 = 0
        ez0 = 0
        per_x = bool(bc_spec.periodic_x) if dim == 3 else False
        per_z = bool(bc_spec.periodic_z) if dim == 3 else False
        glob_per_x = per_x
        glob_per_z = per_z
        owns_left = owns_right = owns_back = owns_front = True

    Nx = deg * nx + (0 if per_x else 1)
    Nz = (deg * nz + (0 if per_z else 1)) if dim == 3 else 1

    x_starts = (ex0 + np.arange(nx, dtype=np.float64)) * hx
    x_coords_full = _cell_gll_coords_1d(deg, x_starts, np.full(nx, hx, dtype=np.float64))
    x_coords = x_coords_full[:-1] if per_x else x_coords_full
    if dim == 3:
        z_starts = (ez0 + np.arange(nz, dtype=np.float64)) * hz
        z_coords_full = _cell_gll_coords_1d(deg, z_starts, np.full(nz, hz, dtype=np.float64))
        z_coords: np.ndarray | None = z_coords_full[:-1] if per_z else z_coords_full
    else:
        z_coords = None

    # Horizontal sponge weights at cell GLL nodes (evaluated at GLOBAL x, z)
    x_q = x_starts[:, None] + hx * gll_nodes[None, :]
    gx_cell = eval_axis_sponge_1d(
        x_q, bc_spec.plate_length, bc_spec.absorb_length, periodic=glob_per_x
    )
    if dim == 3:
        assert bc_spec.plate_width is not None
        z_q = (ez0 + np.arange(nz, dtype=np.float64))[:, None] * hz + hz * gll_nodes[None, :]
        gz_cell: np.ndarray | None = eval_axis_sponge_1d(
            z_q, bc_spec.plate_width, bc_spec.absorb_width, periodic=glob_per_z
        )
    else:
        gz_cell = None

    ny_list = layout.ny_per_region
    hy_list = layout.h_y_per_region
    raw_pi = cfg.get("pore_interfaces")

    # Pass 1: assign vertical solid & pressure node ranges per region, handling split interfaces
    s_reg_ranges: list[tuple[int, int] | None] = []
    p_reg_ranges: list[tuple[int, int] | None] = []
    solid_slabs: list[SlabSlice] = []
    fluid_slabs: list[SlabSlice] = []
    sf_interfaces: list[tuple[int, int, float]] = []
    imp_interfaces: list[tuple[int, int, float]] = []

    y_solid_parts: list[np.ndarray] = []
    y_fluid_parts: list[np.ndarray] = []
    s_cursor = 0
    p_cursor = 0
    s_slab_start: int | None = None
    s_slab_cell_start = 0
    s_cell_cursor = 0
    p_slab_start: int | None = None
    p_slab_cell_start = 0
    p_cell_cursor = 0

    for i, (reg, ny_r, hy_r) in enumerate(zip(regions, ny_list, hy_list, strict=True)):
        is_fl = bool(reg.get("is_acoustic", False))
        is_po = bool(reg.get("is_poroelastic", False))
        has_s = not is_fl
        has_p = is_fl or is_po
        y_starts_r = float(reg["y_bot"]) + np.arange(ny_r, dtype=np.float64) * hy_r
        y_nodes_r = _cell_gll_coords_1d(deg, y_starts_r, np.full(ny_r, hy_r, dtype=np.float64))

        # Solid vertical node allocation
        if has_s:
            prev_has_s = i > 0 and s_reg_ranges[i - 1] is not None
            if prev_has_s:
                prev_end = s_reg_ranges[i - 1][1]  # type: ignore[index]
                r0 = prev_end
                r1 = r0 + deg * ny_r
                y_solid_parts.append(y_nodes_r[1:])
                s_cursor = r1 + 1
            else:
                r0 = s_cursor
                r1 = r0 + deg * ny_r
                y_solid_parts.append(y_nodes_r)
                s_cursor = r1 + 1
                s_slab_start = r0
                s_slab_cell_start = s_cell_cursor
            s_reg_ranges.append((r0, r1))
            s_cell_cursor += ny_r
            next_has_s = (i + 1 < len(regions)) and (not regions[i + 1].get("is_acoustic", False))
            if not next_has_s:
                assert s_slab_start is not None
                solid_slabs.append(
                    SlabSlice(
                        slab_id=len(solid_slabs),
                        is_fluid=False,
                        cell_row_start=s_slab_cell_start,
                        cell_row_end=s_cell_cursor,
                        node_row_start=s_slab_start,
                        node_row_end=r1,
                    )
                )
        else:
            s_reg_ranges.append(None)

        # Pressure vertical node allocation
        if has_p:
            prev_has_p = i > 0 and p_reg_ranges[i - 1] is not None
            share_p = False
            if prev_has_p:
                prev_reg = regions[i - 1]
                mode_if, kappa_s = resolve_pore_interface_spec(
                    raw_pi,
                    str(prev_reg["name"]),
                    str(reg["name"]),
                    i - 1,
                    is_poro_a=bool(prev_reg.get("is_poroelastic")),
                    is_poro_b=is_po,
                    is_fluid_a=bool(prev_reg.get("is_acoustic")),
                    is_fluid_b=is_fl,
                )
                share_p = mode_if == "open"
                if not share_p:
                    # Close previous pressure slab before starting a split pressure slab
                    assert p_slab_start is not None
                    prev_p_end = p_reg_ranges[i - 1][1]  # type: ignore[index]
                    fluid_slabs.append(
                        SlabSlice(
                            slab_id=len(fluid_slabs),
                            is_fluid=True,
                            cell_row_start=p_slab_cell_start,
                            cell_row_end=p_cell_cursor,
                            node_row_start=p_slab_start,
                            node_row_end=prev_p_end,
                        )
                    )
            if prev_has_p and share_p:
                prev_end = p_reg_ranges[i - 1][1]  # type: ignore[index]
                pr0 = prev_end
                pr1 = pr0 + deg * ny_r
                y_fluid_parts.append(y_nodes_r[1:])
                p_cursor = pr1 + 1
            else:
                pr0 = p_cursor
                pr1 = pr0 + deg * ny_r
                y_fluid_parts.append(y_nodes_r)
                p_cursor = pr1 + 1
                p_slab_start = pr0
                p_slab_cell_start = p_cell_cursor
                if prev_has_p and mode_if == "imperfect" and kappa_s > 0.0:
                    prev_p_end = p_reg_ranges[i - 1][1]  # type: ignore[index]
                    imp_interfaces.append((prev_p_end, pr0, float(kappa_s)))
            p_reg_ranges.append((pr0, pr1))
            p_cell_cursor += ny_r
            # Close slab if next region has no pressure or is last region
            next_has_p = (i + 1 < len(regions)) and (
                bool(regions[i + 1].get("is_acoustic"))
                or bool(regions[i + 1].get("is_poroelastic"))
            )
            if not next_has_p:
                assert p_slab_start is not None
                fluid_slabs.append(
                    SlabSlice(
                        slab_id=len(fluid_slabs),
                        is_fluid=True,
                        cell_row_start=p_slab_cell_start,
                        cell_row_end=p_cell_cursor,
                        node_row_start=p_slab_start,
                        node_row_end=pr1,
                    )
                )
        else:
            p_reg_ranges.append(None)

        # Solid <-> Acoustic fluid interface coupling (fluid above solid: +1, fluid below solid: -1)
        if i > 0:
            prev_fl = bool(regions[i - 1].get("is_acoustic", False))
            if (not prev_fl) and is_fl:
                assert s_reg_ranges[i - 1] is not None and p_reg_ranges[i] is not None
                sf_interfaces.append((s_reg_ranges[i - 1][1], p_reg_ranges[i][0], +1.0))  # type: ignore[index]
            elif prev_fl and (not is_fl):
                assert s_reg_ranges[i] is not None and p_reg_ranges[i - 1] is not None
                sf_interfaces.append((s_reg_ranges[i][0], p_reg_ranges[i - 1][1], -1.0))  # type: ignore[index]

    y_solid = np.concatenate(y_solid_parts) if y_solid_parts else np.empty(0, dtype=np.float64)
    y_fluid = np.concatenate(y_fluid_parts) if y_fluid_parts else np.empty(0, dtype=np.float64)
    Ny_s = len(y_solid)
    Ny_f = len(y_fluid)

    # Pass 2: build per-cell-row material arrays (supports graded & anisotropic & viscoelastic & JKD)
    nv = 6 if dim == 3 else 3
    n_s_rows = s_cell_cursor
    n_p_rows = p_cell_cursor

    s_row_node_base = np.empty(n_s_rows, dtype=np.int32)
    s_row_p_node_base = np.full(n_s_rows, -1, dtype=np.int32)
    s_row_hy = np.empty(n_s_rows, dtype=np.float64)
    s_row_C = np.zeros((n_s_rows, p1, nv, nv), dtype=np.float64)
    has_visco = any(
        reg.get("Cv_mat") is not None or reg.get("has_frame_visco", False)
        for reg in regions
        if not reg.get("is_acoustic", False)
    )
    has_aniso_pores = any(
        bool(reg.get("has_anisotropic_pores", False))
        for reg in regions
        if reg.get("is_poroelastic", False)
    )
    has_aniso_ab = any(
        bool(reg.get("has_aniso_alpha_B", False))
        for reg in regions
        if reg.get("is_poroelastic", False)
    )
    s_row_Cv = np.zeros((n_s_rows, p1, nv, nv), dtype=np.float64) if has_visco else None
    s_row_alpha_B = np.zeros((n_s_rows, p1), dtype=np.float64)
    s_row_alpha_B_voigt = np.zeros((n_s_rows, p1, nv), dtype=np.float64) if has_aniso_ab else None
    s_row_rho = np.zeros((n_s_rows, p1), dtype=np.float64)
    s_row_gy = np.zeros((n_s_rows, p1), dtype=np.float64)

    p_row_node_base = np.empty(n_p_rows, dtype=np.int32)
    p_row_s_node_base = np.full(n_p_rows, -1, dtype=np.int32)
    p_row_hy = np.empty(n_p_rows, dtype=np.float64)
    p_row_is_poro = np.zeros(n_p_rows, dtype=bool)
    p_row_rho_f = np.zeros((n_p_rows, p1), dtype=np.float64)
    p_row_m = np.zeros((n_p_rows, p1), dtype=np.float64)
    p_row_b = np.zeros((n_p_rows, p1), dtype=np.float64)
    p_row_inv_M = np.zeros((n_p_rows, p1), dtype=np.float64)
    p_row_alpha_B = np.zeros((n_p_rows, p1), dtype=np.float64)
    p_row_alpha_B_voigt = np.zeros((n_p_rows, p1, nv), dtype=np.float64) if has_aniso_ab else None
    p_row_jkd_idx = np.zeros((n_p_rows, p1), dtype=np.int32)
    p_row_gy = np.zeros((n_p_rows, p1), dtype=np.float64)
    p_row_c_th = np.zeros((n_p_rows, p1), dtype=np.float64)
    p_row_th_idx = np.zeros((n_p_rows, p1), dtype=np.int32)
    p_row_m_vec = np.zeros((n_p_rows, p1, dim), dtype=np.float64) if has_aniso_pores else None
    p_row_b_vec = np.zeros((n_p_rows, p1, dim), dtype=np.float64) if has_aniso_pores else None
    p_row_jkd_idx_vec = np.zeros((n_p_rows, p1, dim), dtype=np.int32) if has_aniso_pores else None
    p_row_pore_R = (
        np.broadcast_to(np.eye(dim, dtype=np.float64), (n_p_rows, dim, dim)).copy()
        if has_aniso_pores
        else None
    )

    jkd_reg = _JKDRegistry(float(cfg["f_center"]), cfg.get("max_frequency"))
    th_reg = _ThermalRegistry(float(cfg["f_center"]), cfg.get("max_frequency"))

    sc = 0
    pc = 0
    for i, (reg, ny_r, hy_r) in enumerate(zip(regions, ny_list, hy_list, strict=True)):
        is_fl = bool(reg.get("is_acoustic", False))
        is_po = bool(reg.get("is_poroelastic", False))
        y_cell_q = (
            float(reg["y_bot"])
            + np.arange(ny_r, dtype=np.float64)[:, None] * hy_r
            + hy_r * gll_nodes[None, :]
        )  # (ny_r, p1)
        gy_r = eval_vertical_sponge_1d(y_cell_q, bc_spec)

        if is_po:
            if reg.get("is_graded", False) and int(reg["graded_spec"]["axis_idx"]) != 1:
                raise ConfigError(
                    f"Poroelastic region '{reg['name']}': structured layered meshes only support "
                    "graded.axis='y' (depth grading); use an unstructured mesh for x/z grading"
                )
            coords_y = np.zeros((ny_r, p1, dim), dtype=np.float64)
            coords_y[..., 1] = y_cell_q
            ev = eval_poro_params_at_coords(reg, coords_y)
            sr0 = s_reg_ranges[i][0]  # type: ignore[index]
            pr0 = p_reg_ranges[i][0]  # type: ignore[index]
            n_poles = int(reg.get("jkd_poles", 0))
            n_tpoles = int(reg.get("jkd_thermal_poles", 0))
            gamma_r = float(reg.get("gamma") or 1.4)
            f_band = reg.get("jkd_f_band")
            is_graded_r = bool(reg.get("is_graded", False))
            hom_th_idx = (
                th_reg.get_group_idx(float(reg.get("inv_omega_t", 0.0)), n_tpoles, gamma_r, f_band)
                if (not is_graded_r and n_tpoles > 0)
                else 0
            )
            hom_jkd_idx = (
                jkd_reg.get_group_idx(
                    float(reg.get("inv_omega_v", 0.0)), n_poles, f_band, quantize=False
                )
                if (not is_graded_r and n_poles > 0)
                else 0
            )
            hom_jkd_vec = (
                np.array(
                    [
                        jkd_reg.get_group_idx(
                            float(ev["inv_omega_v_vec"][0, 0, d_ax]),
                            n_poles,
                            f_band,
                            quantize=False,
                        )
                        for d_ax in range(dim)
                    ],
                    dtype=np.int32,
                )
                if (not is_graded_r and n_poles > 0 and p_row_jkd_idx_vec is not None)
                else None
            )
            for iy in range(ny_r):
                s_row_node_base[sc] = sr0 + iy * deg
                s_row_p_node_base[sc] = pr0 + iy * deg
                s_row_hy[sc] = hy_r
                s_row_C[sc] = ev["C_mat"][iy]
                if s_row_Cv is not None and "Cv_mat" in ev:
                    s_row_Cv[sc] = ev["Cv_mat"][iy]
                s_row_alpha_B[sc] = ev["alpha_B"][iy]
                if s_row_alpha_B_voigt is not None:
                    s_row_alpha_B_voigt[sc] = ev["alpha_B_voigt"][iy]
                s_row_rho[sc] = ev["rho"][iy]
                s_row_gy[sc] = gy_r[iy]
                sc += 1

                p_row_node_base[pc] = pr0 + iy * deg
                p_row_s_node_base[pc] = sr0 + iy * deg
                p_row_hy[pc] = hy_r
                p_row_is_poro[pc] = True
                p_row_rho_f[pc] = ev["rho_f"][iy]
                p_row_m[pc] = ev["m_biot"][iy]
                p_row_b[pc] = ev["Rf"][iy]
                p_row_inv_M[pc] = 1.0 / ev["M"][iy]
                p_row_alpha_B[pc] = ev["alpha_B"][iy]
                if p_row_alpha_B_voigt is not None:
                    p_row_alpha_B_voigt[pc] = ev["alpha_B_voigt"][iy]
                p_row_gy[pc] = gy_r[iy]
                p_row_c_th[pc] = ev["c_th"][iy]
                if n_tpoles > 0:
                    if not is_graded_r:
                        p_row_th_idx[pc, :] = hom_th_idx
                    else:
                        for a in range(p1):
                            p_row_th_idx[pc, a] = th_reg.get_group_idx(
                                float(ev["inv_omega_t"][iy, a]),
                                n_tpoles,
                                gamma_r,
                                f_band,
                                quantize=True,
                            )
                if n_poles > 0:
                    if not is_graded_r:
                        p_row_jkd_idx[pc, :] = hom_jkd_idx
                    else:
                        for a in range(p1):
                            p_row_jkd_idx[pc, a] = jkd_reg.get_group_idx(
                                float(ev["inv_omega_v"][iy, a]), n_poles, f_band, quantize=True
                            )
                if (
                    p_row_m_vec is not None
                    and p_row_b_vec is not None
                    and p_row_jkd_idx_vec is not None
                    and p_row_pore_R is not None
                ):
                    p_row_m_vec[pc] = ev["m_biot_vec"][iy]
                    p_row_b_vec[pc] = ev["Rf_vec"][iy]
                    p_row_pore_R[pc] = ev["pore_R"][iy, 0]
                    if n_poles > 0:
                        if hom_jkd_vec is not None:
                            p_row_jkd_idx_vec[pc, :, :] = hom_jkd_vec[None, :]
                        else:
                            for a in range(p1):
                                for d_ax in range(dim):
                                    p_row_jkd_idx_vec[pc, a, d_ax] = jkd_reg.get_group_idx(
                                        float(ev["inv_omega_v_vec"][iy, a, d_ax]),
                                        n_poles,
                                        f_band,
                                        quantize=is_graded_r,
                                    )
                pc += 1
        elif is_fl:
            pr0 = p_reg_ranges[i][0]  # type: ignore[index]
            rho_f = float(reg["rho"])
            inv_K = 1.0 / float(reg["K"])
            for iy in range(ny_r):
                p_row_node_base[pc] = pr0 + iy * deg
                p_row_s_node_base[pc] = -1
                p_row_hy[pc] = hy_r
                p_row_is_poro[pc] = False
                p_row_rho_f[pc] = 0.0  # No solid-frame inertial coupling in pure fluid
                p_row_m[pc] = rho_f
                p_row_b[pc] = 0.0
                p_row_inv_M[pc] = inv_K
                p_row_alpha_B[pc] = 0.0
                p_row_gy[pc] = gy_r[iy]
                if p_row_m_vec is not None:
                    p_row_m_vec[pc] = rho_f
                pc += 1
        else:
            sr0 = s_reg_ranges[i][0]  # type: ignore[index]
            C_r = _region_C_mat(reg, dim)
            Cv_r = _region_Cv_mat(reg)
            rho_r = float(reg["rho"])
            for iy in range(ny_r):
                s_row_node_base[sc] = sr0 + iy * deg
                s_row_p_node_base[sc] = -1
                s_row_hy[sc] = hy_r
                s_row_C[sc] = C_r[None, :, :]
                if s_row_Cv is not None and Cv_r is not None:
                    s_row_Cv[sc] = Cv_r[None, :, :]
                s_row_alpha_B[sc] = 0.0
                s_row_rho[sc] = rho_r
                s_row_gy[sc] = gy_r[iy]
                sc += 1

    # Pass 3: Boundary masks, lumped pressure mass & diagonal damping (sponge + radiation)
    grid_shape_s = (Ny_s, Nz, Nx, dim) if dim == 3 else (Ny_s, Nx, dim)
    grid_shape_p = (Ny_f, Nz, Nx) if dim == 3 else (Ny_f, Nx)
    free_s_grid = np.ones(grid_shape_s, dtype=np.float64)
    free_p_grid = np.ones(grid_shape_p, dtype=np.float64)

    # Solid BCs on exterior faces
    sb = bc_spec.solid_boundaries
    if Ny_s > 0:

        def _apply_solid_face(face: str, kind: str) -> None:
            if kind in ("free", "periodic"):
                return
            comps = (
                tuple(range(dim))
                if kind == "fixed"
                else ((0,) if kind == "roller_x" else ((1,) if kind == "roller_y" else (2,)))
            )
            for c in comps:
                if dim == 3:
                    if face == "bottom" and s_reg_ranges[0] is not None:
                        free_s_grid[0, :, :, c] = 0.0
                    elif face == "top" and s_reg_ranges[-1] is not None:
                        free_s_grid[-1, :, :, c] = 0.0
                    elif face == "left" and owns_left:
                        free_s_grid[:, :, 0, c] = 0.0
                    elif face == "right" and owns_right:
                        free_s_grid[:, :, -1, c] = 0.0
                    elif face == "back" and owns_back:
                        free_s_grid[:, 0, :, c] = 0.0
                    elif face == "front" and owns_front:
                        free_s_grid[:, -1, :, c] = 0.0
                else:
                    if face == "bottom" and s_reg_ranges[0] is not None:
                        free_s_grid[0, :, c] = 0.0
                    elif face == "top" and s_reg_ranges[-1] is not None:
                        free_s_grid[-1, :, c] = 0.0
                    elif face == "left":
                        free_s_grid[:, 0, c] = 0.0
                    elif face == "right":
                        free_s_grid[:, -1, c] = 0.0

        for face, kind in sb.items():
            _apply_solid_face(face, kind)

    # Pressure BCs (acoustic_boundaries on fluid faces, pore_boundaries on poro faces)
    ab = bc_spec.fluid_boundaries
    pb = cfg.get("pore_boundaries") or {}
    M_p_lump_grid = np.zeros(grid_shape_p, dtype=np.float64)
    D_p_diag_grid = np.zeros(grid_shape_p, dtype=np.float64)

    # Assemble lumped pressure mass & ALID pressure sponge
    wx_1d = np.zeros(Nx, dtype=np.float64)
    wx_gx_1d = np.zeros(Nx, dtype=np.float64)
    for ix in range(nx):
        for a in range(p1):
            gid = (ix * deg + a) % Nx if per_x else (ix * deg + a)
            w = hx * gll_w[a]
            wx_1d[gid] += w
            wx_gx_1d[gid] += w * gx_cell[ix, a]
    if dim == 3:
        assert gz_cell is not None
        wz_1d = np.zeros(Nz, dtype=np.float64)
        wz_gz_1d = np.zeros(Nz, dtype=np.float64)
        for iz in range(nz):
            for a in range(p1):
                gid = (iz * deg + a) % Nz if per_z else (iz * deg + a)
                w = hz * gll_w[a]
                wz_1d[gid] += w
                wz_gz_1d[gid] += w * gz_cell[iz, a]
        w_xz = wz_1d[:, None] * wx_1d[None, :]
        w_xz_g = wz_1d[:, None] * wx_gx_1d[None, :] + wz_gz_1d[:, None] * wx_1d[None, :]
    else:
        w_xz = wx_1d
        w_xz_g = wx_gx_1d

    n_th_groups = len(th_reg.groups)
    M_p_th_grid_by_grp = (
        np.zeros((n_th_groups, *grid_shape_p), dtype=np.float64) if n_th_groups > 0 else None
    )
    for ip in range(n_p_rows):
        rb = int(p_row_node_base[ip])
        hy_r = float(p_row_hy[ip])
        for a in range(p1):
            wy = hy_r * gll_w[a] * float(p_row_inv_M[ip, a])
            gy = float(p_row_gy[ip, a])
            M_p_lump_grid[rb + a] += wy * w_xz
            if bc_spec.alpha_sp > 0.0:
                D_p_diag_grid[rb + a] += bc_spec.alpha_sp * wy * (w_xz_g + gy * w_xz)
            if M_p_th_grid_by_grp is not None:
                tg = int(p_row_th_idx[ip, a])
                cth = float(p_row_c_th[ip, a])
                if tg > 0 and cth > 0.0:
                    M_p_th_grid_by_grp[tg - 1, rb + a] += (hy_r * gll_w[a] * cth) * w_xz
    M_p_th_by_grp = (
        M_p_th_grid_by_grp.reshape(n_th_groups, Ny_f * Nz * Nx)
        if M_p_th_grid_by_grp is not None
        else None
    )

    # Exterior Dirichlet & Sommerfeld radiation BCs on pressure faces (per region touching each face!)
    def _face_bc_for_region(reg: Mapping[str, Any], face: str) -> str:
        if reg.get("is_poroelastic", False):
            val = str(pb.get(face, "sealed")).strip().lower()
            return "pressure_release" if val == "open" else ("rigid" if val == "sealed" else val)
        return str(ab.get(face, "rigid")).strip().lower()

    def _face_rad_admittance_y(
        reg: Mapping[str, Any], y_vals: np.ndarray, normal: np.ndarray | None = None
    ) -> np.ndarray:
        if reg.get("is_poroelastic", False):
            if reg.get("is_graded", False):
                c_lat = np.zeros((len(y_vals), dim), dtype=np.float64)
                c_lat[:, 1] = y_vals
                ev_lat = eval_poro_params_at_coords(reg, c_lat)
                return np.asarray(1.0 / np.sqrt(ev_lat["m_biot"] * ev_lat["M"]), dtype=np.float64)
            # Poroelastic high-frequency directional pore admittance sqrt((n^T m^{-1} n) / M)
            return np.full(len(y_vals), _poro_rad_admittance(reg, normal), dtype=np.float64)
        return np.full(
            len(y_vals),
            1.0 / (float(reg["rho"]) * float(reg["c_fluid"])),
            dtype=np.float64,
        )

    axis_normals = tuple(np.eye(dim, dtype=np.float64))
    for i, (reg, ny_r, hy_r) in enumerate(zip(regions, ny_list, hy_list, strict=True)):
        pr = p_reg_ranges[i]
        if pr is None:
            continue
        pr0, pr1 = pr
        y_reg_vals = y_fluid[pr0 : pr1 + 1]
        inv_Z_y = _face_rad_admittance_y(reg, y_reg_vals, axis_normals[1])
        # Vertical outer faces (normal = ±e_y)
        if i == 0:
            bc_b = _face_bc_for_region(reg, "bottom")
            if bc_b == "pressure_release":
                free_p_grid[pr0] = 0.0
            elif bc_b == "radiation":
                D_p_diag_grid[pr0] += float(inv_Z_y[0]) * w_xz
        if i == len(regions) - 1:
            bc_t = _face_bc_for_region(reg, "top")
            if bc_t == "pressure_release":
                free_p_grid[pr1] = 0.0
            elif bc_t == "radiation":
                D_p_diag_grid[pr1] += float(inv_Z_y[-1]) * w_xz
        # Lateral faces (left/right: normal = ±e_x; back/front: normal = ±e_z)
        wy_reg = np.zeros(pr1 - pr0 + 1, dtype=np.float64)
        for iy in range(ny_r):
            for a in range(p1):
                wy_reg[iy * deg + a] += hy_r * gll_w[a]
        inv_Z_x = (
            _face_rad_admittance_y(reg, y_reg_vals, axis_normals[0])
            if reg.get("has_anisotropic_pores", False)
            else inv_Z_y
        )
        inv_Z_z = (
            _face_rad_admittance_y(reg, y_reg_vals, axis_normals[2])
            if (dim == 3 and reg.get("has_anisotropic_pores", False))
            else inv_Z_y
        )
        for face, sl_x, sl_z, owns_f in (
            ("left", 0, slice(None), owns_left),
            ("right", -1, slice(None), owns_right),
        ) + (
            (("back", slice(None), 0, owns_back), ("front", slice(None), -1, owns_front))
            if dim == 3
            else ()
        ):
            if not owns_f:
                continue
            bc_lat = _face_bc_for_region(reg, face)
            if bc_lat == "pressure_release":
                if dim == 3:
                    free_p_grid[pr0 : pr1 + 1, sl_z, sl_x] = 0.0
                else:
                    free_p_grid[pr0 : pr1 + 1, sl_x] = 0.0
            elif bc_lat == "radiation":
                if dim == 3:
                    if face in ("left", "right"):
                        D_p_diag_grid[pr0 : pr1 + 1, :, sl_x] += (inv_Z_x * wy_reg)[
                            :, None
                        ] * wz_1d[None, :]
                    else:
                        D_p_diag_grid[pr0 : pr1 + 1, sl_z, :] += (inv_Z_z * wy_reg)[
                            :, None
                        ] * wx_1d[None, :]
                else:
                    D_p_diag_grid[pr0 : pr1 + 1, sl_x] += inv_Z_x * wy_reg

    # Pass 4: Forcing vectors (traction, pore_flux, pore_pressure, acoustic_*)
    N_u_all = int(free_s_grid.size)
    N_p_all = int(free_p_grid.size)
    F_u_vec: np.ndarray | None = None
    F_p_vec: np.ndarray | None = None
    p_source_integrate = False
    pres_dir_idx: np.ndarray | None = None
    pres_dir_vals: np.ndarray | None = None

    per_x_len = float(bc_spec.plate_length) if glob_per_x else None
    per_z_len = float(bc_spec.plate_width) if (dim == 3 and glob_per_z) else None

    def _gauss_1d(
        coords_1d: np.ndarray,
        center: float,
        sigma: float,
        profile: str,
        *,
        period: float | None = None,
    ) -> np.ndarray:
        if profile == "uniform":
            return np.ones_like(coords_1d, dtype=np.float64)
        diff = coords_1d - center
        if period is not None and period > 0.0:
            diff = ((diff + 0.5 * period) % period) - 0.5 * period
        return np.asarray(np.exp(-0.5 * (diff / sigma) ** 2), dtype=np.float64)

    def _spatial_2d_xz(profile: str) -> np.ndarray:
        if dim == 2:
            return _gauss_1d(x_coords, src_spec.source_x, src_spec.sigma, profile, period=per_x_len)
        assert z_coords is not None
        if profile == "uniform":
            return np.ones((Nz, Nx), dtype=np.float64)
        if profile == "line_z":
            return np.broadcast_to(
                _gauss_1d(
                    x_coords, src_spec.source_x, src_spec.sigma, "gaussian", period=per_x_len
                )[None, :],
                (Nz, Nx),
            ).copy()
        if profile == "piston":
            dx = x_coords[None, :] - src_spec.source_x
            if per_x_len is not None and per_x_len > 0.0:
                dx = ((dx + 0.5 * per_x_len) % per_x_len) - 0.5 * per_x_len
            dz = z_coords[:, None] - src_spec.source_z
            if per_z_len is not None and per_z_len > 0.0:
                dz = ((dz + 0.5 * per_z_len) % per_z_len) - 0.5 * per_z_len
            return np.asarray((dx * dx + dz * dz) <= src_spec.piston_radius**2, dtype=np.float64)
        gx = _gauss_1d(x_coords, src_spec.source_x, src_spec.sigma, "gaussian", period=per_x_len)
        gz = _gauss_1d(z_coords, src_spec.source_z, src_spec.sigma, "gaussian", period=per_z_len)
        return np.asarray(gz[:, None] * gx[None, :], dtype=np.float64)

    def _lateral_2d_profile(
        y_vals: np.ndarray,
        h_coords: np.ndarray,
        h_center: float,
        h_period: float | None,
        profile: str,
        *,
        h_is_z: bool,
    ) -> np.ndarray:
        """Evaluate 2D ``(Ny_r, Nh)`` face profile on a 3D lateral (left/right or back/front) face."""
        if profile == "uniform":
            return np.ones((len(y_vals), len(h_coords)), dtype=np.float64)
        if profile == "piston":
            dy = y_vals[:, None] - src_spec.load_y
            dh = h_coords[None, :] - h_center
            if h_period is not None and h_period > 0.0:
                dh = ((dh + 0.5 * h_period) % h_period) - 0.5 * h_period
            return np.asarray((dy * dy + dh * dh) <= src_spec.piston_radius**2, dtype=np.float64)
        gy_p = _gauss_1d(y_vals, src_spec.load_y, src_spec.sigma, "gaussian")
        if profile == "line_z" and h_is_z:
            gh_p = np.ones_like(h_coords, dtype=np.float64)
        else:
            gh_p = _gauss_1d(h_coords, h_center, src_spec.sigma, "gaussian", period=h_period)
        return np.asarray(gy_p[:, None] * gh_p[None, :], dtype=np.float64)

    def _find_row_near(
        y_arr: np.ndarray,
        y_target: float,
        reg_name: str | None,
        ranges: list[tuple[int, int] | None],
    ) -> int:
        best_idx = -1
        best_d = float("inf")
        for i, r in enumerate(regions):
            rng = ranges[i]
            if rng is None:
                continue
            if reg_name is not None and str(r["name"]) != reg_name:
                continue
            r0, r1 = rng
            sub = y_arr[r0 : r1 + 1]
            k = int(np.argmin(np.abs(sub - y_target)))
            d = float(abs(sub[k] - y_target))
            if d < best_d:
                best_d = d
                best_idx = r0 + k
        if best_idx < 0:
            raise ValueError(f"Could not locate source row near y={y_target:g}")
        return best_idx

    kind = src_spec.kind
    face = src_spec.face
    if kind == "traction":
        F_grid = np.zeros(grid_shape_s, dtype=np.float64)
        dvec = src_spec.direction
        if face in ("top", "bottom", "interface"):
            s_row = _find_row_near(y_solid, src_spec.load_y, src_spec.region_name, s_reg_ranges)
            prof = _spatial_2d_xz(src_spec.profile)
            w_prof = prof * w_xz
            for c in range(dim):
                if dvec[c] != 0.0:
                    F_grid[s_row, ..., c] += dvec[c] * w_prof
        elif face in ("left", "right"):
            if (face == "left" and owns_left) or (face == "right" and owns_right):
                ix_f = 0 if face == "left" else Nx - 1
                for i, (r, ny_r, hy_r) in enumerate(zip(regions, ny_list, hy_list, strict=True)):
                    sr = s_reg_ranges[i]
                    if sr is None:
                        continue
                    if src_spec.region_name is not None and str(r["name"]) != src_spec.region_name:
                        continue
                    wy_r = np.zeros(sr[1] - sr[0] + 1, dtype=np.float64)
                    for iy in range(ny_r):
                        for a in range(p1):
                            wy_r[iy * deg + a] += hy_r * gll_w[a]
                    if dim == 3:
                        assert z_coords is not None
                        prof_yz = _lateral_2d_profile(
                            y_solid[sr[0] : sr[1] + 1],
                            z_coords,
                            src_spec.source_z,
                            per_z_len,
                            src_spec.profile,
                            h_is_z=True,
                        )
                        w_yz = prof_yz * (wy_r[:, None] * wz_1d[None, :])
                        for c in range(dim):
                            if dvec[c] != 0.0:
                                F_grid[sr[0] : sr[1] + 1, :, ix_f, c] += dvec[c] * w_yz
                    else:
                        gy_p = _gauss_1d(
                            y_solid[sr[0] : sr[1] + 1],
                            src_spec.load_y,
                            src_spec.sigma,
                            src_spec.profile,
                        )
                        for c in range(dim):
                            if dvec[c] != 0.0:
                                F_grid[sr[0] : sr[1] + 1, ix_f, c] += dvec[c] * wy_r * gy_p
        elif dim == 3 and face in ("back", "front"):
            if (face == "back" and owns_back) or (face == "front" and owns_front):
                iz_f = 0 if face == "back" else Nz - 1
                for i, (r, ny_r, hy_r) in enumerate(zip(regions, ny_list, hy_list, strict=True)):
                    sr = s_reg_ranges[i]
                    if sr is None:
                        continue
                    if src_spec.region_name is not None and str(r["name"]) != src_spec.region_name:
                        continue
                    wy_r = np.zeros(sr[1] - sr[0] + 1, dtype=np.float64)
                    for iy in range(ny_r):
                        for a in range(p1):
                            wy_r[iy * deg + a] += hy_r * gll_w[a]
                    prof_yx = _lateral_2d_profile(
                        y_solid[sr[0] : sr[1] + 1],
                        x_coords,
                        src_spec.source_x,
                        per_x_len,
                        src_spec.profile,
                        h_is_z=False,
                    )
                    w_yx = prof_yx * (wy_r[:, None] * wx_1d[None, :])
                    for c in range(dim):
                        if dvec[c] != 0.0:
                            F_grid[sr[0] : sr[1] + 1, iz_f, :, c] += dvec[c] * w_yx
        F_u_vec = (F_grid * free_s_grid).ravel()
    elif kind in ("pore_flux", "acoustic_normal_acceleration"):
        F_pg = np.zeros(grid_shape_p, dtype=np.float64)
        p_source_integrate = kind == "acoustic_normal_acceleration"
        if face in ("top", "bottom", "interface"):
            p_row = _find_row_near(y_fluid, src_spec.load_y, src_spec.region_name, p_reg_ranges)
            F_pg[p_row] += _spatial_2d_xz(src_spec.profile) * w_xz
        elif face in ("left", "right"):
            if (face == "left" and owns_left) or (face == "right" and owns_right):
                ix_f = 0 if face == "left" else Nx - 1
                for i, (r, ny_r, hy_r) in enumerate(zip(regions, ny_list, hy_list, strict=True)):
                    pr = p_reg_ranges[i]
                    if pr is None:
                        continue
                    if src_spec.region_name is not None and str(r["name"]) != src_spec.region_name:
                        continue
                    wy_r = np.zeros(pr[1] - pr[0] + 1, dtype=np.float64)
                    for iy in range(ny_r):
                        for a in range(p1):
                            wy_r[iy * deg + a] += hy_r * gll_w[a]
                    if dim == 3:
                        assert z_coords is not None
                        prof_yz = _lateral_2d_profile(
                            y_fluid[pr[0] : pr[1] + 1],
                            z_coords,
                            src_spec.source_z,
                            per_z_len,
                            src_spec.profile,
                            h_is_z=True,
                        )
                        F_pg[pr[0] : pr[1] + 1, :, ix_f] += prof_yz * (
                            wy_r[:, None] * wz_1d[None, :]
                        )
                    else:
                        gy_p = _gauss_1d(
                            y_fluid[pr[0] : pr[1] + 1],
                            src_spec.load_y,
                            src_spec.sigma,
                            src_spec.profile,
                        )
                        F_pg[pr[0] : pr[1] + 1, ix_f] += wy_r * gy_p
        elif dim == 3 and face in ("back", "front"):
            if (face == "back" and owns_back) or (face == "front" and owns_front):
                iz_f = 0 if face == "back" else Nz - 1
                for i, (r, ny_r, hy_r) in enumerate(zip(regions, ny_list, hy_list, strict=True)):
                    pr = p_reg_ranges[i]
                    if pr is None:
                        continue
                    if src_spec.region_name is not None and str(r["name"]) != src_spec.region_name:
                        continue
                    wy_r = np.zeros(pr[1] - pr[0] + 1, dtype=np.float64)
                    for iy in range(ny_r):
                        for a in range(p1):
                            wy_r[iy * deg + a] += hy_r * gll_w[a]
                    prof_yx = _lateral_2d_profile(
                        y_fluid[pr[0] : pr[1] + 1],
                        x_coords,
                        src_spec.source_x,
                        per_x_len,
                        src_spec.profile,
                        h_is_z=False,
                    )
                    F_pg[pr[0] : pr[1] + 1, iz_f, :] += prof_yx * (wy_r[:, None] * wx_1d[None, :])
        F_p_vec = (F_pg * free_p_grid).ravel()
    elif kind in ("pore_pressure", "acoustic_pressure"):
        # Essential Dirichlet pressure drive p(x, t) = A * prof(x) * g(t) on boundary face
        p_dir_grid = np.zeros(grid_shape_p, dtype=np.float64)
        dir_mask = np.zeros(grid_shape_p, dtype=bool)
        if face in ("top", "bottom"):
            p_row = _find_row_near(y_fluid, src_spec.load_y, src_spec.region_name, p_reg_ranges)
            p_dir_grid[p_row] = _spatial_2d_xz(src_spec.profile)
            dir_mask[p_row] = True
        elif face in ("left", "right"):
            if (face == "left" and owns_left) or (face == "right" and owns_right):
                ix_f = 0 if face == "left" else Nx - 1
                for i, r in enumerate(regions):
                    pr = p_reg_ranges[i]
                    if pr is None:
                        continue
                    if src_spec.region_name is not None and str(r["name"]) != src_spec.region_name:
                        continue
                    if dim == 3:
                        assert z_coords is not None
                        p_dir_grid[pr[0] : pr[1] + 1, :, ix_f] = _lateral_2d_profile(
                            y_fluid[pr[0] : pr[1] + 1],
                            z_coords,
                            src_spec.source_z,
                            per_z_len,
                            src_spec.profile,
                            h_is_z=True,
                        )
                        dir_mask[pr[0] : pr[1] + 1, :, ix_f] = True
                    else:
                        gy_p = _gauss_1d(
                            y_fluid[pr[0] : pr[1] + 1],
                            src_spec.load_y,
                            src_spec.sigma,
                            src_spec.profile,
                        )
                        p_dir_grid[pr[0] : pr[1] + 1, ix_f] = gy_p
                        dir_mask[pr[0] : pr[1] + 1, ix_f] = True
        elif dim == 3 and face in ("back", "front"):
            if (face == "back" and owns_back) or (face == "front" and owns_front):
                iz_f = 0 if face == "back" else Nz - 1
                for i, r in enumerate(regions):
                    pr = p_reg_ranges[i]
                    if pr is None:
                        continue
                    if src_spec.region_name is not None and str(r["name"]) != src_spec.region_name:
                        continue
                    p_dir_grid[pr[0] : pr[1] + 1, iz_f, :] = _lateral_2d_profile(
                        y_fluid[pr[0] : pr[1] + 1],
                        x_coords,
                        src_spec.source_x,
                        per_x_len,
                        src_spec.profile,
                        h_is_z=False,
                    )
                    dir_mask[pr[0] : pr[1] + 1, iz_f, :] = True
        free_p_grid[dir_mask] = 0.0
        pres_dir_idx = np.flatnonzero(dir_mask.ravel()).astype(np.int64)
        pres_dir_vals = p_dir_grid.ravel()[pres_dir_idx]
    elif kind in ("acoustic_volume", "pore_volume"):
        F_pg = np.zeros(grid_shape_p, dtype=np.float64)
        p_source_integrate = kind == "acoustic_volume"
        target_name = src_spec.region_name
        vol_scale = (
            1.0 / ((2.0 * math.pi * src_spec.sigma * src_spec.sigma) ** (0.5 * dim))
            if (
                kind == "acoustic_volume"
                and src_spec.profile == "gaussian"
                and src_spec.sigma > 0.0
            )
            else 1.0
        )
        for i, (r, ny_r, hy_r) in enumerate(zip(regions, ny_list, hy_list, strict=True)):
            pr = p_reg_ranges[i]
            if pr is None or (target_name is not None and str(r["name"]) != target_name):
                continue
            if kind == "acoustic_volume" and not bool(r.get("is_acoustic", False)):
                continue
            if kind == "pore_volume" and not bool(r.get("is_poroelastic", False)):
                continue
            wy_r = np.zeros(pr[1] - pr[0] + 1, dtype=np.float64)
            for iy in range(ny_r):
                for a in range(p1):
                    wy_r[iy * deg + a] += hy_r * gll_w[a]
            gy_p = _gauss_1d(
                y_fluid[pr[0] : pr[1] + 1], src_spec.load_y, src_spec.sigma, src_spec.profile
            )
            if dim == 3:
                F_pg[pr[0] : pr[1] + 1] += (
                    vol_scale
                    * (wy_r * gy_p)[:, None, None]
                    * (_spatial_2d_xz(src_spec.profile) * w_xz)[None, :, :]
                )
            else:
                F_pg[pr[0] : pr[1] + 1] += (
                    vol_scale
                    * (wy_r * gy_p)[:, None]
                    * (_spatial_2d_xz(src_spec.profile) * w_xz)[None, :]
                )
        F_p_vec = (F_pg * free_p_grid).ravel()
    else:
        raise ConfigError(f"Unsupported poroelastic source_kind {kind!r}")

    # Pass 5: Exact sparse sensor interpolation operators
    S_u, S_p, S_q_pts, sensor_phi, sensor_is_poro = _build_structured_sensors(
        sens_spec=sens_spec,
        regions=regions,
        s_reg_ranges=s_reg_ranges,
        p_reg_ranges=p_reg_ranges,
        ny_list=ny_list,
        hy_list=hy_list,
        nx=nx,
        nz=nz,
        hx=hx,
        hz=hz,
        Nx=Nx,
        Nz=Nz,
        Ny_s=Ny_s,
        Ny_f=Ny_f,
        deg=deg,
        dim=dim,
        per_x=per_x,
        per_z=per_z,
        p_row_node_base=p_row_node_base,
        x_origin=ex0 * hx,
        z_origin=ez0 * hz,
        decomp=decomp,
    )

    free_s_mask = free_s_grid.ravel()
    free_p_mask = free_p_grid.ravel()
    free_s_idx = np.flatnonzero(free_s_mask > 0.5).astype(np.int64)
    free_p_idx = np.flatnonzero(free_p_mask > 0.5).astype(np.int64)

    mf_data = PoroStructuredMFData(
        dim=dim,
        degree=deg,
        nx=nx,
        nz=nz,
        hx=hx,
        hz=hz,
        periodic_x=per_x,
        periodic_z=per_z,
        Nx=Nx,
        Nz=Nz,
        Ny_s=Ny_s,
        Ny_f=Ny_f,
        gll_nodes=gll_nodes,
        gll_weights=gll_w,
        gll_D1=gll_D1,
        s_row_node_base=s_row_node_base,
        s_row_p_node_base=s_row_p_node_base,
        s_row_hy=s_row_hy,
        s_row_C=s_row_C,
        s_row_Cv=s_row_Cv,
        s_row_alpha_B=s_row_alpha_B,
        s_row_rho=s_row_rho,
        s_row_gy=s_row_gy,
        p_row_node_base=p_row_node_base,
        p_row_s_node_base=p_row_s_node_base,
        p_row_hy=p_row_hy,
        p_row_is_poro=p_row_is_poro,
        p_row_rho_f=p_row_rho_f,
        p_row_m=p_row_m,
        p_row_b=p_row_b,
        p_row_inv_M=p_row_inv_M,
        p_row_alpha_B=p_row_alpha_B,
        p_row_jkd_idx=p_row_jkd_idx,
        p_row_gy=p_row_gy,
        gx_cell=gx_cell,
        gz_cell=gz_cell,
        alpha_sp=float(bc_spec.alpha_sp),
        beta_sp=float(bc_spec.beta_sp),
        sf_interfaces=tuple(sf_interfaces),
        imp_interfaces=tuple(imp_interfaces),
        free_s_grid=free_s_grid,
        free_p_grid=free_p_grid,
        M_p_lump_grid=M_p_lump_grid,
        D_p_diag_grid=D_p_diag_grid,
        M_p_th_by_grp=M_p_th_by_grp,
        p_row_m_vec=p_row_m_vec,
        p_row_b_vec=p_row_b_vec,
        p_row_jkd_idx_vec=p_row_jkd_idx_vec,
        p_row_pore_R=p_row_pore_R,
        s_row_alpha_B_voigt=s_row_alpha_B_voigt,
        p_row_alpha_B_voigt=p_row_alpha_B_voigt,
    )

    return PoroWaveModel(
        cfg=dict(cfg),
        summary=dict(summary),
        layout=layout,
        dim=dim,
        degree=deg,
        is_unstructured=False,
        n_solid_nodes=Ny_s * Nz * Nx,
        n_pressure_nodes=Ny_f * Nz * Nx,
        n_solid_all_dofs=N_u_all,
        n_solid_dofs=len(free_s_idx),
        n_fluid_all_dofs=N_p_all,
        n_fluid_dofs=len(free_p_idx),
        free_s_idx=free_s_idx,
        free_p_idx=free_p_idx,
        free_s_mask=free_s_mask,
        free_p_mask=free_p_mask,
        jkd_groups=tuple(jkd_reg.groups),
        thermal_groups=tuple(th_reg.groups),
        has_anisotropic_pores=has_aniso_pores,
        has_aniso_alpha_B=has_aniso_ab,
        has_frame_visco=has_visco,
        has_stiffness_sponge=bool(
            bc_spec.beta_sp > 0.0
            and (
                np.any(gx_cell > 0.0)
                or np.any(s_row_gy > 0.0)
                or (gz_cell is not None and np.any(gz_cell > 0.0))
            )
        ),
        Nx=Nx,
        Ny_s=Ny_s,
        Ny_f=Ny_f,
        Nz=Nz,
        x_coords=x_coords,
        y_solid=y_solid,
        y_fluid=y_fluid,
        z_coords=z_coords,
        solid_slabs=tuple(solid_slabs),
        fluid_slabs=tuple(fluid_slabs),
        periodic_x=per_x,
        periodic_z=per_z,
        mf_data=mf_data,
        F_u_vec=F_u_vec,
        F_p_vec=F_p_vec,
        p_source_integrate=p_source_integrate,
        pres_dir_idx=pres_dir_idx,
        pres_dir_vals=pres_dir_vals,
        observable=sens_spec.observable,
        sensor_coords=sens_spec.coords,
        sensor_x=sens_spec.sensor_x,
        sensor_y=sens_spec.sensor_y,
        sensor_z=sens_spec.sensor_z,
        sensor_region=dict(sens_spec.primary_region),
        sensor_regions=sens_spec.region_names,
        load_y=float(src_spec.load_y),
        S_u=S_u,
        S_p=S_p,
        S_q_pts=S_q_pts,
        sensor_phi=sensor_phi,
        sensor_is_poro=sensor_is_poro,
    )


def _build_structured_sensors(
    *,
    sens_spec: Any,
    regions: list[dict[str, Any]],
    s_reg_ranges: list[tuple[int, int] | None],
    p_reg_ranges: list[tuple[int, int] | None],
    ny_list: list[int],
    hy_list: list[float],
    nx: int,
    nz: int,
    hx: float,
    hz: float,
    Nx: int,
    Nz: int,
    Ny_s: int,
    Ny_f: int,
    deg: int,
    dim: int,
    per_x: bool,
    per_z: bool,
    p_row_node_base: np.ndarray,
    x_origin: float = 0.0,
    z_origin: float = 0.0,
    decomp: Any | None = None,
) -> tuple[
    sp.csr_matrix | None,
    sp.csr_matrix | None,
    sp.csr_matrix | None,
    np.ndarray,
    np.ndarray,
]:
    """Assemble exact Lagrange sensor interpolation matrices for all poro/elastic/fluid observables."""
    coords = np.asarray(sens_spec.coords, dtype=np.float64)
    n_s = len(coords)
    p1 = deg + 1
    N_u_all = dim * Ny_s * Nz * Nx
    N_p_all = Ny_f * Nz * Nx

    # Map region index -> start pressure-cell row for q-point indexing
    reg_p_cell_start: dict[int, int] = {}
    pc = 0
    for i, ny_r in enumerate(ny_list):
        if p_reg_ranges[i] is not None:
            reg_p_cell_start[i] = pc
            pc += ny_r
    n_p_rows = pc
    n_q_pts = n_p_rows * nz * nx * (p1**dim)

    u_rows: list[int] = []
    u_cols: list[int] = []
    u_vals: list[float] = []
    p_rows: list[int] = []
    p_cols: list[int] = []
    p_vals: list[float] = []
    q_rows: list[int] = []
    q_cols: list[int] = []
    q_vals: list[float] = []

    sensor_phi = np.ones(n_s, dtype=np.float64)
    sensor_is_poro = np.zeros(n_s, dtype=bool)

    for k in range(n_s):
        ri = int(sens_spec.region_indices[k])
        reg = regions[ri]
        is_po = bool(reg.get("is_poroelastic", False))
        sensor_is_poro[k] = is_po
        if is_po:
            if reg.get("is_graded", False):
                g = reg["graded_spec"]
                sv = float(
                    np.clip(
                        (g["coord_top"] - coords[k, g["axis_idx"]])
                        / max(g["coord_top"] - g["coord_bot"], 1e-30),
                        0.0,
                        1.0,
                    )
                )
                sensor_phi[k] = float(eval_graded_poro_at_s(reg, sv)["phi"])
            else:
                sensor_phi[k] = float(reg["phi"])

        # Horizontal local coordinates & MPI rank ownership (with periodic wrap support)
        Lx_span = nx * hx
        Lz_span = nz * hz
        tol_m = 1e-9 * max(hx, hz)
        x_glob = float(coords[k, 0])
        z_glob = float(coords[k, 2]) if dim == 3 else 0.0

        if decomp is not None:
            glob_px = bool(decomp.periodic_x)
            glob_pz = bool(decomp.periodic_z) and dim == 3
            if glob_px:
                Lx_glob = float(decomp.nx_global) * hx
                x_glob = x_glob % Lx_glob
                if abs(x_glob - Lx_glob) <= tol_m:
                    x_glob = 0.0
            if glob_pz:
                Lz_glob = float(decomp.nz_global) * hz
                z_glob = z_glob % Lz_glob
                if abs(z_glob - Lz_glob) <= tol_m:
                    z_glob = 0.0

            x_val = x_glob - x_origin
            z_val = (z_glob - z_origin) if dim == 3 else 0.0

            wrap_xp = (
                glob_px and decomp.px > 1 and decomp.rx == decomp.px - 1 and abs(x_glob) <= tol_m
            )
            x_val_q = Lx_span if wrap_xp else x_val
            on_xm = (decomp.px > 1) and (decomp.nbr_xm >= 0) and abs(x_val_q) <= tol_m
            on_xp = (decomp.px > 1) and (decomp.nbr_xp >= 0) and abs(x_val_q - Lx_span) <= tol_m
            in_x_own = (x_val >= -tol_m) and (
                (x_val < Lx_span - tol_m)
                or ((not glob_px) and decomp.rx == decomp.px - 1 and x_val <= Lx_span + tol_m)
            )
            in_x_touch = (x_val_q >= -tol_m) and (x_val_q <= Lx_span + tol_m)

            wrap_zp = (
                glob_pz and decomp.pz > 1 and decomp.rz == decomp.pz - 1 and abs(z_glob) <= tol_m
            )
            z_val_q = Lz_span if wrap_zp else z_val
            on_zm = (decomp.pz > 1) and (decomp.nbr_zm >= 0) and abs(z_val_q) <= tol_m
            on_zp = (decomp.pz > 1) and (decomp.nbr_zp >= 0) and abs(z_val_q - Lz_span) <= tol_m
            in_z_own = (z_val >= -tol_m) and (
                (z_val < Lz_span - tol_m)
                or ((not glob_pz) and decomp.rz == decomp.pz - 1 and z_val <= Lz_span + tol_m)
            )
            in_z_touch = (z_val_q >= -tol_m) and (z_val_q <= Lz_span + tol_m)

            owns_u_p = in_x_own and in_z_own
            touches_q = in_x_touch and in_z_touch
            if not owns_u_p and not touches_q:
                continue
            q_rank_scale = (0.5 if (on_xm or on_xp) else 1.0) * (0.5 if (on_zm or on_zp) else 1.0)
        else:
            x_val = x_glob - x_origin
            if per_x:
                x_val = x_val % Lx_span
                if abs(x_val - Lx_span) <= tol_m:
                    x_val = 0.0
            z_val = (z_glob - z_origin) if dim == 3 else 0.0
            if dim == 3 and per_z:
                z_val = z_val % Lz_span
                if abs(z_val - Lz_span) <= tol_m:
                    z_val = 0.0
            x_val_q = x_val
            z_val_q = z_val
            owns_u_p = True
            touches_q = True
            q_rank_scale = 1.0

        # x cell & local coordinate (u/p uses x_val; Darcy q uses x_val_q for wrapped seams)
        ix = min(max(math.floor(x_val / hx), 0), nx - 1)
        xi_x = float(np.clip((x_val - ix * hx) / hx, 0.0, 1.0))
        Lx, _ = _eval_lagrange_1d(deg, np.array([xi_x]))
        Lx = Lx[0]

        iy = int(sens_spec.y_element_local[k])
        eta_y = float(sens_spec.eta[k])
        Ly, _ = _eval_lagrange_1d(deg, np.array([eta_y]))
        Ly = Ly[0]

        if dim == 3:
            iz = min(max(math.floor(z_val / hz), 0), nz - 1)
            xi_z = float(np.clip((z_val - iz * hz) / hz, 0.0, 1.0))
            Lz, _ = _eval_lagrange_1d(deg, np.array([xi_z]))
            Lz = Lz[0]
        else:
            iz = 0
            Lz = np.array([1.0], dtype=np.float64)

        sr = s_reg_ranges[ri]
        if sr is not None and owns_u_p:
            yb = sr[0] + iy * deg
            for ay in range(p1):
                for az in range(p1 if dim == 3 else 1):
                    gz_id = (iz * deg + az) % Nz if per_z else (iz * deg + az)
                    for ax in range(p1):
                        gx_id = (ix * deg + ax) % Nx if per_x else (ix * deg + ax)
                        w = float(Ly[ay] * Lz[az] * Lx[ax])
                        if w == 0.0:
                            continue
                        nid = ((yb + ay) * Nz + gz_id) * Nx + gx_id
                        for c in range(dim):
                            u_rows.append(k * dim + c)
                            u_cols.append(nid * dim + c)
                            u_vals.append(w)

        pr = p_reg_ranges[ri]
        if pr is not None:
            if owns_u_p:
                yb_p = pr[0] + iy * deg
                for ay in range(p1):
                    for az in range(p1 if dim == 3 else 1):
                        gz_id = (iz * deg + az) % Nz if per_z else (iz * deg + az)
                        for ax in range(p1):
                            gx_id = (ix * deg + ax) % Nx if per_x else (ix * deg + ax)
                            w = float(Ly[ay] * Lz[az] * Lx[ax])
                            if w != 0.0:
                                nid = ((yb_p + ay) * Nz + gz_id) * Nx + gx_id
                                p_rows.append(k)
                                p_cols.append(nid)
                                p_vals.append(w)

            if touches_q:
                ix_q = min(max(math.floor(x_val_q / hx), 0), nx - 1)
                xi_xq = float(np.clip((x_val_q - ix_q * hx) / hx, 0.0, 1.0))
                Lx_q, _ = _eval_lagrange_1d(deg, np.array([xi_xq]))
                Lx_q = Lx_q[0]
                if dim == 3:
                    iz_q = min(max(math.floor(z_val_q / hz), 0), nz - 1)
                    xi_zq = float(np.clip((z_val_q - iz_q * hz) / hz, 0.0, 1.0))
                    Lz_q, _ = _eval_lagrange_1d(deg, np.array([xi_zq]))
                    Lz_q = Lz_q[0]
                else:
                    iz_q = 0
                    xi_zq = 0.0
                    Lz_q = np.array([1.0], dtype=np.float64)

                # Element-local Darcy velocity q: average across incident cells of the same region
                # when a sensor lies on an inter-element boundary (and across MPI seams via q_rank_scale).
                tol_b = 1e-9
                cx_list: list[tuple[int, np.ndarray]] = [(ix_q, Lx_q)]
                if xi_xq <= tol_b and (ix_q > 0 or per_x):
                    Lx_m, _ = _eval_lagrange_1d(deg, np.array([1.0]))
                    cx_list.append(((ix_q - 1) % nx, Lx_m[0]))
                elif xi_xq >= 1.0 - tol_b and (ix_q < nx - 1 or per_x):
                    Lx_p, _ = _eval_lagrange_1d(deg, np.array([0.0]))
                    cx_list.append(((ix_q + 1) % nx, Lx_p[0]))

                ny_r = ny_list[ri]
                cy_list: list[tuple[int, np.ndarray]] = [(iy, Ly)]
                if eta_y <= tol_b and iy > 0:
                    Ly_m, _ = _eval_lagrange_1d(deg, np.array([1.0]))
                    cy_list.append((iy - 1, Ly_m[0]))
                elif eta_y >= 1.0 - tol_b and iy < ny_r - 1:
                    Ly_p, _ = _eval_lagrange_1d(deg, np.array([0.0]))
                    cy_list.append((iy + 1, Ly_p[0]))

                cz_list: list[tuple[int, np.ndarray]] = [(iz_q, Lz_q)]
                if dim == 3:
                    if xi_zq <= tol_b and (iz_q > 0 or per_z):
                        Lz_m, _ = _eval_lagrange_1d(deg, np.array([1.0]))
                        cz_list.append(((iz_q - 1) % nz, Lz_m[0]))
                    elif xi_zq >= 1.0 - tol_b and (iz_q < nz - 1 or per_z):
                        Lz_p, _ = _eval_lagrange_1d(deg, np.array([0.0]))
                        cz_list.append(((iz_q + 1) % nz, Lz_p[0]))

                inv_n_inc = q_rank_scale / float(len(cx_list) * len(cy_list) * len(cz_list))
                for iy_c, Ly_c in cy_list:
                    ip_row = reg_p_cell_start[ri] + iy_c
                    for iz_c, Lz_c in cz_list:
                        for ix_c, Lx_c in cx_list:
                            cell_flat = (ip_row * nz + iz_c) * nx + ix_c
                            q_base = cell_flat * (p1**dim)
                            loc = 0
                            for ay in range(p1):
                                for az in range(p1 if dim == 3 else 1):
                                    for ax in range(p1):
                                        w = float(Ly_c[ay] * Lz_c[az] * Lx_c[ax]) * inv_n_inc
                                        if w != 0.0:
                                            q_rows.append(k)
                                            q_cols.append(q_base + loc)
                                            q_vals.append(w)
                                        loc += 1

    S_u = (
        sp.csr_matrix((u_vals, (u_rows, u_cols)), shape=(dim * n_s, N_u_all), dtype=np.float64)
        if (u_vals or decomp is not None)
        else None
    )
    S_p = (
        sp.csr_matrix((p_vals, (p_rows, p_cols)), shape=(n_s, N_p_all), dtype=np.float64)
        if (p_vals or decomp is not None)
        else None
    )
    S_q = (
        sp.csr_matrix((q_vals, (q_rows, q_cols)), shape=(n_s, n_q_pts), dtype=np.float64)
        if (q_vals or decomp is not None)
        else None
    )
    return S_u, S_p, S_q, sensor_phi, sensor_is_poro


# ---------------------------------------------------------------------------
# On-Demand Exact Sparse Operator Assembly from Structured GLL Model
# ---------------------------------------------------------------------------
def _assemble_sparse_from_structured(model: PoroWaveModel) -> PoroSparseOperators:
    """Assemble exact global sparse operators matching the structured GLL matrix-free operators."""
    mf = model.mf_data
    assert mf is not None
    dim = mf.dim
    deg = mf.degree
    p1 = deg + 1
    n_loc = p1**dim
    D1 = mf.gll_D1
    gw = mf.gll_weights
    nx, nz = mf.nx, mf.nz
    hx, hz = mf.hx, mf.hz
    Nx, Nz = mf.Nx, mf.Nz
    N_u_all = model.n_solid_all_dofs
    N_p_all = model.n_fluid_all_dofs

    # Reference local node multi-indices (ay, [az,] ax) and GLL weights / 1D derivatives
    if dim == 2:
        ay2, ax2 = np.meshgrid(np.arange(p1), np.arange(p1), indexing="ij")
        ay_f, ax_f = ay2.ravel(), ax2.ravel()
        w_loc = (gw[ay_f] * gw[ax_f]).astype(np.float64)  # (n_loc,)
        # dN_ref_x[q, b] = dL_b/dxi_x at node q (non-zero only when ay[q] == ay[b])
        dN_x = (ay_f[:, None] == ay_f[None, :]).astype(np.float64) * D1[
            ax_f[:, None], ax_f[None, :]
        ]
        dN_y = (ax_f[:, None] == ax_f[None, :]).astype(np.float64) * D1[
            ay_f[:, None], ay_f[None, :]
        ]
        dN_z = None
        az_f = np.zeros(n_loc, dtype=np.int32)
    else:
        ay3, az3, ax3 = np.meshgrid(np.arange(p1), np.arange(p1), np.arange(p1), indexing="ij")
        ay_f, az_f, ax_f = ay3.ravel(), az3.ravel(), ax3.ravel()
        w_loc = (gw[ay_f] * gw[az_f] * gw[ax_f]).astype(np.float64)
        same_yz = (ay_f[:, None] == ay_f[None, :]) & (az_f[:, None] == az_f[None, :])
        same_xz = (ax_f[:, None] == ax_f[None, :]) & (az_f[:, None] == az_f[None, :])
        same_xy = (ax_f[:, None] == ax_f[None, :]) & (ay_f[:, None] == ay_f[None, :])
        dN_x = same_yz.astype(np.float64) * D1[ax_f[:, None], ax_f[None, :]]
        dN_y = same_xz.astype(np.float64) * D1[ay_f[:, None], ay_f[None, :]]
        dN_z = same_xy.astype(np.float64) * D1[az_f[:, None], az_f[None, :]]

    # Precompute horizontal (iz, ix) -> local (gz, gx) node indices
    ix_arr = np.arange(nx, dtype=np.int64)
    gx_cells = ix_arr[:, None] * deg + ax_f[None, :]  # (nx, n_loc)
    if mf.periodic_x:
        gx_cells %= Nx
    if dim == 3:
        iz_arr = np.arange(nz, dtype=np.int64)
        gz_cells = iz_arr[:, None] * deg + az_f[None, :]  # (nz, n_loc)
        if mf.periodic_z:
            gz_cells %= Nz
    else:
        gz_cells = np.zeros((1, n_loc), dtype=np.int64)

    # 1. Assemble Solid K_u, D_u_visc, Q_alpha, M_u_lump, M_u_sp_diag (single-COO CSR build)
    M_u_lump = np.zeros(N_u_all, dtype=np.float64)
    M_u_sp_diag = np.zeros(N_u_all, dtype=np.float64)
    k_rows_l: list[np.ndarray] = []
    k_cols_l: list[np.ndarray] = []
    k_vals_l: list[np.ndarray] = []
    d_rows_l: list[np.ndarray] = []
    d_cols_l: list[np.ndarray] = []
    d_vals_l: list[np.ndarray] = []
    q_rows_l: list[np.ndarray] = []
    q_cols_l: list[np.ndarray] = []
    q_vals_l: list[np.ndarray] = []

    n_s_rows = len(mf.s_row_node_base)
    nv = 6 if dim == 3 else 3
    for ir in range(n_s_rows):
        hy = float(mf.s_row_hy[ir])
        vol_e = hx * hy * (hz if dim == 3 else 1.0)
        W_q = vol_e * w_loc  # (n_loc,)
        # Physical gradients at GLL nodes: (n_loc, n_loc)
        gx_d = dN_x / hx
        gy_d = dN_y / hy
        gz_d = (dN_z / hz) if (dim == 3 and dN_z is not None) else None

        # Strain matrix B: (n_loc, nv, dim*n_loc)
        B = np.zeros((n_loc, nv, dim * n_loc), dtype=np.float64)
        if dim == 2:
            B[:, 0, 0::2] = gx_d
            B[:, 1, 1::2] = gy_d
            B[:, 2, 0::2] = gy_d
            B[:, 2, 1::2] = gx_d
        else:
            assert gz_d is not None
            B[:, 0, 0::3] = gx_d
            B[:, 1, 1::3] = gy_d
            B[:, 2, 2::3] = gz_d
            B[:, 3, 1::3] = gz_d
            B[:, 3, 2::3] = gy_d
            B[:, 4, 0::3] = gz_d
            B[:, 4, 2::3] = gx_d
            B[:, 5, 0::3] = gy_d
            B[:, 5, 1::3] = gx_d

        C_q = mf.s_row_C[ir, ay_f]  # (n_loc, nv, nv)
        Ke_base = np.einsum("q,qia,qij,qjb->ab", W_q, B, C_q, B, optimize=True)
        has_cv_r = mf.s_row_Cv is not None and bool(np.any(mf.s_row_Cv[ir] != 0.0))
        De_visc_base = (
            np.einsum("q,qia,qij,qjb->ab", W_q, B, mf.s_row_Cv[ir, ay_f], B, optimize=True)
            if (has_cv_r and mf.s_row_Cv is not None)
            else None
        )
        ab_q = mf.s_row_alpha_B[ir, ay_f]  # (n_loc,)
        p_base = int(mf.s_row_p_node_base[ir])
        if p_base >= 0:
            if mf.s_row_alpha_B_voigt is not None:
                ab_v_q = mf.s_row_alpha_B_voigt[ir, ay_f]  # (n_loc, nv)
                b_ab = np.einsum("qi,qia->qa", ab_v_q, B)  # (n_loc, dim*n_loc)
                Qe_base = b_ab.T * W_q[None, :]
            else:
                div_u = np.zeros((n_loc, dim * n_loc), dtype=np.float64)
                div_u[:, 0::dim] = gx_d
                div_u[:, 1::dim] = gy_d
                if dim == 3 and gz_d is not None:
                    div_u[:, 2::dim] = gz_d
                Qe_base = (div_u.T) * (W_q * ab_q)[None, :]  # (dim*n_loc, n_loc)
        else:
            Qe_base = None

        s_base = int(mf.s_row_node_base[ir])
        gy_e = mf.s_row_gy[ir, ay_f]  # (n_loc,)
        rho_e = mf.s_row_rho[ir, ay_f]  # (n_loc,)
        ml_row = W_q * rho_e  # (n_loc,)

        # Build all (iz, ix) cell node indices in this vertical row
        sy_loc = (s_base + ay_f).astype(np.int64)  # (n_loc,)
        n_hz = nz * nx
        s_nodes = np.empty((n_hz, n_loc), dtype=np.int64)
        g_sp_cells = np.empty((n_hz, n_loc), dtype=np.float64)
        idx_c = 0
        for iz in range(nz):
            gz_c = gz_cells[iz]  # (n_loc,)
            gz_sp = mf.gz_cell[iz, az_f] if (dim == 3 and mf.gz_cell is not None) else 0.0
            for ix in range(nx):
                s_nodes[idx_c] = (sy_loc * Nz + gz_c) * Nx + gx_cells[ix]
                g_sp_cells[idx_c] = gy_e + mf.gx_cell[ix, ax_f] + gz_sp
                idx_c += 1

        # Accumulate lumped solid mass & mass sponge
        s_dofs = (
            s_nodes[:, :, None] * dim + np.arange(dim, dtype=np.int64)[None, None, :]
        ).reshape(n_hz, dim * n_loc)
        ml_rep = np.broadcast_to(ml_row[None, :, None], (n_hz, n_loc, dim)).reshape(
            n_hz, dim * n_loc
        )
        np.add.at(M_u_lump, s_dofs.ravel(), ml_rep.ravel())
        if mf.alpha_sp > 0.0:
            sp_rep = np.broadcast_to(
                (mf.alpha_sp * g_sp_cells * ml_row[None, :])[:, :, None], (n_hz, n_loc, dim)
            ).reshape(n_hz, dim * n_loc)
            np.add.at(M_u_sp_diag, s_dofs.ravel(), sp_rep.ravel())

        # Scatter K_u
        nd = dim * n_loc
        rr = np.repeat(s_dofs, nd, axis=1).ravel()
        cc = np.tile(s_dofs, (1, nd)).ravel()
        vv = np.broadcast_to(Ke_base[None, :, :], (n_hz, nd, nd)).ravel()
        k_rows_l.append(rr)
        k_cols_l.append(cc)
        k_vals_l.append(vv)

        # Scatter D_u_visc (Kelvin-Voigt + beta_sp * g * K_dr)
        if De_visc_base is not None or (mf.beta_sp > 0.0 and np.any(g_sp_cells > 0.0)):
            De_all = np.zeros((n_hz, nd, nd), dtype=np.float64)
            if De_visc_base is not None:
                De_all += De_visc_base[None, :, :]
            if mf.beta_sp > 0.0:
                sp_mask = np.any(g_sp_cells > 0.0, axis=1)
                if np.any(sp_mask):
                    W_sp = (mf.beta_sp * g_sp_cells[sp_mask]) * W_q[None, :]
                    De_all[sp_mask] += np.einsum(
                        "eq,qia,qij,qjb->eab", W_sp, B, C_q, B, optimize=True
                    )
            d_rows_l.append(rr)
            d_cols_l.append(cc)
            d_vals_l.append(De_all.ravel())

        # Scatter Q_alpha
        if Qe_base is not None:
            py_loc = (p_base + ay_f).astype(np.int64)
            p_nodes = np.empty((n_hz, n_loc), dtype=np.int64)
            idx_c = 0
            for iz in range(nz):
                gz_c = gz_cells[iz]
                for ix in range(nx):
                    p_nodes[idx_c] = (py_loc * Nz + gz_c) * Nx + gx_cells[ix]
                    idx_c += 1
            qr = np.repeat(s_dofs, n_loc, axis=1).ravel()
            qc = np.tile(p_nodes, (1, nd)).ravel()
            qv = np.broadcast_to(Qe_base[None, :, :], (n_hz, nd, n_loc)).ravel()
            q_rows_l.append(qr)
            q_cols_l.append(qc)
            q_vals_l.append(qv)

    K_u = (
        sp.coo_matrix(
            (np.concatenate(k_vals_l), (np.concatenate(k_rows_l), np.concatenate(k_cols_l))),
            shape=(N_u_all, N_u_all),
            dtype=np.float64,
        ).tocsr()
        if k_vals_l
        else sp.csr_matrix((N_u_all, N_u_all), dtype=np.float64)
    )
    D_u_visc = (
        sp.coo_matrix(
            (np.concatenate(d_vals_l), (np.concatenate(d_rows_l), np.concatenate(d_cols_l))),
            shape=(N_u_all, N_u_all),
            dtype=np.float64,
        ).tocsr()
        if d_vals_l
        else sp.csr_matrix((N_u_all, N_u_all), dtype=np.float64)
    )
    Q_alpha = (
        sp.coo_matrix(
            (np.concatenate(q_vals_l), (np.concatenate(q_rows_l), np.concatenate(q_cols_l))),
            shape=(N_u_all, N_p_all),
            dtype=np.float64,
        ).tocsr()
        if q_vals_l
        else sp.csr_matrix((N_u_all, N_p_all), dtype=np.float64)
    )

    # 2. Assemble Solid-Fluid Interface Coupling C_if
    C_if = sp.csr_matrix((N_u_all, N_p_all), dtype=np.float64)
    if mf.sf_interfaces:
        # Lumped boundary area weights on horizontal xz plane
        wx_1d = np.zeros(Nx, dtype=np.float64)
        for ix in range(nx):
            for a in range(p1):
                gid = (ix * deg + a) % Nx if mf.periodic_x else (ix * deg + a)
                wx_1d[gid] += hx * gw[a]
        if dim == 3:
            wz_1d = np.zeros(Nz, dtype=np.float64)
            for iz in range(nz):
                for a in range(p1):
                    gid = (iz * deg + a) % Nz if mf.periodic_z else (iz * deg + a)
                    wz_1d[gid] += hz * gw[a]
            w_area = (wz_1d[:, None] * wx_1d[None, :]).ravel()
        else:
            w_area = wx_1d
        n_plane = len(w_area)
        c_rows = []
        c_cols = []
        c_vals = []
        for s_r, p_r, sign_y in mf.sf_interfaces:
            plane_ids = np.arange(n_plane, dtype=np.int64)
            u_y_dofs = (s_r * n_plane + plane_ids) * dim + 1  # y-component of solid displacement
            p_dofs = p_r * n_plane + plane_ids
            c_rows.append(u_y_dofs)
            c_cols.append(p_dofs)
            c_vals.append(sign_y * w_area)
        C_if = sp.csr_matrix(
            (np.concatenate(c_vals), (np.concatenate(c_rows), np.concatenate(c_cols))),
            shape=(N_u_all, N_p_all),
            dtype=np.float64,
        )
    B_tot = (Q_alpha - C_if).tocsr()

    # 3. Imperfect Membrane Conductance Node Pairs
    if mf.imp_interfaces:
        wx_1d = np.zeros(Nx, dtype=np.float64)
        for ix in range(nx):
            for a in range(p1):
                gid = (ix * deg + a) % Nx if mf.periodic_x else (ix * deg + a)
                wx_1d[gid] += hx * gw[a]
        if dim == 3:
            wz_1d = np.zeros(Nz, dtype=np.float64)
            for iz in range(nz):
                for a in range(p1):
                    gid = (iz * deg + a) % Nz if mf.periodic_z else (iz * deg + a)
                    wz_1d[gid] += hz * gw[a]
            w_area = (wz_1d[:, None] * wx_1d[None, :]).ravel()
        else:
            w_area = wx_1d
        n_plane = len(w_area)
        plane_ids = np.arange(n_plane, dtype=np.int64)
        ia_list, ib_list, wk_list = [], [], []
        for pa_r, pb_r, ks in mf.imp_interfaces:
            ia_list.append(pa_r * n_plane + plane_ids)
            ib_list.append(pb_r * n_plane + plane_ids)
            wk_list.append(ks * w_area)
        imp_idx_a = np.concatenate(ia_list)
        imp_idx_b = np.concatenate(ib_list)
        imp_w_kappa = np.concatenate(wk_list)
    else:
        imp_idx_a = np.empty(0, dtype=np.int64)
        imp_idx_b = np.empty(0, dtype=np.int64)
        imp_w_kappa = np.empty(0, dtype=np.float64)

    # 4. Element-local pressure gradient operators G_p and Darcy point arrays
    n_p_rows = len(mf.p_row_node_base)
    n_p_cells = n_p_rows * nz * nx
    n_q_pts = n_p_cells * n_loc
    q_vol = np.empty(n_q_pts, dtype=np.float64)
    q_s_node = np.full(n_q_pts, -1, dtype=np.int64)
    q_p_node = np.empty(n_q_pts, dtype=np.int64)
    q_rho_f = np.empty(n_q_pts, dtype=np.float64)
    q_m = np.empty(n_q_pts, dtype=np.float64)
    q_b = np.empty(n_q_pts, dtype=np.float64)
    q_alpha_sp = np.empty(n_q_pts, dtype=np.float64)
    q_jkd_idx = np.empty(n_q_pts, dtype=np.int32)
    has_ap = mf.p_row_m_vec is not None
    q_m_vec = np.empty((n_q_pts, dim), dtype=np.float64) if has_ap else None
    q_b_vec = np.empty((n_q_pts, dim), dtype=np.float64) if has_ap else None
    q_jkd_idx_vec = np.empty((n_q_pts, dim), dtype=np.int32) if has_ap else None
    q_pore_R = np.empty((n_q_pts, dim, dim), dtype=np.float64) if has_ap else None

    gp_rows: list[list[np.ndarray]] = [[] for _ in range(dim)]
    gp_cols: list[list[np.ndarray]] = [[] for _ in range(dim)]
    gp_vals: list[list[np.ndarray]] = [[] for _ in range(dim)]

    # Nonzero local patterns of dN_x, dN_y [, dN_z]
    nz_x_r, nz_x_c = np.nonzero(dN_x)
    nz_y_r, nz_y_c = np.nonzero(dN_y)
    nz_z_r, nz_z_c = (
        np.nonzero(dN_z)
        if (dim == 3 and dN_z is not None)
        else (np.empty(0, int), np.empty(0, int))
    )

    cell_idx = 0
    for ip in range(n_p_rows):
        hy = float(mf.p_row_hy[ip])
        vol_e = hx * hy * (hz if dim == 3 else 1.0)
        W_q = vol_e * w_loc
        p_base = int(mf.p_row_node_base[ip])
        s_base = int(mf.p_row_s_node_base[ip])
        py_loc = (p_base + ay_f).astype(np.int64)
        sy_p_loc: np.ndarray | None = (s_base + ay_f).astype(np.int64) if s_base >= 0 else None

        rf_e = mf.p_row_rho_f[ip, ay_f]
        m_e = mf.p_row_m[ip, ay_f]
        b_e = mf.p_row_b[ip, ay_f]
        jkd_e = mf.p_row_jkd_idx[ip, ay_f]
        gy_e = mf.p_row_gy[ip, ay_f]

        val_x = (dN_x[nz_x_r, nz_x_c] / hx).astype(np.float64)
        val_y = (dN_y[nz_y_r, nz_y_c] / hy).astype(np.float64)
        val_z = (
            (dN_z[nz_z_r, nz_z_c] / hz).astype(np.float64)
            if (dim == 3 and dN_z is not None)
            else None
        )

        n_hz = nz * nx
        p_nodes_row = np.empty((n_hz, n_loc), dtype=np.int64)
        s_nodes_row = np.full((n_hz, n_loc), -1, dtype=np.int64)
        sp_row = np.empty((n_hz, n_loc), dtype=np.float64)
        k_hz = 0
        for iz in range(nz):
            gz_c = gz_cells[iz]
            gz_sp = mf.gz_cell[iz, az_f] if (dim == 3 and mf.gz_cell is not None) else 0.0
            for ix in range(nx):
                p_nodes_row[k_hz] = (py_loc * Nz + gz_c) * Nx + gx_cells[ix]
                if sy_p_loc is not None:
                    s_nodes_row[k_hz] = (sy_p_loc * Nz + gz_c) * Nx + gx_cells[ix]
                sp_row[k_hz] = mf.alpha_sp * (gy_e + mf.gx_cell[ix, ax_f] + gz_sp)
                k_hz += 1

        pt0 = cell_idx * n_loc
        pt1 = (cell_idx + n_hz) * n_loc
        q_vol[pt0:pt1] = np.tile(W_q, n_hz)
        q_p_node[pt0:pt1] = p_nodes_row.ravel()
        q_s_node[pt0:pt1] = s_nodes_row.ravel()
        q_rho_f[pt0:pt1] = np.tile(rf_e, n_hz)
        q_m[pt0:pt1] = np.tile(m_e, n_hz)
        q_b[pt0:pt1] = np.tile(b_e, n_hz)
        q_alpha_sp[pt0:pt1] = sp_row.ravel()
        q_jkd_idx[pt0:pt1] = np.tile(jkd_e, n_hz)
        if (
            q_m_vec is not None
            and q_b_vec is not None
            and q_jkd_idx_vec is not None
            and q_pore_R is not None
            and mf.p_row_m_vec is not None
            and mf.p_row_b_vec is not None
            and mf.p_row_jkd_idx_vec is not None
            and mf.p_row_pore_R is not None
        ):
            q_m_vec[pt0:pt1] = np.tile(mf.p_row_m_vec[ip, ay_f], (n_hz, 1))
            q_b_vec[pt0:pt1] = np.tile(mf.p_row_b_vec[ip, ay_f], (n_hz, 1))
            q_jkd_idx_vec[pt0:pt1] = np.tile(mf.p_row_jkd_idx_vec[ip, ay_f], (n_hz, 1))
            q_pore_R[pt0:pt1] = mf.p_row_pore_R[ip][None, :, :]

        # Vectorized G_p COO entries for all n_hz cells in this row
        base_pts = (np.arange(cell_idx, cell_idx + n_hz, dtype=np.int64) * n_loc)[:, None]
        gp_rows[0].append((base_pts + nz_x_r[None, :]).ravel())
        gp_cols[0].append(p_nodes_row[:, nz_x_c].ravel())
        gp_vals[0].append(np.tile(val_x, n_hz))

        gp_rows[1].append((base_pts + nz_y_r[None, :]).ravel())
        gp_cols[1].append(p_nodes_row[:, nz_y_c].ravel())
        gp_vals[1].append(np.tile(val_y, n_hz))

        if dim == 3 and val_z is not None:
            gp_rows[2].append((base_pts + nz_z_r[None, :]).ravel())
            gp_cols[2].append(p_nodes_row[:, nz_z_c].ravel())
            gp_vals[2].append(np.tile(val_z, n_hz))

        cell_idx += n_hz

    G_p = tuple(
        sp.csr_matrix(
            (np.concatenate(gp_vals[d]), (np.concatenate(gp_rows[d]), np.concatenate(gp_cols[d]))),
            shape=(n_q_pts, N_p_all),
            dtype=np.float64,
        )
        if gp_vals[d]
        else sp.csr_matrix((n_q_pts, N_p_all), dtype=np.float64)
        for d in range(dim)
    )

    return PoroSparseOperators(
        K_u=K_u,
        D_u_visc=D_u_visc,
        B_tot=B_tot,
        G_p=G_p,
        M_u_lump=M_u_lump,
        M_u_sp_diag=M_u_sp_diag,
        M_p_lump=mf.M_p_lump_grid.ravel().copy(),
        D_p_diag=mf.D_p_diag_grid.ravel().copy(),
        q_vol=q_vol,
        q_s_node=q_s_node,
        q_p_node=q_p_node,
        q_rho_f=q_rho_f,
        q_m=q_m,
        q_b=q_b,
        q_alpha_sp=q_alpha_sp,
        q_jkd_idx=q_jkd_idx,
        imp_idx_a=imp_idx_a,
        imp_idx_b=imp_idx_b,
        imp_w_kappa=imp_w_kappa,
        M_p_th_by_grp=(mf.M_p_th_by_grp.copy() if mf.M_p_th_by_grp is not None else None),
        q_m_vec=q_m_vec,
        q_b_vec=q_b_vec,
        q_jkd_idx_vec=q_jkd_idx_vec,
        q_pore_R=q_pore_R,
    )


# ---------------------------------------------------------------------------
# Unstructured 2D / 3D Builder (Tri3/6/7, Quad4/9, Tet4/10/15, Hex8/27/64/125)
# ---------------------------------------------------------------------------
def _nodal_ref_coords_and_dN(cell_type: str, dim: int) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Return reference coordinates ``(n_loc, dim)`` and shape gradients ``dN_ref`` at element nodes."""
    if dim == 2:
        from wavesimfem._unstructured.elements_2d import eval_reference_basis

        ref_map_2d: dict[str, np.ndarray] = {
            "tri3": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            "tri6": np.array(
                [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]]
            ),
            "tri7": np.array(
                [
                    [0.0, 0.0],
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [0.5, 0.0],
                    [0.5, 0.5],
                    [0.0, 0.5],
                    [1.0 / 3.0, 1.0 / 3.0],
                ]
            ),
            "quad4": np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]),
            "quad9": np.array(
                [
                    [-1.0, -1.0],
                    [1.0, -1.0],
                    [1.0, 1.0],
                    [-1.0, 1.0],
                    [0.0, -1.0],
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [-1.0, 0.0],
                    [0.0, 0.0],
                ]
            ),
        }
        pts = ref_map_2d[cell_type]
        _, dN_xi, dN_eta = eval_reference_basis(cell_type, pts[:, 0], pts[:, 1])
        return pts, (dN_xi, dN_eta)

    from wavesimfem._unstructured.elements_3d import eval_reference_basis_3d

    ref_map_3d: dict[str, np.ndarray] = {
        "tet4": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        "tet10": np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.5, 0.0, 0.0],
                [0.5, 0.5, 0.0],
                [0.0, 0.5, 0.0],
                [0.0, 0.0, 0.5],
                [0.0, 0.5, 0.5],
                [0.5, 0.0, 0.5],
            ]
        ),
        "tet15": np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.5, 0.0, 0.0],
                [0.5, 0.5, 0.0],
                [0.0, 0.5, 0.0],
                [0.0, 0.0, 0.5],
                [0.0, 0.5, 0.5],
                [0.5, 0.0, 0.5],
                [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                [0.0, 1.0 / 3.0, 1.0 / 3.0],
                [1.0 / 3.0, 0.0, 1.0 / 3.0],
                [1.0 / 3.0, 1.0 / 3.0, 0.0],
                [0.25, 0.25, 0.25],
            ]
        ),
        "hex8": np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
            ],
            dtype=np.float64,
        ),
        "hex27": np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
                [0, -1, -1],
                [-1, 0, -1],
                [-1, -1, 0],
                [1, 0, -1],
                [1, -1, 0],
                [0, 1, -1],
                [1, 1, 0],
                [-1, 1, 0],
                [0, -1, 1],
                [-1, 0, 1],
                [1, 0, 1],
                [0, 1, 1],
                [0, 0, -1],
                [0, -1, 0],
                [-1, 0, 0],
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
                [0, 0, 0],
            ],
            dtype=np.float64,
        ),
    }
    if cell_type in ("hex64", "hex125"):
        from wavesimfem.matrix_free._uhex.mesh import HEX_TENSOR_TO_GMSH

        deg_h = 3 if cell_type == "hex64" else 4
        p1_h = deg_h + 1
        gn, _, D1_01 = _gll_1d(deg_h)
        gn_m11 = 2.0 * gn - 1.0
        D1_m11 = 0.5 * D1_01  # d/d(xi in [-1, 1]) = 0.5 * d/d(u in [0, 1])
        # Tensor index: t = iz * p1^2 + iy * p1 + ix (x fastest, z slowest)
        iz_g, iy_g, ix_g = np.meshgrid(
            np.arange(p1_h), np.arange(p1_h), np.arange(p1_h), indexing="ij"
        )
        iz_f, iy_f, ix_f = iz_g.ravel(), iy_g.ravel(), ix_g.ravel()
        pts_tensor = np.column_stack([gn_m11[ix_f], gn_m11[iy_f], gn_m11[iz_f]])
        same_yz = (iy_f[:, None] == iy_f[None, :]) & (iz_f[:, None] == iz_f[None, :])
        same_xz = (ix_f[:, None] == ix_f[None, :]) & (iz_f[:, None] == iz_f[None, :])
        same_xy = (ix_f[:, None] == ix_f[None, :]) & (iy_f[:, None] == iy_f[None, :])
        dxi_t = same_yz.astype(np.float64) * D1_m11[ix_f[:, None], ix_f[None, :]]
        deta_t = same_xz.astype(np.float64) * D1_m11[iy_f[:, None], iy_f[None, :]]
        dzeta_t = same_xy.astype(np.float64) * D1_m11[iz_f[:, None], iz_f[None, :]]
        t2g = np.asarray(HEX_TENSOR_TO_GMSH[deg_h], dtype=np.int64)
        g2t = np.argsort(t2g)
        pts = np.ascontiguousarray(pts_tensor[g2t], dtype=np.float64)
        idx_2d = np.ix_(g2t, g2t)
        return (
            pts,
            (
                np.ascontiguousarray(dxi_t[idx_2d], dtype=np.float64),
                np.ascontiguousarray(deta_t[idx_2d], dtype=np.float64),
                np.ascontiguousarray(dzeta_t[idx_2d], dtype=np.float64),
            ),
        )

    pts = ref_map_3d[cell_type]
    _, dN_xi, dN_eta, dN_zeta = eval_reference_basis_3d(cell_type, pts[:, 0], pts[:, 1], pts[:, 2])
    return pts, (dN_xi, dN_eta, dN_zeta)


def _discover_region_pair_facets(
    mesh: Any,
    cells_a: np.ndarray,
    cells_b: np.ndarray,
    dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find shared facets between ``cells_a`` and ``cells_b``: ``(facet_nodes, cell_a, cell_b)``."""
    if dim == 2:
        from wavesimfem._unstructured.elements_2d import _cell_local_edges

        loc_facets = _cell_local_edges(mesh.cell_type)
        n_corner_f = 2
    else:
        from wavesimfem._unstructured.elements_3d import _cell_local_faces_3d

        loc_facets = _cell_local_faces_3d(mesh.cell_type)
        n_corner_f = 3 if mesh.cell_type.startswith("tet") else 4

    map_a: dict[tuple[int, ...], tuple[int, np.ndarray]] = {}
    for ci in cells_a:
        c_nodes = mesh.cells[ci]
        for lf in loc_facets:
            fn = c_nodes[list(lf)]
            key = tuple(sorted(int(v) for v in fn[:n_corner_f]))
            map_a[key] = (int(ci), fn)

    f_nodes_list: list[np.ndarray] = []
    ca_list: list[int] = []
    cb_list: list[int] = []
    for ci in cells_b:
        c_nodes = mesh.cells[ci]
        for lf in loc_facets:
            fn = c_nodes[list(lf)]
            key = tuple(sorted(int(v) for v in fn[:n_corner_f]))
            hit = map_a.get(key)
            if hit is not None:
                f_nodes_list.append(hit[1])
                ca_list.append(hit[0])
                cb_list.append(int(ci))
    if not f_nodes_list:
        return (
            np.empty((0, len(loc_facets[0])), dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )
    return (
        np.asarray(f_nodes_list, dtype=np.int64),
        np.asarray(ca_list, dtype=np.int64),
        np.asarray(cb_list, dtype=np.int64),
    )


def _lumped_facet_weights(bquad: Any, meas: np.ndarray, cell_type: str, dim: int) -> np.ndarray:
    """Return strictly positive nodal boundary weights ``(F, n_fn)`` on curved/flat facets.

    On 3D ``tet10`` meshes, boundary facets are ``tri6`` where the linear integral
    ``int N_corner dGamma`` vanishes on flat faces and turns negative on curved faces;
    uses strictly positive HRZ boundary mass lumping there (and as a fallback whenever
    severe curvature would make linear row-sum weights non-positive).
    """
    w_q = meas * bquad.w[None, :]  # (F, Q)
    if dim == 3 and cell_type == "tet10":
        area = np.sum(w_q, axis=1)
        m_diag = np.einsum("fq,qa->fa", w_q, bquad.N * bquad.N)
        return np.asarray(m_diag * (area / np.sum(m_diag, axis=1))[:, None], dtype=np.float64)
    w_nod = np.asarray(np.einsum("fq,qa->fa", w_q, bquad.N), dtype=np.float64)
    bad = np.any(w_nod <= 0.0, axis=1)
    if np.any(bad):
        area_b = np.sum(w_q[bad], axis=1)
        m_diag_b = np.einsum("fq,qa->fa", w_q[bad], bquad.N * bquad.N)
        w_nod[bad] = m_diag_b * (area_b / np.sum(m_diag_b, axis=1))[:, None]
    return w_nod


def _poro_rad_admittance(reg: Mapping[str, Any], normal: np.ndarray | None = None) -> float:
    """Return high-frequency Sommerfeld radiation admittance ``sqrt((n^T m^{-1} n) / M)``.

    Reduces bit-identically to ``1 / sqrt(m_biot * M)`` for isotropic pores or ``normal=None``.
    """
    if not reg.get("is_poroelastic", False):
        return 1.0 / (float(reg["rho"]) * float(reg["c_fluid"]))
    M_val = float(reg["M"])
    if not reg.get("has_anisotropic_pores", False) or normal is None:
        return 1.0 / math.sqrt(float(reg["m_biot"]) * M_val)
    n_vec = np.asarray(normal, dtype=np.float64).ravel()
    nrm = float(np.linalg.norm(n_vec))
    if nrm <= 0.0:
        return 1.0 / math.sqrt(float(reg["m_biot"]) * M_val)
    n_hat = n_vec / nrm
    m_vec = np.asarray(reg["m_biot_vec"], dtype=np.float64)
    pore_R = np.asarray(reg.get("pore_R", np.eye(len(m_vec))), dtype=np.float64)
    n_loc = pore_R.T @ n_hat
    inv_m_eff = float(np.sum((n_loc * n_loc) / m_vec))
    return math.sqrt(inv_m_eff / M_val)


def _poro_aniso_facet_rad_weights(
    reg: Mapping[str, Any],
    bquad: Any,
    f_coords_1: np.ndarray,
    cell_cent_1: np.ndarray,
    ops: _DimOps,
    cell_type: str,
    dim: int,
) -> np.ndarray:
    """Return lumped nodal radiation weights ``(n_fn,)`` integrating ``Y(n(x))`` on one facet."""
    meas_1, norms_1 = ops.facet_measure_and_normal(bquad, f_coords_1, cell_cent_1)
    m_vec = np.asarray(reg["m_biot_vec"], dtype=np.float64)
    pore_R = np.asarray(reg.get("pore_R", np.eye(dim)), dtype=np.float64)
    n_loc = norms_1[0] @ pore_R
    inv_m_q = np.sum((n_loc * n_loc) / m_vec[None, :], axis=-1)
    Y_q = np.sqrt(inv_m_q / float(reg["M"]))
    return np.asarray(
        _lumped_facet_weights(bquad, meas_1 * Y_q[None, :], cell_type, dim)[0], dtype=np.float64
    )


def _build_unstructured_poro_model(cfg: dict[str, Any], summary: dict[str, Any]) -> PoroWaveModel:
    from wavesimfem.geometry_spec import parse_irregular_spec
    from wavesimfem.meshing import build_mesh_from_spec

    dim = int(cfg.get("dimension", 2))
    spec = parse_irregular_spec(cfg, list(summary["all_regions"]))
    mesh = build_mesh_from_spec(spec, output_dir=cfg.get("output_dir"))
    if dim == 2:
        from wavesimfem._unstructured.elements_2d import OPS_2D, _enrich_tri6_to_tri7

        if mesh.cell_type == "tri6" and spec.lumping == "cjt":
            mesh = _enrich_tri6_to_tri7(mesh)
        ops: _DimOps = OPS_2D
    else:
        from wavesimfem._unstructured.elements_3d import OPS_3D, enrich_tet10_to_tet15

        if mesh.cell_type == "tet10" and spec.lumping == "cjt":
            mesh = enrich_tet10_to_tet15(mesh)
        ops = OPS_3D

    binding = resolve_unstructured_regions(spec, mesh)
    cell_tag_to_region = dict(binding.cell_tag_to_region)
    region_tags = {str(r["name"]): tag for tag, r in cell_tag_to_region.items()}

    # Classify cells: solid-active (elastic + poro), pressure-active (poro + acoustic fluid)
    solid_cell_list: list[int] = []
    pres_cell_list: list[int] = []
    ac_cell_list: list[int] = []
    tag_to_cells: dict[int, list[int]] = {}
    for ci, tag in enumerate(mesh.cell_tags):
        t = int(tag)
        reg = cell_tag_to_region[t]
        tag_to_cells.setdefault(t, []).append(ci)
        if not reg.get("is_acoustic", False):
            solid_cell_list.append(ci)
        if reg.get("is_acoustic", False) or reg.get("is_poroelastic", False):
            pres_cell_list.append(ci)
        if reg.get("is_acoustic", False):
            ac_cell_list.append(ci)

    solid_cells = np.asarray(solid_cell_list, dtype=np.int64)
    pres_cells = np.asarray(pres_cell_list, dtype=np.int64)
    ac_cells = np.asarray(ac_cell_list, dtype=np.int64)

    n_mesh_nodes = len(mesh.nodes)
    solid_node_ids = (
        np.unique(mesh.cells[solid_cells].ravel()).astype(np.int64)
        if len(solid_cells) > 0
        else np.empty(0, dtype=np.int64)
    )
    global_to_solid = np.full(n_mesh_nodes, -1, dtype=np.int64)
    global_to_solid[solid_node_ids] = np.arange(len(solid_node_ids), dtype=np.int64)

    # Pressure node allocation with per-vertex local cell-star splitting across sealed/imperfect
    # interfaces (so 3-region open/sealed/imperfect cycles split cleanly without merging barriers).
    raw_pi = cfg.get("pore_interfaces")
    p_tags = sorted(
        t
        for t, r in cell_tag_to_region.items()
        if r.get("is_acoustic", False) or r.get("is_poroelastic", False)
    )
    open_pair_nodes: dict[tuple[int, int], set[int]] = {}
    has_split_interface = False
    imp_facet_specs: list[tuple[int, int, np.ndarray, float]] = []
    for idx_a in range(len(p_tags)):
        for idx_b in range(idx_a + 1, len(p_tags)):
            ta, tb = p_tags[idx_a], p_tags[idx_b]
            ca = np.asarray(tag_to_cells.get(ta, []), dtype=np.int64)
            cb = np.asarray(tag_to_cells.get(tb, []), dtype=np.int64)
            f_nodes, _, _ = _discover_region_pair_facets(mesh, ca, cb, dim)
            if len(f_nodes) == 0:
                continue
            ra, rb = cell_tag_to_region[ta], cell_tag_to_region[tb]
            mode_if, kappa_s = resolve_pore_interface_spec(
                raw_pi,
                str(ra["name"]),
                str(rb["name"]),
                is_poro_a=bool(ra.get("is_poroelastic")),
                is_poro_b=bool(rb.get("is_poroelastic")),
                is_fluid_a=bool(ra.get("is_acoustic")),
                is_fluid_b=bool(rb.get("is_acoustic")),
            )
            if mode_if == "open":
                open_pair_nodes[(ta, tb)] = set(int(v) for v in f_nodes.ravel())
            else:
                has_split_interface = True
                if mode_if == "imperfect" and kappa_s > 0.0:
                    imp_facet_specs.append((ta, tb, f_nodes, float(kappa_s)))

    # Map (region_tag -> {global_mesh_node: local_pressure_dof}) via per-node local open connectivity
    tag_node_to_lid: dict[int, dict[int, int]] = {t: {} for t in p_tags}
    fluid_node_ids_list: list[int] = []
    p_cell_conn = np.empty((len(pres_cells), mesh.cells.shape[1]), dtype=np.int64)
    p_cell_pos = {int(ci): pos for pos, ci in enumerate(pres_cells)}

    if not has_split_interface:
        # Fast path: all interfaces are open -> 1 pressure DOF per unique mesh node
        gn_to_lid: dict[int, int] = {}
        for t in p_tags:
            tmap = tag_node_to_lid[t]
            for ci in tag_to_cells.get(t, []):
                pos = p_cell_pos[ci]
                for j, gnode in enumerate(mesh.cells[ci]):
                    gn = int(gnode)
                    lid = gn_to_lid.get(gn)
                    if lid is None:
                        lid = len(fluid_node_ids_list)
                        gn_to_lid[gn] = lid
                        fluid_node_ids_list.append(gn)
                    tmap[gn] = lid
                    p_cell_conn[pos, j] = lid
    else:
        # Collect distinct pressure tags touching each global mesh node
        node_tags: dict[int, list[int]] = {}
        for t in p_tags:
            c_list = tag_to_cells.get(t, [])
            if not c_list:
                continue
            uniq_gn = np.unique(mesh.cells[np.asarray(c_list, dtype=np.int64)].ravel())
            for gnode in uniq_gn:
                node_tags.setdefault(int(gnode), []).append(t)

        def _loc_find(parent: dict[int, int], x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for gn, tags_at_gn in node_tags.items():
            if len(tags_at_gn) == 1:
                lid = len(fluid_node_ids_list)
                fluid_node_ids_list.append(gn)
                tag_node_to_lid[tags_at_gn[0]][gn] = lid
            else:
                # Per-vertex Union-Find merging two incident tags ONLY if they share an "open" facet at gn
                loc_parent = {t: t for t in tags_at_gn}

                for ia_t in range(len(tags_at_gn)):
                    ta = tags_at_gn[ia_t]
                    for ib_t in range(ia_t + 1, len(tags_at_gn)):
                        tb = tags_at_gn[ib_t]
                        pair_key = (ta, tb) if ta < tb else (tb, ta)
                        op_set = open_pair_nodes.get(pair_key)
                        if op_set is not None and gn in op_set:
                            loc_parent[_loc_find(loc_parent, tb)] = _loc_find(loc_parent, ta)

                root_to_lid: dict[int, int] = {}
                for t in tags_at_gn:
                    rt = _loc_find(loc_parent, t)
                    lid = root_to_lid.get(rt)
                    if lid is None:
                        lid = len(fluid_node_ids_list)
                        fluid_node_ids_list.append(gn)
                        root_to_lid[rt] = lid
                    tag_node_to_lid[t][gn] = lid

        for t in p_tags:
            tmap = tag_node_to_lid[t]
            for ci in tag_to_cells.get(t, []):
                pos = p_cell_pos[ci]
                for j, gnode in enumerate(mesh.cells[ci]):
                    p_cell_conn[pos, j] = tmap[int(gnode)]

    fluid_node_ids = np.asarray(fluid_node_ids_list, dtype=np.int64)
    n_s_nodes = len(solid_node_ids)
    n_p_nodes = len(fluid_node_ids)
    N_u_all = dim * n_s_nodes
    N_p_all = n_p_nodes

    # Sponge & quadrature rules
    sponge_eval, sponge_region_tags = build_sponge_evaluator(
        spec.sponge, mesh, region_tags, dim=dim
    )
    alpha_sp = float(cfg.get("absorb_alpha", 0.0))
    beta_sp = float(cfg.get("absorb_beta", 0.0))
    lumping = resolve_lumping(mesh.cell_type, spec.lumping, dim=dim)
    vquad = ops.volume_quad(mesh.cell_type, False)
    nquad = ops.nodal_quad(mesh.cell_type, lumping)
    bquad = ops.boundary_quad(mesh)
    _, dN_nod_ref = _nodal_ref_coords_and_dN(mesh.cell_type, dim)
    n_loc = mesh.cells.shape[1]
    nv = 6 if dim == 3 else 3

    # Assemble solid K_u, D_u_visc, Q_alpha, M_u_lump, M_u_sp_diag
    M_u_lump = np.zeros(N_u_all, dtype=np.float64)
    M_u_sp_diag = np.zeros(N_u_all, dtype=np.float64)
    M_p_lump = np.zeros(N_p_all, dtype=np.float64)
    D_p_diag = np.zeros(N_p_all, dtype=np.float64)

    k_rows_u: list[np.ndarray] = []
    k_cols_u: list[np.ndarray] = []
    k_vals_u: list[np.ndarray] = []
    d_rows_u: list[np.ndarray] = []
    d_cols_u: list[np.ndarray] = []
    d_vals_u: list[np.ndarray] = []
    q_rows_u: list[np.ndarray] = []
    q_cols_u: list[np.ndarray] = []
    q_vals_u: list[np.ndarray] = []

    jkd_reg = _JKDRegistry(float(cfg["f_center"]), cfg.get("max_frequency"))
    th_reg = _ThermalRegistry(float(cfg["f_center"]), cfg.get("max_frequency"))
    has_aniso_pores = any(
        bool(r.get("has_anisotropic_pores", False))
        for r in summary["all_regions"]
        if r.get("is_poroelastic", False)
    )
    has_aniso_ab = any(
        bool(r.get("has_aniso_alpha_B", False))
        for r in summary["all_regions"]
        if r.get("is_poroelastic", False)
    )
    has_frame_visco = any(
        r.get("Cv_mat") is not None or r.get("has_frame_visco", False)
        for r in summary["all_regions"]
        if not r.get("is_acoustic", False)
    )

    # Solid-active cells (elastic + poroelastic)
    if len(solid_cells) > 0:
        # Group by region tag for clean vectorized chunking
        for tag in sorted(
            t for t, r in cell_tag_to_region.items() if not r.get("is_acoustic", False)
        ):
            reg = cell_tag_to_region[tag]
            c_idx = np.asarray(tag_to_cells.get(tag, []), dtype=np.int64)
            if len(c_idx) == 0:
                continue
            is_po = bool(reg.get("is_poroelastic", False))
            in_sp_reg = (not sponge_region_tags) or (tag in sponge_region_tags)
            chunk = max(1, ops.solid_chunk_size(n_loc))
            for st in range(0, len(c_idx), chunk):
                sub = c_idx[st : st + chunk]
                E = len(sub)
                g_nodes = mesh.cells[sub]
                s_nodes = global_to_solid[g_nodes]
                coords_e = mesh.nodes[g_nodes]  # (E, n_loc, dim)
                detJ, grads = ops.eval_detJ_and_grads(coords_e, vquad)
                if np.any(detJ <= 0.0):
                    raise MeshError(f"Non-positive Jacobian in cell_type={mesh.cell_type!r}")
                wdet = detJ * vquad.w[None, :]  # (E, nq)
                pts_q = np.einsum("qa,ead->eqd", vquad.N, coords_e)
                g_q = sponge_eval(pts_q) if in_sp_reg else np.zeros((E, len(vquad.w)))
                B = ops.build_strain_B(grads, E, len(vquad.w), n_loc)  # (E, nq, nv, dim*n_loc)

                # Geometric lumped nodal volumes V_{e,a} > 0
                vol_nod = compute_element_lumped_mass(
                    lumping,
                    1.0,
                    None,
                    coords_e,
                    nod_quad=nquad,
                    ops=ops,
                    N_m=vquad.N,
                    wdet_m=wdet,
                    cell_type=mesh.cell_type,
                    phase_label="solid",
                )  # (E, n_loc)
                g_nod = sponge_eval(coords_e) if in_sp_reg else np.zeros((E, n_loc))

                if is_po:
                    ev_q = eval_poro_params_at_coords(reg, pts_q)
                    ev_n = eval_poro_params_at_coords(reg, coords_e)
                    C_q = ev_q["C_mat"]  # (E, nq, nv, nv)
                    Ke = np.einsum("eq,eqia,eqij,eqjb->eab", wdet, B, C_q, B, optimize=True)
                    rho_n = ev_n["rho"]  # (E, n_loc)
                    if reg.get("has_aniso_alpha_B", False):
                        ab_vq = ev_q["alpha_B_voigt"]  # (E, nq, nv)
                        b_ab = np.einsum("eqi,eqia->eqa", ab_vq, B)  # (E, nq, dim*n_loc)
                        Qe = np.einsum("eq,eqa,qb->eab", wdet, b_ab, vquad.N, optimize=True)
                    else:
                        ab_q = ev_q["alpha_B"]  # (E, nq)
                        div_u = np.zeros((E, len(vquad.w), dim * n_loc), dtype=np.float64)
                        for d in range(dim):
                            div_u[:, :, d::dim] = grads[d]
                        Qe = np.einsum("eq,eqa,qb->eab", wdet * ab_q, div_u, vquad.N, optimize=True)
                    p_nodes = np.array(
                        [p_cell_conn[p_cell_pos[int(ci)]] for ci in sub], dtype=np.int64
                    )
                    nd = dim * n_loc
                    s_dofs = (
                        s_nodes[:, :, None] * dim + np.arange(dim, dtype=np.int64)[None, None, :]
                    ).reshape(E, nd)
                    qr = np.repeat(s_dofs, n_loc, axis=1).ravel()
                    qc = np.tile(p_nodes, (1, nd)).ravel()
                    q_rows_u.append(qr)
                    q_cols_u.append(qc)
                    q_vals_u.append(Qe.ravel())
                    Cv_q = ev_q.get("Cv_mat")
                else:
                    C_r = _region_C_mat(reg, dim)
                    Ke = np.einsum("eq,eqia,ij,eqjb->eab", wdet, B, C_r, B, optimize=True)
                    rho_n = np.full((E, n_loc), float(reg["rho"]), dtype=np.float64)
                    Cv_r = _region_Cv_mat(reg)
                    Cv_q = (
                        np.broadcast_to(Cv_r, (E, len(vquad.w), nv, nv))
                        if Cv_r is not None
                        else None
                    )

                nd = dim * n_loc
                s_dofs = (
                    s_nodes[:, :, None] * dim + np.arange(dim, dtype=np.int64)[None, None, :]
                ).reshape(E, nd)
                ml_rep = np.broadcast_to((vol_nod * rho_n)[:, :, None], (E, n_loc, dim)).reshape(
                    E, nd
                )
                np.add.at(M_u_lump, s_dofs.ravel(), ml_rep.ravel())
                if alpha_sp > 0.0 and in_sp_reg:
                    sp_rep = np.broadcast_to(
                        (alpha_sp * g_nod * vol_nod * rho_n)[:, :, None], (E, n_loc, dim)
                    ).reshape(E, nd)
                    np.add.at(M_u_sp_diag, s_dofs.ravel(), sp_rep.ravel())

                rr = np.repeat(s_dofs, nd, axis=1).ravel()
                cc = np.tile(s_dofs, (1, nd)).ravel()
                k_rows_u.append(rr)
                k_cols_u.append(cc)
                k_vals_u.append(Ke.ravel())

                has_d_sub = (Cv_q is not None and bool(np.any(Cv_q != 0.0))) or (
                    beta_sp > 0.0 and bool(np.any(g_q > 0.0))
                )
                if has_d_sub:
                    De = np.zeros((E, nd, nd), dtype=np.float64)
                    if Cv_q is not None:
                        De += np.einsum("eq,eqia,eqij,eqjb->eab", wdet, B, Cv_q, B, optimize=True)
                    if beta_sp > 0.0 and np.any(g_q > 0.0):
                        if is_po:
                            De += np.einsum(
                                "eq,eqia,eqij,eqjb->eab",
                                beta_sp * g_q * wdet,
                                B,
                                C_q,
                                B,
                                optimize=True,
                            )
                        else:
                            De += np.einsum(
                                "eq,eqia,ij,eqjb->eab",
                                beta_sp * g_q * wdet,
                                B,
                                C_r,
                                B,
                                optimize=True,
                            )
                    d_rows_u.append(rr)
                    d_cols_u.append(cc)
                    d_vals_u.append(De.ravel())

    K_u = (
        sp.coo_matrix(
            (np.concatenate(k_vals_u), (np.concatenate(k_rows_u), np.concatenate(k_cols_u))),
            shape=(N_u_all, N_u_all),
            dtype=np.float64,
        ).tocsr()
        if k_vals_u
        else sp.csr_matrix((N_u_all, N_u_all), dtype=np.float64)
    )
    D_u_visc = (
        sp.coo_matrix(
            (np.concatenate(d_vals_u), (np.concatenate(d_rows_u), np.concatenate(d_cols_u))),
            shape=(N_u_all, N_u_all),
            dtype=np.float64,
        ).tocsr()
        if d_vals_u
        else sp.csr_matrix((N_u_all, N_u_all), dtype=np.float64)
    )
    Q_alpha = (
        sp.coo_matrix(
            (np.concatenate(q_vals_u), (np.concatenate(q_rows_u), np.concatenate(q_cols_u))),
            shape=(N_u_all, N_p_all),
            dtype=np.float64,
        ).tocsr()
        if q_vals_u
        else sp.csr_matrix((N_u_all, N_p_all), dtype=np.float64)
    )

    # Element-local Darcy/fluid arrays & gradient operator G_p over all pressure-active cells
    n_p_cells = len(pres_cells)
    n_q_pts = n_p_cells * n_loc
    q_vol = np.empty(n_q_pts, dtype=np.float64)
    q_s_node = np.full(n_q_pts, -1, dtype=np.int64)
    q_p_node = np.empty(n_q_pts, dtype=np.int64)
    q_rho_f = np.empty(n_q_pts, dtype=np.float64)
    q_m = np.empty(n_q_pts, dtype=np.float64)
    q_b = np.empty(n_q_pts, dtype=np.float64)
    q_alpha_sp = np.empty(n_q_pts, dtype=np.float64)
    q_jkd_idx = np.zeros(n_q_pts, dtype=np.int32)
    q_m_vec = np.empty((n_q_pts, dim), dtype=np.float64) if has_aniso_pores else None
    q_b_vec = np.empty((n_q_pts, dim), dtype=np.float64) if has_aniso_pores else None
    q_jkd_idx_vec = np.zeros((n_q_pts, dim), dtype=np.int32) if has_aniso_pores else None
    q_pore_R = (
        np.broadcast_to(np.eye(dim, dtype=np.float64), (n_q_pts, dim, dim)).copy()
        if has_aniso_pores
        else None
    )
    th_node_accum: dict[int, np.ndarray] = {}

    gp_rows_l: list[list[np.ndarray]] = [[] for _ in range(dim)]
    gp_cols_l: list[list[np.ndarray]] = [[] for _ in range(dim)]
    gp_vals_l: list[list[np.ndarray]] = [[] for _ in range(dim)]

    nod_quad_dummy = type(
        "_Q", (), {"N": np.eye(n_loc), "dN_ref": dN_nod_ref, "w": np.ones(n_loc)}
    )()
    for tag in p_tags:
        reg = cell_tag_to_region[tag]
        c_idx = np.asarray(tag_to_cells.get(tag, []), dtype=np.int64)
        if len(c_idx) == 0:
            continue
        is_po = bool(reg.get("is_poroelastic", False))
        is_graded_r = bool(reg.get("is_graded", False)) if is_po else False
        in_sp_reg = (not sponge_region_tags) or (tag in sponge_region_tags)
        n_poles = int(reg.get("jkd_poles", 0)) if is_po else 0
        n_tpoles = int(reg.get("jkd_thermal_poles", 0)) if is_po else 0
        gamma_r = float(reg.get("gamma") or 1.4) if is_po else 1.4
        f_band = reg.get("jkd_f_band") if is_po else None
        hom_jkd_u = (
            jkd_reg.get_group_idx(
                float(reg.get("inv_omega_v", 0.0)), n_poles, f_band, quantize=False
            )
            if (is_po and not is_graded_r and n_poles > 0)
            else 0
        )
        hom_th_u = (
            th_reg.get_group_idx(float(reg.get("inv_omega_t", 0.0)), n_tpoles, gamma_r, f_band)
            if (is_po and not is_graded_r and n_tpoles > 0)
            else 0
        )
        hom_jkd_vec_u = (
            np.array(
                [
                    jkd_reg.get_group_idx(
                        float(reg["inv_omega_v_vec"][d_ax]), n_poles, f_band, quantize=False
                    )
                    for d_ax in range(dim)
                ],
                dtype=np.int32,
            )
            if (is_po and not is_graded_r and n_poles > 0 and q_jkd_idx_vec is not None)
            else None
        )
        chunk = max(1, ops.fluid_chunk_size(n_loc))
        for st in range(0, len(c_idx), chunk):
            sub = c_idx[st : st + chunk]
            E = len(sub)
            pos_arr = np.array([p_cell_pos[int(ci)] for ci in sub], dtype=np.int64)
            g_nodes = mesh.cells[sub]
            p_nodes = p_cell_conn[pos_arr]
            coords_e = mesh.nodes[g_nodes]
            detJ_v, _ = ops.eval_detJ_and_grads(coords_e, vquad)
            if np.any(detJ_v <= 0.0):
                raise MeshError(f"Non-positive Jacobian in cell_type={mesh.cell_type!r}")
            wdet_v = detJ_v * vquad.w[None, :]
            vol_nod = compute_element_lumped_mass(
                lumping,
                1.0,
                None,
                coords_e,
                nod_quad=nquad,
                ops=ops,
                N_m=vquad.N,
                wdet_m=wdet_v,
                cell_type=mesh.cell_type,
                phase_label="fluid",
            )  # (E, n_loc)
            g_nod = sponge_eval(coords_e) if in_sp_reg else np.zeros((E, n_loc))

            # Physical gradients at element nodes: grads_nod[d] has shape (E, n_loc, n_loc)
            _, grads_nod = ops.eval_detJ_and_grads(coords_e, nod_quad_dummy)

            if is_po:
                ev_n = eval_poro_params_at_coords(reg, coords_e)
                inv_M_n = 1.0 / ev_n["M"]
                rf_n = ev_n["rho_f"]
                m_n = ev_n["m_biot"]
                b_n = ev_n["Rf"]
                s_nodes_e = global_to_solid[g_nodes]
                if n_poles > 0 and not is_graded_r:
                    jkd_n = np.full((E, n_loc), hom_jkd_u, dtype=np.int32)
                else:
                    jkd_n = np.zeros((E, n_loc), dtype=np.int32)
                    if n_poles > 0:
                        iwv = ev_n["inv_omega_v"]
                        for e_i in range(E):
                            for a in range(n_loc):
                                jkd_n[e_i, a] = jkd_reg.get_group_idx(
                                    float(iwv[e_i, a]), n_poles, f_band, quantize=True
                                )
                if n_tpoles > 0:
                    cth_n = ev_n["c_th"]
                    if not is_graded_r:
                        if hom_th_u > 0 and float(reg.get("c_th", 0.0)) > 0.0:
                            arr_tg = th_node_accum.get(hom_th_u)
                            if arr_tg is None:
                                arr_tg = np.zeros(N_p_all, dtype=np.float64)
                                th_node_accum[hom_th_u] = arr_tg
                            np.add.at(arr_tg, p_nodes.ravel(), (vol_nod * cth_n).ravel())
                    else:
                        iwt_n = ev_n["inv_omega_t"]
                        for e_i in range(E):
                            for a in range(n_loc):
                                if cth_n[e_i, a] > 0.0 and iwt_n[e_i, a] > 0.0:
                                    tg = th_reg.get_group_idx(
                                        float(iwt_n[e_i, a]),
                                        n_tpoles,
                                        gamma_r,
                                        f_band,
                                        quantize=True,
                                    )
                                    if tg > 0:
                                        arr_tg = th_node_accum.get(tg)
                                        if arr_tg is None:
                                            arr_tg = np.zeros(N_p_all, dtype=np.float64)
                                            th_node_accum[tg] = arr_tg
                                        arr_tg[p_nodes[e_i, a]] += float(
                                            vol_nod[e_i, a] * cth_n[e_i, a]
                                        )
                if (
                    q_m_vec is not None
                    and q_b_vec is not None
                    and q_jkd_idx_vec is not None
                    and q_pore_R is not None
                ):
                    m_vn = ev_n["m_biot_vec"]
                    b_vn = ev_n["Rf_vec"]
                    R_vn = ev_n["pore_R"]
                    if hom_jkd_vec_u is not None:
                        jkd_vn = np.broadcast_to(hom_jkd_vec_u, (E, n_loc, dim)).copy()
                    else:
                        jkd_vn = np.zeros((E, n_loc, dim), dtype=np.int32)
                        if n_poles > 0:
                            iwv_v = ev_n["inv_omega_v_vec"]
                            for e_i in range(E):
                                for a in range(n_loc):
                                    for d_ax in range(dim):
                                        jkd_vn[e_i, a, d_ax] = jkd_reg.get_group_idx(
                                            float(iwv_v[e_i, a, d_ax]),
                                            n_poles,
                                            f_band,
                                            quantize=is_graded_r,
                                        )
            else:
                inv_M_n = np.full((E, n_loc), 1.0 / float(reg["K"]), dtype=np.float64)
                rf_n = np.zeros((E, n_loc), dtype=np.float64)
                m_n = np.full((E, n_loc), float(reg["rho"]), dtype=np.float64)
                b_n = np.zeros((E, n_loc), dtype=np.float64)
                s_nodes_e = np.full((E, n_loc), -1, dtype=np.int64)
                jkd_n = np.zeros((E, n_loc), dtype=np.int32)
                if q_m_vec is not None:
                    m_vn = np.full((E, n_loc, dim), float(reg["rho"]), dtype=np.float64)
                    b_vn = np.zeros((E, n_loc, dim), dtype=np.float64)
                    R_vn = np.broadcast_to(np.eye(dim, dtype=np.float64), (E, n_loc, dim, dim))
                    jkd_vn = np.zeros((E, n_loc, dim), dtype=np.int32)

            np.add.at(M_p_lump, p_nodes.ravel(), (vol_nod * inv_M_n).ravel())
            if alpha_sp > 0.0 and in_sp_reg:
                np.add.at(D_p_diag, p_nodes.ravel(), (alpha_sp * g_nod * vol_nod * inv_M_n).ravel())

            pt_idx = (pos_arr[:, None] * n_loc + np.arange(n_loc, dtype=np.int64)[None, :]).ravel()
            q_vol[pt_idx] = vol_nod.ravel()
            q_p_node[pt_idx] = p_nodes.ravel()
            q_s_node[pt_idx] = s_nodes_e.ravel()
            q_rho_f[pt_idx] = rf_n.ravel()
            q_m[pt_idx] = m_n.ravel()
            q_b[pt_idx] = b_n.ravel()
            q_alpha_sp[pt_idx] = (alpha_sp * g_nod).ravel()
            q_jkd_idx[pt_idx] = jkd_n.ravel()
            if (
                q_m_vec is not None
                and q_b_vec is not None
                and q_jkd_idx_vec is not None
                and q_pore_R is not None
            ):
                q_m_vec[pt_idx] = m_vn.reshape(-1, dim)
                q_b_vec[pt_idx] = b_vn.reshape(-1, dim)
                q_jkd_idx_vec[pt_idx] = jkd_vn.reshape(-1, dim)
                q_pore_R[pt_idx] = R_vn.reshape(-1, dim, dim)

            base_pts = (pos_arr * n_loc)[:, None, None] + np.arange(n_loc, dtype=np.int64)[
                None, :, None
            ]
            rr_g = np.broadcast_to(base_pts, (E, n_loc, n_loc)).ravel()
            cc_g = np.broadcast_to(p_nodes[:, None, :], (E, n_loc, n_loc)).ravel()
            for d in range(dim):
                gp_rows_l[d].append(rr_g)
                gp_cols_l[d].append(cc_g)
                gp_vals_l[d].append(grads_nod[d].ravel())

    G_p = tuple(
        sp.csr_matrix(
            (
                np.concatenate(gp_vals_l[d]),
                (np.concatenate(gp_rows_l[d]), np.concatenate(gp_cols_l[d])),
            ),
            shape=(n_q_pts, N_p_all),
            dtype=np.float64,
        )
        if gp_vals_l[d]
        else sp.csr_matrix((n_q_pts, N_p_all), dtype=np.float64)
        for d in range(dim)
    )

    # Solid <-> Acoustic Fluid curved interface coupling C_if
    C_if = sp.csr_matrix((N_u_all, N_p_all), dtype=np.float64)
    if len(solid_cells) > 0 and len(ac_cells) > 0:
        is_s_mask = np.zeros(len(mesh.cells), dtype=bool)
        is_s_mask[solid_cells] = True
        is_ac_mask = np.zeros(len(mesh.cells), dtype=bool)
        is_ac_mask[ac_cells] = True
        if_facets, if_s_cells = ops.discover_fluid_solid_facets(mesh, is_s_mask, is_ac_mask)
        if len(if_facets) > 0:
            # Find adjacent acoustic fluid cell for each interface facet to map onto its pressure component
            if_f_cells = ops.facet_adjacent_cells(mesh, if_facets, ac_cells)
            f_coords = mesh.nodes[if_facets]  # (n_if, n_fn, dim)
            s_centroids = np.mean(mesh.nodes[mesh.cells[if_s_cells]], axis=1)
            meas, normals = ops.facet_measure_and_normal(bquad, f_coords, s_centroids)
            # normals point OUTWARD from solid cell into fluid cell
            w_f = meas * bquad.w[None, :]  # (n_if, nqf)
            c_rows, c_cols, c_vals = [], [], []
            n_fn = if_facets.shape[1]
            for fi in range(len(if_facets)):
                f_map = tag_node_to_lid[int(mesh.cell_tags[if_f_cells[fi]])]
                s_loc_n = global_to_solid[if_facets[fi]]
                p_loc_n = np.array([f_map[int(gn)] for gn in if_facets[fi]], dtype=np.int64)
                # Ce[a, d, b] = int (N_a * n_d) N_b dGamma
                Ce = np.einsum(
                    "q,qa,qd,qb->adb", w_f[fi], bquad.N, normals[fi], bquad.N, optimize=True
                )
                for a in range(n_fn):
                    for d in range(dim):
                        for b in range(n_fn):
                            val = float(Ce[a, d, b])
                            if val != 0.0:
                                c_rows.append(int(s_loc_n[a]) * dim + d)
                                c_cols.append(int(p_loc_n[b]))
                                c_vals.append(val)
            if c_vals:
                C_if = sp.csr_matrix(
                    (c_vals, (c_rows, c_cols)), shape=(N_u_all, N_p_all), dtype=np.float64
                )
    B_tot = (Q_alpha - C_if).tocsr()

    # Imperfect membrane node pairs on unstructured interfaces (strictly positive facet weights;
    # skips triple-junction vertices where both sides are forced equal via open neighbors).
    if imp_facet_specs:
        pair_accum: dict[tuple[int, int], float] = {}
        for ta, tb, f_nodes, ks in imp_facet_specs:
            map_a = tag_node_to_lid[ta]
            map_b = tag_node_to_lid[tb]
            meas = ops.facet_measure(bquad, mesh.nodes[f_nodes])
            w_nod = _lumped_facet_weights(bquad, meas, mesh.cell_type, dim)
            for fi in range(len(f_nodes)):
                for a, gn in enumerate(f_nodes[fi]):
                    la, lb = map_a[int(gn)], map_b[int(gn)]
                    if la == lb:
                        continue
                    key = (la, lb) if la < lb else (lb, la)
                    pair_accum[key] = pair_accum.get(key, 0.0) + ks * float(w_nod[fi, a])
        imp_idx_a = np.array([k[0] for k in pair_accum], dtype=np.int64)
        imp_idx_b = np.array([k[1] for k in pair_accum], dtype=np.int64)
        imp_w_kappa = np.array(list(pair_accum.values()), dtype=np.float64)
    else:
        imp_idx_a = np.empty(0, dtype=np.int64)
        imp_idx_b = np.empty(0, dtype=np.int64)
        imp_w_kappa = np.empty(0, dtype=np.float64)

    # Boundary conditions (solid_boundaries, acoustic_boundaries, pore_boundaries)
    free_s_mask = np.ones(N_u_all, dtype=np.float64)
    free_p_mask = np.ones(N_p_all, dtype=np.float64)
    # Apply solid Dirichlet BCs
    for bnd in spec.solid_boundaries:
        if bnd.kind == "free":
            continue
        f_idx = mesh.facet_indices(bnd.physical_group)
        if len(f_idx) == 0:
            continue
        bnodes = np.unique(mesh.facets[f_idx].ravel())
        snodes = global_to_solid[bnodes]
        snodes = snodes[snodes >= 0]
        comps = (
            tuple(range(dim))
            if bnd.kind == "fixed"
            else ((0,) if bnd.kind == "roller_x" else ((1,) if bnd.kind == "roller_y" else (2,)))
        )
        for c in comps:
            free_s_mask[snodes * dim + c] = 0.0

    # Apply pressure BCs per adjacent phase (acoustic_boundaries -> acoustic, pore_boundaries -> poro)
    ab_map: dict[str, str] = {bnd.physical_group: bnd.kind for bnd in spec.fluid_boundaries}
    pb_map: dict[str, str] = {}
    for grp, raw_pkind in (cfg.get("pore_boundaries") or {}).items():
        pkind = str(raw_pkind).strip().lower()
        if pkind == "open":
            pb_map[str(grp)] = "pressure_release"
        elif pkind == "sealed":
            pb_map[str(grp)] = "rigid"
        elif pkind in ("radiation", "pressure_release", "rigid"):
            pb_map[str(grp)] = pkind
        else:
            raise ConfigError(
                f"Unknown unstructured pore boundary kind {raw_pkind!r} on group {grp!r}; "
                "choose 'open', 'sealed', or 'radiation'"
            )

    for pg_name in dict.fromkeys([*ab_map.keys(), *pb_map.keys()]):
        ab_k = ab_map.get(pg_name, "rigid")
        pb_k = pb_map.get(pg_name, "rigid")
        if ab_k == "rigid" and pb_k == "rigid":
            continue
        f_idx = mesh.facet_indices(pg_name)
        if len(f_idx) == 0:
            continue
        f_nodes = mesh.facets[f_idx]
        adj = ops.facet_adjacent_cells(mesh, f_nodes, pres_cells)
        w_nod_rad: np.ndarray | None = None
        if ab_k == "radiation" or pb_k == "radiation":
            meas = ops.facet_measure(bquad, mesh.nodes[f_nodes])
            w_nod_rad = _lumped_facet_weights(bquad, meas, mesh.cell_type, dim)
        for fi in range(len(f_nodes)):
            ci = int(adj[fi])
            if ci < 0:
                continue
            t = int(mesh.cell_tags[ci])
            reg = cell_tag_to_region[t]
            bkind = pb_k if reg.get("is_poroelastic", False) else ab_k
            if bkind == "rigid":
                continue
            nmap = tag_node_to_lid[t]
            if bkind == "pressure_release":
                for gn in f_nodes[fi]:
                    lid = nmap.get(int(gn))
                    if lid is not None:
                        free_p_mask[lid] = 0.0
            elif bkind == "radiation":
                assert w_nod_rad is not None
                if reg.get("is_poroelastic", False) and reg.get("is_graded", False):
                    ev_f = eval_poro_params_at_coords(reg, mesh.nodes[f_nodes[fi]])
                    inv_Z_f = 1.0 / np.sqrt(ev_f["m_biot"] * ev_f["M"])
                    for a, gn in enumerate(f_nodes[fi]):
                        lid = nmap.get(int(gn))
                        if lid is not None:
                            D_p_diag[lid] += float(inv_Z_f[a]) * float(w_nod_rad[fi, a])
                elif reg.get("is_poroelastic", False) and reg.get("has_anisotropic_pores", False):
                    cell_cent_1 = np.mean(mesh.nodes[mesh.cells[ci : ci + 1]], axis=1)
                    w_rad_fi = _poro_aniso_facet_rad_weights(
                        reg,
                        bquad,
                        mesh.nodes[f_nodes[fi : fi + 1]],
                        cell_cent_1,
                        ops,
                        mesh.cell_type,
                        dim,
                    )
                    for a, gn in enumerate(f_nodes[fi]):
                        lid = nmap.get(int(gn))
                        if lid is not None:
                            D_p_diag[lid] += float(w_rad_fi[a])
                else:
                    inv_Z = _poro_rad_admittance(reg)
                    for a, gn in enumerate(f_nodes[fi]):
                        lid = nmap.get(int(gn))
                        if lid is not None:
                            D_p_diag[lid] += inv_Z * float(w_nod_rad[fi, a])

    # Source forcing on unstructured meshes
    kind = str(cfg.get("source_kind", "traction")).strip().lower()
    F_u_vec: np.ndarray | None = None
    F_p_vec: np.ndarray | None = None
    p_source_integrate = False
    pres_dir_idx: np.ndarray | None = None
    pres_dir_vals: np.ndarray | None = None

    src_pg = ops.source_boundary_group(cfg)
    src_facet_idx: np.ndarray | None = None
    if kind in (
        "traction",
        "pore_flux",
        "pore_pressure",
        "acoustic_normal_acceleration",
        "acoustic_pressure",
    ):
        src_facet_idx = mesh.facet_indices(src_pg)
        if len(src_facet_idx) == 0:
            raise MeshError(f"Source boundary Physical Group {src_pg!r} has no facets")
    src_facets_arr = mesh.facets[src_facet_idx] if src_facet_idx is not None else None
    src_info = ops.resolve_source(cfg, mesh, src_facets_arr)
    center = np.asarray(src_info["source_center"], dtype=np.float64)
    load_y = float(center[1])
    profile = str(cfg.get("spatial_profile", "gaussian")).strip().lower()
    ew = cfg.get("excitation_width")
    sigma = float(ew) / 3.0 if ew is not None else max(mesh.quality.h_max, 1e-6)
    d_raw = np.array(
        [float(cfg.get("source_fx", 0.0)), float(cfg.get("source_fy", 1.0))]
        + ([float(cfg.get("source_fz", 0.0))] if dim == 3 else []),
        dtype=np.float64,
    )
    d_nrm = float(np.linalg.norm(d_raw))
    src_direction = d_raw / d_nrm if d_nrm > 0.0 else np.zeros(dim, dtype=np.float64)

    def _eval_src_weight(pts: np.ndarray) -> np.ndarray:
        if profile == "uniform":
            return np.ones(pts.shape[:-1], dtype=np.float64)
        d2 = np.sum((pts - center) ** 2, axis=-1)
        if profile == "piston":
            r = float(cfg["piston_radius"])
            return np.asarray(d2 <= r * r, dtype=np.float64)
        return np.asarray(np.exp(-0.5 * d2 / (sigma * sigma)), dtype=np.float64)

    if kind == "traction":
        assert src_facets_arr is not None
        f_nodes = src_facets_arr
        adj_s = ops.facet_adjacent_cells(mesh, f_nodes, solid_cells)
        valid_s = adj_s >= 0
        if not np.any(valid_s):
            raise MeshError(
                f"Traction source boundary Physical Group {src_pg!r} has no adjacent solid/poroelastic cells"
            )
        f_nodes = f_nodes[valid_s]
        adj_s = adj_s[valid_s]
        f_coords = mesh.nodes[f_nodes]
        s_cent = np.mean(mesh.nodes[mesh.cells[adj_s]], axis=1)
        meas, normals = ops.facet_measure_and_normal(bquad, f_coords, s_cent)
        pts_q = np.einsum("qa,fad->fqd", bquad.N, f_coords)
        w_q = meas * bquad.w[None, :] * _eval_src_weight(pts_q)
        orient = str(cfg.get("source_orientation", "global")).strip().lower()
        F_u = np.zeros(N_u_all, dtype=np.float64)
        if orient == "global":
            t_vec = np.broadcast_to(src_direction[None, None, :], normals.shape)
        elif orient == "normal":
            t_vec = normals
        elif orient == "inward_normal":
            t_vec = -normals
        elif orient == "tangent":
            if dim != 2:
                raise ConfigError(
                    f"source_orientation={orient!r} is only supported in 2D, got dim={dim}"
                )
            t_vec = np.stack([-normals[..., 1], normals[..., 0]], axis=-1)
        else:
            raise ConfigError(
                f"Unknown source_orientation {orient!r}; choose 'global', 'normal', 'inward_normal', or 'tangent'"
            )
        fe = np.einsum("fq,qa,fqd->fad", w_q, bquad.N, t_vec, optimize=True)
        for fi in range(len(f_nodes)):
            sn = global_to_solid[f_nodes[fi]]
            for a in range(f_nodes.shape[1]):
                sa = int(sn[a])
                if sa < 0:
                    continue
                for d in range(dim):
                    F_u[sa * dim + d] += float(fe[fi, a, d])
        F_u_vec = F_u * free_s_mask
    elif kind == "body_force":
        src_reg = cfg.get("source_region")
        c_src = np.array(
            [
                ci
                for ci in solid_cells
                if src_reg is None
                or str(cell_tag_to_region[int(mesh.cell_tags[ci])]["name"]) == src_reg
            ],
            dtype=np.int64,
        )
        if len(c_src) == 0:
            raise MeshError("body_force found no solid/poroelastic cells")
        F_u = np.zeros(N_u_all, dtype=np.float64)
        dvec = src_direction
        g_nodes = mesh.cells[c_src]
        coords_e = mesh.nodes[g_nodes]
        detJ, _ = ops.eval_detJ_and_grads(coords_e, vquad)
        pts_q = np.einsum("qa,ead->eqd", vquad.N, coords_e)
        w_raw = _eval_src_weight(pts_q)
        wdet = detJ * vquad.w[None, :]
        norm_val = float(np.sum(wdet * w_raw))
        scale = 1.0 / norm_val if norm_val > 0.0 else 1.0
        fe = np.einsum("eq,qa->ea", wdet * w_raw * scale, vquad.N)
        sn = global_to_solid[g_nodes]
        for d in range(dim):
            if dvec[d] != 0.0:
                np.add.at(F_u, sn.ravel() * dim + d, (fe * dvec[d]).ravel())
        F_u_vec = F_u * free_s_mask
    elif kind in ("pore_flux", "acoustic_normal_acceleration"):
        p_source_integrate = kind == "acoustic_normal_acceleration"
        assert src_facets_arr is not None
        f_nodes = src_facets_arr
        adj_p = ops.facet_adjacent_cells(mesh, f_nodes, pres_cells)
        if not np.any(adj_p >= 0):
            raise MeshError(
                f"Source boundary Physical Group {src_pg!r} has no adjacent fluid/poroelastic cells "
                f"for source_kind={kind!r}"
            )
        f_coords = mesh.nodes[f_nodes]
        meas = ops.facet_measure(bquad, f_coords)
        pts_q = np.einsum("qa,fad->fqd", bquad.N, f_coords)
        fe = np.einsum("fq,qa->fa", meas * bquad.w[None, :] * _eval_src_weight(pts_q), bquad.N)
        F_p = np.zeros(N_p_all, dtype=np.float64)
        for fi in range(len(f_nodes)):
            ci = int(adj_p[fi])
            if ci < 0:
                continue
            nmap = tag_node_to_lid[int(mesh.cell_tags[ci])]
            for a, gn in enumerate(f_nodes[fi]):
                lid = nmap.get(int(gn))
                if lid is not None:
                    F_p[lid] += float(fe[fi, a])
        F_p_vec = F_p * free_p_mask
    elif kind in ("pore_pressure", "acoustic_pressure"):
        assert src_facets_arr is not None
        f_nodes = src_facets_arr
        adj_p = ops.facet_adjacent_cells(mesh, f_nodes, pres_cells)
        if not np.any(adj_p >= 0):
            raise MeshError(
                f"Source boundary Physical Group {src_pg!r} has no adjacent fluid/poroelastic cells "
                f"for source_kind={kind!r}"
            )
        dir_vals: dict[int, float] = {}
        for fi in range(len(f_nodes)):
            ci = int(adj_p[fi])
            if ci < 0:
                continue
            nmap = tag_node_to_lid[int(mesh.cell_tags[ci])]
            for gn in f_nodes[fi]:
                lid = nmap.get(int(gn))
                if lid is not None:
                    free_p_mask[lid] = 0.0
                    dir_vals[lid] = float(_eval_src_weight(mesh.nodes[int(gn) : int(gn) + 1])[0])
        pres_dir_idx = np.array(sorted(dir_vals), dtype=np.int64)
        pres_dir_vals = np.array([dir_vals[i] for i in pres_dir_idx], dtype=np.float64)
    elif kind in ("acoustic_volume", "pore_volume"):
        p_source_integrate = kind == "acoustic_volume"
        src_reg = cfg.get("source_region")
        if kind == "pore_volume":
            pool = [
                ci
                for ci in pres_cells
                if cell_tag_to_region[int(mesh.cell_tags[ci])].get("is_poroelastic", False)
            ]
        else:
            pool = list(ac_cells)
        c_src = np.array(
            [
                ci
                for ci in pool
                if src_reg is None
                or str(cell_tag_to_region[int(mesh.cell_tags[ci])]["name"]) == src_reg
            ],
            dtype=np.int64,
        )
        if len(c_src) == 0:
            raise MeshError(f"{kind} found no target cells")
        g_nodes = mesh.cells[c_src]
        coords_e = mesh.nodes[g_nodes]
        detJ, _ = ops.eval_detJ_and_grads(coords_e, vquad)
        pts_q = np.einsum("qa,ead->eqd", vquad.N, coords_e)
        wdet = detJ * vquad.w[None, :]
        w_raw = _eval_src_weight(pts_q)
        if kind == "acoustic_volume" and profile == "gaussian" and sigma > 0.0:
            scale = 1.0 / ((2.0 * math.pi * sigma * sigma) ** (0.5 * dim))
        else:
            scale = 1.0
        fe = np.einsum("eq,qa->ea", wdet * w_raw * scale, vquad.N)
        F_p = np.zeros(N_p_all, dtype=np.float64)
        for idx_e, ci in enumerate(c_src):
            pn = p_cell_conn[p_cell_pos[int(ci)]]
            np.add.at(F_p, pn, fe[idx_e])
        F_p_vec = F_p * free_p_mask
    else:
        raise ConfigError(f"Unsupported poroelastic source_kind {kind!r}")

    # Sensors on unstructured meshes
    s_coords = np.asarray(spec.sensors.coords, dtype=np.float64)
    n_sens = len(s_coords)
    obs = spec.sensors.observable
    if obs == "auto":
        obs = "pressure" if len(solid_cells) == 0 else "displacement"
    if obs == "darcy_velocity":
        cand_cells = np.array(
            [
                ci
                for ci in pres_cells
                if cell_tag_to_region[int(mesh.cell_tags[ci])].get("is_poroelastic", False)
            ],
            dtype=np.int64,
        )
    elif obs in ("pressure", "particle_velocity"):
        cand_cells = pres_cells
    else:
        cand_cells = solid_cells
    if spec.sensors.region is not None:
        cand_cells = np.array(
            [
                ci
                for ci in cand_cells
                if str(cell_tag_to_region[int(mesh.cell_tags[ci])]["name"]) == spec.sensors.region
            ],
            dtype=np.int64,
        )
    if len(cand_cells) == 0:
        raise ConfigError(
            f"No mesh cells match sensor observable {obs!r}"
            + (f" in region {spec.sensors.region!r}" if spec.sensors.region is not None else "")
        )
    n_corners = ops.n_cell_corners(mesh.cell_type)
    centroids = np.mean(mesh.nodes[mesh.cells[cand_cells, :n_corners]], axis=1)
    cand_bboxes: tuple[tuple[np.ndarray, np.ndarray], ...] | None = None
    bbox_tol = ops.sensor_bbox_tol_factor * max(mesh.quality.h_max, 1e-12)

    def _try_cell(
        idx: int, pt: np.ndarray
    ) -> tuple[int, np.ndarray, tuple[np.ndarray, ...]] | None:
        ci = int(cand_cells[idx])
        ok, N_v, grads_v = ops.invert_point_in_cell(mesh.cell_type, mesh.nodes[mesh.cells[ci]], pt)
        return (ci, N_v, grads_v) if ok else None

    def _bbox_hits(pt: np.ndarray) -> np.ndarray:
        nonlocal cand_bboxes
        if cand_bboxes is None:
            pts_c = mesh.nodes[mesh.cells[cand_cells]]
            cand_bboxes = tuple(
                (pts_c[:, :, ax].min(axis=1), pts_c[:, :, ax].max(axis=1)) for ax in range(dim)
            )
        mask = np.ones(len(cand_cells), dtype=bool)
        for ax in range(dim):
            lo, hi = cand_bboxes[ax]
            mask &= (pt[ax] >= lo - bbox_tol) & (pt[ax] <= hi + bbox_tol)
        return np.flatnonzero(mask)

    located_pairs = locate_points_in_mesh_cells(
        centroids,
        s_coords,
        _try_cell,
        _bbox_hits,
        k_try=ops.sensor_k_try,
        dim=dim,
        phase_label="poroelastic",
    )
    located_cells = np.array([hit[0] for _, hit in located_pairs], dtype=np.int64)
    located_N = [hit[1] for _, hit in located_pairs]

    u_r, u_c, u_v = [], [], []
    p_r, p_c, p_v = [], [], []
    q_r, q_c, q_v = [], [], []
    s_reg_names: list[str] = []
    sensor_phi = np.ones(n_sens, dtype=np.float64)
    sensor_is_poro = np.zeros(n_sens, dtype=bool)
    for k in range(n_sens):
        ci = int(located_cells[k])
        N_k = located_N[k]
        reg = cell_tag_to_region[int(mesh.cell_tags[ci])]
        s_reg_names.append(str(reg["name"]))
        is_po = bool(reg.get("is_poroelastic", False))
        sensor_is_poro[k] = is_po
        if is_po:
            if reg.get("is_graded", False):
                g = reg["graded_spec"]
                sv = float(
                    np.clip(
                        (g["coord_top"] - s_coords[k, g["axis_idx"]])
                        / max(g["coord_top"] - g["coord_bot"], 1e-30),
                        0.0,
                        1.0,
                    )
                )
                sensor_phi[k] = float(eval_graded_poro_at_s(reg, sv)["phi"])
            else:
                sensor_phi[k] = float(reg["phi"])
        g_n = mesh.cells[ci]
        if not reg.get("is_acoustic", False):
            sn = global_to_solid[g_n]
            for a in range(n_loc):
                w = float(N_k[a])
                if w != 0.0:
                    for d in range(dim):
                        u_r.append(k * dim + d)
                        u_c.append(int(sn[a]) * dim + d)
                        u_v.append(w)
        if ci in p_cell_pos:
            pos = p_cell_pos[ci]
            pn = p_cell_conn[pos]
            for a in range(n_loc):
                w = float(N_k[a])
                if w != 0.0:
                    p_r.append(k)
                    p_cols_tmp = int(pn[a])
                    p_c.append(p_cols_tmp)
                    p_v.append(w)

            # Average element-local q across same-region cells sharing a sensor on an edge/face/vertex
            tag_k = int(mesh.cell_tags[ci])
            q_hits: list[tuple[int, np.ndarray]] = [(ci, N_k)]
            if float(np.min(N_k)) <= 1e-6 or float(np.max(N_k)) >= 1.0 - 1e-6:
                for cand_i in _bbox_hits(s_coords[k]):
                    c_other = int(cand_cells[int(cand_i)])
                    if c_other == ci or c_other not in p_cell_pos:
                        continue
                    if int(mesh.cell_tags[c_other]) != tag_k:
                        continue
                    ok_o, N_o, _ = ops.invert_point_in_cell(
                        mesh.cell_type, mesh.nodes[mesh.cells[c_other]], s_coords[k]
                    )
                    if ok_o:
                        q_hits.append((c_other, N_o))
            inv_nh = 1.0 / float(len(q_hits))
            for c_hit, N_hit in q_hits:
                pos_h = p_cell_pos[c_hit]
                for a in range(n_loc):
                    w = float(N_hit[a]) * inv_nh
                    if w != 0.0:
                        q_r.append(k)
                        q_c.append(pos_h * n_loc + a)
                        q_v.append(w)

    S_u = (
        sp.csr_matrix((u_v, (u_r, u_c)), shape=(dim * n_sens, N_u_all), dtype=np.float64)
        if u_v
        else None
    )
    S_p = (
        sp.csr_matrix((p_v, (p_r, p_c)), shape=(n_sens, N_p_all), dtype=np.float64) if p_v else None
    )
    S_q = (
        sp.csr_matrix((q_v, (q_r, q_c)), shape=(n_sens, n_q_pts), dtype=np.float64) if q_v else None
    )

    free_s_idx = np.flatnonzero(free_s_mask > 0.5).astype(np.int64)
    free_p_idx = np.flatnonzero(free_p_mask > 0.5).astype(np.int64)

    dur_u, mf_u, plen_u, hmin_u, hmax_u = resolve_unstructured_layout_params(cfg, mesh)
    u_layout = UnstructuredLayout(
        duration=dur_u,
        mesh_frequency=mf_u,
        plate_length=plen_u,
        h_min=hmin_u,
        h_max=hmax_u,
    )

    M_p_th_by_grp_u = (
        np.stack(
            [
                th_node_accum.get(g, np.zeros(N_p_all, dtype=np.float64))
                for g in range(1, len(th_reg.groups) + 1)
            ],
            axis=0,
        )
        if len(th_reg.groups) > 0
        else None
    )
    sparse_ops = PoroSparseOperators(
        K_u=K_u,
        D_u_visc=D_u_visc,
        B_tot=B_tot,
        G_p=G_p,
        M_u_lump=M_u_lump,
        M_u_sp_diag=M_u_sp_diag,
        M_p_lump=M_p_lump,
        D_p_diag=D_p_diag,
        q_vol=q_vol,
        q_s_node=q_s_node,
        q_p_node=q_p_node,
        q_rho_f=q_rho_f,
        q_m=q_m,
        q_b=q_b,
        q_alpha_sp=q_alpha_sp,
        q_jkd_idx=q_jkd_idx,
        imp_idx_a=imp_idx_a,
        imp_idx_b=imp_idx_b,
        imp_w_kappa=imp_w_kappa,
        M_p_th_by_grp=M_p_th_by_grp_u,
        q_m_vec=q_m_vec,
        q_b_vec=q_b_vec,
        q_jkd_idx_vec=q_jkd_idx_vec,
        q_pore_R=q_pore_R,
    )

    primary_reg = cell_tag_to_region[int(mesh.cell_tags[int(located_cells[0])])]
    return PoroWaveModel(
        cfg=dict(cfg),
        summary=dict(summary),
        layout=u_layout,
        dim=dim,
        degree=mesh.degree,
        is_unstructured=True,
        n_solid_nodes=n_s_nodes,
        n_pressure_nodes=n_p_nodes,
        n_solid_all_dofs=N_u_all,
        n_solid_dofs=len(free_s_idx),
        n_fluid_all_dofs=N_p_all,
        n_fluid_dofs=len(free_p_idx),
        free_s_idx=free_s_idx,
        free_p_idx=free_p_idx,
        free_s_mask=free_s_mask,
        free_p_mask=free_p_mask,
        jkd_groups=tuple(jkd_reg.groups),
        thermal_groups=tuple(th_reg.groups),
        has_anisotropic_pores=has_aniso_pores,
        has_aniso_alpha_B=has_aniso_ab,
        has_frame_visco=has_frame_visco,
        has_stiffness_sponge=bool(beta_sp > 0.0 and spec.sponge.kind != "none"),
        Ny_s=n_s_nodes,
        Ny_f=n_p_nodes,
        spec=spec,
        mesh=mesh,
        solid_node_ids=solid_node_ids,
        fluid_node_ids=fluid_node_ids,
        global_to_solid=global_to_solid,
        solid_cells=solid_cells,
        fluid_cells=pres_cells,
        fluid_cell_conn=p_cell_conn,
        F_u_vec=F_u_vec,
        F_p_vec=F_p_vec,
        p_source_integrate=p_source_integrate,
        pres_dir_idx=pres_dir_idx,
        pres_dir_vals=pres_dir_vals,
        observable=obs,
        sensor_coords=s_coords,
        sensor_x=s_coords[:, 0].copy(),
        sensor_y=float(np.mean(s_coords[:, 1])),
        sensor_z=s_coords[:, 2].copy() if dim == 3 else None,
        sensor_region=dict(primary_reg),
        sensor_regions=tuple(s_reg_names),
        load_y=load_y,
        S_u=S_u,
        S_p=S_p,
        S_q_pts=S_q,
        sensor_phi=sensor_phi,
        sensor_is_poro=sensor_is_poro,
        sparse_ops=sparse_ops,
    )


def build_poro_model(cfg: Mapping[str, Any], summary: Mapping[str, Any]) -> PoroWaveModel:
    """Build a 2D or 3D layered or unstructured :class:`PoroWaveModel`."""
    mesh_src = str(cfg.get("mesh_source", "layered")).strip().lower()
    if mesh_src == "layered":
        return _build_structured_poro_model(dict(cfg), dict(summary))
    return _build_unstructured_poro_model(dict(cfg), dict(summary))
