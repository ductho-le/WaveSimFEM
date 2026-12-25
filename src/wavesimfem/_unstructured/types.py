"""Core datatypes and dimension-operator protocol for unstructured 2D/3D FEM assembly."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

from wavesimfem.geometry_spec import IrregularGeometrySpec
from wavesimfem.meshing import UnstructuredMesh


@dataclass(frozen=True)
class UnstructuredLayout:
    """Lightweight layout shim compatible with :func:`~wavesimfem.materials.sampled_time_grid`."""

    duration: float
    mesh_frequency: float
    plate_length: float
    h_min: float
    h_max: float
    nx: int | None = None
    ny: int | None = None
    ny_per_region: tuple[int, ...] = ()
    h_x: float | None = None
    h_y_per_region: tuple[float, ...] = ()
    nz: int | None = None
    h_z: float | None = None


@dataclass
class UnstructuredWaveModel:
    """Unstructured 2D coupled solid-fluid wave model compatible with WaveSimFEM solvers."""

    cfg: dict[str, Any]
    summary: dict[str, Any]
    spec: IrregularGeometrySpec
    mesh: UnstructuredMesh
    layout: UnstructuredLayout

    # Active phase node mappings: global mesh node -> compact phase node index (-1 if inactive)
    solid_node_ids: np.ndarray  # (N_s_nodes,) global mesh node indices
    fluid_node_ids: np.ndarray  # (N_f_nodes,) global mesh node indices
    global_to_solid: np.ndarray  # (N_nodes,) int64
    global_to_fluid: np.ndarray  # (N_nodes,) int64

    # Free DOF indices after Dirichlet elimination
    free_s_idx: np.ndarray  # (n_solid_dofs,) indices into [0 .. dim*N_s_nodes)
    free_p_idx: np.ndarray  # (n_fluid_dofs,) indices into [0 .. N_f_nodes)
    n_solid_all_dofs: int
    n_solid_dofs: int
    n_fluid_all_dofs: int
    n_fluid_dofs: int

    # Cell phase classification
    solid_cells: np.ndarray  # (N_s_cells,) indices into mesh.cells
    fluid_cells: np.ndarray  # (N_f_cells,) indices into mesh.cells
    cell_tag_to_region: dict[int, dict[str, Any]]

    # Sensors & observable metadata
    observable: str
    sensor_coords: np.ndarray  # (N_sensors, dim)
    sensor_x: np.ndarray  # (N_sensors,)
    sensor_y: float  # representative scalar (mean y) for archive compatibility
    sensor_region: dict[str, Any]
    load_y: float
    field_layout: bool = True
    is_unstructured: bool = True
    # Resolve the selected side once for source positioning, lifting and assembly.
    source_facets: np.ndarray | None = None
    source_cells: np.ndarray | None = None
    sensor_regions: tuple[str, ...] = ()
    dim: int = 2
    sensor_z: np.ndarray | float | None = None

    @property
    def degree(self) -> int:
        return self.mesh.degree

    @property
    def ndofs_global(self) -> int:
        return self.n_solid_dofs + self.n_fluid_dofs

    @property
    def Ny_s(self) -> int:
        return len(self.solid_node_ids)

    @property
    def Ny_f(self) -> int:
        return len(self.fluid_node_ids)

    @property
    def Nx(self) -> int:
        return 1


@dataclass(frozen=True)
class _VolumeQuadRule:
    """Volume reference basis, derivatives, and quadrature weights."""

    N: np.ndarray
    dN_ref: tuple[np.ndarray, ...]
    w: np.ndarray


@dataclass(frozen=True)
class _NodalQuadRule:
    """Lumping nodal reference derivatives and weights."""

    dN_ref: tuple[np.ndarray, ...]
    w: np.ndarray


@dataclass(frozen=True)
class _BoundaryQuadRule:
    """Boundary facet basis, derivatives, quadrature weights, and local node count."""

    N: np.ndarray
    dN_ref: tuple[np.ndarray, ...]
    w: np.ndarray
    n_nodes: int


@dataclass(frozen=True)
class _SensorProjection:
    """Dimension-independent sparse sensor projection operators and Dirichlet offsets."""

    S_disp: sp.csr_matrix | None
    S_vel: sp.csr_matrix | None
    S_pres: sp.csr_matrix | None
    S_pvel: tuple[sp.csr_matrix, ...] | None
    sens_p_off: np.ndarray | None
    sens_g_offs: tuple[np.ndarray, ...] | None


@dataclass(frozen=True)
class _DimOps:
    """Dimension-specific element math hooks used by the shared unstructured assembler."""

    dim: int
    volume_quad: Callable[[str, bool], _VolumeQuadRule]
    nodal_quad: Callable[[str, str], _NodalQuadRule | None]
    boundary_quad: Callable[[UnstructuredMesh], _BoundaryQuadRule]
    eval_detJ_and_grads: Callable[
        [np.ndarray, _VolumeQuadRule], tuple[np.ndarray, tuple[np.ndarray, ...]]
    ]
    eval_detJ_only: Callable[[np.ndarray, tuple[np.ndarray, ...]], np.ndarray]
    build_strain_B: Callable[[tuple[np.ndarray, ...], int, int, int], np.ndarray]
    region_elastic: Callable[[Mapping[str, Any]], np.ndarray]
    region_visco: Callable[[Mapping[str, Any]], np.ndarray | None]
    elastic_to_voigt_base: Callable[[np.ndarray], np.ndarray]
    n_cell_corners: Callable[[str], int]
    discover_fluid_solid_facets: Callable[
        [UnstructuredMesh, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]
    ]
    facet_adjacent_cells: Callable[[UnstructuredMesh, np.ndarray, np.ndarray], np.ndarray]
    facet_measure: Callable[[_BoundaryQuadRule, np.ndarray], np.ndarray]
    facet_measure_and_normal: Callable[
        [_BoundaryQuadRule, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]
    ]
    source_boundary_group: Callable[[Mapping[str, Any]], str]
    resolve_source: Callable[
        [Mapping[str, Any], UnstructuredMesh, np.ndarray | None], dict[str, Any]
    ]
    invert_point_in_cell: Callable[
        [str, np.ndarray, np.ndarray], tuple[bool, np.ndarray, tuple[np.ndarray, ...]]
    ]
    sensor_k_try: int
    sensor_bbox_tol_factor: float
    solid_chunk_size: Callable[[int], int]
    fluid_chunk_size: Callable[[int], int]
    body_chunk_size: int
    region_basis_chunk_size: Callable[[int], int]
