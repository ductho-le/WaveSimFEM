"""Standalone vectorized NumPy/SciPy isoparametric FEM assembler for irregular 2D domains.

Supports arbitrary unstructured 2D meshes (``quad4``, ``quad9``, ``tri3``, ``tri6``)
with:
  - Curved isoparametric geometry (``quad9`` / ``tri6``)
  - Strictly positive pre-elimination explicit mass lumping:
      * ``quad4`` / ``quad9``: exact GLL nodal quadrature
      * ``tri3``: exact row-sum lumping
      * ``tri6``: Hinton-Rock-Zienkiewicz (HRZ) element-wise diagonal scaling
  - Consistent mass matrices for unconditionally stable implicit Newmark-beta
  - Anisotropic and Kelvin-Voigt viscoelastic solids + inviscid acoustic fluids
  - Topological curved solid-fluid interface coupling C (exact outward normals)
  - Generalized quintic absorbing layers (box, radial, region-distance, none)
  - Solid/fluid Dirichlet BCs, Sommerfeld radiation, curved boundary tractions,
    interior body forces, and 2D Gaussian acoustic volume monopoles
  - Exact 2D isoparametric point sensor projection via Newton inversion

Produces the exact :class:`~wavesimfem.sparse_ops.SparseWaveOperators` dataclass
consumed by explicit CPU/GPU RK4, sparse Lanczos, and consistent-mass Newmark-beta.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp
from numpy.polynomial.legendre import leggauss
from scipy.spatial import cKDTree

from wavesimfem.geometry_spec import IrregularGeometrySpec, SpongeSpec
from wavesimfem.meshing import UnstructuredMesh
from wavesimfem.numerics import operator_bound

if TYPE_CHECKING:
    from wavesimfem.sparse_ops import SparseWaveOperators

__all__ = [
    "UnstructuredLayout",
    "UnstructuredWaveModel",
    "assemble_unstructured_operators",
    "build_unstructured_model",
    "eval_reference_basis",
    "reference_quadrature",
]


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
    free_s_idx: np.ndarray  # (n_solid_dofs,) indices into [0 .. 2*N_s_nodes)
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
    sensor_coords: np.ndarray  # (N_sensors, 2)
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


# ---------------------------------------------------------------------------
# Reference Elements & Quadrature Rules (Exact Gmsh 4.15.2 Node Ordering)
# ---------------------------------------------------------------------------
_QUAD9_GRID_POS = (
    (-1, -1),
    (1, -1),
    (1, 1),
    (-1, 1),
    (0, -1),
    (1, 0),
    (0, 1),
    (-1, 0),
    (0, 0),
)
_QUAD9_GLL_WEIGHTS_1D = {-1: 1.0 / 3.0, 0: 4.0 / 3.0, 1: 1.0 / 3.0}


def eval_reference_basis(
    cell_type: str, xi: np.ndarray, eta: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 2D reference basis ``(N, dN_dxi, dN_deta)`` at ``(xi, eta)``.

    Returns arrays of shape ``(*xi.shape, n_loc)`` matching exact Gmsh local
    node ordering for ``quad4``, ``quad9``, ``tri3``, and ``tri6``.
    """
    xi = np.asarray(xi, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)

    if cell_type == "quad4":
        xm, xp = 1.0 - xi, 1.0 + xi
        em, ep = 1.0 - eta, 1.0 + eta
        N = 0.25 * np.stack([xm * em, xp * em, xp * ep, xm * ep], axis=-1)
        dN_xi = 0.25 * np.stack([-em, em, ep, -ep], axis=-1)
        dN_eta = 0.25 * np.stack([-xm, -xp, xp, xm], axis=-1)
        return N, dN_xi, dN_eta

    if cell_type == "quad9":
        # 1D quadratic Lagrange on {-1, 0, +1}
        lx = {-1: 0.5 * xi * (xi - 1.0), 0: 1.0 - xi * xi, 1: 0.5 * xi * (xi + 1.0)}
        dlx = {-1: xi - 0.5, 0: -2.0 * xi, 1: xi + 0.5}
        ly = {-1: 0.5 * eta * (eta - 1.0), 0: 1.0 - eta * eta, 1: 0.5 * eta * (eta + 1.0)}
        dly = {-1: eta - 0.5, 0: -2.0 * eta, 1: eta + 0.5}
        N = np.stack([lx[i] * ly[j] for i, j in _QUAD9_GRID_POS], axis=-1)
        dN_xi = np.stack([dlx[i] * ly[j] for i, j in _QUAD9_GRID_POS], axis=-1)
        dN_eta = np.stack([lx[i] * dly[j] for i, j in _QUAD9_GRID_POS], axis=-1)
        return N, dN_xi, dN_eta

    if cell_type == "tri3":
        l0 = 1.0 - xi - eta
        ones = np.ones_like(xi)
        zeros = np.zeros_like(xi)
        N = np.stack([l0, xi, eta], axis=-1)
        dN_xi = np.stack([-ones, ones, zeros], axis=-1)
        dN_eta = np.stack([-ones, zeros, ones], axis=-1)
        return N, dN_xi, dN_eta

    if cell_type == "tri6":
        l0 = 1.0 - xi - eta
        l1 = xi
        l2 = eta
        N = np.stack(
            [
                l0 * (2.0 * l0 - 1.0),
                l1 * (2.0 * l1 - 1.0),
                l2 * (2.0 * l2 - 1.0),
                4.0 * l0 * l1,
                4.0 * l1 * l2,
                4.0 * l2 * l0,
            ],
            axis=-1,
        )
        dN_xi = np.stack(
            [
                1.0 - 4.0 * l0,
                4.0 * l1 - 1.0,
                np.zeros_like(xi),
                4.0 * (l0 - l1),
                4.0 * l2,
                -4.0 * l2,
            ],
            axis=-1,
        )
        dN_eta = np.stack(
            [
                1.0 - 4.0 * l0,
                np.zeros_like(xi),
                4.0 * l2 - 1.0,
                -4.0 * l1,
                4.0 * l1,
                4.0 * (l0 - l2),
            ],
            axis=-1,
        )
        return N, dN_xi, dN_eta

    if cell_type == "tri7":
        l0 = 1.0 - xi - eta
        l1 = xi
        l2 = eta
        b = 27.0 * l0 * l1 * l2
        db_xi = 27.0 * l2 * (l0 - l1)
        db_eta = 27.0 * l1 * (l0 - l2)
        c_v = 1.0 / 9.0
        c_e = 4.0 / 9.0
        N = np.stack(
            [
                l0 * (2.0 * l0 - 1.0) + c_v * b,
                l1 * (2.0 * l1 - 1.0) + c_v * b,
                l2 * (2.0 * l2 - 1.0) + c_v * b,
                4.0 * l0 * l1 - c_e * b,
                4.0 * l1 * l2 - c_e * b,
                4.0 * l2 * l0 - c_e * b,
                b,
            ],
            axis=-1,
        )
        dN_xi = np.stack(
            [
                1.0 - 4.0 * l0 + c_v * db_xi,
                4.0 * l1 - 1.0 + c_v * db_xi,
                c_v * db_xi,
                4.0 * (l0 - l1) - c_e * db_xi,
                4.0 * l2 - c_e * db_xi,
                -4.0 * l2 - c_e * db_xi,
                db_xi,
            ],
            axis=-1,
        )
        dN_eta = np.stack(
            [
                1.0 - 4.0 * l0 + c_v * db_eta,
                c_v * db_eta,
                4.0 * l2 - 1.0 + c_v * db_eta,
                -4.0 * l1 - c_e * db_eta,
                4.0 * l1 - c_e * db_eta,
                4.0 * (l0 - l2) - c_e * db_eta,
                db_eta,
            ],
            axis=-1,
        )
        return N, dN_xi, dN_eta

    raise ValueError(f"Unsupported 2D cell_type {cell_type!r}")


def _eval_edge_basis_1d(degree: int, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 1D Gmsh edge basis ``(N, dN_dxi)`` on ``[-1, 1]`` (line2 or line3)."""
    xi = np.asarray(xi, dtype=np.float64)
    if degree == 1:
        N = np.stack([0.5 * (1.0 - xi), 0.5 * (1.0 + xi)], axis=-1)
        dN = np.stack([-0.5 * np.ones_like(xi), 0.5 * np.ones_like(xi)], axis=-1)
        return N, dN
    if degree == 2:
        # Gmsh line3 node order: [-1, +1, 0]
        N = np.stack(
            [0.5 * xi * (xi - 1.0), 0.5 * xi * (xi + 1.0), 1.0 - xi * xi],
            axis=-1,
        )
        dN = np.stack([xi - 0.5, xi + 0.5, -2.0 * xi], axis=-1)
        return N, dN
    raise ValueError(f"Unsupported edge degree {degree}")


def reference_quadrature(cell_type: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return accurate 2D Gauss quadrature ``(xi, eta, weights)`` for ``cell_type``."""
    if cell_type == "quad4":
        p1, w1 = leggauss(3)
        xi, eta = np.meshgrid(p1, p1, indexing="ij")
        w = np.outer(w1, w1).ravel()
        return xi.ravel(), eta.ravel(), w

    if cell_type == "quad9":
        p1, w1 = leggauss(5)
        xi, eta = np.meshgrid(p1, p1, indexing="ij")
        w = np.outer(w1, w1).ravel()
        return xi.ravel(), eta.ravel(), w

    if cell_type in ("tri3", "tri6"):
        # 7-point degree-5 Dunavant rule on the unit reference triangle (area = 1/2)
        a1 = 0.05971587178976982
        b1 = 0.47014206410511509
        a2 = 0.79742698535308732
        b2 = 0.10128650732345633
        xi = np.array([1.0 / 3.0, a1, b1, b1, a2, b2, b2], dtype=np.float64)
        eta = np.array([1.0 / 3.0, b1, a1, b1, b2, a2, b2], dtype=np.float64)
        w = 0.5 * np.array(
            [
                0.225,
                0.13239415278850618,
                0.13239415278850618,
                0.13239415278850618,
                0.12593918054482715,
                0.12593918054482715,
                0.12593918054482715,
            ],
            dtype=np.float64,
        )
        return xi, eta, w

    if cell_type == "tri7":
        # 12-point degree-6 Dunavant rule on the unit reference triangle (exact for P6, covers b^2)
        a1, b1, w1 = 0.87382197101701919, 0.063089014491490431, 0.050844906370189964
        a2, b2, w2 = 0.50142650965808411, 0.24928674517095797, 0.11678627572630296
        c1, c2, c3, w3 = (
            0.63650249912140777,
            0.31035245103374437,
            0.053145049844847858,
            0.082851075618420186,
        )
        xi = np.array([a1, b1, b1, a2, b2, b2, c1, c2, c1, c3, c2, c3], dtype=np.float64)
        eta = np.array([b1, a1, b1, b2, a2, b2, c2, c1, c3, c1, c3, c2], dtype=np.float64)
        w = 0.5 * np.array(
            [w1, w1, w1, w2, w2, w2, w3, w3, w3, w3, w3, w3],
            dtype=np.float64,
        )
        return xi, eta, w

    raise ValueError(f"Unsupported 2D cell_type {cell_type!r}")


def _quad_gll_nodes_weights(cell_type: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return GLL nodal quadrature ``(xi, eta, w)`` aligned 1-to-1 with local quad nodes."""
    if cell_type == "quad4":
        xi = np.array([-1.0, 1.0, 1.0, -1.0], dtype=np.float64)
        eta = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)
        w = np.ones(4, dtype=np.float64)
        return xi, eta, w
    if cell_type == "quad9":
        xi = np.array([float(i) for i, _ in _QUAD9_GRID_POS], dtype=np.float64)
        eta = np.array([float(j) for _, j in _QUAD9_GRID_POS], dtype=np.float64)
        w = np.array(
            [_QUAD9_GLL_WEIGHTS_1D[i] * _QUAD9_GLL_WEIGHTS_1D[j] for i, j in _QUAD9_GRID_POS],
            dtype=np.float64,
        )
        return xi, eta, w
    raise ValueError(f"GLL nodal quadrature only applies to quads, got {cell_type!r}")


def _tri7_cjt_nodes_weights() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return P3-exact CJT nodal quadrature ``(xi, eta, w)`` aligned with local ``tri7`` nodes."""
    xi = np.array([0.0, 1.0, 0.0, 0.5, 0.5, 0.0, 1.0 / 3.0], dtype=np.float64)
    eta = np.array([0.0, 0.0, 1.0, 0.0, 0.5, 0.5, 1.0 / 3.0], dtype=np.float64)
    w = 0.5 * np.array([3.0, 3.0, 3.0, 8.0, 8.0, 8.0, 27.0], dtype=np.float64) / 60.0
    return xi, eta, w


def _enrich_tri6_to_tri7(mesh: UnstructuredMesh) -> UnstructuredMesh:
    """Append one curved isoparametric centroid node per ``tri6`` cell to form ``tri7``."""
    if mesh.cell_type != "tri6":
        raise ValueError(f"_enrich_tri6_to_tri7 expects cell_type='tri6', got {mesh.cell_type!r}")
    c_xy = mesh.nodes[mesh.cells]  # (E, 6, 2)
    x6 = (-1.0 / 9.0) * (c_xy[:, 0] + c_xy[:, 1] + c_xy[:, 2]) + (4.0 / 9.0) * (
        c_xy[:, 3] + c_xy[:, 4] + c_xy[:, 5]
    )
    n_old = mesh.n_nodes
    new_ids = np.arange(n_old, n_old + mesh.n_cells, dtype=np.int64)
    nodes_7 = np.ascontiguousarray(np.vstack([mesh.nodes, x6]), dtype=np.float64)
    cells_7 = np.ascontiguousarray(np.column_stack([mesh.cells, new_ids]), dtype=np.int64)
    bbox = (
        float(np.min(nodes_7[:, 0])),
        float(np.max(nodes_7[:, 0])),
        float(np.min(nodes_7[:, 1])),
        float(np.max(nodes_7[:, 1])),
    )
    quality_7 = replace(mesh.quality, cell_type="tri7", n_nodes=len(nodes_7), bbox=bbox)
    return replace(mesh, nodes=nodes_7, cell_type="tri7", cells=cells_7, quality=quality_7)


# ---------------------------------------------------------------------------
# Sponge Evaluation
# ---------------------------------------------------------------------------
def _build_sponge_evaluator(
    sponge: SpongeSpec,
    mesh: UnstructuredMesh,
    region_tags: Mapping[str, int],
) -> tuple[Any, set[int]]:
    """Return ``(eval_fn(pts_xy) -> g, active_region_tags)`` for the configured sponge."""
    if sponge.kind == "none":
        return lambda pts: np.zeros(pts.shape[:-1], dtype=np.float64), set()

    if sponge.kind == "radial":
        cx, cy = sponge.radial_center
        r_in = float(sponge.radial_r_in)
        inv_w = 1.0 / float(sponge.radial_r_out - r_in)

        def _eval_radial(pts: np.ndarray) -> np.ndarray:
            r = np.hypot(pts[..., 0] - cx, pts[..., 1] - cy)
            s = np.clip((r - r_in) * inv_w, 0.0, 1.0)
            return s**5

        return _eval_radial, set()

    if sponge.kind == "box":
        assert sponge.box_inner is not None
        x0, x1, y0, y1 = sponge.box_inner
        wl, wr, wb, wt = sponge.box_widths

        def _eval_box(pts: np.ndarray) -> np.ndarray:
            g = np.zeros(pts.shape[:-1], dtype=np.float64)
            x, y = pts[..., 0], pts[..., 1]
            if wl > 0.0:
                g += np.clip((x0 - x) / wl, 0.0, 1.0) ** 5
            if wr > 0.0:
                g += np.clip((x - x1) / wr, 0.0, 1.0) ** 5
            if wb > 0.0:
                g += np.clip((y0 - y) / wb, 0.0, 1.0) ** 5
            if wt > 0.0:
                g += np.clip((y - y1) / wt, 0.0, 1.0) ** 5
            return g

        return _eval_box, set()

    # sponge.kind == "regions"
    assert sponge.distance_from is not None
    f_idx = mesh.facet_indices(sponge.distance_from)
    if len(f_idx) == 0:
        raise ValueError(
            f"absorbing_boundaries.regions.distance_from='{sponge.distance_from}' has no 1D facets"
        )
    ref_nodes = np.unique(mesh.facets[f_idx].ravel())
    tree = cKDTree(mesh.nodes[ref_nodes])
    inv_t = 1.0 / float(sponge.region_thickness)
    active_tags = {
        region_tags[name] if name in region_tags else mesh.physical_tag(name, dim=2)
        for name in sponge.region_names
    }

    def _eval_regions(pts: np.ndarray) -> np.ndarray:
        flat = pts.reshape(-1, 2)
        dist, _ = tree.query(flat)
        s = np.clip(dist * inv_t, 0.0, 1.0)
        return (s**5).reshape(pts.shape[:-1])

    return _eval_regions, active_tags


# ---------------------------------------------------------------------------
# Topological Curved Solid-Fluid Interface Discovery
# ---------------------------------------------------------------------------
def _cell_local_edges(cell_type: str) -> tuple[tuple[int, ...], ...]:
    """Return local node index tuples for each edge in canonical Gmsh order."""
    if cell_type == "quad4":
        return ((0, 1), (1, 2), (2, 3), (3, 0))
    if cell_type == "quad9":
        return ((0, 1, 4), (1, 2, 5), (2, 3, 6), (3, 0, 7))
    if cell_type == "tri3":
        return ((0, 1), (1, 2), (2, 0))
    if cell_type in ("tri6", "tri7"):
        return ((0, 1, 3), (1, 2, 4), (2, 0, 5))
    raise ValueError(f"Unsupported cell_type {cell_type!r}")


def _build_cell_edge_index(
    mesh: UnstructuredMesh, cell_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a sorted packed-key edge table ``(keys, cell_ids, edge_nodes)`` for ``cell_indices``."""
    n_edge = 2 if mesh.degree == 1 else 3
    if len(cell_indices) == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty((0, n_edge), dtype=np.int64),
        )
    local_edges = np.asarray(_cell_local_edges(mesh.cell_type), dtype=np.int64)
    n_le = len(local_edges)
    sub = mesh.cells[cell_indices]  # (E, n_loc)
    enodes = sub[:, local_edges].reshape(-1, n_edge)  # (E * n_le, n_edge)
    cids = np.repeat(np.asarray(cell_indices, dtype=np.int64), n_le)
    a, b = enodes[:, 0], enodes[:, 1]
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    stride = int(mesh.n_nodes) + 1
    keys = lo * stride + hi
    order = np.argsort(keys, kind="mergesort")
    return keys[order], cids[order], enodes[order]


def _discover_fluid_solid_edges(
    mesh: UnstructuredMesh,
    is_solid_cell: np.ndarray,
    is_fluid_cell: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Find every interior edge shared by one solid cell and one fluid cell.

    Returns ``(edge_nodes, solid_cell_idx)`` where ``edge_nodes`` has shape
    ``(N_iface, n_edge)`` (global mesh node indices in Gmsh 1D edge order:
    ``[v0, v1]`` for degree 1 or ``[v0, v1, v_mid]`` for degree 2) and
    ``solid_cell_idx`` gives the adjacent solid cell index for normal orientation.
    """
    n_edge = 2 if mesh.degree == 1 else 3
    s_keys, s_cids, s_enodes = _build_cell_edge_index(mesh, np.flatnonzero(is_solid_cell))
    f_keys, _, f_enodes = _build_cell_edge_index(mesh, np.flatnonzero(is_fluid_cell))
    if len(s_keys) == 0 or len(f_keys) == 0:
        return np.zeros((0, n_edge), dtype=np.int64), np.zeros(0, dtype=np.int64)
    pos = np.searchsorted(s_keys, f_keys)
    valid = (pos < len(s_keys)) & (s_keys[np.minimum(pos, len(s_keys) - 1)] == f_keys)
    if not np.any(valid):
        return np.zeros((0, n_edge), dtype=np.int64), np.zeros(0, dtype=np.int64)
    hits = pos[valid]
    if mesh.degree == 2 and np.any(s_enodes[hits, 2] != f_enodes[valid, 2]):
        raise ValueError("Nonconforming fluid-solid interface: mismatched mid-edge nodes")
    return np.ascontiguousarray(s_enodes[hits], dtype=np.int64), np.ascontiguousarray(
        s_cids[hits], dtype=np.int64
    )


def _facet_adjacent_cells(
    mesh: UnstructuredMesh,
    facets: np.ndarray,
    allowed_cells: np.ndarray,
) -> np.ndarray:
    """Map each 1D facet in ``facets`` to its adjacent cell index within ``allowed_cells``."""
    if len(facets) == 0:
        return np.empty(0, dtype=np.int64)
    keys, cids, edge_nodes = _build_cell_edge_index(mesh, allowed_cells)
    if len(keys) == 0:
        return np.full(len(facets), -1, dtype=np.int64)
    a, b = facets[:, 0], facets[:, 1]
    fkeys = np.minimum(a, b) * (int(mesh.n_nodes) + 1) + np.maximum(a, b)
    pos = np.searchsorted(keys, fkeys)
    found = (pos < len(keys)) & (keys[np.minimum(pos, len(keys) - 1)] == fkeys)
    out = np.full(len(facets), -1, dtype=np.int64)
    if mesh.degree == 2 and np.any(edge_nodes[pos[found], 2] != facets[found, 2]):
        raise ValueError("Nonconforming boundary facet: mismatched mid-edge nodes")
    out[found] = cids[pos[found]]
    return out


# ---------------------------------------------------------------------------
# Vectorized Isoparametric Assembly Helpers
# ---------------------------------------------------------------------------
def _voigt_3x3(voigt6: Any) -> np.ndarray:
    c11, c12, c16, c22, c26, c66 = (float(v) for v in voigt6)
    return np.array(
        [[c11, c12, c16], [c12, c22, c26], [c16, c26, c66]],
        dtype=np.float64,
    )


def _region_elastic_3x3(reg: Mapping[str, Any]) -> np.ndarray:
    if "C_mat" in reg:
        return np.asarray(reg["C_mat"], dtype=np.float64)
    if "C" in reg:
        return _voigt_3x3(reg["C"])
    lam = float(reg["lmbda"])
    mu = float(reg["mu"])
    return np.array(
        [[lam + 2.0 * mu, lam, 0.0], [lam, lam + 2.0 * mu, 0.0], [0.0, 0.0, mu]],
        dtype=np.float64,
    )


def _region_visco_3x3(reg: Mapping[str, Any]) -> np.ndarray | None:
    if "Cv_mat" in reg and reg["Cv_mat"] is not None:
        return np.asarray(reg["Cv_mat"], dtype=np.float64)
    if "Cv" in reg and reg["Cv"] is not None:
        return _voigt_3x3(reg["Cv"])
    return None


def _element_jacobians(
    coords_e: np.ndarray,  # (E, n_loc, 2)
    dN_xi: np.ndarray,  # (Q, n_loc)
    dN_eta: np.ndarray,  # (Q, n_loc)
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute physical derivatives ``(detJ, dN_dx, dN_dy)`` for a batch of elements.

    Returns ``(detJ, invJ00, invJ01, invJ10, invJ11)`` each of shape ``(E, Q)``.
    """
    # J[e, q] = [[dx/dxi, dx/deta], [dy/dxi, dy/deta]]
    dx_dxi = np.einsum("qa,ea->eq", dN_xi, coords_e[:, :, 0])
    dx_deta = np.einsum("qa,ea->eq", dN_eta, coords_e[:, :, 0])
    dy_dxi = np.einsum("qa,ea->eq", dN_xi, coords_e[:, :, 1])
    dy_deta = np.einsum("qa,ea->eq", dN_eta, coords_e[:, :, 1])
    detJ = dx_dxi * dy_deta - dx_deta * dy_dxi
    if np.any(~np.isfinite(detJ) | (detJ <= 0.0)):
        raise ValueError(
            f"Non-positive or non-finite isoparametric Jacobian determinant detected "
            f"(min={float(np.min(detJ)):g}). Check mesh element quality or curvature."
        )
    inv_det = 1.0 / detJ
    # J^{-T} rows map (dN/dxi, dN/deta) -> (dN/dx, dN/dy):
    # dN/dx = ( dy_deta * dN/dxi - dy_dxi * dN/deta) / detJ
    # dN/dy = (-dx_deta * dN/dxi + dx_dxi * dN/deta) / detJ
    return detJ, dy_deta * inv_det, -dy_dxi * inv_det, -dx_deta * inv_det, dx_dxi * inv_det


def _phys_grads(
    dN_xi: np.ndarray,
    dN_eta: np.ndarray,
    j00: np.ndarray,
    j01: np.ndarray,
    j10: np.ndarray,
    j11: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(dN_dx, dN_dy)`` of shape ``(E, Q, n_loc)``."""
    dN_dx = j00[:, :, None] * dN_xi[None, :, :] + j01[:, :, None] * dN_eta[None, :, :]
    dN_dy = j10[:, :, None] * dN_xi[None, :, :] + j11[:, :, None] * dN_eta[None, :, :]
    return dN_dx, dN_dy


def _max_elem_eig(elem_mats: np.ndarray, inv_sqrt_m: np.ndarray) -> float:
    """Maximum local Rayleigh quotient ``max_e λ_max(M_{e,L}^{-1/2} A_e M_{e,L}^{-1/2})``."""
    scaled = elem_mats * (inv_sqrt_m[:, :, None] * inv_sqrt_m[:, None, :])
    scaled = 0.5 * (scaled + scaled.swapaxes(1, 2))
    return float(np.max(np.linalg.eigvalsh(scaled)[:, -1], initial=0.0))


def _assemble_solid_matrices(
    model: UnstructuredWaveModel,
    sponge_eval: Any,
    sponge_region_tags: set[int],
) -> tuple[sp.csr_matrix, np.ndarray, sp.csr_matrix, sp.csr_matrix, float, float]:
    """Assemble full-solid ``(M_s, M_s_lump, K_s, D_s, elem_bk_s, elem_bd_s)``."""
    n_s_nodes = len(model.solid_node_ids)
    ns_all = 2 * n_s_nodes
    if ns_all == 0:
        z = sp.csr_matrix((0, 0), dtype=np.float64)
        return z, np.zeros(0, dtype=np.float64), z.copy(), z.copy(), 0.0, 0.0

    mesh = model.mesh
    ct = mesh.cell_type
    lumping = model.spec.lumping
    if lumping == "auto":
        lumping = (
            "gll"
            if ct.startswith("quad")
            else ("row_sum" if ct == "tri3" else ("cjt" if ct == "tri7" else "hrz"))
        )
    if lumping == "gll" and not ct.startswith("quad"):
        raise ValueError(
            f"GLL mass lumping applies to quadrilateral elements only, not cell_type={ct!r}"
        )
    if lumping == "cjt" and ct != "tri7":
        raise ValueError(f"CJT mass lumping requires cell_type='tri7', got cell_type={ct!r}")
    if lumping == "row_sum" and ct in ("tri6", "tri7"):
        raise ValueError(
            f"Row-sum mass lumping is invalid on P2 triangles ({ct}); use 'hrz', 'cjt', or 'auto'"
        )

    xi_q, eta_q, w_q = reference_quadrature(ct)
    N_q, dN_xi, dN_eta = eval_reference_basis(ct, xi_q, eta_q)
    n_loc = N_q.shape[1]

    if ct.startswith("quad") and lumping == "gll":
        xi_nod, eta_nod, w_nod = _quad_gll_nodes_weights(ct)
        _, dN_xi_nod, dN_eta_nod = eval_reference_basis(ct, xi_nod, eta_nod)
    elif ct == "tri7" and lumping == "cjt":
        xi_nod, eta_nod, w_nod = _tri7_cjt_nodes_weights()
        _, dN_xi_nod, dN_eta_nod = eval_reference_basis(ct, xi_nod, eta_nod)
    else:
        w_nod = dN_xi_nod = dN_eta_nod = None

    alpha_sp = float(model.cfg["absorb_alpha"])
    beta_sp = float(model.cfg["absorb_beta"])

    M_s: sp.csr_matrix | None = None
    K_s: sp.csr_matrix | None = None
    D_s: sp.csr_matrix | None = None
    m_lump_node = np.zeros(n_s_nodes, dtype=np.float64)
    elem_bk_s = 0.0
    elem_bd_s = 0.0

    # Group solid cells by 2D Physical Group tag (constant material per group)
    solid_tags = np.unique(mesh.cell_tags[model.solid_cells])
    chunk_size = 2048

    for tag in solid_tags:
        reg = model.cell_tag_to_region[int(tag)]
        rho = float(reg["rho"])
        D_mat = _region_elastic_3x3(reg)
        Dv_mat = _region_visco_3x3(reg)
        has_visco = Dv_mat is not None and bool(np.any(Dv_mat != 0.0))
        allow_sponge = (not sponge_region_tags) or (int(tag) in sponge_region_tags)

        c_indices = model.solid_cells[mesh.cell_tags[model.solid_cells] == tag]
        for start in range(0, len(c_indices), chunk_size):
            batch = c_indices[start : start + chunk_size]
            E = len(batch)
            g_nodes = mesh.cells[batch]  # (E, n_loc) global mesh node ids
            s_nodes = model.global_to_solid[g_nodes]  # (E, n_loc) compact solid node ids
            coords_e = mesh.nodes[g_nodes]  # (E, n_loc, 2)

            detJ, j00, j01, j10, j11 = _element_jacobians(coords_e, dN_xi, dN_eta)
            dN_dx, dN_dy = _phys_grads(dN_xi, dN_eta, j00, j01, j10, j11)
            wdet = detJ * w_q[None, :]  # (E, Q)

            # Scalar consistent mass Me: (E, n_loc, n_loc)
            Me_scalar = np.einsum("eq,qa,qb->eab", rho * wdet, N_q, N_q)

            # Lumped scalar mass per node
            if lumping in ("gll", "cjt"):
                assert w_nod is not None and dN_xi_nod is not None and dN_eta_nod is not None
                detJ_nod, *_ = _element_jacobians(coords_e, dN_xi_nod, dN_eta_nod)
                ml_e = rho * detJ_nod * w_nod[None, :]  # (E, n_loc)
            elif lumping == "row_sum":
                ml_e = np.sum(Me_scalar, axis=2)  # (E, n_loc)
            elif lumping == "hrz":
                m_tot = np.sum(Me_scalar, axis=(1, 2))  # (E,)
                m_diag = np.diagonal(Me_scalar, axis1=1, axis2=2)  # (E, n_loc)
                s_diag = np.sum(m_diag, axis=1)  # (E,)
                ml_e = m_diag * (m_tot / s_diag)[:, None]
            else:
                raise ValueError(f"Unsupported solid mass lumping '{lumping}'")

            if np.any(~np.isfinite(ml_e) | (ml_e <= 0.0)):
                raise ValueError(
                    f"Non-positive or non-finite lumped solid mass encountered with lumping='{lumping}' "
                    f"on cell_type='{ct}' (min={float(np.min(ml_e)):g})"
                )
            np.add.at(m_lump_node, s_nodes, ml_e)

            # Build B matrix (E, Q, 3, 2*n_loc) -> Ke = sum_q wdet B^T D B
            # Interleaved DOFs: [u_x0, u_y0, u_x1, u_y1, ...]
            B = np.zeros((E, len(w_q), 3, 2 * n_loc), dtype=np.float64)
            B[:, :, 0, 0::2] = dN_dx
            B[:, :, 1, 1::2] = dN_dy
            B[:, :, 2, 0::2] = dN_dy
            B[:, :, 2, 1::2] = dN_dx

            DB = np.einsum("ij,eqja->eqia", D_mat, B)
            Ke = np.einsum("eq,eqia,eqib->eab", wdet, B, DB)  # (E, 2*n_loc, 2*n_loc)
            inv_sqrt_m = np.repeat(1.0 / np.sqrt(ml_e), 2, axis=1)
            elem_bk_s = max(elem_bk_s, _max_elem_eig(Ke, inv_sqrt_m))

            # Block-diagonal consistent mass without explicit x-y zeros, reduced per chunk
            s_rr = np.repeat(s_nodes, n_loc, axis=1).ravel()
            s_cc = np.tile(s_nodes, (1, n_loc)).ravel()
            me_flat = Me_scalar.ravel()
            m_chunk = sp.coo_matrix(
                (
                    np.concatenate([me_flat, me_flat]),
                    (
                        np.concatenate([2 * s_rr, 2 * s_rr + 1]),
                        np.concatenate([2 * s_cc, 2 * s_cc + 1]),
                    ),
                ),
                shape=(ns_all, ns_all),
            ).tocsr()
            M_s = m_chunk if M_s is None else M_s + m_chunk

            # Local DOF indices: (E, 2*n_loc)
            dofs = np.empty((E, 2 * n_loc), dtype=np.int64)
            dofs[:, 0::2] = 2 * s_nodes
            dofs[:, 1::2] = 2 * s_nodes + 1
            rr = np.repeat(dofs, 2 * n_loc, axis=1).ravel()
            cc = np.tile(dofs, (1, 2 * n_loc)).ravel()
            k_chunk = sp.coo_matrix((Ke.ravel(), (rr, cc)), shape=(ns_all, ns_all)).tocsr()
            K_s = k_chunk if K_s is None else K_s + k_chunk

            # Damping De (viscoelastic + sponge)
            g_q = (
                sponge_eval(np.einsum("qa,ead->eqd", N_q, coords_e))
                if allow_sponge
                else np.zeros((E, len(w_q)), dtype=np.float64)
            )
            has_sp = bool(np.any(g_q != 0.0) and (alpha_sp > 0.0 or beta_sp > 0.0))
            if has_visco or has_sp:
                De = np.zeros((E, 2 * n_loc, 2 * n_loc), dtype=np.float64)
                if has_visco and Dv_mat is not None:
                    DvB = np.einsum("ij,eqja->eqia", Dv_mat, B)
                    De += np.einsum("eq,eqia,eqib->eab", wdet, B, DvB)
                if has_sp:
                    if alpha_sp > 0.0:
                        De_m = np.einsum("eq,qa,qb->eab", alpha_sp * rho * g_q * wdet, N_q, N_q)
                        De[:, 0::2, 0::2] += De_m
                        De[:, 1::2, 1::2] += De_m
                    if beta_sp > 0.0:
                        De += np.einsum("eq,eqia,eqib->eab", beta_sp * g_q * wdet, B, DB)
                elem_bd_s = max(elem_bd_s, _max_elem_eig(De, inv_sqrt_m))
                d_chunk = sp.coo_matrix((De.ravel(), (rr, cc)), shape=(ns_all, ns_all)).tocsr()
                d_chunk.eliminate_zeros()
                D_s = d_chunk if D_s is None else D_s + d_chunk

    if M_s is None:
        M_s = sp.csr_matrix((ns_all, ns_all), dtype=np.float64)
    if K_s is None:
        K_s = sp.csr_matrix((ns_all, ns_all), dtype=np.float64)
    if D_s is None:
        D_s = sp.csr_matrix((ns_all, ns_all), dtype=np.float64)
    else:
        D_s.eliminate_zeros()

    M_s_lump = np.repeat(m_lump_node, 2)
    return M_s, M_s_lump, K_s, D_s, elem_bk_s, elem_bd_s


def _assemble_fluid_matrices(
    model: UnstructuredWaveModel,
    sponge_eval: Any,
    sponge_region_tags: set[int],
) -> tuple[sp.csr_matrix, np.ndarray, sp.csr_matrix, sp.csr_matrix, float, float]:
    """Assemble full-fluid ``(M_p_full, M_p_lump_full, K_p_full, D_p_full, elem_bk_p, elem_bd_p)``."""
    nf_all = len(model.fluid_node_ids)
    if nf_all == 0:
        z = sp.csr_matrix((0, 0), dtype=np.float64)
        return z, np.zeros(0, dtype=np.float64), z.copy(), z.copy(), 0.0, 0.0

    mesh = model.mesh
    ct = mesh.cell_type
    lumping = model.spec.lumping
    if lumping == "auto":
        lumping = (
            "gll"
            if ct.startswith("quad")
            else ("row_sum" if ct == "tri3" else ("cjt" if ct == "tri7" else "hrz"))
        )
    if lumping == "gll" and not ct.startswith("quad"):
        raise ValueError(
            f"GLL mass lumping applies to quadrilateral elements only, not cell_type={ct!r}"
        )
    if lumping == "cjt" and ct != "tri7":
        raise ValueError(f"CJT mass lumping requires cell_type='tri7', got cell_type={ct!r}")
    if lumping == "row_sum" and ct in ("tri6", "tri7"):
        raise ValueError(
            f"Row-sum mass lumping is invalid on P2 triangles ({ct}); use 'hrz', 'cjt', or 'auto'"
        )

    xi_q, eta_q, w_q = reference_quadrature(ct)
    N_q, dN_xi, dN_eta = eval_reference_basis(ct, xi_q, eta_q)
    n_loc = N_q.shape[1]

    if ct.startswith("quad") and lumping == "gll":
        xi_nod, eta_nod, w_nod = _quad_gll_nodes_weights(ct)
        _, dN_xi_nod, dN_eta_nod = eval_reference_basis(ct, xi_nod, eta_nod)
    elif ct == "tri7" and lumping == "cjt":
        xi_nod, eta_nod, w_nod = _tri7_cjt_nodes_weights()
        _, dN_xi_nod, dN_eta_nod = eval_reference_basis(ct, xi_nod, eta_nod)
    else:
        w_nod = dN_xi_nod = dN_eta_nod = None

    alpha_sp = float(model.cfg["absorb_alpha"])
    beta_sp = float(model.cfg["absorb_beta"])

    M_p: sp.csr_matrix | None = None
    K_p: sp.csr_matrix | None = None
    D_p: sp.csr_matrix | None = None
    D_p_rad: sp.csr_matrix | None = None
    m_lump = np.zeros(nf_all, dtype=np.float64)
    elem_bk_p = 0.0
    elem_bd_p = 0.0

    fluid_tags = np.unique(mesh.cell_tags[model.fluid_cells])
    chunk_size = 2048

    for tag in fluid_tags:
        reg = model.cell_tag_to_region[int(tag)]
        inv_K = 1.0 / float(reg["K"])
        inv_rho = 1.0 / float(reg["rho"])
        allow_sponge = (not sponge_region_tags) or (int(tag) in sponge_region_tags)

        c_indices = model.fluid_cells[mesh.cell_tags[model.fluid_cells] == tag]
        for start in range(0, len(c_indices), chunk_size):
            batch = c_indices[start : start + chunk_size]
            g_nodes = mesh.cells[batch]
            f_nodes = model.global_to_fluid[g_nodes]
            coords_e = mesh.nodes[g_nodes]

            detJ, j00, j01, j10, j11 = _element_jacobians(coords_e, dN_xi, dN_eta)
            dN_dx, dN_dy = _phys_grads(dN_xi, dN_eta, j00, j01, j10, j11)
            wdet = detJ * w_q[None, :]

            Me = np.einsum("eq,qa,qb->eab", inv_K * wdet, N_q, N_q)
            Ke = np.einsum("eq,eqa,eqb->eab", inv_rho * wdet, dN_dx, dN_dx) + np.einsum(
                "eq,eqa,eqb->eab", inv_rho * wdet, dN_dy, dN_dy
            )

            if lumping in ("gll", "cjt"):
                assert w_nod is not None and dN_xi_nod is not None and dN_eta_nod is not None
                detJ_nod, *_ = _element_jacobians(coords_e, dN_xi_nod, dN_eta_nod)
                ml_e = inv_K * detJ_nod * w_nod[None, :]
            elif lumping == "row_sum":
                ml_e = np.sum(Me, axis=2)
            elif lumping == "hrz":
                m_tot = np.sum(Me, axis=(1, 2))
                m_diag = np.diagonal(Me, axis1=1, axis2=2)
                s_diag = np.sum(m_diag, axis=1)
                ml_e = m_diag * (m_tot / s_diag)[:, None]
            else:
                raise ValueError(f"Unsupported fluid mass lumping '{lumping}'")

            if np.any(~np.isfinite(ml_e) | (ml_e <= 0.0)):
                raise ValueError(
                    f"Non-positive or non-finite lumped fluid mass encountered with lumping='{lumping}' "
                    f"on cell_type='{ct}' (min={float(np.min(ml_e)):g})"
                )
            np.add.at(m_lump, f_nodes, ml_e)
            inv_sqrt_m = 1.0 / np.sqrt(ml_e)
            elem_bk_p = max(elem_bk_p, _max_elem_eig(Ke, inv_sqrt_m))

            rr = np.repeat(f_nodes, n_loc, axis=1).ravel()
            cc = np.tile(f_nodes, (1, n_loc)).ravel()
            m_chunk = sp.coo_matrix((Me.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
            k_chunk = sp.coo_matrix((Ke.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
            M_p = m_chunk if M_p is None else M_p + m_chunk
            K_p = k_chunk if K_p is None else K_p + k_chunk

            g_q = (
                sponge_eval(np.einsum("qa,ead->eqd", N_q, coords_e))
                if allow_sponge
                else np.zeros((len(batch), len(w_q)), dtype=np.float64)
            )
            if np.any(g_q != 0.0) and (alpha_sp > 0.0 or beta_sp > 0.0):
                De = np.zeros((len(batch), n_loc, n_loc), dtype=np.float64)
                if alpha_sp > 0.0:
                    De += np.einsum("eq,qa,qb->eab", alpha_sp * inv_K * g_q * wdet, N_q, N_q)
                if beta_sp > 0.0:
                    gw = beta_sp * inv_rho * g_q * wdet
                    De += np.einsum("eq,eqa,eqb->eab", gw, dN_dx, dN_dx) + np.einsum(
                        "eq,eqa,eqb->eab", gw, dN_dy, dN_dy
                    )
                elem_bd_p = max(elem_bd_p, _max_elem_eig(De, inv_sqrt_m))
                d_chunk = sp.coo_matrix((De.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
                d_chunk.eliminate_zeros()
                D_p = d_chunk if D_p is None else D_p + d_chunk

    # First-order Sommerfeld radiation boundary integrals: int (1 / (rho * c)) psi z ds
    xi_1d, w_1d = leggauss(6)
    N_1d, dN_1d = _eval_edge_basis_1d(mesh.degree, xi_1d)
    n_edge = N_1d.shape[1]

    for bc in model.spec.fluid_boundaries:
        if bc.kind != "radiation":
            continue
        f_idx = mesh.facet_indices(bc.physical_group)
        if len(f_idx) == 0:
            continue
        facets = mesh.facets[f_idx]
        adj_cells = _facet_adjacent_cells(mesh, facets, model.fluid_cells)
        valid = adj_cells >= 0
        if not np.any(valid):
            continue
        facets = facets[valid]
        adj_cells = adj_cells[valid]
        f_nodes = model.global_to_fluid[facets]
        coords_f = mesh.nodes[facets]  # (F, n_edge, 2)
        dxdxi = np.einsum("qa,ead->eqd", dN_1d, coords_f)
        ds_q = np.linalg.norm(dxdxi, axis=2)  # (F, Q)
        inv_zc = np.array(
            [
                1.0
                / (
                    float(model.cell_tag_to_region[int(mesh.cell_tags[ci])]["rho"])
                    * float(
                        model.cell_tag_to_region[int(mesh.cell_tags[ci])].get(
                            "c_fluid",
                            model.cell_tag_to_region[int(mesh.cell_tags[ci])].get("c_L"),
                        )
                    )
                )
                for ci in adj_cells
            ],
            dtype=np.float64,
        )
        De_rad = np.einsum("eq,qa,qb->eab", inv_zc[:, None] * ds_q * w_1d[None, :], N_1d, N_1d)
        rr = np.repeat(f_nodes, n_edge, axis=1).ravel()
        cc = np.tile(f_nodes, (1, n_edge)).ravel()
        d_chunk = sp.coo_matrix((De_rad.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
        d_chunk.eliminate_zeros()
        D_p = d_chunk if D_p is None else D_p + d_chunk
        D_p_rad = d_chunk if D_p_rad is None else D_p_rad + d_chunk

    if M_p is None:
        M_p = sp.csr_matrix((nf_all, nf_all), dtype=np.float64)
    if K_p is None:
        K_p = sp.csr_matrix((nf_all, nf_all), dtype=np.float64)
    if D_p is None:
        D_p = sp.csr_matrix((nf_all, nf_all), dtype=np.float64)
    else:
        D_p.eliminate_zeros()
    if D_p_rad is not None and D_p_rad.nnz > 0:
        # Weyl upper bound: λ_max(D_vol + D_rad) <= λ_max(D_vol) + λ_max(D_rad)
        elem_bd_p += operator_bound(D_p_rad, m_lump)

    return M_p, m_lump, K_p, D_p, elem_bk_p, elem_bd_p


def _assemble_curved_interface_coupling(model: UnstructuredWaveModel) -> sp.csr_matrix:
    """Assemble curved fluid-solid coupling ``C_full`` ``(n_solid_all_dofs, n_fluid_all_dofs)``."""
    ns_all = model.n_solid_all_dofs
    nf_all = model.n_fluid_all_dofs
    if ns_all == 0 or nf_all == 0:
        return sp.csr_matrix((ns_all, nf_all), dtype=np.float64)

    mesh = model.mesh
    is_solid_cell = np.zeros(mesh.n_cells, dtype=bool)
    is_fluid_cell = np.zeros(mesh.n_cells, dtype=bool)
    is_solid_cell[model.solid_cells] = True
    is_fluid_cell[model.fluid_cells] = True

    iface_edges, solid_cells = _discover_fluid_solid_edges(mesh, is_solid_cell, is_fluid_cell)
    if len(iface_edges) == 0:
        return sp.csr_matrix((ns_all, nf_all), dtype=np.float64)

    xi_1d, w_1d = leggauss(6)
    N_1d, dN_1d = _eval_edge_basis_1d(mesh.degree, xi_1d)
    n_edge = N_1d.shape[1]

    coords_e = mesh.nodes[iface_edges]  # (F, n_edge, 2)
    # Tangent vector tau = dx/dxi: (F, Q, 2)
    tau = np.einsum("qa,ead->eqd", dN_1d, coords_e)
    ds = np.linalg.norm(tau, axis=2)  # (F, Q)
    # Candidate outward normal = (tau_y, -tau_x) / ||tau||
    n_vec = np.stack([tau[:, :, 1], -tau[:, :, 0]], axis=2) / ds[:, :, None]

    # Orient strictly from solid cell interior into fluid cell
    n_corners = 3 if mesh.cell_type.startswith("tri") else 4
    solid_centroids = np.mean(mesh.nodes[mesh.cells[solid_cells, :n_corners]], axis=1)  # (F, 2)
    edge_mids = np.mean(coords_e[:, :2, :], axis=1)  # (F, 2)
    mid_normal = np.mean(n_vec, axis=1)  # (F, 2)
    dot_out = np.sum((edge_mids - solid_centroids) * mid_normal, axis=1)
    flip = dot_out < 0.0
    n_vec[flip] *= -1.0

    # C_e[f, 2*a + d, b] = sum_q w_q * ds[f,q] * n_vec[f,q,d] * N_1d[q,a] * N_1d[q,b]
    wds_n = (w_1d[None, :] * ds)[:, :, None] * n_vec  # (F, Q, 2)
    Cx = np.einsum("eq,qa,qb->eab", wds_n[:, :, 0], N_1d, N_1d)  # (F, n_edge, n_edge)
    Cy = np.einsum("eq,qa,qb->eab", wds_n[:, :, 1], N_1d, N_1d)

    s_nodes = model.global_to_solid[iface_edges]  # (F, n_edge)
    f_nodes = model.global_to_fluid[iface_edges]  # (F, n_edge)

    rx = np.repeat(2 * s_nodes, n_edge, axis=1).ravel()
    ry = np.repeat(2 * s_nodes + 1, n_edge, axis=1).ravel()
    cc = np.tile(f_nodes, (1, n_edge)).ravel()

    rows = np.concatenate([rx, ry])
    cols = np.concatenate([cc, cc])
    vals = np.concatenate([Cx.ravel(), Cy.ravel()])
    C_full = sp.coo_matrix((vals, (rows, cols)), shape=(ns_all, nf_all)).tocsr()
    C_full.eliminate_zeros()
    return C_full


# ---------------------------------------------------------------------------
# Sources & Forcing Vectors
# ---------------------------------------------------------------------------
def _source_boundary_group(cfg: Mapping[str, Any]) -> str:
    group = cfg.get("source_physical_group") or cfg.get("source_boundary")
    return "top" if not group or str(group).strip().lower() == "auto" else str(group)


def _boundary_phase_nodes(
    mesh: UnstructuredMesh, group: str, node_map: np.ndarray, cells: np.ndarray, phase: str
) -> np.ndarray:
    """Validate requested BCs against actual cell edges, not just touching nodes."""
    indices = mesh.facet_indices(group)
    facets = mesh.facets[indices]
    valid = _facet_adjacent_cells(mesh, facets, cells) >= 0
    if not np.any(valid):
        raise ValueError(
            f"Boundary Physical Group '{group}' has no facets adjacent to {phase} cells"
        )
    return np.unique(node_map[facets[valid]].ravel())


def _nearest_boundary_point(edges: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Project onto straight edges and test all stationary points of curved edges."""
    left, right = edges[:, 0], edges[:, 1]
    chord = right - left
    length_sq = np.einsum("ij,ij->i", chord, chord)
    if np.any(length_sq <= 0.0):
        raise ValueError("Degenerate source boundary edge")
    t = np.clip(np.einsum("ij,ij->i", target - left, chord) / length_sq, 0.0, 1.0)
    projected = left + t[:, None] * chord
    if edges.shape[1] == 2:
        return projected[np.argmin(np.sum((projected - target) ** 2, axis=1))]

    # On [-1, 1], x(s) = mid + b*s + a*s^2. The distance derivative is cubic.
    # Subdivision of a straight line can leave roundoff-scale curvature.
    mid = edges[:, 2]
    a = 0.5 * (left + right) - mid
    b = 0.5 * chord
    curved = np.sum(a * a, axis=1) > 1e-26 * length_sq
    for i in np.flatnonzero(curved):
        u, v, w = a[i], b[i], mid[i] - target
        roots = np.roots([2 * (u @ u), 3 * (u @ v), v @ v + 2 * (u @ w), v @ w])
        params = [-1.0, 1.0, *(r.real for r in roots if abs(r.imag) < 1e-10 and abs(r.real) <= 1.0)]
        s = np.asarray(params)[:, None]
        candidates = mid[i] + s * (v + s * u)
        projected[i] = candidates[np.argmin(np.sum((candidates - target) ** 2, axis=1))]
    return projected[np.argmin(np.sum((projected - target) ** 2, axis=1))]


def _resolve_unstructured_source(
    cfg: Mapping[str, Any], mesh: UnstructuredMesh, boundary: np.ndarray | None = None
) -> dict[str, Any]:
    """Resolve one source location and boundary for elimination and assembly alike."""
    resolved = dict(cfg)
    kind = str(cfg.get("source_kind", "traction")).strip().lower()
    boundary_source = kind in ("traction", "acoustic_pressure", "acoustic_normal_acceleration")
    if boundary_source:
        group = _source_boundary_group(cfg)
        resolved["source_physical_group"] = group
        if boundary is None:
            boundary = mesh.facets[mesh.facet_indices(group)]
        if len(boundary) == 0:
            raise ValueError(f"Source Physical Group '{group}' has no 1D facets")

    center = cfg.get("source_center")
    if center is not None:
        center = np.asarray(center, dtype=np.float64)
        if center.shape != (2,) or not np.isfinite(center).all():
            raise ValueError("excitation.source_center must be a finite [x, y] pair")
    elif cfg.get("source_x") is not None and cfg.get("source_y") is not None:
        # Preserve explicitly positioned profiles, including intentionally
        # off-boundary centers. Only infer/project coordinates that were omitted.
        center = np.array([cfg["source_x"], cfg["source_y"]], dtype=np.float64)
    elif boundary is not None:
        # Choose the midpoint of the boundary envelope, then project onto its
        # isoparametric edges. This works for horizontal/vertical and curved
        # boundaries, including disconnected top edges on a notched plate.
        points = mesh.nodes[np.unique(boundary)]
        target = 0.5 * (points.min(axis=0) + points.max(axis=0))
        for axis, key in enumerate(("source_x", "source_y")):
            if cfg.get(key) is not None:
                target[axis] = float(cfg[key])
        center = _nearest_boundary_point(mesh.nodes[boundary], target)
    elif str(cfg.get("spatial_profile", "gaussian")) == "uniform":
        center = np.zeros(2)
    else:
        raise ValueError(
            f"source_kind='{kind}' requires excitation.source_center (or source_x and source_y)"
        )
    if not np.isfinite(center).all():
        raise ValueError("Source coordinates must be finite")
    resolved["source_kind"] = kind
    resolved["source_center"] = [float(v) for v in center]
    resolved["source_x"], resolved["source_y"] = resolved["source_center"]
    return resolved


def _assemble_unstructured_forcing(
    model: UnstructuredWaveModel,
    M_p_full: sp.csr_matrix,
    K_p_full: sp.csr_matrix,
    D_p_full: sp.csr_matrix,
    C_full: sp.csr_matrix,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Assemble unit-amplitude forcing vectors and Dirichlet pressure lifting."""
    cfg = model.cfg
    mesh = model.mesh
    kind = str(cfg["source_kind"]).strip().lower()
    ns_all = model.n_solid_all_dofs
    nf_all = model.n_fluid_all_dofs

    F_s_full = np.zeros(ns_all, dtype=np.float64)
    F_p0_full = np.zeros(nf_all, dtype=np.float64)
    pres_vec: np.ndarray | None = None

    xi_1d, w_1d = leggauss(6)
    N_1d, dN_1d = _eval_edge_basis_1d(mesh.degree, xi_1d)

    region_tags = {reg["name"]: tag for tag, reg in model.cell_tag_to_region.items()}
    profile = str(cfg.get("spatial_profile") or "gaussian").strip().lower()
    width = float(cfg.get("excitation_width") or 0.0)
    sigma = width / 3.0 if width > 0.0 else 0.0
    src_center_raw = cfg.get("source_center")
    if src_center_raw is not None:
        src_c = np.array([float(src_center_raw[0]), float(src_center_raw[1])], dtype=np.float64)
    else:
        src_c = np.array([float(cfg.get("source_x", 0.0)), float(model.load_y)], dtype=np.float64)

    def _spatial_env(pts: np.ndarray) -> np.ndarray:
        if profile == "uniform" or sigma <= 0.0:
            return np.ones(pts.shape[:-1], dtype=np.float64)
        d2 = (pts[..., 0] - src_c[0]) ** 2 + (pts[..., 1] - src_c[1]) ** 2
        return np.exp(-0.5 * d2 / (sigma * sigma))

    if kind == "traction":
        facets, adj = model.source_facets, model.source_cells
        assert facets is not None and adj is not None
        s_nodes = model.global_to_solid[facets]
        coords_f = mesh.nodes[facets]
        pts_q = np.einsum("qa,ead->eqd", N_1d, coords_f)
        tau = np.einsum("qa,ead->eqd", dN_1d, coords_f)
        ds = np.linalg.norm(tau, axis=2)
        env = _spatial_env(pts_q)

        orient = str(cfg.get("source_orientation") or "global").strip().lower()
        if orient == "global":
            fx = float(cfg.get("source_fx", 0.0))
            fy = float(cfg.get("source_fy", -1.0))
            norm = math.hypot(fx, fy)
            fx, fy = fx / norm, fy / norm
            dir_q = np.broadcast_to(np.array([fx, fy]), pts_q.shape).copy()
        else:
            n_corners = 3 if mesh.cell_type.startswith("tri") else 4
            centroids = np.mean(mesh.nodes[mesh.cells[adj, :n_corners]], axis=1)
            mids = np.mean(coords_f[:, :2, :], axis=1)
            n_q = np.stack([tau[:, :, 1], -tau[:, :, 0]], axis=2) / ds[:, :, None]
            flip = np.sum((mids - centroids) * np.mean(n_q, axis=1), axis=1) < 0.0
            n_q[flip] *= -1.0
            if orient == "inward_normal":
                dir_q = -n_q
            elif orient == "normal":
                dir_q = n_q
            elif orient == "tangent":
                # Oriented unit tangent (90 deg CCW from outward normal) stays consistent across flipped edges.
                dir_q = np.stack([-n_q[:, :, 1], n_q[:, :, 0]], axis=2)
            else:
                raise ValueError(
                    f"Unknown source_orientation {orient!r}; choose global|normal|inward_normal|tangent"
                )

        wds_env = w_1d[None, :] * ds * env
        fe_x = np.einsum("eq,qa->ea", wds_env * dir_q[:, :, 0], N_1d)
        fe_y = np.einsum("eq,qa->ea", wds_env * dir_q[:, :, 1], N_1d)
        np.add.at(F_s_full, 2 * s_nodes, fe_x)
        np.add.at(F_s_full, 2 * s_nodes + 1, fe_y)

    elif kind in ("body_force", "acoustic_volume"):
        solid = kind == "body_force"
        if solid and profile == "gaussian" and sigma <= 0.0:
            raise ValueError("Gaussian body_force requires positive excitation_width")
        target_cells = model.solid_cells if solid else model.fluid_cells
        if cfg.get("source_region") is not None:
            target_cells = target_cells[
                mesh.cell_tags[target_cells] == region_tags[str(cfg["source_region"])]
            ]
        if not len(target_cells):
            raise ValueError(f"No matching cells for {kind} source")

        # Bound quadrature workspace independently of mesh size. The uniform solid
        # load is a resultant per out-of-plane length, distributed over its area.
        xi_q, eta_q, w_q = reference_quadrature(mesh.cell_type)
        N_q, dN_xi, dN_eta = eval_reference_basis(mesh.cell_type, xi_q, eta_q)
        nodes = model.global_to_solid if solid else model.global_to_fluid
        load = np.zeros(ns_all // 2, dtype=np.float64) if solid else F_p0_full
        for start in range(0, len(target_cells), 2048):
            g_nodes = mesh.cells[target_cells[start : start + 2048]]
            coords_e = mesh.nodes[g_nodes]
            detJ, *_ = _element_jacobians(coords_e, dN_xi, dN_eta)
            weights = detJ * w_q[None, :]
            if profile == "gaussian" and sigma > 0.0:
                pts_q = np.einsum("qa,ead->eqd", N_q, coords_e)
                weights *= _spatial_env(pts_q) / (2.0 * math.pi * sigma * sigma)
            np.add.at(load, nodes[g_nodes], weights @ N_q)
        if solid:
            fx, fy = float(cfg.get("source_fx", 0.0)), float(cfg.get("source_fy", -1.0))
            norm = math.hypot(fx, fy)
            if profile == "uniform":
                load /= load.sum()
            F_s_full[0::2] = (fx / norm) * load
            F_s_full[1::2] = (fy / norm) * load

    elif kind == "acoustic_normal_acceleration":
        facets = model.source_facets
        assert facets is not None
        f_nodes = model.global_to_fluid[facets]
        coords_f = mesh.nodes[facets]
        pts_q = np.einsum("qa,ead->eqd", N_1d, coords_f)
        ds = np.linalg.norm(np.einsum("qa,ead->eqd", dN_1d, coords_f), axis=2)
        fe = np.einsum("eq,qa->ea", w_1d[None, :] * ds * _spatial_env(pts_q), N_1d)
        np.add.at(F_p0_full, f_nodes, fe)

    elif kind == "acoustic_pressure":
        assert model.source_facets is not None
        f_nodes_all = np.unique(model.global_to_fluid[model.source_facets])
        pres_vec = np.zeros(nf_all, dtype=np.float64)
        pts_d = mesh.nodes[model.fluid_node_ids[f_nodes_all]]
        pres_vec[f_nodes_all] = _spatial_env(pts_d)
        # Apply Dirichlet lifting to F_s and F_p
        if ns_all > 0 and C_full.nnz > 0:
            F_s_full -= C_full @ pres_vec
        F_p0_full -= K_p_full @ pres_vec
    else:
        raise ValueError(f"Unsupported source_kind '{kind}'")

    # Restrict forcing to free solid and free fluid DOFs
    F_s_vec = F_s_full[model.free_s_idx] if ns_all > 0 and np.any(F_s_full != 0.0) else None
    F_p0_vec = F_p0_full[model.free_p_idx] if nf_all > 0 and np.any(F_p0_full != 0.0) else None

    F_p_ddp_vec: np.ndarray | None = None
    F_p_dp_vec: np.ndarray | None = None
    if pres_vec is not None and model.n_fluid_dofs > 0:
        lift_m = (M_p_full @ pres_vec)[model.free_p_idx]
        lift_d = (D_p_full @ pres_vec)[model.free_p_idx]
        if np.any(lift_m != 0.0):
            F_p_ddp_vec = lift_m
        if np.any(lift_d != 0.0):
            F_p_dp_vec = lift_d

    return F_s_vec, F_p0_vec, F_p_ddp_vec, F_p_dp_vec, pres_vec


# ---------------------------------------------------------------------------
# Exact 2D Isoparametric Point Sensor Inversion
# ---------------------------------------------------------------------------
def _invert_point_in_cell(
    cell_type: str,
    coords_e: np.ndarray,  # (n_loc, 2)
    target_xy: np.ndarray,  # (2,)
    *,
    tol: float = 1e-11,
    inside_tol: float = 1e-6,
    max_iter: int = 16,
) -> tuple[bool, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Invert ``x_e(xi, eta) = target_xy`` via 2D Newton iteration.

    Returns ``(is_inside, xi, eta, N, dN_dx, dN_dy)``.
    """
    xi = 1.0 / 3.0 if cell_type.startswith("tri") else 0.0
    eta = 1.0 / 3.0 if cell_type.startswith("tri") else 0.0

    for _ in range(max_iter):
        N, dN_xi, dN_eta = eval_reference_basis(cell_type, np.array(xi), np.array(eta))
        xy = N @ coords_e
        res = target_xy - xy
        if float(np.hypot(res[0], res[1])) < tol:
            break
        J00 = float(dN_xi @ coords_e[:, 0])
        J01 = float(dN_eta @ coords_e[:, 0])
        J10 = float(dN_xi @ coords_e[:, 1])
        J11 = float(dN_eta @ coords_e[:, 1])
        det = J00 * J11 - J01 * J10
        if abs(det) < 1e-30:
            return False, xi, eta, N, np.zeros_like(N), np.zeros_like(N)
        dxi = (J11 * res[0] - J01 * res[1]) / det
        deta = (-J10 * res[0] + J00 * res[1]) / det
        xi += dxi
        eta += deta
        if max(abs(dxi), abs(deta)) < tol:
            break

    N, dN_xi, dN_eta = eval_reference_basis(cell_type, np.array(xi), np.array(eta))
    xy = N @ coords_e
    scale = float(np.max(np.ptp(coords_e, axis=0))) + 1e-30
    if float(np.hypot(target_xy[0] - xy[0], target_xy[1] - xy[1])) > 1e-5 * scale:
        return False, xi, eta, N, np.zeros_like(N), np.zeros_like(N)

    if cell_type.startswith("tri"):
        inside = xi >= -inside_tol and eta >= -inside_tol and (xi + eta) <= 1.0 + inside_tol
    else:
        inside = (-1.0 - inside_tol <= xi <= 1.0 + inside_tol) and (
            -1.0 - inside_tol <= eta <= 1.0 + inside_tol
        )
    if not inside:
        return False, xi, eta, N, np.zeros_like(N), np.zeros_like(N)

    J00 = float(dN_xi @ coords_e[:, 0])
    J01 = float(dN_eta @ coords_e[:, 0])
    J10 = float(dN_xi @ coords_e[:, 1])
    J11 = float(dN_eta @ coords_e[:, 1])
    det = J00 * J11 - J01 * J10
    dN_dx = (J11 * dN_xi - J10 * dN_eta) / det
    dN_dy = (-J01 * dN_xi + J00 * dN_eta) / det
    return True, xi, eta, N, dN_dx, dN_dy


def _assemble_unstructured_sensors(
    model: UnstructuredWaveModel,
    pres_vec: np.ndarray | None,
) -> tuple[
    sp.csr_matrix | None,
    sp.csr_matrix | None,
    sp.csr_matrix | None,
    sp.csr_matrix | None,
    sp.csr_matrix | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Build exact isoparametric sparse sensor projection operators."""
    coords = model.sensor_coords
    n_sens = len(coords)
    obs = model.observable
    on_fluid = obs in ("pressure", "particle_velocity")
    mesh = model.mesh

    if n_sens == 0:
        z_s = sp.csr_matrix((0, model.n_solid_dofs), dtype=np.float64)
        z_f = sp.csr_matrix((0, model.n_fluid_dofs), dtype=np.float64)
        if on_fluid:
            return None, None, z_f, z_f.copy(), z_f.copy(), None, None, None
        return z_s, z_s.copy(), None, None, None, None, None, None

    cand_cells = model.fluid_cells if on_fluid else model.solid_cells
    if model.spec.sensors.region is not None:
        rtag = model.sensor_region["tag"]
        cand_cells = cand_cells[mesh.cell_tags[cand_cells] == rtag]
    if len(cand_cells) == 0:
        raise ValueError(
            f"No {'fluid' if on_fluid else 'solid'} cells available for sensor observable '{obs}'"
        )

    n_corners = 3 if mesh.cell_type.startswith("tri") else 4
    centroids = np.mean(mesh.nodes[mesh.cells[cand_cells, :n_corners]], axis=1)
    tree = cKDTree(centroids)
    k_try = min(32, len(cand_cells))
    cand_bboxes: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    def _locate_cell(
        pt: np.ndarray,
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray] | None:
        nonlocal cand_bboxes
        _, idxs = tree.query(pt, k=k_try)
        tried = np.atleast_1d(idxs)
        for idx in tried:
            ci = int(cand_cells[int(idx)])
            ok, _, _, N, dN_dx, dN_dy = _invert_point_in_cell(
                mesh.cell_type, mesh.nodes[mesh.cells[ci]], pt
            )
            if ok:
                return ci, N, dN_dx, dN_dy
        # Graded meshes can place >32 fine defect cells closer by centroid than the
        # containing coarse cell; fall back lazily to cell bounding boxes.
        if cand_bboxes is None:
            pts_c = mesh.nodes[mesh.cells[cand_cells]]
            cand_bboxes = (
                pts_c[:, :, 0].min(axis=1),
                pts_c[:, :, 0].max(axis=1),
                pts_c[:, :, 1].min(axis=1),
                pts_c[:, :, 1].max(axis=1),
            )
        xmin, xmax, ymin, ymax = cand_bboxes
        tol = 1e-6 * max(mesh.quality.h_max, 1e-12)
        box_hits = np.flatnonzero(
            (pt[0] >= xmin - tol)
            & (pt[0] <= xmax + tol)
            & (pt[1] >= ymin - tol)
            & (pt[1] <= ymax + tol)
        )
        tried_set = {int(i) for i in tried}
        for idx in box_hits:
            if int(idx) in tried_set:
                continue
            ci = int(cand_cells[int(idx)])
            ok, _, _, N, dN_dx, dN_dy = _invert_point_in_cell(
                mesh.cell_type, mesh.nodes[mesh.cells[ci]], pt
            )
            if ok:
                return ci, N, dN_dx, dN_dy
        return None

    # Record the actual cell used for each projection. In the absence of an
    # explicit region selector a line of sensors can span multiple materials.
    sensor_tags = np.empty(n_sens, dtype=np.int64)

    def _record_regions() -> None:
        model.sensor_regions = tuple(model.cell_tag_to_region[int(t)]["name"] for t in sensor_tags)
        if np.all(sensor_tags == sensor_tags[0]):
            model.sensor_region = model.cell_tag_to_region[int(sensor_tags[0])]
        else:
            model.sensor_region = {"name": "multiple"}

    if not on_fluid:
        # Map full solid DOF -> free solid DOF (-1 if constrained)
        s_full_to_free = np.full(model.n_solid_all_dofs, -1, dtype=np.int64)
        s_full_to_free[model.free_s_idx] = np.arange(model.n_solid_dofs, dtype=np.int64)
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []

        for si, pt in enumerate(coords):
            hit = _locate_cell(pt)
            if hit is None:
                raise ValueError(
                    f"Sensor {si} at ({pt[0]:g}, {pt[1]:g}) m does not lie inside any "
                    f"matching solid cell"
                )
            ci, N, _, _ = hit
            sensor_tags[si] = mesh.cell_tags[ci]
            s_nodes = model.global_to_solid[mesh.cells[ci]]
            for a, sn in enumerate(s_nodes):
                w = float(N[a])
                if w == 0.0:
                    continue
                fx = int(s_full_to_free[2 * sn])
                fy = int(s_full_to_free[2 * sn + 1])
                if fx >= 0:
                    rows.append(2 * si)
                    cols.append(fx)
                    vals.append(w)
                if fy >= 0:
                    rows.append(2 * si + 1)
                    cols.append(fy)
                    vals.append(w)
        S_disp = sp.coo_matrix((vals, (rows, cols)), shape=(2 * n_sens, model.n_solid_dofs)).tocsr()
        S_disp.eliminate_zeros()
        _record_regions()
        return S_disp, S_disp.copy(), None, None, None, None, None, None

    # Fluid-side sensors: pressure and particle velocity (-1/rho * grad)
    f_full_to_free = np.full(model.n_fluid_all_dofs, -1, dtype=np.int64)
    f_full_to_free[model.free_p_idx] = np.arange(model.n_fluid_dofs, dtype=np.int64)

    p_rows: list[int] = []
    p_cols: list[int] = []
    p_vals: list[float] = []
    gx_rows: list[int] = []
    gx_cols: list[int] = []
    gx_vals: list[float] = []
    gy_rows: list[int] = []
    gy_cols: list[int] = []
    gy_vals: list[float] = []

    sens_p_off = np.zeros(n_sens, dtype=np.float64) if pres_vec is not None else None
    sens_gx_off = np.zeros(n_sens, dtype=np.float64) if pres_vec is not None else None
    sens_gy_off = np.zeros(n_sens, dtype=np.float64) if pres_vec is not None else None

    for si, pt in enumerate(coords):
        hit = _locate_cell(pt)
        if hit is None:
            raise ValueError(
                f"Sensor {si} at ({pt[0]:g}, {pt[1]:g}) m does not lie inside any "
                "matching fluid cell"
            )
        ci, N, dN_dx, dN_dy = hit
        sensor_tags[si] = mesh.cell_tags[ci]
        inv_rho = 1.0 / float(model.cell_tag_to_region[int(mesh.cell_tags[ci])]["rho"])
        f_nodes = model.global_to_fluid[mesh.cells[ci]]
        for a, fn in enumerate(f_nodes):
            w = float(N[a])
            wx = -inv_rho * float(dN_dx[a])
            wy = -inv_rho * float(dN_dy[a])
            free_id = int(f_full_to_free[fn])
            if free_id >= 0:
                if w != 0.0:
                    p_rows.append(si)
                    p_cols.append(free_id)
                    p_vals.append(w)
                if wx != 0.0:
                    gx_rows.append(si)
                    gx_cols.append(free_id)
                    gx_vals.append(wx)
                if wy != 0.0:
                    gy_rows.append(si)
                    gy_cols.append(free_id)
                    gy_vals.append(wy)
            elif pres_vec is not None:
                pv = float(pres_vec[fn])
                assert sens_p_off is not None
                assert sens_gx_off is not None
                assert sens_gy_off is not None
                sens_p_off[si] += w * pv
                sens_gx_off[si] += wx * pv
                sens_gy_off[si] += wy * pv

    S_pres = sp.coo_matrix((p_vals, (p_rows, p_cols)), shape=(n_sens, model.n_fluid_dofs)).tocsr()
    S_pvel_x = sp.coo_matrix(
        (gx_vals, (gx_rows, gx_cols)), shape=(n_sens, model.n_fluid_dofs)
    ).tocsr()
    S_pvel_y = sp.coo_matrix(
        (gy_vals, (gy_rows, gy_cols)), shape=(n_sens, model.n_fluid_dofs)
    ).tocsr()
    S_pres.eliminate_zeros()
    S_pvel_x.eliminate_zeros()
    S_pvel_y.eliminate_zeros()

    if sens_p_off is not None and not np.any(sens_p_off != 0.0):
        sens_p_off = None
    if (
        sens_gx_off is not None
        and sens_gy_off is not None
        and not (np.any(sens_gx_off != 0.0) or np.any(sens_gy_off != 0.0))
    ):
        sens_gx_off = None
        sens_gy_off = None

    _record_regions()
    return None, None, S_pres, S_pvel_x, S_pvel_y, sens_p_off, sens_gx_off, sens_gy_off


# ---------------------------------------------------------------------------
# Model Construction & Public Assembly Entrypoint
# ---------------------------------------------------------------------------
def build_unstructured_model(
    cfg: Mapping[str, Any],
    summary: Mapping[str, Any],
    spec: IrregularGeometrySpec,
    mesh: UnstructuredMesh,
) -> UnstructuredWaveModel:
    """Bind material regions, BCs, and sensors onto ``mesh`` into an :class:`UnstructuredWaveModel`."""
    if mesh.cell_type == "tri6" and spec.lumping == "cjt":
        mesh = _enrich_tri6_to_tri7(mesh)
    region_tags: dict[str, int] = {}
    cell_tag_to_region: dict[int, dict[str, Any]] = {}
    for rspec in spec.regions:
        tag = (
            rspec.physical_tag
            if rspec.physical_tag is not None
            else mesh.physical_tag(rspec.name, dim=2)
        )
        if rspec.name in region_tags:
            raise ValueError(f"Duplicate material region name {rspec.name!r}")
        if tag in cell_tag_to_region:
            raise ValueError(f"Multiple material regions resolve to 2D Physical Group tag {tag}")
        region_tags[rspec.name] = int(tag)
        cell_tag_to_region[int(tag)] = {**rspec.material, "name": rspec.name, "tag": int(tag)}

    mesh_tags = set(map(int, np.unique(mesh.cell_tags)))
    missing_tags = sorted(mesh_tags - set(cell_tag_to_region))
    if missing_tags:
        raise ValueError(
            f"Mesh contains 2D cell Physical Group tag(s) {missing_tags} with no assigned "
            "material in structure.regions"
        )

    unused_tags = sorted(set(cell_tag_to_region) - mesh_tags)
    if unused_tags:
        raise ValueError(f"Configured 2D Physical Group tag(s) {unused_tags} have no mesh cells")
    fluid_tags = [tag for tag, reg in cell_tag_to_region.items() if reg.get("is_acoustic")]
    is_fluid_cell = np.isin(mesh.cell_tags, fluid_tags)
    solid_cells = np.flatnonzero(~is_fluid_cell)
    fluid_cells = np.flatnonzero(is_fluid_cell)

    solid_node_ids = (
        np.unique(mesh.cells[solid_cells].ravel())
        if len(solid_cells) > 0
        else np.zeros(0, dtype=np.int64)
    )
    fluid_node_ids = (
        np.unique(mesh.cells[fluid_cells].ravel())
        if len(fluid_cells) > 0
        else np.zeros(0, dtype=np.int64)
    )

    global_to_solid = np.full(mesh.n_nodes, -1, dtype=np.int64)
    global_to_solid[solid_node_ids] = np.arange(len(solid_node_ids), dtype=np.int64)
    global_to_fluid = np.full(mesh.n_nodes, -1, dtype=np.int64)
    global_to_fluid[fluid_node_ids] = np.arange(len(fluid_node_ids), dtype=np.int64)

    # Solid Dirichlet elimination
    ns_all = 2 * len(solid_node_ids)
    solid_fixed_mask = np.zeros(ns_all, dtype=bool)
    for bc in spec.solid_boundaries:
        s_nodes = _boundary_phase_nodes(
            mesh, bc.physical_group, global_to_solid, solid_cells, "solid"
        )
        if bc.kind == "free":
            continue
        if bc.kind in ("fixed", "roller_x"):
            solid_fixed_mask[2 * s_nodes] = True
        if bc.kind in ("fixed", "roller_y"):
            solid_fixed_mask[2 * s_nodes + 1] = True
    free_s_idx = np.flatnonzero(~solid_fixed_mask).astype(np.int64)

    # Fluid Dirichlet elimination (pressure_release + acoustic_pressure) & BC/source conflicts
    nf_all = len(fluid_node_ids)
    fluid_fixed_mask = np.zeros(nf_all, dtype=bool)
    nonrigid_fluid_tags: dict[int, str] = {}
    for bc in spec.fluid_boundaries:
        f_nodes = _boundary_phase_nodes(
            mesh, bc.physical_group, global_to_fluid, fluid_cells, "fluid"
        )
        btag = mesh.physical_tag(bc.physical_group, dim=1)
        if bc.kind != "rigid":
            nonrigid_fluid_tags[btag] = bc.kind
        if bc.kind == "pressure_release":
            fluid_fixed_mask[f_nodes] = True

    src_kind = str(cfg.get("source_kind", "traction")).strip().lower()
    source_facets = source_cells = None
    if src_kind in ("traction", "acoustic_pressure", "acoustic_normal_acceleration"):
        pg = _source_boundary_group(cfg)
        source_facets = mesh.facets[mesh.facet_indices(pg)]
        allowed = solid_cells if src_kind == "traction" else fluid_cells
        if cfg.get("source_region") is not None:
            tag = region_tags[str(cfg["source_region"])]
            allowed = allowed[mesh.cell_tags[allowed] == tag]
        adjacent = _facet_adjacent_cells(mesh, source_facets, allowed)
        valid = adjacent >= 0
        if not np.any(valid):
            phase = "solid" if src_kind == "traction" else "fluid"
            raise ValueError(
                f"Source Physical Group '{pg}' has no facets adjacent to {phase} cells in the selected region"
            )
        source_facets, source_cells = source_facets[valid], adjacent[valid]
    cfg = _resolve_unstructured_source(cfg, mesh, source_facets)
    if src_kind in ("acoustic_pressure", "acoustic_normal_acceleration"):
        assert source_facets is not None
        f_nodes = np.unique(global_to_fluid[source_facets])
        src_tag = mesh.physical_tag(pg, dim=1)
        conflict = nonrigid_fluid_tags.get(src_tag)
        if conflict is not None:
            raise ValueError(
                f"A driven '{src_kind}' boundary ('{pg}') cannot also specify '{conflict}'"
            )
        if src_kind == "acoustic_pressure":
            if np.any(fluid_fixed_mask[f_nodes]):
                raise ValueError(
                    f"Driven acoustic_pressure boundary '{pg}' shares nodes with a "
                    "pressure_release boundary; keep Dirichlet pressure boundaries disjoint"
                )
            fluid_fixed_mask[f_nodes] = True

    free_p_idx = np.flatnonzero(~fluid_fixed_mask).astype(np.int64)
    if not (free_s_idx.size or free_p_idx.size):
        raise ValueError("Boundary conditions constrain all degrees of freedom")

    # Observable and sensor region resolution
    obs = spec.sensors.observable
    if obs == "auto":
        on_fluid = not len(solid_cells)
        if spec.sensors.region is not None:
            on_fluid = bool(cell_tag_to_region[region_tags[spec.sensors.region]].get("is_acoustic"))
        obs = "pressure" if on_fluid else "displacement"
    if obs in ("pressure", "particle_velocity") and len(fluid_cells) == 0:
        raise ValueError(f"sensor_observable='{obs}' requires at least one acoustic fluid region")
    if obs in ("displacement", "velocity") and len(solid_cells) == 0:
        raise ValueError(f"sensor_observable='{obs}' requires at least one solid region")

    sensor_reg: dict[str, Any]
    if spec.sensors.region is not None:
        rtag = region_tags[spec.sensors.region]
        sensor_reg = cell_tag_to_region[rtag]
    else:
        want_fl = obs in ("pressure", "particle_velocity")
        sensor_reg = next(
            r for r in cell_tag_to_region.values() if bool(r.get("is_acoustic", False)) == want_fl
        )

    sensor_coords = spec.sensors.coords
    sensor_x = (
        sensor_coords[:, 0].copy() if len(sensor_coords) > 0 else np.zeros(0, dtype=np.float64)
    )
    sensor_y = float(np.mean(sensor_coords[:, 1])) if len(sensor_coords) > 0 else 0.0

    src_c_raw = cfg.get("source_center")
    load_y = float(src_c_raw[1]) if src_c_raw is not None else float(cfg.get("source_y") or 0.0)

    # Build layout shim for sampled_time_grid / implicit / reporting
    f0 = float(cfg["f_center"])
    mesh_freq = float(cfg.get("max_frequency") or 3.0 * f0)
    bbox = mesh.quality.bbox
    plate_len = max(bbox[1] - bbox[0], bbox[3] - bbox[2])
    duration = float(cfg["duration"]) if cfg.get("duration") is not None else float(10.0 / f0)
    layout = UnstructuredLayout(
        duration=duration,
        mesh_frequency=mesh_freq,
        plate_length=plate_len,
        h_min=mesh.quality.h_min,
        h_max=mesh.quality.h_max,
    )

    return UnstructuredWaveModel(
        cfg=dict(cfg),
        summary=dict(summary),
        spec=spec,
        mesh=mesh,
        layout=layout,
        solid_node_ids=solid_node_ids,
        fluid_node_ids=fluid_node_ids,
        global_to_solid=global_to_solid,
        global_to_fluid=global_to_fluid,
        free_s_idx=free_s_idx,
        free_p_idx=free_p_idx,
        n_solid_all_dofs=ns_all,
        n_solid_dofs=len(free_s_idx),
        n_fluid_all_dofs=nf_all,
        n_fluid_dofs=len(free_p_idx),
        solid_cells=solid_cells,
        fluid_cells=fluid_cells,
        cell_tag_to_region=cell_tag_to_region,
        observable=obs,
        sensor_coords=sensor_coords,
        sensor_x=sensor_x,
        sensor_y=sensor_y,
        sensor_region=sensor_reg,
        load_y=load_y,
        source_facets=source_facets,
        source_cells=source_cells,
    )


def assemble_unstructured_operators(model: UnstructuredWaveModel) -> SparseWaveOperators:
    """Assemble full and free-DOF :class:`SparseWaveOperators` for ``model``."""
    from wavesimfem.sparse_ops import SparseWaveOperators

    region_tags = {reg["name"]: tag for tag, reg in model.cell_tag_to_region.items()}
    sponge_eval, sponge_tags = _build_sponge_evaluator(model.spec.sponge, model.mesh, region_tags)

    M_s_full, M_s_lump_full, K_s_full, D_s_full, elem_bk_s, elem_bd_s = _assemble_solid_matrices(
        model, sponge_eval, sponge_tags
    )
    M_p_full, M_p_lump_full, K_p_full, D_p_full, elem_bk_p, elem_bd_p = _assemble_fluid_matrices(
        model, sponge_eval, sponge_tags
    )
    C_full = _assemble_curved_interface_coupling(model)

    fs = model.free_s_idx
    fp = model.free_p_idx

    if len(fs) == model.n_solid_all_dofs:
        M_s, K_s, D_s = M_s_full, K_s_full, D_s_full
        M_s_lump = M_s_lump_full
    else:
        M_s = M_s_full[fs][:, fs].tocsr()
        K_s = K_s_full[fs][:, fs].tocsr()
        D_s = D_s_full[fs][:, fs].tocsr()
        M_s_lump = M_s_lump_full[fs].copy()

    if len(fp) == model.n_fluid_all_dofs:
        M_p, K_p, D_p = M_p_full, K_p_full, D_p_full
        M_p_lump = M_p_lump_full
    else:
        M_p = M_p_full[fp][:, fp].tocsr()
        K_p = K_p_full[fp][:, fp].tocsr()
        D_p = D_p_full[fp][:, fp].tocsr()
        M_p_lump = M_p_lump_full[fp].copy()

    if C_full.nnz > 0:
        C_s = C_full if len(fs) == model.n_solid_all_dofs else C_full[fs, :]
        C = (C_s if len(fp) == model.n_fluid_all_dofs else C_s[:, fp]).tocsr()
        C.eliminate_zeros()
    else:
        C = sp.csr_matrix((model.n_solid_dofs, model.n_fluid_dofs), dtype=np.float64)

    F_s_vec, F_p0_vec, F_p_ddp_vec, F_p_dp_vec, pres_vec = _assemble_unstructured_forcing(
        model, M_p_full, K_p_full, D_p_full, C_full
    )
    (
        S_disp,
        S_vel,
        S_pres,
        S_pvel_x,
        S_pvel_y,
        sens_p_off,
        sens_gx_off,
        sens_gy_off,
    ) = _assemble_unstructured_sensors(model, pres_vec)

    return SparseWaveOperators(
        model=model,  # type: ignore[arg-type]
        M_s=M_s,
        M_s_lump=M_s_lump,
        K_s=K_s,
        D_s=D_s,
        M_p=M_p,
        M_p_lump=M_p_lump,
        K_p=K_p,
        D_p=D_p,
        M_p_full=M_p_full,
        K_p_full=K_p_full,
        D_p_full=D_p_full,
        free_p_idx=fp,
        C=C,
        C_full=C_full,
        F_s_vec=F_s_vec,
        F_p0_vec=F_p0_vec,
        F_p_ddp_vec=F_p_ddp_vec,
        F_p_dp_vec=F_p_dp_vec,
        pres_vec=pres_vec,
        S_disp=S_disp,
        S_vel=S_vel,
        S_pres=S_pres,
        S_pvel_x=S_pvel_x,
        S_pvel_y=S_pvel_y,
        sens_pres_val=sens_p_off,
        sens_pres_grad_x=sens_gx_off,
        sens_pres_grad_y=sens_gy_off,
        x_coords=np.zeros(0, dtype=np.float64),
        y_solid=np.zeros(0, dtype=np.float64),
        y_fluid=np.zeros(0, dtype=np.float64),
        element_bounds={
            "stiffness_solid": elem_bk_s,
            "damping_solid": elem_bd_s,
            "stiffness_fluid": elem_bk_p,
            "damping_fluid": elem_bd_p,
        },
    )


def assemble_unstructured_region_basis(model: UnstructuredWaveModel) -> Any:
    """Assemble per-region & per-Voigt operator basis on an :class:`UnstructuredWaveModel`."""
    from wavesimfem.sparse_ops import FluidRegionBasis, RegionOperatorBasis, SolidRegionBasis

    ops = assemble_unstructured_operators(model)
    mesh = model.mesh
    ct = mesh.cell_type
    lumping = model.spec.lumping
    if lumping == "auto":
        lumping = (
            "gll"
            if ct.startswith("quad")
            else ("row_sum" if ct == "tri3" else ("cjt" if ct == "tri7" else "hrz"))
        )

    xi_q, eta_q, w_q = reference_quadrature(ct)
    N_q, dN_xi, dN_eta = eval_reference_basis(ct, xi_q, eta_q)
    n_loc = N_q.shape[1]
    if ct.startswith("quad") and lumping == "gll":
        xi_nod, eta_nod, w_nod = _quad_gll_nodes_weights(ct)
        _, dN_xi_nod, dN_eta_nod = eval_reference_basis(ct, xi_nod, eta_nod)
    elif ct == "tri7" and lumping == "cjt":
        xi_nod, eta_nod, w_nod = _tri7_cjt_nodes_weights()
        _, dN_xi_nod, dN_eta_nod = eval_reference_basis(ct, xi_nod, eta_nod)
    else:
        w_nod = dN_xi_nod = dN_eta_nod = None

    region_tags = {reg["name"]: tag for tag, reg in model.cell_tag_to_region.items()}
    sponge_eval, sponge_region_tags = _build_sponge_evaluator(
        model.spec.sponge, model.mesh, region_tags
    )
    alpha_sp = float(model.cfg["absorb_alpha"])
    beta_sp = float(model.cfg["absorb_beta"])
    voigt_mats = tuple(_voigt_3x3(np.eye(6)[c]) for c in range(6))

    fs = model.free_s_idx
    fp = model.free_p_idx
    ns_all = model.n_solid_all_dofs
    nf_all = model.n_fluid_all_dofs
    ns = model.n_solid_dofs
    np_ = model.n_fluid_dofs
    chunk_size = 2048

    def _slice_s(mat: sp.csr_matrix | None) -> sp.csr_matrix:
        if mat is None or mat.nnz == 0:
            return sp.csr_matrix((ns, ns), dtype=np.float64)
        out = mat[fs, :][:, fs].tocsr() if ns != ns_all else mat.tocsr()
        out.eliminate_zeros()
        return out

    def _slice_p(mat: sp.csr_matrix | None) -> sp.csr_matrix:
        if mat is None or mat.nnz == 0:
            return sp.csr_matrix((np_, np_), dtype=np.float64)
        out = mat[fp, :][:, fp].tocsr() if np_ != nf_all else mat.tocsr()
        out.eliminate_zeros()
        return out

    # Order tags to match model.spec.regions (cell_tag_to_region preserves spec.regions order)
    solid_present = (
        set(map(int, np.unique(mesh.cell_tags[model.solid_cells])))
        if len(model.solid_cells)
        else set()
    )
    fluid_present = (
        set(map(int, np.unique(mesh.cell_tags[model.fluid_cells])))
        if len(model.fluid_cells)
        else set()
    )
    solid_tags = [tag for tag in model.cell_tag_to_region if tag in solid_present]
    fluid_tags = [tag for tag in model.cell_tag_to_region if tag in fluid_present]

    solid_regions: list[SolidRegionBasis] = []
    for tag in solid_tags:
        reg = model.cell_tag_to_region[int(tag)]
        rho = float(reg["rho"])
        D_mat = _region_elastic_3x3(reg)
        D_base = np.array(
            [D_mat[0, 0], D_mat[0, 1], D_mat[0, 2], D_mat[1, 1], D_mat[1, 2], D_mat[2, 2]],
            dtype=np.float64,
        )
        Dv_mat = _region_visco_3x3(reg)
        has_visco = Dv_mat is not None and bool(np.any(Dv_mat != 0.0))
        allow_sponge = (not sponge_region_tags) or (int(tag) in sponge_region_tags)

        m_lump_node = np.zeros(len(model.solid_node_ids), dtype=np.float64)
        K_r: sp.csr_matrix | None = None
        K_v: list[sp.csr_matrix | None] = [None] * 6
        D_visc_r: sp.csr_matrix | None = None
        D_ms_r: sp.csr_matrix | None = None
        D_ks_r: sp.csr_matrix | None = None
        D_ksv: list[sp.csr_matrix | None] = [None] * 6

        c_indices = model.solid_cells[mesh.cell_tags[model.solid_cells] == tag]
        for start in range(0, len(c_indices), chunk_size):
            batch = c_indices[start : start + chunk_size]
            E = len(batch)
            g_nodes = mesh.cells[batch]
            s_nodes = model.global_to_solid[g_nodes]
            coords_e = mesh.nodes[g_nodes]
            detJ, j00, j01, j10, j11 = _element_jacobians(coords_e, dN_xi, dN_eta)
            dN_dx, dN_dy = _phys_grads(dN_xi, dN_eta, j00, j01, j10, j11)
            wdet = detJ * w_q[None, :]

            if lumping in ("gll", "cjt"):
                assert w_nod is not None and dN_xi_nod is not None and dN_eta_nod is not None
                detJ_nod, *_ = _element_jacobians(coords_e, dN_xi_nod, dN_eta_nod)
                ml_e = rho * detJ_nod * w_nod[None, :]
            elif lumping == "row_sum":
                Me_s = np.einsum("eq,qa,qb->eab", rho * wdet, N_q, N_q)
                ml_e = np.sum(Me_s, axis=2)
            else:
                Me_s = np.einsum("eq,qa,qb->eab", rho * wdet, N_q, N_q)
                m_tot = np.sum(Me_s, axis=(1, 2))
                m_diag = np.diagonal(Me_s, axis1=1, axis2=2)
                ml_e = m_diag * (m_tot / np.sum(m_diag, axis=1))[:, None]
            np.add.at(m_lump_node, s_nodes, ml_e)

            B = np.zeros((E, len(w_q), 3, 2 * n_loc), dtype=np.float64)
            B[:, :, 0, 0::2] = dN_dx
            B[:, :, 1, 1::2] = dN_dy
            B[:, :, 2, 0::2] = dN_dy
            B[:, :, 2, 1::2] = dN_dx

            dofs = np.empty((E, 2 * n_loc), dtype=np.int64)
            dofs[:, 0::2] = 2 * s_nodes
            dofs[:, 1::2] = 2 * s_nodes + 1
            rr = np.repeat(dofs, 2 * n_loc, axis=1).ravel()
            cc = np.tile(dofs, (1, 2 * n_loc)).ravel()

            DB = np.einsum("ij,eqja->eqia", D_mat, B)
            Ke = np.einsum("eq,eqia,eqib->eab", wdet, B, DB)
            kc = sp.coo_matrix((Ke.ravel(), (rr, cc)), shape=(ns_all, ns_all)).tocsr()
            K_r = kc if K_r is None else K_r + kc

            for c in range(6):
                DBc = np.einsum("ij,eqja->eqia", voigt_mats[c], B)
                Kec = np.einsum("eq,eqia,eqib->eab", wdet, B, DBc)
                kcc = sp.coo_matrix((Kec.ravel(), (rr, cc)), shape=(ns_all, ns_all)).tocsr()
                K_v[c] = kcc if K_v[c] is None else K_v[c] + kcc

            if has_visco and Dv_mat is not None:
                DvB = np.einsum("ij,eqja->eqia", Dv_mat, B)
                Dve = np.einsum("eq,eqia,eqib->eab", wdet, B, DvB)
                dc = sp.coo_matrix((Dve.ravel(), (rr, cc)), shape=(ns_all, ns_all)).tocsr()
                D_visc_r = dc if D_visc_r is None else D_visc_r + dc

            g_q = (
                sponge_eval(np.einsum("qa,ead->eqd", N_q, coords_e))
                if allow_sponge
                else np.zeros((E, len(w_q)), dtype=np.float64)
            )
            if np.any(g_q != 0.0):
                if alpha_sp > 0.0:
                    De_m = np.einsum("eq,qa,qb->eab", alpha_sp * rho * g_q * wdet, N_q, N_q)
                    s_rr = np.repeat(s_nodes, n_loc, axis=1).ravel()
                    s_cc = np.tile(s_nodes, (1, n_loc)).ravel()
                    mf = De_m.ravel()
                    dmc = sp.coo_matrix(
                        (
                            np.concatenate([mf, mf]),
                            (
                                np.concatenate([2 * s_rr, 2 * s_rr + 1]),
                                np.concatenate([2 * s_cc, 2 * s_cc + 1]),
                            ),
                        ),
                        shape=(ns_all, ns_all),
                    ).tocsr()
                    D_ms_r = dmc if D_ms_r is None else D_ms_r + dmc
                if beta_sp > 0.0:
                    De_k = np.einsum("eq,eqia,eqib->eab", beta_sp * g_q * wdet, B, DB)
                    dkc = sp.coo_matrix((De_k.ravel(), (rr, cc)), shape=(ns_all, ns_all)).tocsr()
                    D_ks_r = dkc if D_ks_r is None else D_ks_r + dkc
                    for c in range(6):
                        DBc = np.einsum("ij,eqja->eqia", voigt_mats[c], B)
                        De_kc = np.einsum("eq,eqia,eqib->eab", beta_sp * g_q * wdet, B, DBc)
                        dkcc = sp.coo_matrix(
                            (De_kc.ravel(), (rr, cc)), shape=(ns_all, ns_all)
                        ).tocsr()
                        D_ksv[c] = dkcc if D_ksv[c] is None else D_ksv[c] + dkcc

        M_L_full = np.repeat(m_lump_node, 2)
        M_L_r = M_L_full[fs].copy() if ns != ns_all else M_L_full
        D_ks_sliced = _slice_s(D_ks_r)
        solid_regions.append(
            SolidRegionBasis(
                name=str(reg.get("name", f"solid_{int(tag)}")),
                M_L=M_L_r,
                K=_slice_s(K_r),
                D_base=D_base,
                K_voigt_unit=tuple(_slice_s(m) for m in K_v),
                D_visc=_slice_s(D_visc_r),
                D_msponge=_slice_s(D_ms_r),
                D_ksponge=D_ks_sliced,
                D_ksponge_voigt_unit=(
                    tuple(_slice_s(m) for m in D_ksv) if D_ks_sliced.nnz > 0 else None
                ),
            )
        )

    # Pre-accumulate radiation BCs grouped by adjacent fluid cell tag
    rad_by_tag: dict[int, sp.csr_matrix] = {}
    if fluid_tags:
        xi_1d, w_1d = leggauss(6)
        N_1d, dN_1d = _eval_edge_basis_1d(mesh.degree, xi_1d)
        n_edge = N_1d.shape[1]
        for bc in model.spec.fluid_boundaries:
            if bc.kind != "radiation":
                continue
            f_idx = mesh.facet_indices(bc.physical_group)
            if len(f_idx) == 0:
                continue
            facets = mesh.facets[f_idx]
            adj_cells = _facet_adjacent_cells(mesh, facets, model.fluid_cells)
            valid = adj_cells >= 0
            if not np.any(valid):
                continue
            facets = facets[valid]
            adj_cells = adj_cells[valid]
            adj_tags = mesh.cell_tags[adj_cells]
            for tag in np.unique(adj_tags):
                mask = adj_tags == tag
                ft = facets[mask]
                reg = model.cell_tag_to_region[int(tag)]
                inv_zc = 1.0 / (float(reg["rho"]) * float(reg.get("c_fluid", reg.get("c_L"))))
                f_nodes = model.global_to_fluid[ft]
                coords_f = mesh.nodes[ft]
                ds_q = np.linalg.norm(np.einsum("qa,ead->eqd", dN_1d, coords_f), axis=2)
                De_rad = np.einsum("eq,qa,qb->eab", inv_zc * ds_q * w_1d[None, :], N_1d, N_1d)
                rr = np.repeat(f_nodes, n_edge, axis=1).ravel()
                cc = np.tile(f_nodes, (1, n_edge)).ravel()
                d_chunk = sp.coo_matrix((De_rad.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
                d_chunk.eliminate_zeros()
                t_int = int(tag)
                rad_by_tag[t_int] = (
                    d_chunk if t_int not in rad_by_tag else rad_by_tag[t_int] + d_chunk
                )

    fluid_regions: list[FluidRegionBasis] = []
    for tag in fluid_tags:
        reg = model.cell_tag_to_region[int(tag)]
        inv_K = 1.0 / float(reg["K"])
        inv_rho = 1.0 / float(reg["rho"])
        allow_sponge = (not sponge_region_tags) or (int(tag) in sponge_region_tags)

        m_lump = np.zeros(nf_all, dtype=np.float64)
        K_r = None
        D_ms_r = None
        D_ks_r = None

        c_indices = model.fluid_cells[mesh.cell_tags[model.fluid_cells] == tag]
        for start in range(0, len(c_indices), chunk_size):
            batch = c_indices[start : start + chunk_size]
            g_nodes = mesh.cells[batch]
            f_nodes = model.global_to_fluid[g_nodes]
            coords_e = mesh.nodes[g_nodes]
            detJ, j00, j01, j10, j11 = _element_jacobians(coords_e, dN_xi, dN_eta)
            dN_dx, dN_dy = _phys_grads(dN_xi, dN_eta, j00, j01, j10, j11)
            wdet = detJ * w_q[None, :]

            Ke = np.einsum("eq,eqa,eqb->eab", inv_rho * wdet, dN_dx, dN_dx) + np.einsum(
                "eq,eqa,eqb->eab", inv_rho * wdet, dN_dy, dN_dy
            )
            if lumping in ("gll", "cjt"):
                assert w_nod is not None and dN_xi_nod is not None and dN_eta_nod is not None
                detJ_nod, *_ = _element_jacobians(coords_e, dN_xi_nod, dN_eta_nod)
                ml_e = inv_K * detJ_nod * w_nod[None, :]
            elif lumping == "row_sum":
                Me = np.einsum("eq,qa,qb->eab", inv_K * wdet, N_q, N_q)
                ml_e = np.sum(Me, axis=2)
            else:
                Me = np.einsum("eq,qa,qb->eab", inv_K * wdet, N_q, N_q)
                m_tot = np.sum(Me, axis=(1, 2))
                m_diag = np.diagonal(Me, axis1=1, axis2=2)
                ml_e = m_diag * (m_tot / np.sum(m_diag, axis=1))[:, None]
            np.add.at(m_lump, f_nodes, ml_e)

            rr = np.repeat(f_nodes, n_loc, axis=1).ravel()
            cc = np.tile(f_nodes, (1, n_loc)).ravel()
            kc = sp.coo_matrix((Ke.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
            K_r = kc if K_r is None else K_r + kc

            g_q = (
                sponge_eval(np.einsum("qa,ead->eqd", N_q, coords_e))
                if allow_sponge
                else np.zeros((len(batch), len(w_q)), dtype=np.float64)
            )
            if np.any(g_q != 0.0):
                if alpha_sp > 0.0:
                    Dem = np.einsum("eq,qa,qb->eab", alpha_sp * inv_K * g_q * wdet, N_q, N_q)
                    dmc = sp.coo_matrix((Dem.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
                    D_ms_r = dmc if D_ms_r is None else D_ms_r + dmc
                if beta_sp > 0.0:
                    gw = beta_sp * inv_rho * g_q * wdet
                    Dek = np.einsum("eq,eqa,eqb->eab", gw, dN_dx, dN_dx) + np.einsum(
                        "eq,eqa,eqb->eab", gw, dN_dy, dN_dy
                    )
                    dkc = sp.coo_matrix((Dek.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
                    D_ks_r = dkc if D_ks_r is None else D_ks_r + dkc

        M_L_r = m_lump[fp].copy() if np_ != nf_all else m_lump
        fluid_regions.append(
            FluidRegionBasis(
                name=str(reg.get("name", f"fluid_{int(tag)}")),
                M_L=M_L_r,
                K=_slice_p(K_r),
                D_msponge=_slice_p(D_ms_r),
                D_ksponge=_slice_p(D_ks_r),
                D_rad=_slice_p(rad_by_tag.get(int(tag))),
            )
        )

    sens_f_idx: int | None = None
    sens_f_indices: tuple[int, ...] | None = None
    if model.observable == "particle_velocity" and fluid_regions:
        name_to_fidx = {fr.name: i for i, fr in enumerate(fluid_regions)}
        s_names = getattr(model, "sensor_regions", None)
        if s_names is not None and len(s_names) == len(model.sensor_x):
            if len(s_names) == 0:
                sens_f_indices = ()
            elif all(name in name_to_fidx for name in s_names):
                sens_f_indices = tuple(name_to_fidx[name] for name in s_names)
                if len(set(sens_f_indices)) == 1:
                    sens_f_idx = sens_f_indices[0]
        elif model.sensor_region is not None:
            s_name = model.sensor_region.get("name")
            if s_name in name_to_fidx:
                sens_f_idx = name_to_fidx[s_name]
                sens_f_indices = (sens_f_idx,) * len(model.sensor_x)

    return RegionOperatorBasis(
        ops=ops,
        solid_regions=tuple(solid_regions),
        fluid_regions=tuple(fluid_regions),
        sensor_fluid_region_idx=sens_f_idx,
        sensor_fluid_region_indices=sens_f_indices,
    )
