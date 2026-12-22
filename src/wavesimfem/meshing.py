"""Standalone Gmsh 2D mesh loader, CAD importer, and parametric scatterer/defect mesher.

``gmsh`` is imported lazily inside functions so users running standard layered
simulations need no Gmsh runtime.
"""

from __future__ import annotations

import contextlib
import ctypes
import math
import os
import sys
import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from wavesimfem.geometry_spec import CrackSpec, IrregularGeometrySpec

__all__ = [
    "MeshQualityReport",
    "UnstructuredMesh",
    "build_cad_mesh",
    "build_cylinder_in_fluid_mesh",
    "build_irregular_cavity_mesh",
    "build_mesh_from_spec",
    "build_plate_with_defect_mesh",
    "inspect_mesh",
    "load_msh",
]

# Gmsh element type codes supported in 2D
_GMSH_2D_TYPES: dict[int, tuple[str, int, int]] = {
    2: ("tri3", 1, 3),
    9: ("tri6", 2, 6),
    3: ("quad4", 1, 4),
    10: ("quad9", 2, 9),
}
_GMSH_1D_TYPES: dict[int, tuple[str, int, int]] = {
    1: ("line2", 1, 2),
    8: ("line3", 2, 3),
}


@dataclass(frozen=True)
class MeshQualityReport:
    """Geometric quality diagnostics for an unstructured 2D mesh."""

    cell_type: str
    degree: int
    n_nodes: int
    n_cells: int
    n_facets: int
    h_min: float
    h_max: float
    min_jacobian: float
    bbox: tuple[float, float, float, float]  # (x_min, x_max, y_min, y_max)
    physical_groups: dict[str, tuple[int, int]]  # {name: (dim, tag)}


@dataclass
class UnstructuredMesh:
    """Standalone pure-NumPy unstructured 2D finite element mesh."""

    nodes: np.ndarray  # (N_nodes, 2) float64
    cell_type: str  # "quad4" | "quad9" | "tri3" | "tri6" | "tri7"
    degree: int  # 1 | 2
    cells: np.ndarray  # (N_cells, n_loc) int64, positively oriented
    cell_tags: np.ndarray  # (N_cells,) int32, 2D Physical Group tags
    facets: np.ndarray  # (N_facets, n_edge) int64, 1D tagged boundary/interface edges
    facet_tags: np.ndarray  # (N_facets,) int32, 1D Physical Group tags
    physical_groups: dict[str, tuple[int, int]]  # {name: (dim, tag)}
    quality: MeshQualityReport
    source_description: str = ""
    physical_groups_by_dim: dict[tuple[int, str], int] = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return int(self.nodes.shape[0])

    @property
    def n_cells(self) -> int:
        return int(self.cells.shape[0])

    def physical_tag(self, name: str, *, dim: int | None = None) -> int:
        """Resolve a Physical Group name (or integer string) to its integer tag."""
        if dim is not None and (dim, name) in self.physical_groups_by_dim:
            return int(self.physical_groups_by_dim[(dim, name)])
        if name in self.physical_groups:
            gdim, gtag = self.physical_groups[name]
            if dim is not None and gdim != dim:
                raise ValueError(
                    f"Physical Group '{name}' has dimension {gdim}, expected dimension {dim}"
                )
            return int(gtag)
        # Allow numeric string fallback
        try:
            tag_int = int(name)
        except ValueError:
            avail = sorted(
                {n for (d, n) in self.physical_groups_by_dim if dim is None or d == dim}
                | {k for k, (d, _) in self.physical_groups.items() if dim is None or d == dim}
            )
            raise ValueError(
                f"Unknown Physical Group '{name}' (dim={dim}). Available groups: {avail}"
            ) from None
        return tag_int

    def facet_indices(self, name: str) -> np.ndarray:
        """Return 0-based indices into ``self.facets`` for 1D Physical Group ``name``."""
        tag = self.physical_tag(name, dim=1)
        return np.flatnonzero(self.facet_tags == tag)


def _import_gmsh() -> Any:
    try:
        import gmsh
    except ImportError as exc:
        raise ImportError(
            "Unstructured/CAD/Gmsh meshing requires the optional 'gmsh' package. "
            "Install it with: pip install 'wavesimfem[gmsh]' (or pip install gmsh)."
        ) from exc
    return gmsh


def _get_win32_path() -> str | None:
    """Read the live Win32 process ``PATH`` directly from the PEB (Windows only)."""
    if sys.platform != "win32":
        return None
    k32 = ctypes.windll.kernel32
    n = int(k32.GetEnvironmentVariableW("PATH", None, 0))
    if n <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(n)
    k32.GetEnvironmentVariableW("PATH", buf, n)
    return buf.value


def _set_win32_path(value: str) -> None:
    """Restore the live Win32 process ``PATH`` (Windows only)."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetEnvironmentVariableW("PATH", value)


# The Gmsh API has one process-wide current model and option registry.
_GMSH_LOCK = threading.RLock()
_SESSION_OPTIONS = (
    "General.Terminal",
    "General.Verbosity",
    "Mesh.SecondOrderIncomplete",
    "Mesh.CharacteristicLengthMin",
    "Mesh.CharacteristicLengthMax",
    "Mesh.Algorithm",
    "Mesh.RecombineAll",
    "Mesh.RecombinationAlgorithm",
    "Mesh.RecombineMinimumQuality",
    "Mesh.RecombineOptimizeTopology",
    "Mesh.Smoothing",
    "Mesh.SubdivisionAlgorithm",
    "Mesh.ElementOrder",
    "Mesh.MeshSizeExtendFromBoundary",
    "Mesh.MeshSizeFromPoints",
    "Mesh.MeshSizeFromCurvature",
)


@contextlib.contextmanager
def _gmsh_session(*, model_name: str = "wavesimfem") -> Iterator[Any]:
    """Serialize WaveSimFEM sessions and restore caller-owned Gmsh state on exit."""
    with _GMSH_LOCK, contextlib.ExitStack() as cleanup:
        gmsh = _import_gmsh()
        if gmsh.isInitialized():
            previous = gmsh.model.getCurrent()
            cleanup.callback(gmsh.model.setCurrent, previous)
            for key in _SESSION_OPTIONS:
                cleanup.callback(gmsh.option.setNumber, key, gmsh.option.getNumber(key))
            unit = "Geometry.OCCTargetUnit"
            cleanup.callback(gmsh.option.setString, unit, gmsh.option.getString(unit))
        else:
            saved_path = _get_win32_path()
            if saved_path is not None:
                cleanup.callback(_set_win32_path, saved_path)
            # Python signal handlers can only be installed on the main thread.
            gmsh.initialize(interruptible=False)
            cleanup.callback(gmsh.finalize)
            if saved_path is not None and _get_win32_path() != saved_path:
                _set_win32_path(saved_path)
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.Verbosity", 1)
        gmsh.model.add(model_name)
        cleanup.callback(gmsh.model.remove)
        yield gmsh


def _validate_mesh_parameters(element_type: str, degree: int, **sizes: float) -> None:
    if element_type not in ("triangle", "quad"):
        raise ValueError("element_type must be triangle or quad")
    if isinstance(degree, (bool, np.bool_)) or degree not in (1, 2):
        raise ValueError("degree must be 1 or 2")
    for name, value in sizes.items():
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")


def _orient_cells_positive(
    nodes: np.ndarray, cells: np.ndarray, cell_type: str
) -> tuple[np.ndarray, np.ndarray]:
    """Ensure every 2D element has positive signed area (counter-clockwise vertices)."""
    c = cells.copy()
    p0 = nodes[c[:, 0]]
    p1 = nodes[c[:, 1]]
    p2 = nodes[c[:, 2]]
    if cell_type.startswith("tri"):
        area2 = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (
            p2[:, 0] - p0[:, 0]
        )
        flip = area2 < 0.0
        if np.any(flip):
            if cell_type == "tri3":
                c[flip, 1], c[flip, 2] = c[flip, 2].copy(), c[flip, 1].copy()
            else:  # tri6: [0, 1, 2, 3(0-1), 4(1-2), 5(2-0)] -> swap (1,2) and (3,5)
                c[flip, 1], c[flip, 2] = c[flip, 2].copy(), c[flip, 1].copy()
                c[flip, 3], c[flip, 5] = c[flip, 5].copy(), c[flip, 3].copy()
            area2 = np.abs(area2)
        min_jac = area2  # 2 * area = det(J) for affine triangle
    else:
        p3 = nodes[c[:, 3]]
        # Shoelace 2*area of quad (0, 1, 2, 3)
        area2 = (
            (p0[:, 0] * p1[:, 1] - p1[:, 0] * p0[:, 1])
            + (p1[:, 0] * p2[:, 1] - p2[:, 0] * p1[:, 1])
            + (p2[:, 0] * p3[:, 1] - p3[:, 0] * p2[:, 1])
            + (p3[:, 0] * p0[:, 1] - p0[:, 0] * p3[:, 1])
        )
        flip = area2 < 0.0
        if np.any(flip):
            if cell_type == "quad4":
                c[flip, 1], c[flip, 3] = c[flip, 3].copy(), c[flip, 1].copy()
            else:  # quad9: [0,1,2,3, 4(0-1),5(1-2),6(2-3),7(3-0), 8(center)]
                c[flip, 1], c[flip, 3] = c[flip, 3].copy(), c[flip, 1].copy()
                c[flip, 4], c[flip, 7] = c[flip, 7].copy(), c[flip, 4].copy()
                c[flip, 5], c[flip, 6] = c[flip, 6].copy(), c[flip, 5].copy()
            area2 = np.abs(area2)
        min_jac = 0.25 * area2  # average det(J) on [-1,1]^2
    return c, min_jac


_NODAL_CHECK_PTS: dict[str, tuple[np.ndarray, np.ndarray]] = {
    "quad4": (
        np.array([-1.0, 1.0, 1.0, -1.0], dtype=np.float64),
        np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64),
    ),
    "quad9": (
        np.array([-1.0, 1.0, 1.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0], dtype=np.float64),
        np.array([-1.0, -1.0, 1.0, 1.0, -1.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64),
    ),
    "tri6": (
        np.array([0.0, 1.0, 0.0, 0.5, 0.5, 0.0, 1.0 / 3.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0, 0.0, 0.5, 0.5, 1.0 / 3.0], dtype=np.float64),
    ),
    "tri7": (
        np.array([0.0, 1.0, 0.0, 0.5, 0.5, 0.0, 1.0 / 3.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0, 0.0, 0.5, 0.5, 1.0 / 3.0], dtype=np.float64),
    ),
}


def _nodal_basis_derivatives(cell_type: str) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(dN_dxi, dN_deta)`` evaluated at the element's nodal/GLL check points."""
    if cell_type not in _NODAL_CHECK_PTS:
        raise ValueError(f"Unsupported cell_type {cell_type!r}")
    from wavesimfem.unstructured_ops import eval_reference_basis

    xi, eta = _NODAL_CHECK_PTS[cell_type]
    _, dxi, deta = eval_reference_basis(cell_type, xi, eta)
    return dxi, deta


def _min_nodal_jacobian(
    nodes: np.ndarray, cells: np.ndarray, cell_type: str, linear_jac: np.ndarray
) -> float:
    """Compute exact minimum isoparametric Jacobian across element nodal/GLL points."""
    if cell_type == "tri3":
        return float(np.min(linear_jac))
    dxi, deta = _nodal_basis_derivatives(cell_type)
    xy = nodes[cells]
    dx_dxi = np.einsum("qi,ci->cq", dxi, xy[:, :, 0])
    dx_deta = np.einsum("qi,ci->cq", deta, xy[:, :, 0])
    dy_dxi = np.einsum("qi,ci->cq", dxi, xy[:, :, 1])
    dy_deta = np.einsum("qi,ci->cq", deta, xy[:, :, 1])
    det_j = dx_dxi * dy_deta - dx_deta * dy_dxi
    return float(np.min(det_j))


def _edge_lengths(nodes: np.ndarray, cells: np.ndarray, cell_type: str) -> tuple[float, float]:
    """Return ``(h_min, h_max)`` over primary vertex edges of all 2D elements."""
    pairs = (
        ((0, 1), (1, 2), (2, 0))
        if cell_type.startswith("tri")
        else ((0, 1), (1, 2), (2, 3), (3, 0))
    )
    h_min = float("inf")
    h_max = 0.0
    for a, b in pairs:
        d = np.linalg.norm(nodes[cells[:, b]] - nodes[cells[:, a]], axis=1)
        h_min = min(h_min, float(np.min(d)))
        h_max = max(h_max, float(np.max(d)))
    return h_min, h_max


def _extract_from_gmsh_model(
    gmsh: Any,
    *,
    unit_scale: float = 1.0,
    source_description: str = "",
) -> UnstructuredMesh:
    """Extract a standalone pure-NumPy :class:`UnstructuredMesh` from the active Gmsh model."""
    # Gather Physical Groups first
    phys_groups: dict[str, tuple[int, int]] = {}
    phys_groups_by_dim: dict[tuple[int, str], int] = {}
    phys_entities_2d: dict[int, list[int]] = {}
    phys_entities_1d: dict[int, list[int]] = {}
    for dim, tag in gmsh.model.getPhysicalGroups():
        name = gmsh.model.getPhysicalName(dim, tag).strip()
        if not name:
            name = f"group_{dim}d_{tag}"
        if (dim, name) in phys_groups_by_dim:
            raise ValueError(f"Duplicate Physical Group name {name!r} in dimension {dim}")
        phys_groups[name] = (int(dim), int(tag))
        phys_groups_by_dim[(int(dim), name)] = int(tag)
        ents = [int(e) for e in gmsh.model.getEntitiesForPhysicalGroup(dim, tag)]
        if dim == 2:
            phys_entities_2d[int(tag)] = ents
        elif dim == 1:
            phys_entities_1d[int(tag)] = ents

    # Extract all nodes and map Gmsh 1-based tags -> dense 0-based indices
    node_tags, coords_flat, _ = gmsh.model.mesh.getNodes()
    if len(node_tags) == 0:
        raise ValueError("Gmsh mesh contains zero nodes")
    node_tags_arr = np.asarray(node_tags, dtype=np.int64)
    coords_3d = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)
    if not np.isfinite(coords_3d).all():
        raise ValueError("Gmsh mesh contains non-finite node coordinates")
    if np.max(np.abs(coords_3d[:, 2])) > 1e-6 * max(1.0, float(np.ptp(coords_3d[:, :2]))):
        raise ValueError(
            "Input mesh is not planar 2D (non-negligible z coordinates found); "
            "WaveSimFEM irregular meshes must lie in the x-y plane (z = 0)."
        )
    nodes_all = coords_3d[:, :2] * float(unit_scale)

    order = np.argsort(node_tags_arr)
    sorted_tags = node_tags_arr[order]
    nodes_sorted = nodes_all[order]

    def _remap(raw_conn: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(sorted_tags, raw_conn)
        if np.any(idx >= len(sorted_tags)) or not np.all(sorted_tags[idx] == raw_conn):
            raise ValueError("Mesh element references unknown Gmsh node tag")
        return idx.astype(np.int64)

    # Extract 2D elements grouped by 2D Physical Group
    entity_to_pg2: dict[int, int] = {}
    for ptag, ents in phys_entities_2d.items():
        for ent in ents:
            if ent in entity_to_pg2 and entity_to_pg2[ent] != ptag:
                raise ValueError(
                    f"2D surface entity {ent} belongs to multiple 2D Physical Groups "
                    f"({entity_to_pg2[ent]} and {ptag}); assign each surface to exactly one region."
                )
            entity_to_pg2[ent] = ptag

    if not entity_to_pg2:
        raise ValueError(
            "Gmsh mesh defines no 2D Physical Groups. Assign at least one named 2D Physical "
            "Surface so WaveSimFEM can map mesh regions to materials."
        )

    for _, ent in gmsh.model.getEntities(2):
        if ent not in entity_to_pg2 and len(gmsh.model.mesh.getElementTypes(2, ent)):
            raise ValueError(f"Meshed 2D surface entity {ent} has no Physical Group")

    detected_2d_types: set[int] = set()
    cell_blocks: list[np.ndarray] = []
    cell_tag_blocks: list[np.ndarray] = []

    for ent, ptag in sorted(entity_to_pg2.items()):
        etypes, _, enode_lists = gmsh.model.mesh.getElements(2, ent)
        for etype, enodes in zip(etypes, enode_lists, strict=True):
            et = int(etype)
            if et not in _GMSH_2D_TYPES:
                raise ValueError(
                    f"Unsupported 2D Gmsh element type {et}. Supported types: "
                    "Tri3 (2), Tri6 (9), Quad4 (3), Quad9 (10). "
                    "For Q2 quads, ensure Mesh.SecondOrderIncomplete = 0."
                )
            detected_2d_types.add(et)
            _, _, n_loc = _GMSH_2D_TYPES[et]
            conn = _remap(np.asarray(enodes, dtype=np.int64)).reshape(-1, n_loc)
            cell_blocks.append(conn)
            cell_tag_blocks.append(np.full(len(conn), ptag, dtype=np.int32))

    if len(detected_2d_types) == 0:
        raise ValueError("No 2D mesh elements found inside declared 2D Physical Groups")
    if len(detected_2d_types) > 1:
        names = [_GMSH_2D_TYPES[t][0] for t in sorted(detected_2d_types)]
        raise ValueError(
            f"Mixed 2D element types {names} are not supported in v1.2; "
            "recombine all cells into quads (element_type: quad) or use pure triangles."
        )

    et_2d = next(iter(detected_2d_types))
    cell_type, degree, _ = _GMSH_2D_TYPES[et_2d]
    cells_raw = np.vstack(cell_blocks)
    cell_tags = np.concatenate(cell_tag_blocks)

    # Extract 1D tagged facets
    expected_1d_et = 1 if degree == 1 else 8
    n_edge = 2 if degree == 1 else 3
    facet_blocks: list[np.ndarray] = []
    facet_tag_blocks: list[np.ndarray] = []

    for ptag, ents in sorted(phys_entities_1d.items()):
        for ent in ents:
            etypes, _, enode_lists = gmsh.model.mesh.getElements(1, ent)
            for etype, enodes in zip(etypes, enode_lists, strict=True):
                et = int(etype)
                if et not in _GMSH_1D_TYPES:
                    continue
                if et != expected_1d_et:
                    raise ValueError(
                        f"1D facet element type {et} does not match 2D mesh degree {degree}"
                    )
                fconn = _remap(np.asarray(enodes, dtype=np.int64)).reshape(-1, n_edge)
                facet_blocks.append(fconn)
                facet_tag_blocks.append(np.full(len(fconn), ptag, dtype=np.int32))

    if facet_blocks:
        facets_raw = np.vstack(facet_blocks)
        facet_tags = np.concatenate(facet_tag_blocks)
    else:
        facets_raw = np.zeros((0, n_edge), dtype=np.int64)
        facet_tags = np.zeros(0, dtype=np.int32)

    # Prune unused nodes (e.g., geometric construction centers) and compact numbering
    used = np.zeros(len(nodes_sorted), dtype=bool)
    used[cells_raw.ravel()] = True
    if len(facets_raw) > 0:
        used[facets_raw.ravel()] = True
    old_to_new = np.full(len(nodes_sorted), -1, dtype=np.int64)
    old_to_new[used] = np.arange(int(np.sum(used)), dtype=np.int64)
    nodes = np.ascontiguousarray(nodes_sorted[used], dtype=np.float64)
    cells = old_to_new[cells_raw]
    facets = old_to_new[facets_raw] if len(facets_raw) > 0 else facets_raw

    cells, elem_jac = _orient_cells_positive(nodes, cells, cell_type)
    min_jac = _min_nodal_jacobian(nodes, cells, cell_type, elem_jac)
    if not np.isfinite(min_jac) or min_jac <= 0.0:
        raise ValueError(f"Degenerate or inverted 2D element detected (min Jacobian={min_jac:g})")

    h_min, h_max = _edge_lengths(nodes, cells, cell_type)
    bbox = (
        float(np.min(nodes[:, 0])),
        float(np.max(nodes[:, 0])),
        float(np.min(nodes[:, 1])),
        float(np.max(nodes[:, 1])),
    )
    quality = MeshQualityReport(
        cell_type=cell_type,
        degree=degree,
        n_nodes=len(nodes),
        n_cells=len(cells),
        n_facets=len(facets),
        h_min=h_min,
        h_max=h_max,
        min_jacobian=min_jac,
        bbox=bbox,
        physical_groups=dict(phys_groups),
    )
    return UnstructuredMesh(
        nodes=nodes,
        cell_type=cell_type,
        degree=degree,
        cells=cells,
        cell_tags=cell_tags,
        facets=facets,
        facet_tags=facet_tags,
        physical_groups=phys_groups,
        quality=quality,
        source_description=source_description,
        physical_groups_by_dim=phys_groups_by_dim,
    )


def _configure_gmsh_meshing(
    gmsh: Any,
    *,
    element_type: str,
    degree: int,
    h_global: float | None = None,
) -> None:
    """Configure Gmsh 2D meshing options (all-quad complete Q2 or pure triangles)."""
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)  # Q2 -> 9-node quad9
    if h_global is not None:
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.25 * h_global)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", h_global)
    if element_type == "quad":
        gmsh.option.setNumber("Mesh.Algorithm", 8)  # Frontal-Delaunay for Quads
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 2)  # Blossom full-quad
        gmsh.option.setNumber("Mesh.RecombineMinimumQuality", 0.25)
        gmsh.option.setNumber("Mesh.RecombineOptimizeTopology", 5)
        gmsh.option.setNumber("Mesh.Smoothing", 10)
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1)  # Guarantee 100% quads
    else:
        gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay
        gmsh.option.setNumber("Mesh.RecombineAll", 0)
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
    gmsh.option.setNumber("Mesh.ElementOrder", int(degree))


def _generate_and_optimize_2d_mesh(gmsh: Any, *, degree: int) -> None:
    """Generate a 2D mesh, elevate to ``degree``, and optimize curved high-order elements.

    Leaves ``Mesh.HighOrderFixBoundaryNodes`` at Gmsh's default (``0``) so curved
    boundary nodes slide strictly along their exact CAD curves while regularizing
    element Jacobians.
    """
    gmsh.model.mesh.generate(2)
    if degree > 1:
        gmsh.model.mesh.setOrder(int(degree))
        gmsh.model.mesh.optimize("HighOrder")


def _apply_cracks_plugin(
    gmsh: Any,
    crack_curve_tags: list[tuple[str, int, tuple[int, ...]]],
) -> None:
    """Split embedded interior curves with Gmsh ``Plugin(Crack)`` and renumber contiguously."""
    for name, curve_pg_tag, open_tip_point_tags in crack_curve_tags:
        # A crack must be embedded in an unsplit mesh: each segment must have
        # exactly two adjacent cells. This rejects exterior groups, already
        # split imports, and nonconforming curves instead of silently doing
        # nothing (or splitting an existing slit a second time).
        edge_counts: dict[tuple[int, int], int] = {}
        types, _, node_lists = gmsh.model.mesh.getElements(2)
        for element_type, node_list in zip(types, node_lists, strict=True):
            if int(element_type) not in _GMSH_2D_TYPES:
                raise ValueError(f"Crack '{name}': unsupported 2D element type {element_type}")
            cell_type, _, n_local = _GMSH_2D_TYPES[int(element_type)]
            pairs = (
                ((0, 1), (1, 2), (2, 0))
                if cell_type.startswith("tri")
                else ((0, 1), (1, 2), (2, 3), (3, 0))
            )
            for cell in np.asarray(node_list).reshape(-1, n_local):
                for a, b in pairs:
                    key = tuple(sorted((int(cell[a]), int(cell[b]))))
                    edge_counts[key] = edge_counts.get(key, 0) + 1
        n_segments = 0
        for curve in gmsh.model.getEntitiesForPhysicalGroup(1, curve_pg_tag):
            types, _, node_lists = gmsh.model.mesh.getElements(1, int(curve))
            for element_type, node_list in zip(types, node_lists, strict=True):
                if int(element_type) not in _GMSH_1D_TYPES:
                    raise ValueError(f"Crack '{name}': unsupported 1D element type {element_type}")
                n_local = _GMSH_1D_TYPES[int(element_type)][2]
                for edge in np.asarray(node_list).reshape(-1, n_local):
                    key = tuple(sorted((int(edge[0]), int(edge[1]))))
                    if edge_counts.get(key) != 2:
                        raise ValueError(
                            f"Crack '{name}' must be an unsplit embedded curve with two adjacent "
                            "cells per segment; exterior or already split cracks cannot be split again"
                        )
                    n_segments += 1
        if n_segments == 0:
            raise ValueError(f"Crack '{name}' has no mesh segments")
        n_before = len(gmsh.model.mesh.getNodes()[0])
        if open_tip_point_tags:
            tip_pg = gmsh.model.addPhysicalGroup(
                0, list(open_tip_point_tags), name=f"{name}_open_tips"
            )
        else:
            tip_pg = 0
        gmsh.plugin.setNumber("Crack", "Dimension", 1)
        gmsh.plugin.setNumber("Crack", "PhysicalGroup", int(curve_pg_tag))
        gmsh.plugin.setNumber("Crack", "OpenBoundaryPhysicalGroup", int(tip_pg))
        gmsh.plugin.run("Crack")
        if len(gmsh.model.mesh.getNodes()[0]) <= n_before:
            raise ValueError(f"Crack '{name}' produced no split nodes; refine the crack mesh")
    if crack_curve_tags:
        gmsh.model.mesh.renumberNodes()
        gmsh.model.mesh.renumberElements()


def _write_mesh(gmsh: Any, path: str | os.PathLike[str] | None) -> None:
    if path is not None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        gmsh.write(str(target))


def _prepare_imported_cracks(
    gmsh: Any, cracks: tuple[CrackSpec, ...], *, unit_scale: float = 1.0
) -> list[tuple[str, int, tuple[int, ...]]]:
    """Resolve existing embedded curve groups and select genuinely open tips."""
    if not cracks:
        return []
    groups = {gmsh.model.getPhysicalName(d, t): t for d, t in gmsh.model.getPhysicalGroups(1)}
    # Exterior means incident to only one surface, not a shared material seam.
    exterior_points: set[int] = set()
    boundary_counts: dict[int, int] = {}
    for surface in gmsh.model.getEntities(2):
        for _, curve in gmsh.model.getBoundary([surface], oriented=False):
            boundary_counts[curve] = boundary_counts.get(curve, 0) + 1
    for curve, count in boundary_counts.items():
        if count == 1:
            # Use downward adjacencies rather than getBoundary so closed periodic
            # boundary curves (e.g., circular/elliptical holes) still expose their
            # seam vertex instead of cancelling it to an empty boundary.
            _, down_points = gmsh.model.getAdjacencies(1, curve)
            exterior_points.update(int(abs(t)) for t in down_points)
    result = []
    for crack in cracks:
        group = crack.physical_group or crack.name
        tag = groups.get(group)
        if tag is None:
            try:
                tag = int(group)
            except ValueError:
                raise ValueError(
                    f"Crack '{crack.name}': unknown curve Physical Group '{group}'"
                ) from None
        curves = list(gmsh.model.getEntitiesForPhysicalGroup(1, tag))
        # An open curve needs endpoint geometry for automatic/start/end tip
        # selection. Actual unsplit mesh connectivity is checked by the plugin
        # wrapper after meshing, including on imported discrete meshes.
        endpoints = gmsh.model.getBoundary([(1, c) for c in curves], oriented=False)
        tips = sorted({t for d, t in endpoints if d == 0})
        if not tips:
            raise ValueError(f"Crack '{crack.name}' must be an unsplit embedded open curve")
        open_points = []
        if crack.open_tips in ("start", "end") and crack.endpoints is None:
            raise ValueError(
                f"Crack '{crack.name}' needs endpoints for open_tips='{crack.open_tips}'"
            )
        for point in tips:
            xy = np.asarray(gmsh.model.getValue(0, point, []))[:2] * unit_scale
            requested = crack.open_tips == "both" or (
                crack.open_tips == "auto" and point in exterior_points
            )
            if crack.open_tips in ("start", "end"):
                endpoint = crack.endpoints[0 if crack.open_tips == "start" else 1]
                requested = bool(np.linalg.norm(xy - endpoint) < 1e-9)
            if requested:
                open_points.append(point)
        if crack.open_tips in ("start", "end") and not open_points:
            raise ValueError(
                f"Crack '{crack.name}': requested open tip does not match a curve endpoint"
            )
        result.append((crack.name, int(tag), tuple(open_points)))
    return result


def load_msh(
    path: str | os.PathLike[str],
    *,
    degree: int | None = None,
    unit_scale: float = 1.0,
    cracks: tuple[CrackSpec, ...] = (),
    save_msh_path: str | os.PathLike[str] | None = None,
) -> UnstructuredMesh:
    """Load an existing 2D Gmsh ``.msh`` file into a standalone :class:`UnstructuredMesh`."""
    msh_path = Path(path)
    if not msh_path.is_file():
        raise FileNotFoundError(f"Gmsh mesh file not found: {msh_path}")
    if not math.isfinite(unit_scale) or unit_scale <= 0.0:
        raise ValueError("unit_scale must be finite and positive")
    if degree is not None and (isinstance(degree, (bool, np.bool_)) or degree not in (1, 2)):
        raise ValueError("degree must be 1 or 2")
    if save_msh_path is not None:
        target = Path(save_msh_path)
        if target.exists() and target.samefile(msh_path):
            raise ValueError(
                "Refusing to overwrite the input mesh. Choose a different output directory."
            )
    with _gmsh_session(model_name=f"msh_{msh_path.stem}") as gmsh:
        gmsh.merge(str(msh_path))
        if degree is not None:
            gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)
            gmsh.model.mesh.setOrder(int(degree))
            gmsh.model.mesh.renumberNodes()
            gmsh.model.mesh.renumberElements()
        _apply_cracks_plugin(gmsh, _prepare_imported_cracks(gmsh, cracks, unit_scale=unit_scale))
        _write_mesh(gmsh, save_msh_path)
        return _extract_from_gmsh_model(
            gmsh,
            unit_scale=unit_scale,
            source_description=f"msh:{msh_path}",
        )


def inspect_mesh(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Inspect a ``.msh`` or CAD (``.step``/``.stp``/``.iges``/``.brep``) file without solving."""
    fpath = Path(path)
    if not fpath.is_file():
        raise FileNotFoundError(f"File not found: {fpath}")
    suffix = fpath.suffix.lower()
    if suffix == ".msh":
        mesh = load_msh(fpath)
        q = mesh.quality
        return {
            "kind": "msh",
            "path": str(fpath),
            "cell_type": q.cell_type,
            "degree": q.degree,
            "n_nodes": q.n_nodes,
            "n_cells": q.n_cells,
            "n_facets": q.n_facets,
            "h_min": q.h_min,
            "h_max": q.h_max,
            "min_jacobian": q.min_jacobian,
            "bbox": q.bbox,
            "physical_groups": q.physical_groups,
        }
    with _gmsh_session(model_name=f"cad_{fpath.stem}") as gmsh:
        gmsh.option.setString("Geometry.OCCTargetUnit", "M")
        gmsh.model.occ.importShapes(str(fpath))
        gmsh.model.occ.synchronize()
        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(-1, -1)
        surfs = gmsh.model.getEntities(2)
        curves = gmsh.model.getEntities(1)
        return {
            "kind": "cad",
            "path": str(fpath),
            "n_surfaces": len(surfs),
            "n_curves": len(curves),
            "bbox_m": (xmin, xmax, ymin, ymax, zmin, zmax),
            "surface_tags": [t for _, t in surfs],
            "curve_tags": [t for _, t in curves],
        }


def build_cad_mesh(
    cad_path: str | os.PathLike[str],
    *,
    region_surfaces: Mapping[str, list[int]] | None = None,
    boundary_curves: Mapping[str, list[int]] | None = None,
    region_tags: Mapping[str, int] | None = None,
    element_type: str = "quad",
    degree: int = 2,
    mesh_size: float = 1e-3,
    cad_units: str = "M",
    unit_scale: float = 1.0,
    save_msh_path: str | os.PathLike[str] | None = None,
    cracks: tuple[CrackSpec, ...] = (),
) -> UnstructuredMesh:
    """Import a 2D CAD file (``.step``/``.iges``/``.brep``) via OpenCASCADE and mesh it."""
    fpath = Path(cad_path)
    if not fpath.is_file():
        raise FileNotFoundError(f"CAD file not found: {fpath}")
    _validate_mesh_parameters(element_type, degree, mesh_size=mesh_size, unit_scale=unit_scale)
    with _gmsh_session(model_name=f"cad_{fpath.stem}") as gmsh:
        if cad_units:
            gmsh.option.setString("Geometry.OCCTargetUnit", cad_units)
        imported = gmsh.model.occ.importShapes(str(fpath))
        gmsh.model.occ.synchronize()
        surfs = [(d, t) for d, t in imported if d == 2]
        original_surfs = {t for _, t in surfs}
        original_curves = {t for _, t in gmsh.model.getEntities(1)}
        # OCC's fragment history can omit boundary curves reconstructed while
        # embedding an interior slit. Keep independent geometry references for
        # an exact closest-point fallback, never relying on reused entity tags.
        curve_references = {t: gmsh.model.occ.copy([(1, t)])[0][1] for t in sorted(original_curves)}
        gmsh.model.occ.synchronize()
        for label, mapping, available in (
            ("region_surfaces", region_surfaces, original_surfs),
            ("boundary_curves", boundary_curves, original_curves),
        ):
            for name, tags in (mapping or {}).items():
                if not tags or not set(tags) <= available:
                    raise ValueError(f"CAD {label} '{name}' references missing entity tags {tags}")

        crack_lines = []
        for crack in cracks:
            if crack.endpoints is not None and crack.physical_group is None:
                pts = [
                    gmsh.model.occ.addPoint(x / unit_scale, y / unit_scale, 0.0)
                    for x, y in crack.endpoints
                ]
                crack_lines.append((1, gmsh.model.occ.addLine(*pts)))
        # Include original curves as fragment tools, obtaining explicit history
        # for both surfaces and curves rather than assuming their tags survive.
        tools = [(1, t) for t in sorted(original_curves)] + crack_lines
        if surfs:
            _, history = gmsh.model.occ.fragment(surfs, tools)
            surface_map = {
                t: [new for d, new in history[i] if d == 2] for i, (_, t) in enumerate(surfs)
            }
            curve_map = {
                t: [new for d, new in history[len(surfs) + i] if d == 1]
                for i, (_, t) in enumerate(tools)
            }
        else:
            surface_map, curve_map = {}, {}
        gmsh.model.occ.synchronize()

        reference_tags = set(curve_references.values())
        candidates = [t for _, t in gmsh.model.getEntities(1) if t not in reference_tags]
        for original, reference in curve_references.items():
            if curve_map.get(original):
                continue
            mapped = []
            bounds = gmsh.model.getBoundingBox(1, reference)
            scale = max(bounds[3] - bounds[0], bounds[4] - bounds[1], 1e-6)
            ref_lo, ref_hi = gmsh.model.getParametrizationBounds(1, reference)
            param_tol = 1e-8 * max(float(ref_hi[0] - ref_lo[0]), 1e-12)
            for candidate in candidates:
                lo, hi = gmsh.model.getParametrizationBounds(1, candidate)
                sample = np.linspace(float(lo[0]), float(hi[0]), 7)
                xyz = np.asarray(gmsh.model.getValue(1, candidate, sample)).reshape(-1, 3)
                projected, parameters = gmsh.model.getClosestPoint(1, reference, xyz.ravel())
                projected = np.asarray(projected).reshape(-1, 3)
                parameters = np.asarray(parameters)
                if (
                    np.max(np.linalg.norm(xyz - projected, axis=1)) < 1e-8 * scale
                    and np.all(parameters >= ref_lo[0] - param_tol)
                    and np.all(parameters <= ref_hi[0] + param_tol)
                ):
                    mapped.append(candidate)
            curve_map[original] = mapped
        gmsh.model.occ.remove([(1, t) for t in reference_tags], recursive=True)
        gmsh.model.occ.synchronize()

        all_surfs = [t for _, t in gmsh.model.getEntities(2)]
        if not all_surfs:
            raise ValueError(f"CAD file '{fpath}' contains no 2D surfaces")
        if region_surfaces:
            mapped_regions = {}
            for name, tags in region_surfaces.items():
                mapped = sorted({new for t in tags for new in surface_map[int(t)]})
                if not mapped:
                    raise ValueError(f"CAD region '{name}' vanished during fragmentation")
                mapped_regions[name] = mapped
            assigned: set[int] = set()
            for name, mapped in mapped_regions.items():
                if assigned.intersection(mapped):
                    raise ValueError(f"CAD region '{name}' overlaps another material region")
                assigned.update(mapped)
            if assigned != set(all_surfs):
                raise ValueError("CAD region_surfaces must cover every surface exactly once")
            # Reserve explicit physical tags before allocating automatic tags.
            for name in sorted(mapped_regions, key=lambda n: n not in (region_tags or {})):
                gmsh.model.addPhysicalGroup(
                    2, mapped_regions[name], tag=(region_tags or {}).get(name, -1), name=str(name)
                )
        else:
            if len(all_surfs) == 1:
                gmsh.model.addPhysicalGroup(2, all_surfs, name="solid")
            else:
                for i, t in enumerate(all_surfs):
                    gmsh.model.addPhysicalGroup(2, [t], name=f"region_{i}")

        if boundary_curves:
            for name, tags in boundary_curves.items():
                mapped = sorted({new for t in tags for new in curve_map[int(t)]})
                if not mapped:
                    raise ValueError(f"CAD boundary '{name}' vanished during fragmentation")
                gmsh.model.addPhysicalGroup(1, mapped, name=str(name))

        endpoint_cracks = [
            c for c in cracks if c.endpoints is not None and c.physical_group is None
        ]
        for crack, (_, line) in zip(endpoint_cracks, crack_lines, strict=True):
            gmsh.model.addPhysicalGroup(1, curve_map[line], name=crack.name)
        crack_args = _prepare_imported_cracks(gmsh, cracks, unit_scale=unit_scale)

        _configure_gmsh_meshing(
            gmsh, element_type=element_type, degree=degree, h_global=mesh_size / unit_scale
        )
        _generate_and_optimize_2d_mesh(gmsh, degree=degree)
        _apply_cracks_plugin(gmsh, crack_args)
        gmsh.model.mesh.renumberNodes()
        gmsh.model.mesh.renumberElements()
        _write_mesh(gmsh, save_msh_path)
        return _extract_from_gmsh_model(
            gmsh,
            unit_scale=unit_scale,
            source_description=f"cad:{fpath}",
        )


def build_cylinder_in_fluid_mesh(
    *,
    radius_cylinder: float,
    radius_outer: float,
    radius_inner_sponge: float | None = None,
    center: tuple[float, float] = (0.0, 0.0),
    h_cylinder: float,
    h_fluid: float | None = None,
    h_outer: float | None = None,
    element_type: str = "quad",
    degree: int = 2,
    solid_name: str = "cylinder",
    fluid_name: str = "fluid",
    outer_boundary_name: str = "outer",
    interface_name: str = "interface",
    save_msh_path: str | os.PathLike[str] | None = None,
) -> UnstructuredMesh:
    """Build a conforming curved 2D circular elastic cylinder inside a circular acoustic fluid.

    Generates exact curved isoparametric ``quad9`` (or ``quad4``/``tri3``/``tri6``)
    cells along the circular fluid-solid interface ``r = radius_cylinder`` for the
    exact analytical Faran (1951) scattering benchmark.
    """
    a = float(radius_cylinder)
    r_out = float(radius_outer)
    cx, cy = float(center[0]), float(center[1])
    if not all(map(math.isfinite, (a, r_out, cx, cy))):
        raise ValueError("Cylinder center and radii must be finite")
    if a <= 0.0 or r_out <= a:
        raise ValueError(f"Require 0 < radius_cylinder ({a}) < radius_outer ({r_out})")
    h_cyl = float(h_cylinder)
    h_fl = float(h_fluid if h_fluid is not None else h_cyl)
    h_ext = float(h_outer if h_outer is not None else 1.5 * h_fl)

    _validate_mesh_parameters(element_type, degree, h_cylinder=h_cyl, h_fluid=h_fl, h_outer=h_ext)
    with _gmsh_session(model_name="cylinder_in_fluid") as gmsh:
        geo = gmsh.model.geo
        p_c = geo.addPoint(cx, cy, 0.0)

        # 5-block O-grid inside the cylinder (r <= a) + conforming 4-block fluid
        # collar (a <= r <= r_col) eliminates circular-seam obtuse quad corners
        # so every curved quad9 element meets r = a orthogonally with well-conditioned
        # GLL Jacobians at all mesh resolutions.
        r_sq = 0.55 * a
        r_sp = (
            float(radius_inner_sponge)
            if (radius_inner_sponge is not None and a < float(radius_inner_sponge) < r_out)
            else None
        )
        collar_dr = min(h_fl, 0.25 * (r_out - a))
        if r_sp is not None:
            collar_dr = min(collar_dr, 0.4 * (r_sp - a))
        r_col = a + collar_dr

        angles = [math.pi / 4.0 + k * (math.pi / 2.0) for k in range(4)]
        p_sq = [
            geo.addPoint(cx + r_sq * math.cos(th), cy + r_sq * math.sin(th), 0.0) for th in angles
        ]
        p_a = [geo.addPoint(cx + a * math.cos(th), cy + a * math.sin(th), 0.0) for th in angles]
        p_co = [
            geo.addPoint(cx + r_col * math.cos(th), cy + r_col * math.sin(th), 0.0) for th in angles
        ]
        p_ou = [
            geo.addPoint(cx + r_out * math.cos(th), cy + r_out * math.sin(th), 0.0) for th in angles
        ]

        l_sq = [geo.addLine(p_sq[k], p_sq[(k + 1) % 4]) for k in range(4)]
        c_a = [geo.addCircleArc(p_a[k], p_c, p_a[(k + 1) % 4]) for k in range(4)]
        c_co = [geo.addCircleArc(p_co[k], p_c, p_co[(k + 1) % 4]) for k in range(4)]
        c_ou = [geo.addCircleArc(p_ou[k], p_c, p_ou[(k + 1) % 4]) for k in range(4)]
        l_rad_in = [geo.addLine(p_sq[k], p_a[k]) for k in range(4)]
        l_rad_col = [geo.addLine(p_a[k], p_co[k]) for k in range(4)]

        # 5 solid surfaces: central square + 4 curved circular sectors
        s_sq = geo.addPlaneSurface([geo.addCurveLoop(l_sq)])
        s_sec = [
            geo.addPlaneSurface(
                [geo.addCurveLoop([l_sq[k], l_rad_in[(k + 1) % 4], -c_a[k], -l_rad_in[k]])]
            )
            for k in range(4)
        ]
        cyl_surfs = [s_sq, *s_sec]

        # 4 conforming inner fluid collar surfaces immediately outside r = a
        s_col = [
            geo.addPlaneSurface(
                [geo.addCurveLoop([c_a[k], l_rad_col[(k + 1) % 4], -c_co[k], -l_rad_col[k]])]
            )
            for k in range(4)
        ]

        # Outer fluid region from r_col to r_out (optionally partitioned at r_sp)
        fluid_free_surfs: list[int] = []
        cl_col_loop = geo.addCurveLoop(c_co)
        cl_ou_loop = geo.addCurveLoop(c_ou)
        if r_sp is not None and r_col < r_sp < r_out:
            p_sp = [
                geo.addPoint(cx + r_sp * math.cos(th), cy + r_sp * math.sin(th), 0.0)
                for th in angles
            ]
            c_sp = [geo.addCircleArc(p_sp[k], p_c, p_sp[(k + 1) % 4]) for k in range(4)]
            cl_sp_loop = geo.addCurveLoop(c_sp)
            fluid_free_surfs.append(geo.addPlaneSurface([cl_sp_loop, cl_col_loop]))
            fluid_free_surfs.append(geo.addPlaneSurface([cl_ou_loop, cl_sp_loop]))
        else:
            fluid_free_surfs.append(geo.addPlaneSurface([cl_ou_loop, cl_col_loop]))

        fluid_surfs = [*s_col, *fluid_free_surfs]

        if element_type == "quad":
            # Even segment counts are required on curves shared with unstructured
            # surfaces when Mesh.SubdivisionAlgorithm = 1 splits each edge by 2.
            def _even_at_least(val: float, lo: int = 2) -> int:
                n = max(lo, round(val))
                return n + (n % 2)

            n_arc = _even_at_least((0.5 * math.pi * a) / h_cyl, lo=2)
            n_rad = _even_at_least((a - r_sq) / h_cyl, lo=2)
            n_col = _even_at_least(collar_dr / h_fl, lo=2)
            for ctag in (*l_sq, *c_a, *c_co):
                geo.mesh.setTransfiniteCurve(ctag, n_arc + 1)
            for ctag in l_rad_in:
                geo.mesh.setTransfiniteCurve(ctag, n_rad + 1)
            for ctag in l_rad_col:
                geo.mesh.setTransfiniteCurve(ctag, n_col + 1)
            for stag in (*cyl_surfs, *s_col):
                geo.mesh.setTransfiniteSurface(stag)
                geo.mesh.setRecombine(2, stag)

        geo.synchronize()
        gmsh.model.addPhysicalGroup(2, cyl_surfs, name=solid_name)
        gmsh.model.addPhysicalGroup(2, fluid_surfs, name=fluid_name)
        gmsh.model.addPhysicalGroup(1, c_a, name=interface_name)
        gmsh.model.addPhysicalGroup(1, c_ou, name=outer_boundary_name)

        # Smooth distance-based mesh sizing field: fine near cylinder, coarser in sponge
        f_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_dist, "CurvesList", c_a)
        gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 120)

        r_sponge_start = r_sp if r_sp is not None else a + 0.6 * (r_out - a)
        f_thresh = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_thresh, "InField", f_dist)
        gmsh.model.mesh.field.setNumber(f_thresh, "SizeMin", h_fl)
        gmsh.model.mesh.field.setNumber(f_thresh, "SizeMax", h_ext)
        gmsh.model.mesh.field.setNumber(f_thresh, "DistMin", max(0.0, r_sponge_start - a))
        gmsh.model.mesh.field.setNumber(f_thresh, "DistMax", r_out - a)

        if element_type != "quad":
            f_cyl = gmsh.model.mesh.field.add("Constant")
            gmsh.model.mesh.field.setNumbers(f_cyl, "SurfacesList", cyl_surfs)
            gmsh.model.mesh.field.setNumber(f_cyl, "VIn", h_cyl)
            gmsh.model.mesh.field.setNumber(f_cyl, "VOut", 1e9)
            f_min = gmsh.model.mesh.field.add("Min")
            gmsh.model.mesh.field.setNumbers(f_min, "FieldsList", [f_thresh, f_cyl])
            gmsh.model.mesh.field.setAsBackgroundMesh(f_min)
        else:
            gmsh.model.mesh.field.setAsBackgroundMesh(f_thresh)

        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        _configure_gmsh_meshing(gmsh, element_type=element_type, degree=degree)
        _generate_and_optimize_2d_mesh(gmsh, degree=degree)
        gmsh.model.mesh.renumberNodes()
        gmsh.model.mesh.renumberElements()
        _write_mesh(gmsh, save_msh_path)
        return _extract_from_gmsh_model(
            gmsh,
            source_description=(
                f"parametric:cylinder_in_fluid(a={a:g},R={r_out:g},{element_type},p={degree})"
            ),
        )


def build_plate_with_defect_mesh(
    *,
    length: float,
    thickness: float,
    h_mesh: float,
    h_defect: float | None = None,
    defect: Mapping[str, Any] | None = None,
    cracks: tuple[CrackSpec, ...] = (),
    element_type: str = "quad",
    degree: int = 2,
    solid_name: str = "plate",
    inclusion_name: str = "inclusion",
    save_msh_path: str | os.PathLike[str] | None = None,
) -> UnstructuredMesh:
    """Build a 2D solid plate with an optional notch, hole, inclusion, or zero-thickness crack."""
    L = float(length)
    H = float(thickness)
    h_def = float(h_defect if h_defect is not None else 0.5 * h_mesh)

    _validate_mesh_parameters(
        element_type, degree, length=L, thickness=H, h_mesh=h_mesh, h_defect=h_def
    )
    with _gmsh_session(model_name="plate_with_defect") as gmsh:
        occ = gmsh.model.occ
        plate_tag = occ.addRectangle(0.0, 0.0, 0.0, L, H)
        plate_surfs = [(2, plate_tag)]
        inc_surfs: list[int] = []
        defect_focus_pt: tuple[float, float] | None = None
        defect_focus_r: float = 0.0

        if defect:
            dkind = str(defect["type"]).strip().lower()
            if dkind == "notch":
                x_c = float(defect["x_center"])
                w = float(defect["width"])
                depth = float(defect["depth"])
                side = str(defect.get("side", "top")).strip().lower()
                if side not in ("top", "bottom"):
                    raise ValueError("Notch side must be top or bottom")
                y0 = H - depth if side == "top" else 0.0
                cutter = occ.addRectangle(x_c - 0.5 * w, y0, 0.0, w, depth)
                out, _ = occ.cut(plate_surfs, [(2, cutter)])
                plate_surfs = [(d, t) for d, t in out if d == 2]
                defect_focus_pt = (x_c, H - 0.5 * depth if side == "top" else 0.5 * depth)
                defect_focus_r = max(w, depth) * 2.0
            elif dkind == "hole":
                x_c = float(defect["x_center"])
                y_c = float(defect.get("y_center", 0.5 * H))
                rx = float(defect.get("radius", defect.get("rx")))
                ry = float(defect.get("ry", rx))
                if ry > rx:
                    cutter = occ.addDisk(x_c, y_c, 0.0, ry, rx)
                    occ.rotate([(2, cutter)], x_c, y_c, 0.0, 0.0, 0.0, 1.0, 0.5 * math.pi)
                else:
                    cutter = occ.addDisk(x_c, y_c, 0.0, rx, ry)
                out, _ = occ.cut(plate_surfs, [(2, cutter)])
                plate_surfs = [(d, t) for d, t in out if d == 2]
                defect_focus_pt = (x_c, y_c)
                defect_focus_r = max(rx, ry) * 2.5
            elif dkind == "inclusion":
                x_c = float(defect["x_center"])
                y_c = float(defect.get("y_center", 0.5 * H))
                rx = float(defect.get("radius", defect.get("rx")))
                ry = float(defect.get("ry", rx))
                if ry > rx:
                    inc = occ.addDisk(x_c, y_c, 0.0, ry, rx)
                    occ.rotate([(2, inc)], x_c, y_c, 0.0, 0.0, 0.0, 1.0, 0.5 * math.pi)
                else:
                    inc = occ.addDisk(x_c, y_c, 0.0, rx, ry)
                out, out_map = occ.fragment(plate_surfs, [(2, inc)])
                inc_tags_set = {t for d, t in out_map[1] if d == 2}
                inc_surfs = sorted(inc_tags_set)
                plate_surfs = [(d, t) for d, t in out if d == 2 and t not in inc_tags_set]
                defect_focus_pt = (x_c, y_c)
                defect_focus_r = max(rx, ry) * 2.5
            else:
                raise ValueError(
                    f"Unsupported plate defect type {dkind!r}; choose 'notch', 'hole', or 'inclusion'"
                )

        # Embed any zero-thickness crack segments before meshing
        crack_entries: list[tuple[str, tuple[float, float], tuple[float, float], str]] = []
        crack_lines: list[tuple[int, int]] = []
        for cspec in cracks:
            if cspec.endpoints is None:
                raise ValueError(f"Parametric crack '{cspec.name}' requires endpoints")
            (x0, y0), (x1, y1) = cspec.endpoints
            p0 = occ.addPoint(x0, y0, 0.0)
            p1 = occ.addPoint(x1, y1, 0.0)
            ltag = occ.addLine(p0, p1)
            crack_lines.append((1, ltag))
            crack_entries.append(
                (cspec.physical_group or cspec.name, (x0, y0), (x1, y1), cspec.open_tips)
            )
            defect_focus_pt = (0.5 * (x0 + x1), 0.5 * (y0 + y1))
            defect_focus_r = max(defect_focus_r, math.hypot(x1 - x0, y1 - y0) * 1.5)

        if crack_lines:
            all_s = plate_surfs + [(2, t) for t in inc_surfs]
            out, out_map = occ.fragment(all_s, crack_lines)
            n_plate = len(plate_surfs)
            n_inclusions = len(inc_surfs)
            plate_surfs = [(d, t) for sub in out_map[:n_plate] for d, t in sub if d == 2]
            inc_surfs = [
                t for sub in out_map[n_plate : n_plate + n_inclusions] for d, t in sub if d == 2
            ]
            mapped_crack_curves = [
                [t for d, t in sub if d == 1] for sub in out_map[n_plate + n_inclusions :]
            ]
        else:
            mapped_crack_curves = []

        occ.synchronize()

        gmsh.model.addPhysicalGroup(2, [t for _, t in plate_surfs], name=solid_name)
        if inc_surfs:
            gmsh.model.addPhysicalGroup(2, inc_surfs, name=inclusion_name)

        # Tag outer plate boundaries (top, bottom, left, right)
        # Note: OpenCASCADE pads getBoundingBox by Precision::Confusion() (~1e-7 m),
        # so tolerance must safely exceed 1e-7 while staying tiny relative to plate size.
        tol = max(1e-5 * max(L, H), 1e-6)
        top_c, bot_c, left_c, right_c = [], [], [], []
        for _, ctag in gmsh.model.getEntities(1):
            xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(1, ctag)
            if abs(ymin - H) < tol and abs(ymax - H) < tol:
                top_c.append(ctag)
            elif abs(ymin) < tol and abs(ymax) < tol:
                bot_c.append(ctag)
            elif abs(xmin) < tol and abs(xmax) < tol:
                left_c.append(ctag)
            elif abs(xmin - L) < tol and abs(xmax - L) < tol:
                right_c.append(ctag)
        for bname, clist in (
            ("top", top_c),
            ("bottom", bot_c),
            ("left", left_c),
            ("right", right_c),
        ):
            if clist:
                gmsh.model.addPhysicalGroup(1, clist, name=bname)

        # Prepare crack physical groups and select genuinely exterior tips via topology
        # (including mouths on hole rims and notch walls, not just the outer rectangle).
        for (cname, _, _, _), ctags in zip(crack_entries, mapped_crack_curves, strict=True):
            gmsh.model.addPhysicalGroup(1, ctags, name=cname)
        crack_plugin_args = _prepare_imported_cracks(gmsh, cracks)

        # Sizing field: refined near defect/crack, uniform h_mesh elsewhere
        if defect_focus_pt is not None:
            f_ball = gmsh.model.mesh.field.add("Ball")
            gmsh.model.mesh.field.setNumber(f_ball, "VIn", h_def)
            gmsh.model.mesh.field.setNumber(f_ball, "VOut", h_mesh)
            gmsh.model.mesh.field.setNumber(f_ball, "XCenter", defect_focus_pt[0])
            gmsh.model.mesh.field.setNumber(f_ball, "YCenter", defect_focus_pt[1])
            gmsh.model.mesh.field.setNumber(f_ball, "Radius", defect_focus_r)
            gmsh.model.mesh.field.setNumber(f_ball, "Thickness", defect_focus_r)
            gmsh.model.mesh.field.setAsBackgroundMesh(f_ball)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
            _configure_gmsh_meshing(gmsh, element_type=element_type, degree=degree)
        else:
            _configure_gmsh_meshing(gmsh, element_type=element_type, degree=degree, h_global=h_mesh)

        _generate_and_optimize_2d_mesh(gmsh, degree=degree)
        _apply_cracks_plugin(gmsh, crack_plugin_args)
        gmsh.model.mesh.renumberNodes()
        gmsh.model.mesh.renumberElements()
        _write_mesh(gmsh, save_msh_path)
        return _extract_from_gmsh_model(
            gmsh,
            source_description=(
                f"parametric:plate_with_defect(L={L:g},H={H:g},{element_type},p={degree})"
            ),
        )


def build_irregular_cavity_mesh(
    *,
    width: float = 1.0,
    height: float = 1.0,
    interface_amplitude: float = 0.08,
    h_mesh: float = 0.12,
    element_type: str = "quad",
    degree: int = 2,
    solid_name: str = "solid",
    fluid_name: str = "fluid",
    save_msh_path: str | os.PathLike[str] | None = None,
) -> UnstructuredMesh:
    """Build a closed 2D solid-fluid cavity separated by a curved sinusoidal interface.

    Ideal for testing curved interface coupling, Proposition 1 bounds, and exact
    energy conservation without absorbing sponges.
    """
    W, H = float(width), float(height)
    amp = float(interface_amplitude)
    y_mid = 0.5 * H
    n_pts = 9

    _validate_mesh_parameters(element_type, degree, width=W, height=H, h_mesh=h_mesh)
    if not math.isfinite(amp) or abs(amp) >= y_mid:
        raise ValueError(
            "interface_amplitude must be finite and smaller in magnitude than height/2"
        )
    with _gmsh_session(model_name="irregular_cavity") as gmsh:
        occ = gmsh.model.occ
        p_bl = occ.addPoint(0.0, 0.0, 0.0)
        p_br = occ.addPoint(W, 0.0, 0.0)
        p_tr = occ.addPoint(W, H, 0.0)
        p_tl = occ.addPoint(0.0, H, 0.0)

        xs = np.linspace(0.0, W, n_pts)
        ys = y_mid + amp * np.sin(2.0 * np.pi * xs / W)
        iface_pts = [occ.addPoint(float(x), float(y), 0.0) for x, y in zip(xs, ys, strict=True)]
        c_iface = occ.addSpline(iface_pts)

        c_bot = occ.addLine(p_bl, p_br)
        c_r_bot = occ.addLine(p_br, iface_pts[-1])
        c_l_bot = occ.addLine(iface_pts[0], p_bl)
        loop_solid = occ.addCurveLoop([c_bot, c_r_bot, -c_iface, c_l_bot])
        s_solid = occ.addPlaneSurface([loop_solid])

        c_r_top = occ.addLine(iface_pts[-1], p_tr)
        c_top = occ.addLine(p_tr, p_tl)
        c_l_top = occ.addLine(p_tl, iface_pts[0])
        loop_fluid = occ.addCurveLoop([c_iface, c_r_top, c_top, c_l_top])
        s_fluid = occ.addPlaneSurface([loop_fluid])

        occ.synchronize()
        gmsh.model.addPhysicalGroup(2, [s_solid], name=solid_name)
        gmsh.model.addPhysicalGroup(2, [s_fluid], name=fluid_name)
        gmsh.model.addPhysicalGroup(1, [c_bot], name="bottom")
        gmsh.model.addPhysicalGroup(1, [c_top], name="top")
        gmsh.model.addPhysicalGroup(1, [c_l_bot, c_l_top], name="left")
        gmsh.model.addPhysicalGroup(1, [c_r_bot, c_r_top], name="right")
        gmsh.model.addPhysicalGroup(1, [c_iface], name="interface")

        _configure_gmsh_meshing(gmsh, element_type=element_type, degree=degree, h_global=h_mesh)
        _generate_and_optimize_2d_mesh(gmsh, degree=degree)
        gmsh.model.mesh.renumberNodes()
        gmsh.model.mesh.renumberElements()
        _write_mesh(gmsh, save_msh_path)
        return _extract_from_gmsh_model(
            gmsh,
            source_description=f"parametric:irregular_cavity({element_type},p={degree})",
        )


def build_mesh_from_spec(
    spec: IrregularGeometrySpec,
    *,
    output_dir: str | os.PathLike[str] | None = None,
) -> UnstructuredMesh:
    """Dispatch mesh construction according to ``spec.mesh_source``."""
    save_path = (
        Path(output_dir) / "mesh.msh" if (spec.save_mesh and output_dir is not None) else None
    )
    if spec.mesh_source == "msh":
        assert spec.mesh_file is not None
        return load_msh(
            spec.mesh_file,
            degree=spec.degree,
            unit_scale=spec.unit_scale,
            cracks=spec.cracks,
            save_msh_path=save_path,
        )

    if spec.mesh_source == "cad":
        assert spec.mesh_file is not None
        h = spec.mesh_size if spec.mesh_size is not None else 1e-3
        region_surfs = {name: list(tags) for name, tags in spec.region_surfaces.items()} or None
        return build_cad_mesh(
            spec.mesh_file,
            region_surfaces=region_surfs,
            region_tags={
                r.name: r.physical_tag for r in spec.regions if r.physical_tag is not None
            },
            boundary_curves={name: list(tags) for name, tags in spec.boundary_curves.items()},
            cracks=spec.cracks,
            element_type=spec.element_type,
            degree=spec.degree,
            mesh_size=h,
            cad_units=spec.cad_units,
            unit_scale=spec.unit_scale,
            save_msh_path=save_path,
        )

    # mesh_source == "parametric_defect"
    p = spec.parametric
    geom = str(p.get("geometry", "")).strip().lower()
    if geom == "cylinder_in_fluid":
        solid_names = [r.name for r in spec.regions if not r.material.get("is_acoustic")]
        fluid_names = [r.name for r in spec.regions if r.material.get("is_acoustic")]
        h_cyl = float(p.get("h_cylinder", spec.defect_mesh_size or spec.mesh_size or 1e-3))
        h_fl = float(p.get("h_fluid", spec.mesh_size or h_cyl))
        h_out = float(p["h_outer"]) if "h_outer" in p else None
        r_in_sp = (
            spec.sponge.radial_r_in
            if spec.sponge.kind == "radial" and spec.sponge.radial_r_in > 0.0
            else p.get("radius_inner_sponge")
        )
        return build_cylinder_in_fluid_mesh(
            radius_cylinder=float(p["radius_cylinder"]),
            radius_outer=float(p["radius_outer"]),
            radius_inner_sponge=float(r_in_sp) if r_in_sp is not None else None,
            center=tuple(float(v) for v in p.get("center", (0.0, 0.0))),
            h_cylinder=h_cyl,
            h_fluid=h_fl,
            h_outer=h_out,
            element_type=spec.element_type,
            degree=spec.degree,
            solid_name=solid_names[0] if solid_names else "cylinder",
            fluid_name=fluid_names[0] if fluid_names else "fluid",
            save_msh_path=save_path,
        )
    if geom == "plate_with_defect":
        region_names = [r.name for r in spec.regions]
        return build_plate_with_defect_mesh(
            length=float(p["length"]),
            thickness=float(p["thickness"]),
            h_mesh=float(p.get("h_mesh", spec.mesh_size or 1e-3)),
            h_defect=float(p["h_defect"]) if "h_defect" in p else spec.defect_mesh_size,
            defect=p.get("defect"),
            cracks=spec.cracks,
            element_type=spec.element_type,
            degree=spec.degree,
            solid_name=region_names[0] if region_names else "plate",
            inclusion_name=region_names[1] if len(region_names) > 1 else "inclusion",
            save_msh_path=save_path,
        )
    if geom == "irregular_cavity":
        solid_names = [r.name for r in spec.regions if not r.material.get("is_acoustic")]
        fluid_names = [r.name for r in spec.regions if r.material.get("is_acoustic")]
        return build_irregular_cavity_mesh(
            width=float(p.get("width", 1.0)),
            height=float(p.get("height", 1.0)),
            interface_amplitude=float(p.get("interface_amplitude", 0.08)),
            h_mesh=float(p.get("h_mesh", spec.mesh_size or 0.12)),
            element_type=spec.element_type,
            degree=spec.degree,
            solid_name=solid_names[0] if solid_names else "solid",
            fluid_name=fluid_names[0] if fluid_names else "fluid",
            save_msh_path=save_path,
        )
    raise ValueError(
        f"Unknown parametric geometry {geom!r}; choose from "
        "('cylinder_in_fluid', 'plate_with_defect', 'irregular_cavity')"
    )
