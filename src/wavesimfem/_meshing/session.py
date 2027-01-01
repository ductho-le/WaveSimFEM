"""Gmsh session management, mesh data containers, and meshing option helpers."""

from __future__ import annotations

import contextlib
import ctypes
import math
import os
import sys
import tempfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from wavesimfem.errors import MeshError, _MissingDependencyError
from wavesimfem.storage import _output_mode

# Gmsh element type codes supported in 2D and 3D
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
_GMSH_3D_TYPES: dict[int, tuple[str, int, int]] = {
    4: ("tet4", 1, 4),
    11: ("tet10", 2, 10),
    5: ("hex8", 1, 8),
    12: ("hex27", 2, 27),
    92: ("hex64", 3, 64),
    93: ("hex125", 4, 125),
}
_GMSH_2D_FACET_TYPES: dict[int, tuple[str, int, int]] = {
    **_GMSH_2D_TYPES,
    36: ("quad16", 3, 16),
    37: ("quad25", 4, 25),
}


@dataclass(frozen=True)
class MeshQualityReport:
    """Geometric quality diagnostics for an unstructured 2D or 3D mesh."""

    cell_type: str
    degree: int
    n_nodes: int
    n_cells: int
    n_facets: int
    h_min: float
    h_max: float
    min_jacobian: float
    bbox: tuple[float, ...]  # 2D: (x0, x1, y0, y1); 3D: (x0, x1, y0, y1, z0, z1)
    physical_groups: dict[str, tuple[int, int]]  # {name: (dim, tag)}
    dim: int = 2


@dataclass
class UnstructuredMesh:
    """Standalone pure-NumPy unstructured 2D or 3D finite element mesh."""

    nodes: np.ndarray  # (N_nodes, dim) float64
    cell_type: str  # 2D: quad4/9, tri3/6/7; 3D: tet4/10/15, hex8/27
    degree: int  # 1 | 2
    cells: np.ndarray  # (N_cells, n_loc) int64, positively oriented
    cell_tags: np.ndarray  # (N_cells,) int32, dim-D Physical Group tags
    facets: np.ndarray  # (N_facets, n_fnode) int64, (dim-1)-D tagged boundary/interface facets
    facet_tags: np.ndarray  # (N_facets,) int32, (dim-1)-D Physical Group tags
    physical_groups: dict[str, tuple[int, int]]  # {name: (dim, tag)}
    quality: MeshQualityReport
    source_description: str = ""
    physical_groups_by_dim: dict[tuple[int, str], int] = field(default_factory=dict)
    dim: int = 2
    facet_type: str = ""

    @property
    def n_nodes(self) -> int:
        return int(self.nodes.shape[0])

    @property
    def n_cells(self) -> int:
        return int(self.cells.shape[0])

    def physical_tag(self, name: str, *, dim: int | None = None) -> int:
        """Resolve a Physical Group name (or existing numeric tag string) to its integer tag."""
        if dim is not None and (dim, name) in self.physical_groups_by_dim:
            return int(self.physical_groups_by_dim[(dim, name)])
        if dim is not None and self.physical_groups_by_dim:
            other_dims = sorted(
                d for (d, n) in self.physical_groups_by_dim if n == name and d != dim
            )
            if other_dims:
                raise MeshError(
                    f"Physical Group '{name}' has dimension {other_dims[0]}, expected dimension {dim}"
                )
        if name in self.physical_groups:
            gdim, gtag = self.physical_groups[name]
            if dim is not None and gdim != dim:
                raise MeshError(
                    f"Physical Group '{name}' has dimension {gdim}, expected dimension {dim}"
                )
            return int(gtag)
        # Allow numeric string fallback only when the tag actually exists in the requested dim
        avail = sorted(
            {n for (d, n) in self.physical_groups_by_dim if dim is None or d == dim}
            | {k for k, (d, _) in self.physical_groups.items() if dim is None or d == dim}
        )
        try:
            tag_int = int(name)
        except ValueError:
            raise MeshError(
                f"Unknown Physical Group '{name}' (dim={dim}). Available groups: {avail}"
            ) from None
        tags_by_dim: dict[int, set[int]] = {}
        for (d, _), t in self.physical_groups_by_dim.items():
            tags_by_dim.setdefault(int(d), set()).add(int(t))
        for d, t in self.physical_groups.values():
            tags_by_dim.setdefault(int(d), set()).add(int(t))
        if len(self.cell_tags):
            tags_by_dim.setdefault(int(self.dim), set()).update(
                int(t) for t in np.unique(self.cell_tags)
            )
        if len(self.facet_tags):
            tags_by_dim.setdefault(int(self.dim) - 1, set()).update(
                int(t) for t in np.unique(self.facet_tags)
            )
        if dim is None:
            if any(tag_int in tset for tset in tags_by_dim.values()):
                return tag_int
            raise MeshError(
                f"Unknown Physical Group '{name}' (dim={dim}). Available groups: {avail}"
            )
        if tag_int in tags_by_dim.get(int(dim), ()):
            return tag_int
        wrong_dims = sorted(d for d, tset in tags_by_dim.items() if tag_int in tset and d != dim)
        if wrong_dims:
            raise MeshError(
                f"Physical Group tag '{name}' has dimension {wrong_dims[0]}, expected dimension {dim}"
            )
        raise MeshError(f"Unknown Physical Group '{name}' (dim={dim}). Available groups: {avail}")

    def facet_indices(self, name: str) -> np.ndarray:
        """Return 0-based indices into ``self.facets`` for (dim-1)D Physical Group ``name``."""
        tag = self.physical_tag(name, dim=self.dim - 1)
        return np.flatnonzero(self.facet_tags == tag)


def _import_gmsh() -> Any:
    try:
        import gmsh
    except ImportError as exc:
        raise _MissingDependencyError(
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
    "Mesh.Algorithm3D",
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


def _as_mesh_float(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise MeshError(
            f"{name} must be finite and positive" if positive else f"{name} must be finite"
        )
    try:
        fval = float(value)
    except (TypeError, ValueError):
        raise MeshError(
            f"{name} must be finite and positive" if positive else f"{name} must be finite"
        ) from None
    if not math.isfinite(fval) or (positive and fval <= 0.0):
        raise MeshError(
            f"{name} must be finite and positive" if positive else f"{name} must be finite"
        )
    return fval


def _validate_mesh_parameters(
    element_type: str, degree: int, *, dim: int = 2, **sizes: float
) -> None:
    valid_elems = ("tet", "hex") if dim == 3 else ("triangle", "quad")
    if element_type not in valid_elems:
        raise MeshError(f"element_type must be one of {valid_elems} for {dim}D")
    valid_degrees = (1, 2, 3, 4) if (dim == 3 and element_type == "hex") else (1, 2)
    if isinstance(degree, (bool, np.bool_)) or degree not in valid_degrees:
        raise MeshError(f"degree must be in {valid_degrees} for {dim}D {element_type}")
    for name, value in sizes.items():
        _as_mesh_float(value, name, positive=True)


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

    Notes
    -----
    Gmsh's ``HighOrder`` (``OptHom``) optimizer is not bit-for-bit deterministic
    across runs when patches are optimized (even with single-threaded Gmsh
    options). Save the generated ``.msh`` once and reload with :func:`load_msh`
    when bit-exact Q2 mesh reproducibility is required.
    """
    gmsh.model.mesh.generate(2)
    if degree > 1:
        gmsh.model.mesh.setOrder(int(degree))
        gmsh.model.mesh.optimize("HighOrder")


def _configure_gmsh_meshing_3d(
    gmsh: Any,
    *,
    element_type: str,
    degree: int,
    h_global: float | None = None,
    transfinite: bool = False,
) -> None:
    """Configure Gmsh 3D meshing options (HXT tetrahedra or complete hexes)."""
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)  # Q2 -> complete 27-node hex27
    if h_global is not None:
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.25 * h_global)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", h_global)
    if element_type == "hex":
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)
        gmsh.option.setNumber("Mesh.RecombineAll", 0)
        # On arbitrary non-transfinite 3D volumes, SubdivisionAlgorithm=2 produces 100% hexes
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0 if transfinite else 2)
    else:
        gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay 2D surface mesh
        gmsh.option.setNumber("Mesh.Algorithm3D", 10)  # HXT parallel 3D Delaunay
        gmsh.option.setNumber("Mesh.RecombineAll", 0)
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
    gmsh.option.setNumber("Mesh.ElementOrder", int(degree))


def _write_mesh(gmsh: Any, path: str | os.PathLike[str] | None) -> None:
    if path is None:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Preserve the target suffix so Gmsh picks the matching mesh format (e.g. .msh).
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.stem}.",
        suffix=target.suffix or ".msh",
        dir=target.parent,
    )
    try:
        os.close(fd)
        gmsh.write(tmp_name)
        if hasattr(os, "fchmod"):
            os.chmod(tmp_name, _output_mode(target))
        os.replace(tmp_name, target)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp_name)
