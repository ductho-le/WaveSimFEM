"""Standalone Gmsh 2D/3D mesh loader, CAD importer, and parametric scatterer/defect mesher.

``gmsh`` is imported lazily inside functions so users running standard layered
simulations need no Gmsh runtime.

Notes
-----
For curved quadratic (``degree=2``) meshes that trigger Gmsh's ``HighOrder``
(``OptHom``) element-quality optimizer, regenerated node coordinates may vary by
~1e-12–1e-9 m (or more on coarse curved geometries) across runs even with
single-threaded Gmsh options, because Gmsh's internal patch optimizer depends on
runtime allocation order. For bit-for-bit reproducible Q2 simulations, save the
mesh once (``mesh.save_mesh: true`` / ``save_msh_path``) and reload it via
``mesh.source: msh`` / :func:`load_msh`.
"""

from __future__ import annotations

from wavesimfem._meshing.builders_2d import (
    build_cylinder_in_fluid_mesh as build_cylinder_in_fluid_mesh,
)
from wavesimfem._meshing.builders_2d import (
    build_irregular_cavity_mesh as build_irregular_cavity_mesh,
)
from wavesimfem._meshing.builders_2d import (
    build_plate_with_defect_mesh as build_plate_with_defect_mesh,
)
from wavesimfem._meshing.builders_3d import (
    build_irregular_cavity_3d_mesh as build_irregular_cavity_3d_mesh,
)
from wavesimfem._meshing.builders_3d import build_mesh_from_spec as build_mesh_from_spec
from wavesimfem._meshing.builders_3d import (
    build_plate_with_defect_3d_mesh as build_plate_with_defect_3d_mesh,
)
from wavesimfem._meshing.builders_3d import (
    build_sphere_in_fluid_mesh as build_sphere_in_fluid_mesh,
)
from wavesimfem._meshing.cad import _add_occ_3d_crack_surface as _add_occ_3d_crack_surface
from wavesimfem._meshing.cad import _build_cad_mesh_3d as _build_cad_mesh_3d
from wavesimfem._meshing.cad import build_cad_mesh as build_cad_mesh
from wavesimfem._meshing.cad import inspect_mesh as inspect_mesh
from wavesimfem._meshing.cad import load_msh as load_msh
from wavesimfem._meshing.extract import _NODAL_CHECK_PTS as _NODAL_CHECK_PTS
from wavesimfem._meshing.extract import _apply_cracks_plugin as _apply_cracks_plugin
from wavesimfem._meshing.extract import _apply_cracks_plugin_3d as _apply_cracks_plugin_3d
from wavesimfem._meshing.extract import _edge_lengths as _edge_lengths
from wavesimfem._meshing.extract import _edge_lengths_3d as _edge_lengths_3d
from wavesimfem._meshing.extract import _extract_from_gmsh_model as _extract_from_gmsh_model
from wavesimfem._meshing.extract import (
    _extract_from_gmsh_model_3d as _extract_from_gmsh_model_3d,
)
from wavesimfem._meshing.extract import (
    _generate_and_optimize_3d_mesh as _generate_and_optimize_3d_mesh,
)
from wavesimfem._meshing.extract import _gmsh_hex27_min_jacobian as _gmsh_hex27_min_jacobian
from wavesimfem._meshing.extract import _min_nodal_jacobian as _min_nodal_jacobian
from wavesimfem._meshing.extract import _min_nodal_jacobian_3d as _min_nodal_jacobian_3d
from wavesimfem._meshing.extract import _nodal_basis_derivatives as _nodal_basis_derivatives
from wavesimfem._meshing.extract import _orient_cells_positive as _orient_cells_positive
from wavesimfem._meshing.extract import _orient_cells_positive_3d as _orient_cells_positive_3d
from wavesimfem._meshing.extract import _prepare_imported_cracks as _prepare_imported_cracks
from wavesimfem._meshing.extract import (
    _prepare_imported_cracks_3d as _prepare_imported_cracks_3d,
)
from wavesimfem._meshing.session import _GMSH_1D_TYPES as _GMSH_1D_TYPES
from wavesimfem._meshing.session import _GMSH_2D_FACET_TYPES as _GMSH_2D_FACET_TYPES
from wavesimfem._meshing.session import _GMSH_2D_TYPES as _GMSH_2D_TYPES
from wavesimfem._meshing.session import _GMSH_3D_TYPES as _GMSH_3D_TYPES
from wavesimfem._meshing.session import _GMSH_LOCK as _GMSH_LOCK
from wavesimfem._meshing.session import _SESSION_OPTIONS as _SESSION_OPTIONS
from wavesimfem._meshing.session import MeshQualityReport as MeshQualityReport
from wavesimfem._meshing.session import UnstructuredMesh as UnstructuredMesh
from wavesimfem._meshing.session import _configure_gmsh_meshing as _configure_gmsh_meshing
from wavesimfem._meshing.session import (
    _configure_gmsh_meshing_3d as _configure_gmsh_meshing_3d,
)
from wavesimfem._meshing.session import (
    _generate_and_optimize_2d_mesh as _generate_and_optimize_2d_mesh,
)
from wavesimfem._meshing.session import _get_win32_path as _get_win32_path
from wavesimfem._meshing.session import _gmsh_session as _gmsh_session
from wavesimfem._meshing.session import _import_gmsh as _import_gmsh
from wavesimfem._meshing.session import _set_win32_path as _set_win32_path
from wavesimfem._meshing.session import _validate_mesh_parameters as _validate_mesh_parameters
from wavesimfem._meshing.session import _write_mesh as _write_mesh

__all__ = [
    "MeshQualityReport",
    "UnstructuredMesh",
    "build_cad_mesh",
    "build_cylinder_in_fluid_mesh",
    "build_irregular_cavity_3d_mesh",
    "build_irregular_cavity_mesh",
    "build_mesh_from_spec",
    "build_plate_with_defect_3d_mesh",
    "build_plate_with_defect_mesh",
    "build_sphere_in_fluid_mesh",
    "inspect_mesh",
    "load_msh",
]
