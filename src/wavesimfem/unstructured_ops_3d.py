"""Standalone vectorized NumPy/SciPy 3D isoparametric FEM assembler for irregular 3D domains.

Backward-compatible public facade over :mod:`wavesimfem._unstructured`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp

from wavesimfem._unstructured.assembly import (
    assemble_fluid_matrices as _assemble_fluid_matrices_core,
)
from wavesimfem._unstructured.assembly import (
    assemble_forcing as _assemble_forcing_core,
)
from wavesimfem._unstructured.assembly import (
    assemble_interface_coupling as _assemble_interface_coupling_core,
)
from wavesimfem._unstructured.assembly import (
    assemble_operators_core,
    build_model_core,
    build_sponge_evaluator,
    resolve_lumping,
)
from wavesimfem._unstructured.assembly import (
    assemble_sensors as _assemble_sensors_core,
)
from wavesimfem._unstructured.assembly import (
    assemble_solid_matrices as _assemble_solid_matrices_core,
)
from wavesimfem._unstructured.assembly import (
    max_elem_eig as _max_elem_eig_3d,
)
from wavesimfem._unstructured.elements_3d import (
    _HEX8_FACES,
    _HEX8_GRID_POS,
    _HEX27_FACES,
    _HEX27_GLL_W1D,
    _HEX27_GRID_POS,
    _TET10_EDGES,
    _TET10_FACES_OPP,
    OPS_3D,
    _build_cell_face_index_3d,
    _cell_local_faces_3d,
    _discover_fluid_solid_facets_3d,
    _element_jacobians_3d,
    _facet_adjacent_cells_3d,
    _facet_cell_type_for_3d,
    _facet_surface_metrics,
    _hex_gll_nodes_weights_3d,
    _invert_point_in_cell_3d,
    _phys_grads_3d,
    _region_elastic_6x6,
    _region_visco_6x6,
    _resolve_unstructured_source_3d,
    _rows_to_void_view,
    _source_boundary_group_3d,
    _tet15_cjt_nodes_weights,
    conical_gauss_jacobi_tet,
    enrich_tet10_to_tet15,
    eval_reference_basis_3d,
    reference_quadrature_3d,
)
from wavesimfem._unstructured.region_basis import assemble_region_basis_core
from wavesimfem._unstructured.types import UnstructuredWaveModel
from wavesimfem.constitutive_3d import lame_voigt_3d, voigt21_to_matrix
from wavesimfem.geometry_spec import IrregularGeometrySpec, SpongeSpec
from wavesimfem.meshing import UnstructuredMesh

if TYPE_CHECKING:
    from wavesimfem.sparse_ops import SparseWaveOperators

__all__ = [
    "assemble_unstructured_operators_3d",
    "assemble_unstructured_region_basis_3d",
    "build_unstructured_model_3d",
    "conical_gauss_jacobi_tet",
    "enrich_tet10_to_tet15",
    "eval_reference_basis_3d",
    "reference_quadrature_3d",
]

# Re-export private helpers for backward compatibility with internal callers and tests.
_COMPAT_EXPORTS = (
    _HEX8_FACES,
    _HEX8_GRID_POS,
    _HEX27_FACES,
    _HEX27_GLL_W1D,
    _HEX27_GRID_POS,
    _TET10_EDGES,
    _TET10_FACES_OPP,
    _build_cell_face_index_3d,
    _cell_local_faces_3d,
    _discover_fluid_solid_facets_3d,
    _element_jacobians_3d,
    _facet_adjacent_cells_3d,
    _facet_cell_type_for_3d,
    _facet_surface_metrics,
    _hex_gll_nodes_weights_3d,
    _invert_point_in_cell_3d,
    _max_elem_eig_3d,
    _phys_grads_3d,
    _region_elastic_6x6,
    _region_visco_6x6,
    _resolve_unstructured_source_3d,
    _rows_to_void_view,
    _source_boundary_group_3d,
    _tet15_cjt_nodes_weights,
)


def _resolve_lumping_3d(cell_type: str, requested: str) -> str:
    return resolve_lumping(cell_type, requested, dim=3)


def _build_sponge_evaluator_3d(
    sponge: SpongeSpec,
    mesh: UnstructuredMesh,
    region_tags: Mapping[str, int],
) -> tuple[Any, set[int]]:
    """Return ``(eval_fn(pts_xyz) -> g, active_region_tags)`` for a 3D sponge."""
    return build_sponge_evaluator(sponge, mesh, region_tags, dim=3)


def _assemble_solid_matrices_3d(
    model: UnstructuredWaveModel,
    sponge_eval: Any,
    sponge_region_tags: set[int],
) -> tuple[sp.csr_matrix, np.ndarray, sp.csr_matrix, sp.csr_matrix, float, float]:
    return _assemble_solid_matrices_core(model, OPS_3D, sponge_eval, sponge_region_tags)


def _assemble_fluid_matrices_3d(
    model: UnstructuredWaveModel,
    sponge_eval: Any,
    sponge_region_tags: set[int],
) -> tuple[sp.csr_matrix, np.ndarray, sp.csr_matrix, sp.csr_matrix, float, float]:
    return _assemble_fluid_matrices_core(model, OPS_3D, sponge_eval, sponge_region_tags)


def _assemble_curved_interface_coupling_3d(model: UnstructuredWaveModel) -> sp.csr_matrix:
    return _assemble_interface_coupling_core(model, OPS_3D)


def _assemble_unstructured_forcing_3d(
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
    return _assemble_forcing_core(model, OPS_3D, M_p_full, K_p_full, D_p_full, C_full)


def _assemble_unstructured_sensors_3d(
    model: UnstructuredWaveModel,
    pres_vec: np.ndarray | None,
) -> tuple[
    sp.csr_matrix | None,
    sp.csr_matrix | None,
    sp.csr_matrix | None,
    sp.csr_matrix | None,
    sp.csr_matrix | None,
    sp.csr_matrix | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    sens = _assemble_sensors_core(model, OPS_3D, pres_vec)
    S_pvel_x = sens.S_pvel[0] if sens.S_pvel is not None else None
    S_pvel_y = sens.S_pvel[1] if sens.S_pvel is not None else None
    S_pvel_z = sens.S_pvel[2] if sens.S_pvel is not None else None
    sens_gx = sens.sens_g_offs[0] if sens.sens_g_offs is not None else None
    sens_gy = sens.sens_g_offs[1] if sens.sens_g_offs is not None else None
    sens_gz = sens.sens_g_offs[2] if sens.sens_g_offs is not None else None
    return (
        sens.S_disp,
        sens.S_vel,
        sens.S_pres,
        S_pvel_x,
        S_pvel_y,
        S_pvel_z,
        sens.sens_p_off,
        sens_gx,
        sens_gy,
        sens_gz,
    )


def build_unstructured_model_3d(
    cfg: Mapping[str, Any],
    summary: Mapping[str, Any],
    spec: IrregularGeometrySpec,
    mesh: UnstructuredMesh,
) -> UnstructuredWaveModel:
    """Bind 3D material regions, BCs, and sensors onto ``mesh`` into an :class:`UnstructuredWaveModel`."""
    if mesh.dim != 3:
        raise ValueError(f"build_unstructured_model_3d requires a 3D mesh, got dim={mesh.dim}")
    is_explicit = str(cfg.get("solver_type", "explicit")).strip().lower() == "explicit"
    if mesh.cell_type == "tet10" and (
        spec.lumping == "cjt" or (spec.lumping == "auto" and is_explicit)
    ):
        mesh = enrich_tet10_to_tet15(mesh)
    return build_model_core(cfg, summary, spec, mesh, OPS_3D)


def assemble_unstructured_operators_3d(model: UnstructuredWaveModel) -> SparseWaveOperators:
    """Assemble full and free-DOF 3D :class:`SparseWaveOperators` for ``model``."""
    return assemble_operators_core(model, OPS_3D)


def assemble_unstructured_region_basis_3d(
    model: UnstructuredWaveModel,
    *,
    parameterization: str = "scalar",
) -> Any:
    """Assemble per-region 3D operator basis for :class:`~wavesimfem.autograd.DifferentiableWaveSolver`.

    ``parameterization`` controls how many stiffness basis CSR matrices are
    assembled per solid region so isotropic/scalar 3D FWI never allocates 21 CSR
    matrices unnecessarily:
      * ``"scalar"``: 0 extra unit matrices (uses baseline ``K`` & ``D_ksponge``)
      * ``"isotropic"``: 2 unit matrices for Lamé ``(lambda, mu)``
      * ``"voigt"``: 21 unit matrices for the full 3D IEEE-176 Voigt upper triangle
    """
    param = str(parameterization).strip().lower()
    if param not in ("scalar", "isotropic", "voigt"):
        raise ValueError(
            f"3D parameterization must be 'scalar', 'isotropic', or 'voigt', got {param!r}"
        )
    ops = assemble_unstructured_operators_3d(model)
    if param == "voigt":
        basis_mats = tuple(voigt21_to_matrix(np.eye(21)[c]) for c in range(21))
    elif param == "isotropic":
        basis_mats = (
            lame_voigt_3d(1.0, 0.0),
            lame_voigt_3d(0.0, 1.0),
        )
    else:
        basis_mats = ()
    return assemble_region_basis_core(model, OPS_3D, base_ops=ops, basis_mats=basis_mats)
