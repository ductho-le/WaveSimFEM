"""Standalone vectorized NumPy/SciPy isoparametric FEM assembler for irregular 2D domains.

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
)
from wavesimfem._unstructured.assembly import (
    assemble_sensors as _assemble_sensors_core,
)
from wavesimfem._unstructured.assembly import (
    assemble_solid_matrices as _assemble_solid_matrices_core,
)
from wavesimfem._unstructured.assembly import (
    max_elem_eig as _max_elem_eig,
)
from wavesimfem._unstructured.elements_2d import (
    _QUAD9_GLL_WEIGHTS_1D,
    _QUAD9_GRID_POS,
    OPS_2D,
    _build_cell_edge_index,
    _cell_local_edges,
    _discover_fluid_solid_edges,
    _element_jacobians,
    _enrich_tri6_to_tri7,
    _eval_edge_basis_1d,
    _facet_adjacent_cells,
    _invert_point_in_cell,
    _nearest_boundary_point,
    _phys_grads,
    _quad_gll_nodes_weights,
    _region_elastic_3x3,
    _region_visco_3x3,
    _resolve_unstructured_source,
    _source_boundary_group,
    _tri7_cjt_nodes_weights,
    _voigt_3x3,
    eval_reference_basis,
    reference_quadrature,
)
from wavesimfem._unstructured.region_basis import assemble_region_basis_core
from wavesimfem._unstructured.types import UnstructuredLayout, UnstructuredWaveModel
from wavesimfem.geometry_spec import IrregularGeometrySpec, SpongeSpec
from wavesimfem.meshing import UnstructuredMesh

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

# Re-export private helpers for backward compatibility with internal callers and tests.
_COMPAT_EXPORTS = (
    _QUAD9_GLL_WEIGHTS_1D,
    _QUAD9_GRID_POS,
    _build_cell_edge_index,
    _cell_local_edges,
    _discover_fluid_solid_edges,
    _element_jacobians,
    _enrich_tri6_to_tri7,
    _eval_edge_basis_1d,
    _facet_adjacent_cells,
    _invert_point_in_cell,
    _max_elem_eig,
    _nearest_boundary_point,
    _phys_grads,
    _quad_gll_nodes_weights,
    _region_elastic_3x3,
    _region_visco_3x3,
    _resolve_unstructured_source,
    _source_boundary_group,
    _tri7_cjt_nodes_weights,
    _voigt_3x3,
)


def _build_sponge_evaluator(
    sponge: SpongeSpec,
    mesh: UnstructuredMesh,
    region_tags: Mapping[str, int],
) -> tuple[Any, set[int]]:
    """Return ``(eval_fn(pts_xy) -> g, active_region_tags)`` for the configured sponge."""
    return build_sponge_evaluator(sponge, mesh, region_tags, dim=2)


def _assemble_solid_matrices(
    model: UnstructuredWaveModel,
    sponge_eval: Any,
    sponge_region_tags: set[int],
) -> tuple[sp.csr_matrix, np.ndarray, sp.csr_matrix, sp.csr_matrix, float, float]:
    return _assemble_solid_matrices_core(model, OPS_2D, sponge_eval, sponge_region_tags)


def _assemble_fluid_matrices(
    model: UnstructuredWaveModel,
    sponge_eval: Any,
    sponge_region_tags: set[int],
) -> tuple[sp.csr_matrix, np.ndarray, sp.csr_matrix, sp.csr_matrix, float, float]:
    return _assemble_fluid_matrices_core(model, OPS_2D, sponge_eval, sponge_region_tags)


def _assemble_curved_interface_coupling(model: UnstructuredWaveModel) -> sp.csr_matrix:
    return _assemble_interface_coupling_core(model, OPS_2D)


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
    return _assemble_forcing_core(model, OPS_2D, M_p_full, K_p_full, D_p_full, C_full)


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
    sens = _assemble_sensors_core(model, OPS_2D, pres_vec)
    S_pvel_x = sens.S_pvel[0] if sens.S_pvel is not None else None
    S_pvel_y = sens.S_pvel[1] if sens.S_pvel is not None else None
    sens_gx = sens.sens_g_offs[0] if sens.sens_g_offs is not None else None
    sens_gy = sens.sens_g_offs[1] if sens.sens_g_offs is not None else None
    return (
        sens.S_disp,
        sens.S_vel,
        sens.S_pres,
        S_pvel_x,
        S_pvel_y,
        sens.sens_p_off,
        sens_gx,
        sens_gy,
    )


def build_unstructured_model(
    cfg: Mapping[str, Any],
    summary: Mapping[str, Any],
    spec: IrregularGeometrySpec,
    mesh: UnstructuredMesh,
) -> UnstructuredWaveModel:
    """Bind material regions, BCs, and sensors onto ``mesh`` into an :class:`UnstructuredWaveModel`."""
    if mesh.cell_type == "tri6" and spec.lumping == "cjt":
        mesh = _enrich_tri6_to_tri7(mesh)
    return build_model_core(cfg, summary, spec, mesh, OPS_2D)


def assemble_unstructured_operators(model: UnstructuredWaveModel) -> SparseWaveOperators:
    """Assemble full and free-DOF :class:`SparseWaveOperators` for ``model``."""
    return assemble_operators_core(model, OPS_2D)


def assemble_unstructured_region_basis(model: UnstructuredWaveModel) -> Any:
    """Assemble per-region & per-Voigt operator basis on an :class:`UnstructuredWaveModel`."""
    ops = assemble_unstructured_operators(model)
    voigt_mats = tuple(_voigt_3x3(np.eye(6)[c]) for c in range(6))
    return assemble_region_basis_core(model, OPS_2D, base_ops=ops, basis_mats=voigt_mats)
