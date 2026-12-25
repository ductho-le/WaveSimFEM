"""Internal deduplicated 2D/3D unstructured isoparametric FEM subpackage."""

from wavesimfem._unstructured.assembly import (
    assemble_fluid_matrices,
    assemble_forcing,
    assemble_interface_coupling,
    assemble_operators_core,
    assemble_sensors,
    assemble_solid_matrices,
    build_model_core,
    build_sponge_evaluator,
    max_elem_eig,
    resolve_lumping,
)
from wavesimfem._unstructured.elements_2d import (
    OPS_2D,
    eval_reference_basis,
    reference_quadrature,
)
from wavesimfem._unstructured.elements_3d import (
    OPS_3D,
    conical_gauss_jacobi_tet,
    enrich_tet10_to_tet15,
    eval_reference_basis_3d,
    reference_quadrature_3d,
)
from wavesimfem._unstructured.region_basis import assemble_region_basis_core
from wavesimfem._unstructured.types import UnstructuredLayout, UnstructuredWaveModel

__all__ = [
    "OPS_2D",
    "OPS_3D",
    "UnstructuredLayout",
    "UnstructuredWaveModel",
    "assemble_fluid_matrices",
    "assemble_forcing",
    "assemble_interface_coupling",
    "assemble_operators_core",
    "assemble_region_basis_core",
    "assemble_sensors",
    "assemble_solid_matrices",
    "build_model_core",
    "build_sponge_evaluator",
    "conical_gauss_jacobi_tet",
    "enrich_tet10_to_tet15",
    "eval_reference_basis",
    "eval_reference_basis_3d",
    "max_elem_eig",
    "reference_quadrature",
    "reference_quadrature_3d",
    "resolve_lumping",
]
