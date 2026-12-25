"""Internal decomposition of :mod:`wavesimfem.sparse_ops`."""

from __future__ import annotations

from wavesimfem._sparse.assembly_2d import (
    _assemble_fluid_operators as _assemble_fluid_operators,
)
from wavesimfem._sparse.assembly_2d import (
    _assemble_interface_coupling as _assemble_interface_coupling,
)
from wavesimfem._sparse.assembly_2d import (
    _assemble_sensor_matrices as _assemble_sensor_matrices,
)
from wavesimfem._sparse.assembly_2d import (
    _assemble_solid_operators as _assemble_solid_operators,
)
from wavesimfem._sparse.assembly_2d import _diag_kron_eye2 as _diag_kron_eye2
from wavesimfem._sparse.assembly_2d import _eval_solid_2x2_bsr as _eval_solid_2x2_bsr
from wavesimfem._sparse.assembly_2d import (
    assemble_sparse_operators as assemble_sparse_operators,
)
from wavesimfem._sparse.assembly_3d import _VOIGT_IDX_3D as _VOIGT_IDX_3D
from wavesimfem._sparse.assembly_3d import (
    _assemble_3d_fluid_term as _assemble_3d_fluid_term,
)
from wavesimfem._sparse.assembly_3d import (
    _assemble_3d_solid_term as _assemble_3d_solid_term,
)
from wavesimfem._sparse.assembly_3d import (
    _build_1d_gll_weighted as _build_1d_gll_weighted,
)
from wavesimfem._sparse.assembly_3d import (
    _build_1d_pattern_periodic as _build_1d_pattern_periodic,
)
from wavesimfem._sparse.assembly_3d import (
    _eval_solid_3x3_bsr_3d as _eval_solid_3x3_bsr_3d,
)
from wavesimfem._sparse.assembly_3d import (
    assemble_sparse_operators_3d as assemble_sparse_operators_3d,
)
from wavesimfem._sparse.bounds import (
    coupled_bounds_from_sparse as coupled_bounds_from_sparse,
)
from wavesimfem._sparse.bounds import (
    coupled_lanczos_bounds_from_sparse as coupled_lanczos_bounds_from_sparse,
)
from wavesimfem._sparse.operators import SparseWaveOperators as SparseWaveOperators
from wavesimfem._sparse.operators import _asm_1d_data as _asm_1d_data
from wavesimfem._sparse.operators import _build_1d_pattern as _build_1d_pattern
from wavesimfem._sparse.operators import _build_kron_maps as _build_kron_maps
from wavesimfem._sparse.operators import node_coordinates as node_coordinates
from wavesimfem._sparse.region_basis import _VOIGT_UNIT_6 as _VOIGT_UNIT_6
from wavesimfem._sparse.region_basis import FluidRegionBasis as FluidRegionBasis
from wavesimfem._sparse.region_basis import RegionOperatorBasis as RegionOperatorBasis
from wavesimfem._sparse.region_basis import SolidRegionBasis as SolidRegionBasis
from wavesimfem._sparse.region_basis import (
    _assemble_structured_solid_region_k as _assemble_structured_solid_region_k,
)
from wavesimfem._sparse.region_basis import (
    _assemble_structured_solid_region_ksponge as _assemble_structured_solid_region_ksponge,
)
from wavesimfem._sparse.region_basis import (
    assemble_region_basis as assemble_region_basis,
)
from wavesimfem._sparse.region_basis import (
    assemble_region_basis_3d as assemble_region_basis_3d,
)
from wavesimfem.numerics import operator_bound as operator_bound

__all__ = [
    "FluidRegionBasis",
    "RegionOperatorBasis",
    "SolidRegionBasis",
    "SparseWaveOperators",
    "assemble_region_basis",
    "assemble_sparse_operators",
    "coupled_bounds_from_sparse",
    "coupled_lanczos_bounds_from_sparse",
    "node_coordinates",
    "operator_bound",
]
