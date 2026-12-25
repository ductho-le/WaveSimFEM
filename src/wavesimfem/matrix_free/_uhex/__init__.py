"""Internal submodules for the curved unstructured 3D hexahedral GLL engine."""

from __future__ import annotations

from wavesimfem.matrix_free._uhex.cpu import UnstructuredHexCPUExecutor3D
from wavesimfem.matrix_free._uhex.cuda import (
    _MAX_GRAPH_NODES as _MAX_GRAPH_NODES,
)
from wavesimfem.matrix_free._uhex.cuda import (
    UnstructuredHexCUDAExecutor3D,
)
from wavesimfem.matrix_free._uhex.kernels import (
    _UHEX_3D_CUDA_BODY as _UHEX_3D_CUDA_BODY,
)
from wavesimfem.matrix_free._uhex.kernels import (
    _compile_uhex_3d_module as _compile_uhex_3d_module,
)
from wavesimfem.matrix_free._uhex.kernels import (
    _cuda_device_id as _cuda_device_id,
)
from wavesimfem.matrix_free._uhex.mesh import (
    HEX_TENSOR_TO_GMSH,
    QUAD_TENSOR_TO_GMSH,
    hex_gmsh_to_vtk72_perm,
    hex_vtk72_tensor_order,
)
from wavesimfem.matrix_free._uhex.mesh import (
    _apply_uhex_fluid_op_cpu_raw as _apply_uhex_fluid_op_cpu_raw,
)
from wavesimfem.matrix_free._uhex.mesh import (
    _apply_uhex_solid_op_cpu as _apply_uhex_solid_op_cpu,
)
from wavesimfem.matrix_free._uhex.mesh import (
    _apply_voigt21_batch as _apply_voigt21_batch,
)
from wavesimfem.matrix_free._uhex.mesh import (
    _eval_hex_jacobian_batch as _eval_hex_jacobian_batch,
)
from wavesimfem.matrix_free._uhex.mesh import (
    _eval_quad_surface_normal_area as _eval_quad_surface_normal_area,
)
from wavesimfem.matrix_free._uhex.mesh import (
    _gll_1d_m11 as _gll_1d_m11,
)
from wavesimfem.matrix_free._uhex.mesh import (
    _greedy_color_cells as _greedy_color_cells,
)
from wavesimfem.matrix_free._uhex.mesh import (
    _hex_local_faces as _hex_local_faces,
)
from wavesimfem.matrix_free._uhex.mesh import (
    _lagrange_1d_eval as _lagrange_1d_eval,
)
from wavesimfem.matrix_free._uhex.mesh import (
    _match_quad_face_orientation as _match_quad_face_orientation,
)
from wavesimfem.matrix_free._uhex.mesh import (
    _tensor_resample_3d as _tensor_resample_3d,
)
from wavesimfem.matrix_free._uhex.mesh import (
    _voigt21_from_region as _voigt21_from_region,
)
from wavesimfem.matrix_free._uhex.model import (
    UnstructuredHexModel3D,
    build_unstructured_hex_model_3d,
    unstructured_hex3d_bounds,
)
from wavesimfem.matrix_free._uhex.model import (
    _locate_sensors_hex3d as _locate_sensors_hex3d,
)
from wavesimfem.matrix_free._uhex.runner import solve_unstructured_hex_3d

__all__ = [
    "HEX_TENSOR_TO_GMSH",
    "QUAD_TENSOR_TO_GMSH",
    "UnstructuredHexCPUExecutor3D",
    "UnstructuredHexCUDAExecutor3D",
    "UnstructuredHexModel3D",
    "build_unstructured_hex_model_3d",
    "hex_gmsh_to_vtk72_perm",
    "hex_vtk72_tensor_order",
    "solve_unstructured_hex_3d",
    "unstructured_hex3d_bounds",
]
