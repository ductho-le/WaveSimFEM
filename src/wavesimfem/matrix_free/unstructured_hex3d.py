"""Unstructured matrix-free curved hexahedral 3D collocated GLL engine (Hex8/27/64/125).

Supports arbitrary conforming curved 3D hexahedral meshes from Gmsh/CAD/parametric
builders (``hex8``, ``hex27``, ``hex64``, ``hex125``; ``degree = 1..4``).
Implementation is organized under :mod:`wavesimfem.matrix_free._uhex`; this module
re-exports all public and internal symbols for backward compatibility.
"""

from __future__ import annotations

from wavesimfem.matrix_free._uhex.cpu import UnstructuredHexCPUExecutor3D
from wavesimfem.matrix_free._uhex.cuda import (
    _MAX_GRAPH_NODES,
    UnstructuredHexCUDAExecutor3D,
)
from wavesimfem.matrix_free._uhex.kernels import (
    _UHEX_3D_CUDA_BODY,
    _compile_uhex_3d_module,
    _cuda_device_id,
)
from wavesimfem.matrix_free._uhex.mesh import (
    HEX_TENSOR_TO_GMSH,
    QUAD_TENSOR_TO_GMSH,
    _apply_uhex_fluid_op_cpu_raw,
    _apply_uhex_solid_op_cpu,
    _apply_voigt21_batch,
    _eval_hex_jacobian_batch,
    _eval_quad_surface_normal_area,
    _gll_1d_m11,
    _greedy_color_cells,
    _hex_local_faces,
    _lagrange_1d_eval,
    _match_quad_face_orientation,
    _tensor_resample_3d,
    _voigt21_from_region,
    hex_gmsh_to_vtk72_perm,
    hex_vtk72_tensor_order,
)
from wavesimfem.matrix_free._uhex.model import (
    UnstructuredHexModel3D,
    _locate_sensors_hex3d,
    build_unstructured_hex_model_3d,
    unstructured_hex3d_bounds,
)
from wavesimfem.matrix_free._uhex.runner import solve_unstructured_hex_3d
from wavesimfem.reporting import warn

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

_REEXPORTS = (
    _MAX_GRAPH_NODES,
    _UHEX_3D_CUDA_BODY,
    _apply_uhex_fluid_op_cpu_raw,
    _apply_uhex_solid_op_cpu,
    _apply_voigt21_batch,
    _compile_uhex_3d_module,
    _cuda_device_id,
    _eval_hex_jacobian_batch,
    _eval_quad_surface_normal_area,
    _gll_1d_m11,
    _greedy_color_cells,
    _hex_local_faces,
    _lagrange_1d_eval,
    _locate_sensors_hex3d,
    _match_quad_face_orientation,
    _tensor_resample_3d,
    _voigt21_from_region,
    warn,
)
