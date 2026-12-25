"""Internal decomposition of :mod:`wavesimfem.matrix_free.adjoint_3d`."""

from __future__ import annotations

from wavesimfem.matrix_free._adjoint.core import MatrixFreeAdjoint3D as MatrixFreeAdjoint3D
from wavesimfem.matrix_free._adjoint.kernels import (
    _MF_ADJ_3D_CUDA_BODY as _MF_ADJ_3D_CUDA_BODY,
)
from wavesimfem.matrix_free._adjoint.kernels import _VOIGT21_PAIRS as _VOIGT21_PAIRS
from wavesimfem.matrix_free._adjoint.kernels import (
    _compile_mf_adj_3d_module as _compile_mf_adj_3d_module,
)

__all__ = ["MatrixFreeAdjoint3D"]
