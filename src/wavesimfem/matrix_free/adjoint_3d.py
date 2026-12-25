"""Matrix-free 3D collocated GLL discrete-adjoint RK4 engine (Q1-Q5, CPU & CUDA).

Provides zero-CSR-matrix forward and exact checkpointed reverse-mode
differentiation for :class:`~wavesimfem.matrix_free.StructuredWaveModel3D`
across ``Q1-Q5`` on both CPU (NumPy) and CUDA GPUs (CuPy + zero-copy PyTorch
DLPack).

All stiffness (``scalar``, ``isotropic`` Lamé, full 21-component ``voigt``),
density, viscoelastic damping, fluid bulk/density, and ``source_waveform``
sensitivities are computed directly via element-level sum-factorized strain and
gradient inner products — eliminating the $O(p^9)$ CSR fill-in and 21-matrix
basis RAM wall on high-order 3D FWI.
"""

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
