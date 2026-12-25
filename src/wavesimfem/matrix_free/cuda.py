"""Single-run CuPy CUDA executor with CUDA Graphs for the matrix-free explicit engine.

This module is a backward-compatible facade re-exporting the decomposed
implementation from :mod:`wavesimfem.matrix_free._cuda`.
"""

from __future__ import annotations

from wavesimfem.matrix_free._cuda import MatrixFreeCUDAExecutor as MatrixFreeCUDAExecutor
from wavesimfem.matrix_free._cuda.common import (
    _DEFAULT_HISTORY_CHUNK_BYTES as _DEFAULT_HISTORY_CHUNK_BYTES,
)
from wavesimfem.matrix_free._cuda.common import (
    _compile_executor_modules as _compile_executor_modules,
)
from wavesimfem.matrix_free._cuda.common import (
    _effective_chunk_bytes as _effective_chunk_bytes,
)
from wavesimfem.matrix_free._cuda.common import (
    _null_or_arr as _null_or_arr,
)
from wavesimfem.matrix_free._cuda.common import (
    _synced_stream as _synced_stream,
)
from wavesimfem.matrix_free._cuda.common import (
    _to_device_checked as _to_device_checked,
)
from wavesimfem.storage import HISTORY_CHUNK_BYTES as HISTORY_CHUNK_BYTES

__all__ = ["MatrixFreeCUDAExecutor"]
