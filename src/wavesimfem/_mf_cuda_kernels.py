"""Compatibility shim re-exporting :mod:`wavesimfem.matrix_free.kernels`."""

from __future__ import annotations

from wavesimfem.matrix_free.kernels import (
    _COMMON_HEADER,
    _KERNELS_BODY,
    BLOCK_THREADS,
    BLOCK_THREADS_THIN,
    TILE_BX,
    TILE_BY,
    block_threads,
    compile_cuda_module,
    get_cuda_source,
    tile_dims,
)

__all__ = [
    "BLOCK_THREADS",
    "BLOCK_THREADS_THIN",
    "TILE_BX",
    "TILE_BY",
    "_COMMON_HEADER",
    "_KERNELS_BODY",
    "block_threads",
    "compile_cuda_module",
    "get_cuda_source",
    "tile_dims",
]
