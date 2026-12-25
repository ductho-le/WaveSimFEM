"""Torch import, CUDA stream wrapping, and union-CSR assembly helpers for autograd."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import scipy.sparse as sp

from wavesimfem.solvers_gpu import _CupyBackend


class StabilityBoundError(ValueError):
    """Raised when trial parameters violate positivity or Proposition 1 RK4 stability.

    Subclass of :class:`ValueError` so existing ``except ValueError:`` handlers
    remain backward compatible while ``LBFGS(line_search_fn='strong_wolfe')``
    closures can catch ``StabilityBoundError`` and return ``+inf`` cleanly.
    """


def _import_torch() -> Any:
    """Lazy PyTorch import so core WaveSimFEM never requires torch."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise ImportError(
            "PyTorch is required for DifferentiableWaveSolver. "
            "Install it with: pip install 'wavesimfem[torch]'"
        ) from exc
    return torch


def _wrap_torch_cuda_stream(cp: Any, t_stream: Any, device_id: int) -> Any:
    """Wrap a PyTorch CUDA stream for CuPy across PyTorch 2.x and CuPy 13-14.

    CuPy 14's ``Stream.from_external`` requires the CUDA stream protocol
    (``__cuda_stream__``), which PyTorch added in 2.10+. Older PyTorch 2.x
    releases (e.g., 2.9 on HPC clusters) expose only the raw ``cuda_stream``
    pointer, which works with ``cp.cuda.ExternalStream``.
    """
    if hasattr(cp.cuda.Stream, "from_external") and hasattr(t_stream, "__cuda_stream__"):
        return cp.cuda.Stream.from_external(t_stream)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return cp.cuda.ExternalStream(int(t_stream.cuda_stream), device_id=int(device_id))


def _voigt6_to_3x3(v: np.ndarray) -> np.ndarray:
    return np.array(
        [[v[0], v[1], v[2]], [v[1], v[3], v[4]], [v[2], v[4], v[5]]],
        dtype=np.float64,
    )


class _UnionCSRBuilder:
    """Shared-pattern CSR union enabling zero-allocation in-place GPU linear combinations."""

    def __init__(self, shape: tuple[int, int], matrices: list[sp.csr_matrix]) -> None:
        self.shape = shape
        n_rows, n_cols = shape
        non_empty = [m for m in matrices if m.nnz > 0]
        self.slots_list: list[np.ndarray]
        self.vals_list: list[np.ndarray]
        if n_rows == 0 or n_cols == 0 or not non_empty:
            self.indptr = np.zeros(n_rows + 1, dtype=np.int32)
            self.indices = np.empty(0, dtype=np.int32)
            self.nnz = 0
            self.slots_list = [np.empty(0, dtype=np.int64) for _ in matrices]
            self.vals_list = [np.empty(0, dtype=np.float64) for _ in matrices]
            return

        pat = sp.csr_matrix(shape, dtype=np.float64)
        for m in non_empty:
            pm = sp.csr_matrix(
                (np.ones(m.nnz, dtype=np.float64), m.indices.copy(), m.indptr.copy()),
                shape=shape,
            )
            pat = (pat + pm).tocsr()
        pat.sort_indices()
        pat.eliminate_zeros()

        idx_dtype = np.int32 if pat.nnz < 2**31 else np.int64
        self.indptr = pat.indptr.astype(idx_dtype, copy=False)
        self.indices = pat.indices.astype(idx_dtype, copy=False)
        self.nnz = int(pat.nnz)

        row_ids = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(self.indptr))
        union_keys = row_ids * np.int64(n_cols) + self.indices.astype(np.int64)

        self.slots_list = []
        self.vals_list = []
        for m in matrices:
            if m.nnz == 0:
                self.slots_list.append(np.empty(0, dtype=idx_dtype))
                self.vals_list.append(np.empty(0, dtype=np.float64))
                continue
            mc = m.tocsr()
            mc.sort_indices()
            r_m = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(mc.indptr))
            k_m = r_m * np.int64(n_cols) + mc.indices.astype(np.int64)
            slots = np.searchsorted(union_keys, k_m).astype(idx_dtype, copy=False)
            self.slots_list.append(slots)
            self.vals_list.append(np.ascontiguousarray(mc.data, dtype=np.float64))

    def combine_host(self, coeffs: list[float]) -> sp.csr_matrix:
        if self.nnz == 0:
            return sp.csr_matrix(self.shape, dtype=np.float64)
        data = np.zeros(self.nnz, dtype=np.float64)
        for c, sl, val in zip(coeffs, self.slots_list, self.vals_list, strict=True):
            if c != 0.0 and len(sl) > 0:
                data[sl] += float(c) * val
        return sp.csr_matrix((data, self.indices, self.indptr), shape=self.shape, copy=False)


class _DeviceUnionCSR:
    """Device-resident shared-pattern CSR matrix updated in-place from basis weights."""

    def __init__(self, builder: _UnionCSRBuilder, backend: Any) -> None:
        self.builder = builder
        self.backend = backend
        self.nnz = builder.nnz
        self.shape = builder.shape
        xp = backend.xp
        dt = backend.dtype
        if isinstance(backend, _CupyBackend):
            import cupyx.scipy.sparse as csp

            self.d_indptr = xp.asarray(builder.indptr)
            self.d_indices = xp.asarray(builder.indices)
            self.d_data = (
                xp.zeros(max(1, self.nnz), dtype=dt) if self.nnz > 0 else xp.empty(0, dtype=dt)
            )
            self.d_slots = [xp.asarray(sl) if len(sl) > 0 else None for sl in builder.slots_list]
            self.d_vals = [
                xp.asarray(v, dtype=dt) if len(v) > 0 else None for v in builder.vals_list
            ]
            self.mat = (
                csp.csr_matrix((self.d_data, self.d_indices, self.d_indptr), shape=self.shape)
                if self.nnz > 0
                else None
            )
        else:
            self.d_indptr = builder.indptr
            self.d_indices = builder.indices
            self.d_data = np.zeros(self.nnz, dtype=dt)
            self.d_slots = [sl if len(sl) > 0 else None for sl in builder.slots_list]
            self.d_vals = [
                v.astype(dt, copy=False) if len(v) > 0 else None for v in builder.vals_list
            ]
            self.mat = (
                sp.csr_matrix(
                    (self.d_data, self.d_indices, self.d_indptr), shape=self.shape, copy=False
                )
                if self.nnz > 0
                else None
            )

    def update(self, coeffs: list[float]) -> Any:
        if self.nnz == 0 or self.mat is None:
            return None
        dt_s = self.backend.dtype.type
        self.d_data.fill(0)
        for c, sl, val in zip(coeffs, self.d_slots, self.d_vals, strict=True):
            if c != 0.0 and sl is not None and val is not None:
                self.d_data[sl] += dt_s(c) * val
        return self.mat
