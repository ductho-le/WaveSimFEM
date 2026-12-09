"""Structured Q1/Q2 matrix-free explicit wave engine for CPU (NumPy) and CUDA (CuPy + Graphs).

Submodules
----------
* :mod:`~wavesimfem.matrix_free.model` — structured grid topology, 1D Lagrange
  basis tables, source waveform tables, physical operators, and model builder.
* :mod:`~wavesimfem.matrix_free.bounds` — certified Gershgorin, matrix-free
  Lanczos, and Jury central-difference stability bounds.
* :mod:`~wavesimfem.matrix_free.cpu` — pure-NumPy CPU executor.
* :mod:`~wavesimfem.matrix_free.cuda` — single-run CuPy CUDA executor with
  CUDA Graphs and native VTK snapshot streaming.
* :mod:`~wavesimfem.matrix_free.batched` — concurrent 3D-grid ``blockIdx.z``
  GPU parameter sweep engine.
* :mod:`~wavesimfem.matrix_free.kernels` — modularized specialized CUDA C kernels.
* :mod:`~wavesimfem.matrix_free.runner` — high-level single-run solver orchestration.

Heavy dependencies (``cupy``, ``matplotlib``) are imported lazily.
"""

from __future__ import annotations

from wavesimfem._publishing import (
    DAMPING_LIMITED_RATIO as DAMPING_LIMITED_RATIO,
)
from wavesimfem._publishing import (
    ELASTIC_ARCHIVE_SCHEMA_VERSION as ELASTIC_ARCHIVE_SCHEMA_VERSION,
)
from wavesimfem._publishing import (
    PACKAGE_DIR as PACKAGE_DIR,
)
from wavesimfem._publishing import (
    MatrixFreeAcousticResult,
    MatrixFreeSolveResult,
)
from wavesimfem.matrix_free.batched import (
    BatchedMatrixFreeCUDAExecutor,
    run_batched_sweep,
)
from wavesimfem.matrix_free.batched import (
    _batched_chunk_time_grid as _batched_chunk_time_grid,
)
from wavesimfem.matrix_free.batched import (
    _estimate_batch_sample_bytes as _estimate_batch_sample_bytes,
)
from wavesimfem.matrix_free.batched import (
    _model_batch_compat_key as _model_batch_compat_key,
)
from wavesimfem.matrix_free.batched import (
    _package_mf_result as _package_mf_result,
)
from wavesimfem.matrix_free.bounds import (
    _batched_lanczos_max_eig as _batched_lanczos_max_eig,
)
from wavesimfem.matrix_free.bounds import (
    _central_diff_dt_limit as _central_diff_dt_limit,
)
from wavesimfem.matrix_free.bounds import (
    _exact_1d_coupling_spectral_norm as _exact_1d_coupling_spectral_norm,
)
from wavesimfem.matrix_free.bounds import (
    _lanczos_max_eig as _lanczos_max_eig,
)
from wavesimfem.matrix_free.bounds import (
    matrix_free_gershgorin_bounds,
    matrix_free_lanczos_bounds,
)
from wavesimfem.matrix_free.cpu import MatrixFreeCPUExecutor
from wavesimfem.matrix_free.cuda import MatrixFreeCUDAExecutor
from wavesimfem.matrix_free.model import (
    RegionSlice,
    SlabSlice,
    StructuredWaveModel,
    build_matrix_free_model,
)
from wavesimfem.matrix_free.model import (
    _acoustic_waveform_vec as _acoustic_waveform_vec,
)
from wavesimfem.matrix_free.model import (
    _apply_fluid_phys_op as _apply_fluid_phys_op,
)
from wavesimfem.matrix_free.model import (
    _apply_solid_phys_op as _apply_solid_phys_op,
)
from wavesimfem.matrix_free.model import (
    _eval_lagrange_1d as _eval_lagrange_1d,
)
from wavesimfem.matrix_free.model import (
    _normalize_precision as _normalize_precision,
)
from wavesimfem.matrix_free.model import (
    _precompute_source_table as _precompute_source_table,
)
from wavesimfem.matrix_free.model import (
    _ref_1d_basis as _ref_1d_basis,
)
from wavesimfem.matrix_free.runner import (
    _archive_fields_mf as _archive_fields_mf,
)
from wavesimfem.matrix_free.runner import (
    _publish_results_mf as _publish_results_mf,
)
from wavesimfem.matrix_free.runner import (
    _resolve_mf_device as _resolve_mf_device,
)
from wavesimfem.matrix_free.runner import (
    _runtime_record_mf as _runtime_record_mf,
)
from wavesimfem.matrix_free.runner import (
    run_matrix_free_simulation,
    solve_matrix_free,
)
from wavesimfem.storage import HISTORY_CHUNK_BYTES as HISTORY_CHUNK_BYTES

__all__ = [
    "BatchedMatrixFreeCUDAExecutor",
    "MatrixFreeAcousticResult",
    "MatrixFreeCPUExecutor",
    "MatrixFreeCUDAExecutor",
    "MatrixFreeSolveResult",
    "RegionSlice",
    "SlabSlice",
    "StructuredWaveModel",
    "build_matrix_free_model",
    "matrix_free_gershgorin_bounds",
    "matrix_free_lanczos_bounds",
    "run_batched_sweep",
    "run_matrix_free_simulation",
    "solve_matrix_free",
]
