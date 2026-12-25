"""Structured 2D/3D (Q1-Q5) and curved 3D hex matrix-free explicit wave engines for CPU and CUDA.

Submodules
----------
* :mod:`~wavesimfem.matrix_free.model` / :mod:`~wavesimfem.matrix_free.model_3d` —
  structured 2D and 3D collocated GLL grid topology, basis tables, source tables,
  physical operators, and model builders.
* :mod:`~wavesimfem.matrix_free.bounds` / :mod:`~wavesimfem.matrix_free.bounds_3d` —
  certified Gershgorin, matrix-free Lanczos, and Jury stability bounds.
* :mod:`~wavesimfem.matrix_free.cpu` / :mod:`~wavesimfem.matrix_free.cpu_3d` —
  pure-NumPy 2D and 3D CPU executors.
* :mod:`~wavesimfem.matrix_free.cuda` / :mod:`~wavesimfem.matrix_free.cuda_3d` —
  CuPy CUDA executors with CUDA Graphs and native VTK snapshot streaming.
* :mod:`~wavesimfem.matrix_free.unstructured_hex3d` — curved 3D hexahedral
  matrix-free GLL engine (Hex8/27/64/125) for CPU and CUDA.
* :mod:`~wavesimfem.matrix_free.mpi_3d` — 2D ``(Px, Pz)`` MPI / multi-GPU
  domain decomposition for structured 3D models.
* :mod:`~wavesimfem.matrix_free.adjoint_3d` — 3D matrix-free discrete adjoint
  and PyTorch autograd sensitivity engine.
* :mod:`~wavesimfem.matrix_free.batched` — concurrent GPU parameter sweep engine.
* :mod:`~wavesimfem.matrix_free.kernels` — specialized 2D and 3D CUDA C kernels.
* :mod:`~wavesimfem.matrix_free.runner` — high-level single-run solver orchestration.

Heavy dependencies (``cupy``, ``matplotlib``, ``torch``, ``mpi4py``) are imported lazily.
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
from wavesimfem.matrix_free.adjoint_3d import MatrixFreeAdjoint3D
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
    _coupling_norm_bound as _coupling_norm_bound,
)
from wavesimfem.matrix_free.bounds import (
    _lanczos_max_eig as _lanczos_max_eig,
)
from wavesimfem.matrix_free.bounds import (
    matrix_free_gershgorin_bounds,
    matrix_free_lanczos_bounds,
)
from wavesimfem.matrix_free.bounds_3d import (
    matrix_free_certified_bounds_3d,
    matrix_free_gershgorin_bounds_3d,
)
from wavesimfem.matrix_free.cpu import MatrixFreeCPUExecutor
from wavesimfem.matrix_free.cpu_3d import MatrixFreeCPUExecutor3D
from wavesimfem.matrix_free.cuda import MatrixFreeCUDAExecutor
from wavesimfem.matrix_free.cuda_3d import MatrixFreeCUDAExecutor3D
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
from wavesimfem.matrix_free.model_3d import (
    StructuredWaveModel3D,
    build_matrix_free_model_3d,
)
from wavesimfem.matrix_free.mpi_3d import (
    CartesianDecomp3D,
    LocalMPIComm,
    ParallelStructuredVTKWriter,
    build_local_submodel_3d,
    run_local_mpi_3d,
    solve_matrix_free_mpi_3d,
)
from wavesimfem.matrix_free.runner import (
    _resolve_mf_device as _resolve_mf_device,
)
from wavesimfem.matrix_free.runner import (
    run_matrix_free_simulation,
    solve_matrix_free,
)
from wavesimfem.matrix_free.unstructured_hex3d import (
    UnstructuredHexModel3D,
    build_unstructured_hex_model_3d,
    solve_unstructured_hex_3d,
    unstructured_hex3d_bounds,
)
from wavesimfem.storage import HISTORY_CHUNK_BYTES as HISTORY_CHUNK_BYTES

__all__ = [
    "BatchedMatrixFreeCUDAExecutor",
    "CartesianDecomp3D",
    "LocalMPIComm",
    "MatrixFreeAcousticResult",
    "MatrixFreeAdjoint3D",
    "MatrixFreeCPUExecutor",
    "MatrixFreeCPUExecutor3D",
    "MatrixFreeCUDAExecutor",
    "MatrixFreeCUDAExecutor3D",
    "MatrixFreeSolveResult",
    "ParallelStructuredVTKWriter",
    "RegionSlice",
    "SlabSlice",
    "StructuredWaveModel",
    "StructuredWaveModel3D",
    "UnstructuredHexModel3D",
    "build_local_submodel_3d",
    "build_matrix_free_model",
    "build_matrix_free_model_3d",
    "build_unstructured_hex_model_3d",
    "matrix_free_certified_bounds_3d",
    "matrix_free_gershgorin_bounds",
    "matrix_free_gershgorin_bounds_3d",
    "matrix_free_lanczos_bounds",
    "run_batched_sweep",
    "run_local_mpi_3d",
    "run_matrix_free_simulation",
    "solve_matrix_free",
    "solve_matrix_free_mpi_3d",
    "solve_unstructured_hex_3d",
    "unstructured_hex3d_bounds",
]
