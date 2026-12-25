"""Explicit CSR GPU/CPU backends, integrators, and shared CUDA Graph helpers."""

from __future__ import annotations

from wavesimfem.gpu.backends import (
    _RK4_STAGES as _RK4_STAGES,
)
from wavesimfem.gpu.backends import (
    DEFAULT_HISTORY_CHUNK_BYTES as DEFAULT_HISTORY_CHUNK_BYTES,
)
from wavesimfem.gpu.backends import (
    CoupledExplicitRK4Result as CoupledExplicitRK4Result,
)
from wavesimfem.gpu.backends import (
    CsrLike as CsrLike,
)
from wavesimfem.gpu.backends import (
    ExplicitRK4Result as ExplicitRK4Result,
)
from wavesimfem.gpu.backends import (
    SnapshotCallback as SnapshotCallback,
)
from wavesimfem.gpu.backends import (
    _as_csr as _as_csr,
)
from wavesimfem.gpu.backends import (
    _CupyBackend as _CupyBackend,
)
from wavesimfem.gpu.backends import (
    _integer_parameter as _integer_parameter,
)
from wavesimfem.gpu.backends import (
    _NumpyLikeBackend as _NumpyLikeBackend,
)
from wavesimfem.gpu.backends import (
    make_backend as make_backend,
)
from wavesimfem.gpu.backends import (
    resolve_precision as resolve_precision,
)
from wavesimfem.gpu.csr_lts import (
    integrate_coupled_explicit_rk4_lts as integrate_coupled_explicit_rk4_lts,
)
from wavesimfem.gpu.csr_rk4 import (
    integrate_coupled_explicit_rk4 as integrate_coupled_explicit_rk4,
)
from wavesimfem.gpu.csr_rk4 import (
    integrate_explicit_rk4 as integrate_explicit_rk4,
)
from wavesimfem.gpu.csr_rk4 import (
    solve_explicit_rk4_device as solve_explicit_rk4_device,
)
from wavesimfem.gpu.csr_rkl2 import (
    integrate_coupled_rkl2_split as integrate_coupled_rkl2_split,
)
from wavesimfem.gpu.graphs import (
    DEFAULT_MAX_GRAPH_NODES as DEFAULT_MAX_GRAPH_NODES,
)
from wavesimfem.gpu.graphs import (
    capture_cuda_graph as capture_cuda_graph,
)
from wavesimfem.gpu.graphs import (
    check_arrays_finite_gpu as check_arrays_finite_gpu,
)
from wavesimfem.gpu.graphs import (
    history_ring_rows as history_ring_rows,
)
from wavesimfem.gpu.graphs import (
    validate_rkl2_stages as validate_rkl2_stages,
)

__all__ = [
    "DEFAULT_HISTORY_CHUNK_BYTES",
    "DEFAULT_MAX_GRAPH_NODES",
    "CoupledExplicitRK4Result",
    "CsrLike",
    "ExplicitRK4Result",
    "SnapshotCallback",
    "capture_cuda_graph",
    "check_arrays_finite_gpu",
    "history_ring_rows",
    "integrate_coupled_explicit_rk4",
    "integrate_coupled_explicit_rk4_lts",
    "integrate_coupled_rkl2_split",
    "integrate_explicit_rk4",
    "make_backend",
    "resolve_precision",
    "solve_explicit_rk4_device",
    "validate_rkl2_stages",
]
