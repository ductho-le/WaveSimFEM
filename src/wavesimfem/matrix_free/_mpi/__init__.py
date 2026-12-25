"""Decomposed 3D multi-GPU / MPI domain-decomposition package."""

from __future__ import annotations

from wavesimfem.matrix_free._mpi.comm import (
    _MISSING as _MISSING,
)
from wavesimfem.matrix_free._mpi.comm import (
    _TAG_XM as _TAG_XM,
)
from wavesimfem.matrix_free._mpi.comm import (
    _TAG_XP as _TAG_XP,
)
from wavesimfem.matrix_free._mpi.comm import (
    _TAG_ZM as _TAG_ZM,
)
from wavesimfem.matrix_free._mpi.comm import (
    _TAG_ZP as _TAG_ZP,
)
from wavesimfem.matrix_free._mpi.comm import (
    LocalMPIComm as LocalMPIComm,
)
from wavesimfem.matrix_free._mpi.comm import (
    _detect_local_rank as _detect_local_rank,
)
from wavesimfem.matrix_free._mpi.comm import (
    _LocalMPIAbortedError as _LocalMPIAbortedError,
)
from wavesimfem.matrix_free._mpi.comm import (
    _LocalMPIFabric as _LocalMPIFabric,
)
from wavesimfem.matrix_free._mpi.comm import (
    _LocalRequest as _LocalRequest,
)
from wavesimfem.matrix_free._mpi.comm import (
    _MPI4PyWrapper as _MPI4PyWrapper,
)
from wavesimfem.matrix_free._mpi.comm import (
    _probe_cuda_aware_mpi as _probe_cuda_aware_mpi,
)
from wavesimfem.matrix_free._mpi.comm import (
    _resolve_cuda_aware as _resolve_cuda_aware,
)
from wavesimfem.matrix_free._mpi.comm import (
    _wrap_comm as _wrap_comm,
)
from wavesimfem.matrix_free._mpi.decomp import (
    CartesianDecomp3D as CartesianDecomp3D,
)
from wavesimfem.matrix_free._mpi.decomp import (
    LocalSubmodelBundle3D as LocalSubmodelBundle3D,
)
from wavesimfem.matrix_free._mpi.decomp import (
    _choose_mpi_grid as _choose_mpi_grid,
)
from wavesimfem.matrix_free._mpi.decomp import (
    _split_range as _split_range,
)
from wavesimfem.matrix_free._mpi.decomp import (
    build_local_submodel_3d as build_local_submodel_3d,
)
from wavesimfem.matrix_free._mpi.executor import (
    MPIMatrixFreeExecutor3D as MPIMatrixFreeExecutor3D,
)
from wavesimfem.matrix_free._mpi.halo import (
    _halo_exchange_add_gpu as _halo_exchange_add_gpu,
)
from wavesimfem.matrix_free._mpi.halo import (
    _halo_exchange_add_host as _halo_exchange_add_host,
)
from wavesimfem.matrix_free._mpi.vtk import (
    ParallelStructuredVTKWriter as ParallelStructuredVTKWriter,
)

__all__ = [
    "CartesianDecomp3D",
    "LocalMPIComm",
    "LocalSubmodelBundle3D",
    "MPIMatrixFreeExecutor3D",
    "ParallelStructuredVTKWriter",
    "build_local_submodel_3d",
]
