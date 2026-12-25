"""Decomposed 3D matrix-free CuPy CUDA executor package."""

from __future__ import annotations

from wavesimfem.matrix_free._cuda_3d.cd2 import run_central_diff as run_central_diff
from wavesimfem.matrix_free._cuda_3d.common import (
    _MAX_GRAPH_NODES as _MAX_GRAPH_NODES,
)
from wavesimfem.matrix_free._cuda_3d.common import (
    _NODAL_THREADS as _NODAL_THREADS,
)
from wavesimfem.matrix_free._cuda_3d.common import (
    _count_8color_launches as _count_8color_launches,
)
from wavesimfem.matrix_free._cuda_3d.common import (
    _ring_rows as _ring_rows,
)
from wavesimfem.matrix_free._cuda_3d.common import (
    capture_graph as capture_graph,
)
from wavesimfem.matrix_free._cuda_3d.common import (
    emit_sample_and_energy as emit_sample_and_energy,
)
from wavesimfem.matrix_free._cuda_3d.common import (
    emit_vtk_snapshot as emit_vtk_snapshot,
)
from wavesimfem.matrix_free._cuda_3d.common import (
    init_executor as init_executor,
)
from wavesimfem.matrix_free._cuda_3d.common import (
    launch_8color_fluid as launch_8color_fluid,
)
from wavesimfem.matrix_free._cuda_3d.common import (
    launch_8color_solid as launch_8color_solid,
)
from wavesimfem.matrix_free._cuda_3d.common import (
    refresh_const_regions as refresh_const_regions,
)
from wavesimfem.matrix_free._cuda_3d.common import (
    to_dev as to_dev,
)
from wavesimfem.matrix_free._cuda_3d.common import (
    upload_static as upload_static,
)
from wavesimfem.matrix_free._cuda_3d.lts import run_lts as run_lts
from wavesimfem.matrix_free._cuda_3d.rk4 import run_rk4 as run_rk4

__all__ = [
    "_MAX_GRAPH_NODES",
    "_NODAL_THREADS",
    "_count_8color_launches",
    "_ring_rows",
    "capture_graph",
    "emit_sample_and_energy",
    "emit_vtk_snapshot",
    "init_executor",
    "launch_8color_fluid",
    "launch_8color_solid",
    "refresh_const_regions",
    "run_central_diff",
    "run_lts",
    "run_rk4",
    "to_dev",
    "upload_static",
]
