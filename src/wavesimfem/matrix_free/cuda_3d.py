"""Unified single-loop CUDA-Graph executor for 3D collocated GLL spectral elements (Q1-Q5).

Both classical ``rk4`` and Proposition 2 ``rkl2_split`` (``Strang(RKL2, Wave-RK4, RKL2)``)
share ONE ring-buffer, fluid-energy, VTK snapshot, finite-state check, and CUDA-Graph
capture/replay driver (avoiding the multi-loop duplication of 2D ``cuda.py``).

This module is a backward-compatible facade delegating its implementation to
:mod:`wavesimfem.matrix_free._cuda_3d`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from wavesimfem.device import DeviceInfo
from wavesimfem.matrix_free._cuda_3d.cd2 import run_central_diff as _run_central_diff_impl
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
    capture_graph as _capture_graph_impl,
)
from wavesimfem.matrix_free._cuda_3d.common import (
    emit_sample_and_energy as _emit_sample_and_energy_impl,
)
from wavesimfem.matrix_free._cuda_3d.common import (
    emit_vtk_snapshot as _emit_vtk_snapshot_impl,
)
from wavesimfem.matrix_free._cuda_3d.common import (
    init_executor as _init_executor_impl,
)
from wavesimfem.matrix_free._cuda_3d.common import (
    launch_8color_fluid as _launch_8color_fluid_impl,
)
from wavesimfem.matrix_free._cuda_3d.common import (
    launch_8color_solid as _launch_8color_solid_impl,
)
from wavesimfem.matrix_free._cuda_3d.common import (
    refresh_const_regions as _refresh_const_regions_impl,
)
from wavesimfem.matrix_free._cuda_3d.common import (
    to_dev as _to_dev_impl,
)
from wavesimfem.matrix_free._cuda_3d.common import (
    upload_static as _upload_static_impl,
)
from wavesimfem.matrix_free._cuda_3d.lts import run_lts as _run_lts_impl
from wavesimfem.matrix_free._cuda_3d.rk4 import run_rk4 as _run_rk4_impl
from wavesimfem.matrix_free.model_3d import StructuredWaveModel3D
from wavesimfem.storage import HistoryStore

__all__ = ["MatrixFreeCUDAExecutor3D"]


class MatrixFreeCUDAExecutor3D:
    """CuPy CUDA-Graph executor for :class:`StructuredWaveModel3D` (``Q1-Q5``, FP64/FP32)."""

    def __init__(
        self,
        model: StructuredWaveModel3D,
        device_info: DeviceInfo,
        precision: str = "double",
        *,
        cuda_graphs: bool = True,
    ) -> None:
        _init_executor_impl(self, model, device_info, precision, cuda_graphs=cuda_graphs)

    def _capture_graph(self, cp: Any, est_nodes: int, emit_fn: Callable[[], None]) -> Any:
        return _capture_graph_impl(self, cp, est_nodes, emit_fn)

    def _to_dev(self, cp: Any, arr: np.ndarray | None, dtype: Any | None = None) -> Any:
        return _to_dev_impl(self, cp, arr, dtype)

    def _refresh_const_regions(self, cp: Any) -> None:
        _refresh_const_regions_impl(self, cp)

    def _upload_static(self, cp: Any) -> None:
        _upload_static_impl(self, cp)

    def _launch_8color_solid(
        self,
        U1: Any,
        U2: Any,
        U3: Any,
        V1: Any,
        V2: Any,
        V3: Any,
        R1: Any,
        R2: Any,
        R3: Any,
        mode: int,
    ) -> None:
        _launch_8color_solid_impl(self, U1, U2, U3, V1, V2, V3, R1, R2, R3, mode)

    def _launch_8color_fluid(
        self,
        P: Any,
        W: Any,
        R: Any,
        mode: int,
        y_lists: list[Any] | None = None,
        y_counts: list[int] | None = None,
    ) -> None:
        _launch_8color_fluid_impl(self, P, W, R, mode, y_lists=y_lists, y_counts=y_counts)

    def _emit_sample_and_energy(
        self,
        *,
        u1: Any,
        u2: Any,
        u3: Any,
        v1: Any,
        v2: Any,
        v3: Any,
        p: Any,
        p_int: Any,
        d_ring: Any,
        d_energy_ring: Any,
        d_row: Any,
        d_sample_idx: Any,
        d_pres_g: Any,
        d_pres_I: Any,
        row_offset: int,
        record_energy: bool,
    ) -> None:
        _emit_sample_and_energy_impl(
            self,
            u1=u1,
            u2=u2,
            u3=u3,
            v1=v1,
            v2=v2,
            v3=v3,
            p=p,
            p_int=p_int,
            d_ring=d_ring,
            d_energy_ring=d_energy_ring,
            d_row=d_row,
            d_sample_idx=d_sample_idx,
            d_pres_g=d_pres_g,
            d_pres_I=d_pres_I,
            row_offset=row_offset,
            record_energy=record_energy,
        )

    def _emit_vtk_snapshot(
        self,
        cp: Any,
        vtk_writer: Any | None,
        step_now: int,
        dt: float,
        gk_val: float,
        u1: Any,
        u2: Any,
        u3: Any,
        v1: Any,
        v2: Any,
        v3: Any,
        p: Any,
    ) -> None:
        _emit_vtk_snapshot_impl(
            self, cp, vtk_writer, step_now, dt, gk_val, u1, u2, u3, v1, v2, v3, p
        )

    def run(
        self,
        dt: float,
        n_steps: int,
        stride: int,
        *,
        integrator: str = "rk4",
        record_energy: bool = True,
        history_store: HistoryStore | None = None,
        report_every: int | None = None,
        log_func: Callable[[str], None] | None = None,
        vtk_writer: Any | None = None,
        save_every: int = 1,
        stream: Any | None = None,
        initial_p: np.ndarray | None = None,
        s_solid: int | None = None,
        s_fluid: int | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        """Unified CUDA-Graph / ring-buffer / VTK runner for 3D ``rk4``, ``central_diff``, and ``rkl2_split``."""
        return _run_rk4_impl(
            self,
            dt,
            n_steps,
            stride,
            integrator=integrator,
            record_energy=record_energy,
            history_store=history_store,
            report_every=report_every,
            log_func=log_func,
            vtk_writer=vtk_writer,
            save_every=save_every,
            stream=stream,
            initial_p=initial_p,
            s_solid=s_solid,
            s_fluid=s_fluid,
        )

    def _run_central_diff(
        self,
        dt: float,
        n_steps: int,
        stride: int,
        *,
        record_energy: bool = True,
        history_store: HistoryStore | None = None,
        report_every: int | None = None,
        log_func: Callable[[str], None] | None = None,
        vtk_writer: Any | None = None,
        save_every: int = 1,
        stream: Any | None = None,
        initial_p: np.ndarray | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        """3D leapfrog central-difference time stepping with CUDA Graphs."""
        return _run_central_diff_impl(
            self,
            dt,
            n_steps,
            stride,
            record_energy=record_energy,
            history_store=history_store,
            report_every=report_every,
            log_func=log_func,
            vtk_writer=vtk_writer,
            save_every=save_every,
            stream=stream,
            initial_p=initial_p,
        )

    def run_lts(
        self,
        dt_c: float,
        n_coarse: int,
        stride: int,
        partition: Any,
        *,
        record_energy: bool = True,
        history_store: HistoryStore | None = None,
        report_every: int | None = None,
        log_func: Callable[[str], None] | None = None,
        vtk_writer: Any | None = None,
        save_every: int = 1,
        stream: Any | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        """Run 3D 2-level horizontal-slab LTS-RK4 on CUDA with multi-step Graph capture."""
        return _run_lts_impl(
            self,
            dt_c,
            n_coarse,
            stride,
            partition,
            record_energy=record_energy,
            history_store=history_store,
            report_every=report_every,
            log_func=log_func,
            vtk_writer=vtk_writer,
            save_every=save_every,
            stream=stream,
        )
