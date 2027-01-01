"""Decomposed 2D matrix-free CuPy CUDA executor package."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from wavesimfem.device import DeviceInfo
from wavesimfem.matrix_free._cuda.central_diff import run_central_diff as _run_central_diff_impl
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
from wavesimfem.matrix_free._cuda.common import (
    device_context as _device_context_impl,
)
from wavesimfem.matrix_free._cuda.common import (
    init_executor as _init_executor_impl,
)
from wavesimfem.matrix_free._cuda.common import (
    to_dev as _to_dev_impl,
)
from wavesimfem.matrix_free._cuda.common import (
    upload_static as _upload_static_impl,
)
from wavesimfem.matrix_free._cuda.exact import run_rk4 as _run_rk4_impl
from wavesimfem.matrix_free._cuda.gll import (
    gll_fluid_ey_for_range as _gll_fluid_ey_for_range_impl,
)
from wavesimfem.matrix_free._cuda.gll import (
    launch_energy_eval as _launch_energy_eval_impl,
)
from wavesimfem.matrix_free._cuda.gll import (
    launch_gll_fluid_op as _launch_gll_fluid_op_impl,
)
from wavesimfem.matrix_free._cuda.gll import (
    launch_gll_solid_op as _launch_gll_solid_op_impl,
)
from wavesimfem.matrix_free._cuda.gll import (
    scaled_fluid_matvec as _scaled_fluid_matvec_impl,
)
from wavesimfem.matrix_free._cuda.gll import (
    scaled_solid_matvec as _scaled_solid_matvec_impl,
)
from wavesimfem.matrix_free._cuda.lts import run_lts as _run_lts_impl
from wavesimfem.matrix_free._cuda.rkl2 import run_rkl2_split as _run_rkl2_split_impl
from wavesimfem.matrix_free.model import StructuredWaveModel
from wavesimfem.storage import HistoryStore

__all__ = ["MatrixFreeCUDAExecutor"]


class MatrixFreeCUDAExecutor:
    """CUDA matrix-free explicit executor (RK4, CD2, LTS-RK4, RKL2-split) with CUDA Graph capture."""

    def __init__(
        self,
        model: StructuredWaveModel,
        device_info: DeviceInfo,
        precision: str = "double",
        *,
        cuda_graphs: bool = True,
        tile_thin: bool | tuple[bool, bool] | None = None,
    ) -> None:
        _init_executor_impl(
            self,
            model,
            device_info,
            precision,
            cuda_graphs=cuda_graphs,
            tile_thin=tile_thin,
        )

    def device_context(self) -> Any:
        return _device_context_impl(self)

    def _to_dev(self, cp: Any, arr: np.ndarray | None, dtype: Any | None = None) -> Any:
        return _to_dev_impl(self, cp, arr, dtype)

    def _upload_static(self, cp: Any) -> None:
        _upload_static_impl(self, cp)

    def _gll_fluid_ey_for_range(self, cp: Any, r_lo: int, r_hi: int) -> tuple[list[Any], list[int]]:
        return _gll_fluid_ey_for_range_impl(self, cp, r_lo, r_hi)

    def _launch_gll_solid_op(
        self,
        U1_in: Any,
        U2_in: Any,
        V1_in: Any,
        V2_in: Any,
        R1_acc: Any,
        R2_acc: Any,
        mode: int,
    ) -> None:
        _launch_gll_solid_op_impl(self, U1_in, U2_in, V1_in, V2_in, R1_acc, R2_acc, mode)

    def _launch_gll_fluid_op(
        self,
        P_in: Any,
        W_in: Any,
        R_acc: Any,
        mode: int,
        *,
        r_lo: int = 0,
        r_hi: int | None = None,
        ey_spec: tuple[list[Any], list[int]] | None = None,
    ) -> None:
        _launch_gll_fluid_op_impl(
            self,
            P_in,
            W_in,
            R_acc,
            mode,
            r_lo=r_lo,
            r_hi=r_hi,
            ey_spec=ey_spec,
        )

    def _launch_energy_eval(
        self,
        P: Any,
        P_int: Any,
        d_pres_g_hist: Any,
        d_pres_I_hist: Any,
        d_energy_ring: Any,
        d_row: Any,
        d_sample_idx: Any,
        row_offset: int,
    ) -> None:
        _launch_energy_eval_impl(
            self,
            P,
            P_int,
            d_pres_g_hist,
            d_pres_I_hist,
            d_energy_ring,
            d_row,
            d_sample_idx,
            row_offset,
        )

    def _scaled_solid_matvec(self, x_flat: Any, *, mode: int) -> Any:
        return _scaled_solid_matvec_impl(self, x_flat, mode=mode)

    def _scaled_fluid_matvec(self, x_flat: Any, *, mode: int) -> Any:
        return _scaled_fluid_matvec_impl(self, x_flat, mode=mode)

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
        stream: Any | None = None,
        vtk_writer: Any | None = None,
        save_every: int = 1,
        initial_p: np.ndarray | None = None,
        s_solid: int | None = None,
        s_fluid: int | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        """Run explicit integration (``'rk4'``, ``'central_diff'``, or ``'rkl2_split'``) on CUDA."""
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
            stream=stream,
            vtk_writer=vtk_writer,
            save_every=save_every,
            initial_p=initial_p,
            s_solid=s_solid,
            s_fluid=s_fluid,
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
        stream: Any | None = None,
        vtk_writer: Any | None = None,
        save_every: int = 1,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        """Run 2-level horizontal-slab LTS-RK4 on CUDA with CUDA Graphs."""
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
            stream=stream,
            vtk_writer=vtk_writer,
            save_every=save_every,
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
        stream: Any | None = None,
        vtk_writer: Any | None = None,
        save_every: int = 1,
        initial_p: np.ndarray | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        return _run_central_diff_impl(
            self,
            dt,
            n_steps,
            stride,
            record_energy=record_energy,
            history_store=history_store,
            report_every=report_every,
            log_func=log_func,
            stream=stream,
            vtk_writer=vtk_writer,
            save_every=save_every,
            initial_p=initial_p,
        )

    def _run_rkl2_split(
        self,
        dt: float,
        n_steps: int,
        stride: int,
        *,
        record_energy: bool = True,
        history_store: HistoryStore | None = None,
        report_every: int | None = None,
        log_func: Callable[[str], None] | None = None,
        stream: Any | None = None,
        vtk_writer: Any | None = None,
        save_every: int = 1,
        initial_p: np.ndarray | None = None,
        s_solid: int | None = None,
        s_fluid: int | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        return _run_rkl2_split_impl(
            self,
            dt,
            n_steps,
            stride,
            record_energy=record_energy,
            history_store=history_store,
            report_every=report_every,
            log_func=log_func,
            stream=stream,
            vtk_writer=vtk_writer,
            save_every=save_every,
            initial_p=initial_p,
            s_solid=s_solid,
            s_fluid=s_fluid,
        )
