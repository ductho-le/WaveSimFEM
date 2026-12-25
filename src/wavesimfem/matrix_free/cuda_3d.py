"""Unified single-loop CUDA-Graph executor for 3D collocated GLL spectral elements (Q1-Q5).

Both classical ``rk4`` and Proposition 2 ``rkl2_split`` (``Strang(RKL2, Wave-RK4, RKL2)``)
share ONE ring-buffer, fluid-energy, VTK snapshot, finite-state check, and CUDA-Graph
capture/replay driver (avoiding the multi-loop duplication of 2D ``cuda.py``).
"""

from __future__ import annotations

import contextlib
import time as pytime
from collections.abc import Callable
from typing import Any

import numpy as np

from wavesimfem import storage as _storage
from wavesimfem.device import DeviceInfo
from wavesimfem.matrix_free.bounds_3d import matrix_free_certified_bounds_3d
from wavesimfem.matrix_free.cpu_3d import _expand_initial_p_3d
from wavesimfem.matrix_free.cuda import (
    _null_or_arr,
    _synced_stream,
    _to_device_checked,
)
from wavesimfem.matrix_free.kernels._sem_gll_3d import (
    compile_sem_gll_3d_module,
    sem_gll_3d_block_size,
)
from wavesimfem.matrix_free.model import _normalize_precision, _precompute_source_table
from wavesimfem.matrix_free.model_3d import (
    MAX_CONST_REGIONS_3D,
    StructuredWaveModel3D,
    _apply_fluid_phys_op_3d,
)
from wavesimfem.numerics import rkl2_coefficients, rkl2_stage_count
from wavesimfem.reporting import warn
from wavesimfem.storage import HistoryStore

__all__ = ["MatrixFreeCUDAExecutor3D"]

_NODAL_THREADS = 256
_MAX_GRAPH_NODES = 4096


def _ring_rows(n_samples: int, ncomp: int, n_sensors: int, itemsize: int) -> int:
    row_bytes = max(1, ncomp * n_sensors * itemsize)
    rows = max(1, min(n_samples, _storage.HISTORY_CHUNK_BYTES // row_bytes))
    return min(rows, 256)


def _count_8color_launches(y_counts: list[int], nx: int, nz: int) -> int:
    ny_active = sum(1 for c in y_counts if c > 0)
    return ny_active * (1 + int(nx > 1)) * (1 + int(nz > 1))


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
        from wavesimfem.device import ensure_cuda_dll_directories

        ensure_cuda_dll_directories()
        import cupy as cp

        self.model = model
        if model.periodic_x and (model.nx < 2 or model.nx % 2 != 0):
            raise ValueError(
                f"Periodic x-axis requires an even element count nx >= 2 for race-free "
                f"8-color GPU scatter (got nx={model.nx})"
            )
        if model.periodic_z and (model.nz < 2 or model.nz % 2 != 0):
            raise ValueError(
                f"Periodic z-axis requires an even element count nz >= 2 for race-free "
                f"8-color GPU scatter (got nz={model.nz})"
            )
        self.device_info = device_info
        self.device_id = (
            int(device_info.device.split(":", 1)[1]) if ":" in device_info.device else 0
        )
        prec = _normalize_precision(precision)
        self.dtype = np.dtype(np.float32 if prec == "single" else np.float64)
        self.precision = prec
        self.engine_name = "matrix_free_cuda_3d"
        self.cuda_graphs_requested = bool(cuda_graphs)
        self.used_cuda_graphs = False
        self._scalar = np.float32 if self.dtype == np.dtype(np.float32) else np.float64

        self._kc, self._op_blk = sem_gll_3d_block_size(model.degree)
        # Keep module-global __constant__ disabled so concurrent streams never clobber C_REG/CV_REG
        self._use_const_reg = False

        has_s_visco = bool(model.Ny_s > 0 and np.any(model.s_cell_has_visco))
        has_s_beta = bool(
            model.Ny_s > 0
            and model.beta_sp > 0.0
            and (
                np.any(model.col_has_gx) or np.any(model.col_has_gz) or np.any(model.s_cell_has_gy)
            )
        )
        has_f_beta = bool(
            model.Ny_f > 0
            and model.beta_sp > 0.0
            and (
                np.any(model.col_has_gx) or np.any(model.col_has_gz) or np.any(model.f_cell_has_gy)
            )
        )
        self._has_s_nondiag = bool(has_s_visco or has_s_beta)
        self._has_f_nondiag = bool(has_f_beta)
        self._mod = compile_sem_gll_3d_module(
            model.degree,
            self.dtype.name,
            self.device_id,
            use_const_reg=self._use_const_reg,
            periodic_x=model.periodic_x,
            periodic_z=model.periodic_z,
            has_s_dir=model.has_s_dir,
            has_s_visco=has_s_visco,
            has_s_beta_sp=has_s_beta,
            has_f_dir=model.has_f_dir,
            has_f_rad=model.has_f_rad,
            has_f_beta_sp=has_f_beta,
            has_iface=bool(model.n_ifaces > 0),
        )
        self._k_s_op = self._mod.get_function("sem_gll_3d_solid_op")
        self._k_f_op = self._mod.get_function("sem_gll_3d_fluid_op")
        self._k_rk4_s = self._mod.get_function("sem_gll_3d_rk4_solid_update")
        self._k_rk4_f = self._mod.get_function("sem_gll_3d_rk4_fluid_update")
        self._k_wave_s = self._mod.get_function("sem_gll_3d_wave_rk4_solid_update")
        self._k_wave_f = self._mod.get_function("sem_gll_3d_wave_rk4_fluid_update")
        self._k_rkl2_s = self._mod.get_function("sem_gll_3d_rkl2_solid_stage")
        self._k_rkl2_f = self._mod.get_function("sem_gll_3d_rkl2_fluid_stage")
        self._k_energy = self._mod.get_function("sem_gll_3d_fluid_energy_kernel")
        self._k_sample = self._mod.get_function("sample_sensors_3d_kernel")
        self._k_bump = self._mod.get_function("bump_counters_3d_kernel")
        self._k_zero_e = self._mod.get_function("zero_energy_row_3d_kernel")
        self._k_cd2_s = self._mod.get_function("sem_gll_3d_cd2_solid_update")
        self._k_cd2_f = self._mod.get_function("sem_gll_3d_cd2_fluid_update")
        self._k_cd2_sync = self._mod.get_function("sem_gll_3d_cd2_sync_vel")
        self._k_rk4_f_rng = self._mod.get_function("sem_gll_3d_rk4_fluid_range_update")
        self._k_lts_collar = self._mod.get_function("sem_gll_3d_lts_collar_op")

        with cp.cuda.Device(self.device_id):
            self._upload_static(cp)

    def _capture_graph(self, cp: Any, est_nodes: int, emit_fn: Callable[[], None]) -> Any:
        """Capture a stride CUDA Graph within the node cap, cleaning up and warning on failure."""
        if est_nodes > _MAX_GRAPH_NODES:
            warn(
                f"Skipping 3D CUDA Graph capture ({est_nodes} nodes > {_MAX_GRAPH_NODES}); "
                "using direct kernel launches."
            )
            self.used_cuda_graphs = False
            return None
        cap_stream = cp.cuda.Stream(non_blocking=True)
        capturing = False
        try:
            cp.cuda.get_current_stream().synchronize()
            with cap_stream:
                cap_stream.begin_capture()
                capturing = True
                emit_fn()
                graph = cap_stream.end_capture()
                capturing = False
            self.used_cuda_graphs = True
            return graph
        except Exception as exc:
            if capturing:
                with contextlib.suppress(Exception):
                    cap_stream.end_capture()
            warn(
                f"3D CUDA Graph capture unavailable ({exc}); "
                "falling back to direct kernel launches."
            )
            self.used_cuda_graphs = False
            return None

    def _to_dev(self, cp: Any, arr: np.ndarray | None, dtype: Any | None = None) -> Any:
        return _to_device_checked(
            cp,
            arr,
            self.dtype if dtype is None else dtype,
            self.precision,
            label="3D matrix-free",
        )

    def _refresh_const_regions(self, cp: Any) -> None:
        """Upload this model's region Voigt tables into module ``__constant__`` memory."""
        if not self._use_const_reg or self.model.Ny_s == 0:
            return
        n_reg = len(self.model.s_reg_D)
        if n_reg == 0:
            return
        c_buf = np.zeros((MAX_CONST_REGIONS_3D, 21), dtype=self.dtype)
        cv_buf = np.zeros((MAX_CONST_REGIONS_3D, 21), dtype=self.dtype)
        c_buf[:n_reg] = self.model.s_reg_D.astype(self.dtype)
        cv_buf[:n_reg] = self.model.s_reg_Dv.astype(self.dtype)
        c_ptr = self._mod.get_global("C_REG")
        cv_ptr = self._mod.get_global("CV_REG")
        c_arr = cp.ndarray((MAX_CONST_REGIONS_3D, 21), dtype=self.dtype, memptr=c_ptr)
        cv_arr = cp.ndarray((MAX_CONST_REGIONS_3D, 21), dtype=self.dtype, memptr=cv_ptr)
        c_arr.set(c_buf)
        cv_arr.set(cv_buf)

    def _upload_static(self, cp: Any) -> None:
        m = self.model
        dt = self.dtype

        self._d_inv_wx = self._to_dev(cp, m.inv_sqrt_wx, dt)
        self._d_inv_wz = self._to_dev(cp, m.inv_sqrt_wz, dt)
        self._d_gx_node = self._to_dev(cp, m.gx_node, dt)
        self._d_gz_node = self._to_dev(cp, m.gz_node, dt)

        def _build_y_colors(slabs: list[Any]) -> tuple[list[Any], list[int]]:
            lists: list[list[int]] = [[], []]
            for sl in slabs:
                for e_loc, ey in enumerate(range(sl.cell_row_start, sl.cell_row_end)):
                    lists[e_loc & 1].append(ey)
            return [self._to_dev(cp, np.asarray(lst, dtype=np.int32), np.int32) for lst in lists], [
                len(lst) for lst in lists
            ]

        if m.Ny_s > 0:
            self._s_y_lists, self._s_y_counts = _build_y_colors(m.solid_slabs)
            self._d_inv_wy_s = self._to_dev(cp, m.inv_sqrt_wy_s, dt)
            self._d_s_gy_node = self._to_dev(cp, m.s_gy_node, dt)
            self._d_s_node_base = self._to_dev(cp, m.s_cell_node_base, np.int32)
            self._d_s_hy = self._to_dev(cp, m.s_cell_hy, dt)
            self._d_s_reg = self._to_dev(cp, m.s_cell_reg, np.int32)
            self._d_s_D = self._to_dev(cp, m.s_cell_D, dt)
            self._d_s_Dv = self._to_dev(cp, m.s_cell_Dv, dt)
            self._d_s_visco = self._to_dev(cp, m.s_cell_has_visco, np.int8)
            self._d_free_ux = self._to_dev(cp, m.free_ux, np.int8)
            self._d_free_uy = self._to_dev(cp, m.free_uy, np.int8)
            self._d_free_uz = self._to_dev(cp, m.free_uz, np.int8)
            self._d_s_iface_frow = self._to_dev(cp, m.s_iface_fluid_row, np.int32)
            s_slot = np.full(m.Ny_s, -1, dtype=np.int32)
            for slot, s_row, _, _, _ in m.interfaces:
                s_slot[s_row] = slot
            self._d_s_iface_slot = self._to_dev(cp, s_slot, np.int32)
            self._d_s_iface_c = self._to_dev(cp, m.s_iface_c, dt)
            self._d_load_u1 = self._to_dev(cp, m.load_u1, dt)
            self._d_load_u2 = self._to_dev(cp, m.load_u2, dt)
            self._d_load_u3 = self._to_dev(cp, m.load_u3, dt)
        else:
            self._s_y_lists, self._s_y_counts = [], [0, 0]
            self._d_inv_wy_s = self._d_s_gy_node = None
            self._d_load_u1 = self._d_load_u2 = self._d_load_u3 = None

        if m.Ny_f > 0:
            self._f_y_lists, self._f_y_counts = _build_y_colors(m.fluid_slabs)
            self._d_inv_wy_p = self._to_dev(cp, m.inv_sqrt_wy_p, dt)
            self._d_f_gy_node = self._to_dev(cp, m.f_gy_node, dt)
            self._d_f_node_base = self._to_dev(cp, m.f_cell_node_base, np.int32)
            self._d_f_hy = self._to_dev(cp, m.f_cell_hy, dt)
            self._d_f_inv_K = self._to_dev(cp, m.f_cell_inv_K, dt)
            self._d_f_inv_rho = self._to_dev(cp, m.f_cell_inv_rho, dt)
            self._d_free_p = self._to_dev(cp, m.free_p_mask, np.int8)
            self._d_rad_y = self._to_dev(cp, m.rad_y_diag, dt)
            self._d_rad_l = self._to_dev(cp, m.rad_left_diag, dt)
            self._d_rad_r = self._to_dev(cp, m.rad_right_diag, dt)
            self._d_rad_bk = self._to_dev(cp, m.rad_back_diag, dt)
            self._d_rad_fr = self._to_dev(cp, m.rad_front_diag, dt)
            f_slot = np.full(m.Ny_f, -1, dtype=np.int32)
            for slot, _, f_row, _, _ in m.interfaces:
                f_slot[f_row] = slot
            self._d_f_iface_slot = self._to_dev(cp, f_slot, np.int32)
            self._d_f_iface_c = self._to_dev(cp, m.f_iface_c, dt)
            self._d_load_p0 = self._to_dev(cp, m.load_p0, dt)
            self._d_load_dp = self._to_dev(cp, m.load_dp, dt)
            self._d_pres_field = self._to_dev(cp, m.pres_field, dt)
        else:
            self._f_y_lists, self._f_y_counts = [], [0, 0]
            self._d_inv_wy_p = self._d_f_gy_node = None
            self._d_load_p0 = self._d_load_dp = self._d_pres_field = None

        # Sensors
        n_s = len(m.sensor_x)
        self._n_sensors = n_s
        if n_s > 0:
            self._d_sens_xb = self._to_dev(cp, m.sens_xbase, np.int32)
            self._d_sens_yb = self._to_dev(cp, m.sens_ybase, np.int32)
            self._d_sens_zb = self._to_dev(cp, m.sens_zbase, np.int32)
            self._d_sens_wx = self._to_dev(cp, m.sens_wx, dt)
            self._d_sens_wy = self._to_dev(cp, m.sens_wy, dt)
            self._d_sens_wz = self._to_dev(cp, m.sens_wz, dt)
            self._d_sens_dwx = self._to_dev(cp, m.sens_dwx, dt)
            self._d_sens_dwy = self._to_dev(cp, m.sens_dwy, dt)
            self._d_sens_dwz = self._to_dev(cp, m.sens_dwz, dt)
            self._d_sens_pval = self._to_dev(cp, m.sens_pres_val, dt)
            self._d_sens_pgx = self._to_dev(cp, m.sens_pres_grad_x, dt)
            self._d_sens_pgy = self._to_dev(cp, m.sens_pres_grad_y, dt)
            self._d_sens_pgz = self._to_dev(cp, m.sens_pres_grad_z, dt)

        self._refresh_const_regions(cp)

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
        m = self.model
        sc = self._scalar
        for cy in range(2):
            ny_c = self._s_y_counts[cy]
            if ny_c == 0:
                continue
            ey_list = self._s_y_lists[cy]
            for cz in range(2):
                nz_c = (m.nz - cz + 1) // 2
                if nz_c == 0:
                    continue
                for cx in range(2):
                    nx_c = (m.nx - cx + 1) // 2
                    if nx_c == 0:
                        continue
                    n_cells = ny_c * nz_c * nx_c
                    grid = ((n_cells + self._kc - 1) // self._kc,)
                    self._k_s_op(
                        grid,
                        (self._op_blk,),
                        (
                            _null_or_arr(U1),
                            _null_or_arr(U2),
                            _null_or_arr(U3),
                            _null_or_arr(V1),
                            _null_or_arr(V2),
                            _null_or_arr(V3),
                            R1,
                            R2,
                            R3,
                            np.int32(mode),
                            np.int32(cx),
                            np.int32(cz),
                            np.int32(nx_c),
                            np.int32(nz_c),
                            np.int32(ny_c),
                            ey_list,
                            np.int32(m.Nx),
                            np.int32(m.Nz),
                            np.int32(m.Ny_s),
                            sc(m.hx),
                            sc(m.hz),
                            sc(m.beta_sp),
                            self._d_inv_wx,
                            self._d_inv_wz,
                            self._d_inv_wy_s,
                            self._d_free_ux,
                            self._d_free_uy,
                            self._d_free_uz,
                            self._d_gx_node,
                            self._d_gz_node,
                            self._d_s_gy_node,
                            self._d_s_node_base,
                            self._d_s_hy,
                            self._d_s_reg,
                            self._d_s_D,
                            self._d_s_Dv,
                            self._d_s_visco,
                        ),
                    )

    def _launch_8color_fluid(
        self,
        P: Any,
        W: Any,
        R: Any,
        mode: int,
        y_lists: list[Any] | None = None,
        y_counts: list[int] | None = None,
    ) -> None:
        m = self.model
        sc = self._scalar
        yl = self._f_y_lists if y_lists is None else y_lists
        yc = self._f_y_counts if y_counts is None else y_counts
        for cy in range(2):
            ny_c = yc[cy]
            if ny_c == 0:
                continue
            ey_list = yl[cy]
            for cz in range(2):
                nz_c = (m.nz - cz + 1) // 2
                if nz_c == 0:
                    continue
                for cx in range(2):
                    nx_c = (m.nx - cx + 1) // 2
                    if nx_c == 0:
                        continue
                    n_cells = ny_c * nz_c * nx_c
                    grid = ((n_cells + self._kc - 1) // self._kc,)
                    self._k_f_op(
                        grid,
                        (self._op_blk,),
                        (
                            _null_or_arr(P),
                            _null_or_arr(W),
                            R,
                            np.int32(mode),
                            np.int32(cx),
                            np.int32(cz),
                            np.int32(nx_c),
                            np.int32(nz_c),
                            np.int32(ny_c),
                            ey_list,
                            np.int32(m.Nx),
                            np.int32(m.Nz),
                            sc(m.hx),
                            sc(m.hz),
                            sc(m.beta_sp),
                            self._d_inv_wx,
                            self._d_inv_wz,
                            self._d_inv_wy_p,
                            self._d_free_p,
                            self._d_gx_node,
                            self._d_gz_node,
                            self._d_f_gy_node,
                            self._d_f_node_base,
                            self._d_f_hy,
                            self._d_f_inv_rho,
                        ),
                    )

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
        m = self.model
        sc = self._scalar
        if self._n_sensors > 0:
            obs = m.observable
            if obs == "displacement":
                f1, f2, f3, inv_wy, mode, ph = u1, u2, u3, self._d_inv_wy_s, 0, None
            elif obs == "velocity":
                f1, f2, f3, inv_wy, mode, ph = v1, v2, v3, self._d_inv_wy_s, 0, None
            elif obs == "pressure":
                f1, f2, f3, inv_wy, mode, ph = p, None, None, self._d_inv_wy_p, 1, d_pres_g
            else:
                f1, f2, f3, inv_wy, mode, ph = p_int, None, None, self._d_inv_wy_p, 2, d_pres_I
            grid_s = ((self._n_sensors + 127) // 128,)
            self._k_sample(
                grid_s,
                (128,),
                (
                    _null_or_arr(f1),
                    _null_or_arr(f2),
                    _null_or_arr(f3),
                    self._d_inv_wx,
                    self._d_inv_wz,
                    inv_wy,
                    self._d_sens_xb,
                    self._d_sens_yb,
                    self._d_sens_zb,
                    self._d_sens_wx,
                    self._d_sens_wy,
                    self._d_sens_wz,
                    _null_or_arr(self._d_sens_dwx),
                    _null_or_arr(self._d_sens_dwy),
                    _null_or_arr(self._d_sens_dwz),
                    _null_or_arr(self._d_sens_pval),
                    _null_or_arr(self._d_sens_pgx),
                    _null_or_arr(self._d_sens_pgy),
                    _null_or_arr(self._d_sens_pgz),
                    _null_or_arr(ph),
                    d_ring,
                    d_row,
                    d_sample_idx,
                    np.int32(row_offset),
                    np.int32(m.Nx),
                    np.int32(m.Nz),
                    np.int32(self._n_sensors),
                    np.int32(mode),
                ),
            )
        if record_energy and m.Ny_f > 0:
            self._k_zero_e((1,), (1,), (d_energy_ring, d_row, np.int32(row_offset), np.int32(1)))
            total_f_cells = m.ny_f_cells * m.nz * m.nx
            grid_e = ((total_f_cells + self._kc - 1) // self._kc,)
            self._k_energy(
                grid_e,
                (self._op_blk,),
                (
                    p,
                    p_int,
                    self._d_inv_wx,
                    self._d_inv_wz,
                    self._d_inv_wy_p,
                    _null_or_arr(self._d_pres_field),
                    _null_or_arr(d_pres_g),
                    _null_or_arr(d_pres_I),
                    self._d_f_node_base,
                    self._d_f_hy,
                    self._d_f_inv_K,
                    self._d_f_inv_rho,
                    d_energy_ring,
                    d_row,
                    d_sample_idx,
                    np.int32(row_offset),
                    np.int32(m.Nx),
                    np.int32(m.Nz),
                    np.int32(m.nx),
                    np.int32(m.nz),
                    np.int32(m.ny_f_cells),
                    sc(m.hx),
                    sc(m.hz),
                ),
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
        if vtk_writer is None:
            return
        m = self.model
        if m.Ny_s > 0:
            inv_s = (
                m.inv_sqrt_wy_s[:, None, None]
                * m.inv_sqrt_wz[None, :, None]
                * m.inv_sqrt_wx[None, None, :]
            ).astype(self.dtype)
            u1_p = cp.asnumpy(u1) * inv_s
            u2_p = cp.asnumpy(u2) * inv_s
            u3_p = cp.asnumpy(u3) * inv_s
            v1_p = cp.asnumpy(v1) * inv_s
            v2_p = cp.asnumpy(v2) * inv_s
            v3_p = cp.asnumpy(v3) * inv_s
        else:
            u1_p = u2_p = u3_p = v1_p = v2_p = v3_p = None
        if m.Ny_f > 0:
            inv_p = (
                m.inv_sqrt_wy_p[:, None, None]
                * m.inv_sqrt_wz[None, :, None]
                * m.inv_sqrt_wx[None, None, :]
            ).astype(self.dtype)
            p_p = cp.asnumpy(p) * inv_p
            if m.pres_field is not None and gk_val != 0.0:
                p_p = p_p + gk_val * m.pres_field
        else:
            p_p = None
        vtk_writer.write_step(
            step_now,
            step_now * dt,
            u1=u1_p,
            u2=u2_p,
            u3=u3_p,
            v1=v1_p,
            v2=v2_p,
            v3=v3_p,
            p=p_p,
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
        import cupy as cp

        if integrator == "central_diff":
            return self._run_central_diff(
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
        if integrator not in ("rk4", "rkl2_split"):
            raise ValueError(
                f"3D CUDA matrix-free supports 'rk4', 'central_diff', or 'rkl2_split', got {integrator!r}"
            )
        m = self.model
        dt_t = self.dtype
        sc = self._scalar
        is_rkl2 = integrator == "rkl2_split"

        # RKL2 stage counts & coefficients
        s_s = s_p = 0
        rkl_s = rkl_p = None
        if is_rkl2:
            if s_solid is None or s_fluid is None:
                bounds = matrix_free_certified_bounds_3d(m)
                if s_solid is None:
                    s_solid = (
                        rkl2_stage_count(dt, bounds["damping_solid"])
                        if (m.Ny_s > 0 and m.solid_has_damping)
                        else 0
                    )
                if s_fluid is None:
                    s_fluid = (
                        rkl2_stage_count(dt, bounds["damping_fluid"])
                        if (m.Ny_f > 0 and m.fluid_has_damping)
                        else 0
                    )
            s_s = int(s_solid) if (m.Ny_s > 0 and m.solid_has_damping) else 0
            s_p = int(s_fluid) if (m.Ny_f > 0 and m.fluid_has_damping) else 0
            for label, s_val in (("s_solid", s_s), ("s_fluid", s_p)):
                if s_val != 0 and (s_val < 3 or s_val % 2 == 0):
                    raise ValueError(f"{label} must be 0 or an odd integer >= 3, got {s_val}")
            rkl_s = rkl2_coefficients(s_s) if s_s >= 3 else None
            rkl_p = rkl2_coefficients(s_p) if s_p >= 3 else None

        src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=4, impulse_mode=is_rkl2
        )
        src_stride = int(src_table.shape[2])
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 3
        n_sensors = self._n_sensors
        do_energy = bool(record_energy and m.Ny_f > 0)
        need_p_int = bool(m.Ny_f > 0 and (m.observable == "particle_velocity" or do_energy))
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        with (
            cp.cuda.Device(self.device_id),
            _synced_stream(cp.cuda.Stream.null if stream is None else stream),
        ):
            self._refresh_const_regions(cp)
            d_src = cp.asarray(np.ascontiguousarray(src_table, dtype=dt_t))
            d_pres_g = (
                cp.asarray(np.ascontiguousarray(pres_g_steps[::stride], dtype=dt_t))
                if pres_g_steps is not None
                else None
            )
            d_pres_I = (
                cp.asarray(np.ascontiguousarray(pres_I_steps[::stride], dtype=dt_t))
                if pres_I_steps is not None
                else None
            )

            s_shape = (m.Ny_s, m.Nz, m.Nx)
            f_shape = (m.Ny_f, m.Nz, m.Nx)
            if m.Ny_s > 0:
                u1 = cp.zeros(s_shape, dtype=dt_t)
                u2 = cp.zeros(s_shape, dtype=dt_t)
                u3 = cp.zeros(s_shape, dtype=dt_t)
                v1 = cp.zeros(s_shape, dtype=dt_t)
                v2 = cp.zeros(s_shape, dtype=dt_t)
                v3 = cp.zeros(s_shape, dtype=dt_t)
                tu1 = cp.zeros(s_shape, dtype=dt_t)
                tu2 = cp.zeros(s_shape, dtype=dt_t)
                tu3 = cp.zeros(s_shape, dtype=dt_t)
                tv1 = cp.zeros(s_shape, dtype=dt_t)
                tv2 = cp.zeros(s_shape, dtype=dt_t)
                tv3 = cp.zeros(s_shape, dtype=dt_t)
                acc_u1 = cp.zeros(s_shape, dtype=dt_t)
                acc_u2 = cp.zeros(s_shape, dtype=dt_t)
                acc_u3 = cp.zeros(s_shape, dtype=dt_t)
                acc_v1 = cp.zeros(s_shape, dtype=dt_t)
                acc_v2 = cp.zeros(s_shape, dtype=dt_t)
                acc_v3 = cp.zeros(s_shape, dtype=dt_t)
                r1_acc = cp.zeros(s_shape, dtype=dt_t)
                r2_acc = cp.zeros(s_shape, dtype=dt_t)
                r3_acc = cp.zeros(s_shape, dtype=dt_t)
                s_grid_1d = ((m.Ny_s * m.Nz * m.Nx + _NODAL_THREADS - 1) // _NODAL_THREADS,)
            else:
                u1 = u2 = u3 = v1 = v2 = v3 = None
                tu1 = tu2 = tu3 = tv1 = tv2 = tv3 = None
                acc_u1 = acc_u2 = acc_u3 = acc_v1 = acc_v2 = acc_v3 = None
                r1_acc = r2_acc = r3_acc = None
                s_grid_1d = (0,)

            d_h0 = None
            if m.Ny_f > 0:
                p = cp.zeros(f_shape, dtype=dt_t)
                w = cp.zeros(f_shape, dtype=dt_t)  # RK4: dp/dt; RKL2: z (pressure impulse)
                if is_rkl2:
                    p_int = w
                    acc_I = None
                else:
                    p_int = cp.zeros(f_shape, dtype=dt_t) if need_p_int else None
                    acc_I = cp.zeros(f_shape, dtype=dt_t) if need_p_int else None
                tp = cp.zeros(f_shape, dtype=dt_t)
                tw = cp.zeros(f_shape, dtype=dt_t)
                acc_p = cp.zeros(f_shape, dtype=dt_t)
                acc_w = cp.zeros(f_shape, dtype=dt_t)
                rp_acc = cp.zeros(f_shape, dtype=dt_t)
                f_grid_1d = ((m.Ny_f * m.Nz * m.Nx + _NODAL_THREADS - 1) // _NODAL_THREADS,)
                if initial_p is not None:
                    inv_p_f64 = (
                        m.inv_sqrt_wy_p[:, None, None]
                        * m.inv_sqrt_wz[None, :, None]
                        * m.inv_sqrt_wx[None, None, :]
                    )
                    p_phys = _expand_initial_p_3d(m, initial_p)
                    p.set((p_phys / inv_p_f64).astype(dt_t))
                    if is_rkl2 and m.fluid_has_damping:
                        dp_p0 = _apply_fluid_phys_op_3d(m, p_phys, include_k=False, include_d=True)
                        h0_arr = (dp_p0 * inv_p_f64 * m.free_p_mask).astype(dt_t)
                        if np.any(h0_arr != 0.0):
                            d_h0 = cp.asarray(h0_arr)
            else:
                p = w = p_int = tp = tw = acc_p = acc_w = acc_I = rp_acc = None
                f_grid_1d = (0,)

            d_iface_buf = cp.zeros((m.n_ifaces, m.Nz, m.Nx), dtype=dt_t) if m.n_ifaces > 0 else None

            # Ring buffer sizing (bounded host transfers)
            ring_rows = _ring_rows(n_samples, ncomp, n_sensors, dt_t.itemsize)
            d_ring = cp.zeros((ring_rows, max(1, ncomp * n_sensors)), dtype=dt_t)
            d_energy_ring = cp.zeros((ring_rows, 2), dtype=cp.float64)
            d_step = cp.zeros((1,), dtype=cp.int32)
            d_row = cp.zeros((1,), dtype=cp.int32)
            d_sample_idx = cp.zeros((1,), dtype=cp.int32)

            # Step emitter plug-in: emits one complete step (RK4 or Strang-RKL2)
            dt_half_f = 0.5 * float(dt)

            def _emit_rkl2_half_solid() -> None:
                if s_s < 3 or m.Ny_s == 0:
                    return
                assert rkl_s is not None
                mu_t1, mu, nu, mu_t, gamma_t = rkl_s
                # Alias RKL2 temporaries onto idle RK4 buffers (zero extra VRAM!):
                # L0 -> (acc_u1,2,3), A -> (tu1,2,3), B -> (tv1,2,3), C -> (acc_v1,2,3)
                L1_0, L2_0, L3_0 = acc_u1, acc_u2, acc_u3
                buf_a = (tu1, tu2, tu3)
                buf_b = (tv1, tv2, tv3)
                buf_c = (acc_v1, acc_v2, acc_v3)
                # Stage 1: evaluate D_s(v) -> store L0 and y_1 into buf_a
                if self._has_s_nondiag:
                    self._launch_8color_solid(
                        None, None, None, v1, v2, v3, r1_acc, r2_acc, r3_acc, 1
                    )
                self._k_rkl2_s(
                    s_grid_1d,
                    (_NODAL_THREADS,),
                    (
                        v1,
                        v2,
                        v3,
                        v1,
                        v2,
                        v3,
                        v1,
                        v2,
                        v3,
                        L1_0,
                        L2_0,
                        L3_0,
                        r1_acc,
                        r2_acc,
                        r3_acc,
                        buf_a[0],
                        buf_a[1],
                        buf_a[2],
                        self._d_inv_wx,
                        self._d_inv_wz,
                        self._d_inv_wy_s,
                        self._d_free_ux,
                        self._d_free_uy,
                        self._d_free_uz,
                        self._d_gx_node,
                        self._d_gz_node,
                        self._d_s_gy_node,
                        np.int32(m.Nx),
                        np.int32(m.Nz),
                        np.int32(m.Ny_s),
                        np.int32(1),
                        sc(m.alpha_sp),
                        sc(0.0),
                        sc(0.0),
                        sc(0.0),
                        sc(mu_t1 * dt_half_f),
                        sc(0.0),
                    ),
                )
                ym2 = (v1, v2, v3)
                ym1 = buf_a
                ring_bufs = [buf_b, buf_c, buf_a]
                for j in range(s_s - 1):
                    is_last = j == s_s - 2
                    yout = (v1, v2, v3) if is_last else ring_bufs[j % 3]
                    if self._has_s_nondiag:
                        self._launch_8color_solid(
                            None, None, None, ym1[0], ym1[1], ym1[2], r1_acc, r2_acc, r3_acc, 1
                        )
                    self._k_rkl2_s(
                        s_grid_1d,
                        (_NODAL_THREADS,),
                        (
                            v1,
                            v2,
                            v3,
                            ym1[0],
                            ym1[1],
                            ym1[2],
                            ym2[0],
                            ym2[1],
                            ym2[2],
                            L1_0,
                            L2_0,
                            L3_0,
                            r1_acc,
                            r2_acc,
                            r3_acc,
                            yout[0],
                            yout[1],
                            yout[2],
                            self._d_inv_wx,
                            self._d_inv_wz,
                            self._d_inv_wy_s,
                            self._d_free_ux,
                            self._d_free_uy,
                            self._d_free_uz,
                            self._d_gx_node,
                            self._d_gz_node,
                            self._d_s_gy_node,
                            np.int32(m.Nx),
                            np.int32(m.Nz),
                            np.int32(m.Ny_s),
                            np.int32(0),
                            sc(m.alpha_sp),
                            sc(mu[j]),
                            sc(nu[j]),
                            sc(1.0 - mu[j] - nu[j]),
                            sc(mu_t[j] * dt_half_f),
                            sc(gamma_t[j] * dt_half_f),
                        ),
                    )
                    ym2, ym1 = ym1, yout

            def _emit_rkl2_half_fluid() -> None:
                if s_p < 3 or m.Ny_f == 0:
                    return
                assert rkl_p is not None
                mu_t1, mu, nu, mu_t, gamma_t = rkl_p
                # Alias RKL2 temporaries onto idle Wave-RK4 buffers:
                # L0 -> acc_w, buf_a -> tp, buf_b -> tw, buf_c -> acc_p
                L0, buf_a, buf_b, buf_c = acc_w, tp, tw, acc_p
                if self._has_f_nondiag:
                    self._launch_8color_fluid(None, p, rp_acc, 1)
                self._k_rkl2_f(
                    f_grid_1d,
                    (_NODAL_THREADS,),
                    (
                        p,
                        p,
                        p,
                        L0,
                        rp_acc,
                        buf_a,
                        self._d_inv_wx,
                        self._d_inv_wz,
                        self._d_inv_wy_p,
                        self._d_free_p,
                        self._d_gx_node,
                        self._d_gz_node,
                        self._d_f_gy_node,
                        self._d_rad_y,
                        self._d_rad_l,
                        self._d_rad_r,
                        self._d_rad_bk,
                        self._d_rad_fr,
                        np.int32(m.Nx),
                        np.int32(m.Nz),
                        np.int32(m.Ny_f),
                        np.int32(1),
                        sc(m.alpha_sp),
                        sc(0.0),
                        sc(0.0),
                        sc(0.0),
                        sc(mu_t1 * dt_half_f),
                        sc(0.0),
                    ),
                )
                ym2 = p
                ym1 = buf_a
                ring_bufs = [buf_b, buf_c, buf_a]
                for j in range(s_p - 1):
                    is_last = j == s_p - 2
                    yout = p if is_last else ring_bufs[j % 3]
                    if self._has_f_nondiag:
                        self._launch_8color_fluid(None, ym1, rp_acc, 1)
                    self._k_rkl2_f(
                        f_grid_1d,
                        (_NODAL_THREADS,),
                        (
                            p,
                            ym1,
                            ym2,
                            L0,
                            rp_acc,
                            yout,
                            self._d_inv_wx,
                            self._d_inv_wz,
                            self._d_inv_wy_p,
                            self._d_free_p,
                            self._d_gx_node,
                            self._d_gz_node,
                            self._d_f_gy_node,
                            self._d_rad_y,
                            self._d_rad_l,
                            self._d_rad_r,
                            self._d_rad_bk,
                            self._d_rad_fr,
                            np.int32(m.Nx),
                            np.int32(m.Nz),
                            np.int32(m.Ny_f),
                            np.int32(0),
                            sc(m.alpha_sp),
                            sc(mu[j]),
                            sc(nu[j]),
                            sc(1.0 - mu[j] - nu[j]),
                            sc(mu_t[j] * dt_half_f),
                            sc(gamma_t[j] * dt_half_f),
                        ),
                    )
                    ym2, ym1 = ym1, yout

            def _emit_step(step_offset: int) -> None:
                if is_rkl2:
                    _emit_rkl2_half_solid()
                    _emit_rkl2_half_fluid()
                    for stg in range(4):
                        u1i, u2i, u3i = (u1, u2, u3) if stg == 0 else (tu1, tu2, tu3)
                        v1i, v2i, v3i = (v1, v2, v3) if stg == 0 else (tv1, tv2, tv3)
                        zi, pi = (w, p) if stg == 0 else (tw, tp)
                        if m.Ny_s > 0:
                            self._launch_8color_solid(
                                u1i, u2i, u3i, None, None, None, r1_acc, r2_acc, r3_acc, 0
                            )
                        if m.Ny_f > 0:
                            self._launch_8color_fluid(zi, None, rp_acc, 0)
                        if m.Ny_s > 0:
                            self._k_wave_s(
                                s_grid_1d,
                                (_NODAL_THREADS,),
                                (
                                    u1,
                                    u2,
                                    u3,
                                    v1,
                                    v2,
                                    v3,
                                    v1i,
                                    v2i,
                                    v3i,
                                    r1_acc,
                                    r2_acc,
                                    r3_acc,
                                    tu1,
                                    tu2,
                                    tu3,
                                    tv1,
                                    tv2,
                                    tv3,
                                    acc_u1,
                                    acc_u2,
                                    acc_u3,
                                    acc_v1,
                                    acc_v2,
                                    acc_v3,
                                    _null_or_arr(pi),
                                    _null_or_arr(d_iface_buf),
                                    self._d_inv_wx,
                                    self._d_inv_wz,
                                    self._d_inv_wy_s,
                                    self._d_free_ux,
                                    self._d_free_uy,
                                    self._d_free_uz,
                                    self._d_s_iface_frow,
                                    self._d_s_iface_slot,
                                    self._d_s_iface_c,
                                    _null_or_arr(self._d_load_u1),
                                    _null_or_arr(self._d_load_u2),
                                    _null_or_arr(self._d_load_u3),
                                    d_src,
                                    d_step,
                                    np.int32(step_offset),
                                    np.int32(stg),
                                    np.int32(src_stride),
                                    np.int32(m.Nx),
                                    np.int32(m.Nz),
                                    np.int32(m.Ny_s),
                                    sc(dt),
                                ),
                            )
                        if m.Ny_f > 0:
                            self._k_wave_f(
                                f_grid_1d,
                                (_NODAL_THREADS,),
                                (
                                    w,
                                    p,
                                    pi,
                                    rp_acc,
                                    tw,
                                    tp,
                                    acc_w,
                                    acc_p,
                                    _null_or_arr(d_iface_buf),
                                    _null_or_arr(d_h0),
                                    self._d_inv_wx,
                                    self._d_inv_wz,
                                    self._d_inv_wy_p,
                                    self._d_free_p,
                                    self._d_f_iface_slot,
                                    self._d_f_iface_c,
                                    _null_or_arr(self._d_load_p0),
                                    _null_or_arr(self._d_load_dp),
                                    d_src,
                                    d_step,
                                    np.int32(step_offset),
                                    np.int32(stg),
                                    np.int32(src_stride),
                                    np.int32(m.Nx),
                                    np.int32(m.Nz),
                                    np.int32(m.Ny_f),
                                    sc(dt),
                                ),
                            )
                    _emit_rkl2_half_solid()
                    _emit_rkl2_half_fluid()
                    return

                # Standard 4-stage RK4
                s_mode = 2 if self._has_s_nondiag else 0
                f_mode = 2 if self._has_f_nondiag else 0
                for stg in range(4):
                    u1i, u2i, u3i = (u1, u2, u3) if stg == 0 else (tu1, tu2, tu3)
                    v1i, v2i, v3i = (v1, v2, v3) if stg == 0 else (tv1, tv2, tv3)
                    pi, wi = (p, w) if stg == 0 else (tp, tw)
                    if m.Ny_s > 0:
                        self._launch_8color_solid(
                            u1i, u2i, u3i, v1i, v2i, v3i, r1_acc, r2_acc, r3_acc, s_mode
                        )
                    if m.Ny_f > 0:
                        self._launch_8color_fluid(pi, wi, rp_acc, f_mode)
                    if m.Ny_s > 0:
                        self._k_rk4_s(
                            s_grid_1d,
                            (_NODAL_THREADS,),
                            (
                                u1,
                                u2,
                                u3,
                                v1,
                                v2,
                                v3,
                                v1i,
                                v2i,
                                v3i,
                                r1_acc,
                                r2_acc,
                                r3_acc,
                                tu1,
                                tu2,
                                tu3,
                                tv1,
                                tv2,
                                tv3,
                                acc_u1,
                                acc_u2,
                                acc_u3,
                                acc_v1,
                                acc_v2,
                                acc_v3,
                                _null_or_arr(pi),
                                _null_or_arr(d_iface_buf),
                                self._d_inv_wx,
                                self._d_inv_wz,
                                self._d_inv_wy_s,
                                self._d_free_ux,
                                self._d_free_uy,
                                self._d_free_uz,
                                self._d_gx_node,
                                self._d_gz_node,
                                self._d_s_gy_node,
                                self._d_s_iface_frow,
                                self._d_s_iface_slot,
                                self._d_s_iface_c,
                                _null_or_arr(self._d_load_u1),
                                _null_or_arr(self._d_load_u2),
                                _null_or_arr(self._d_load_u3),
                                d_src,
                                d_step,
                                np.int32(step_offset),
                                np.int32(stg),
                                np.int32(src_stride),
                                np.int32(m.Nx),
                                np.int32(m.Nz),
                                np.int32(m.Ny_s),
                                sc(dt),
                                sc(m.alpha_sp),
                            ),
                        )
                    if m.Ny_f > 0:
                        self._k_rk4_f(
                            f_grid_1d,
                            (_NODAL_THREADS,),
                            (
                                p,
                                w,
                                _null_or_arr(p_int),
                                pi,
                                wi,
                                rp_acc,
                                tp,
                                tw,
                                acc_p,
                                acc_w,
                                _null_or_arr(acc_I),
                                _null_or_arr(d_iface_buf),
                                self._d_inv_wx,
                                self._d_inv_wz,
                                self._d_inv_wy_p,
                                self._d_free_p,
                                self._d_gx_node,
                                self._d_gz_node,
                                self._d_f_gy_node,
                                self._d_rad_y,
                                self._d_rad_l,
                                self._d_rad_r,
                                self._d_rad_bk,
                                self._d_rad_fr,
                                self._d_f_iface_slot,
                                self._d_f_iface_c,
                                _null_or_arr(self._d_load_p0),
                                _null_or_arr(self._d_load_dp),
                                d_src,
                                d_step,
                                np.int32(step_offset),
                                np.int32(stg),
                                np.int32(src_stride),
                                np.int32(m.Nx),
                                np.int32(m.Nz),
                                np.int32(m.Ny_f),
                                sc(dt),
                                sc(m.alpha_sp),
                            ),
                        )

            # Flush helper: copy filled ring rows to host history arrays
            sample_cursor = 0
            ring_fill = 0

            def _flush_ring() -> None:
                nonlocal sample_cursor, ring_fill
                if ring_fill == 0:
                    return
                if n_sensors > 0:
                    h_chunk = cp.asnumpy(d_ring[:ring_fill])
                    if ncomp == 1:
                        histories[0][sample_cursor : sample_cursor + ring_fill] = h_chunk
                    else:
                        h3 = h_chunk.reshape(ring_fill, n_sensors, 3)
                        for c_i in range(3):
                            histories[c_i][sample_cursor : sample_cursor + ring_fill] = h3[
                                :, :, c_i
                            ]
                if record_energy and m.Ny_f > 0:
                    fluid_energy[sample_cursor : sample_cursor + ring_fill] = cp.asnumpy(
                        d_energy_ring[:ring_fill]
                    )
                sample_cursor += ring_fill
                ring_fill = 0
                d_row.fill(0)

            # Initial t = 0 sample + VTK snapshot
            self._emit_sample_and_energy(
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
                row_offset=0,
                record_energy=record_energy,
            )
            self._k_bump(
                (1,),
                (1,),
                (np.uint64(0), np.int32(0), d_row, np.int32(1), d_sample_idx, np.int32(1)),
            )
            ring_fill = 1
            _flush_ring()

            g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
            self._emit_vtk_snapshot(cp, vtk_writer, 0, dt, g0, u1, u2, u3, v1, v2, v3, p)

            # Capture a single `stride`-step CUDA Graph if requested and eligible
            save_every_use = max(1, int(save_every))
            rep = report_every if report_every is not None else max(1, n_steps // 10)
            stride_graph = None
            self.used_cuda_graphs = False
            can_graph = (
                self.cuda_graphs_requested
                and n_steps >= stride
                and (vtk_writer is None or save_every_use % stride == 0)
            )
            if can_graph:
                s_c = _count_8color_launches(self._s_y_counts, m.nx, m.nz) if m.Ny_s > 0 else 0
                f_c = _count_8color_launches(self._f_y_counts, m.nx, m.nz) if m.Ny_f > 0 else 0
                step_nodes = 4 * ((s_c + 1 if m.Ny_s > 0 else 0) + (f_c + 1 if m.Ny_f > 0 else 0))
                if is_rkl2:
                    if s_s >= 3 and m.Ny_s > 0:
                        step_nodes += 2 * s_s * (1 + (s_c if self._has_s_nondiag else 0))
                    if s_p >= 3 and m.Ny_f > 0:
                        step_nodes += 2 * s_p * (1 + (f_c if self._has_f_nondiag else 0))

                def _emit_run_graph() -> None:
                    for off_s in range(stride):
                        _emit_step(off_s)
                    self._emit_sample_and_energy(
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
                        row_offset=0,
                        record_energy=record_energy,
                    )
                    self._k_bump(
                        (1,),
                        (1,),
                        (
                            d_step,
                            np.int32(stride),
                            d_row,
                            np.int32(1),
                            d_sample_idx,
                            np.int32(1),
                        ),
                    )

                stride_graph = self._capture_graph(cp, stride * step_nodes + 4, _emit_run_graph)

            cp.cuda.get_current_stream().synchronize()
            t_loop = pytime.perf_counter()

            step = 0
            next_rep = rep
            while step < n_steps:
                if stride_graph is not None and (n_steps - step) >= stride:
                    stride_graph.launch()
                    step += stride
                    ring_fill += 1
                    if ring_fill == ring_rows:
                        _flush_ring()
                    if vtk_writer is not None and (step % save_every_use == 0 or step == n_steps):
                        gk_step = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
                        self._emit_vtk_snapshot(
                            cp, vtk_writer, step, dt, gk_step, u1, u2, u3, v1, v2, v3, p
                        )
                else:
                    _emit_step(0)
                    self._k_bump(
                        (1,),
                        (1,),
                        (d_step, np.int32(1), np.uint64(0), np.int32(0), np.uint64(0), np.int32(0)),
                    )
                    step += 1
                    if step % stride == 0:
                        self._emit_sample_and_energy(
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
                            row_offset=0,
                            record_energy=record_energy,
                        )
                        self._k_bump(
                            (1,),
                            (1,),
                            (
                                np.uint64(0),
                                np.int32(0),
                                d_row,
                                np.int32(1),
                                d_sample_idx,
                                np.int32(1),
                            ),
                        )
                        ring_fill += 1
                        if ring_fill == ring_rows:
                            _flush_ring()
                    if vtk_writer is not None and (step % save_every_use == 0 or step == n_steps):
                        gk_step = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
                        self._emit_vtk_snapshot(
                            cp, vtk_writer, step, dt, gk_step, u1, u2, u3, v1, v2, v3, p
                        )

                if step >= next_rep or step == n_steps:
                    while next_rep <= step:
                        next_rep += rep
                    _flush_ring()
                    for arr in (u1, u2, u3, v1, v2, v3, p, w, p_int):
                        if arr is not None and not bool(cp.isfinite(arr).all()):
                            raise FloatingPointError(
                                f"Non-finite 3D CUDA state at step {step}/{n_steps}"
                            )
                    if log_func is not None:
                        elapsed = pytime.perf_counter() - t_loop
                        eta = elapsed / step * (n_steps - step)
                        tag = f" (RKL2 s=({s_s},{s_p}))" if is_rkl2 else ""
                        log_func(
                            f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps}{tag}  "
                            f"elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                        )

            _flush_ring()
            cp.cuda.get_current_stream().synchronize()
            loop_seconds = pytime.perf_counter() - t_loop

        return times, histories, fluid_energy, loop_seconds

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
        import cupy as cp

        m = self.model
        dt_t = self.dtype
        sc = self._scalar
        src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=1
        )
        src_stride = int(src_table.shape[2])
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 3
        n_sensors = self._n_sensors
        do_energy = bool(record_energy and m.Ny_f > 0)
        need_p_int = bool(m.Ny_f > 0 and (m.observable == "particle_velocity" or do_energy))
        need_v_sync = bool(m.Ny_s > 0 and (m.observable == "velocity" or vtk_writer is not None))
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        with (
            cp.cuda.Device(self.device_id),
            _synced_stream(cp.cuda.Stream.null if stream is None else stream),
        ):
            self._refresh_const_regions(cp)
            d_src = cp.asarray(np.ascontiguousarray(src_table[:, 0, :], dtype=dt_t))
            d_pres_g = (
                cp.asarray(np.ascontiguousarray(pres_g_steps[::stride], dtype=dt_t))
                if pres_g_steps is not None
                else None
            )
            d_pres_I = (
                cp.asarray(np.ascontiguousarray(pres_I_steps[::stride], dtype=dt_t))
                if pres_I_steps is not None
                else None
            )

            s_shape = (m.Ny_s, m.Nz, m.Nx)
            f_shape = (m.Ny_f, m.Nz, m.Nx)
            s_total = m.Ny_s * m.Nz * m.Nx
            f_total = m.Ny_f * m.Nz * m.Nx
            s_grid_1d = ((s_total + _NODAL_THREADS - 1) // _NODAL_THREADS,)
            f_grid_1d = ((f_total + _NODAL_THREADS - 1) // _NODAL_THREADS,)

            if m.Ny_s > 0:
                u1 = cp.zeros(s_shape, dtype=dt_t)
                u2 = cp.zeros(s_shape, dtype=dt_t)
                u3 = cp.zeros(s_shape, dtype=dt_t)
                v1 = cp.zeros(s_shape, dtype=dt_t)
                v2 = cp.zeros(s_shape, dtype=dt_t)
                v3 = cp.zeros(s_shape, dtype=dt_t)
                r1_acc = cp.zeros(s_shape, dtype=dt_t)
                r2_acc = cp.zeros(s_shape, dtype=dt_t)
                r3_acc = cp.zeros(s_shape, dtype=dt_t)
                if need_v_sync:
                    v1_prev = cp.zeros(s_shape, dtype=dt_t)
                    v2_prev = cp.zeros(s_shape, dtype=dt_t)
                    v3_prev = cp.zeros(s_shape, dtype=dt_t)
                    sv1 = cp.zeros(s_shape, dtype=dt_t)
                    sv2 = cp.zeros(s_shape, dtype=dt_t)
                    sv3 = cp.zeros(s_shape, dtype=dt_t)
                else:
                    v1_prev = v2_prev = v3_prev = sv1 = sv2 = sv3 = None
            else:
                u1 = u2 = u3 = v1 = v2 = v3 = r1_acc = r2_acc = r3_acc = None
                v1_prev = v2_prev = v3_prev = sv1 = sv2 = sv3 = None

            if m.Ny_f > 0:
                p = cp.zeros(f_shape, dtype=dt_t)
                if initial_p is not None:
                    p_phys = _expand_initial_p_3d(m, initial_p)
                    inv_p_f64 = (
                        m.inv_sqrt_wy_p[:, None, None]
                        * m.inv_sqrt_wz[None, :, None]
                        * m.inv_sqrt_wx[None, None, :]
                    )
                    p.set(np.ascontiguousarray((p_phys / inv_p_f64).astype(dt_t)))
                w = cp.zeros(f_shape, dtype=dt_t)
                rp_acc = cp.zeros(f_shape, dtype=dt_t)
                p_int = cp.zeros(f_shape, dtype=dt_t) if need_p_int else None
            else:
                p = w = rp_acc = p_int = None

            d_iface_buf = cp.zeros((m.n_ifaces, m.Nz, m.Nx), dtype=dt_t) if m.n_ifaces > 0 else None
            ring_rows = _ring_rows(n_samples, ncomp, n_sensors, dt_t.itemsize)
            d_ring = (
                cp.zeros((ring_rows, n_sensors * ncomp), dtype=dt_t)
                if n_sensors > 0
                else cp.zeros((1, 1), dtype=dt_t)
            )
            d_energy_ring = cp.zeros((ring_rows, 2), dtype=np.float64)
            d_step = cp.zeros((1,), dtype=np.int32)
            d_row = cp.zeros((1,), dtype=np.int32)
            d_sample_idx = cp.zeros((1,), dtype=np.int32)

            s_mode = 2 if self._has_s_nondiag else 0
            f_mode = 2 if self._has_f_nondiag else 0

            def _emit_cd2_step(step_offset: int, dt_v_val: float) -> None:
                if m.Ny_s > 0:
                    self._launch_8color_solid(
                        u1, u2, u3, v1, v2, v3, r1_acc, r2_acc, r3_acc, s_mode
                    )
                if m.Ny_f > 0:
                    self._launch_8color_fluid(p, w, rp_acc, f_mode)
                if m.Ny_s > 0:
                    self._k_cd2_s(
                        s_grid_1d,
                        (_NODAL_THREADS,),
                        (
                            u1,
                            u2,
                            u3,
                            v1,
                            v2,
                            v3,
                            _null_or_arr(v1_prev),
                            _null_or_arr(v2_prev),
                            _null_or_arr(v3_prev),
                            r1_acc,
                            r2_acc,
                            r3_acc,
                            _null_or_arr(p),
                            _null_or_arr(d_iface_buf),
                            self._d_inv_wx,
                            self._d_inv_wz,
                            self._d_inv_wy_s,
                            self._d_free_ux,
                            self._d_free_uy,
                            self._d_free_uz,
                            self._d_gx_node,
                            self._d_gz_node,
                            self._d_s_gy_node,
                            self._d_s_iface_frow,
                            self._d_s_iface_slot,
                            self._d_s_iface_c,
                            _null_or_arr(self._d_load_u1),
                            _null_or_arr(self._d_load_u2),
                            _null_or_arr(self._d_load_u3),
                            d_src,
                            d_step,
                            np.int32(step_offset),
                            np.int32(src_stride),
                            np.int32(m.Nx),
                            np.int32(m.Nz),
                            np.int32(m.Ny_s),
                            sc(dt),
                            sc(dt_v_val),
                            sc(m.alpha_sp),
                        ),
                    )
                if m.Ny_f > 0:
                    self._k_cd2_f(
                        f_grid_1d,
                        (_NODAL_THREADS,),
                        (
                            p,
                            w,
                            _null_or_arr(p_int),
                            rp_acc,
                            _null_or_arr(d_iface_buf),
                            self._d_inv_wx,
                            self._d_inv_wz,
                            self._d_inv_wy_p,
                            self._d_free_p,
                            self._d_gx_node,
                            self._d_gz_node,
                            self._d_f_gy_node,
                            self._d_rad_y,
                            self._d_rad_l,
                            self._d_rad_r,
                            self._d_rad_bk,
                            self._d_rad_fr,
                            self._d_f_iface_slot,
                            self._d_f_iface_c,
                            _null_or_arr(self._d_load_p0),
                            _null_or_arr(self._d_load_dp),
                            d_src,
                            d_step,
                            np.int32(step_offset),
                            np.int32(src_stride),
                            np.int32(m.Nx),
                            np.int32(m.Nz),
                            np.int32(m.Ny_f),
                            sc(dt),
                            sc(dt_v_val),
                            sc(m.alpha_sp),
                        ),
                    )

            def _emit_sync_vel(is_step1: bool) -> None:
                if not need_v_sync:
                    return
                c_cur = 2.0 if is_step1 else 1.5
                c_prev = 0.0 if is_step1 else -0.5
                self._k_cd2_sync(
                    s_grid_1d,
                    (_NODAL_THREADS,),
                    (
                        v1,
                        v2,
                        v3,
                        v1_prev,
                        v2_prev,
                        v3_prev,
                        sv1,
                        sv2,
                        sv3,
                        np.uint64(s_total),
                        sc(c_cur),
                        sc(c_prev),
                    ),
                )

            sample_cursor = 0
            ring_fill = 0

            def _flush_ring() -> None:
                nonlocal sample_cursor, ring_fill
                if ring_fill == 0:
                    return
                if n_sensors > 0:
                    h_chunk = cp.asnumpy(d_ring[:ring_fill])
                    if ncomp == 1:
                        histories[0][sample_cursor : sample_cursor + ring_fill] = h_chunk
                    else:
                        h3 = h_chunk.reshape(ring_fill, n_sensors, 3)
                        for c_i in range(3):
                            histories[c_i][sample_cursor : sample_cursor + ring_fill] = h3[
                                :, :, c_i
                            ]
                if do_energy:
                    fluid_energy[sample_cursor : sample_cursor + ring_fill] = cp.asnumpy(
                        d_energy_ring[:ring_fill]
                    )
                sample_cursor += ring_fill
                ring_fill = 0
                d_row.fill(0)

            # Initial t = 0 sample + VTK
            self._emit_sample_and_energy(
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
                row_offset=0,
                record_energy=do_energy,
            )
            self._k_bump(
                (1,),
                (1,),
                (np.uint64(0), np.int32(0), d_row, np.int32(1), d_sample_idx, np.int32(1)),
            )
            ring_fill = 1
            _flush_ring()
            g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
            self._emit_vtk_snapshot(cp, vtk_writer, 0, dt, g0, u1, u2, u3, v1, v2, v3, p)

            save_every_use = max(1, int(save_every))
            rep = report_every if report_every is not None else max(1, n_steps // 10)
            cp.cuda.get_current_stream().synchronize()
            t_loop = pytime.perf_counter()

            # Execute the first `min(n_steps, max(1, stride))` steps directly so step 0 uses dt/2
            # and every subsequent stride-aligned graph launch has uniform dt_v = dt and step >= 2.
            n_pre = min(n_steps, max(1, stride))
            step = 0
            next_rep = rep

            def _check_report() -> None:
                nonlocal next_rep
                if step >= next_rep or step == n_steps:
                    while next_rep <= step:
                        next_rep += rep
                    _flush_ring()
                    for arr in (u1, u2, u3, v1, v2, v3, p, w, p_int):
                        if arr is not None and not bool(cp.isfinite(arr).all()):
                            raise FloatingPointError(
                                f"Non-finite 3D CUDA central_diff state at step {step}/{n_steps}"
                            )
                    if log_func is not None:
                        elapsed = pytime.perf_counter() - t_loop
                        eta = elapsed / step * (n_steps - step)
                        log_func(
                            f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps}  "
                            f"elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                        )

            for _ in range(n_pre):
                _emit_cd2_step(0, 0.5 * dt if step == 0 else dt)
                self._k_bump(
                    (1,),
                    (1,),
                    (d_step, np.int32(1), np.uint64(0), np.int32(0), np.uint64(0), np.int32(0)),
                )
                step += 1
                if step % stride == 0:
                    if m.observable == "velocity":
                        _emit_sync_vel(step == 1)
                        vs1, vs2, vs3 = sv1, sv2, sv3
                    else:
                        vs1, vs2, vs3 = v1, v2, v3
                    self._emit_sample_and_energy(
                        u1=u1,
                        u2=u2,
                        u3=u3,
                        v1=vs1,
                        v2=vs2,
                        v3=vs3,
                        p=p,
                        p_int=p_int,
                        d_ring=d_ring,
                        d_energy_ring=d_energy_ring,
                        d_row=d_row,
                        d_sample_idx=d_sample_idx,
                        d_pres_g=d_pres_g,
                        d_pres_I=d_pres_I,
                        row_offset=0,
                        record_energy=do_energy,
                    )
                    self._k_bump(
                        (1,),
                        (1,),
                        (np.uint64(0), np.int32(0), d_row, np.int32(1), d_sample_idx, np.int32(1)),
                    )
                    ring_fill += 1
                    if ring_fill == ring_rows:
                        _flush_ring()
                if vtk_writer is not None and (step % save_every_use == 0 or step == n_steps):
                    _emit_sync_vel(step == 1)
                    gk_step = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
                    self._emit_vtk_snapshot(
                        cp, vtk_writer, step, dt, gk_step, u1, u2, u3, sv1, sv2, sv3, p
                    )
                _check_report()

            # Capture steady-state `stride`-step CD2 CUDA Graph for all remaining steps (step >= 2)
            stride_graph = None
            self.used_cuda_graphs = False
            can_graph = (
                self.cuda_graphs_requested
                and (n_steps - step) >= stride
                and (vtk_writer is None or save_every_use % stride == 0)
            )
            if can_graph:
                s_c = _count_8color_launches(self._s_y_counts, m.nx, m.nz) if m.Ny_s > 0 else 0
                f_c = _count_8color_launches(self._f_y_counts, m.nx, m.nz) if m.Ny_f > 0 else 0
                cd_nodes = (s_c + 1 if m.Ny_s > 0 else 0) + (f_c + 1 if m.Ny_f > 0 else 0)

                def _emit_cd_graph() -> None:
                    for off_s in range(stride):
                        _emit_cd2_step(off_s, dt)
                    if m.observable == "velocity":
                        _emit_sync_vel(False)
                        vs1, vs2, vs3 = sv1, sv2, sv3
                    else:
                        vs1, vs2, vs3 = v1, v2, v3
                    self._emit_sample_and_energy(
                        u1=u1,
                        u2=u2,
                        u3=u3,
                        v1=vs1,
                        v2=vs2,
                        v3=vs3,
                        p=p,
                        p_int=p_int,
                        d_ring=d_ring,
                        d_energy_ring=d_energy_ring,
                        d_row=d_row,
                        d_sample_idx=d_sample_idx,
                        d_pres_g=d_pres_g,
                        d_pres_I=d_pres_I,
                        row_offset=0,
                        record_energy=do_energy,
                    )
                    self._k_bump(
                        (1,),
                        (1,),
                        (
                            d_step,
                            np.int32(stride),
                            d_row,
                            np.int32(1),
                            d_sample_idx,
                            np.int32(1),
                        ),
                    )

                stride_graph = self._capture_graph(cp, stride * cd_nodes + 5, _emit_cd_graph)

            while step < n_steps:
                if stride_graph is not None and (n_steps - step) >= stride:
                    stride_graph.launch()
                    step += stride
                    ring_fill += 1
                    if ring_fill == ring_rows:
                        _flush_ring()
                    if vtk_writer is not None and (step % save_every_use == 0 or step == n_steps):
                        _emit_sync_vel(False)
                        gk_step = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
                        self._emit_vtk_snapshot(
                            cp, vtk_writer, step, dt, gk_step, u1, u2, u3, sv1, sv2, sv3, p
                        )
                else:
                    _emit_cd2_step(0, dt)
                    self._k_bump(
                        (1,),
                        (1,),
                        (d_step, np.int32(1), np.uint64(0), np.int32(0), np.uint64(0), np.int32(0)),
                    )
                    step += 1
                    if step % stride == 0:
                        if m.observable == "velocity":
                            _emit_sync_vel(step == 1)
                            vs1, vs2, vs3 = sv1, sv2, sv3
                        else:
                            vs1, vs2, vs3 = v1, v2, v3
                        self._emit_sample_and_energy(
                            u1=u1,
                            u2=u2,
                            u3=u3,
                            v1=vs1,
                            v2=vs2,
                            v3=vs3,
                            p=p,
                            p_int=p_int,
                            d_ring=d_ring,
                            d_energy_ring=d_energy_ring,
                            d_row=d_row,
                            d_sample_idx=d_sample_idx,
                            d_pres_g=d_pres_g,
                            d_pres_I=d_pres_I,
                            row_offset=0,
                            record_energy=do_energy,
                        )
                        self._k_bump(
                            (1,),
                            (1,),
                            (
                                np.uint64(0),
                                np.int32(0),
                                d_row,
                                np.int32(1),
                                d_sample_idx,
                                np.int32(1),
                            ),
                        )
                        ring_fill += 1
                        if ring_fill == ring_rows:
                            _flush_ring()
                    if vtk_writer is not None and (step % save_every_use == 0 or step == n_steps):
                        _emit_sync_vel(step == 1)
                        gk_step = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
                        self._emit_vtk_snapshot(
                            cp, vtk_writer, step, dt, gk_step, u1, u2, u3, sv1, sv2, sv3, p
                        )
                _check_report()

            _flush_ring()
            cp.cuda.get_current_stream().synchronize()
            loop_seconds = pytime.perf_counter() - t_loop

        return times, histories, fluid_energy, loop_seconds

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
        import cupy as cp

        from wavesimfem.lts import precompute_lts_source_tables

        m = self.model
        p_ratio = int(partition.p)
        dt_f = float(dt_c) / p_ratio
        dt_t = self.dtype
        sc = self._scalar
        c_st = (0.0, 0.5, 0.5, 1.0)

        src_coarse, src_fine, pres_g_steps, pres_I_steps = precompute_lts_source_tables(
            m.cfg, dt_c, n_coarse, p_ratio, m.field_layout
        )
        src_stride = int(src_coarse.shape[2])
        n_samples = n_coarse // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt_c)
        ncomp = 1 if m.observable == "pressure" else 3
        n_sensors = self._n_sensors
        do_energy = bool(record_energy and m.Ny_f > 0)
        need_p_int = bool(m.Ny_f > 0 and (m.observable == "particle_velocity" or do_energy))
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        with (
            cp.cuda.Device(self.device_id),
            _synced_stream(cp.cuda.Stream.null if stream is None else stream),
        ):
            self._refresh_const_regions(cp)
            d_src_c = cp.asarray(np.ascontiguousarray(src_coarse, dtype=dt_t))
            d_src_f = cp.asarray(
                np.ascontiguousarray(
                    src_fine.reshape(n_coarse * p_ratio, 4, src_stride), dtype=dt_t
                )
            )
            d_pres_g = (
                cp.asarray(np.ascontiguousarray(pres_g_steps[::stride], dtype=dt_t))
                if pres_g_steps is not None
                else None
            )
            d_pres_I = (
                cp.asarray(np.ascontiguousarray(pres_I_steps[::stride], dtype=dt_t))
                if pres_I_steps is not None
                else None
            )

            # Build filtered 2-color fluid cell lists for each coarse stage and for fine ranges
            def _y_colors_for_ranges(ranges: list[tuple[int, int]]) -> tuple[list[Any], list[int]]:
                lists: list[list[int]] = [[], []]
                deg = m.degree
                for sl in m.fluid_slabs:
                    for e_loc, ey in enumerate(range(sl.cell_row_start, sl.cell_row_end)):
                        yb = int(m.f_cell_node_base[ey])
                        if any(yb < hi and (yb + deg) >= lo for lo, hi in ranges):
                            lists[e_loc & 1].append(ey)
                return (
                    [cp.asarray(np.asarray(lst, dtype=np.int32)) for lst in lists],
                    [len(lst) for lst in lists],
                )

            coarse_y_colors = [
                _y_colors_for_ranges([cut.coarse_stage_range(s_i) for cut in partition.cuts])
                for s_i in range(4)
            ]
            fine_y_colors = _y_colors_for_ranges(list(partition.fine_fluid_ranges))

            s_shape = (m.Ny_s, m.Nz, m.Nx)
            f_shape = (m.Ny_f, m.Nz, m.Nx)
            nzx = m.Nz * m.Nx
            s_total = m.Ny_s * nzx
            s_grid_1d = ((s_total + _NODAL_THREADS - 1) // _NODAL_THREADS,)
            col_grid_1d = ((nzx + _NODAL_THREADS - 1) // _NODAL_THREADS,)

            u1 = cp.zeros(s_shape, dtype=dt_t)
            u2 = cp.zeros(s_shape, dtype=dt_t)
            u3 = cp.zeros(s_shape, dtype=dt_t)
            v1 = cp.zeros(s_shape, dtype=dt_t)
            v2 = cp.zeros(s_shape, dtype=dt_t)
            v3 = cp.zeros(s_shape, dtype=dt_t)
            u1_a, u2_a, u3_a = (
                cp.zeros(s_shape, dtype=dt_t),
                cp.zeros(s_shape, dtype=dt_t),
                cp.zeros(s_shape, dtype=dt_t),
            )
            v1_a, v2_a, v3_a = (
                cp.zeros(s_shape, dtype=dt_t),
                cp.zeros(s_shape, dtype=dt_t),
                cp.zeros(s_shape, dtype=dt_t),
            )
            u1_b, u2_b, u3_b = (
                cp.zeros(s_shape, dtype=dt_t),
                cp.zeros(s_shape, dtype=dt_t),
                cp.zeros(s_shape, dtype=dt_t),
            )
            v1_b, v2_b, v3_b = (
                cp.zeros(s_shape, dtype=dt_t),
                cp.zeros(s_shape, dtype=dt_t),
                cp.zeros(s_shape, dtype=dt_t),
            )
            acc_u1, acc_u2, acc_u3 = (
                cp.zeros(s_shape, dtype=dt_t),
                cp.zeros(s_shape, dtype=dt_t),
                cp.zeros(s_shape, dtype=dt_t),
            )
            acc_v1, acc_v2, acc_v3 = (
                cp.zeros(s_shape, dtype=dt_t),
                cp.zeros(s_shape, dtype=dt_t),
                cp.zeros(s_shape, dtype=dt_t),
            )
            r1_acc, r2_acc, r3_acc = (
                cp.zeros(s_shape, dtype=dt_t),
                cp.zeros(s_shape, dtype=dt_t),
                cp.zeros(s_shape, dtype=dt_t),
            )

            p = cp.zeros(f_shape, dtype=dt_t)
            w = cp.zeros(f_shape, dtype=dt_t)
            p_int = cp.zeros(f_shape, dtype=dt_t) if need_p_int else None
            p_a, w_a = cp.zeros(f_shape, dtype=dt_t), cp.zeros(f_shape, dtype=dt_t)
            p_b, w_b = cp.zeros(f_shape, dtype=dt_t), cp.zeros(f_shape, dtype=dt_t)
            acc_p, acc_w = cp.zeros(f_shape, dtype=dt_t), cp.zeros(f_shape, dtype=dt_t)
            acc_I = cp.zeros(f_shape, dtype=dt_t) if need_p_int else None
            rp_acc = cp.zeros(f_shape, dtype=dt_t)

            d_iface_buf = cp.zeros((m.n_ifaces, m.Nz, m.Nx), dtype=dt_t) if m.n_ifaces > 0 else None
            n_cuts = len(partition.cuts)
            d_col_y0 = [cp.zeros((2, m.Nz, m.Nx), dtype=dt_t) for _ in range(n_cuts)]
            d_col_y1 = [cp.zeros((2, m.Nz, m.Nx), dtype=dt_t) for _ in range(n_cuts)]
            d_col_k = [cp.zeros((4, 2, m.Nz, m.Nx), dtype=dt_t) for _ in range(n_cuts)]
            d_col_c = [cp.zeros((3, 2, m.Nz, m.Nx), dtype=dt_t) for _ in range(n_cuts)]

            ring_rows = _ring_rows(n_samples, ncomp, n_sensors, dt_t.itemsize)
            d_ring = (
                cp.zeros((ring_rows, n_sensors * ncomp), dtype=dt_t)
                if n_sensors > 0
                else cp.zeros((1, 1), dtype=dt_t)
            )
            d_energy_ring = cp.zeros((ring_rows, 2), dtype=np.float64)
            d_step = cp.zeros((1,), dtype=np.int32)
            d_step_f = cp.zeros((1,), dtype=np.int32)
            d_row = cp.zeros((1,), dtype=np.int32)
            d_sample_idx = cp.zeros((1,), dtype=np.int32)

            s_mode = 2 if self._has_s_nondiag else 0
            f_mode = 2 if self._has_f_nondiag else 0

            def _emit_macro_step(step_offset: int) -> None:
                # 1. Save y^n on each collar plane
                for ci, cut in enumerate(partition.cuts):
                    self._k_lts_collar(
                        col_grid_1d,
                        (_NODAL_THREADS,),
                        (
                            p,
                            w,
                            np.uint64(0),
                            np.uint64(0),
                            acc_p,
                            acc_w,
                            d_col_y0[ci],
                            d_col_y1[ci],
                            d_col_k[ci],
                            d_col_c[ci],
                            np.uint64(nzx),
                            np.int32(cut.collar_row),
                            np.int32(0),
                            np.int32(0),
                            sc(0.0),
                            sc(dt_f),
                        ),
                    )
                # 2. Four coarse RK4 stages on shrinking H U C slabs
                for s_i in range(4):
                    if s_i == 0:
                        pin, win, pout, wout = p, w, p_a, w_a
                    elif s_i == 1:
                        pin, win, pout, wout = p_a, w_a, p_b, w_b
                    elif s_i == 2:
                        pin, win, pout, wout = p_b, w_b, p_a, w_a
                    else:
                        pin, win, pout, wout = p_a, w_a, None, None
                    rp_acc.fill(0)
                    yl_c, yc_c = coarse_y_colors[s_i]
                    self._launch_8color_fluid(pin, win, rp_acc, f_mode, y_lists=yl_c, y_counts=yc_c)
                    for ci, cut in enumerate(partition.cuts):
                        r_lo, r_hi = cut.coarse_stage_range(s_i)
                        tot_r = (r_hi - r_lo) * nzx
                        grid_r = ((tot_r + _NODAL_THREADS - 1) // _NODAL_THREADS,)
                        self._k_rk4_f_rng(
                            grid_r,
                            (_NODAL_THREADS,),
                            (
                                p,
                                w,
                                _null_or_arr(p_int),
                                pin,
                                win,
                                rp_acc,
                                _null_or_arr(pout),
                                _null_or_arr(wout),
                                acc_p,
                                acc_w,
                                _null_or_arr(acc_I),
                                np.uint64(0),
                                self._d_inv_wx,
                                self._d_inv_wz,
                                self._d_inv_wy_p,
                                self._d_free_p,
                                self._d_gx_node,
                                self._d_gz_node,
                                self._d_f_gy_node,
                                self._d_rad_y,
                                self._d_rad_l,
                                self._d_rad_r,
                                self._d_rad_bk,
                                self._d_rad_fr,
                                self._d_f_iface_slot,
                                self._d_f_iface_c,
                                _null_or_arr(self._d_load_p0),
                                _null_or_arr(self._d_load_dp),
                                d_src_c,
                                d_step,
                                np.int32(1),
                                np.int32(step_offset),
                                np.int32(s_i),
                                np.int32(src_stride),
                                np.int32(m.Nx),
                                np.int32(m.Nz),
                                np.int32(r_lo),
                                np.int32(r_hi),
                                np.int32(cut.collar_row),
                                d_col_k[ci],
                                sc(dt_c),
                                sc(m.alpha_sp),
                            ),
                        )
                # 3. Save y^{n+1}|_{dC}, restore y^n|_{dC}, compute cubic collar derivative
                for ci, cut in enumerate(partition.cuts):
                    self._k_lts_collar(
                        col_grid_1d,
                        (_NODAL_THREADS,),
                        (
                            p,
                            w,
                            np.uint64(0),
                            np.uint64(0),
                            acc_p,
                            acc_w,
                            d_col_y0[ci],
                            d_col_y1[ci],
                            d_col_k[ci],
                            d_col_c[ci],
                            np.uint64(nzx),
                            np.int32(cut.collar_row),
                            np.int32(1),
                            np.int32(0),
                            sc(0.0),
                            sc(dt_f),
                        ),
                    )
                # 4. p_ratio fine RK4 sub-steps on solid + fine fluid ranges + collar polynomial
                yl_f, yc_f = fine_y_colors
                for sub_m in range(p_ratio):
                    f_off = step_offset * p_ratio + sub_m
                    for s_i in range(4):
                        if s_i == 0:
                            su_in = (u1, u2, u3, v1, v2, v3)
                            su_out = (u1_a, u2_a, u3_a, v1_a, v2_a, v3_a)
                            pin, win, pout, wout = p, w, p_a, w_a
                        elif s_i == 1:
                            su_in = (u1_a, u2_a, u3_a, v1_a, v2_a, v3_a)
                            su_out = (u1_b, u2_b, u3_b, v1_b, v2_b, v3_b)
                            pin, win, pout, wout = p_a, w_a, p_b, w_b
                        elif s_i == 2:
                            su_in = (u1_b, u2_b, u3_b, v1_b, v2_b, v3_b)
                            su_out = (u1_a, u2_a, u3_a, v1_a, v2_a, v3_a)
                            pin, win, pout, wout = p_b, w_b, p_a, w_a
                        else:
                            su_in = (u1_a, u2_a, u3_a, v1_a, v2_a, v3_a)
                            su_out = (None, None, None, None, None, None)
                            pin, win, pout, wout = p_a, w_a, None, None

                        self._launch_8color_solid(
                            su_in[0],
                            su_in[1],
                            su_in[2],
                            su_in[3],
                            su_in[4],
                            su_in[5],
                            r1_acc,
                            r2_acc,
                            r3_acc,
                            s_mode,
                        )
                        rp_acc.fill(0)
                        self._launch_8color_fluid(
                            pin, win, rp_acc, f_mode, y_lists=yl_f, y_counts=yc_f
                        )
                        self._k_rk4_s(
                            s_grid_1d,
                            (_NODAL_THREADS,),
                            (
                                u1,
                                u2,
                                u3,
                                v1,
                                v2,
                                v3,
                                su_in[3],
                                su_in[4],
                                su_in[5],
                                r1_acc,
                                r2_acc,
                                r3_acc,
                                _null_or_arr(su_out[0]),
                                _null_or_arr(su_out[1]),
                                _null_or_arr(su_out[2]),
                                _null_or_arr(su_out[3]),
                                _null_or_arr(su_out[4]),
                                _null_or_arr(su_out[5]),
                                acc_u1,
                                acc_u2,
                                acc_u3,
                                acc_v1,
                                acc_v2,
                                acc_v3,
                                pin,
                                _null_or_arr(d_iface_buf),
                                self._d_inv_wx,
                                self._d_inv_wz,
                                self._d_inv_wy_s,
                                self._d_free_ux,
                                self._d_free_uy,
                                self._d_free_uz,
                                self._d_gx_node,
                                self._d_gz_node,
                                self._d_s_gy_node,
                                self._d_s_iface_frow,
                                self._d_s_iface_slot,
                                self._d_s_iface_c,
                                _null_or_arr(self._d_load_u1),
                                _null_or_arr(self._d_load_u2),
                                _null_or_arr(self._d_load_u3),
                                d_src_f,
                                d_step_f,
                                np.int32(f_off),
                                np.int32(s_i),
                                np.int32(src_stride),
                                np.int32(m.Nx),
                                np.int32(m.Nz),
                                np.int32(m.Ny_s),
                                sc(dt_f),
                                sc(m.alpha_sp),
                            ),
                        )
                        for f_lo, f_hi in partition.fine_fluid_ranges:
                            tot_f = (f_hi - f_lo) * nzx
                            grid_f = ((tot_f + _NODAL_THREADS - 1) // _NODAL_THREADS,)
                            self._k_rk4_f_rng(
                                grid_f,
                                (_NODAL_THREADS,),
                                (
                                    p,
                                    w,
                                    _null_or_arr(p_int),
                                    pin,
                                    win,
                                    rp_acc,
                                    _null_or_arr(pout),
                                    _null_or_arr(wout),
                                    acc_p,
                                    acc_w,
                                    _null_or_arr(acc_I),
                                    _null_or_arr(d_iface_buf),
                                    self._d_inv_wx,
                                    self._d_inv_wz,
                                    self._d_inv_wy_p,
                                    self._d_free_p,
                                    self._d_gx_node,
                                    self._d_gz_node,
                                    self._d_f_gy_node,
                                    self._d_rad_y,
                                    self._d_rad_l,
                                    self._d_rad_r,
                                    self._d_rad_bk,
                                    self._d_rad_fr,
                                    self._d_f_iface_slot,
                                    self._d_f_iface_c,
                                    _null_or_arr(self._d_load_p0),
                                    _null_or_arr(self._d_load_dp),
                                    d_src_f,
                                    d_step_f,
                                    np.int32(1),
                                    np.int32(f_off),
                                    np.int32(s_i),
                                    np.int32(src_stride),
                                    np.int32(m.Nx),
                                    np.int32(m.Nz),
                                    np.int32(f_lo),
                                    np.int32(f_hi),
                                    np.int32(-1),
                                    np.uint64(0),
                                    sc(dt_f),
                                    sc(m.alpha_sp),
                                ),
                            )
                        sf_val = (sub_m + c_st[s_i]) / p_ratio
                        for ci, cut in enumerate(partition.cuts):
                            self._k_lts_collar(
                                col_grid_1d,
                                (_NODAL_THREADS,),
                                (
                                    p,
                                    w,
                                    _null_or_arr(pout),
                                    _null_or_arr(wout),
                                    acc_p,
                                    acc_w,
                                    d_col_y0[ci],
                                    d_col_y1[ci],
                                    d_col_k[ci],
                                    d_col_c[ci],
                                    np.uint64(nzx),
                                    np.int32(cut.collar_row),
                                    np.int32(2),
                                    np.int32(s_i),
                                    sc(sf_val),
                                    sc(dt_f),
                                ),
                            )
                # 5. Restore exact y^{n+1}|_{dC} on every collar plane
                for ci, cut in enumerate(partition.cuts):
                    self._k_lts_collar(
                        col_grid_1d,
                        (_NODAL_THREADS,),
                        (
                            p,
                            w,
                            np.uint64(0),
                            np.uint64(0),
                            acc_p,
                            acc_w,
                            d_col_y0[ci],
                            d_col_y1[ci],
                            d_col_k[ci],
                            d_col_c[ci],
                            np.uint64(nzx),
                            np.int32(cut.collar_row),
                            np.int32(3),
                            np.int32(0),
                            sc(0.0),
                            sc(dt_f),
                        ),
                    )

            sample_cursor = 0
            ring_fill = 0

            def _flush_ring() -> None:
                nonlocal sample_cursor, ring_fill
                if ring_fill == 0:
                    return
                if n_sensors > 0:
                    h_chunk = cp.asnumpy(d_ring[:ring_fill])
                    if ncomp == 1:
                        histories[0][sample_cursor : sample_cursor + ring_fill] = h_chunk
                    else:
                        h3 = h_chunk.reshape(ring_fill, n_sensors, 3)
                        for c_i in range(3):
                            histories[c_i][sample_cursor : sample_cursor + ring_fill] = h3[
                                :, :, c_i
                            ]
                if record_energy:
                    fluid_energy[sample_cursor : sample_cursor + ring_fill] = cp.asnumpy(
                        d_energy_ring[:ring_fill]
                    )
                sample_cursor += ring_fill
                ring_fill = 0
                d_row.fill(0)

            # Initial t = 0 sample + VTK
            self._emit_sample_and_energy(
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
                row_offset=0,
                record_energy=record_energy,
            )
            self._k_bump(
                (1,),
                (1,),
                (np.uint64(0), np.int32(0), d_row, np.int32(1), d_sample_idx, np.int32(1)),
            )
            ring_fill = 1
            _flush_ring()
            g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
            self._emit_vtk_snapshot(cp, vtk_writer, 0, dt_c, g0, u1, u2, u3, v1, v2, v3, p)

            save_every_use = max(1, int(save_every))
            rep = report_every if report_every is not None else max(1, n_coarse // 10)
            stride_graph = None
            self.used_cuda_graphs = False
            can_graph = (
                self.cuda_graphs_requested
                and n_coarse >= stride
                and (vtk_writer is None or save_every_use % stride == 0)
            )
            if can_graph:
                # Warm up CuPy's fill elementwise kernel before stream capture
                rp_acc.fill(0)
                s_c = _count_8color_launches(self._s_y_counts, m.nx, m.nz)
                coarse_c = sum(_count_8color_launches(yc, m.nx, m.nz) for _, yc in coarse_y_colors)
                fine_c = _count_8color_launches(fine_y_colors[1], m.nx, m.nz)
                macro_nodes = (
                    3 * n_cuts
                    + coarse_c
                    + 4 * (1 + n_cuts)
                    + p_ratio
                    * 4
                    * (s_c + 1 + fine_c + 1 + len(partition.fine_fluid_ranges) + n_cuts)
                )

                def _emit_lts_graph() -> None:
                    for off_s in range(stride):
                        _emit_macro_step(off_s)
                    self._emit_sample_and_energy(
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
                        row_offset=0,
                        record_energy=record_energy,
                    )
                    self._k_bump(
                        (1,),
                        (1,),
                        (
                            d_step,
                            np.int32(stride),
                            d_row,
                            np.int32(1),
                            d_sample_idx,
                            np.int32(1),
                        ),
                    )
                    self._k_bump(
                        (1,),
                        (1,),
                        (
                            d_step_f,
                            np.int32(stride * p_ratio),
                            np.uint64(0),
                            np.int32(0),
                            np.uint64(0),
                            np.int32(0),
                        ),
                    )

                stride_graph = self._capture_graph(cp, stride * macro_nodes + 5, _emit_lts_graph)

            cp.cuda.get_current_stream().synchronize()
            t_loop = pytime.perf_counter()

            step = 0
            next_rep = rep
            while step < n_coarse:
                if stride_graph is not None and (n_coarse - step) >= stride:
                    stride_graph.launch()
                    step += stride
                    ring_fill += 1
                    if ring_fill == ring_rows:
                        _flush_ring()
                    if vtk_writer is not None and (step % save_every_use == 0 or step == n_coarse):
                        gk_step = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
                        self._emit_vtk_snapshot(
                            cp, vtk_writer, step, dt_c, gk_step, u1, u2, u3, v1, v2, v3, p
                        )
                else:
                    _emit_macro_step(0)
                    self._k_bump(
                        (1,),
                        (1,),
                        (d_step, np.int32(1), np.uint64(0), np.int32(0), np.uint64(0), np.int32(0)),
                    )
                    self._k_bump(
                        (1,),
                        (1,),
                        (
                            d_step_f,
                            np.int32(p_ratio),
                            np.uint64(0),
                            np.int32(0),
                            np.uint64(0),
                            np.int32(0),
                        ),
                    )
                    step += 1
                    if step % stride == 0:
                        self._emit_sample_and_energy(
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
                            row_offset=0,
                            record_energy=record_energy,
                        )
                        self._k_bump(
                            (1,),
                            (1,),
                            (
                                np.uint64(0),
                                np.int32(0),
                                d_row,
                                np.int32(1),
                                d_sample_idx,
                                np.int32(1),
                            ),
                        )
                        ring_fill += 1
                        if ring_fill == ring_rows:
                            _flush_ring()
                    if vtk_writer is not None and (step % save_every_use == 0 or step == n_coarse):
                        gk_step = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
                        self._emit_vtk_snapshot(
                            cp, vtk_writer, step, dt_c, gk_step, u1, u2, u3, v1, v2, v3, p
                        )

                if step >= next_rep or step == n_coarse:
                    while next_rep <= step:
                        next_rep += rep
                    _flush_ring()
                    for arr in (u1, u2, u3, v1, v2, v3, p, w, p_int):
                        if arr is not None and not bool(cp.isfinite(arr).all()):
                            raise FloatingPointError(
                                f"Non-finite 3D CUDA slab LTS state at step {step}/{n_coarse}"
                            )
                    if log_func is not None:
                        elapsed = pytime.perf_counter() - t_loop
                        eta = elapsed / step * (n_coarse - step)
                        log_func(
                            f"  [{100.0 * step / n_coarse:5.1f}%]  step {step}/{n_coarse} "
                            f"(LTS p={p_ratio})  elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                        )

            _flush_ring()
            cp.cuda.get_current_stream().synchronize()
            loop_seconds = pytime.perf_counter() - t_loop

        return times, histories, fluid_energy, loop_seconds
