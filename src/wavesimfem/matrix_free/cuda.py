"""Single-run CuPy CUDA executor with CUDA Graphs for the matrix-free explicit engine."""

from __future__ import annotations

import contextlib
import time as pytime
from collections.abc import Callable
from typing import Any

import numpy as np

from wavesimfem import storage as _storage
from wavesimfem.device import DeviceInfo
from wavesimfem.matrix_free.cpu import _expand_initial_p
from wavesimfem.matrix_free.model import (
    StructuredWaveModel,
    _apply_fluid_phys_op,
    _normalize_precision,
    _precompute_source_table,
)
from wavesimfem.numerics import rkl2_coefficients, rkl2_stage_count
from wavesimfem.reporting import warn
from wavesimfem.storage import HISTORY_CHUNK_BYTES, HistoryStore

_DEFAULT_HISTORY_CHUNK_BYTES = HISTORY_CHUNK_BYTES


def _effective_chunk_bytes() -> int:
    return (
        HISTORY_CHUNK_BYTES
        if HISTORY_CHUNK_BYTES != _DEFAULT_HISTORY_CHUNK_BYTES
        else _storage.HISTORY_CHUNK_BYTES
    )


__all__ = ["MatrixFreeCUDAExecutor"]


# ---------------------------------------------------------------------------
# Fused CUDA + CUDA-Graph Matrix-Free Executor
# ---------------------------------------------------------------------------
def _null_or_arr(arr: Any) -> Any:
    """Return CuPy array or 64-bit NULL pointer scalar (never Python ``None``)."""
    return arr if arr is not None else np.uint64(0)


@contextlib.contextmanager
def _synced_stream(stream: Any) -> Any:
    """Enter a CUDA stream and always synchronize before exiting (even on error)."""
    with stream:
        try:
            yield stream
        finally:
            stream.synchronize()


def _to_device_checked(
    cp: Any,
    arr: np.ndarray | None,
    target: Any,
    precision: str,
    *,
    label: str = "Matrix-free",
) -> Any:
    """Validate finiteness on host after casting, then upload contiguously to GPU."""
    if arr is None:
        return None
    host = np.ascontiguousarray(arr, dtype=target)
    if np.issubdtype(host.dtype, np.floating) and not np.isfinite(host).all():
        raise ValueError(
            f"{label} device array exceeds requested floating-point precision ({precision})"
        )
    return cp.asarray(host)


def _compile_executor_modules(
    degree: int,
    dtype_name: str,
    device_id: int,
    ny_s: int,
    ny_f: int,
    tile_thin_s: bool,
    tile_thin_f: bool,
    mod_kwargs: dict[str, Any],
) -> tuple[Any, Any, Any]:
    """Compile solid/fluid CUDA modules, reusing a single module when tile modes match."""
    from wavesimfem.matrix_free.kernels import compile_cuda_module

    if ny_s > 0 and ny_f > 0 and tile_thin_s != tile_thin_f:
        mod_s = compile_cuda_module(
            degree, dtype_name, device_id, tile_thin=tile_thin_s, **mod_kwargs
        )
        mod_f = compile_cuda_module(
            degree, dtype_name, device_id, tile_thin=tile_thin_f, **mod_kwargs
        )
        return mod_f, mod_s, mod_f
    active_thin = tile_thin_s if ny_s > 0 else tile_thin_f
    mod = compile_cuda_module(degree, dtype_name, device_id, tile_thin=active_thin, **mod_kwargs)
    return mod, mod, mod


class MatrixFreeCUDAExecutor:
    """Fused shared-memory CUDA matrix-free RK4 executor with CUDA Graph capture."""

    def __init__(
        self,
        model: StructuredWaveModel,
        device_info: DeviceInfo,
        precision: str = "double",
        *,
        cuda_graphs: bool = True,
        tile_thin: bool | tuple[bool, bool] | None = None,
    ) -> None:
        import cupy as cp

        from wavesimfem.matrix_free.kernels import (
            BLOCK_THREADS,
            block_threads,
            compile_sem_gll_module,
            sem_gll_block_size,
            tile_dims,
        )

        self.model = model
        self.device_info = device_info
        self.device_id = (
            int(device_info.device.split(":", 1)[1]) if ":" in device_info.device else 0
        )
        prec = _normalize_precision(precision)
        self.dtype = np.dtype(np.float32 if prec == "single" else np.float64)
        self.precision = prec
        self.engine_name = "matrix_free_cuda"
        self.cuda_graphs_requested = bool(cuda_graphs)
        self.used_cuda_graphs = False
        self._is_gll = model.quadrature == "gll"
        self._block_2d = (BLOCK_THREADS,)
        self._block_1d = (256,)
        self._sm_count = int(
            cp.cuda.runtime.getDeviceProperties(self.device_id)["multiProcessorCount"]
        )
        self._scalar = np.float32 if self.dtype == np.dtype(np.float32) else np.float64
        has_sp_coeff = bool(model.alpha_sp > 0.0 or model.beta_sp > 0.0)
        has_s_visco = bool(model.Ny_s > 0 and np.any(model.s_cell_has_visco))
        has_s_gx = bool(model.Ny_s > 0 and has_sp_coeff and np.any(model.col_has_gx))
        has_s_gy = bool(model.Ny_s > 0 and has_sp_coeff and np.any(model.s_cell_has_gy))
        has_s_beta_sp = bool(
            model.Ny_s > 0
            and model.beta_sp > 0.0
            and (np.any(model.col_has_gx) or np.any(model.s_cell_has_gy))
        )
        has_s_mono = bool(
            model.Ny_s > 0
            and (
                np.any(model.s_cell_D[:, 2] != 0.0)
                or np.any(model.s_cell_D[:, 4] != 0.0)
                or np.any(model.s_cell_Dv[:, 2] != 0.0)
                or np.any(model.s_cell_Dv[:, 4] != 0.0)
            )
        )
        has_f_dir = bool(model.Ny_f > 0 and np.any(model.free_p_mask == 0))
        has_f_rad = bool(
            model.Ny_f > 0
            and (
                np.any(model.rad_horiz != 0.0)
                or np.any(model.rad_left != 0.0)
                or np.any(model.rad_right != 0.0)
            )
        )
        has_f_beta_sp = bool(
            model.Ny_f > 0
            and model.beta_sp > 0.0
            and (np.any(model.col_has_gx) or np.any(model.f_cell_has_gy))
        )
        self._s_has_nondiag_damp = bool(has_s_visco or has_s_beta_sp)
        self._f_has_nondiag_damp = bool(has_f_beta_sp)

        if self._is_gll:
            self._tile_thin_s = False
            self._tile_thin_f = False
            self._sem_kc, self._sem_blk = sem_gll_block_size(model.degree)
            self._mod_kwargs = {
                "has_s_visco": has_s_visco,
                "has_s_mono": has_s_mono,
                "has_s_beta_sp": has_s_beta_sp,
                "has_f_dir": has_f_dir,
                "has_f_rad": has_f_rad,
                "has_f_beta_sp": has_f_beta_sp,
                "has_iface": bool(model.n_ifaces > 0),
            }
            self._mod = compile_sem_gll_module(
                model.degree,
                self.dtype.name,
                self.device_id,
                **self._mod_kwargs,
            )
            self._mod_s = self._mod
            self._mod_f = self._mod
            self._k_sem_solid_op = self._mod.get_function("sem_gll_solid_op")
            self._k_sem_fluid_op = self._mod.get_function("sem_gll_fluid_op")
            self._k_sem_rk4_solid = self._mod.get_function("sem_gll_rk4_solid_update")
            self._k_sem_rk4_fluid = self._mod.get_function("sem_gll_rk4_fluid_update")
            self._k_sem_cd2_solid = self._mod.get_function("sem_gll_cd2_solid_update")
            self._k_sem_cd2_fluid = self._mod.get_function("sem_gll_cd2_fluid_update")
            self._k_sem_wave_solid = self._mod.get_function("sem_gll_wave_rk4_solid_update")
            self._k_sem_wave_fluid = self._mod.get_function("sem_gll_wave_rk4_fluid_update")
            self._k_sem_rkl2_solid = self._mod.get_function("sem_gll_rkl2_solid_stage")
            self._k_sem_rkl2_fluid = self._mod.get_function("sem_gll_rkl2_fluid_stage")
            self._k_sem_fin_solid = self._mod.get_function("sem_gll_scaled_finish_solid")
            self._k_sem_fin_fluid = self._mod.get_function("sem_gll_scaled_finish_fluid")
            self._k_sem_energy = self._mod.get_function("sem_gll_fluid_energy_kernel")
            self._k_collar_save = self._mod.get_function("fluid_collar_save_y0")
            self._k_collar_prep = self._mod.get_function("fluid_collar_prepare")
            self._k_collar_poly = self._mod.get_function("fluid_collar_poly_step")
            self._k_collar_rest = self._mod.get_function("fluid_collar_restore")
            self._k_sample = self._mod.get_function("sample_sensors_kernel")
            self._k_sample_vel = self._mod.get_function("sample_velocity_blend_kernel")
            self._k_bump_all = self._mod.get_function("bump_counters_kernel")
            self._k_zero_e = self._mod.get_function("zero_energy_row_kernel")
        else:

            def _auto_tile_thin(ny_nodes: int, ny_cells: int) -> bool:
                if ny_nodes <= 0 or ny_cells <= 0:
                    return False
                bx0, by0 = tile_dims(model.degree, tile_thin=False)
                std_blocks = ((model.Nx + bx0 - 1) // bx0) * ((ny_nodes + by0 - 1) // by0)
                return bool(std_blocks < self._sm_count)

            if tile_thin is None:
                self._tile_thin_s = _auto_tile_thin(model.Ny_s, model.ny_s_cells)
                self._tile_thin_f = _auto_tile_thin(model.Ny_f, model.ny_f_cells)
            elif isinstance(tile_thin, tuple):
                self._tile_thin_s = bool(tile_thin[0])
                self._tile_thin_f = bool(tile_thin[1])
            else:
                self._tile_thin_s = bool(tile_thin)
                self._tile_thin_f = bool(tile_thin)

            self._tile_bx_s, self._tile_by_s = tile_dims(model.degree, tile_thin=self._tile_thin_s)
            self._tile_bx_f, self._tile_by_f = tile_dims(model.degree, tile_thin=self._tile_thin_f)
            self._block_s = (block_threads(tile_thin=self._tile_thin_s),)
            self._block_f = (block_threads(tile_thin=self._tile_thin_f),)

            mod_kwargs = {
                "has_s_visco": has_s_visco,
                "has_s_gx": has_s_gx,
                "has_s_gy": has_s_gy,
                "has_s_mono": has_s_mono,
                "has_f_dir": has_f_dir,
                "has_f_rad": has_f_rad,
                "has_iface": bool(model.n_ifaces > 0),
            }
            self._mod_kwargs = mod_kwargs
            self._mod, self._mod_s, self._mod_f = _compile_executor_modules(
                model.degree,
                self.dtype.name,
                self.device_id,
                model.Ny_s,
                model.Ny_f,
                self._tile_thin_s,
                self._tile_thin_f,
                mod_kwargs,
            )

            self._k_solid = self._mod_s.get_function("solid_rk4_stage")
            self._k_fluid = self._mod_f.get_function("fluid_rk4_stage")
            self._k_collar_save = self._mod_f.get_function("fluid_collar_save_y0")
            self._k_collar_prep = self._mod_f.get_function("fluid_collar_prepare")
            self._k_collar_poly = self._mod_f.get_function("fluid_collar_poly_step")
            self._k_collar_rest = self._mod_f.get_function("fluid_collar_restore")
            self._k_solid_cd2 = self._mod_s.get_function("solid_cd2_step")
            self._k_fluid_cd2 = self._mod_f.get_function("fluid_cd2_step")
            self._k_solid_mv = self._mod_s.get_function("solid_scaled_matvec")
            self._k_fluid_mv = self._mod_f.get_function("fluid_scaled_matvec")
            self._k_rkl2_axpby = self._mod.get_function("rkl2_axpby_kernel")
            self._k_wave_solid_exact = self._mod_s.get_function("wave_rk4_solid_update_exact")
            self._k_wave_fluid_exact = self._mod_f.get_function("wave_rk4_fluid_update_exact")
            self._k_sample = self._mod.get_function("sample_sensors_kernel")
            self._k_sample_vel = self._mod.get_function("sample_velocity_blend_kernel")
            self._k_energy = self._mod.get_function("fluid_energy_cells_kernel")
            self._k_bump_all = self._mod.get_function("bump_counters_kernel")
            self._k_zero_e = self._mod.get_function("zero_energy_row_kernel")

        with self.device_context():
            self._upload_static(cp)

    def device_context(self) -> Any:
        import cupy as cp

        return cp.cuda.Device(self.device_id)

    def _to_dev(self, cp: Any, arr: np.ndarray | None, dtype: Any | None = None) -> Any:
        return _to_device_checked(
            cp, arr, self.dtype if dtype is None else dtype, self.precision, label="Matrix-free"
        )

    def _upload_static(self, cp: Any) -> None:
        from wavesimfem.materials import _gll_1d

        m = self.model
        dt = self.dtype
        self._d_inv_sqrt_wx = self._to_dev(cp, m.inv_sqrt_wx, dt)
        self._d_inv_sqrt_wy_s = self._to_dev(cp, m.inv_sqrt_wy_s, dt) if m.Ny_s > 0 else None
        self._d_inv_sqrt_wy_p = self._to_dev(cp, m.inv_sqrt_wy_p, dt) if m.Ny_f > 0 else None

        if self._is_gll:
            self._d_gx_node = self._to_dev(cp, m.gx_node, dt)
            self._d_s_gy_node = self._to_dev(cp, m.s_gy_node, dt) if m.Ny_s > 0 else None
            self._d_f_gy_node = self._to_dev(cp, m.f_gy_node, dt) if m.Ny_f > 0 else None
        else:
            self._d_col_has_gx = self._to_dev(cp, m.col_has_gx, np.int8)
            self._d_sx_m = self._to_dev(cp, m.sx_m, dt)
            self._d_sx_k = self._to_dev(cp, m.sx_k, dt)
            self._d_sx_g = self._to_dev(cp, m.sx_g, dt)

        def _compact_load_pair(
            a: np.ndarray | None, b: np.ndarray | None
        ) -> tuple[Any, Any, int, int]:
            nz_mask: np.ndarray | None = None
            for arr in (a, b):
                if arr is not None:
                    row_nz = np.any(arr != 0.0, axis=1)
                    nz_mask = row_nz if nz_mask is None else (nz_mask | row_nz)
            if nz_mask is None or not np.any(nz_mask):
                return None, None, 0, -1
            nz_rows = np.flatnonzero(nz_mask)
            lo, hi = int(nz_rows[0]), int(nz_rows[-1])
            da = self._to_dev(cp, a[lo : hi + 1, :], dt) if a is not None else None
            db = self._to_dev(cp, b[lo : hi + 1, :], dt) if b is not None else None
            return da, db, lo, hi

        def _build_ey_by_cy(slabs: list[Any]) -> tuple[list[Any], list[int]]:
            even: list[int] = []
            odd: list[int] = []
            for slab in slabs:
                c0, c1 = slab.cell_row_start, slab.cell_row_end
                for ey in range(c0, c1):
                    if ((ey - c0) & 1) == 0:
                        even.append(ey)
                    else:
                        odd.append(ey)
            arrs = [
                self._to_dev(cp, np.asarray(even, dtype=np.int32), np.int32) if even else None,
                self._to_dev(cp, np.asarray(odd, dtype=np.int32), np.int32) if odd else None,
            ]
            return arrs, [len(even), len(odd)]

        # Solid static arrays
        if m.Ny_s > 0:
            self._d_s_cell_node_base = self._to_dev(cp, m.s_cell_node_base, np.int32)
            self._d_s_cell_hy = self._to_dev(cp, m.s_cell_hy, dt)
            self._d_s_cell_D = self._to_dev(cp, m.s_cell_D, dt)
            self._d_s_cell_Dv = self._to_dev(cp, m.s_cell_Dv, dt)
            self._d_s_cell_has_visco = self._to_dev(cp, m.s_cell_has_visco, np.int8)
            self._d_s_iface_frow = self._to_dev(cp, m.s_iface_fluid_row, np.int32)
            self._d_s_iface_slot = self._to_dev(cp, m.s_iface_slot, np.int32)
            self._d_s_iface_sign = self._to_dev(cp, m.s_iface_sign, dt)
            (
                self._d_load_u1,
                self._d_load_u2,
                self._s_load_row_lo,
                self._s_load_row_hi,
            ) = _compact_load_pair(m.load_u1, m.load_u2)
            if self._is_gll:
                self._d_s_ey_by_cy, self._s_ny_by_cy = _build_ey_by_cy(m.solid_slabs)
                s_scale = np.zeros(m.Ny_s, dtype=np.float64)
                for _, s_r, f_r, sign in m.interfaces:
                    s_scale[s_r] = sign * m.inv_sqrt_wy_s[s_r] * m.inv_sqrt_wy_p[f_r]
                self._d_s_iface_scale = self._to_dev(cp, s_scale, dt)
            else:
                self._d_s_cell_lo = self._to_dev(cp, m.s_cell_lo, np.int32)
                self._d_s_cell_hi = self._to_dev(cp, m.s_cell_hi, np.int32)
                self._d_s_cell_rho = self._to_dev(cp, m.s_cell_rho, dt)
                self._d_s_cell_has_gy = self._to_dev(cp, m.s_cell_has_gy, np.int8)
                self._d_s_sy_m = self._to_dev(cp, m.s_sy_m, dt)
                self._d_s_sy_k = self._to_dev(cp, m.s_sy_k, dt)
                self._d_s_sy_g = self._to_dev(cp, m.s_sy_g, dt)
                self._grid_s = (
                    (m.Nx + self._tile_bx_s - 1) // self._tile_bx_s,
                    (m.Ny_s + self._tile_by_s - 1) // self._tile_by_s,
                )

        # Fluid static arrays
        if m.Ny_f > 0:
            self._d_free_p = self._to_dev(cp, m.free_p_mask, np.int8)
            self._d_f_cell_node_base = self._to_dev(cp, m.f_cell_node_base, np.int32)
            self._d_f_cell_hy = self._to_dev(cp, m.f_cell_hy, dt)
            self._d_f_cell_inv_K = self._to_dev(cp, m.f_cell_inv_K, dt)
            self._d_f_cell_inv_rho = self._to_dev(cp, m.f_cell_inv_rho, dt)
            self._d_f_iface_slot = self._to_dev(cp, m.f_iface_slot, np.int32)
            self._d_f_iface_sign = self._to_dev(cp, m.f_iface_sign, dt)
            f_iface_srow = np.full(m.Ny_f, -1, dtype=np.int32)
            for _, s_r, f_r, _ in m.interfaces:
                f_iface_srow[f_r] = s_r
            self._d_f_iface_srow = self._to_dev(cp, f_iface_srow, np.int32)
            (
                self._d_load_p0,
                self._d_load_dp,
                self._f_load_row_lo,
                self._f_load_row_hi,
            ) = _compact_load_pair(m.load_p0, m.load_dp)
            self._d_pres_field = self._to_dev(cp, m.pres_field, dt)
            if self._is_gll:
                self._d_f_ey_by_cy, self._f_ny_by_cy = _build_ey_by_cy(m.fluid_slabs)
                f_scale = np.zeros(m.Ny_f, dtype=np.float64)
                for _, s_r, f_r, sign in m.interfaces:
                    f_scale[f_r] = sign * m.inv_sqrt_wy_p[f_r] * m.inv_sqrt_wy_s[s_r]
                self._d_f_iface_scale = self._to_dev(cp, f_scale, dt)
                _, gll_w, _ = _gll_1d(m.degree)
                p1 = m.degree + 1
                rad_h_diag = m.rad_horiz * (m.inv_sqrt_wy_p**2)
                rl_node = np.zeros(m.Ny_f, dtype=np.float64)
                rr_node = np.zeros(m.Ny_f, dtype=np.float64)
                for ey in range(m.ny_f_cells):
                    yb = int(m.f_cell_node_base[ey])
                    if m.rad_left[ey] != 0.0:
                        rl_node[yb : yb + p1] += m.rad_left[ey] * m.f_cell_hy[ey] * gll_w
                    if m.rad_right[ey] != 0.0:
                        rr_node[yb : yb + p1] += m.rad_right[ey] * m.f_cell_hy[ey] * gll_w
                rad_l_diag = rl_node * ((m.inv_sqrt_wy_p * m.inv_sqrt_wx[0]) ** 2)
                rad_r_diag = rr_node * ((m.inv_sqrt_wy_p * m.inv_sqrt_wx[-1]) ** 2)
                self._d_rad_horiz_diag = self._to_dev(cp, rad_h_diag, dt)
                self._d_rad_left_diag = self._to_dev(cp, rad_l_diag, dt)
                self._d_rad_right_diag = self._to_dev(cp, rad_r_diag, dt)
            else:
                self._d_f_cell_lo = self._to_dev(cp, m.f_cell_lo, np.int32)
                self._d_f_cell_hi = self._to_dev(cp, m.f_cell_hi, np.int32)
                self._d_f_cell_has_gy = self._to_dev(cp, m.f_cell_has_gy, np.int8)
                self._d_f_sy_m = self._to_dev(cp, m.f_sy_m, dt)
                self._d_f_sy_k = self._to_dev(cp, m.f_sy_k, dt)
                self._d_rad_horiz = self._to_dev(cp, m.rad_horiz, dt)
                self._d_rad_left = self._to_dev(cp, m.rad_left, dt)
                self._d_rad_right = self._to_dev(cp, m.rad_right, dt)
                self._grid_f = (
                    (m.Nx + self._tile_bx_f - 1) // self._tile_bx_f,
                    (m.Ny_f + self._tile_by_f - 1) // self._tile_by_f,
                )

        # Sensors
        n_s = len(m.sensor_x)
        if n_s > 0:
            self._d_sens_xbase = self._to_dev(cp, m.sens_xbase, np.int32)
            self._d_sens_ybase = self._to_dev(cp, m.sens_ybase, np.int32)
            self._d_sens_wx = self._to_dev(cp, m.sens_wx, dt)
            self._d_sens_wy = self._to_dev(cp, m.sens_wy, dt)
            self._d_sens_dwx = self._to_dev(cp, m.sens_dwx, dt)
            self._d_sens_dwy = self._to_dev(cp, m.sens_dwy, dt)
            self._d_sens_pres_val = self._to_dev(cp, m.sens_pres_val, dt)
            self._d_sens_pres_gx = self._to_dev(cp, m.sens_pres_grad_x, dt)
            self._d_sens_pres_gy = self._to_dev(cp, m.sens_pres_grad_y, dt)
        # Ensure all H2D copies complete before non-blocking execution streams read them
        cp.cuda.get_current_stream().synchronize()

    def _gll_fluid_ey_for_range(self, cp: Any, r_lo: int, r_hi: int) -> tuple[list[Any], list[int]]:
        """Precompute 2-color y-cell lists for fluid cells overlapping ``[r_lo, r_hi)``."""
        m = self.model
        deg = m.degree
        even: list[int] = []
        odd: list[int] = []
        for slab in m.fluid_slabs:
            c0, c1 = slab.cell_row_start, slab.cell_row_end
            for ey in range(c0, c1):
                yb = int(m.f_cell_node_base[ey])
                if yb + deg >= r_lo and yb < r_hi:
                    if ((ey - c0) & 1) == 0:
                        even.append(ey)
                    else:
                        odd.append(ey)
        arrs = [
            self._to_dev(cp, np.asarray(even, dtype=np.int32), np.int32) if even else None,
            self._to_dev(cp, np.asarray(odd, dtype=np.int32), np.int32) if odd else None,
        ]
        return arrs, [len(even), len(odd)]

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
        m = self.model
        sc = self._scalar
        kc, blk = self._sem_kc, self._sem_blk
        for cy in (0, 1):
            n_y_c = self._s_ny_by_cy[cy]
            if n_y_c <= 0:
                continue
            d_ey = self._d_s_ey_by_cy[cy]
            for cx in (0, 1):
                n_x_c = (m.nx - cx + 1) // 2
                if n_x_c <= 0:
                    continue
                n_cells_c = n_x_c * n_y_c
                grid = ((n_cells_c + kc - 1) // kc,)
                self._k_sem_solid_op(
                    grid,
                    (blk,),
                    (
                        _null_or_arr(U1_in),
                        _null_or_arr(U2_in),
                        _null_or_arr(V1_in),
                        _null_or_arr(V2_in),
                        R1_acc,
                        R2_acc,
                        np.int32(mode),
                        np.int32(cx),
                        np.int32(n_x_c),
                        np.int32(n_y_c),
                        d_ey,
                        np.int32(m.Nx),
                        sc(m.hx),
                        sc(m.beta_sp),
                        self._d_inv_sqrt_wx,
                        self._d_inv_sqrt_wy_s,
                        self._d_gx_node,
                        self._d_s_gy_node,
                        self._d_s_cell_node_base,
                        self._d_s_cell_hy,
                        self._d_s_cell_D,
                        self._d_s_cell_Dv,
                        self._d_s_cell_has_visco,
                    ),
                )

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
        m = self.model
        sc = self._scalar
        kc, blk = self._sem_kc, self._sem_blk
        r_hi_use = m.Ny_f if r_hi is None else int(r_hi)
        d_ey_arrs, ny_counts = (
            ey_spec if ey_spec is not None else (self._d_f_ey_by_cy, self._f_ny_by_cy)
        )
        for cy in (0, 1):
            n_y_c = ny_counts[cy]
            if n_y_c <= 0:
                continue
            d_ey = d_ey_arrs[cy]
            for cx in (0, 1):
                n_x_c = (m.nx - cx + 1) // 2
                if n_x_c <= 0:
                    continue
                n_cells_c = n_x_c * n_y_c
                grid = ((n_cells_c + kc - 1) // kc,)
                self._k_sem_fluid_op(
                    grid,
                    (blk,),
                    (
                        _null_or_arr(P_in),
                        _null_or_arr(W_in),
                        R_acc,
                        np.int32(mode),
                        np.int32(cx),
                        np.int32(n_x_c),
                        np.int32(n_y_c),
                        d_ey,
                        np.int32(r_lo),
                        np.int32(r_hi_use),
                        np.int32(m.Nx),
                        sc(m.hx),
                        sc(m.beta_sp),
                        self._d_inv_sqrt_wx,
                        self._d_inv_sqrt_wy_p,
                        self._d_free_p,
                        self._d_gx_node,
                        self._d_f_gy_node,
                        self._d_f_cell_node_base,
                        self._d_f_cell_hy,
                        self._d_f_cell_inv_rho,
                    ),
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
        m = self.model
        sc = self._scalar
        args = (
            P,
            P_int,
            self._d_inv_sqrt_wx,
            self._d_inv_sqrt_wy_p,
            _null_or_arr(self._d_pres_field),
            _null_or_arr(d_pres_g_hist),
            _null_or_arr(d_pres_I_hist),
            self._d_f_cell_node_base,
            self._d_f_cell_hy,
            self._d_f_cell_inv_K,
            self._d_f_cell_inv_rho,
            d_energy_ring,
            d_row,
            d_sample_idx,
            np.int32(row_offset),
            np.int32(m.Nx),
            np.int32(m.nx),
            np.int32(m.ny_f_cells),
            sc(m.hx),
        )
        if self._is_gll:
            total_cells = m.nx * m.ny_f_cells
            if total_cells > 0:
                grid = ((total_cells + self._sem_kc - 1) // self._sem_kc,)
                self._k_sem_energy(grid, (self._sem_blk,), args)
        else:
            energy_grid = ((m.nx + 31) // 32, (m.ny_f_cells + 7) // 8)
            self._k_energy(energy_grid, self._block_2d, args)

    def _scaled_solid_matvec(self, x_flat: Any, *, mode: int) -> Any:
        import cupy as cp

        m = self.model
        n = m.Ny_s * m.Nx
        x1 = cp.ascontiguousarray(x_flat[:n], dtype=self.dtype)
        x2 = cp.ascontiguousarray(x_flat[n:], dtype=self.dtype)
        y1 = cp.empty(n, dtype=self.dtype)
        y2 = cp.empty(n, dtype=self.dtype)
        sc = self._scalar
        if self._is_gll:
            r1 = cp.zeros(n, dtype=self.dtype)
            r2 = cp.zeros(n, dtype=self.dtype)
            if mode == 0:
                self._launch_gll_solid_op(x1, x2, None, None, r1, r2, mode=0)
            elif self._s_has_nondiag_damp:
                self._launch_gll_solid_op(None, None, x1, x2, r1, r2, mode=1)
            self._k_sem_fin_solid(
                ((n + 255) // 256,),
                self._block_1d,
                (
                    x1,
                    x2,
                    r1,
                    r2,
                    y1,
                    y2,
                    np.int32(mode),
                    np.int32(m.Nx),
                    np.int32(m.Ny_s),
                    sc(m.alpha_sp),
                    self._d_inv_sqrt_wx,
                    self._d_inv_sqrt_wy_s,
                    self._d_gx_node,
                    self._d_s_gy_node,
                ),
            )
            return cp.concatenate([y1, y2])
        self._k_solid_mv(
            self._grid_s,
            self._block_s,
            (
                x1,
                x2,
                y1,
                y2,
                np.int32(mode),
                np.int32(m.Nx),
                np.int32(m.Ny_s),
                np.int32(m.nx),
                sc(m.hx),
                sc(m.alpha_sp),
                sc(m.beta_sp),
                self._d_inv_sqrt_wx,
                self._d_inv_sqrt_wy_s,
                self._d_s_cell_lo,
                self._d_s_cell_hi,
                self._d_s_cell_node_base,
                self._d_s_cell_hy,
                self._d_s_cell_rho,
                self._d_s_cell_D,
                self._d_s_cell_Dv,
                self._d_s_cell_has_visco,
                self._d_s_cell_has_gy,
                self._d_s_sy_m,
                self._d_s_sy_k,
                self._d_s_sy_g,
                self._d_col_has_gx,
                self._d_sx_m,
                self._d_sx_k,
                self._d_sx_g,
            ),
        )
        return cp.concatenate([y1, y2])

    def _scaled_fluid_matvec(self, x_flat: Any, *, mode: int) -> Any:
        import cupy as cp

        m = self.model
        n = m.Ny_f * m.Nx
        x = cp.ascontiguousarray(x_flat, dtype=self.dtype)
        y = cp.empty(n, dtype=self.dtype)
        sc = self._scalar
        if self._is_gll:
            rp = cp.zeros(n, dtype=self.dtype)
            if mode == 0:
                self._launch_gll_fluid_op(x, None, rp, mode=0)
            elif self._f_has_nondiag_damp:
                self._launch_gll_fluid_op(None, x, rp, mode=1)
            self._k_sem_fin_fluid(
                ((n + 255) // 256,),
                self._block_1d,
                (
                    x,
                    rp,
                    y,
                    np.int32(mode),
                    np.int32(m.Nx),
                    np.int32(m.Ny_f),
                    sc(m.alpha_sp),
                    self._d_inv_sqrt_wx,
                    self._d_inv_sqrt_wy_p,
                    self._d_free_p,
                    self._d_gx_node,
                    self._d_f_gy_node,
                    self._d_rad_horiz_diag,
                    self._d_rad_left_diag,
                    self._d_rad_right_diag,
                ),
            )
            return y
        self._k_fluid_mv(
            self._grid_f,
            self._block_f,
            (
                x,
                y,
                np.int32(mode),
                np.int32(m.Nx),
                np.int32(m.Ny_f),
                np.int32(m.nx),
                sc(m.hx),
                sc(m.alpha_sp),
                sc(m.beta_sp),
                self._d_inv_sqrt_wx,
                self._d_inv_sqrt_wy_p,
                self._d_free_p,
                self._d_f_cell_lo,
                self._d_f_cell_hi,
                self._d_f_cell_node_base,
                self._d_f_cell_hy,
                self._d_f_cell_inv_K,
                self._d_f_cell_inv_rho,
                self._d_f_cell_has_gy,
                self._d_f_sy_m,
                self._d_f_sy_k,
                self._d_col_has_gx,
                self._d_sx_m,
                self._d_sx_k,
                self._d_rad_horiz,
                self._d_rad_left,
                self._d_rad_right,
            ),
        )
        return y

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
        if integrator == "central_diff":
            return self._run_central_diff(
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
        if integrator == "rkl2_split":
            return self._run_rkl2_split(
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
        if integrator != "rk4":
            raise ValueError(
                f"Unknown integrator {integrator!r}; choose 'rk4', 'central_diff', or 'rkl2_split'"
            )
        import cupy as cp

        m = self.model
        self.used_cuda_graphs = False
        dt_t = self.dtype
        sc = self._scalar
        src_table_h, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=4
        )
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 2
        n_sensors = len(m.sensor_x)
        obs_mode = (
            0
            if m.observable in ("displacement", "velocity")
            else (1 if m.observable == "pressure" else 2)
        )
        do_energy = bool(record_energy and m.Ny_f > 0)
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        sample_cols = ncomp * n_sensors
        sample_bytes = max(1, sample_cols * dt_t.itemsize + (16 if do_energy else 0))
        chunk_rows = int(
            min(max(1, n_samples - 1), max(1, _effective_chunk_bytes() // sample_bytes))
        )

        with self.device_context():
            active_stream = stream if stream is not None else cp.cuda.Stream(non_blocking=True)
            with _synced_stream(active_stream):
                d_src_table = self._to_dev(cp, src_table_h, dt_t)
                src_stride_terms = int(src_table_h.shape[2])

                # Sample-indexed prescribed pressure / integral histories on device
                d_pres_g_hist = None
                d_pres_I_hist = None
                if pres_g_steps is not None and pres_I_steps is not None:
                    sample_steps = np.arange(n_samples, dtype=np.int64) * stride
                    d_pres_g_hist = self._to_dev(cp, pres_g_steps[sample_steps], dt_t)
                    d_pres_I_hist = self._to_dev(cp, pres_I_steps[sample_steps], dt_t)

                # Allocate state & RK4 stage buffers
                ns = m.Ny_s * m.Nx
                nf = m.Ny_f * m.Nx
                if m.Ny_s > 0:
                    U1, U2, V1, V2 = (cp.zeros(ns, dtype=dt_t) for _ in range(4))
                    U1_a, U2_a, V1_a, V2_a = (cp.zeros(ns, dtype=dt_t) for _ in range(4))
                    U1_b, U2_b, V1_b, V2_b = (cp.zeros(ns, dtype=dt_t) for _ in range(4))
                    acc_u1, acc_u2, acc_v1, acc_v2 = (cp.zeros(ns, dtype=dt_t) for _ in range(4))
                    R1_acc = cp.zeros(ns, dtype=dt_t) if self._is_gll else None
                    R2_acc = cp.zeros(ns, dtype=dt_t) if self._is_gll else None
                    solid_state_vecs = (U1, U2, V1, V2)
                else:
                    U1 = U2 = V1 = V2 = None
                    U1_a = U2_a = V1_a = V2_a = None
                    U1_b = U2_b = V1_b = V2_b = None
                    acc_u1 = acc_u2 = acc_v1 = acc_v2 = None
                    R1_acc = R2_acc = None
                    solid_state_vecs = ()

                need_p_int = bool(m.Ny_f > 0 and (m.observable == "particle_velocity" or do_energy))
                P_init_dev = None
                if m.Ny_f > 0:
                    P, W = (cp.zeros(nf, dtype=dt_t) for _ in range(2))
                    if initial_p is not None:
                        p_phys = _expand_initial_p(m, initial_p)
                        p_scaled = p_phys / (m.inv_sqrt_wy_p[:, None] * m.inv_sqrt_wx[None, :])
                        P_init_dev = self._to_dev(cp, p_scaled.ravel(), dt_t)
                        P[:] = P_init_dev
                    P_a, W_a = (cp.zeros(nf, dtype=dt_t) for _ in range(2))
                    P_b, W_b = (cp.zeros(nf, dtype=dt_t) for _ in range(2))
                    acc_p, acc_w = (cp.zeros(nf, dtype=dt_t) for _ in range(2))
                    Rp_acc = cp.zeros(nf, dtype=dt_t) if self._is_gll else None
                    if need_p_int:
                        P_int = cp.zeros(nf, dtype=dt_t)
                        acc_I = cp.zeros(nf, dtype=dt_t)
                        fluid_state_vecs = (P, W, P_int)
                    else:
                        P_int = None
                        acc_I = None
                        fluid_state_vecs = (P, W)
                else:
                    P = W = P_int = P_a = W_a = P_b = W_b = acc_p = acc_w = acc_I = None
                    Rp_acc = None
                    fluid_state_vecs = ()

                d_au2_iface = cp.zeros(m.n_ifaces * m.Nx, dtype=dt_t) if m.n_ifaces > 0 else None
                d_ring = cp.zeros((chunk_rows, max(1, sample_cols)), dtype=dt_t)
                d_energy_ring = cp.zeros((chunk_rows, 2), dtype=cp.float64) if do_energy else None

                d_step = cp.zeros(1, dtype=cp.int32)
                d_row = cp.zeros(1, dtype=cp.int32)
                d_sample_idx = cp.zeros(1, dtype=cp.int32)

                # Helper closures emitting the exact kernel sequence onto active_stream
                def _launch_bump(step_d: int, row_d: int, sidx_d: int) -> None:
                    self._k_bump_all(
                        (1,),
                        (1,),
                        (
                            d_step if step_d else np.uint64(0),
                            np.int32(step_d),
                            d_row if row_d else np.uint64(0),
                            np.int32(row_d),
                            d_sample_idx if sidx_d else np.uint64(0),
                            np.int32(sidx_d),
                        ),
                    )

                def _launch_zero_energy(row_offset: int, count: int) -> None:
                    zgrid = ((count + 127) // 128,)
                    self._k_zero_e(
                        zgrid,
                        (128,),
                        (d_energy_ring, d_row, np.int32(row_offset), np.int32(count)),
                    )

                def _launch_stage(stage_idx: int, step_offset: int = 0) -> None:
                    if stage_idx == 0:
                        su_in = (U1, U2, V1, V2)
                        su_out = (U1_a, U2_a, V1_a, V2_a)
                        fp_in = (P, W)
                        fp_out = (P_a, W_a)
                    elif stage_idx == 1:
                        su_in = (U1_a, U2_a, V1_a, V2_a)
                        su_out = (U1_b, U2_b, V1_b, V2_b)
                        fp_in = (P_a, W_a)
                        fp_out = (P_b, W_b)
                    elif stage_idx == 2:
                        su_in = (U1_b, U2_b, V1_b, V2_b)
                        su_out = (U1_a, U2_a, V1_a, V2_a)
                        fp_in = (P_b, W_b)
                        fp_out = (P_a, W_a)
                    else:
                        su_in = (U1_a, U2_a, V1_a, V2_a)
                        su_out = (None, None, None, None)
                        fp_in = (P_a, W_a)
                        fp_out = (None, None)

                    if m.Ny_s > 0:
                        if self._is_gll:
                            s_mode = 2 if (m.solid_has_damping and self._s_has_nondiag_damp) else 0
                            self._launch_gll_solid_op(
                                su_in[0],
                                su_in[1],
                                su_in[2] if s_mode == 2 else None,
                                su_in[3] if s_mode == 2 else None,
                                R1_acc,
                                R2_acc,
                                mode=s_mode,
                            )
                            self._k_sem_rk4_solid(
                                ((ns + 255) // 256,),
                                self._block_1d,
                                (
                                    U1,
                                    U2,
                                    V1,
                                    V2,
                                    su_in[0],
                                    su_in[1],
                                    su_in[2],
                                    su_in[3],
                                    _null_or_arr(su_out[0]),
                                    _null_or_arr(su_out[1]),
                                    _null_or_arr(su_out[2]),
                                    _null_or_arr(su_out[3]),
                                    acc_u1,
                                    acc_u2,
                                    acc_v1,
                                    acc_v2,
                                    R1_acc,
                                    R2_acc,
                                    _null_or_arr(fp_in[0]),
                                    _null_or_arr(d_au2_iface),
                                    _null_or_arr(self._d_load_u1),
                                    _null_or_arr(self._d_load_u2),
                                    np.int32(self._s_load_row_lo),
                                    np.int32(self._s_load_row_hi),
                                    d_src_table,
                                    d_step,
                                    np.int32(step_offset),
                                    np.int32(src_stride_terms),
                                    np.int32(stage_idx),
                                    sc(dt),
                                    np.int32(m.Nx),
                                    np.int32(m.Ny_s),
                                    sc(m.alpha_sp),
                                    self._d_inv_sqrt_wx,
                                    self._d_inv_sqrt_wy_s,
                                    self._d_gx_node,
                                    self._d_s_gy_node,
                                    self._d_s_iface_frow,
                                    self._d_s_iface_slot,
                                    self._d_s_iface_scale,
                                    np.int32(1 if m.solid_has_damping else 0),
                                ),
                            )
                        else:
                            self._k_solid(
                                self._grid_s,
                                self._block_s,
                                (
                                    U1,
                                    U2,
                                    V1,
                                    V2,
                                    su_in[0],
                                    su_in[1],
                                    su_in[2],
                                    su_in[3],
                                    _null_or_arr(su_out[0]),
                                    _null_or_arr(su_out[1]),
                                    _null_or_arr(su_out[2]),
                                    _null_or_arr(su_out[3]),
                                    acc_u1,
                                    acc_u2,
                                    acc_v1,
                                    acc_v2,
                                    _null_or_arr(fp_in[0]),
                                    _null_or_arr(d_au2_iface),
                                    _null_or_arr(self._d_load_u1),
                                    _null_or_arr(self._d_load_u2),
                                    np.int32(self._s_load_row_lo),
                                    np.int32(self._s_load_row_hi),
                                    d_src_table,
                                    d_step,
                                    np.int32(step_offset),
                                    np.int32(src_stride_terms),
                                    np.int32(stage_idx),
                                    sc(dt),
                                    np.int32(m.Nx),
                                    np.int32(m.Ny_s),
                                    np.int32(m.nx),
                                    sc(m.hx),
                                    sc(m.alpha_sp),
                                    sc(m.beta_sp),
                                    self._d_inv_sqrt_wx,
                                    self._d_inv_sqrt_wy_s,
                                    _null_or_arr(self._d_inv_sqrt_wy_p),
                                    self._d_s_cell_lo,
                                    self._d_s_cell_hi,
                                    self._d_s_cell_node_base,
                                    self._d_s_cell_hy,
                                    self._d_s_cell_rho,
                                    self._d_s_cell_D,
                                    self._d_s_cell_Dv,
                                    self._d_s_cell_has_visco,
                                    self._d_s_cell_has_gy,
                                    self._d_s_sy_m,
                                    self._d_s_sy_k,
                                    self._d_s_sy_g,
                                    self._d_col_has_gx,
                                    self._d_sx_m,
                                    self._d_sx_k,
                                    self._d_sx_g,
                                    self._d_s_iface_frow,
                                    self._d_s_iface_slot,
                                    self._d_s_iface_sign,
                                    np.int32(1 if m.solid_has_damping else 0),
                                ),
                            )

                    if m.Ny_f > 0:
                        if self._is_gll:
                            f_mode = 2 if (m.fluid_has_damping and self._f_has_nondiag_damp) else 0
                            self._launch_gll_fluid_op(
                                fp_in[0],
                                fp_in[1] if f_mode == 2 else None,
                                Rp_acc,
                                mode=f_mode,
                            )
                            self._k_sem_rk4_fluid(
                                ((nf + 255) // 256,),
                                self._block_1d,
                                (
                                    P,
                                    W,
                                    _null_or_arr(P_int),
                                    fp_in[0],
                                    fp_in[1],
                                    _null_or_arr(fp_out[0]),
                                    _null_or_arr(fp_out[1]),
                                    acc_p,
                                    acc_w,
                                    _null_or_arr(acc_I),
                                    Rp_acc,
                                    _null_or_arr(d_au2_iface),
                                    _null_or_arr(self._d_load_p0),
                                    _null_or_arr(self._d_load_dp),
                                    np.int32(self._f_load_row_lo),
                                    np.int32(self._f_load_row_hi),
                                    d_src_table,
                                    d_step,
                                    np.int32(step_offset),
                                    np.int32(src_stride_terms),
                                    np.int32(stage_idx),
                                    sc(dt),
                                    np.int32(m.Nx),
                                    np.int32(0),
                                    np.int32(m.Ny_f),
                                    sc(m.alpha_sp),
                                    self._d_inv_sqrt_wx,
                                    self._d_inv_sqrt_wy_p,
                                    self._d_free_p,
                                    self._d_gx_node,
                                    self._d_f_gy_node,
                                    self._d_rad_horiz_diag,
                                    self._d_rad_left_diag,
                                    self._d_rad_right_diag,
                                    self._d_f_iface_slot,
                                    self._d_f_iface_scale,
                                    np.int32(1 if m.fluid_has_damping else 0),
                                    np.uint64(0),
                                    np.int32(0),
                                    np.int32(0),
                                    np.uint64(0),
                                    np.int32(-1),
                                    np.uint64(0),
                                    np.int32(-1),
                                    sc(0.0),
                                ),
                            )
                        else:
                            self._k_fluid(
                                self._grid_f,
                                self._block_f,
                                (
                                    P,
                                    W,
                                    _null_or_arr(P_int),
                                    fp_in[0],
                                    fp_in[1],
                                    _null_or_arr(fp_out[0]),
                                    _null_or_arr(fp_out[1]),
                                    acc_p,
                                    acc_w,
                                    _null_or_arr(acc_I),
                                    _null_or_arr(d_au2_iface),
                                    _null_or_arr(self._d_load_p0),
                                    _null_or_arr(self._d_load_dp),
                                    np.int32(self._f_load_row_lo),
                                    np.int32(self._f_load_row_hi),
                                    d_src_table,
                                    d_step,
                                    np.int32(step_offset),
                                    np.int32(src_stride_terms),
                                    np.int32(stage_idx),
                                    sc(dt),
                                    np.int32(m.Nx),
                                    np.int32(m.Ny_f),
                                    np.int32(m.nx),
                                    sc(m.hx),
                                    sc(m.alpha_sp),
                                    sc(m.beta_sp),
                                    self._d_inv_sqrt_wx,
                                    self._d_inv_sqrt_wy_p,
                                    self._d_free_p,
                                    self._d_f_cell_lo,
                                    self._d_f_cell_hi,
                                    self._d_f_cell_node_base,
                                    self._d_f_cell_hy,
                                    self._d_f_cell_inv_K,
                                    self._d_f_cell_inv_rho,
                                    self._d_f_cell_has_gy,
                                    self._d_f_sy_m,
                                    self._d_f_sy_k,
                                    self._d_col_has_gx,
                                    self._d_sx_m,
                                    self._d_sx_k,
                                    self._d_rad_horiz,
                                    self._d_rad_left,
                                    self._d_rad_right,
                                    self._d_f_iface_slot,
                                    self._d_f_iface_sign,
                                    np.int32(1 if m.fluid_has_damping else 0),
                                    np.int32(0),
                                    np.int32(m.Ny_f),
                                    np.uint64(0),
                                    np.int32(0),
                                    np.int32(0),
                                    np.uint64(0),
                                    np.int32(-1),
                                    np.uint64(0),
                                    np.int32(-1),
                                    sc(0.0),
                                ),
                            )

                def _launch_one_step(step_offset: int = 0, *, bump: bool = False) -> None:
                    for s_i in range(4):
                        _launch_stage(s_i, step_offset)
                    if bump:
                        _launch_bump(1, 0, 0)

                # Sensor + energy launch helper
                if obs_mode == 0:
                    f1_sens = U1 if m.observable == "displacement" else V1
                    f2_sens = U2 if m.observable == "displacement" else V2
                    inv_wy_sens = self._d_inv_sqrt_wy_s
                    pres_hist_sens = None
                elif obs_mode == 1:
                    f1_sens = P
                    f2_sens = None
                    inv_wy_sens = self._d_inv_sqrt_wy_p
                    pres_hist_sens = d_pres_g_hist
                else:
                    f1_sens = P_int
                    f2_sens = None
                    inv_wy_sens = self._d_inv_sqrt_wy_p
                    pres_hist_sens = d_pres_I_hist

                sens_grid = ((n_sensors + 127) // 128,) if n_sensors > 0 else (1,)

                def _launch_record(
                    row_offset: int = 0,
                    *,
                    zero_energy: bool = True,
                    bump: bool = False,
                ) -> None:
                    if n_sensors > 0:
                        self._k_sample(
                            sens_grid,
                            (128,),
                            (
                                f1_sens,
                                _null_or_arr(f2_sens),
                                self._d_inv_sqrt_wx,
                                inv_wy_sens,
                                self._d_sens_xbase,
                                self._d_sens_ybase,
                                self._d_sens_wx,
                                self._d_sens_wy,
                                _null_or_arr(self._d_sens_dwx),
                                _null_or_arr(self._d_sens_dwy),
                                _null_or_arr(self._d_sens_pres_val),
                                _null_or_arr(self._d_sens_pres_gx),
                                _null_or_arr(self._d_sens_pres_gy),
                                _null_or_arr(pres_hist_sens),
                                d_ring,
                                d_row,
                                d_sample_idx,
                                np.int32(row_offset),
                                np.int32(m.Nx),
                                np.int32(n_sensors),
                                np.int32(obs_mode),
                            ),
                        )
                    if do_energy:
                        if zero_energy:
                            _launch_zero_energy(row_offset, 1)
                        self._launch_energy_eval(
                            P,
                            P_int,
                            d_pres_g_hist,
                            d_pres_I_hist,
                            d_energy_ring,
                            d_row,
                            d_sample_idx,
                            row_offset,
                        )
                    if bump:
                        _launch_bump(0, 1, 1)

                inv_s_host = (
                    (m.inv_sqrt_wy_s[:, None] * m.inv_sqrt_wx[None, :])
                    if (vtk_writer is not None and m.Ny_s > 0)
                    else None
                )
                inv_p_host = (
                    (m.inv_sqrt_wy_p[:, None] * m.inv_sqrt_wx[None, :])
                    if (vtk_writer is not None and m.Ny_f > 0)
                    else None
                )
                last_vtk_step = -1

                def _emit_vtk_gpu(step_now: int) -> None:
                    nonlocal last_vtk_step
                    if vtk_writer is None:
                        return
                    active_stream.synchronize()
                    if m.Ny_s > 0:
                        assert inv_s_host is not None
                        u1_h = cp.asnumpy(U1).reshape(m.Ny_s, m.Nx) * inv_s_host
                        u2_h = cp.asnumpy(U2).reshape(m.Ny_s, m.Nx) * inv_s_host
                        v1_h = cp.asnumpy(V1).reshape(m.Ny_s, m.Nx) * inv_s_host
                        v2_h = cp.asnumpy(V2).reshape(m.Ny_s, m.Nx) * inv_s_host
                    else:
                        u1_h = u2_h = v1_h = v2_h = None
                    if m.Ny_f > 0:
                        assert inv_p_host is not None
                        p_h = cp.asnumpy(P).reshape(m.Ny_f, m.Nx) * inv_p_host
                        if pres_g_steps is not None and m.pres_field is not None:
                            gk = float(pres_g_steps[step_now])
                            if gk != 0.0:
                                p_h = p_h + gk * m.pres_field
                    else:
                        p_h = None
                    vtk_writer.write_step(
                        step_now, step_now * dt, u1=u1_h, u2=u2_h, v1=v1_h, v2=v2_h, p=p_h
                    )
                    last_vtk_step = step_now

                # Record initial t = 0 state into row 0 (also warms up sample & energy kernels!)
                _launch_record(0, zero_energy=True, bump=True)
                active_stream.synchronize()
                if n_sensors > 0:
                    init_host = cp.asnumpy(d_ring[0, :sample_cols])
                    if ncomp == 1:
                        histories[0][0] = init_host
                    else:
                        histories[0][0] = init_host[0::2]
                        histories[1][0] = init_host[1::2]
                if do_energy:
                    fluid_energy[0] = cp.asnumpy(d_energy_ring[0])
                _emit_vtk_gpu(0)

                if n_steps == 0:
                    return times, histories, fluid_energy, 0.0

                # Warm up RK4 kernels once, then reset state cleanly before graph capture
                _launch_one_step(0, bump=True)
                active_stream.synchronize()
                for vec in (*solid_state_vecs, *fluid_state_vecs):
                    vec.fill(0)
                if P_init_dev is not None and P is not None:
                    P[:] = P_init_dev
                for r_vec in (R1_acc, R2_acc, Rp_acc):
                    if r_vec is not None:
                        r_vec.fill(0)
                d_step.fill(0)
                d_row.fill(0)
                d_sample_idx.fill(1)
                active_stream.synchronize()

                # Capture CUDA Graphs with exact capture-time step/row offsets and ONE counter bump
                sample_graph = None
                batch_graph = None
                batch_samples = 1
                total_rec_samples = n_samples - 1
                per_field_k = 5 if self._is_gll else 1
                kernels_per_step = (
                    4 * per_field_k * ((1 if m.Ny_s > 0 else 0) + (1 if m.Ny_f > 0 else 0))
                )
                if (
                    self.cuda_graphs_requested
                    and total_rec_samples > 0
                    and stride * max(1, kernels_per_step) <= 4096
                ):
                    capturing = False
                    try:
                        # Target ~256 steps per batch graph launch, bounded by chunk_rows, run length, and node cap
                        target_steps = int(getattr(self, "_rk4_graph_target_steps", 256))
                        max_batch_nodes = max(1, 4096 // max(1, stride * max(1, kernels_per_step)))
                        target_batch = max(
                            1,
                            min(
                                chunk_rows,
                                total_rec_samples,
                                target_steps // max(1, stride),
                                max_batch_nodes,
                            ),
                        )
                        active_stream.begin_capture()
                        capturing = True
                        if do_energy:
                            _launch_zero_energy(0, 1)
                        for s_off in range(stride):
                            _launch_one_step(s_off, bump=False)
                        _launch_record(0, zero_energy=False, bump=False)
                        _launch_bump(stride, 1, 1)
                        sample_graph = active_stream.end_capture()
                        capturing = False

                        if target_batch > 1:
                            batch_samples = target_batch
                            active_stream.begin_capture()
                            capturing = True
                            if do_energy:
                                _launch_zero_energy(0, batch_samples)
                            for r_off in range(batch_samples):
                                base_off = r_off * stride
                                for k in range(stride):
                                    _launch_one_step(base_off + k, bump=False)
                                _launch_record(r_off, zero_energy=False, bump=False)
                            _launch_bump(batch_samples * stride, batch_samples, batch_samples)
                            batch_graph = active_stream.end_capture()
                            capturing = False
                    except Exception as exc:
                        if capturing:
                            with contextlib.suppress(Exception):
                                active_stream.end_capture()
                        warn(
                            f"CUDA Graph capture unavailable ({exc}); "
                            "falling back to direct matrix-free CUDA kernel launches."
                        )
                        sample_graph = None
                        batch_graph = None
                        batch_samples = 1
                        self.used_cuda_graphs = False

                # Main time-marching loop
                save_every_eff = max(1, int(save_every))
                next_vtk_step = save_every_eff if vtk_writer is not None else n_steps + 1

                rep = report_every if report_every is not None else max(1, n_steps // 10)
                next_report = rep
                samples_done = 0
                pending = 0
                write_cursor = 1

                def _flush_ring() -> None:
                    nonlocal pending, write_cursor
                    if pending == 0:
                        return
                    active_stream.synchronize()
                    if n_sensors > 0:
                        vals_h = cp.asnumpy(d_ring[:pending, :sample_cols])
                        end = write_cursor + pending
                        if ncomp == 1:
                            histories[0][write_cursor:end] = vals_h
                        else:
                            histories[0][write_cursor:end] = vals_h[:, 0::2]
                            histories[1][write_cursor:end] = vals_h[:, 1::2]
                    if do_energy:
                        fluid_energy[write_cursor : write_cursor + pending] = cp.asnumpy(
                            d_energy_ring[:pending]
                        )
                    write_cursor += pending
                    pending = 0
                    d_row.fill(0)

                def _check_finite(step_now: int) -> None:
                    for vec in (*solid_state_vecs, *fluid_state_vecs):
                        if not bool(cp.isfinite(vec).all()):
                            raise FloatingPointError(
                                f"Non-finite GPU matrix-free state at step {step_now}/{n_steps}"
                            )

                t_loop = pytime.perf_counter()
                while samples_done < total_rec_samples:
                    remaining_total = total_rec_samples - samples_done
                    remaining_ring = chunk_rows - pending
                    step_base = samples_done * stride
                    steps_to_vtk = next_vtk_step - step_base
                    if (
                        batch_graph is not None
                        and remaining_total >= batch_samples
                        and remaining_ring >= batch_samples
                        and (vtk_writer is None or steps_to_vtk >= batch_samples * stride)
                    ):
                        batch_graph.launch(stream=active_stream)
                        self.used_cuda_graphs = True
                        samples_done += batch_samples
                        pending += batch_samples
                    elif sample_graph is not None and (
                        vtk_writer is None or steps_to_vtk >= stride
                    ):
                        sample_graph.launch(stream=active_stream)
                        self.used_cuda_graphs = True
                        samples_done += 1
                        pending += 1
                    else:
                        for s_off in range(stride):
                            _launch_one_step(s_off, bump=False)
                            step_cur = step_base + s_off + 1
                            if vtk_writer is not None and step_cur == next_vtk_step:
                                _emit_vtk_gpu(step_cur)
                                next_vtk_step += save_every_eff
                        _launch_record(0, zero_energy=True, bump=False)
                        _launch_bump(stride, 1, 1)
                        samples_done += 1
                        pending += 1

                    step_now = samples_done * stride
                    if vtk_writer is not None and step_now == next_vtk_step:
                        _emit_vtk_gpu(step_now)
                        next_vtk_step += save_every_eff
                    if pending >= chunk_rows:
                        _flush_ring()
                    if step_now >= next_report or samples_done == total_rec_samples:
                        _flush_ring()
                        _check_finite(step_now)
                        if log_func is not None and step_now >= next_report:
                            elapsed = pytime.perf_counter() - t_loop
                            eta = elapsed / step_now * (n_steps - step_now)
                            log_func(
                                f"  [{100.0 * step_now / n_steps:5.1f}%]  "
                                f"step {step_now}/{n_steps}  elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                            )
                            while next_report <= step_now:
                                next_report += rep

                # Handle any tail steps if n_steps is not a multiple of stride (sampled_time_grid rounds, so normally 0)
                tail_base = total_rec_samples * stride
                tail_steps = n_steps - tail_base
                for t_off in range(tail_steps):
                    _launch_one_step(t_off, bump=False)
                    step_cur = tail_base + t_off + 1
                    if vtk_writer is not None and step_cur == next_vtk_step:
                        _emit_vtk_gpu(step_cur)
                        next_vtk_step += save_every_eff
                if tail_steps > 0:
                    _launch_bump(tail_steps, 0, 0)
                    active_stream.synchronize()
                    _check_finite(n_steps)
                if vtk_writer is not None and last_vtk_step != n_steps:
                    _emit_vtk_gpu(n_steps)
                _flush_ring()
                active_stream.synchronize()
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
        stream: Any | None = None,
        vtk_writer: Any | None = None,
        save_every: int = 1,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        """Run 2-level horizontal-slab LTS-RK4 on CUDA with CUDA Graphs."""
        import cupy as cp

        from wavesimfem.lts import precompute_lts_source_tables
        from wavesimfem.matrix_free.kernels import block_threads, compile_cuda_module, tile_dims

        m = self.model
        p = int(partition.p)
        dt_f = float(dt_c) / p
        self.used_cuda_graphs = False
        dt_t = self.dtype
        sc = self._scalar
        src_coarse_h, src_fine_h, pres_g_steps, pres_I_steps = precompute_lts_source_tables(
            m.cfg, dt_c, n_coarse, p, m.field_layout
        )
        n_samples = n_coarse // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt_c)
        ncomp = 1 if m.observable == "pressure" else 2
        n_sensors = len(m.sensor_x)
        obs_mode = (
            0
            if m.observable in ("displacement", "velocity")
            else (1 if m.observable == "pressure" else 2)
        )
        do_energy = bool(record_energy and m.Ny_f > 0)
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        sample_cols = ncomp * n_sensors
        sample_bytes = max(1, sample_cols * dt_t.itemsize + (16 if do_energy else 0))
        chunk_rows = int(
            min(max(1, n_samples - 1), max(1, _effective_chunk_bytes() // sample_bytes))
        )

        # Select thin-slab fluid kernel for thin fine fluid strips to keep SMs saturated
        if not self._is_gll:
            k_fluid_fine = self._k_fluid
            bx_fine, by_fine = self._tile_bx_f, self._tile_by_f
            block_fine = self._block_f
            if not self._tile_thin_f:
                fine_std_blocks = sum(
                    ((m.Nx + self._tile_bx_f - 1) // self._tile_bx_f)
                    * ((max(1, hi - lo + 2) + self._tile_by_f - 1) // self._tile_by_f)
                    for lo, hi in partition.fine_fluid_ranges
                )
                if fine_std_blocks < self._sm_count:
                    mod_thin = compile_cuda_module(
                        m.degree,
                        self.dtype.name,
                        self.device_id,
                        tile_thin=True,
                        **self._mod_kwargs,
                    )
                    k_fluid_fine = mod_thin.get_function("fluid_rk4_stage")
                    bx_fine, by_fine = tile_dims(m.degree, tile_thin=True)
                    block_fine = (block_threads(tile_thin=True),)

            def _grid_f_rows(r_lo: int, r_hi: int, *, fine: bool = False) -> tuple[int, int]:
                n_rows = max(1, r_hi - r_lo)
                bx = bx_fine if fine else self._tile_bx_f
                by = by_fine if fine else self._tile_by_f
                return (
                    (m.Nx + bx - 1) // bx,
                    (n_rows + by - 1) // by,
                )
        else:
            k_fluid_fine = None
            block_fine = self._block_1d

            def _grid_f_rows(r_lo: int, r_hi: int, *, fine: bool = False) -> tuple[int, int]:
                del r_lo, r_hi, fine
                return (1, 1)

        # Fuse collar polynomial updates directly into adjacent fine fluid launches (zero extra launches!)
        fine_specs: list[tuple[int, int, list[int]]] = []
        attached_cuts: set[int] = set()
        for f_lo, f_hi in partition.fine_fluid_ranges:
            e_lo, e_hi = int(f_lo), int(f_hi)
            local_cuts: list[int] = []
            for ci, cut in enumerate(partition.cuts):
                if ci in attached_cuts or len(local_cuts) >= 2:
                    continue
                if cut.collar_row == e_lo - 1:
                    e_lo -= 1
                    local_cuts.append(ci)
                    attached_cuts.add(ci)
                elif cut.collar_row == e_hi:
                    e_hi += 1
                    local_cuts.append(ci)
                    attached_cuts.add(ci)
            fine_specs.append((e_lo, e_hi, local_cuts))
        unattached_cuts = [ci for ci in range(len(partition.cuts)) if ci not in attached_cuts]

        collar_grid = ((m.Nx + 127) // 128,)
        collar_block = (128,)
        c_st = (0.0, 0.5, 0.5, 1.0)

        with self.device_context():
            active_stream = stream if stream is not None else cp.cuda.Stream(non_blocking=True)
            with _synced_stream(active_stream):
                d_src_coarse = self._to_dev(cp, src_coarse_h, dt_t)
                d_src_fine = self._to_dev(
                    cp, src_fine_h.reshape(n_coarse * p, 4, src_fine_h.shape[3]), dt_t
                )
                src_stride_terms = int(src_coarse_h.shape[2])

                d_pres_g_hist = None
                d_pres_I_hist = None
                if pres_g_steps is not None and pres_I_steps is not None:
                    sample_steps = np.arange(n_samples, dtype=np.int64) * stride
                    d_pres_g_hist = self._to_dev(cp, pres_g_steps[sample_steps], dt_t)
                    d_pres_I_hist = self._to_dev(cp, pres_I_steps[sample_steps], dt_t)

                ns = m.Ny_s * m.Nx
                nf = m.Ny_f * m.Nx
                U1, U2, V1, V2 = (cp.zeros(ns, dtype=dt_t) for _ in range(4))
                U1_a, U2_a, V1_a, V2_a = (cp.zeros(ns, dtype=dt_t) for _ in range(4))
                U1_b, U2_b, V1_b, V2_b = (cp.zeros(ns, dtype=dt_t) for _ in range(4))
                acc_u1, acc_u2, acc_v1, acc_v2 = (cp.zeros(ns, dtype=dt_t) for _ in range(4))
                R1_acc = cp.zeros(ns, dtype=dt_t) if self._is_gll else None
                R2_acc = cp.zeros(ns, dtype=dt_t) if self._is_gll else None
                solid_state_vecs = (U1, U2, V1, V2)

                need_p_int = bool(m.observable == "particle_velocity" or do_energy)
                P, W = (cp.zeros(nf, dtype=dt_t) for _ in range(2))
                P_a, W_a = (cp.zeros(nf, dtype=dt_t) for _ in range(2))
                P_b, W_b = (cp.zeros(nf, dtype=dt_t) for _ in range(2))
                acc_p, acc_w = (cp.zeros(nf, dtype=dt_t) for _ in range(2))
                Rp_acc = cp.zeros(nf, dtype=dt_t) if self._is_gll else None
                if need_p_int:
                    P_int = cp.zeros(nf, dtype=dt_t)
                    acc_I = cp.zeros(nf, dtype=dt_t)
                    fluid_state_vecs: tuple[Any, ...] = (P, W, P_int)
                else:
                    P_int = None
                    acc_I = None
                    fluid_state_vecs = (P, W)

                gll_range_cache: dict[tuple[int, int], tuple[list[Any], list[int]]] = {}
                if self._is_gll:
                    for cut in partition.cuts:
                        for s_i in range(4):
                            rng = cut.coarse_stage_range(s_i)
                            if rng not in gll_range_cache:
                                gll_range_cache[rng] = self._gll_fluid_ey_for_range(
                                    cp, rng[0], rng[1]
                                )
                    for e_lo, e_hi, _ in fine_specs:
                        rng = (e_lo, e_hi)
                        if rng not in gll_range_cache:
                            gll_range_cache[rng] = self._gll_fluid_ey_for_range(cp, e_lo, e_hi)

                n_cuts = len(partition.cuts)
                collar_y0 = [cp.zeros(2 * m.Nx, dtype=dt_t) for _ in range(n_cuts)]
                collar_y1 = [cp.zeros(2 * m.Nx, dtype=dt_t) for _ in range(n_cuts)]
                collar_k = [cp.zeros(8 * m.Nx, dtype=dt_t) for _ in range(n_cuts)]
                collar_c = [cp.zeros(6 * m.Nx, dtype=dt_t) for _ in range(n_cuts)]

                d_au2_iface = cp.zeros(m.n_ifaces * m.Nx, dtype=dt_t) if m.n_ifaces > 0 else None
                d_ring = cp.zeros((chunk_rows, max(1, sample_cols)), dtype=dt_t)
                d_energy_ring = cp.zeros((chunk_rows, 2), dtype=cp.float64) if do_energy else None

                d_step = cp.zeros(1, dtype=cp.int32)
                d_fstep = cp.zeros(1, dtype=cp.int32)
                d_row = cp.zeros(1, dtype=cp.int32)
                d_sample_idx = cp.zeros(1, dtype=cp.int32)

                def _launch_bump(step_d: int, row_d: int, sidx_d: int) -> None:
                    self._k_bump_all(
                        (1,),
                        (1,),
                        (
                            d_step if step_d else np.uint64(0),
                            np.int32(step_d),
                            d_row if row_d else np.uint64(0),
                            np.int32(row_d),
                            d_sample_idx if sidx_d else np.uint64(0),
                            np.int32(sidx_d),
                        ),
                    )
                    if step_d:
                        self._k_bump_all(
                            (1,),
                            (1,),
                            (
                                d_fstep,
                                np.int32(step_d * p),
                                np.uint64(0),
                                np.int32(0),
                                np.uint64(0),
                                np.int32(0),
                            ),
                        )

                def _launch_zero_energy(row_offset: int, count: int) -> None:
                    zgrid = ((count + 127) // 128,)
                    self._k_zero_e(
                        zgrid,
                        (128,),
                        (d_energy_ring, d_row, np.int32(row_offset), np.int32(count)),
                    )

                def _stage_bufs(
                    stage_idx: int,
                ) -> tuple[
                    tuple[Any, Any, Any, Any],
                    tuple[Any, Any, Any, Any],
                    tuple[Any, Any],
                    tuple[Any, Any],
                ]:
                    if stage_idx == 0:
                        return (U1, U2, V1, V2), (U1_a, U2_a, V1_a, V2_a), (P, W), (P_a, W_a)
                    if stage_idx == 1:
                        return (
                            (U1_a, U2_a, V1_a, V2_a),
                            (U1_b, U2_b, V1_b, V2_b),
                            (P_a, W_a),
                            (P_b, W_b),
                        )
                    if stage_idx == 2:
                        return (
                            (U1_b, U2_b, V1_b, V2_b),
                            (U1_a, U2_a, V1_a, V2_a),
                            (P_b, W_b),
                            (P_a, W_a),
                        )
                    return (
                        (U1_a, U2_a, V1_a, V2_a),
                        (None, None, None, None),
                        (P_a, W_a),
                        (None, None),
                    )

                def _launch_fluid_rows(
                    stage_idx: int,
                    dt_stage: float,
                    d_src: Any,
                    d_cnt: Any,
                    step_off: int,
                    r_lo: int,
                    r_hi: int,
                    au2_arg: Any,
                    collar_k_arg: Any,
                    collar_row_lo: int,
                    collar_n_rows: int,
                    *,
                    fine: bool = False,
                    poly_c0: Any = None,
                    poly_row0: int = -1,
                    poly_c1: Any = None,
                    poly_row1: int = -1,
                    poly_s_frac: float = 0.0,
                ) -> None:
                    _, _, fp_in, fp_out = _stage_bufs(stage_idx)
                    if self._is_gll:
                        f_mode = 2 if (m.fluid_has_damping and self._f_has_nondiag_damp) else 0
                        self._launch_gll_fluid_op(
                            fp_in[0],
                            fp_in[1] if f_mode == 2 else None,
                            Rp_acc,
                            mode=f_mode,
                            r_lo=r_lo,
                            r_hi=r_hi,
                            ey_spec=gll_range_cache[(r_lo, r_hi)],
                        )
                        n_rows_sub = max(0, r_hi - r_lo) * m.Nx
                        if n_rows_sub > 0:
                            self._k_sem_rk4_fluid(
                                ((n_rows_sub + 255) // 256,),
                                self._block_1d,
                                (
                                    P,
                                    W,
                                    _null_or_arr(P_int),
                                    fp_in[0],
                                    fp_in[1],
                                    _null_or_arr(fp_out[0]),
                                    _null_or_arr(fp_out[1]),
                                    acc_p,
                                    acc_w,
                                    _null_or_arr(acc_I),
                                    Rp_acc,
                                    _null_or_arr(au2_arg),
                                    _null_or_arr(self._d_load_p0),
                                    _null_or_arr(self._d_load_dp),
                                    np.int32(self._f_load_row_lo),
                                    np.int32(self._f_load_row_hi),
                                    d_src,
                                    d_cnt,
                                    np.int32(step_off),
                                    np.int32(src_stride_terms),
                                    np.int32(stage_idx),
                                    sc(dt_stage),
                                    np.int32(m.Nx),
                                    np.int32(r_lo),
                                    np.int32(r_hi),
                                    sc(m.alpha_sp),
                                    self._d_inv_sqrt_wx,
                                    self._d_inv_sqrt_wy_p,
                                    self._d_free_p,
                                    self._d_gx_node,
                                    self._d_f_gy_node,
                                    self._d_rad_horiz_diag,
                                    self._d_rad_left_diag,
                                    self._d_rad_right_diag,
                                    self._d_f_iface_slot,
                                    self._d_f_iface_scale,
                                    np.int32(1 if m.fluid_has_damping else 0),
                                    _null_or_arr(collar_k_arg),
                                    np.int32(collar_row_lo),
                                    np.int32(collar_n_rows),
                                    _null_or_arr(poly_c0),
                                    np.int32(poly_row0),
                                    _null_or_arr(poly_c1),
                                    np.int32(poly_row1),
                                    sc(poly_s_frac),
                                ),
                            )
                        return
                    kern = k_fluid_fine if fine else self._k_fluid
                    blk = block_fine if fine else self._block_f
                    kern(
                        _grid_f_rows(r_lo, r_hi, fine=fine),
                        blk,
                        (
                            P,
                            W,
                            _null_or_arr(P_int),
                            fp_in[0],
                            fp_in[1],
                            _null_or_arr(fp_out[0]),
                            _null_or_arr(fp_out[1]),
                            acc_p,
                            acc_w,
                            _null_or_arr(acc_I),
                            _null_or_arr(au2_arg),
                            _null_or_arr(self._d_load_p0),
                            _null_or_arr(self._d_load_dp),
                            np.int32(self._f_load_row_lo),
                            np.int32(self._f_load_row_hi),
                            d_src,
                            d_cnt,
                            np.int32(step_off),
                            np.int32(src_stride_terms),
                            np.int32(stage_idx),
                            sc(dt_stage),
                            np.int32(m.Nx),
                            np.int32(m.Ny_f),
                            np.int32(m.nx),
                            sc(m.hx),
                            sc(m.alpha_sp),
                            sc(m.beta_sp),
                            self._d_inv_sqrt_wx,
                            self._d_inv_sqrt_wy_p,
                            self._d_free_p,
                            self._d_f_cell_lo,
                            self._d_f_cell_hi,
                            self._d_f_cell_node_base,
                            self._d_f_cell_hy,
                            self._d_f_cell_inv_K,
                            self._d_f_cell_inv_rho,
                            self._d_f_cell_has_gy,
                            self._d_f_sy_m,
                            self._d_f_sy_k,
                            self._d_col_has_gx,
                            self._d_sx_m,
                            self._d_sx_k,
                            self._d_rad_horiz,
                            self._d_rad_left,
                            self._d_rad_right,
                            self._d_f_iface_slot,
                            self._d_f_iface_sign,
                            np.int32(1 if m.fluid_has_damping else 0),
                            np.int32(r_lo),
                            np.int32(r_hi),
                            _null_or_arr(collar_k_arg),
                            np.int32(collar_row_lo),
                            np.int32(collar_n_rows),
                            _null_or_arr(poly_c0),
                            np.int32(poly_row0),
                            _null_or_arr(poly_c1),
                            np.int32(poly_row1),
                            sc(poly_s_frac),
                        ),
                    )

                def _launch_one_macro_step(c_off: int) -> None:
                    # 1. Save y^n on each collar row
                    for ci, cut in enumerate(partition.cuts):
                        self._k_collar_save(
                            collar_grid,
                            collar_block,
                            (P, W, collar_y0[ci], np.int32(cut.collar_row), np.int32(m.Nx)),
                        )

                    # 2. Four coarse RK4 stages on shrinking H U C slabs
                    for s_i in range(4):
                        for ci, cut in enumerate(partition.cuts):
                            r_lo, r_hi = cut.coarse_stage_range(s_i)
                            _launch_fluid_rows(
                                s_i,
                                dt_c,
                                d_src_coarse,
                                d_step,
                                c_off,
                                r_lo,
                                r_hi,
                                None,
                                collar_k[ci],
                                cut.collar_row,
                                1,
                            )

                    # 3. Save y^{n+1}|_{dC}, restore y^n|_{dC}, build cubic collar derivative
                    for ci, cut in enumerate(partition.cuts):
                        self._k_collar_prep(
                            collar_grid,
                            collar_block,
                            (
                                P,
                                W,
                                collar_y0[ci],
                                collar_y1[ci],
                                collar_k[ci],
                                collar_c[ci],
                                np.int32(cut.collar_row),
                                np.int32(m.Nx),
                            ),
                        )

                    # 4. p fine RK4 sub-steps on solid + fine fluid ranges + collar polynomial
                    for sub_m in range(p):
                        f_off = c_off * p + sub_m
                        for s_i in range(4):
                            su_in, su_out, fp_in, fp_out = _stage_bufs(s_i)
                            if self._is_gll:
                                s_mode = (
                                    2 if (m.solid_has_damping and self._s_has_nondiag_damp) else 0
                                )
                                self._launch_gll_solid_op(
                                    su_in[0],
                                    su_in[1],
                                    su_in[2] if s_mode == 2 else None,
                                    su_in[3] if s_mode == 2 else None,
                                    R1_acc,
                                    R2_acc,
                                    mode=s_mode,
                                )
                                self._k_sem_rk4_solid(
                                    ((ns + 255) // 256,),
                                    self._block_1d,
                                    (
                                        U1,
                                        U2,
                                        V1,
                                        V2,
                                        su_in[0],
                                        su_in[1],
                                        su_in[2],
                                        su_in[3],
                                        _null_or_arr(su_out[0]),
                                        _null_or_arr(su_out[1]),
                                        _null_or_arr(su_out[2]),
                                        _null_or_arr(su_out[3]),
                                        acc_u1,
                                        acc_u2,
                                        acc_v1,
                                        acc_v2,
                                        R1_acc,
                                        R2_acc,
                                        fp_in[0],
                                        _null_or_arr(d_au2_iface),
                                        _null_or_arr(self._d_load_u1),
                                        _null_or_arr(self._d_load_u2),
                                        np.int32(self._s_load_row_lo),
                                        np.int32(self._s_load_row_hi),
                                        d_src_fine,
                                        d_fstep,
                                        np.int32(f_off),
                                        np.int32(src_stride_terms),
                                        np.int32(s_i),
                                        sc(dt_f),
                                        np.int32(m.Nx),
                                        np.int32(m.Ny_s),
                                        sc(m.alpha_sp),
                                        self._d_inv_sqrt_wx,
                                        self._d_inv_sqrt_wy_s,
                                        self._d_gx_node,
                                        self._d_s_gy_node,
                                        self._d_s_iface_frow,
                                        self._d_s_iface_slot,
                                        self._d_s_iface_scale,
                                        np.int32(1 if m.solid_has_damping else 0),
                                    ),
                                )
                            else:
                                self._k_solid(
                                    self._grid_s,
                                    self._block_s,
                                    (
                                        U1,
                                        U2,
                                        V1,
                                        V2,
                                        su_in[0],
                                        su_in[1],
                                        su_in[2],
                                        su_in[3],
                                        _null_or_arr(su_out[0]),
                                        _null_or_arr(su_out[1]),
                                        _null_or_arr(su_out[2]),
                                        _null_or_arr(su_out[3]),
                                        acc_u1,
                                        acc_u2,
                                        acc_v1,
                                        acc_v2,
                                        fp_in[0],
                                        _null_or_arr(d_au2_iface),
                                        _null_or_arr(self._d_load_u1),
                                        _null_or_arr(self._d_load_u2),
                                        np.int32(self._s_load_row_lo),
                                        np.int32(self._s_load_row_hi),
                                        d_src_fine,
                                        d_fstep,
                                        np.int32(f_off),
                                        np.int32(src_stride_terms),
                                        np.int32(s_i),
                                        sc(dt_f),
                                        np.int32(m.Nx),
                                        np.int32(m.Ny_s),
                                        np.int32(m.nx),
                                        sc(m.hx),
                                        sc(m.alpha_sp),
                                        sc(m.beta_sp),
                                        self._d_inv_sqrt_wx,
                                        self._d_inv_sqrt_wy_s,
                                        self._d_inv_sqrt_wy_p,
                                        self._d_s_cell_lo,
                                        self._d_s_cell_hi,
                                        self._d_s_cell_node_base,
                                        self._d_s_cell_hy,
                                        self._d_s_cell_rho,
                                        self._d_s_cell_D,
                                        self._d_s_cell_Dv,
                                        self._d_s_cell_has_visco,
                                        self._d_s_cell_has_gy,
                                        self._d_s_sy_m,
                                        self._d_s_sy_k,
                                        self._d_s_sy_g,
                                        self._d_col_has_gx,
                                        self._d_sx_m,
                                        self._d_sx_k,
                                        self._d_sx_g,
                                        self._d_s_iface_frow,
                                        self._d_s_iface_slot,
                                        self._d_s_iface_sign,
                                        np.int32(1 if m.solid_has_damping else 0),
                                    ),
                                )
                            s_frac_val = (sub_m + c_st[s_i]) / p
                            for e_lo, e_hi, loc_cuts in fine_specs:
                                pc0 = collar_c[loc_cuts[0]] if len(loc_cuts) >= 1 else None
                                pr0 = (
                                    partition.cuts[loc_cuts[0]].collar_row
                                    if len(loc_cuts) >= 1
                                    else -1
                                )
                                pc1 = collar_c[loc_cuts[1]] if len(loc_cuts) >= 2 else None
                                pr1 = (
                                    partition.cuts[loc_cuts[1]].collar_row
                                    if len(loc_cuts) >= 2
                                    else -1
                                )
                                _launch_fluid_rows(
                                    s_i,
                                    dt_f,
                                    d_src_fine,
                                    d_fstep,
                                    f_off,
                                    e_lo,
                                    e_hi,
                                    d_au2_iface,
                                    None,
                                    0,
                                    0,
                                    fine=True,
                                    poly_c0=pc0,
                                    poly_row0=pr0,
                                    poly_c1=pc1,
                                    poly_row1=pr1,
                                    poly_s_frac=s_frac_val,
                                )
                            if unattached_cuts:
                                s_frac = sc(s_frac_val)
                                for ci in unattached_cuts:
                                    cut = partition.cuts[ci]
                                    self._k_collar_poly(
                                        collar_grid,
                                        collar_block,
                                        (
                                            P,
                                            W,
                                            _null_or_arr(fp_out[0]),
                                            _null_or_arr(fp_out[1]),
                                            acc_p,
                                            acc_w,
                                            collar_c[ci],
                                            np.int32(cut.collar_row),
                                            np.int32(m.Nx),
                                            np.int32(s_i),
                                            s_frac,
                                            sc(dt_f),
                                        ),
                                    )

                    # 5. Restore exact y^{n+1}|_{dC} on every collar row
                    for ci, cut in enumerate(partition.cuts):
                        self._k_collar_rest(
                            collar_grid,
                            collar_block,
                            (P, W, collar_y1[ci], np.int32(cut.collar_row), np.int32(m.Nx)),
                        )

                if obs_mode == 0:
                    f1_sens = U1 if m.observable == "displacement" else V1
                    f2_sens = U2 if m.observable == "displacement" else V2
                    inv_wy_sens = self._d_inv_sqrt_wy_s
                    pres_hist_sens = None
                elif obs_mode == 1:
                    f1_sens = P
                    f2_sens = None
                    inv_wy_sens = self._d_inv_sqrt_wy_p
                    pres_hist_sens = d_pres_g_hist
                else:
                    f1_sens = P_int
                    f2_sens = None
                    inv_wy_sens = self._d_inv_sqrt_wy_p
                    pres_hist_sens = d_pres_I_hist

                sens_grid = ((n_sensors + 127) // 128,) if n_sensors > 0 else (1,)

                def _launch_record(
                    row_offset: int = 0,
                    *,
                    zero_energy: bool = True,
                    bump: bool = False,
                ) -> None:
                    if n_sensors > 0:
                        self._k_sample(
                            sens_grid,
                            (128,),
                            (
                                f1_sens,
                                _null_or_arr(f2_sens),
                                self._d_inv_sqrt_wx,
                                inv_wy_sens,
                                self._d_sens_xbase,
                                self._d_sens_ybase,
                                self._d_sens_wx,
                                self._d_sens_wy,
                                _null_or_arr(self._d_sens_dwx),
                                _null_or_arr(self._d_sens_dwy),
                                _null_or_arr(self._d_sens_pres_val),
                                _null_or_arr(self._d_sens_pres_gx),
                                _null_or_arr(self._d_sens_pres_gy),
                                _null_or_arr(pres_hist_sens),
                                d_ring,
                                d_row,
                                d_sample_idx,
                                np.int32(row_offset),
                                np.int32(m.Nx),
                                np.int32(n_sensors),
                                np.int32(obs_mode),
                            ),
                        )
                    if do_energy:
                        if zero_energy:
                            _launch_zero_energy(row_offset, 1)
                        self._launch_energy_eval(
                            P,
                            P_int,
                            d_pres_g_hist,
                            d_pres_I_hist,
                            d_energy_ring,
                            d_row,
                            d_sample_idx,
                            row_offset,
                        )
                    if bump:
                        _launch_bump(0, 1, 1)

                inv_s_host = (
                    (m.inv_sqrt_wy_s[:, None] * m.inv_sqrt_wx[None, :])
                    if vtk_writer is not None
                    else None
                )
                inv_p_host = (
                    (m.inv_sqrt_wy_p[:, None] * m.inv_sqrt_wx[None, :])
                    if vtk_writer is not None
                    else None
                )
                last_vtk_step = -1

                def _emit_vtk_gpu(step_now: int) -> None:
                    nonlocal last_vtk_step
                    if vtk_writer is None:
                        return
                    active_stream.synchronize()
                    assert inv_s_host is not None and inv_p_host is not None
                    u1_h = cp.asnumpy(U1).reshape(m.Ny_s, m.Nx) * inv_s_host
                    u2_h = cp.asnumpy(U2).reshape(m.Ny_s, m.Nx) * inv_s_host
                    v1_h = cp.asnumpy(V1).reshape(m.Ny_s, m.Nx) * inv_s_host
                    v2_h = cp.asnumpy(V2).reshape(m.Ny_s, m.Nx) * inv_s_host
                    p_h = cp.asnumpy(P).reshape(m.Ny_f, m.Nx) * inv_p_host
                    if pres_g_steps is not None and m.pres_field is not None:
                        gk = float(pres_g_steps[step_now])
                        if gk != 0.0:
                            p_h = p_h + gk * m.pres_field
                    vtk_writer.write_step(
                        step_now, step_now * dt_c, u1=u1_h, u2=u2_h, v1=v1_h, v2=v2_h, p=p_h
                    )
                    last_vtk_step = step_now

                _launch_record(0, zero_energy=True, bump=True)
                active_stream.synchronize()
                if n_sensors > 0:
                    init_host = cp.asnumpy(d_ring[0, :sample_cols])
                    if ncomp == 1:
                        histories[0][0] = init_host
                    else:
                        histories[0][0] = init_host[0::2]
                        histories[1][0] = init_host[1::2]
                if do_energy:
                    fluid_energy[0] = cp.asnumpy(d_energy_ring[0])
                _emit_vtk_gpu(0)

                if n_coarse == 0:
                    return times, histories, fluid_energy, 0.0

                # Warm up all LTS kernels once, then reset buffers cleanly before graph capture
                _launch_one_macro_step(0)
                _launch_bump(1, 0, 0)
                active_stream.synchronize()
                for vec in (
                    *solid_state_vecs,
                    U1_a,
                    U2_a,
                    V1_a,
                    V2_a,
                    U1_b,
                    U2_b,
                    V1_b,
                    V2_b,
                    acc_u1,
                    acc_u2,
                    acc_v1,
                    acc_v2,
                    *fluid_state_vecs,
                    P_a,
                    W_a,
                    P_b,
                    W_b,
                    acc_p,
                    acc_w,
                    *collar_y0,
                    *collar_y1,
                    *collar_k,
                    *collar_c,
                ):
                    vec.fill(0)
                for r_vec in (R1_acc, R2_acc, Rp_acc):
                    if r_vec is not None:
                        r_vec.fill(0)
                if acc_I is not None:
                    acc_I.fill(0)
                d_step.fill(0)
                d_fstep.fill(0)
                d_row.fill(0)
                d_sample_idx.fill(1)
                active_stream.synchronize()

                sample_graph = None
                batch_graph = None
                batch_samples = 1
                total_rec_samples = n_samples - 1
                n_fine_r = len(fine_specs)
                op_mult = 5 if self._is_gll else 1
                nodes_per_macro = (3 + 4 * op_mult) * n_cuts + p * 4 * (
                    op_mult * (1 + n_fine_r) + len(unattached_cuts)
                )
                nodes_per_sample = stride * max(1, nodes_per_macro) + 5
                if (
                    self.cuda_graphs_requested
                    and total_rec_samples > 0
                    and nodes_per_sample <= 4096
                ):
                    capturing = False
                    try:
                        max_batch_nodes = max(1, 4096 // nodes_per_sample)
                        target_batch = max(
                            1,
                            min(
                                chunk_rows,
                                total_rec_samples,
                                max(1, 64 // max(1, stride)),
                                max_batch_nodes,
                            ),
                        )
                        active_stream.begin_capture()
                        capturing = True
                        if do_energy:
                            _launch_zero_energy(0, 1)
                        for c_off in range(stride):
                            _launch_one_macro_step(c_off)
                        _launch_record(0, zero_energy=False, bump=False)
                        _launch_bump(stride, 1, 1)
                        sample_graph = active_stream.end_capture()
                        capturing = False

                        if target_batch > 1:
                            batch_samples = target_batch
                            active_stream.begin_capture()
                            capturing = True
                            if do_energy:
                                _launch_zero_energy(0, batch_samples)
                            for r_off in range(batch_samples):
                                base_off = r_off * stride
                                for k in range(stride):
                                    _launch_one_macro_step(base_off + k)
                                _launch_record(r_off, zero_energy=False, bump=False)
                            _launch_bump(batch_samples * stride, batch_samples, batch_samples)
                            batch_graph = active_stream.end_capture()
                            capturing = False
                    except Exception as exc:
                        if capturing:
                            with contextlib.suppress(Exception):
                                active_stream.end_capture()
                        warn(
                            f"Slab LTS CUDA Graph capture unavailable ({exc}); "
                            "falling back to direct slab LTS CUDA launches."
                        )
                        sample_graph = None
                        batch_graph = None
                        batch_samples = 1
                        self.used_cuda_graphs = False

                save_every_eff = max(1, int(save_every))
                next_vtk_step = save_every_eff if vtk_writer is not None else n_coarse + 1
                rep = report_every if report_every is not None else max(1, n_coarse // 10)
                next_report = rep
                samples_done = 0
                pending = 0
                write_cursor = 1

                def _flush_ring() -> None:
                    nonlocal pending, write_cursor
                    if pending == 0:
                        return
                    active_stream.synchronize()
                    if n_sensors > 0:
                        vals_h = cp.asnumpy(d_ring[:pending, :sample_cols])
                        end = write_cursor + pending
                        if ncomp == 1:
                            histories[0][write_cursor:end] = vals_h
                        else:
                            histories[0][write_cursor:end] = vals_h[:, 0::2]
                            histories[1][write_cursor:end] = vals_h[:, 1::2]
                    if do_energy:
                        fluid_energy[write_cursor : write_cursor + pending] = cp.asnumpy(
                            d_energy_ring[:pending]
                        )
                    write_cursor += pending
                    pending = 0
                    d_row.fill(0)

                def _check_finite(step_now: int) -> None:
                    for vec in (*solid_state_vecs, *fluid_state_vecs):
                        if not bool(cp.isfinite(vec).all()):
                            raise FloatingPointError(
                                f"Non-finite GPU slab LTS state at step {step_now}/{n_coarse}"
                            )

                t_loop = pytime.perf_counter()
                while samples_done < total_rec_samples:
                    remaining_total = total_rec_samples - samples_done
                    remaining_ring = chunk_rows - pending
                    step_base = samples_done * stride
                    steps_to_vtk = next_vtk_step - step_base
                    if (
                        batch_graph is not None
                        and remaining_total >= batch_samples
                        and remaining_ring >= batch_samples
                        and (vtk_writer is None or steps_to_vtk >= batch_samples * stride)
                    ):
                        batch_graph.launch(stream=active_stream)
                        self.used_cuda_graphs = True
                        samples_done += batch_samples
                        pending += batch_samples
                    elif sample_graph is not None and (
                        vtk_writer is None or steps_to_vtk >= stride
                    ):
                        sample_graph.launch(stream=active_stream)
                        self.used_cuda_graphs = True
                        samples_done += 1
                        pending += 1
                    else:
                        for c_off in range(stride):
                            _launch_one_macro_step(c_off)
                            step_cur = step_base + c_off + 1
                            if vtk_writer is not None and step_cur == next_vtk_step:
                                _emit_vtk_gpu(step_cur)
                                next_vtk_step += save_every_eff
                        _launch_record(0, zero_energy=True, bump=False)
                        _launch_bump(stride, 1, 1)
                        samples_done += 1
                        pending += 1

                    step_now = samples_done * stride
                    if vtk_writer is not None and step_now == next_vtk_step:
                        _emit_vtk_gpu(step_now)
                        next_vtk_step += save_every_eff
                    if pending >= chunk_rows:
                        _flush_ring()
                    if step_now >= next_report or samples_done == total_rec_samples:
                        _flush_ring()
                        _check_finite(step_now)
                        if log_func is not None and step_now >= next_report:
                            elapsed = pytime.perf_counter() - t_loop
                            eta = elapsed / step_now * (n_coarse - step_now)
                            log_func(
                                f"  [{100.0 * step_now / n_coarse:5.1f}%]  "
                                f"step {step_now}/{n_coarse} (LTS p={p})  "
                                f"elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                            )
                            while next_report <= step_now:
                                next_report += rep

                tail_base = total_rec_samples * stride
                tail_steps = n_coarse - tail_base
                for t_off in range(tail_steps):
                    _launch_one_macro_step(t_off)
                    step_cur = tail_base + t_off + 1
                    if vtk_writer is not None and step_cur == next_vtk_step:
                        _emit_vtk_gpu(step_cur)
                        next_vtk_step += save_every_eff
                if tail_steps > 0:
                    _launch_bump(tail_steps, 0, 0)
                    active_stream.synchronize()
                    _check_finite(n_coarse)
                if vtk_writer is not None and last_vtk_step != n_coarse:
                    _emit_vtk_gpu(n_coarse)
                _flush_ring()
                active_stream.synchronize()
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
        stream: Any | None = None,
        vtk_writer: Any | None = None,
        save_every: int = 1,
        initial_p: np.ndarray | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        """Run leapfrog with lagged velocity for damping in central-difference integration on CUDA with CUDA Graphs."""
        import cupy as cp

        m = self.model
        self.used_cuda_graphs = False
        dt_t = self.dtype
        sc = self._scalar
        src_table_h, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=1
        )
        src_table_2d = src_table_h[:, 0, :]
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 2
        n_sensors = len(m.sensor_x)
        obs_mode = (
            0
            if m.observable in ("displacement", "velocity")
            else (1 if m.observable == "pressure" else 2)
        )
        is_vel_obs = m.observable == "velocity"
        do_energy = bool(record_energy and m.Ny_f > 0)
        need_p_int = bool(m.Ny_f > 0 and (m.observable == "particle_velocity" or do_energy))
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        sample_cols = ncomp * n_sensors
        sample_bytes = max(1, sample_cols * dt_t.itemsize + (16 if do_energy else 0))
        chunk_rows = int(
            min(max(1, n_samples - 1), max(1, _effective_chunk_bytes() // sample_bytes))
        )

        with self.device_context():
            active_stream = stream if stream is not None else cp.cuda.Stream(non_blocking=True)
            with _synced_stream(active_stream):
                d_src_table = self._to_dev(cp, src_table_2d, dt_t)
                src_stride_terms = int(src_table_2d.shape[1])

                d_pres_g_hist = None
                d_pres_I_hist = None
                if pres_g_steps is not None and pres_I_steps is not None:
                    sample_steps = np.arange(n_samples, dtype=np.int64) * stride
                    d_pres_g_hist = self._to_dev(cp, pres_g_steps[sample_steps], dt_t)
                    d_pres_I_hist = self._to_dev(cp, pres_I_steps[sample_steps], dt_t)

                # Period-2 ping-pong state buffers (only 8 solid / 4 fluid arrays!)
                ns = m.Ny_s * m.Nx
                nf = m.Ny_f * m.Nx
                if m.Ny_s > 0:
                    s_bufs = [
                        tuple(cp.zeros(ns, dtype=dt_t) for _ in range(4)),
                        tuple(cp.zeros(ns, dtype=dt_t) for _ in range(4)),
                    ]
                    R1_acc = cp.zeros(ns, dtype=dt_t) if self._is_gll else None
                    R2_acc = cp.zeros(ns, dtype=dt_t) if self._is_gll else None
                    solid_state_vecs = (*s_bufs[0], *s_bufs[1])
                else:
                    s_bufs = [(None, None, None, None), (None, None, None, None)]
                    R1_acc = R2_acc = None
                    solid_state_vecs = ()

                P_init_dev = None
                if m.Ny_f > 0:
                    f_bufs = [
                        tuple(cp.zeros(nf, dtype=dt_t) for _ in range(2)),
                        tuple(cp.zeros(nf, dtype=dt_t) for _ in range(2)),
                    ]
                    if initial_p is not None:
                        p_phys = _expand_initial_p(m, initial_p)
                        p_scaled = p_phys / (m.inv_sqrt_wy_p[:, None] * m.inv_sqrt_wx[None, :])
                        P_init_dev = self._to_dev(cp, p_scaled.ravel(), dt_t)
                        f_bufs[0][0][:] = P_init_dev
                    Rp_acc = cp.zeros(nf, dtype=dt_t) if self._is_gll else None
                    P_int = cp.zeros(nf, dtype=dt_t) if need_p_int else None
                    fluid_state_vecs = (
                        (*f_bufs[0], *f_bufs[1], P_int)
                        if P_int is not None
                        else (*f_bufs[0], *f_bufs[1])
                    )
                else:
                    f_bufs = [(None, None), (None, None)]
                    Rp_acc = None
                    P_int = None
                    fluid_state_vecs = ()

                d_au2_iface = cp.zeros(m.n_ifaces * m.Nx, dtype=dt_t) if m.n_ifaces > 0 else None
                d_ring = cp.zeros((chunk_rows, max(1, sample_cols)), dtype=dt_t)
                d_energy_ring = cp.zeros((chunk_rows, 2), dtype=cp.float64) if do_energy else None

                d_step = cp.zeros(1, dtype=cp.int32)
                d_row = cp.zeros(1, dtype=cp.int32)
                d_sample_idx = cp.zeros(1, dtype=cp.int32)

                def _launch_bump(step_d: int, row_d: int, sidx_d: int) -> None:
                    self._k_bump_all(
                        (1,),
                        (1,),
                        (
                            d_step if step_d else np.uint64(0),
                            np.int32(step_d),
                            d_row if row_d else np.uint64(0),
                            np.int32(row_d),
                            d_sample_idx if sidx_d else np.uint64(0),
                            np.int32(sidx_d),
                        ),
                    )

                def _launch_zero_energy(row_offset: int, count: int) -> None:
                    zgrid = ((count + 127) // 128,)
                    self._k_zero_e(
                        zgrid,
                        (128,),
                        (d_energy_ring, d_row, np.int32(row_offset), np.int32(count)),
                    )

                def _launch_cd2_step(
                    in_p: int,
                    out_p: int,
                    dt_v_val: float,
                    step_offset: int = 0,
                    *,
                    bump: bool = False,
                ) -> None:
                    su_in = s_bufs[in_p]
                    su_out = s_bufs[out_p]
                    fp_in = f_bufs[in_p]
                    fp_out = f_bufs[out_p]
                    if m.Ny_s > 0:
                        if self._is_gll:
                            s_mode = 2 if (m.solid_has_damping and self._s_has_nondiag_damp) else 0
                            self._launch_gll_solid_op(
                                su_in[0],
                                su_in[1],
                                su_in[2] if s_mode == 2 else None,
                                su_in[3] if s_mode == 2 else None,
                                R1_acc,
                                R2_acc,
                                mode=s_mode,
                            )
                            self._k_sem_cd2_solid(
                                ((ns + 255) // 256,),
                                self._block_1d,
                                (
                                    su_in[0],
                                    su_in[1],
                                    su_in[2],
                                    su_in[3],
                                    su_out[0],
                                    su_out[1],
                                    su_out[2],
                                    su_out[3],
                                    R1_acc,
                                    R2_acc,
                                    _null_or_arr(fp_in[0]),
                                    _null_or_arr(d_au2_iface),
                                    _null_or_arr(self._d_load_u1),
                                    _null_or_arr(self._d_load_u2),
                                    np.int32(self._s_load_row_lo),
                                    np.int32(self._s_load_row_hi),
                                    d_src_table,
                                    d_step,
                                    np.int32(step_offset),
                                    np.int32(src_stride_terms),
                                    sc(dt_v_val),
                                    sc(dt),
                                    np.int32(m.Nx),
                                    np.int32(m.Ny_s),
                                    sc(m.alpha_sp),
                                    self._d_inv_sqrt_wx,
                                    self._d_inv_sqrt_wy_s,
                                    self._d_gx_node,
                                    self._d_s_gy_node,
                                    self._d_s_iface_frow,
                                    self._d_s_iface_slot,
                                    self._d_s_iface_scale,
                                    np.int32(1 if m.solid_has_damping else 0),
                                ),
                            )
                        else:
                            self._k_solid_cd2(
                                self._grid_s,
                                self._block_s,
                                (
                                    su_in[0],
                                    su_in[1],
                                    su_in[2],
                                    su_in[3],
                                    su_out[0],
                                    su_out[1],
                                    su_out[2],
                                    su_out[3],
                                    _null_or_arr(fp_in[0]),
                                    _null_or_arr(d_au2_iface),
                                    _null_or_arr(self._d_load_u1),
                                    _null_or_arr(self._d_load_u2),
                                    np.int32(self._s_load_row_lo),
                                    np.int32(self._s_load_row_hi),
                                    d_src_table,
                                    d_step,
                                    np.int32(step_offset),
                                    np.int32(src_stride_terms),
                                    sc(dt_v_val),
                                    sc(dt),
                                    np.int32(m.Nx),
                                    np.int32(m.Ny_s),
                                    np.int32(m.nx),
                                    sc(m.hx),
                                    sc(m.alpha_sp),
                                    sc(m.beta_sp),
                                    self._d_inv_sqrt_wx,
                                    self._d_inv_sqrt_wy_s,
                                    _null_or_arr(self._d_inv_sqrt_wy_p),
                                    self._d_s_cell_lo,
                                    self._d_s_cell_hi,
                                    self._d_s_cell_node_base,
                                    self._d_s_cell_hy,
                                    self._d_s_cell_rho,
                                    self._d_s_cell_D,
                                    self._d_s_cell_Dv,
                                    self._d_s_cell_has_visco,
                                    self._d_s_cell_has_gy,
                                    self._d_s_sy_m,
                                    self._d_s_sy_k,
                                    self._d_s_sy_g,
                                    self._d_col_has_gx,
                                    self._d_sx_m,
                                    self._d_sx_k,
                                    self._d_sx_g,
                                    self._d_s_iface_frow,
                                    self._d_s_iface_slot,
                                    self._d_s_iface_sign,
                                    np.int32(1 if m.solid_has_damping else 0),
                                ),
                            )
                    if m.Ny_f > 0:
                        if self._is_gll:
                            f_mode = 2 if (m.fluid_has_damping and self._f_has_nondiag_damp) else 0
                            self._launch_gll_fluid_op(
                                fp_in[0],
                                fp_in[1] if f_mode == 2 else None,
                                Rp_acc,
                                mode=f_mode,
                            )
                            self._k_sem_cd2_fluid(
                                ((nf + 255) // 256,),
                                self._block_1d,
                                (
                                    fp_in[0],
                                    fp_in[1],
                                    fp_out[0],
                                    fp_out[1],
                                    _null_or_arr(P_int),
                                    Rp_acc,
                                    _null_or_arr(d_au2_iface),
                                    _null_or_arr(self._d_load_p0),
                                    _null_or_arr(self._d_load_dp),
                                    np.int32(self._f_load_row_lo),
                                    np.int32(self._f_load_row_hi),
                                    d_src_table,
                                    d_step,
                                    np.int32(step_offset),
                                    np.int32(src_stride_terms),
                                    sc(dt_v_val),
                                    sc(dt),
                                    np.int32(m.Nx),
                                    np.int32(m.Ny_f),
                                    sc(m.alpha_sp),
                                    self._d_inv_sqrt_wx,
                                    self._d_inv_sqrt_wy_p,
                                    self._d_free_p,
                                    self._d_gx_node,
                                    self._d_f_gy_node,
                                    self._d_rad_horiz_diag,
                                    self._d_rad_left_diag,
                                    self._d_rad_right_diag,
                                    self._d_f_iface_slot,
                                    self._d_f_iface_scale,
                                    np.int32(1 if m.fluid_has_damping else 0),
                                ),
                            )
                        else:
                            self._k_fluid_cd2(
                                self._grid_f,
                                self._block_f,
                                (
                                    fp_in[0],
                                    fp_in[1],
                                    fp_out[0],
                                    fp_out[1],
                                    _null_or_arr(P_int),
                                    _null_or_arr(d_au2_iface),
                                    _null_or_arr(self._d_load_p0),
                                    _null_or_arr(self._d_load_dp),
                                    np.int32(self._f_load_row_lo),
                                    np.int32(self._f_load_row_hi),
                                    d_src_table,
                                    d_step,
                                    np.int32(step_offset),
                                    np.int32(src_stride_terms),
                                    sc(dt_v_val),
                                    sc(dt),
                                    np.int32(m.Nx),
                                    np.int32(m.Ny_f),
                                    np.int32(m.nx),
                                    sc(m.hx),
                                    sc(m.alpha_sp),
                                    sc(m.beta_sp),
                                    self._d_inv_sqrt_wx,
                                    self._d_inv_sqrt_wy_p,
                                    self._d_free_p,
                                    self._d_f_cell_lo,
                                    self._d_f_cell_hi,
                                    self._d_f_cell_node_base,
                                    self._d_f_cell_hy,
                                    self._d_f_cell_inv_K,
                                    self._d_f_cell_inv_rho,
                                    self._d_f_cell_has_gy,
                                    self._d_f_sy_m,
                                    self._d_f_sy_k,
                                    self._d_col_has_gx,
                                    self._d_sx_m,
                                    self._d_sx_k,
                                    self._d_rad_horiz,
                                    self._d_rad_left,
                                    self._d_rad_right,
                                    self._d_f_iface_slot,
                                    self._d_f_iface_sign,
                                    np.int32(1 if m.fluid_has_damping else 0),
                                ),
                            )
                    if bump:
                        _launch_bump(1, 0, 0)

                sens_grid = ((n_sensors + 127) // 128,) if n_sensors > 0 else (1,)

                def _launch_record(
                    cur_p: int,
                    *,
                    vel_mode: str = "steady",
                    row_offset: int = 0,
                    zero_energy: bool = True,
                    bump: bool = False,
                ) -> None:
                    prev_p = 1 - cur_p
                    if n_sensors > 0:
                        if is_vel_obs:
                            if vel_mode == "init":
                                c_curr, c_prev = 1.0, 0.0
                                v1p = v2p = None
                            elif vel_mode == "step1":
                                c_curr, c_prev = 2.0, 0.0
                                v1p = v2p = None
                            else:
                                c_curr, c_prev = 1.5, -0.5
                                v1p, v2p = s_bufs[prev_p][2], s_bufs[prev_p][3]
                            self._k_sample_vel(
                                sens_grid,
                                (128,),
                                (
                                    s_bufs[cur_p][2],
                                    s_bufs[cur_p][3],
                                    _null_or_arr(v1p),
                                    _null_or_arr(v2p),
                                    sc(c_curr),
                                    sc(c_prev),
                                    self._d_inv_sqrt_wx,
                                    self._d_inv_sqrt_wy_s,
                                    self._d_sens_xbase,
                                    self._d_sens_ybase,
                                    self._d_sens_wx,
                                    self._d_sens_wy,
                                    d_ring,
                                    d_row,
                                    np.int32(row_offset),
                                    np.int32(m.Nx),
                                    np.int32(n_sensors),
                                ),
                            )
                        else:
                            if obs_mode == 0:
                                f1_s, f2_s = s_bufs[cur_p][0], s_bufs[cur_p][1]
                                iwy_s, ph_s = self._d_inv_sqrt_wy_s, None
                            elif obs_mode == 1:
                                f1_s, f2_s = f_bufs[cur_p][0], None
                                iwy_s, ph_s = self._d_inv_sqrt_wy_p, d_pres_g_hist
                            else:
                                f1_s, f2_s = P_int, None
                                iwy_s, ph_s = self._d_inv_sqrt_wy_p, d_pres_I_hist
                            self._k_sample(
                                sens_grid,
                                (128,),
                                (
                                    f1_s,
                                    _null_or_arr(f2_s),
                                    self._d_inv_sqrt_wx,
                                    iwy_s,
                                    self._d_sens_xbase,
                                    self._d_sens_ybase,
                                    self._d_sens_wx,
                                    self._d_sens_wy,
                                    _null_or_arr(self._d_sens_dwx),
                                    _null_or_arr(self._d_sens_dwy),
                                    _null_or_arr(self._d_sens_pres_val),
                                    _null_or_arr(self._d_sens_pres_gx),
                                    _null_or_arr(self._d_sens_pres_gy),
                                    _null_or_arr(ph_s),
                                    d_ring,
                                    d_row,
                                    d_sample_idx,
                                    np.int32(row_offset),
                                    np.int32(m.Nx),
                                    np.int32(n_sensors),
                                    np.int32(obs_mode),
                                ),
                            )
                    if do_energy:
                        if zero_energy:
                            _launch_zero_energy(row_offset, 1)
                        self._launch_energy_eval(
                            f_bufs[cur_p][0],
                            P_int,
                            d_pres_g_hist,
                            d_pres_I_hist,
                            d_energy_ring,
                            d_row,
                            d_sample_idx,
                            row_offset,
                        )
                    if bump:
                        _launch_bump(0, 1, 1)

                inv_s_host = (
                    (m.inv_sqrt_wy_s[:, None] * m.inv_sqrt_wx[None, :])
                    if (vtk_writer is not None and m.Ny_s > 0)
                    else None
                )
                inv_p_host = (
                    (m.inv_sqrt_wy_p[:, None] * m.inv_sqrt_wx[None, :])
                    if (vtk_writer is not None and m.Ny_f > 0)
                    else None
                )
                last_vtk_step = -1

                def _emit_vtk_cd_gpu(step_now: int, parity: int) -> None:
                    nonlocal last_vtk_step
                    if vtk_writer is None:
                        return
                    active_stream.synchronize()
                    sb = s_bufs[parity]
                    fb = f_bufs[parity]
                    if m.Ny_s > 0:
                        assert inv_s_host is not None
                        u1_h = cp.asnumpy(sb[0]).reshape(m.Ny_s, m.Nx) * inv_s_host
                        u2_h = cp.asnumpy(sb[1]).reshape(m.Ny_s, m.Nx) * inv_s_host
                        if step_now == 0:
                            v1_raw = cp.asnumpy(sb[2])
                            v2_raw = cp.asnumpy(sb[3])
                        elif step_now == 1:
                            v1_raw = 2.0 * cp.asnumpy(sb[2])
                            v2_raw = 2.0 * cp.asnumpy(sb[3])
                        else:
                            sp = s_bufs[1 - parity]
                            v1_raw = 1.5 * cp.asnumpy(sb[2]) - 0.5 * cp.asnumpy(sp[2])
                            v2_raw = 1.5 * cp.asnumpy(sb[3]) - 0.5 * cp.asnumpy(sp[3])
                        v1_h = v1_raw.reshape(m.Ny_s, m.Nx) * inv_s_host
                        v2_h = v2_raw.reshape(m.Ny_s, m.Nx) * inv_s_host
                    else:
                        u1_h = u2_h = v1_h = v2_h = None
                    if m.Ny_f > 0:
                        assert inv_p_host is not None
                        p_h = cp.asnumpy(fb[0]).reshape(m.Ny_f, m.Nx) * inv_p_host
                        if pres_g_steps is not None and m.pres_field is not None:
                            gk = float(pres_g_steps[step_now])
                            if gk != 0.0:
                                p_h = p_h + gk * m.pres_field
                    else:
                        p_h = None
                    vtk_writer.write_step(
                        step_now, step_now * dt, u1=u1_h, u2=u2_h, v1=v1_h, v2=v2_h, p=p_h
                    )
                    last_vtk_step = step_now

                # Record initial t = 0 state into row 0
                _launch_record(0, vel_mode="init", row_offset=0, zero_energy=True, bump=True)
                active_stream.synchronize()
                if n_sensors > 0:
                    init_host = cp.asnumpy(d_ring[0, :sample_cols])
                    if ncomp == 1:
                        histories[0][0] = init_host
                    else:
                        histories[0][0] = init_host[0::2]
                        histories[1][0] = init_host[1::2]
                if do_energy:
                    fluid_energy[0] = cp.asnumpy(d_energy_ring[0])
                _emit_vtk_cd_gpu(0, 0)

                if n_steps == 0:
                    return times, histories, fluid_energy, 0.0

                # Warm up CD2 kernels once, then reset state cleanly before graph capture
                _launch_cd2_step(0, 1, 0.5 * dt, step_offset=0, bump=True)
                active_stream.synchronize()
                for vec in (*solid_state_vecs, *fluid_state_vecs):
                    vec.fill(0)
                if P_init_dev is not None and f_bufs[0][0] is not None:
                    f_bufs[0][0][:] = P_init_dev
                for r_vec in (R1_acc, R2_acc, Rp_acc):
                    if r_vec is not None:
                        r_vec.fill(0)
                d_step.fill(0)
                d_row.fill(0)
                d_sample_idx.fill(1)
                active_stream.synchronize()

                # Capture steady-state CUDA Graphs aligned to post-sample-1 parity (stride & 1)
                total_rec_samples = n_samples - 1
                unit_graph = None
                batch_graph = None
                graph_unit_samples = 1 if (stride % 2 == 0) else 2
                batch_samples = graph_unit_samples
                aligned_parity = stride & 1
                self.used_cuda_graphs = False
                per_field_k = 5 if self._is_gll else 1
                kernels_per_step = per_field_k * (
                    (1 if m.Ny_s > 0 else 0) + (1 if m.Ny_f > 0 else 0)
                )
                unit_nodes = graph_unit_samples * stride * max(1, kernels_per_step)
                if (
                    self.cuda_graphs_requested
                    and (total_rec_samples - 1) >= graph_unit_samples
                    and chunk_rows >= graph_unit_samples
                    and unit_nodes <= 4096
                ):
                    capturing = False
                    try:

                        def _emit_units(n_units: int) -> None:
                            total_s = n_units * graph_unit_samples
                            if do_energy:
                                _launch_zero_energy(0, total_s)
                            p_cur = aligned_parity
                            for r_off in range(total_s):
                                base_off = r_off * stride
                                for k in range(stride):
                                    p_nxt = 1 - p_cur
                                    _launch_cd2_step(
                                        p_cur, p_nxt, dt, step_offset=base_off + k, bump=False
                                    )
                                    p_cur = p_nxt
                                _launch_record(
                                    p_cur,
                                    vel_mode="steady",
                                    row_offset=r_off,
                                    zero_energy=False,
                                    bump=False,
                                )
                            _launch_bump(total_s * stride, total_s, total_s)

                        active_stream.begin_capture()
                        capturing = True
                        _emit_units(1)
                        unit_graph = active_stream.end_capture()
                        capturing = False

                        cd2_target_steps = int(getattr(self, "_cd2_graph_target_steps", 256))
                        max_units_nodes = max(1, 4096 // max(1, unit_nodes))
                        target_units = max(
                            1,
                            min(
                                chunk_rows // graph_unit_samples,
                                (total_rec_samples - 1) // graph_unit_samples,
                                cd2_target_steps // max(1, graph_unit_samples * stride),
                                max_units_nodes,
                            ),
                        )
                        if target_units > 1:
                            batch_samples = target_units * graph_unit_samples
                            active_stream.begin_capture()
                            capturing = True
                            _emit_units(target_units)
                            batch_graph = active_stream.end_capture()
                            capturing = False
                    except Exception as exc:
                        if capturing:
                            with contextlib.suppress(Exception):
                                active_stream.end_capture()
                        warn(
                            f"CUDA Graph capture unavailable ({exc}); "
                            "falling back to direct matrix-free CUDA kernel launches."
                        )
                        unit_graph = None
                        batch_graph = None
                        batch_samples = graph_unit_samples
                        self.used_cuda_graphs = False

                save_every_eff = max(1, int(save_every))
                next_vtk_step = save_every_eff if vtk_writer is not None else n_steps + 1

                rep = report_every if report_every is not None else max(1, n_steps // 10)
                next_report = rep
                samples_done = 0
                pending = 0
                write_cursor = 1

                def _flush_ring() -> None:
                    nonlocal pending, write_cursor
                    if pending == 0:
                        return
                    active_stream.synchronize()
                    if n_sensors > 0:
                        vals_h = cp.asnumpy(d_ring[:pending, :sample_cols])
                        end = write_cursor + pending
                        if ncomp == 1:
                            histories[0][write_cursor:end] = vals_h
                        else:
                            histories[0][write_cursor:end] = vals_h[:, 0::2]
                            histories[1][write_cursor:end] = vals_h[:, 1::2]
                    if do_energy:
                        fluid_energy[write_cursor : write_cursor + pending] = cp.asnumpy(
                            d_energy_ring[:pending]
                        )
                    write_cursor += pending
                    pending = 0
                    d_row.fill(0)

                def _check_finite(step_now: int) -> None:
                    for vec in (*solid_state_vecs, *fluid_state_vecs):
                        if not bool(cp.isfinite(vec).all()):
                            raise FloatingPointError(
                                f"Non-finite GPU matrix-free state at step {step_now}/{n_steps}"
                            )

                t_loop = pytime.perf_counter()

                # Step 0 (half-step velocity startup) + alignment to sample 1 (or n_steps if < stride)
                _launch_cd2_step(0, 1, 0.5 * dt, step_offset=0, bump=False)
                cur_parity = 1
                steps_exec = 1
                if vtk_writer is not None and steps_exec == next_vtk_step:
                    _emit_vtk_cd_gpu(steps_exec, cur_parity)
                    next_vtk_step += save_every_eff
                if total_rec_samples > 0:
                    while steps_exec < stride:
                        nxt = 1 - cur_parity
                        _launch_cd2_step(cur_parity, nxt, dt, step_offset=steps_exec, bump=False)
                        cur_parity = nxt
                        steps_exec += 1
                        if vtk_writer is not None and steps_exec == next_vtk_step:
                            _emit_vtk_cd_gpu(steps_exec, cur_parity)
                            next_vtk_step += save_every_eff
                    _launch_record(
                        cur_parity,
                        vel_mode="step1" if stride == 1 else "steady",
                        row_offset=0,
                        zero_energy=True,
                        bump=False,
                    )
                    _launch_bump(stride, 1, 1)
                    samples_done = 1
                    pending = 1
                    if pending >= chunk_rows:
                        _flush_ring()
                    if steps_exec >= next_report or samples_done == total_rec_samples:
                        _flush_ring()
                        _check_finite(steps_exec)
                        if log_func is not None and steps_exec >= next_report:
                            elapsed = pytime.perf_counter() - t_loop
                            eta = elapsed / steps_exec * (n_steps - steps_exec)
                            log_func(
                                f"  [{100.0 * steps_exec / n_steps:5.1f}%]  "
                                f"step {steps_exec}/{n_steps}  elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                            )
                            while next_report <= steps_exec:
                                next_report += rep
                else:
                    _launch_bump(1, 0, 0)

                # Steady-state loop (aligned to aligned_parity == cur_parity!)
                while samples_done < total_rec_samples:
                    remaining_total = total_rec_samples - samples_done
                    remaining_ring = chunk_rows - pending
                    step_base = samples_done * stride
                    steps_to_vtk = next_vtk_step - step_base
                    if (
                        unit_graph is not None
                        and cur_parity == aligned_parity
                        and remaining_total >= graph_unit_samples
                        and pending > 0
                        and remaining_ring < graph_unit_samples
                        and (vtk_writer is None or steps_to_vtk >= graph_unit_samples * stride)
                    ):
                        _flush_ring()
                        remaining_ring = chunk_rows
                    if (
                        batch_graph is not None
                        and cur_parity == aligned_parity
                        and remaining_total >= batch_samples
                        and remaining_ring >= batch_samples
                        and (vtk_writer is None or steps_to_vtk >= batch_samples * stride)
                    ):
                        batch_graph.launch(stream=active_stream)
                        self.used_cuda_graphs = True
                        samples_done += batch_samples
                        pending += batch_samples
                    elif (
                        unit_graph is not None
                        and cur_parity == aligned_parity
                        and remaining_total >= graph_unit_samples
                        and remaining_ring >= graph_unit_samples
                        and (vtk_writer is None or steps_to_vtk >= graph_unit_samples * stride)
                    ):
                        unit_graph.launch(stream=active_stream)
                        self.used_cuda_graphs = True
                        samples_done += graph_unit_samples
                        pending += graph_unit_samples
                    else:
                        for s_off in range(stride):
                            nxt = 1 - cur_parity
                            _launch_cd2_step(cur_parity, nxt, dt, step_offset=s_off, bump=False)
                            cur_parity = nxt
                            step_cur = step_base + s_off + 1
                            if vtk_writer is not None and step_cur == next_vtk_step:
                                _emit_vtk_cd_gpu(step_cur, cur_parity)
                                next_vtk_step += save_every_eff
                        _launch_record(
                            cur_parity,
                            vel_mode="steady",
                            row_offset=0,
                            zero_energy=True,
                            bump=False,
                        )
                        _launch_bump(stride, 1, 1)
                        samples_done += 1
                        pending += 1

                    step_now = samples_done * stride
                    if vtk_writer is not None and step_now == next_vtk_step:
                        _emit_vtk_cd_gpu(step_now, cur_parity)
                        next_vtk_step += save_every_eff
                    if pending >= chunk_rows:
                        _flush_ring()
                    if step_now >= next_report or samples_done == total_rec_samples:
                        _flush_ring()
                        _check_finite(step_now)
                        if log_func is not None and step_now >= next_report:
                            elapsed = pytime.perf_counter() - t_loop
                            eta = elapsed / step_now * (n_steps - step_now)
                            log_func(
                                f"  [{100.0 * step_now / n_steps:5.1f}%]  "
                                f"step {step_now}/{n_steps}  elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                            )
                            while next_report <= step_now:
                                next_report += rep

                steps_exec = max(steps_exec, total_rec_samples * stride)
                tail_steps = n_steps - steps_exec
                for t_off in range(tail_steps):
                    nxt = 1 - cur_parity
                    _launch_cd2_step(cur_parity, nxt, dt, step_offset=t_off, bump=False)
                    cur_parity = nxt
                    step_cur = steps_exec + t_off + 1
                    if vtk_writer is not None and step_cur == next_vtk_step:
                        _emit_vtk_cd_gpu(step_cur, cur_parity)
                        next_vtk_step += save_every_eff
                if tail_steps > 0:
                    _launch_bump(tail_steps, 0, 0)
                    active_stream.synchronize()
                    _check_finite(n_steps)
                if vtk_writer is not None and last_vtk_step != n_steps:
                    _emit_vtk_cd_gpu(n_steps, cur_parity)
                _flush_ring()
                active_stream.synchronize()
                loop_seconds = pytime.perf_counter() - t_loop

        return times, histories, fluid_energy, loop_seconds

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
        """Run Proposition 2 ``Strang(RKL2, Wave-RK4, RKL2)`` on CUDA with CUDA Graphs."""
        import cupy as cp

        from wavesimfem.matrix_free.bounds import matrix_free_lanczos_bounds

        m = self.model
        self.used_cuda_graphs = False
        dt_t = self.dtype
        sc = self._scalar

        if s_solid is None or s_fluid is None:
            bounds = matrix_free_lanczos_bounds(m)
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

        rkl_s_coeffs = rkl2_coefficients(s_s) if s_s >= 3 else None
        rkl_p_coeffs = rkl2_coefficients(s_p) if s_p >= 3 else None
        dt_half = 0.5 * float(dt)

        src_table_h, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=4, impulse_mode=True
        )
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 2
        n_sensors = len(m.sensor_x)
        obs_mode = (
            0
            if m.observable in ("displacement", "velocity")
            else (1 if m.observable == "pressure" else 2)
        )
        do_energy = bool(record_energy and m.Ny_f > 0)
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        sample_cols = ncomp * n_sensors
        sample_bytes = max(1, sample_cols * dt_t.itemsize + (16 if do_energy else 0))
        chunk_rows = int(
            min(max(1, n_samples - 1), max(1, _effective_chunk_bytes() // sample_bytes))
        )

        with self.device_context():
            active_stream = stream if stream is not None else cp.cuda.Stream(non_blocking=True)
            with _synced_stream(active_stream):
                d_src_table = self._to_dev(cp, src_table_h, dt_t)
                src_stride_terms = int(src_table_h.shape[2])

                d_pres_g_hist = None
                d_pres_I_hist = None
                if pres_g_steps is not None and pres_I_steps is not None:
                    sample_steps = np.arange(n_samples, dtype=np.int64) * stride
                    d_pres_g_hist = self._to_dev(cp, pres_g_steps[sample_steps], dt_t)
                    d_pres_I_hist = self._to_dev(cp, pres_I_steps[sample_steps], dt_t)

                ns = m.Ny_s * m.Nx
                nf = m.Ny_f * m.Nx
                if m.Ny_s > 0:
                    U1, U2, V1, V2 = (cp.zeros(ns, dtype=dt_t) for _ in range(4))
                    U1_a, U2_a, V1_a, V2_a = (cp.zeros(ns, dtype=dt_t) for _ in range(4))
                    U1_b, U2_b, V1_b, V2_b = (cp.zeros(ns, dtype=dt_t) for _ in range(4))
                    acc_u1, acc_u2, acc_v1, acc_v2 = (cp.zeros(ns, dtype=dt_t) for _ in range(4))
                    R1_acc = cp.zeros(ns, dtype=dt_t)
                    R2_acc = cp.zeros(ns, dtype=dt_t)
                    solid_state_vecs: tuple[Any, ...] = (U1, U2, V1, V2)
                else:
                    U1 = U2 = V1 = V2 = None
                    U1_a = U2_a = V1_a = V2_a = None
                    U1_b = U2_b = V1_b = V2_b = None
                    acc_u1 = acc_u2 = acc_v1 = acc_v2 = None
                    R1_acc = R2_acc = None
                    solid_state_vecs = ()

                P_init_dev = None
                d_H0 = None
                if m.Ny_f > 0:
                    Z, P = (cp.zeros(nf, dtype=dt_t) for _ in range(2))
                    Z_a, P_a = (cp.zeros(nf, dtype=dt_t) for _ in range(2))
                    Z_b, P_b = (cp.zeros(nf, dtype=dt_t) for _ in range(2))
                    acc_z, acc_p = (cp.zeros(nf, dtype=dt_t) for _ in range(2))
                    Rp_acc = cp.zeros(nf, dtype=dt_t)
                    if initial_p is not None:
                        inv_p_2d = m.inv_sqrt_wy_p[:, None] * m.inv_sqrt_wx[None, :]
                        p_phys = _expand_initial_p(m, initial_p)
                        P_init_dev = self._to_dev(cp, (p_phys / inv_p_2d).ravel(), dt_t)
                        P[:] = P_init_dev
                        if m.fluid_has_damping:
                            dp_p0 = _apply_fluid_phys_op(m, p_phys, include_k=False, include_d=True)
                            h0_arr = (dp_p0 * inv_p_2d * m.free_p_mask).ravel()
                            if np.any(h0_arr != 0.0):
                                d_H0 = self._to_dev(cp, h0_arr, dt_t)
                    fluid_state_vecs: tuple[Any, ...] = (Z, P)
                else:
                    Z = P = Z_a = P_a = Z_b = P_b = acc_z = acc_p = Rp_acc = None
                    fluid_state_vecs = ()

                d_ring = cp.zeros((chunk_rows, max(1, sample_cols)), dtype=dt_t)
                d_energy_ring = cp.zeros((chunk_rows, 2), dtype=cp.float64) if do_energy else None
                d_step = cp.zeros(1, dtype=cp.int32)
                d_row = cp.zeros(1, dtype=cp.int32)
                d_sample_idx = cp.zeros(1, dtype=cp.int32)

                grid_ns_1d = ((ns + 255) // 256,) if ns > 0 else (1,)
                grid_nf_1d = ((nf + 255) // 256,) if nf > 0 else (1,)

                def _launch_bump(step_d: int, row_d: int, sidx_d: int) -> None:
                    self._k_bump_all(
                        (1,),
                        (1,),
                        (
                            d_step if step_d else np.uint64(0),
                            np.int32(step_d),
                            d_row if row_d else np.uint64(0),
                            np.int32(row_d),
                            d_sample_idx if sidx_d else np.uint64(0),
                            np.int32(sidx_d),
                        ),
                    )

                def _launch_zero_energy(row_offset: int, count: int) -> None:
                    zgrid = ((count + 127) // 128,)
                    self._k_zero_e(
                        zgrid,
                        (128,),
                        (d_energy_ring, d_row, np.int32(row_offset), np.int32(count)),
                    )

                def _launch_exact_solid_mv(x1: Any, x2: Any, y1: Any, y2: Any, mode: int) -> None:
                    self._k_solid_mv(
                        self._grid_s,
                        self._block_s,
                        (
                            x1,
                            x2,
                            y1,
                            y2,
                            np.int32(mode),
                            np.int32(m.Nx),
                            np.int32(m.Ny_s),
                            np.int32(m.nx),
                            sc(m.hx),
                            sc(m.alpha_sp),
                            sc(m.beta_sp),
                            self._d_inv_sqrt_wx,
                            self._d_inv_sqrt_wy_s,
                            self._d_s_cell_lo,
                            self._d_s_cell_hi,
                            self._d_s_cell_node_base,
                            self._d_s_cell_hy,
                            self._d_s_cell_rho,
                            self._d_s_cell_D,
                            self._d_s_cell_Dv,
                            self._d_s_cell_has_visco,
                            self._d_s_cell_has_gy,
                            self._d_s_sy_m,
                            self._d_s_sy_k,
                            self._d_s_sy_g,
                            self._d_col_has_gx,
                            self._d_sx_m,
                            self._d_sx_k,
                            self._d_sx_g,
                        ),
                    )

                def _launch_exact_fluid_mv(x: Any, y: Any, mode: int) -> None:
                    self._k_fluid_mv(
                        self._grid_f,
                        self._block_f,
                        (
                            x,
                            y,
                            np.int32(mode),
                            np.int32(m.Nx),
                            np.int32(m.Ny_f),
                            np.int32(m.nx),
                            sc(m.hx),
                            sc(m.alpha_sp),
                            sc(m.beta_sp),
                            self._d_inv_sqrt_wx,
                            self._d_inv_sqrt_wy_p,
                            self._d_free_p,
                            self._d_f_cell_lo,
                            self._d_f_cell_hi,
                            self._d_f_cell_node_base,
                            self._d_f_cell_hy,
                            self._d_f_cell_inv_K,
                            self._d_f_cell_inv_rho,
                            self._d_f_cell_has_gy,
                            self._d_f_sy_m,
                            self._d_f_sy_k,
                            self._d_col_has_gx,
                            self._d_sx_m,
                            self._d_sx_k,
                            self._d_rad_horiz,
                            self._d_rad_left,
                            self._d_rad_right,
                        ),
                    )

                def _launch_rkl2_half_solid() -> None:
                    if s_s < 3 or m.Ny_s == 0:
                        return
                    assert rkl_s_coeffs is not None
                    mu_t1, mu, nu, mu_t, gamma_t = rkl_s_coeffs
                    ring = ((V1_a, V2_a), (V1_b, V2_b), (acc_v1, acc_v2))
                    l0 = (U1_a, U2_a)
                    y0 = (V1, V2)
                    jm2 = y0
                    jm1 = y0
                    ring_next = 0
                    for j in range(1, s_s + 1):
                        is_first = 1 if j == 1 else 0
                        if j == 1:
                            out = ring[0]
                            ring_next = 1
                            mu_j = sc(1.0)
                            nu_j = sc(0.0)
                            c_y0 = sc(0.0)
                            c_lcur = sc(mu_t1 * dt_half)
                            c_l0 = sc(0.0)
                        else:
                            idx_j = j - 2
                            if j == s_s:
                                out = y0
                            else:
                                out = ring[ring_next]
                                ring_next = (ring_next + 1) % 3
                            mu_j = sc(mu[idx_j])
                            nu_j = sc(nu[idx_j])
                            c_y0 = sc(1.0 - mu[idx_j] - nu[idx_j])
                            c_lcur = sc(mu_t[idx_j] * dt_half)
                            c_l0 = sc(gamma_t[idx_j] * dt_half)
                        if self._is_gll:
                            if self._s_has_nondiag_damp:
                                self._launch_gll_solid_op(
                                    None, None, jm1[0], jm1[1], R1_acc, R2_acc, mode=1
                                )
                            self._k_sem_rkl2_solid(
                                grid_ns_1d,
                                self._block_1d,
                                (
                                    y0[0],
                                    y0[1],
                                    l0[0],
                                    l0[1],
                                    jm1[0],
                                    jm1[1],
                                    jm2[0],
                                    jm2[1],
                                    out[0],
                                    out[1],
                                    R1_acc,
                                    R2_acc,
                                    np.int32(is_first),
                                    mu_j,
                                    nu_j,
                                    c_y0,
                                    c_lcur,
                                    c_l0,
                                    np.int32(m.Nx),
                                    np.int32(m.Ny_s),
                                    sc(m.alpha_sp),
                                    self._d_inv_sqrt_wx,
                                    self._d_inv_sqrt_wy_s,
                                    self._d_gx_node,
                                    self._d_s_gy_node,
                                    np.int32(1 if self._s_has_nondiag_damp else 0),
                                ),
                            )
                        else:
                            _launch_exact_solid_mv(jm1[0], jm1[1], R1_acc, R2_acc, mode=1)
                            for comp in (0, 1):
                                r_buf = R1_acc if comp == 0 else R2_acc
                                self._k_rkl2_axpby(
                                    grid_ns_1d,
                                    self._block_1d,
                                    (
                                        y0[comp],
                                        l0[comp],
                                        jm1[comp],
                                        jm2[comp],
                                        r_buf,
                                        out[comp],
                                        np.int32(is_first),
                                        mu_j,
                                        nu_j,
                                        c_y0,
                                        c_lcur,
                                        c_l0,
                                        np.uint64(ns),
                                    ),
                                )
                        jm2 = jm1
                        jm1 = out

                def _launch_rkl2_half_fluid() -> None:
                    if s_p < 3 or m.Ny_f == 0:
                        return
                    assert rkl_p_coeffs is not None
                    mu_t1, mu, nu, mu_t, gamma_t = rkl_p_coeffs
                    ring = (P_a, P_b, acc_p)
                    l0 = Z_a
                    y0 = P
                    jm2 = y0
                    jm1 = y0
                    ring_next = 0
                    for j in range(1, s_p + 1):
                        is_first = 1 if j == 1 else 0
                        if j == 1:
                            out = ring[0]
                            ring_next = 1
                            mu_j = sc(1.0)
                            nu_j = sc(0.0)
                            c_y0 = sc(0.0)
                            c_lcur = sc(mu_t1 * dt_half)
                            c_l0 = sc(0.0)
                        else:
                            idx_j = j - 2
                            if j == s_p:
                                out = y0
                            else:
                                out = ring[ring_next]
                                ring_next = (ring_next + 1) % 3
                            mu_j = sc(mu[idx_j])
                            nu_j = sc(nu[idx_j])
                            c_y0 = sc(1.0 - mu[idx_j] - nu[idx_j])
                            c_lcur = sc(mu_t[idx_j] * dt_half)
                            c_l0 = sc(gamma_t[idx_j] * dt_half)
                        if self._is_gll:
                            if self._f_has_nondiag_damp:
                                self._launch_gll_fluid_op(None, jm1, Rp_acc, mode=1)
                            self._k_sem_rkl2_fluid(
                                grid_nf_1d,
                                self._block_1d,
                                (
                                    y0,
                                    l0,
                                    jm1,
                                    jm2,
                                    out,
                                    Rp_acc,
                                    np.int32(is_first),
                                    mu_j,
                                    nu_j,
                                    c_y0,
                                    c_lcur,
                                    c_l0,
                                    np.int32(m.Nx),
                                    np.int32(m.Ny_f),
                                    sc(m.alpha_sp),
                                    self._d_inv_sqrt_wx,
                                    self._d_inv_sqrt_wy_p,
                                    self._d_free_p,
                                    self._d_gx_node,
                                    self._d_f_gy_node,
                                    self._d_rad_horiz_diag,
                                    self._d_rad_left_diag,
                                    self._d_rad_right_diag,
                                    np.int32(1 if self._f_has_nondiag_damp else 0),
                                ),
                            )
                        else:
                            _launch_exact_fluid_mv(jm1, Rp_acc, mode=1)
                            self._k_rkl2_axpby(
                                grid_nf_1d,
                                self._block_1d,
                                (
                                    y0,
                                    l0,
                                    jm1,
                                    jm2,
                                    Rp_acc,
                                    out,
                                    np.int32(is_first),
                                    mu_j,
                                    nu_j,
                                    c_y0,
                                    c_lcur,
                                    c_l0,
                                    np.uint64(nf),
                                ),
                            )
                        jm2 = jm1
                        jm1 = out

                def _launch_wave_rk4_stage(stage_idx: int, step_offset: int = 0) -> None:
                    if stage_idx == 0:
                        su_in, su_out = (U1, U2, V1, V2), (U1_a, U2_a, V1_a, V2_a)
                        fp_in, fp_out = (Z, P), (Z_a, P_a)
                    elif stage_idx == 1:
                        su_in, su_out = (U1_a, U2_a, V1_a, V2_a), (U1_b, U2_b, V1_b, V2_b)
                        fp_in, fp_out = (Z_a, P_a), (Z_b, P_b)
                    elif stage_idx == 2:
                        su_in, su_out = (U1_b, U2_b, V1_b, V2_b), (U1_a, U2_a, V1_a, V2_a)
                        fp_in, fp_out = (Z_b, P_b), (Z_a, P_a)
                    else:
                        su_in, su_out = (U1_a, U2_a, V1_a, V2_a), (None, None, None, None)
                        fp_in, fp_out = (Z_a, P_a), (None, None)

                    if m.Ny_s > 0:
                        if self._is_gll:
                            self._launch_gll_solid_op(
                                su_in[0], su_in[1], None, None, R1_acc, R2_acc, mode=0
                            )
                            self._k_sem_wave_solid(
                                grid_ns_1d,
                                self._block_1d,
                                (
                                    U1,
                                    U2,
                                    V1,
                                    V2,
                                    su_in[0],
                                    su_in[1],
                                    su_in[2],
                                    su_in[3],
                                    _null_or_arr(su_out[0]),
                                    _null_or_arr(su_out[1]),
                                    _null_or_arr(su_out[2]),
                                    _null_or_arr(su_out[3]),
                                    acc_u1,
                                    acc_u2,
                                    acc_v1,
                                    acc_v2,
                                    R1_acc,
                                    R2_acc,
                                    _null_or_arr(fp_in[1]),
                                    _null_or_arr(self._d_load_u1),
                                    _null_or_arr(self._d_load_u2),
                                    np.int32(self._s_load_row_lo),
                                    np.int32(self._s_load_row_hi),
                                    d_src_table,
                                    d_step,
                                    np.int32(step_offset),
                                    np.int32(src_stride_terms),
                                    np.int32(stage_idx),
                                    sc(dt),
                                    np.int32(m.Nx),
                                    np.int32(m.Ny_s),
                                    self._d_inv_sqrt_wx,
                                    self._d_inv_sqrt_wy_s,
                                    self._d_s_iface_frow,
                                    self._d_s_iface_scale,
                                ),
                            )
                        else:
                            _launch_exact_solid_mv(su_in[0], su_in[1], R1_acc, R2_acc, mode=0)
                            self._k_wave_solid_exact(
                                grid_ns_1d,
                                self._block_1d,
                                (
                                    U1,
                                    U2,
                                    V1,
                                    V2,
                                    su_in[0],
                                    su_in[1],
                                    su_in[2],
                                    su_in[3],
                                    _null_or_arr(su_out[0]),
                                    _null_or_arr(su_out[1]),
                                    _null_or_arr(su_out[2]),
                                    _null_or_arr(su_out[3]),
                                    acc_u1,
                                    acc_u2,
                                    acc_v1,
                                    acc_v2,
                                    R1_acc,
                                    R2_acc,
                                    _null_or_arr(fp_in[1]),
                                    _null_or_arr(self._d_load_u1),
                                    _null_or_arr(self._d_load_u2),
                                    np.int32(self._s_load_row_lo),
                                    np.int32(self._s_load_row_hi),
                                    d_src_table,
                                    d_step,
                                    np.int32(step_offset),
                                    np.int32(src_stride_terms),
                                    np.int32(stage_idx),
                                    sc(dt),
                                    np.int32(m.Nx),
                                    np.int32(m.Ny_s),
                                    np.int32(m.nx),
                                    sc(m.hx),
                                    self._d_inv_sqrt_wx,
                                    self._d_inv_sqrt_wy_s,
                                    _null_or_arr(self._d_inv_sqrt_wy_p),
                                    self._d_s_iface_frow,
                                    self._d_s_iface_sign,
                                ),
                            )

                    if m.Ny_f > 0:
                        if self._is_gll:
                            self._launch_gll_fluid_op(fp_in[0], None, Rp_acc, mode=0)
                            self._k_sem_wave_fluid(
                                grid_nf_1d,
                                self._block_1d,
                                (
                                    Z,
                                    P,
                                    fp_in[0],
                                    fp_in[1],
                                    _null_or_arr(fp_out[0]),
                                    _null_or_arr(fp_out[1]),
                                    acc_z,
                                    acc_p,
                                    Rp_acc,
                                    _null_or_arr(su_in[3]),
                                    _null_or_arr(d_H0),
                                    _null_or_arr(self._d_load_p0),
                                    _null_or_arr(self._d_load_dp),
                                    np.int32(self._f_load_row_lo),
                                    np.int32(self._f_load_row_hi),
                                    d_src_table,
                                    d_step,
                                    np.int32(step_offset),
                                    np.int32(src_stride_terms),
                                    np.int32(stage_idx),
                                    sc(dt),
                                    np.int32(m.Nx),
                                    np.int32(m.Ny_f),
                                    self._d_inv_sqrt_wx,
                                    self._d_inv_sqrt_wy_p,
                                    self._d_free_p,
                                    self._d_f_iface_srow,
                                    self._d_f_iface_scale,
                                ),
                            )
                        else:
                            _launch_exact_fluid_mv(fp_in[0], Rp_acc, mode=0)
                            self._k_wave_fluid_exact(
                                grid_nf_1d,
                                self._block_1d,
                                (
                                    Z,
                                    P,
                                    fp_in[0],
                                    fp_in[1],
                                    _null_or_arr(fp_out[0]),
                                    _null_or_arr(fp_out[1]),
                                    acc_z,
                                    acc_p,
                                    Rp_acc,
                                    _null_or_arr(su_in[3]),
                                    _null_or_arr(d_H0),
                                    _null_or_arr(self._d_load_p0),
                                    _null_or_arr(self._d_load_dp),
                                    np.int32(self._f_load_row_lo),
                                    np.int32(self._f_load_row_hi),
                                    d_src_table,
                                    d_step,
                                    np.int32(step_offset),
                                    np.int32(src_stride_terms),
                                    np.int32(stage_idx),
                                    sc(dt),
                                    np.int32(m.Nx),
                                    np.int32(m.Ny_f),
                                    np.int32(m.nx),
                                    sc(m.hx),
                                    self._d_inv_sqrt_wx,
                                    self._d_inv_sqrt_wy_p,
                                    _null_or_arr(self._d_inv_sqrt_wy_s),
                                    self._d_free_p,
                                    self._d_f_iface_srow,
                                    self._d_f_iface_sign,
                                ),
                            )

                def _launch_one_step(step_offset: int = 0, *, bump: bool = False) -> None:
                    _launch_rkl2_half_solid()
                    _launch_rkl2_half_fluid()
                    for s_i in range(4):
                        _launch_wave_rk4_stage(s_i, step_offset)
                    _launch_rkl2_half_solid()
                    _launch_rkl2_half_fluid()
                    if bump:
                        _launch_bump(1, 0, 0)

                if obs_mode == 0:
                    f1_sens = U1 if m.observable == "displacement" else V1
                    f2_sens = U2 if m.observable == "displacement" else V2
                    inv_wy_sens = self._d_inv_sqrt_wy_s
                    pres_hist_sens = None
                elif obs_mode == 1:
                    f1_sens = P
                    f2_sens = None
                    inv_wy_sens = self._d_inv_sqrt_wy_p
                    pres_hist_sens = d_pres_g_hist
                else:
                    f1_sens = Z
                    f2_sens = None
                    inv_wy_sens = self._d_inv_sqrt_wy_p
                    pres_hist_sens = d_pres_I_hist

                sens_grid = ((n_sensors + 127) // 128,) if n_sensors > 0 else (1,)

                def _launch_record(
                    row_offset: int = 0,
                    *,
                    zero_energy: bool = True,
                    bump: bool = False,
                ) -> None:
                    if n_sensors > 0:
                        self._k_sample(
                            sens_grid,
                            (128,),
                            (
                                f1_sens,
                                _null_or_arr(f2_sens),
                                self._d_inv_sqrt_wx,
                                inv_wy_sens,
                                self._d_sens_xbase,
                                self._d_sens_ybase,
                                self._d_sens_wx,
                                self._d_sens_wy,
                                _null_or_arr(self._d_sens_dwx),
                                _null_or_arr(self._d_sens_dwy),
                                _null_or_arr(self._d_sens_pres_val),
                                _null_or_arr(self._d_sens_pres_gx),
                                _null_or_arr(self._d_sens_pres_gy),
                                _null_or_arr(pres_hist_sens),
                                d_ring,
                                d_row,
                                d_sample_idx,
                                np.int32(row_offset),
                                np.int32(m.Nx),
                                np.int32(n_sensors),
                                np.int32(obs_mode),
                            ),
                        )
                    if do_energy:
                        if zero_energy:
                            _launch_zero_energy(row_offset, 1)
                        self._launch_energy_eval(
                            P,
                            Z,
                            d_pres_g_hist,
                            d_pres_I_hist,
                            d_energy_ring,
                            d_row,
                            d_sample_idx,
                            row_offset,
                        )
                    if bump:
                        _launch_bump(0, 1, 1)

                inv_s_host = (
                    (m.inv_sqrt_wy_s[:, None] * m.inv_sqrt_wx[None, :])
                    if (vtk_writer is not None and m.Ny_s > 0)
                    else None
                )
                inv_p_host = (
                    (m.inv_sqrt_wy_p[:, None] * m.inv_sqrt_wx[None, :])
                    if (vtk_writer is not None and m.Ny_f > 0)
                    else None
                )
                last_vtk_step = -1

                def _emit_vtk_gpu(step_now: int) -> None:
                    nonlocal last_vtk_step
                    if vtk_writer is None:
                        return
                    active_stream.synchronize()
                    if m.Ny_s > 0:
                        assert inv_s_host is not None
                        u1_h = cp.asnumpy(U1).reshape(m.Ny_s, m.Nx) * inv_s_host
                        u2_h = cp.asnumpy(U2).reshape(m.Ny_s, m.Nx) * inv_s_host
                        v1_h = cp.asnumpy(V1).reshape(m.Ny_s, m.Nx) * inv_s_host
                        v2_h = cp.asnumpy(V2).reshape(m.Ny_s, m.Nx) * inv_s_host
                    else:
                        u1_h = u2_h = v1_h = v2_h = None
                    if m.Ny_f > 0:
                        assert inv_p_host is not None
                        p_h = cp.asnumpy(P).reshape(m.Ny_f, m.Nx) * inv_p_host
                        if pres_g_steps is not None and m.pres_field is not None:
                            gk = float(pres_g_steps[step_now])
                            if gk != 0.0:
                                p_h = p_h + gk * m.pres_field
                    else:
                        p_h = None
                    vtk_writer.write_step(
                        step_now, step_now * dt, u1=u1_h, u2=u2_h, v1=v1_h, v2=v2_h, p=p_h
                    )
                    last_vtk_step = step_now

                # Initial sample t = 0
                _launch_record(0, zero_energy=True, bump=True)
                active_stream.synchronize()
                if n_sensors > 0:
                    init_host = cp.asnumpy(d_ring[0, :sample_cols])
                    if ncomp == 1:
                        histories[0][0] = init_host
                    else:
                        histories[0][0] = init_host[0::2]
                        histories[1][0] = init_host[1::2]
                if do_energy:
                    fluid_energy[0] = cp.asnumpy(d_energy_ring[0])
                _emit_vtk_gpu(0)

                if n_steps == 0:
                    return times, histories, fluid_energy, 0.0

                # Warmup once and restore exact initial state before CUDA Graph capture
                _launch_one_step(0, bump=True)
                active_stream.synchronize()
                for vec in (*solid_state_vecs, *fluid_state_vecs):
                    vec.fill(0)
                if P_init_dev is not None and P is not None:
                    P[:] = P_init_dev
                for r_vec in (R1_acc, R2_acc, Rp_acc):
                    if r_vec is not None:
                        r_vec.fill(0)
                d_step.fill(0)
                d_row.fill(0)
                d_sample_idx.fill(1)
                active_stream.synchronize()

                sample_graph = None
                batch_graph = None
                batch_samples = 1
                total_rec_samples = n_samples - 1
                rkl_s_k = s_s * ((5 if self._s_has_nondiag_damp else 1) if self._is_gll else 3)
                rkl_p_k = s_p * ((5 if self._f_has_nondiag_damp else 1) if self._is_gll else 2)
                wave_k = (
                    4
                    * (5 if self._is_gll else 2)
                    * ((1 if m.Ny_s > 0 else 0) + (1 if m.Ny_f > 0 else 0))
                )
                kernels_per_step = max(1, 2 * (rkl_s_k + rkl_p_k) + wave_k)
                if (
                    self.cuda_graphs_requested
                    and total_rec_samples > 0
                    and stride * kernels_per_step <= 4096
                ):
                    capturing = False
                    try:
                        target_steps = int(getattr(self, "_rk4_graph_target_steps", 256))
                        max_batch_nodes = max(1, 4096 // max(1, stride * kernels_per_step))
                        target_batch = max(
                            1,
                            min(
                                chunk_rows,
                                total_rec_samples,
                                max(1, target_steps // max(1, stride)),
                                max_batch_nodes,
                            ),
                        )
                        active_stream.begin_capture()
                        capturing = True
                        if do_energy:
                            _launch_zero_energy(0, 1)
                        for s_off in range(stride):
                            _launch_one_step(s_off, bump=False)
                        _launch_record(0, zero_energy=False, bump=False)
                        _launch_bump(stride, 1, 1)
                        sample_graph = active_stream.end_capture()
                        capturing = False

                        if target_batch > 1:
                            batch_samples = target_batch
                            active_stream.begin_capture()
                            capturing = True
                            if do_energy:
                                _launch_zero_energy(0, batch_samples)
                            for r_off in range(batch_samples):
                                base_off = r_off * stride
                                for k in range(stride):
                                    _launch_one_step(base_off + k, bump=False)
                                _launch_record(r_off, zero_energy=False, bump=False)
                            _launch_bump(batch_samples * stride, batch_samples, batch_samples)
                            batch_graph = active_stream.end_capture()
                            capturing = False
                    except Exception as exc:
                        if capturing:
                            with contextlib.suppress(Exception):
                                active_stream.end_capture()
                        warn(
                            f"RKL2-split CUDA Graph capture unavailable ({exc}); "
                            "falling back to direct matrix-free CUDA launches."
                        )
                        sample_graph = None
                        batch_graph = None
                        batch_samples = 1
                        self.used_cuda_graphs = False

                save_every_eff = max(1, int(save_every))
                next_vtk_step = save_every_eff if vtk_writer is not None else n_steps + 1
                rep = report_every if report_every is not None else max(1, n_steps // 10)
                next_report = rep
                samples_done = 0
                pending = 0
                write_cursor = 1

                def _flush_ring() -> None:
                    nonlocal pending, write_cursor
                    if pending == 0:
                        return
                    active_stream.synchronize()
                    if n_sensors > 0:
                        vals_h = cp.asnumpy(d_ring[:pending, :sample_cols])
                        end = write_cursor + pending
                        if ncomp == 1:
                            histories[0][write_cursor:end] = vals_h
                        else:
                            histories[0][write_cursor:end] = vals_h[:, 0::2]
                            histories[1][write_cursor:end] = vals_h[:, 1::2]
                    if do_energy:
                        fluid_energy[write_cursor : write_cursor + pending] = cp.asnumpy(
                            d_energy_ring[:pending]
                        )
                    write_cursor += pending
                    pending = 0
                    d_row.fill(0)

                def _check_finite(step_now: int) -> None:
                    for vec in (*solid_state_vecs, *fluid_state_vecs):
                        if not bool(cp.isfinite(vec).all()):
                            raise FloatingPointError(
                                f"Non-finite GPU RKL2-split state at step {step_now}/{n_steps}"
                            )

                t_loop = pytime.perf_counter()
                while samples_done < total_rec_samples:
                    remaining_total = total_rec_samples - samples_done
                    remaining_ring = chunk_rows - pending
                    step_base = samples_done * stride
                    steps_to_vtk = next_vtk_step - step_base
                    if (
                        batch_graph is not None
                        and remaining_total >= batch_samples
                        and remaining_ring >= batch_samples
                        and (vtk_writer is None or steps_to_vtk >= batch_samples * stride)
                    ):
                        batch_graph.launch(stream=active_stream)
                        self.used_cuda_graphs = True
                        samples_done += batch_samples
                        pending += batch_samples
                    elif sample_graph is not None and (
                        vtk_writer is None or steps_to_vtk >= stride
                    ):
                        sample_graph.launch(stream=active_stream)
                        self.used_cuda_graphs = True
                        samples_done += 1
                        pending += 1
                    else:
                        for s_off in range(stride):
                            _launch_one_step(s_off, bump=False)
                            step_cur = step_base + s_off + 1
                            if vtk_writer is not None and step_cur == next_vtk_step:
                                _emit_vtk_gpu(step_cur)
                                next_vtk_step += save_every_eff
                        _launch_record(0, zero_energy=True, bump=False)
                        _launch_bump(stride, 1, 1)
                        samples_done += 1
                        pending += 1

                    step_now = samples_done * stride
                    if vtk_writer is not None and step_now == next_vtk_step:
                        _emit_vtk_gpu(step_now)
                        next_vtk_step += save_every_eff
                    if pending >= chunk_rows:
                        _flush_ring()
                    if step_now >= next_report or samples_done == total_rec_samples:
                        _flush_ring()
                        _check_finite(step_now)
                        if log_func is not None and step_now >= next_report:
                            elapsed = pytime.perf_counter() - t_loop
                            eta = elapsed / step_now * (n_steps - step_now)
                            log_func(
                                f"  [{100.0 * step_now / n_steps:5.1f}%]  "
                                f"step {step_now}/{n_steps} (RKL2 s=({s_s},{s_p}))  "
                                f"elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                            )
                            while next_report <= step_now:
                                next_report += rep

                tail_base = total_rec_samples * stride
                tail_steps = n_steps - tail_base
                for t_off in range(tail_steps):
                    _launch_one_step(t_off, bump=False)
                    step_cur = tail_base + t_off + 1
                    if vtk_writer is not None and step_cur == next_vtk_step:
                        _emit_vtk_gpu(step_cur)
                        next_vtk_step += save_every_eff
                if tail_steps > 0:
                    _launch_bump(tail_steps, 0, 0)
                    active_stream.synchronize()
                    _check_finite(n_steps)
                if vtk_writer is not None and last_vtk_step != n_steps:
                    _emit_vtk_gpu(n_steps)
                _flush_ring()
                active_stream.synchronize()
                loop_seconds = pytime.perf_counter() - t_loop

        return times, histories, fluid_energy, loop_seconds
