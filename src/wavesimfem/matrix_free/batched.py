"""Concurrent 3D-grid CUDA batched parameter sweep engine."""

from __future__ import annotations

import contextlib
import math
import time as pytime
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from wavesimfem._publishing import MatrixFreeAcousticResult, MatrixFreeSolveResult
from wavesimfem.config import flatten_config, parse_and_resolve_config
from wavesimfem.device import DeviceInfo
from wavesimfem.materials import sampled_time_grid
from wavesimfem.matrix_free.bounds import (
    _batched_lanczos_max_eig,
    _central_diff_dt_limit,
    _exact_1d_coupling_spectral_norm,
    matrix_free_gershgorin_bounds,
    matrix_free_lanczos_bounds,
)
from wavesimfem.matrix_free.cuda import MatrixFreeCUDAExecutor, _null_or_arr
from wavesimfem.matrix_free.model import (
    StructuredWaveModel,
    _normalize_precision,
    _precompute_source_table,
    build_matrix_free_model,
)
from wavesimfem.matrix_free.runner import _resolve_mf_device, solve_matrix_free
from wavesimfem.numerics import RK4_STABILITY_RADIUS
from wavesimfem.reporting import warn
from wavesimfem.storage import HISTORY_CHUNK_BYTES, all_finite_history

__all__ = [
    "BatchedMatrixFreeCUDAExecutor",
    "run_batched_sweep",
]


class BatchedMatrixFreeCUDAExecutor:
    """Concurrent 3D-grid (``blockIdx.z``) CUDA executor for ``B`` topology-compatible models."""

    def __init__(
        self,
        models: Sequence[StructuredWaveModel],
        device_info: DeviceInfo,
        precision: str = "double",
        *,
        cuda_graphs: bool = True,
    ) -> None:
        import cupy as cp

        from wavesimfem.matrix_free.kernels import (
            BLOCK_THREADS,
            block_threads,
            compile_cuda_module,
            tile_dims,
        )

        if not models:
            raise ValueError("BatchedMatrixFreeCUDAExecutor requires at least one model")
        self.models = list(models)
        self.B = len(self.models)
        self.m0 = self.models[0]
        m0 = self.m0
        for idx_m, m in enumerate(self.models[1:], start=1):
            if (
                m.degree != m0.degree
                or m.nx != m0.nx
                or m.Ny_s != m0.Ny_s
                or m.Ny_f != m0.Ny_f
                or m.ny_s_cells != m0.ny_s_cells
                or m.ny_f_cells != m0.ny_f_cells
                or bool(m.field_layout) != bool(m0.field_layout)
                or m.observable != m0.observable
                or len(m.sensor_x) != len(m0.sensor_x)
                or tuple(m.interfaces) != tuple(m0.interfaces)
                or not np.array_equal(m.s_cell_node_base, m0.s_cell_node_base)
                or not np.array_equal(m.f_cell_node_base, m0.f_cell_node_base)
            ):
                raise ValueError(
                    f"BatchedMatrixFreeCUDAExecutor model[{idx_m}] does not share topology, "
                    "slab layout, interfaces, or sensor observable with model[0]"
                )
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
        self._scalar = np.float32 if self.dtype == np.dtype(np.float32) else np.float64
        self._block_2d = (BLOCK_THREADS,)
        dev_props = cp.cuda.runtime.getDeviceProperties(self.device_id)
        self._sm_count = int(dev_props["multiProcessorCount"])
        self._max_grid_z = int(dev_props["maxGridSize"][2])
        if len(self.models) > self._max_grid_z:
            raise ValueError(f"Batch size {self.B} exceeds CUDA maxGridSize.z ({self._max_grid_z})")

        def _auto_tile_thin(ny_nodes: int, ny_cells: int) -> bool:
            if ny_nodes <= 0 or ny_cells <= 0:
                return False
            bx0, by0 = tile_dims(m0.degree, tile_thin=False)
            std_blocks = ((m0.Nx + bx0 - 1) // bx0) * ((ny_nodes + by0 - 1) // by0) * self.B
            return bool(std_blocks < self._sm_count)

        self._tile_thin_s = _auto_tile_thin(m0.Ny_s, m0.ny_s_cells)
        self._tile_thin_f = _auto_tile_thin(m0.Ny_f, m0.ny_f_cells)
        self._tile_bx_s, self._tile_by_s = tile_dims(m0.degree, tile_thin=self._tile_thin_s)
        self._tile_bx_f, self._tile_by_f = tile_dims(m0.degree, tile_thin=self._tile_thin_f)
        self._block_s = (block_threads(tile_thin=self._tile_thin_s),)
        self._block_f = (block_threads(tile_thin=self._tile_thin_f),)

        has_s_visco = any(bool(m.Ny_s > 0 and np.any(m.s_cell_has_visco)) for m in self.models)
        has_s_gx = any(
            bool(m.Ny_s > 0 and (m.alpha_sp > 0.0 or m.beta_sp > 0.0) and np.any(m.col_has_gx))
            for m in self.models
        )
        has_s_gy = any(
            bool(m.Ny_s > 0 and (m.alpha_sp > 0.0 or m.beta_sp > 0.0) and np.any(m.s_cell_has_gy))
            for m in self.models
        )
        has_s_mono = any(
            bool(
                m.Ny_s > 0
                and (
                    np.any(m.s_cell_D[:, 2] != 0.0)
                    or np.any(m.s_cell_D[:, 4] != 0.0)
                    or np.any(m.s_cell_Dv[:, 2] != 0.0)
                    or np.any(m.s_cell_Dv[:, 4] != 0.0)
                )
            )
            for m in self.models
        )
        has_f_dir = any(bool(m.Ny_f > 0 and np.any(m.free_p_mask == 0)) for m in self.models)
        has_f_rad = any(
            bool(
                m.Ny_f > 0
                and (
                    np.any(m.rad_horiz != 0.0)
                    or np.any(m.rad_left != 0.0)
                    or np.any(m.rad_right != 0.0)
                )
            )
            for m in self.models
        )
        self._solid_has_damping = any(m.solid_has_damping for m in self.models)
        self._fluid_has_damping = any(m.fluid_has_damping for m in self.models)
        mod_kwargs = {
            "has_s_visco": has_s_visco,
            "has_s_gx": has_s_gx,
            "has_s_gy": has_s_gy,
            "has_s_mono": has_s_mono,
            "has_f_dir": has_f_dir,
            "has_f_rad": has_f_rad,
            "has_iface": bool(m0.n_ifaces > 0),
            "batched": True,
        }
        if m0.Ny_s > 0 and m0.Ny_f > 0 and self._tile_thin_s != self._tile_thin_f:
            self._mod_s = compile_cuda_module(
                m0.degree,
                self.dtype.name,
                self.device_id,
                tile_thin=self._tile_thin_s,
                **mod_kwargs,
            )
            self._mod_f = compile_cuda_module(
                m0.degree,
                self.dtype.name,
                self.device_id,
                tile_thin=self._tile_thin_f,
                **mod_kwargs,
            )
            self._mod = self._mod_f
        else:
            active_thin = self._tile_thin_s if m0.Ny_s > 0 else self._tile_thin_f
            self._mod = compile_cuda_module(
                m0.degree, self.dtype.name, self.device_id, tile_thin=active_thin, **mod_kwargs
            )
            self._mod_s = self._mod
            self._mod_f = self._mod

        self._k_solid = self._mod_s.get_function("solid_rk4_stage")
        self._k_fluid = self._mod_f.get_function("fluid_rk4_stage")
        self._k_solid_cd2 = self._mod_s.get_function("solid_cd2_step")
        self._k_fluid_cd2 = self._mod_f.get_function("fluid_cd2_step")
        self._k_solid_mv = self._mod_s.get_function("solid_scaled_matvec")
        self._k_fluid_mv = self._mod_f.get_function("fluid_scaled_matvec")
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
        if arr is None:
            return None
        target = self.dtype if dtype is None else dtype
        out = cp.asarray(np.ascontiguousarray(arr, dtype=target))
        if np.issubdtype(out.dtype, np.floating) and not bool(cp.isfinite(out).all()):
            raise ValueError(
                f"Batched matrix-free device array exceeds requested precision ({self.precision})"
            )
        return out

    def _stack_opt(
        self,
        cp: Any,
        arrs: list[np.ndarray | None],
        shape: tuple[int, ...],
        dtype: Any | None = None,
    ) -> Any:
        if all(a is None for a in arrs):
            return None
        target = self.dtype if dtype is None else dtype
        buf = np.zeros((self.B, *shape), dtype=target)
        for b, a in enumerate(arrs):
            if a is not None:
                buf[b] = a
        return self._to_dev(cp, buf, target)

    def _upload_static(self, cp: Any) -> None:
        m0 = self.m0
        ms = self.models
        dt = self.dtype

        self._d_hx = self._to_dev(cp, np.array([m.hx for m in ms], dtype=np.float64), dt)
        self._d_alpha_sp = self._to_dev(
            cp, np.array([m.alpha_sp for m in ms], dtype=np.float64), dt
        )
        self._d_beta_sp = self._to_dev(cp, np.array([m.beta_sp for m in ms], dtype=np.float64), dt)
        self._d_inv_sqrt_wx = self._to_dev(cp, np.stack([m.inv_sqrt_wx for m in ms], axis=0), dt)
        self._d_inv_sqrt_wy_s = (
            self._to_dev(cp, np.stack([m.inv_sqrt_wy_s for m in ms], axis=0), dt)
            if m0.Ny_s > 0
            else None
        )
        self._d_inv_sqrt_wy_p = (
            self._to_dev(cp, np.stack([m.inv_sqrt_wy_p for m in ms], axis=0), dt)
            if m0.Ny_f > 0
            else None
        )
        self._d_col_has_gx = self._to_dev(cp, np.stack([m.col_has_gx for m in ms], axis=0), np.int8)
        self._d_sx_m = self._to_dev(cp, np.stack([m.sx_m for m in ms], axis=0), dt)
        self._d_sx_k = self._to_dev(cp, np.stack([m.sx_k for m in ms], axis=0), dt)
        self._d_sx_g = self._to_dev(cp, np.stack([m.sx_g for m in ms], axis=0), dt)

        def _compact_batched_loads(
            pairs: list[tuple[np.ndarray | None, np.ndarray | None]], ny: int
        ) -> tuple[Any, Any, int, int]:
            nz_mask = np.zeros(ny, dtype=bool)
            for a, b in pairs:
                if a is not None:
                    nz_mask |= np.any(a != 0.0, axis=1)
                if b is not None:
                    nz_mask |= np.any(b != 0.0, axis=1)
            if not np.any(nz_mask):
                return None, None, 0, -1
            nz_rows = np.flatnonzero(nz_mask)
            lo, hi = int(nz_rows[0]), int(nz_rows[-1])
            band = hi - lo + 1
            da = self._stack_opt(
                cp,
                [a[lo : hi + 1, :] if a is not None else None for a, _ in pairs],
                (band, m0.Nx),
                dt,
            )
            db = self._stack_opt(
                cp,
                [b[lo : hi + 1, :] if b is not None else None for _, b in pairs],
                (band, m0.Nx),
                dt,
            )
            return da, db, lo, hi

        if m0.Ny_s > 0:
            self._d_s_cell_lo = self._to_dev(cp, m0.s_cell_lo, np.int32)
            self._d_s_cell_hi = self._to_dev(cp, m0.s_cell_hi, np.int32)
            self._d_s_cell_node_base = self._to_dev(cp, m0.s_cell_node_base, np.int32)
            self._d_s_iface_frow = self._to_dev(cp, m0.s_iface_fluid_row, np.int32)
            self._d_s_iface_slot = self._to_dev(cp, m0.s_iface_slot, np.int32)
            self._d_s_iface_sign = self._to_dev(cp, m0.s_iface_sign, dt)

            self._d_s_cell_hy = self._to_dev(cp, np.stack([m.s_cell_hy for m in ms], axis=0), dt)
            self._d_s_cell_rho = self._to_dev(cp, np.stack([m.s_cell_rho for m in ms], axis=0), dt)
            self._d_s_cell_D = self._to_dev(cp, np.stack([m.s_cell_D for m in ms], axis=0), dt)
            self._d_s_cell_Dv = self._to_dev(cp, np.stack([m.s_cell_Dv for m in ms], axis=0), dt)
            self._d_s_cell_has_visco = self._to_dev(
                cp, np.stack([m.s_cell_has_visco for m in ms], axis=0), np.int8
            )
            self._d_s_cell_has_gy = self._to_dev(
                cp, np.stack([m.s_cell_has_gy for m in ms], axis=0), np.int8
            )
            self._d_s_sy_m = self._to_dev(cp, np.stack([m.s_sy_m for m in ms], axis=0), dt)
            self._d_s_sy_k = self._to_dev(cp, np.stack([m.s_sy_k for m in ms], axis=0), dt)
            self._d_s_sy_g = self._to_dev(cp, np.stack([m.s_sy_g for m in ms], axis=0), dt)
            (
                self._d_load_u1,
                self._d_load_u2,
                self._s_load_row_lo,
                self._s_load_row_hi,
            ) = _compact_batched_loads([(m.load_u1, m.load_u2) for m in ms], m0.Ny_s)
            self._grid_s = (
                (m0.Nx + self._tile_bx_s - 1) // self._tile_bx_s,
                (m0.Ny_s + self._tile_by_s - 1) // self._tile_by_s,
                self.B,
            )

        if m0.Ny_f > 0:
            self._d_f_cell_lo = self._to_dev(cp, m0.f_cell_lo, np.int32)
            self._d_f_cell_hi = self._to_dev(cp, m0.f_cell_hi, np.int32)
            self._d_f_cell_node_base = self._to_dev(cp, m0.f_cell_node_base, np.int32)
            self._d_f_iface_slot = self._to_dev(cp, m0.f_iface_slot, np.int32)
            self._d_f_iface_sign = self._to_dev(cp, m0.f_iface_sign, dt)

            self._d_free_p = self._to_dev(
                cp, np.stack([m.free_p_mask for m in ms], axis=0), np.int8
            )
            self._d_f_cell_hy = self._to_dev(cp, np.stack([m.f_cell_hy for m in ms], axis=0), dt)
            self._d_f_cell_inv_K = self._to_dev(
                cp, np.stack([m.f_cell_inv_K for m in ms], axis=0), dt
            )
            self._d_f_cell_inv_rho = self._to_dev(
                cp, np.stack([m.f_cell_inv_rho for m in ms], axis=0), dt
            )
            self._d_f_cell_has_gy = self._to_dev(
                cp, np.stack([m.f_cell_has_gy for m in ms], axis=0), np.int8
            )
            self._d_f_sy_m = self._to_dev(cp, np.stack([m.f_sy_m for m in ms], axis=0), dt)
            self._d_f_sy_k = self._to_dev(cp, np.stack([m.f_sy_k for m in ms], axis=0), dt)
            self._d_rad_horiz = self._to_dev(cp, np.stack([m.rad_horiz for m in ms], axis=0), dt)
            self._d_rad_left = self._to_dev(cp, np.stack([m.rad_left for m in ms], axis=0), dt)
            self._d_rad_right = self._to_dev(cp, np.stack([m.rad_right for m in ms], axis=0), dt)
            (
                self._d_load_p0,
                self._d_load_dp,
                self._f_load_row_lo,
                self._f_load_row_hi,
            ) = _compact_batched_loads([(m.load_p0, m.load_dp) for m in ms], m0.Ny_f)
            self._d_pres_field = self._stack_opt(
                cp, [m.pres_field for m in ms], (m0.Ny_f, m0.Nx), dt
            )
            self._grid_f = (
                (m0.Nx + self._tile_bx_f - 1) // self._tile_bx_f,
                (m0.Ny_f + self._tile_by_f - 1) // self._tile_by_f,
                self.B,
            )

        n_s = len(m0.sensor_x)
        p1 = m0.degree + 1
        if n_s > 0:
            self._d_sens_xbase = self._to_dev(
                cp, np.stack([m.sens_xbase for m in ms], axis=0), np.int32
            )
            self._d_sens_ybase = self._to_dev(
                cp, np.stack([m.sens_ybase for m in ms], axis=0), np.int32
            )
            self._d_sens_wx = self._to_dev(cp, np.stack([m.sens_wx for m in ms], axis=0), dt)
            self._d_sens_wy = self._to_dev(cp, np.stack([m.sens_wy for m in ms], axis=0), dt)
            self._d_sens_dwx = self._stack_opt(cp, [m.sens_dwx for m in ms], (n_s, p1), dt)
            self._d_sens_dwy = self._stack_opt(cp, [m.sens_dwy for m in ms], (n_s, p1), dt)
            self._d_sens_pres_val = self._stack_opt(cp, [m.sens_pres_val for m in ms], (n_s,), dt)
            self._d_sens_pres_gx = self._stack_opt(cp, [m.sens_pres_grad_x for m in ms], (n_s,), dt)
            self._d_sens_pres_gy = self._stack_opt(cp, [m.sens_pres_grad_y for m in ms], (n_s,), dt)

    def _batched_solid_matvec(self, x_batch: Any, *, mode: int) -> Any:
        import cupy as cp

        m0 = self.m0
        ns = m0.Ny_s * m0.Nx
        x1 = cp.ascontiguousarray(x_batch[:, :ns], dtype=self.dtype)
        x2 = cp.ascontiguousarray(x_batch[:, ns:], dtype=self.dtype)
        y1 = cp.empty((self.B, ns), dtype=self.dtype)
        y2 = cp.empty((self.B, ns), dtype=self.dtype)
        self._k_solid_mv(
            self._grid_s,
            self._block_s,
            (
                x1,
                x2,
                y1,
                y2,
                np.int32(mode),
                np.int32(m0.Nx),
                np.int32(m0.Ny_s),
                np.int32(m0.nx),
                self._d_hx,
                self._d_alpha_sp,
                self._d_beta_sp,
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
                np.int32(m0.ny_s_cells),
            ),
        )
        out = cp.concatenate([y1, y2], axis=1)
        return out.astype(cp.float64, copy=False) if self.dtype == np.dtype(np.float32) else out

    def _batched_fluid_matvec(self, x_batch: Any, *, mode: int) -> Any:
        import cupy as cp

        m0 = self.m0
        nf = m0.Ny_f * m0.Nx
        x = cp.ascontiguousarray(x_batch, dtype=self.dtype)
        y = cp.empty((self.B, nf), dtype=self.dtype)
        self._k_fluid_mv(
            self._grid_f,
            self._block_f,
            (
                x,
                y,
                np.int32(mode),
                np.int32(m0.Nx),
                np.int32(m0.Ny_f),
                np.int32(m0.nx),
                self._d_hx,
                self._d_alpha_sp,
                self._d_beta_sp,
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
                np.int32(m0.ny_f_cells),
            ),
        )
        return y.astype(cp.float64, copy=False) if self.dtype == np.dtype(np.float32) else y

    def compute_lanczos_bounds(
        self,
        *,
        max_iter: int = 64,
        tol: float = 1e-6,
        safety: float = 1.01,
    ) -> list[dict[str, float]]:
        """Compute certified Lanczos spectral bounds for all ``B`` models concurrently on GPU."""
        import cupy as cp

        m0 = self.m0
        gersh_list = [matrix_free_gershgorin_bounds(m) for m in self.models]
        rng = np.random.default_rng(20250101)
        is_fp32 = self.dtype == np.dtype(np.float32)
        tol_gpu = max(tol, 1e-4) if is_fp32 else tol

        def _init_vec_2d(ny: int, nx_nodes: int) -> np.ndarray:
            y_alt = (-1.0) ** np.arange(ny, dtype=np.float64)[:, None]
            x_alt = (-1.0) ** np.arange(nx_nodes, dtype=np.float64)[None, :]
            return rng.standard_normal((ny, nx_nodes)) + 0.5 * (y_alt * x_alt)

        bk_s = [0.0] * self.B
        bd_s = [0.0] * self.B
        bk_p = [0.0] * self.B
        bd_p = [0.0] * self.B

        with self.device_context():
            if m0.Ny_s > 0:
                v0_s_1 = np.stack(
                    [_init_vec_2d(m0.Ny_s, m0.Nx), _init_vec_2d(m0.Ny_s, m0.Nx)], axis=0
                ).ravel()
                v0_s_dev = cp.broadcast_to(
                    cp.asarray(v0_s_1, dtype=cp.float64)[None, :], (self.B, v0_s_1.size)
                ).copy()
                bk_s = _batched_lanczos_max_eig(
                    lambda x: self._batched_solid_matvec(x, mode=0),
                    v0_s_dev,
                    cp,
                    [g["stiffness_solid"] for g in gersh_list],
                    max_iter=max_iter,
                    tol=tol_gpu,
                    safety=safety,
                )
                if self._solid_has_damping and any(g["damping_solid"] > 0.0 for g in gersh_list):
                    bd_s = _batched_lanczos_max_eig(
                        lambda x: self._batched_solid_matvec(x, mode=1),
                        v0_s_dev,
                        cp,
                        [
                            g["damping_solid"] if m.solid_has_damping else 0.0
                            for m, g in zip(self.models, gersh_list, strict=True)
                        ],
                        max_iter=max_iter,
                        tol=tol_gpu,
                        safety=safety,
                    )

            if m0.Ny_f > 0 and any(m.n_fluid_dofs > 0 for m in self.models):
                base_f = _init_vec_2d(m0.Ny_f, m0.Nx)
                v0_f_h = np.stack(
                    [(base_f * m.free_p_mask.astype(np.float64)).ravel() for m in self.models],
                    axis=0,
                )
                v0_f_dev = cp.asarray(v0_f_h, dtype=cp.float64)
                bk_p = _batched_lanczos_max_eig(
                    lambda x: self._batched_fluid_matvec(x, mode=0),
                    v0_f_dev,
                    cp,
                    [g["stiffness_fluid"] for g in gersh_list],
                    max_iter=max_iter,
                    tol=tol_gpu,
                    safety=safety,
                )
                if self._fluid_has_damping and any(g["damping_fluid"] > 0.0 for g in gersh_list):
                    bd_p = _batched_lanczos_max_eig(
                        lambda x: self._batched_fluid_matvec(x, mode=1),
                        v0_f_dev,
                        cp,
                        [
                            g["damping_fluid"] if m.fluid_has_damping else 0.0
                            for m, g in zip(self.models, gersh_list, strict=True)
                        ],
                        max_iter=max_iter,
                        tol=tol_gpu,
                        safety=safety,
                    )

        out: list[dict[str, float]] = []
        for b, (m, g) in enumerate(zip(self.models, gersh_list, strict=True)):
            g_c = _exact_1d_coupling_spectral_norm(m, g["coupling"]) if m.n_ifaces > 0 else 0.0
            k_max = max(bk_s[b], bk_p[b])
            d_max = max(bd_s[b], bd_p[b])
            if not m.field_layout:
                radius = max(math.sqrt(bk_s[b]), bd_s[b])
            else:
                radius = 0.5 * (d_max + g_c + math.hypot(d_max + g_c, 2.0 * math.sqrt(k_max)))
            dt_lim = float(RK4_STABILITY_RADIUS / radius) if radius > 0.0 else float("inf")
            out.append(
                {
                    "stiffness": float(k_max),
                    "stiffness_solid": float(bk_s[b]),
                    "stiffness_fluid": float(bk_p[b]),
                    "damping": float(d_max),
                    "damping_solid": float(bd_s[b]),
                    "damping_fluid": float(bd_p[b]),
                    "coupling": float(g_c),
                    "radius": float(radius),
                    "dt_limit": dt_lim,
                    "gershgorin_dt_limit": float(g["dt_limit"]),
                }
            )
        return out

    def _prepare_batched_sources(
        self,
        cp: Any,
        dt: float,
        n_steps: int,
        stride: int,
        n_samples: int,
        *,
        n_stages: int,
    ) -> tuple[Any, int, int, Any, Any, int]:
        dt_t = self.dtype
        tables: list[np.ndarray] = []
        pg_list: list[np.ndarray | None] = []
        pi_list: list[np.ndarray | None] = []
        sample_steps = np.arange(n_samples, dtype=np.int64) * stride
        for m in self.models:
            st, pg, pi = _precompute_source_table(
                m.cfg, dt, n_steps, m.field_layout, n_stages=n_stages
            )
            tables.append(st[:, 0, :] if n_stages == 1 else st)
            if pg is not None and pi is not None:
                pg_list.append(pg[sample_steps])
                pi_list.append(pi[sample_steps])
            else:
                pg_list.append(None)
                pi_list.append(None)

        max_terms = max(int(t.shape[-1]) for t in tables)
        if n_stages == 1:
            stacked = np.zeros((self.B, max(n_steps, 1), max_terms), dtype=dt_t)
            for b, t in enumerate(tables):
                if n_steps > 0:
                    stacked[b, :n_steps, : t.shape[-1]] = t
            src_b_stride = max(n_steps, 1) * max_terms
        else:
            stacked = np.zeros((self.B, max(n_steps, 1), n_stages, max_terms), dtype=dt_t)
            for b, t in enumerate(tables):
                if n_steps > 0:
                    stacked[b, :n_steps, :, : t.shape[-1]] = t
            src_b_stride = max(n_steps, 1) * n_stages * max_terms

        d_src_table = self._to_dev(cp, stacked, dt_t)
        d_pg = self._stack_opt(cp, pg_list, (n_samples,), dt_t)
        d_pi = self._stack_opt(cp, pi_list, (n_samples,), dt_t)
        return d_src_table, max_terms, src_b_stride, d_pg, d_pi, n_samples

    def run(
        self,
        dt: float,
        n_steps: int,
        stride: int,
        *,
        integrator: str = "rk4",
        record_energy: bool = True,
    ) -> tuple[np.ndarray, list[list[np.ndarray]], list[np.ndarray], float]:
        """Run all ``B`` models concurrently on GPU with CUDA Graphs."""
        if integrator == "central_diff":
            return self._run_central_diff(dt, n_steps, stride, record_energy=record_energy)
        if integrator != "rk4":
            raise ValueError(f"Unknown integrator {integrator!r}; choose 'rk4' or 'central_diff'")
        import cupy as cp

        m0 = self.m0
        self.used_cuda_graphs = False
        B = self.B
        dt_t = self.dtype
        sc = self._scalar
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m0.observable == "pressure" else 2
        n_sensors = len(m0.sensor_x)
        obs_mode = (
            0
            if m0.observable in ("displacement", "velocity")
            else (1 if m0.observable == "pressure" else 2)
        )
        do_energy = bool(record_energy and m0.Ny_f > 0)
        histories = [
            [np.zeros((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)] for _ in range(B)
        ]
        fluid_energies = [np.zeros((n_samples, 2), dtype=np.float64) for _ in range(B)]

        sample_cols = ncomp * n_sensors
        sample_bytes = max(1, B * (sample_cols * dt_t.itemsize + (16 if do_energy else 0)))
        chunk_rows = int(min(max(1, n_samples - 1), max(1, HISTORY_CHUNK_BYTES // sample_bytes)))

        with self.device_context():
            active_stream = cp.cuda.Stream(non_blocking=True)
            with active_stream:
                (
                    d_src_table,
                    src_stride_terms,
                    src_b_stride,
                    d_pres_g_hist,
                    d_pres_I_hist,
                    pres_hist_b_stride,
                ) = self._prepare_batched_sources(cp, dt, n_steps, stride, n_samples, n_stages=4)

                ns = m0.Ny_s * m0.Nx
                nf = m0.Ny_f * m0.Nx
                if m0.Ny_s > 0:
                    U1, U2, V1, V2 = (cp.zeros((B, ns), dtype=dt_t) for _ in range(4))
                    U1_a, U2_a, V1_a, V2_a = (cp.zeros((B, ns), dtype=dt_t) for _ in range(4))
                    U1_b, U2_b, V1_b, V2_b = (cp.zeros((B, ns), dtype=dt_t) for _ in range(4))
                    acc_u1, acc_u2, acc_v1, acc_v2 = (
                        cp.zeros((B, ns), dtype=dt_t) for _ in range(4)
                    )
                    solid_state_vecs = (U1, U2, V1, V2)
                else:
                    U1 = U2 = V1 = V2 = None
                    U1_a = U2_a = V1_a = V2_a = None
                    U1_b = U2_b = V1_b = V2_b = None
                    acc_u1 = acc_u2 = acc_v1 = acc_v2 = None
                    solid_state_vecs = ()

                need_p_int = bool(
                    m0.Ny_f > 0 and (m0.observable == "particle_velocity" or do_energy)
                )
                if m0.Ny_f > 0:
                    P, W = (cp.zeros((B, nf), dtype=dt_t) for _ in range(2))
                    P_a, W_a = (cp.zeros((B, nf), dtype=dt_t) for _ in range(2))
                    P_b, W_b = (cp.zeros((B, nf), dtype=dt_t) for _ in range(2))
                    acc_p, acc_w = (cp.zeros((B, nf), dtype=dt_t) for _ in range(2))
                    if need_p_int:
                        P_int = cp.zeros((B, nf), dtype=dt_t)
                        acc_I = cp.zeros((B, nf), dtype=dt_t)
                        fluid_state_vecs = (P, W, P_int)
                    else:
                        P_int = None
                        acc_I = None
                        fluid_state_vecs = (P, W)
                else:
                    P = W = P_int = P_a = W_a = P_b = W_b = acc_p = acc_w = acc_I = None
                    fluid_state_vecs = ()

                d_au2_iface = (
                    cp.zeros((B, m0.n_ifaces * m0.Nx), dtype=dt_t) if m0.n_ifaces > 0 else None
                )
                d_ring = cp.zeros((B, chunk_rows, max(1, sample_cols)), dtype=dt_t)
                d_energy_ring = (
                    cp.zeros((B, chunk_rows, 2), dtype=cp.float64) if do_energy else None
                )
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
                    zgrid = ((count + 127) // 128, 1, B)
                    self._k_zero_e(
                        zgrid,
                        (128,),
                        (
                            d_energy_ring,
                            d_row,
                            np.int32(row_offset),
                            np.int32(count),
                            np.int32(chunk_rows),
                        ),
                    )

                def _launch_stage(stage_idx: int, step_offset: int = 0) -> None:
                    if stage_idx == 0:
                        su_in, su_out = (U1, U2, V1, V2), (U1_a, U2_a, V1_a, V2_a)
                        fp_in, fp_out = (P, W), (P_a, W_a, P_int)
                    elif stage_idx == 1:
                        su_in, su_out = (U1_a, U2_a, V1_a, V2_a), (U1_b, U2_b, V1_b, V2_b)
                        fp_in, fp_out = (P_a, W_a), (P_b, W_b, P_int)
                    elif stage_idx == 2:
                        su_in, su_out = (U1_b, U2_b, V1_b, V2_b), (U1_a, U2_a, V1_a, V2_a)
                        fp_in, fp_out = (P_b, W_b), (P_a, W_a, P_int)
                    else:
                        su_in, su_out = (U1_a, U2_a, V1_a, V2_a), (U1, U2, V1, V2)
                        fp_in, fp_out = (P_a, W_a), (P, W, P_int)

                    if m0.Ny_s > 0:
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
                                su_out[0],
                                su_out[1],
                                su_out[2],
                                su_out[3],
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
                                np.int32(m0.Nx),
                                np.int32(m0.Ny_s),
                                np.int32(m0.nx),
                                self._d_hx,
                                self._d_alpha_sp,
                                self._d_beta_sp,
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
                                np.int32(1 if self._solid_has_damping else 0),
                                sc(0.0),
                                np.int32(m0.Ny_f),
                                np.int32(m0.ny_s_cells),
                                np.int32(m0.n_ifaces),
                                np.int64(src_b_stride),
                            ),
                        )

                    if m0.Ny_f > 0:
                        self._k_fluid(
                            self._grid_f,
                            self._block_f,
                            (
                                P,
                                W,
                                _null_or_arr(P_int),
                                fp_in[0],
                                fp_in[1],
                                fp_out[0],
                                fp_out[1],
                                _null_or_arr(fp_out[2]),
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
                                np.int32(m0.Nx),
                                np.int32(m0.Ny_f),
                                np.int32(m0.nx),
                                self._d_hx,
                                self._d_alpha_sp,
                                self._d_beta_sp,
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
                                np.int32(1 if self._fluid_has_damping else 0),
                                sc(0.0),
                                sc(0.0),
                                np.int32(m0.ny_f_cells),
                                np.int32(m0.n_ifaces),
                                np.int64(src_b_stride),
                            ),
                        )

                def _launch_one_step(step_offset: int = 0, *, bump: bool = False) -> None:
                    for s_i in range(4):
                        _launch_stage(s_i, step_offset)
                    if bump:
                        _launch_bump(1, 0, 0)

                if obs_mode == 0:
                    f1_sens = U1 if m0.observable == "displacement" else V1
                    f2_sens = U2 if m0.observable == "displacement" else V2
                    inv_wy_sens = self._d_inv_sqrt_wy_s
                    pres_hist_sens = None
                    ny_field_sens = m0.Ny_s
                elif obs_mode == 1:
                    f1_sens, f2_sens = P, None
                    inv_wy_sens = self._d_inv_sqrt_wy_p
                    pres_hist_sens = d_pres_g_hist
                    ny_field_sens = m0.Ny_f
                else:
                    f1_sens, f2_sens = P_int, None
                    inv_wy_sens = self._d_inv_sqrt_wy_p
                    pres_hist_sens = d_pres_I_hist
                    ny_field_sens = m0.Ny_f

                sens_grid = ((n_sensors + 127) // 128, 1, B) if n_sensors > 0 else (1, 1, 1)
                energy_grid = (
                    ((m0.nx + 31) // 32, (m0.ny_f_cells + 7) // 8, B) if do_energy else (1, 1, 1)
                )

                def _launch_record(
                    row_offset: int = 0, *, zero_energy: bool = True, bump: bool = False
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
                                np.int32(m0.Nx),
                                np.int32(n_sensors),
                                np.int32(obs_mode),
                                np.int32(ny_field_sens),
                                np.int32(chunk_rows),
                                np.int32(pres_hist_b_stride),
                            ),
                        )
                    if do_energy:
                        if zero_energy:
                            _launch_zero_energy(row_offset, 1)
                        self._k_energy(
                            energy_grid,
                            self._block_2d,
                            (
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
                                np.int32(m0.Nx),
                                np.int32(m0.nx),
                                np.int32(m0.ny_f_cells),
                                self._d_hx,
                                np.int32(m0.Ny_f),
                                np.int32(chunk_rows),
                                np.int32(pres_hist_b_stride),
                            ),
                        )
                    if bump:
                        _launch_bump(0, 1, 1)

                # Record initial t = 0
                _launch_record(0, zero_energy=True, bump=True)
                active_stream.synchronize()
                if n_sensors > 0:
                    init_h = cp.asnumpy(d_ring[:, 0, :sample_cols])
                    for b in range(B):
                        if ncomp == 1:
                            histories[b][0][0] = init_h[b]
                        else:
                            histories[b][0][0] = init_h[b, 0::2]
                            histories[b][1][0] = init_h[b, 1::2]
                if do_energy:
                    e_init = cp.asnumpy(d_energy_ring[:, 0, :])
                    for b in range(B):
                        fluid_energies[b][0] = e_init[b]

                if n_steps == 0:
                    return times, histories, fluid_energies, 0.0

                # Warmup + reset
                _launch_one_step(0, bump=True)
                active_stream.synchronize()
                for vec in (*solid_state_vecs, *fluid_state_vecs):
                    vec.fill(0)
                d_step.fill(0)
                d_row.fill(0)
                d_sample_idx.fill(1)
                active_stream.synchronize()

                sample_graph = None
                batch_graph = None
                batch_samples = 1
                total_rec_samples = n_samples - 1
                kernels_per_step = 4 * ((1 if m0.Ny_s > 0 else 0) + (1 if m0.Ny_f > 0 else 0))
                if (
                    self.cuda_graphs_requested
                    and total_rec_samples > 0
                    and stride * max(1, kernels_per_step) <= 4096
                ):
                    capturing = False
                    try:
                        max_batch_nodes = max(1, 4096 // max(1, stride * max(1, kernels_per_step)))
                        target_batch = max(
                            1,
                            min(
                                chunk_rows,
                                total_rec_samples,
                                256 // max(1, stride),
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
                        self.used_cuda_graphs = True
                    except Exception as exc:
                        if capturing:
                            with contextlib.suppress(Exception):
                                active_stream.end_capture()
                        warn(f"Batched CUDA Graph capture unavailable ({exc}); falling back.")
                        sample_graph = None
                        batch_graph = None
                        batch_samples = 1
                        self.used_cuda_graphs = False

                samples_done = 0
                pending = 0
                write_cursor = 1

                def _flush_ring() -> None:
                    nonlocal pending, write_cursor
                    if pending == 0:
                        return
                    active_stream.synchronize()
                    end = write_cursor + pending
                    if n_sensors > 0:
                        vals_h = cp.asnumpy(d_ring[:, :pending, :sample_cols])
                        for b in range(B):
                            if ncomp == 1:
                                histories[b][0][write_cursor:end] = vals_h[b]
                            else:
                                histories[b][0][write_cursor:end] = vals_h[b, :, 0::2]
                                histories[b][1][write_cursor:end] = vals_h[b, :, 1::2]
                    if do_energy:
                        e_h = cp.asnumpy(d_energy_ring[:, :pending, :])
                        for b in range(B):
                            fluid_energies[b][write_cursor:end] = e_h[b]
                    write_cursor = end
                    pending = 0
                    d_row.fill(0)

                def _check_finite(step_now: int) -> None:
                    for vec in (*solid_state_vecs, *fluid_state_vecs):
                        if not bool(cp.isfinite(vec).all()):
                            raise FloatingPointError(
                                f"Non-finite batched GPU state at step {step_now}/{n_steps}"
                            )

                t_loop = pytime.perf_counter()
                check_stride = max(1, total_rec_samples // 10)
                next_check = check_stride
                while samples_done < total_rec_samples:
                    rem_tot = total_rec_samples - samples_done
                    rem_ring = chunk_rows - pending
                    if (
                        batch_graph is not None
                        and rem_tot >= batch_samples
                        and rem_ring >= batch_samples
                    ):
                        batch_graph.launch(stream=active_stream)
                        samples_done += batch_samples
                        pending += batch_samples
                    elif sample_graph is not None:
                        sample_graph.launch(stream=active_stream)
                        samples_done += 1
                        pending += 1
                    else:
                        for s_off in range(stride):
                            _launch_one_step(s_off, bump=False)
                        _launch_record(0, zero_energy=True, bump=False)
                        _launch_bump(stride, 1, 1)
                        samples_done += 1
                        pending += 1

                    if pending >= chunk_rows:
                        _flush_ring()
                    if samples_done >= next_check or samples_done == total_rec_samples:
                        _flush_ring()
                        _check_finite(samples_done * stride)
                        while next_check <= samples_done:
                            next_check += check_stride

                tail_steps = n_steps - total_rec_samples * stride
                for t_off in range(tail_steps):
                    _launch_one_step(t_off, bump=False)
                if tail_steps > 0:
                    _launch_bump(tail_steps, 0, 0)
                    active_stream.synchronize()
                    _check_finite(n_steps)
                _flush_ring()
                active_stream.synchronize()
                loop_seconds = pytime.perf_counter() - t_loop

        return times, histories, fluid_energies, loop_seconds

    def _run_central_diff(
        self,
        dt: float,
        n_steps: int,
        stride: int,
        *,
        record_energy: bool = True,
    ) -> tuple[np.ndarray, list[list[np.ndarray]], list[np.ndarray], float]:
        import cupy as cp

        m0 = self.m0
        self.used_cuda_graphs = False
        B = self.B
        dt_t = self.dtype
        sc = self._scalar
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m0.observable == "pressure" else 2
        n_sensors = len(m0.sensor_x)
        obs_mode = (
            0
            if m0.observable in ("displacement", "velocity")
            else (1 if m0.observable == "pressure" else 2)
        )
        is_vel_obs = m0.observable == "velocity"
        do_energy = bool(record_energy and m0.Ny_f > 0)
        need_p_int = bool(m0.Ny_f > 0 and (m0.observable == "particle_velocity" or do_energy))
        histories = [
            [np.zeros((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)] for _ in range(B)
        ]
        fluid_energies = [np.zeros((n_samples, 2), dtype=np.float64) for _ in range(B)]

        sample_cols = ncomp * n_sensors
        sample_bytes = max(1, B * (sample_cols * dt_t.itemsize + (16 if do_energy else 0)))
        chunk_rows = int(min(max(1, n_samples - 1), max(1, HISTORY_CHUNK_BYTES // sample_bytes)))

        with self.device_context():
            active_stream = cp.cuda.Stream(non_blocking=True)
            with active_stream:
                (
                    d_src_table,
                    src_stride_terms,
                    src_b_stride,
                    d_pres_g_hist,
                    d_pres_I_hist,
                    pres_hist_b_stride,
                ) = self._prepare_batched_sources(cp, dt, n_steps, stride, n_samples, n_stages=1)

                ns = m0.Ny_s * m0.Nx
                nf = m0.Ny_f * m0.Nx
                if m0.Ny_s > 0:
                    s_bufs = [
                        tuple(cp.zeros((B, ns), dtype=dt_t) for _ in range(4)),
                        tuple(cp.zeros((B, ns), dtype=dt_t) for _ in range(4)),
                    ]
                    solid_state_vecs = (*s_bufs[0], *s_bufs[1])
                else:
                    s_bufs = [(None, None, None, None), (None, None, None, None)]
                    solid_state_vecs = ()

                if m0.Ny_f > 0:
                    f_bufs = [
                        tuple(cp.zeros((B, nf), dtype=dt_t) for _ in range(2)),
                        tuple(cp.zeros((B, nf), dtype=dt_t) for _ in range(2)),
                    ]
                    P_int = cp.zeros((B, nf), dtype=dt_t) if need_p_int else None
                    fluid_state_vecs = (
                        (*f_bufs[0], *f_bufs[1], P_int)
                        if P_int is not None
                        else (*f_bufs[0], *f_bufs[1])
                    )
                else:
                    f_bufs = [(None, None), (None, None)]
                    P_int = None
                    fluid_state_vecs = ()

                d_au2_iface = (
                    cp.zeros((B, m0.n_ifaces * m0.Nx), dtype=dt_t) if m0.n_ifaces > 0 else None
                )
                d_ring = cp.zeros((B, chunk_rows, max(1, sample_cols)), dtype=dt_t)
                d_energy_ring = (
                    cp.zeros((B, chunk_rows, 2), dtype=cp.float64) if do_energy else None
                )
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
                    zgrid = ((count + 127) // 128, 1, B)
                    self._k_zero_e(
                        zgrid,
                        (128,),
                        (
                            d_energy_ring,
                            d_row,
                            np.int32(row_offset),
                            np.int32(count),
                            np.int32(chunk_rows),
                        ),
                    )

                def _launch_cd2_step(
                    in_p: int,
                    out_p: int,
                    dt_v_val: float,
                    step_offset: int = 0,
                    *,
                    bump: bool = False,
                ) -> None:
                    su_in, su_out = s_bufs[in_p], s_bufs[out_p]
                    fp_in, fp_out = f_bufs[in_p], f_bufs[out_p]
                    if m0.Ny_s > 0:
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
                                np.int32(m0.Nx),
                                np.int32(m0.Ny_s),
                                np.int32(m0.nx),
                                self._d_hx,
                                self._d_alpha_sp,
                                self._d_beta_sp,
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
                                np.int32(1 if self._solid_has_damping else 0),
                                np.int32(m0.Ny_f),
                                np.int32(m0.ny_s_cells),
                                np.int32(m0.n_ifaces),
                                np.int64(src_b_stride),
                            ),
                        )
                    if m0.Ny_f > 0:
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
                                np.int32(m0.Nx),
                                np.int32(m0.Ny_f),
                                np.int32(m0.nx),
                                self._d_hx,
                                self._d_alpha_sp,
                                self._d_beta_sp,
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
                                np.int32(1 if self._fluid_has_damping else 0),
                                np.int32(m0.ny_f_cells),
                                np.int32(m0.n_ifaces),
                                np.int64(src_b_stride),
                            ),
                        )
                    if bump:
                        _launch_bump(1, 0, 0)

                sens_grid = ((n_sensors + 127) // 128, 1, B) if n_sensors > 0 else (1, 1, 1)
                energy_grid = (
                    ((m0.nx + 31) // 32, (m0.ny_f_cells + 7) // 8, B) if do_energy else (1, 1, 1)
                )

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
                                c_curr, c_prev, v1p, v2p = 1.0, 0.0, None, None
                            elif vel_mode == "step1":
                                c_curr, c_prev, v1p, v2p = 2.0, 0.0, None, None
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
                                    np.int32(m0.Nx),
                                    np.int32(n_sensors),
                                    np.int32(m0.Ny_s),
                                    np.int32(chunk_rows),
                                ),
                            )
                        else:
                            if obs_mode == 0:
                                f1_s, f2_s = s_bufs[cur_p][0], s_bufs[cur_p][1]
                                iwy_s, ph_s, ny_fs = self._d_inv_sqrt_wy_s, None, m0.Ny_s
                            elif obs_mode == 1:
                                f1_s, f2_s = f_bufs[cur_p][0], None
                                iwy_s, ph_s, ny_fs = self._d_inv_sqrt_wy_p, d_pres_g_hist, m0.Ny_f
                            else:
                                f1_s, f2_s = P_int, None
                                iwy_s, ph_s, ny_fs = self._d_inv_sqrt_wy_p, d_pres_I_hist, m0.Ny_f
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
                                    np.int32(m0.Nx),
                                    np.int32(n_sensors),
                                    np.int32(obs_mode),
                                    np.int32(ny_fs),
                                    np.int32(chunk_rows),
                                    np.int32(pres_hist_b_stride),
                                ),
                            )
                    if do_energy:
                        if zero_energy:
                            _launch_zero_energy(row_offset, 1)
                        self._k_energy(
                            energy_grid,
                            self._block_2d,
                            (
                                f_bufs[cur_p][0],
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
                                np.int32(m0.Nx),
                                np.int32(m0.nx),
                                np.int32(m0.ny_f_cells),
                                self._d_hx,
                                np.int32(m0.Ny_f),
                                np.int32(chunk_rows),
                                np.int32(pres_hist_b_stride),
                            ),
                        )
                    if bump:
                        _launch_bump(0, 1, 1)

                _launch_record(0, vel_mode="init", row_offset=0, zero_energy=True, bump=True)
                active_stream.synchronize()
                if n_sensors > 0:
                    init_h = cp.asnumpy(d_ring[:, 0, :sample_cols])
                    for b in range(B):
                        if ncomp == 1:
                            histories[b][0][0] = init_h[b]
                        else:
                            histories[b][0][0] = init_h[b, 0::2]
                            histories[b][1][0] = init_h[b, 1::2]
                if do_energy:
                    e_init = cp.asnumpy(d_energy_ring[:, 0, :])
                    for b in range(B):
                        fluid_energies[b][0] = e_init[b]

                if n_steps == 0:
                    return times, histories, fluid_energies, 0.0

                _launch_cd2_step(0, 1, 0.5 * dt, step_offset=0, bump=True)
                active_stream.synchronize()
                for vec in (*solid_state_vecs, *fluid_state_vecs):
                    vec.fill(0)
                d_step.fill(0)
                d_row.fill(0)
                d_sample_idx.fill(1)
                active_stream.synchronize()

                total_rec_samples = n_samples - 1
                unit_graph = None
                batch_graph = None
                graph_unit_samples = 1 if (stride % 2 == 0) else 2
                batch_samples = graph_unit_samples
                aligned_parity = stride & 1
                self.used_cuda_graphs = False
                kernels_per_step = (1 if m0.Ny_s > 0 else 0) + (1 if m0.Ny_f > 0 else 0)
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

                        max_units_nodes = max(1, 4096 // max(1, unit_nodes))
                        target_units = max(
                            1,
                            min(
                                chunk_rows // graph_unit_samples,
                                (total_rec_samples - 1) // graph_unit_samples,
                                256 // max(1, graph_unit_samples * stride),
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
                        self.used_cuda_graphs = True
                    except Exception as exc:
                        if capturing:
                            with contextlib.suppress(Exception):
                                active_stream.end_capture()
                        warn(f"Batched CD2 CUDA Graph capture unavailable ({exc}); falling back.")
                        unit_graph = None
                        batch_graph = None
                        batch_samples = graph_unit_samples
                        self.used_cuda_graphs = False

                samples_done = 0
                pending = 0
                write_cursor = 1

                def _flush_ring() -> None:
                    nonlocal pending, write_cursor
                    if pending == 0:
                        return
                    active_stream.synchronize()
                    end = write_cursor + pending
                    if n_sensors > 0:
                        vals_h = cp.asnumpy(d_ring[:, :pending, :sample_cols])
                        for b in range(B):
                            if ncomp == 1:
                                histories[b][0][write_cursor:end] = vals_h[b]
                            else:
                                histories[b][0][write_cursor:end] = vals_h[b, :, 0::2]
                                histories[b][1][write_cursor:end] = vals_h[b, :, 1::2]
                    if do_energy:
                        e_h = cp.asnumpy(d_energy_ring[:, :pending, :])
                        for b in range(B):
                            fluid_energies[b][write_cursor:end] = e_h[b]
                    write_cursor = end
                    pending = 0
                    d_row.fill(0)

                def _check_finite(step_now: int) -> None:
                    for vec in (*solid_state_vecs, *fluid_state_vecs):
                        if not bool(cp.isfinite(vec).all()):
                            raise FloatingPointError(
                                f"Non-finite batched CD2 GPU state at step {step_now}/{n_steps}"
                            )

                t_loop = pytime.perf_counter()
                check_stride = max(1, total_rec_samples // 10)
                next_check = check_stride

                _launch_cd2_step(0, 1, 0.5 * dt, step_offset=0, bump=False)
                cur_parity = 1
                steps_exec = 1
                if total_rec_samples > 0:
                    while steps_exec < stride:
                        nxt = 1 - cur_parity
                        _launch_cd2_step(cur_parity, nxt, dt, step_offset=steps_exec, bump=False)
                        cur_parity = nxt
                        steps_exec += 1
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
                    if samples_done >= next_check or samples_done == total_rec_samples:
                        _flush_ring()
                        _check_finite(steps_exec)
                        while next_check <= samples_done:
                            next_check += check_stride
                else:
                    _launch_bump(1, 0, 0)

                while samples_done < total_rec_samples:
                    rem_tot = total_rec_samples - samples_done
                    rem_ring = chunk_rows - pending
                    if (
                        batch_graph is not None
                        and cur_parity == aligned_parity
                        and rem_tot >= batch_samples
                        and rem_ring >= batch_samples
                    ):
                        batch_graph.launch(stream=active_stream)
                        samples_done += batch_samples
                        pending += batch_samples
                    elif (
                        unit_graph is not None
                        and cur_parity == aligned_parity
                        and rem_tot >= graph_unit_samples
                        and rem_ring >= graph_unit_samples
                    ):
                        unit_graph.launch(stream=active_stream)
                        samples_done += graph_unit_samples
                        pending += graph_unit_samples
                    else:
                        for s_off in range(stride):
                            nxt = 1 - cur_parity
                            _launch_cd2_step(cur_parity, nxt, dt, step_offset=s_off, bump=False)
                            cur_parity = nxt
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

                    if pending >= chunk_rows:
                        _flush_ring()
                    if samples_done >= next_check or samples_done == total_rec_samples:
                        _flush_ring()
                        _check_finite(samples_done * stride)
                        while next_check <= samples_done:
                            next_check += check_stride

                steps_exec = max(steps_exec, total_rec_samples * stride)
                tail_steps = n_steps - steps_exec
                for t_off in range(tail_steps):
                    nxt = 1 - cur_parity
                    _launch_cd2_step(cur_parity, nxt, dt, step_offset=t_off, bump=False)
                    cur_parity = nxt
                if tail_steps > 0:
                    _launch_bump(tail_steps, 0, 0)
                    active_stream.synchronize()
                    _check_finite(n_steps)
                _flush_ring()
                active_stream.synchronize()
                loop_seconds = pytime.perf_counter() - t_loop

        return times, histories, fluid_energies, loop_seconds


def _model_batch_compat_key(
    model: StructuredWaveModel,
    precision: str,
    integrator: str,
    step_bound: str,
    record_energy: bool,
    cuda_graphs: bool,
) -> tuple[Any, ...]:
    """Hashable compatibility signature for concurrent 3D-grid GPU batching."""
    cfg = model.cfg
    return (
        int(model.degree),
        int(model.nx),
        tuple(int(v) for v in model.layout.ny_per_region),
        tuple(bool(rs.is_fluid) for rs in model.regions),
        bool(model.field_layout),
        str(model.observable),
        len(model.sensor_x),
        int(model.n_ifaces),
        tuple(model.interfaces),
        str(precision),
        str(integrator),
        str(step_bound),
        bool(record_energy),
        bool(cuda_graphs),
        f"{float(model.layout.duration):.12e}",
        f"{float(model.layout.mesh_frequency):.12e}",
        cfg.get("sensor_sample_rate"),
        bool(cfg.get("run_postprocess", False)),
    )


def _batched_chunk_time_grid(
    chunk_models: Sequence[StructuredWaveModel], dt_batch_req: float
) -> tuple[float, int, int]:
    """Compute a shared chunk time grid using the strictest Nyquist band across all models."""
    f_max_chunk = max(
        max(
            float(m.cfg.get("disp_f_max") or 2.0 * float(m.cfg["f_center"])),
            3.0 * float(m.cfg["f_center"]),
            float(m.layout.mesh_frequency),
        )
        for m in chunk_models
    )
    grid_cfg = {**chunk_models[0].cfg, "disp_f_max": f_max_chunk}
    return sampled_time_grid(grid_cfg, chunk_models[0].layout, dt_batch_req)


def _estimate_batch_sample_bytes(
    model: StructuredWaveModel,
    precision: str,
    integrator: str,
    record_energy: bool,
    step_bound: str = "gershgorin",
) -> int:
    itemsize = 4 if precision == "single" else 8
    ns = model.Ny_s * model.Nx
    nf = model.Ny_f * model.Nx
    do_energy = bool(record_energy and model.Ny_f > 0)
    need_p_int = bool(model.Ny_f > 0 and (model.observable == "particle_velocity" or do_energy))
    if integrator == "central_diff":
        s_vecs = 8 if model.Ny_s > 0 else 0
        f_vecs = (4 + (1 if need_p_int else 0)) if model.Ny_f > 0 else 0
    else:
        s_vecs = 16 if model.Ny_s > 0 else 0
        f_vecs = (8 + (2 if need_p_int else 0)) if model.Ny_f > 0 else 0
    state_bytes = (s_vecs * ns + f_vecs * nf) * itemsize
    lanczos_bytes = (4 * max(2 * ns, nf) * 8) if step_bound == "lanczos" else 0
    peak_work_bytes = max(state_bytes, lanczos_bytes)
    static_bytes = (
        (2 * model.n_ifaces * model.Nx + 4 * model.Nx) * itemsize
        + (nf * (1 + itemsize) if model.Ny_f > 0 else 0)
        + 4 * 1024 * 1024  # small per-sample metadata + source table + ring headroom
    )
    return int(1.25 * (peak_work_bytes + static_bytes))


def _package_mf_result(
    model: StructuredWaveModel,
    dev: DeviceInfo,
    dtype: np.dtype,
    *,
    times: np.ndarray,
    raw_histories: list[np.ndarray],
    fluid_energy: np.ndarray,
    dt_val: float,
    n_steps: int,
    stride: int,
    setup_seconds: float,
    loop_seconds: float,
    integrator: str,
    step_bound: str,
    record_energy: bool,
    used_cuda_graphs: bool,
    bounds: dict[str, float],
    dt_limit: float,
    batched: bool,
    batch_size: int,
) -> MatrixFreeSolveResult | MatrixFreeAcousticResult:
    if not all(all_finite_history(h) for h in raw_histories) or not np.isfinite(fluid_energy).all():
        raise FloatingPointError("Non-finite sensor histories: matrix-free simulation failed")
    runtime: dict[str, Any] = {
        "integrator": "central_diff" if integrator == "central_diff" else "RK4",
        "engine": "matrix_free_cuda",
        "device": dev.device,
        "precision": dtype.name,
        "step_bound": step_bound,
        "cuda_graphs": bool(used_cuda_graphs),
        "record_energy": bool(record_energy),
        "stiffness_bound": float(bounds["stiffness"]),
        "damping_bound": float(bounds["damping"]),
        "dt_limit": float(dt_limit),
        "sample_stride": int(stride),
        "batched": bool(batched),
        "batch_size": int(batch_size),
    }
    if not model.field_layout:
        return MatrixFreeSolveResult(
            times=times,
            sensor_data_x=raw_histories[0],
            sensor_data_y=raw_histories[1],
            dt=dt_val,
            n_steps=n_steps,
            setup_seconds=setup_seconds,
            loop_seconds=loop_seconds,
            runtime=runtime,
        )
    keys = {
        "pressure": ("sensor_data_pressure",),
        "displacement": ("sensor_data_x", "sensor_data_y"),
        "velocity": ("sensor_data_vx", "sensor_data_vy"),
        "particle_velocity": ("sensor_data_vx", "sensor_data_vy"),
    }[model.observable]
    runtime.update(
        coupling_bound=float(bounds["coupling"]),
        fluid_formulation=(
            "acoustic"
            if model.summary.get("has_acoustic")
            else ("regularized_elastic" if model.summary.get("has_fluid") else "none")
        ),
        solid_dofs=model.n_solid_dofs,
        pressure_dofs=model.n_fluid_dofs,
    )
    return MatrixFreeAcousticResult(
        times=times,
        histories=dict(zip(keys, raw_histories, strict=True)),
        dt=dt_val,
        n_steps=n_steps,
        setup_seconds=setup_seconds,
        loop_seconds=loop_seconds,
        runtime=runtime,
        fluid_energy=fluid_energy,
    )


def run_batched_sweep(
    configs: Sequence[Mapping[str, Any]],
    *,
    device: str | DeviceInfo = "auto",
    precision: str | None = None,
    integrator: str | None = None,
    step_bound: str | None = None,
    record_energy: bool | None = None,
    cuda_graphs: bool | None = None,
    batch_size: int | str = "auto",
    quiet: bool = True,
) -> list[MatrixFreeSolveResult | MatrixFreeAcousticResult]:
    """Run a batch of explicit parameter/material/waveform configs with zero sparse assembly.

    Each configuration is built into a lightweight :class:`StructuredWaveModel`
    and solved in memory without writing intermediate files, reusing compiled
    CUDA kernel modules across all samples in the sweep.

    When running on CUDA with ``batch_size="auto"`` (or ``batch_size > 1``),
    topology-compatible configurations are executed concurrently on 3D CUDA
    grids (``blockIdx.z``) with CUDA Graphs and certified shared batch time
    steps; incompatible or single-sample groups transparently fall back to the
    single-run path.
    """
    if not configs:
        return []
    if isinstance(batch_size, str):
        if batch_size.lower().strip() != "auto":
            raise ValueError(f"batch_size must be 'auto' or a positive integer, got {batch_size!r}")
        bs_mode: int | str = "auto"
    elif isinstance(batch_size, (int, np.integer)) and not isinstance(batch_size, bool):
        if int(batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
        bs_mode = int(batch_size)
    else:
        raise ValueError(f"batch_size must be 'auto' or a positive integer, got {batch_size!r}")

    dev = _resolve_mf_device({"device": "auto"}, device, quiet=quiet)

    # Resolve configs & build lightweight pure-NumPy models first
    built_models: list[StructuredWaveModel] = []
    build_times: list[float] = []
    run_opts: list[tuple[str, str, str, bool, bool]] = []
    for raw in configs:
        merged = flatten_config(raw)
        if precision is not None:
            merged["precision"] = precision
        if integrator is not None:
            merged["integrator"] = integrator
        if step_bound is not None:
            merged["step_bound"] = step_bound
        if record_energy is not None:
            merged["record_energy"] = record_energy
        if cuda_graphs is not None:
            merged["cuda_graphs"] = cuda_graphs
        merged["run_postprocess"] = False
        merged["quick_plot"] = False
        resolved = parse_and_resolve_config(custom_cfg=merged)
        if resolved["solver_type"] != "explicit":
            raise ValueError("run_batched_sweep supports solver.type='explicit' only")
        if resolved.get("write_vtk", False) or resolved.get("write_vtx", False):
            raise ValueError(
                "write_vtk=True is not supported by run_batched_sweep; "
                "use run_simulation() or solve_matrix_free(..., vtk_writer=...) for VTK export."
            )
        t0 = pytime.perf_counter()
        model = build_matrix_free_model(resolved)
        build_times.append(pytime.perf_counter() - t0)
        built_models.append(model)
        prec_i = str(resolved.get("precision", "double"))
        integ_i = str(resolved.get("integrator", "rk4")).lower().strip().replace("-", "_")
        sb_i = str(resolved.get("step_bound", "gershgorin")).lower().strip()
        rec_e_i = bool(resolved.get("record_energy", True))
        cg_i = bool(resolved.get("cuda_graphs", True))
        run_opts.append((prec_i, integ_i, sb_i, rec_e_i, cg_i))

    # Sequential path for CPU or explicit batch_size == 1 or single config
    if (not dev.is_gpu) or bs_mode == 1 or len(configs) == 1:
        results_seq: list[MatrixFreeSolveResult | MatrixFreeAcousticResult] = []
        for model, build_s in zip(built_models, build_times, strict=True):
            res = solve_matrix_free(model, device=dev, quiet=quiet)
            res.setup_seconds += build_s
            res.runtime.setdefault("batched", False)
            res.runtime.setdefault("batch_size", 1)
            results_seq.append(res)
        return results_seq

    import cupy as cp

    # Group compatible CUDA configs while preserving original output order
    groups: dict[tuple[Any, ...], list[int]] = {}
    for idx, (model, opts) in enumerate(zip(built_models, run_opts, strict=True)):
        key = _model_batch_compat_key(model, *opts)
        groups.setdefault(key, []).append(idx)

    results: list[MatrixFreeSolveResult | MatrixFreeAcousticResult | None] = [None] * len(configs)
    dev_id = int(dev.device.split(":", 1)[1]) if ":" in dev.device else 0

    for idxs in groups.values():
        if len(idxs) == 1:
            i0 = idxs[0]
            res = solve_matrix_free(built_models[i0], device=dev, quiet=quiet)
            res.setup_seconds += build_times[i0]
            res.runtime.setdefault("batched", False)
            res.runtime.setdefault("batch_size", 1)
            results[i0] = res
            continue

        prec_g, integ_g, sb_g, rec_e_g, cg_g = run_opts[idxs[0]]
        if integ_g not in ("rk4", "central_diff"):
            raise ValueError(f"Unknown integrator {integ_g!r}; choose 'rk4' or 'central_diff'")
        if sb_g not in ("gershgorin", "lanczos"):
            raise ValueError(f"Unknown step_bound {sb_g!r}; choose 'gershgorin' or 'lanczos'")

        # Query VRAM and gridDim.z budgets safely
        with cp.cuda.Device(dev_id):
            free_b, _ = cp.cuda.runtime.memGetInfo()
            avail_b = int(free_b) + int(cp.get_default_memory_pool().free_bytes())
            max_grid_z = int(cp.cuda.runtime.getDeviceProperties(dev_id)["maxGridSize"][2])
        per_sample_b = _estimate_batch_sample_bytes(
            built_models[idxs[0]], prec_g, integ_g, rec_e_g, sb_g
        )
        b_vram = max(1, int(0.60 * avail_b // max(per_sample_b, 1)))
        b_cap = (
            min(len(idxs), b_vram, max_grid_z)
            if bs_mode == "auto"
            else min(len(idxs), int(bs_mode), b_vram, max_grid_z)
        )
        if b_cap <= 1:
            for i0 in idxs:
                res = solve_matrix_free(built_models[i0], device=dev, quiet=quiet)
                res.setup_seconds += build_times[i0]
                res.runtime.setdefault("batched", False)
                res.runtime.setdefault("batch_size", 1)
                results[i0] = res
            continue

        # Compute per-sample certified bounds (batched GPU Lanczos in VRAM-safe chunks!)
        t_bounds0 = pytime.perf_counter()
        bounds_map: dict[int, dict[str, float]] = {}
        dt_lim_map: dict[int, float] = {}
        dt_req_map: dict[int, float] = {}
        pre_exec: BatchedMatrixFreeCUDAExecutor | None = None
        if sb_g == "gershgorin":
            for i in idxs:
                bounds_map[i] = matrix_free_gershgorin_bounds(built_models[i])
        else:
            # Reuse batched executor when the whole group fits in one chunk!
            if len(idxs) <= b_cap and b_cap >= 2:
                pre_exec = BatchedMatrixFreeCUDAExecutor(
                    [built_models[i] for i in idxs], dev, precision=prec_g, cuda_graphs=cg_g
                )
                b_list = pre_exec.compute_lanczos_bounds()
                for i, bnd in zip(idxs, b_list, strict=True):
                    bounds_map[i] = bnd
            else:
                for start in range(0, len(idxs), max(1, b_cap)):
                    sub = idxs[start : start + max(1, b_cap)]
                    if len(sub) == 1:
                        ex1 = MatrixFreeCUDAExecutor(
                            built_models[sub[0]], dev, precision=prec_g, cuda_graphs=cg_g
                        )
                        bounds_map[sub[0]] = matrix_free_lanczos_bounds(
                            built_models[sub[0]], cuda_executor=ex1
                        )
                        del ex1
                    else:
                        ex_b = BatchedMatrixFreeCUDAExecutor(
                            [built_models[i] for i in sub], dev, precision=prec_g, cuda_graphs=cg_g
                        )
                        for i, bnd in zip(sub, ex_b.compute_lanczos_bounds(), strict=True):
                            bounds_map[i] = bnd
                        del ex_b
        bounds_elapsed = pytime.perf_counter() - t_bounds0
        reuse_exec = pre_exec
        pre_exec = None

        for i in idxs:
            m = built_models[i]
            bnd = bounds_map[i]
            dt_lim = (
                _central_diff_dt_limit(bnd, coupled=bool(m.field_layout))
                if integ_g == "central_diff"
                else float(bnd["dt_limit"])
            )
            dt_req = float(m.cfg["dt"] or float(m.cfg["CFL"]) * dt_lim)
            if dt_req > dt_lim * (1.0 + 1e-12):
                integ_label = "central-difference" if integ_g == "central_diff" else "RK4"
                raise ValueError(
                    f"Requested dt={dt_req:g} exceeds the {integ_label} stability limit {dt_lim:g}"
                )
            dt_lim_map[i] = dt_lim
            dt_req_map[i] = dt_req

        # Bucket by requested dt so samples differing by > 2x never slow down softer samples
        sorted_idxs = sorted(idxs, key=lambda i: dt_req_map[i])
        buckets: list[list[int]] = []
        for i in sorted_idxs:
            if not buckets or dt_req_map[i] > 2.0 * dt_req_map[buckets[-1][0]]:
                buckets.append([i])
            else:
                buckets[-1].append(i)

        # If everything stayed in a single bucket matching the pre-built batched executor, reuse it!
        can_reuse_all = (
            reuse_exec is not None
            and len(buckets) == 1
            and len(buckets[0]) == len(idxs)
            and len(idxs) <= b_cap
        )
        if not can_reuse_all and reuse_exec is not None:
            del reuse_exec
            reuse_exec = None

        for bucket in buckets:
            for start in range(0, len(bucket), max(1, b_cap)):
                chunk = idxs if can_reuse_all else bucket[start : start + max(1, b_cap)]
                if len(chunk) == 1:
                    i0 = chunk[0]
                    res = solve_matrix_free(
                        built_models[i0],
                        device=dev,
                        quiet=quiet,
                        _precomputed_bounds=bounds_map[i0],
                    )
                    res.setup_seconds += build_times[i0] + bounds_elapsed / len(idxs)
                    res.runtime.setdefault("batched", False)
                    res.runtime.setdefault("batch_size", 1)
                    results[i0] = res
                    continue

                chunk_models = [built_models[i] for i in chunk]
                dt_batch_req = min(dt_req_map[i] for i in chunk)
                dt_val, n_steps, stride = _batched_chunk_time_grid(chunk_models, dt_batch_req)
                t_ex0 = pytime.perf_counter()
                if can_reuse_all and reuse_exec is not None:
                    exec_b = reuse_exec
                    reuse_exec = None
                    can_reuse_all = False
                else:
                    exec_b = BatchedMatrixFreeCUDAExecutor(
                        chunk_models, dev, precision=prec_g, cuda_graphs=cg_g
                    )
                exec_setup_s = pytime.perf_counter() - t_ex0
                times, hist_list, energy_list, loop_s = exec_b.run(
                    dt_val,
                    n_steps,
                    stride,
                    integrator=integ_g,
                    record_energy=rec_e_g,
                )
                used_cg = bool(exec_b.used_cuda_graphs)
                dt_dtype = exec_b.dtype
                del exec_b

                B_now = len(chunk)
                shared_setup = (bounds_elapsed * (B_now / len(idxs)) + exec_setup_s) / B_now
                for k_local, orig_i in enumerate(chunk):
                    results[orig_i] = _package_mf_result(
                        built_models[orig_i],
                        dev,
                        dt_dtype,
                        times=times.copy(),
                        raw_histories=hist_list[k_local],
                        fluid_energy=energy_list[k_local],
                        dt_val=dt_val,
                        n_steps=n_steps,
                        stride=stride,
                        setup_seconds=build_times[orig_i] + shared_setup,
                        loop_seconds=loop_s,
                        integrator=integ_g,
                        step_bound=sb_g,
                        record_energy=rec_e_g,
                        used_cuda_graphs=used_cg,
                        bounds=bounds_map[orig_i],
                        dt_limit=dt_lim_map[orig_i],
                        batched=True,
                        batch_size=B_now,
                    )

    return [r for r in results if r is not None]
