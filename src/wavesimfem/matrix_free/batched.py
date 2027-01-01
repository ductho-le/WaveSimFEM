"""Concurrent 3D-grid CUDA batched parameter sweep engine."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from wavesimfem import storage as _storage
from wavesimfem.device import DeviceInfo
from wavesimfem.matrix_free._batched.cd2 import run_batched_central_diff
from wavesimfem.matrix_free._batched.rk4 import run_batched_rk4
from wavesimfem.matrix_free._batched.sweep import (
    _batched_chunk_time_grid as _batched_chunk_time_grid,
)
from wavesimfem.matrix_free._batched.sweep import (
    _estimate_batch_sample_bytes as _estimate_batch_sample_bytes,
)
from wavesimfem.matrix_free._batched.sweep import (
    _model_batch_compat_key as _model_batch_compat_key,
)
from wavesimfem.matrix_free._batched.sweep import (
    _package_mf_result as _package_mf_result,
)
from wavesimfem.matrix_free._batched.sweep import (
    run_batched_sweep as run_batched_sweep,
)
from wavesimfem.matrix_free.bounds import matrix_free_lanczos_bounds
from wavesimfem.matrix_free.cuda import (
    _compile_executor_modules,
    _to_device_checked,
)
from wavesimfem.matrix_free.model import (
    StructuredWaveModel,
    _normalize_precision,
    _precompute_source_table,
)
from wavesimfem.numerics import check_grid_index_bounds
from wavesimfem.storage import HISTORY_CHUNK_BYTES

_DEFAULT_HISTORY_CHUNK_BYTES = HISTORY_CHUNK_BYTES


def _effective_chunk_bytes() -> int:
    return (
        HISTORY_CHUNK_BYTES
        if HISTORY_CHUNK_BYTES != _DEFAULT_HISTORY_CHUNK_BYTES
        else _storage.HISTORY_CHUNK_BYTES
    )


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
            tile_dims,
        )

        if not models:
            raise ValueError("BatchedMatrixFreeCUDAExecutor requires at least one model")
        self.models = list(models)
        self.B = len(self.models)
        self.m0 = self.models[0]
        m0 = self.m0
        # shortcut: 3D-grid batched CUDA kernels cover exact-GL Q1/Q2 RK4/CD2 only; extend if batched Q3-Q5 or RKL2 sweeps are needed
        if m0.degree not in (1, 2) or m0.quadrature != "exact":
            raise ValueError(
                "BatchedMatrixFreeCUDAExecutor supports exact-GL Q1/Q2 models only; "
                f"got Q{m0.degree} ({m0.quadrature}). Use solve_matrix_free for Q3-Q5 or GLL."
            )
        for idx_m, m in enumerate(self.models[1:], start=1):
            if (
                m.degree != m0.degree
                or m.quadrature != m0.quadrature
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

        ns_tot = int(m0.Ny_s * m0.Nx)
        nf_tot = int(m0.Ny_f * m0.Nx)
        gx_s = (int(m0.Nx) + self._tile_bx_s - 1) // self._tile_bx_s if m0.Ny_s > 0 else 0
        gy_s = (int(m0.Ny_s) + self._tile_by_s - 1) // self._tile_by_s if m0.Ny_s > 0 else 0
        gx_f = (int(m0.Nx) + self._tile_bx_f - 1) // self._tile_bx_f if m0.Ny_f > 0 else 0
        gy_f = (int(m0.Ny_f) + self._tile_by_f - 1) // self._tile_by_f if m0.Ny_f > 0 else 0
        gx_e = (int(m0.nx) + 31) // 32 if m0.Ny_f > 0 else 0
        gy_e = (int(m0.ny_f_cells) + 7) // 8 if m0.Ny_f > 0 else 0
        state_bytes = (16 * ns_tot + 10 * nf_tot) * self.dtype.itemsize * self.B
        check_grid_index_bounds(
            nx=int(m0.nx),
            ny=int(m0.ny_s_cells + m0.ny_f_cells),
            degree=int(m0.degree),
            dim=2,
            n_dofs=(2 * ns_tot + nf_tot),
            buffer_bytes=state_bytes,
            grid_dims=(max(gx_s, gx_f, gx_e), max(gy_s, gy_f, gy_e), self.B),
            context="BatchedMatrixFreeCUDAExecutor",
        )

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
        self._mod, self._mod_s, self._mod_f = _compile_executor_modules(
            m0.degree,
            self.dtype.name,
            self.device_id,
            m0.Ny_s,
            m0.Ny_f,
            self._tile_thin_s,
            self._tile_thin_f,
            mod_kwargs,
        )

        self._k_solid = self._mod_s.get_function("solid_rk4_stage")
        self._k_fluid = self._mod_f.get_function("fluid_rk4_stage")
        self._k_solid_cd2 = self._mod_s.get_function("solid_cd2_step")
        self._k_fluid_cd2 = self._mod_f.get_function("fluid_cd2_step")
        self._k_sample = self._mod.get_function("sample_sensors_kernel")
        self._k_sample_vel = self._mod.get_function("sample_velocity_blend_kernel")
        self._k_energy = self._mod.get_function("fluid_energy_cells_kernel")
        self._k_energy_reduce = self._mod.get_function("fluid_energy_reduce_kernel")
        self._k_bump_all = self._mod.get_function("bump_counters_kernel")
        self._k_zero_e = self._mod.get_function("zero_energy_row_kernel")

        with self.device_context():
            self._upload_static(cp)

    def device_context(self) -> Any:
        import cupy as cp

        return cp.cuda.Device(self.device_id)

    def _to_dev(self, cp: Any, arr: np.ndarray | None, dtype: Any | None = None) -> Any:
        return _to_device_checked(
            cp,
            arr,
            self.dtype if dtype is None else dtype,
            self.precision,
            label="Batched matrix-free",
        )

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
        stage_dtype = np.float64 if np.issubdtype(np.dtype(target), np.floating) else target
        buf = np.zeros((self.B, *shape), dtype=stage_dtype)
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

        self._energy_n_blocks = 0
        self._d_energy_block_buf = None
        if m0.Ny_f > 0:
            gx_e = (int(m0.nx) + 31) // 32 if m0.nx > 0 else 0
            gy_e = (int(m0.ny_f_cells) + 7) // 8 if m0.ny_f_cells > 0 else 0
            self._energy_n_blocks = gx_e * gy_e
            self._d_energy_block_buf = cp.zeros(
                (self.B, max(1, self._energy_n_blocks), 2), dtype=cp.float64
            )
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
        cp.cuda.get_current_stream().synchronize()

    def compute_lanczos_bounds(
        self,
        *,
        max_iter: int = 64,
        tol: float = 1e-6,
        safety: float = 1.01,
    ) -> list[dict[str, float]]:
        """Compute certified element/row-sum spectral bounds for all ``B`` models."""
        return [
            matrix_free_lanczos_bounds(m, max_iter=max_iter, tol=tol, safety=safety)
            for m in self.models
        ]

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
            stacked = np.zeros((self.B, max(n_steps, 1), max_terms), dtype=np.float64)
            for b, t in enumerate(tables):
                if n_steps > 0:
                    stacked[b, :n_steps, : t.shape[-1]] = t
            src_b_stride = max(n_steps, 1) * max_terms
        else:
            stacked = np.zeros((self.B, max(n_steps, 1), n_stages, max_terms), dtype=np.float64)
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
        return run_batched_rk4(
            self, dt, n_steps, stride, integrator=integrator, record_energy=record_energy
        )

    def _run_central_diff(
        self,
        dt: float,
        n_steps: int,
        stride: int,
        *,
        record_energy: bool = True,
    ) -> tuple[np.ndarray, list[list[np.ndarray]], list[np.ndarray], float]:
        return run_batched_central_diff(self, dt, n_steps, stride, record_energy=record_energy)
