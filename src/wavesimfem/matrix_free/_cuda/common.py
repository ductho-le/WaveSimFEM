"""Shared CUDA helpers and static initialization/upload for 2D matrix-free execution."""

from __future__ import annotations

import contextlib
import sys
from typing import Any

import numpy as np

from wavesimfem import storage as _storage
from wavesimfem.device import DeviceInfo
from wavesimfem.errors import NonFiniteStateError
from wavesimfem.matrix_free.model import StructuredWaveModel, _normalize_precision
from wavesimfem.numerics import check_grid_index_bounds
from wavesimfem.storage import HISTORY_CHUNK_BYTES

_DEFAULT_HISTORY_CHUNK_BYTES = HISTORY_CHUNK_BYTES


def _effective_chunk_bytes() -> int:
    mod = sys.modules.get("wavesimfem.matrix_free.cuda")
    if mod is not None:
        val = getattr(mod, "HISTORY_CHUNK_BYTES", _DEFAULT_HISTORY_CHUNK_BYTES)
        if val != _DEFAULT_HISTORY_CHUNK_BYTES:
            return int(val)
    return int(_storage.HISTORY_CHUNK_BYTES)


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
    """Validate finiteness on host before/after casting, then upload contiguously to GPU."""
    if arr is None:
        return None
    raw = np.asarray(arr)
    if np.issubdtype(raw.dtype, np.floating) and not np.isfinite(raw).all():
        raise NonFiniteStateError(f"{label} device array contains non-finite values (NaN/Inf)")
    with np.errstate(over="ignore"):
        host = np.ascontiguousarray(raw, dtype=target)
    if np.issubdtype(host.dtype, np.floating) and not np.isfinite(host).all():
        raise ValueError(
            f"{label} device array exceeds requested floating-point precision ({precision})"
        )
    return cp.asarray(host)


def _check_vtk_fields_finite(
    step_now: int,
    *arrays: np.ndarray | None,
    label: str = "2D CUDA",
) -> None:
    """Validate host VTK snapshot arrays before passing them to ``vtk_writer.write_step``."""
    for arr in arrays:
        if arr is not None and not np.isfinite(arr).all():
            raise NonFiniteStateError(
                f"Non-finite {label} state before VTK snapshot at step {step_now}"
            )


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


def init_executor(
    self: Any,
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
    self.device_id = int(device_info.device.split(":", 1)[1]) if ":" in device_info.device else 0
    prec = _normalize_precision(precision)
    self.dtype = np.dtype(np.float32 if prec == "single" else np.float64)
    self.precision = prec
    self.engine_name = "matrix_free_cuda"
    self.cuda_graphs_requested = bool(cuda_graphs)
    self.used_cuda_graphs = False
    self._last_fallbacks = []
    self._is_gll = model.quadrature == "gll"
    self._block_2d = (BLOCK_THREADS,)
    self._block_1d = (256,)
    self._sm_count = int(cp.cuda.runtime.getDeviceProperties(self.device_id)["multiProcessorCount"])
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

    ns_tot = int(model.Ny_s * model.Nx)
    nf_tot = int(model.Ny_f * model.Nx)
    if self._is_gll:
        self._tile_thin_s = False
        self._tile_thin_f = False
        self._sem_kc, self._sem_blk = sem_gll_block_size(model.degree)
        max_cells = int(model.nx) * max(int(model.ny_s_cells), int(model.ny_f_cells))
        launch_grid_dims: tuple[int, ...] = (
            max(
                (ns_tot + 255) // 256,
                (nf_tot + 255) // 256,
                (max_cells + self._sem_kc - 1) // self._sem_kc,
            ),
        )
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
        gx_s = (int(model.Nx) + self._tile_bx_s - 1) // self._tile_bx_s if model.Ny_s > 0 else 0
        gy_s = (int(model.Ny_s) + self._tile_by_s - 1) // self._tile_by_s if model.Ny_s > 0 else 0
        gx_f = (int(model.Nx) + self._tile_bx_f - 1) // self._tile_bx_f if model.Ny_f > 0 else 0
        gy_f = (int(model.Ny_f) + self._tile_by_f - 1) // self._tile_by_f if model.Ny_f > 0 else 0
        gx_e = (int(model.nx) + 31) // 32 if model.Ny_f > 0 else 0
        gy_e = (int(model.ny_f_cells) + 7) // 8 if model.Ny_f > 0 else 0
        launch_grid_dims = (max(gx_s, gx_f, gx_e), max(gy_s, gy_f, gy_e))

    n_dofs_all = 2 * ns_tot + nf_tot
    state_bytes = (
        (18 if self._is_gll else 16) * ns_tot + (11 if self._is_gll else 10) * nf_tot
    ) * self.dtype.itemsize
    check_grid_index_bounds(
        nx=int(model.nx),
        ny=int(model.ny_s_cells + model.ny_f_cells),
        degree=int(model.degree),
        dim=2,
        n_dofs=n_dofs_all,
        buffer_bytes=state_bytes,
        grid_dims=launch_grid_dims,
        context="MatrixFreeCUDAExecutor",
    )

    if self._is_gll:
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
        self._k_energy_reduce = self._mod.get_function("fluid_energy_reduce_kernel")
        self._k_collar_save = self._mod.get_function("fluid_collar_save_y0")
        self._k_collar_prep = self._mod.get_function("fluid_collar_prepare")
        self._k_collar_poly = self._mod.get_function("fluid_collar_poly_step")
        self._k_collar_rest = self._mod.get_function("fluid_collar_restore")
        self._k_sample = self._mod.get_function("sample_sensors_kernel")
        self._k_sample_vel = self._mod.get_function("sample_velocity_blend_kernel")
        self._k_bump_all = self._mod.get_function("bump_counters_kernel")
        self._k_zero_e = self._mod.get_function("zero_energy_row_kernel")
    else:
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
        self._k_energy_reduce = self._mod.get_function("fluid_energy_reduce_kernel")
        self._k_bump_all = self._mod.get_function("bump_counters_kernel")
        self._k_zero_e = self._mod.get_function("zero_energy_row_kernel")

    with self.device_context():
        self._upload_static(cp)


def device_context(self: Any) -> Any:
    import cupy as cp

    return cp.cuda.Device(self.device_id)


def to_dev(self: Any, cp: Any, arr: np.ndarray | None, dtype: Any | None = None) -> Any:
    return _to_device_checked(
        cp, arr, self.dtype if dtype is None else dtype, self.precision, label="Matrix-free"
    )


def upload_static(self: Any, cp: Any) -> None:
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

    def _compact_load_pair(a: np.ndarray | None, b: np.ndarray | None) -> tuple[Any, Any, int, int]:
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
    self._energy_n_blocks = 0
    self._d_energy_block_buf = None
    if m.Ny_f > 0:
        if self._is_gll:
            total_f_cells = int(m.nx) * int(m.ny_f_cells)
            self._energy_n_blocks = (
                (total_f_cells + self._sem_kc - 1) // self._sem_kc if total_f_cells > 0 else 0
            )
        else:
            gx_e = (int(m.nx) + 31) // 32 if m.nx > 0 else 0
            gy_e = (int(m.ny_f_cells) + 7) // 8 if m.ny_f_cells > 0 else 0
            self._energy_n_blocks = gx_e * gy_e
        self._d_energy_block_buf = cp.zeros((max(1, self._energy_n_blocks), 2), dtype=cp.float64)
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
