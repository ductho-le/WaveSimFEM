"""Shared CUDA helpers, initialization, upload, and kernel launchers for 3D execution."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import numpy as np

from wavesimfem.device import DeviceInfo
from wavesimfem.errors import NonFiniteStateError
from wavesimfem.gpu.graphs import (
    DEFAULT_MAX_GRAPH_NODES,
    capture_cuda_graph,
    history_ring_rows,
)
from wavesimfem.matrix_free.cuda import (
    _null_or_arr,
    _to_device_checked,
)
from wavesimfem.matrix_free.kernels._sem_gll_3d import (
    compile_sem_gll_3d_module,
    sem_gll_3d_block_size,
)
from wavesimfem.matrix_free.model import _normalize_precision
from wavesimfem.matrix_free.model_3d import (
    MAX_CONST_REGIONS_3D,
    StructuredWaveModel3D,
)
from wavesimfem.numerics import check_grid_index_bounds

_NODAL_THREADS = 256
_MAX_GRAPH_NODES = DEFAULT_MAX_GRAPH_NODES


def _max_graph_nodes_3d() -> int:
    facade = sys.modules.get("wavesimfem.matrix_free.cuda_3d")
    return (
        int(getattr(facade, "_MAX_GRAPH_NODES", _MAX_GRAPH_NODES))
        if facade is not None
        else _MAX_GRAPH_NODES
    )


def _ring_rows(n_samples: int, ncomp: int, n_sensors: int, itemsize: int) -> int:
    return history_ring_rows(n_samples, max(1, ncomp * n_sensors * itemsize), max_rows=256)


def _count_8color_launches(y_counts: list[int], nx: int, nz: int) -> int:
    ny_active = sum(1 for c in y_counts if c > 0)
    return ny_active * (1 + int(nx > 1)) * (1 + int(nz > 1))


def init_executor(
    executor: Any,
    model: StructuredWaveModel3D,
    device_info: DeviceInfo,
    precision: str = "double",
    *,
    cuda_graphs: bool = True,
) -> None:
    from wavesimfem.device import ensure_cuda_dll_directories

    ensure_cuda_dll_directories()
    import cupy as cp

    executor.model = model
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
    executor.device_info = device_info
    executor.device_id = (
        int(device_info.device.split(":", 1)[1]) if ":" in device_info.device else 0
    )
    prec = _normalize_precision(precision)
    executor.dtype = np.dtype(np.float32 if prec == "single" else np.float64)
    executor.precision = prec
    executor.engine_name = "matrix_free_cuda_3d"
    executor.cuda_graphs_requested = bool(cuda_graphs)
    executor.used_cuda_graphs = False
    executor._last_fallbacks = []
    executor._scalar = np.float32 if executor.dtype == np.dtype(np.float32) else np.float64

    ny_cells = int(model.ny_s_cells) + int(model.ny_f_cells)
    n_elem_3d = int(model.nx) * int(model.nz) * ny_cells
    s_nodes = int(model.Ny_s) * int(model.Nz) * int(model.Nx)
    f_nodes = int(model.Ny_f) * int(model.Nz) * int(model.Nx)
    est_bytes = (18 * (3 * s_nodes + f_nodes) + 6 * n_elem_3d) * int(executor.dtype.itemsize)
    check_grid_index_bounds(
        nx=int(model.nx),
        ny=ny_cells,
        nz=int(model.nz),
        degree=int(model.degree),
        dim=3,
        n_elements=n_elem_3d,
        n_dofs=int(model.n_solid_dofs) + int(model.n_fluid_dofs),
        buffer_bytes=est_bytes,
        grid_dims=(
            (s_nodes + _NODAL_THREADS - 1) // _NODAL_THREADS if s_nodes > 0 else 0,
            (f_nodes + _NODAL_THREADS - 1) // _NODAL_THREADS if f_nodes > 0 else 0,
        ),
        context="MatrixFreeCUDAExecutor3D",
    )

    executor._kc, executor._op_blk = sem_gll_3d_block_size(model.degree)
    # Keep module-global __constant__ disabled so concurrent streams never clobber C_REG/CV_REG
    executor._use_const_reg = False

    has_s_visco = bool(model.Ny_s > 0 and np.any(model.s_cell_has_visco))
    has_s_beta = bool(
        model.Ny_s > 0
        and model.beta_sp > 0.0
        and (np.any(model.col_has_gx) or np.any(model.col_has_gz) or np.any(model.s_cell_has_gy))
    )
    has_f_beta = bool(
        model.Ny_f > 0
        and model.beta_sp > 0.0
        and (np.any(model.col_has_gx) or np.any(model.col_has_gz) or np.any(model.f_cell_has_gy))
    )
    executor._has_s_nondiag = bool(has_s_visco or has_s_beta)
    executor._has_f_nondiag = bool(has_f_beta)
    with cp.cuda.Device(executor.device_id):
        executor._mod = compile_sem_gll_3d_module(
            model.degree,
            executor.dtype.name,
            executor.device_id,
            use_const_reg=executor._use_const_reg,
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
        executor._k_s_op = executor._mod.get_function("sem_gll_3d_solid_op")
        executor._k_f_op = executor._mod.get_function("sem_gll_3d_fluid_op")
        executor._k_rk4_s = executor._mod.get_function("sem_gll_3d_rk4_solid_update")
        executor._k_rk4_f = executor._mod.get_function("sem_gll_3d_rk4_fluid_update")
        executor._k_wave_s = executor._mod.get_function("sem_gll_3d_wave_rk4_solid_update")
        executor._k_wave_f = executor._mod.get_function("sem_gll_3d_wave_rk4_fluid_update")
        executor._k_rkl2_s = executor._mod.get_function("sem_gll_3d_rkl2_solid_stage")
        executor._k_rkl2_f = executor._mod.get_function("sem_gll_3d_rkl2_fluid_stage")
        executor._k_energy = executor._mod.get_function("sem_gll_3d_fluid_energy_kernel")
        executor._k_energy_fin = executor._mod.get_function(
            "sem_gll_3d_fluid_energy_finalize_kernel"
        )
        executor._k_sample = executor._mod.get_function("sample_sensors_3d_kernel")
        executor._k_bump = executor._mod.get_function("bump_counters_3d_kernel")
        executor._k_cd2_s = executor._mod.get_function("sem_gll_3d_cd2_solid_update")
        executor._k_cd2_f = executor._mod.get_function("sem_gll_3d_cd2_fluid_update")
        executor._k_cd2_sync = executor._mod.get_function("sem_gll_3d_cd2_sync_vel")
        executor._k_rk4_f_rng = executor._mod.get_function("sem_gll_3d_rk4_fluid_range_update")
        executor._k_lts_collar = executor._mod.get_function("sem_gll_3d_lts_collar_op")
        executor._upload_static(cp)
        cp.cuda.get_current_stream().synchronize()


def capture_graph(executor: Any, cp: Any, est_nodes: int, emit_fn: Callable[[], None]) -> Any:
    """Capture a stride CUDA Graph within the node cap, cleaning up and warning on failure."""
    _ = cp
    fallbacks = getattr(executor, "_last_fallbacks", None)
    if fallbacks is None:
        fallbacks = []
        executor._last_fallbacks = fallbacks
    graph = capture_cuda_graph(
        emit_fn,
        max_nodes=_max_graph_nodes_3d(),
        warn_prefix="3D CUDA Graph capture",
        est_nodes=est_nodes,
        warn_on_node_cap=True,
        fallbacks=fallbacks,
    )
    executor.used_cuda_graphs = graph is not None
    return graph


def to_dev(executor: Any, cp: Any, arr: np.ndarray | None, dtype: Any | None = None) -> Any:
    return _to_device_checked(
        cp,
        arr,
        executor.dtype if dtype is None else dtype,
        executor.precision,
        label="3D matrix-free",
    )


def refresh_const_regions(executor: Any, cp: Any) -> None:
    """Upload this model's region Voigt tables into module ``__constant__`` memory."""
    if not executor._use_const_reg or executor.model.Ny_s == 0:
        return
    n_reg = len(executor.model.s_reg_D)
    if n_reg == 0:
        return
    c_buf = np.zeros((MAX_CONST_REGIONS_3D, 21), dtype=executor.dtype)
    cv_buf = np.zeros((MAX_CONST_REGIONS_3D, 21), dtype=executor.dtype)
    c_buf[:n_reg] = executor.model.s_reg_D.astype(executor.dtype)
    cv_buf[:n_reg] = executor.model.s_reg_Dv.astype(executor.dtype)
    c_ptr = executor._mod.get_global("C_REG")
    cv_ptr = executor._mod.get_global("CV_REG")
    c_arr = cp.ndarray((MAX_CONST_REGIONS_3D, 21), dtype=executor.dtype, memptr=c_ptr)
    cv_arr = cp.ndarray((MAX_CONST_REGIONS_3D, 21), dtype=executor.dtype, memptr=cv_ptr)
    c_arr.set(c_buf)
    cv_arr.set(cv_buf)


def upload_static(executor: Any, cp: Any) -> None:
    m = executor.model
    dt = executor.dtype

    executor._d_inv_wx = executor._to_dev(cp, m.inv_sqrt_wx, dt)
    executor._d_inv_wz = executor._to_dev(cp, m.inv_sqrt_wz, dt)
    executor._d_gx_node = executor._to_dev(cp, m.gx_node, dt)
    executor._d_gz_node = executor._to_dev(cp, m.gz_node, dt)

    def _build_y_colors(slabs: list[Any]) -> tuple[list[Any], list[int]]:
        lists: list[list[int]] = [[], []]
        for sl in slabs:
            for e_loc, ey in enumerate(range(sl.cell_row_start, sl.cell_row_end)):
                lists[e_loc & 1].append(ey)
        return [executor._to_dev(cp, np.asarray(lst, dtype=np.int32), np.int32) for lst in lists], [
            len(lst) for lst in lists
        ]

    if m.Ny_s > 0:
        executor._s_y_lists, executor._s_y_counts = _build_y_colors(m.solid_slabs)
        executor._d_inv_wy_s = executor._to_dev(cp, m.inv_sqrt_wy_s, dt)
        executor._d_s_gy_node = executor._to_dev(cp, m.s_gy_node, dt)
        executor._d_s_node_base = executor._to_dev(cp, m.s_cell_node_base, np.int32)
        executor._d_s_hy = executor._to_dev(cp, m.s_cell_hy, dt)
        executor._d_s_reg = executor._to_dev(cp, m.s_cell_reg, np.int32)
        executor._d_s_D = executor._to_dev(cp, m.s_cell_D, dt)
        executor._d_s_Dv = executor._to_dev(cp, m.s_cell_Dv, dt)
        executor._d_s_visco = executor._to_dev(cp, m.s_cell_has_visco, np.int8)
        executor._d_free_ux = executor._to_dev(cp, m.free_ux, np.int8)
        executor._d_free_uy = executor._to_dev(cp, m.free_uy, np.int8)
        executor._d_free_uz = executor._to_dev(cp, m.free_uz, np.int8)
        executor._d_s_iface_frow = executor._to_dev(cp, m.s_iface_fluid_row, np.int32)
        s_slot = np.full(m.Ny_s, -1, dtype=np.int32)
        for slot, s_row, _, _, _ in m.interfaces:
            s_slot[s_row] = slot
        executor._d_s_iface_slot = executor._to_dev(cp, s_slot, np.int32)
        executor._d_s_iface_c = executor._to_dev(cp, m.s_iface_c, dt)
        executor._d_load_u1 = executor._to_dev(cp, m.load_u1, dt)
        executor._d_load_u2 = executor._to_dev(cp, m.load_u2, dt)
        executor._d_load_u3 = executor._to_dev(cp, m.load_u3, dt)
    else:
        executor._s_y_lists, executor._s_y_counts = [], [0, 0]
        executor._d_inv_wy_s = executor._d_s_gy_node = None
        executor._d_load_u1 = executor._d_load_u2 = executor._d_load_u3 = None

    if m.Ny_f > 0:
        executor._f_y_lists, executor._f_y_counts = _build_y_colors(m.fluid_slabs)
        executor._d_inv_wy_p = executor._to_dev(cp, m.inv_sqrt_wy_p, dt)
        executor._d_f_gy_node = executor._to_dev(cp, m.f_gy_node, dt)
        executor._d_f_node_base = executor._to_dev(cp, m.f_cell_node_base, np.int32)
        executor._d_f_hy = executor._to_dev(cp, m.f_cell_hy, dt)
        executor._d_f_inv_K = executor._to_dev(cp, m.f_cell_inv_K, dt)
        executor._d_f_inv_rho = executor._to_dev(cp, m.f_cell_inv_rho, dt)
        executor._d_free_p = executor._to_dev(cp, m.free_p_mask, np.int8)
        executor._d_rad_y = executor._to_dev(cp, m.rad_y_diag, dt)
        executor._d_rad_l = executor._to_dev(cp, m.rad_left_diag, dt)
        executor._d_rad_r = executor._to_dev(cp, m.rad_right_diag, dt)
        executor._d_rad_bk = executor._to_dev(cp, m.rad_back_diag, dt)
        executor._d_rad_fr = executor._to_dev(cp, m.rad_front_diag, dt)
        f_slot = np.full(m.Ny_f, -1, dtype=np.int32)
        for slot, _, f_row, _, _ in m.interfaces:
            f_slot[f_row] = slot
        executor._d_f_iface_slot = executor._to_dev(cp, f_slot, np.int32)
        executor._d_f_iface_c = executor._to_dev(cp, m.f_iface_c, dt)
        executor._d_load_p0 = executor._to_dev(cp, m.load_p0, dt)
        executor._d_load_dp = executor._to_dev(cp, m.load_dp, dt)
        executor._d_pres_field = executor._to_dev(cp, m.pres_field, dt)
        total_f_cells = int(m.ny_f_cells) * int(m.nz) * int(m.nx)
        executor._n_energy_blocks = (total_f_cells + executor._kc - 1) // executor._kc
        executor._d_energy_block_sums = cp.zeros(
            (max(1, executor._n_energy_blocks), 2), dtype=cp.float64
        )
    else:
        executor._f_y_lists, executor._f_y_counts = [], [0, 0]
        executor._d_inv_wy_p = executor._d_f_gy_node = None
        executor._d_load_p0 = executor._d_load_dp = executor._d_pres_field = None
        executor._n_energy_blocks = 0
        executor._d_energy_block_sums = None

    # Sensors
    n_s = len(m.sensor_x)
    executor._n_sensors = n_s
    if n_s > 0:
        executor._d_sens_xb = executor._to_dev(cp, m.sens_xbase, np.int32)
        executor._d_sens_yb = executor._to_dev(cp, m.sens_ybase, np.int32)
        executor._d_sens_zb = executor._to_dev(cp, m.sens_zbase, np.int32)
        executor._d_sens_wx = executor._to_dev(cp, m.sens_wx, dt)
        executor._d_sens_wy = executor._to_dev(cp, m.sens_wy, dt)
        executor._d_sens_wz = executor._to_dev(cp, m.sens_wz, dt)
        executor._d_sens_dwx = executor._to_dev(cp, m.sens_dwx, dt)
        executor._d_sens_dwy = executor._to_dev(cp, m.sens_dwy, dt)
        executor._d_sens_dwz = executor._to_dev(cp, m.sens_dwz, dt)
        executor._d_sens_pval = executor._to_dev(cp, m.sens_pres_val, dt)
        executor._d_sens_pgx = executor._to_dev(cp, m.sens_pres_grad_x, dt)
        executor._d_sens_pgy = executor._to_dev(cp, m.sens_pres_grad_y, dt)
        executor._d_sens_pgz = executor._to_dev(cp, m.sens_pres_grad_z, dt)

    executor._refresh_const_regions(cp)


def launch_8color_solid(
    executor: Any,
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
    m = executor.model
    sc = executor._scalar
    for cy in range(2):
        ny_c = executor._s_y_counts[cy]
        if ny_c == 0:
            continue
        ey_list = executor._s_y_lists[cy]
        for cz in range(2):
            nz_c = (m.nz - cz + 1) // 2
            if nz_c == 0:
                continue
            for cx in range(2):
                nx_c = (m.nx - cx + 1) // 2
                if nx_c == 0:
                    continue
                n_cells = ny_c * nz_c * nx_c
                grid = ((n_cells + executor._kc - 1) // executor._kc,)
                executor._k_s_op(
                    grid,
                    (executor._op_blk,),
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
                        executor._d_inv_wx,
                        executor._d_inv_wz,
                        executor._d_inv_wy_s,
                        executor._d_free_ux,
                        executor._d_free_uy,
                        executor._d_free_uz,
                        executor._d_gx_node,
                        executor._d_gz_node,
                        executor._d_s_gy_node,
                        executor._d_s_node_base,
                        executor._d_s_hy,
                        executor._d_s_reg,
                        executor._d_s_D,
                        executor._d_s_Dv,
                        executor._d_s_visco,
                    ),
                )


def launch_8color_fluid(
    executor: Any,
    P: Any,
    W: Any,
    R: Any,
    mode: int,
    y_lists: list[Any] | None = None,
    y_counts: list[int] | None = None,
) -> None:
    m = executor.model
    sc = executor._scalar
    yl = executor._f_y_lists if y_lists is None else y_lists
    yc = executor._f_y_counts if y_counts is None else y_counts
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
                grid = ((n_cells + executor._kc - 1) // executor._kc,)
                executor._k_f_op(
                    grid,
                    (executor._op_blk,),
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
                        executor._d_inv_wx,
                        executor._d_inv_wz,
                        executor._d_inv_wy_p,
                        executor._d_free_p,
                        executor._d_gx_node,
                        executor._d_gz_node,
                        executor._d_f_gy_node,
                        executor._d_f_node_base,
                        executor._d_f_hy,
                        executor._d_f_inv_rho,
                    ),
                )


def emit_sample_and_energy(
    executor: Any,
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
    m = executor.model
    sc = executor._scalar
    if executor._n_sensors > 0:
        obs = m.observable
        if obs == "displacement":
            f1, f2, f3, inv_wy, mode, ph = u1, u2, u3, executor._d_inv_wy_s, 0, None
        elif obs == "velocity":
            f1, f2, f3, inv_wy, mode, ph = v1, v2, v3, executor._d_inv_wy_s, 0, None
        elif obs == "pressure":
            f1, f2, f3, inv_wy, mode, ph = p, None, None, executor._d_inv_wy_p, 1, d_pres_g
        else:
            f1, f2, f3, inv_wy, mode, ph = p_int, None, None, executor._d_inv_wy_p, 2, d_pres_I
        grid_s = ((executor._n_sensors + 127) // 128,)
        executor._k_sample(
            grid_s,
            (128,),
            (
                _null_or_arr(f1),
                _null_or_arr(f2),
                _null_or_arr(f3),
                executor._d_inv_wx,
                executor._d_inv_wz,
                inv_wy,
                executor._d_sens_xb,
                executor._d_sens_yb,
                executor._d_sens_zb,
                executor._d_sens_wx,
                executor._d_sens_wy,
                executor._d_sens_wz,
                _null_or_arr(executor._d_sens_dwx),
                _null_or_arr(executor._d_sens_dwy),
                _null_or_arr(executor._d_sens_dwz),
                _null_or_arr(executor._d_sens_pval),
                _null_or_arr(executor._d_sens_pgx),
                _null_or_arr(executor._d_sens_pgy),
                _null_or_arr(executor._d_sens_pgz),
                _null_or_arr(ph),
                d_ring,
                d_row,
                d_sample_idx,
                np.int32(row_offset),
                np.int32(m.Nx),
                np.int32(m.Nz),
                np.int32(executor._n_sensors),
                np.int32(mode),
            ),
        )
    if record_energy and m.Ny_f > 0:
        total_f_cells = m.ny_f_cells * m.nz * m.nx
        n_e_blocks = (total_f_cells + executor._kc - 1) // executor._kc
        if total_f_cells > 0:
            executor._k_energy(
                (n_e_blocks,),
                (executor._op_blk,),
                (
                    p,
                    p_int,
                    executor._d_inv_wx,
                    executor._d_inv_wz,
                    executor._d_inv_wy_p,
                    _null_or_arr(executor._d_pres_field),
                    _null_or_arr(d_pres_g),
                    _null_or_arr(d_pres_I),
                    executor._d_f_node_base,
                    executor._d_f_hy,
                    executor._d_f_inv_K,
                    executor._d_f_inv_rho,
                    executor._d_energy_block_sums,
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
        executor._k_energy_fin(
            (1,),
            (256,),
            (
                executor._d_energy_block_sums,
                np.int32(n_e_blocks),
                d_energy_ring,
                d_row,
                np.int32(row_offset),
            ),
        )


def emit_vtk_snapshot(
    executor: Any,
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
    m = executor.model
    if m.Ny_s > 0:
        inv_s = (
            m.inv_sqrt_wy_s[:, None, None]
            * m.inv_sqrt_wz[None, :, None]
            * m.inv_sqrt_wx[None, None, :]
        ).astype(executor.dtype)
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
        ).astype(executor.dtype)
        p_p = cp.asnumpy(p) * inv_p
        if m.pres_field is not None and gk_val != 0.0:
            p_p = p_p + gk_val * m.pres_field
    else:
        p_p = None
    for arr in (u1_p, u2_p, u3_p, v1_p, v2_p, v3_p, p_p):
        if arr is not None and not np.isfinite(arr).all():
            raise NonFiniteStateError(
                f"Non-finite 3D CUDA state before VTK snapshot at step {step_now}"
            )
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
