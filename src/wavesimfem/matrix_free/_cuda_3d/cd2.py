"""3D CUDA leapfrog central-difference time-stepping driver."""

from __future__ import annotations

import time as pytime
from collections.abc import Callable
from typing import Any

import numpy as np

from wavesimfem.errors import NonFiniteStateError
from wavesimfem.gpu.graphs import check_arrays_finite_gpu
from wavesimfem.matrix_free._cuda_3d.common import (
    _NODAL_THREADS,
    _count_8color_launches,
    _ring_rows,
)
from wavesimfem.matrix_free.cpu_3d import _expand_initial_p_3d
from wavesimfem.matrix_free.cuda import _null_or_arr, _synced_stream
from wavesimfem.matrix_free.model import _precompute_source_table
from wavesimfem.storage import HistoryStore


def run_central_diff(
    executor: Any,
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

    m = executor.model
    dt_t = executor.dtype
    sc = executor._scalar
    src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
        m.cfg, dt, n_steps, m.field_layout, n_stages=1
    )
    src_stride = int(src_table.shape[2])
    n_samples = n_steps // stride + 1
    times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
    ncomp = 1 if m.observable == "pressure" else 3
    n_sensors = executor._n_sensors
    do_energy = bool(record_energy and m.Ny_f > 0)
    need_p_int = bool(m.Ny_f > 0 and (m.observable == "particle_velocity" or do_energy))
    need_v_sync = bool(m.Ny_s > 0 and (m.observable == "velocity" or vtk_writer is not None))
    alloc = history_store.zeros if history_store is not None else np.zeros
    histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
    fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

    with (
        cp.cuda.Device(executor.device_id),
        _synced_stream(cp.cuda.Stream.null if stream is None else stream),
    ):
        executor._refresh_const_regions(cp)
        d_src = executor._to_dev(cp, src_table[:, 0, :], dt_t)
        d_pres_g = (
            executor._to_dev(cp, pres_g_steps[::stride], dt_t) if pres_g_steps is not None else None
        )
        d_pres_I = (
            executor._to_dev(cp, pres_I_steps[::stride], dt_t) if pres_I_steps is not None else None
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
                with np.errstate(over="ignore"):
                    p_scaled = p_phys / inv_p_f64
                if not np.isfinite(p_scaled).all():
                    raise ValueError(
                        f"3D matrix-free initial_p exceeds requested precision ({executor.precision})"
                    )
                p = executor._to_dev(cp, p_scaled, dt_t)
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

        s_mode = 2 if executor._has_s_nondiag else 0
        f_mode = 2 if executor._has_f_nondiag else 0

        def _emit_cd2_step(step_offset: int, dt_v_val: float) -> None:
            if m.Ny_s > 0:
                executor._launch_8color_solid(
                    u1, u2, u3, v1, v2, v3, r1_acc, r2_acc, r3_acc, s_mode
                )
            if m.Ny_f > 0:
                executor._launch_8color_fluid(p, w, rp_acc, f_mode)
            if m.Ny_s > 0:
                executor._k_cd2_s(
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
                        executor._d_inv_wx,
                        executor._d_inv_wz,
                        executor._d_inv_wy_s,
                        executor._d_free_ux,
                        executor._d_free_uy,
                        executor._d_free_uz,
                        executor._d_gx_node,
                        executor._d_gz_node,
                        executor._d_s_gy_node,
                        executor._d_s_iface_frow,
                        executor._d_s_iface_slot,
                        executor._d_s_iface_c,
                        _null_or_arr(executor._d_load_u1),
                        _null_or_arr(executor._d_load_u2),
                        _null_or_arr(executor._d_load_u3),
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
                executor._k_cd2_f(
                    f_grid_1d,
                    (_NODAL_THREADS,),
                    (
                        p,
                        w,
                        _null_or_arr(p_int),
                        rp_acc,
                        _null_or_arr(d_iface_buf),
                        executor._d_inv_wx,
                        executor._d_inv_wz,
                        executor._d_inv_wy_p,
                        executor._d_free_p,
                        executor._d_gx_node,
                        executor._d_gz_node,
                        executor._d_f_gy_node,
                        executor._d_rad_y,
                        executor._d_rad_l,
                        executor._d_rad_r,
                        executor._d_rad_bk,
                        executor._d_rad_fr,
                        executor._d_f_iface_slot,
                        executor._d_f_iface_c,
                        _null_or_arr(executor._d_load_p0),
                        _null_or_arr(executor._d_load_dp),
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
            executor._k_cd2_sync(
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
                        histories[c_i][sample_cursor : sample_cursor + ring_fill] = h3[:, :, c_i]
            if do_energy:
                fluid_energy[sample_cursor : sample_cursor + ring_fill] = cp.asnumpy(
                    d_energy_ring[:ring_fill]
                )
            sample_cursor += ring_fill
            ring_fill = 0
            d_row.fill(0)

        # Initial t = 0 sample + VTK
        executor._emit_sample_and_energy(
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
        executor._k_bump(
            (1,),
            (1,),
            (np.uint64(0), np.int32(0), d_row, np.int32(1), d_sample_idx, np.int32(1)),
        )
        ring_fill = 1
        _flush_ring()
        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        executor._emit_vtk_snapshot(cp, vtk_writer, 0, dt, g0, u1, u2, u3, v1, v2, v3, p)

        save_every_use = max(1, int(save_every))
        rep = max(1, int(report_every)) if report_every is not None else max(1, n_steps // 10)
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
                if not check_arrays_finite_gpu(u1, u2, u3, v1, v2, v3, p, w, p_int):
                    raise NonFiniteStateError(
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
            executor._k_bump(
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
                executor._emit_sample_and_energy(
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
                executor._k_bump(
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
                executor._emit_vtk_snapshot(
                    cp, vtk_writer, step, dt, gk_step, u1, u2, u3, sv1, sv2, sv3, p
                )
            _check_report()

        # Capture steady-state `stride`-step CD2 CUDA Graph for all remaining steps (step >= 2)
        stride_graph = None
        executor.used_cuda_graphs = False
        executor._last_fallbacks = []
        can_graph = (
            executor.cuda_graphs_requested
            and (n_steps - step) >= stride
            and (vtk_writer is None or save_every_use % stride == 0)
        )
        if can_graph:
            s_c = _count_8color_launches(executor._s_y_counts, m.nx, m.nz) if m.Ny_s > 0 else 0
            f_c = _count_8color_launches(executor._f_y_counts, m.nx, m.nz) if m.Ny_f > 0 else 0
            cd_nodes = (s_c + 1 if m.Ny_s > 0 else 0) + (f_c + 1 if m.Ny_f > 0 else 0)

            def _emit_cd_graph() -> None:
                for off_s in range(stride):
                    _emit_cd2_step(off_s, dt)
                if m.observable == "velocity":
                    _emit_sync_vel(False)
                    vs1, vs2, vs3 = sv1, sv2, sv3
                else:
                    vs1, vs2, vs3 = v1, v2, v3
                executor._emit_sample_and_energy(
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
                executor._k_bump(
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

            stride_graph = executor._capture_graph(cp, stride * cd_nodes + 5, _emit_cd_graph)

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
                    executor._emit_vtk_snapshot(
                        cp, vtk_writer, step, dt, gk_step, u1, u2, u3, sv1, sv2, sv3, p
                    )
            else:
                _emit_cd2_step(0, dt)
                executor._k_bump(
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
                    executor._emit_sample_and_energy(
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
                    executor._k_bump(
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
                    executor._emit_vtk_snapshot(
                        cp, vtk_writer, step, dt, gk_step, u1, u2, u3, sv1, sv2, sv3, p
                    )
            _check_report()

        _flush_ring()
        cp.cuda.get_current_stream().synchronize()
        loop_seconds = pytime.perf_counter() - t_loop

    return times, histories, fluid_energy, loop_seconds
