"""3D CUDA 2-level horizontal-slab LTS-RK4 time-stepping driver."""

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
from wavesimfem.matrix_free.cuda import _null_or_arr, _synced_stream
from wavesimfem.storage import HistoryStore


def run_lts(
    executor: Any,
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

    m = executor.model
    p_ratio = int(partition.p)
    dt_f = float(dt_c) / p_ratio
    dt_t = executor.dtype
    sc = executor._scalar
    c_st = (0.0, 0.5, 0.5, 1.0)

    src_coarse, src_fine, pres_g_steps, pres_I_steps = precompute_lts_source_tables(
        m.cfg, dt_c, n_coarse, p_ratio, m.field_layout
    )
    src_stride = int(src_coarse.shape[2])
    n_samples = n_coarse // stride + 1
    times = np.arange(n_samples, dtype=np.float64) * (stride * dt_c)
    ncomp = 1 if m.observable == "pressure" else 3
    n_sensors = executor._n_sensors
    do_energy = bool(record_energy and m.Ny_f > 0)
    need_p_int = bool(m.Ny_f > 0 and (m.observable == "particle_velocity" or do_energy))
    alloc = history_store.zeros if history_store is not None else np.zeros
    histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
    fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

    with (
        cp.cuda.Device(executor.device_id),
        _synced_stream(cp.cuda.Stream.null if stream is None else stream),
    ):
        executor._refresh_const_regions(cp)
        d_src_c = cp.asarray(np.ascontiguousarray(src_coarse, dtype=dt_t))
        d_src_f = cp.asarray(
            np.ascontiguousarray(src_fine.reshape(n_coarse * p_ratio, 4, src_stride), dtype=dt_t)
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

        s_mode = 2 if executor._has_s_nondiag else 0
        f_mode = 2 if executor._has_f_nondiag else 0

        def _emit_macro_step(step_offset: int) -> None:
            # 1. Save y^n on each collar plane
            for ci, cut in enumerate(partition.cuts):
                executor._k_lts_collar(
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
                executor._launch_8color_fluid(pin, win, rp_acc, f_mode, y_lists=yl_c, y_counts=yc_c)
                for ci, cut in enumerate(partition.cuts):
                    r_lo, r_hi = cut.coarse_stage_range(s_i)
                    tot_r = (r_hi - r_lo) * nzx
                    grid_r = ((tot_r + _NODAL_THREADS - 1) // _NODAL_THREADS,)
                    executor._k_rk4_f_rng(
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
                executor._k_lts_collar(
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

                    executor._launch_8color_solid(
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
                    executor._launch_8color_fluid(
                        pin, win, rp_acc, f_mode, y_lists=yl_f, y_counts=yc_f
                    )
                    executor._k_rk4_s(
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
                        executor._k_rk4_f_rng(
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
                        executor._k_lts_collar(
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
                executor._k_lts_collar(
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
                        histories[c_i][sample_cursor : sample_cursor + ring_fill] = h3[:, :, c_i]
            if record_energy:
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
            record_energy=record_energy,
        )
        executor._k_bump(
            (1,),
            (1,),
            (np.uint64(0), np.int32(0), d_row, np.int32(1), d_sample_idx, np.int32(1)),
        )
        ring_fill = 1
        _flush_ring()
        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        executor._emit_vtk_snapshot(cp, vtk_writer, 0, dt_c, g0, u1, u2, u3, v1, v2, v3, p)

        save_every_use = max(1, int(save_every))
        rep = report_every if report_every is not None else max(1, n_coarse // 10)
        stride_graph = None
        executor.used_cuda_graphs = False
        executor._last_fallbacks = []
        can_graph = (
            executor.cuda_graphs_requested
            and n_coarse >= stride
            and (vtk_writer is None or save_every_use % stride == 0)
        )
        if can_graph:
            # Warm up CuPy's fill elementwise kernel before stream capture
            rp_acc.fill(0)
            s_c = _count_8color_launches(executor._s_y_counts, m.nx, m.nz)
            coarse_c = sum(_count_8color_launches(yc, m.nx, m.nz) for _, yc in coarse_y_colors)
            fine_c = _count_8color_launches(fine_y_colors[1], m.nx, m.nz)
            macro_nodes = (
                3 * n_cuts
                + coarse_c
                + 4 * (1 + n_cuts)
                + p_ratio * 4 * (s_c + 1 + fine_c + 1 + len(partition.fine_fluid_ranges) + n_cuts)
            )

            def _emit_lts_graph() -> None:
                for off_s in range(stride):
                    _emit_macro_step(off_s)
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
                    record_energy=record_energy,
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
                executor._k_bump(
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

            stride_graph = executor._capture_graph(cp, stride * macro_nodes + 5, _emit_lts_graph)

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
                    executor._emit_vtk_snapshot(
                        cp, vtk_writer, step, dt_c, gk_step, u1, u2, u3, v1, v2, v3, p
                    )
            else:
                _emit_macro_step(0)
                executor._k_bump(
                    (1,),
                    (1,),
                    (d_step, np.int32(1), np.uint64(0), np.int32(0), np.uint64(0), np.int32(0)),
                )
                executor._k_bump(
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
                        record_energy=record_energy,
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
                if vtk_writer is not None and (step % save_every_use == 0 or step == n_coarse):
                    gk_step = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
                    executor._emit_vtk_snapshot(
                        cp, vtk_writer, step, dt_c, gk_step, u1, u2, u3, v1, v2, v3, p
                    )

            if step >= next_rep or step == n_coarse:
                while next_rep <= step:
                    next_rep += rep
                if not check_arrays_finite_gpu(u1, u2, u3, v1, v2, v3, p, w, p_int):
                    raise NonFiniteStateError(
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
