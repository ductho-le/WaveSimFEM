"""Batched 3D-grid CUDA central-difference (leapfrog) time-stepping loop."""

from __future__ import annotations

import time as pytime
from typing import Any

import numpy as np

from wavesimfem.errors import NonFiniteStateError
from wavesimfem.gpu.graphs import capture_cuda_graph, check_arrays_finite_gpu
from wavesimfem.matrix_free.cuda import _null_or_arr, _synced_stream


def _effective_chunk_bytes() -> int:
    from wavesimfem.matrix_free import batched as _batched

    return _batched._effective_chunk_bytes()


def run_batched_central_diff(
    self: Any,
    dt: float,
    n_steps: int,
    stride: int,
    *,
    record_energy: bool = True,
) -> tuple[np.ndarray, list[list[np.ndarray]], list[np.ndarray], float]:
    import cupy as cp

    m0 = self.m0
    self.used_cuda_graphs = False
    fallbacks: list[str] = []
    self._last_fallbacks = fallbacks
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
    chunk_rows = int(min(max(1, n_samples - 1), max(1, _effective_chunk_bytes() // sample_bytes)))

    with self.device_context():
        active_stream = cp.cuda.Stream(non_blocking=True)
        with _synced_stream(active_stream):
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
            d_energy_ring = cp.zeros((B, chunk_rows, 2), dtype=cp.float64) if do_energy else None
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
                if do_energy and self._energy_n_blocks > 0:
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
                            self._d_energy_block_buf,
                            d_sample_idx,
                            np.int32(row_offset),
                            np.int32(m0.Nx),
                            np.int32(m0.nx),
                            np.int32(m0.ny_f_cells),
                            self._d_hx,
                            np.int32(m0.Ny_f),
                            np.int32(pres_hist_b_stride),
                        ),
                    )
                    self._k_energy_reduce(
                        (1, 1, B),
                        (256,),
                        (
                            self._d_energy_block_buf,
                            np.int32(self._energy_n_blocks),
                            d_energy_ring,
                            d_row,
                            np.int32(row_offset),
                            np.int32(chunk_rows),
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
                assert d_energy_ring is not None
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
            unit_nodes = (
                graph_unit_samples * (stride * max(1, kernels_per_step) + (3 if do_energy else 1))
                + 2
            )
            if (
                self.cuda_graphs_requested
                and (total_rec_samples - 1) >= graph_unit_samples
                and chunk_rows >= graph_unit_samples
            ):

                def _emit_units(n_units: int) -> None:
                    total_s = n_units * graph_unit_samples
                    if do_energy:
                        _launch_zero_energy(0, total_s)
                    p_cur = aligned_parity
                    for r_off in range(total_s):
                        base_off = r_off * stride
                        for k in range(stride):
                            p_nxt = 1 - p_cur
                            _launch_cd2_step(p_cur, p_nxt, dt, step_offset=base_off + k, bump=False)
                            p_cur = p_nxt
                        _launch_record(
                            p_cur,
                            vel_mode="steady",
                            row_offset=r_off,
                            zero_energy=False,
                            bump=False,
                        )
                    _launch_bump(total_s * stride, total_s, total_s)

                unit_graph = capture_cuda_graph(
                    lambda: _emit_units(1),
                    stream=active_stream,
                    est_nodes=unit_nodes,
                    max_nodes=4096,
                    warn_prefix="Batched CD2 CUDA Graph capture",
                    fallbacks=fallbacks,
                )
                if unit_graph is not None:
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
                        batch_graph = capture_cuda_graph(
                            lambda: _emit_units(target_units),
                            stream=active_stream,
                            est_nodes=target_units * unit_nodes,
                            max_nodes=4096,
                            warn_prefix="Batched CD2 CUDA Graph capture",
                            fallbacks=fallbacks,
                        )
                        if batch_graph is not None:
                            batch_samples = target_units * graph_unit_samples
                else:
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
                    assert d_energy_ring is not None
                    e_h = cp.asnumpy(d_energy_ring[:, :pending, :])
                    for b in range(B):
                        fluid_energies[b][write_cursor:end] = e_h[b]
                write_cursor = end
                pending = 0
                d_row.fill(0)

            def _check_finite(step_now: int) -> None:
                if not check_arrays_finite_gpu(*solid_state_vecs, *fluid_state_vecs):
                    raise NonFiniteStateError(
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
                    unit_graph is not None
                    and cur_parity == aligned_parity
                    and rem_tot >= graph_unit_samples
                    and pending > 0
                    and rem_ring < graph_unit_samples
                ):
                    _flush_ring()
                    rem_ring = chunk_rows
                if (
                    batch_graph is not None
                    and cur_parity == aligned_parity
                    and rem_tot >= batch_samples
                    and rem_ring >= batch_samples
                ):
                    batch_graph.launch(stream=active_stream)
                    self.used_cuda_graphs = True
                    samples_done += batch_samples
                    pending += batch_samples
                elif (
                    unit_graph is not None
                    and cur_parity == aligned_parity
                    and rem_tot >= graph_unit_samples
                    and rem_ring >= graph_unit_samples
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
            elif total_rec_samples == 0:
                active_stream.synchronize()
                _check_finite(n_steps)
            _flush_ring()
            active_stream.synchronize()
            loop_seconds = pytime.perf_counter() - t_loop

    return times, histories, fluid_energies, loop_seconds
