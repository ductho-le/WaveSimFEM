"""Central-difference leapfrog CUDA runner for 2D matrix-free execution."""

from __future__ import annotations

import time as pytime
from collections.abc import Callable
from typing import Any

import numpy as np

from wavesimfem.errors import NonFiniteStateError
from wavesimfem.gpu.graphs import (
    capture_cuda_graph,
    check_arrays_finite_gpu,
    history_ring_rows,
)
from wavesimfem.matrix_free._cuda.common import (
    _check_vtk_fields_finite,
    _effective_chunk_bytes,
    _null_or_arr,
    _synced_stream,
)
from wavesimfem.matrix_free.cpu import _expand_initial_p
from wavesimfem.matrix_free.model import _precompute_source_table
from wavesimfem.storage import HistoryStore


def run_central_diff(
    self: Any,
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
    fallbacks: list[str] = []
    self._last_fallbacks = fallbacks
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
    chunk_rows = history_ring_rows(
        max(1, n_samples - 1),
        sample_bytes,
        chunk_bytes=_effective_chunk_bytes(),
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
                _check_vtk_fields_finite(step_now, u1_h, u2_h, v1_h, v2_h, p_h, label="2D CUDA CD2")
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
                assert d_energy_ring is not None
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
            kernels_per_step = per_field_k * ((1 if m.Ny_s > 0 else 0) + (1 if m.Ny_f > 0 else 0))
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
                    warn_prefix="CUDA Graph capture",
                    fallbacks=fallbacks,
                )
                if unit_graph is not None:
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
                        batch_graph = capture_cuda_graph(
                            lambda: _emit_units(target_units),
                            stream=active_stream,
                            est_nodes=target_units * unit_nodes,
                            max_nodes=4096,
                            warn_prefix="CUDA Graph capture",
                            fallbacks=fallbacks,
                        )
                        if batch_graph is not None:
                            batch_samples = target_units * graph_unit_samples
                else:
                    self.used_cuda_graphs = False

            save_every_eff = max(1, int(save_every))
            next_vtk_step = save_every_eff if vtk_writer is not None else n_steps + 1

            rep = max(1, int(report_every)) if report_every is not None else max(1, n_steps // 10)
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
                    assert d_energy_ring is not None
                    fluid_energy[write_cursor : write_cursor + pending] = cp.asnumpy(
                        d_energy_ring[:pending]
                    )
                write_cursor += pending
                pending = 0
                d_row.fill(0)

            def _check_finite(step_now: int) -> None:
                if not check_arrays_finite_gpu(*solid_state_vecs, *fluid_state_vecs):
                    raise NonFiniteStateError(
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
            elif total_rec_samples == 0:
                active_stream.synchronize()
                _check_finite(n_steps)
            if vtk_writer is not None and last_vtk_step != n_steps:
                _emit_vtk_cd_gpu(n_steps, cur_parity)
            _flush_ring()
            active_stream.synchronize()
            loop_seconds = pytime.perf_counter() - t_loop

    return times, histories, fluid_energy, loop_seconds
