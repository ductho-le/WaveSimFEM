"""Classical RK4 CUDA runner (exact GL and SEM-GLL) for 2D matrix-free execution."""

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


def run_rk4(
    self: Any,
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
        res_cd: tuple[np.ndarray, list[np.ndarray], np.ndarray, float] = self._run_central_diff(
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
        return res_cd
    if integrator == "rkl2_split":
        res_rkl2: tuple[np.ndarray, list[np.ndarray], np.ndarray, float] = self._run_rkl2_split(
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
        return res_rkl2
    if integrator != "rk4":
        raise ValueError(
            f"Unknown integrator {integrator!r}; choose 'rk4', 'central_diff', or 'rkl2_split'"
        )
    import cupy as cp

    m = self.model
    self.used_cuda_graphs = False
    fallbacks: list[str] = []
    self._last_fallbacks = fallbacks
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
    chunk_rows = history_ring_rows(
        max(1, n_samples - 1),
        sample_bytes,
        chunk_bytes=_effective_chunk_bytes(),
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
                solid_state_vecs: tuple[Any, ...] = (U1, U2, V1, V2)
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
                    fluid_state_vecs: tuple[Any, ...] = (P, W, P_int)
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
                _check_vtk_fields_finite(step_now, u1_h, u2_h, v1_h, v2_h, p_h)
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
                assert d_energy_ring is not None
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
            nodes_per_sample = stride * max(1, kernels_per_step) + 2 + (3 if do_energy else 0)
            if self.cuda_graphs_requested and total_rec_samples > 0:
                # Target ~256 steps per batch graph launch, bounded by chunk_rows, run length, and node cap
                target_steps = int(getattr(self, "_rk4_graph_target_steps", 256))
                max_batch_nodes = max(1, 4096 // max(1, nodes_per_sample))
                target_batch = max(
                    1,
                    min(
                        chunk_rows,
                        total_rec_samples,
                        target_steps // max(1, stride),
                        max_batch_nodes,
                    ),
                )

                def _emit_sample() -> None:
                    if do_energy:
                        _launch_zero_energy(0, 1)
                    for s_off in range(stride):
                        _launch_one_step(s_off, bump=False)
                    _launch_record(0, zero_energy=False, bump=False)
                    _launch_bump(stride, 1, 1)

                sample_graph = capture_cuda_graph(
                    _emit_sample,
                    stream=active_stream,
                    est_nodes=nodes_per_sample,
                    max_nodes=4096,
                    warn_prefix="CUDA Graph capture",
                    fallbacks=fallbacks,
                )
                if sample_graph is not None and target_batch > 1:

                    def _emit_batch() -> None:
                        if do_energy:
                            _launch_zero_energy(0, target_batch)
                        for r_off in range(target_batch):
                            base_off = r_off * stride
                            for k in range(stride):
                                _launch_one_step(base_off + k, bump=False)
                            _launch_record(r_off, zero_energy=False, bump=False)
                        _launch_bump(target_batch * stride, target_batch, target_batch)

                    batch_graph = capture_cuda_graph(
                        _emit_batch,
                        stream=active_stream,
                        est_nodes=target_batch * nodes_per_sample,
                        max_nodes=4096,
                        warn_prefix="CUDA Graph capture",
                        fallbacks=fallbacks,
                    )
                    if batch_graph is not None:
                        batch_samples = target_batch
                if sample_graph is None:
                    self.used_cuda_graphs = False

            # Main time-marching loop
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
                elif sample_graph is not None and (vtk_writer is None or steps_to_vtk >= stride):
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
