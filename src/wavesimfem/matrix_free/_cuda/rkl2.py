"""Proposition 2 Strang(RKL2, Wave-RK4, RKL2) CUDA runner for 2D matrix-free execution."""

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
    validate_rkl2_stages,
)
from wavesimfem.matrix_free._cuda.common import (
    _check_vtk_fields_finite,
    _effective_chunk_bytes,
    _null_or_arr,
    _synced_stream,
)
from wavesimfem.matrix_free.cpu import _expand_initial_p
from wavesimfem.matrix_free.model import _apply_fluid_phys_op, _precompute_source_table
from wavesimfem.numerics import rkl2_coefficients, rkl2_stage_count
from wavesimfem.storage import HistoryStore


def run_rkl2_split(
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
    s_solid: int | None = None,
    s_fluid: int | None = None,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
    """Run Proposition 2 ``Strang(RKL2, Wave-RK4, RKL2)`` on CUDA with CUDA Graphs."""
    import cupy as cp

    from wavesimfem.matrix_free.bounds import matrix_free_lanczos_bounds

    m = self.model
    self.used_cuda_graphs = False
    fallbacks: list[str] = []
    self._last_fallbacks = fallbacks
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
    s_s, s_p = validate_rkl2_stages(
        s_solid,
        s_fluid,
        has_solid_damping=(m.Ny_s > 0 and m.solid_has_damping),
        has_fluid_damping=(m.Ny_f > 0 and m.fluid_has_damping),
    )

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
                    if s_p >= 3:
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
                _check_vtk_fields_finite(
                    step_now, u1_h, u2_h, v1_h, v2_h, p_h, label="2D CUDA RKL2-split"
                )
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
                assert d_energy_ring is not None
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
            nodes_per_sample = stride * kernels_per_step + 2 + (3 if do_energy else 0)
            if self.cuda_graphs_requested and total_rec_samples > 0:
                target_steps = int(getattr(self, "_rk4_graph_target_steps", 256))
                max_batch_nodes = max(1, 4096 // max(1, nodes_per_sample))
                target_batch = max(
                    1,
                    min(
                        chunk_rows,
                        total_rec_samples,
                        max(1, target_steps // max(1, stride)),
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
                    warn_prefix="RKL2-split CUDA Graph capture",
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
                        warn_prefix="RKL2-split CUDA Graph capture",
                        fallbacks=fallbacks,
                    )
                    if batch_graph is not None:
                        batch_samples = target_batch
                if sample_graph is None:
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
