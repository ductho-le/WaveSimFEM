"""3D CUDA RK4 and Proposition-2 RKL2-split time-stepping driver."""

from __future__ import annotations

import time as pytime
from collections.abc import Callable
from typing import Any, cast

import numpy as np

from wavesimfem.errors import NonFiniteStateError
from wavesimfem.gpu.graphs import check_arrays_finite_gpu, validate_rkl2_stages
from wavesimfem.matrix_free._cuda_3d.common import (
    _NODAL_THREADS,
    _count_8color_launches,
    _ring_rows,
)
from wavesimfem.matrix_free.bounds_3d import matrix_free_certified_bounds_3d
from wavesimfem.matrix_free.cpu_3d import _expand_initial_p_3d
from wavesimfem.matrix_free.cuda import _null_or_arr, _synced_stream
from wavesimfem.matrix_free.model import _precompute_source_table
from wavesimfem.matrix_free.model_3d import _apply_fluid_phys_op_3d
from wavesimfem.numerics import rkl2_coefficients, rkl2_stage_count
from wavesimfem.storage import HistoryStore


def run_rk4(
    executor: Any,
    dt: float,
    n_steps: int,
    stride: int,
    *,
    integrator: str = "rk4",
    record_energy: bool = True,
    history_store: HistoryStore | None = None,
    report_every: int | None = None,
    log_func: Callable[[str], None] | None = None,
    vtk_writer: Any | None = None,
    save_every: int = 1,
    stream: Any | None = None,
    initial_p: np.ndarray | None = None,
    s_solid: int | None = None,
    s_fluid: int | None = None,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
    """Unified CUDA-Graph / ring-buffer / VTK runner for 3D rk4, central_diff, and rkl2_split."""
    import cupy as cp

    if integrator == "central_diff":
        return cast(
            tuple[np.ndarray, list[np.ndarray], np.ndarray, float],
            executor._run_central_diff(
                dt,
                n_steps,
                stride,
                record_energy=record_energy,
                history_store=history_store,
                report_every=report_every,
                log_func=log_func,
                vtk_writer=vtk_writer,
                save_every=save_every,
                stream=stream,
                initial_p=initial_p,
            ),
        )
    if integrator not in ("rk4", "rkl2_split"):
        raise ValueError(
            "3D CUDA matrix-free supports 'rk4', 'central_diff', or 'rkl2_split', "
            f"got {integrator!r}"
        )
    m = executor.model
    dt_t = executor.dtype
    sc = executor._scalar
    is_rkl2 = integrator == "rkl2_split"

    # RKL2 stage counts & coefficients
    s_s = s_p = 0
    rkl_s = rkl_p = None
    if is_rkl2:
        if s_solid is None or s_fluid is None:
            bounds = matrix_free_certified_bounds_3d(m)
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
            has_solid_damping=bool(m.Ny_s > 0 and m.solid_has_damping),
            has_fluid_damping=bool(m.Ny_f > 0 and m.fluid_has_damping),
        )
        rkl_s = rkl2_coefficients(s_s) if s_s >= 3 else None
        rkl_p = rkl2_coefficients(s_p) if s_p >= 3 else None

    src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
        m.cfg, dt, n_steps, m.field_layout, n_stages=4, impulse_mode=is_rkl2
    )
    src_stride = int(src_table.shape[2])
    n_samples = n_steps // stride + 1
    times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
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
        d_src = executor._to_dev(cp, src_table, dt_t)
        d_pres_g = (
            executor._to_dev(cp, pres_g_steps[::stride], dt_t) if pres_g_steps is not None else None
        )
        d_pres_I = (
            executor._to_dev(cp, pres_I_steps[::stride], dt_t) if pres_I_steps is not None else None
        )

        s_shape = (m.Ny_s, m.Nz, m.Nx)
        f_shape = (m.Ny_f, m.Nz, m.Nx)
        if m.Ny_s > 0:
            u1 = cp.zeros(s_shape, dtype=dt_t)
            u2 = cp.zeros(s_shape, dtype=dt_t)
            u3 = cp.zeros(s_shape, dtype=dt_t)
            v1 = cp.zeros(s_shape, dtype=dt_t)
            v2 = cp.zeros(s_shape, dtype=dt_t)
            v3 = cp.zeros(s_shape, dtype=dt_t)
            tu1 = cp.zeros(s_shape, dtype=dt_t)
            tu2 = cp.zeros(s_shape, dtype=dt_t)
            tu3 = cp.zeros(s_shape, dtype=dt_t)
            tv1 = cp.zeros(s_shape, dtype=dt_t)
            tv2 = cp.zeros(s_shape, dtype=dt_t)
            tv3 = cp.zeros(s_shape, dtype=dt_t)
            acc_u1 = cp.zeros(s_shape, dtype=dt_t)
            acc_u2 = cp.zeros(s_shape, dtype=dt_t)
            acc_u3 = cp.zeros(s_shape, dtype=dt_t)
            acc_v1 = cp.zeros(s_shape, dtype=dt_t)
            acc_v2 = cp.zeros(s_shape, dtype=dt_t)
            acc_v3 = cp.zeros(s_shape, dtype=dt_t)
            r1_acc = cp.zeros(s_shape, dtype=dt_t)
            r2_acc = cp.zeros(s_shape, dtype=dt_t)
            r3_acc = cp.zeros(s_shape, dtype=dt_t)
            s_grid_1d = ((m.Ny_s * m.Nz * m.Nx + _NODAL_THREADS - 1) // _NODAL_THREADS,)
        else:
            u1 = u2 = u3 = v1 = v2 = v3 = None
            tu1 = tu2 = tu3 = tv1 = tv2 = tv3 = None
            acc_u1 = acc_u2 = acc_u3 = acc_v1 = acc_v2 = acc_v3 = None
            r1_acc = r2_acc = r3_acc = None
            s_grid_1d = (0,)

        d_h0 = None
        if m.Ny_f > 0:
            p = cp.zeros(f_shape, dtype=dt_t)
            w = cp.zeros(f_shape, dtype=dt_t)  # RK4: dp/dt; RKL2: z (pressure impulse)
            if is_rkl2:
                p_int = w
                acc_I = None
            else:
                p_int = cp.zeros(f_shape, dtype=dt_t) if need_p_int else None
                acc_I = cp.zeros(f_shape, dtype=dt_t) if need_p_int else None
            tp = cp.zeros(f_shape, dtype=dt_t)
            tw = cp.zeros(f_shape, dtype=dt_t)
            acc_p = cp.zeros(f_shape, dtype=dt_t)
            acc_w = cp.zeros(f_shape, dtype=dt_t)
            rp_acc = cp.zeros(f_shape, dtype=dt_t)
            f_grid_1d = ((m.Ny_f * m.Nz * m.Nx + _NODAL_THREADS - 1) // _NODAL_THREADS,)
            if initial_p is not None:
                inv_p_f64 = (
                    m.inv_sqrt_wy_p[:, None, None]
                    * m.inv_sqrt_wz[None, :, None]
                    * m.inv_sqrt_wx[None, None, :]
                )
                p_phys = _expand_initial_p_3d(m, initial_p)
                with np.errstate(over="ignore"):
                    p_scaled = p_phys / inv_p_f64
                if not np.isfinite(p_scaled).all():
                    raise ValueError(
                        f"3D matrix-free initial_p exceeds requested precision ({executor.precision})"
                    )
                p = executor._to_dev(cp, p_scaled, dt_t)
                if is_rkl2 and s_p >= 3:
                    dp_p0 = _apply_fluid_phys_op_3d(m, p_phys, include_k=False, include_d=True)
                    with np.errstate(over="ignore"):
                        h0_f64 = dp_p0 * inv_p_f64 * m.free_p_mask
                    if not np.isfinite(h0_f64).all():
                        raise ValueError(
                            "3D matrix-free RKL2 initial_p damping exceeds requested "
                            f"precision ({executor.precision})"
                        )
                    if np.any(h0_f64 != 0.0):
                        d_h0 = executor._to_dev(cp, h0_f64, dt_t)
        else:
            p = w = p_int = tp = tw = acc_p = acc_w = acc_I = rp_acc = None
            f_grid_1d = (0,)

        d_iface_buf = cp.zeros((m.n_ifaces, m.Nz, m.Nx), dtype=dt_t) if m.n_ifaces > 0 else None

        # Ring buffer sizing (bounded host transfers)
        ring_rows = _ring_rows(n_samples, ncomp, n_sensors, dt_t.itemsize)
        d_ring = cp.zeros((ring_rows, max(1, ncomp * n_sensors)), dtype=dt_t)
        d_energy_ring = cp.zeros((ring_rows, 2), dtype=cp.float64)
        d_step = cp.zeros((1,), dtype=cp.int32)
        d_row = cp.zeros((1,), dtype=cp.int32)
        d_sample_idx = cp.zeros((1,), dtype=cp.int32)

        # Step emitter plug-in: emits one complete step (RK4 or Strang-RKL2)
        dt_half_f = 0.5 * float(dt)

        def _emit_rkl2_half_solid() -> None:
            if s_s < 3 or m.Ny_s == 0:
                return
            assert rkl_s is not None
            mu_t1, mu, nu, mu_t, gamma_t = rkl_s
            # Alias RKL2 temporaries onto idle RK4 buffers (zero extra VRAM!):
            # L0 -> (acc_u1,2,3), A -> (tu1,2,3), B -> (tv1,2,3), C -> (acc_v1,2,3)
            L1_0, L2_0, L3_0 = acc_u1, acc_u2, acc_u3
            buf_a = (tu1, tu2, tu3)
            buf_b = (tv1, tv2, tv3)
            buf_c = (acc_v1, acc_v2, acc_v3)
            # Stage 1: evaluate D_s(v) -> store L0 and y_1 into buf_a
            if executor._has_s_nondiag:
                executor._launch_8color_solid(
                    None, None, None, v1, v2, v3, r1_acc, r2_acc, r3_acc, 1
                )
            executor._k_rkl2_s(
                s_grid_1d,
                (_NODAL_THREADS,),
                (
                    v1,
                    v2,
                    v3,
                    v1,
                    v2,
                    v3,
                    v1,
                    v2,
                    v3,
                    L1_0,
                    L2_0,
                    L3_0,
                    r1_acc,
                    r2_acc,
                    r3_acc,
                    buf_a[0],
                    buf_a[1],
                    buf_a[2],
                    executor._d_inv_wx,
                    executor._d_inv_wz,
                    executor._d_inv_wy_s,
                    executor._d_free_ux,
                    executor._d_free_uy,
                    executor._d_free_uz,
                    executor._d_gx_node,
                    executor._d_gz_node,
                    executor._d_s_gy_node,
                    np.int32(m.Nx),
                    np.int32(m.Nz),
                    np.int32(m.Ny_s),
                    np.int32(1),
                    sc(m.alpha_sp),
                    sc(0.0),
                    sc(0.0),
                    sc(0.0),
                    sc(mu_t1 * dt_half_f),
                    sc(0.0),
                ),
            )
            ym2 = (v1, v2, v3)
            ym1 = buf_a
            ring_bufs = [buf_b, buf_c, buf_a]
            for j in range(s_s - 1):
                is_last = j == s_s - 2
                yout = (v1, v2, v3) if is_last else ring_bufs[j % 3]
                if executor._has_s_nondiag:
                    executor._launch_8color_solid(
                        None, None, None, ym1[0], ym1[1], ym1[2], r1_acc, r2_acc, r3_acc, 1
                    )
                executor._k_rkl2_s(
                    s_grid_1d,
                    (_NODAL_THREADS,),
                    (
                        v1,
                        v2,
                        v3,
                        ym1[0],
                        ym1[1],
                        ym1[2],
                        ym2[0],
                        ym2[1],
                        ym2[2],
                        L1_0,
                        L2_0,
                        L3_0,
                        r1_acc,
                        r2_acc,
                        r3_acc,
                        yout[0],
                        yout[1],
                        yout[2],
                        executor._d_inv_wx,
                        executor._d_inv_wz,
                        executor._d_inv_wy_s,
                        executor._d_free_ux,
                        executor._d_free_uy,
                        executor._d_free_uz,
                        executor._d_gx_node,
                        executor._d_gz_node,
                        executor._d_s_gy_node,
                        np.int32(m.Nx),
                        np.int32(m.Nz),
                        np.int32(m.Ny_s),
                        np.int32(0),
                        sc(m.alpha_sp),
                        sc(mu[j]),
                        sc(nu[j]),
                        sc(1.0 - mu[j] - nu[j]),
                        sc(mu_t[j] * dt_half_f),
                        sc(gamma_t[j] * dt_half_f),
                    ),
                )
                ym2, ym1 = ym1, yout

        def _emit_rkl2_half_fluid() -> None:
            if s_p < 3 or m.Ny_f == 0:
                return
            assert rkl_p is not None
            mu_t1, mu, nu, mu_t, gamma_t = rkl_p
            # Alias RKL2 temporaries onto idle Wave-RK4 buffers:
            # L0 -> acc_w, buf_a -> tp, buf_b -> tw, buf_c -> acc_p
            L0, buf_a, buf_b, buf_c = acc_w, tp, tw, acc_p
            if executor._has_f_nondiag:
                executor._launch_8color_fluid(None, p, rp_acc, 1)
            executor._k_rkl2_f(
                f_grid_1d,
                (_NODAL_THREADS,),
                (
                    p,
                    p,
                    p,
                    L0,
                    rp_acc,
                    buf_a,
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
                    np.int32(m.Nx),
                    np.int32(m.Nz),
                    np.int32(m.Ny_f),
                    np.int32(1),
                    sc(m.alpha_sp),
                    sc(0.0),
                    sc(0.0),
                    sc(0.0),
                    sc(mu_t1 * dt_half_f),
                    sc(0.0),
                ),
            )
            ym2 = p
            ym1 = buf_a
            ring_bufs = [buf_b, buf_c, buf_a]
            for j in range(s_p - 1):
                is_last = j == s_p - 2
                yout = p if is_last else ring_bufs[j % 3]
                if executor._has_f_nondiag:
                    executor._launch_8color_fluid(None, ym1, rp_acc, 1)
                executor._k_rkl2_f(
                    f_grid_1d,
                    (_NODAL_THREADS,),
                    (
                        p,
                        ym1,
                        ym2,
                        L0,
                        rp_acc,
                        yout,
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
                        np.int32(m.Nx),
                        np.int32(m.Nz),
                        np.int32(m.Ny_f),
                        np.int32(0),
                        sc(m.alpha_sp),
                        sc(mu[j]),
                        sc(nu[j]),
                        sc(1.0 - mu[j] - nu[j]),
                        sc(mu_t[j] * dt_half_f),
                        sc(gamma_t[j] * dt_half_f),
                    ),
                )
                ym2, ym1 = ym1, yout

        def _emit_step(step_offset: int) -> None:
            if is_rkl2:
                _emit_rkl2_half_solid()
                _emit_rkl2_half_fluid()
                for stg in range(4):
                    u1i, u2i, u3i = (u1, u2, u3) if stg == 0 else (tu1, tu2, tu3)
                    v1i, v2i, v3i = (v1, v2, v3) if stg == 0 else (tv1, tv2, tv3)
                    zi, pi = (w, p) if stg == 0 else (tw, tp)
                    if m.Ny_s > 0:
                        executor._launch_8color_solid(
                            u1i, u2i, u3i, None, None, None, r1_acc, r2_acc, r3_acc, 0
                        )
                    if m.Ny_f > 0:
                        executor._launch_8color_fluid(zi, None, rp_acc, 0)
                    if m.Ny_s > 0:
                        executor._k_wave_s(
                            s_grid_1d,
                            (_NODAL_THREADS,),
                            (
                                u1,
                                u2,
                                u3,
                                v1,
                                v2,
                                v3,
                                v1i,
                                v2i,
                                v3i,
                                r1_acc,
                                r2_acc,
                                r3_acc,
                                tu1,
                                tu2,
                                tu3,
                                tv1,
                                tv2,
                                tv3,
                                acc_u1,
                                acc_u2,
                                acc_u3,
                                acc_v1,
                                acc_v2,
                                acc_v3,
                                _null_or_arr(pi),
                                _null_or_arr(d_iface_buf),
                                executor._d_inv_wx,
                                executor._d_inv_wz,
                                executor._d_inv_wy_s,
                                executor._d_free_ux,
                                executor._d_free_uy,
                                executor._d_free_uz,
                                executor._d_s_iface_frow,
                                executor._d_s_iface_slot,
                                executor._d_s_iface_c,
                                _null_or_arr(executor._d_load_u1),
                                _null_or_arr(executor._d_load_u2),
                                _null_or_arr(executor._d_load_u3),
                                d_src,
                                d_step,
                                np.int32(step_offset),
                                np.int32(stg),
                                np.int32(src_stride),
                                np.int32(m.Nx),
                                np.int32(m.Nz),
                                np.int32(m.Ny_s),
                                sc(dt),
                            ),
                        )
                    if m.Ny_f > 0:
                        executor._k_wave_f(
                            f_grid_1d,
                            (_NODAL_THREADS,),
                            (
                                w,
                                p,
                                pi,
                                rp_acc,
                                tw,
                                tp,
                                acc_w,
                                acc_p,
                                _null_or_arr(d_iface_buf),
                                _null_or_arr(d_h0),
                                executor._d_inv_wx,
                                executor._d_inv_wz,
                                executor._d_inv_wy_p,
                                executor._d_free_p,
                                executor._d_f_iface_slot,
                                executor._d_f_iface_c,
                                _null_or_arr(executor._d_load_p0),
                                _null_or_arr(executor._d_load_dp),
                                d_src,
                                d_step,
                                np.int32(step_offset),
                                np.int32(stg),
                                np.int32(src_stride),
                                np.int32(m.Nx),
                                np.int32(m.Nz),
                                np.int32(m.Ny_f),
                                sc(dt),
                            ),
                        )
                _emit_rkl2_half_solid()
                _emit_rkl2_half_fluid()
                return

            # Standard 4-stage RK4
            s_mode = 2 if executor._has_s_nondiag else 0
            f_mode = 2 if executor._has_f_nondiag else 0
            for stg in range(4):
                u1i, u2i, u3i = (u1, u2, u3) if stg == 0 else (tu1, tu2, tu3)
                v1i, v2i, v3i = (v1, v2, v3) if stg == 0 else (tv1, tv2, tv3)
                pi, wi = (p, w) if stg == 0 else (tp, tw)
                if m.Ny_s > 0:
                    executor._launch_8color_solid(
                        u1i, u2i, u3i, v1i, v2i, v3i, r1_acc, r2_acc, r3_acc, s_mode
                    )
                if m.Ny_f > 0:
                    executor._launch_8color_fluid(pi, wi, rp_acc, f_mode)
                if m.Ny_s > 0:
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
                            v1i,
                            v2i,
                            v3i,
                            r1_acc,
                            r2_acc,
                            r3_acc,
                            tu1,
                            tu2,
                            tu3,
                            tv1,
                            tv2,
                            tv3,
                            acc_u1,
                            acc_u2,
                            acc_u3,
                            acc_v1,
                            acc_v2,
                            acc_v3,
                            _null_or_arr(pi),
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
                            np.int32(stg),
                            np.int32(src_stride),
                            np.int32(m.Nx),
                            np.int32(m.Nz),
                            np.int32(m.Ny_s),
                            sc(dt),
                            sc(m.alpha_sp),
                        ),
                    )
                if m.Ny_f > 0:
                    executor._k_rk4_f(
                        f_grid_1d,
                        (_NODAL_THREADS,),
                        (
                            p,
                            w,
                            _null_or_arr(p_int),
                            pi,
                            wi,
                            rp_acc,
                            tp,
                            tw,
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
                            d_src,
                            d_step,
                            np.int32(step_offset),
                            np.int32(stg),
                            np.int32(src_stride),
                            np.int32(m.Nx),
                            np.int32(m.Nz),
                            np.int32(m.Ny_f),
                            sc(dt),
                            sc(m.alpha_sp),
                        ),
                    )

        # Flush helper: copy filled ring rows to host history arrays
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
            if record_energy and m.Ny_f > 0:
                fluid_energy[sample_cursor : sample_cursor + ring_fill] = cp.asnumpy(
                    d_energy_ring[:ring_fill]
                )
            sample_cursor += ring_fill
            ring_fill = 0
            d_row.fill(0)

        # Initial t = 0 sample + VTK snapshot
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
        executor._emit_vtk_snapshot(cp, vtk_writer, 0, dt, g0, u1, u2, u3, v1, v2, v3, p)

        # Capture a single `stride`-step CUDA Graph if requested and eligible
        save_every_use = max(1, int(save_every))
        rep = max(1, int(report_every)) if report_every is not None else max(1, n_steps // 10)
        stride_graph = None
        executor.used_cuda_graphs = False
        executor._last_fallbacks = []
        can_graph = (
            executor.cuda_graphs_requested
            and n_steps >= stride
            and (vtk_writer is None or save_every_use % stride == 0)
        )
        if can_graph:
            s_c = _count_8color_launches(executor._s_y_counts, m.nx, m.nz) if m.Ny_s > 0 else 0
            f_c = _count_8color_launches(executor._f_y_counts, m.nx, m.nz) if m.Ny_f > 0 else 0
            step_nodes = 4 * ((s_c + 1 if m.Ny_s > 0 else 0) + (f_c + 1 if m.Ny_f > 0 else 0))
            if is_rkl2:
                if s_s >= 3 and m.Ny_s > 0:
                    step_nodes += 2 * s_s * (1 + (s_c if executor._has_s_nondiag else 0))
                if s_p >= 3 and m.Ny_f > 0:
                    step_nodes += 2 * s_p * (1 + (f_c if executor._has_f_nondiag else 0))

            def _emit_run_graph() -> None:
                for off_s in range(stride):
                    _emit_step(off_s)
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

            stride_graph = executor._capture_graph(cp, stride * step_nodes + 4, _emit_run_graph)

        cp.cuda.get_current_stream().synchronize()
        t_loop = pytime.perf_counter()

        step = 0
        next_rep = rep
        while step < n_steps:
            if stride_graph is not None and (n_steps - step) >= stride:
                stride_graph.launch()
                step += stride
                ring_fill += 1
                if ring_fill == ring_rows:
                    _flush_ring()
                if vtk_writer is not None and (step % save_every_use == 0 or step == n_steps):
                    gk_step = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
                    executor._emit_vtk_snapshot(
                        cp, vtk_writer, step, dt, gk_step, u1, u2, u3, v1, v2, v3, p
                    )
            else:
                _emit_step(0)
                executor._k_bump(
                    (1,),
                    (1,),
                    (d_step, np.int32(1), np.uint64(0), np.int32(0), np.uint64(0), np.int32(0)),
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
                if vtk_writer is not None and (step % save_every_use == 0 or step == n_steps):
                    gk_step = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
                    executor._emit_vtk_snapshot(
                        cp, vtk_writer, step, dt, gk_step, u1, u2, u3, v1, v2, v3, p
                    )

            if step >= next_rep or step == n_steps:
                while next_rep <= step:
                    next_rep += rep
                if not check_arrays_finite_gpu(u1, u2, u3, v1, v2, v3, p, w, p_int):
                    raise NonFiniteStateError(f"Non-finite 3D CUDA state at step {step}/{n_steps}")
                if log_func is not None:
                    elapsed = pytime.perf_counter() - t_loop
                    eta = elapsed / step * (n_steps - step)
                    tag = f" (RKL2 s=({s_s},{s_p}))" if is_rkl2 else ""
                    log_func(
                        f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps}{tag}  "
                        f"elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                    )

        _flush_ring()
        cp.cuda.get_current_stream().synchronize()
        loop_seconds = pytime.perf_counter() - t_loop

    return times, histories, fluid_energy, loop_seconds
