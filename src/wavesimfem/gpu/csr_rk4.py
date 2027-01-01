"""Explicit CSR RK4 integrators (pure elastic and coupled fluid-solid)."""

from __future__ import annotations

import time as pytime
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp

from wavesimfem.errors import NonFiniteStateError
from wavesimfem.gpu.backends import (
    _RK4_STAGES,
    DEFAULT_HISTORY_CHUNK_BYTES,
    CoupledExplicitRK4Result,
    CsrLike,
    ExplicitRK4Result,
    SnapshotCallback,
    _as_csr,
    _CupyBackend,
    _integer_parameter,
    _NumpyLikeBackend,
    _positive_float_parameter,
    make_backend,
)
from wavesimfem.gpu.graphs import (
    capture_cuda_graph,
    check_arrays_finite_gpu,
    history_ring_rows,
)

if TYPE_CHECKING:
    from wavesimfem.device import DeviceInfo
    from wavesimfem.sparse_ops import SparseWaveOperators
    from wavesimfem.storage import HistoryStore


def integrate_explicit_rk4(
    stiffness: CsrLike,
    damping: CsrLike,
    inv_mass: np.ndarray,
    load_shape: np.ndarray,
    sensor_matrix: sp.spmatrix | sp.sparray,
    dt: float,
    n_steps: int,
    source: Callable[[float], float],
    backend: _NumpyLikeBackend,
    save_every: int = 1,
    snapshot_callback: SnapshotCallback | None = None,
    report_interval: int = 0,
    log_func: Callable[[str], None] | None = None,
    history_chunk_bytes: int = DEFAULT_HISTORY_CHUNK_BYTES,
    sample_every: int = 1,
    history_callback: Callable[[np.ndarray, np.ndarray], None] | None = None,
    retain_history: bool = True,
    vtk_writer: Any | None = None,
    solid_grid_shape: tuple[int, int] | None = None,
) -> ExplicitRK4Result:
    """Integrate ``M_L ü + C u̇ + K u = s(t) f`` from rest with classical RK4."""
    n_steps = _integer_parameter(n_steps, "n_steps", 1)
    if not isinstance(retain_history, bool) or (not retain_history and history_callback is None):
        raise ValueError("retain_history=False requires a history_callback")
    sample_every = _integer_parameter(sample_every, "sample_every", 1)
    save_every = _integer_parameter(save_every, "save_every", 1)
    report_interval = _integer_parameter(report_interval, "report_interval", 0)
    history_chunk_bytes = _integer_parameter(history_chunk_bytes, "history_chunk_bytes", 1)
    dt = _positive_float_parameter(dt, "dt")
    inv_mass, load_shape = np.asarray(inv_mass), np.asarray(load_shape)
    for name, vector in (("inv_mass", inv_mass), ("load_shape", load_shape)):
        if (
            vector.ndim != 1
            or vector.size == 0
            or np.iscomplexobj(vector)
            or not np.isfinite(vector).all()
        ):
            raise ValueError(f"{name} must be a nonempty, finite real vector")
    if np.any(inv_mass <= 0):
        raise ValueError("inv_mass must be strictly positive")
    log = log_func or (lambda _msg: None)
    n = len(inv_mass)
    K = _as_csr(stiffness, n, n_rows=n)
    C = _as_csr(damping, n, n_rows=n)
    S = _as_csr(sensor_matrix, n)
    if K.shape != (n, n) or C.shape != (n, n) or len(load_shape) != n or S.shape[1] != n:
        raise ValueError("Inconsistent operator dimensions")
    n_rows = S.shape[0]
    if n_rows % 2:
        raise ValueError("sensor_matrix must have paired x/y rows")
    n_sensors = n_rows // 2
    stacked = sp.hstack([K, C], format="csr")
    stacked.eliminate_zeros()
    stacked_nnz = stacked.nnz

    n_samples = n_steps // sample_every + 1
    times = np.arange(n_samples, dtype=np.float64) * (sample_every * dt)
    host_hist = np.zeros((n_samples if retain_history else 0, n_rows), dtype=backend.dtype)
    check_every = report_interval if report_interval > 0 else max(n_steps // 20, 1)
    h2 = 0.5 * dt

    with backend.context():
        t_setup = pytime.perf_counter()
        with np.errstate(over="ignore"):
            A = backend.csr(stacked)
            S_dev = backend.csr(S) if n_rows else None
            del K, C, S, stacked
            inv_m = backend.from_host(inv_mass)
            load = backend.from_host(load_shape)
        if not (
            backend.all_finite(A.data)
            and backend.all_finite(inv_m)
            and backend.all_finite(load)
            and (S_dev is None or backend.all_finite(S_dev.data))
            and bool((inv_m > 0).all())
        ):
            raise ValueError(
                "Operators or inverse mass overflow/underflow the requested floating-point precision"
            )

        z = backend.zeros(2 * n)
        zt = backend.zeros(2 * n)
        acc = backend.zeros(2 * n)
        scratch = backend.zeros(2 * n) if getattr(backend, "needs_scratch", True) else None
        a = backend.zeros(n)
        u, v = z[:n], z[n:]
        ut, vt = zt[:n], zt[n:]
        du, dv = acc[:n], acc[n:]
        u_scr = scratch[:n] if scratch is not None else None
        a_scr = scratch[n:] if scratch is not None else None

        sample_bytes = n_rows * backend.dtype.itemsize if n_rows else times.dtype.itemsize
        chunk_rows = history_ring_rows(
            n_samples - 1 or 1,
            sample_bytes,
            max_rows=None,
            chunk_bytes=history_chunk_bytes,
        )
        ring = backend.zeros((chunk_rows, n_rows)) if n_rows else None
        backend.synchronize()
        log(
            f"  [{backend.name}] {backend.dtype.name} | DOFs: {n:,} | operator nnz: "
            f"{stacked_nnz:,} | sensors: {n_sensors} | setup "
            f"{(pytime.perf_counter() - t_setup) * 1e3:.1f} ms"
        )

        def acceleration(state: Any, force_scale: float) -> None:
            r = backend.spmv(A, state)
            backend.force_balance(a, force_scale, load, r, inv_m)

        def flush(last_row: int, count: int) -> None:
            if count:
                first = last_row - count + 1
                values = (
                    backend.to_host(ring[:count])
                    if ring is not None
                    else np.empty((count, 0), dtype=backend.dtype)
                )
                if retain_history:
                    host_hist[first : last_row + 1] = values
                if history_callback is not None:
                    history_callback(times[first : last_row + 1].copy(), values)

        def emit_vtk(step_idx: int, t_snap: float) -> None:
            if vtk_writer is None or solid_grid_shape is None:
                return
            u_h = backend.to_host(u)
            v_h = backend.to_host(v)
            if not (np.isfinite(u_h).all() and np.isfinite(v_h).all()):
                raise NonFiniteStateError(
                    f"Non-finite state before VTK snapshot at step {step_idx}/{n_steps} "
                    f"(t = {t_snap:.3e} s); reduce dt/CFL or check material and damping parameters."
                )
            ny_s, nx_s = solid_grid_shape
            vtk_writer.write_step(
                step_idx,
                t_snap,
                u1=u_h[0::2].reshape(ny_s, nx_s),
                u2=u_h[1::2].reshape(ny_s, nx_s),
                v1=v_h[0::2].reshape(ny_s, nx_s),
                v2=v_h[1::2].reshape(ny_s, nx_s),
            )

        if history_callback is not None:
            history_callback(times[:1].copy(), np.zeros((1, n_rows), dtype=backend.dtype))
        if snapshot_callback is not None:
            snapshot_callback(0, 0.0, backend.to_host(u))
        emit_vtk(0, 0.0)

        t_loop = pytime.perf_counter()
        pending = 0
        row = 0
        for step in range(n_steps):
            t = step * dt
            s0 = float(source(t))
            s_mid = float(source(t + h2))
            s1 = float(source(t + dt))
            # Stage 1
            acceleration(z, s0)
            du[...] = v
            dv[...] = a
            # Stage 2
            backend.axpy(ut, u, h2, v)
            backend.axpy(vt, v, h2, a)
            acceleration(zt, s_mid)
            backend.add_scaled(du, 2.0, vt, u_scr)
            backend.add_scaled(dv, 2.0, a, a_scr)
            # Stage 3
            backend.axpy(ut, u, h2, vt)
            backend.axpy(vt, v, h2, a)
            acceleration(zt, s_mid)
            backend.add_scaled(du, 2.0, vt, u_scr)
            backend.add_scaled(dv, 2.0, a, a_scr)
            # Stage 4
            backend.axpy(ut, u, dt, vt)
            backend.axpy(vt, v, dt, a)
            acceleration(zt, s1)
            backend.add_inplace(du, vt)
            backend.add_inplace(dv, a)
            backend.add_scaled(z, dt / 6.0, acc, scratch)

            if (step + 1) % sample_every == 0:
                if ring is not None:
                    ring[pending] = backend.spmv(S_dev, u)
                pending += 1
                row += 1
                if pending == chunk_rows:
                    flush(row, pending)
                    pending = 0

            completed = step + 1
            if completed % check_every == 0 or completed == n_steps:
                if not backend.all_finite(z):
                    raise NonFiniteStateError(
                        f"Non-finite state at step {completed}/{n_steps} (t = {t + dt:.3e} s); "
                        "reduce dt/CFL or check material and damping parameters."
                    )
                if report_interval > 0:
                    elapsed = pytime.perf_counter() - t_loop
                    rate = completed / max(elapsed, 1e-12)
                    log(
                        f"  [{100.0 * completed / n_steps:5.1f}%]  step {completed}/{n_steps} | "
                        f"{rate:8.1f} steps/s | elapsed {elapsed:6.1f} s | "
                        f"ETA {(n_steps - completed) / rate:6.1f} s"
                    )

            if (snapshot_callback is not None or vtk_writer is not None) and (
                completed % save_every == 0 or completed == n_steps
            ):
                if snapshot_callback is not None:
                    snapshot_callback(completed, completed * dt, backend.to_host(u))
                emit_vtk(completed, completed * dt)
        flush(row, pending)
        backend.synchronize()
        loop_seconds = pytime.perf_counter() - t_loop

    log(
        f"  [{backend.name}] RK4 loop complete: {loop_seconds:.2f} s "
        f"({n_steps / max(loop_seconds, 1e-12):.1f} steps/s)"
    )
    return ExplicitRK4Result(
        times=times,
        sensor_data_x=np.ascontiguousarray(host_hist[:, 0::2]),
        sensor_data_y=np.ascontiguousarray(host_hist[:, 1::2]),
        loop_seconds=loop_seconds,
    )


def solve_explicit_rk4_device(
    K_csr: CsrLike,
    C_csr: CsrLike,
    M_inv_np: np.ndarray,
    f_spatial_np: np.ndarray,
    sensor_mat_csr: sp.spmatrix | sp.sparray,
    dt: float,
    Nsteps: int,
    source_func: Callable[[float], float],
    device_info: DeviceInfo,
    precision: str = "double",
    save_freq: int = 1,
    snapshot_callback: SnapshotCallback | None = None,
    report_interval: int = 0,
    log_func: Callable[[str], None] | None = None,
    sample_every: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the explicit RK4 engine on ``device_info``; return ``(times, u_x, u_y)``."""
    backend = make_backend(device_info, precision, log_func)
    result = integrate_explicit_rk4(
        K_csr,
        C_csr,
        M_inv_np,
        f_spatial_np,
        sensor_mat_csr,
        dt=dt,
        n_steps=Nsteps,
        source=source_func,
        backend=backend,
        save_every=save_freq,
        snapshot_callback=snapshot_callback,
        report_interval=report_interval,
        log_func=log_func,
        sample_every=sample_every,
    )
    return result.times, result.sensor_data_x, result.sensor_data_y


def integrate_coupled_explicit_rk4(
    ops: SparseWaveOperators,
    dt: float,
    n_steps: int,
    backend: _NumpyLikeBackend,
    *,
    sample_every: int = 1,
    save_every: int = 1,
    record_energy: bool = True,
    history_store: HistoryStore | None = None,
    vtk_writer: Any | None = None,
    report_interval: int = 0,
    log_func: Callable[[str], None] | None = None,
    history_chunk_bytes: int = DEFAULT_HISTORY_CHUNK_BYTES,
    cuda_graphs: bool = True,
) -> CoupledExplicitRK4Result:
    """Mass-normalized explicit RK4 on :class:`SparseWaveOperators` (CPU SciPy or CUDA CuPy).

    Handles pure solid, pure fluid, and coupled fluid-solid models with all 4
    source kinds, all 4 sensor observables, consistent fluid energy, and
    optional native VTK snapshots.
    """
    from wavesimfem.matrix_free.model import _precompute_source_table

    n_steps = _integer_parameter(n_steps, "n_steps", 1)
    sample_every = _integer_parameter(sample_every, "sample_every", 1)
    save_every = _integer_parameter(save_every, "save_every", 1)
    report_interval = _integer_parameter(report_interval, "report_interval", 0)
    history_chunk_bytes = _integer_parameter(history_chunk_bytes, "history_chunk_bytes", 1)
    dt = _positive_float_parameter(dt, "dt")

    m = ops.model
    dim = int(getattr(m, "dim", m.cfg.get("dimension", 2)))
    ns, np_ = ops.n_solid_dofs, ops.n_fluid_dofs
    if ns > 0 and (not np.isfinite(ops.M_s_lump).all() or np.any(np.asarray(ops.M_s_lump) <= 0.0)):
        raise ValueError("M_s_lump must be finite and strictly positive")
    if np_ > 0 and (not np.isfinite(ops.M_p_lump).all() or np.any(np.asarray(ops.M_p_lump) <= 0.0)):
        raise ValueError("M_p_lump must be finite and strictly positive")
    n_total = 2 * ns + 2 * np_
    n_samples = n_steps // sample_every + 1
    times = np.arange(n_samples, dtype=np.float64) * (sample_every * dt)
    ncomp = 1 if m.observable == "pressure" else dim
    n_sensors = len(m.sensor_x)
    alloc = history_store.zeros if history_store is not None else np.zeros
    histories = [alloc((n_samples, n_sensors), dtype=backend.dtype) for _ in range(ncomp)]
    fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

    src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
        m.cfg, dt, n_steps, field_layout=bool(m.field_layout), n_stages=4
    )
    inv_sqrt_ms = 1.0 / np.sqrt(ops.M_s_lump) if ns > 0 else np.empty(0, dtype=np.float64)
    inv_sqrt_mp = 1.0 / np.sqrt(ops.M_p_lump) if np_ > 0 else np.empty(0, dtype=np.float64)

    def _norm_csr(mat: sp.csr_matrix, left: np.ndarray, right: np.ndarray) -> sp.csr_matrix:
        if mat.shape[0] == 0 or mat.shape[1] == 0 or mat.nnz == 0:
            return sp.csr_matrix(mat.shape, dtype=np.float64)
        out = mat.copy()
        rows = np.repeat(np.arange(out.shape[0], dtype=np.intp), np.diff(out.indptr))
        out.data *= left[rows] * right[out.indices]
        out.eliminate_zeros()
        return out

    ks_h = _norm_csr(ops.K_s, inv_sqrt_ms, inv_sqrt_ms)
    ds_h = _norm_csr(ops.D_s, inv_sqrt_ms, inv_sqrt_ms)
    kp_h = _norm_csr(ops.K_p, inv_sqrt_mp, inv_sqrt_mp)
    dp_h = _norm_csr(ops.D_p, inv_sqrt_mp, inv_sqrt_mp)
    c_h = _norm_csr(ops.C, inv_sqrt_ms, inv_sqrt_mp)

    # Sensor operator acting on the mass-normalized state vector
    obs = m.observable
    s_pres_h: np.ndarray | None = None
    if obs in ("displacement", "velocity"):
        S_base = ops.S_disp if obs == "displacement" else ops.S_vel
        assert S_base is not None
        s_host = (S_base @ sp.diags(inv_sqrt_ms, shape=(ns, ns))).tocsr()
    elif obs == "pressure":
        assert ops.S_pres is not None
        s_host = (ops.S_pres @ sp.diags(inv_sqrt_mp, shape=(np_, np_))).tocsr()
        s_pres_h = ops.sens_pres_val
    else:
        # Interleave S_pvel_{x,y[,z]} rows -> (dim * n_sensors, np_)
        assert ops.S_pvel_x is not None and ops.S_pvel_y is not None
        pvel_mats = [ops.S_pvel_x, ops.S_pvel_y]
        if dim == 3:
            assert ops.S_pvel_z is not None
            pvel_mats.append(ops.S_pvel_z)
        coo_parts = [(pm @ sp.diags(inv_sqrt_mp, shape=(np_, np_))).tocoo() for pm in pvel_mats]
        s_host = sp.coo_matrix(
            (
                np.concatenate([p.data for p in coo_parts]),
                (
                    np.concatenate([dim * p.row + c for c, p in enumerate(coo_parts)]),
                    np.concatenate([p.col for p in coo_parts]),
                ),
            ),
            shape=(dim * n_sensors, np_),
        ).tocsr()
        if ops.sens_pres_grad_x is not None and ops.sens_pres_grad_y is not None:
            s_pres_h = np.zeros(dim * n_sensors, dtype=np.float64)
            s_pres_h[0::dim] = ops.sens_pres_grad_x
            s_pres_h[1::dim] = ops.sens_pres_grad_y
            if dim == 3 and ops.sens_pres_grad_z is not None:
                s_pres_h[2::dim] = ops.sens_pres_grad_z
    s_host.eliminate_zeros()
    n_sensor_rows = s_host.shape[0]

    # Consistent fluid energy operators in mass-normalized coordinates
    want_energy = bool(record_energy and m.Ny_f > 0)
    mp_norm_h = _norm_csr(ops.M_p, inv_sqrt_mp, inv_sqrt_mp) if (want_energy and np_ > 0) else None
    kp_norm_h = kp_h if (want_energy and np_ > 0) else None
    m_cross_h: np.ndarray | None = None
    k_cross_h: np.ndarray | None = None
    m_dd = 0.0
    k_dd = 0.0
    if want_energy and ops.pres_vec is not None:
        d_e = ops.pres_vec
        md = ops.M_p_full @ d_e
        kd = ops.K_p_full @ d_e
        m_dd = float(np.dot(d_e, md))
        k_dd = float(np.dot(d_e, kd))
        if np_ > 0:
            mc = md[ops.free_p_idx] * inv_sqrt_mp
            kc = kd[ops.free_p_idx] * inv_sqrt_mp
            if np.any(mc != 0.0):
                m_cross_h = mc
            if np.any(kc != 0.0):
                k_cross_h = kc

    # Lumped-mass forcing vectors (no M_{p,fD} term since GLL mass lumping is diagonal)
    fs_norm_h = (ops.F_s_vec * inv_sqrt_ms) if (ops.F_s_vec is not None and ns > 0) else None
    fp0_norm_h = (ops.F_p0_vec * inv_sqrt_mp) if (ops.F_p0_vec is not None and np_ > 0) else None
    fpd_norm_h = (
        (ops.F_p_dp_vec * inv_sqrt_mp) if (ops.F_p_dp_vec is not None and np_ > 0) else None
    )

    with backend.context():
        xp = backend.xp
        dt_scalar = backend.dtype.type

        def _upload_csr(mat: sp.csr_matrix) -> Any:
            with np.errstate(over="ignore"):
                dev_m = backend.csr(mat)
            if dev_m.nnz > 0 and not backend.all_finite(dev_m.data):
                raise ValueError("Operator exceeds the requested floating-point precision")
            return dev_m

        def _upload_vec(vec: np.ndarray | None) -> Any:
            if vec is None:
                return None
            with np.errstate(over="ignore"):
                dev_v = backend.from_host(vec)
            if not backend.all_finite(dev_v):
                raise ValueError("Vector exceeds the requested floating-point precision")
            return dev_v

        pres_steps_host = (
            pres_g_steps
            if obs == "pressure"
            else (pres_I_steps if obs == "particle_velocity" else None)
        )
        with np.errstate(over="ignore"):
            if not np.isfinite(src_table.astype(backend.dtype, copy=False)).all():
                raise ValueError("Source table exceeds the requested floating-point precision")
            if (
                s_pres_h is not None
                and pres_steps_host is not None
                and not np.isfinite(pres_steps_host.astype(backend.dtype, copy=False)).all()
            ):
                raise ValueError(
                    "Prescribed boundary history exceeds the requested floating-point precision"
                )

        if ns > 0:
            solid_blocks = [ks_h, ds_h] + ([c_h] if np_ > 0 else [])
            solid_h = sp.hstack(solid_blocks, format="csr")
            solid_h.eliminate_zeros()
            solid_op = _upload_csr(solid_h)
        else:
            solid_op = None

        if np_ > 0:
            pressure_h = sp.hstack([kp_h, dp_h], format="csr")
            pressure_h.eliminate_zeros()
            pressure_op = _upload_csr(pressure_h)
        else:
            pressure_op = None

        coupling_t = _upload_csr(c_h.T.tocsr()) if (ns > 0 and np_ > 0 and c_h.nnz > 0) else None
        sensor_op = _upload_csr(s_host) if n_sensor_rows > 0 else None
        s_pres_dev = _upload_vec(s_pres_h)
        sensor_scratch = (
            backend.zeros(n_sensor_rows)
            if (s_pres_dev is not None and getattr(backend, "needs_scratch", True))
            else None
        )

        fs_dev = _upload_vec(fs_norm_h)
        fp0_dev = _upload_vec(fp0_norm_h)
        fpd_dev = _upload_vec(fpd_norm_h)

        mp_op = _upload_csr(mp_norm_h) if mp_norm_h is not None else None
        kp_op = _upload_csr(kp_norm_h) if kp_norm_h is not None else None
        m_cross_dev = _upload_vec(m_cross_h)
        k_cross_dev = _upload_vec(k_cross_h)

        z = backend.zeros(n_total)
        z_stage = backend.zeros(n_total)
        z_total = backend.zeros(n_total)
        z_deriv = backend.zeros(n_total)
        z_scratch = backend.zeros(n_total) if getattr(backend, "needs_scratch", True) else None
        need_p_int = bool(np_ > 0 and (obs == "particle_velocity" or want_energy))
        p_int = backend.zeros(np_) if need_p_int else None
        p_int_total = backend.zeros(np_) if need_p_int else None

        du_d = z_deriv[:ns]
        dv_d = z_deriv[ns : 2 * ns]
        dp_d = z_deriv[2 * ns : 2 * ns + np_]
        dpdot_d = z_deriv[2 * ns + np_ :]
        scr_p = z_scratch[2 * ns : 2 * ns + np_] if z_scratch is not None else None

        if obs == "displacement":
            sens_state = z[:ns]
        elif obs == "velocity":
            sens_state = z[ns : 2 * ns]
        elif obs == "pressure":
            sens_state = z[2 * ns : 2 * ns + np_]
        else:
            sens_state = p_int if p_int is not None else backend.zeros(0)

        energy_cols = 2 if want_energy else 0
        sample_bytes = max(1, (n_sensor_rows + energy_cols) * backend.dtype.itemsize)
        chunk_rows = history_ring_rows(
            max(1, n_samples - 1),
            sample_bytes,
            chunk_bytes=history_chunk_bytes,
        )
        ring = backend.zeros((chunk_rows, n_sensor_rows)) if n_sensor_rows > 0 else None
        e_ring = backend.zeros((chunk_rows, 2)) if want_energy else None
        e_dd_buf = (
            np.zeros((chunk_rows, 2), dtype=np.float64)
            if (want_energy and (m_dd != 0.0 or k_dd != 0.0))
            else None
        )

        def _accel(state_z: Any, s_row: np.ndarray, out_au: Any, out_ap: Any) -> None:
            c0 = float(s_row[0])
            c2 = float(s_row[1]) if len(s_row) > 1 else 0.0
            if ns > 0:
                res_s = backend.spmv(solid_op, state_z[: 2 * ns + np_])
                if fs_dev is not None and c0 != 0.0:
                    xp.multiply(fs_dev, dt_scalar(c0), out=out_au)
                    out_au -= res_s
                else:
                    xp.negative(res_s, out=out_au)
            if np_ > 0:
                res_p = backend.spmv(pressure_op, state_z[2 * ns :])
                has_fp = False
                if fp0_dev is not None and c0 != 0.0:
                    xp.multiply(fp0_dev, dt_scalar(c0), out=out_ap)
                    has_fp = True
                if fpd_dev is not None and c2 != 0.0:
                    if not has_fp:
                        xp.multiply(fpd_dev, dt_scalar(c2), out=out_ap)
                        has_fp = True
                    else:
                        backend.add_scaled(out_ap, c2, fpd_dev, scr_p)
                if has_fp:
                    out_ap -= res_p
                else:
                    xp.negative(res_p, out=out_ap)
                if coupling_t is not None:
                    out_ap += backend.spmv(coupling_t, out_au)

        pending = 0
        write_cursor = 1

        def _flush() -> None:
            nonlocal pending, write_cursor
            if pending == 0:
                return
            count = pending
            end = write_cursor + count
            if ring is not None:
                vals = backend.to_host(ring[:count])
                if ncomp == 1:
                    histories[0][write_cursor:end] = vals
                else:
                    for c_i in range(ncomp):
                        histories[c_i][write_cursor:end] = vals[:, c_i::ncomp]
            if e_ring is not None:
                en = backend.to_host(e_ring[:count]).astype(np.float64, copy=False)
                if e_dd_buf is not None:
                    en = en + e_dd_buf[:count]
                fluid_energy[write_cursor:end] = en
            write_cursor = end
            pending = 0

        def _record_sample(gk: float, Ik: float, *, into_row0: bool = False) -> None:
            nonlocal pending
            if sensor_op is not None:
                sample = (
                    backend.spmv(sensor_op, sens_state)
                    if sensor_op.nnz > 0
                    else backend.zeros(n_sensor_rows)
                )
                pres_scale = (
                    gk if obs == "pressure" else (Ik if obs == "particle_velocity" else 0.0)
                )
                if s_pres_dev is not None and pres_scale != 0.0:
                    backend.add_scaled(sample, pres_scale, s_pres_dev, sensor_scratch)
                if into_row0:
                    vh = backend.to_host(sample)
                    if ncomp == 1:
                        histories[0][0] = vh
                    else:
                        for c_i in range(ncomp):
                            histories[c_i][0] = vh[c_i::ncomp]
                else:
                    assert ring is not None
                    ring[pending] = sample

            if want_energy:
                if mp_op is not None and kp_op is not None:
                    p_dev = z[2 * ns : 2 * ns + np_]
                    ep = dt_scalar(0.5) * xp.dot(p_dev, backend.spmv(mp_op, p_dev))
                    ek = dt_scalar(0.5) * xp.dot(p_int, backend.spmv(kp_op, p_int))
                    if m_cross_dev is not None and gk != 0.0:
                        ep = ep + dt_scalar(gk) * xp.dot(m_cross_dev, p_dev)
                    if k_cross_dev is not None and Ik != 0.0:
                        ek = ek + dt_scalar(Ik) * xp.dot(k_cross_dev, p_int)
                else:
                    ep = dt_scalar(0.0)
                    ek = dt_scalar(0.0)
                if into_row0:
                    fluid_energy[0, 0] = float(backend.to_host(ep)) + 0.5 * gk * gk * m_dd
                    fluid_energy[0, 1] = float(backend.to_host(ek)) + 0.5 * Ik * Ik * k_dd
                else:
                    assert e_ring is not None
                    e_ring[pending, 0] = ep
                    e_ring[pending, 1] = ek
                    if e_dd_buf is not None:
                        e_dd_buf[pending, 0] = 0.5 * gk * gk * m_dd
                        e_dd_buf[pending, 1] = 0.5 * Ik * Ik * k_dd

            if not into_row0:
                pending += 1
                if pending == chunk_rows:
                    _flush()

        def _emit_vtk(step_idx: int, gk: float) -> None:
            if vtk_writer is None:
                return
            is_unstruct = bool(getattr(m, "is_unstructured", False))
            u1_h: np.ndarray | None = None
            u2_h: np.ndarray | None = None
            u3_h: np.ndarray | None = None
            v1_h: np.ndarray | None = None
            v2_h: np.ndarray | None = None
            v3_h: np.ndarray | None = None
            p_h: np.ndarray | None = None
            if ns > 0:
                u_ph = backend.to_host(z[:ns]).astype(np.float64, copy=False) * inv_sqrt_ms
                v_ph = backend.to_host(z[ns : 2 * ns]).astype(np.float64, copy=False) * inv_sqrt_ms
                free_s_idx = getattr(m, "free_s_idx", None)
                if is_unstruct or free_s_idx is not None:
                    n_all_s = int(getattr(m, "n_solid_all_dofs", ns))
                    u_full = np.zeros(n_all_s, dtype=np.float64)
                    v_full = np.zeros(n_all_s, dtype=np.float64)
                    u_full[free_s_idx] = u_ph
                    v_full[free_s_idx] = v_ph
                else:
                    u_full, v_full = u_ph, v_ph
                if is_unstruct:
                    u1_h, u2_h = u_full[0::dim], u_full[1::dim]
                    v1_h, v2_h = v_full[0::dim], v_full[1::dim]
                    if dim == 3:
                        u3_h, v3_h = u_full[2::3], v_full[2::3]
                elif dim == 3:
                    shape_s = (m.Ny_s, int(getattr(m, "Nz", 0)), m.Nx)
                    u1_h = u_full[0::3].reshape(shape_s)
                    u2_h = u_full[1::3].reshape(shape_s)
                    u3_h = u_full[2::3].reshape(shape_s)
                    v1_h = v_full[0::3].reshape(shape_s)
                    v2_h = v_full[1::3].reshape(shape_s)
                    v3_h = v_full[2::3].reshape(shape_s)
                else:
                    u1_h = u_full[0::2].reshape(m.Ny_s, m.Nx)
                    u2_h = u_full[1::2].reshape(m.Ny_s, m.Nx)
                    v1_h = v_full[0::2].reshape(m.Ny_s, m.Nx)
                    v2_h = v_full[1::2].reshape(m.Ny_s, m.Nx)
            if m.Ny_f > 0:
                p_full = np.zeros(m.n_fluid_all_dofs, dtype=np.float64)
                if np_ > 0:
                    p_free = (
                        backend.to_host(z[2 * ns : 2 * ns + np_]).astype(np.float64, copy=False)
                        * inv_sqrt_mp
                    )
                    p_full[ops.free_p_idx] = p_free
                if ops.pres_vec is not None and gk != 0.0:
                    p_full += gk * ops.pres_vec
                if is_unstruct:
                    p_h = p_full
                elif dim == 3:
                    p_h = p_full.reshape(m.Ny_f, int(getattr(m, "Nz", 0)), m.Nx)
                else:
                    p_h = p_full.reshape(m.Ny_f, m.Nx)
            kw: dict[str, Any] = {"u1": u1_h, "u2": u2_h, "v1": v1_h, "v2": v2_h, "p": p_h}
            if dim == 3:
                kw["u3"] = u3_h
                kw["v3"] = v3_h
            for arr in kw.values():
                if arr is not None and not np.isfinite(arr).all():
                    raise NonFiniteStateError(
                        f"Non-finite coupled CSR state before VTK snapshot at step {step_idx}/{n_steps}"
                    )
            vtk_writer.write_step(step_idx, step_idx * dt, **kw)

        # Initial t = 0 recording
        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
        _record_sample(g0, I0, into_row0=True)
        _emit_vtk(0, g0)

        check_every = report_interval if report_interval > 0 else max(1, n_steps // 10)
        log = log_func or (lambda _msg: None)
        used_cuda_graphs = False
        fallbacks: list[str] = []

        def _is_int32_csr(mat: Any) -> bool:
            if mat is None:
                return True
            return bool(mat.indptr.dtype == np.int32 and mat.indices.dtype == np.int32)

        # Multi-step zero-allocation fused CSR CUDA Graph path (eliminates launch floor)
        can_use_gpu_graph = (
            isinstance(backend, _CupyBackend)
            and bool(cuda_graphs)
            and not (want_energy and ops.pres_vec is not None)
            and _is_int32_csr(solid_op)
            and _is_int32_csr(pressure_op)
            and _is_int32_csr(coupling_t)
            and _is_int32_csr(sensor_op)
            and _is_int32_csr(mp_op)
            and _is_int32_csr(kp_op)
        )
        if can_use_gpu_graph:
            assert isinstance(backend, _CupyBackend)
            kernels = backend._csr_graph_kernels()
            threads = 256
            grid_s_sw = ((ns + 31) // 32,) if ns > 0 else (1,)
            grid_p_sw = ((np_ + 31) // 32,) if np_ > 0 else (1,)
            grid_p = ((np_ + threads - 1) // threads,) if np_ > 0 else (1,)
            grid_tot = ((n_total + threads - 1) // threads,) if n_total > 0 else (1,)
            grid_sens = ((n_sensor_rows + threads - 1) // threads,) if n_sensor_rows > 0 else (1,)

            src_cols = int(src_table.shape[2])
            d_src_table = _upload_vec(src_table.reshape(-1))
            d_step = xp.zeros(1, dtype=xp.int32)
            d_row = xp.zeros(1, dtype=xp.int32)
            dummy_vec = backend.zeros(1)
            dummy_i32 = xp.zeros(1, dtype=xp.int32)
            e_block_sums = backend.zeros((max(1, grid_p_sw[0]), 2)) if want_energy else None

            def _csr_args(mat: Any) -> tuple[Any, Any, Any, int]:
                if mat is None or mat.nnz == 0:
                    return dummy_i32, dummy_i32, dummy_vec, 0
                return mat.indptr, mat.indices, mat.data, 1

            s_indptr, s_indices, s_data, has_snnz = _csr_args(solid_op)
            p_indptr, p_indices, p_data, has_pnnz = _csr_args(pressure_op)
            c_indptr, c_indices, c_data, has_coup = _csr_args(coupling_t)
            sens_indptr, sens_indices, sens_data, has_sens_nnz = _csr_args(sensor_op)
            mp_indptr, mp_indices, mp_data, has_mpnnz = _csr_args(mp_op)
            kp_indptr, kp_indices, kp_data, has_kpnnz = _csr_args(kp_op)
            sens_state_arg = sens_state if sens_state.size > 0 else dummy_vec

            fs_arg = fs_dev if fs_dev is not None else dummy_vec
            fp0_arg = fp0_dev if fp0_dev is not None else dummy_vec
            fpd_arg = fpd_dev if fpd_dev is not None else dummy_vec
            s_pres_arg = s_pres_dev if s_pres_dev is not None else dummy_vec
            has_pres_sens = int(s_pres_dev is not None and pres_steps_host is not None)
            d_pres_steps = (
                _upload_vec(pres_steps_host)
                if (has_pres_sens and pres_steps_host is not None)
                else dummy_vec
            )
            dt_sixth_val = dt_scalar(dt / 6.0)
            h_vals = (dt_scalar(0.5 * dt), dt_scalar(0.5 * dt), dt_scalar(dt), dt_scalar(0.0))

            # Ensure default-stream uploads complete before launching on the non-blocking stream
            backend.synchronize()
            active_stream = xp.cuda.Stream(non_blocking=True)
            with active_stream:

                def _launch_one_step(s_off: int) -> None:
                    stage = z
                    for s_i in range(4):
                        if ns > 0:
                            kernels["solid_rhs"](
                                grid_s_sw,
                                (threads,),
                                (
                                    s_indptr,
                                    s_indices,
                                    s_data,
                                    stage[: 2 * ns + np_],
                                    stage[ns : 2 * ns],
                                    fs_arg,
                                    d_src_table,
                                    d_step,
                                    np.int32(s_off),
                                    np.int32(s_i),
                                    np.int32(src_cols),
                                    np.int32(has_snnz),
                                    np.int32(1 if fs_dev is not None else 0),
                                    du_d,
                                    dv_d,
                                    np.int32(ns),
                                ),
                            )
                        if np_ > 0:
                            kernels["fluid_rhs"](
                                grid_p_sw,
                                (threads,),
                                (
                                    p_indptr,
                                    p_indices,
                                    p_data,
                                    stage[2 * ns :],
                                    stage[2 * ns + np_ :],
                                    c_indptr,
                                    c_indices,
                                    c_data,
                                    dv_d,
                                    fp0_arg,
                                    fpd_arg,
                                    d_src_table,
                                    d_step,
                                    np.int32(s_off),
                                    np.int32(s_i),
                                    np.int32(src_cols),
                                    np.int32(has_pnnz),
                                    np.int32(has_coup),
                                    np.int32(1 if fp0_dev is not None else 0),
                                    np.int32(1 if fpd_dev is not None else 0),
                                    dp_d,
                                    dpdot_d,
                                    np.int32(np_),
                                ),
                            )
                        if need_p_int and p_int is not None and p_int_total is not None:
                            # Read stage_p BEFORE rk4_update overwrites z_stage or z
                            kernels["pint_update"](
                                grid_p,
                                (threads,),
                                (
                                    p_int,
                                    p_int_total,
                                    stage[2 * ns : 2 * ns + np_],
                                    np.int32(s_i),
                                    dt_sixth_val,
                                    np.int32(np_),
                                ),
                            )
                        kernels["rk4_update"](
                            grid_tot,
                            (threads,),
                            (
                                z,
                                z_stage,
                                z_total,
                                z_deriv,
                                np.int32(s_i),
                                h_vals[s_i],
                                dt_sixth_val,
                                np.int32(n_total),
                            ),
                        )
                        stage = z_stage

                def _launch_record(step_off: int, row_off: int) -> None:
                    if sensor_op is not None and ring is not None and n_sensor_rows > 0:
                        kernels["write_sample"](
                            grid_sens,
                            (threads,),
                            (
                                sens_indptr,
                                sens_indices,
                                sens_data,
                                sens_state_arg,
                                s_pres_arg,
                                d_pres_steps,
                                d_step,
                                d_row,
                                np.int32(step_off),
                                np.int32(row_off),
                                np.int32(has_sens_nnz),
                                np.int32(has_pres_sens),
                                ring,
                                np.int32(n_sensor_rows),
                            ),
                        )
                    if want_energy and e_ring is not None and e_block_sums is not None:
                        if (
                            mp_op is not None
                            and kp_op is not None
                            and p_int is not None
                            and np_ > 0
                        ):
                            kernels["energy_accum"](
                                grid_p_sw,
                                (threads,),
                                (
                                    mp_indptr,
                                    mp_indices,
                                    mp_data,
                                    kp_indptr,
                                    kp_indices,
                                    kp_data,
                                    z[2 * ns : 2 * ns + np_],
                                    p_int,
                                    np.int32(has_mpnnz),
                                    np.int32(has_kpnnz),
                                    e_block_sums,
                                    np.int32(np_),
                                ),
                            )
                            n_e_blocks = grid_p_sw[0]
                        else:
                            n_e_blocks = 0
                        kernels["energy_finalize"](
                            (1,),
                            (256,),
                            (
                                e_block_sums,
                                np.int32(n_e_blocks),
                                d_row,
                                np.int32(row_off),
                                e_ring,
                            ),
                        )

                def _launch_bump(delta_steps: int, delta_rows: int) -> None:
                    kernels["bump"](
                        (1,),
                        (1,),
                        (d_step, d_row, np.int32(delta_steps), np.int32(delta_rows)),
                    )

                def _flush_gpu() -> None:
                    if pending == 0:
                        return
                    active_stream.synchronize()
                    _flush()
                    d_row.fill(0)

                # Warm up kernels on active_stream, then reset state to zero before capture
                _launch_one_step(0)
                if n_samples > 1:
                    _launch_record(1, 0)
                _launch_bump(1, 1)
                active_stream.synchronize()
                z.fill(0)
                z_stage.fill(0)
                z_total.fill(0)
                z_deriv.fill(0)
                if p_int is not None:
                    p_int.fill(0)
                if p_int_total is not None:
                    p_int_total.fill(0)
                d_step.fill(0)
                d_row.fill(0)
                active_stream.synchronize()

                # Capture single-sample and multi-sample CUDA Graphs (cap nodes <= 4096)
                sample_graph = None
                batch_graph = None
                batch_samples = 1
                total_rec_samples = n_samples - 1
                nodes_per_step = 4 * (
                    (1 if ns > 0 else 0) + (1 if np_ > 0 else 0) + 1 + (1 if need_p_int else 0)
                )
                nodes_per_sample = (
                    sample_every * max(1, nodes_per_step) + 2 + (2 if want_energy else 0)
                )
                if total_rec_samples > 0:
                    max_batch = max(1, 4096 // nodes_per_sample)
                    target_batch = max(
                        1,
                        min(
                            chunk_rows,
                            total_rec_samples,
                            max(1, 128 // max(1, sample_every)),
                            max_batch,
                        ),
                    )

                    def _emit_sample() -> None:
                        for s_off in range(sample_every):
                            _launch_one_step(s_off)
                        _launch_record(sample_every, 0)
                        _launch_bump(sample_every, 1)

                    sample_graph = capture_cuda_graph(
                        _emit_sample,
                        stream=active_stream,
                        est_nodes=nodes_per_sample,
                        max_nodes=4096,
                        warn_prefix="CSR CUDA Graph capture",
                        warn_on_node_cap=True,
                        fallbacks=fallbacks,
                    )
                    if sample_graph is not None and target_batch > 1:

                        def _emit_batch() -> None:
                            for r_off in range(target_batch):
                                base_off = r_off * sample_every
                                for k in range(sample_every):
                                    _launch_one_step(base_off + k)
                                _launch_record(base_off + sample_every, r_off)
                            _launch_bump(target_batch * sample_every, target_batch)

                        batch_graph = capture_cuda_graph(
                            _emit_batch,
                            stream=active_stream,
                            est_nodes=target_batch * nodes_per_sample,
                            max_nodes=4096,
                            warn_prefix="CSR CUDA Graph capture",
                            fallbacks=fallbacks,
                        )
                        if batch_graph is not None:
                            batch_samples = target_batch

                next_vtk_step = save_every if vtk_writer is not None else n_steps + 1
                last_vtk_step = 0
                next_check = check_every
                samples_done = 0

                active_stream.synchronize()
                t_loop = pytime.perf_counter()

                while samples_done < total_rec_samples:
                    remaining_total = total_rec_samples - samples_done
                    remaining_ring = chunk_rows - pending
                    step_base = samples_done * sample_every
                    steps_to_vtk = next_vtk_step - step_base
                    if (
                        batch_graph is not None
                        and remaining_total >= batch_samples
                        and remaining_ring >= batch_samples
                        and (vtk_writer is None or steps_to_vtk >= batch_samples * sample_every)
                    ):
                        batch_graph.launch(stream=active_stream)
                        used_cuda_graphs = True
                        samples_done += batch_samples
                        pending += batch_samples
                    elif sample_graph is not None and (
                        vtk_writer is None or steps_to_vtk >= sample_every
                    ):
                        sample_graph.launch(stream=active_stream)
                        used_cuda_graphs = True
                        samples_done += 1
                        pending += 1
                    else:
                        for s_off in range(sample_every):
                            _launch_one_step(s_off)
                            step_cur = step_base + s_off + 1
                            if vtk_writer is not None and step_cur == next_vtk_step:
                                active_stream.synchronize()
                                gk_cur = (
                                    float(pres_g_steps[step_cur])
                                    if pres_g_steps is not None
                                    else 0.0
                                )
                                _emit_vtk(step_cur, gk_cur)
                                last_vtk_step = step_cur
                                next_vtk_step += save_every
                        _launch_record(sample_every, 0)
                        _launch_bump(sample_every, 1)
                        samples_done += 1
                        pending += 1

                    step_now = samples_done * sample_every
                    if vtk_writer is not None and step_now == next_vtk_step:
                        active_stream.synchronize()
                        gk_now = float(pres_g_steps[step_now]) if pres_g_steps is not None else 0.0
                        _emit_vtk(step_now, gk_now)
                        last_vtk_step = step_now
                        next_vtk_step += save_every
                    if pending >= chunk_rows:
                        _flush_gpu()
                    if step_now >= next_check or samples_done == total_rec_samples:
                        _flush_gpu()
                        active_stream.synchronize()
                        if not check_arrays_finite_gpu(z, p_int):
                            raise NonFiniteStateError(
                                f"Non-finite coupled CSR state at step {step_now}/{n_steps}"
                            )
                        if report_interval > 0 and step_now >= next_check:
                            elapsed = pytime.perf_counter() - t_loop
                            eta = elapsed / step_now * (n_steps - step_now)
                            log(
                                f"  [{100.0 * step_now / n_steps:5.1f}%]  "
                                f"step {step_now}/{n_steps}  elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                            )
                        while next_check <= step_now:
                            next_check += check_every

                tail_base = total_rec_samples * sample_every
                tail_steps = n_steps - tail_base
                for t_off in range(tail_steps):
                    _launch_one_step(t_off)
                    step_cur = tail_base + t_off + 1
                    if vtk_writer is not None and step_cur == next_vtk_step:
                        active_stream.synchronize()
                        gk_cur = float(pres_g_steps[step_cur]) if pres_g_steps is not None else 0.0
                        _emit_vtk(step_cur, gk_cur)
                        last_vtk_step = step_cur
                        next_vtk_step += save_every
                if tail_steps > 0:
                    _launch_bump(tail_steps, 0)
                    active_stream.synchronize()
                    if not check_arrays_finite_gpu(z, p_int):
                        raise NonFiniteStateError(
                            f"Non-finite coupled CSR state at step {n_steps}/{n_steps}"
                        )
                if vtk_writer is not None and last_vtk_step != n_steps:
                    active_stream.synchronize()
                    gk_end = float(pres_g_steps[n_steps]) if pres_g_steps is not None else 0.0
                    _emit_vtk(n_steps, gk_end)
                _flush_gpu()
                active_stream.synchronize()
                loop_seconds = pytime.perf_counter() - t_loop

            return CoupledExplicitRK4Result(
                times=times,
                histories=histories,
                fluid_energy=fluid_energy,
                loop_seconds=loop_seconds,
                used_cuda_graphs=used_cuda_graphs,
                fallbacks=tuple(fallbacks),
            )

        backend.synchronize()
        t_loop = pytime.perf_counter()

        for step_idx in range(n_steps):
            st = src_table[step_idx]
            stage = z
            for s_i, (_, weight) in enumerate(_RK4_STAGES):
                if ns > 0:
                    du_d[...] = stage[ns : 2 * ns]
                if np_ > 0:
                    dp_d[...] = stage[2 * ns + np_ :]
                _accel(stage, st[s_i], dv_d, dpdot_d)
                stage_p = stage[2 * ns : 2 * ns + np_]
                if s_i == 0:
                    z_total[...] = z_deriv
                    if p_int_total is not None:
                        p_int_total[...] = stage_p
                elif weight == 1.0:
                    backend.add_inplace(z_total, z_deriv)
                    if p_int_total is not None:
                        backend.add_inplace(p_int_total, stage_p)
                else:
                    backend.add_scaled(z_total, weight, z_deriv, z_scratch)
                    if p_int_total is not None:
                        backend.add_scaled(p_int_total, weight, stage_p, scr_p)
                if s_i < 3:
                    h = (0.5 if s_i < 2 else 1.0) * dt
                    backend.axpy(z_stage, z, h, z_deriv)
                    stage = z_stage
            backend.add_scaled(z, dt / 6.0, z_total, z_scratch)
            if p_int is not None and p_int_total is not None:
                backend.add_scaled(p_int, dt / 6.0, p_int_total, scr_p)

            step = step_idx + 1
            gk = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
            Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
            if step % sample_every == 0:
                _record_sample(gk, Ik)
            if step % check_every == 0 or step == n_steps:
                if not backend.all_finite(z) or (
                    p_int is not None and not backend.all_finite(p_int)
                ):
                    raise NonFiniteStateError(
                        f"Non-finite coupled CSR state at step {step}/{n_steps}"
                    )
                if report_interval > 0 and step % check_every == 0:
                    elapsed = pytime.perf_counter() - t_loop
                    eta = elapsed / step * (n_steps - step)
                    log(
                        f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps}  "
                        f"elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                    )
            if vtk_writer is not None and (step % save_every == 0 or step == n_steps):
                _emit_vtk(step, gk)
        _flush()
        backend.synchronize()
        loop_seconds = pytime.perf_counter() - t_loop

    return CoupledExplicitRK4Result(
        times=times,
        histories=histories,
        fluid_energy=fluid_energy,
        loop_seconds=loop_seconds,
        fallbacks=tuple(fallbacks),
    )
