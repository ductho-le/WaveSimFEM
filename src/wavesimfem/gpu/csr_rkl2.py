"""Proposition 2 Strang(RKL2, Wave-RK4, RKL2) CSR integrator (SciPy + CuPy)."""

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
    _CupyBackend,
    _integer_parameter,
    _NumpyLikeBackend,
    _positive_float_parameter,
)
from wavesimfem.gpu.graphs import (
    capture_cuda_graph,
    check_arrays_finite_gpu,
    history_ring_rows,
    validate_rkl2_stages,
)

if TYPE_CHECKING:
    from wavesimfem.sparse_ops import SparseWaveOperators
    from wavesimfem.storage import HistoryStore


def integrate_coupled_rkl2_split(
    ops: SparseWaveOperators,
    dt: float,
    n_steps: int,
    backend: _NumpyLikeBackend,
    *,
    s_solid: int = 0,
    s_fluid: int = 0,
    sample_every: int = 1,
    save_every: int = 1,
    record_energy: bool = True,
    history_store: HistoryStore | None = None,
    vtk_writer: Any | None = None,
    report_interval: int = 0,
    log_func: Callable[[str], None] | None = None,
    history_chunk_bytes: int = DEFAULT_HISTORY_CHUNK_BYTES,
    cuda_graphs: bool = True,
    initial_p: np.ndarray | None = None,
) -> CoupledExplicitRK4Result:
    """Proposition 2 pressure-impulse ``Strang(RKL2, Wave-RK4, RKL2)`` on CSR operators.

    Supports pure solid, pure fluid, and coupled fluid-solid structured or
    unstructured models on CPU (SciPy) and GPU (CuPy with CUDA Graphs).
    """
    from wavesimfem.matrix_free.model import _precompute_source_table
    from wavesimfem.numerics import rkl2_coefficients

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

    s_s, s_p = validate_rkl2_stages(
        s_solid,
        s_fluid,
        has_solid_damping=(ns > 0 and ops.D_s.nnz > 0),
        has_fluid_damping=(np_ > 0 and ops.D_p.nnz > 0),
    )
    rkl_s = rkl2_coefficients(s_s) if s_s >= 3 else None
    rkl_p = rkl2_coefficients(s_p) if s_p >= 3 else None
    dt_half = 0.5 * float(dt)

    n_total = 2 * ns + 2 * np_
    n_samples = n_steps // sample_every + 1
    times = np.arange(n_samples, dtype=np.float64) * (sample_every * dt)
    ncomp = 1 if m.observable == "pressure" else dim
    n_sensors = len(m.sensor_x)
    alloc = history_store.zeros if history_store is not None else np.zeros
    histories = [alloc((n_samples, n_sensors), dtype=backend.dtype) for _ in range(ncomp)]
    fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

    src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
        m.cfg, dt, n_steps, field_layout=bool(m.field_layout), n_stages=4, impulse_mode=True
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
    ct_h = c_h.T.tocsr() if (ns > 0 and np_ > 0 and c_h.nnz > 0) else sp.csr_matrix((np_, ns))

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

    fs_norm_h = (ops.F_s_vec * inv_sqrt_ms) if (ops.F_s_vec is not None and ns > 0) else None
    fp0_norm_h = (ops.F_p0_vec * inv_sqrt_mp) if (ops.F_p0_vec is not None and np_ > 0) else None
    fpd_norm_h = (
        (ops.F_p_dp_vec * inv_sqrt_mp) if (ops.F_p_dp_vec is not None and np_ > 0) else None
    )

    p0_scaled_h: np.ndarray | None = None
    h0_norm_h: np.ndarray | None = None
    if initial_p is not None and np_ > 0:
        p_raw = np.asarray(initial_p, dtype=np.float64).ravel()
        if len(p_raw) == m.n_fluid_all_dofs:
            p_free = p_raw[ops.free_p_idx]
        elif len(p_raw) == np_:
            p_free = p_raw
        else:
            raise ValueError(
                f"initial_p length {len(p_raw)} does not match free ({np_}) or full "
                f"({m.n_fluid_all_dofs}) fluid DOFs"
            )
        if not np.isfinite(p_free).all():
            raise ValueError("initial_p must contain finite values")
        p0_scaled_h = p_free * np.sqrt(ops.M_p_lump)
        if s_p >= 3 and dp_h.nnz > 0:
            h0_cand = np.asarray(dp_h @ p0_scaled_h, dtype=np.float64)
            if np.any(h0_cand != 0.0):
                h0_norm_h = h0_cand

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

        ks_op = _upload_csr(ks_h) if ns > 0 else None
        ds_op = _upload_csr(ds_h) if (ns > 0 and s_s >= 3) else None
        kp_op_w = _upload_csr(kp_h) if np_ > 0 else None
        dp_op = _upload_csr(dp_h) if (np_ > 0 and s_p >= 3) else None
        c_op = _upload_csr(c_h) if (ns > 0 and np_ > 0 and c_h.nnz > 0) else None
        ct_op = _upload_csr(ct_h) if (ns > 0 and np_ > 0 and ct_h.nnz > 0) else None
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
        h0_dev = _upload_vec(h0_norm_h)
        p0_dev = _upload_vec(p0_scaled_h)

        mp_op = _upload_csr(mp_norm_h) if mp_norm_h is not None else None
        kp_op_e = _upload_csr(kp_norm_h) if kp_norm_h is not None else None
        m_cross_dev = _upload_vec(m_cross_h)
        k_cross_dev = _upload_vec(k_cross_h)

        # State layout: z = [U (ns), V (ns), Z=p_int (np_), P (np_)]
        z = backend.zeros(n_total)
        if p0_dev is not None and np_ > 0:
            z[2 * ns + np_ :] = p0_dev
        z_stage = backend.zeros(n_total)
        z_total = backend.zeros(n_total)
        z_deriv = backend.zeros(n_total)
        z_scratch = backend.zeros(n_total) if getattr(backend, "needs_scratch", True) else None

        du_d = z_deriv[:ns]
        dv_d = z_deriv[ns : 2 * ns]
        dz_d = z_deriv[2 * ns : 2 * ns + np_]
        dp_d = z_deriv[2 * ns + np_ :]
        scr_p = z_scratch[2 * ns + np_ :] if z_scratch is not None else None

        if obs == "displacement":
            sens_state = z[:ns]
        elif obs == "velocity":
            sens_state = z[ns : 2 * ns]
        elif obs == "pressure":
            sens_state = z[2 * ns + np_ :]
        else:
            sens_state = z[2 * ns : 2 * ns + np_]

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
                if mp_op is not None and kp_op_e is not None:
                    z_dev = z[2 * ns : 2 * ns + np_]
                    p_dev = z[2 * ns + np_ :]
                    ep = dt_scalar(0.5) * xp.dot(p_dev, backend.spmv(mp_op, p_dev))
                    ek = dt_scalar(0.5) * xp.dot(z_dev, backend.spmv(kp_op_e, z_dev))
                    if m_cross_dev is not None and gk != 0.0:
                        ep = ep + dt_scalar(gk) * xp.dot(m_cross_dev, p_dev)
                    if k_cross_dev is not None and Ik != 0.0:
                        ek = ek + dt_scalar(Ik) * xp.dot(k_cross_dev, z_dev)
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
                        backend.to_host(z[2 * ns + np_ :]).astype(np.float64, copy=False)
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
                        f"Non-finite CSR RKL2-split state before VTK snapshot at step {step_idx}/{n_steps}"
                    )
            vtk_writer.write_step(step_idx, step_idx * dt, **kw)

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

        can_use_gpu_graph = (
            isinstance(backend, _CupyBackend)
            and bool(cuda_graphs)
            and not (want_energy and ops.pres_vec is not None)
            and _is_int32_csr(ks_op)
            and _is_int32_csr(ds_op)
            and _is_int32_csr(kp_op_w)
            and _is_int32_csr(dp_op)
            and _is_int32_csr(c_op)
            and _is_int32_csr(ct_op)
            and _is_int32_csr(sensor_op)
            and _is_int32_csr(mp_op)
            and _is_int32_csr(kp_op_e)
        )
        if can_use_gpu_graph:
            assert isinstance(backend, _CupyBackend)
            kernels = backend._csr_graph_kernels()
            rkl_kernels = backend._csr_rkl2_kernels()
            threads = 256
            grid_s_sw = ((ns + 31) // 32,) if ns > 0 else (1,)
            grid_p_sw = ((np_ + 31) // 32,) if np_ > 0 else (1,)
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

            ks_ip, ks_ix, ks_da, has_ks = _csr_args(ks_op)
            ds_ip, ds_ix, ds_da, has_ds = _csr_args(ds_op)
            kp_ip, kp_ix, kp_da, has_kp = _csr_args(kp_op_w)
            dp_ip, dp_ix, dp_da, has_dp = _csr_args(dp_op)
            c_ip, c_ix, c_da, has_c = _csr_args(c_op)
            ct_ip, ct_ix, ct_da, has_ct = _csr_args(ct_op)
            sens_ip, sens_ix, sens_da, has_sens = _csr_args(sensor_op)
            mp_ip, mp_ix, mp_da, has_mp = _csr_args(mp_op)
            kpe_ip, kpe_ix, kpe_da, has_kpe = _csr_args(kp_op_e)

            sens_state_arg = sens_state if sens_state.size > 0 else dummy_vec
            fs_arg = fs_dev if fs_dev is not None else dummy_vec
            fp0_arg = fp0_dev if fp0_dev is not None else dummy_vec
            fpd_arg = fpd_dev if fpd_dev is not None else dummy_vec
            h0_arg = h0_dev if h0_dev is not None else dummy_vec
            s_pres_arg = s_pres_dev if s_pres_dev is not None else dummy_vec
            has_pres_sens = int(s_pres_dev is not None and pres_steps_host is not None)
            d_pres_steps = (
                _upload_vec(pres_steps_host)
                if (has_pres_sens and pres_steps_host is not None)
                else dummy_vec
            )
            dt_sixth_val = dt_scalar(dt / 6.0)
            h_vals = (dt_scalar(0.5 * dt), dt_scalar(0.5 * dt), dt_scalar(dt), dt_scalar(0.0))

            # RKL2 scratch slices reusing z_stage / z_total / z_deriv
            # Solid: L0 = z_stage[:ns], ring = (z_stage[ns:2*ns], z_total[ns:2*ns], z_deriv[ns:2*ns])
            # Fluid: L0 = z_stage[2*ns:2*ns+np_], ring = (z_stage[2*ns+np_:], z_total[2*ns+np_:], z_deriv[2*ns+np_:])
            backend.synchronize()
            active_stream = xp.cuda.Stream(non_blocking=True)
            with active_stream:

                def _launch_rkl2_half(
                    s_cnt: int,
                    coeffs: tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
                    d_ip: Any,
                    d_ix: Any,
                    d_da: Any,
                    has_d: int,
                    y0: Any,
                    l0: Any,
                    ring_bufs: tuple[Any, Any, Any],
                    n_dim: int,
                    grid_sw: tuple[int],
                ) -> None:
                    if s_cnt < 3 or n_dim == 0 or coeffs is None:
                        return
                    mu_t1, mu, nu, mu_t, gamma_t = coeffs
                    jm2 = y0
                    jm1 = y0
                    r_next = 0
                    for j in range(1, s_cnt + 1):
                        is_first = 1 if j == 1 else 0
                        if j == 1:
                            out = ring_bufs[0]
                            r_next = 1
                            mu_j = dt_scalar(1.0)
                            nu_j = dt_scalar(0.0)
                            c_y0 = dt_scalar(0.0)
                            c_lcur = dt_scalar(mu_t1 * dt_half)
                            c_l0 = dt_scalar(0.0)
                        else:
                            idx_j = j - 2
                            if j == s_cnt:
                                out = y0
                            else:
                                out = ring_bufs[r_next]
                                r_next = (r_next + 1) % 3
                            mu_j = dt_scalar(mu[idx_j])
                            nu_j = dt_scalar(nu[idx_j])
                            c_y0 = dt_scalar(1.0 - mu[idx_j] - nu[idx_j])
                            c_lcur = dt_scalar(mu_t[idx_j] * dt_half)
                            c_l0 = dt_scalar(gamma_t[idx_j] * dt_half)
                        rkl_kernels["rkl2_stage"](
                            grid_sw,
                            (threads,),
                            (
                                d_ip,
                                d_ix,
                                d_da,
                                y0,
                                l0,
                                jm1,
                                jm2,
                                out,
                                np.int32(is_first),
                                mu_j,
                                nu_j,
                                c_y0,
                                c_lcur,
                                c_l0,
                                np.int32(has_d),
                                np.int32(n_dim),
                            ),
                        )
                        jm2 = jm1
                        jm1 = out

                def _launch_one_step(s_off: int) -> None:
                    if s_s >= 3 and ns > 0:
                        _launch_rkl2_half(
                            s_s,
                            rkl_s,
                            ds_ip,
                            ds_ix,
                            ds_da,
                            has_ds,
                            z[ns : 2 * ns],
                            z_stage[:ns],
                            (z_stage[ns : 2 * ns], z_total[ns : 2 * ns], z_deriv[ns : 2 * ns]),
                            ns,
                            grid_s_sw,
                        )
                    if s_p >= 3 and np_ > 0:
                        _launch_rkl2_half(
                            s_p,
                            rkl_p,
                            dp_ip,
                            dp_ix,
                            dp_da,
                            has_dp,
                            z[2 * ns + np_ :],
                            z_stage[2 * ns : 2 * ns + np_],
                            (
                                z_stage[2 * ns + np_ :],
                                z_total[2 * ns + np_ :],
                                z_deriv[2 * ns + np_ :],
                            ),
                            np_,
                            grid_p_sw,
                        )
                    stage = z
                    for s_i in range(4):
                        if ns > 0:
                            rkl_kernels["wave_solid_rhs"](
                                grid_s_sw,
                                (threads,),
                                (
                                    ks_ip,
                                    ks_ix,
                                    ks_da,
                                    c_ip,
                                    c_ix,
                                    c_da,
                                    stage[:ns],
                                    stage[ns : 2 * ns],
                                    stage[2 * ns + np_ :] if np_ > 0 else dummy_vec,
                                    fs_arg,
                                    d_src_table,
                                    d_step,
                                    np.int32(s_off),
                                    np.int32(s_i),
                                    np.int32(src_cols),
                                    np.int32(has_ks),
                                    np.int32(has_c),
                                    np.int32(1 if fs_dev is not None else 0),
                                    du_d,
                                    dv_d,
                                    np.int32(ns),
                                ),
                            )
                        if np_ > 0:
                            rkl_kernels["wave_fluid_rhs"](
                                grid_p_sw,
                                (threads,),
                                (
                                    kp_ip,
                                    kp_ix,
                                    kp_da,
                                    ct_ip,
                                    ct_ix,
                                    ct_da,
                                    stage[2 * ns : 2 * ns + np_],
                                    stage[2 * ns + np_ :],
                                    stage[ns : 2 * ns] if ns > 0 else dummy_vec,
                                    h0_arg,
                                    fp0_arg,
                                    fpd_arg,
                                    d_src_table,
                                    d_step,
                                    np.int32(s_off),
                                    np.int32(s_i),
                                    np.int32(src_cols),
                                    np.int32(has_kp),
                                    np.int32(has_ct),
                                    np.int32(1 if h0_dev is not None else 0),
                                    np.int32(1 if fp0_dev is not None else 0),
                                    np.int32(1 if fpd_dev is not None else 0),
                                    dz_d,
                                    dp_d,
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
                    if s_s >= 3 and ns > 0:
                        _launch_rkl2_half(
                            s_s,
                            rkl_s,
                            ds_ip,
                            ds_ix,
                            ds_da,
                            has_ds,
                            z[ns : 2 * ns],
                            z_stage[:ns],
                            (z_stage[ns : 2 * ns], z_total[ns : 2 * ns], z_deriv[ns : 2 * ns]),
                            ns,
                            grid_s_sw,
                        )
                    if s_p >= 3 and np_ > 0:
                        _launch_rkl2_half(
                            s_p,
                            rkl_p,
                            dp_ip,
                            dp_ix,
                            dp_da,
                            has_dp,
                            z[2 * ns + np_ :],
                            z_stage[2 * ns : 2 * ns + np_],
                            (
                                z_stage[2 * ns + np_ :],
                                z_total[2 * ns + np_ :],
                                z_deriv[2 * ns + np_ :],
                            ),
                            np_,
                            grid_p_sw,
                        )

                def _launch_record(step_off: int, row_off: int) -> None:
                    if n_sensor_rows > 0 and ring is not None:
                        kernels["write_sample"](
                            grid_sens,
                            (threads,),
                            (
                                sens_ip,
                                sens_ix,
                                sens_da,
                                sens_state_arg,
                                s_pres_arg,
                                d_pres_steps,
                                d_step,
                                d_row,
                                np.int32(step_off),
                                np.int32(row_off),
                                np.int32(has_sens),
                                np.int32(has_pres_sens),
                                ring,
                                np.int32(n_sensor_rows),
                            ),
                        )
                    if want_energy and e_ring is not None and e_block_sums is not None:
                        if np_ > 0:
                            kernels["energy_accum"](
                                grid_p_sw,
                                (threads,),
                                (
                                    mp_ip,
                                    mp_ix,
                                    mp_da,
                                    kpe_ip,
                                    kpe_ix,
                                    kpe_da,
                                    z[2 * ns + np_ :],
                                    z[2 * ns : 2 * ns + np_],
                                    np.int32(has_mp),
                                    np.int32(has_kpe),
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

                # Warmup and restore initial state cleanly
                _launch_one_step(0)
                if n_samples > 1:
                    _launch_record(1, 0)
                _launch_bump(1, 1)
                active_stream.synchronize()
                z.fill(0)
                if p0_dev is not None and np_ > 0:
                    z[2 * ns + np_ :] = p0_dev
                z_stage.fill(0)
                z_total.fill(0)
                z_deriv.fill(0)
                d_step.fill(0)
                d_row.fill(0)
                active_stream.synchronize()

                total_rec_samples = n_samples - 1
                kernels_per_step = max(
                    1,
                    2 * (s_s + s_p) + 4 * ((1 if ns > 0 else 0) + (1 if np_ > 0 else 0) + 1),
                )
                aux_nodes = (
                    (1 if (n_sensor_rows > 0 and ring is not None) else 0)
                    + (2 if (want_energy and e_ring is not None) else 0)
                    + 1
                )
                nodes_per_sample = max(1, sample_every * kernels_per_step + aux_nodes)
                sample_graph = None
                batch_graph = None
                batch_samples = 1
                if total_rec_samples > 0:
                    max_batch_nodes = max(1, 4096 // nodes_per_sample)
                    target_batch = max(
                        1,
                        min(
                            chunk_rows,
                            total_rec_samples,
                            max(1, 64 // max(1, sample_every)),
                            max_batch_nodes,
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
                        warn_prefix="CSR RKL2-split CUDA Graph capture",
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
                            warn_prefix="CSR RKL2-split CUDA Graph capture",
                            fallbacks=fallbacks,
                        )
                        if batch_graph is not None:
                            batch_samples = target_batch

                def _flush_gpu() -> None:
                    nonlocal pending, write_cursor
                    if pending == 0:
                        return
                    active_stream.synchronize()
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
                        fluid_energy[write_cursor:end] = backend.to_host(e_ring[:count]).astype(
                            np.float64, copy=False
                        )
                    write_cursor = end
                    pending = 0
                    d_row.fill(0)

                save_every_eff = max(1, int(save_every))
                next_vtk_step = save_every_eff if vtk_writer is not None else n_steps + 1
                next_report = check_every
                samples_done = 0
                last_vtk_step = 0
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
                                gk_v = (
                                    float(pres_g_steps[step_cur])
                                    if pres_g_steps is not None
                                    else 0.0
                                )
                                _emit_vtk(step_cur, gk_v)
                                last_vtk_step = step_cur
                                next_vtk_step += save_every_eff
                        _launch_record(sample_every, 0)
                        _launch_bump(sample_every, 1)
                        samples_done += 1
                        pending += 1

                    step_now = samples_done * sample_every
                    if vtk_writer is not None and step_now == next_vtk_step:
                        active_stream.synchronize()
                        gk_v = float(pres_g_steps[step_now]) if pres_g_steps is not None else 0.0
                        _emit_vtk(step_now, gk_v)
                        last_vtk_step = step_now
                        next_vtk_step += save_every_eff
                    if pending >= chunk_rows:
                        _flush_gpu()
                    if step_now >= next_report or samples_done == total_rec_samples:
                        _flush_gpu()
                        if not check_arrays_finite_gpu(z):
                            raise NonFiniteStateError(
                                f"Non-finite GPU CSR RKL2-split state at step {step_now}/{n_steps}"
                            )
                        if report_interval > 0 and step_now >= next_report:
                            elapsed = pytime.perf_counter() - t_loop
                            eta = elapsed / step_now * (n_steps - step_now)
                            log(
                                f"  [{100.0 * step_now / n_steps:5.1f}%]  step {step_now}/{n_steps} "
                                f"(RKL2 s=({s_s},{s_p}))  elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                            )
                        while next_report <= step_now:
                            next_report += check_every

                tail_base = total_rec_samples * sample_every
                tail_steps = n_steps - tail_base
                for t_off in range(tail_steps):
                    _launch_one_step(t_off)
                    step_cur = tail_base + t_off + 1
                    if vtk_writer is not None and step_cur == next_vtk_step:
                        active_stream.synchronize()
                        if not check_arrays_finite_gpu(z):
                            raise NonFiniteStateError(
                                f"Non-finite GPU CSR RKL2-split state at step {step_cur}/{n_steps}"
                            )
                        gk_cur = float(pres_g_steps[step_cur]) if pres_g_steps is not None else 0.0
                        _emit_vtk(step_cur, gk_cur)
                        last_vtk_step = step_cur
                        next_vtk_step += save_every_eff
                if tail_steps > 0:
                    _launch_bump(tail_steps, 0)
                    active_stream.synchronize()
                    if not check_arrays_finite_gpu(z):
                        raise NonFiniteStateError(
                            f"Non-finite GPU CSR RKL2-split state at step {n_steps}/{n_steps}"
                        )
                if vtk_writer is not None and last_vtk_step != n_steps:
                    active_stream.synchronize()
                    gk_v = float(pres_g_steps[n_steps]) if pres_g_steps is not None else 0.0
                    _emit_vtk(n_steps, gk_v)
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

        # Generic backend-agnostic path (CPU SciPy or fallback GPU without CUDA Graphs)
        def _rkl2_half_vec(
            y_vec: Any,
            d_op: Any,
            s_cnt: int,
            coeffs: tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
        ) -> None:
            if s_cnt < 3 or d_op is None or coeffs is None or y_vec.size == 0:
                return
            mu_t1, mu, nu, mu_t, gamma_t = coeffs
            y0 = y_vec.copy()
            l0 = -backend.spmv(d_op, y0)
            y_jm2 = y0
            y_jm1 = y0 + dt_scalar(mu_t1 * dt_half) * l0
            for idx_j in range(s_cnt - 1):
                l_cur = -backend.spmv(d_op, y_jm1)
                y_j = (
                    dt_scalar(mu[idx_j]) * y_jm1
                    + dt_scalar(nu[idx_j]) * y_jm2
                    + dt_scalar(1.0 - mu[idx_j] - nu[idx_j]) * y0
                    + dt_scalar(mu_t[idx_j] * dt_half) * l_cur
                    + dt_scalar(gamma_t[idx_j] * dt_half) * l0
                )
                y_jm2 = y_jm1
                y_jm1 = y_j
            y_vec[:] = y_jm1

        def _wave_rhs_cpu(state_z: Any, s_row: np.ndarray) -> None:
            c0 = float(s_row[0])
            c_ig = float(s_row[1]) if len(s_row) >= 2 else 0.0
            c_dp = float(s_row[2]) if len(s_row) >= 3 else 0.0
            if ns > 0:
                du_d[:] = state_z[ns : 2 * ns]
                res_s = backend.spmv(ks_op, state_z[:ns])
                if c_op is not None:
                    res_s = res_s + backend.spmv(c_op, state_z[2 * ns + np_ :])
                if fs_dev is not None and c0 != 0.0:
                    xp.multiply(fs_dev, dt_scalar(c0), out=dv_d)
                    xp.subtract(dv_d, res_s, out=dv_d)
                else:
                    xp.negative(res_s, out=dv_d)
            if np_ > 0:
                dz_d[:] = state_z[2 * ns + np_ :]
                res_p = backend.spmv(kp_op_w, state_z[2 * ns : 2 * ns + np_])
                xp.negative(res_p, out=dp_d)
                if ct_op is not None:
                    xp.add(dp_d, backend.spmv(ct_op, state_z[ns : 2 * ns]), out=dp_d)
                if h0_dev is not None:
                    xp.add(dp_d, h0_dev, out=dp_d)
                if fp0_dev is not None and c_ig != 0.0:
                    backend.add_scaled(dp_d, c_ig, fp0_dev, scr_p)
                if fpd_dev is not None and c_dp != 0.0:
                    backend.add_scaled(dp_d, c_dp, fpd_dev, scr_p)

        h_list = (0.5 * dt, 0.5 * dt, dt, 0.0)
        t_loop = pytime.perf_counter()
        for step_idx in range(n_steps):
            if s_s >= 3 and ns > 0:
                _rkl2_half_vec(z[ns : 2 * ns], ds_op, s_s, rkl_s)
            if s_p >= 3 and np_ > 0:
                _rkl2_half_vec(z[2 * ns + np_ :], dp_op, s_p, rkl_p)

            st = src_table[step_idx]
            stage = z
            for s_i, (_, weight) in enumerate(_RK4_STAGES):
                _wave_rhs_cpu(stage, st[s_i])
                if s_i == 0:
                    z_total[:] = z_deriv
                elif weight == 1.0:
                    backend.add_inplace(z_total, z_deriv)
                else:
                    backend.add_scaled(z_total, weight, z_deriv, z_scratch)
                if s_i < 3:
                    backend.axpy(z_stage, z, h_list[s_i], z_deriv)
                    stage = z_stage
            backend.add_scaled(z, dt / 6.0, z_total, z_scratch)

            if s_s >= 3 and ns > 0:
                _rkl2_half_vec(z[ns : 2 * ns], ds_op, s_s, rkl_s)
            if s_p >= 3 and np_ > 0:
                _rkl2_half_vec(z[2 * ns + np_ :], dp_op, s_p, rkl_p)

            step = step_idx + 1
            gk = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
            Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
            if step % sample_every == 0:
                _record_sample(gk, Ik)
            if step % check_every == 0 or step == n_steps:
                if not backend.all_finite(z):
                    raise NonFiniteStateError(
                        f"Non-finite CSR RKL2-split state at step {step}/{n_steps}"
                    )
                if report_interval > 0 and step % check_every == 0:
                    elapsed = pytime.perf_counter() - t_loop
                    eta = elapsed / step * (n_steps - step)
                    log(
                        f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps} "
                        f"(RKL2 s=({s_s},{s_p}))  elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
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
        used_cuda_graphs=used_cuda_graphs,
        fallbacks=tuple(fallbacks),
    )
