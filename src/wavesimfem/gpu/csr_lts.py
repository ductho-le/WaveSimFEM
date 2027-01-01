"""Local time-stepping (LTS) coupled explicit CSR RK4 integrator."""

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
)

if TYPE_CHECKING:
    from wavesimfem.lts import LTSPartition
    from wavesimfem.sparse_ops import SparseWaveOperators
    from wavesimfem.storage import HistoryStore


def integrate_coupled_explicit_rk4_lts(
    ops: SparseWaveOperators,
    dt_c: float,
    n_coarse: int,
    partition: LTSPartition,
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
    """2-level collar-only Grote-Mitkova LTS-RK4 on :class:`SparseWaveOperators` (CPU SciPy or CUDA Graph)."""
    from wavesimfem.lts import precompute_lts_source_tables

    n_coarse = _integer_parameter(n_coarse, "n_coarse", 1)
    sample_every = _integer_parameter(sample_every, "sample_every", 1)
    save_every = _integer_parameter(save_every, "save_every", 1)
    report_interval = _integer_parameter(report_interval, "report_interval", 0)
    history_chunk_bytes = _integer_parameter(history_chunk_bytes, "history_chunk_bytes", 1)
    dt_c = _positive_float_parameter(dt_c, "dt_c")

    m = ops.model
    dim = int(getattr(m, "dim", m.cfg.get("dimension", 2)))
    ns, np_ = ops.n_solid_dofs, ops.n_fluid_dofs
    if ns > 0 and (not np.isfinite(ops.M_s_lump).all() or np.any(np.asarray(ops.M_s_lump) <= 0.0)):
        raise ValueError("M_s_lump must be finite and strictly positive")
    if np_ > 0 and (not np.isfinite(ops.M_p_lump).all() or np.any(np.asarray(ops.M_p_lump) <= 0.0)):
        raise ValueError("M_p_lump must be finite and strictly positive")
    p = _integer_parameter(partition.p, "partition.p", 2)
    dt_f = float(dt_c) / p
    perm_s, inv_perm_s = partition.perm_s, partition.inv_perm_s
    perm_p, inv_perm_p = partition.perm_p, partition.inv_perm_p
    ns_fin, ns_h, ns_dc, ns_c = (
        partition.n_s_fin,
        partition.n_s_h,
        partition.n_s_dc,
        partition.n_s_c,
    )
    ns_f, ns_ch, ns_fdc = partition.n_s_f, partition.n_s_ch, partition.n_s_fdc
    np_fin, np_h, np_dc, np_c = (
        partition.n_p_fin,
        partition.n_p_h,
        partition.n_p_dc,
        partition.n_p_c,
    )
    np_f, np_ch, np_fdc = partition.n_p_f, partition.n_p_ch, partition.n_p_fdc
    n_total = 2 * ns + 2 * np_
    n_f_total = 2 * ns_fdc + 2 * np_fdc
    n_dc_tot = 2 * ns_dc + 2 * np_dc

    n_samples = n_coarse // sample_every + 1
    times = np.arange(n_samples, dtype=np.float64) * (sample_every * dt_c)
    obs = m.observable
    ncomp = 1 if obs == "pressure" else dim
    n_sensors = len(m.sensor_x)
    alloc = history_store.zeros if history_store is not None else np.zeros
    histories = [alloc((n_samples, n_sensors), dtype=backend.dtype) for _ in range(ncomp)]
    fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

    src_coarse, src_fine, pres_g_steps, pres_I_steps = precompute_lts_source_tables(
        m.cfg, dt_c, n_coarse, p, field_layout=bool(m.field_layout)
    )

    inv_sqrt_ms = (1.0 / np.sqrt(ops.M_s_lump))[perm_s] if ns > 0 else np.empty(0, dtype=np.float64)
    inv_sqrt_mp = (
        (1.0 / np.sqrt(ops.M_p_lump))[perm_p] if np_ > 0 else np.empty(0, dtype=np.float64)
    )

    def _perm_norm(
        mat: sp.csr_matrix, pr: np.ndarray, pc: np.ndarray, left: np.ndarray, right: np.ndarray
    ) -> sp.csr_matrix:
        if mat.shape[0] == 0 or mat.shape[1] == 0 or mat.nnz == 0:
            return sp.csr_matrix(mat.shape, dtype=np.float64)
        out = mat[pr][:, pc].tocsr()
        rows = np.repeat(np.arange(out.shape[0], dtype=np.intp), np.diff(out.indptr))
        out.data = out.data * (left[rows] * right[out.indices])
        out.eliminate_zeros()
        return out

    ks_h = _perm_norm(ops.K_s, perm_s, perm_s, inv_sqrt_ms, inv_sqrt_ms)
    ds_h = _perm_norm(ops.D_s, perm_s, perm_s, inv_sqrt_ms, inv_sqrt_ms)
    kp_h = _perm_norm(ops.K_p, perm_p, perm_p, inv_sqrt_mp, inv_sqrt_mp)
    dp_h = _perm_norm(ops.D_p, perm_p, perm_p, inv_sqrt_mp, inv_sqrt_mp)
    c_h = _perm_norm(ops.C, perm_s, perm_p, inv_sqrt_ms, inv_sqrt_mp)

    # Sensor operator in permuted mass-normalized coordinates
    s_pres_h: np.ndarray | None = None
    if obs in ("displacement", "velocity"):
        S_base = ops.S_disp if obs == "displacement" else ops.S_vel
        assert S_base is not None
        s_host = (S_base[:, perm_s] @ sp.diags(inv_sqrt_ms, shape=(ns, ns))).tocsr()
    elif obs == "pressure":
        assert ops.S_pres is not None
        s_host = (ops.S_pres[:, perm_p] @ sp.diags(inv_sqrt_mp, shape=(np_, np_))).tocsr()
        s_pres_h = ops.sens_pres_val
    else:
        assert ops.S_pvel_x is not None and ops.S_pvel_y is not None
        pvel_mats = [ops.S_pvel_x, ops.S_pvel_y]
        if dim == 3:
            assert ops.S_pvel_z is not None
            pvel_mats.append(ops.S_pvel_z)
        coo_parts = [
            (pm[:, perm_p] @ sp.diags(inv_sqrt_mp, shape=(np_, np_))).tocoo() for pm in pvel_mats
        ]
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
    mp_norm_h = (
        _perm_norm(ops.M_p, perm_p, perm_p, inv_sqrt_mp, inv_sqrt_mp)
        if (want_energy and np_ > 0)
        else None
    )
    kp_norm_h = kp_h if (want_energy and np_ > 0) else None
    m_cross_h = k_cross_h = None
    m_dd = k_dd = 0.0
    if want_energy and ops.pres_vec is not None:
        d_e = ops.pres_vec
        md = ops.M_p_full @ d_e
        kd = ops.K_p_full @ d_e
        m_dd = float(np.dot(d_e, md))
        k_dd = float(np.dot(d_e, kd))
        if np_ > 0:
            mc = md[ops.free_p_idx][perm_p] * inv_sqrt_mp
            kc = kd[ops.free_p_idx][perm_p] * inv_sqrt_mp
            if np.any(mc != 0.0):
                m_cross_h = mc
            if np.any(kc != 0.0):
                k_cross_h = kc

    fs_norm_h = (
        (ops.F_s_vec[perm_s] * inv_sqrt_ms) if (ops.F_s_vec is not None and ns > 0) else None
    )
    fp0_norm_h = (
        (ops.F_p0_vec[perm_p] * inv_sqrt_mp) if (ops.F_p0_vec is not None and np_ > 0) else None
    )
    fpd_norm_h = (
        (ops.F_p_dp_vec[perm_p] * inv_sqrt_mp) if (ops.F_p_dp_vec is not None and np_ > 0) else None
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
            if not (
                np.isfinite(src_coarse.astype(backend.dtype, copy=False)).all()
                and np.isfinite(src_fine.astype(backend.dtype, copy=False)).all()
            ):
                raise ValueError("Source table exceeds the requested floating-point precision")
            if (
                s_pres_h is not None
                and pres_steps_host is not None
                and not np.isfinite(pres_steps_host.astype(backend.dtype, copy=False)).all()
            ):
                raise ValueError(
                    "Prescribed boundary history exceeds the requested floating-point precision"
                )

        # Coarse (H U C) compact CSR blocks (columns index full global state)
        if ns_ch > 0:
            s_ch_blocks = [ks_h[ns_fin:, :], ds_h[ns_fin:, :]] + (
                [c_h[ns_fin:, :]] if np_ > 0 else []
            )
            solid_ch_h = sp.hstack(s_ch_blocks, format="csr")
            solid_ch_h.eliminate_zeros()
            solid_op_ch = _upload_csr(solid_ch_h)
        else:
            solid_op_ch = None

        if np_ch > 0:
            p_ch_h = sp.hstack([kp_h[np_fin:, :], dp_h[np_fin:, :]], format="csr")
            p_ch_h.eliminate_zeros()
            pressure_op_ch = _upload_csr(p_ch_h)
        else:
            pressure_op_ch = None

        c_ch_h = (
            c_h[ns_fin:, np_fin:].T.tocsr() if (ns_ch > 0 and np_ch > 0 and c_h.nnz > 0) else None
        )
        if c_ch_h is not None:
            c_ch_h.eliminate_zeros()
        coupling_t_ch = _upload_csr(c_ch_h) if (c_ch_h is not None and c_ch_h.nnz > 0) else None

        # Fine (F reading F U dC) compact CSR blocks
        if ns_f > 0:
            s_f_blocks = [ks_h[:ns_f, :ns_fdc], ds_h[:ns_f, :ns_fdc]] + (
                [c_h[:ns_f, :np_fdc]] if np_fdc > 0 else []
            )
            solid_f_h = sp.hstack(s_f_blocks, format="csr")
            solid_f_h.eliminate_zeros()
            solid_op_f = _upload_csr(solid_f_h)
        else:
            solid_op_f = None

        if np_f > 0:
            p_f_h = sp.hstack([kp_h[:np_f, :np_fdc], dp_h[:np_f, :np_fdc]], format="csr")
            p_f_h.eliminate_zeros()
            pressure_op_f = _upload_csr(p_f_h)
        else:
            pressure_op_f = None

        c_f_h = c_h[:ns_f, :np_f].T.tocsr() if (ns_f > 0 and np_f > 0 and c_h.nnz > 0) else None
        if c_f_h is not None:
            c_f_h.eliminate_zeros()
        coupling_t_f = _upload_csr(c_f_h) if (c_f_h is not None and c_f_h.nnz > 0) else None

        fs_ch_dev = (
            _upload_vec(fs_norm_h[ns_fin:]) if (fs_norm_h is not None and ns_ch > 0) else None
        )
        fp0_ch_dev = (
            _upload_vec(fp0_norm_h[np_fin:]) if (fp0_norm_h is not None and np_ch > 0) else None
        )
        fpd_ch_dev = (
            _upload_vec(fpd_norm_h[np_fin:]) if (fpd_norm_h is not None and np_ch > 0) else None
        )
        fs_f_dev = _upload_vec(fs_norm_h[:ns_f]) if (fs_norm_h is not None and ns_f > 0) else None
        fp0_f_dev = (
            _upload_vec(fp0_norm_h[:np_f]) if (fp0_norm_h is not None and np_f > 0) else None
        )
        fpd_f_dev = (
            _upload_vec(fpd_norm_h[:np_f]) if (fpd_norm_h is not None and np_f > 0) else None
        )

        sensor_op = _upload_csr(s_host) if n_sensor_rows > 0 else None
        s_pres_dev = _upload_vec(s_pres_h)
        sensor_scratch = (
            backend.zeros(n_sensor_rows)
            if (s_pres_dev is not None and getattr(backend, "needs_scratch", True))
            else None
        )
        mp_op = _upload_csr(mp_norm_h) if mp_norm_h is not None else None
        kp_op = _upload_csr(kp_norm_h) if kp_norm_h is not None else None
        m_cross_dev = _upload_vec(m_cross_h)
        k_cross_dev = _upload_vec(k_cross_h)

        # State buffers
        z = backend.zeros(n_total)
        z_stage = backend.zeros(n_total)
        z_c_total = backend.zeros(max(1, 2 * ns_c + 2 * np_c))
        du_ch = backend.zeros(max(1, ns_ch))
        dv_ch = backend.zeros(max(1, ns_ch))
        dp_ch = backend.zeros(max(1, np_ch))
        dw_ch = backend.zeros(max(1, np_ch))

        dc_k = backend.zeros((4, max(1, n_dc_tot)))
        dc_c1 = backend.zeros(max(1, n_dc_tot))
        dc_c2 = backend.zeros(max(1, n_dc_tot))
        dc_c3 = backend.zeros(max(1, n_dc_tot))

        z_f = backend.zeros(max(1, n_f_total))
        z_f_stage = backend.zeros(max(1, n_f_total))
        z_f_total = backend.zeros(max(1, n_f_total))
        z_f_deriv = backend.zeros(max(1, n_f_total))
        z_f_scratch = (
            backend.zeros(max(1, n_f_total)) if getattr(backend, "needs_scratch", True) else None
        )

        need_p_int = bool(np_ > 0 and (obs == "particle_velocity" or want_energy))
        p_int = backend.zeros(np_) if need_p_int else None
        p_int_c_tot = backend.zeros(max(1, np_c)) if need_p_int else None
        p_int_f_tot = backend.zeros(max(1, np_f)) if need_p_int else None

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
                u_ph = (backend.to_host(z[:ns]).astype(np.float64, copy=False) * inv_sqrt_ms)[
                    inv_perm_s
                ]
                v_ph = (
                    backend.to_host(z[ns : 2 * ns]).astype(np.float64, copy=False) * inv_sqrt_ms
                )[inv_perm_s]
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
                    )[inv_perm_p]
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
                        f"Non-finite CSR LTS state before VTK snapshot at step {step_idx}/{n_coarse}"
                    )
            vtk_writer.write_step(step_idx, step_idx * dt_c, **kw)

        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
        _record_sample(g0, I0, into_row0=True)
        _emit_vtk(0, g0)

        check_every = report_interval if report_interval > 0 else max(1, n_coarse // 10)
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
            and _is_int32_csr(solid_op_ch)
            and _is_int32_csr(pressure_op_ch)
            and _is_int32_csr(coupling_t_ch)
            and _is_int32_csr(solid_op_f)
            and _is_int32_csr(pressure_op_f)
            and _is_int32_csr(coupling_t_f)
            and _is_int32_csr(sensor_op)
            and _is_int32_csr(mp_op)
            and _is_int32_csr(kp_op)
        )
        if can_use_gpu_graph:
            assert isinstance(backend, _CupyBackend)
            kernels = backend._csr_graph_kernels()
            lts_k = backend._csr_lts_kernels()
            threads = 256
            grid_s_ch = ((ns_ch + 31) // 32,) if ns_ch > 0 else (1,)
            grid_p_ch = ((np_ch + 31) // 32,) if np_ch > 0 else (1,)
            grid_s_f = ((ns_f + 31) // 32,) if ns_f > 0 else (1,)
            grid_p_f = ((np_f + 31) // 32,) if np_f > 0 else (1,)
            grid_p_sw = ((np_ + 31) // 32,) if np_ > 0 else (1,)
            grid_p_c = ((np_c + threads - 1) // threads,) if np_c > 0 else (1,)
            grid_p_f1 = ((np_f + threads - 1) // threads,) if np_f > 0 else (1,)
            grid_ch_tot = ((2 * ns_ch + 2 * np_ch + threads - 1) // threads,)
            grid_f_tot = ((max(1, n_f_total) + threads - 1) // threads,)
            grid_dc = ((max(1, n_dc_tot) + threads - 1) // threads,)
            grid_f_only = ((max(1, 2 * ns_f + 2 * np_f) + threads - 1) // threads,)
            grid_sens = ((n_sensor_rows + threads - 1) // threads,) if n_sensor_rows > 0 else (1,)

            src_cols = int(src_coarse.shape[2])
            d_src_coarse = _upload_vec(src_coarse.reshape(-1))
            d_src_fine = _upload_vec(src_fine.reshape(-1))
            d_step = xp.zeros(1, dtype=xp.int32)
            d_fstep = xp.zeros(1, dtype=xp.int32)
            d_row = xp.zeros(1, dtype=xp.int32)
            dummy_vec = backend.zeros(1)
            dummy_i32 = xp.zeros(1, dtype=xp.int32)
            e_block_sums = backend.zeros((max(1, grid_p_sw[0]), 2)) if want_energy else None

            def _csr_args(mat: Any) -> tuple[Any, Any, Any, int]:
                if mat is None or mat.nnz == 0:
                    return dummy_i32, dummy_i32, dummy_vec, 0
                return mat.indptr, mat.indices, mat.data, 1

            sch_ip, sch_ix, sch_da, has_sch = _csr_args(solid_op_ch)
            pch_ip, pch_ix, pch_da, has_pch = _csr_args(pressure_op_ch)
            cch_ip, cch_ix, cch_da, has_cch = _csr_args(coupling_t_ch)
            sf_ip, sf_ix, sf_da, has_sf = _csr_args(solid_op_f)
            pf_ip, pf_ix, pf_da, has_pf = _csr_args(pressure_op_f)
            cf_ip, cf_ix, cf_da, has_cf = _csr_args(coupling_t_f)
            sens_ip, sens_ix, sens_da, has_sens = _csr_args(sensor_op)
            mp_ip, mp_ix, mp_da, has_mp = _csr_args(mp_op)
            kp_ip, kp_ix, kp_da, has_kp = _csr_args(kp_op)
            sens_state_arg = sens_state if sens_state.size > 0 else dummy_vec

            fs_ch_arg = fs_ch_dev if fs_ch_dev is not None else dummy_vec
            fp0_ch_arg = fp0_ch_dev if fp0_ch_dev is not None else dummy_vec
            fpd_ch_arg = fpd_ch_dev if fpd_ch_dev is not None else dummy_vec
            fs_f_arg = fs_f_dev if fs_f_dev is not None else dummy_vec
            fp0_f_arg = fp0_f_dev if fp0_f_dev is not None else dummy_vec
            fpd_f_arg = fpd_f_dev if fpd_f_dev is not None else dummy_vec
            s_pres_arg = s_pres_dev if s_pres_dev is not None else dummy_vec
            has_pres_sens = int(s_pres_dev is not None and pres_steps_host is not None)
            d_pres_steps = (
                _upload_vec(pres_steps_host)
                if (has_pres_sens and pres_steps_host is not None)
                else dummy_vec
            )

            dt_c_6 = dt_scalar(dt_c / 6.0)
            h_c_vals = (
                dt_scalar(0.5 * dt_c),
                dt_scalar(0.5 * dt_c),
                dt_scalar(dt_c),
                dt_scalar(0.0),
            )
            dt_f_6 = dt_scalar(dt_f / 6.0)
            h_f_vals = (
                dt_scalar(0.5 * dt_f),
                dt_scalar(0.5 * dt_f),
                dt_scalar(dt_f),
                dt_scalar(0.0),
            )
            c_st = (0.0, 0.5, 0.5, 1.0)

            du_f_view = z_f_deriv[:ns_f] if ns_f > 0 else dummy_vec
            dv_f_view = z_f_deriv[ns_fdc : ns_fdc + ns_f] if ns_f > 0 else dummy_vec
            dp_f_view = z_f_deriv[2 * ns_fdc : 2 * ns_fdc + np_f] if np_f > 0 else dummy_vec
            dw_f_view = (
                z_f_deriv[2 * ns_fdc + np_fdc : 2 * ns_fdc + np_fdc + np_f]
                if np_f > 0
                else dummy_vec
            )

            backend.synchronize()
            active_stream = xp.cuda.Stream(non_blocking=True)
            with active_stream:

                def _launch_one_macro_step(c_off: int) -> None:
                    # 1. Prep z_f from z (F U dC) and sync z_stage on F_in
                    if n_f_total > 0:
                        lts_k["prep"](
                            grid_f_tot,
                            (threads,),
                            (
                                z,
                                z_stage,
                                z_f,
                                np.int32(ns),
                                np.int32(np_),
                                np.int32(ns_fin),
                                np.int32(np_fin),
                                np.int32(ns_fdc),
                                np.int32(np_fdc),
                            ),
                        )

                    # 2. Four coarse RK4 stages on H U C (updating only C at stage 3)
                    stage = z
                    for s_i in range(4):
                        if ns_ch > 0:
                            kernels["solid_rhs"](
                                grid_s_ch,
                                (threads,),
                                (
                                    sch_ip,
                                    sch_ix,
                                    sch_da,
                                    stage[: 2 * ns + np_],
                                    stage[ns + ns_fin : 2 * ns],
                                    fs_ch_arg,
                                    d_src_coarse,
                                    d_step,
                                    np.int32(c_off),
                                    np.int32(s_i),
                                    np.int32(src_cols),
                                    np.int32(has_sch),
                                    np.int32(1 if fs_ch_dev is not None else 0),
                                    du_ch,
                                    dv_ch,
                                    np.int32(ns_ch),
                                ),
                            )
                        if np_ch > 0:
                            kernels["fluid_rhs"](
                                grid_p_ch,
                                (threads,),
                                (
                                    pch_ip,
                                    pch_ix,
                                    pch_da,
                                    stage[2 * ns :],
                                    stage[2 * ns + np_ + np_fin :],
                                    cch_ip,
                                    cch_ix,
                                    cch_da,
                                    dv_ch,
                                    fp0_ch_arg,
                                    fpd_ch_arg,
                                    d_src_coarse,
                                    d_step,
                                    np.int32(c_off),
                                    np.int32(s_i),
                                    np.int32(src_cols),
                                    np.int32(has_pch),
                                    np.int32(has_cch),
                                    np.int32(1 if fp0_ch_dev is not None else 0),
                                    np.int32(1 if fpd_ch_dev is not None else 0),
                                    dp_ch,
                                    dw_ch,
                                    np.int32(np_ch),
                                ),
                            )
                        if (
                            need_p_int
                            and np_c > 0
                            and p_int is not None
                            and p_int_c_tot is not None
                        ):
                            kernels["pint_update"](
                                grid_p_c,
                                (threads,),
                                (
                                    p_int[np_f:],
                                    p_int_c_tot,
                                    stage[2 * ns + np_f : 2 * ns + np_],
                                    np.int32(s_i),
                                    dt_c_6,
                                    np.int32(np_c),
                                ),
                            )
                        lts_k["coarse_rk4"](
                            grid_ch_tot,
                            (threads,),
                            (
                                z,
                                z_stage,
                                z_c_total,
                                dc_k,
                                du_ch,
                                dv_ch,
                                dp_ch,
                                dw_ch,
                                np.int32(ns),
                                np.int32(np_),
                                np.int32(ns_fin),
                                np.int32(ns_h),
                                np.int32(ns_dc),
                                np.int32(ns_ch),
                                np.int32(ns_c),
                                np.int32(np_fin),
                                np.int32(np_h),
                                np.int32(np_dc),
                                np.int32(np_ch),
                                np.int32(np_c),
                                np.int32(s_i),
                                h_c_vals[s_i],
                                dt_c_6,
                            ),
                        )
                        stage = z_stage

                    # 3. Collar cubic polynomial coefficients on dC
                    if n_dc_tot > 0:
                        lts_k["collar_poly"](
                            grid_dc,
                            (threads,),
                            (dc_k, dc_c1, dc_c2, dc_c3, np.int32(n_dc_tot)),
                        )

                    # 4. p fine RK4 sub-steps on compact z_f (F U dC)
                    for sub_m in range(p):
                        f_off = c_off * p + sub_m
                        stage_f = z_f
                        for s_i in range(4):
                            if ns_f > 0:
                                kernels["solid_rhs"](
                                    grid_s_f,
                                    (threads,),
                                    (
                                        sf_ip,
                                        sf_ix,
                                        sf_da,
                                        stage_f[: 2 * ns_fdc + np_fdc],
                                        stage_f[ns_fdc : ns_fdc + ns_f],
                                        fs_f_arg,
                                        d_src_fine,
                                        d_fstep,
                                        np.int32(f_off),
                                        np.int32(s_i),
                                        np.int32(src_cols),
                                        np.int32(has_sf),
                                        np.int32(1 if fs_f_dev is not None else 0),
                                        du_f_view,
                                        dv_f_view,
                                        np.int32(ns_f),
                                    ),
                                )
                            if np_f > 0:
                                kernels["fluid_rhs"](
                                    grid_p_f,
                                    (threads,),
                                    (
                                        pf_ip,
                                        pf_ix,
                                        pf_da,
                                        stage_f[2 * ns_fdc :],
                                        stage_f[2 * ns_fdc + np_fdc : 2 * ns_fdc + np_fdc + np_f],
                                        cf_ip,
                                        cf_ix,
                                        cf_da,
                                        dv_f_view,
                                        fp0_f_arg,
                                        fpd_f_arg,
                                        d_src_fine,
                                        d_fstep,
                                        np.int32(f_off),
                                        np.int32(s_i),
                                        np.int32(src_cols),
                                        np.int32(has_pf),
                                        np.int32(has_cf),
                                        np.int32(1 if fp0_f_dev is not None else 0),
                                        np.int32(1 if fpd_f_dev is not None else 0),
                                        dp_f_view,
                                        dw_f_view,
                                        np.int32(np_f),
                                    ),
                                )
                            if n_dc_tot > 0:
                                s_frac = dt_scalar((sub_m + c_st[s_i]) / p)
                                lts_k["collar_deriv"](
                                    grid_dc,
                                    (threads,),
                                    (
                                        dc_c1,
                                        dc_c2,
                                        dc_c3,
                                        z_f_deriv,
                                        s_frac,
                                        np.int32(ns_f),
                                        np.int32(ns_dc),
                                        np.int32(ns_fdc),
                                        np.int32(np_f),
                                        np.int32(np_dc),
                                        np.int32(np_fdc),
                                    ),
                                )
                            if (
                                need_p_int
                                and np_f > 0
                                and p_int is not None
                                and p_int_f_tot is not None
                            ):
                                kernels["pint_update"](
                                    grid_p_f1,
                                    (threads,),
                                    (
                                        p_int[:np_f],
                                        p_int_f_tot,
                                        stage_f[2 * ns_fdc : 2 * ns_fdc + np_f],
                                        np.int32(s_i),
                                        dt_f_6,
                                        np.int32(np_f),
                                    ),
                                )
                            kernels["rk4_update"](
                                grid_f_tot,
                                (threads,),
                                (
                                    z_f,
                                    z_f_stage,
                                    z_f_total,
                                    z_f_deriv,
                                    np.int32(s_i),
                                    h_f_vals[s_i],
                                    dt_f_6,
                                    np.int32(n_f_total),
                                ),
                            )
                            stage_f = z_f_stage

                    # 5. Write synchronized F back into global z
                    if 2 * ns_f + 2 * np_f > 0:
                        lts_k["scatter_f"](
                            grid_f_only,
                            (threads,),
                            (
                                z_f,
                                z,
                                np.int32(ns),
                                np.int32(np_),
                                np.int32(ns_f),
                                np.int32(ns_fdc),
                                np.int32(np_f),
                                np.int32(np_fdc),
                            ),
                        )

                def _launch_record(step_off: int, row_off: int) -> None:
                    if sensor_op is not None and ring is not None and n_sensor_rows > 0:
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
                                    mp_ip,
                                    mp_ix,
                                    mp_da,
                                    kp_ip,
                                    kp_ix,
                                    kp_da,
                                    z[2 * ns : 2 * ns + np_],
                                    p_int,
                                    np.int32(has_mp),
                                    np.int32(has_kp),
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

                def _launch_bump(delta_c: int, delta_rows: int) -> None:
                    lts_k["bump"](
                        (1,),
                        (1,),
                        (
                            d_step,
                            d_fstep,
                            d_row,
                            np.int32(delta_c),
                            np.int32(delta_c * p),
                            np.int32(delta_rows),
                        ),
                    )

                def _flush_gpu() -> None:
                    if pending == 0:
                        return
                    active_stream.synchronize()
                    _flush()
                    d_row.fill(0)

                # Warm up once, then reset all state to zero before capture
                _launch_one_macro_step(0)
                if n_samples > 1:
                    _launch_record(1, 0)
                _launch_bump(1, 1)
                active_stream.synchronize()
                for arr in (
                    z,
                    z_stage,
                    z_c_total,
                    du_ch,
                    dv_ch,
                    dp_ch,
                    dw_ch,
                    dc_k,
                    dc_c1,
                    dc_c2,
                    dc_c3,
                    z_f,
                    z_f_stage,
                    z_f_total,
                    z_f_deriv,
                ):
                    arr.fill(0)
                if p_int is not None:
                    p_int.fill(0)
                if p_int_c_tot is not None:
                    p_int_c_tot.fill(0)
                if p_int_f_tot is not None:
                    p_int_f_tot.fill(0)
                d_step.fill(0)
                d_fstep.fill(0)
                d_row.fill(0)
                active_stream.synchronize()

                sample_graph = None
                batch_graph = None
                batch_samples = 1
                total_rec_samples = n_samples - 1
                nodes_per_macro = 19 + 20 * p
                nodes_per_sample = sample_every * nodes_per_macro + 4
                if total_rec_samples > 0:
                    max_batch = max(1, 4096 // nodes_per_sample)
                    target_batch = max(
                        1,
                        min(
                            chunk_rows,
                            total_rec_samples,
                            max(1, 64 // max(1, sample_every)),
                            max_batch,
                        ),
                    )

                    def _emit_sample() -> None:
                        for c_off in range(sample_every):
                            _launch_one_macro_step(c_off)
                        _launch_record(sample_every, 0)
                        _launch_bump(sample_every, 1)

                    sample_graph = capture_cuda_graph(
                        _emit_sample,
                        stream=active_stream,
                        est_nodes=nodes_per_sample,
                        max_nodes=4096,
                        warn_prefix="CSR LTS CUDA Graph capture",
                        warn_on_node_cap=True,
                        fallbacks=fallbacks,
                    )
                    if sample_graph is not None and target_batch > 1:

                        def _emit_batch() -> None:
                            for r_off in range(target_batch):
                                base_off = r_off * sample_every
                                for k in range(sample_every):
                                    _launch_one_macro_step(base_off + k)
                                _launch_record(base_off + sample_every, r_off)
                            _launch_bump(target_batch * sample_every, target_batch)

                        batch_graph = capture_cuda_graph(
                            _emit_batch,
                            stream=active_stream,
                            est_nodes=target_batch * nodes_per_sample,
                            max_nodes=4096,
                            warn_prefix="CSR LTS CUDA Graph capture",
                            fallbacks=fallbacks,
                        )
                        if batch_graph is not None:
                            batch_samples = target_batch

                next_vtk_step = save_every if vtk_writer is not None else n_coarse + 1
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
                        for c_off in range(sample_every):
                            _launch_one_macro_step(c_off)
                            step_cur = step_base + c_off + 1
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
                                f"Non-finite CSR LTS state at step {step_now}/{n_coarse}"
                            )
                        if report_interval > 0 and step_now >= next_check:
                            elapsed = pytime.perf_counter() - t_loop
                            eta = elapsed / step_now * (n_coarse - step_now)
                            log(
                                f"  [{100.0 * step_now / n_coarse:5.1f}%]  "
                                f"step {step_now}/{n_coarse} (LTS p={p})  elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                            )
                        while next_check <= step_now:
                            next_check += check_every

                tail_base = total_rec_samples * sample_every
                tail_steps = n_coarse - tail_base
                for t_off in range(tail_steps):
                    _launch_one_macro_step(t_off)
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
                            f"Non-finite CSR LTS state at step {n_coarse}/{n_coarse}"
                        )
                if vtk_writer is not None and last_vtk_step != n_coarse:
                    active_stream.synchronize()
                    gk_end = float(pres_g_steps[n_coarse]) if pres_g_steps is not None else 0.0
                    _emit_vtk(n_coarse, gk_end)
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

        # CPU / direct-backend exact parity loop
        def _rhs_block(
            s_op: Any,
            p_op: Any,
            c_t: Any,
            stage_sp: Any,
            stage_v: Any,
            stage_pw: Any,
            stage_w: Any,
            fs_d: Any,
            fp0_d: Any,
            fpd_d: Any,
            s_row: np.ndarray,
            n_s_blk: int,
            n_p_blk: int,
            out_du: Any,
            out_dv: Any,
            out_dp: Any,
            out_dw: Any,
        ) -> None:
            c0 = float(s_row[0])
            c2 = float(s_row[1]) if len(s_row) > 1 else 0.0
            if n_s_blk > 0:
                out_du[:] = stage_v
                res_s = backend.spmv(s_op, stage_sp)
                if fs_d is not None and c0 != 0.0:
                    xp.multiply(fs_d, dt_scalar(c0), out=out_dv)
                    out_dv -= res_s
                else:
                    xp.negative(res_s, out=out_dv)
            if n_p_blk > 0:
                out_dp[:] = stage_w
                res_p = backend.spmv(p_op, stage_pw)
                has_fp = False
                if fp0_d is not None and c0 != 0.0:
                    xp.multiply(fp0_d, dt_scalar(c0), out=out_dw)
                    has_fp = True
                if fpd_d is not None and c2 != 0.0:
                    if not has_fp:
                        xp.multiply(fpd_d, dt_scalar(c2), out=out_dw)
                        has_fp = True
                    else:
                        out_dw += dt_scalar(c2) * fpd_d
                if has_fp:
                    out_dw -= res_p
                else:
                    xp.negative(res_p, out=out_dw)
                if c_t is not None:
                    out_dw += backend.spmv(c_t, out_dv)

        c_st = (0.0, 0.5, 0.5, 1.0)
        h_c_list = (0.5 * dt_c, 0.5 * dt_c, dt_c, 0.0)
        h_f_list = (0.5 * dt_f, 0.5 * dt_f, dt_f, 0.0)
        du_ch_v = du_ch[:ns_ch]
        dv_ch_v = dv_ch[:ns_ch]
        dp_ch_v = dp_ch[:np_ch]
        dw_ch_v = dw_ch[:np_ch]

        backend.synchronize()
        t_loop = pytime.perf_counter()

        for step_idx in range(n_coarse):
            # 1. Prep z_f from z (F U dC) and sync z_stage on F_in
            if ns_fdc > 0:
                z_f[:ns_fdc] = z[:ns_fdc]
                z_f[ns_fdc : 2 * ns_fdc] = z[ns : ns + ns_fdc]
            if np_fdc > 0:
                z_f[2 * ns_fdc : 2 * ns_fdc + np_fdc] = z[2 * ns : 2 * ns + np_fdc]
                z_f[2 * ns_fdc + np_fdc : n_f_total] = z[2 * ns + np_ : 2 * ns + np_ + np_fdc]
            if ns_fin > 0:
                z_stage[:ns_fin] = z[:ns_fin]
                z_stage[ns : ns + ns_fin] = z[ns : ns + ns_fin]
            if np_fin > 0:
                z_stage[2 * ns : 2 * ns + np_fin] = z[2 * ns : 2 * ns + np_fin]
                z_stage[2 * ns + np_ : 2 * ns + np_ + np_fin] = z[
                    2 * ns + np_ : 2 * ns + np_ + np_fin
                ]

            # 2. Four coarse stages on H U C
            st_c = src_coarse[step_idx]
            stage = z
            for s_i, (_, weight) in enumerate(_RK4_STAGES):
                _rhs_block(
                    solid_op_ch,
                    pressure_op_ch,
                    coupling_t_ch,
                    stage[: 2 * ns + np_],
                    stage[ns + ns_fin : 2 * ns],
                    stage[2 * ns :],
                    stage[2 * ns + np_ + np_fin :],
                    fs_ch_dev,
                    fp0_ch_dev,
                    fpd_ch_dev,
                    st_c[s_i],
                    ns_ch,
                    np_ch,
                    du_ch_v,
                    dv_ch_v,
                    dp_ch_v,
                    dw_ch_v,
                )
                if need_p_int and np_c > 0 and p_int is not None and p_int_c_tot is not None:
                    sp_c = stage[2 * ns + np_f : 2 * ns + np_]
                    if s_i == 0:
                        p_int_c_tot[:np_c] = sp_c
                    elif s_i < 3:
                        p_int_c_tot[:np_c] += dt_scalar(2.0) * sp_c
                    else:
                        p_int[np_f:] += dt_scalar(dt_c / 6.0) * (p_int_c_tot[:np_c] + sp_c)

                if s_i < 3:
                    hc = dt_scalar(h_c_list[s_i])
                    if ns_ch > 0:
                        z_stage[ns_fin:ns] = z[ns_fin:ns] + hc * du_ch_v
                        z_stage[ns + ns_fin : 2 * ns] = z[ns + ns_fin : 2 * ns] + hc * dv_ch_v
                    if np_ch > 0:
                        z_stage[2 * ns + np_fin : 2 * ns + np_] = (
                            z[2 * ns + np_fin : 2 * ns + np_] + hc * dp_ch_v
                        )
                        z_stage[2 * ns + np_ + np_fin : n_total] = (
                            z[2 * ns + np_ + np_fin : n_total] + hc * dw_ch_v
                        )

                # Accumulate C and record dC derivatives
                if ns_c > 0:
                    kc_u, kc_v = du_ch_v[ns_h:], dv_ch_v[ns_h:]
                    if s_i == 0:
                        z_c_total[:ns_c] = kc_u
                        z_c_total[ns_c : 2 * ns_c] = kc_v
                    elif s_i < 3:
                        z_c_total[:ns_c] += dt_scalar(weight) * kc_u
                        z_c_total[ns_c : 2 * ns_c] += dt_scalar(weight) * kc_v
                    else:
                        c6 = dt_scalar(dt_c / 6.0)
                        z[ns_f:ns] += c6 * (z_c_total[:ns_c] + kc_u)
                        z[ns + ns_f : 2 * ns] += c6 * (z_c_total[ns_c : 2 * ns_c] + kc_v)
                    if ns_dc > 0:
                        dc_k[s_i, :ns_dc] = kc_u[:ns_dc]
                        dc_k[s_i, ns_dc : 2 * ns_dc] = kc_v[:ns_dc]
                if np_c > 0:
                    kc_p, kc_w = dp_ch_v[np_h:], dw_ch_v[np_h:]
                    if s_i == 0:
                        z_c_total[2 * ns_c : 2 * ns_c + np_c] = kc_p
                        z_c_total[2 * ns_c + np_c : 2 * ns_c + 2 * np_c] = kc_w
                    elif s_i < 3:
                        z_c_total[2 * ns_c : 2 * ns_c + np_c] += dt_scalar(weight) * kc_p
                        z_c_total[2 * ns_c + np_c : 2 * ns_c + 2 * np_c] += dt_scalar(weight) * kc_w
                    else:
                        c6 = dt_scalar(dt_c / 6.0)
                        z[2 * ns + np_f : 2 * ns + np_] += c6 * (
                            z_c_total[2 * ns_c : 2 * ns_c + np_c] + kc_p
                        )
                        z[2 * ns + np_ + np_f : n_total] += c6 * (
                            z_c_total[2 * ns_c + np_c : 2 * ns_c + 2 * np_c] + kc_w
                        )
                    if np_dc > 0:
                        dc_k[s_i, 2 * ns_dc : 2 * ns_dc + np_dc] = kc_p[:np_dc]
                        dc_k[s_i, 2 * ns_dc + np_dc : n_dc_tot] = kc_w[:np_dc]
                stage = z_stage

            # 3. Collar cubic polynomial on dC
            if n_dc_tot > 0:
                k0, k1, k2, k3 = (
                    dc_k[0, :n_dc_tot],
                    dc_k[1, :n_dc_tot],
                    dc_k[2, :n_dc_tot],
                    dc_k[3, :n_dc_tot],
                )
                dc_c1[:n_dc_tot] = k0
                dc_c2[:n_dc_tot] = dt_scalar(-3.0) * k0 + dt_scalar(2.0) * (k1 + k2) - k3
                dc_c3[:n_dc_tot] = dt_scalar(2.0) * (k0 - k1 - k2 + k3)

            # 4. p fine RK4 sub-steps on compact z_f (F U dC)
            st_f_macro = src_fine[step_idx]
            for sub_m in range(p):
                stage_f = z_f
                for s_i, (_, weight) in enumerate(_RK4_STAGES):
                    _rhs_block(
                        solid_op_f,
                        pressure_op_f,
                        coupling_t_f,
                        stage_f[: 2 * ns_fdc + np_fdc],
                        stage_f[ns_fdc : ns_fdc + ns_f],
                        stage_f[2 * ns_fdc : n_f_total],
                        stage_f[2 * ns_fdc + np_fdc : 2 * ns_fdc + np_fdc + np_f],
                        fs_f_dev,
                        fp0_f_dev,
                        fpd_f_dev,
                        st_f_macro[sub_m, s_i],
                        ns_f,
                        np_f,
                        z_f_deriv[:ns_f],
                        z_f_deriv[ns_fdc : ns_fdc + ns_f],
                        z_f_deriv[2 * ns_fdc : 2 * ns_fdc + np_f],
                        z_f_deriv[2 * ns_fdc + np_fdc : 2 * ns_fdc + np_fdc + np_f],
                    )
                    if n_dc_tot > 0:
                        sf = dt_scalar((sub_m + c_st[s_i]) / p)
                        g_dc = dc_c1[:n_dc_tot] + sf * (dc_c2[:n_dc_tot] + sf * dc_c3[:n_dc_tot])
                        if ns_dc > 0:
                            z_f_deriv[ns_f:ns_fdc] = g_dc[:ns_dc]
                            z_f_deriv[ns_fdc + ns_f : 2 * ns_fdc] = g_dc[ns_dc : 2 * ns_dc]
                        if np_dc > 0:
                            z_f_deriv[2 * ns_fdc + np_f : 2 * ns_fdc + np_fdc] = g_dc[
                                2 * ns_dc : 2 * ns_dc + np_dc
                            ]
                            z_f_deriv[2 * ns_fdc + np_fdc + np_f : n_f_total] = g_dc[
                                2 * ns_dc + np_dc : n_dc_tot
                            ]
                    if need_p_int and np_f > 0 and p_int is not None and p_int_f_tot is not None:
                        sp_f = stage_f[2 * ns_fdc : 2 * ns_fdc + np_f]
                        if s_i == 0:
                            p_int_f_tot[:np_f] = sp_f
                        elif s_i < 3:
                            p_int_f_tot[:np_f] += dt_scalar(2.0) * sp_f
                        else:
                            p_int[:np_f] += dt_scalar(dt_f / 6.0) * (p_int_f_tot[:np_f] + sp_f)
                    if s_i == 0:
                        z_f_total[:n_f_total] = z_f_deriv[:n_f_total]
                    elif weight == 1.0:
                        backend.add_inplace(z_f_total[:n_f_total], z_f_deriv[:n_f_total])
                    else:
                        backend.add_scaled(
                            z_f_total[:n_f_total],
                            weight,
                            z_f_deriv[:n_f_total],
                            z_f_scratch[:n_f_total] if z_f_scratch is not None else None,
                        )
                    if s_i < 3:
                        backend.axpy(
                            z_f_stage[:n_f_total],
                            z_f[:n_f_total],
                            h_f_list[s_i],
                            z_f_deriv[:n_f_total],
                        )
                        stage_f = z_f_stage
                backend.add_scaled(
                    z_f[:n_f_total],
                    dt_f / 6.0,
                    z_f_total[:n_f_total],
                    z_f_scratch[:n_f_total] if z_f_scratch is not None else None,
                )

            # 5. Write synchronized F back into global z
            if ns_f > 0:
                z[:ns_f] = z_f[:ns_f]
                z[ns : ns + ns_f] = z_f[ns_fdc : ns_fdc + ns_f]
            if np_f > 0:
                z[2 * ns : 2 * ns + np_f] = z_f[2 * ns_fdc : 2 * ns_fdc + np_f]
                z[2 * ns + np_ : 2 * ns + np_ + np_f] = z_f[
                    2 * ns_fdc + np_fdc : 2 * ns_fdc + np_fdc + np_f
                ]

            step = step_idx + 1
            gk = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
            Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
            if step % sample_every == 0:
                _record_sample(gk, Ik)
            if step % check_every == 0 or step == n_coarse:
                if not backend.all_finite(z) or (
                    p_int is not None and not backend.all_finite(p_int)
                ):
                    raise NonFiniteStateError(f"Non-finite CSR LTS state at step {step}/{n_coarse}")
                if report_interval > 0 and step % check_every == 0:
                    elapsed = pytime.perf_counter() - t_loop
                    eta = elapsed / step * (n_coarse - step)
                    log(
                        f"  [{100.0 * step / n_coarse:5.1f}%]  step {step}/{n_coarse} (LTS p={p})  "
                        f"elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                    )
            if vtk_writer is not None and (step % save_every == 0 or step == n_coarse):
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
