"""Single-process explicit CSR RK4 engine for CPU (SciPy) and CUDA (CuPy).

Design
------
* **One integrator, many backends.** The RK4 recurrence is written once
  (:func:`integrate_explicit_rk4` for pure elastic solids and
  :func:`integrate_coupled_explicit_rk4` for general coupled fluid-solid and
  field-aware acoustic problems) against a minimal backend protocol (sparse
  mat-vec, fused-free axpy updates, host transfer).
* **Stacked operator.** The state ``z = [u; v]`` is advanced with a single
  sparse product ``[K | C] @ z`` per stage instead of two.
* **Mass-normalized coupled operators.** For fluid-solid problems, every field
  block is symmetrically normalized by ``M_L^{-1/2}`` in float64 before optional
  float32 conversion, eliminating tiny acoustic SI mass underflow.
* **Device-resident telemetry.** Sensor samples (decimated to the configured
  sample rate) and consistent fluid energies are written into bounded on-device
  ring buffers and flushed to host memory in large chunks.
* **Lazy imports.** CuPy is only imported when a CUDA backend is selected.
"""

from __future__ import annotations

import contextlib
import time as pytime
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp

if TYPE_CHECKING:
    from wavesimfem.device import DeviceInfo
    from wavesimfem.sparse_ops import SparseWaveOperators
    from wavesimfem.storage import HistoryStore

CsrLike = sp.spmatrix | sp.sparray | tuple[np.ndarray, np.ndarray, np.ndarray]
SnapshotCallback = Callable[[int, float, np.ndarray], None]

DEFAULT_HISTORY_CHUNK_BYTES = 64 * 1024**2
_RK4_STAGES = ((0.0, 1.0), (0.5, 2.0), (0.5, 2.0), (1.0, 1.0))


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
class _NumpyLikeBackend:
    """Backend for array libraries following the NumPy ufunc API (NumPy, CuPy)."""

    name = "scipy"
    needs_scratch = True

    def __init__(self, dtype: np.dtype) -> None:
        self.dtype = np.dtype(dtype)
        self.xp: Any = np

    # -- lifecycle -----------------------------------------------------------
    def context(self) -> contextlib.AbstractContextManager[Any]:
        # Divergence is reported by the periodic finite check, not per-op warnings.
        return np.errstate(over="ignore", invalid="ignore")

    def synchronize(self) -> None:
        return None

    # -- data movement -------------------------------------------------------
    def from_host(self, array: np.ndarray) -> Any:
        return self.xp.asarray(np.ascontiguousarray(array, dtype=self.dtype))

    def csr(self, matrix: sp.csr_matrix) -> Any:
        return matrix.astype(self.dtype, copy=False)

    def zeros(self, shape: int | tuple[int, ...]) -> Any:
        return self.xp.zeros(shape, dtype=self.dtype)

    def to_host(self, array: Any) -> np.ndarray:
        return np.array(array, copy=True)

    # -- arithmetic ----------------------------------------------------------
    def spmv(self, matrix: Any, vector: Any) -> Any:
        return matrix @ vector

    def axpy(self, out: Any, x: Any, a: float, y: Any) -> None:
        """``out = x + a*y`` (``out`` must not alias ``x`` or ``y``)."""
        self.xp.multiply(y, self.dtype.type(a), out=out)
        self.xp.add(out, x, out=out)

    def add_scaled(self, acc: Any, a: float, y: Any, scratch: Any) -> None:
        """``acc += a*y`` using ``scratch`` (same shape) as workspace."""
        self.xp.multiply(y, self.dtype.type(a), out=scratch)
        self.xp.add(acc, scratch, out=acc)

    def add_inplace(self, acc: Any, y: Any) -> None:
        """``acc += y`` in place without workspace."""
        self.xp.add(acc, y, out=acc)

    def force_balance(self, out: Any, f: float, load: Any, r: Any, inv_mass: Any) -> None:
        """``out = (f*load - r) * inv_mass``."""
        if f == 0.0:
            self.xp.negative(r, out=out)
        else:
            self.xp.multiply(load, self.dtype.type(f), out=out)
            self.xp.subtract(out, r, out=out)
        self.xp.multiply(out, inv_mass, out=out)

    def all_finite(self, array: Any) -> bool:
        return bool(self.xp.isfinite(array).all())


class _CupyBackend(_NumpyLikeBackend):
    name = "cupy"
    needs_scratch = False

    def __init__(self, dtype: np.dtype, device_id: int = 0) -> None:
        super().__init__(dtype)
        from wavesimfem.device import ensure_cuda_dll_directories

        ensure_cuda_dll_directories()
        import cupy as cp
        import cupyx.scipy.sparse as cpsp

        self.xp = cp
        self._cpsp = cpsp
        self.device_id = device_id
        c_type = "float32" if self.dtype == np.dtype(np.float32) else "float64"
        self._axpy_kernel = cp.ElementwiseKernel(
            f"{c_type} x, {c_type} a, {c_type} y",
            f"{c_type} out",
            "out = x + a * y",
            f"wavesim_axpy_{c_type}",
        )
        self._add_scaled_kernel = cp.ElementwiseKernel(
            f"{c_type} a, {c_type} y",
            f"{c_type} acc",
            "acc += a * y",
            f"wavesim_add_scaled_{c_type}",
        )
        self._force_balance_kernel = cp.ElementwiseKernel(
            f"{c_type} f, {c_type} load, {c_type} r, {c_type} inv_mass",
            f"{c_type} out",
            "out = (f * load - r) * inv_mass",
            f"wavesim_force_balance_{c_type}",
        )
        self._force_balance_zero_kernel = cp.ElementwiseKernel(
            f"{c_type} r, {c_type} inv_mass",
            f"{c_type} out",
            "out = -r * inv_mass",
            f"wavesim_force_balance_zero_{c_type}",
        )

    def context(self) -> contextlib.AbstractContextManager[Any]:
        return self.xp.cuda.Device(self.device_id)

    def synchronize(self) -> None:
        self.xp.cuda.get_current_stream().synchronize()

    def csr(self, matrix: sp.csr_matrix) -> Any:
        return self._cpsp.csr_matrix(matrix.astype(self.dtype, copy=False))

    def to_host(self, array: Any) -> np.ndarray:
        return self.xp.asnumpy(array)

    def axpy(self, out: Any, x: Any, a: float, y: Any) -> None:
        self._axpy_kernel(x, self.dtype.type(a), y, out)

    def add_scaled(self, acc: Any, a: float, y: Any, scratch: Any = None) -> None:
        self._add_scaled_kernel(self.dtype.type(a), y, acc)

    def force_balance(self, out: Any, f: float, load: Any, r: Any, inv_mass: Any) -> None:
        if f == 0.0:
            self._force_balance_zero_kernel(r, inv_mass, out)
        else:
            self._force_balance_kernel(self.dtype.type(f), load, r, inv_mass, out)


def resolve_precision(precision: str) -> np.dtype:
    """Map ``'double'``/``'single'`` to a NumPy dtype."""
    p = str(precision).lower()
    if p not in ("double", "single"):
        raise ValueError(f"precision must be 'double' or 'single', got '{precision}'")
    return np.dtype(np.float32 if p == "single" else np.float64)


def make_backend(
    device_info: DeviceInfo,
    precision: str = "double",
    log_func: Callable[[str], None] | None = None,
) -> _NumpyLikeBackend:
    """Instantiate the array backend for a resolved device."""
    dtype = resolve_precision(precision)
    if device_info.backend == "cupy":
        dev_id = int(device_info.device.split(":")[1]) if ":" in device_info.device else 0
        return _CupyBackend(dtype, dev_id)
    if device_info.backend == "scipy":
        return _NumpyLikeBackend(dtype)
    raise ValueError(f"Unknown backend '{device_info.backend}'")


# ---------------------------------------------------------------------------
# Pure Elastic Explicit CSR RK4 Integrator
# ---------------------------------------------------------------------------
def _as_csr(matrix: CsrLike, n_cols: int, *, n_rows: int | None = None) -> sp.csr_matrix:
    if isinstance(matrix, tuple):
        indptr, indices, data = matrix
        for name, values in (("indptr", indptr), ("indices", indices)):
            values = np.asarray(values)
            if values.ndim != 1 or values.dtype.kind not in "iu":
                raise ValueError(f"CSR {name} must be a one-dimensional integer array")
        inferred_rows = len(indptr) - 1 if n_rows is None else n_rows
        if inferred_rows < 0:
            raise ValueError("CSR indptr must contain at least one element")
        matrix = sp.csr_matrix((data, indices, indptr), shape=(inferred_rows, n_cols))
    else:
        matrix = sp.csr_matrix(matrix, copy=True)
    matrix.check_format(full_check=True)
    if np.iscomplexobj(matrix.data) or not np.isfinite(matrix.data).all():
        raise ValueError("CSR coefficients must be real and finite")
    return matrix


def _integer_parameter(value: int, name: str, minimum: int) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class ExplicitRK4Result:
    """Output of :func:`integrate_explicit_rk4`."""

    times: np.ndarray
    sensor_data_x: np.ndarray
    sensor_data_y: np.ndarray
    loop_seconds: float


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
    if isinstance(dt, (bool, np.bool_)) or not np.isscalar(dt) or not (np.isfinite(dt) and dt > 0):
        raise ValueError("dt must be finite and positive")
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
        chunk_rows = int(min(n_samples - 1 or 1, max(1, history_chunk_bytes // sample_bytes)))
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
            if (snapshot_callback is not None or vtk_writer is not None) and (
                completed % save_every == 0 or completed == n_steps
            ):
                if snapshot_callback is not None:
                    snapshot_callback(completed, completed * dt, backend.to_host(u))
                emit_vtk(completed, completed * dt)

            if (step + 1) % check_every == 0 or step + 1 == n_steps:
                if not backend.all_finite(z):
                    raise FloatingPointError(
                        f"Non-finite state at step {step + 1}/{n_steps} (t = {t + dt:.3e} s); "
                        "reduce dt/CFL or check material and damping parameters."
                    )
                if report_interval > 0:
                    elapsed = pytime.perf_counter() - t_loop
                    rate = (step + 1) / max(elapsed, 1e-12)
                    log(
                        f"  [{100.0 * (step + 1) / n_steps:5.1f}%]  step {step + 1}/{n_steps} | "
                        f"{rate:8.1f} steps/s | elapsed {elapsed:6.1f} s | "
                        f"ETA {(n_steps - step - 1) / rate:6.1f} s"
                    )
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


# ---------------------------------------------------------------------------
# Coupled / Field-Aware Explicit CSR RK4 Integrator (Pure SciPy / CuPy)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CoupledExplicitRK4Result:
    """Output of :func:`integrate_coupled_explicit_rk4`."""

    times: np.ndarray
    histories: list[np.ndarray]
    fluid_energy: np.ndarray
    loop_seconds: float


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
    if isinstance(dt, (bool, np.bool_)) or not np.isscalar(dt) or not (np.isfinite(dt) and dt > 0):
        raise ValueError("dt must be finite and positive")

    m = ops.model
    ns, np_ = ops.n_solid_dofs, ops.n_fluid_dofs
    if ns > 0 and (not np.isfinite(ops.M_s_lump).all() or np.any(np.asarray(ops.M_s_lump) <= 0.0)):
        raise ValueError("M_s_lump must be finite and strictly positive")
    if np_ > 0 and (not np.isfinite(ops.M_p_lump).all() or np.any(np.asarray(ops.M_p_lump) <= 0.0)):
        raise ValueError("M_p_lump must be finite and strictly positive")
    n_total = 2 * ns + 2 * np_
    n_samples = n_steps // sample_every + 1
    times = np.arange(n_samples, dtype=np.float64) * (sample_every * dt)
    ncomp = 1 if m.observable == "pressure" else 2
    n_sensors = len(m.sensor_x)
    alloc = history_store.zeros if history_store is not None else np.zeros
    histories = [alloc((n_samples, n_sensors), dtype=backend.dtype) for _ in range(ncomp)]
    fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

    src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
        m.cfg, dt, n_steps, field_layout=True, n_stages=4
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
        # Interleave S_pvel_x and S_pvel_y rows -> (2 * n_sensors, np_)
        assert ops.S_pvel_x is not None and ops.S_pvel_y is not None
        sx = (ops.S_pvel_x @ sp.diags(inv_sqrt_mp, shape=(np_, np_))).tocoo()
        sy = (ops.S_pvel_y @ sp.diags(inv_sqrt_mp, shape=(np_, np_))).tocoo()
        s_host = sp.coo_matrix(
            (
                np.concatenate([sx.data, sy.data]),
                (np.concatenate([2 * sx.row, 2 * sy.row + 1]), np.concatenate([sx.col, sy.col])),
            ),
            shape=(2 * n_sensors, np_),
        ).tocsr()
        if ops.sens_pres_grad_x is not None and ops.sens_pres_grad_y is not None:
            s_pres_h = np.empty(2 * n_sensors, dtype=np.float64)
            s_pres_h[0::2] = ops.sens_pres_grad_x
            s_pres_h[1::2] = ops.sens_pres_grad_y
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
            dev_m = backend.csr(mat)
            if dev_m.nnz > 0 and not backend.all_finite(dev_m.data):
                raise ValueError("Operator exceeds the requested floating-point precision")
            return dev_m

        def _upload_vec(vec: np.ndarray | None) -> Any:
            if vec is None:
                return None
            dev_v = backend.from_host(vec)
            if not backend.all_finite(dev_v):
                raise ValueError("Vector exceeds the requested floating-point precision")
            return dev_v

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
        chunk_rows = int(min(max(1, n_samples - 1), max(1, history_chunk_bytes // sample_bytes)))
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
                    histories[0][write_cursor:end] = vals[:, 0::2]
                    histories[1][write_cursor:end] = vals[:, 1::2]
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
                        histories[0][0] = vh[0::2]
                        histories[1][0] = vh[1::2]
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
            u1_h = u2_h = v1_h = v2_h = p_h = None
            if ns > 0:
                u_ph = backend.to_host(z[:ns]).astype(np.float64, copy=False) * inv_sqrt_ms
                v_ph = backend.to_host(z[ns : 2 * ns]).astype(np.float64, copy=False) * inv_sqrt_ms
                if is_unstruct:
                    u_full = np.zeros(m.n_solid_all_dofs, dtype=np.float64)
                    v_full = np.zeros(m.n_solid_all_dofs, dtype=np.float64)
                    u_full[m.free_s_idx] = u_ph
                    v_full[m.free_s_idx] = v_ph
                    u1_h, u2_h = u_full[0::2], u_full[1::2]
                    v1_h, v2_h = v_full[0::2], v_full[1::2]
                else:
                    u1_h = u_ph[0::2].reshape(m.Ny_s, m.Nx)
                    u2_h = u_ph[1::2].reshape(m.Ny_s, m.Nx)
                    v1_h = v_ph[0::2].reshape(m.Ny_s, m.Nx)
                    v2_h = v_ph[1::2].reshape(m.Ny_s, m.Nx)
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
                p_h = p_full if is_unstruct else p_full.reshape(m.Ny_f, m.Nx)
            vtk_writer.write_step(
                step_idx, step_idx * dt, u1=u1_h, u2=u2_h, v1=v1_h, v2=v2_h, p=p_h
            )

        # Initial t = 0 recording
        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
        _record_sample(g0, I0, into_row0=True)
        _emit_vtk(0, g0)

        check_every = report_interval if report_interval > 0 else max(1, n_steps // 10)
        log = log_func or (lambda _msg: None)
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
            if vtk_writer is not None and (step % save_every == 0 or step == n_steps):
                _emit_vtk(step, gk)
            if step % check_every == 0 or step == n_steps:
                if not backend.all_finite(z) or (
                    p_int is not None and not backend.all_finite(p_int)
                ):
                    raise FloatingPointError(
                        f"Non-finite coupled CSR state at step {step}/{n_steps}"
                    )
                if report_interval > 0 and step % check_every == 0:
                    elapsed = pytime.perf_counter() - t_loop
                    eta = elapsed / step * (n_steps - step)
                    log(
                        f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps}  "
                        f"elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                    )
        _flush()
        backend.synchronize()
        loop_seconds = pytime.perf_counter() - t_loop

    return CoupledExplicitRK4Result(
        times=times,
        histories=histories,
        fluid_energy=fluid_energy,
        loop_seconds=loop_seconds,
    )
