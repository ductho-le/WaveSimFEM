"""Tests for device selection, the sparse sensor operator, and the array RK4 engine."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from wavesimfem.device import (
    CPU_DEVICE,
    DeviceInfo,
    DeviceUnavailableError,
    detect_available_devices,
    normalize_device_request,
    select_device,
)
from wavesimfem.numerics import rk4_step
from wavesimfem.solvers_gpu import (
    integrate_explicit_rk4,
    make_backend,
    solve_explicit_rk4_device,
)


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------
def test_device_detection_and_selection():
    devices = detect_available_devices()
    assert any(d.backend == "scipy" and d.device == "cpu" for d in devices)

    dev_auto = select_device("auto")
    assert isinstance(dev_auto, DeviceInfo)
    assert dev_auto.summary()

    dev_cpu = select_device("cpu")
    assert dev_cpu.device == "cpu"
    assert not dev_cpu.is_gpu


@pytest.mark.parametrize("bad", ["non_existent_device_xyz", "gpu", "cuda:x", "", 3])
def test_invalid_device_request_raises(bad):
    with pytest.raises(ValueError, match="Invalid device"):
        select_device(bad)


@pytest.mark.parametrize(
    "raw,expected",
    [("AUTO", "auto"), (" cpu ", "cpu"), ("cuda", "cuda:0"), ("cuda:1", "cuda:1")],
)
def test_normalize_device_request(raw, expected):
    assert normalize_device_request(raw) == expected


def test_explicit_unavailable_gpu_request_raises(monkeypatch):
    import wavesimfem.device as device_mod

    monkeypatch.setattr(device_mod, "detect_available_devices", lambda: [CPU_DEVICE])
    with pytest.raises(DeviceUnavailableError):
        device_mod.select_device("cuda:0")
    assert device_mod.select_device("auto").device == "cpu"


# ---------------------------------------------------------------------------
# Sparse structured sensor interpolation operator
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("degree", [1, 2])
def test_sensor_interpolation_matrix_exactness(degree):
    """Structured sparse sensor operator reproduces Q1/Q2 polynomials exactly."""
    from wavesimfem.config import parse_and_resolve_config
    from wavesimfem.matrix_free import build_matrix_free_model
    from wavesimfem.sparse_ops import assemble_sparse_operators

    cfg = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-6},
            "geometry": {"sensing_length": 0.8, "absorb_length": 0.1},
            "structure": {
                "mode": "1_layer",
                "single_layer": {"thickness": 1.0, "rho": 2700.0, "E": 70e9, "nu": 0.33},
            },
            "excitation": {"f_center": 100.0, "source_x": 0.2},
            "mesh": {"nx": 6, "ny_per_region": [6], "degree": degree, "max_frequency": 200.0},
            "sensors": {
                "n_sensors": 5,
                "sensor_offset": 0.05,
                "sensor_pitch": 0.137,
                "sensor_y": 0.43,
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)
    assert ops.S_disp is not None
    assert ops.S_disp.shape == (2 * len(model.sensor_x), ops.n_solid_dofs)

    xx, yy = np.meshgrid(ops.x_coords, ops.y_solid)
    u = np.empty(ops.n_solid_dofs, dtype=np.float64)
    if degree == 1:
        u[0::2] = (1.5 * xx - 0.7 * yy + 0.3 * xx * yy).ravel()
        u[1::2] = (-0.4 * xx + 2.1 * yy + 0.2).ravel()
        exp_x = 1.5 * model.sensor_x - 0.7 * model.sensor_y + 0.3 * model.sensor_x * model.sensor_y
        exp_y = -0.4 * model.sensor_x + 2.1 * model.sensor_y + 0.2
    else:
        u[0::2] = (xx**2 + 2.0 * yy - 0.5 * xx * yy).ravel()
        u[1::2] = (xx - yy**2 + 0.3 * xx**2 * yy).ravel()
        exp_x = model.sensor_x**2 + 2.0 * model.sensor_y - 0.5 * model.sensor_x * model.sensor_y
        exp_y = model.sensor_x - model.sensor_y**2 + 0.3 * model.sensor_x**2 * model.sensor_y

    sampled = ops.S_disp @ u
    np.testing.assert_allclose(sampled[0::2], exp_x, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(sampled[1::2], exp_y, atol=1e-13, rtol=1e-13)


# ---------------------------------------------------------------------------
# RK4 engine
# ---------------------------------------------------------------------------
def _random_damped_system(n: int = 24, seed: int = 0):
    rng = np.random.default_rng(seed)
    lap = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")
    K = (lap * 4.0e2).tocsr()
    C = sp.diags(rng.uniform(0.0, 0.5, n), format="csr")
    inv_mass = rng.uniform(0.5, 2.0, n)
    load = np.zeros(n)
    load[n // 3] = 1.0
    S = sp.csr_matrix(sp.eye(n, format="csr")[:6])  # 3 sensors: rows (x, y) pairs
    return K, C, inv_mass, load, S


def _source(t: float) -> float:
    return float(np.sin(40.0 * t) * np.exp(-((t - 0.05) ** 2) / 1e-3))


def _reference_rk4(K, C, inv_mass, load, S, dt, n_steps):
    n = len(inv_mass)
    u, v = np.zeros(n), np.zeros(n)
    hist = [S @ u]
    for i in range(n_steps):
        u, v = rk4_step(
            u, v, i * dt, dt, lambda uu, vv, t: inv_mass * (_source(t) * load - K @ uu - C @ vv)
        )
        hist.append(S @ u)
    return np.asarray(hist)


@pytest.mark.parametrize("chunk_bytes", [64 * 1024**2, 3 * 6 * 8 + 1])
def test_engine_matches_reference_rk4(chunk_bytes):
    """Array engine reproduces numerics.rk4_step (incl. a tiny sensor ring buffer)."""
    K, C, inv_mass, load, S = _random_damped_system()
    dt, n_steps = 2e-3, 157
    ref = _reference_rk4(K, C, inv_mass, load, S, dt, n_steps)

    result = integrate_explicit_rk4(
        K,
        C,
        inv_mass,
        load,
        S,
        dt=dt,
        n_steps=n_steps,
        source=_source,
        backend=make_backend(CPU_DEVICE, "double"),
        history_chunk_bytes=chunk_bytes,
    )
    assert result.times.shape == (n_steps + 1,)
    assert result.times[-1] == pytest.approx(n_steps * dt)
    np.testing.assert_allclose(result.sensor_data_x, ref[:, 0::2], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(result.sensor_data_y, ref[:, 1::2], rtol=1e-12, atol=1e-15)
    assert np.abs(ref).max() > 0


@pytest.mark.parametrize("n_steps,save_every", [(20, 5), (22, 5), (3, 5), (1, 1)])
def test_engine_single_precision_and_snapshots(n_steps, save_every):
    K, C, inv_mass, load, S = _random_damped_system()
    snaps = []
    result = integrate_explicit_rk4(
        K,
        C,
        inv_mass,
        load,
        S,
        dt=2e-3,
        n_steps=n_steps,
        source=_source,
        backend=make_backend(CPU_DEVICE, "single"),
        save_every=save_every,
        snapshot_callback=lambda step, t, u: snaps.append((step, t, u.copy())),
    )
    assert result.sensor_data_x.dtype == np.float32
    expected_steps = sorted({0, n_steps, *range(save_every, n_steps + 1, save_every)})
    assert [s for s, _, _ in snaps] == expected_steps
    np.testing.assert_allclose([t for _, t, _ in snaps], np.array(expected_steps) * 2e-3)
    np.testing.assert_array_equal(snaps[0][2], 0)
    for step, _, state in snaps:
        observed = S @ state
        np.testing.assert_allclose(observed[0::2], result.sensor_data_x[step], atol=1e-7)
        np.testing.assert_allclose(observed[1::2], result.sensor_data_y[step], atol=1e-7)


def test_engine_detects_instability():
    K, C, inv_mass, load, S = _random_damped_system()
    with pytest.raises(FloatingPointError, match="Non-finite"):
        integrate_explicit_rk4(
            K,
            C,
            inv_mass,
            load,
            S,
            dt=1.0,  # far beyond the RK4 stability limit
            n_steps=400,
            source=lambda t: 1.0,
            backend=make_backend(CPU_DEVICE, "double"),
        )


@pytest.mark.parametrize("bad", [dict(n_steps=0), dict(dt=0.0), dict(dt=float("nan"))])
def test_engine_rejects_invalid_step_parameters(bad):
    K, C, inv_mass, load, S = _random_damped_system()
    kwargs = dict(dt=1e-3, n_steps=5) | bad
    with pytest.raises(ValueError, match="must be"):
        integrate_explicit_rk4(
            K,
            C,
            inv_mass,
            load,
            S,
            source=_source,
            backend=make_backend(CPU_DEVICE),
            **kwargs,
        )


def test_engine_rejects_inconsistent_shapes():
    K, C, inv_mass, load, S = _random_damped_system()
    with pytest.raises(ValueError, match="Inconsistent"):
        integrate_explicit_rk4(
            K,
            C,
            inv_mass[:-1],
            load,
            S,
            dt=1e-3,
            n_steps=2,
            source=_source,
            backend=make_backend(CPU_DEVICE),
        )


def test_legacy_device_wrapper_and_tuple_csr():
    K, C, inv_mass, load, S = _random_damped_system()
    dt, n_steps = 2e-3, 10
    ref = _reference_rk4(K, C, inv_mass, load, S, dt, n_steps)
    times, sx, sy = solve_explicit_rk4_device(
        K_csr=(K.indptr, K.indices, K.data),
        C_csr=(C.indptr, C.indices, C.data),
        M_inv_np=inv_mass,
        f_spatial_np=load,
        sensor_mat_csr=(S.indptr, S.indices, S.data),
        dt=dt,
        Nsteps=n_steps,
        source_func=_source,
        device_info=CPU_DEVICE,
    )
    assert times.shape == (11,) and sx.shape == (11, 3) and sy.shape == (11, 3)
    np.testing.assert_allclose(sx, ref[:, 0::2], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(sy, ref[:, 1::2], rtol=1e-12, atol=1e-14)


@pytest.mark.gpu
@pytest.mark.parametrize("precision,rtol,atol", [("double", 1e-10, 1e-14), ("single", 1e-4, 1e-6)])
def test_cupy_backend_matches_reference(precision, rtol, atol):
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no CUDA device")
    K, C, inv_mass, load, S = _random_damped_system()
    dt, n_steps = 2e-3, 50
    ref = _reference_rk4(K, C, inv_mass, load, S, dt, n_steps)
    gpu = DeviceInfo(backend="cupy", device="cuda:0", name="CUDA")
    result = integrate_explicit_rk4(
        K,
        C,
        inv_mass,
        load,
        S,
        dt=dt,
        n_steps=n_steps,
        source=_source,
        backend=make_backend(gpu, precision),
    )
    np.testing.assert_allclose(result.sensor_data_x, ref[:, 0::2], rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    "case", ["stiffness_overflow", "inv_mass_overflow", "inv_mass_underflow", "load_overflow"]
)
def test_engine_rejects_single_precision_overflow_and_underflow(case):
    K, C, inv_mass, load, S = _random_damped_system()
    if case == "stiffness_overflow":
        K = K * 1e40
    elif case == "inv_mass_overflow":
        inv_mass = inv_mass * 1e40
    elif case == "inv_mass_underflow":
        inv_mass = inv_mass * 1e-46
    elif case == "load_overflow":
        load = load * 1e40
    callbacks_seen: list[int] = []
    with pytest.raises(ValueError, match="precision"):
        integrate_explicit_rk4(
            K,
            C,
            inv_mass,
            load,
            S,
            dt=2e-3,
            n_steps=2,
            source=_source,
            backend=make_backend(CPU_DEVICE, "single"),
            history_callback=lambda times, _values: callbacks_seen.append(len(times)),
        )
    assert callbacks_seen == []


@pytest.mark.parametrize("precision,expected_c", [("single", "float32"), ("double", "float64")])
def test_cupy_backend_fused_kernels_and_precision_preservation(monkeypatch, precision, expected_c):
    import contextlib
    import sys
    import types

    from wavesimfem.solvers_gpu import _CupyBackend, resolve_precision

    created_kernels: dict[str, tuple[str, str, str]] = {}
    calls: list[str] = []

    class FakeElementwiseKernel:
        def __init__(self, in_params: str, out_params: str, operation: str, name: str) -> None:
            created_kernels[name] = (in_params, out_params, operation)
            self.name = name

        def __call__(self, *args) -> None:
            calls.append(self.name)
            if self.name.startswith("wavesim_axpy_"):
                x, a, y, out = args
                assert a.dtype == x.dtype
                np.add(x, a * y, out=out)
            elif self.name.startswith("wavesim_add_scaled_"):
                a, y, acc = args
                assert a.dtype == acc.dtype
                acc += a * y
            elif self.name.startswith("wavesim_force_balance_zero_"):
                r, inv_mass, out = args
                np.multiply(-r, inv_mass, out=out)
            elif self.name.startswith("wavesim_force_balance_"):
                f, load, r, inv_mass, out = args
                assert f.dtype == out.dtype
                np.multiply(f * load - r, inv_mass, out=out)

    fake_cp = types.ModuleType("cupy")
    fake_cp.ElementwiseKernel = FakeElementwiseKernel
    fake_cp.asarray = np.asarray
    fake_cp.asnumpy = lambda arr: np.array(arr, copy=True)
    fake_cp.zeros = np.zeros
    fake_cp.add = np.add
    fake_cp.isfinite = np.isfinite
    fake_cp.cuda = types.SimpleNamespace(
        Device=lambda _id: contextlib.nullcontext(),
        get_current_stream=lambda: types.SimpleNamespace(synchronize=lambda: None),
    )
    fake_cpsp = types.ModuleType("cupyx.scipy.sparse")
    fake_cpsp.csr_matrix = sp.csr_matrix
    fake_cupyx = types.ModuleType("cupyx")
    fake_cupyx_scipy = types.ModuleType("cupyx.scipy")
    monkeypatch.setitem(sys.modules, "cupy", fake_cp)
    monkeypatch.setitem(sys.modules, "cupyx", fake_cupyx)
    monkeypatch.setitem(sys.modules, "cupyx.scipy", fake_cupyx_scipy)
    monkeypatch.setitem(sys.modules, "cupyx.scipy.sparse", fake_cpsp)

    dtype = resolve_precision(precision)
    backend = _CupyBackend(dtype, device_id=0)
    assert set(created_kernels) == {
        f"wavesim_axpy_{expected_c}",
        f"wavesim_add_scaled_{expected_c}",
        f"wavesim_force_balance_{expected_c}",
        f"wavesim_force_balance_zero_{expected_c}",
    }
    x = backend.from_host(np.array([1.0, 2.0, 3.0]))
    y = backend.from_host(np.array([4.0, 5.0, 6.0]))
    out = backend.zeros(3)
    backend.axpy(out, x, 2.5, y)
    assert out.dtype == dtype
    np.testing.assert_allclose(out, [11.0, 14.5, 18.0], rtol=1e-6)
    backend.add_scaled(out, 0.5, x, backend.zeros(3))
    np.testing.assert_allclose(out, [11.5, 15.5, 19.5], rtol=1e-6)
    backend.force_balance(out, 0.0, x, y, backend.from_host(np.array([2.0, 2.0, 2.0])))
    assert calls[-1] == f"wavesim_force_balance_zero_{expected_c}"
    np.testing.assert_allclose(out, [-8.0, -10.0, -12.0], rtol=1e-6)
    backend.force_balance(out, 3.0, x, y, backend.from_host(np.array([0.5, 0.5, 0.5])))
    assert calls[-1] == f"wavesim_force_balance_{expected_c}"
    np.testing.assert_allclose(out, [-0.5, 0.5, 1.5], rtol=1e-6)
    assert backend.needs_scratch is False


def test_ensure_cuda_dll_directories_thread_safe(monkeypatch, tmp_path):
    """FAULT-F004: concurrent ensure_cuda_dll_directories calls serialize registration safely."""
    import concurrent.futures
    import importlib.util
    import os
    import sys
    import types

    import wavesimfem.device as device_mod

    bin_dir = tmp_path / "cuda_nvrtc" / "bin"
    bin_dir.mkdir(parents=True)
    added: list[str] = []
    path_holder = {"val": ""}

    fake_k32 = types.SimpleNamespace(
        SetEnvironmentVariableW=lambda name, val: (
            path_holder.__setitem__("val", val) if name == "PATH" else None
        )
    )
    fake_windll = types.SimpleNamespace(kernel32=fake_k32)

    monkeypatch.setattr(device_mod, "_CUDA_DLL_DIRS", None)
    monkeypatch.setattr(device_mod, "_CUDA_DLL_DIR_HANDLES", [])
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "add_dll_directory", lambda p: added.append(p) or p, raising=False)
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: (
            types.SimpleNamespace(submodule_search_locations=[str(tmp_path)])
            if name == "nvidia"
            else None
        ),
    )
    monkeypatch.setattr(device_mod, "_get_win32_path", lambda: path_holder["val"])
    monkeypatch.setattr(device_mod.ctypes, "windll", fake_windll, raising=False)
    monkeypatch.setenv("PATH", "")

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(device_mod.ensure_cuda_dll_directories) for _ in range(16)]
        for fut in futs:
            fut.result()

    assert len(added) == 1
    assert str(bin_dir.resolve()) in path_holder["val"]


def test_csr_rk4_vtk_rejects_nonfinite_before_write_step():
    """FAULT-F002: integrate_explicit_rk4 raises NonFiniteStateError before writing NaN VTK."""
    from wavesimfem.errors import NonFiniteStateError

    K, C, inv_mass, load, S = _random_damped_system(n=24)
    written: list[tuple[int, bool]] = []

    class _SpyVTK:
        def write_step(self, step_idx: int, _t: float, **fields) -> None:
            all_ok = all(np.isfinite(v).all() for v in fields.values() if v is not None)
            written.append((step_idx, all_ok))

    with pytest.raises(NonFiniteStateError):
        integrate_explicit_rk4(
            K,
            C,
            inv_mass,
            load,
            S,
            dt=1.0,
            n_steps=400,
            source=lambda _t: 1.0,
            backend=make_backend(CPU_DEVICE, "double"),
            save_every=1,
            vtk_writer=_SpyVTK(),
            solid_grid_shape=(3, 4),
        )
    assert written, "Expected initial finite step 0 snapshot"
    assert all(ok for _, ok in written), "Non-finite state leaked to VTK writer!"


def test_capture_cuda_graph_node_cap_records_fallback():
    """GPU-F002: capture_cuda_graph records a fallback entry when est_nodes > max_nodes."""
    from wavesimfem.gpu.graphs import capture_cuda_graph

    fallbacks: list[str] = []
    graph = capture_cuda_graph(
        lambda: None,
        est_nodes=5000,
        max_nodes=4096,
        warn_prefix="CSR CUDA Graph capture",
        warn_on_node_cap=True,
        fallbacks=fallbacks,
    )
    assert graph is None
    assert len(fallbacks) == 1
    assert "5000 nodes > 4096" in fallbacks[0]


@pytest.mark.gpu
def test_csr_rkl2_gpu_quiet_sync_node_cap_and_tail_vtk(monkeypatch):
    """GPU-F001/F002/F003: CSR RKL2 GPU advances next_report quietly, logs node-cap fallback, emits tail VTK."""
    from wavesimfem.config import parse_and_resolve_config
    from wavesimfem.device import is_cupy_available
    from wavesimfem.gpu import csr_rkl2
    from wavesimfem.gpu.csr_rkl2 import integrate_coupled_rkl2_split
    from wavesimfem.solvers import build_problem
    from wavesimfem.sparse_ops import assemble_sparse_operators

    if not is_cupy_available():
        pytest.skip("CUDA device not available")

    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 2, "sensing_length": 0.012, "absorb_length": 0.002},
            "structure": {
                "mode": "N_layers",
                "layers": [
                    {
                        "name": "water",
                        "thickness": 0.003,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                    {
                        "name": "plate",
                        "thickness": 0.002,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                ],
            },
            "mesh": {"degree": 1, "quadrature": "gll", "nx": 6, "ny_per_region": [2, 2]},
            "excitation": {"source_kind": "traction", "f_center": 400.0e3, "source_x": 0.006},
            "sensors": {
                "observable": "pressure",
                "region": "water",
                "n_sensors": 2,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
                "sensor_y": 0.0015,
            },
            "absorbing_boundaries": {"alpha": 2.0e5, "beta": 0.0},
            "solver": {
                "type": "explicit",
                "integrator": "rkl2_split",
                "CFL": 0.5,
                "duration": 2e-7,
            },
            "postprocess": {"run_postprocess": False},
            "output": {"quick_plot": False},
        }
    )
    ops = assemble_sparse_operators(build_problem(cfg))
    gpu = select_device("cuda:0", log_func=None)
    bk = make_backend(gpu, "double")

    # 1. GPU-F001: quiet mode (report_interval=0) checks finiteness at ~10% intervals, not every iteration
    calls = [0]
    orig_check = csr_rkl2.check_arrays_finite_gpu

    def _spy_check(*a, **kw):
        calls[0] += 1
        return orig_check(*a, **kw)

    monkeypatch.setattr(csr_rkl2, "check_arrays_finite_gpu", _spy_check)
    integrate_coupled_rkl2_split(
        ops,
        dt=1.0e-8,
        n_steps=40,
        s_solid=3,
        s_fluid=3,
        backend=bk,
        sample_every=2,
        report_interval=0,
        cuda_graphs=True,
    )
    quiet_checks = calls[0]
    calls[0] = 0
    integrate_coupled_rkl2_split(
        ops,
        dt=1.0e-8,
        n_steps=40,
        s_solid=3,
        s_fluid=3,
        backend=bk,
        sample_every=2,
        report_interval=4,
        log_func=lambda _m: None,
        cuda_graphs=True,
    )
    logged_checks = calls[0]
    assert quiet_checks == logged_checks

    # 2. GPU-F002: oversized sample_every exceeding 4096 nodes records fallback metadata
    res_cap = integrate_coupled_rkl2_split(
        ops,
        dt=1.0e-8,
        n_steps=200,
        s_solid=3,
        s_fluid=3,
        backend=bk,
        sample_every=200,
        cuda_graphs=True,
    )
    assert res_cap.used_cuda_graphs is False
    assert any("4096" in msg for msg in res_cap.fallbacks)

    # 3. GPU-F003: tail loop (n_steps=11, sample_every=4 -> tail steps 9,10,11) emits intermediate VTK
    vtk_steps: list[int] = []

    class _RecordVTK:
        def write_step(self, step_idx: int, _t: float, **fields) -> None:
            assert all(np.isfinite(v).all() for v in fields.values() if v is not None)
            vtk_steps.append(step_idx)

    integrate_coupled_rkl2_split(
        ops,
        dt=1.0e-8,
        n_steps=11,
        s_solid=3,
        s_fluid=3,
        backend=bk,
        sample_every=4,
        save_every=2,
        vtk_writer=_RecordVTK(),
        cuda_graphs=True,
    )
    assert vtk_steps == [0, 2, 4, 6, 8, 10, 11]


def _fp32_overflow_csr_ops():
    from wavesimfem.config import parse_and_resolve_config
    from wavesimfem.matrix_free.model import build_matrix_free_model
    from wavesimfem.sparse_ops import assemble_sparse_operators

    cfg = parse_and_resolve_config(
        custom_cfg={
            "solver": {
                "type": "explicit",
                "device": "cpu",
                "precision": "single",
                "CFL": 0.5,
                "duration": 2e-7,
            },
            "geometry": {"sensing_length": 0.01, "absorb_length": 0.002},
            "mesh": {"degree": 1, "nx": 4, "ny_per_region": [2]},
            "structure": {
                "mode": "N_layers",
                "layers": [
                    {
                        "name": "plate",
                        "thickness": 0.002,
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                    }
                ],
            },
            "excitation": {
                "f_center": 500e3,
                "source_kind": "traction",
                "traction_max": 1e50,
                "source_x": 0.005,
            },
            "sensors": {
                "n_sensors": 2,
                "observable": "displacement",
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
                "sensor_y": 0.002,
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    return assemble_sparse_operators(build_matrix_free_model(cfg))


def _trivial_lts_partition(ns: int):
    from wavesimfem.lts import LTSPartition

    perm_s = np.arange(ns, dtype=np.int64)
    empty = np.empty(0, dtype=np.int64)
    return LTSPartition(
        p=2,
        omega_all=1.0,
        omega_coarse=0.5,
        dt_coarse_limit=1.0,
        work_reduction=1.5,
        perm_s=perm_s,
        inv_perm_s=perm_s.copy(),
        n_s_fin=0,
        n_s_h=0,
        n_s_dc=0,
        n_s_cin=ns,
        perm_p=empty,
        inv_perm_p=empty,
        n_p_fin=0,
        n_p_h=0,
        n_p_dc=0,
        n_p_cin=0,
    )


def test_csr_fp32_source_table_overflow_raises_value_error_cpu():
    """FP32 source-table overflow fails fast with ValueError and zero RuntimeWarning on CPU."""
    import warnings

    from wavesimfem.gpu.csr_lts import integrate_coupled_explicit_rk4_lts
    from wavesimfem.gpu.csr_rk4 import integrate_coupled_explicit_rk4
    from wavesimfem.gpu.csr_rkl2 import integrate_coupled_rkl2_split

    ops = _fp32_overflow_csr_ops()
    part = _trivial_lts_partition(ops.n_solid_dofs)
    bk = make_backend(CPU_DEVICE, "single")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        with pytest.raises(ValueError, match="floating-point precision"):
            integrate_coupled_explicit_rk4(ops, 1e-8, 3, bk, cuda_graphs=False)
        with pytest.raises(ValueError, match="floating-point precision"):
            integrate_coupled_rkl2_split(ops, 1e-8, 3, bk, s_solid=3, cuda_graphs=False)
        with pytest.raises(ValueError, match="floating-point precision"):
            integrate_coupled_explicit_rk4_lts(ops, 1e-8, 3, part, bk, cuda_graphs=False)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


@pytest.mark.gpu
def test_csr_fp32_source_table_overflow_raises_value_error_gpu():
    """FP32 source-table overflow fails fast with ValueError and zero RuntimeWarning on CUDA."""
    import warnings

    from wavesimfem.gpu.csr_lts import integrate_coupled_explicit_rk4_lts
    from wavesimfem.gpu.csr_rk4 import integrate_coupled_explicit_rk4
    from wavesimfem.gpu.csr_rkl2 import integrate_coupled_rkl2_split

    gpus = [d for d in detect_available_devices() if d.is_gpu]
    if not gpus:
        pytest.skip("CUDA GPU unavailable")
    ops = _fp32_overflow_csr_ops()
    part = _trivial_lts_partition(ops.n_solid_dofs)
    bk = make_backend(gpus[0], "single")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        with pytest.raises(ValueError, match="floating-point precision"):
            integrate_coupled_explicit_rk4(ops, 1e-8, 3, bk, cuda_graphs=True)
        with pytest.raises(ValueError, match="floating-point precision"):
            integrate_coupled_rkl2_split(ops, 1e-8, 3, bk, s_solid=3, cuda_graphs=True)
        with pytest.raises(ValueError, match="floating-point precision"):
            integrate_coupled_explicit_rk4_lts(ops, 1e-8, 3, part, bk, cuda_graphs=True)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
