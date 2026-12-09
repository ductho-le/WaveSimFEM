"""Time integration, step-limit, sampling, and stability-bound tests."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

from wavesimfem.device import CPU_DEVICE
from wavesimfem.materials import (
    element_operator_bounds,
    explicit_time_step_estimate,
    sampled_time_grid,
)
from wavesimfem.matrix_free import build_matrix_free_model
from wavesimfem.numerics import (
    RK4_STABILITY_RADIUS,
    rk4_amplification,
    rk4_half_disk_radius,
    rk4_step,
    sample_stride,
)
from wavesimfem.solvers_gpu import integrate_explicit_rk4, make_backend
from wavesimfem.sparse_ops import assemble_sparse_operators, operator_bound

ALUMINUM = {"thickness": 1e-3, "rho": 2700.0, "E": 70e9, "nu": 0.33, "material_model": "isotropic"}


# ---------------------------------------------------------------------------
# RK4 stability constant
# ---------------------------------------------------------------------------
def test_rk4_half_disk_radius_bounds_constant():
    radius = rk4_half_disk_radius()
    assert radius == pytest.approx(2.6156, abs=5e-4)
    assert radius >= RK4_STABILITY_RADIUS


def test_rk4_stable_on_half_disk():
    """|R(z)| ≤ 1 on a dense polar grid of the closed half-disk of radius R."""
    r = np.linspace(0.0, RK4_STABILITY_RADIUS, 200)[:, None]
    theta = np.linspace(np.pi / 2, np.pi, 361)[None, :]
    z = r * np.exp(1j * theta)
    assert np.abs(rk4_amplification(z)).max() <= 1.0 + 1e-12
    # Just outside the imaginary-axis limit 2√2 RK4 is unstable.
    assert abs(rk4_amplification(1j * 2.9)) > 1.0


# ---------------------------------------------------------------------------
# CSR RK4 vs functional oracle
# ---------------------------------------------------------------------------
def _damped_system(n: int = 20, seed: int = 1):
    rng = np.random.default_rng(seed)
    K = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr") * 3.0e2
    C = sp.diags(rng.uniform(0.0, 0.8, n), format="csr")
    inv_mass = rng.uniform(0.5, 2.0, n)
    load = np.zeros(n)
    load[n // 2] = 1.0
    return K, C, inv_mass, load


def _source(t: float) -> float:
    return float(np.sin(30.0 * t) * np.exp(-((t - 0.05) ** 2) / 1e-3))


def test_csr_rk4_matches_functional_oracle():
    K, C, inv_mass, load = _damped_system()
    dt, n_steps = 2e-3, 120
    u, v = np.zeros(len(load)), np.zeros(len(load))
    for i in range(n_steps):
        u, v = rk4_step(
            u, v, i * dt, dt, lambda uu, vv, t: inv_mass * (_source(t) * load - K @ uu - C @ vv)
        )

    S = sp.eye(len(load), format="csr")
    result = integrate_explicit_rk4(
        K,
        C,
        inv_mass,
        load,
        S,
        dt=dt,
        n_steps=n_steps,
        source=_source,
        backend=make_backend(CPU_DEVICE),
    )
    u_csr = np.empty(len(load), dtype=np.float64)
    u_csr[0::2] = result.sensor_data_x[-1]
    u_csr[1::2] = result.sensor_data_y[-1]
    np.testing.assert_allclose(u_csr, u, rtol=1e-12, atol=1e-15)
    assert np.abs(u).max() > 0


# ---------------------------------------------------------------------------
# Sensor decimation
# ---------------------------------------------------------------------------
def test_sample_stride_rate_and_limits():
    assert sample_stride(1e-8, 1000, 10e6) == 10
    assert sample_stride(1e-8, 1000, 1e9) == 1  # faster than the solver: every step
    # Nyquist guard: 1/(2.5 * 5 MHz * 10 ns) = 8
    assert sample_stride(1e-8, 1000, 1e6, f_max=5e6) == 8
    # Minimum sample count: 1000 steps, 101 samples incl. t = 0 → stride 10
    assert sample_stride(1e-8, 1000, 1e3, min_samples=101) == 10


@pytest.mark.parametrize("dt,rate", [(0.0, 1e6), (1e-8, 0.0), (np.nan, 1e6), (1e-8, -1.0)])
def test_sample_stride_rejects_invalid(dt, rate):
    with pytest.raises(ValueError, match="finite and positive"):
        sample_stride(dt, 100, rate)


@pytest.mark.parametrize("requested_dt", [7.3e-9, 1e-8, 3.3e-9])
def test_sampled_time_grid_is_uniform_and_ends_at_duration(requested_dt):
    layout = SimpleNamespace(duration=10e-6, mesh_frequency=3e6)
    cfg = {
        "sensor_sample_rate": 23e6,
        "disp_f_max": 2e6,
        "f_center": 1e6,
        "run_postprocess": False,
    }
    dt, n_steps, stride = sampled_time_grid(cfg, layout, requested_dt)
    assert n_steps % stride == 0
    assert dt <= requested_dt * (1 + 1e-12)
    assert n_steps * dt == pytest.approx(layout.duration)
    assert 1.0 / (2.0 * stride * dt) >= 1.25 * 3e6 * (1 - 1e-9)  # Nyquist above 3 f0


def test_array_engine_decimated_history_matches_full():
    K, C, inv_mass, load = _damped_system()
    S = sp.csr_matrix(sp.eye(len(load), format="csr")[:4])
    common = dict(dt=2e-3, n_steps=120, source=_source, backend=make_backend(CPU_DEVICE, "double"))
    full = integrate_explicit_rk4(K, C, inv_mass, load, S, **common)
    sparse = integrate_explicit_rk4(K, C, inv_mass, load, S, sample_every=6, **common)
    assert sparse.times.shape == (21,)
    np.testing.assert_allclose(sparse.times, full.times[::6])
    np.testing.assert_allclose(sparse.sensor_data_y, full.sensor_data_y[::6], rtol=1e-13)
    with pytest.raises(ValueError, match="sample_every"):
        integrate_explicit_rk4(K, C, inv_mass, load, S, sample_every=0, **common)


# ---------------------------------------------------------------------------
# FEM-level checks on a small plate
# ---------------------------------------------------------------------------
def _small_plate_cfg(**overrides):
    from wavesimfem.config import parse_and_resolve_config

    cfg = {
        "solver": {"type": "explicit", "CFL": 0.8},
        "geometry": {"sensing_length": 0.01, "absorb_length": 0.003},
        "excitation": {"f_center": 5e5, "source_x": 0.004},
        "sensors": {"sensor_offset": 0.001, "sensor_pitch": 0.001, "n_sensors": 4},
        "mesh": {"max_frequency": 5e5, "nx": 26, "ny_per_region": [2], "degree": 2},
        "structure": {"mode": "1_layer", "single_layer": dict(ALUMINUM)},
        "postprocess": {"run_postprocess": False},
    }
    for dotted, value in overrides.items():
        section, key = dotted.split("__")
        cfg.setdefault(section, {})[key] = value
    return parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.parametrize("degree,nx,rows", [(1, 43, 3), (2, 26, 2)])
def test_element_bounds_dominate_assembled_bounds(degree, nx, rows):
    """The pre-mesh element bounds never underestimate the solver's Gershgorin bounds."""
    cfg = _small_plate_cfg(mesh__degree=degree, mesh__nx=nx, mesh__ny_per_region=[rows])
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)
    b_k = operator_bound(ops.K_s, ops.M_s_lump)
    b_c = operator_bound(ops.D_s, ops.M_s_lump)
    est_k, est_c = element_operator_bounds(cfg, model.summary, model.layout)
    assert est_k >= b_k * (1 - 1e-9)
    assert est_c >= b_c * (1 - 1e-9)
    assert est_k <= 4.0 * b_k  # and remain reasonably sharp


def test_preflight_explicit_step_is_conservative():
    """Preflight explicit Δt (element bounds) ≤ the solver's assembled-bound step."""
    cfg = _small_plate_cfg()
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)
    dt_solver = (
        cfg["CFL"]
        * RK4_STABILITY_RADIUS
        / max(
            np.sqrt(operator_bound(ops.K_s, ops.M_s_lump)),
            operator_bound(ops.D_s, ops.M_s_lump),
        )
    )
    assert explicit_time_step_estimate(cfg, model.summary, model.layout) <= dt_solver * (1 + 1e-12)


def test_explicit_snapshot_times_and_fields_match_across_engines(tmp_path):
    from wavesimfem.solvers import run_simulation
    from wavesimfem.vtk_export import read_vtr_file

    frames_by_engine: dict[str, list[np.ndarray]] = {}
    for eng in ("csr", "matrix_free"):
        out_dir = tmp_path / eng
        cfg = _small_plate_cfg(
            solver__duration=2e-6,
            solver__device="cpu",
            solver__engine=eng,
            output__write_vtk=True,
            output__target_snapshots=5,
            output__output_dir=str(out_dir),
        )
        run_simulation(cfg=cfg)
        vtrs = sorted((out_dir / "vtk_snapshots").glob("solid_*.vtr"))
        assert len(vtrs) >= 2
        frames_by_engine[eng] = [read_vtr_file(p)["point_data"]["displacement"] for p in vtrs]

    assert len(frames_by_engine["csr"]) == len(frames_by_engine["matrix_free"])
    np.testing.assert_array_equal(frames_by_engine["csr"][0], 0.0)
    for f_csr, f_mf in zip(frames_by_engine["csr"], frames_by_engine["matrix_free"], strict=True):
        peak = max(float(np.max(np.abs(f_csr))), 1e-20)
        np.testing.assert_allclose(f_mf, f_csr, rtol=1e-6, atol=1e-6 * peak)


@pytest.mark.parametrize("beta", [None, 2e-7])  # wave-speed- and damping-limited steps
def test_rk4_is_stable_just_below_the_rigorous_limit(beta):
    """Free vibration of an assembled FE system at 0.999 × R / max(√B_K, B_C) stays bounded."""
    overrides = {} if beta is None else {"absorbing_boundaries__beta": beta}
    cfg = _small_plate_cfg(mesh__degree=1, mesh__nx=43, mesh__ny_per_region=[3], **overrides)
    ops = assemble_sparse_operators(build_matrix_free_model(cfg))
    K, C, mass = ops.K_s, ops.D_s, ops.M_s_lump
    b_k = operator_bound(K, mass)
    b_c = operator_bound(C, mass)
    assert bool(b_c > np.sqrt(b_k)) is (beta is not None)
    dt = 0.999 * RK4_STABILITY_RADIUS / max(np.sqrt(b_k), b_c)

    rng = np.random.default_rng(0)
    u_n, v_n = rng.standard_normal(len(mass)), np.zeros(len(mass))
    inv_mass = 1.0 / mass

    def energy(uu, vv):
        return 0.5 * vv @ (mass * vv) + 0.5 * uu @ (K @ uu)

    e0 = energy(u_n, v_n)
    for i in range(3000):
        u_n, v_n = rk4_step(u_n, v_n, i * dt, dt, lambda uu, vv, t: -inv_mass * (K @ uu + C @ vv))
    assert np.isfinite(u_n).all()
    assert energy(u_n, v_n) <= 1.01 * e0
