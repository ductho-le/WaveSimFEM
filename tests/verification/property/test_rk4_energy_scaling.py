"""Property tests verifying lossless RK4 energy drift scales as O(dt^5) over fixed time T."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.matrix_free import (
    MatrixFreeCPUExecutor,
    MatrixFreeCPUExecutor3D,
    build_matrix_free_model,
    build_matrix_free_model_3d,
    matrix_free_certified_bounds_3d,
    matrix_free_lanczos_bounds,
)
from wavesimfem.numerics import rk4_step
from wavesimfem.sparse_ops import assemble_sparse_operators


def _rk4_energy_drift_sparse(
    k_mat: np.ndarray, m_lump: np.ndarray, u0: np.ndarray, v0: np.ndarray, dt: float, n_steps: int
) -> tuple[float, float]:
    """Integrate lossless M u'' + K u = 0 via wavesimfem.numerics.rk4_step; return (E0, E_end)."""
    inv_m = 1.0 / m_lump

    def _energy(u: np.ndarray, v: np.ndarray) -> float:
        return 0.5 * float(np.dot(v * m_lump, v) + np.dot(u, k_mat @ u))

    def _acc(u: np.ndarray, _v: np.ndarray, _t: float) -> np.ndarray:
        return -(inv_m * (k_mat @ u))

    e0 = _energy(u0, v0)
    u, v = u0.copy(), v0.copy()
    t = 0.0
    for _ in range(n_steps):
        u, v = rk4_step(u, v, t, dt, _acc)
        t += dt
    return e0, _energy(u, v)


@pytest.mark.ci
@settings(max_examples=12, derandomize=True, database=None, deadline=None)
@given(
    degree=st.integers(1, 3),
    seed=st.integers(0, 100_000),
)
def test_lossless_rk4_energy_drift_scales_o_dt5_fem_solid(degree: int, seed: int) -> None:
    """Lossless 2D elastic FEM under rk4_step exhibits O(dt^5) energy drift over fixed time T.

    For classical RK4 on a lossless Hamiltonian oscillator with mode frequency w,
    |R(i w dt)|^2 - 1 = -(w dt)^6 / 72 + O(dt^8) per step, so over a fixed physical
    horizon T = N * dt the cumulative energy drift is -(w^6 T / 72) * dt^5 < 0.
    """
    rng = np.random.default_rng(seed)
    E_mod = float(rng.uniform(20e9, 120e9))
    nu = float(rng.uniform(0.15, 0.40))
    rho = float(rng.uniform(1500.0, 6000.0))
    cfg = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-6, "device": "cpu"},
            "geometry": {"dimension": 2, "sensing_length": 6e-3, "absorb_length": 1e-4},
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "Plate",
                    "thickness": 2e-3,
                    "material_model": "isotropic",
                    "rho": rho,
                    "E": E_mod,
                    "nu": nu,
                },
            },
            "excitation": {"source_kind": "traction", "f_center": 5e5, "source_x": 3e-3},
            "mesh": {"nx": 2, "ny_per_region": [1], "degree": degree},
            "sensors": {"n_sensors": 2, "sensor_offset": 1e-3, "sensor_pitch": 1e-3},
            "postprocess": {"run_postprocess": False},
            "output": {"quick_plot": False},
        }
    )
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)
    k_mat = ops.K_s
    m_lump = ops.M_s_lump

    # Compute exact max eigenfrequency so dt stays cleanly inside the asymptotic O(dt^5) window
    inv_sqrt_m = 1.0 / np.sqrt(m_lump)
    k_scaled = (inv_sqrt_m[:, None] * k_mat.toarray()) * inv_sqrt_m[None, :]
    eigs = np.linalg.eigvalsh(0.5 * (k_scaled + k_scaled.T))
    w_max = float(np.sqrt(max(eigs[-1], 1e-30)))

    u0 = rng.standard_normal(ops.n_solid_dofs)
    v0 = rng.standard_normal(ops.n_solid_dofs) * w_max * 0.25

    # Fixed horizon T with n_steps in (4, 8, 16) -> w_max * dt in (0.60, 0.30, 0.15)
    dt_coarse = 0.60 / w_max
    T_fixed = 4.0 * dt_coarse
    dts = [dt_coarse, dt_coarse / 2.0, dt_coarse / 4.0]
    step_counts = [4, 8, 16]

    drifts = []
    for dt, n_steps in zip(dts, step_counts, strict=True):
        assert np.isclose(dt * n_steps, T_fixed, rtol=1e-14)
        e0, e_end = _rk4_energy_drift_sparse(k_mat, m_lump, u0, v0, dt, n_steps)
        assert e0 > 0.0
        # RK4 is strictly dissipative on the imaginary axis inside stability limit
        assert e_end < e0, f"Expected lossless RK4 energy decay, got E_end={e_end} >= E0={e0}"
        drifts.append((e0 - e_end) / e0)

    # Local log-log slopes between consecutive halvings must converge to 5.0
    slope_1 = float(np.log2(drifts[0] / drifts[1]))
    slope_2 = float(np.log2(drifts[1] / drifts[2]))
    assert 4.7 <= slope_1 <= 5.3, (
        f"Coarse RK4 energy drift slope {slope_1:.3f} not ~5 (drifts={drifts})"
    )
    assert 4.85 <= slope_2 <= 5.15, (
        f"Fine RK4 energy drift slope {slope_2:.3f} not ~5 (drifts={drifts})"
    )


@settings(max_examples=8, derandomize=True, database=None, deadline=None)
@given(
    dim=st.sampled_from([2, 3]),
    degree=st.integers(1, 3),
    seed=st.integers(0, 100_000),
)
def test_lossless_rk4_energy_drift_scales_o_dt5_matrix_free_executor(
    dim: int, degree: int, seed: int
) -> None:
    """Production MatrixFreeCPUExecutor (2D & 3D) lossless RK4 energy drift scales as O(dt^5)."""
    rng = np.random.default_rng(seed)
    rho = float(rng.uniform(800.0, 1400.0))
    c_f = float(rng.uniform(1200.0, 1800.0))
    fluid_layer = {
        "name": "Water",
        "thickness": 2e-3,
        "material_model": "fluid",
        "fluid_formulation": "acoustic",
        "rho": rho,
        "c": c_f,
    }
    if dim == 2:
        cfg = parse_and_resolve_config(
            custom_cfg={
                "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-6, "device": "cpu"},
                "geometry": {"dimension": 2, "sensing_length": 4e-3, "absorb_length": 0.0},
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "structure": {"mode": "1_layer", "single_layer": fluid_layer},
                "acoustic_boundaries": {s: "rigid" for s in ("top", "bottom", "left", "right")},
                "excitation": {
                    "source_kind": "acoustic_normal_acceleration",
                    "source_amplitude": 0.0,
                    "source_boundary": "top",
                    "f_center": 5e5,
                    "source_x": 2e-3,
                },
                "mesh": {"nx": 2, "ny_per_region": [2], "degree": degree, "quadrature": "gll"},
                "sensors": {"n_sensors": 2, "sensor_offset": 0.5e-3, "sensor_pitch": 0.5e-3},
                "postprocess": {"run_postprocess": False},
                "output": {"quick_plot": False},
            }
        )
        model = build_matrix_free_model(cfg)
        bounds = matrix_free_lanczos_bounds(model)
        exe = MatrixFreeCPUExecutor(model, precision="double")
        p0 = rng.standard_normal((model.Ny_f, model.Nx))
    else:
        cfg = parse_and_resolve_config(
            custom_cfg={
                "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-6, "device": "cpu"},
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 4e-3,
                    "absorb_length": 0.0,
                    "sensing_width": 4e-3,
                    "absorb_width": 0.0,
                },
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "structure": {"mode": "1_layer", "single_layer": fluid_layer},
                "acoustic_boundaries": {
                    s: "rigid" for s in ("top", "bottom", "left", "right", "back", "front")
                },
                "excitation": {
                    "source_kind": "acoustic_normal_acceleration",
                    "source_amplitude": 0.0,
                    "source_boundary": "top",
                    "spatial_profile": "uniform",
                    "f_center": 5e5,
                },
                "mesh": {
                    "nx": 2,
                    "ny_per_region": [1],
                    "nz": 2,
                    "degree": degree,
                    "quadrature": "gll",
                },
                "sensors": {"n_sensors": 2, "sensor_offset": 0.5e-3, "sensor_pitch": 0.5e-3},
                "postprocess": {"run_postprocess": False},
                "output": {"quick_plot": False},
            }
        )
        model = build_matrix_free_model_3d(cfg)
        bounds = matrix_free_certified_bounds_3d(model)
        exe = MatrixFreeCPUExecutor3D(model, precision="double")
        p0 = rng.standard_normal((model.Ny_f, model.Nz, model.Nx))

    # Remove DC mode so initial pressure has rich high-frequency energy
    p0 = p0 - float(np.mean(p0))
    w_bound = float(np.sqrt(max(bounds["stiffness_fluid"], 1e-30)))
    dt_coarse = 0.70 / w_bound
    dts = [dt_coarse, dt_coarse / 2.0, dt_coarse / 4.0]
    step_counts = [4, 8, 16]

    drifts = []
    for dt, n_steps in zip(dts, step_counts, strict=True):
        _, _, fe, _ = exe.run(
            dt, n_steps, n_steps, integrator="rk4", record_energy=True, initial_p=p0
        )
        e0 = float(fe[0, 0] + fe[0, 1])
        e_end = float(fe[-1, 0] + fe[-1, 1])
        assert e0 > 0.0
        assert e_end < e0, (
            f"dim={dim} Q{degree} expected energy decay, got E_end={e_end} >= E0={e0}"
        )
        drifts.append((e0 - e_end) / e0)

    # Verify exact 2D/3D coupled RK4 energy conservation order on MatrixFreeCPUExecutor3D
    # (in addition to pure fluid above)
    slope_1 = float(np.log2(drifts[0] / drifts[1]))
    slope_2 = float(np.log2(drifts[1] / drifts[2]))
    assert 4.65 <= slope_1 <= 5.35, (
        f"dim={dim} Q{degree} coarse slope {slope_1:.3f} (drifts={drifts})"
    )
    assert 4.8 <= slope_2 <= 5.2, f"dim={dim} Q{degree} fine slope {slope_2:.3f} (drifts={drifts})"


@settings(max_examples=6, derandomize=True, database=None, deadline=None)
@given(
    degree=st.integers(1, 2),
    seed=st.integers(0, 100_000),
)
def test_lossless_rk4_energy_drift_scales_o_dt5_coupled_3d(degree: int, seed: int) -> None:
    """Lossless coupled 3D solid-fluid RK4 total energy drift scales as O(dt^5)."""
    rng = np.random.default_rng(seed)
    cfg = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.4, "duration": 1e-6, "device": "cpu"},
            "geometry": {
                "dimension": 3,
                "sensing_length": 4e-3,
                "absorb_length": 0.0,
                "sensing_width": 4e-3,
                "absorb_width": 0.0,
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "structure": {
                "mode": "N_layers",
                "layers": [
                    {
                        "name": "Plate",
                        "thickness": 2e-3,
                        "material_model": "isotropic",
                        "rho": float(rng.uniform(2000.0, 5000.0)),
                        "E": float(rng.uniform(40e9, 100e9)),
                        "nu": float(rng.uniform(0.2, 0.38)),
                    },
                    {
                        "name": "Water",
                        "thickness": 2e-3,
                        "material_model": "fluid",
                        "fluid_formulation": "acoustic",
                        "rho": float(rng.uniform(800.0, 1300.0)),
                        "c": float(rng.uniform(1200.0, 1800.0)),
                    },
                ],
            },
            "solid_boundaries": {
                s: "free" for s in ("top", "bottom", "left", "right", "back", "front")
            },
            "acoustic_boundaries": {
                s: "rigid" for s in ("top", "bottom", "left", "right", "back", "front")
            },
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "bottom",
                "spatial_profile": "uniform",
                "traction_max": 0.0,
                "f_center": 5e5,
            },
            "mesh": {
                "nx": 2,
                "ny_per_region": [1, 1],
                "nz": 2,
                "degree": degree,
                "quadrature": "gll",
            },
            "sensors": {"n_sensors": 2, "sensor_offset": 0.5e-3, "sensor_pitch": 0.5e-3},
            "postprocess": {"run_postprocess": False},
            "output": {"quick_plot": False},
        }
    )
    model = build_matrix_free_model_3d(cfg)
    bounds = matrix_free_certified_bounds_3d(model)
    exe = MatrixFreeCPUExecutor3D(model, precision="double")
    p0 = rng.standard_normal((model.Ny_f, model.Nz, model.Nx))
    p0 -= float(np.mean(p0))
    # Initial energy: zero solid state + non-trivial pressure state
    m_p = model.wy_p[:, None, None] * model.wz[None, :, None] * model.wx[None, None, :]
    z_s = np.zeros((model.Ny_s, model.Nz, model.Nx), dtype=np.float64)
    p0_scaled = p0 * np.sqrt(m_p)
    e0 = exe.total_energy(z_s, z_s, z_s, z_s, z_s, z_s, p0_scaled, np.zeros_like(p0_scaled))
    assert e0 > 0.0

    # Use RK4 radius so coupled high-frequency modes stay cleanly in O(dt^5) regime
    dt_coarse = 0.65 / max(bounds["radius"], 1e-30)
    dts = [dt_coarse, dt_coarse / 2.0, dt_coarse / 4.0]
    step_counts = [4, 8, 16]

    drifts = []
    for dt, n_steps in zip(dts, step_counts, strict=True):
        exe.run(dt, n_steps, n_steps, integrator="rk4", record_energy=True, initial_p=p0)
        u1, u2, u3, v1, v2, v3, p_end, _, p_int_end = exe._last_state
        e_end = exe.total_energy(u1, u2, u3, v1, v2, v3, p_end, p_int_end)
        assert e_end < e0, f"Coupled 3D Q{degree} expected energy decay: E_end={e_end} >= E0={e0}"
        drifts.append((e0 - e_end) / e0)

    slope_1 = float(np.log2(drifts[0] / drifts[1]))
    slope_2 = float(np.log2(drifts[1] / drifts[2]))
    assert 4.6 <= slope_1 <= 5.4, (
        f"Coupled 3D Q{degree} coarse slope {slope_1:.3f} (drifts={drifts})"
    )
    assert 4.75 <= slope_2 <= 5.25, (
        f"Coupled 3D Q{degree} fine slope {slope_2:.3f} (drifts={drifts})"
    )
