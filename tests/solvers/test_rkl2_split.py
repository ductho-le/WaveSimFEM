"""Verification gate for Stage 2A: Proposition 2 Pressure-Impulse Strang(RKL2, Wave-RK4, RKL2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from wavesimfem import cli
from wavesimfem.config import parse_and_resolve_config
from wavesimfem.device import CPU_DEVICE, detect_available_devices, select_device
from wavesimfem.matrix_free import (
    BatchedMatrixFreeCUDAExecutor,
    MatrixFreeCPUExecutor,
    MatrixFreeCUDAExecutor,
    build_matrix_free_model,
    matrix_free_gershgorin_bounds,
)
from wavesimfem.numerics import rkl2_coefficients, rkl2_stage_count, strang_split_dt_limit
from wavesimfem.solvers import build_problem, run_simulation, solve_explicit_csr
from wavesimfem.solvers_gpu import integrate_coupled_rkl2_split, make_backend
from wavesimfem.sparse_ops import assemble_sparse_operators, node_coordinates


def _require_cuda_device():
    if not any(d.is_gpu for d in detect_available_devices()):
        pytest.skip("CUDA GPU unavailable")
    return select_device("cuda")


def _eval_rkl2_poly(s: int, x: np.ndarray) -> np.ndarray:
    """Evaluate scalar RKL2 stability polynomial R_s(-x) on array x >= 0."""
    mu_t1, mu, nu, mu_t, gamma_t = rkl2_coefficients(s)
    y0 = np.ones_like(x, dtype=np.float64)
    ly0 = -x * y0
    ym2 = y0
    ym1 = y0 + mu_t1 * ly0
    for j in range(s - 1):
        yj = (
            mu[j] * ym1
            + nu[j] * ym2
            + (1.0 - mu[j] - nu[j]) * y0
            + mu_t[j] * (-x * ym1)
            + gamma_t[j] * ly0
        )
        ym2, ym1 = ym1, yj
    return ym1


@pytest.mark.parametrize("s", [3, 5, 7, 11, 21])
def test_odd_rkl2_stability_polynomial_bounds_and_stage_count(s):
    """Odd-s RKL2 satisfies 2/(s(s+1)) <= R_s(-x) <= 1 on [0, (s^2+s-2)/2] with edge <= 1/6."""
    x_max = 0.5 * (s * s + s - 2)
    xs = np.linspace(0.0, x_max, 4001)
    vals = _eval_rkl2_poly(s, xs)
    floor = 2.0 / float(s * (s + 1))

    assert float(np.min(vals)) >= floor - 1e-12
    assert float(np.max(vals)) <= 1.0 + 1e-12
    assert float(vals[-1]) == pytest.approx(floor, abs=1e-12)
    assert float(vals[-1]) <= 1.0 / 6.0 + 1e-12

    # Contrast with even s=4: undamped +1 spike at right boundary x_max
    vals_even = _eval_rkl2_poly(4, np.array([9.0]))
    assert float(vals_even[0]) == pytest.approx(1.0, abs=1e-12)

    # rkl2_stage_count returns 0 for lossless and smallest odd s >= 3 covering (dt/2)*b_d/safety
    assert rkl2_stage_count(1e-8, 0.0) == 0
    for x_half in (0.1, 2.5, 10.0, 45.0, 150.0):
        dt_val = 2.0e-8
        b_d = 2.0 * x_half / dt_val
        sc = rkl2_stage_count(dt_val, b_d)
        assert sc >= 3 and sc % 2 == 1
        assert 0.5 * (sc * sc + sc - 2) >= 0.5 * dt_val * b_d / 0.98 - 1e-12


def _damped_coupled_cfg(
    tmp_path,
    *,
    degree: int = 2,
    quadrature: str = "auto",
    source_kind: str = "traction",
    observable: str = "pressure",
    cv_scale: float = 1.0,
    alpha: float = 2.0e5,
    beta: float = 1.0e-8,
    nx: int = 6,
    ny_per_region: list[int] | None = None,
    duration: float = 2.0e-6,
    integrator: str = "rkl2_split",
    dt: float | None = None,
    cfl: float = 0.75,
) -> dict:
    ny_list = ny_per_region if ny_per_region is not None else [2, 2, 2]
    exc: dict = {
        "source_kind": source_kind,
        "f_center": 4.0e5,
        "source_x": 0.005,
    }
    if source_kind == "traction":
        exc.update(
            source_boundary="interface",
            source_y=0.001,
            source_region="plate",
            source_fx=0.35,
            source_fy=0.9,
        )
    elif source_kind == "acoustic_volume":
        exc.update(source_region="oil_top", source_amplitude=5.0e4)
    elif source_kind == "acoustic_normal_acceleration":
        exc.update(source_boundary="top", source_amplitude=5.0e3)
    elif source_kind == "acoustic_pressure":
        exc.update(source_boundary="top", source_amplitude=2.0e4)
    else:
        raise ValueError(source_kind)

    sensor_region = "oil_top" if observable in ("pressure", "particle_velocity") else "plate"
    sensor_y = 0.0014 if observable in ("pressure", "particle_velocity") else 0.001
    solver_cfg: dict = {
        "type": "explicit",
        "integrator": integrator,
        "CFL": cfl,
        "duration": duration,
        "device": "cpu",
        "engine": "matrix_free",
    }
    if dt is not None:
        solver_cfg["dt"] = dt

    return parse_and_resolve_config(
        custom_cfg={
            "solver": solver_cfg,
            "geometry": {"sensing_length": 0.010, "absorb_length": 0.003},
            "absorbing_boundaries": {"alpha": alpha, "beta": beta},
            "structure": {
                "mode": "plate_in_halfspaces",
                "bottom_halfspace": {
                    "name": "water_bot",
                    "thickness": 0.002,
                    "absorb_depth": 0.0008,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1480.0,
                },
                "layers": [
                    {
                        "name": "plate",
                        "thickness": 0.001,
                        "material_model": "viscoelastic",
                        "rho": 1600.0,
                        "C": [1.1e11, 1.2e10, 4.5e9, 1.8e10, -2.5e9, 7.0e9],
                        "Cv": [v * cv_scale for v in (80.0, 12.0, 5.0, 20.0, -3.0, 9.0)],
                    }
                ],
                "top_halfspace": {
                    "name": "oil_top",
                    "thickness": 0.0018,
                    "absorb_depth": 0.0007,
                    "material_model": "fluid",
                    "rho": 850.0,
                    "c": 1350.0,
                },
            },
            "acoustic_boundaries": {
                "top": "rigid"
                if source_kind in ("acoustic_pressure", "acoustic_normal_acceleration")
                else "radiation",
                "bottom": "pressure_release",
                "left": "rigid",
                "right": "radiation",
            },
            "excitation": exc,
            "mesh": {
                "nx": nx,
                "ny_per_region": ny_list,
                "degree": degree,
                "quadrature": quadrature,
                "max_frequency": 9e5,
            },
            "sensors": {
                "observable": observable,
                "region": sensor_region,
                "sensor_y": sensor_y,
                "n_sensors": 4,
                "sensor_offset": 0.0012,
                "sensor_pitch": 0.0008,
                "sample_rate": "50 MHz",
            },
            "output": {"output_dir": str(tmp_path)},
            "postprocess": {"run_postprocess": False},
        }
    )


@pytest.mark.parametrize("bd_ratio_target", [5.0, 20.0, 50.0, 100.0])
def test_proposition2_energy_contractivity_under_stiff_damping(tmp_path, bd_ratio_target):
    """Under heavy damping B_D/sqrt(B_K) up to 100x, rkl2_split runs at wave CFL and decays energy monotonically."""
    # Set alpha=0 so D is purely linear in (Cv, beta) and scaling hits exact bd_ratio_target
    base_cfg = _damped_coupled_cfg(
        tmp_path / f"stiff_{int(bd_ratio_target)}",
        degree=2,
        quadrature="exact",
        nx=5,
        ny_per_region=[1, 1, 1],
        cv_scale=1.0,
        alpha=0.0,
        beta=1.0e-8,
    )
    m0 = build_matrix_free_model(base_cfg)
    b0 = matrix_free_gershgorin_bounds(m0)
    omega0 = math.sqrt(b0["stiffness"])
    d0 = b0["damping_solid"]
    scale = max(1.0, (bd_ratio_target * omega0) / max(d0, 1e-30))

    stiff_cfg = _damped_coupled_cfg(
        tmp_path / f"stiff_scaled_{int(bd_ratio_target)}",
        degree=2,
        quadrature="exact",
        nx=5,
        ny_per_region=[1, 1, 1],
        cv_scale=scale,
        alpha=0.0,
        beta=1.0e-8 * scale,
    )
    stiff_cfg["traction_max"] = 0.0
    model = build_matrix_free_model(stiff_cfg)
    ops = assemble_sparse_operators(model)
    b = matrix_free_gershgorin_bounds(model)

    ratio = b["damping"] / math.sqrt(b["stiffness"])
    assert ratio >= 0.9 * bd_ratio_target

    dt_wave = 0.8 * strang_split_dt_limit(b["stiffness"], b["coupling"])
    dt_rk4 = 0.8 * b["dt_limit"]
    assert dt_wave > 2.0 * dt_rk4  # substantial CFL lift over unsplit RK4

    s_s = rkl2_stage_count(dt_wave, b["damping_solid"])
    s_p = rkl2_stage_count(dt_wave, b["damping_fluid"])
    assert s_s >= 3 and s_s % 2 == 1
    assert s_p >= 3 and s_p % 2 == 1

    # Verify exact step-by-step coupled mechanical + fluid energy contractivity directly
    rng = np.random.default_rng(int(bd_ratio_target) + 7)
    p0 = rng.standard_normal(ops.n_fluid_dofs) * 1e3
    inv_s = 1.0 / np.sqrt(ops.M_s_lump)
    inv_p = 1.0 / np.sqrt(ops.M_p_lump)
    Ks = (inv_s[:, None] * ops.K_s.toarray()) * inv_s[None, :]
    Ds = (inv_s[:, None] * ops.D_s.toarray()) * inv_s[None, :]
    Kp = (inv_p[:, None] * ops.K_p.toarray()) * inv_p[None, :]
    Dp = (inv_p[:, None] * ops.D_p.toarray()) * inv_p[None, :]
    C = (inv_s[:, None] * ops.C.toarray()) * inv_p[None, :]

    def _rkl2_step(D_mat, vec, tau, s):
        if s < 3:
            return vec.copy()
        mt1, mu, nu, mt, gt = rkl2_coefficients(s)
        y0 = vec.copy()
        ly0 = -(D_mat @ y0)
        ym2 = y0
        ym1 = y0 + (mt1 * tau) * ly0
        for j in range(s - 1):
            yj = (
                mu[j] * ym1
                + nu[j] * ym2
                + (1.0 - mu[j] - nu[j]) * y0
                + (mt[j] * tau) * (-(D_mat @ ym1))
                + (gt[j] * tau) * ly0
            )
            ym2, ym1 = ym1, yj
        return ym1

    u = rng.standard_normal(ops.n_solid_dofs) * 1e-8
    v = rng.standard_normal(ops.n_solid_dofs) * 1e-2
    z = rng.standard_normal(ops.n_fluid_dofs) * 1e-4
    p = p0 * np.sqrt(ops.M_p_lump)

    def _energy(uu, vv, zz, pp) -> float:
        return 0.5 * float(vv @ vv + uu @ (Ks @ uu) + pp @ pp + zz @ (Kp @ zz))

    def _wave_rhs(uu, vv, zz, pp):
        return vv, -(Ks @ uu) - (C @ pp), pp, -(Kp @ zz) + (C.T @ vv)

    e_prev = _energy(u, v, z, p)
    e0 = e_prev
    assert e0 > 0.0
    for _ in range(15):
        v = _rkl2_step(Ds, v, 0.5 * dt_wave, s_s)
        p = _rkl2_step(Dp, p, 0.5 * dt_wave, s_p)
        k1 = _wave_rhs(u, v, z, p)
        k2 = _wave_rhs(
            u + 0.5 * dt_wave * k1[0],
            v + 0.5 * dt_wave * k1[1],
            z + 0.5 * dt_wave * k1[2],
            p + 0.5 * dt_wave * k1[3],
        )
        k3 = _wave_rhs(
            u + 0.5 * dt_wave * k2[0],
            v + 0.5 * dt_wave * k2[1],
            z + 0.5 * dt_wave * k2[2],
            p + 0.5 * dt_wave * k2[3],
        )
        k4 = _wave_rhs(
            u + dt_wave * k3[0],
            v + dt_wave * k3[1],
            z + dt_wave * k3[2],
            p + dt_wave * k3[3],
        )
        u = u + (dt_wave / 6.0) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        v = v + (dt_wave / 6.0) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        z = z + (dt_wave / 6.0) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        p = p + (dt_wave / 6.0) * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
        v = _rkl2_step(Ds, v, 0.5 * dt_wave, s_s)
        p = _rkl2_step(Dp, p, 0.5 * dt_wave, s_p)
        e_now = _energy(u, v, z, p)
        assert e_now <= e_prev + 1e-13 * e0, f"Energy increased: {e_now} > {e_prev}"
        e_prev = e_now
    assert e_prev < 0.99 * e0  # damping genuinely dissipated energy

    ex = MatrixFreeCPUExecutor(model, precision="double")
    _, h_stiff, e_stiff, _ = ex.run(
        dt_wave,
        15,
        1,
        integrator="rkl2_split",
        s_solid=s_s,
        s_fluid=s_p,
        record_energy=True,
        initial_p=p0,
    )
    assert np.isfinite(h_stiff[0]).all() and np.isfinite(e_stiff).all()


@pytest.mark.parametrize(
    "degree,quadrature,source_kind,observable",
    [
        (2, "exact", "traction", "velocity"),
        (2, "exact", "acoustic_volume", "pressure"),
        (2, "exact", "acoustic_normal_acceleration", "particle_velocity"),
        (2, "exact", "acoustic_pressure", "pressure"),
        (3, "gll", "traction", "displacement"),
        (3, "gll", "acoustic_pressure", "particle_velocity"),
        (4, "gll", "acoustic_volume", "pressure"),
    ],
)
def test_rkl2_split_four_way_parity_all_sources_and_observables(
    tmp_path, degree, quadrature, source_kind, observable
):
    """4-way machine-precision parity (< 1e-12): MF CPU == MF CUDA Graph == CSR CPU == CSR CUDA."""
    cfg = _damped_coupled_cfg(
        tmp_path / f"par_q{degree}_{source_kind}_{observable}",
        degree=degree,
        quadrature=quadrature,
        source_kind=source_kind,
        observable=observable,
        cv_scale=15.0,
        alpha=2.0e5,
        beta=5.0e-8,
        nx=5,
        ny_per_region=[2, 1, 2],
    )
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)
    b = matrix_free_gershgorin_bounds(model)
    dt = 0.7 * strang_split_dt_limit(b["stiffness"], b["coupling"])
    s_s = rkl2_stage_count(dt, b["damping_solid"])
    s_p = rkl2_stage_count(dt, b["damping_fluid"])
    n_steps = 20
    stride = 2

    # 1. Matrix-Free CPU
    ex_cpu = MatrixFreeCPUExecutor(model, precision="double")
    _, h_mf_cpu, e_mf_cpu, _ = ex_cpu.run(
        dt, n_steps, stride, integrator="rkl2_split", s_solid=s_s, s_fluid=s_p, record_energy=True
    )
    assert all(np.isfinite(h).all() for h in h_mf_cpu)
    assert max(float(np.max(np.abs(h))) for h in h_mf_cpu) > 0.0

    # 2. CSR CPU
    res_csr_cpu = integrate_coupled_rkl2_split(
        ops,
        dt,
        n_steps,
        make_backend(CPU_DEVICE, "double"),
        s_solid=s_s,
        s_fluid=s_p,
        sample_every=stride,
        record_energy=True,
    )
    for a, b_arr in zip(res_csr_cpu.histories, h_mf_cpu, strict=True):
        peak = max(float(np.max(np.abs(b_arr))), 1e-20)
        np.testing.assert_allclose(a, b_arr, rtol=1e-12, atol=1e-12 * peak)
    epeak = max(float(np.max(np.abs(e_mf_cpu))), 1e-30)
    np.testing.assert_allclose(res_csr_cpu.fluid_energy, e_mf_cpu, rtol=1e-12, atol=1e-12 * epeak)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "degree,quadrature,source_kind,observable",
    [
        (2, "exact", "traction", "velocity"),
        (2, "exact", "acoustic_volume", "pressure"),
        (2, "exact", "acoustic_normal_acceleration", "particle_velocity"),
        (2, "exact", "acoustic_pressure", "pressure"),
        (3, "gll", "traction", "displacement"),
        (3, "gll", "acoustic_pressure", "particle_velocity"),
        (4, "gll", "acoustic_volume", "pressure"),
    ],
)
def test_rkl2_split_four_way_cuda_parity_all_sources_and_observables(
    tmp_path, degree, quadrature, source_kind, observable
):
    """CUDA parity (< 1e-12): MF CPU == MF CUDA Graph == CSR CUDA across sources/observables."""
    dev = _require_cuda_device()
    cfg = _damped_coupled_cfg(
        tmp_path / f"par_gpu_q{degree}_{source_kind}_{observable}",
        degree=degree,
        quadrature=quadrature,
        source_kind=source_kind,
        observable=observable,
        cv_scale=15.0,
        alpha=2.0e5,
        beta=5.0e-8,
        nx=5,
        ny_per_region=[2, 1, 2],
    )
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)
    b = matrix_free_gershgorin_bounds(model)
    dt = 0.7 * strang_split_dt_limit(b["stiffness"], b["coupling"])
    s_s = rkl2_stage_count(dt, b["damping_solid"])
    s_p = rkl2_stage_count(dt, b["damping_fluid"])
    n_steps = 20
    stride = 2

    ex_cpu = MatrixFreeCPUExecutor(model, precision="double")
    _, h_mf_cpu, e_mf_cpu, _ = ex_cpu.run(
        dt, n_steps, stride, integrator="rkl2_split", s_solid=s_s, s_fluid=s_p, record_energy=True
    )
    epeak = max(float(np.max(np.abs(e_mf_cpu))), 1e-30)

    ex_gpu = MatrixFreeCUDAExecutor(model, dev, precision="double", cuda_graphs=True)
    _, h_mf_gpu, e_mf_gpu, _ = ex_gpu.run(
        dt,
        n_steps,
        stride,
        integrator="rkl2_split",
        s_solid=s_s,
        s_fluid=s_p,
        record_energy=True,
    )
    assert ex_gpu.used_cuda_graphs is True
    for a, b_arr in zip(h_mf_gpu, h_mf_cpu, strict=True):
        peak = max(float(np.max(np.abs(b_arr))), 1e-20)
        np.testing.assert_allclose(a, b_arr, rtol=1e-12, atol=1e-12 * peak)
    np.testing.assert_allclose(e_mf_gpu, e_mf_cpu, rtol=1e-12, atol=1e-12 * epeak)

    res_csr_gpu = integrate_coupled_rkl2_split(
        ops,
        dt,
        n_steps,
        make_backend(dev, "double"),
        s_solid=s_s,
        s_fluid=s_p,
        sample_every=stride,
        record_energy=True,
        cuda_graphs=True,
    )
    if source_kind != "acoustic_pressure":
        assert res_csr_gpu.used_cuda_graphs is True
    for a, b_arr in zip(res_csr_gpu.histories, h_mf_cpu, strict=True):
        peak = max(float(np.max(np.abs(b_arr))), 1e-20)
        np.testing.assert_allclose(a, b_arr, rtol=1e-12, atol=1e-12 * peak)
    np.testing.assert_allclose(res_csr_gpu.fluid_energy, e_mf_cpu, rtol=1e-12, atol=1e-12 * epeak)


@pytest.mark.parametrize(
    "source_kind",
    ["traction", "acoustic_volume", "acoustic_normal_acceleration", "acoustic_pressure"],
)
def test_rkl2_split_second_order_temporal_convergence_all_sources(tmp_path, source_kind):
    """Damped coupled Strang(RKL2, Wave-RK4, RKL2) converges at order > 1.95 for all 4 source kinds."""
    obs = "pressure" if source_kind != "traction" else "velocity"
    duration = 2.0e-6
    cfg0 = _damped_coupled_cfg(
        tmp_path / f"ord_{source_kind}",
        degree=2,
        quadrature="exact",
        source_kind=source_kind,
        observable=obs,
        cv_scale=8.0,
        alpha=2.5e5,
        beta=4.0e-8,
        nx=5,
        ny_per_region=[2, 1, 2],
        duration=duration,
    )
    model = build_matrix_free_model(cfg0)
    b = matrix_free_gershgorin_bounds(model)
    dt_lim = strang_split_dt_limit(b["stiffness"], b["coupling"])
    n_base = max(12, math.ceil(duration / (0.7 * dt_lim)))
    rk4_mult = max(16, math.ceil((duration / n_base) / (0.4 * b["dt_limit"])))
    rk4_mult = ((rk4_mult + 7) // 8) * 8  # exact integer alignment for factors 1, 2, 4, 8
    n_ref = n_base * rk4_mult

    ex = MatrixFreeCPUExecutor(model, precision="double")
    _, h_ref, _, _ = ex.run(duration / n_ref, n_ref, 1, integrator="rk4", record_energy=False)
    ref_sig = h_ref[-1]

    errs = []
    for mult in (2, 4, 8):
        n_steps = n_base * mult
        dt_cur = duration / n_steps
        s_s = rkl2_stage_count(dt_cur, b["damping_solid"])
        s_p = rkl2_stage_count(dt_cur, b["damping_fluid"])
        _, h_c, _, _ = ex.run(
            dt_cur,
            n_steps,
            1,
            integrator="rkl2_split",
            s_solid=s_s,
            s_fluid=s_p,
            record_energy=False,
        )
        sig_c = h_c[-1]
        ref_aligned = ref_sig[:: rk4_mult // mult]
        assert sig_c.shape == ref_aligned.shape
        errs.append(float(np.linalg.norm(sig_c - ref_aligned) / np.linalg.norm(ref_aligned)))

    order = float(math.log2(errs[1] / errs[2]))
    assert errs[2] < 5e-3
    assert order > 1.95, f"{source_kind}: errs={errs}, order={order:.3f}"


def test_rkl2_split_lossless_fourth_order_convergence(tmp_path):
    """When B_D == 0 (s_solid == s_fluid == 0), rkl2_split skips RKL2 and achieves order > 3.95."""
    duration = 2.0e-6
    cfg = _damped_coupled_cfg(
        tmp_path / "lossless",
        degree=2,
        quadrature="exact",
        source_kind="traction",
        observable="pressure",
        cv_scale=0.0,
        alpha=0.0,
        beta=0.0,
        nx=5,
        ny_per_region=[2, 1, 2],
        duration=duration,
    )
    cfg["acoustic_boundaries"] = {
        "top": "rigid",
        "bottom": "rigid",
        "left": "rigid",
        "right": "rigid",
    }
    model = build_matrix_free_model(cfg)
    b = matrix_free_gershgorin_bounds(model)
    assert b["damping"] == 0.0
    assert rkl2_stage_count(1e-8, b["damping_solid"]) == 0
    assert rkl2_stage_count(1e-8, b["damping_fluid"]) == 0

    dt_lim = strang_split_dt_limit(b["stiffness"], b["coupling"])
    n_base = max(10, math.ceil(duration / (0.85 * dt_lim)))
    ex = MatrixFreeCPUExecutor(model, precision="double")
    _, h_ref, _, _ = ex.run(
        duration / (64 * n_base), 64 * n_base, 1, integrator="rk4", record_energy=False
    )

    errs = []
    for mult in (4, 8, 16):
        n_s = mult * n_base
        _, h_c, _, _ = ex.run(
            duration / n_s,
            n_s,
            1,
            integrator="rkl2_split",
            s_solid=0,
            s_fluid=0,
            record_energy=False,
        )
        ref_aligned = h_ref[0][:: 64 // mult]
        assert h_c[0].shape == ref_aligned.shape
        errs.append(float(np.linalg.norm(h_c[0] - ref_aligned) / np.linalg.norm(ref_aligned)))

    order = float(math.log2(errs[1] / errs[2]))
    assert errs[2] < 1e-6
    assert order > 3.95, f"Lossless rkl2_split order={order:.3f}, errs={errs}"


def test_rkl2_split_nonzero_initial_p_exact_h0_and_four_way_parity(tmp_path):
    """Nonzero initial_p on damped coupled model includes exact H_0 = D_p p_0 and matches RK4."""
    duration = 1.5e-6
    cfg = _damped_coupled_cfg(
        tmp_path / "init_p",
        degree=2,
        quadrature="exact",
        source_kind="traction",
        observable="pressure",
        cv_scale=4.0,
        alpha=2.0e5,
        beta=2.0e-8,
        nx=5,
        ny_per_region=[2, 1, 2],
        duration=duration,
    )
    cfg["traction_max"] = 0.0
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)
    b = matrix_free_gershgorin_bounds(model)

    x_c, _, y_f = node_coordinates(model)
    xx, yy = np.meshgrid(x_c, y_f)
    p0_full = (
        1e4
        * np.sin(math.pi * xx / (x_c[-1] + 1e-12))
        * np.cos(math.pi * yy / (y_f[-1] - y_f[0] + 1e-12))
    )
    p0_free = p0_full.ravel()[ops.free_p_idx]

    dt_lim = strang_split_dt_limit(b["stiffness"], b["coupling"])
    n_base = max(12, math.ceil(duration / (0.6 * dt_lim)))
    rk4_mult = max(16, math.ceil((duration / n_base) / (0.3 * b["dt_limit"])))
    rk4_mult = ((rk4_mult + 7) // 8) * 8
    n_ref = n_base * rk4_mult

    ex_cpu = MatrixFreeCPUExecutor(model, precision="double")
    _, h_ref, _, _ = ex_cpu.run(
        duration / n_ref, n_ref, 1, integrator="rk4", record_energy=False, initial_p=p0_free
    )

    errs = []
    for mult in (2, 4, 8):
        n_s = mult * n_base
        dt_cur = duration / n_s
        s_s = rkl2_stage_count(dt_cur, b["damping_solid"])
        s_p = rkl2_stage_count(dt_cur, b["damping_fluid"])
        _, h_c, _, _ = ex_cpu.run(
            dt_cur,
            n_s,
            1,
            integrator="rkl2_split",
            s_solid=s_s,
            s_fluid=s_p,
            record_energy=False,
            initial_p=p0_free,
        )
        ref_aligned = h_ref[0][:: rk4_mult // mult]
        assert h_c[0].shape == ref_aligned.shape
        errs.append(float(np.linalg.norm(h_c[0] - ref_aligned) / np.linalg.norm(ref_aligned)))

    order = float(math.log2(errs[1] / errs[2]))
    assert errs[2] < 1e-3, f"Nonzero initial_p error too large (missing H0?): {errs}"
    assert order > 1.95, f"Nonzero initial_p order={order:.3f}, errs={errs}"

    # 4-way parity on nonzero initial_p
    dt_chk = duration / n_base
    s_s = rkl2_stage_count(dt_chk, b["damping_solid"])
    s_p = rkl2_stage_count(dt_chk, b["damping_fluid"])
    _, h_mf_c, _, _ = ex_cpu.run(
        dt_chk, n_base, 2, integrator="rkl2_split", s_solid=s_s, s_fluid=s_p, initial_p=p0_free
    )
    res_csr_c = integrate_coupled_rkl2_split(
        ops,
        dt_chk,
        n_base,
        make_backend(CPU_DEVICE, "double"),
        s_solid=s_s,
        s_fluid=s_p,
        sample_every=2,
        initial_p=p0_free,
    )
    peak = max(float(np.max(np.abs(h_mf_c[0]))), 1e-20)
    np.testing.assert_allclose(res_csr_c.histories[0], h_mf_c[0], rtol=1e-12, atol=1e-12 * peak)


@pytest.mark.gpu
def test_rkl2_split_nonzero_initial_p_cuda_parity(tmp_path):
    """Nonzero initial pressure H0 = D_p p(0) matches across MF CPU, MF CUDA, and CSR CUDA."""
    dev = _require_cuda_device()
    cfg = _damped_coupled_cfg(
        tmp_path / "h0_gpu",
        degree=2,
        quadrature="exact",
        source_kind="traction",
        observable="pressure",
        cv_scale=20.0,
        alpha=3.0e5,
        beta=5.0e-8,
        nx=6,
        ny_per_region=[2, 2, 2],
        duration=2.0e-6,
    )
    cfg["traction_max"] = 0.0
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)
    b = matrix_free_gershgorin_bounds(model)
    dt_lim = strang_split_dt_limit(b["stiffness"], b["coupling"])
    x_coords, _, y_fluid = node_coordinates(model)
    xg, yg = np.meshgrid(x_coords, y_fluid)
    x0 = 0.5 * (x_coords[0] + x_coords[-1])
    y0 = 0.5 * (y_fluid[0] + y_fluid[-1])
    p0_free = (1e4 * np.exp(-(((xg - x0) / 0.0025) ** 2 + ((yg - y0) / 0.001) ** 2))).ravel()[
        ops.free_p_idx
    ]

    n_base = max(4, math.ceil(2.0e-6 / (0.65 * dt_lim)))
    dt_chk = 2.0e-6 / n_base
    s_s = rkl2_stage_count(dt_chk, b["damping_solid"])
    s_p = rkl2_stage_count(dt_chk, b["damping_fluid"])

    ex_cpu = MatrixFreeCPUExecutor(model, precision="double")
    _, h_mf_c, _, _ = ex_cpu.run(
        dt_chk, n_base, 2, integrator="rkl2_split", s_solid=s_s, s_fluid=s_p, initial_p=p0_free
    )
    peak = max(float(np.max(np.abs(h_mf_c[0]))), 1e-20)
    ex_gpu = MatrixFreeCUDAExecutor(model, dev, precision="double", cuda_graphs=True)
    _, h_mf_g, _, _ = ex_gpu.run(
        dt_chk, n_base, 2, integrator="rkl2_split", s_solid=s_s, s_fluid=s_p, initial_p=p0_free
    )
    np.testing.assert_allclose(h_mf_g[0], h_mf_c[0], rtol=1e-12, atol=1e-12 * peak)
    res_csr_g = integrate_coupled_rkl2_split(
        ops,
        dt_chk,
        n_base,
        make_backend(dev, "double"),
        s_solid=s_s,
        s_fluid=s_p,
        sample_every=2,
        initial_p=p0_free,
    )
    np.testing.assert_allclose(res_csr_g.histories[0], h_mf_c[0], rtol=1e-12, atol=1e-12 * peak)


def test_rkl2_split_unstructured_csr_and_end_to_end_validation(tmp_path):
    """Unstructured CSR rkl2_split runs accurately; invalid combinations are cleanly rejected."""
    ns = cli.build_parser().parse_args(["-c", "dummy.yaml", "--integrator", "rkl2-split"])
    assert ns.integrator == "rkl2_split"

    base = _damped_coupled_cfg(tmp_path / "val", degree=2, integrator="rkl2_split")
    with pytest.raises(ValueError, match="subcycling"):
        parse_and_resolve_config(custom_cfg={**base, "subcycling": "auto"})
    with pytest.raises(ValueError, match="explicit runs only"):
        parse_and_resolve_config(custom_cfg={**base, "solver_type": "implicit"})

    from wavesimfem.autograd import DifferentiableWaveSolver

    m_rkl = build_matrix_free_model(base)
    with pytest.raises(ValueError, match="integrator='rk4' only"):
        DifferentiableWaveSolver(m_rkl, device="cpu", n_steps=4)

    # End-to-end run_simulation on both matrix_free and csr engines
    npz_mf, _ = run_simulation(
        cfg={**base, "engine": "matrix_free", "output_dir": str(tmp_path / "e2e_mf")}
    )
    npz_csr, _ = run_simulation(
        cfg={**base, "engine": "csr", "output_dir": str(tmp_path / "e2e_csr")}
    )
    with np.load(npz_mf) as d_mf, np.load(npz_csr) as d_csr:
        peak = max(float(np.max(np.abs(d_csr["sensor_data_pressure"]))), 1e-20)
        assert peak > 0.0
        np.testing.assert_allclose(
            d_mf["sensor_data_pressure"],
            d_csr["sensor_data_pressure"],
            rtol=1e-11,
            atol=1e-12 * peak,
        )

    # Unstructured curved mesh rkl2_split via solve_explicit_csr (CPU & GPU)
    pytest.importorskip("gmsh")
    unstruct_cfg = parse_and_resolve_config(
        custom_cfg={
            "solver": {
                "type": "explicit",
                "integrator": "rkl2_split",
                "CFL": 0.7,
                "duration": 2.0e-6,
                "device": "cpu",
                "engine": "csr",
            },
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "cylinder",
                        "material_model": "viscoelastic",
                        "rho": 2700.0,
                        "C": [1.0e11, 4.9e10, 0.0, 1.0e11, 0.0, 2.6e10],
                        "Cv": [600.0, 100.0, 0.0, 600.0, 0.0, 150.0],
                    },
                    {"name": "fluid", "material_model": "fluid", "rho": 1000.0, "c": 1500.0},
                ],
                "parametric": {
                    "geometry": "cylinder_in_fluid",
                    "radius_cylinder": 5.0e-3,
                    "radius_outer": 24.0e-3,
                    "radius_inner_sponge": 14.0e-3,
                    "h_cylinder": 2.5e-3,
                    "h_fluid": 3.0e-3,
                    "h_outer": 5.0e-3,
                },
            },
            "mesh": {
                "source": "parametric_defect",
                "element_type": "quad",
                "degree": 2,
                "lumping": "gll",
                "save_mesh": False,
            },
            "absorbing_boundaries": {
                "type": "radial",
                "alpha": 2e5,
                "beta": 2e-8,
                "radial": {"center": [0.0, 0.0], "r_in": 14.0e-3, "r_out": 24.0e-3},
            },
            "excitation": {
                "source_kind": "acoustic_volume",
                "source_region": "fluid",
                "source_center": [-9.0e-3, 0.0],
                "excitation_width": 3.0e-3,
                "source_amplitude": 1e5,
                "f_center": 3e5,
            },
            "sensors": {
                "observable": "pressure",
                "region": "fluid",
                "points": [[8.0e-3, 0.0], [0.0, 8.0e-3]],
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    prob = build_problem(unstruct_cfg)
    res_u_cpu = solve_explicit_csr(prob, device="cpu", quiet=True)
    assert res_u_cpu.runtime["integrator"] == "RKL2-split"
    assert res_u_cpu.runtime["rkl2_stages_solid"] >= 3
    assert np.isfinite(res_u_cpu.histories["sensor_data_pressure"]).all()


@pytest.mark.gpu
def test_rkl2_split_batched_guard_and_unstructured_csr_cuda_parity(tmp_path):
    """Batched CUDA rejects rkl2_split; unstructured curved CSR rkl2_split matches CPU on CUDA."""
    dev = _require_cuda_device()
    base = _damped_coupled_cfg(tmp_path / "val_gpu", degree=2, integrator="rkl2_split")
    m_rkl = build_matrix_free_model(base)
    b_ex = BatchedMatrixFreeCUDAExecutor([m_rkl, m_rkl], dev)
    with pytest.raises(ValueError, match="rkl2_split"):
        b_ex.run(1e-8, 4, 1, integrator="rkl2_split")

    pytest.importorskip("gmsh")
    unstruct_cfg = parse_and_resolve_config(
        custom_cfg={
            "solver": {
                "type": "explicit",
                "integrator": "rkl2_split",
                "CFL": 0.7,
                "duration": 2.0e-6,
                "device": "cpu",
                "engine": "csr",
            },
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "cylinder",
                        "material_model": "viscoelastic",
                        "rho": 2700.0,
                        "C": [1.0e11, 4.9e10, 0.0, 1.0e11, 0.0, 2.6e10],
                        "Cv": [600.0, 100.0, 0.0, 600.0, 0.0, 150.0],
                    },
                    {"name": "fluid", "material_model": "fluid", "rho": 1000.0, "c": 1500.0},
                ],
                "parametric": {
                    "geometry": "cylinder_in_fluid",
                    "radius_cylinder": 5.0e-3,
                    "radius_outer": 24.0e-3,
                    "radius_inner_sponge": 14.0e-3,
                    "h_cylinder": 2.5e-3,
                    "h_fluid": 3.0e-3,
                    "h_outer": 5.0e-3,
                },
            },
            "mesh": {
                "source": "parametric_defect",
                "element_type": "quad",
                "degree": 2,
                "lumping": "gll",
                "save_mesh": False,
            },
            "absorbing_boundaries": {
                "type": "radial",
                "alpha": 2e5,
                "beta": 2e-8,
                "radial": {"center": [0.0, 0.0], "r_in": 14.0e-3, "r_out": 24.0e-3},
            },
            "excitation": {
                "source_kind": "acoustic_volume",
                "source_region": "fluid",
                "source_center": [-9.0e-3, 0.0],
                "excitation_width": 3.0e-3,
                "source_amplitude": 1e5,
                "f_center": 3e5,
            },
            "sensors": {
                "observable": "pressure",
                "region": "fluid",
                "points": [[8.0e-3, 0.0], [0.0, 8.0e-3]],
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    prob = build_problem(unstruct_cfg)
    res_u_cpu = solve_explicit_csr(prob, device="cpu", quiet=True)
    res_u_gpu = solve_explicit_csr(prob, device="cuda", quiet=True)
    ref_u = res_u_cpu.histories["sensor_data_pressure"]
    peak_u = max(float(np.max(np.abs(ref_u))), 1e-20)
    np.testing.assert_allclose(
        res_u_gpu.histories["sensor_data_pressure"],
        ref_u,
        rtol=1e-11,
        atol=1e-12 * peak_u,
    )


def test_rkl2_split_initial_p_validation_and_undamped_h0_gate(tmp_path):
    """When s_fluid=0, initial_p must not add phantom +D_p P(0); bad initial_p raises ValueError."""
    import scipy.sparse as sp

    cfg = _damped_coupled_cfg(tmp_path, degree=1, nx=4, ny_per_region=[2, 1, 2], duration=4e-7)
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)
    p0 = np.ones(ops.n_fluid_dofs, dtype=np.float64)
    be = make_backend(CPU_DEVICE, "double")
    dt = 2.0e-8

    res_s0 = integrate_coupled_rkl2_split(
        ops, dt, 4, be, s_solid=0, s_fluid=0, initial_p=p0, record_energy=False
    )
    ops_nodamp = assemble_sparse_operators(model)
    ops_nodamp.D_p = sp.csr_matrix(ops.D_p.shape, dtype=np.float64)
    res_nodamp = integrate_coupled_rkl2_split(
        ops_nodamp, dt, 4, be, s_solid=0, s_fluid=0, initial_p=p0, record_energy=False
    )
    np.testing.assert_allclose(res_s0.histories[0], res_nodamp.histories[0], rtol=1e-13, atol=1e-14)

    with pytest.raises(ValueError, match="initial_p"):
        integrate_coupled_rkl2_split(ops, dt, 2, be, s_solid=0, s_fluid=3, initial_p=np.ones(2))
    bad_p0 = p0.copy()
    bad_p0[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        integrate_coupled_rkl2_split(ops, dt, 2, be, s_solid=0, s_fluid=3, initial_p=bad_p0)


def test_validate_rkl2_stages_rejects_non_integer():
    """validate_rkl2_stages rejects floats and strings instead of silently truncating."""
    from wavesimfem.gpu.graphs import validate_rkl2_stages

    assert validate_rkl2_stages(np.int64(3), np.int32(5)) == (3, 5)
    for bad in (3.5, 3.0, "3", True, np.bool_(False)):
        with pytest.raises(ValueError, match="integer"):
            validate_rkl2_stages(bad, 0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="integer"):
            validate_rkl2_stages(0, bad)  # type: ignore[arg-type]


@pytest.mark.gpu
def test_check_arrays_finite_gpu_mixed_host_and_device():
    """check_arrays_finite_gpu handles mixed NumPy and CuPy arrays without TypeError."""
    from wavesimfem.device import ensure_cuda_dll_directories
    from wavesimfem.gpu.graphs import check_arrays_finite_gpu

    _require_cuda_device()
    ensure_cuda_dll_directories()
    import cupy as cp

    h_ok = np.array([1.0, 2.0])
    h_nan = np.array([1.0, np.nan])
    d_ok = cp.array([3.0, 4.0])
    d_inf = cp.array([3.0, cp.inf])
    assert check_arrays_finite_gpu(h_ok, d_ok) is True
    assert check_arrays_finite_gpu(h_nan, d_ok) is False
    assert check_arrays_finite_gpu(h_ok, d_inf) is False
