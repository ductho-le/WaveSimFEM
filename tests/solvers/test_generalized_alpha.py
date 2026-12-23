"""Verification gate for Stage 2B: Implicit Chung-Hulbert Generalized-alpha solver."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.linalg import eigh

from wavesimfem import cli
from wavesimfem.config import dump_config, load_config, parse_and_resolve_config
from wavesimfem.implicit import ImplicitNewmarkStepper, _make_source_coeffs, solve_implicit
from wavesimfem.matrix_free import build_matrix_free_model
from wavesimfem.solvers import run_simulation
from wavesimfem.sparse_ops import assemble_sparse_operators


def _closed_fluid_cavity_cfg(
    *,
    degree: int = 2,
    nx: int = 6,
    ny: int = 4,
    dt: float = 1e-7,
    rho_inf: float | None = None,
) -> dict:
    solver_cfg: dict = {
        "type": "implicit",
        "duration": 4e-6,
        "dt": dt,
    }
    if rho_inf is not None:
        solver_cfg["rho_inf"] = rho_inf
    return parse_and_resolve_config(
        custom_cfg={
            "solver": solver_cfg,
            "geometry": {"sensing_length": 0.01, "absorb_length": 0.0},
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "water",
                    "thickness": 0.004,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            },
            "acoustic_boundaries": {
                "top": "rigid",
                "bottom": "rigid",
                "left": "rigid",
                "right": "rigid",
            },
            "excitation": {
                "source_kind": "acoustic_volume",
                "source_region": "water",
                "source_amplitude": 0.0,
                "f_center": 2e5,
            },
            "mesh": {"nx": nx, "ny_per_region": [ny], "degree": degree, "max_frequency": 4e5},
            "sensors": {
                "observable": "pressure",
                "sensor_y": 0.002,
                "n_sensors": 3,
                "sensor_offset": 0.001,
                "sensor_pitch": 0.001,
            },
            "postprocess": {"run_postprocess": False},
        }
    )


def _coupled_damped_cfg(
    *,
    dt: float = 2e-7,
    duration: float = 4e-6,
    rho_inf: float | None = None,
    source_kind: str = "traction",
    observable: str = "pressure",
    sensor_y: float = 0.001,
    sensor_region: str = "water",
    alpha: float = 2e5,
    beta: float = 1e-8,
    sample_rate: str | None = None,
    lossless: bool = False,
) -> dict:
    solver_cfg: dict = {
        "type": "implicit",
        "duration": duration,
        "dt": dt,
    }
    if rho_inf is not None:
        solver_cfg["rho_inf"] = rho_inf
    exc_cfg: dict = {
        "source_kind": source_kind,
        "f_center": 3e5,
        "source_x": 0.005,
    }
    if source_kind == "traction":
        exc_cfg["traction_max"] = 0.0 if lossless else 1e6
    else:
        exc_cfg["source_amplitude"] = 0.0 if lossless else 1e5
        exc_cfg["source_boundary"] = "bottom"
    plate_layer: dict = (
        {
            "name": "plate",
            "thickness": 0.001,
            "material_model": "isotropic",
            "rho": 2700.0,
            "E": 70e9,
            "nu": 0.33,
        }
        if lossless
        else {
            "name": "plate",
            "thickness": 0.001,
            "material_model": "viscoelastic",
            "rho": 2700.0,
            "C": [1.0e11, 4.9e10, 0.0, 1.0e11, 0.0, 2.6e10],
            "Cv": [50.0, 10.0, 0.0, 50.0, 0.0, 15.0],
        }
    )
    sensors_cfg: dict = {
        "observable": observable,
        "region": sensor_region,
        "sensor_y": sensor_y,
        "n_sensors": 3,
        "sensor_offset": 0.001,
        "sensor_pitch": 0.001,
    }
    if sample_rate is not None:
        sensors_cfg["sample_rate"] = sample_rate
    return parse_and_resolve_config(
        custom_cfg={
            "solver": solver_cfg,
            "geometry": {"sensing_length": 0.008, "absorb_length": 0.0 if lossless else 0.002},
            "absorbing_boundaries": {
                "alpha": 0.0 if lossless else alpha,
                "beta": 0.0 if lossless else beta,
            },
            "structure": {
                "mode": "N_layers",
                "layers": [
                    {
                        "name": "water",
                        "thickness": 0.002,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                    plate_layer,
                ],
            },
            "acoustic_boundaries": {
                "top": "rigid",
                "bottom": "rigid" if (lossless or source_kind != "traction") else "radiation",
                "left": "rigid",
                "right": "rigid" if lossless else "radiation",
            },
            "excitation": exc_cfg,
            "mesh": {"nx": 8, "ny_per_region": [3, 2], "degree": 2, "max_frequency": 6e5},
            "sensors": sensors_cfg,
            "postprocess": {"run_postprocess": False},
        }
    )


def _prescribed_duct_cfg(
    *,
    dt: float,
    duration: float = 3.2e-6,
    rho_inf: float | None = 0.5,
    observable: str = "pressure",
    sensor_y: float = 0.001,
    sample_rate: str | None = None,
) -> dict:
    solver_cfg: dict = {
        "type": "implicit",
        "duration": duration,
        "dt": dt,
    }
    if rho_inf is not None:
        solver_cfg["rho_inf"] = rho_inf
    sensors_cfg: dict = {
        "observable": observable,
        "sensor_y": sensor_y,
        "n_sensors": 3,
        "sensor_offset": 0.001,
        "sensor_pitch": 0.001,
    }
    if sample_rate is not None:
        sensors_cfg["sample_rate"] = sample_rate
    return parse_and_resolve_config(
        custom_cfg={
            "solver": solver_cfg,
            "geometry": {"sensing_length": 0.008, "absorb_length": 0.002},
            "absorbing_boundaries": {"alpha": 1.5e5, "beta": 5e-9},
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "water",
                    "thickness": 0.002,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            },
            "acoustic_boundaries": {
                "top": "rigid",
                "bottom": "pressure_release",
                "left": "rigid",
                "right": "radiation",
            },
            "excitation": {
                "source_kind": "acoustic_pressure",
                "source_boundary": "top",
                "source_amplitude": 2.5e4,
                "source_x": 0.005,
                "f_center": 3e5,
            },
            "mesh": {"nx": 8, "ny_per_region": [4], "degree": 2, "max_frequency": 6e5},
            "sensors": sensors_cfg,
            "postprocess": {"run_postprocess": False},
        }
    )


def _modal_energy_amp(ops, st: ImplicitNewmarkStepper) -> float:
    """Phase-invariant modal energy amplitude sqrt(p^T K p + pdot^T M pdot)."""
    ep = float(st.p @ (ops.K_p @ st.p))
    ek = float(st.pdot @ (ops.M_p @ st.pdot))
    return math.sqrt(max(ep + ek, 0.0))


def test_rho_inf_none_is_bit_identical_to_newmark():
    """rho_inf=None executes the exact untouched Newmark-beta path (0.0 diff)."""
    cfg_default = _coupled_damped_cfg(dt=1e-7, duration=3e-6, rho_inf=None)
    model = build_matrix_free_model(cfg_default)
    ops = assemble_sparse_operators(model)

    s_a = ImplicitNewmarkStepper(ops, 1e-7, beta=0.25, gamma=0.5)
    s_b = ImplicitNewmarkStepper(ops, 1e-7, beta=0.25, gamma=0.5, rho_inf=None)
    for k in range(25):
        s_a.step(k * 1e-7)
        s_b.step(k * 1e-7)
    np.testing.assert_array_equal(s_a.u, s_b.u)
    np.testing.assert_array_equal(s_a.v, s_b.v)
    np.testing.assert_array_equal(s_a.a, s_b.a)
    np.testing.assert_array_equal(s_a.p, s_b.p)
    np.testing.assert_array_equal(s_a.pdot, s_b.pdot)
    np.testing.assert_array_equal(s_a.pddot, s_b.pddot)

    res = solve_implicit(model, ops=ops, quiet=True)
    assert res.runtime["integrator"] == "Newmark"
    assert "rho_inf" not in res.runtime


def test_rho_inf_one_unforced_matches_newmark_and_conserves_energy():
    """On unforced linear systems, rho_inf=1.0 equals Newmark (0.25, 0.5) and conserves energy."""
    cfg = _coupled_damped_cfg(dt=2e-8, duration=2e-6, rho_inf=1.0, lossless=True)
    ops = assemble_sparse_operators(build_matrix_free_model(cfg))

    rng = np.random.default_rng(77)
    u0 = rng.standard_normal(ops.n_solid_dofs) * 1e-9
    p0 = rng.standard_normal(ops.n_fluid_dofs) * 1e3
    dt = 2e-8

    s_nm = ImplicitNewmarkStepper(ops, dt, use_model_forcing=False, initial={"u": u0, "p": p0})
    s_ga = ImplicitNewmarkStepper(
        ops, dt, use_model_forcing=False, initial={"u": u0, "p": p0}, rho_inf=1.0
    )

    def _tot_e(st: ImplicitNewmarkStepper) -> float:
        ek_s, ep_s = st.solid_energy()
        ep_f, ek_f = st.fluid_energy()
        return ek_s + ep_s + ep_f + ek_f

    e0 = _tot_e(s_ga)
    assert e0 > 0.0
    max_drift = 0.0
    for k in range(60):
        s_nm.step(k * dt)
        s_ga.step(k * dt)
        max_drift = max(max_drift, abs(_tot_e(s_ga) - e0) / e0)

    assert max_drift < 1e-12
    np.testing.assert_allclose(s_ga.u, s_nm.u, rtol=1e-12, atol=1e-12 * np.linalg.norm(s_nm.u))
    np.testing.assert_allclose(s_ga.p, s_nm.p, rtol=1e-12, atol=1e-12 * np.linalg.norm(s_nm.p))


@pytest.mark.parametrize("rho_inf", [0.0, 0.5, 0.8, 1.0])
def test_high_frequency_spectral_radius_and_nyquist_suppression(rho_inf):
    """High-frequency modal spectral radius equals rho_inf and stays unconditionally stable (<= 1)."""
    cfg = _closed_fluid_cavity_cfg(degree=2, nx=4, ny=3)
    ops = assemble_sparse_operators(build_matrix_free_model(cfg))
    eigvals, eigvecs = eigh(ops.K_p.toarray(), ops.M_p.toarray())
    omega_max = float(np.sqrt(eigvals[-1]))
    nyquist_mode = eigvecs[:, -1]

    # Probe high-frequency spectral radius at omega_max * dt = 500 via the exact 3x3 modal map
    # on [q, qdot, qddot] where p = q * mode (mode^T M mode = 1, mode^T K mode = omega_max^2).
    om = 500.0
    dt = om / omega_max
    M_mode = ops.M_p @ nyquist_mode
    A_modal = np.zeros((3, 3), dtype=np.float64)
    for col, (q0, qd0, qdd0) in enumerate(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))):
        st = ImplicitNewmarkStepper(ops, dt, use_model_forcing=False, rho_inf=rho_inf)
        st.p[:] = q0 * nyquist_mode
        st.pdot[:] = (qd0 / dt) * nyquist_mode
        st.pddot[:] = (qdd0 / (dt * dt)) * nyquist_mode
        st.step(0.0)
        A_modal[0, col] = float(M_mode @ st.p)
        A_modal[1, col] = float(M_mode @ st.pdot) * dt
        A_modal[2, col] = float(M_mode @ st.pddot) * (dt * dt)

    # Compare against the exact analytical Chung-Hulbert 3x3 single-DOF amplification matrix
    am = (2.0 * rho_inf - 1.0) / (rho_inf + 1.0)
    af = rho_inf / (rho_inf + 1.0)
    gam = 0.5 - am + af
    bet = 0.25 * (1.0 - am + af) ** 2
    L_ex = np.array([[1.0, 0.0, -bet], [0.0, 1.0, -gam], [(1.0 - af) * om * om, 0.0, 1.0 - am]])
    R_ex = np.array([[1.0, 1.0, 0.5 - bet], [0.0, 1.0, 1.0 - gam], [-af * om * om, 0.0, -am]])
    exact_sr = float(np.max(np.abs(np.linalg.eigvals(np.linalg.solve(L_ex, R_ex)))))

    spec_rad = float(np.max(np.abs(np.linalg.eigvals(A_modal))))
    assert spec_rad <= 1.0 + 1e-11
    assert spec_rad == pytest.approx(exact_sr, abs=1e-9)
    assert spec_rad == pytest.approx(rho_inf, abs=0.02)

    # Verify long-time decay matches spectral radius (accounting for step-1 velocity overshoot
    # of Generalized-alpha with nonzero a0 = -w^2 p0 at huge omega*dt = 500)
    st_run = ImplicitNewmarkStepper(
        ops, dt, use_model_forcing=False, initial={"p": nyquist_mode}, rho_inf=rho_inf
    )
    a0 = _modal_energy_amp(ops, st_run)
    amps = [a0]
    for k in range(60):
        st_run.step(k * dt)
        assert st_run.all_finite()
        amps.append(_modal_energy_amp(ops, st_run))
    if rho_inf == 1.0:
        assert amps[-1] == pytest.approx(a0, rel=1e-11)
    elif rho_inf == 0.0:
        assert amps[-1] < 1e-12 * a0
    else:
        assert amps[-1] < 0.05 * a0
        assert amps[-1] < amps[2] * (rho_inf + 0.05) ** 55


def test_nyquist_ringing_monotonic_suppression_vs_newmark():
    """rho_inf=0.5 damps Nyquist modal energy faster than rho_inf=0.8 and Newmark."""
    cfg = _closed_fluid_cavity_cfg(degree=2, nx=5, ny=3)
    ops = assemble_sparse_operators(build_matrix_free_model(cfg))
    eigvals, eigvecs = eigh(ops.K_p.toarray(), ops.M_p.toarray())
    omega_max = float(np.sqrt(eigvals[-1]))
    nyquist_mode = eigvecs[:, -1]
    dt = 50.0 / omega_max

    final_amps = {}
    a0 = None
    for label, ri in (("newmark", None), ("ga_08", 0.8), ("ga_05", 0.5)):
        st = ImplicitNewmarkStepper(
            ops, dt, use_model_forcing=False, initial={"p": nyquist_mode}, rho_inf=ri
        )
        a0 = _modal_energy_amp(ops, st)
        for k in range(40):
            st.step(k * dt)
        final_amps[label] = _modal_energy_amp(ops, st)

    assert a0 is not None and a0 > 0.0
    assert final_amps["newmark"] == pytest.approx(a0, rel=1e-11)
    assert final_amps["ga_08"] < 0.05 * final_amps["newmark"]
    assert final_amps["ga_05"] < 0.05 * final_amps["ga_08"]


@pytest.mark.parametrize("rho_inf", [0.0, 0.5, 0.8, 1.0])
def test_coupled_fluid_solid_second_order_temporal_convergence(rho_inf):
    """Strongly coupled damped fluid-solid Generalized-alpha achieves order > 1.95."""
    duration = 3.2e-6
    dt_base = 8.0e-8  # 40 steps -> factors 1, 2, 4, 16 give exact integer step counts!

    def _run(dt_val: float) -> np.ndarray:
        cfg = _coupled_damped_cfg(
            dt=dt_val,
            duration=duration,
            rho_inf=rho_inf,
            source_kind="traction",
            observable="pressure",
            sample_rate="200 MHz",
        )
        res = solve_implicit(build_matrix_free_model(cfg), quiet=True)
        assert res.runtime["integrator"] == "Generalized-alpha"
        assert res.runtime["rho_inf"] == pytest.approx(rho_inf)
        return res.histories["sensor_data_pressure"]

    p_ref = _run(dt_base / 16.0)
    errs = []
    for factor in (1, 2, 4):
        p_cur = _run(dt_base / factor)
        ref_aligned = p_ref[:: 16 // factor]
        assert p_cur.shape == ref_aligned.shape
        errs.append(float(np.linalg.norm(p_cur - ref_aligned) / np.linalg.norm(ref_aligned)))

    order = float(np.log2(errs[1] / errs[2]))
    assert errs[2] < 1e-2
    assert order > 1.95, f"rho_inf={rho_inf}: errs={errs}, order={order:.3f}"


def test_acoustic_pressure_dirichlet_lifting_second_order_at_rho_inf_half():
    """Exact nodal p_scale + t+(1-alpha_f)*dt lifting gives exact BC and 2nd-order fields & energy."""
    duration = 3.2e-6
    dt_base = 1.6e-7

    # 1. Sensor directly on driven top boundary (y = 0.002) must match exact prescribed g(t_now)
    cfg_bnd = _prescribed_duct_cfg(
        dt=dt_base,
        duration=duration,
        rho_inf=0.5,
        observable="pressure",
        sensor_y=0.002,
        sample_rate="200 MHz",
    )
    model_bnd = build_matrix_free_model(cfg_bnd)
    ops_bnd = assemble_sparse_operators(model_bnd)
    res_bnd = solve_implicit(model_bnd, ops=ops_bnd, quiet=True)
    assert ops_bnd.sens_pres_val is not None
    src_fn = _make_source_coeffs(model_bnd.cfg)
    expected_bnd = (
        np.array([src_fn(float(t))[0] for t in res_bnd.times])[:, None]
        * (ops_bnd.sens_pres_val[None, :])
    )
    peak_bnd = float(np.max(np.abs(expected_bnd)))
    assert peak_bnd > 0.0
    np.testing.assert_allclose(
        res_bnd.histories["sensor_data_pressure"],
        expected_bnd,
        rtol=1e-12,
        atol=1e-12 * peak_bnd,
    )

    # 2. Interior pressure, particle_velocity, and fluid_energy converge at order > 1.95
    for obs in ("pressure", "particle_velocity"):
        res_ref = solve_implicit(
            build_matrix_free_model(
                _prescribed_duct_cfg(
                    dt=dt_base / 16.0,
                    duration=duration,
                    rho_inf=0.5,
                    observable=obs,
                    sample_rate="200 MHz",
                )
            ),
            quiet=True,
        )
        key = "sensor_data_pressure" if obs == "pressure" else "sensor_data_vy"
        sig_errs = []
        e_errs = []
        for factor in (1, 2, 4):
            res_c = solve_implicit(
                build_matrix_free_model(
                    _prescribed_duct_cfg(
                        dt=dt_base / factor,
                        duration=duration,
                        rho_inf=0.5,
                        observable=obs,
                        sample_rate="200 MHz",
                    )
                ),
                quiet=True,
            )
            step_ratio = 16 // factor
            sig_c = res_c.histories[key]
            sig_r = res_ref.histories[key][::step_ratio]
            assert sig_c.shape == sig_r.shape
            sig_errs.append(float(np.linalg.norm(sig_c - sig_r) / np.linalg.norm(sig_r)))

            e_r = res_ref.fluid_energy[::step_ratio]
            e_errs.append(float(np.linalg.norm(res_c.fluid_energy - e_r) / np.linalg.norm(e_r)))

        sig_order = float(np.log2(sig_errs[1] / sig_errs[2]))
        e_order = float(np.log2(e_errs[1] / e_errs[2]))
        assert sig_order > 1.95, f"{obs} signal order={sig_order:.3f}, errs={sig_errs}"
        assert e_order > 1.95, f"{obs} energy order={e_order:.3f}, errs={e_errs}"


def test_rho_inf_validation_cli_and_config_roundtrip(tmp_path):
    """Validate rho_inf bounds, cross-checks, CLI flag, and dumped config round-trip."""
    base = {
        "solver": {"type": "implicit", "duration": 2e-6, "dt": 1e-7},
        "geometry": {"sensing_length": 0.01, "absorb_length": 0.002},
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "Aluminum",
                "thickness": 0.001,
                "rho": 2700.0,
                "E": 70e9,
                "nu": 0.33,
                "material_model": "isotropic",
            },
        },
        "excitation": {"f_center": 4e5},
        "mesh": {"nx": 8, "ny_per_region": [2], "degree": 2},
        "postprocess": {"run_postprocess": False},
        "output": {"output_dir": str(tmp_path / "run")},
    }

    for bad in (-0.1, 1.1, float("nan"), True):
        with pytest.raises(ValueError, match="rho_inf"):
            parse_and_resolve_config(
                custom_cfg={**base, "solver": {**base["solver"], "rho_inf": bad}}
            )

    # Explicit solver rejects rho_inf
    with pytest.raises(ValueError, match="implicit runs only"):
        parse_and_resolve_config(
            custom_cfg={**base, "solver": {"type": "explicit", "CFL": 0.8, "rho_inf": 0.8}}
        )

    # Conflicting explicit beta/gamma with rho_inf is rejected
    with pytest.raises(ValueError, match="sets beta and gamma automatically"):
        parse_and_resolve_config(
            custom_cfg={
                **base,
                "solver": {**base["solver"], "rho_inf": 0.5, "beta": 0.25, "gamma": 0.5},
            }
        )

    # CLI flag wiring + end-to-end run + dump/reload round-trip
    ns = cli.build_parser().parse_args(["-c", "dummy.yaml", "--rho-inf", "0.8"])
    assert ns.rho_inf == pytest.approx(0.8)

    cfg_ok = parse_and_resolve_config(
        custom_cfg={**base, "solver": {**base["solver"], "rho_inf": 0.8}}
    )
    assert cfg_ok["rho_inf"] == pytest.approx(0.8)
    # Chung-Hulbert values for rho_inf=0.8: alpha_m=1/3, alpha_f=4/9 -> gamma=11/18, beta=121/324
    assert cfg_ok["gamma_val"] == pytest.approx(11.0 / 18.0)
    assert cfg_ok["beta_val"] == pytest.approx((11.0 / 18.0 + 0.5) ** 2 / 4.0)

    dumped_path = tmp_path / "roundtrip.yaml"
    dump_config(cfg_ok, str(dumped_path))
    reloaded = parse_and_resolve_config(str(dumped_path))
    assert reloaded["rho_inf"] == pytest.approx(0.8)

    npz_path, _ = run_simulation(cfg=cfg_ok)
    saved = load_config(str(tmp_path / "run" / "simulation_config.yaml"))
    assert saved["runtime"]["integrator"] == "Generalized-alpha"
    assert saved["runtime"]["rho_inf"] == pytest.approx(0.8)
    with np.load(npz_path) as data:
        assert np.isfinite(data["sensor_data_y"]).all()
