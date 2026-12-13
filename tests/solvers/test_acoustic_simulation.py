"""End-to-end acoustic field, boundary, energy, and archive contracts."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from scipy.linalg import eigh

from wavesimfem import (
    build_problem,
    load_config,
    parse_and_resolve_config,
    run_simulation,
    solve_explicit,
    solve_explicit_csr,
    solve_implicit,
)
from wavesimfem.device import CPU_DEVICE
from wavesimfem.implicit import ImplicitNewmarkStepper
from wavesimfem.sources import acoustic_waveform
from wavesimfem.sparse_ops import assemble_sparse_operators


def small_config(tmp_path, solver="explicit", mixed=False):
    fluid = {"name": "water", "thickness": 0.001, "rho": 1000.0, "c": 1500.0}
    solid = {"name": "aluminium", "thickness": 0.001, "rho": 2700.0, "E": 70e9, "nu": 0.33}
    return {
        "solver_type": solver,
        "device": "cpu",
        "CFL": 0.6,
        "sensing_length": 0.01,
        "absorb_length": 0.003,
        "f_center": 1e5,
        "source_x": 0.004,
        "sensor_offset": 0.001,
        "sensor_pitch": 0.001,
        "n_sensors": 4,
        "duration": 2e-5,
        "nx": 12,
        "ny_per_region": [2, 2] if mixed else [2],
        "degree": 1,
        "run_postprocess": False,
        "output_dir": str(tmp_path),
        "structure_mode": "N_layers",
        "layers": [fluid, solid] if mixed else [fluid],
        "source_kind": "traction" if mixed else "acoustic_normal_acceleration",
        "source_amplitude": None if mixed else 1.0,
        "absorb_alpha": 0.0,
        "absorb_beta": 0.0,
    }


@pytest.mark.parametrize("solver", ["explicit", "implicit"])
@pytest.mark.parametrize(
    "observable", ["pressure", "particle_velocity", "displacement", "velocity"]
)
def test_acoustic_observable_archive(tmp_path, solver, observable):
    cfg = small_config(tmp_path, solver, mixed=True)
    cfg.update(
        sensor_observable=observable,
        sensor_y=0.0005 if observable in ("pressure", "particle_velocity") else 0.0015,
    )
    path, _ = run_simulation(cfg=cfg)
    key = {
        "pressure": "sensor_data_pressure",
        "particle_velocity": "sensor_data_vy",
        "displacement": "sensor_data_y",
        "velocity": "sensor_data_vy",
    }[observable]
    with np.load(path, allow_pickle=False) as data:
        assert int(data["schema_version"]) == 2
        assert str(data["sensor_observable"]) == observable
        assert np.isfinite(data[key]).all()
        assert np.max(np.abs(data[key])) > 0
        assert data[key].shape == (len(data["times"]), 4)
        assert data["times"][-1] == pytest.approx(cfg["duration"])
        if observable != "displacement":
            assert "sensor_data_y" not in data


@pytest.mark.parametrize("solver", ["explicit", "implicit"])
def test_prescribed_pressure_and_release(tmp_path, solver):
    cfg = small_config(tmp_path, solver)
    cfg.update(
        source_kind="acoustic_pressure",
        source_amplitude=100.0,
        source_type="tone_burst",
        n_cycles=2,
        acoustic_boundaries={"bottom": "pressure_release"},
        sensor_y=0.001,
    )
    path, _ = run_simulation(cfg=cfg)
    with np.load(path) as data:
        # FE interpolation on the driven face reproduces its nodal interpolant (bounded by source_amplitude).
        p = data["sensor_data_pressure"]
        assert np.isfinite(p).all()
        peak = float(np.max(np.abs(p)))
        assert 0.5 < peak <= 100.0 * (1.0 + 1e-6)
        assert "c_T" not in data
        # Pressure-release bottom boundary must stay identically zero when sampled there.
    cfg_bot = dict(cfg, output_dir=str(tmp_path / "bottom"), sensor_y=0.0)
    path_bot, _ = run_simulation(cfg=cfg_bot)
    with np.load(path_bot) as data:
        np.testing.assert_allclose(data["sensor_data_pressure"], 0.0, atol=1e-12)


def test_acoustic_waveform_rest_compatibility_and_derivatives():
    cfg = {"f_center": 1.0, "source_type": "ricker"}
    assert acoustic_waveform(0.0, cfg) == (0.0, 0.0, 0.0)
    for t in (0.1, 0.5, 1.2):
        h = 1e-5
        f, d, dd = acoustic_waveform(t, cfg)
        lo, hi = acoustic_waveform(t - h, cfg)[0], acoustic_waveform(t + h, cfg)[0]
        assert d == pytest.approx((hi - lo) / (2 * h), rel=2e-5)
        assert dd == pytest.approx((hi - 2 * f + lo) / h**2, rel=2e-5, abs=1e-7)


def test_physical_pressure_velocity_energy_is_conserved(tmp_path):
    cfg = parse_and_resolve_config(custom_cfg=small_config(tmp_path))
    model = build_problem(cfg)
    ops = assemble_sparse_operators(model)
    m = ops.M_p.toarray()
    k = ops.K_p.toarray()
    eigenvalues, modes = eigh(k, m)
    idx = int(np.flatnonzero(eigenvalues > 1.0)[0])
    mode = modes[:, idx]
    omega = float(np.sqrt(eigenvalues[idx]))
    dt = 0.02 / omega

    stepper = ImplicitNewmarkStepper(ops, dt, use_model_forcing=False, initial={"p": mode})
    e_p0, e_k0 = stepper.fluid_energy()
    assert e_p0 == pytest.approx(0.5 * mode @ m @ mode, rel=1e-12)
    assert e_k0 == 0.0
    for i in range(100):
        stepper.step(i * dt)
    final_p, final_k = stepper.fluid_energy()
    assert final_k > 0.0
    assert final_p + final_k == pytest.approx(e_p0, rel=1e-12)


@pytest.mark.parametrize("observable", ["pressure", "particle_velocity"])
def test_acoustic_analysis_uses_physical_units(tmp_path, monkeypatch, observable):
    from wavesimfem.analysis import plot_full_analysis, plot_quick_overview
    from wavesimfem.characterisation import write_characterisation

    times = np.arange(256) * 1e-7
    x = np.arange(8) * 0.001
    signal = np.sin(2 * np.pi * 5e5 * times[:, None] - 1000 * x[None, :])
    fields = (
        {"sensor_data_pressure": signal}
        if observable == "pressure"
        else {"sensor_data_vx": signal, "sensor_data_vy": signal}
    )
    path = tmp_path / "sensor_data.npz"
    np.savez(
        path,
        times=times,
        sensor_x=x,
        f_center=5e5,
        c_L=1500.0,
        is_fluid_top=True,
        c_fluid=1500.0,
        sensor_observable=observable,
        sensor_units="Pa" if observable == "pressure" else "m/s",
        **fields,
    )
    labels = []

    def capture(figure, *args, **kwargs):
        labels.extend(a.get_ylabel() for a in figure.axes)

    monkeypatch.setattr("matplotlib.figure.Figure.savefig", capture)
    plot_full_analysis(str(path), str(tmp_path), formats=["png"])
    plot_quick_overview(
        times, x, signal, 5e5, 0.0, str(tmp_path / "quick.png"), observable=observable
    )
    report = write_characterisation(path, tmp_path, formats=["png"])
    assert report["amplitude_units"] == ("Pa" if observable == "pressure" else "m/s")
    assert "peak_envelope_m" not in report["receivers"][0]
    assert not any("Displacement" in label for label in labels)
    if observable == "pressure":
        assert "particle_motion" not in report["figure_notes"]
        assert any("Pa" in label for label in labels)


@pytest.mark.parametrize("solver", ["explicit", "implicit"])
def test_pure_solid_velocity_uses_no_pressure_unknowns(tmp_path, solver):
    cfg = small_config(tmp_path, solver, mixed=True)
    cfg.update(layers=cfg["layers"][1:], ny_per_region=[2], sensor_observable="velocity")
    path, _ = run_simulation(cfg=cfg)
    with np.load(path) as data:
        assert not bool(data["has_acoustic"])
        assert "sensor_data_y" not in data
        assert str(data["sensor_units"]) == "m/s"
        assert np.max(np.abs(data["sensor_data_vy"])) > 0
        assert np.all(data["fluid_pressure_energy"] == 0)


@pytest.mark.parametrize("solver", ["explicit", "implicit"])
def test_field_aware_solid_path_matches_elastic_solver(tmp_path, solver):
    """Selecting a sensor region only changes acquisition, never the solid physics."""
    cfg = small_config(tmp_path, solver, mixed=True)
    cfg.update(layers=cfg["layers"][1:], ny_per_region=[2], excitation_width=0.002)
    histories = []
    for name, extra in (("elastic", {}), ("field", {"sensor_region": "aluminium"})):
        path, _ = run_simulation(cfg=dict(cfg, output_dir=str(tmp_path / name), **extra))
        with np.load(path) as data:
            schema = int(data["schema_version"]) if "schema_version" in data else 1
            assert schema == (2 if name == "field" else 1)
            histories.append((data["times"].copy(), data["sensor_data_y"].copy()))
    (t_elastic, elastic), (t_field, field) = histories
    np.testing.assert_allclose(t_field, t_elastic, rtol=1e-12, atol=0)
    assert np.max(np.abs(elastic)) > 0
    assert np.linalg.norm(field - elastic) / np.linalg.norm(elastic) < 1e-12


def test_boundary_source_rejects_a_source_y_it_would_ignore(tmp_path):
    cfg = small_config(tmp_path, mixed=True)
    cfg.update(source_boundary="top", source_region="aluminium", source_y=0.0015)
    with pytest.raises(ValueError, match="does not apply to source_boundary 'top'"):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.parametrize("precision", ["single", "double"])
def test_acoustic_array_precision_and_disk_history(tmp_path, precision):
    cfg = small_config(tmp_path)
    cfg.update(precision=precision, history_storage="disk")
    path, _ = run_simulation(cfg=cfg)
    expected_precision = "float32" if precision == "single" else "float64"
    expected_dtype = np.float32 if precision == "single" else np.float64
    saved = load_config(str(tmp_path / "simulation_config.yaml"))
    assert saved["runtime"]["engine"] == "scipy"
    assert saved["runtime"]["precision"] == expected_precision
    assert "backend" not in saved["runtime"]
    with np.load(path) as data:
        assert data["sensor_data_pressure"].dtype == expected_dtype
        assert np.isfinite(data["sensor_data_pressure"]).all()
        assert np.max(np.abs(data["sensor_data_pressure"])) > 0
    assert not list(tmp_path.glob(".wavesim-history-*"))


@pytest.mark.parametrize("solver", ["explicit", "implicit"])
def test_public_build_and_solve_acoustic_api(tmp_path, solver):
    problem = build_problem(parse_and_resolve_config(custom_cfg=small_config(tmp_path, solver)))
    result = (solve_explicit if solver == "explicit" else solve_implicit)(problem)
    assert np.max(np.abs(result.histories["sensor_data_pressure"])) > 0
    assert result.times[-1] == pytest.approx(problem.layout.duration)
    assert not (tmp_path / "sensor_data.npz").exists()


def test_acoustic_coupling_preserves_general_solid_constitutive_models(tmp_path):
    """Isotropic-equivalent anisotropic tensor matches isotropic; viscoelastic attenuates."""
    iso_cfg = small_config(tmp_path / "iso", mixed=True)
    iso_cfg.update(sensor_observable="pressure", sensor_y=0.0005)
    iso_path, _ = run_simulation(cfg=iso_cfg)
    with np.load(iso_path) as data:
        p_iso = data["sensor_data_pressure"].copy()
    assert np.isfinite(p_iso).all() and np.max(np.abs(p_iso)) > 0

    young, nu = 70e9, 0.33
    mu = young / (2 * (1 + nu))
    lam = young * nu / ((1 + nu) * (1 - 2 * nu))
    tensor = [lam + 2 * mu, lam, 0.0, lam + 2 * mu, 0.0, mu]

    aniso_cfg = small_config(tmp_path / "aniso", mixed=True)
    aniso_cfg["layers"][1] = {
        "name": "solid",
        "thickness": 0.001,
        "rho": 2700.0,
        "material_model": "anisotropic",
        "C": tensor,
    }
    aniso_cfg.update(sensor_observable="pressure", sensor_y=0.0005)
    aniso_path, _ = run_simulation(cfg=aniso_cfg)
    with np.load(aniso_path) as data:
        t_aniso = data["times"].copy()
        p_aniso = data["sensor_data_pressure"].copy()
    np.testing.assert_allclose(p_aniso, p_iso, rtol=1e-11, atol=1e-12 * np.max(np.abs(p_iso)))

    visco_cfg = small_config(tmp_path / "visco", mixed=True)
    visco_cfg["layers"][1] = {
        "name": "solid",
        "thickness": 0.001,
        "rho": 2700.0,
        "material_model": "viscoelastic",
        "C": tensor,
        "Cv": [value * 1e-8 for value in tensor],
    }
    visco_cfg.update(sensor_observable="pressure", sensor_y=0.0005)
    visco_path, _ = run_simulation(cfg=visco_cfg)
    with np.load(visco_path) as data:
        t_visco = data["times"].copy()
        p_visco = data["sensor_data_pressure"].copy()
    assert np.isfinite(p_visco).all() and np.max(np.abs(p_visco)) > 0
    p_visco_on_aniso = np.column_stack(
        [np.interp(t_aniso, t_visco, p_visco[:, j]) for j in range(p_visco.shape[1])]
    )
    assert np.linalg.norm(p_visco_on_aniso - p_aniso) / np.linalg.norm(p_aniso) > 1e-3


def test_implicit_solver_uses_float64_and_scipy_engine(tmp_path):
    cfg = small_config(tmp_path, "implicit")
    cfg.update(precision="single", duration=2e-6)
    problem = build_problem(parse_and_resolve_config(custom_cfg=cfg))
    result = solve_implicit(problem)
    assert result.runtime["engine"] == "scipy"
    assert "backend" not in result.runtime
    assert result.runtime["precision"] == "float64"
    assert "SuperLU" in result.runtime["linear_solver"]


@pytest.mark.parametrize("observable", ["displacement", "velocity"])
def test_pure_solid_csr_matches_matrix_free(tmp_path, observable):
    cfg = {
        "solver_type": "explicit",
        "device": "cpu",
        "CFL": 0.6,
        "sensing_length": 0.01,
        "absorb_length": 0.002,
        "f_center": 1e5,
        "source_x": 0.004,
        "sensor_offset": 0.001,
        "sensor_pitch": 0.001,
        "n_sensors": 4,
        "duration": 1.5e-5,
        "nx": 10,
        "ny_per_region": [2],
        "degree": 1,
        "run_postprocess": False,
        "structure_mode": "1_layer",
        "single_layer": {
            "name": "aluminium",
            "thickness": 0.001,
            "material_model": "isotropic",
            "rho": 2700.0,
            "E": 70e9,
            "nu": 0.33,
        },
        "source_kind": "traction",
        "sensor_observable": observable,
        "absorb_alpha": 0.0,
        "absorb_beta": 0.0,
    }
    problem = build_problem(parse_and_resolve_config(custom_cfg=cfg))
    csr_res = solve_explicit_csr(problem, device=CPU_DEVICE)
    mf_res = solve_explicit(problem, device=CPU_DEVICE, engine="matrix_free")
    assert csr_res.runtime["engine"] == "scipy"
    assert mf_res.runtime["engine"] == "matrix_free_cpu"
    assert csr_res.runtime["precision"] == "float64"
    key_y = "sensor_data_y" if observable == "displacement" else "sensor_data_vy"
    csr_y = csr_res.histories[key_y] if hasattr(csr_res, "histories") else csr_res.sensor_data_y
    mf_y = mf_res.histories[key_y] if hasattr(mf_res, "histories") else mf_res.sensor_data_y
    peak = float(np.max(np.abs(csr_y)))
    assert peak > 0
    np.testing.assert_allclose(mf_y, csr_y, rtol=1e-11, atol=1e-12 * peak)


def test_direct_solvers_handle_write_vtk_with_none_output_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg_elastic = parse_and_resolve_config(
        custom_cfg={
            "solver_type": "explicit",
            "device": "cpu",
            "CFL": 0.6,
            "sensing_length": 0.01,
            "absorb_length": 0.002,
            "f_center": 1e5,
            "n_sensors": 3,
            "duration": 2e-6,
            "nx": 8,
            "ny_per_region": [2],
            "degree": 1,
            "structure_mode": "1_layer",
            "single_layer": {
                "name": "aluminium",
                "thickness": 0.001,
                "material_model": "isotropic",
                "rho": 2700.0,
                "E": 70e9,
                "nu": 0.33,
            },
            "write_vtk": True,
            "output_dir": None,
            "run_postprocess": False,
        }
    )
    prob_e = build_problem(cfg_elastic)
    solve_explicit(prob_e)
    assert (tmp_path / "results_wavesim_explicit" / "solid_wavefield.pvd").is_file()

    cfg_ac = parse_and_resolve_config(
        custom_cfg={
            **small_config(tmp_path),
            "write_vtk": True,
            "output_dir": None,
            "duration": 2e-6,
        }
    )
    prob_a = build_problem(cfg_ac)
    res_a = solve_implicit(prob_a)
    assert "linear_solver" in res_a.runtime
    assert (tmp_path / "results_wavesim_implicit" / "fluid_pressure.pvd").is_file()


@pytest.mark.parametrize(
    "precision,rtol,atol_rel", [("double", 1e-11, 1e-12), ("single", 2e-5, 1e-5)]
)
def test_prescribed_pressure_csr_multi_flush_matches_matrix_free(
    tmp_path, monkeypatch, precision, rtol, atol_rel
):
    from wavesimfem import storage

    raw = {
        "solver": {
            "type": "explicit",
            "device": "cpu",
            "precision": precision,
            "CFL": 0.5,
            "duration": 1.2e-5,
        },
        "output": {"history_storage": "disk"},
        "geometry": {"sensing_length": 0.015, "absorb_length": 0.0},
        "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "water",
                "thickness": 0.003,
                "rho": 1000.0,
                "c": 1500.0,
                "material_model": "fluid",
            },
        },
        "acoustic_boundaries": {"right": "pressure_release"},
        "excitation": {
            "source_kind": "acoustic_pressure",
            "source_boundary": "left",
            "source_region": "water",
            "source_amplitude": 5e4,
            "source_type": "tone_burst",
            "n_cycles": 3,
            "f_center": 2e5,
        },
        "mesh": {"nx": 16, "ny_per_region": [3], "degree": 2, "max_frequency": 4e5},
        # First sensor lies directly on the driven x=0 boundary to exercise s_prescribed.
        "sensors": {
            "observable": "pressure",
            "n_sensors": 4,
            "sensor_offset": 0.0,
            "sensor_pitch": 0.003,
        },
        "postprocess": {"run_postprocess": False},
    }
    from wavesimfem import solvers as solvers_mod

    problem = build_problem(parse_and_resolve_config(custom_cfg=raw))
    monkeypatch.setattr(storage, "HISTORY_CHUNK_BYTES", 256)
    flushes = {"count": 0}
    orig_integrate = solvers_mod.integrate_coupled_explicit_rk4

    def _spy_integrate(*args, **kwargs):
        assert kwargs["history_chunk_bytes"] == 256
        flushes["count"] += 1
        return orig_integrate(*args, **kwargs)

    monkeypatch.setattr(solvers_mod, "integrate_coupled_explicit_rk4", _spy_integrate)
    with storage.HistoryStore("disk", tmp_path) as store:
        csr_res = solve_explicit_csr(problem, device=CPU_DEVICE, history_store=store)
        csr_p = np.array(csr_res.histories["sensor_data_pressure"], copy=True)
        csr_e = csr_res.fluid_energy.copy()
    assert flushes["count"] == 1
    problem_ref = build_problem(
        parse_and_resolve_config(
            custom_cfg={**raw, "solver": {**raw["solver"], "precision": "double"}}
        )
    )
    mf_res = solve_explicit(problem_ref, device=CPU_DEVICE, engine="matrix_free")
    mf_p = mf_res.histories["sensor_data_pressure"]
    assert np.max(np.abs(mf_p[:, 0])) > 1e4  # driven boundary sensor is active
    assert np.max(np.abs(mf_p[:, 1:])) > 0
    np.testing.assert_allclose(csr_p, mf_p, rtol=rtol, atol=atol_rel * np.max(np.abs(mf_p)))
    np.testing.assert_allclose(
        csr_e, mf_res.fluid_energy, rtol=rtol, atol=atol_rel * np.max(mf_res.fluid_energy)
    )


def test_acoustic_damping_limited_step_logs_warning_and_bounds(tmp_path, capsys):
    cfg = small_config(tmp_path)
    cfg.update(absorb_length=0.003, absorb_alpha=5e6, absorb_beta=1e-5, duration=2e-6)
    run_simulation(cfg=cfg)
    runtime = load_config(str(tmp_path / "simulation_config.yaml"))["runtime"]
    assert "stiffness_bound" in runtime and "damping_bound" in runtime
    assert "Damping limits the explicit step" in capsys.readouterr().out


def test_run_simulation_accepts_raw_acoustic_config_without_output_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = small_config(tmp_path)
    raw.pop("output_dir", None)
    snapshot = copy.deepcopy(raw)
    path, out_dir = run_simulation(cfg=raw)
    assert raw == snapshot
    assert out_dir == "results_wavesim_explicit"
    assert (tmp_path / out_dir / "sensor_data.npz").is_file()
    assert str(path).endswith("sensor_data.npz")


def test_integrate_coupled_explicit_rk4_validation_and_no_p_int_parity(tmp_path):
    from wavesimfem.solvers_gpu import integrate_coupled_explicit_rk4, make_backend

    cfg = parse_and_resolve_config(custom_cfg=small_config(tmp_path))
    model = build_problem(cfg)
    ops = assemble_sparse_operators(model)
    backend = make_backend(CPU_DEVICE, "double")

    with pytest.raises(ValueError, match="dt must be finite and positive"):
        integrate_coupled_explicit_rk4(ops, 0.0, 4, backend)
    with pytest.raises(ValueError, match="n_steps must be an integer >= 1"):
        integrate_coupled_explicit_rk4(ops, 1e-8, 0, backend)

    # record_energy=False on pressure observable skips p_int and matches record_energy=True exactly
    res_on = integrate_coupled_explicit_rk4(
        ops, 1e-8, 8, backend, sample_every=2, record_energy=True
    )
    res_off = integrate_coupled_explicit_rk4(
        ops, 1e-8, 8, backend, sample_every=2, record_energy=False
    )
    np.testing.assert_array_equal(res_on.histories[0], res_off.histories[0])
    assert np.any(res_on.fluid_energy > 0.0) and np.all(res_off.fluid_energy == 0.0)
