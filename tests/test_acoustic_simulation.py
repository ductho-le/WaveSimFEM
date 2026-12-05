"""End-to-end acoustic field, boundary, and archive contracts."""

import numpy as np
import pytest

from wavesimfem import run_simulation
from wavesimfem.acoustics import acoustic_waveform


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
    from scipy.linalg import eigh
    from scipy.sparse import csr_matrix

    from wavesimfem.acoustic_time import CoupledNewmark
    from wavesimfem.acoustics import AcousticSampler, build_acoustic_problem
    from wavesimfem.config import parse_and_resolve_config

    cfg = parse_and_resolve_config(custom_cfg=small_config(tmp_path))
    with build_acoustic_problem(cfg) as problem:
        mass, stiffness = problem.operators.Mp, problem.operators.Kp
        m = csr_matrix(mass.getValuesCSR()[::-1], shape=mass.getSize()).toarray()
        k = csr_matrix(stiffness.getValuesCSR()[::-1], shape=stiffness.getSize()).toarray()
        eigenvalues, modes = eigh(k, m)
        mode = modes[:, np.flatnonzero(eigenvalues > 1)[0]]
        omega = np.sqrt(eigenvalues[np.flatnonzero(eigenvalues > 1)[0]])
        dt = 0.02 / omega
        with (
            CoupledNewmark(problem.operators, dt, initial={"p": mode}) as stepper,
            AcousticSampler(problem) as sampler,
        ):
            sampler.update(stepper, 0.0, 0.0)
            pressure, kinetic = sampler.fluid_energy()
            assert pressure == pytest.approx(0.5 * mode @ m @ mode, rel=1e-12)
            assert kinetic == 0
            for i in range(100):
                stepper.step(i * dt, dt)
            sampler.update(stepper, 100 * dt, 0.0)
            final_p, final_k = sampler.fluid_energy()
            assert final_k > 0
            assert final_p + final_k == pytest.approx(pressure, rel=1e-9)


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
    """Selecting a sensor region only changes acquisition, never the solid physics.

    Guards the shared traction footprint (Gaussian sigma = excitation_width / 3)
    and operators between the elastic and field-aware assembly paths.
    """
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
    assert np.linalg.norm(field - elastic) / np.linalg.norm(elastic) < 1e-6


def test_boundary_source_rejects_a_source_y_it_would_ignore(tmp_path):
    from wavesimfem.acoustics import build_acoustic_problem
    from wavesimfem.config import parse_and_resolve_config

    cfg = small_config(tmp_path, mixed=True)
    cfg.update(source_boundary="top", source_region="aluminium", source_y=0.0015)
    with pytest.raises(ValueError, match="does not apply to source_boundary 'top'"):
        build_acoustic_problem(parse_and_resolve_config(custom_cfg=cfg))


@pytest.mark.parametrize("precision", ["single", "double"])
def test_acoustic_array_precision_and_disk_history(tmp_path, precision):
    from wavesimfem import load_config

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
    from wavesimfem import (
        build_problem,
        parse_and_resolve_config,
        solve_explicit,
        solve_implicit,
    )

    problem = build_problem(parse_and_resolve_config(custom_cfg=small_config(tmp_path, solver)))
    try:
        result = (solve_explicit if solver == "explicit" else solve_implicit)(problem)
        assert np.max(np.abs(result.histories["sensor_data_pressure"])) > 0
        assert result.times[-1] == pytest.approx(problem.layout.duration)
        assert not (tmp_path / "sensor_data.npz").exists()
    finally:
        problem.destroy()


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
    # Kelvin-Voigt damping alters the coupled fluid response relative to the undamped solid.
    p_visco_on_aniso = np.column_stack(
        [np.interp(t_aniso, t_visco, p_visco[:, j]) for j in range(p_visco.shape[1])]
    )
    assert np.linalg.norm(p_visco_on_aniso - p_aniso) / np.linalg.norm(p_aniso) > 1e-3


def test_acoustic_device_policy_matches_elastic_solver(tmp_path):
    from wavesimfem.acoustics import build_acoustic_problem, solve_acoustic
    from wavesimfem.config import parse_and_resolve_config
    from wavesimfem.device import CPU_DEVICE

    cfg = small_config(tmp_path, "implicit")
    cfg.update(precision="single", duration=2e-6)
    problem = build_acoustic_problem(parse_and_resolve_config(custom_cfg=cfg))
    try:
        with pytest.raises(ValueError, match="single-process explicit array engine"):
            solve_acoustic(problem, device=CPU_DEVICE)
        # As in the elastic solver, the PETSc path ignores single precision.
        result = solve_acoustic(problem)
        assert result.runtime["engine"] == "petsc"
        assert "backend" not in result.runtime
        assert result.runtime["precision"] == "float64"
    finally:
        problem.destroy()


def test_separable_source_reproduces_physical_forcing(tmp_path):
    from wavesimfem.acoustics import _source_coefficients, build_acoustic_problem
    from wavesimfem.config import parse_and_resolve_config

    cfg = small_config(tmp_path)
    cfg.update(source_kind="acoustic_pressure", source_boundary="top", source_amplitude=2.0)
    cfg = parse_and_resolve_config(custom_cfg=cfg)
    problem = build_acoustic_problem(cfg)
    fs, fp = problem.operators.Ms.createVecRight(), problem.operators.Mp.createVecRight()
    try:
        t = 3.0e-6
        g, minus_ddg, minus_dg = _source_coefficients(cfg, t)
        assert (g, -minus_dg, -minus_ddg) == pytest.approx(
            tuple(2.0 * a for a in acoustic_waveform(t, cfg))
        )
        fs.set(0.0)
        fp.set(0.0)
        problem.forcing(t, fs, fp)
        assert np.isfinite(fp.array_r).all() and np.max(np.abs(fp.array_r)) > 0
        # A pure fluid has no solid block and a driven face lifts Mp, Dp, Kp.
        assert problem.forcing.solid == (None, None, None)
        assert problem.forcing.pressure[1] is not None
    finally:
        fs.destroy()
        fp.destroy()
        problem.destroy()


@pytest.mark.parametrize("observable", ["displacement", "velocity"])
def test_acoustic_pure_solid_device_ring_buffer_matches_petsc(tmp_path, monkeypatch, observable):
    from wavesimfem.acoustics import build_acoustic_problem, solve_acoustic
    from wavesimfem.config import parse_and_resolve_config
    from wavesimfem.device import CPU_DEVICE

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
    problem = build_acoustic_problem(parse_and_resolve_config(custom_cfg=cfg))
    try:
        arr_res = solve_acoustic(problem, device=CPU_DEVICE)
        # Explicit device=None selects the PETSc CoupledRK4 engine directly.
        petsc_res = solve_acoustic(problem, device=None)
        assert arr_res.runtime["engine"] == "scipy"
        assert "backend" not in arr_res.runtime
        assert arr_res.runtime["precision"] == "float64"
        assert petsc_res.runtime["engine"] == "petsc"
        assert petsc_res.runtime["precision"] == "float64"
        key_y = "sensor_data_y" if observable == "displacement" else "sensor_data_vy"
        peak = float(np.max(np.abs(petsc_res.histories[key_y])))
        assert peak > 0
        np.testing.assert_allclose(
            arr_res.histories[key_y],
            petsc_res.histories[key_y],
            rtol=1e-11,
            atol=1e-12 * peak,
        )
    finally:
        problem.destroy()


def test_direct_solvers_handle_write_vtx_with_none_output_dir(tmp_path, monkeypatch):
    from wavesimfem.acoustics import build_acoustic_problem, solve_acoustic
    from wavesimfem.config import parse_and_resolve_config
    from wavesimfem.solvers import build_problem, solve_explicit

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
            "write_vtx": True,
            "output_dir": None,
            "run_postprocess": False,
        }
    )
    prob_e = build_problem(cfg_elastic)
    solve_explicit(prob_e)
    assert (tmp_path / "results_wavesim_explicit" / "guided_wave.bp").exists()

    cfg_ac = parse_and_resolve_config(
        custom_cfg={
            **small_config(tmp_path),
            "write_vtx": True,
            "output_dir": None,
            "duration": 2e-6,
        }
    )
    prob_a = build_acoustic_problem(cfg_ac)
    try:
        res_a = solve_acoustic(prob_a, solver_type="implicit")
        assert "linear_solver" in res_a.runtime
        assert (tmp_path / "results_wavesim_implicit" / "acoustic_pressure.bp").exists()
    finally:
        prob_a.destroy()


def test_particle_velocity_probe_cell_interpolation_matches_full_mesh(tmp_path):
    from wavesimfem.acoustic_time import CoupledRK4
    from wavesimfem.acoustics import AcousticSampler, build_acoustic_problem
    from wavesimfem.config import parse_and_resolve_config

    cfg = small_config(tmp_path, mixed=True)
    cfg.update(sensor_observable="particle_velocity", sensor_y=0.0005)
    problem = build_acoustic_problem(parse_and_resolve_config(custom_cfg=cfg))
    stepper = CoupledRK4(problem.operators, forcing=problem.forcing)
    sampler = AcousticSampler(problem)
    try:
        dt = 0.5 * stepper.stable_dt()
        for i in range(10):
            stepper.step(i * dt, dt)
        sampled = sampler.update(stepper, 10 * dt, 0.0)
        # Full-mesh interpolation must match restricted cells0 interpolation identically.
        sampler.fluid_velocity.interpolate(sampler.velocity_expression)
        sampler.fluid_velocity.x.scatter_forward()
        expected = problem.probes.sample(sampler.fluid_velocity)
        np.testing.assert_allclose(sampled, expected, rtol=1e-14, atol=1e-18)
        # Skipping sensors avoids sampling while updating only requested fields.
        empty = sampler.update(
            stepper, 10 * dt, 0.0, need_sensors=False, need_energy=False, need_vtx=False
        )
        assert empty.shape == (0, 2)
    finally:
        sampler.destroy()
        stepper.destroy()
        problem.destroy()


@pytest.mark.parametrize(
    "observable,sensor_y",
    [("pressure", 0.0005), ("displacement", 0.002), ("velocity", 0.002)],
)
def test_coupled_acoustic_device_recorder_matches_petsc_without_host_sync(
    tmp_path, monkeypatch, observable, sensor_y
):
    from wavesimfem.acoustics import AcousticSampler, build_acoustic_problem, solve_acoustic
    from wavesimfem.config import parse_and_resolve_config
    from wavesimfem.device import CPU_DEVICE

    cfg = small_config(tmp_path, mixed=True)
    cfg.update(
        sensor_observable=observable,
        sensor_y=sensor_y,
        duration=1.2e-5,
        absorb_alpha=0.0,
        absorb_beta=0.0,
    )
    problem = build_acoustic_problem(parse_and_resolve_config(custom_cfg=cfg))
    try:
        update_calls = []
        orig_update = AcousticSampler.update

        def tracked_update(self, *args, **kwargs):
            update_calls.append(args[1])
            return orig_update(self, *args, **kwargs)

        monkeypatch.setattr(AcousticSampler, "update", tracked_update)
        arr_res = solve_acoustic(problem, device=CPU_DEVICE)
        # Only t=0 uses AcousticSampler.update; all stepped samples run on device.
        assert update_calls == [0.0]

        monkeypatch.setattr(AcousticSampler, "update", orig_update)
        petsc_res = solve_acoustic(problem, device=None)
        for key in arr_res.histories:
            assert np.max(np.abs(petsc_res.histories[key])) > 0
            np.testing.assert_allclose(
                arr_res.histories[key], petsc_res.histories[key], rtol=1e-11, atol=1e-16
            )
        assert np.max(petsc_res.fluid_energy) > 0
        np.testing.assert_allclose(
            arr_res.fluid_energy, petsc_res.fluid_energy, rtol=1e-11, atol=1e-16
        )
    finally:
        problem.destroy()


@pytest.mark.parametrize(
    "precision,rtol,atol_rel", [("double", 1e-11, 1e-12), ("single", 2e-5, 1e-5)]
)
def test_prescribed_pressure_device_recorder_multi_flush_matches_petsc(
    tmp_path, monkeypatch, precision, rtol, atol_rel
):
    from wavesimfem import storage
    from wavesimfem.acoustics import build_acoustic_problem, solve_acoustic
    from wavesimfem.config import parse_and_resolve_config
    from wavesimfem.device import CPU_DEVICE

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
    problem = build_acoustic_problem(parse_and_resolve_config(custom_cfg=raw))
    try:
        # Force frequent ring-buffer flushes (chunk_rows ~ 5)
        monkeypatch.setattr(storage, "HISTORY_CHUNK_BYTES", 256)
        with storage.HistoryStore("disk", tmp_path) as store:
            arr_res = solve_acoustic(problem, device=CPU_DEVICE, history_store=store)
            arr_p = np.array(arr_res.histories["sensor_data_pressure"], copy=True)
            arr_e = arr_res.fluid_energy.copy()
        petsc_res = solve_acoustic(problem, device=None)
        petsc_p = petsc_res.histories["sensor_data_pressure"]
        assert np.max(np.abs(petsc_p[:, 0])) > 1e4  # driven boundary sensor is active
        assert np.max(np.abs(petsc_p[:, 1:])) > 0
        np.testing.assert_allclose(
            arr_p, petsc_p, rtol=rtol, atol=atol_rel * np.max(np.abs(petsc_p))
        )
        np.testing.assert_allclose(
            arr_e,
            petsc_res.fluid_energy,
            rtol=rtol,
            atol=atol_rel * np.max(petsc_res.fluid_energy),
        )
    finally:
        problem.destroy()


def test_device_recorder_stays_active_with_vtx_snapshots(tmp_path, monkeypatch):
    """write_vtx=True keeps on-device sensor recording active and only syncs on snapshot steps."""
    import dolfinx

    if not getattr(dolfinx, "has_adios2", False):
        pytest.skip("DOLFINx built without ADIOS2 support")
    from wavesimfem.acoustics import AcousticSampler, build_acoustic_problem, solve_acoustic
    from wavesimfem.config import parse_and_resolve_config
    from wavesimfem.device import CPU_DEVICE

    cfg = small_config(tmp_path, mixed=True)
    cfg.update(
        sensor_observable="pressure",
        sensor_y=0.0005,
        duration=1.2e-5,
        write_vtx=True,
        target_snapshots=3,
    )
    with build_acoustic_problem(parse_and_resolve_config(custom_cfg=cfg)) as problem:
        sampler_calls = []
        orig_update = AcousticSampler.update

        def tracked_update(self, *args, **kwargs):
            sampler_calls.append(kwargs)
            return orig_update(self, *args, **kwargs)

        monkeypatch.setattr(AcousticSampler, "update", tracked_update)
        arr_res = solve_acoustic(problem, device=CPU_DEVICE)
        # Fewer sampler calls than recorded samples: sensor steps stayed on-device.
        assert 1 <= len(sampler_calls) < len(arr_res.times)
        # Snapshot calls after t=0 must disable sensor and energy sampling on host.
        assert all(
            call.get("need_sensors") is False
            and call.get("need_energy") is False
            and call.get("need_vtx") is True
            for call in sampler_calls[1:]
        )
        assert (tmp_path / "acoustic_pressure.bp").is_dir()
        assert (tmp_path / "solid_displacement.bp").is_dir()


def test_acoustic_damping_limited_step_logs_warning_and_bounds(tmp_path, capsys):
    cfg = small_config(tmp_path)
    cfg.update(absorb_length=0.003, absorb_alpha=5e6, absorb_beta=1e-5, duration=2e-6)
    run_simulation(cfg=cfg)
    from wavesimfem import load_config

    runtime = load_config(str(tmp_path / "simulation_config.yaml"))["runtime"]
    assert "stiffness_bound" in runtime and "damping_bound" in runtime
    assert "Damping limits the explicit step" in capsys.readouterr().out


def test_run_acoustic_simulation_accepts_raw_config_without_summary_or_output_dir(
    tmp_path, monkeypatch
):
    import copy

    import wavesimfem

    monkeypatch.chdir(tmp_path)
    raw = small_config(tmp_path)
    raw.pop("output_dir", None)
    snapshot = copy.deepcopy(raw)
    path, out_dir = wavesimfem.run_acoustic_simulation(raw)
    assert raw == snapshot
    assert out_dir == "results_wavesim_explicit"
    assert (tmp_path / out_dir / "sensor_data.npz").is_file()
    assert str(path).endswith("sensor_data.npz")
