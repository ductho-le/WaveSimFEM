"""End-to-end CPU matrix-free explicit RK4, central_diff, and CLI tests."""

from __future__ import annotations

import numpy as np
import pytest

from wavesimfem import (
    build_matrix_free_model,
    load_config,
    matrix_free_gershgorin_bounds,
    parse_and_resolve_config,
    run_matrix_free_simulation,
    run_simulation,
    solve_matrix_free,
)

from ._helpers import _base_plate_cfg, _pure_fluid_prescribed_cfg, _trilayer_coupled_cfg


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("source_type", ["ricker", "tone_burst"])
def test_solid_plate_end_to_end_parity_vs_csr(tmp_path, degree, source_type):
    cfg_csr = _base_plate_cfg(tmp_path / "csr", degree=degree)
    cfg_csr["source_type"] = source_type
    cfg_csr["engine"] = "csr"
    npz_csr, _ = run_simulation(cfg=cfg_csr)

    cfg_mf = _base_plate_cfg(tmp_path / "mf", degree=degree)
    cfg_mf["source_type"] = source_type
    cfg_mf["engine"] = "matrix_free"
    npz_mf, _ = run_simulation(cfg=cfg_mf)

    saved_mf = load_config(str(tmp_path / "mf" / "simulation_config.yaml"))
    assert saved_mf["runtime"]["engine"] == "matrix_free_cpu"
    assert saved_mf["runtime"]["step_bound"] == "gershgorin"

    with np.load(npz_csr) as d_csr, np.load(npz_mf) as d_mf:
        assert int(d_mf["schema_version"]) == 1
        assert d_mf["dt"] == pytest.approx(d_csr["dt"], rel=1e-12)
        np.testing.assert_allclose(d_mf["times"], d_csr["times"], rtol=1e-13, atol=0.0)
        scale_x = max(float(np.max(np.abs(d_csr["sensor_data_x"]))), 1e-20)
        scale_y = max(float(np.max(np.abs(d_csr["sensor_data_y"]))), 1e-20)
        assert scale_y > 0.0
        np.testing.assert_allclose(
            d_mf["sensor_data_x"], d_csr["sensor_data_x"], rtol=1e-11, atol=1e-12 * scale_x
        )
        np.testing.assert_allclose(
            d_mf["sensor_data_y"], d_csr["sensor_data_y"], rtol=1e-11, atol=1e-12 * scale_y
        )


@pytest.mark.parametrize(
    "observable,sensor_y,sensor_region",
    [
        ("velocity", 0.001, "plate"),
        ("displacement", 0.0005, "plate"),
        ("pressure", -0.0006, "water_bot"),
        ("particle_velocity", 0.0016, "oil_top"),
    ],
)
def test_coupled_trilayer_all_observables_and_fluid_energy_match_csr(
    tmp_path, observable, sensor_y, sensor_region
):
    cfg_csr = _trilayer_coupled_cfg(tmp_path / "csr", degree=2)
    cfg_csr.update(
        sensor_observable=observable,
        sensor_y=sensor_y,
        sensor_region=sensor_region,
        engine="csr",
    )
    npz_csr, _ = run_simulation(cfg=cfg_csr)

    cfg_mf = _trilayer_coupled_cfg(tmp_path / "mf", degree=2)
    cfg_mf.update(
        sensor_observable=observable,
        sensor_y=sensor_y,
        sensor_region=sensor_region,
        engine="matrix_free",
    )
    npz_mf, _ = run_simulation(cfg=cfg_mf)

    keys = {
        "pressure": ("sensor_data_pressure",),
        "displacement": ("sensor_data_x", "sensor_data_y"),
        "velocity": ("sensor_data_vx", "sensor_data_vy"),
        "particle_velocity": ("sensor_data_vx", "sensor_data_vy"),
    }[observable]

    with np.load(npz_csr) as d_csr, np.load(npz_mf) as d_mf:
        assert int(d_mf["schema_version"]) == 2
        assert str(d_mf["sensor_observable"]) == observable
        assert d_mf["dt"] == pytest.approx(d_csr["dt"], rel=1e-12)
        for key in keys:
            ref = d_csr[key]
            got = d_mf[key]
            peak = max(float(np.max(np.abs(ref))), 1e-20)
            assert peak > 0.0
            np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12 * peak)
        # Exact consistent fluid pressure & kinetic energy parity!
        for ekey in ("fluid_pressure_energy", "fluid_kinetic_energy"):
            eref = d_csr[ekey]
            egot = d_mf[ekey]
            epeak = max(float(np.max(np.abs(eref))), 1e-30)
            assert epeak > 0.0
            np.testing.assert_allclose(egot, eref, rtol=1e-11, atol=1e-12 * epeak)


@pytest.mark.parametrize("observable", ["pressure", "particle_velocity"])
def test_prescribed_pressure_end_to_end_and_energy_match_csr(tmp_path, observable):
    cfg_csr = _pure_fluid_prescribed_cfg(tmp_path / "csr", degree=2, observable=observable)
    cfg_csr["engine"] = "csr"
    npz_csr, _ = run_simulation(cfg=cfg_csr)

    cfg_mf = _pure_fluid_prescribed_cfg(tmp_path / "mf", degree=2, observable=observable)
    cfg_mf["engine"] = "matrix_free"
    npz_mf, _ = run_simulation(cfg=cfg_mf)

    keys = (
        ("sensor_data_pressure",)
        if observable == "pressure"
        else ("sensor_data_vx", "sensor_data_vy")
    )
    with np.load(npz_csr) as d_csr, np.load(npz_mf) as d_mf:
        for key in keys:
            ref = d_csr[key]
            peak = max(float(np.max(np.abs(ref))), 1e-20)
            assert peak > 0.0
            np.testing.assert_allclose(d_mf[key], ref, rtol=1e-11, atol=1e-12 * peak)
        for ekey in ("fluid_pressure_energy", "fluid_kinetic_energy"):
            eref = d_csr[ekey]
            epeak = max(float(np.max(np.abs(eref))), 1e-30)
            assert epeak > 0.0
            np.testing.assert_allclose(d_mf[ekey], eref, rtol=1e-11, atol=1e-12 * epeak)


def test_matrix_free_fp32_and_disk_history(tmp_path):
    cfg64 = _base_plate_cfg(tmp_path / "fp64", degree=2)
    cfg64.update(engine="matrix_free", precision="double")
    p64, _ = run_simulation(cfg=cfg64)

    cfg32 = _base_plate_cfg(tmp_path / "fp32", degree=2)
    cfg32.update(engine="matrix_free", precision="single", history_storage="disk")
    p32, _ = run_simulation(cfg=cfg32)

    with np.load(p64) as d64, np.load(p32) as d32:
        assert d32["sensor_data_y"].dtype == np.float32
        peak = float(np.max(np.abs(d64["sensor_data_y"])))
        rel_err = float(np.max(np.abs(d32["sensor_data_y"] - d64["sensor_data_y"]))) / peak
        assert rel_err < 1e-4
    assert not list((tmp_path / "fp32").glob(".wavesim-history-*"))


def test_record_energy_false_on_matrix_free_and_csr(tmp_path):
    for eng in ("csr", "matrix_free"):
        cfg_on = _trilayer_coupled_cfg(tmp_path / f"{eng}_on", degree=1)
        cfg_on.update(engine=eng, record_energy=True)
        p_on, _ = run_simulation(cfg=cfg_on)

        cfg_off = _trilayer_coupled_cfg(tmp_path / f"{eng}_off", degree=1)
        cfg_off.update(engine=eng, record_energy=False)
        p_off, _ = run_simulation(cfg=cfg_off)

        with np.load(p_on) as d_on, np.load(p_off) as d_off:
            np.testing.assert_array_equal(d_off["sensor_data_vy"], d_on["sensor_data_vy"])
            assert float(np.max(np.abs(d_on["fluid_pressure_energy"]))) > 0.0
            assert float(np.max(np.abs(d_off["fluid_pressure_energy"]))) == 0.0
            assert float(np.max(np.abs(d_off["fluid_kinetic_energy"]))) == 0.0


def test_cli_matrix_free_flags_and_standalone_path(tmp_path):
    from wavesimfem.cli import main
    from wavesimfem.config import dump_config

    cfg_path = tmp_path / "plate.yaml"
    out_dir = tmp_path / "out"
    raw = _base_plate_cfg(out_dir, degree=2, nx=10, ny=2)
    dump_config(raw, cfg_path)

    main(
        [
            "-c",
            str(cfg_path),
            "--device",
            "cpu",
            "--engine",
            "matrix_free",
            "--step-bound",
            "lanczos",
            "--no-record-energy",
            "--no-cuda-graphs",
            "--no-postprocess",
            "--output",
            str(out_dir),
            "-q",
        ]
    )
    saved = load_config(str(out_dir / "simulation_config.yaml"))
    assert saved["runtime"]["engine"] == "matrix_free_cpu"
    assert saved["runtime"]["step_bound"] == "certified"  # legacy alias normalized
    assert saved["runtime"]["record_energy"] is False
    assert saved["runtime"]["cuda_graphs"] is False
    assert (out_dir / "sensor_data.npz").is_file()


def test_engine_and_option_validation_errors(tmp_path):
    # Implicit + matrix_free rejected
    cfg_imp = _base_plate_cfg(tmp_path / "imp", degree=2)
    cfg_imp.update(solver_type="implicit", engine="matrix_free")
    with pytest.raises(ValueError, match="explicit runs only"):
        run_simulation(cfg=cfg_imp)

    # Degree 6 rejected globally (Q1-Q5 only)
    cfg_q6 = _base_plate_cfg(tmp_path / "q6", degree=6)
    cfg_q6.update(engine="matrix_free")
    with pytest.raises(ValueError, match=r"1\.\.5"):
        run_simulation(cfg=cfg_q6)

    # write_vtk=True is natively supported by engine="matrix_free"
    cfg_vtk = _base_plate_cfg(tmp_path / "vtk", degree=2, nx=8, ny=2)
    cfg_vtk.update(engine="matrix_free", write_vtk=True, target_snapshots=3, duration=1e-6)
    run_matrix_free_simulation(cfg_vtk)
    assert (tmp_path / "vtk" / "solid_wavefield.pvd").is_file()

    # step_bound="lanczos" (legacy alias of "certified") + engine="csr" rejected
    cfg_bad_l = _base_plate_cfg(tmp_path / "bad_l", degree=2)
    cfg_bad_l.update(engine="csr", step_bound="lanczos")
    with pytest.raises(ValueError, match="step_bound='certified'"):
        run_simulation(cfg=cfg_bad_l)


def test_solid_fluid_solid_two_solid_slabs_and_coupled_pressure_lift_match_csr(tmp_path):
    """Two disconnected solid slabs separated by an acoustic fluid + prescribed left pressure."""
    cfg_raw = {
        "solver_type": "explicit",
        "device": "cpu",
        "sensing_length": 0.008,
        "absorb_length": 0.0025,
        "f_center": 4e5,
        "source_kind": "acoustic_pressure",
        "source_amplitude": 1.5e4,
        "source_boundary": "left",
        "source_region": "water_mid",
        "source_x": 0.0,
        "sensor_offset": 0.003,
        "sensor_pitch": 0.001,
        "n_sensors": 4,
        "sensor_y": 0.0025,
        "sensor_region": "plate_top",
        "sensor_observable": "displacement",
        "duration": 3e-6,
        "max_frequency": 8e5,
        "nx": 10,
        "ny_per_region": [2, 2, 2],
        "CFL": 0.75,
        "degree": 2,
        "run_postprocess": False,
        "quick_plot": False,
        "structure_mode": "N_layers",
        "layers": [
            {
                "name": "plate_bot",
                "thickness": 0.001,
                "material_model": "isotropic",
                "rho": 2700.0,
                "E": 70e9,
                "nu": 0.33,
            },
            {
                "name": "water_mid",
                "thickness": 0.001,
                "material_model": "fluid",
                "fluid_formulation": "acoustic",
                "rho": 1000.0,
                "c": 1480.0,
            },
            {
                "name": "plate_top",
                "thickness": 0.001,
                "material_model": "isotropic",
                "rho": 7800.0,
                "E": 200e9,
                "nu": 0.30,
            },
        ],
        "acoustic_boundaries": {
            "top": "rigid",
            "bottom": "rigid",
            "left": "rigid",
            "right": "radiation",
        },
    }
    npz_csr, _ = run_simulation(
        cfg={**cfg_raw, "engine": "csr", "output_dir": str(tmp_path / "csr")}
    )
    npz_mf, _ = run_simulation(
        cfg={**cfg_raw, "engine": "matrix_free", "output_dir": str(tmp_path / "mf")}
    )
    with np.load(npz_csr) as d_csr, np.load(npz_mf) as d_mf:
        assert d_mf["dt"] == pytest.approx(d_csr["dt"], rel=1e-12)
        for key in ("sensor_data_x", "sensor_data_y"):
            peak = max(float(np.max(np.abs(d_csr[key]))), 1e-20)
            assert peak > 0.0
            np.testing.assert_allclose(d_mf[key], d_csr[key], rtol=1e-11, atol=1e-12 * peak)
        for ekey in ("fluid_pressure_energy", "fluid_kinetic_energy"):
            epeak = max(float(np.max(np.abs(d_csr[ekey]))), 1e-30)
            assert epeak > 0.0
            np.testing.assert_allclose(d_mf[ekey], d_csr[ekey], rtol=1e-11, atol=1e-12 * epeak)


def test_halfspace_and_legacy_regularized_fluid_match_csr(tmp_path):
    """Rayleigh halfspace and legacy regularized_elastic fluid regions match CSR to 1e-11."""
    hs_cfg = {
        "solver_type": "explicit",
        "device": "cpu",
        "sensing_length": 0.010,
        "absorb_length": 0.003,
        "f_center": 4e5,
        "source_x": 0.0045,
        "sensor_offset": 0.0015,
        "sensor_pitch": 0.001,
        "n_sensors": 4,
        "duration": 3e-6,
        "max_frequency": 8e5,
        "nx": 12,
        "ny_per_region": [4],
        "CFL": 0.75,
        "degree": 2,
        "run_postprocess": False,
        "quick_plot": False,
        "structure_mode": "halfspace",
        "halfspace": {
            "name": "Steel",
            "thickness": 0.004,
            "absorb_depth": 0.0015,
            "material_model": "isotropic",
            "rho": 7850.0,
            "E": 200e9,
            "nu": 0.30,
        },
    }
    p_csr, _ = run_simulation(
        cfg={**hs_cfg, "engine": "csr", "output_dir": str(tmp_path / "hs_csr")}
    )
    p_mf, _ = run_simulation(
        cfg={**hs_cfg, "engine": "matrix_free", "output_dir": str(tmp_path / "hs_mf")}
    )
    with np.load(p_csr) as d_csr, np.load(p_mf) as d_mf:
        peak = float(np.max(np.abs(d_csr["sensor_data_y"])))
        assert peak > 0.0
        np.testing.assert_allclose(
            d_mf["sensor_data_y"], d_csr["sensor_data_y"], rtol=1e-11, atol=1e-12 * peak
        )

    reg_cfg = {
        "solver_type": "explicit",
        "device": "cpu",
        "sensing_length": 0.010,
        "absorb_length": 0.003,
        "f_center": 5e5,
        "source_x": 0.005,
        "sensor_offset": 0.001,
        "sensor_pitch": 0.001,
        "n_sensors": 4,
        "duration": 3e-6,
        "max_frequency": 8e5,
        "nx": 10,
        "ny_per_region": [2, 2],
        "CFL": 0.75,
        "degree": 2,
        "run_postprocess": False,
        "quick_plot": False,
        "structure_mode": "plate_on_halfspace",
        "bottom_halfspace": {
            "name": "legacy_water",
            "thickness": 0.002,
            "absorb_depth": 0.0008,
            "material_model": "fluid",
            "fluid_formulation": "regularized_elastic",
            "rho": 1000.0,
            "c": 1480.0,
        },
        "layers": [
            {
                "name": "plate",
                "thickness": 0.001,
                "material_model": "isotropic",
                "rho": 2700.0,
                "E": 70e9,
                "nu": 0.33,
            }
        ],
    }
    p_rc, _ = run_simulation(
        cfg={**reg_cfg, "engine": "csr", "output_dir": str(tmp_path / "r_csr")}
    )
    p_rm, _ = run_simulation(
        cfg={**reg_cfg, "engine": "matrix_free", "output_dir": str(tmp_path / "r_mf")}
    )
    with np.load(p_rc) as d_csr, np.load(p_rm) as d_mf:
        peak = float(np.max(np.abs(d_csr["sensor_data_y"])))
        assert peak > 0.0
        np.testing.assert_allclose(
            d_mf["sensor_data_y"], d_csr["sensor_data_y"], rtol=1e-11, atol=1e-12 * peak
        )


@pytest.mark.parametrize("source_boundary", ["bottom", "right"])
def test_bottom_and_right_solid_traction_match_csr(tmp_path, source_boundary):
    cfg = _base_plate_cfg(tmp_path, degree=2, nx=10, ny=2)
    cfg["source_boundary"] = source_boundary
    cfg["source_fx"] = 0.3
    cfg["source_fy"] = -0.7
    if source_boundary == "right":
        cfg["source_x"] = None
        cfg["sensor_offset"] = None
    p_csr, _ = run_simulation(cfg={**cfg, "engine": "csr", "output_dir": str(tmp_path / "csr")})
    p_mf, _ = run_simulation(
        cfg={**cfg, "engine": "matrix_free", "output_dir": str(tmp_path / "mf")}
    )
    with np.load(p_csr) as d_csr, np.load(p_mf) as d_mf:
        for key in ("sensor_data_x", "sensor_data_y"):
            peak = max(float(np.max(np.abs(d_csr[key]))), 1e-20)
            assert peak > 0.0
            np.testing.assert_allclose(d_mf[key], d_csr[key], rtol=1e-11, atol=1e-12 * peak)


def test_central_diff_config_validation_and_cpu_second_order_convergence(tmp_path):
    # Invalid integrator name rejected at config parse time
    with pytest.raises(
        ValueError, match="integrator must be 'rk4', 'central_diff', or 'rkl2_split'"
    ):
        parse_and_resolve_config(
            custom_cfg={**_base_plate_cfg(tmp_path, degree=2), "integrator": "euler"}
        )

    # central_diff rejected explicitly with engine='csr'
    with pytest.raises(ValueError, match="integrator='central_diff'"):
        run_simulation(
            cfg={
                **_base_plate_cfg(tmp_path / "csr", degree=2, nx=8, ny=2),
                "engine": "csr",
                "integrator": "central_diff",
            }
        )

    # Auto engine routes central_diff to matrix_free and shows O(dt^2) convergence to RK4
    base = _base_plate_cfg(tmp_path / "rk4", degree=2, nx=12, ny=2)
    base["duration"] = 5.0e-6
    m = build_matrix_free_model(base)
    dt_cd = 0.7 * matrix_free_gershgorin_bounds(m)["dt_limit"] * 0.6
    r_rk4 = solve_matrix_free(
        build_matrix_free_model({**base, "integrator": "rk4", "dt": dt_cd / 2.0}),
        device="cpu",
        quiet=True,
    )
    r_cd1 = solve_matrix_free(
        build_matrix_free_model({**base, "integrator": "central_diff", "dt": dt_cd}),
        device="cpu",
        quiet=True,
    )
    r_cd2 = solve_matrix_free(
        build_matrix_free_model({**base, "integrator": "central_diff", "dt": dt_cd / 2.0}),
        device="cpu",
        quiet=True,
    )
    assert r_cd1.runtime["integrator"] == "central_diff"
    # Align on common sample timestamps (t = k * stride * dt)
    ref1 = np.column_stack(
        [
            np.interp(r_cd1.times, r_rk4.times, r_rk4.sensor_data_y[:, s])
            for s in range(r_cd1.sensor_data_y.shape[1])
        ]
    )
    ref2 = np.column_stack(
        [
            np.interp(r_cd2.times, r_rk4.times, r_rk4.sensor_data_y[:, s])
            for s in range(r_cd2.sensor_data_y.shape[1])
        ]
    )
    err1 = float(np.linalg.norm(r_cd1.sensor_data_y - ref1) / np.linalg.norm(ref1))
    err2 = float(np.linalg.norm(r_cd2.sensor_data_y - ref2) / np.linalg.norm(ref2))
    assert err1 < 5e-2
    assert err2 < err1 / 3.0  # clear O(dt^2) ~4x error drop


def test_audit_batch_c_validation_dispatch_and_cli(tmp_path):
    """Verify Batch C cross-validation, engine resolution, and hyphenated CLI parsing."""
    from wavesimfem import cli
    from wavesimfem.device import CPU_DEVICE, DeviceInfo
    from wavesimfem.materials import preflight_estimate
    from wavesimfem.matrix_free import MatrixFreeCPUExecutor
    from wavesimfem.solvers import _resolve_device, _resolve_explicit_engine

    base = _base_plate_cfg(tmp_path / "val", degree=2, nx=12, ny=2)

    # Invalid precision rejected by MatrixFreeCPUExecutor
    m_ok = build_matrix_free_model(parse_and_resolve_config(custom_cfg=base))
    with pytest.raises(ValueError, match="precision must be 'double' or 'single'"):
        MatrixFreeCPUExecutor(m_ok, precision="fp16")

    # Config static cross-validation
    for bad_overrides, pat in (
        ({"solver_type": "implicit", "engine": "matrix_free"}, "explicit runs only"),
        ({"solver_type": "implicit", "engine": "csr"}, "explicit runs only"),
        ({"solver_type": "implicit", "integrator": "central_diff"}, "explicit runs only"),
        ({"solver_type": "implicit", "step_bound": "lanczos"}, "explicit runs only"),
        ({"engine": "csr", "integrator": "central_diff"}, "engine='matrix_free'"),
        ({"engine": "csr", "step_bound": "lanczos"}, "engine='matrix_free'"),
        ({"engine": "matrix_free", "degree": 6}, r"1\.\.5"),
        ({"engine": "petsc"}, "engine must be"),
    ):
        with pytest.raises(ValueError, match=pat):
            parse_and_resolve_config(custom_cfg={**base, **bad_overrides})

    # Implicit solver resolves to None device and SciPy float64 in preflight
    cfg_imp = parse_and_resolve_config(
        custom_cfg={**base, "solver_type": "implicit", "precision": "single"}
    )
    assert _resolve_device(cfg_imp, "implicit", quiet=True) is None
    est_imp = preflight_estimate(cfg_imp, rank=1)
    assert est_imp["engine_est"] == "scipy"
    assert est_imp["precision"] == "double"

    # CLI accepts hyphenated engine & integrator flags
    ns = cli.build_parser().parse_args(
        ["-c", "dummy.yaml", "--engine", "matrix-free", "--integrator", "central-diff"]
    )
    assert ns.engine == "matrix_free"
    assert ns.integrator == "central_diff"

    fake_gpu = DeviceInfo(device="cuda:0", backend="cupy", name="FakeGPU")
    assert (
        _resolve_explicit_engine(parse_and_resolve_config(custom_cfg=base), "explicit", fake_gpu)
        == "matrix_free"
    )
    assert (
        _resolve_explicit_engine(
            {**parse_and_resolve_config(custom_cfg=base), "engine": "csr"},
            "explicit",
            CPU_DEVICE,
        )
        == "csr"
    )


def test_solve_explicit_csr_rejects_central_diff_and_lanczos(tmp_path):
    """Direct calls to solve_explicit_csr reject matrix-free-only options."""
    from wavesimfem.device import CPU_DEVICE
    from wavesimfem.solvers import build_problem, solve_explicit_csr

    cfg_s = parse_and_resolve_config(
        custom_cfg=_base_plate_cfg(tmp_path / "se", degree=1, nx=8, ny=2)
    )
    prob_s = build_problem(cfg_s)
    prob_s.cfg["integrator"] = "central_diff"
    with pytest.raises(ValueError, match="RK4 and rkl2_split only"):
        solve_explicit_csr(prob_s, device=CPU_DEVICE)
    prob_s.cfg["integrator"] = "rk4"
    prob_s.cfg["step_bound"] = "lanczos"
    with pytest.raises(ValueError, match="Gershgorin bounds only"):
        solve_explicit_csr(prob_s, device=CPU_DEVICE)


def test_central_diff_cpu_vtk_synchronizes_velocity_and_handles_zero_steps(tmp_path):
    from wavesimfem.matrix_free import MatrixFreeCPUExecutor

    cfg = parse_and_resolve_config(
        custom_cfg=_base_plate_cfg(tmp_path / "cd_vtk", degree=1, nx=10, ny=2)
    )
    m = build_matrix_free_model(cfg)
    ex = MatrixFreeCPUExecutor(m, precision="double")
    dt = 0.25 * matrix_free_gershgorin_bounds(m)["dt_limit"]

    class _Recorder:
        def __init__(self) -> None:
            self.frames: list[tuple[int, np.ndarray]] = []

        def write_step(self, step, _time, *, u1=None, u2=None, v1=None, v2=None, p=None):
            self.frames.append((int(step), np.asarray(v2, dtype=np.float64).copy()))

    rec_rk4 = _Recorder()
    rec_cd2 = _Recorder()
    ex.run(dt, 10, 2, integrator="rk4", vtk_writer=rec_rk4, save_every=5)
    ex.run(dt, 10, 2, integrator="central_diff", vtk_writer=rec_cd2, save_every=5)
    assert [s for s, _ in rec_cd2.frames] == [0, 5, 10]
    # Synchronized integer-time velocity matches RK4 to O(dt^2) (not half-step O(dt) lag)
    v_rk4 = rec_rk4.frames[-1][1]
    v_cd2 = rec_cd2.frames[-1][1]
    assert float(np.linalg.norm(v_rk4)) > 0.0
    assert float(np.linalg.norm(v_cd2 - v_rk4) / np.linalg.norm(v_rk4)) < 5e-2

    rec_zero = _Recorder()
    ex.run(dt, 0, 1, integrator="central_diff", vtk_writer=rec_zero, save_every=1)
    assert [s for s, _ in rec_zero.frames] == [0]
