"""Dedicated tests for pure-SciPy consistent-mass implicit Newmark-beta solver."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import eigh

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.implicit import ImplicitNewmarkStepper, solve_implicit
from wavesimfem.matrix_free import build_matrix_free_model
from wavesimfem.sparse_ops import assemble_sparse_operators
from wavesimfem.storage import HistoryStore
from wavesimfem.vtk_export import StructuredVTKWriter, read_vtr_file


def _closed_fluid_cavity_cfg(degree: int) -> dict:
    return parse_and_resolve_config(
        custom_cfg={
            "solver": {
                "type": "implicit",
                "duration": 4e-6,
                "dt": 1e-7,
                "beta": 0.25,
                "gamma": 0.5,
            },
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
            "mesh": {"nx": 8, "ny_per_region": [4], "degree": degree, "max_frequency": 4e5},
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


def _closed_coupled_cavity_cfg(degree: int) -> dict:
    return parse_and_resolve_config(
        custom_cfg={
            "solver": {
                "type": "implicit",
                "duration": 4e-6,
                "dt": 1e-7,
                "beta": 0.25,
                "gamma": 0.5,
            },
            "geometry": {"sensing_length": 0.008, "absorb_length": 0.0},
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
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
                    {
                        "name": "plate",
                        "thickness": 0.001,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                    },
                ],
            },
            "acoustic_boundaries": {
                "top": "rigid",
                "bottom": "rigid",
                "left": "rigid",
                "right": "rigid",
            },
            "excitation": {
                "source_kind": "traction",
                "traction_max": 1.0,
                "f_center": 2e5,
            },
            "mesh": {"nx": 6, "ny_per_region": [2, 2], "degree": degree, "max_frequency": 4e5},
            "sensors": {
                "observable": "pressure",
                "sensor_y": 0.001,
                "n_sensors": 3,
                "sensor_offset": 0.001,
                "sensor_pitch": 0.001,
            },
            "postprocess": {"run_postprocess": False},
        }
    )


@pytest.mark.parametrize("degree", [1, 2])
def test_lossless_fluid_cavity_newmark_energy_drift_below_1e12(degree):
    cfg = _closed_fluid_cavity_cfg(degree)
    ops = assemble_sparse_operators(build_matrix_free_model(cfg))
    eigvals, eigvecs = eigh(ops.K_p.toarray(), ops.M_p.toarray())
    idx = int(np.flatnonzero(eigvals > 1.0)[0])
    mode = eigvecs[:, idx]
    omega = float(np.sqrt(eigvals[idx]))
    dt = 0.05 / omega

    stepper = ImplicitNewmarkStepper(ops, dt, use_model_forcing=False, initial={"p": mode})
    e0 = sum(stepper.fluid_energy())
    assert e0 > 0.0
    max_drift = 0.0
    for step in range(150):
        stepper.step(step * dt)
        e_now = sum(stepper.fluid_energy())
        max_drift = max(max_drift, abs(e_now - e0) / e0)
    assert max_drift < 1e-12, f"Fluid cavity Newmark energy drift={max_drift:.3e}"


@pytest.mark.parametrize("degree", [1, 2])
def test_lossless_coupled_cavity_newmark_total_energy_drift_below_1e12(degree):
    """Exact total mechanical + acoustic energy conservation in a closed fluid-solid cavity."""
    cfg = _closed_coupled_cavity_cfg(degree)
    ops = assemble_sparse_operators(build_matrix_free_model(cfg))

    rng = np.random.default_rng(321 + degree)
    u0 = rng.standard_normal(ops.n_solid_dofs) * 1e-9
    p0 = rng.standard_normal(ops.n_fluid_dofs) * 1e3
    dt = 2e-8

    stepper = ImplicitNewmarkStepper(ops, dt, use_model_forcing=False, initial={"u": u0, "p": p0})

    def _total_energy() -> float:
        e_sk = 0.5 * float(stepper.v @ (ops.M_s @ stepper.v))
        e_sp = 0.5 * float(stepper.u @ (ops.K_s @ stepper.u))
        ep_f, ek_f = stepper.fluid_energy()
        return e_sk + e_sp + ep_f + ek_f

    e0 = _total_energy()
    assert e0 > 0.0
    max_drift = 0.0
    for step in range(120):
        stepper.step(step * dt)
        max_drift = max(max_drift, abs(_total_energy() - e0) / e0)
    assert max_drift < 1e-12, f"Coupled cavity Newmark energy drift={max_drift:.3e}"


@pytest.mark.parametrize(
    "source_kind,source_boundary",
    [
        ("acoustic_pressure", "top"),
        ("acoustic_pressure", "left"),
        ("acoustic_normal_acceleration", "top"),
        ("acoustic_volume", "auto"),
    ],
)
def test_implicit_all_acoustic_sources_and_observables(source_kind, source_boundary):
    raw = {
        "solver": {"type": "implicit", "duration": 4e-6, "dt": 2e-7},
        "geometry": {"sensing_length": 0.01, "absorb_length": 0.002},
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
            "bottom": "rigid",
            "left": "rigid",
            "right": "radiation",
        },
        "excitation": {
            "source_kind": source_kind,
            "source_boundary": source_boundary,
            "source_region": "water",
            "source_amplitude": 1e3,
            "f_center": 3e5,
            "source_x": 0.0 if source_boundary == "left" else 0.004,
        },
        "mesh": {"nx": 8, "ny_per_region": [2], "degree": 2, "max_frequency": 6e5},
        "sensors": {
            "observable": "particle_velocity",
            "sensor_y": 0.001,
            "n_sensors": 3,
            "sensor_offset": 0.002,
            "sensor_pitch": 0.001,
        },
        "postprocess": {"run_postprocess": False},
    }
    res = solve_implicit(
        build_matrix_free_model(parse_and_resolve_config(custom_cfg=raw)), quiet=True
    )
    assert "SuperLU" in res.runtime["linear_solver"]
    assert np.isfinite(res.histories["sensor_data_vx"]).all()
    assert np.isfinite(res.histories["sensor_data_vy"]).all()
    assert (
        max(
            float(np.max(np.abs(res.histories["sensor_data_vx"]))),
            float(np.max(np.abs(res.histories["sensor_data_vy"]))),
        )
        > 0.0
    )


@pytest.mark.parametrize("fail_spilu", [False, True])
def test_implicit_gmres_fallback_matches_superlu_direct(monkeypatch, fail_spilu):
    import wavesimfem.implicit as imp_mod

    cfg = _closed_coupled_cavity_cfg(degree=1)
    cfg["duration"] = 1.5e-6
    cfg["dt"] = 1.5e-7
    cfg["traction_max"] = 1e5
    model = build_matrix_free_model(cfg)

    ref = solve_implicit(model, quiet=True)
    p_ref = ref.histories["sensor_data_pressure"]
    assert np.max(np.abs(p_ref)) > 0.0

    def _oom_splu(_mat):
        raise MemoryError("simulated SuperLU OOM")

    monkeypatch.setattr(imp_mod.spla, "splu", _oom_splu)
    if fail_spilu:

        def _oom_spilu(*_a, **_kw):
            raise MemoryError("simulated spilu OOM")

        monkeypatch.setattr(imp_mod.spla, "spilu", _oom_spilu)

    fb = solve_implicit(model, quiet=True)
    expected_label = "GMRES + Jacobi" if fail_spilu else "GMRES + ILU"
    assert expected_label in fb.runtime["linear_solver"]
    p_fb = fb.histories["sensor_data_pressure"]
    rel = float(np.linalg.norm(p_fb - p_ref) / np.linalg.norm(p_ref))
    assert rel < 1e-9


def test_implicit_vtk_and_disk_history_store(tmp_path):
    cfg = _closed_coupled_cavity_cfg(degree=2)
    cfg["duration"] = 1.0e-6
    cfg["dt"] = 2.0e-7
    cfg["traction_max"] = 1e6
    cfg["target_snapshots"] = 3
    model = build_matrix_free_model(cfg)

    with (
        HistoryStore("disk", tmp_path) as store,
        StructuredVTKWriter(tmp_path, model) as vtk,
    ):
        res = solve_implicit(model, history_store=store, vtk_writer=vtk, quiet=True)
        p_disk = np.array(res.histories["sensor_data_pressure"], copy=True)

    assert np.max(np.abs(p_disk)) > 0.0
    assert (tmp_path / "solid_wavefield.pvd").is_file()
    assert (tmp_path / "fluid_pressure.pvd").is_file()
    vtr_s = sorted((tmp_path / "vtk_snapshots").glob("solid_*.vtr"))
    vtr_p = sorted((tmp_path / "vtk_snapshots").glob("fluid_*.vtr"))
    assert len(vtr_s) >= 2 and len(vtr_p) >= 2
    snap_s = read_vtr_file(vtr_s[-1])
    snap_p = read_vtr_file(vtr_p[-1])
    assert np.max(np.abs(snap_s["point_data"]["displacement"])) > 0.0
    assert np.max(np.abs(snap_p["point_data"]["pressure"])) > 0.0


def test_implicit_2d_gpu_iterative_no_false_cpu_fallback():
    """2D implicit iterative solve on CUDA must not emit the 'ignored by 2D implicit' fallback."""
    from wavesimfem.device import detect_available_devices

    gpus = [d for d in detect_available_devices() if d.is_gpu]
    if not gpus:
        pytest.skip("CUDA GPU unavailable")
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"sensing_length": 0.01, "absorb_length": 0.002},
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "al",
                    "thickness": 2e-3,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70e9,
                    "nu": 0.33,
                },
            },
            "mesh": {"nx": 4, "ny_per_region": [2], "degree": 1},
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 200e3,
                "source_x": 0.005,
            },
            "sensors": {
                "observable": "displacement",
                "n_sensors": 2,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
            },
            "solver": {
                "type": "implicit",
                "duration": 2e-7,
                "dt": 1e-7,
                "device": "cuda",
                "implicit_solver": "pcg",
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "postprocess": {"run_postprocess": False},
        }
    )
    res = solve_implicit(build_matrix_free_model(cfg), quiet=True, device=gpus[0])
    assert res.runtime["engine"] == "cupy"
    assert res.runtime["device"].startswith("cuda")
    assert not any("ignored by 2D implicit" in msg for msg in res.runtime["fallbacks"])


def test_solve_implicit_accepts_string_device_and_rejects_zero_dt():
    """solve_implicit resolves canonical string device names and does not ignore dt=0.0."""
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"sensing_length": 0.01, "absorb_length": 0.002},
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "al",
                    "thickness": 2e-3,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70e9,
                    "nu": 0.33,
                },
            },
            "mesh": {"nx": 4, "ny_per_region": [2], "degree": 1},
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 200e3,
                "source_x": 0.005,
            },
            "sensors": {
                "observable": "displacement",
                "n_sensors": 2,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
            },
            "solver": {
                "type": "implicit",
                "duration": 2e-7,
                "dt": 1e-7,
                "device": "cpu",
                "implicit_solver": "pcg",
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "postprocess": {"run_postprocess": False},
        }
    )
    model = build_matrix_free_model(cfg)
    res = solve_implicit(model, quiet=True, device="cpu")
    assert res.runtime["device"] == "cpu"

    model.cfg["dt"] = 0.0
    with pytest.raises(ValueError, match="positive"):
        solve_implicit(model, quiet=True, device="cpu")
