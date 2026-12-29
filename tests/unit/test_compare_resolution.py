"""Resolution studies refine configured counts without changing the model."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

TOOL = Path(__file__).resolve().parents[2] / "tools" / "compare_resolution.py"
SPEC = importlib.util.spec_from_file_location("compare_resolution", TOOL)
comparison = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(comparison)


@pytest.mark.parametrize(
    "solver,dt,control,value",
    [
        ("explicit", None, "CFL", 0.3),
        ("implicit", None, "steps_per_period", 70),
        ("explicit", 1e-8, "dt", 5e-9),
    ],
)
def test_refinement_preserves_user_model_and_step_control(solver, dt, control, value):
    cfg = dict(
        nx=11,
        ny_per_region=[2, 3],
        CFL=0.6,
        steps_per_period=35,
        solver_type=solver,
        dt=dt,
        sensor_pitch=0.001,
    )
    key, variants = comparison.resolution_variants(cfg, 1.5, 0.5)
    assert key == control
    assert variants[0]["nx"] == 17
    assert variants[0]["ny_per_region"] == [3, 5]
    assert variants[0][key] == variants[1][key] == value
    assert variants[1]["nx"] == variants[2]["nx"] == 11
    assert variants[1]["ny_per_region"] == variants[2]["ny_per_region"] == [2, 3]
    assert variants[2] == cfg
    assert all(v["sensor_pitch"] == cfg["sensor_pitch"] for v in variants)


@pytest.mark.parametrize("changed", ["nx", "ny_per_region", "CFL", "duration"])
def test_resume_rejects_changed_mesh_or_time_inputs(changed):
    requested = dict(nx=11, ny_per_region=[2], CFL=0.6, duration=1e-5, sensor_y=None)
    saved = {**requested, "sensor_y": 0.001, "runtime": {"dt": 1e-8}}
    comparison.check_resumed_configuration(saved, requested)
    saved[changed] = None
    with pytest.raises(ValueError, match=changed):
        comparison.check_resumed_configuration(saved, requested)


@pytest.mark.slow
@pytest.mark.parametrize("solver", ["explicit", "implicit"])
def test_resolution_tool_runs_and_resumes_exact_meshes(tmp_path, solver):
    cfg = dict(
        solver_type=solver,
        device="cpu",
        CFL=0.6,
        steps_per_period=35,
        sensing_length=0.01,
        absorb_length=0.003,
        f_center=5e5,
        source_x=0.004,
        sensor_offset=0.001,
        sensor_pitch=0.001,
        n_sensors=4,
        nx=13,
        ny_per_region=[3],
        max_frequency=5e5,
        run_postprocess=False,
        structure_mode="1_layer",
        single_layer=dict(thickness=0.001, rho=2700.0, E=70e9, nu=0.33),
    )
    config = tmp_path / "input.yaml"
    config.write_text(yaml.safe_dump(cfg))
    output = tmp_path / "comparison"
    command = [
        sys.executable,
        str(TOOL),
        "--config",
        str(config),
        "--output",
        str(output),
        "--duration",
        "5e-6",
        "--refinement-factor",
        "1.5",
    ]
    for extra in ([], ["--resume"]):
        completed = subprocess.run(command + extra, capture_output=True, text=True, timeout=60)
        assert completed.returncode == 0, completed.stdout + completed.stderr
    report = json.loads((output / "comparison.json").read_text())
    assert [(r["nx"], r["ny_per_region"]) for r in report["runs"]] == [
        (20, [5]),
        (13, [3]),
        (13, [3]),
    ]
    assert all(r["wall_seconds"] is None for r in report["runs"])
    assert report["receivers"] == 4
    for index, reference in ((1, 0), (2, 1), (2, 0)):
        entry = report["runs"][index][f"versus_{reference}"]
        assert entry["relative_l2"] >= 0 and entry["relative_peak_error"] >= 0
        assert entry["relative_l2"] < 1.0


def test_compare_resolution_frequency_override_below_min_frequency(tmp_path):
    """Overriding --frequency below YAML min_frequency clears min_frequency cleanly."""
    from wavesimfem.config import parse_and_resolve_config

    raw = {
        "solver": {"type": "explicit", "device": "cpu", "CFL": 0.6, "duration": 2e-6},
        "geometry": {"sensing_length": 0.01, "absorb_length": 0.003},
        "structure": {
            "mode": "1_layer",
            "single_layer": {"thickness": 0.001, "rho": 2700.0, "E": 70e9, "nu": 0.33},
        },
        "excitation": {"f_center": 5e5, "source_x": 0.004},
        "mesh": {"nx": 10, "ny_per_region": [2], "min_frequency": 3e5, "max_frequency": 1e6},
        "sensors": {"n_sensors": 4, "sensor_offset": 0.001, "sensor_pitch": 0.001},
        "postprocess": {"run_postprocess": False},
    }
    resolved = parse_and_resolve_config(custom_cfg=raw)
    updated = comparison.apply_frequency_override(resolved, 2e5)
    assert updated["max_frequency"] == pytest.approx(2e5)
    assert updated["min_frequency"] is None
    re_resolved = parse_and_resolve_config(custom_cfg=updated)
    assert re_resolved["max_frequency"] == pytest.approx(2e5)
    assert re_resolved["min_frequency"] is None


def test_relative_metrics_rejects_zero_reference():
    import numpy as np

    zeros = np.zeros((16, 4, 2))
    ones = np.ones((16, 4, 2))
    with pytest.raises(ValueError, match="zero or non-finite amplitude"):
        comparison.relative_metrics(ones, zeros)


def test_compare_resolution_3d_refines_nz_extracts_uz_and_rejects_disjoint_times():
    """PHYS-F006: 3D refinement updates nz, _extract_history preserves z, and overlap is checked."""
    import numpy as np

    from wavesimfem.config import parse_and_resolve_config

    cfg_3d = parse_and_resolve_config(
        config_path=str(TOOL.parents[1] / "configs" / "11_plate_3d_aluminum_lamb_sh.yaml")
    )
    _, variants = comparison.resolution_variants(cfg_3d, 2.0, 0.5)
    assert variants[0]["nx"] == cfg_3d["nx"] * 2
    assert variants[0]["nz"] == cfg_3d["nz"] * 2
    assert variants[1]["nz"] == cfg_3d["nz"]

    # Pure SH wave in sensor_data_z must be preserved as 3rd component (not dropped to all-zero)
    nt, ns = 10, 3
    archive_3d = {
        "sensor_observable": np.array("displacement"),
        "sensor_data_x": np.zeros((nt, ns)),
        "sensor_data_y": np.zeros((nt, ns)),
        "sensor_data_z": np.ones((nt, ns)) * 2.5,
    }
    hist = comparison._extract_history(archive_3d)
    assert hist.shape == (nt, ns, 3)
    assert float(np.linalg.norm(hist)) > 0.0

    # Covered time span succeeds; disjoint / extrapolated span raises ValueError
    ref_t = np.linspace(0.0, 1.0, 21)
    ref_v = np.ones((21, 2, 1))
    interp_ok = comparison.interpolate_reference(np.linspace(0.0, 1.0, 11), ref_t, ref_v)
    assert interp_ok.shape == (11, 2, 1)
    with pytest.raises(ValueError, match="outside reference time span"):
        comparison.interpolate_reference(np.linspace(0.0, 1.2, 11), ref_t, ref_v)
    with pytest.raises(ValueError, match="outside reference time span"):
        comparison.interpolate_reference(np.linspace(-0.1, 0.9, 11), ref_t, ref_v)


@pytest.mark.ci
def test_compare_resolution_extracts_darcy_velocity_2d_and_3d():
    """MED-3: _extract_history supports sensor_data_qx/qy (2D) and qx/qy/qz (3D)."""
    import numpy as np

    nt, ns = 12, 4
    arch_2d = {
        "sensor_observable": np.array("darcy_velocity"),
        "sensor_data_qx": np.ones((nt, ns)) * 1.5,
        "sensor_data_qy": np.ones((nt, ns)) * -2.0,
    }
    h2 = comparison._extract_history(arch_2d)
    assert h2.shape == (nt, ns, 2)
    assert np.allclose(h2[..., 0], 1.5) and np.allclose(h2[..., 1], -2.0)

    arch_3d = {
        **arch_2d,
        "sensor_data_qz": np.ones((nt, ns)) * 3.0,
    }
    h3 = comparison._extract_history(arch_3d)
    assert h3.shape == (nt, ns, 3)
    assert np.allclose(h3[..., 2], 3.0)
