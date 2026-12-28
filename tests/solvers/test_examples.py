"""Shortened end-to-end runs of every shipped example (all structure modes)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"
CONFIGS = sorted(p for p in CONFIGS_DIR.glob("[0-9][0-9]_*.yaml") if int(p.name[:2]) <= 10)
CONFIGS_3D = sorted(p for p in CONFIGS_DIR.glob("[0-9][0-9]_*.yaml") if int(p.name[:2]) >= 11)
# Fixed smoke-test grids check finite short-run output independently of the
# frequency used for temporal accuracy and sensor sampling; they are not
# convergence meshes.
SMOKE_GRIDS = {
    "01_plate_aluminum_lamb": (857, [7]),
    "02_plate_cfrp": (600, [1] * 8),
    "03_halfspace_steel_rayleigh": (376, [49]),
    "04_plate_on_halfspace_soil_bedrock": (100, [34, 8]),
    "05_layers_bone_qus": (379, [6, 16, 6]),
    "06_plate_in_halfspaces_immersed_water": (379, [17, 6, 17]),
    "07_fluid_acoustic": (50, [4]),
    "08_fluid_solid_acoustic": (80, [8, 2]),
    "09_plate_poroelastic_bone": (80, [4]),
}
SMOKE_PARAMETRIC_2D = {
    "10_cylinder_faran_scattering": {
        "parametric": {
            "h_cylinder": 0.0025,
            "h_fluid": 0.003,
            "h_outer": 0.0055,
        },
        "cycles": 2.0,
    },
}
SMOKE_3D_OVERRIDES = {
    "11_plate_3d_aluminum_lamb_sh": {
        "mesh": {"nx": 12, "nz": 8, "ny_per_region": [1]},
        "cycles": 3.0,
    },
    "12_plate_3d_cfrp_anisotropic": {
        "mesh": {"nx": 10, "nz": 10, "ny_per_region": [1] * 8},
        "cycles": 3.0,
    },
    "13_immersed_plate_3d_water": {
        "mesh": {"nx": 10, "nz": 8, "ny_per_region": [2, 1, 2]},
        "cycles": 3.0,
    },
    "14_sphere_3d_faran_scattering": {
        "parametric": {"h_sphere": 3.5e-3, "h_fluid": 4.5e-3, "h_outer": 6.5e-3},
        "cycles": 2.0,
    },
    "15_plate_3d_penny_crack": {
        "parametric": {"h_mesh": 4.5e-3, "h_defect": 2.2e-3},
        "cycles": 2.0,
    },
}


@pytest.mark.ci
def test_all_numbered_shipped_configs_are_discovered() -> None:
    """Every numbered shipped configs/[0-9][0-9]_*.yaml must be covered by 2D or 3D smoke suites."""
    all_numbered = sorted(CONFIGS_DIR.glob("[0-9][0-9]_*.yaml"))
    discovered = sorted([*CONFIGS, *CONFIGS_3D])
    assert [p.name for p in discovered] == [p.name for p in all_numbered]
    assert "10_cylinder_faran_scattering.yaml" in [p.name for p in CONFIGS]
    for config in CONFIGS:
        cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
        if config.stem in SMOKE_PARAMETRIC_2D:
            ov = SMOKE_PARAMETRIC_2D[config.stem]
            assert set(ov["parametric"]).issubset(cfg["structure"]["parametric"])
        else:
            assert config.stem in SMOKE_GRIDS


@pytest.mark.slow
@pytest.mark.parametrize("config", CONFIGS, ids=lambda p: p.stem)
def test_shipped_example_runs_end_to_end(tmp_path, config):
    """Each 2D example (including 10_cylinder_faran_scattering) runs through the CLI."""
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    if cfg.get("structure", {}).get("mode") == "custom_mesh":
        pytest.importorskip("gmsh")
    f0 = float(cfg["excitation"]["f_center"])
    is_parametric = config.stem in SMOKE_PARAMETRIC_2D
    if is_parametric:
        ov = SMOKE_PARAMETRIC_2D[config.stem]
        cfg["structure"]["parametric"].update(ov["parametric"])
        cfg.setdefault("output", {})["quick_plot"] = False
        dur = float(ov["cycles"]) / f0
    else:
        nx, rows = SMOKE_GRIDS[config.stem]
        cfg["mesh"].update(nx=nx, ny_per_region=rows)
        dur = 4.0 / f0
    smoke_config = tmp_path / config.name
    smoke_config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out = tmp_path / config.stem
    cmd = [
        sys.executable,
        "-m",
        "wavesimfem",
        "-c",
        str(smoke_config),
        "-q",
        "--duration",
        repr(dur),
        "--no-postprocess",
        "--output",
        str(out),
    ]
    if not is_parametric:
        cmd.extend(["--max-frequency", repr(f0)])
    subprocess.run(cmd, check=True, timeout=600)
    with np.load(out / "sensor_data.npz") as data:
        observable = cfg.get("sensors", {}).get("observable", "displacement")
        key, unit = {
            "displacement": ("sensor_data_y", "m"),
            "velocity": ("sensor_data_vy", "m/s"),
            "pressure": ("sensor_data_pressure", "Pa"),
            "particle_velocity": ("sensor_data_vy", "m/s"),
            "darcy_velocity": ("sensor_data_qy", "m/s"),
        }[observable]
        assert np.isfinite(data[key]).all()
        assert np.abs(data[key]).max() > 0
        if observable != "displacement":
            assert str(data["sensor_observable"]) == observable
            assert str(data["sensor_units"]) == unit
            assert "sensor_data_y" not in data
        assert data["times"][-1] == pytest.approx(dur)
        if not is_parametric:
            runtime = yaml.safe_load(str(data["simulation_config_yaml"]))["runtime"]
            assert runtime["nx"] == nx
            assert runtime["ny_per_region"] == rows


def test_smoke_3d_override_keys_match_configs():
    """Every 3D smoke override key must match a real key in its shipped YAML config."""
    assert {p.stem for p in CONFIGS_3D} == set(SMOKE_3D_OVERRIDES)
    for config in CONFIGS_3D:
        cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
        ov = SMOKE_3D_OVERRIDES[config.stem]
        if "mesh" in ov:
            assert set(ov["mesh"]).issubset(cfg["mesh"])
        if "parametric" in ov:
            assert set(ov["parametric"]).issubset(cfg["structure"]["parametric"])


@pytest.mark.slow
@pytest.mark.parametrize("config", CONFIGS_3D, ids=lambda p: p.stem)
def test_shipped_3d_example_runs_end_to_end(tmp_path, config):
    """Each 3D example (11..15) runs cleanly through the CLI with a coarse smoke mesh."""
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    if cfg.get("structure", {}).get("mode") == "custom_mesh":
        pytest.importorskip("gmsh")
    f0 = float(cfg["excitation"]["f_center"])
    ov = SMOKE_3D_OVERRIDES[config.stem]
    if "mesh" in ov:
        cfg["mesh"].update(ov["mesh"])
    if "parametric" in ov:
        cfg["structure"]["parametric"].update(ov["parametric"])
    cfg.setdefault("output", {})["quick_plot"] = False
    smoke_config = tmp_path / config.name
    smoke_config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out = tmp_path / config.stem
    dur = float(ov["cycles"]) / f0
    cmd = [
        sys.executable,
        "-m",
        "wavesimfem",
        "-c",
        str(smoke_config),
        "-q",
        "--duration",
        repr(dur),
        "--no-postprocess",
        "--output",
        str(out),
    ]
    subprocess.run(cmd, check=True, timeout=600)
    with np.load(out / "sensor_data.npz") as data:
        assert int(data["dimension"]) == 3
        assert data["sensor_coords"].ndim == 2 and data["sensor_coords"].shape[1] == 3
        observable = cfg.get("sensors", {}).get("observable", "displacement")
        key = {
            "displacement": "sensor_data_y",
            "velocity": "sensor_data_vy",
            "pressure": "sensor_data_pressure",
            "particle_velocity": "sensor_data_vy",
            "darcy_velocity": "sensor_data_qy",
        }[observable]
        assert np.isfinite(data[key]).all()
        assert np.abs(data[key]).max() > 0.0
        assert data["times"][-1] == pytest.approx(dur)
