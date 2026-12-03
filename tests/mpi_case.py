"""Small standalone regression driver, invoked by the MPI subprocess tests."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wavesimfem import run_simulation


def _build_config(out_dir: str, solver: str, history_storage: str, case_kind: str) -> dict:
    base = {
        "solver_type": solver,
        "history_storage": history_storage,
        "output_dir": out_dir,
        "sensing_length": 0.01,
        "absorb_length": 0.003,
        "source_x": 0.004,
        "f_center": 5e5,
        "sensor_offset": 0.00113,
        "sensor_pitch": 0.00107,
        "n_sensors": 4,
        "duration": 3e-6,
        "max_frequency": 5e5,
        "nx": 11,
        "CFL": 0.8,
        "run_postprocess": False,
    }
    plate = {
        "name": "aluminium",
        "thickness": 0.001,
        "rho": 2700.0,
        "E": 70e9,
        "nu": 0.33,
        "material_model": "isotropic",
    }
    if case_kind == "elastic":
        return {
            **base,
            "ny_per_region": [2],
            "structure_mode": "1_layer",
            "single_layer": plate,
        }
    fluid_bottom = {
        "name": "water_bottom",
        "thickness": 0.001,
        "rho": 1000.0,
        "c": 1480.0,
        "material_model": "fluid",
        "absorb_depth": 0.0005,
    }
    fluid_top = {
        "name": "water_top",
        "thickness": 0.001,
        "rho": 1000.0,
        "c": 1480.0,
        "material_model": "fluid",
        "absorb_depth": 0.0005,
    }
    coupled = {
        **base,
        "ny_per_region": [2, 2, 2],
        "structure_mode": "plate_in_halfspaces",
        "single_layer": plate,
        "bottom_halfspace": fluid_bottom,
        "top_halfspace": fluid_top,
    }
    if case_kind == "acoustic_solid":
        return coupled
    if case_kind == "acoustic_pressure":
        return {
            **coupled,
            "sensor_observable": "pressure",
            "sensor_region": "water_bottom",
            "sensor_y": -0.00037,
        }
    if case_kind == "acoustic_velocity":
        return {
            **coupled,
            "sensor_observable": "particle_velocity",
            "sensor_region": "water_bottom",
            "sensor_y": -0.00037,
        }
    raise ValueError(f"Unknown MPI regression case_kind: {case_kind!r}")


if __name__ == "__main__":
    out_dir = sys.argv[1]
    solver = sys.argv[2]
    history_storage = sys.argv[3] if len(sys.argv) > 3 else "memory"
    case_kind = sys.argv[4] if len(sys.argv) > 4 else "acoustic_solid"
    run_simulation(cfg=_build_config(out_dir, solver, history_storage, case_kind))
