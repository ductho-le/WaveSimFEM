"""Minimal fast config builders shared across ``tests/robustness/``."""

from __future__ import annotations

import copy
from typing import Any


def tiny_2d_solid_cfg(**solver_overrides: Any) -> dict[str, Any]:
    """Tiny 4x2 2D isotropic solid plate config (runs in <20 ms)."""
    solver = {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2e-7}
    solver.update(solver_overrides)
    return {
        "solver": solver,
        "geometry": {"dimension": 2, "sensing_length": 6e-3, "absorb_length": 2e-3},
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "Al",
                "thickness": 1.5e-3,
                "material_model": "isotropic",
                "rho": 2700.0,
                "E": 70e9,
                "nu": 0.33,
            },
        },
        "excitation": {"f_center": 1e6, "traction_max": 1e6, "source_x": 4e-3},
        "mesh": {"nx": 4, "ny_per_region": [2], "degree": 2},
        "sensors": {"n_sensors": 3, "sensor_offset": 0.5e-3, "sensor_pitch": 0.5e-3},
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False},
    }


def tiny_2d_coupled_cfg(**solver_overrides: Any) -> dict[str, Any]:
    """Tiny 4x(1+2) 2D coupled solid-fluid config (supports LTS, RKL2, CSR, MF, implicit)."""
    solver = {"type": "explicit", "CFL": 0.45, "device": "cpu", "duration": 2e-7}
    solver.update(solver_overrides)
    return {
        "solver": solver,
        "geometry": {"dimension": 2, "sensing_length": 6e-3, "absorb_length": 2e-3},
        "structure": {
            "mode": "N_layers",
            "layers": [
                {
                    "name": "Al",
                    "thickness": 1.5e-3,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70e9,
                    "nu": 0.33,
                },
                {
                    "name": "Water",
                    "thickness": 1.5e-3,
                    "material_model": "fluid",
                    "fluid_formulation": "acoustic",
                    "rho": 1000.0,
                    "c": 1480.0,
                },
            ],
        },
        "excitation": {
            "f_center": 1e6,
            "traction_max": 1e6,
            "source_x": 4e-3,
            "source_boundary": "bottom",
        },
        "mesh": {"nx": 4, "ny_per_region": [2, 4], "degree": 2},
        "sensors": {
            "n_sensors": 3,
            "sensor_offset": 0.5e-3,
            "sensor_pitch": 0.5e-3,
            "sensor_y": 0.5e-3,
            "observable": "displacement",
        },
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False},
    }


def tiny_2d_fluid_cfg(**solver_overrides: Any) -> dict[str, Any]:
    """Tiny 4x2 2D pure acoustic fluid config."""
    solver = {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2e-7}
    solver.update(solver_overrides)
    return {
        "solver": solver,
        "geometry": {"dimension": 2, "sensing_length": 6e-3, "absorb_length": 2e-3},
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "Water",
                "thickness": 2e-3,
                "material_model": "fluid",
                "fluid_formulation": "acoustic",
                "rho": 1000.0,
                "c": 1500.0,
            },
        },
        "excitation": {
            "source_kind": "acoustic_volume",
            "source_region": "Water",
            "f_center": 1e6,
            "source_amplitude": 1.0,
            "source_x": 4e-3,
        },
        "mesh": {"nx": 4, "ny_per_region": [2], "degree": 2},
        "sensors": {
            "n_sensors": 3,
            "sensor_offset": 0.5e-3,
            "sensor_pitch": 0.5e-3,
            "observable": "pressure",
        },
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False},
    }


def tiny_3d_solid_cfg(**solver_overrides: Any) -> dict[str, Any]:
    """Tiny 4x1x2 3D collocated GLL isotropic plate config (runs in <50 ms)."""
    solver = {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2e-7}
    solver.update(solver_overrides)
    return {
        "solver": solver,
        "geometry": {
            "dimension": 3,
            "sensing_length": 6e-3,
            "absorb_length": 0.0,
            "sensing_width": 6e-3,
            "absorb_width": 0.0,
        },
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "Al",
                "thickness": 1.5e-3,
                "material_model": "isotropic",
                "rho": 2700.0,
                "E": 70e9,
                "nu": 0.33,
            },
        },
        "excitation": {
            "f_center": 1e6,
            "traction_max": 1e6,
            "source_x": 3e-3,
            "source_z": 3e-3,
        },
        "mesh": {"nx": 4, "ny_per_region": [1], "nz": 2, "degree": 2, "quadrature": "gll"},
        "sensors": {"n_sensors": 3, "sensor_offset": 0.5e-3, "sensor_pitch": 0.5e-3},
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False},
    }


def tiny_3d_coupled_cfg(**solver_overrides: Any) -> dict[str, Any]:
    """Tiny 4x(1+3)x2 3D coupled solid-fluid config."""
    cfg = copy.deepcopy(tiny_3d_solid_cfg(**solver_overrides))
    cfg["solver"].setdefault("CFL", 0.45)
    cfg["structure"] = {
        "mode": "N_layers",
        "layers": [
            {
                "name": "Al",
                "thickness": 1.5e-3,
                "material_model": "isotropic",
                "rho": 2700.0,
                "E": 70e9,
                "nu": 0.33,
            },
            {
                "name": "Water",
                "thickness": 1.5e-3,
                "material_model": "fluid",
                "fluid_formulation": "acoustic",
                "rho": 1000.0,
                "c": 1480.0,
            },
        ],
    }
    cfg["excitation"]["source_boundary"] = "bottom"
    cfg["mesh"]["ny_per_region"] = [1, 3]
    cfg["sensors"]["sensor_y"] = 0.5e-3
    cfg["sensors"]["observable"] = "displacement"
    return cfg
