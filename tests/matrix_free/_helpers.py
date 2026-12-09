"""Shared configuration builders for the matrix-free test suite."""

from __future__ import annotations


def _base_plate_cfg(tmp_path, *, degree: int = 2, nx: int = 16, ny: int = 3) -> dict:
    return {
        "solver_type": "explicit",
        "device": "cpu",
        "sensing_length": 0.012,
        "absorb_length": 0.0045,  # intentionally non-cell-aligned sponge!
        "f_center": 5e5,
        "source_x": 0.006,
        "sensor_offset": 0.0015,
        "sensor_pitch": 0.001,
        "n_sensors": 5,
        "duration": 4e-6,
        "max_frequency": 1e6,
        "nx": nx,
        "ny_per_region": [ny],
        "CFL": 0.75,
        "degree": degree,
        "run_postprocess": False,
        "quick_plot": False,
        "output_dir": str(tmp_path),
        "structure_mode": "1_layer",
        "single_layer": {
            "name": "Aluminum",
            "thickness": 0.001,
            "rho": 2700.0,
            "E": 70e9,
            "nu": 0.33,
            "material_model": "isotropic",
        },
    }


def _trilayer_coupled_cfg(tmp_path, *, degree: int = 2) -> dict:
    """Fluid-bottom / anisotropic-viscoelastic-solid / fluid-top stack (2 disconnected fluid slabs!)."""
    return {
        "solver_type": "explicit",
        "device": "cpu",
        "sensing_length": 0.010,
        "absorb_length": 0.0033,  # non-cell-aligned
        "f_center": 5e5,
        "source_kind": "traction",
        "source_boundary": "interface",
        "source_y": 0.001,
        "source_region": "plate",
        "source_fx": 0.4,
        "source_fy": 0.9,
        "source_x": 0.005,
        "sensor_offset": 0.0015,
        "sensor_pitch": 0.001,
        "n_sensors": 4,
        "sensor_y": 0.001,
        "sensor_region": "plate",
        "sensor_observable": "velocity",
        "duration": 3.5e-6,
        "max_frequency": 1e6,
        "nx": 14,
        "ny_per_region": [3, 2, 3],
        "CFL": 0.7,
        "degree": degree,
        "run_postprocess": False,
        "quick_plot": False,
        "output_dir": str(tmp_path),
        "structure_mode": "plate_in_halfspaces",
        "bottom_halfspace": {
            "name": "water_bot",
            "thickness": 0.002,
            "absorb_depth": 0.0009,  # non-cell-aligned vertical sponge
            "material_model": "fluid",
            "fluid_formulation": "acoustic",
            "rho": 1000.0,
            "c": 1480.0,
        },
        "layers": [
            {
                "name": "plate",
                "thickness": 0.001,
                "material_model": "viscoelastic",
                "rho": 1600.0,
                # Monoclinic symmetric positive-definite C and Cv with nonzero D16, D26!
                "C": [1.1e11, 1.2e10, 4.5e9, 1.8e10, -2.5e9, 7.0e9],
                "Cv": [80.0, 12.0, 5.0, 20.0, -3.0, 9.0],
            }
        ],
        "top_halfspace": {
            "name": "oil_top",
            "thickness": 0.0018,
            "absorb_depth": 0.00075,
            "material_model": "fluid",
            "fluid_formulation": "acoustic",
            "rho": 850.0,
            "c": 1350.0,
        },
        "acoustic_boundaries": {
            "top": "radiation",
            "bottom": "radiation",
            "left": "rigid",
            "right": "radiation",
        },
    }


def _pure_fluid_prescribed_cfg(tmp_path, *, degree: int = 2, observable: str = "pressure") -> dict:
    return {
        "solver_type": "explicit",
        "device": "cpu",
        "sensing_length": 0.010,
        "absorb_length": 0.0027,
        "f_center": 4e5,
        "source_kind": "acoustic_pressure",
        "source_amplitude": 2.5e4,
        "source_boundary": "top",
        "source_x": 0.0045,
        "sensor_offset": 0.0012,
        "sensor_pitch": 0.001,
        "n_sensors": 5,
        "sensor_y": 0.0011,
        "sensor_observable": observable,
        "duration": 4e-6,
        "max_frequency": 1e6,
        "nx": 14,
        "ny_per_region": [4],
        "CFL": 0.75,
        "degree": degree,
        "run_postprocess": False,
        "quick_plot": False,
        "output_dir": str(tmp_path),
        "structure_mode": "1_layer",
        "single_layer": {
            "name": "water",
            "thickness": 0.0025,
            "material_model": "fluid",
            "fluid_formulation": "acoustic",
            "rho": 1000.0,
            "c": 1480.0,
        },
        "acoustic_boundaries": {
            "top": "rigid",
            "bottom": "pressure_release",
            "left": "radiation",
            "right": "radiation",
        },
    }
