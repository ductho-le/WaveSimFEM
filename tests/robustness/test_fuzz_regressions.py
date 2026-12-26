"""Minimal deterministic regressions for all 22 config-fuzzing contract violations (WS4-01..22).

Every test here asserts the required contract: invalid configs must raise
``ValueError`` (specifically :class:`~wavesimfem.errors.ConfigError`, a
``ValueError`` subclass), and passing configs must not crash inside
``build_problem`` with ``TypeError``, ``AttributeError``, ``IndexError``,
``ZeroDivisionError``, or ``OverflowError``.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from tests.robustness._strategies import SHIPPED_CONFIGS, shrink_layered_config

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.solvers import build_problem


def _cfg(name: str) -> dict[str, Any]:
    return copy.deepcopy(SHIPPED_CONFIGS[name])


@pytest.mark.ci
def test_fuzz_01_huge_int_in_config_int_helper() -> None:
    cfg = _cfg("01_plate_aluminum_lamb.yaml")
    cfg["geometry"]["dimension"] = 10**25
    with pytest.raises(ValueError):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.ci
def test_fuzz_02_huge_int_in_mpi_grid() -> None:
    cfg = _cfg("11_plate_3d_aluminum_lamb_sh.yaml")
    cfg["solver"]["mpi_grid"] = [10**25, 1]
    with pytest.raises(ValueError):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.ci
def test_fuzz_03_huge_int_in_mesh_nx_or_ny() -> None:
    cfg = _cfg("01_plate_aluminum_lamb.yaml")
    cfg["mesh"]["nx"] = 10**25
    with pytest.raises(ValueError):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.ci
def test_fuzz_04_huge_int_in_irregular_sensor_count() -> None:
    cfg = _cfg("10_cylinder_faran_scattering.yaml")
    cfg["sensors"]["layout"]["n_sensors"] = 10**25
    with pytest.raises(ValueError):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.ci
@pytest.mark.parametrize(
    "cfg_name",
    ["01_plate_aluminum_lamb.yaml", "10_cylinder_faran_scattering.yaml"],
)
def test_fuzz_05_non_numeric_source_fz_in_2d(cfg_name: str) -> None:
    cfg = _cfg(cfg_name)
    cfg["excitation"]["source_fz"] = {"bad": 1}
    with pytest.raises(ValueError):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.ci
def test_fuzz_06_huge_disp_f_min_causes_zero_division() -> None:
    cfg = _cfg("11_plate_3d_aluminum_lamb_sh.yaml")
    cfg["postprocess"]["f_min"] = 1e308
    cfg["postprocess"]["f_max"] = None
    cfg["postprocess"]["k_max"] = None
    with pytest.raises(ValueError):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.ci
def test_fuzz_07_zero_disp_f_max_causes_zero_division() -> None:
    cfg = _cfg("11_plate_3d_aluminum_lamb_sh.yaml")
    cfg["postprocess"]["f_min"] = None
    cfg["postprocess"]["f_max"] = "0 Hz"
    cfg["postprocess"]["k_max"] = None
    with pytest.raises(ValueError):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.ci
def test_fuzz_08_huge_sensing_length_auto_sensors_overflow() -> None:
    cfg = _cfg("01_plate_aluminum_lamb.yaml")
    cfg["geometry"]["sensing_length"] = 1e307
    cfg["sensors"] = {}
    with pytest.raises(ValueError):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.ci
def test_fuzz_09_huge_fluid_sound_speed_overflow() -> None:
    cfg = _cfg("07_fluid_acoustic.yaml")
    cfg["structure"]["single_layer"]["c"] = 1e200
    with pytest.raises(ValueError):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.ci
def test_fuzz_10_non_mapping_parametric_with_cracks() -> None:
    cfg = _cfg("15_plate_3d_penny_crack.yaml")
    cfg["structure"]["parametric"] = True
    with pytest.raises(ValueError):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.ci
def test_fuzz_11_non_numeric_length_in_geometry_spec() -> None:
    cfg = _cfg("10_cylinder_faran_scattering.yaml")
    cfg["mesh"]["mesh_size"] = {}
    with pytest.raises(ValueError):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.ci
def test_fuzz_12_non_iterable_sensor_points() -> None:
    cfg = _cfg("11_plate_3d_aluminum_lamb_sh.yaml")
    cfg["sensors"]["points"] = True
    with pytest.raises(ValueError):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.ci
def test_fuzz_13_non_numeric_layout_angles() -> None:
    cfg = _cfg("10_cylinder_faran_scattering.yaml")
    cfg["sensors"]["layout"]["start_deg"] = None
    with pytest.raises(ValueError):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.ci
def test_fuzz_14_non_numeric_unstructured_fallback_sensor_y() -> None:
    cfg = _cfg("10_cylinder_faran_scattering.yaml")
    cfg["sensors"].pop("layout", None)
    cfg["sensors"]["n_sensors"] = 3
    cfg["sensors"]["sensor_y"] = {}
    with pytest.raises(ValueError):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.ci
def test_fuzz_15_non_iterable_absorb_regions_names() -> None:
    cfg = _cfg("10_cylinder_faran_scattering.yaml")
    cfg["absorbing_boundaries"] = {
        "type": "regions",
        "regions": {"names": 1, "distance_from": "outer", "thickness": 1e-3},
    }
    with pytest.raises(ValueError):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.ci
@pytest.mark.parametrize("bad_cracks", [1, True])
def test_fuzz_16_non_sequence_cracks(bad_cracks: Any) -> None:
    cfg = _cfg("10_cylinder_faran_scattering.yaml")
    cfg["structure"]["cracks"] = bad_cracks
    with pytest.raises(ValueError):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.ci
def test_fuzz_17_non_numeric_unit_scale() -> None:
    cfg = _cfg("10_cylinder_faran_scattering.yaml")
    cfg["mesh"]["unit_scale"] = {}
    with pytest.raises(ValueError):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.ci
def test_fuzz_18_non_numeric_parametric_extent() -> None:
    cfg = _cfg("10_cylinder_faran_scattering.yaml")
    cfg["structure"]["parametric"]["radius_outer"] = {}
    with pytest.raises(ValueError):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.ci
def test_fuzz_19_build_problem_short_parametric_center() -> None:
    pytest.importorskip("gmsh")
    cfg = _cfg("10_cylinder_faran_scattering.yaml")
    cfg["structure"]["parametric"]["center"] = [1.0]
    with pytest.raises(ValueError):
        resolved = parse_and_resolve_config(custom_cfg=cfg)
        build_problem(resolved)


@pytest.mark.ci
def test_fuzz_20_build_problem_non_mapping_parametric_defect() -> None:
    pytest.importorskip("gmsh")
    cfg = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1e-6},
        "geometry": {"dimension": 2},
        "structure": {
            "mode": "custom_mesh",
            "regions": [
                {
                    "name": "plate",
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70e9,
                    "nu": 0.33,
                }
            ],
            "parametric": {
                "geometry": "plate_with_defect",
                "length": 0.02,
                "thickness": 0.004,
                "h_mesh": 0.002,
                "defect": "not_a_dict",
            },
        },
        "mesh": {
            "source": "parametric_defect",
            "element_type": "triangle",
            "degree": 1,
            "lumping": "row_sum",
        },
        "excitation": {
            "source_kind": "traction",
            "f_center": 5e5,
            "traction_max": 1e6,
            "source_physical_group": "top",
            "source_center": [0.005, 0.004],
            "excitation_width": 2e-3,
        },
        "sensors": {"observable": "displacement", "points": [[0.01, 0.002]]},
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False},
    }
    with pytest.raises(ValueError):
        resolved = parse_and_resolve_config(custom_cfg=cfg)
        build_problem(resolved)


@pytest.mark.ci
def test_fuzz_21_build_problem_fluid_speed_underflow_zero_K() -> None:
    cfg = shrink_layered_config(_cfg("07_fluid_acoustic.yaml"))
    cfg["structure"]["single_layer"]["c"] = 1e-308
    with pytest.raises(ValueError):
        resolved = parse_and_resolve_config(custom_cfg=cfg)
        build_problem(resolved)


@pytest.mark.ci
def test_fuzz_22_build_problem_3d_sigma_underflow_zero_division() -> None:
    cfg = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1e-6},
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.01,
            "absorb_length": 0.005,
            "sensing_width": 0.01,
            "absorb_width": 0.005,
        },
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "W",
                "thickness": 1e-3,
                "material_model": "fluid",
                "rho": 1000.0,
                "K": 1e-308,
            },
        },
        "excitation": {
            "f_center": 1e6,
            "source_kind": "acoustic_volume",
            "source_amplitude": 1.0,
            "source_region": "W",
        },
        "mesh": {"nx": 4, "ny_per_region": [2], "nz": 2, "degree": 2, "quadrature": "gll"},
        "sensors": {"n_sensors": 3, "sensor_offset": 1e-3, "sensor_pitch": 1e-3},
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False},
    }
    with pytest.raises(ValueError):
        resolved = parse_and_resolve_config(custom_cfg=cfg)
        build_problem(resolved)
