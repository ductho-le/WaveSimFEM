"""Acoustic verification against independent continuum reference solutions."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"


def _load_verification_modules():
    ref_spec = importlib.util.spec_from_file_location(
        "acoustic_reference", TOOLS / "acoustic_reference.py"
    )
    ref_mod = importlib.util.module_from_spec(ref_spec)
    prev_ref = sys.modules.get("acoustic_reference")
    sys.modules["acoustic_reference"] = ref_mod
    try:
        ref_spec.loader.exec_module(ref_mod)
        ver_spec = importlib.util.spec_from_file_location(
            "verify_acoustics", TOOLS / "verify_acoustics.py"
        )
        ver_mod = importlib.util.module_from_spec(ver_spec)
        prev_ver = sys.modules.get("verify_acoustics")
        sys.modules["verify_acoustics"] = ver_mod
        try:
            ver_spec.loader.exec_module(ver_mod)
        finally:
            if prev_ver is None:
                sys.modules.pop("verify_acoustics", None)
            else:
                sys.modules["verify_acoustics"] = prev_ver
    finally:
        if prev_ref is None:
            sys.modules.pop("acoustic_reference", None)
        else:
            sys.modules["acoustic_reference"] = prev_ref
    return ref_mod, ver_mod


reference, verify = _load_verification_modules()


def test_normal_reference_reduces_to_impedance_theory():
    result = reference.fluid_solid_coefficients(1000, 1500, 2000, 2500, 1200, 0)
    reflection, _, _, _ = reference.fluid_impedance_coefficients(1000, 1500, 2000, 2500)
    assert result["reflection"] == pytest.approx(reflection, abs=1e-14)
    assert result["velocity_s"] == 0
    assert result["velocity_p"] == pytest.approx(2 / (1000 * 1500 + 2000 * 2500))


@pytest.mark.parametrize("angle", [5, 20, 35, 50])
def test_oblique_reference_has_slip_zero_shear_and_energy_balance(angle):
    result = reference.fluid_solid_coefficients(1000, 1500, 2000, 2500, 1200, np.deg2rad(angle))
    assert abs(result["normal_velocity_residual"]) < 1e-20
    assert abs(result["normal_traction_residual"]) < 1e-12
    assert abs(result["tangential_traction"]) < 1e-12
    assert abs(result["tangential_slip"]) > 1e-8
    assert result["reflected_energy"] + result["p_energy"] + result["s_energy"] == pytest.approx(
        1, abs=1e-12
    )


def test_scholte_and_plate_references_have_physical_limits():
    c = reference.scholte_speed(1000, 1500, 2000, 2500, 1200)
    assert c == pytest.approx(1009.0411173762864, abs=1e-7)
    assert 0 < c < min(1500, 1200)
    # A0 tends to zero as k*h tends to zero, and speeds up with k*h.
    speeds = [
        reference.fluid_loaded_plate_speed(k, 0.2, 1000, 1500, 2000, 2500, 1200) for k in (1, 2, 4)
    ]
    assert 0 < speeds[0] < speeds[1] < speeds[2] < c


def test_rigid_cavity_has_one_pressure_field_and_constant_null_mode():
    problem = verify.build(verify.benchmark_config([verify.fluid()], 3, [3], degree=1))
    try:
        operators = verify.operators(problem)
        assert operators["Mp"].shape == (16, 16)
        assert operators["Ms"] is None or operators["Ms"].shape == (0, 0)
        assert len(problem.u_coords) == 0
        assert np.linalg.norm(operators["Kp"] @ np.ones(16)) < 1e-13
        assert np.all(operators["Mp"].diagonal() > 0)
    finally:
        problem.destroy()


@pytest.mark.slow
def test_cavity_spatial_convergence():
    assert verify.cavity_check()["status"] == "pass"


@pytest.mark.slow
def test_cavity_temporal_convergence():
    assert verify.temporal_check()["status"] == "pass"


@pytest.mark.slow
def test_pressure_release_and_normal_radiation():
    assert verify.boundary_check()["status"] == "pass"


@pytest.mark.slow
def test_density_contrast_transmission():
    assert verify.fluid_fluid_check()["status"] == "pass"


@pytest.mark.slow
def test_normal_fluid_solid_matches_reference_and_legacy():
    assert verify.scattering_check()["status"] == "pass"


@pytest.mark.slow
def test_oblique_fluid_solid_matches_independent_mode_conversion():
    assert verify.scattering_check(np.deg2rad(20))["status"] == "pass"


@pytest.mark.slow
def test_scholte_speed_and_localization_converge():
    assert verify.scholte_check()["status"] == "pass"


@pytest.mark.slow
def test_fluid_loaded_plate_dispersion():
    assert verify.plate_check()["status"] == "pass"


def test_acoustic_assembly_emits_no_deprecation_warnings():
    import warnings

    cfg = verify.benchmark_config([verify.fluid()], 4, [3], degree=1)
    cfg["acoustic_boundaries"]["right"] = "radiation"
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        problem = verify.build(cfg)
        problem.destroy()


@pytest.mark.parametrize(
    "offset,region", [(-5e-7, None), (5e-7, None), (0.0, "lower"), (0.0, "upper")]
)
def test_near_interface_sensor_validation_matches_assembly(offset, region):
    from wavesimfem.config import parse_and_resolve_config

    cfg = verify.benchmark_config(
        [verify.fluid("lower"), verify.fluid("upper")], 4, [10, 10], degree=1
    )
    cfg.update(sensor_y=1.0 + offset, sensor_region=region, sensor_observable="particle_velocity")
    cfg = parse_and_resolve_config(custom_cfg=cfg)
    problem = verify.build(cfg)
    try:
        assert problem.sensor_region["name"] == (region or ("lower" if offset < 0 else "upper"))
        assert problem.sensor_y == cfg["sensor_y"]
    finally:
        problem.destroy()


def test_exact_fluid_interface_requires_side_in_validation_and_assembly():
    from wavesimfem.config import parse_and_resolve_config

    cfg = verify.benchmark_config(
        [verify.fluid("lower"), verify.fluid("upper")], 4, [10, 10], degree=1
    )
    cfg.update(sensor_y=1.0, sensor_region=None, sensor_observable="particle_velocity")
    for validate in (lambda: parse_and_resolve_config(custom_cfg=cfg), lambda: verify.build(cfg)):
        with pytest.raises(ValueError, match=r"requires sensors\.region"):
            validate()


@pytest.mark.parametrize(
    "offset,observable,components", [(-5e-7, "displacement", 2), (5e-7, "pressure", 1)]
)
def test_near_solid_fluid_interface_auto_observable_agrees_with_preflight(
    offset, observable, components
):
    from wavesimfem.config import parse_and_resolve_config
    from wavesimfem.materials import preflight_estimate

    cfg = verify.benchmark_config([verify.solid(), verify.fluid()], 4, [10, 10], degree=1)
    cfg.update(sensor_y=1.0 + offset, sensor_region=None, sensor_observable="auto")
    cfg = parse_and_resolve_config(custom_cfg=cfg)
    assert preflight_estimate(cfg, rank=1)["sensor_components_est"] == components
    problem = verify.build(cfg)
    try:
        assert problem.observable == observable
    finally:
        problem.destroy()


def test_acoustic_reference_high_kh_plate_thin_plate_and_air_steel_scholte():
    """PHYS-F005: acoustic_reference stays accurate at high k*H, thin plates, and air-steel Scholte."""
    import warnings

    from tests.conftest import load_tool_module

    ref = load_tool_module("acoustic_reference")
    rho_f, c_f, rho_s, c_p, c_s = 1000.0, 1500.0, 2700.0, 6100.0, 3100.0
    c_scholte = ref.scholte_speed(rho_f, c_f, rho_s, c_p, c_s)

    # 1. High k*H: both A and S modes converge to Scholte speed with zero overflow warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for kh in (100.0, 500.0):
            for sym in ("A", "S"):
                c_got = ref.fluid_loaded_plate_speed(
                    kh / 0.2, 0.2, rho_f, c_f, rho_s, c_p, c_s, symmetry=sym
                )
                assert abs(c_got - c_scholte) / c_scholte < 1e-6, (kh, sym, c_got, c_scholte)
    assert not caught, f"Unexpected warnings in high-kH plate_secular: {caught}"

    # 2. Thin plate (k*H = 0.002): flexural A0 root < 0.01*c_f found accurately
    c_thin = ref.fluid_loaded_plate_speed(0.01, 0.2, rho_f, c_f, rho_s, c_p, c_s, symmetry="A")
    assert 0.0 < c_thin < 0.01 * c_f
    assert abs(ref.plate_secular(c_thin, 0.01, 0.2, rho_f, c_f, rho_s, c_p, c_s, "A")) < 1e-11

    # 3. Light-fluid / dense-solid (air on steel): Scholte root lies just below c_f = 343 m/s
    c_air_steel = ref.scholte_speed(1.225, 343.0, 7850.0, 5950.0, 3230.0)
    assert 342.999 < c_air_steel < 343.0
