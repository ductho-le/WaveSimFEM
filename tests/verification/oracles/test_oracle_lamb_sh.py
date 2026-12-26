"""Gate G2 analytical oracles: Lamb S0/A0 and 3D SH0/SH1 plate dispersion convergence.

Each oracle runs 3 proportionally refined resolutions, extracts the single-frequency
harmonic wavenumber ``k_FEM`` via unwrapped spatial phase fitting (no FFT bin
quantization), compares against an independent continuum analytical root, and asserts:
  - monotonic error decay;
  - convergence order within ``2.0 +- 0.3`` for Q1 meshes;
  - documented finest-mesh accuracy tolerance and exact SH/P-SV decoupling (< 1e-13).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from tests.verification.oracles._helpers import (
    assert_convergence_order_band,
    fit_harmonic_wavenumber,
    independent_lamb_a0_wavenumber,
    independent_lamb_s0_wavenumber,
)

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.device import CPU_DEVICE, select_device
from wavesimfem.lamb import sh_wavenumber
from wavesimfem.solvers import build_problem, solve_explicit

_RHO = 2700.0
_E = 70.0e9
_NU = 0.33
_C_T = math.sqrt(_E / (2.0 * (1.0 + _NU) * _RHO))
_HAS_CUDA = select_device("auto", log_func=None).is_gpu


@pytest.mark.ci
def test_oracle_lamb_s0_plate_convergence_order() -> None:
    """2D Lamb S0 wavenumber converges at O(h^2) on Q1 against Rayleigh-Lamb determinant."""
    thickness = 1.0e-3
    f0 = 400.0e3
    k_ref = independent_lamb_s0_wavenumber(f0, thickness, rho=_RHO, E=_E, nu=_NU)

    hs: list[float] = []
    errs: list[float] = []
    for mult in (2, 3, 4):
        cfg = parse_and_resolve_config(
            custom_cfg={
                "solver": {
                    "type": "explicit",
                    "device": "cpu",
                    "CFL": 0.5,
                    "duration": 40.0e-6,
                },
                "geometry": {"sensing_length": 0.10, "absorb_length": 0.04},
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "thickness": thickness,
                        "rho": _RHO,
                        "E": _E,
                        "nu": _NU,
                    },
                },
                "excitation": {
                    "f_center": f0,
                    "source_type": "tone_burst",
                    "n_cycles": 6,
                    "excitation_width": 0.002,
                    "source_fx": 1.0,
                    "source_fy": 0.0,
                },
                "mesh": {"nx": 32 * mult, "ny_per_region": [mult], "degree": 1},
                "sensors": {
                    "n_sensors": 31,
                    "sensor_offset": 0.02,
                    "sensor_pitch": 0.001,
                    "sensor_y": 0.5 * thickness,
                    "sample_rate": 20.0e6,
                },
                "postprocess": {"run_postprocess": False},
            }
        )
        model = build_problem(cfg)
        res = solve_explicit(model, device=CPU_DEVICE, quiet=True)
        k_num, phase_res = fit_harmonic_wavenumber(res.times, model.sensor_x, res.sensor_data_x, f0)
        assert phase_res < 0.05
        hs.append(1.0 / mult)
        errs.append(abs(k_num / k_ref - 1.0))

    assert_convergence_order_band(
        hs,
        errs,
        2.0,
        tol=0.3,
        max_final_err=0.02,
        label="Lamb S0 Q1",
    )


@pytest.mark.slow
def test_oracle_lamb_a0_plate_convergence_order() -> None:
    """2D Lamb A0 wavenumber converges at O(h^2) on Q1 against Rayleigh-Lamb determinant."""
    thickness = 1.0e-3
    f0 = 150.0e3
    k_ref = independent_lamb_a0_wavenumber(f0, thickness, rho=_RHO, E=_E, nu=_NU)
    dev = select_device("auto", log_func=None)

    hs: list[float] = []
    errs: list[float] = []
    for mult in (6, 8, 10):
        cfg = parse_and_resolve_config(
            custom_cfg={
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free" if dev.is_gpu else "auto",
                    "device": dev.device,
                    "CFL": 0.5,
                    "duration": 70.0e-6,
                },
                "geometry": {"sensing_length": 0.08, "absorb_length": 0.04},
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "thickness": thickness,
                        "rho": _RHO,
                        "E": _E,
                        "nu": _NU,
                    },
                },
                "excitation": {
                    "f_center": f0,
                    "source_type": "tone_burst",
                    "n_cycles": 5,
                    "excitation_width": 0.002,
                    "source_fx": 0.0,
                    "source_fy": 1.0,
                },
                "mesh": {"nx": 40 * mult, "ny_per_region": [mult], "degree": 1},
                "sensors": {
                    "n_sensors": 31,
                    "sensor_offset": 0.015,
                    "sensor_pitch": 0.0005,
                    "sensor_y": 0.5 * thickness,
                    "sample_rate": 10.0e6,
                },
                "postprocess": {"run_postprocess": False},
            }
        )
        model = build_problem(cfg)
        res = solve_explicit(model, device=dev, quiet=True)
        k_num, phase_res = fit_harmonic_wavenumber(res.times, model.sensor_x, res.sensor_data_y, f0)
        assert phase_res < 0.05
        hs.append(1.0 / mult)
        errs.append(abs(k_num / k_ref - 1.0))

    assert_convergence_order_band(
        hs,
        errs,
        2.0,
        tol=0.3,
        max_final_err=0.02,
        label="Lamb A0 Q1",
    )


@pytest.mark.slow
def test_oracle_sh0_3d_plate_convergence_order() -> None:
    """3D pure SH0 wavenumber converges at O(h^2) on Q1 GLL with zero P-SV leakage."""
    thickness = 1.0e-3
    f0 = 400.0e3
    k_ref = 2.0 * math.pi * f0 / _C_T
    assert k_ref == pytest.approx(float(sh_wavenumber(f0, thickness, _C_T, mode=0)), rel=1e-13)
    dev = select_device("auto", log_func=None)

    hs: list[float] = []
    errs: list[float] = []
    for nx in (72, 96, 120):
        cfg = parse_and_resolve_config(
            custom_cfg={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.06,
                    "absorb_length": 0.02,
                    "sensing_width": 0.004,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "al",
                        "thickness": thickness,
                        "material_model": "isotropic",
                        "rho": _RHO,
                        "E": _E,
                        "nu": _NU,
                    },
                },
                "solid_boundaries": {"back": "periodic", "front": "periodic"},
                "mesh": {"degree": 1, "quadrature": "gll", "nx": nx, "nz": 2, "ny_per_region": [1]},
                "excitation": {
                    "source_kind": "traction",
                    "source_type": "tone_burst",
                    "n_cycles": 5,
                    "f_center": f0,
                    "traction_max": 1.0e6,
                    "spatial_profile": "line_z",
                    "source_x": 0.025,
                    "excitation_width": 0.002,
                    "source_fx": 0.0,
                    "source_fy": 0.0,
                    "source_fz": 1.0,
                    "source_boundary": "top",
                },
                "sensors": {
                    "observable": "displacement",
                    "n_sensors": 21,
                    "sensor_offset": 0.010,
                    "sensor_pitch": 0.001,
                    "sensor_y": thickness,
                    "sensor_z": 0.002,
                    "sample_rate": 20.0e6,
                },
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "CFL": 0.5,
                    "duration": 30.0e-6,
                    "device": dev.device,
                },
                "postprocess": {"run_postprocess": False},
            }
        )
        model = build_problem(cfg)
        res = solve_explicit(model, device=dev, quiet=True)
        uz = res.histories["sensor_data_z"]
        ux = res.histories["sensor_data_x"]
        uy = res.histories["sensor_data_y"]
        peak_z = float(np.max(np.abs(uz)))
        assert peak_z > 0.0
        leakage = max(float(np.max(np.abs(ux))), float(np.max(np.abs(uy)))) / peak_z
        assert leakage < 1e-13, f"SH0 cross-component leakage {leakage:.3e} >= 1e-13"

        k_num, phase_res = fit_harmonic_wavenumber(res.times, model.sensor_x, uz, f0)
        assert phase_res < 0.05
        hs.append(1.0 / nx)
        errs.append(abs(k_num / k_ref - 1.0))

    assert_convergence_order_band(
        hs,
        errs,
        2.0,
        tol=0.3,
        max_final_err=0.025,
        label="3D SH0 Q1",
    )


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA, reason="3D SH1 3-resolution convergence runs on CUDA GPU")
def test_oracle_sh1_3d_plate_convergence_order() -> None:
    """3D dispersive SH1 wavenumber (antisymmetric top-bottom) converges at O(h^2) on Q1 GLL."""
    thickness = 2.0e-3
    f0 = 1.25e6  # above SH1 cutoff (780 kHz), below SH2 cutoff (1.56 MHz)
    k_ref = math.sqrt((2.0 * math.pi * f0 / _C_T) ** 2 - (math.pi / thickness) ** 2)
    assert k_ref == pytest.approx(float(sh_wavenumber(f0, thickness, _C_T, mode=1)), rel=1e-13)
    dev = select_device("cuda:0", log_func=None)

    pts_top = [[0.036 + i * 0.0008, thickness, 0.002] for i in range(16)]
    pts_bot = [[0.036 + i * 0.0008, 0.0, 0.002] for i in range(16)]
    xs = np.array([pt[0] for pt in pts_top], dtype=np.float64)

    hs: list[float] = []
    errs: list[float] = []
    for mult in (4, 6, 8):
        cfg = parse_and_resolve_config(
            custom_cfg={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.05,
                    "absorb_length": 0.02,
                    "sensing_width": 0.004,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "al",
                        "thickness": thickness,
                        "material_model": "isotropic",
                        "rho": _RHO,
                        "E": _E,
                        "nu": _NU,
                    },
                },
                "solid_boundaries": {"back": "periodic", "front": "periodic"},
                "mesh": {
                    "degree": 1,
                    "quadrature": "gll",
                    "nx": 36 * mult,
                    "nz": 2,
                    "ny_per_region": [2 * mult],
                },
                "excitation": {
                    "source_kind": "traction",
                    "source_type": "tone_burst",
                    "n_cycles": 8,
                    "f_center": f0,
                    "traction_max": 1.0e6,
                    "spatial_profile": "line_z",
                    "source_x": 0.025,
                    "excitation_width": 0.0012,
                    "source_fx": 0.0,
                    "source_fy": 0.0,
                    "source_fz": 1.0,
                    "source_boundary": "top",
                },
                "sensors": {
                    "observable": "displacement",
                    "points": pts_top + pts_bot,
                    "sample_rate": 40.0e6,
                },
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "CFL": 0.5,
                    "duration": 36.0e-6,
                    "device": dev.device,
                },
                "postprocess": {"run_postprocess": False},
            }
        )
        model = build_problem(cfg)
        res = solve_explicit(model, device=dev, quiet=True)
        uz = res.histories["sensor_data_z"]
        ux = res.histories["sensor_data_x"]
        uy = res.histories["sensor_data_y"]
        peak_z = float(np.max(np.abs(uz)))
        assert peak_z > 0.0
        leakage = max(float(np.max(np.abs(ux))), float(np.max(np.abs(uy)))) / peak_z
        assert leakage < 1e-13, f"SH1 cross-component leakage {leakage:.3e} >= 1e-13"

        # Antisymmetric top-minus-bottom cancels symmetric SH0 exactly, isolating pure SH1
        uz_sh1 = 0.5 * (uz[:, :16] - uz[:, 16:])
        k_num, phase_res = fit_harmonic_wavenumber(res.times, xs, uz_sh1, f0)
        assert phase_res < 0.05
        hs.append(1.0 / mult)
        errs.append(abs(k_num / k_ref - 1.0))

    assert_convergence_order_band(
        hs,
        errs,
        2.0,
        tol=0.3,
        max_final_err=0.025,
        label="3D SH1 Q1",
    )
