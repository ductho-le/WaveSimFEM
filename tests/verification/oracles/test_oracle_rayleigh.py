"""Gate G2 analytical oracle: 2D Rayleigh surface-wave half-space convergence order.

Verifies 3-resolution proportional Q1 refinement against the independent
isotropic Rayleigh characteristic equation root (``k_R = omega / c_R``),
asserting convergence order within ``2.0 +- 0.3`` and < 1.2% final error.
"""

from __future__ import annotations

import math

import pytest
from tests.verification.oracles._helpers import (
    assert_convergence_order_band,
    fit_harmonic_wavenumber,
    independent_rayleigh_wavenumber,
)

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.device import select_device
from wavesimfem.materials import compute_rayleigh_speed
from wavesimfem.solvers import build_problem, solve_explicit

_STEEL = {"rho": 7850.0, "E": 210.0e9, "nu": 0.29}


@pytest.mark.slow
def test_oracle_rayleigh_halfspace_convergence_order() -> None:
    """Steel half-space surface-wave wavenumber converges at O(h^2) on Q1."""
    f0 = 1.0e6
    k_ref = independent_rayleigh_wavenumber(f0, **_STEEL)
    c_t = math.sqrt(_STEEL["E"] / (2.0 * (1.0 + _STEEL["nu"]) * _STEEL["rho"]))
    c_r_prod = compute_rayleigh_speed(c_t, nu=_STEEL["nu"])
    assert (2.0 * math.pi * f0 / k_ref) == pytest.approx(c_r_prod, rel=1e-12)

    dev = select_device("auto", log_func=None)
    hs: list[float] = []
    errs: list[float] = []
    for mult in (2, 3, 4):
        cfg = parse_and_resolve_config(
            custom_cfg={
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free" if dev.is_gpu else "auto",
                    "device": dev.device,
                    "CFL": 0.5,
                    "duration": 30.0e-6,
                },
                "geometry": {"sensing_length": 0.070, "absorb_length": 0.020},
                "structure": {
                    "mode": "halfspace",
                    "halfspace": {
                        "thickness": 0.025,
                        "absorb_depth": 0.010,
                        **_STEEL,
                    },
                },
                "excitation": {
                    "f_center": f0,
                    "source_type": "tone_burst",
                    "n_cycles": 6,
                    "excitation_width": 0.0008,
                    "source_x": 0.025,
                    "source_fx": 0.0,
                    "source_fy": 1.0,
                },
                "mesh": {"nx": 100 * mult, "ny_per_region": [30 * mult], "degree": 1},
                "sensors": {
                    "n_sensors": 21,
                    "sensor_offset": 0.032,
                    "sensor_pitch": 0.0008,
                    "sample_rate": 40.0e6,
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
        max_final_err=0.012,
        label="Rayleigh halfspace Q1",
    )
