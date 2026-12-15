"""Analytic limits and sampling contracts independent of a Gmsh installation."""

import numpy as np
import pytest

from wavesimfem.scattering import (
    faran_cylinder_modal_coefficients,
    polar_directivity,
    subtract_baseline,
)

_CYLINDER = dict(radius=0.005, rho_s=2700, c_L=6300, c_T=3100, rho_f=1000, c_f=1500)


def test_faran_rayleigh_limits_and_lossless_modes():
    ka = np.r_[0.0, np.geomspace(1e-13, 1e2, 121)]
    with np.errstate(invalid="raise", divide="raise", over="raise"):
        modes = faran_cylinder_modal_coefficients(ka * 1500 / 0.005, n_max=60, **_CYLINDER)
    assert np.isfinite(modes).all()
    assert (modes[:, 0] == 0).all()
    np.testing.assert_allclose(np.abs(1 + 2 * modes), 1, rtol=2e-11)
    # Leading plane-strain terms depend on the compressibility and density contrasts.
    small = (ka > 0) & (ka <= 1e-7)
    c0 = np.pi / 4 * (1000 * 1500**2 / (2700 * (6300**2 - 3100**2)) - 1)
    c1 = np.pi / 4 * (2700 - 1000) / (2700 + 1000)
    np.testing.assert_allclose(modes[0, small].imag / ka[small] ** 2, c0, rtol=1e-10)
    np.testing.assert_allclose(modes[1, small].imag / ka[small] ** 2, c1, rtol=1e-10)
    np.testing.assert_allclose(modes[2, small].imag / ka[small] ** 4, np.pi / 32, rtol=1e-10)


@pytest.mark.parametrize(
    "key,value", [("radius", 0), ("rho_f", -1), ("c_T", np.nan), ("n_max", 1.5)]
)
def test_faran_rejects_unphysical_parameters(key, value):
    with pytest.raises(ValueError, match=key):
        faran_cylinder_modal_coefficients(np.ones(2), **{**_CYLINDER, "n_max": 3, key: value})


def test_directivity_evaluates_off_bin_frequency_in_physical_units():
    t = 1.0 + np.arange(16) * 0.125
    f = 1.5 / (16 * 0.125)
    traces = np.cos(2 * np.pi * f * t[:, None]) * [1, 2]
    angles, amp = polar_directivity(t, traces, [0, np.pi], f)
    np.testing.assert_allclose(angles, [0, np.pi])
    np.testing.assert_allclose(amp, [1, 2], rtol=1e-13)
    with pytest.raises(ValueError, match="Nyquist"):
        polar_directivity(t, traces, angles, 4.01)
    with pytest.raises(ValueError, match="one angle"):
        polar_directivity(t, traces, angles[:1], f)


def test_baseline_rejects_broadcast_and_invalid_grids():
    archive = {
        "times": np.arange(4),
        "sensor_coords": [[0, 0], [1, 1]],
        "sensor_data_pressure": np.zeros((4, 2)),
    }
    with pytest.raises(ValueError, match="shape"):
        subtract_baseline(archive, {**archive, "sensor_data_pressure": np.ones((4, 1))})
    with pytest.raises(ValueError, match="coordinates"):
        subtract_baseline(archive, {**archive, "sensor_coords": [[np.nan, 0], [1, 1]]})
    with pytest.raises(ValueError, match="time grids"):
        subtract_baseline(archive, {**archive, "times": np.zeros(1)})
