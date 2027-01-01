"""Analytic limits and sampling contracts independent of a Gmsh installation."""

import numpy as np
import pytest
from scipy.special import jn_zeros, jve

from wavesimfem.scattering import (
    _bessel_correction,
    faran_cylinder_modal_coefficients,
    faran_transient_monopole_pressure,
    polar_directivity,
    rigid_cylinder_modal_coefficients,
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


def test_faran_2d_exact_bessel_zero_pole_and_large_imag_argument():
    """PHYS-F001: 2D Bessel ratio handles exact J_n zeros, large Im(x), and high-order small-x."""
    # 1. Exact floating-point zero of J_5(x_T): R_5 must stay smooth and match nearby x_T.
    x_t_zero = float(jn_zeros(5, 1)[0])
    w_zero = x_t_zero * _CYLINDER["c_T"] / _CYLINDER["radius"]
    w_probe = np.array([w_zero * (1.0 - 1e-7), w_zero, w_zero * (1.0 + 1e-7)])
    with np.errstate(invalid="raise", divide="raise", over="raise"):
        r_probe = faran_cylinder_modal_coefficients(w_probe, n_max=6, **_CYLINDER)
    r5_mid = 0.5 * (r_probe[5, 0] + r_probe[5, 2])
    rel_zero = abs(r_probe[5, 1] - r5_mid) / abs(r5_mid)
    assert rel_zero < 1e-10, f"Discontinuity at J_5(x_T)=0: rel={rel_zero:.3e}"
    assert np.isclose(abs(1.0 + 2.0 * r_probe[5, 1]), 1.0, atol=1e-13)
    # Direct _bessel_correction preserves true pole instead of returning small-x asymptotic.
    assert np.isinf(_bessel_correction(5, np.array([x_t_zero], dtype=np.complex128))[0])

    # 2. Large imaginary argument (no overflow / NaN).
    x_im = np.array([5.0 + 800.0j], dtype=np.complex128)
    with np.errstate(invalid="raise", divide="raise", over="raise"):
        corr_im = _bessel_correction(5, x_im)
    expected_im = x_im * (jve(6, x_im) / jve(5, x_im))
    assert np.isfinite(corr_im).all()
    np.testing.assert_allclose(corr_im, expected_im, rtol=1e-13)

    # 3. High-order small-argument underflow: matches Miller backward recurrence to <1e-12.
    n_hi, x_hi = 400, 50.0
    # Independent Miller recurrence from n_start = 520 down to 400
    ratio = 0.0
    for k in range(520, n_hi, -1):
        ratio = x_hi / (2.0 * k - x_hi * ratio)
    miller_ref = x_hi * ratio
    got_hi = float(np.real(_bessel_correction(n_hi, np.array([x_hi], dtype=np.complex128))[0]))
    assert got_hi == pytest.approx(miller_ref, rel=1e-12)


def test_2d_cylinder_modal_coefficients_negative_frequency_conjugate_symmetry():
    """PHYS-F002: 2D rigid & elastic cylinder modal coefficients obey R_n(-|w|) = conj(R_n(|w|))."""
    w_pos = np.array([2.0e5, 8.0e5, 2.5e6], dtype=np.float64)
    k_pos = w_pos / _CYLINDER["c_f"]

    r_el_pos = faran_cylinder_modal_coefficients(w_pos, n_max=10, **_CYLINDER)
    r_el_neg = faran_cylinder_modal_coefficients(-w_pos, n_max=10, **_CYLINDER)
    np.testing.assert_allclose(r_el_neg, np.conj(r_el_pos), rtol=1e-13, atol=1e-14)

    r_rg_pos = rigid_cylinder_modal_coefficients(k_pos, radius=_CYLINDER["radius"], n_max=10)
    r_rg_neg = rigid_cylinder_modal_coefficients(-k_pos, radius=_CYLINDER["radius"], n_max=10)
    np.testing.assert_allclose(r_rg_neg, np.conj(r_rg_pos), rtol=1e-13, atol=1e-14)

    # Mixed array containing negative real, positive real, and complex UHP frequencies
    w_mix = np.array([-w_pos[1], w_pos[1], w_pos[1] + 1.0e4j], dtype=np.complex128)
    r_mix = faran_cylinder_modal_coefficients(w_mix, n_max=10, **_CYLINDER)
    np.testing.assert_allclose(r_mix[:, 0], np.conj(r_mix[:, 1]), rtol=1e-13, atol=1e-14)
    assert np.isfinite(r_mix[:, 2]).all()


def test_faran_2d_near_surface_monopole_geometric_series_truncation():
    """PHYS-F003: Near-surface 2D monopole converges accurately with default n_max=None."""
    a = _CYLINDER["radius"]
    times = np.linspace(0.0, 40.0e-6, 401)
    coords = np.array([[a, 0.0], [0.0, a], [-a, 0.0]], dtype=np.float64)
    kw = dict(
        source_center=(-1.05 * a, 0.0),
        excitation_width=1.5e-3,
        source_amplitude=1.0,
        source_type="ricker",
        f_center=80.0e3,
        **_CYLINDER,
    )
    for rigid in (True, False):
        _, scat_def = faran_transient_monopole_pressure(times, coords, rigid=rigid, **kw)
        _, scat_ref = faran_transient_monopole_pressure(times, coords, rigid=rigid, n_max=300, **kw)
        assert np.isfinite(scat_def).all() and np.isfinite(scat_ref).all()
        rel = float(np.linalg.norm(scat_def - scat_ref) / np.linalg.norm(scat_ref))
        assert rel < 1e-5, f"2D near-surface default truncation err ({rigid=}): {rel:.3e}"


def test_polar_directivity_rejects_bool_frequency():
    """PHYS-F007: polar_directivity rejects boolean frequency inputs."""
    t = np.linspace(0.0, 1.0, 16)
    traces = np.ones((16, 2))
    with pytest.raises(ValueError, match="frequency"):
        polar_directivity(t, traces, [0.0, np.pi], True)


def test_faran_2d_transient_empty_coords_and_nonzero_t0():
    t = np.arange(200) * 1e-7
    coords = np.array([[0.010, 0.0], [0.0, 0.010]], dtype=np.float64)
    kw = dict(
        source_center=(-0.015, 0.0),
        excitation_width=3.5e-3,
        source_amplitude=1.0,
        source_type="ricker",
        f_center=200.0e3,
        **_CYLINDER,
    )
    with pytest.raises(ValueError, match="sensor_coords"):
        faran_transient_monopole_pressure(t, np.empty((0, 2)), **kw)
    p_inc_full, p_scat_full = faran_transient_monopole_pressure(t, coords, **kw)
    p_inc_sub, p_scat_sub = faran_transient_monopole_pressure(t[50:], coords, **kw)
    np.testing.assert_allclose(p_inc_sub, p_inc_full[50:], rtol=1e-11, atol=1e-14)
    np.testing.assert_allclose(p_scat_sub, p_scat_full[50:], rtol=1e-11, atol=1e-14)


def test_cylinder_modal_coefficients_complex_frequency_scaled():
    from scipy.special import h1vp, jvp

    a = _CYLINDER["radius"]
    cf = _CYLINDER["c_f"]
    x_vals = np.array([10.0 - 1000.0j, 10.0 - 400.0j, 10.0 + 50.0j, 10.0 + 340.0j], dtype=complex)
    with np.errstate(invalid="raise", divide="raise", over="raise"):
        r_rig = rigid_cylinder_modal_coefficients(x_vals / a, radius=a, n_max=5)
        r_el = faran_cylinder_modal_coefficients(x_vals * (cf / a), n_max=5, **_CYLINDER)
    assert np.isfinite(r_rig).all() and np.isfinite(r_el).all()
    # Lower half-plane asymptotics: J_n / H_n^(1) -> 1/2 so R_n -> -0.5 + 0j cleanly.
    np.testing.assert_allclose(r_rig[:, :2], -0.5 + 0.0j, atol=1e-12)
    np.testing.assert_allclose(r_el[:, :2], -0.5 + 0.0j, atol=1e-12)
    # Upper half-plane exact check against -J_n'(x) / H_n^(1)'(x).
    for idx in (2, 3):
        exact = np.array([-jvp(n, x_vals[idx]) / h1vp(n, x_vals[idx]) for n in range(6)])
        np.testing.assert_allclose(r_rig[:, idx], exact, rtol=1e-12)
    # Truly unrepresentable UHP overflow raises OverflowError cleanly (no warning, no silent 0).
    x_ovf = np.array([10.0 + 400.0j], dtype=complex)
    with np.errstate(invalid="raise", divide="raise", over="raise"):
        with pytest.raises(OverflowError, match="overflows float64"):
            rigid_cylinder_modal_coefficients(x_ovf / a, radius=a, n_max=2)
        with pytest.raises(OverflowError, match="overflows float64"):
            faran_cylinder_modal_coefficients(x_ovf * (cf / a), n_max=2, **_CYLINDER)
