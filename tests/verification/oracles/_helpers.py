"""Shared independent analytical references and convergence-order assertions for Gate G2."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import brentq


def assert_convergence_order_band(
    h_list: Sequence[float] | np.ndarray,
    err_list: Sequence[float] | np.ndarray,
    expected_order: float,
    *,
    tol: float = 0.3,
    tol_high: float | None = None,
    max_final_err: float | None = None,
    label: str = "",
) -> float:
    """Assert 3-resolution convergence order lies within ``[expected - tol, expected + tol_high]``.

    Also requires positive finite errors that strictly decrease with refinement,
    and optionally bounds the finest-resolution error by ``max_final_err``.
    """
    hs = np.asarray(h_list, dtype=np.float64)
    errs = np.asarray(err_list, dtype=np.float64)
    prefix = f"[{label}] " if label else ""
    assert hs.ndim == 1 and errs.ndim == 1 and hs.shape == errs.shape and len(hs) >= 3, (
        f"{prefix}Expected >= 3 matching (h, err) points, got h={hs}, err={errs}"
    )
    assert np.all(hs > 0.0) and np.all(errs > 0.0), (
        f"{prefix}Non-positive h/err values: h={hs.tolist()}, err={errs.tolist()}"
    )
    assert np.isfinite(hs).all() and np.isfinite(errs).all(), (
        f"{prefix}Non-finite h/err values: h={hs.tolist()}, err={errs.tolist()}"
    )

    order_idx = np.argsort(hs)[::-1]  # coarse -> fine
    hs = hs[order_idx]
    errs = errs[order_idx]
    assert np.all(np.diff(hs) < 0.0), (
        f"{prefix}Grid sizes h must be strictly distinct and positive: h={hs.tolist()}"
    )
    assert np.all(np.diff(errs) < 0.0), (
        f"{prefix}Errors did not strictly decrease as h refined: "
        f"h={hs.tolist()}, err={errs.tolist()}"
    )

    slope = float(np.polyfit(np.log(hs), np.log(errs), 1)[0])
    upper_tol = tol if tol_high is None else float(tol_high)
    assert (expected_order - tol) <= slope <= (expected_order + upper_tol), (
        f"{prefix}Observed convergence order {slope:.3f} outside "
        f"[{expected_order - tol:.2f}, {expected_order + upper_tol:.2f}] "
        f"(h={hs.tolist()}, err={errs.tolist()})"
    )
    if max_final_err is not None:
        assert float(errs[-1]) <= max_final_err, (
            f"{prefix}Finest-mesh error {errs[-1]:.3e} > tolerance {max_final_err:.3e}"
        )
    return slope


def fit_harmonic_wavenumber(
    times: np.ndarray,
    positions: np.ndarray,
    histories: np.ndarray,
    frequency: float,
) -> tuple[float, float]:
    """Extract wavenumber ``k`` [rad/m] and phase-fit residual via single-frequency projection."""
    harmonic = trapezoid(
        histories * np.exp(-2j * np.pi * frequency * times)[:, None],
        times,
        axis=0,
    )
    assert np.isfinite(harmonic).all() and np.all(np.abs(harmonic) > 0.0)
    phase = np.unwrap(np.angle(harmonic))
    coeffs = np.polyfit(positions, phase, 1)
    residual = float(np.std(phase - np.polyval(coeffs, positions)))
    return float(-coeffs[0]), residual


def independent_lamb_a0_wavenumber(
    frequency: float, thickness: float, *, rho: float, E: float, nu: float
) -> float:
    """Solve the antisymmetric Rayleigh-Lamb determinant independently via ``brentq``."""
    c_t = math.sqrt(E / (2.0 * (1.0 + nu) * rho))
    c_l = math.sqrt(E * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu) * rho))
    omega = 2.0 * math.pi * frequency
    half_h = 0.5 * thickness

    def det(k: float) -> float:
        p = np.lib.scimath.sqrt((omega / c_l) ** 2 - k**2)
        q = np.lib.scimath.sqrt((omega / c_t) ** 2 - k**2)
        val = (q**2 - k**2) ** 2 * np.sin(p * half_h) * np.cos(q * half_h)
        val += 4.0 * k**2 * p * q * np.cos(p * half_h) * np.sin(q * half_h)
        return float(val.imag)

    return float(brentq(det, 1.0001 * omega / c_t, 10.0 * omega / c_t, xtol=1e-12))


def independent_lamb_s0_wavenumber(
    frequency: float, thickness: float, *, rho: float, E: float, nu: float
) -> float:
    """Solve the symmetric Rayleigh-Lamb determinant independently via ``brentq``."""
    c_t = math.sqrt(E / (2.0 * (1.0 + nu) * rho))
    c_l = math.sqrt(E * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu) * rho))
    c_plate = math.sqrt(E / (rho * (1.0 - nu**2)))
    omega = 2.0 * math.pi * frequency
    half_h = 0.5 * thickness

    def det(k: float) -> float:
        p = np.lib.scimath.sqrt((omega / c_l) ** 2 - k**2)
        q = np.lib.scimath.sqrt((omega / c_t) ** 2 - k**2)
        val = (q**2 - k**2) ** 2 * np.cos(p * half_h) * np.sin(q * half_h)
        val += 4.0 * k**2 * p * q * np.sin(p * half_h) * np.cos(q * half_h)
        return float(val.real)

    k_est = omega / c_plate
    return float(brentq(det, 0.8 * k_est, 0.999 * omega / c_t, xtol=1e-12))


def independent_rayleigh_wavenumber(frequency: float, *, rho: float, E: float, nu: float) -> float:
    """Solve the isotropic Rayleigh characteristic equation independently via ``brentq``."""
    c_t = math.sqrt(E / (2.0 * (1.0 + nu) * rho))
    c_l = math.sqrt(E * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu) * rho))
    kappa = c_t / c_l

    def char_eq(xi: float) -> float:
        return (2.0 - xi**2) ** 2 - 4.0 * math.sqrt(1.0 - xi**2) * math.sqrt(
            1.0 - (kappa * xi) ** 2
        )

    xi = float(brentq(char_eq, 0.5, 0.999, xtol=1e-13))
    return float(2.0 * math.pi * frequency / (xi * c_t))
