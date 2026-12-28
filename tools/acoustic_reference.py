"""Independent continuum references for acoustic verification.

These functions use plane-wave potentials, impedance matching, and an exact
elastic layer propagator. They never import the finite-element implementation.
The convention is exp(i*k*x-i*omega*t), with positive compressive pressure.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def fluid_impedance_coefficients(rho_1, c_1, rho_2, c_2):
    """Normal-incidence pressure reflection/transmission and energy fractions."""
    z_1, z_2 = rho_1 * c_1, rho_2 * c_2
    reflection = (z_2 - z_1) / (z_2 + z_1)
    transmission = 2 * z_2 / (z_2 + z_1)
    return reflection, transmission, reflection**2, z_1 / z_2 * transmission**2


def fluid_solid_coefficients(rho_f, c_f, rho_s, c_p, c_s, angle):
    """Fluid incidence onto an isotropic solid, including P/S conversion.

    ``angle`` is in radians from the interface normal. The fluid is above the
    solid. The incident pressure amplitude is one Pa. Transmitted amplitudes
    are particle velocities in m/s along the downward P and SV polarizations.
    This 3x3 boundary calculation applies below and above critical angles.
    """
    sx_f = np.sin(angle)
    sx_p, sx_s = c_p / c_f * sx_f, c_s / c_f * sx_f
    cz_f = np.cos(angle)
    cz_p, cz_s = np.lib.scimath.sqrt(1 - sx_p**2), np.lib.scimath.sqrt(1 - sx_s**2)
    mu = rho_s * c_s**2
    lam = rho_s * c_p**2 - 2 * mu
    tau_p, tau_s = 2 * mu * sx_p * cz_p / c_p, mu * (cz_s**2 - sx_s**2) / c_s
    normal_p = -(lam * sx_p**2 + (lam + 2 * mu) * cz_p**2) / c_p
    normal_s = 2 * mu * cz_s * sx_s / c_s
    admittance = cz_f / (rho_f * c_f)
    system = np.array(
        [[admittance, cz_p, -sx_s], [1, normal_p, normal_s], [0, tau_p, tau_s]],
        dtype=complex,
    )
    reflection, v_p, v_s = np.linalg.solve(system, [admittance, -1, 0])
    transmitted_normal = -cz_p * v_p + sx_s * v_s
    transmitted_tangential = sx_p * v_p + cz_s * v_s
    fluid_normal = -admittance * (1 - reflection)
    fluid_tangential = sx_f / (rho_f * c_f) * (1 + reflection)
    return {
        "reflection": reflection,
        "velocity_p": v_p,
        "velocity_s": v_s,
        "normal_velocity_residual": transmitted_normal - fluid_normal,
        "normal_traction_residual": normal_p * v_p + normal_s * v_s + 1 + reflection,
        "tangential_traction": tau_p * v_p + tau_s * v_s,
        "tangential_slip": fluid_tangential - transmitted_tangential,
        "reflected_energy": float(abs(reflection) ** 2),
        "p_energy": float(rho_s * c_p * np.real(cz_p) * abs(v_p) ** 2 / admittance),
        "s_energy": float(rho_s * c_s * np.real(cz_s) * abs(v_s) ** 2 / admittance),
    }


def scholte_speed(rho_f, c_f, rho_s, c_p, c_s):
    """Nonzero subsonic root of the fluid-loaded Rayleigh (Scholte) secular equation.

    Parameterizes the root in ``u = sqrt(1 - (c / min(c_f, c_s))**2)`` so
    light-fluid/dense-solid pairs (e.g., air on steel, where ``c`` lies within
    ``< 1e-10`` of ``c_f``) are resolved without subtractive cancellation.
    """
    c_max = min(float(c_f), float(c_s))
    ratio_rho = float(rho_f) / float(rho_s)
    fluid_is_limit = float(c_f) <= float(c_s)

    def secular_u(u: float) -> float:
        one_minus_u2 = max(1.0 - u * u, 0.0)
        c2 = (c_max * c_max) * one_minus_u2
        s2 = c2 / (c_s * c_s)
        a = np.sqrt(max(1.0 - c2 / (c_p * c_p), 0.0))
        b = np.sqrt(max(1.0 - s2, 0.0)) if fluid_is_limit else u
        f = u if fluid_is_limit else np.sqrt(max(1.0 - c2 / (c_f * c_f), 0.0))
        return float((2.0 - s2) ** 2 - 4.0 * a * b + ratio_rho * (s2 * s2) * a / f)

    u_lo = 1e-15
    u_hi = 1.0 - 1e-12
    u_root = brentq(secular_u, u_lo, u_hi, xtol=1e-14, rtol=1e-14)
    return float(c_max * np.sqrt(1.0 - u_root * u_root))


def plate_secular(c, k, thickness, rho_f, c_f, rho_s, c_p, c_s, symmetry="A"):
    """Exact Merkulov secular function for a plate between identical fluid halfspaces.

    Uses the bounded hyperbolic-tangent form of the fluid-loaded Rayleigh-Lamb
    determinant so evaluation remains well-conditioned for arbitrary ``k * thickness``
    (avoiding exponential overflow in unscaled state propagators). Restriction to
    ``0 < c < min(c_f, c_s)`` selects nonleaky subsonic waves.
    ``A`` selects flexural symmetry; ``S`` selects extensional symmetry.
    """
    if symmetry not in ("A", "S"):
        raise ValueError(f"symmetry must be 'A' or 'S', got {symmetry!r}")
    if not 0 < c < min(c_f, c_s):
        raise ValueError("The reference requires 0 < phase speed < min(c_f, c_s)")
    kh = 0.5 * float(k) * float(thickness)
    s2 = (c / c_s) ** 2
    ap = float(np.sqrt(1.0 - (c / c_p) ** 2))
    as_ = float(np.sqrt(1.0 - s2))
    af = float(np.sqrt(1.0 - (c / c_f) ** 2))
    tp = float(np.tanh(kh * ap))
    ts = float(np.tanh(kh * as_))
    f_load = (rho_f / rho_s) * (s2 * s2) * ap / af
    if symmetry == "A":
        return float((2.0 - s2) ** 2 * tp - 4.0 * ap * as_ * ts + f_load)
    return float((2.0 - s2) ** 2 * ts - 4.0 * ap * as_ * tp + f_load * tp * ts)


def fluid_loaded_plate_speed(k, thickness, rho_f, c_f, rho_s, c_p, c_s, symmetry="A"):
    """Lowest positive subsonic plate root, obtained without FEM matrices."""
    if symmetry not in ("A", "S"):
        raise ValueError(f"symmetry must be 'A' or 'S', got {symmetry!r}")
    c_max = min(float(c_f), float(c_s))
    # Span thin-plate low-speed regime (c << c_max), mid-band, and thick-plate
    # Scholte limit (c -> c_max) without missing roots near either endpoint.
    low = np.geomspace(1e-7, 1e-2, 120, endpoint=False)
    mid = np.linspace(1e-2, 0.99, 400, endpoint=False)
    high = 1.0 - np.geomspace(1e-13, 1e-2, 160)[::-1]
    fracs = np.unique(np.concatenate([low, mid, high]))
    points = fracs * c_max
    kwargs = (k, thickness, rho_f, c_f, rho_s, c_p, c_s, symmetry)
    values = [plate_secular(float(c), *kwargs) for c in points]
    for a, b, va, vb in zip(points[:-1], points[1:], values[:-1], values[1:], strict=True):
        if va == 0.0:
            return float(a)
        if va * vb < 0:
            return float(
                brentq(plate_secular, float(a), float(b), args=kwargs, xtol=1e-12, rtol=1e-12)
            )
    raise ValueError("No subsonic plate root in the requested interval")


def elastic_parameters(rho, c_p, c_s):
    """Convert physical P/S speeds to isotropic E and nu for benchmark inputs."""
    mu = rho * c_s**2
    lam = rho * (c_p**2 - 2 * c_s**2)
    return {"rho": rho, "E": mu * (3 * lam + 2 * mu) / (lam + mu), "nu": lam / (2 * (lam + mu))}
