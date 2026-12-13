"""Analytical 2D curved fluid-solid scattering references and scattered-field utilities.

Provides:
  - Exact Faran (1951) partial-wave scattering coefficients ``R_n(omega)`` for an
    isotropic elastic cylinder immersed in an inviscid acoustic fluid, plus the
    rigid-cylinder (Morse-Ingard) limit.
  - Exact Graf addition-theorem transient synthesis for a finite-distance 2D
    Gaussian acoustic monopole source ``q(x, t) = A * s(t) * g_sigma(x - x_s)``,
    matching WaveSimFEM's exact SI PDE convention with zero adjustable parameters.
  - Baseline subtraction (``u_scat = u_total - u_baseline``) and polar scattering
    directivity extraction.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import h1vp, hankel1, jv, jvp

from wavesimfem.sources import acoustic_waveform_vec as _acoustic_waveform_vec

__all__ = [
    "faran_cylinder_modal_coefficients",
    "faran_form_function",
    "faran_transient_monopole_pressure",
    "polar_directivity",
    "rigid_cylinder_modal_coefficients",
    "subtract_baseline",
]


def rigid_cylinder_modal_coefficients(k_f: np.ndarray, radius: float, n_max: int) -> np.ndarray:
    """Exact Morse-Ingard scattering coefficients ``R_n = -J_n'(ka) / H_n^{(1)'}(ka)``.

    Returns complex array of shape ``(n_max + 1, len(k_f))``.
    """
    kf = np.asarray(k_f, dtype=np.complex128)
    x = kf * float(radius)
    out = np.zeros((n_max + 1, len(kf)), dtype=np.complex128)
    nz = np.abs(x) > 1e-12
    xz = x[nz]
    for n in range(n_max + 1):
        jp = jvp(n, xz, 1)
        hp = h1vp(n, xz, 1)
        ok = np.isfinite(jp) & np.isfinite(hp) & (np.abs(hp) > 1e-200) & (np.abs(jp) > 1e-300)
        vals = np.zeros_like(xz, dtype=np.complex128)
        if np.any(ok):
            vals[ok] = -jp[ok] / hp[ok]
        out[n, nz] = vals
    return out


def _safe_bessel_logderiv(n: int, x: np.ndarray) -> np.ndarray:
    """Compute ``x * J_n'(x) / J_n(x)`` without underflow for small ``|x|``."""
    # Exact recurrence: x J_n'(x) / J_n(x) = n - x * J_{n+1}(x) / J_n(x)
    # Using scipy.special.jv: when |J_n(x)| underflows for small |x| << n,
    # the asymptotic expansion gives x J_n'(x) / J_n(x) = n - x^2 / (2*(n+1)) + O(x^4).
    jn = jv(n, x)
    jn1 = jv(n + 1, x)
    good = np.abs(jn) > 1e-200
    ratio = np.empty_like(x, dtype=np.complex128)
    ratio[good] = x[good] * (jn1[good] / jn[good])
    xg = x[~good]
    ratio[~good] = (xg * xg) / (2.0 * (n + 1.0))
    return n - ratio


def _safe_hankel1_logderiv(n: int, x: np.ndarray) -> np.ndarray:
    """Compute ``x * H_n^{(1)'}(x) / H_n^{(1)}(x)`` without overflow for small ``|x|``."""
    # Exact recurrence: x H_n'(x) / H_n(x) = n - x * H_{n+1}(x) / H_n(x)
    # For small |x| << n (n >= 1): H_n(x) ~ -i (n-1)!/pi (2/x)^n -> x H_n'/H_n -> -n.
    hn = hankel1(n, x)
    hn1 = hankel1(n + 1, x)
    good = np.isfinite(hn) & np.isfinite(hn1) & (np.abs(hn) > 1e-200) & (np.abs(hn) < 1e200)
    out = np.empty_like(x, dtype=np.complex128)
    out[good] = n - x[good] * (hn1[good] / hn[good])
    out[~good] = -float(n)
    return out


def faran_cylinder_modal_coefficients(
    omega: np.ndarray,
    *,
    radius: float,
    rho_s: float,
    c_L: float,
    c_T: float,
    rho_f: float,
    c_f: float,
    n_max: int,
) -> np.ndarray:
    """Exact Faran (1951) plane-strain elastic cylinder scattering coefficients ``R_n(omega)``.

    Uses column-normalized Helmholtz potentials (Bessel/Hankel log-derivatives)
    so the 3x3 boundary system stays ``O(1)`` and immune to Bessel underflow or
    Hankel overflow across all frequencies and mode orders.

    Every lossless mode satisfies exact unitarity ``|1 + 2 R_n(omega)| = 1``.

    Returns
    -------
    R_n : ndarray of complex128, shape ``(n_max + 1, len(omega))``
    """
    w = np.asarray(omega, dtype=np.complex128)
    a = float(radius)
    mu = float(rho_s) * float(c_T) ** 2
    out = np.zeros((n_max + 1, len(w)), dtype=np.complex128)

    nz = np.abs(w) > 1e-12
    if not np.any(nz):
        return out

    wz = w[nz]
    kf = wz / float(c_f)
    kL = wz / float(c_L)
    kT = wz / float(c_T)
    xf = kf * a
    xL = kL * a
    xT = kT * a
    # Dimensionless fluid-to-solid inertia ratio factor: mu / (rho_f * omega^2 * a^2)
    # Using exact scaled variables:
    #   alpha_L = xL * J_n'(xL) / J_n(xL)
    #   alpha_T = xT * J_n'(xT) / J_n(xT)
    #   beta_f  = xf * J_n'(xf) / J_n(xf)
    #   gamma_f = xf * H_n'(xf) / H_n(xf)
    #   R_n = (J_n(xf) / H_n(xf)) * R_tilde_n
    inv_rf_w2_a = 1.0 / (float(rho_f) * wz * wz * a)
    a2 = a * a

    # n = 0 (purely radial compression; shear potential Psi_0 = 0, exact 2x2 system)
    al0 = _safe_bessel_logderiv(0, xL)
    bf0 = _safe_bessel_logderiv(0, xf)
    gf0 = _safe_hankel1_logderiv(0, xf)
    j0_f = jv(0, xf)
    h0_f = hankel1(0, xf)
    ok0 = np.isfinite(j0_f) & np.isfinite(h0_f) & (np.abs(h0_f) > 1e-200)

    # Row 0: (al0 / a) * A_tilde - (gf0 * inv_rf_w2_a) * R_tilde = bf0 * inv_rf_w2_a
    # Row 1: (-rho_s * w^2 - 2*mu*al0/a^2) * A_tilde + R_tilde = -1
    m00 = al0 / a
    m01 = -gf0 * inv_rf_w2_a
    m10 = -float(rho_s) * wz * wz - (2.0 * mu / a2) * al0
    m11 = np.ones_like(wz)
    rhs0 = bf0 * inv_rf_w2_a
    rhs1 = -np.ones_like(wz)
    r_tilde0 = (m00 * rhs1 - m10 * rhs0) / (m00 * m11 - m01 * m10)
    r0 = np.zeros_like(wz)
    r0[ok0] = (j0_f[ok0] / h0_f[ok0]) * r_tilde0[ok0]
    out[0, nz] = r0

    # n >= 1 (column-normalized 3x3 P-SV + fluid system)
    for n in range(1, n_max + 1):
        alL = _safe_bessel_logderiv(n, xL)
        alT = _safe_bessel_logderiv(n, xT)
        bf = _safe_bessel_logderiv(n, xf)
        gf = _safe_hankel1_logderiv(n, xf)
        jn_f = jv(n, xf)
        hn_f = hankel1(n, xf)
        ok = (
            np.isfinite(jn_f)
            & np.isfinite(hn_f)
            & (np.abs(hn_f) > 1e-200)
            & (np.abs(jn_f) > 1e-300)
        )
        if not np.any(ok):
            continue

        # Row 0: u_r = u_{f,r}  (columns scaled by J_n(xL), J_n(xT), H_n(xf), RHS by J_n(xf))
        a00 = alL / a
        a01 = np.full_like(wz, n / a)
        a02 = -gf * inv_rf_w2_a
        b0 = bf * inv_rf_w2_a

        # Row 1: sigma_rr + p = 0
        a10 = -float(rho_s) * wz * wz + (2.0 * mu / a2) * (n * n - alL)
        a11 = (2.0 * mu * n / a2) * (alT - 1.0)
        a12 = np.ones_like(wz)
        b1 = -np.ones_like(wz)

        # Row 2: sigma_rtheta / mu = 0
        a20 = -(2.0 * n / a2) * (alL - 1.0)
        a21 = (kT * kT) + (2.0 / a2) * (alT - n * n)

        c0 = a10 * a21 - a11 * a20
        c1 = a00 * a21 - a01 * a20
        r_tilde = (b0 * c0 - b1 * c1) / (a02 * c0 - a12 * c1)

        rn = np.zeros_like(wz)
        rn[ok] = (jn_f[ok] / hn_f[ok]) * r_tilde[ok]
        out[n, nz] = rn

    return out


def faran_form_function(
    frequencies: np.ndarray,
    angles_rad: np.ndarray,
    *,
    radius: float,
    rho_s: float,
    c_L: float,
    c_T: float,
    rho_f: float,
    c_f: float,
    n_max: int | None = None,
) -> np.ndarray:
    """Far-field plane-wave form function ``f_inf(f, theta)`` of shape ``(len(f), len(theta))``.

    Here ``theta = 0`` is forward scattering and ``theta = pi`` is backscattering.
    """
    freqs = np.asarray(frequencies, dtype=np.float64)
    ang = np.asarray(angles_rad, dtype=np.float64)
    omega = 2.0 * math.pi * freqs
    ka_max = float(np.max(np.abs(omega), initial=0.0) * radius / c_f)
    n_modes = int(
        n_max
        if n_max is not None
        else max(16, math.ceil(ka_max + 4.5 * ka_max ** (1.0 / 3.0) + 12))
    )
    R_n = faran_cylinder_modal_coefficients(
        omega,
        radius=radius,
        rho_s=rho_s,
        c_L=c_L,
        c_T=c_T,
        rho_f=rho_f,
        c_f=c_f,
        n_max=n_modes,
    )
    n_arr = np.arange(n_modes + 1, dtype=np.float64)
    eps_n = np.where(n_arr == 0, 1.0, 2.0)
    cos_nt = np.cos(np.outer(n_arr, ang))  # (N+1, n_ang)
    ka = omega * radius / c_f
    # Far-field H_n^(1)(kr) ~ sqrt(2/(pi kr)) exp(i(kr - n pi/2 - pi/4)); with
    # p_scat ~ sqrt(a / (2r)) f_inf exp(i kr), f_inf = (2 / sqrt(pi ka)) e^{-i pi/4} sum eps_n R_n cos(n theta).
    pref = np.where(
        ka > 0, 2.0 / np.sqrt(math.pi * np.maximum(ka, 1e-30)) * np.exp(-0.25j * math.pi), 0.0
    )
    modal_sum = (eps_n[:, None] * R_n).T @ cos_nt  # (len(f), n_ang)
    return pref[:, None] * modal_sum


def faran_transient_monopole_pressure(
    times: np.ndarray,
    sensor_coords: np.ndarray,
    *,
    source_center: tuple[float, float],
    excitation_width: float,
    source_amplitude: float,
    source_type: str,
    f_center: float,
    n_cycles: int | None = None,
    cylinder_center: tuple[float, float] = (0.0, 0.0),
    radius: float,
    rho_s: float,
    c_L: float,
    c_T: float,
    rho_f: float,
    c_f: float,
    rigid: bool = False,
    n_max: int | None = None,
    t_pad_factor: float = 4.0,
    damp_ratio: float = 200.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact unscaled transient incident & scattered pressure for a 2D Gaussian monopole.

    Solves the exact continuum PDE matching WaveSimFEM:
      ``(1/K_f) p_tt - (1/rho_f) laplacian(p) = A * s(t) * g_sigma(x - x_s)``
    using the exact on-shell Gaussian spectral factor ``exp(-0.5 * k_f^2 * sigma^2)``,
    Graf's addition theorem around ``cylinder_center``, exact Faran (1951) modal
    scattering coefficients ``R_n(omega)``, and complex-frequency wrap-around
    suppression ``omega_tilde = omega + i * eta``.

    Returns
    -------
    p_inc, p_scat : tuple of ndarray, each shape ``(len(times), len(sensor_coords))``
        Unscaled physical SI pressures [Pa]. Total pressure is ``p_inc + p_scat``.
    """
    t = np.asarray(times, dtype=np.float64)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all():
        raise ValueError("times must be a finite 1D array with at least 2 samples")
    coords = np.asarray(sensor_coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("sensor_coords must have shape (n_sensors, 2)")
    dt = float(t[1] - t[0])
    if dt <= 0.0 or not np.allclose(np.diff(t), dt, rtol=1e-6, atol=1e-15):
        raise ValueError("times must be strictly increasing and uniformly spaced")
    t0 = float(t[0])
    if t0 < -1e-12 * dt:
        raise ValueError(f"times must start at t >= 0 for causal synthesis, got t[0]={t0:g}")
    t0_shift = max(0.0, t0)

    n_t = len(t)
    total_span = max(n_t, math.ceil(float(t[-1]) / dt) + 1)
    n_fft = 1 << math.ceil(math.log2(max(256, math.ceil(t_pad_factor * total_span))))
    T_fft = n_fft * dt
    eta = math.log(float(damp_ratio)) / T_fft if damp_ratio > 1.0 else 0.0

    # Evaluate exact ramped acoustic waveform matching WaveSimFEM's acoustic_waveform_vec
    t_full = np.arange(n_fft, dtype=np.float64) * dt
    cfg_src = {
        "source_type": source_type,
        "f_center": float(f_center),
        "n_cycles": n_cycles,
    }
    s_t, _, _ = _acoustic_waveform_vec(t_full, cfg_src)
    # Apply complex-frequency damping exp(-eta * t) before forward FFT (e^{+i omega t} convention!)
    # Note: np.fft.rfft computes sum f(t) exp(-i omega t); conjugate gives sum f(t) exp(+i omega t)!
    s_damped = s_t * np.exp(-eta * t_full)
    # Using e^{-i omega t} physics convention: hat(f)(omega) = int f(t) exp(+i omega t) dt
    # = dt * conj(rfft(f))! And inverse is irfft(conj(hat(f))) / dt!
    s_hat = dt * np.conj(np.fft.rfft(s_damped))
    freqs = np.fft.rfftfreq(n_fft, d=dt)
    omega = 2.0 * math.pi * freqs + 1j * eta

    # Keep only active nonzero-frequency band (skip DC singularity when eta == 0)
    f_cut = min(float(freqs[-1]), 6.0 * float(f_center))
    active = (freqs <= f_cut) & (np.abs(omega) > 1e-12)
    w_act = omega[active]
    kf = w_act / float(c_f)

    sigma = float(excitation_width) / 3.0
    # Source spectral prefactor S0(omega) = (i/4) * rho_f * A * s_hat(omega) * exp(-0.5 * k_f^2 * sigma^2)
    S0 = (
        0.25j
        * float(rho_f)
        * float(source_amplitude)
        * s_hat[active]
        * np.exp(-0.5 * (kf * kf) * (sigma * sigma))
    )

    cx, cy = float(cylinder_center[0]), float(cylinder_center[1])
    sx, sy = float(source_center[0]) - cx, float(source_center[1]) - cy
    R_s = math.hypot(sx, sy)
    theta_s = math.atan2(sy, sx)

    dx = coords[:, 0] - cx
    dy = coords[:, 1] - cy
    r_rec = np.hypot(dx, dy)
    theta_rec = np.arctan2(dy, dx)
    d_src_rec = np.hypot(
        coords[:, 0] - float(source_center[0]), coords[:, 1] - float(source_center[1])
    )

    if R_s <= float(radius):
        raise ValueError("Acoustic source center must lie outside the solid cylinder")
    if np.any(r_rec < float(radius) * (1.0 - 1e-9)):
        raise ValueError("Fluid sensor coordinates must lie on or outside the cylinder (r >= a)")
    if np.any(d_src_rec <= 0.0):
        raise ValueError("Fluid sensor coordinates cannot coincide with source_center")

    ka_max = float(np.max(np.abs(kf)) * float(radius))
    n_modes = int(
        n_max
        if n_max is not None
        else max(18, math.ceil(ka_max + 4.5 * ka_max ** (1.0 / 3.0) + 14))
    )

    if rigid:
        R_n = rigid_cylinder_modal_coefficients(kf, radius=radius, n_max=n_modes)
    else:
        R_n = faran_cylinder_modal_coefficients(
            w_act,
            radius=radius,
            rho_s=rho_s,
            c_L=c_L,
            c_T=c_T,
            rho_f=rho_f,
            c_f=c_f,
            n_max=n_modes,
        )

    # Exact incident pressure at every receiver: S0(w) * H_0^(1)(kf * |x - x_s|)
    n_act = int(np.sum(active))
    n_rec = len(coords)
    p_inc_hat = np.zeros((len(freqs), n_rec), dtype=np.complex128)
    p_scat_hat = np.zeros((len(freqs), n_rec), dtype=np.complex128)

    p_inc_hat[active, :] = S0[:, None] * hankel1(0, np.outer(kf, d_src_rec))

    # Exact Graf + Faran scattered pressure sum over modes n = 0 .. n_modes
    phi = theta_rec - theta_s
    scat_act = np.zeros((n_act, n_rec), dtype=np.complex128)
    for n in range(n_modes + 1):
        eps_n = 1.0 if n == 0 else 2.0
        rn = R_n[n]
        active_n = np.isfinite(rn) & (np.abs(rn) > 0.0)
        if not np.any(active_n):
            continue
        kf_n = kf[active_n]
        h_src = hankel1(n, kf_n * R_s)  # (n_ok,)
        h_rec = hankel1(n, np.outer(kf_n, r_rec))  # (n_ok, n_rec)
        cos_phi = np.cos(n * phi)  # (n_rec,)
        term = (eps_n * h_src * rn[active_n])[:, None] * h_rec * cos_phi[None, :]
        good_n = np.all(np.isfinite(term), axis=1)
        idx_n = np.flatnonzero(active_n)[good_n]
        scat_act[idx_n] += term[good_n]
    p_scat_hat[active, :] = S0[:, None] * scat_act

    # Inverse FFT back to real time (with phase shift when times[0] > 0) and undo exp(-eta * t)
    if t0_shift > 0.0:
        shift = np.exp(-2j * math.pi * freqs * t0_shift)[:, None]
        p_inc_hat *= shift
        p_scat_hat *= shift
    exp_undamp = np.exp(eta * t)[:, None]
    p_inc = (np.fft.irfft(np.conj(p_inc_hat), n=n_fft, axis=0)[:n_t, :] / dt) * exp_undamp
    p_scat = (np.fft.irfft(np.conj(p_scat_hat), n=n_fft, axis=0)[:n_t, :] / dt) * exp_undamp
    return np.ascontiguousarray(p_inc, dtype=np.float64), np.ascontiguousarray(
        p_scat, dtype=np.float64
    )


def subtract_baseline(
    total_archive: dict[str, Any],
    baseline_archive: dict[str, Any],
    *,
    field_key: str = "sensor_data_pressure",
    coord_tol: float = 1e-9,
) -> dict[str, Any]:
    """Compute scattered wavefield ``u_scat = u_total - u_baseline`` with grid validation."""
    t_tot = np.asarray(total_archive["times"], dtype=np.float64)
    t_base = np.asarray(baseline_archive["times"], dtype=np.float64)
    if t_tot.shape != t_base.shape or not np.allclose(t_tot, t_base, rtol=1e-9, atol=1e-15):
        raise ValueError("Total and baseline archives have mismatched time grids")

    c_tot = np.asarray(total_archive["sensor_coords"], dtype=np.float64)
    c_base = np.asarray(baseline_archive["sensor_coords"], dtype=np.float64)
    if (
        c_tot.shape != c_base.shape
        or float(np.max(np.abs(c_tot - c_base), initial=0.0)) > coord_tol
    ):
        raise ValueError("Total and baseline archives have mismatched sensor coordinates")

    u_tot = np.asarray(total_archive[field_key], dtype=np.float64)
    u_base = np.asarray(baseline_archive[field_key], dtype=np.float64)
    return {
        "times": t_tot,
        "sensor_coords": c_tot,
        "total": u_tot,
        "baseline": u_base,
        "scattered": u_tot - u_base,
    }


def polar_directivity(
    times: np.ndarray,
    scattered_traces: np.ndarray,
    angles_rad: np.ndarray,
    frequency: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract normalized polar scattering amplitude ``|hat(p_scat)(f, theta)|`` at ``frequency``."""
    t = np.asarray(times, dtype=np.float64)
    traces = np.asarray(scattered_traces, dtype=np.float64)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all():
        raise ValueError("times must be a finite 1D array with at least 2 samples")
    dt = float(t[1] - t[0])
    if dt <= 0.0 or not np.allclose(np.diff(t), dt, rtol=1e-6, atol=1e-15):
        raise ValueError("times must be strictly increasing and uniformly spaced")
    if traces.ndim < 1 or traces.shape[0] != len(t):
        raise ValueError(
            f"scattered_traces first dimension ({traces.shape[0] if traces.ndim else 0}) "
            f"must match len(times) ({len(t)})"
        )
    spec = np.fft.rfft(traces, axis=0) * dt
    freqs = np.fft.rfftfreq(len(t), d=dt)
    idx = int(np.argmin(np.abs(freqs - float(frequency))))
    amps = np.abs(spec[idx])
    return np.asarray(angles_rad, dtype=np.float64), amps
