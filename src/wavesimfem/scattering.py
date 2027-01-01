"""Analytical 2D cylinder and 3D sphere fluid-solid scattering references and utilities.

Provides:
  - Exact Faran (1951) partial-wave scattering coefficients ``R_n(omega)`` for an
    isotropic elastic cylinder (2D) or sphere (3D) immersed in an inviscid
    acoustic fluid, plus the rigid-cylinder / rigid-sphere (Morse-Ingard) limits
    and far-field form functions.
  - Exact Graf / spherical addition-theorem transient synthesis for finite-distance
    2D and 3D Gaussian acoustic monopole sources
    ``q(x, t) = A * s(t) * g_sigma(x - x_s)``, matching WaveSimFEM's exact SI PDE
    convention with zero adjustable parameters.
  - Baseline subtraction (``u_scat = u_total - u_baseline``) and polar scattering
    directivity extraction.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import eval_legendre, hankel1, hankel1e, jv, jve, yv

from wavesimfem.sources import acoustic_waveform_vec as _acoustic_waveform_vec

__all__ = [
    "faran_cylinder_modal_coefficients",
    "faran_form_function",
    "faran_sphere_form_function",
    "faran_sphere_modal_coefficients",
    "faran_transient_monopole_pressure",
    "faran_transient_sphere_monopole_pressure",
    "polar_directivity",
    "rigid_cylinder_modal_coefficients",
    "rigid_sphere_modal_coefficients",
    "subtract_baseline",
]


def _positive_parameters(**params: float) -> None:
    for name, value in params.items():
        if isinstance(value, (bool, np.bool_)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")


def _check_modes(n_max: int) -> None:
    if isinstance(n_max, bool) or not isinstance(n_max, (int, np.integer)) or n_max < 0:
        raise ValueError("n_max must be a nonnegative integer")


def rigid_cylinder_modal_coefficients(k_f: np.ndarray, radius: float, n_max: int) -> np.ndarray:
    """Exact Morse-Ingard scattering coefficients ``R_n = -J_n'(ka) / H_n^{(1)'}(ka)``.

    Returns complex array of shape ``(n_max + 1, len(k_f))``. Negative real
    wavenumbers use causal upper-half-plane conjugate symmetry
    ``R_n(-|k|) = conj(R_n(|k|))``.
    """
    _positive_parameters(radius=radius)
    _check_modes(n_max)
    kf = np.asarray(k_f, dtype=np.complex128)
    if kf.ndim != 1 or not np.isfinite(kf).all():
        raise ValueError("k_f must be a finite 1D array")
    x = kf * float(radius)
    out = np.zeros((n_max + 1, len(kf)), dtype=np.complex128)
    nz = np.abs(x) > 1e-12
    if not np.any(nz):
        return out
    xz = x[nz]
    is_real_pos = bool(np.all((np.imag(xz) == 0.0) & (np.real(xz) > 0.0)))
    is_real_any = bool(np.all(np.imag(xz) == 0.0))
    if not is_real_any:
        neg_real = (np.imag(x) == 0.0) & (np.real(x) < -1e-12)
        if np.any(neg_real):
            out[:, neg_real] = np.conj(
                rigid_cylinder_modal_coefficients(-kf[neg_real], radius=radius, n_max=n_max)
            )
            nz = nz & ~neg_real
            if not np.any(nz):
                return out
            xz = x[nz]
    neg_mask = (np.real(xz) < 0.0) if (is_real_any and not is_real_pos) else None
    for n in range(n_max + 1):
        if is_real_any:
            xr = np.abs(np.real(xz))
            jr = jv(n, xr)
            jr1 = jv(n + 1, xr)
            yr = yv(n, xr)
            yr1 = yv(n + 1, xr)
            ok = (
                np.isfinite(jr)
                & np.isfinite(jr1)
                & np.isfinite(yr)
                & np.isfinite(yr1)
                & (np.abs(yr) < 1e150)
                & (np.abs(yr1) < 1e150)
            )
            vals = np.zeros_like(xz, dtype=np.complex128)
            if np.any(ok):
                xok = xr[ok]
                re_den = n * jr[ok] - xok * jr1[ok]
                im_den = n * yr[ok] - xok * yr1[ok]
                den = re_den + 1j * im_den
                good = np.isfinite(re_den) & np.isfinite(im_den) & (np.abs(den) > 1e-300)
                if np.any(good):
                    idx_ok = np.flatnonzero(ok)[good]
                    vals[idx_ok] = -re_den[good] / den[good]
            if neg_mask is not None:
                vals = np.where(neg_mask, np.conj(vals), vals)
            out[n, nz] = vals
        else:
            gamma = _safe_hankel1_logderiv(n, xz)
            out[n, nz] = _complex_modal_ratio(n, float(n), xz, gamma)
    return out


def _bessel_ratio_cf(n: int, x: np.ndarray) -> np.ndarray:
    """Exact Gauss continued fraction for ``x * J_{n+1}(x) / J_n(x)`` when ``|x| < n``."""
    x2 = x * x
    cf = np.zeros_like(x, dtype=np.complex128)
    for k in range(32, 0, -1):
        cf = x2 / (2.0 * (n + k) - cf)
    return cf


def _bessel_correction_pair(n: int, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized pole-free pair ``(c, b)`` with ``b / c = x * J_{n+1}(x) / J_n(x)``.

    Uses exponentially scaled ``jve`` (preventing large-``|Im(x)|`` overflow),
    normalizes by ``max(|c|, |b|)`` so exact zeros of ``J_n(x)`` remain finite
    and accurate without dividing by ``J_n(x)``, and falls back to the exact
    Gauss continued fraction when both ``jve(n, x)`` and ``jve(n + 1, x)``
    underflow in the high-order small-argument regime.
    """
    jn = jve(n, x)
    jn1 = jve(n + 1, x)
    finite = np.isfinite(jn) & np.isfinite(jn1)
    c = np.ones_like(x, dtype=np.complex128)
    b = np.zeros_like(x, dtype=np.complex128)
    mag = np.zeros(x.shape, dtype=np.float64)
    if np.any(finite):
        mag[finite] = np.maximum(np.abs(jn[finite]), np.abs(jn1[finite]))
    direct = finite & (mag > 1e-200)
    if np.any(direct):
        xd = x[direct]
        cd = jn[direct]
        bd = xd * jn1[direct]
        scale = np.maximum(np.abs(cd), np.abs(bd))
        c[direct] = cd / scale
        b[direct] = bd / scale
    if not np.all(direct):
        u_mask = ~direct
        b[u_mask] = _bessel_ratio_cf(n, x[u_mask])
    return c, b


def _bessel_correction(n: int, x: np.ndarray) -> np.ndarray:
    """Return ``n - x J_n'(x) / J_n(x) = x J_{n+1}(x) / J_n(x)`` without cancellation.

    Uses exponentially scaled ``jve`` for complex arguments, exact Gauss
    continued fraction in the high-order small-argument underflow regime, and
    preserves true poles (``inf``) at exact real zeros of ``J_n(x)`` rather than
    misclassifying them as small-argument underflow.
    """
    jn = jve(n, x)
    jn1 = jve(n + 1, x)
    finite = np.isfinite(jn) & np.isfinite(jn1)
    abs_jn = np.where(finite, np.abs(jn), 0.0)
    abs_jn1 = np.where(finite, np.abs(jn1), 0.0)
    good = finite & (abs_jn > 1e-200)
    pole = finite & (~good) & (abs_jn1 > 1e-200)
    small = ~(good | pole)
    ratio = np.empty_like(x, dtype=np.complex128)
    if np.any(good):
        ratio[good] = x[good] * (jn1[good] / jn[good])
    if np.any(pole):
        ratio[pole] = np.inf
    if np.any(small):
        ratio[small] = _bessel_ratio_cf(n, x[small])
    return ratio


def _safe_hankel1_order_logderiv(
    n: int, nu: float, x: np.ndarray, small_fallback: float
) -> np.ndarray:
    """Compute ``n - x * H_{nu+1}^{(1)}(x) / H_{nu}^{(1)}(x)`` via scaled ``hankel1e``."""
    xa = np.asarray(x, dtype=np.complex128)
    he = hankel1e(nu, xa)
    he1 = hankel1e(nu + 1.0, xa)
    finite = np.isfinite(he) & np.isfinite(he1)
    safe_he = np.where(finite, he, 0.0)
    safe_he1 = np.where(finite, he1, 0.0)
    bounded = (
        finite
        & (np.abs(np.real(safe_he)) < 1e200)
        & (np.abs(np.imag(safe_he)) < 1e200)
        & (np.abs(np.real(safe_he1)) < 1e200)
        & (np.abs(np.imag(safe_he1)) < 1e200)
    )
    abs_he = np.abs(np.where(bounded, safe_he, 0.0))
    abs_he1 = np.abs(np.where(bounded, safe_he1, 0.0))
    good = bounded & (abs_he > 1e-100) & (abs_he < 1e200) & (abs_he1 < 1e200)
    out = np.empty_like(xa, dtype=np.complex128)
    if np.any(good):
        out[good] = n - xa[good] * (he1[good] / he[good])
    if not np.all(good):
        out[~good] = small_fallback
    return out


def _safe_hankel1_logderiv(n: int, x: np.ndarray) -> np.ndarray:
    """Compute ``x * H_n^{(1)'}(x) / H_n^{(1)}(x)`` stably across small ``|x|`` and large ``|Im(x)|``."""
    # Exact recurrence: x H_n'(x) / H_n(x) = n - x * H_{n+1}(x) / H_n(x).
    # Exponentially scaled hankel1e cancels exp(i*x) identically so large |Im(x)|
    # never underflows/overflows. For small |x| << n (n >= 1), x H_n'/H_n -> -n.
    return _safe_hankel1_order_logderiv(n, float(n), x, float(-n))


def _complex_modal_ratio(
    n: int,
    nu: float,
    x: np.ndarray,
    gamma: np.ndarray,
    *,
    stress: np.ndarray | None = None,
    iu: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate complex-argument modal ``R_n`` stably via scaled ``jve`` and ``hankel1e``.

    Uses ``J_nu(x) / H_nu^(1)(x) = (jve(nu, x) / hankel1e(nu, x)) * exp(Im(x) + |Im(x)| - i Re(x))``.
    For ``Im(x) <= 0`` the real exponent vanishes identically (preventing lower-half-plane
    overflow/underflow); for ``Im(x) > 0`` entries whose true magnitude exceeds float64 range
    raise ``OverflowError`` cleanly without emitting warnings or returning ``inf``.
    """
    xa = np.asarray(x, dtype=np.complex128)
    je = jve(nu, xa)
    je1 = jve(nu + 1.0, xa)
    he = hankel1e(nu, xa)
    finite = np.isfinite(je) & np.isfinite(je1) & np.isfinite(he) & np.isfinite(gamma)
    if stress is not None and iu is not None:
        finite = finite & np.isfinite(stress) & np.isfinite(iu)
    safe_he = np.where(finite, he, 0.0)
    bounded_he = finite & (np.abs(np.real(safe_he)) < 1e150) & (np.abs(np.imag(safe_he)) < 1e150)
    abs_he = np.abs(np.where(bounded_he, safe_he, 0.0))
    ok = bounded_he & (abs_he > 1e-200) & (abs_he < 1e150)
    if stress is None:
        safe_g = np.where(ok, gamma, 0.0)
        ok = ok & (np.abs(np.real(safe_g)) < 1e200) & (np.abs(np.imag(safe_g)) < 1e200)
        ok = ok & (np.abs(np.where(ok, safe_g, 0.0)) > 1e-200)
    out = np.zeros_like(xa, dtype=np.complex128)
    if not np.any(ok):
        return out
    x_ok = xa[ok]
    je_ok = je[ok]
    xjp = n * je_ok - x_ok * je1[ok]
    if stress is None or iu is None:
        num = xjp
        den = gamma[ok]
    else:
        s_ok = stress[ok]
        iu_ok = iu[ok]
        num = xjp * s_ok + je_ok * iu_ok
        den = gamma[ok] * s_ok + iu_ok
    good = np.isfinite(num) & np.isfinite(den)
    safe_den = np.where(good, den, 0.0)
    good = good & (np.abs(safe_den) > 1e-300)
    if not np.any(good):
        return out
    idx_ok = np.flatnonzero(ok)[good]
    q_scaled = -(num[good] / den[good]) / he[idx_ok]
    q_fin = np.isfinite(q_scaled)
    if not np.any(q_fin):
        return out
    idx_q = idx_ok[q_fin]
    q_val = q_scaled[q_fin]
    xg = xa[idx_q]
    exp_real = np.imag(xg) + np.abs(np.imag(xg))
    abs_q = np.abs(q_val)
    nonzero = abs_q > 0.0
    if np.any(nonzero) and np.any((np.log(abs_q[nonzero]) + exp_real[nonzero]) >= 709.0):
        raise OverflowError(
            f"Complex modal coefficient R_{n} overflows float64 (Im(k*a) too large in upper half-plane)"
        )
    phase = np.exp(-1j * np.real(xg))
    large_er = exp_real > 700.0
    res = np.zeros_like(q_val, dtype=np.complex128)
    direct = ~large_er
    if np.any(direct):
        res[direct] = (q_val[direct] * phase[direct]) * np.exp(exp_real[direct])
    if np.any(large_er):
        q_l = q_val[large_er]
        aq_l = abs_q[large_er]
        nz_l = aq_l > 0.0
        if np.any(nz_l):
            idx_l = np.flatnonzero(large_er)[nz_l]
            unit_l = (q_l[nz_l] / aq_l[nz_l]) * phase[idx_l]
            res[idx_l] = unit_l * np.exp(np.log(aq_l[nz_l]) + exp_real[idx_l])
    fin_res = np.isfinite(res)
    if np.any(fin_res):
        out[idx_q[fin_res]] = res[fin_res]
    return out


def _faran_cylinder_elastic_minors(
    n: int, xL: np.ndarray, xT: np.ndarray, u: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pole-free, cancellation-free 2D elastic cylinder boundary minors ``(S_n, U_n)``."""
    cl, bl = _bessel_correction_pair(n, xL)
    if n == 0:
        return 2.0 * bl - u * cl, -bl
    ct, bt = _bessel_correction_pair(n, xT)
    cl_ct = cl * ct
    bl_ct_p_cl_bt = bl * ct + cl * bt
    stress = (
        4.0 * n * (n - 1) * (u * cl_ct - (n + 1.0) * bl_ct_p_cl_bt)
        - (u * cl - 2.0 * bl) * (u * ct - 2.0 * bt)
        + 4.0 * n * n * bl * bt
    )
    radial = n * (u * cl_ct - 2.0 * bl_ct_p_cl_bt) + bl * (2.0 * bt - u * ct)
    return stress, radial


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

    Uses pole-free normalized Bessel pairs and dimensionless minors to eliminate
    both small-argument cancellation and exact-``J_n``-zero singularities. The
    zero-frequency limit is returned as zero. Negative real frequencies use
    causal upper-half-plane conjugate symmetry ``R_n(-|omega|) = conj(R_n(|omega|))``.

    Every lossless mode satisfies exact unitarity ``|1 + 2 R_n(omega)| = 1``.

    Returns
    -------
    R_n : ndarray of complex128, shape ``(n_max + 1, len(omega))``
    """
    _positive_parameters(radius=radius, rho_s=rho_s, c_L=c_L, c_T=c_T, rho_f=rho_f, c_f=c_f)
    _check_modes(n_max)
    w = np.asarray(omega, dtype=np.complex128)
    if w.ndim != 1 or not np.isfinite(w).all():
        raise ValueError("omega must be a finite 1D array")
    out = np.zeros((n_max + 1, len(w)), dtype=np.complex128)
    nz = np.abs(w) > 1e-12
    if not np.any(nz):
        return out

    wz = w[nz]
    is_real_pos = bool(np.all((np.imag(wz) == 0.0) & (np.real(wz) > 0.0)))
    is_real_any = bool(np.all(np.imag(wz) == 0.0))
    if not is_real_any:
        neg_real = (np.imag(w) == 0.0) & (np.real(w) < -1e-12)
        if np.any(neg_real):
            out[:, neg_real] = np.conj(
                faran_cylinder_modal_coefficients(
                    -w[neg_real],
                    radius=radius,
                    rho_s=rho_s,
                    c_L=c_L,
                    c_T=c_T,
                    rho_f=rho_f,
                    c_f=c_f,
                    n_max=n_max,
                )
            )
            nz = nz & ~neg_real
            if not np.any(nz):
                return out
            wz = w[nz]
    neg_mask = (np.real(wz) < 0.0) if (is_real_any and not is_real_pos) else None
    wa = np.abs(np.real(wz)) * float(radius) if is_real_any else wz * float(radius)
    xf, xL, xT = wa / float(c_f), wa / float(c_L), wa / float(c_T)
    u = xT * xT
    inertia = (float(rho_f) / float(rho_s)) * u
    for n in range(n_max + 1):
        stress, radial = _faran_cylinder_elastic_minors(n, xL, xT, u)
        if is_real_any:
            xf_r = np.real(xf)
            jf_r = jv(n, xf_r)
            jf1_r = jv(n + 1, xf_r)
            yf_r = yv(n, xf_r)
            yf1_r = yv(n + 1, xf_r)
            s_r = np.real(stress)
            iu_r = np.real(inertia * radial)
            ok = (
                np.isfinite(jf_r)
                & np.isfinite(jf1_r)
                & np.isfinite(yf_r)
                & np.isfinite(yf1_r)
                & np.isfinite(s_r)
                & np.isfinite(iu_r)
                & (np.abs(yf_r) < 1e150)
                & (np.abs(yf1_r) < 1e150)
            )
            if not np.any(ok):
                continue
            xok = xf_r[ok]
            re_den = (n * jf_r[ok] - xok * jf1_r[ok]) * s_r[ok] + jf_r[ok] * iu_r[ok]
            im_den = (n * yf_r[ok] - xok * yf1_r[ok]) * s_r[ok] + yf_r[ok] * iu_r[ok]
            den = re_den + 1j * im_den
            good = np.isfinite(re_den) & np.isfinite(im_den) & (np.abs(den) > 1e-300)
            rn = np.zeros_like(wz, dtype=np.complex128)
            if np.any(good):
                idx_ok = np.flatnonzero(ok)[good]
                rn[idx_ok] = -re_den[good] / den[good]
            if neg_mask is not None:
                rn = np.where(neg_mask, np.conj(rn), rn)
            out[n, nz] = rn
        else:
            gamma = _safe_hankel1_logderiv(n, xf)
            out[n, nz] = _complex_modal_ratio(
                n, float(n), xf, gamma, stress=stress, iu=inertia * radial
            )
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
    _positive_parameters(radius=radius, c_f=c_f)
    if n_max is not None:
        _check_modes(n_max)
    freqs = np.asarray(frequencies, dtype=np.float64)
    ang = np.asarray(angles_rad, dtype=np.float64)
    if freqs.ndim != 1 or not np.isfinite(freqs).all() or np.any(freqs < 0):
        raise ValueError("frequencies must be a finite nonnegative 1D array")
    if ang.ndim != 1 or not np.isfinite(ang).all():
        raise ValueError("angles_rad must be a finite 1D array")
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
    out: np.ndarray = pref[:, None] * modal_sum
    return out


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
    if (
        coords.ndim != 2
        or coords.shape[0] < 1
        or coords.shape[1] != 2
        or not np.isfinite(coords).all()
    ):
        raise ValueError(
            "sensor_coords must have shape (n_sensors, 2) with n_sensors >= 1 and be finite"
        )
    for label, center in (("source_center", source_center), ("cylinder_center", cylinder_center)):
        if np.shape(center) != (2,) or not np.isfinite(center).all():
            raise ValueError(f"{label} must contain two finite coordinates")
    _positive_parameters(
        radius=radius, rho_f=rho_f, c_f=c_f, f_center=f_center, excitation_width=excitation_width
    )
    if not math.isfinite(source_amplitude):
        raise ValueError("source_amplitude must be finite")
    if not math.isfinite(t_pad_factor) or t_pad_factor < 1.0:
        raise ValueError("t_pad_factor must be finite and >= 1")
    if not math.isfinite(damp_ratio) or damp_ratio < 1.0:
        raise ValueError("damp_ratio must be finite and >= 1")
    if n_max is not None:
        _check_modes(n_max)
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

    if not kf.size:
        raise ValueError("No frequency bins in the source band. Increase the time span or padding.")
    if not rigid:
        _positive_parameters(rho_s=rho_s, c_L=c_L, c_T=c_T)

    a = float(radius)
    ka_max = float(np.max(np.abs(kf)) * a)
    if n_max is not None:
        n_modes = int(n_max)
    else:
        n_wiscombe = max(18, math.ceil(ka_max + 4.5 * ka_max ** (1.0 / 3.0) + 14))
        q_geom = (a * a) / (R_s * float(np.min(r_rec)))
        n_geom = (
            min(512, math.ceil(math.log(1e-12) / math.log(min(q_geom, 1.0 - 1e-12))))
            if q_geom > 0.05
            else 0
        )
        n_modes = int(max(n_wiscombe, n_geom))

    # Exact incident pressure at every receiver: S0(w) * H_0^(1)(kf * |x - x_s|)
    n_act = int(np.sum(active))
    n_rec = len(coords)
    p_inc_hat = np.zeros((len(freqs), n_rec), dtype=np.complex128)
    p_scat_hat = np.zeros((len(freqs), n_rec), dtype=np.complex128)

    p_inc_hat[active, :] = S0[:, None] * hankel1(0, np.outer(kf, d_src_rec))

    # Exact Graf + Faran scattered sum using overflow-free cylindrical Hankel
    # ratios rho_n(x_a, y) = H_n^(1)(y) / H_n^(1)(x_a) and the exact Wronskian
    # identity J_n(x) H_n^(1)(x) = 2i / (pi * (x J_{n+1}(x)/J_n(x) - g_n(x))),
    # where g_n(x) = x H_{n+1}^(1)(x) / H_n^(1)(x) obeys the unconditionally
    # forward-stable recurrence g_n = 2n - x^2 / g_{n-1}.
    xa = kf * a
    xs = kf * R_s
    xr = np.outer(kf, r_rec)
    h0e_a = hankel1e(0, xa)
    h0e_s = hankel1e(0, xs)
    h0e_r = hankel1e(0, xr)
    g_a = xa * (hankel1e(1, xa) / h0e_a)
    g_s = xs * (hankel1e(1, xs) / h0e_s)
    g_r = xr * (hankel1e(1, xr) / h0e_r)
    hratio_s: np.ndarray = (h0e_s / h0e_a) * np.exp(1j * (xs - xa))
    hratio_r: np.ndarray = (h0e_r / h0e_a[:, None]) * np.exp(1j * (xr - xa[:, None]))

    if not rigid:
        wa = w_act * a
        xL, xT = wa / float(c_L), wa / float(c_T)
        u = xT * xT
        inertia = (float(rho_f) / float(rho_s)) * u

    phi = theta_rec - theta_s
    scat_act = np.zeros((n_act, n_rec), dtype=np.complex128)
    two_i_over_pi = 2.0j / math.pi
    for n in range(n_modes + 1):
        if n > 0:
            g_a = 2.0 * n - (xa * xa) / g_a
            g_s = 2.0 * n - (xs * xs) / g_s
            g_r = 2.0 * n - (xr * xr) / g_r

        eps_n = 1.0 if n == 0 else 2.0
        ca, ba = _bessel_correction_pair(n, xa)
        gamma_a = n - g_a
        w_den = ba - g_a * ca
        xjp_norm = n * ca - ba

        if rigid:
            den_q = w_den * gamma_a
            ok_q = np.isfinite(xjp_norm) & np.isfinite(den_q) & (np.abs(den_q) > 1e-300)
            q_n = np.zeros(n_act, dtype=np.complex128)
            if np.any(ok_q):
                q_n[ok_q] = -two_i_over_pi * (xjp_norm[ok_q] / den_q[ok_q])
        else:
            stress, radial = _faran_cylinder_elastic_minors(n, xL, xT, u)
            iu_n = inertia * radial
            num_n = xjp_norm * stress + ca * iu_n
            den_n = gamma_a * stress + iu_n
            den_q = w_den * den_n
            ok_q = np.isfinite(num_n) & np.isfinite(den_q) & (np.abs(den_q) > 1e-300)
            q_n = np.zeros(n_act, dtype=np.complex128)
            if np.any(ok_q):
                q_n[ok_q] = -two_i_over_pi * (num_n[ok_q] / den_q[ok_q])

        cos_phi = np.cos(n * phi)  # (n_rec,)
        term = (eps_n * q_n * hratio_s)[:, None] * hratio_r * cos_phi[None, :]
        good_n = np.all(np.isfinite(term), axis=1)
        if np.any(good_n):
            scat_act[good_n] += term[good_n]

        hratio_s = (a / R_s) * (g_s / g_a) * hratio_s
        hratio_r = (a / r_rec[None, :]) * (g_r / g_a[:, None]) * hratio_r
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


# ---------------------------------------------------------------------------
# 3D Exact Cancellation-Free Faran Elastic / Rigid Sphere Scattering Oracle
# ---------------------------------------------------------------------------
def _spherical_bessel_ratio_cf(n: int, x: np.ndarray) -> np.ndarray:
    """Exact Gauss continued fraction for ``x * j_{n+1}(x) / j_n(x)`` when ``|x| < n``."""
    x2 = x * x
    cf = np.zeros_like(x, dtype=np.complex128)
    for k in range(32, 0, -1):
        cf = x2 / ((2.0 * (n + k) + 1.0) - cf)
    return cf


def _spherical_bessel_correction_pair(n: int, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized pole-free pair ``(c, b)`` with ``b / c = x * j_{n+1}(x) / j_n(x)``.

    Uses exponentially scaled ``jve`` (preventing large-``|Im(x)|`` overflow),
    normalizes by ``max(|c|, |b|)`` so exact zeros of ``j_n(x)`` remain finite
    and accurate without dividing by ``j_n(x)``, and falls back to the exact
    Gauss continued fraction when both ``jve(n + 1/2, x)`` and ``jve(n + 3/2, x)``
    underflow in the high-order small-argument regime.
    """
    jn = jve(n + 0.5, x)
    jn1 = jve(n + 1.5, x)
    finite = np.isfinite(jn) & np.isfinite(jn1)
    c = np.ones_like(x, dtype=np.complex128)
    b = np.zeros_like(x, dtype=np.complex128)
    mag = np.zeros(x.shape, dtype=np.float64)
    if np.any(finite):
        mag[finite] = np.maximum(np.abs(jn[finite]), np.abs(jn1[finite]))
    direct = finite & (mag > 1e-200)
    if np.any(direct):
        xd = x[direct]
        cd = jn[direct]
        bd = xd * jn1[direct]
        scale = np.maximum(np.abs(cd), np.abs(bd))
        c[direct] = cd / scale
        b[direct] = bd / scale
    if not np.all(direct):
        u_mask = ~direct
        b[u_mask] = _spherical_bessel_ratio_cf(n, x[u_mask])
    return c, b


def _spherical_bessel_correction(n: int, x: np.ndarray) -> np.ndarray:
    """Return ``d_n(x) = x * j_{n+1}(x) / j_n(x)`` without small-argument cancellation.

    Uses exponentially scaled ``jve`` (preventing complex-Im overflow), exact
    Gauss continued fraction when both ``jve(n + 1/2, x)`` and ``jve(n + 3/2, x)``
    underflow, and preserves true poles (``inf``) at exact real zeros of ``j_n(x)``.
    """
    jn = jve(n + 0.5, x)
    jn1 = jve(n + 1.5, x)
    finite = np.isfinite(jn) & np.isfinite(jn1)
    abs_jn = np.where(finite, np.abs(jn), 0.0)
    abs_jn1 = np.where(finite, np.abs(jn1), 0.0)
    good = finite & (abs_jn > 1e-200)
    pole = finite & (~good) & (abs_jn1 > 1e-200)
    small = ~(good | pole)
    out = np.empty_like(x, dtype=np.complex128)
    if np.any(good):
        out[good] = x[good] * (jn1[good] / jn[good])
    if np.any(pole):
        out[pole] = np.inf
    if np.any(small):
        out[small] = _spherical_bessel_ratio_cf(n, x[small])
    return out


def _faran_sphere_elastic_minors(
    n: int, x1: np.ndarray, x2: np.ndarray, u: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pole-free, cancellation-free elastic sphere boundary minors ``(S_n, U_n)``."""
    c1, b1 = _spherical_bessel_correction_pair(n, x1)
    if n == 0:
        return 2.0 * b1 - u * c1, -b1
    c2, b2 = _spherical_bessel_correction_pair(n, x2)
    c1_c2 = c1 * c2
    S_n = (
        (-u * (2 * n * n - n - 1) + u * u) * c1_c2
        + b1 * c2 * ((n - 1) * (n + 1) * (n + 2) - 2.0 * u)
        + c1 * b2 * (n * (n - 1) * (n + 2) - u)
        - (n * n + n - 2) * (b1 * b2)
    )
    U_n = -n * u * c1_c2 + n * (c1 * b2) + b1 * ((n + 1.0 + u) * c2 - b2)
    return S_n, U_n


def _safe_spherical_h1_logderiv(n: int, x: np.ndarray) -> np.ndarray:
    """Compute ``gamma_n(x) = x * h_n^(1)'(x) / h_n^(1)(x)`` stably across small ``|x|`` and large ``|Im(x)|``.

    Exact recurrence: ``x h_n'(x) / h_n(x) = n - x h_{n+1}(x) / h_n(x)``.
    Exponentially scaled ``hankel1e`` cancels ``exp(i * x)`` identically so large
    ``|Im(x)|`` never underflows or overflows. Small-``|x|`` asymptotic: ``-(n + 1)``.
    """
    return _safe_hankel1_order_logderiv(n, n + 0.5, x, float(-(n + 1)))


def rigid_sphere_modal_coefficients(k_f: np.ndarray, radius: float, n_max: int) -> np.ndarray:
    """Exact rigid-sphere partial-wave coefficients ``R_n = -j_n'(ka) / h_n^(1)'(ka)``.

    Returns complex array of shape ``(n_max + 1, len(k_f))``. Every lossless mode
    satisfies exact unitarity ``|1 + 2 R_n(ka)| = 1``. Negative real wavenumbers
    use causal upper-half-plane conjugate symmetry ``R_n(-|k|) = conj(R_n(|k|))``.
    """
    _positive_parameters(radius=radius)
    _check_modes(n_max)
    kf = np.asarray(k_f, dtype=np.complex128)
    if kf.ndim != 1 or not np.isfinite(kf).all():
        raise ValueError("k_f must be a finite 1D array")
    x = kf * float(radius)
    out = np.zeros((n_max + 1, len(kf)), dtype=np.complex128)
    nz = np.abs(x) > 1e-12
    if not np.any(nz):
        return out
    xz = x[nz]
    is_real_pos = bool(np.all((np.imag(xz) == 0.0) & (np.real(xz) > 0.0)))
    is_real_any = bool(np.all(np.imag(xz) == 0.0))
    if not is_real_any:
        neg_real = (np.imag(x) == 0.0) & (np.real(x) < -1e-12)
        if np.any(neg_real):
            out[:, neg_real] = np.conj(
                rigid_sphere_modal_coefficients(-kf[neg_real], radius=radius, n_max=n_max)
            )
            nz = nz & ~neg_real
            if not np.any(nz):
                return out
            xz = x[nz]
    neg_mask = (np.real(xz) < 0.0) if (is_real_any and not is_real_pos) else None
    for n in range(n_max + 1):
        if is_real_any:
            xr = np.abs(np.real(xz))
            # Common sqrt(pi / (2 x)) factor cancels identically between numerator and denominator.
            jr = jv(n + 0.5, xr)
            jr1 = jv(n + 1.5, xr)
            yr = yv(n + 0.5, xr)
            yr1 = yv(n + 1.5, xr)
            ok = (
                np.isfinite(jr)
                & np.isfinite(jr1)
                & np.isfinite(yr)
                & np.isfinite(yr1)
                & (np.abs(yr) < 1e150)
                & (np.abs(yr1) < 1e150)
            )
            vals = np.zeros_like(xz, dtype=np.complex128)
            if np.any(ok):
                xok = xr[ok]
                re_den = n * jr[ok] - xok * jr1[ok]
                im_den = n * yr[ok] - xok * yr1[ok]
                den = re_den + 1j * im_den
                good = np.isfinite(re_den) & np.isfinite(im_den) & (np.abs(den) > 1e-300)
                if np.any(good):
                    idx_ok = np.flatnonzero(ok)[good]
                    vals[idx_ok] = -re_den[good] / den[good]
            if neg_mask is not None:
                vals = np.where(neg_mask, np.conj(vals), vals)
            out[n, nz] = vals
        else:
            gamma = _safe_spherical_h1_logderiv(n, xz)
            out[n, nz] = _complex_modal_ratio(n, n + 0.5, xz, gamma)
    return out


def faran_sphere_modal_coefficients(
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
    """Exact cancellation-free Faran (1951) 3D elastic sphere scattering coefficients ``R_n(omega)``.

    Uses exact dimensionless minors in ``d_j = x_j j_{n+1}(x_j) / j_n(x_j)`` to
    eliminate small-``ka`` ``O(n^4)/O(n^3)`` subtractive cancellation. Every
    lossless mode satisfies exact unitarity ``|1 + 2 R_n(omega)| = 1`` across
    arbitrary ``ka`` and modal order ``n``. Negative real frequencies use causal
    upper-half-plane conjugate symmetry ``R_n(-|omega|) = conj(R_n(|omega|))``.

    Returns
    -------
    R_n : ndarray of complex128, shape ``(n_max + 1, len(omega))``
    """
    _positive_parameters(radius=radius, rho_s=rho_s, c_L=c_L, c_T=c_T, rho_f=rho_f, c_f=c_f)
    _check_modes(n_max)
    w = np.asarray(omega, dtype=np.complex128)
    if w.ndim != 1 or not np.isfinite(w).all():
        raise ValueError("omega must be a finite 1D array")
    out = np.zeros((n_max + 1, len(w)), dtype=np.complex128)
    nz = np.abs(w) > 1e-12
    if not np.any(nz):
        return out

    wz = w[nz]
    is_real_pos = bool(np.all((np.imag(wz) == 0.0) & (np.real(wz) > 0.0)))
    is_real_any = bool(np.all(np.imag(wz) == 0.0))
    if not is_real_any:
        neg_real = (np.imag(w) == 0.0) & (np.real(w) < -1e-12)
        if np.any(neg_real):
            out[:, neg_real] = np.conj(
                faran_sphere_modal_coefficients(
                    -w[neg_real],
                    radius=radius,
                    rho_s=rho_s,
                    c_L=c_L,
                    c_T=c_T,
                    rho_f=rho_f,
                    c_f=c_f,
                    n_max=n_max,
                )
            )
            nz = nz & ~neg_real
            if not np.any(nz):
                return out
            wz = w[nz]
    neg_mask = (np.real(wz) < 0.0) if (is_real_any and not is_real_pos) else None
    wa = np.abs(np.real(wz)) * float(radius) if is_real_any else wz * float(radius)
    xf, x1, x2 = wa / float(c_f), wa / float(c_L), wa / float(c_T)
    u = 0.5 * x2 * x2
    iota = (float(rho_f) / float(rho_s)) * u

    for n in range(n_max + 1):
        S_n, U_n = _faran_sphere_elastic_minors(n, x1, x2, u)
        if is_real_any:
            xf_r = np.real(xf)
            # Common sqrt(pi / (2 x_f)) factor cancels identically between numerator and denominator.
            jf_r = jv(n + 0.5, xf_r)
            jf1_r = jv(n + 1.5, xf_r)
            yf_r = yv(n + 0.5, xf_r)
            yf1_r = yv(n + 1.5, xf_r)
            s_r = np.real(S_n)
            iu_r = np.real(iota * U_n)
            ok = (
                np.isfinite(jf_r)
                & np.isfinite(jf1_r)
                & np.isfinite(yf_r)
                & np.isfinite(yf1_r)
                & np.isfinite(s_r)
                & np.isfinite(iu_r)
                & (np.abs(yf_r) < 1e150)
                & (np.abs(yf1_r) < 1e150)
            )
            if not np.any(ok):
                continue
            xok = xf_r[ok]
            re_den = (n * jf_r[ok] - xok * jf1_r[ok]) * s_r[ok] + jf_r[ok] * iu_r[ok]
            im_den = (n * yf_r[ok] - xok * yf1_r[ok]) * s_r[ok] + yf_r[ok] * iu_r[ok]
            den = re_den + 1j * im_den
            good = np.isfinite(re_den) & np.isfinite(im_den) & (np.abs(den) > 1e-300)
            rn = np.zeros_like(wz, dtype=np.complex128)
            if np.any(good):
                idx_ok = np.flatnonzero(ok)[good]
                rn[idx_ok] = -re_den[good] / den[good]
            if neg_mask is not None:
                rn = np.where(neg_mask, np.conj(rn), rn)
            out[n, nz] = rn
        else:
            gamma = _safe_spherical_h1_logderiv(n, xf)
            out[n, nz] = _complex_modal_ratio(n, n + 0.5, xf, gamma, stress=S_n, iu=iota * U_n)
    return out


def faran_sphere_form_function(
    frequencies: np.ndarray,
    angles_rad: np.ndarray,
    *,
    radius: float,
    rho_s: float,
    c_L: float,
    c_T: float,
    rho_f: float,
    c_f: float,
    rigid: bool = False,
    n_max: int | None = None,
) -> np.ndarray:
    """Far-field 3D plane-wave sphere form function ``f_inf(f, theta)`` of shape ``(len(f), len(theta))``.

    With ``theta = 0`` forward scattering and ``theta = pi`` backscattering,
    ``p_scat(r, theta) ~ (a / (2 r)) * f_inf(f, theta) * exp(i k r)``, so
    ``f_inf(f, theta) = (2 / (i k a)) * sum_{n=0}^{N} (2n + 1) R_n(omega) P_n(cos theta)``.
    """
    _positive_parameters(radius=radius, c_f=c_f)
    if n_max is not None:
        _check_modes(n_max)
    freqs = np.asarray(frequencies, dtype=np.float64)
    ang = np.asarray(angles_rad, dtype=np.float64)
    if freqs.ndim != 1 or not np.isfinite(freqs).all() or np.any(freqs < 0):
        raise ValueError("frequencies must be a finite nonnegative 1D array")
    if ang.ndim != 1 or not np.isfinite(ang).all():
        raise ValueError("angles_rad must be a finite 1D array")
    omega = 2.0 * math.pi * freqs
    ka = omega * float(radius) / float(c_f)
    ka_max = float(np.max(np.abs(ka), initial=0.0))
    n_modes = int(
        n_max
        if n_max is not None
        else max(16, math.ceil(ka_max + 4.5 * ka_max ** (1.0 / 3.0) + 12))
    )
    if rigid:
        R_n = rigid_sphere_modal_coefficients(omega / float(c_f), radius=radius, n_max=n_modes)
    else:
        R_n = faran_sphere_modal_coefficients(
            omega,
            radius=radius,
            rho_s=rho_s,
            c_L=c_L,
            c_T=c_T,
            rho_f=rho_f,
            c_f=c_f,
            n_max=n_modes,
        )
    cos_t = np.cos(ang)
    P_mat = np.array([eval_legendre(n, cos_t) for n in range(n_modes + 1)], dtype=np.float64)
    weights = (2.0 * np.arange(n_modes + 1, dtype=np.float64) + 1.0)[:, None]
    modal_sum = (weights * R_n).T @ P_mat  # (len(f), len(ang))
    pref = np.where(ka > 0.0, 2.0 / (1j * np.maximum(ka, 1e-30)), 0.0)
    out: np.ndarray = pref[:, None] * modal_sum
    return out


def faran_transient_sphere_monopole_pressure(
    times: np.ndarray,
    sensor_coords: np.ndarray,
    *,
    source_center: tuple[float, float, float],
    excitation_width: float,
    source_amplitude: float,
    source_type: str,
    f_center: float,
    n_cycles: int | None = None,
    sphere_center: tuple[float, float, float] = (0.0, 0.0, 0.0),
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
    """Exact unscaled 3D transient incident & scattered pressure for a 3D Gaussian monopole.

    Solves the exact 3D continuum PDE matching WaveSimFEM with zero free parameters:
      ``(1/K_f) p_tt - (1/rho_f) laplacian(p) = A * s(t) * g_sigma(x - x_s)``
    where ``g_sigma(r) = (2 pi sigma^2)^(-3/2) exp(-|r|^2 / (2 sigma^2))`` and
    ``sigma = excitation_width / 3``, using the exact 3D Helmholtz Green's function
    ``G_3D(R, omega) = exp(i k R) / (4 pi R) * exp(-0.5 k^2 sigma^2)``, the 3D
    spherical addition theorem, and exact Faran (1951) elastic/rigid sphere
    coefficients ``R_n(omega)``.

    Returns
    -------
    p_inc, p_scat : tuple of ndarray, each shape ``(len(times), len(sensor_coords))``
        Unscaled physical SI pressures [Pa]. Total pressure is ``p_inc + p_scat``.
    """
    t = np.asarray(times, dtype=np.float64)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all():
        raise ValueError("times must be a finite 1D array with at least 2 samples")
    coords = np.asarray(sensor_coords, dtype=np.float64)
    if (
        coords.ndim != 2
        or coords.shape[0] < 1
        or coords.shape[1] != 3
        or not np.isfinite(coords).all()
    ):
        raise ValueError(
            "sensor_coords must have shape (n_sensors, 3) with n_sensors >= 1 and be finite"
        )
    for label, center in (("source_center", source_center), ("sphere_center", sphere_center)):
        if np.shape(center) != (3,) or not np.isfinite(center).all():
            raise ValueError(f"{label} must contain three finite coordinates")
    _positive_parameters(
        radius=radius, rho_f=rho_f, c_f=c_f, f_center=f_center, excitation_width=excitation_width
    )
    if not math.isfinite(source_amplitude):
        raise ValueError("source_amplitude must be finite")
    if not math.isfinite(t_pad_factor) or t_pad_factor < 1.0:
        raise ValueError("t_pad_factor must be finite and >= 1")
    if not math.isfinite(damp_ratio) or damp_ratio < 1.0:
        raise ValueError("damp_ratio must be finite and >= 1")
    if n_max is not None:
        _check_modes(n_max)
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

    t_full = np.arange(n_fft, dtype=np.float64) * dt
    cfg_src = {
        "source_type": source_type,
        "f_center": float(f_center),
        "n_cycles": n_cycles,
    }
    s_t, _, _ = _acoustic_waveform_vec(t_full, cfg_src)
    s_damped = s_t * np.exp(-eta * t_full)
    s_hat = dt * np.conj(np.fft.rfft(s_damped))
    freqs = np.fft.rfftfreq(n_fft, d=dt)
    omega = 2.0 * math.pi * freqs + 1j * eta

    f_cut = min(float(freqs[-1]), 6.0 * float(f_center))
    active = (freqs <= f_cut) & (np.abs(omega) > 1e-12)
    w_act = omega[active]
    kf = w_act / float(c_f)

    sigma = float(excitation_width) / 3.0
    # Common source factor: rho_f * A * s_hat(omega) * exp(-0.5 * k_f^2 * sigma^2) / (4 pi)
    S_common = (
        (float(rho_f) * float(source_amplitude) / (4.0 * math.pi))
        * s_hat[active]
        * np.exp(-0.5 * (kf * kf) * (sigma * sigma))
    )

    sc = np.asarray(sphere_center, dtype=np.float64)
    src_v = np.asarray(source_center, dtype=np.float64) - sc
    R_s = float(np.linalg.norm(src_v))
    rec_v = coords - sc[None, :]
    r_rec = np.linalg.norm(rec_v, axis=1)
    d_src_rec = np.linalg.norm(
        coords - np.asarray(source_center, dtype=np.float64)[None, :], axis=1
    )

    if R_s <= float(radius):
        raise ValueError("Acoustic source center must lie outside the solid sphere")
    if np.any(r_rec < float(radius) * (1.0 - 1e-9)):
        raise ValueError("Fluid sensor coordinates must lie on or outside the sphere (r >= a)")
    if np.any(d_src_rec <= 0.0):
        raise ValueError("Fluid sensor coordinates cannot coincide with source_center")
    if not kf.size:
        raise ValueError("No frequency bins in the source band. Increase the time span or padding.")

    if not rigid:
        _positive_parameters(rho_s=rho_s, c_L=c_L, c_T=c_T)

    cos_gamma = np.clip((rec_v @ src_v) / (r_rec * R_s), -1.0, 1.0)
    a = float(radius)
    ka_max = float(np.max(np.abs(kf)) * a)
    if n_max is not None:
        n_modes = int(n_max)
    else:
        n_wiscombe = max(18, math.ceil(ka_max + 4.5 * ka_max ** (1.0 / 3.0) + 14))
        q_geom = (a * a) / (R_s * float(np.min(r_rec)))
        n_geom = (
            min(256, math.ceil(math.log(1e-12) / math.log(min(q_geom, 1.0 - 1e-12))))
            if q_geom > 0.05
            else 0
        )
        n_modes = int(max(n_wiscombe, n_geom))

    n_act = int(np.sum(active))
    n_rec = len(coords)
    p_inc_hat = np.zeros((len(freqs), n_rec), dtype=np.complex128)
    p_scat_hat = np.zeros((len(freqs), n_rec), dtype=np.complex128)

    # Exact 3D incident pressure: S_common(w) * exp(i * kf * |x - x_s|) / |x - x_s|
    p_inc_hat[active, :] = S_common[:, None] * (
        np.exp(1j * np.outer(kf, d_src_rec)) / d_src_rec[None, :]
    )

    # Exact 3D spherical addition theorem + Faran scattered sum using overflow-free
    # scaled Hankel ratios rho_n(x, y) = h_n^(1)(y) / h_n^(1)(x) and the exact
    # Wronskian identity j_n(x) h_n^(1)(x) = i / (x (d_n(x) - g_n(x))), where
    # g_n(x) = x h_{n+1}^(1)(x) / h_n^(1)(x) satisfies the stable forward recurrence
    # g_n = (2n + 1) - x^2 / g_{n-1}, g_0 = 1 - i x.
    xa = kf * a
    xs = kf * R_s
    xr = np.outer(kf, r_rec)
    g_a = 1.0 - 1j * xa
    g_s = 1.0 - 1j * xs
    g_r = 1.0 - 1j * xr
    hratio_s: np.ndarray = (a / R_s) * np.exp(1j * (xs - xa))
    hratio_r: np.ndarray = (a / r_rec[None, :]) * np.exp(1j * (xr - xa[:, None]))

    if not rigid:
        wa = w_act * a
        x1, x2 = wa / float(c_L), wa / float(c_T)
        u = 0.5 * x2 * x2
        iota = (float(rho_f) / float(rho_s)) * u

    scat_act = np.zeros((n_act, n_rec), dtype=np.complex128)
    for n in range(n_modes + 1):
        if n > 0:
            g_a = (2.0 * n + 1.0) - (xa * xa) / g_a
            g_s = (2.0 * n + 1.0) - (xs * xs) / g_s
            g_r = (2.0 * n + 1.0) - (xr * xr) / g_r

        ca, ba = _spherical_bessel_correction_pair(n, xa)
        gamma_a = n - g_a
        w_den = xa * (ba - g_a * ca)
        xjp_norm = n * ca - ba
        q_n = np.zeros(n_act, dtype=np.complex128)

        if rigid:
            den_q = w_den * gamma_a
            ok_q = np.isfinite(xjp_norm) & np.isfinite(den_q) & (np.abs(den_q) > 1e-300)
            if np.any(ok_q):
                q_n[ok_q] = -1j * (xjp_norm[ok_q] / den_q[ok_q])
        else:
            S_n, U_n = _faran_sphere_elastic_minors(n, x1, x2, u)
            iu_n = iota * U_n
            num_n = xjp_norm * S_n + ca * iu_n
            den_n = gamma_a * S_n + iu_n
            den_q = w_den * den_n
            ok_q = np.isfinite(num_n) & np.isfinite(den_q) & (np.abs(den_q) > 1e-300)
            if np.any(ok_q):
                q_n[ok_q] = -1j * (num_n[ok_q] / den_q[ok_q])

        p_leg = eval_legendre(n, cos_gamma)
        term = ((2.0 * n + 1.0) * q_n * hratio_s)[:, None] * hratio_r * p_leg[None, :]
        good_n = np.all(np.isfinite(term), axis=1)
        if np.any(good_n):
            scat_act[good_n] += term[good_n]

        hratio_s = (a / R_s) * (g_s / g_a) * hratio_s
        hratio_r = (a / r_rec[None, :]) * (g_r / g_a[:, None]) * hratio_r
    p_scat_hat[active, :] = (S_common * (1j * kf))[:, None] * scat_act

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
    if not math.isfinite(coord_tol) or coord_tol < 0:
        raise ValueError("coord_tol must be finite and nonnegative")
    if (
        t_tot.ndim != 1
        or t_tot.shape != t_base.shape
        or not np.isfinite(t_tot).all()
        or np.any(np.diff(t_tot) <= 0)
        or np.any(np.diff(t_base) <= 0)
        or not np.allclose(t_tot, t_base, rtol=1e-9, atol=1e-15)
    ):
        raise ValueError("Total and baseline archives have mismatched time grids")

    c_tot = np.asarray(total_archive["sensor_coords"], dtype=np.float64)
    c_base = np.asarray(baseline_archive["sensor_coords"], dtype=np.float64)
    if (
        c_tot.ndim != 2
        or c_tot.shape[1] not in (2, 3)
        or c_tot.shape != c_base.shape
        or not np.isfinite(c_tot).all()
        or not np.isfinite(c_base).all()
        or float(np.max(np.abs(c_tot - c_base), initial=0.0)) > coord_tol
    ):
        raise ValueError("Total and baseline archives have mismatched sensor coordinates")

    u_tot = np.asarray(total_archive[field_key], dtype=np.float64)
    u_base = np.asarray(baseline_archive[field_key], dtype=np.float64)
    expected = (len(t_tot), len(c_tot))
    if u_tot.shape != expected or u_base.shape != expected:
        raise ValueError(f"Both {field_key} arrays must have shape {expected}")
    if not np.isfinite(u_tot).all() or not np.isfinite(u_base).all():
        raise ValueError(f"{field_key} must contain only finite values")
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
    """Return the magnitude of the time Fourier integral at the requested frequency.

    The rectangular sum includes the sample interval. Values retain the physical
    trace units times seconds and are not rescaled to a unit peak.
    """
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
    angles = np.asarray(angles_rad, dtype=np.float64)
    if traces.ndim == 1:
        traces = traces[:, None]
    if traces.ndim != 2 or angles.shape != (traces.shape[1],):
        raise ValueError("Provide one angle per scattered trace")
    if not np.isfinite(angles).all() or not np.isfinite(traces).all():
        raise ValueError("Angles and scattered traces must be finite")
    if (
        isinstance(frequency, (bool, np.bool_))
        or not math.isfinite(frequency)
        or not 0 <= frequency <= (0.5 / dt) * (1 + 1e-12)
    ):
        raise ValueError("frequency must be finite and between zero and Nyquist")
    # A single DFT sample costs O(nt * n_receivers), including off-bin frequencies.
    # Split real and imaginary products to avoid copying a full complex trace matrix.
    phase = 2.0 * math.pi * frequency * (t - t[0])
    amps = dt * np.hypot(np.cos(phase) @ traces, np.sin(phase) @ traces)
    return angles, amps
