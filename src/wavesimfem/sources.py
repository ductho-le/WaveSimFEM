"""Excitation time functions.

Two waveforms are provided:

``ricker``
    Broadband Ricker (Mexican-hat) wavelet; best for 2D-FFT dispersion extraction
    because it excites a wide band around ``f0`` in a single short pulse.
``tone_burst``
    Hann-windowed ``N``-cycle sine burst, the NDE/SHM standard for narrowband,
    mode-selective excitation (relative -6 dB bandwidth ≈ 2/N).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

#: Supported ``excitation.source_type`` values.
SOURCE_TYPES = ("ricker", "tone_burst")
#: Default cycle count of the Hann tone burst.
DEFAULT_N_CYCLES = 5
#: Dimensionless Ricker argument cutoff where ``exp(-x**2)`` underflows to ``0.0`` in FP64.
_RICKER_CUTOFF = 28.0


def _scalar_or_array(value: np.ndarray) -> np.ndarray | float:
    return float(value) if np.ndim(value) == 0 else value


def _check_f0(f0: float) -> float:
    if isinstance(f0, (bool, np.bool_)):
        raise ValueError(f"f0 must be finite and > 0, got {f0!r}")
    val = float(f0)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"f0 must be finite and > 0, got {f0!r}")
    return val


def _resolve_n_cycles(n_cycles: int | None) -> int:
    if n_cycles is None:
        return DEFAULT_N_CYCLES
    if (
        isinstance(n_cycles, (bool, np.bool_))
        or not isinstance(n_cycles, (int, float, np.integer, np.floating))
        or not np.isfinite(n_cycles)
        or n_cycles < 1
        or int(n_cycles) != n_cycles
    ):
        raise ValueError(f"n_cycles must be >= 1 and an integer, got {n_cycles!r}")
    return int(n_cycles)


def ricker(t: ArrayLike, f0: float, t0: float) -> np.ndarray | float:
    """Ricker (Mexican-hat) wavelet ``(1 - 2a) exp(-a)``, ``a = (π f0 (t - t0))²``.

    Accepts scalars or arrays; returns a ``float`` for scalar input.
    """
    f0_val = _check_f0(f0)
    if isinstance(t0, (bool, np.bool_)):
        raise ValueError(f"t0 must be finite, got {t0!r}")
    t0_val = float(t0)
    if not np.isfinite(t0_val):
        raise ValueError(f"t0 must be finite, got {t0!r}")
    t_arr = np.asarray(t, dtype=float)
    cutoff = _RICKER_CUTOFF / (math.pi * f0_val)
    outside = (t_arr < t0_val - cutoff) | (t_arr > t0_val + cutoff)
    t_safe = np.where(outside, t0_val, t_arr)
    a = (np.pi * f0_val * (t_safe - t0_val)) ** 2
    return _scalar_or_array(np.where(outside, 0.0, (1.0 - 2.0 * a) * np.exp(-a)))


def ricker_delay(f0: float) -> float:
    """Default wavelet delay ``1.5 / f0`` so the pulse starts near zero amplitude."""
    return 1.5 / _check_f0(f0)


def tone_burst(t: ArrayLike, f0: float, n_cycles: int = DEFAULT_N_CYCLES) -> np.ndarray | float:
    """Hann-windowed tone burst ``½(1 - cos(2π f0 t / N)) · sin(2π f0 t)`` on ``[0, N/f0]``.

    Zero outside the window, so it starts and ends with zero value and slope.
    Accepts scalars or arrays; returns a ``float`` for scalar input.
    """
    f0_val = _check_f0(f0)
    n = _resolve_n_cycles(n_cycles)
    t_arr = np.asarray(t, dtype=float)
    is_nan = np.isnan(t_arr)
    inside = (t_arr >= 0.0) & (t_arr <= n / f0_val)
    # Mask before trigonometric calls so non-finite out-of-window values never warn.
    t_safe = np.where(inside, t_arr, 0.0)
    phase = 2.0 * np.pi * f0_val * t_safe
    window = 0.5 * (1.0 - np.cos(phase / n))
    val = np.where(inside, window * np.sin(phase), 0.0)
    return _scalar_or_array(np.where(is_nan, np.nan, val))


def _check_type(source_type: str) -> None:
    if source_type not in SOURCE_TYPES:
        raise ValueError(f"Unknown source_type '{source_type}'. Choose from: {SOURCE_TYPES}")


def source_signal(
    t: ArrayLike, source_type: str, f0: float, n_cycles: int | None = None
) -> np.ndarray | float:
    """Unit-amplitude excitation of the given type evaluated at ``t``."""
    _check_type(source_type)
    if source_type == "tone_burst":
        return tone_burst(t, f0, _resolve_n_cycles(n_cycles))
    return ricker(t, f0, ricker_delay(f0))


def source_delay(source_type: str, f0: float, n_cycles: int | None = None) -> float:
    """Time of the pulse centre (used for arrival-time guides)."""
    _check_type(source_type)
    f0_val = _check_f0(f0)
    if source_type == "tone_burst":
        return 0.5 * _resolve_n_cycles(n_cycles) / f0_val
    return ricker_delay(f0_val)


def source_duration(source_type: str, f0: float, n_cycles: int | None = None) -> float:
    """Effective pulse length: ``N/f0`` (tone burst) or ``2 · 1.5/f0`` (Ricker)."""
    return 2.0 * source_delay(source_type, f0, n_cycles)


def compile_source(
    source_type: str,
    f0: float,
    amplitude: float = 1.0,
    n_cycles: int | None = None,
) -> Callable[[float], float]:
    """Return a pre-validated, low-overhead scalar evaluator ``t -> amplitude * s(t)``.

    Uses Python :mod:`math` on precomputed constants to avoid per-step array
    allocation and validation inside tight time-stepping loops.
    """
    _check_type(source_type)
    f0_val = _check_f0(f0)
    if isinstance(amplitude, (bool, np.bool_)):
        raise ValueError(f"amplitude must be finite, got {amplitude!r}")
    amp = float(amplitude)
    if not math.isfinite(amp):
        raise ValueError(f"amplitude must be finite, got {amplitude!r}")
    if amp == 0.0:
        return lambda t: math.nan if math.isnan(t) else 0.0
    if source_type == "tone_burst":
        n = _resolve_n_cycles(n_cycles)
        t_end = n / f0_val
        omega = 2.0 * math.pi * f0_val
        omega_env = omega / n
        half_amp = 0.5 * amp

        def _eval_tone_burst(t: float) -> float:
            if math.isnan(t):
                return math.nan
            if t < 0.0 or t > t_end:
                return 0.0
            return half_amp * (1.0 - math.cos(omega_env * t)) * math.sin(omega * t)

        return _eval_tone_burst

    t0 = 1.5 / f0_val
    pi_f0 = math.pi * f0_val
    cutoff = _RICKER_CUTOFF / pi_f0
    t_lo = t0 - cutoff
    t_hi = t0 + cutoff

    def _eval_ricker(t: float) -> float:
        if math.isnan(t):
            return math.nan
        if t < t_lo or t > t_hi:
            return 0.0
        x = pi_f0 * (t - t0)
        a = x * x
        return amp * (1.0 - 2.0 * a) * math.exp(-a)

    return _eval_ricker


def acoustic_waveform(t: float, cfg: Mapping[str, Any]) -> tuple[float, float, float]:
    """Return ``(g(t), g'(t), g''(t))`` for an acoustic excitation.

    Uses a C2 quintic turn-on ramp over ``[0, 0.25 / f_center]`` for Ricker
    wavelets so ``g(0) = g'(0) = g''(0) = 0`` for consistent-mass Dirichlet
    pressure lifting, and the analytical derivatives of the Hann-windowed
    tone burst on ``[0, n_cycles / f_center]``.
    """
    t_val = float(t)
    f = _check_f0(cfg["f_center"])
    source_type = str(cfg["source_type"])
    _check_type(source_type)
    if math.isnan(t_val):
        return math.nan, math.nan, math.nan
    if source_type == "tone_burst":
        n = _resolve_n_cycles(cfg.get("n_cycles"))
        if t_val < 0.0 or t_val > n / f:
            return 0.0, 0.0, 0.0
        w = 2.0 * math.pi * f
        a = w / n
        cos_at = math.cos(a * t_val)
        sin_at = math.sin(a * t_val)
        env = 0.5 * (1.0 - cos_at)
        de = 0.5 * a * sin_at
        dde = 0.5 * a * a * cos_at
        s = math.sin(w * t_val)
        c = math.cos(w * t_val)
        g = env * s
        dg = de * s + env * w * c
        ddg = dde * s + 2.0 * de * w * c - env * w * w * s
        return g, dg, ddg

    a = math.pi * f
    t0 = 1.5 / f
    if t_val < 0.0 or t_val > t0 + _RICKER_CUTOFF / a:
        return 0.0, 0.0, 0.0
    a2 = a * a
    x = a * (t_val - t0)
    x2 = x * x
    e = math.exp(-x2)
    g = (1.0 - 2.0 * x2) * e
    dg = a * (4.0 * x2 - 6.0) * x * e
    ddg = a2 * (-8.0 * x2 * x2 + 24.0 * x2 - 6.0) * e

    ramp = 0.25 / f
    if t_val < ramp:
        z = t_val / ramp
        z2 = z * z
        r = z2 * z * (10.0 - 15.0 * z + 6.0 * z2)
        dr = z2 * (30.0 - 60.0 * z + 30.0 * z2) / ramp
        ddr = z * (60.0 - 180.0 * z + 120.0 * z2) / (ramp * ramp)
        ddg = ddr * g + 2.0 * dr * dg + r * ddg
        dg = dr * g + r * dg
        g = r * g
    return g, dg, ddg


def acoustic_waveform_vec(
    t: ArrayLike, cfg: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized unit acoustic waveform and exact derivatives ``(g, g', g'')``."""
    f = _check_f0(cfg["f_center"])
    t_arr = np.asarray(t, dtype=np.float64)
    source_type = str(cfg["source_type"])
    _check_type(source_type)

    is_nan = np.isnan(t_arr)
    if source_type == "tone_burst":
        n = _resolve_n_cycles(cfg.get("n_cycles"))
        t_end = n / f
        inside = (t_arr >= 0.0) & (t_arr <= t_end)
        ts = np.where(inside, t_arr, 0.0)
        w = 2.0 * math.pi * f
        a = w / n
        cos_at = np.cos(a * ts)
        sin_at = np.sin(a * ts)
        env = 0.5 * (1.0 - cos_at)
        de = 0.5 * a * sin_at
        dde = 0.5 * a * a * cos_at
        s = np.sin(w * ts)
        c = np.cos(w * ts)
        g = np.where(is_nan, np.nan, np.where(inside, env * s, 0.0))
        dg = np.where(is_nan, np.nan, np.where(inside, de * s + env * w * c, 0.0))
        ddg = np.where(
            is_nan,
            np.nan,
            np.where(inside, dde * s + 2.0 * de * w * c - env * w * w * s, 0.0),
        )
        return g, dg, ddg

    a = math.pi * f
    a2 = a * a
    t0 = 1.5 / f
    t_hi = t0 + _RICKER_CUTOFF / a
    active = (t_arr >= 0.0) & (t_arr <= t_hi)
    ts = np.where(active, t_arr, 0.0)
    x = a * (ts - t0)
    x2 = x * x
    e = np.exp(-x2)
    g = (1.0 - 2.0 * x2) * e
    dg = a * (4.0 * x2 - 6.0) * x * e
    ddg = a2 * (-8.0 * x2 * x2 + 24.0 * x2 - 6.0) * e

    ramp = 0.25 / f
    in_ramp = active & (ts < ramp)
    if np.any(in_ramp):
        z = np.where(in_ramp, ts / ramp, 0.0)
        z2 = z * z
        r = z2 * z * (10.0 - 15.0 * z + 6.0 * z2)
        dr = z2 * (30.0 - 60.0 * z + 30.0 * z2) / ramp
        ddr = z * (60.0 - 180.0 * z + 120.0 * z2) / (ramp * ramp)
        g_r = r * g
        dg_r = dr * g + r * dg
        ddg_r = ddr * g + 2.0 * dr * dg + r * ddg
        g = np.where(in_ramp, g_r, g)
        dg = np.where(in_ramp, dg_r, dg)
        ddg = np.where(in_ramp, ddg_r, ddg)

    g = np.where(is_nan, np.nan, np.where(active, g, 0.0))
    dg = np.where(is_nan, np.nan, np.where(active, dg, 0.0))
    ddg = np.where(is_nan, np.nan, np.where(active, ddg, 0.0))
    return g, dg, ddg


def describe_source(source_type: str, n_cycles: int | None = None) -> str:
    """Human-readable label, e.g. ``'5-cycle Hann tone burst'``."""
    _check_type(source_type)
    if source_type == "tone_burst":
        return f"{_resolve_n_cycles(n_cycles)}-cycle Hann tone burst"
    return "Ricker wavelet"
