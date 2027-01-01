"""Signal processing, 2D FFT dispersion analysis, and publication figures.

All exports use a 190 mm canvas and 10-point serif typography (built-in
mathtext by default, or optional external LaTeX). Plotting settings are scoped
with :func:`matplotlib.rc_context` and never leak to the caller.
Axis units are chosen from the data (e.g. s/ms/μs, m/mm, Hz/kHz/MHz, rad/m or
rad/mm), so seismic and ultrasonic records are both displayed naturally.
"""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from matplotlib.axes import Axes
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.signal import butter, sosfiltfilt

from wavesimfem import _plotting
from wavesimfem._plotting import (
    BASE_RC as _BASE_RC,  # noqa: F401
)
from wavesimfem._plotting import (
    FIGURE_FORMATS as FIGURE_FORMATS,
)
from wavesimfem._plotting import (
    FIGURE_WIDTH_IN as FIGURE_WIDTH_IN,
)
from wavesimfem._plotting import (
    FIGURE_WIDTH_MM as FIGURE_WIDTH_MM,
)
from wavesimfem._plotting import (
    FONT_SIZE_PT as FONT_SIZE_PT,
)
from wavesimfem._plotting import (
    PLOT_LOCK as _PLOT_LOCK,
)
from wavesimfem._plotting import (
    TRACE_COLORS as TRACE_COLORS,
)
from wavesimfem._plotting import (
    axis_label as _label,
)
from wavesimfem._plotting import (
    format_title as _title,
)
from wavesimfem._plotting import (
    latex_text as _latex_text,  # noqa: F401
)
from wavesimfem._plotting import (
    make_figure as _figure,
)
from wavesimfem._plotting import (
    rc_style as _rc,
)
from wavesimfem._plotting import (
    robust_limit as _robust_limit,
)
from wavesimfem._plotting import (
    style_line_axes as _line_axes,
)
from wavesimfem._plotting import (
    typography_note as _typography_note,
)
from wavesimfem.materials import FLUID_SHEAR_RATIO, compute_rayleigh_speed
from wavesimfem.numerics import dispersion_spectrum, validate_uniform_axis
from wavesimfem.reporting import log, warn
from wavesimfem.sources import describe_source, source_delay, source_duration, source_signal
from wavesimfem.storage import atomic_output
from wavesimfem.units import (
    fmt_frequency,
    frequency_unit,
    length_unit,
    observable_unit,
    parse_quantity,
    time_unit,
    wavenumber_unit,
)

# Vertical/transverse-component axis labels for each archived physical observable.
_AMPLITUDE_LABELS = {
    "displacement": "Displacement $u_2$",
    "displacement_z": "Displacement $u_3$",
    "pressure": "Pressure $p$",
    "velocity": "Velocity $v_2$",
    "velocity_z": "Velocity $v_3$",
    "particle_velocity": "Particle velocity $v_2$",
    "particle_velocity_z": "Particle velocity $v_3$",
    "darcy_velocity": "Darcy velocity $q_2$",
    "darcy_velocity_z": "Darcy velocity $q_3$",
}


def _save(fig: Any, base: str, formats: Sequence[str], dpi: int) -> list[str]:
    return _plotting.save_figure(fig, base, formats, dpi)


#: Archive keys of the SI dispersion limits and their legacy (MHz, rad/mm) fallbacks.
_LIMIT_KEYS = {
    "f_min": ("disp_f_min", "f_min_disp_MHz", 1e6),
    "f_max": ("disp_f_max", "f_max_disp_MHz", 1e6),
    "k_min": ("disp_k_min", "k_min_disp", 1e3),
    "k_max": ("disp_k_max", "k_max_disp", 1e3),
}


def latex_available() -> bool:
    """True if the external tools required by Matplotlib ``usetex`` are on PATH."""
    if not (shutil.which("latex") and shutil.which("dvipng")):
        return False
    gs_names = ("gswin64c", "gswin32c", "mgs", "gs") if sys.platform == "win32" else ("gs",)
    return any(shutil.which(tool) for tool in gs_names)


def resolve_usetex(usetex: bool | str = False) -> bool:
    """Resolve optional external LaTeX rendering, disabled by default."""
    if isinstance(usetex, str):
        if usetex.lower() != "auto":
            raise ValueError("usetex must be 'auto', True or False")
        return latex_available()
    elif not isinstance(usetex, (bool, np.bool_)):
        raise ValueError("usetex must be 'auto', True or False")
    if not usetex:
        return False
    if not latex_available():
        raise RuntimeError(
            "usetex=True requires LaTeX, dvipng and Ghostscript on PATH. "
            "Install these plotting dependencies or set output.usetex to false."
        )
    return True


def bandpass_filter(
    signals: np.ndarray, fs: float, f_center: float
) -> tuple[np.ndarray, tuple[float, float] | None]:
    """Zero-phase 4th-order Butterworth band-pass ``[f_center/5, 3 f_center]``.

    The band scales with ``f_center`` (valid from seismic to ultrasonic records).
    Returns the filtered ``(n_t, n_x)`` array and the band, or the input and
    ``None`` if the band or record length is not admissible.
    """
    if not (np.isfinite(fs) and fs > 0 and np.isfinite(f_center) and f_center > 0):
        return signals, None
    f_lo = f_center / 5.0
    f_hi = min(f_center * 3.0, 0.45 * fs)
    sos = butter(4, [f_lo, f_hi], btype="bandpass", fs=fs, output="sos") if f_lo < f_hi else None
    if sos is None or signals.shape[0] <= 3 * (2 * len(sos) + 1):
        return signals, None
    return sosfiltfilt(sos, signals, axis=0), (f_lo, f_hi)


def _band_text(band: tuple[float, float] | None) -> str:
    if not band:
        return ""
    unit = frequency_unit(band[1])
    return f", band-pass {unit(band[0]):.3g}-{unit(band[1]):.3g} {unit.tex}"


def plot_quick_overview(
    times: np.ndarray,
    sensor_x: np.ndarray,
    sensor_data_y: np.ndarray,
    f_center: float,
    source_x: float,
    output_path: str,
    source_type: str = "ricker",
    n_cycles: int | None = None,
    *,
    usetex: bool | str = False,
    observable: str = "displacement",
) -> str:
    """Compact acquisition diagnostic with a shared physical amplitude scale."""
    times, sensor_x, values = [np.asarray(v, dtype=float) for v in (times, sensor_x, sensor_data_y)]
    if times.ndim != 1 or sensor_x.ndim != 1 or len(times) < 2 or not len(sensor_x):
        raise ValueError("Overview requires at least two times and one sensor")
    if values.shape != (len(times), len(sensor_x)) or not np.isfinite(values).all():
        raise ValueError("Invalid displacement history shape or nonfinite values")
    for axis in (times, sensor_x):
        validate_uniform_axis(
            axis, min_len=1, message="Overview requires uniform increasing coordinates"
        )
    if not np.isfinite([f_center, source_x]).all() or f_center <= 0:
        raise ValueError("Source frequency must be positive and source position finite")
    offsets = sensor_x - source_x
    fs = 1 / (times[1] - times[0])
    filtered, band = bandpass_filter(values, fs, f_center)
    tu, xu = time_unit(np.max(np.abs(times))), length_unit(np.max(np.abs(offsets)))
    if observable not in _AMPLITUDE_LABELS:
        raise ValueError(f"Unknown physical observable {observable!r}")
    base_observable = observable[:-2] if observable.endswith("_z") else observable
    uu = observable_unit(np.max(np.abs(filtered)), base_observable)
    amplitude_label = _AMPLITUDE_LABELS[observable]
    td, xd, ud = np.asarray(tu(times)), np.asarray(xu(offsets)), np.asarray(uu(filtered))
    tex = resolve_usetex(usetex)
    with _PLOT_LOCK, matplotlib.rc_context(_rc(tex)):
        fig = _figure(135, layout="constrained")
        engine = fig.get_layout_engine()
        assert isinstance(engine, ConstrainedLayoutEngine)
        engine.set(w_pad=0.035, h_pad=0.035, wspace=0.035, hspace=0.035)
        gs = fig.add_gridspec(2, 2, height_ratios=[0.85, 1.4])
        source_ax, trace_ax, scan_ax = (
            fig.add_subplot(gs[0, 0]),
            fig.add_subplot(gs[0, 1]),
            fig.add_subplot(gs[1, :]),
        )
        pulse = source_duration(source_type, f_center, n_cycles)
        te = np.linspace(0, 1.3 * pulse, 1000)
        eu = time_unit(te[-1])
        source_ax.plot(
            eu(te), source_signal(te, source_type, f_center, n_cycles), color=TRACE_COLORS[0]
        )
        source_ax.set(
            xlabel=_label("Time", eu),
            ylabel="Source amplitude",
            title="(a) Excitation",
        )
        selected = sorted({0, len(offsets) // 2, len(offsets) - 1})
        for color, j in zip(TRACE_COLORS, selected, strict=False):
            trace_ax.plot(td, ud[:, j], color=color, label=f"{xd[j]:.3g} {xu.tex}")
        trace_ax.set(
            xlabel=_label("Time", tu),
            ylabel=_label(amplitude_label, uu),
            title="(b) Receiver signals",
        )
        trace_ax.legend(title="Source offset", title_fontsize=10, loc="upper right")
        for ax in (source_ax, trace_ax):
            _line_axes(ax)
        dt = td[1] - td[0]
        pitch = xd[1] - xd[0] if len(xd) > 1 else 1.0
        limit = _robust_limit(ud)
        image = scan_ax.imshow(
            ud.T,
            origin="lower",
            aspect="auto",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            extent=(
                float(td[0] - dt / 2),
                float(td[-1] + dt / 2),
                float(xd[0] - pitch / 2),
                float(xd[-1] + pitch / 2),
            ),
        )
        scan_ax.set(
            xlabel=_label("Time", tu),
            ylabel=_label("Offset from source", xu),
            title="(c) Recorded wavefield",
            xlim=(td[0], td[-1]),
        )
        fig.colorbar(
            image,
            ax=scan_ax,
            label=_label(amplitude_label, uu),
            extend="neither",
            pad=0.02,
        )
        extension = os.path.splitext(output_path)[1].lower().lstrip(".") or "png"
        paths = _save(fig, os.path.splitext(output_path)[0], [extension], 300)
        notes = Path(output_path).with_suffix("").with_name(Path(output_path).stem + "_README.md")
        with atomic_output(notes) as stream:
            field_desc = (
                "pressure"
                if observable == "pressure"
                else ("transverse" if observable.endswith("_z") else "vertical")
            )
            band_note = (
                f"Zero-phase{_band_text(band)}."
                if band
                else "Unfiltered (band-pass skipped for this sampling rate or record length)."
            )
            stream.write(
                "# Acquisition overview\n\n"
                f"Source: {describe_source(source_type, n_cycles)}, {fmt_frequency(f_center)}; "
                f"{len(offsets)} receivers.\n\n"
                "(a) Normalized source waveform. (b) Selected receiver traces. "
                f"(c) Recorded {field_desc} wavefield on one physical amplitude scale.\n\n"
                f"{band_note} Flat-ended colourbars saturate beyond "
                f"the robust display limits of +/-{limit:.6g} {uu.label}; "
                "recorded amplitudes are unchanged. "
                "Empty fields indicate no recorded dynamic signal.\n\n"
                f"Export: 190 mm width, {_typography_note(tex)} text, 300 dpi raster.\n"
            )
    log(f"  Quick visualisation saved: {paths[0]}")
    return paths[0]


def _resolve_limits(
    data: Mapping[str, Any],
    overrides: Mapping[str, float | str | None],
    f_center: float,
    c_ref: float | None = None,
    pitch: float = 1.0,
) -> dict[str, float]:
    """Dispersion limits in SI: explicit override > archive (SI or legacy) > automatic.

    ``c_ref`` is accepted for backward compatibility; automatic ``k_max`` uses
    spatial Nyquist ``pi / pitch`` so slow guided modes are never cropped.
    """
    del c_ref
    limits: dict[str, float] = {}
    for name, (si_key, legacy_key, factor) in _LIMIT_KEYS.items():
        override = overrides.get(name)
        if override is not None:
            kind = "frequency" if name.startswith("f") else "wavenumber"
            limits[name] = parse_quantity(override, kind)  # type: ignore[arg-type]
        elif si_key in data:
            limits[name] = float(data[si_key])
        elif legacy_key in data:
            limits[name] = float(data[legacy_key]) * factor
    limits.setdefault("f_min", 0.0)
    limits.setdefault("f_max", 2.0 * f_center)
    limits.setdefault("k_min", 0.0)
    # A bulk shear speed is not a lower bound on guided-wave phase velocity.
    # Retain the available spatial band instead of silently cropping slow modes.
    limits.setdefault("k_max", np.pi / pitch)
    for lo, hi in (("f_min", "f_max"), ("k_min", "k_max")):
        if not np.isfinite([limits[lo], limits[hi]]).all() or not 0 <= limits[lo] < limits[hi]:
            raise ValueError("Dispersion limits must be finite with 0 <= min < max")
    return limits


def plot_full_analysis(
    sensor_data_filepath: str,
    output_dir: str | None = None,
    f_min: float | str | None = None,
    f_max: float | str | None = None,
    k_min: float | str | None = None,
    k_max: float | str | None = None,
    formats: Sequence[str] = FIGURE_FORMATS,
    usetex: bool | str = False,
    dpi: int = 300,
) -> str:
    """Generate the 2×2 publication figure from a ``sensor_data.npz`` archive.

    Layout:
      - Row 1: selected ``u_2`` waveforms and ``u_2`` B-scan
      - Row 2: forward-wave 2D FFT spectra of ``u_1`` and ``u_2`` (one colorbar)

    Parameters
    ----------
    sensor_data_filepath
        Path to the input archive.
    output_dir
        Destination directory (default: directory of the archive).
    f_min, f_max, k_min, k_max
        Dispersion display limits as SI numbers (Hz, rad/m) or unit strings
        (``"2 MHz"``, ``"3 rad/mm"``). Default: values stored in the archive
        (legacy MHz/rad-mm keys are understood), else automatic.
    formats
        Figure formats to write (subset of ``png, pdf, svg, eps``).
    usetex
        False (default) uses built-in fonts/mathtext; True requires external
        LaTeX. ``'auto'`` uses LaTeX only when its tools are available.
        Both modes use the same 190 mm, 10-point publication style.
    dpi
        Raster resolution.

    Returns
    -------
    str
        Path of the first written figure.
    """
    if not os.path.exists(sensor_data_filepath):
        raise FileNotFoundError(f"Data file {sensor_data_filepath} not found.")
    if output_dir is None:
        output_dir = os.path.dirname(sensor_data_filepath) or "."
    os.makedirs(output_dir, exist_ok=True)

    from wavesimfem.storage import read_archive
    from wavesimfem.structure_analysis import (
        axial_christoffel_speeds,
        structure_profile,
    )

    rec = read_archive(sensor_data_filepath)
    data = rec.data
    observable = rec.observable
    top_region: dict[str, Any] | None = None
    try:
        profile = structure_profile(data)
        regions = profile["regions"]
        if regions:
            top_region = next((r for r in reversed(regions) if not r["is_halfspace"]), regions[-1])
    except (ValueError, TypeError, KeyError):
        top_region = None

    c_L_resolved: float | None = float(data["c_L"]) if "c_L" in data else None
    c_T_resolved: float | None = float(data["c_T"]) if "c_T" in data else None
    if c_L_resolved is None and top_region is not None:
        for key in ("c_L_m_s", "c_fast_m_s", "c_fluid_m_s", "axial_qP_m_s", "sizing_c_L_m_s"):
            val = top_region.get(key)
            if val is not None and np.isfinite(float(val)) and float(val) > 0:
                c_L_resolved = float(val)
                break
    if c_T_resolved is None and top_region is not None:
        for key in ("c_T_m_s", "c_shear_m_s", "axial_qSV_m_s", "sizing_c_T_m_s"):
            val = top_region.get(key)
            if val is not None and np.isfinite(float(val)) and float(val) > 0:
                c_T_resolved = float(val)
                break

    missing = set()
    if "f_center" not in data:
        missing.add("f_center")
    if c_L_resolved is None:
        missing.add("c_L")
    if missing:
        raise ValueError(f"Archive is missing required key(s): {sorted(missing)}")
    times = rec.times
    sensor_x = rec.sensor_x
    sensor_data_y = rec.pressure if observable == "pressure" else rec.y_component
    assert sensor_data_y is not None
    sensor_data_x = rec.x_component
    sensor_data_z = rec.z_component
    assert c_L_resolved is not None
    f_center = float(data["f_center"])
    c_L = float(c_L_resolved)
    c_T = c_T_resolved
    st_mode = str(rec.scalar("structure_mode", ""))
    c_R = (
        float(data["c_R"])
        if "c_R" in data and np.isfinite(data["c_R"]) and float(data["c_R"]) > 0
        else None
    )
    is_fluid_top = (
        bool(data["is_fluid_top"])
        if "is_fluid_top" in data
        else c_T is None or c_T < FLUID_SHEAR_RATIO * c_L
    )
    has_fluid = bool(data["has_fluid"]) if "has_fluid" in data else is_fluid_top
    c_fluid = (
        float(data["c_fluid"])
        if "c_fluid" in data and np.isfinite(data["c_fluid"]) and float(data["c_fluid"]) > 0
        else (c_L if is_fluid_top else None)
    )
    if (
        c_R is None
        and c_T is not None
        and c_T > 0
        and st_mode == "halfspace"
        and "E" in data
        and "nu" in data
    ):
        c_R = compute_rayleigh_speed(c_T, c_L=c_L)
    source_type = str(rec.scalar("source_type", "ricker"))
    n_cycles = (
        int(data["n_cycles"])
        if "n_cycles" in data and np.isfinite(data["n_cycles"]) and int(data["n_cycles"]) > 0
        else None
    )

    # Validate before indexing/filtering. Coordinates carry physical units.
    if times.ndim != 1 or sensor_x.ndim != 1 or len(times) < 32 or len(sensor_x) < 3:
        raise ValueError("Postprocessing requires >=32 time samples and >=3 sensors")
    for axis in (times, sensor_x):
        validate_uniform_axis(
            axis, message="Postprocessing requires uniform increasing coordinates"
        )
    for values in (sensor_data_y, sensor_data_x, sensor_data_z):
        if values is not None and (
            values.shape != (len(times), len(sensor_x)) or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid observable history shape or nonfinite values")
    if not np.isfinite(f_center) or f_center <= 0:
        raise ValueError("f_center must be finite and positive")

    s_pitch = float(sensor_x[1] - sensor_x[0])
    if "source_x" in data:
        probe_x = sensor_x - float(data["source_x"])
    else:
        probe_x = sensor_x - sensor_x[0] + float(data.get("sensor_offset", sensor_x[0]))
    if not np.isfinite(probe_x).all():
        raise ValueError("Source position and receiver offsets must be finite")
    if not np.isfinite(c_L) or c_L <= 0 or (c_T is not None and (not np.isfinite(c_T) or c_T < 0)):
        raise ValueError("Wave speeds must be finite and physical")
    if not is_fluid_top and (c_T is None or c_T <= 0):
        raise ValueError("A solid top layer requires a positive archived shear speed")
    limits = _resolve_limits(
        data,
        {"f_min": f_min, "f_max": f_max, "k_min": k_min, "k_max": k_max},
        f_center,
        pitch=s_pitch,
    )

    fs = 1.0 / (times[1] - times[0])
    for key, ceiling in (("f_max", fs / 2), ("k_max", np.pi / s_pitch)):
        if limits[key] > ceiling:
            warn(f"{key} exceeds the sampled Nyquist limit; displaying up to {ceiling:g} SI.")
            limits[key] = ceiling
        if limits[key.replace("max", "min")] >= limits[key]:
            raise ValueError("Requested dispersion range is outside the sampled Nyquist limits")
    if f_center / 5.0 >= min(f_center * 3.0, 0.45 * fs):
        raise ValueError("Sampling frequency is too low for the requested bandpass")
    # Remove per-receiver DC baseline before both time-domain filtering and
    # spectral estimation. Keep the 2D FFT unfiltered so user-selected bands
    # outside [f_center/5, 3*f_center] are never silently attenuated.
    raw_y = sensor_data_y - np.mean(sensor_data_y, axis=0, keepdims=True)
    raw_x = (
        sensor_data_x - np.mean(sensor_data_x, axis=0, keepdims=True)
        if sensor_data_x is not None
        else None
    )
    raw_z = (
        sensor_data_z - np.mean(sensor_data_z, axis=0, keepdims=True)
        if sensor_data_z is not None
        else None
    )
    energy_scale = max(
        float(np.max(np.abs(raw_x))) if raw_x is not None else 0.0,
        float(np.max(np.abs(raw_y))),
        float(np.max(np.abs(raw_z))) if raw_z is not None else 0.0,
    )
    if energy_scale > 0.0:
        energy_x = float(np.sum((raw_x / energy_scale) ** 2)) if raw_x is not None else 0.0
        energy_y = float(np.sum((raw_y / energy_scale) ** 2))
        energy_z = float(np.sum((raw_z / energy_scale) ** 2)) if raw_z is not None else 0.0
    else:
        energy_x = energy_y = energy_z = 0.0
    use_z_primary = (
        observable != "pressure" and raw_z is not None and energy_z > max(energy_x, energy_y)
    )
    if use_z_primary:
        assert raw_z is not None
        raw_primary = raw_z
        use_y_secondary = raw_x is None or energy_y > energy_x
        raw_secondary = raw_y if use_y_secondary else raw_x
    else:
        raw_primary = raw_y
        raw_secondary = raw_x
        use_y_secondary = False
    dy, filter_band = bandpass_filter(raw_primary, fs, f_center)

    log(f"\n{'=' * 58}")
    log(">> Generating publication 2x2 analysis figure...")
    log(f"{'=' * 58}")
    log(f"  Computing forward-propagating 2D FFT dispersion ({observable})...")
    leftward = bool(np.all(probe_x <= 0) and np.any(probe_x < 0))
    direction = "-x" if leftward else "+x"
    fft_positions = -sensor_x[::-1] if leftward else sensor_x

    def spectrum(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ordered = values[:, ::-1] if leftward else values
        scale = float(np.max(np.abs(ordered)))
        normed = ordered / scale if scale > 0.0 else ordered
        return dispersion_spectrum(normed, times, fft_positions)

    freqs, wavenumbers, power_u2 = spectrum(raw_primary)
    # Keep every bin whose cell overlaps the plot range so the image fills the axes.
    half_df, half_dk = 0.5 * (freqs[1] - freqs[0]), 0.5 * (wavenumbers[1] - wavenumbers[0])
    f_mask = (freqs >= limits["f_min"] - half_df) & (freqs <= limits["f_max"] + half_df)
    k_mask = (wavenumbers >= limits["k_min"] - half_dk) & (wavenumbers <= limits["k_max"] + half_dk)
    if not f_mask.any() or not k_mask.any():
        raise ValueError("Requested dispersion range contains no sampled FFT bins")

    # Display units chosen from the data scale.
    t_u = time_unit(float(np.max(np.abs(times))))
    f_u = frequency_unit(limits["f_max"])
    k_u = wavenumber_unit(length_unit(2.0 * np.pi / limits["k_max"]))
    u_u = observable_unit(float(np.max(np.abs(dy))), observable)
    base_sym = (
        "u" if observable == "displacement" else ("q" if observable == "darcy_velocity" else "v")
    )
    if observable == "pressure":
        amplitude_label = _AMPLITUDE_LABELS[observable]
        symbol_x, symbol_y = f"{base_sym}_1", "p"
    elif use_z_primary:
        amplitude_label = _AMPLITUDE_LABELS[observable].replace("_2$", "_3$")
        symbol_x = f"{base_sym}_2" if use_y_secondary else f"{base_sym}_1"
        symbol_y = f"{base_sym}_3"
    else:
        amplitude_label = _AMPLITUDE_LABELS[observable]
        symbol_x, symbol_y = f"{base_sym}_1", f"{base_sym}_2"

    # Extents come from bin edges, never from the requested plot limits.
    sel_f, sel_k = np.asarray(f_u(freqs[f_mask])), np.asarray(k_u(wavenumbers[k_mask]))
    df, dk = float(f_u(freqs[1] - freqs[0])), float(k_u(wavenumbers[1] - wavenumbers[0]))
    extent_disp = (
        float(sel_k[0] - dk / 2),
        float(sel_k[-1] + dk / 2),
        float(sel_f[0] - df / 2),
        float(sel_f[-1] + df / 2),
    )

    def _db(power: np.ndarray) -> np.ndarray:
        p = power[np.ix_(f_mask, k_mask)]
        peak = float(np.max(p))
        relative = p / peak if peak > 0 else np.zeros_like(p)
        out: np.ndarray = 10 * np.log10(np.maximum(relative, 1e-30))
        return out

    fk_db_u2 = _db(power_u2)
    fk_db_u1 = _db(spectrum(raw_secondary)[2]) if raw_secondary is not None else None

    n_sensors = dy.shape[1]
    x_u = length_unit(float(np.max(np.abs(probe_x))))
    probe_d = np.asarray(x_u(probe_x))
    t_d = np.asarray(t_u(times))
    dy_d = np.asarray(u_u(dy))

    tex = resolve_usetex(usetex)
    with _PLOT_LOCK, matplotlib.rc_context(_rc(tex)):
        # Physical geometry: equal square plotting areas, including the width
        # reserved by each axes divider for a colourbar (or its blank spacer).
        left_mm, right_mm, column_gap_mm = 16.0, 18.0, 18.0
        bottom_mm, top_mm, row_gap_mm = 14.0, 8.0, 18.0
        slot_mm = (FIGURE_WIDTH_MM - left_mm - right_mm - column_gap_mm) / 2
        panel_mm = (slot_mm - 0.04 * 25.4) / 1.035
        height_mm = bottom_mm + top_mm + row_gap_mm + 2 * panel_mm
        fig = _figure(height_mm)
        gs = fig.add_gridspec(
            2,
            2,
            left=left_mm / FIGURE_WIDTH_MM,
            right=1 - right_mm / FIGURE_WIDTH_MM,
            bottom=bottom_mm / height_mm,
            top=1 - top_mm / height_mm,
            hspace=row_gap_mm / panel_mm,
            wspace=column_gap_mm / slot_mm,
        )
        # (a) Selected u2 waveforms
        ax1 = fig.add_subplot(gs[0, 0])
        indices = [0, (n_sensors - 1) // 2, n_sensors - 1]
        colors = TRACE_COLORS
        for color, idx in zip(colors, indices, strict=True):
            ax1.plot(
                t_d,
                dy_d[:, idx],
                lw=1.25,
                color=color,
                label=rf"$x = {probe_d[idx]:.4g}$ {x_u.tex}",
            )
        ax1.set_xlabel(_label("Time", t_u))
        ax1.set_ylabel(_label(amplitude_label, u_u))
        ax1.set_title(_title("(a) Receiver signals", tex))
        ax1.legend(loc="upper right")
        _line_axes(ax1)
        ax1.set_xlim(t_d[0], t_d[-1])
        make_axes_locatable(ax1).append_axes("right", size="3.5%", pad=0.04).axis("off")

        # (b) B-scan with arrival-time guides
        ax2 = fig.add_subplot(gs[0, 1])
        dt_d = t_d[1] - t_d[0]
        dxp = float(x_u(s_pitch))
        vmax = _robust_limit(dy_d)
        im2 = ax2.imshow(
            dy_d.T,
            aspect="auto",
            origin="lower",
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            extent=(
                float(t_d[0] - dt_d / 2),
                float(t_d[-1] + dt_d / 2),
                float(probe_d[0] - dxp / 2),
                float(probe_d[-1] + dxp / 2),
            ),
        )

        def _speed(sym: str, value: float, note: str = "") -> str:
            suffix = f" ({note})" if note else ""
            return rf"${sym} = {value:.0f}\,\mathrm{{m/s}}${suffix}"

        speed_lines = []
        # c_L/c_T describe the top plate layer; say so when several regions exist.
        layered = int(data.get("n_layers", 1)) > 1 or st_mode in (
            "plate_on_halfspace",
            "plate_in_halfspaces",
        )
        top_note = "top layer" if layered else ""
        top_model = (
            top_region["material_model"]
            if top_region is not None
            else str(rec.scalar("material_model", ""))
        )
        is_poro_top = top_model == "poroelastic"
        is_aniso_top = not is_poro_top and (
            top_model in ("anisotropic", "viscoelastic") or "C_ij" in data
        )
        if is_fluid_top:
            speed_lines.append((c_L, "--", "#167D9A", _speed("c_f", c_L, "fluid")))
        elif is_poro_top:
            c_p1 = (
                float(top_region["c_fast_m_s"])
                if top_region is not None
                and top_region.get("c_fast_m_s") is not None
                and np.isfinite(float(top_region["c_fast_m_s"]))
                and float(top_region["c_fast_m_s"]) > 0
                else c_L
            )
            c_p2 = (
                float(top_region["c_slow_m_s"])
                if top_region is not None
                and top_region.get("c_slow_m_s") is not None
                and np.isfinite(float(top_region["c_slow_m_s"]))
                and float(top_region["c_slow_m_s"]) > 0
                else None
            )
            c_ps = (
                float(top_region["c_shear_m_s"])
                if top_region is not None
                and top_region.get("c_shear_m_s") is not None
                and np.isfinite(float(top_region["c_shear_m_s"]))
                and float(top_region["c_shear_m_s"]) > 0
                else c_T
            )
            speed_lines.append((c_p1, "--", "#167D9A", _speed("c_{P1}", c_p1, top_note)))
            if c_ps is not None and c_ps > 0:
                speed_lines.append((c_ps, ":", "#D97732", _speed("c_S", c_ps, top_note)))
            if c_p2 is not None:
                speed_lines.append((c_p2, "-.", "#2A8C64", _speed("c_{P2}", c_p2, top_note)))
        elif is_aniso_top:
            # Never plot conservative Kelvin eigenvalue sizing bounds as
            # physical P/S arrival guides; use axial Christoffel speeds instead.
            qp = top_region.get("axial_qP_m_s") if top_region is not None else None
            qsv = top_region.get("axial_qSV_m_s") if top_region is not None else None
            qsh = top_region.get("axial_qSH_m_s") if top_region is not None else None
            if (qp is None or qsv is None) and "C_ij" in data and "rho" in data:
                c_mat = np.asarray(data["C_ij"], dtype=float)
                if c_mat.shape == (3, 3):
                    speeds = axial_christoffel_speeds(
                        c_mat[0, 0], c_mat[0, 2], c_mat[2, 2], float(data["rho"])
                    )
                    if speeds is not None:
                        qp, qsv = speeds
                elif c_mat.shape == (6, 6):
                    from wavesimfem.constitutive_3d import christoffel_speeds_3d

                    speeds_3d, pols = christoffel_speeds_3d(
                        c_mat, float(data["rho"]), [1.0, 0.0, 0.0]
                    )
                    qsv_idx = 1 if abs(float(pols[1, 1])) >= abs(float(pols[1, 2])) else 2
                    qp = float(speeds_3d[0])
                    qsv = float(speeds_3d[qsv_idx])
                    qsh = float(speeds_3d[3 - qsv_idx])
            if qp is not None and qsv is not None:
                speed_lines.append((qp, "--", "#167D9A", _speed("c_{qP}", qp, top_note)))
                if use_z_primary and qsh is not None:
                    speed_lines.append((qsh, ":", "#D97732", _speed("c_{qSH}", qsh, top_note)))
                else:
                    speed_lines.append((qsv, ":", "#D97732", _speed("c_{qSV}", qsv, top_note)))
        else:
            assert c_T is not None
            speed_lines.append((c_L, "--", "#167D9A", _speed("c_L", c_L, top_note)))
            speed_lines.append((c_T, ":", "#D97732", _speed("c_T", c_T, top_note)))
        if c_R is not None and not is_fluid_top:
            speed_lines.append((c_R, "-.", "#7356A6", _speed("c_R", c_R, "Rayleigh")))
        elif has_fluid and not is_fluid_top and c_fluid is not None:
            speed_lines.append((c_fluid, "-.", "#7356A6", _speed("c_f", c_fluid, "fluid")))

        t0_pulse = source_delay(source_type, f_center, n_cycles)
        for spd, sty, clr, name in speed_lines:
            t_arr = np.asarray(t_u(t0_pulse + np.abs(probe_x) / spd))
            valid = (t_arr >= t_d[0]) & (t_arr <= t_d[-1])
            if np.any(valid):
                ax2.plot(t_arr[valid], probe_d[valid], color=clr, linestyle=sty, lw=1.1, label=name)
        ax2.set_xlim(t_d[0], t_d[-1])
        ax2.set_ylim(probe_d[0], probe_d[-1])
        ax2.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax2.set_xlabel(_label("Time", t_u))
        ax2.set_ylabel(_label("Offset from source", x_u))
        ax2.set_title(_title(f"(b) B-scan (${symbol_y}$)", tex))
        if ax2.get_legend_handles_labels()[0]:
            ax2.legend(
                loc="lower right",
                frameon=True,
                framealpha=0.95,
                facecolor="white",
                edgecolor="none",
                fontsize=10,
            )
        cb2 = fig.colorbar(
            im2,
            cax=make_axes_locatable(ax2).append_axes("right", size="3.5%", pad=0.04),
            extend="neither",
        )
        cb2.set_label(_label(f"${symbol_y}$", u_u))

        disp_lines = []
        if is_fluid_top:
            disp_lines.append((c_L, "--", "#167D9A", _speed("c_f", c_L)))
        elif c_R is not None:
            disp_lines.append((c_R, "--", "#167D9A", _speed("c_R", c_R)))
        if has_fluid and not is_fluid_top and c_fluid is not None:
            disp_lines.append((c_fluid, ":", "magenta", _speed("c_f", c_fluid)))

        k_lo, k_hi = float(k_u(limits["k_min"])), float(k_u(limits["k_max"]))
        f_lo, f_hi = float(f_u(limits["f_min"])), float(f_u(limits["f_max"]))

        def _dispersion_axes(ax: Axes, image: np.ndarray | None, title: str) -> Any:
            im = None
            if image is not None:
                im = ax.imshow(
                    image,
                    aspect="auto",
                    extent=extent_disp,
                    origin="lower",
                    cmap="inferno",
                    vmin=-40,
                    vmax=0,
                )
            else:
                ax.set_facecolor("#F3F6F8")
            k_line = np.linspace(limits["k_min"], limits["k_max"], 200)
            for spd, sty, clr, lbl in disp_lines:
                f_line = np.asarray(f_u(spd * k_line / (2.0 * np.pi)))
                ok = (f_line >= f_lo) & (f_line <= f_hi)
                if np.any(ok):
                    ax.plot(
                        k_u(k_line[ok]), f_line[ok], sty, color=clr, lw=1.1, alpha=0.9, label=lbl
                    )
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95)
            ax.set_xlim(k_lo, k_hi)
            ax.set_ylim(f_lo, f_hi)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.set_xlabel(_label("Wavenumber", k_u))
            ax.set_title(_title(title, tex))
            return im

        ax3 = fig.add_subplot(gs[1, 0])
        if observable == "pressure":
            tapered = raw_y * np.hanning(len(times))[:, None]
            temporal_power = np.mean(
                np.abs(np.fft.rfft(tapered, n=2 * len(times), axis=0)) ** 2, axis=1
            )
            peak = float(temporal_power.max())
            relative = temporal_power / peak if peak > 0 else np.zeros_like(temporal_power)
            temporal_freqs = np.fft.rfftfreq(2 * len(times), d=1 / fs)
            ax3.plot(
                f_u(temporal_freqs), 10 * np.log10(np.maximum(relative, 1e-30)), color="#167D9A"
            )
            ax3.set_xlim(f_lo, f_hi)
            ax3.set_ylim(-60, 1)
            ax3.set_xlabel(_label("Frequency", f_u))
            ax3.set_ylabel("Relative power [dB]")
            ax3.set_title(_title("(c) Pressure spectrum", tex))
            ax3.grid(True)
        else:
            _dispersion_axes(ax3, fk_db_u1, f"(c) Dispersion (${symbol_x}$)")
            ax3.set_ylabel(_label("Frequency", f_u))
        make_axes_locatable(ax3).append_axes("right", size="3.5%", pad=0.04).axis("off")

        ax4 = fig.add_subplot(gs[1, 1], sharey=None if observable == "pressure" else ax3)
        im4 = _dispersion_axes(ax4, fk_db_u2, f"(d) Dispersion (${symbol_y}$)")
        cb4 = fig.colorbar(
            im4, cax=make_axes_locatable(ax4).append_axes("right", size="3.5%", pad=0.04)
        )
        cb4.set_label("Relative power [dB]")
        ax4.set_ylabel(_label("Frequency", f_u))

        paths = _save(fig, os.path.join(output_dir, "full_analysis"), formats, dpi)
        units_text = str(rec.scalar("sensor_units", rec.units))
        provenance_text = str(rec.scalar("provenance", "Recorded simulation archive"))
        filter_note = (
            f"Time-domain panels use zero-phase{_band_text(filter_band)}; 2D FFT dispersion uses "
            "unfiltered baseline-removed signals."
            if filter_band
            else "Unfiltered baseline-removed signals (band-pass skipped for this sampling rate or record length)."
        )
        with atomic_output(Path(output_dir) / "full_analysis_README.md") as stream:
            stream.write(
                "# Wave propagation and dispersion\n\n"
                f"Archive: `{Path(sensor_data_filepath).resolve()}`.\n\n"
                f"{n_sensors} receivers; {len(times)} samples; source {fmt_frequency(f_center)}. "
                f"Propagation: {direction}.\n\n"
                f"Observable: {observable}, units {units_text}. "
                "(a) Selected receiver signals. (b) B-scan with reference "
                "arrival-time guides. "
                + (
                    "(c) Mean temporal pressure FFT power across receivers, normalized by its peak. "
                    "(d) Pressure dispersion.\n\n"
                    if observable == "pressure"
                    else "(c,d) Available vector components and dispersion.\n\n"
                )
                + f"{filter_note} Hann taper; 2x zero-padding interpolates "
                f"only. Unpadded DFT spacing: {fs / len(times):.6g} Hz and "
                f"{2 * np.pi / (n_sensors * s_pitch):.6g} rad/m.\n\n"
                "Bulk-speed guides refer to the archived top layer where layered; they are "
                "not a layered-system dispersion solution. Each dispersion component has its "
                "own peak power reference. Flat-ended amplitude colourbars saturate beyond "
                f"the robust display limits of +/-{vmax:.6g} {u_u.label}; "
                "recorded amplitudes are unchanged. "
                "Absent components are blank; zero signals remain at the spectral floor.\n\n"
                f"Archive provenance: {provenance_text}.\n\n"
                f"Export: 190 mm width, {_typography_note(tex)} text, {dpi} dpi raster.\n"
            )
    return paths[0]
