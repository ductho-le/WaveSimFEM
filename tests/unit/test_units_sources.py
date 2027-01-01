"""Scale-aware units and excitation waveforms."""

from __future__ import annotations

import numpy as np
import pytest

from wavesimfem import sources, units

# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "picker,value,label",
    [
        (units.time_unit, 2.0, "s"),
        (units.time_unit, 0.5, "ms"),
        (units.time_unit, 120e-6, "μs"),
        (units.time_unit, 3e-10, "ns"),
        (units.length_unit, 150.0, "m"),
        (units.length_unit, 2500.0, "km"),
        (units.length_unit, 0.06, "mm"),
        (units.length_unit, 5e-7, "μm"),
        (units.frequency_unit, 15.0, "Hz"),
        (units.frequency_unit, 250e3, "kHz"),
        (units.frequency_unit, 2e6, "MHz"),
        (units.displacement_unit, 3e-11, "pm"),
        (units.displacement_unit, 2e-9, "nm"),
    ],
)
def test_unit_picking(picker, value, label):
    assert picker(value).label == label


@pytest.mark.parametrize("value", [0.0, np.inf, np.nan])
def test_degenerate_magnitudes_fall_back_to_si(value):
    assert units.time_unit(value).size == 1.0
    assert units.frequency_unit(value).label == "Hz"


def test_unit_conversion_and_wavenumber_pairing():
    mm = units.length_unit(0.01)
    k = units.wavenumber_unit(mm)
    assert k.label == "rad/mm" and k.size == pytest.approx(1e3)
    assert k(3000.0) == pytest.approx(3.0)
    np.testing.assert_allclose(mm(np.array([0.001, 0.002])), [1.0, 2.0])


def test_formatters():
    assert units.fmt_time(1.2e-4) == "120 μs"
    assert units.fmt_length(0.002) == "2 mm"
    assert units.fmt_frequency(5e5) == "500 kHz"
    assert units.fmt_frequency(15.0) == "15 Hz"


@pytest.mark.parametrize(
    "value,kind,expected",
    [
        (2e6, "frequency", 2e6),
        (15, "frequency", 15.0),
        ("2 MHz", "frequency", 2e6),
        ("250kHz", "frequency", 2.5e5),
        ("40 hz", "frequency", 40.0),
        ("1.5e3", "frequency", 1.5e3),
        ("3 rad/mm", "wavenumber", 3e3),
        ("1.2 rad/m", "wavenumber", 1.2),
        ("0.5 rad/cm", "wavenumber", 50.0),
        (np.float32(4.0), "wavenumber", 4.0),
    ],
)
def test_parse_quantity(value, kind, expected):
    assert units.parse_quantity(value, kind) == pytest.approx(expected)


@pytest.mark.parametrize(
    "value,kind,match",
    [
        (True, "frequency", "boolean"),
        ("fast", "frequency", "cannot parse"),
        ("2 MHz extra", "frequency", "cannot parse"),
        ("3 rad/mm", "frequency", "unknown frequency unit"),
        ("2 MHz", "wavenumber", "unknown wavenumber unit"),
        (float("inf"), "frequency", "finite"),
        ([1.0], "frequency", "number or string"),
    ],
)
def test_parse_quantity_errors(value, kind, match):
    with pytest.raises(ValueError, match=match):
        units.parse_quantity(value, kind)


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
F0 = 250e3


@pytest.mark.parametrize("n_cycles", [1, 3, 5, 10])
def test_tone_burst_window_and_peak(n_cycles):
    t_end = n_cycles / F0
    t = np.linspace(-0.5 * t_end, 1.5 * t_end, 20001)
    s = sources.tone_burst(t, F0, n_cycles)
    assert np.all(s[(t < 0) | (t > t_end)] == 0.0)
    assert sources.tone_burst(0.0, F0, n_cycles) == 0.0
    assert abs(sources.tone_burst(t_end, F0, n_cycles)) < 1e-12
    assert 0.5 < np.max(np.abs(s)) <= 1.0
    if n_cycles >= 5:  # sine crest lands near the window centre
        assert np.max(np.abs(s)) == pytest.approx(1.0, abs=0.05)


def test_tone_burst_spectrum_is_centred_on_f0():
    fs, n = 50e6, 1 << 16
    t = np.arange(n) / fs
    spectrum = np.abs(np.fft.rfft(sources.tone_burst(t, F0, 5)))
    freqs = np.fft.rfftfreq(n, 1 / fs)
    assert freqs[np.argmax(spectrum)] == pytest.approx(F0, rel=0.02)


@pytest.mark.parametrize("n_cycles", [0, -1, True, np.bool_(True), 1.5, np.nan, np.inf, "3"])
def test_tone_burst_rejects_invalid_cycles(n_cycles):
    with pytest.raises(ValueError, match="n_cycles"):
        sources.tone_burst(0.0, F0, n_cycles)


def test_scalar_input_returns_float():
    assert isinstance(sources.tone_burst(1e-6, F0, 5), float)
    assert isinstance(sources.ricker(1e-6, F0, 0.0), float)


def test_source_dispatch_delay_and_duration():
    t = np.linspace(0, 40e-6, 101)
    np.testing.assert_allclose(
        sources.source_signal(t, "ricker", F0), sources.ricker(t, F0, sources.ricker_delay(F0))
    )
    np.testing.assert_allclose(
        sources.source_signal(t, "tone_burst", F0, 3), sources.tone_burst(t, F0, 3)
    )
    assert sources.source_delay("ricker", F0) == pytest.approx(1.5 / F0)
    assert sources.source_delay("tone_burst", F0, 4) == pytest.approx(2.0 / F0)
    assert sources.source_duration("tone_burst", F0, 4) == pytest.approx(4.0 / F0)
    assert sources.source_duration("tone_burst", F0) == pytest.approx(sources.DEFAULT_N_CYCLES / F0)
    assert sources.describe_source("tone_burst", 3) == "3-cycle Hann tone burst"
    assert sources.describe_source("ricker") == "Ricker wavelet"


@pytest.mark.parametrize(
    "func", [sources.source_signal, sources.source_delay, sources.describe_source]
)
def test_unknown_source_type(func):
    args = (0.0, "chirp", F0) if func is sources.source_signal else ("chirp",)
    if func is sources.source_delay:
        args = ("chirp", F0)
    with pytest.raises(ValueError, match="Unknown source_type"):
        func(*args)


def test_parse_quantity_unknown_kind_raises_value_error():
    with pytest.raises(ValueError, match="Unknown quantity kind"):
        units.parse_quantity(1.0, "length")


def test_formatters_normalize_negative_zero():
    assert units.fmt_time(-0.0) == "0 s"
    assert units.fmt_length(-0.0) == "0 m"
    assert units.fmt_frequency(-0.0) == "0 Hz"


def test_tone_burst_infinite_input_warns_nothing():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = sources.tone_burst(np.array([-np.inf, -1e-6, 0.0, np.inf]), F0, 5)
    np.testing.assert_array_equal(out, np.zeros(4))
    assert sources.tone_burst(float("inf"), F0, 5) == 0.0


@pytest.mark.parametrize(
    ("source_type", "amplitude", "n_cycles"),
    [
        ("ricker", 2.5, None),
        ("tone_burst", -1.5, 5),
        ("tone_burst", 1.0, None),
    ],
)
def test_compile_source_matches_source_signal(source_type, amplitude, n_cycles):
    compiled = sources.compile_source(source_type, F0, amplitude=amplitude, n_cycles=n_cycles)
    times = np.linspace(-2e-6, 30e-6, 41)
    expected = [
        amplitude * float(sources.source_signal(float(t), source_type, F0, n_cycles)) for t in times
    ]
    actual = [compiled(float(t)) for t in times]
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)

    with pytest.raises(ValueError, match="Unknown source_type"):
        sources.compile_source("chirp", F0)


@pytest.mark.parametrize("source_type", ["ricker", "tone_burst"])
def test_source_evaluators_consistent_on_nonfinite_times(source_type):
    """[MAT-F004] Scalar and vectorized source evaluators agree: +/-inf -> 0.0 and nan -> nan."""
    cfg = {"f_center": F0, "source_type": source_type, "n_cycles": 5}
    compiled = sources.compile_source(source_type, F0, amplitude=1.0, n_cycles=5)

    for inf_val in (float("inf"), float("-inf")):
        assert float(sources.source_signal(inf_val, source_type, F0, 5)) == 0.0
        assert compiled(inf_val) == 0.0
        g, dg, ddg = sources.acoustic_waveform(inf_val, cfg)
        assert (g, dg, ddg) == (0.0, 0.0, 0.0)
        gv, dgv, ddgv = sources.acoustic_waveform_vec(np.array([inf_val]), cfg)
        assert (float(gv[0]), float(dgv[0]), float(ddgv[0])) == (0.0, 0.0, 0.0)

    nan_val = float("nan")
    assert np.isnan(sources.source_signal(nan_val, source_type, F0, 5))
    assert np.isnan(compiled(nan_val))
    assert np.isnan(sources.compile_source(source_type, F0, amplitude=0.0, n_cycles=5)(nan_val))
    g, dg, ddg = sources.acoustic_waveform(nan_val, cfg)
    assert np.isnan(g) and np.isnan(dg) and np.isnan(ddg)
    gv, dgv, ddgv = sources.acoustic_waveform_vec(np.array([nan_val]), cfg)
    assert np.isnan(gv[0]) and np.isnan(dgv[0]) and np.isnan(ddgv[0])


def test_ricker_large_finite_times_return_zero_without_warnings():
    """Large finite times well beyond the Ricker pulse underflow cleanly to 0.0, never NaN."""
    import warnings

    cfg = {"f_center": F0, "source_type": "ricker"}
    compiled = sources.compile_source("ricker", F0, amplitude=2.0)
    extreme = np.array([-1e200, 1e200, 1e308], dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        np.testing.assert_array_equal(sources.ricker(extreme, F0, 0.0), np.zeros(3))
        for tv in (-1e200, 1e200, 1e308):
            assert sources.ricker(tv, F0, 0.0) == 0.0
            assert compiled(tv) == 0.0
            assert sources.acoustic_waveform(tv, cfg) == (0.0, 0.0, 0.0)
        gv, dgv, ddgv = sources.acoustic_waveform_vec(extreme, cfg)
        np.testing.assert_array_equal(gv, np.zeros(3))
        np.testing.assert_array_equal(dgv, np.zeros(3))
        np.testing.assert_array_equal(ddgv, np.zeros(3))
