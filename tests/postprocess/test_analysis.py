"""Post-processing figure tests: portable labels, scoped styling, output formats."""

from __future__ import annotations

import os

import matplotlib
import numpy as np
import pytest

from wavesimfem import analysis


def _archive(path, n_t=256, n_x=16):
    t = np.arange(n_t) * 1e-7
    x = np.arange(n_x) * 0.001
    sig = np.sin(2 * np.pi * 5e5 * t[:, None] - 1000 * x[None, :])
    np.savez(
        path,
        times=t,
        sensor_x=x,
        sensor_data_y=sig,
        sensor_data_x=sig,
        f_center=5e5,
        c_L=6000.0,
        c_T=3000.0,
    )
    return str(path)


def _capture_titles(monkeypatch):
    titles: list[str] = []
    usetex_flags: list[bool] = []

    def fake_save(fig, *args, **kwargs):
        usetex_flags.append(bool(matplotlib.rcParams["text.usetex"]))
        titles.extend(ax.get_title() for ax in fig.axes if ax.get_title())

    monkeypatch.setattr("matplotlib.figure.Figure.savefig", fake_save)
    return titles, usetex_flags


def test_full_analysis_has_equal_square_panels(tmp_path, monkeypatch):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    def check_geometry(fig, *args, **kwargs):
        FigureCanvasAgg(fig).draw()
        assert fig.get_figwidth() * 25.4 == pytest.approx(190)
        panels = [ax for ax in fig.axes if ax.get_title()]
        assert len(panels) == 4
        sizes = []
        for ax in panels:
            bounds = ax.get_window_extent()
            assert bounds.width == pytest.approx(bounds.height)
            sizes.append(bounds.width)
        assert sizes == pytest.approx([sizes[0]] * 4)
        return [str(tmp_path / "full_analysis.png")]

    monkeypatch.setattr(analysis, "_save", check_geometry)
    analysis.plot_full_analysis(_archive(tmp_path / "square.npz"), str(tmp_path))


def test_relative_power_is_amplitude_invariant(tmp_path, monkeypatch):
    path = _archive(tmp_path / "original.npz")
    with np.load(path) as archive:
        data = dict(archive)
    images = []

    def capture(fig, *args, **kwargs):
        images.append(
            [np.asarray(ax.images[0].get_array()).copy() for ax in fig.axes if ax.images][-1]
        )

    monkeypatch.setattr("matplotlib.figure.Figure.savefig", capture)
    for scale in (1.0, 1e-20, 0.0):
        np.savez(
            tmp_path / "scaled.npz",
            **dict(
                data,
                sensor_data_x=data["sensor_data_x"] * scale,
                sensor_data_y=data["sensor_data_y"] * scale,
            ),
        )
        analysis.plot_full_analysis(
            str(tmp_path / "scaled.npz"), str(tmp_path), usetex=False, formats=["png"]
        )
    np.testing.assert_allclose(images[0], images[1], atol=1e-5)
    assert np.max(images[1]) == pytest.approx(0.0)
    assert np.isfinite(images[2]).all() and np.max(images[2]) < -40


def test_left_receiver_arrival_guides(tmp_path, monkeypatch):
    path = _archive(tmp_path / "left.npz")
    with np.load(path) as archive:
        data = dict(archive)
    data["sensor_offset"] = -0.011
    np.savez(path, **data)
    arrivals = []

    def capture(fig, *args, **kwargs):
        arrivals.extend(
            line.get_xdata()[0] for line in fig.axes[2].lines if "c_L" in line.get_label()
        )

    monkeypatch.setattr("matplotlib.figure.Figure.savefig", capture)
    analysis.plot_full_analysis(path, str(tmp_path), usetex=False, formats=["png"])
    # Ricker center 3 us + 11 mm / 6000 m/s.
    assert arrivals == pytest.approx([4.833333333333])


def test_concurrent_plotting_restores_rc(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    path = _archive(tmp_path / "threaded.npz")
    before = dict(matplotlib.rcParams)
    entered, release, second_waiting = Event(), Event(), Event()
    flags = []
    real_lock = analysis._PLOT_LOCK

    class _TrackedLock:
        def __enter__(self):
            if entered.is_set():
                second_waiting.set()
            real_lock.acquire()
            return self

        def __exit__(self, *exc):
            real_lock.release()

    monkeypatch.setattr(analysis, "_PLOT_LOCK", _TrackedLock())
    monkeypatch.setattr(analysis, "latex_available", lambda: True)

    def capture(fig, *args, **kwargs):
        flags.append(bool(matplotlib.rcParams["text.usetex"]))
        if len(flags) == 1:
            entered.set()
            assert release.wait(10)
            # rcParams must still belong exclusively to thread 1 while holding _PLOT_LOCK.
            assert bool(matplotlib.rcParams["text.usetex"]) is True

    monkeypatch.setattr("matplotlib.figure.Figure.savefig", capture)

    def plot(tex):
        return analysis.plot_full_analysis(path, str(tmp_path), usetex=tex, formats=["png"])

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(plot, True)
        assert entered.wait(10)
        second = pool.submit(plot, False)
        assert second_waiting.wait(10)
        # Thread 2 is now waiting to acquire _PLOT_LOCK; it must not have entered savefig yet.
        assert flags == [True]
        release.set()
        first.result()
        second.result()
    assert flags == [True, False]
    assert dict(matplotlib.rcParams) == before


def test_default_plotting_uses_bundled_fonts(tmp_path, monkeypatch):
    def unexpected_check():
        pytest.fail("Default plotting must not require an external TeX installation")

    monkeypatch.setattr(analysis, "latex_available", unexpected_check)
    titles, usetex_flags = _capture_titles(monkeypatch)
    analysis.plot_full_analysis(_archive(tmp_path / "s.npz"), str(tmp_path))
    assert titles and usetex_flags == [False] * len(usetex_flags)
    assert all(not t.startswith("\\textbf{") for t in titles)
    assert any("Dispersion ($u_1$)" in t for t in titles)


def test_usetex_titles_are_bold(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "latex_available", lambda: True)
    titles, usetex_flags = _capture_titles(monkeypatch)
    analysis.plot_full_analysis(
        _archive(tmp_path / "s.npz"), str(tmp_path), usetex=True, formats=["png"]
    )
    assert usetex_flags == [True]
    assert all(t.startswith("\\textbf{") for t in titles)


def test_missing_latex_is_explicit_and_does_not_fall_back(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "latex_available", lambda: False)
    with pytest.raises(RuntimeError, match="LaTeX"):
        analysis.plot_full_analysis(
            _archive(tmp_path / "s.npz"), str(tmp_path), usetex=True, formats=["png"]
        )
    assert not list(tmp_path.glob("full_analysis.*"))


def test_global_state_is_not_modified(tmp_path):
    rc_before = dict(matplotlib.rcParams)
    path_before = os.environ.get("PATH")
    analysis.plot_full_analysis(
        _archive(tmp_path / "s.npz"), str(tmp_path), usetex=False, formats=["png"], dpi=50
    )
    assert os.environ.get("PATH") == path_before
    changed = {k for k, v in matplotlib.rcParams.items() if rc_before.get(k) != v}
    assert not changed


def test_formats_parameter(tmp_path):
    analysis.plot_full_analysis(
        _archive(tmp_path / "s.npz"), str(tmp_path), usetex=False, formats=["png", "svg"], dpi=50
    )
    assert sorted(p.name for p in tmp_path.glob("full_analysis.*")) == [
        "full_analysis.png",
        "full_analysis.svg",
    ]
    with pytest.raises(ValueError, match="Unsupported figure format"):
        analysis.plot_full_analysis(
            _archive(tmp_path / "t.npz"), str(tmp_path), usetex=False, formats=["bmp"]
        )


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (dict(f_min=2e6, f_max=1e6), "Dispersion limits"),
        (dict(f_min="2 MHz", f_max="1 MHz"), "Dispersion limits"),
        (dict(k_min=-1.0), "Dispersion limits"),
        (dict(f_max="2 rad/mm"), "frequency"),
    ],
)
def test_invalid_limits(tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        analysis.plot_full_analysis(_archive(tmp_path / "s.npz"), str(tmp_path), **kwargs)


def _capture_axes(monkeypatch):
    captured: dict[str, list[str]] = {"xlabels": [], "ylabels": [], "ylim": []}

    def fake_save(fig, *args, **kwargs):
        for ax in fig.axes:
            captured["xlabels"].append(ax.get_xlabel())
            captured["ylabels"].append(ax.get_ylabel())
            if "Dispersion" in ax.get_title():
                captured["ylim"].append(ax.get_ylim())

    monkeypatch.setattr("matplotlib.figure.Figure.savefig", fake_save)
    return captured


def test_unit_string_limits_are_honoured(tmp_path, monkeypatch):
    captured = _capture_axes(monkeypatch)
    analysis.plot_full_analysis(
        _archive(tmp_path / "s.npz"), str(tmp_path), f_max="800 kHz", usetex=False, formats=["png"]
    )
    assert "Frequency [kHz]" in captured["ylabels"]
    assert captured["ylim"][0][1] == pytest.approx(800.0)


def test_legacy_archive_limits_are_honoured(tmp_path, monkeypatch):
    path = tmp_path / "s.npz"
    _archive(path)
    with np.load(path) as archive:
        data = dict(archive)
    np.savez(path, **data, f_min_disp_MHz=0.0, f_max_disp_MHz=0.8, k_min_disp=0.0, k_max_disp=2.0)
    captured = _capture_axes(monkeypatch)
    analysis.plot_full_analysis(str(path), str(tmp_path), usetex=False, formats=["png"])
    assert captured["ylim"][0][1] == pytest.approx(800.0)  # kHz
    assert "Wavenumber [rad/mm]" in captured["xlabels"]


def test_seismic_scale_archive_uses_natural_units(tmp_path, monkeypatch):
    """A 15 Hz record over ~100 m is labelled in s, m, Hz and rad/m."""
    t = np.arange(1024) * 1e-3
    x = 10.0 + np.arange(48) * 2.0
    sig = 1e-6 * np.sin(2 * np.pi * 15.0 * t[:, None] - 0.4 * x[None, :])
    path = tmp_path / "seis.npz"
    np.savez(
        path,
        times=t,
        sensor_x=x,
        sensor_data_y=sig,
        sensor_data_x=sig,
        f_center=15.0,
        c_L=400.0,
        c_T=200.0,
        source_x=0.0,
        source_type="tone_burst",
        n_cycles=3,
    )
    captured = _capture_axes(monkeypatch)
    analysis.plot_full_analysis(str(path), str(tmp_path), usetex=False, formats=["png"])
    assert "Time [s]" in captured["xlabels"]
    assert "Offset from source [m]" in captured["ylabels"]
    assert "Frequency [Hz]" in captured["ylabels"]
    assert "Wavenumber [rad/m]" in captured["xlabels"]
    assert captured["ylim"][0][1] == pytest.approx(30.0)  # automatic 2 f0


def test_short_record_rejected(tmp_path):
    with pytest.raises(ValueError, match="32 time samples"):
        analysis.plot_full_analysis(_archive(tmp_path / "s.npz", n_t=16), str(tmp_path))


def test_missing_archive(tmp_path):
    with pytest.raises(FileNotFoundError):
        analysis.plot_full_analysis(str(tmp_path / "nope.npz"))


def test_bandpass_filter_passes_centre_and_rejects_dc():
    fs, f0 = 10e6, 5e5
    t = np.arange(4096) / fs
    signal = np.sin(2 * np.pi * f0 * t)[:, None] + 1.0  # tone + DC offset
    filtered, band = analysis.bandpass_filter(signal, fs, f0)
    assert band is not None and band[0] < f0 < band[1]
    core = filtered[512:-504, 0]  # 3080 samples = 154 whole periods
    assert abs(core.mean()) < 1e-3
    assert np.std(core) == pytest.approx(np.sqrt(0.5), rel=0.02)


def test_bandpass_filter_short_record_is_passthrough():
    sig = np.ones((10, 2))
    out, band = analysis.bandpass_filter(sig, 10e6, 5e5)
    assert band is None and out is sig


def test_quick_overview(tmp_path):
    t = np.arange(200) * 1e-7
    x = 0.01 + np.arange(8) * 1e-3
    data = np.sin(2 * np.pi * 5e5 * t[:, None] - 500 * x[None, :])
    out = analysis.plot_quick_overview(t, x, data, 5e5, 0.005, str(tmp_path / "quick.png"))
    assert os.path.getsize(out) > 0


@pytest.mark.parametrize("usetex", [False, True])
def test_quick_overview_respects_latex_toggle(tmp_path, monkeypatch, usetex):
    monkeypatch.setattr(analysis, "latex_available", lambda: True)
    titles, usetex_flags = _capture_titles(monkeypatch)
    t = np.arange(200) * 1e-7
    x = 0.01 + np.arange(8) * 1e-3
    data = np.sin(2 * np.pi * 5e5 * t[:, None] - 500 * x[None, :])
    analysis.plot_quick_overview(t, x, data, 5e5, 0.005, str(tmp_path / "quick.png"), usetex=usetex)
    assert usetex_flags == [usetex]
    assert titles and all(title.startswith(r"\textbf{") == usetex for title in titles)


def test_quick_overview_tone_burst(tmp_path):
    t = np.arange(400) * 2e-7
    x = 0.01 + np.arange(8) * 1e-3
    data = np.sin(2 * np.pi * 3e5 * t[:, None] - 500 * x[None, :])
    out = analysis.plot_quick_overview(
        t,
        x,
        data,
        3e5,
        0.005,
        str(tmp_path / "quick.png"),
        source_type="tone_burst",
        n_cycles=5,
    )
    assert os.path.getsize(out) > 0


def _legend_texts(monkeypatch):
    texts: list[str] = []

    def fake_save(fig, *args, **kwargs):
        for ax in fig.axes:
            legend = ax.get_legend()
            if legend is not None:
                texts.extend(t.get_text() for t in legend.get_texts())

    monkeypatch.setattr("matplotlib.figure.Figure.savefig", fake_save)
    return texts


@pytest.mark.parametrize(
    "c_l,c_t,fluid",
    [
        (120.0, 40.0, False),  # very soft soil: slow, but a solid (c_T/c_L = 1/3)
        (1500.0, 1.5, True),  # regularized fluid: c_T/c_L = 1e-3
    ],
)
def test_legacy_fluid_detection_is_relative(tmp_path, monkeypatch, c_l, c_t, fluid):
    """Archives without ``is_fluid_top`` classify the top region by c_T/c_L, not by
    an absolute speed, so slow solids keep their c_L/c_T guide lines."""
    t = np.arange(512) * 1e-3
    x = 2.0 + np.arange(32) * 0.5
    sig = 1e-6 * np.sin(2 * np.pi * 15.0 * t[:, None] - 2.0 * x[None, :])
    path = tmp_path / "soft.npz"
    np.savez(
        path, times=t, sensor_x=x, sensor_data_y=sig, sensor_data_x=sig, f_center=15.0,
        c_L=c_l, c_T=c_t, source_x=0.0,
    )  # fmt: skip
    texts = _legend_texts(monkeypatch)
    analysis.plot_full_analysis(str(path), str(tmp_path), usetex=False, formats=["png"])
    joined = " ".join(texts)
    assert ("fluid" in joined) is fluid
    assert ("c_T" in joined) is not fluid


def test_plot_full_analysis_missing_keys_and_readme_metadata(tmp_path, monkeypatch):
    bad = tmp_path / "incomplete.npz"
    np.savez(bad, times=np.arange(32) * 1e-7)
    with pytest.raises(ValueError, match="missing required key"):
        analysis.plot_full_analysis(str(bad), str(tmp_path))

    good = _archive(tmp_path / "good.npz")
    analysis.plot_full_analysis(
        good, str(tmp_path / "low_dpi"), usetex=False, formats=["png"], dpi=72
    )
    readme_no_tex = (tmp_path / "low_dpi" / "full_analysis_README.md").read_text()
    assert "10 pt built-in serif/mathtext" in readme_no_tex
    assert "72 dpi" in readme_no_tex

    monkeypatch.setattr(analysis, "latex_available", lambda: True)
    monkeypatch.setattr("matplotlib.figure.Figure.savefig", lambda *a, **k: None)
    analysis.plot_full_analysis(good, str(tmp_path / "tex"), usetex=True, formats=["png"], dpi=600)
    readme_tex = (tmp_path / "tex" / "full_analysis_README.md").read_text()
    assert "10 pt external LaTeX" in readme_tex
    assert "600 dpi" in readme_tex


def test_dispersion_fft_is_unfiltered_and_baseline_removed(tmp_path, monkeypatch):
    """Dispersion panels preserve energy outside the time-domain bandpass and remove DC."""
    t = np.arange(512) * 5e-8  # fs = 20 MHz, Nyquist = 10 MHz
    x = np.arange(32) * 0.0005  # k_nyq = 6283 rad/m
    f_center = 5e5
    f_high = 2.0e6  # 4 * f_center, outside [f0/5, 3*f0] time-domain bandpass
    k_high = 1500.0
    sig = 10.0 + np.sin(2 * np.pi * f_high * t[:, None] - k_high * x[None, :])
    path = tmp_path / "highband.npz"
    np.savez(
        path,
        times=t,
        sensor_x=x,
        sensor_data_x=sig,
        sensor_data_y=sig,
        f_center=f_center,
        c_L=6000.0,
        c_T=3000.0,
    )
    peak_freqs: list[float] = []

    def capture(fig, *args, **kwargs):
        for ax in fig.axes:
            if "Dispersion" in ax.get_title():
                img = np.asarray(ax.images[0].get_array())
                extent = ax.images[0].get_extent()
                f_idx, _ = np.unravel_index(img.argmax(), img.shape)
                f_axis = np.linspace(extent[2], extent[3], img.shape[0])
                peak_freqs.append(float(f_axis[f_idx]))

    monkeypatch.setattr("matplotlib.figure.Figure.savefig", capture)
    analysis.plot_full_analysis(
        str(path), str(tmp_path), f_max="3 MHz", usetex=False, formats=["png"]
    )
    assert len(peak_freqs) == 2
    # In MHz units, peak must sit at ~2.0 MHz (not DC and not attenuated by the 3*f0 bandpass).
    assert all(f == pytest.approx(2.0, abs=0.1) for f in peak_freqs)


def test_anisotropic_archive_uses_christoffel_arrival_guides_not_kelvin_bounds(
    tmp_path, monkeypatch
):
    """Anisotropic top layers label axial qP/qSV guides instead of Kelvin sizing bounds."""
    import yaml

    t = np.arange(256) * 1e-7
    x = np.arange(16) * 0.001
    sig = np.sin(2 * np.pi * 5e5 * t[:, None] - 1000 * x[None, :])
    cfg = {
        "structure_mode": "1_layer",
        "single_layer": {
            "name": "CFRP",
            "thickness": 0.002,
            "material_model": "anisotropic",
            "rho": 1600.0,
            "C": [150e9, 8e9, 0.0, 20e9, 0.0, 5e9],
        },
    }
    path = tmp_path / "aniso.npz"
    np.savez(
        path,
        times=t,
        sensor_x=x,
        sensor_data_x=sig,
        sensor_data_y=sig,
        f_center=5e5,
        c_L=12000.0,  # inflated Kelvin sizing bound
        c_T=1700.0,
        material_model=np.bytes_(b"anisotropic"),
        simulation_config_yaml=yaml.safe_dump(cfg),
    )
    texts = _legend_texts(monkeypatch)
    analysis.plot_full_analysis(str(path), str(tmp_path), usetex=False, formats=["png"])
    joined = " ".join(texts)
    assert "qP" in joined and "qSV" in joined
    assert "c_L" not in joined and "c_T" not in joined


def test_pressure_archive_infers_observable_and_readme_wording(tmp_path, monkeypatch):
    """Pressure archives without explicit sensor_observable infer pressure and clean README."""
    t = np.arange(64) * 1e-7
    x = np.arange(8) * 0.001
    sig = np.sin(2 * np.pi * 5e5 * t[:, None] - 1000 * x[None, :])
    path = tmp_path / "pressure_only.npz"
    np.savez(
        path,
        times=t,
        sensor_x=x,
        sensor_data_pressure=sig,
        f_center=5e5,
        c_L=1500.0,
        sensor_units=np.bytes_(b"Pa"),
    )
    monkeypatch.setattr("matplotlib.figure.Figure.savefig", lambda *a, **k: None)
    analysis.plot_full_analysis(str(path), str(tmp_path), usetex=False, formats=["png"])
    readme = (tmp_path / "full_analysis_README.md").read_text(encoding="utf-8")
    assert "vertical wavefield" not in readme
    assert "Pressure" in readme or "pressure" in readme

    # Quick overview README writes pressure wording and unfiltered wording on short records.
    analysis.plot_quick_overview(
        t[:10], x, sig[:10], 5e5, 0.0, str(tmp_path / "quick_p.png"), observable="pressure"
    )
    quick_readme = (tmp_path / "quick_p_README.md").read_text(encoding="utf-8")
    assert "Recorded pressure wavefield" in quick_readme
    assert "Unfiltered" in quick_readme


def test_latex_text_escapes_typographic_punctuation_and_subscripts():
    escaped = analysis._latex_text("A₀ – S₀ — 10 Pa·s (50%)")
    assert r"\ensuremath{_{0}}" in escaped
    assert "--" in escaped and "---" in escaped
    assert r"\ensuremath{\cdot}" in escaped
    assert r"\%" in escaped


@pytest.mark.parametrize("gs_name", ["gswin64c", "gswin32c", "mgs"])
def test_latex_available_detects_windows_ghostscript_names(monkeypatch, gs_name):
    import sys

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        analysis.shutil,
        "which",
        lambda tool: f"C:/bin/{tool}.exe" if tool in ("latex", "dvipng", gs_name) else None,
    )
    assert analysis.latex_available() is True

    monkeypatch.setattr(
        analysis.shutil,
        "which",
        lambda tool: f"C:/bin/{tool}.exe" if tool in ("latex", "dvipng") else None,
    )
    assert analysis.latex_available() is False


def test_plot_full_analysis_custom_mesh_uniform_line_without_top_level_c_l(tmp_path):
    """[POST-F003] plot_full_analysis resolves c_L/c_T from archived custom_mesh YAML config."""
    import yaml

    t = np.arange(128) * 1e-7
    x = np.linspace(0.015, 0.035, 8)
    sig = 1e-9 * np.sin(2 * np.pi * 3e5 * t[:, None] - 500.0 * x[None, :])
    cfg = {
        "structure_mode": "custom_mesh",
        "regions": [
            {
                "name": "solid",
                "material_model": "isotropic",
                "rho": 2700.0,
                "E": 70e9,
                "nu": 0.33,
            }
        ],
    }
    arch = tmp_path / "custom_mesh.npz"
    np.savez(
        arch,
        times=t,
        sensor_x=x,
        sensor_data_x=0.3 * sig,
        sensor_data_y=sig,
        f_center=3e5,
        structure_mode="custom_mesh",
        simulation_config_yaml=yaml.safe_dump(cfg),
    )
    out = analysis.plot_full_analysis(str(arch), str(tmp_path / "out"), formats=("png",), dpi=72)
    assert os.path.getsize(out) > 0


def test_plot_quick_overview_transverse_z_observable_label(tmp_path):
    """[POST-F006] plot_quick_overview supports displacement_z transverse labeling without API drift."""
    t = np.arange(200) * 1e-7
    x = 0.01 + np.arange(8) * 1e-3
    data = np.sin(2 * np.pi * 5e5 * t[:, None] - 500 * x[None, :])
    out = analysis.plot_quick_overview(
        t, x, data, 5e5, 0.005, str(tmp_path / "quick_z.png"), observable="displacement_z"
    )
    assert os.path.getsize(out) > 0
    readme = (tmp_path / "quick_z_README.md").read_text(encoding="utf-8")
    assert "Recorded transverse wavefield" in readme


@pytest.mark.ci
def test_poroelastic_bscan_biot_speeds_and_darcy_symbol_and_readme_units(tmp_path, monkeypatch):
    """HIGH-1 & MED-3: Anisotropic poroelastic B-scan plots Biot c_{P1}/c_S/c_{P2} (not c_{qP}),
    uses 'q' symbol for darcy_velocity, and preserves 'm/s' README units even without sensor_units.
    """
    import yaml

    t = np.arange(128) * 1e-7
    x = 0.005 + np.arange(12) * 0.001
    sig = np.sin(2 * np.pi * 2.5e5 * t[:, None] - 500.0 * x[None, :])
    aniso_poro_cfg = {
        "structure_mode": "1_layer",
        "single_layer": {
            "name": "bone_aniso",
            "thickness": 0.008,
            "material_model": "poroelastic",
            "phi": 0.55,
            "alpha": 1.4,
            "k0": 1e-10,
            "rho_s": 2100.0,
            "rho_f": 1000.0,
            "eta": 1e-3,
            "Kf": 2.25e9,
            "K_grain": 32.0e9,
            "C": [22.0e9, 6.0e9, 0.0, 14.0e9, 0.0, 5.0e9],
        },
        "source_x": 0.002,
    }
    arch = tmp_path / "poro_darcy.npz"
    # Intentionally omit sensor_units to verify MED-3 rec.units fallback ('m/s'),
    # and include c_fast_m_s / c_shear_m_s fallbacks.
    np.savez(
        arch,
        times=t,
        sensor_x=x,
        sensor_data_qx=0.4 * sig,
        sensor_data_qy=sig,
        sensor_observable="darcy_velocity",
        f_center=2.5e5,
        c_fast_m_s=4304.0,
        c_shear_m_s=2641.0,
        c_slow_m_s=1459.0,
        has_poroelastic=True,
        simulation_config_yaml=yaml.safe_dump(aniso_poro_cfg),
    )

    legend_labels: list[str] = []
    titles: list[str] = []

    def capture(fig, *args, **kwargs):
        for ax in fig.axes:
            if ax.get_title():
                titles.append(ax.get_title())
            for line in ax.lines:
                lbl = line.get_label()
                if lbl and not lbl.startswith("_"):
                    legend_labels.append(lbl)

    monkeypatch.setattr("matplotlib.figure.Figure.savefig", capture)
    analysis.plot_full_analysis(str(arch), str(tmp_path), usetex=False, formats=["png"])

    assert any("c_{P1}" in lbl for lbl in legend_labels), legend_labels
    assert any("c_S" in lbl or "c_{S}" in lbl for lbl in legend_labels), legend_labels
    assert any("c_{P2}" in lbl for lbl in legend_labels), legend_labels
    assert not any("c_{qP}" in lbl for lbl in legend_labels), legend_labels
    assert any("$q_" in title for title in titles), titles

    readme = (tmp_path / "full_analysis_README.md").read_text(encoding="utf-8")
    assert "units m/s." in readme


def test_quick_overview_invalid_observable_bandpass_guard_and_negative_times(tmp_path, monkeypatch):
    t = np.arange(16) * 1e-6
    x = np.array([0.01, 0.02])
    sig = np.zeros((16, 2))
    with pytest.raises(ValueError, match="Unknown physical observable"):
        analysis.plot_quick_overview(
            t, x, sig, 1e5, 0.0, str(tmp_path / "bad_obs.png"), observable="pressure_z"
        )
    out, band = analysis.bandpass_filter(sig, fs=0.0, f_center=1e5)
    assert band is None and out is sig
    out2, band2 = analysis.bandpass_filter(sig, fs=1e6, f_center=-1e5)
    assert band2 is None and out2 is sig

    # Negative timestamps ending at 0.0 pick ms (from max(|t|)), not s (from t[-1] == 0).
    t_neg = np.linspace(-1e-3, 0.0, 64)
    x_neg = np.arange(8) * 0.001
    wave = np.sin(2 * np.pi * 5000.0 * t_neg[:, None] - 20.0 * x_neg[None, :])
    arch = tmp_path / "neg_t.npz"
    np.savez(
        arch,
        times=t_neg,
        sensor_x=x_neg,
        sensor_data_x=wave,
        sensor_data_y=wave,
        f_center=5000.0,
        c_L=1000.0,
        c_T=500.0,
    )
    captured = _capture_axes(monkeypatch)
    analysis.plot_full_analysis(str(arch), str(tmp_path / "neg_out"), formats=["png"], usetex=False)
    assert "Time [ms]" in captured["xlabels"]


def test_publishing_quick_overview_guards_and_sh0_roundoff_fallback():
    from types import SimpleNamespace

    from wavesimfem._publishing import (
        _can_emit_quick_overview,
        _prefer_z_quick_field,
        archive_fields,
    )

    m_ok = SimpleNamespace(is_unstructured=False, sensor_x=np.linspace(0.0, 1e-5, 6))
    assert _can_emit_quick_overview(m_ok, np.array([0.0, 1e-7]))
    assert not _can_emit_quick_overview(m_ok, np.array([0.0]))
    # Micron-scale non-uniform line (1% jitter) would fail validate_uniform_axis(atol=0).
    m_jitter = SimpleNamespace(
        is_unstructured=False, sensor_x=np.array([0.0, 1.0e-6, 2.02e-6, 3.0e-6])
    )
    assert not _can_emit_quick_overview(m_jitter, np.array([0.0, 1e-7]))
    # Non-uniform or non-finite time axes must also be rejected before plot_quick_overview.
    assert not _can_emit_quick_overview(m_ok, np.array([0.0, 1e-7, 3e-7, 4e-7]))
    assert not _can_emit_quick_overview(m_ok, np.array([0.0, np.nan, 2e-7]))

    # 3D SH0 with 1e-24 roundoff noise in y still switches quick overview to z.
    z_sig = np.ones((8, 4)) * 1e-9
    y_noise = np.ones((8, 4)) * 1e-24
    y_real = np.ones((8, 4)) * 1e-10
    assert _prefer_z_quick_field(y_noise, z_sig)
    assert not _prefer_z_quick_field(y_real, z_sig)

    # fluid_formulation=None on a solid region must serialize as "", not "None".
    region = {
        "name": "al",
        "thickness": 0.002,
        "rho": 2700.0,
        "material_model": "isotropic",
        "E": 70e9,
        "nu": 0.33,
        "role": "Plate",
        "is_fluid": False,
        "fluid_formulation": None,
    }
    dummy_model = SimpleNamespace(
        dim=2,
        is_unstructured=False,
        sensor_x=np.array([0.01, 0.02]),
        sensor_y=0.002,
        load_y=0.002,
        layout=SimpleNamespace(plate_length=0.05),
        cfg={
            "dimension": 2,
            "f_center": 2e5,
            "source_x": 0.0,
            "sensor_offset": 0.01,
            "sensor_pitch": 0.01,
            "source_type": "ricker",
            "disp_f_min": 0.0,
            "disp_f_max": 4e5,
            "disp_k_min": 0.0,
            "disp_k_max": 2000.0,
        },
        summary={
            "structure_mode": "1_layer",
            "plate_layers": [region],
            "all_regions": [region],
            "H_plate": 0.002,
            "rho_plate_top": 2700.0,
            "c_L_plate_top": 6200.0,
            "c_T_plate_top": 3120.0,
            "has_fluid": False,
            "has_bottom_halfspace": False,
            "has_top_halfspace": False,
            "y_min": 0.0,
            "y_max": 0.002,
        },
    )
    fields = archive_fields(dummy_model)
    assert fields["fluid_formulations"].tolist() == [""]


def test_plot_full_analysis_scale_invariance_at_extreme_amplitudes(tmp_path, monkeypatch):
    """plot_full_analysis stays warning-free and picks dominant component at 1e+/-200."""
    import warnings

    t = np.arange(128) * 1e-7
    x = np.arange(16) * 1e-3
    sig = np.sin(2 * np.pi * 5e5 * t[:, None] - 1000.0 * x[None, :])
    zeros = np.zeros_like(sig)

    for tag, scale in (("tiny", 1.0e-200), ("huge", 1.0e200)):
        arch = tmp_path / f"sh0_{tag}.npz"
        np.savez(
            arch,
            times=t,
            sensor_x=x,
            sensor_data_x=zeros,
            sensor_data_y=zeros,
            sensor_data_z=sig * scale,
            f_center=5e5,
            c_L=6000.0,
            c_T=3000.0,
        )
        titles, _ = _capture_titles(monkeypatch)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            analysis.plot_full_analysis(
                str(arch), str(tmp_path / f"out_{tag}"), formats=["png"], usetex=False
            )
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert any("u_3" in title for title in titles)


def test_publish_simulation_result_preserves_sensor_region_for_replay(tmp_path):
    """publish_simulation_result must keep cfg['sensor_region']=None so saved YAML replays cleanly."""
    import time

    from wavesimfem._publishing import MatrixFreeAcousticResult, publish_simulation_result
    from wavesimfem.config import load_config, parse_and_resolve_config
    from wavesimfem.matrix_free import build_matrix_free_model
    from wavesimfem.matrix_free.model_3d import build_matrix_free_model_3d

    # Case 1: 2D duplicate region names [steel, core, steel] with velocity observable (field_layout=True).
    cfg_2d = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"sensing_length": 0.012, "absorb_length": 0.002},
            "structure": {
                "mode": "N_layers",
                "layers": [
                    {
                        "name": "steel",
                        "thickness": 0.002,
                        "material_model": "isotropic",
                        "rho": 7850.0,
                        "E": 200e9,
                        "nu": 0.3,
                    },
                    {
                        "name": "core",
                        "thickness": 0.002,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                    },
                    {
                        "name": "steel",
                        "thickness": 0.002,
                        "material_model": "isotropic",
                        "rho": 5000.0,
                        "E": 100e9,
                        "nu": 0.25,
                    },
                ],
            },
            "mesh": {"degree": 1, "nx": 8, "ny_per_region": [1, 1, 1]},
            "excitation": {"f_center": 200e3},
            "sensors": {"observable": "velocity", "n_sensors": 3, "sensor_offset": 0.002},
            "solver": {"type": "explicit", "CFL": 0.7, "device": "cpu", "duration": 1e-6},
            "output": {"output_dir": str(tmp_path / "dup2d"), "quick_plot": False},
            "postprocess": {"run_postprocess": False},
        }
    )
    model_2d = build_matrix_free_model(cfg_2d)
    assert model_2d.field_layout and cfg_2d["sensor_region"] is None
    res_2d = MatrixFreeAcousticResult(
        times=np.array([0.0, 1e-7]),
        histories={
            "sensor_data_vx": np.zeros((2, len(model_2d.sensor_x))),
            "sensor_data_vy": np.zeros((2, len(model_2d.sensor_x))),
        },
        dt=1e-7,
        n_steps=1,
        setup_seconds=0.01,
        loop_seconds=0.01,
        runtime={"sample_stride": 1, "engine": "matrix_free", "device": "cpu"},
        fluid_energy=np.zeros((2, 2)),
    )
    npz_2d, _ = publish_simulation_result(
        cfg_2d, model_2d, res_2d, str(tmp_path / "dup2d"), time.perf_counter(), "test2d"
    )
    saved_2d = load_config(str(tmp_path / "dup2d" / "simulation_config.yaml"))
    assert saved_2d["sensor_region"] is None
    replayed_2d = parse_and_resolve_config(custom_cfg=saved_2d)
    assert replayed_2d["sensor_region"] is None
    with np.load(npz_2d) as data:
        assert str(data["sensor_region"]) == "steel"

    # Case 2: 3D unique region names with multi-region sensor_points and sensor_region=None.
    cfg_3d = parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.016,
                "absorb_length": 0.002,
                "sensing_width": 0.016,
                "absorb_width": 0.0,
            },
            "structure": {
                "mode": "N_layers",
                "layers": [
                    {
                        "name": "steel_bot",
                        "thickness": 0.004,
                        "material_model": "isotropic",
                        "rho": 7850.0,
                        "E": 200e9,
                        "nu": 0.3,
                    },
                    {
                        "name": "core",
                        "thickness": 0.004,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                    },
                    {
                        "name": "steel_top",
                        "thickness": 0.004,
                        "material_model": "isotropic",
                        "rho": 7850.0,
                        "E": 200e9,
                        "nu": 0.3,
                    },
                ],
            },
            "mesh": {"degree": 1, "nx": 6, "nz": 2, "ny_per_region": [1, 1, 1]},
            "excitation": {"f_center": 200e3},
            "sensors": {
                "observable": "velocity",
                "points": [[0.006, 0.002, 0.008], [0.006, 0.010, 0.008]],
            },
            "solver": {"type": "explicit", "CFL": 0.7, "device": "cpu", "duration": 1e-6},
            "output": {"output_dir": str(tmp_path / "pts3d"), "quick_plot": False},
            "postprocess": {"run_postprocess": False},
        }
    )
    model_3d = build_matrix_free_model_3d(cfg_3d)
    assert model_3d.field_layout and cfg_3d["sensor_region"] is None
    res_3d = MatrixFreeAcousticResult(
        times=np.array([0.0, 1e-7]),
        histories={
            "sensor_data_vx": np.zeros((2, 2)),
            "sensor_data_vy": np.zeros((2, 2)),
            "sensor_data_vz": np.zeros((2, 2)),
        },
        dt=1e-7,
        n_steps=1,
        setup_seconds=0.01,
        loop_seconds=0.01,
        runtime={"sample_stride": 1, "engine": "matrix_free", "device": "cpu"},
        fluid_energy=np.zeros((2, 2)),
    )
    npz_3d, _ = publish_simulation_result(
        cfg_3d, model_3d, res_3d, str(tmp_path / "pts3d"), time.perf_counter(), "test3d"
    )
    saved_3d = load_config(str(tmp_path / "pts3d" / "simulation_config.yaml"))
    assert saved_3d["sensor_region"] is None
    replayed_3d = parse_and_resolve_config(custom_cfg=saved_3d)
    assert replayed_3d["sensor_region"] is None
    with np.load(npz_3d) as data:
        assert str(data["sensor_region"]) == model_3d.sensor_region["name"]
