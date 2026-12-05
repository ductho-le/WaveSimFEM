"""CLI interface and argument handling regression tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from wavesimfem import __version__
from wavesimfem.cli import main

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
CONFIG_01 = CONFIG_DIR / "01_plate_aluminum_lamb.yaml"
EXAMPLES = sorted(CONFIG_DIR.glob("*.yaml"))


def _write_archive(path: Path) -> Path:
    t = np.arange(256) * 1e-7
    x = np.arange(16) * 0.001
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
    return path


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])
    assert exc_info.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_cli_characterisation_existing_archive(tmp_path):
    import json

    archive = _write_archive(tmp_path / "sensor_data.npz")
    config = tmp_path / "analysis.yaml"
    config.write_text(
        "postprocess:\n  wave_characterisation:\n    enabled: true\n"
        "output:\n  figure_formats: [png]\n  usetex: false\n",
        encoding="utf-8",
    )
    main(["-c", str(config), "--postprocess", str(archive), "--output", str(tmp_path)])
    report = json.loads((tmp_path / "characterisation/metrics.json").read_text())
    assert report["options"]["enabled"] is True
    assert len(report["figures"]) == 4


def test_cli_generate_config(tmp_path):
    out_yaml = tmp_path / "custom_template.yaml"
    main(["--generate-config", str(out_yaml)])
    content = out_yaml.read_text(encoding="utf-8")
    for section in ("solver:", "geometry:", "structure:", "device:", "precision:"):
        assert section in content


def test_generated_template_is_valid(tmp_path):
    from wavesimfem.config import parse_and_resolve_config

    out_yaml = tmp_path / "template.yaml"
    main(["--generate-config", str(out_yaml)])
    cfg = parse_and_resolve_config(str(out_yaml))
    assert cfg["device"] == "auto" and cfg["precision"] == "double"


def test_cli_missing_config_exits():
    with pytest.raises(SystemExit) as exc_info:
        main([])
    assert exc_info.value.code == 1


def test_cli_dry_run_requires_config(tmp_path, capsys):
    archive = _write_archive(tmp_path / "sensor_data.npz")
    with pytest.raises(SystemExit) as exc_info:
        main(["--postprocess", str(archive), "--dry-run"])
    assert exc_info.value.code == 2
    assert "--dry-run requires" in capsys.readouterr().err


def test_cli_dry_run(capsys):
    main(["-c", str(CONFIG_01), "--dry-run"])
    out = capsys.readouterr().out
    assert "PREFLIGHT NUMERICAL ESTIMATE" in out
    assert "Dry run complete" in out


@pytest.mark.parametrize("example", EXAMPLES, ids=[p.stem for p in EXAMPLES])
def test_cli_dry_run_every_example(example, capsys):
    main(["-c", str(example), "--dry-run"])
    out = capsys.readouterr().out
    assert "Excitation:" in out and "Dry run complete" in out


def test_cli_quiet_suppresses_info(capsys):
    # Supply the recording window so this checks informational output alone;
    # warnings about automatic higher-mode arrivals must survive quiet mode.
    main(["-c", str(CONFIG_01), "--duration", "1e-4", "--dry-run", "--quiet"])
    assert capsys.readouterr().out == ""


def test_cli_device_and_precision_args(capsys, monkeypatch):
    from wavesimfem import cli

    seen_cfg: dict = {}
    orig_preflight = cli.preflight_estimate

    def capture_preflight(cfg, *args, **kwargs):
        seen_cfg.update(cfg)
        return orig_preflight(cfg, *args, **kwargs)

    monkeypatch.setattr(cli, "preflight_estimate", capture_preflight)
    main(["-c", str(CONFIG_01), "--dry-run", "--device", "cpu", "--precision", "single"])
    assert "Dry run complete" in capsys.readouterr().out
    assert seen_cfg["device"] == "cpu" and seen_cfg["precision"] == "single"


def test_cli_invalid_device_rejected(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["-c", str(CONFIG_01), "--dry-run", "--device", "gpu0"])
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "wavesim: error: invalid configuration" in err and "Invalid device" in err
    assert "Traceback" not in err


def test_cli_verbose_reraises_config_errors():
    with pytest.raises(ValueError, match="Invalid device"):
        main(["-c", str(CONFIG_01), "--dry-run", "--device", "gpu0", "-v"])


def test_cli_missing_config_file_is_clean_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["-c", str(tmp_path / "nope.yaml"), "--dry-run"])
    assert exc_info.value.code == 2
    assert "Configuration file not found" in capsys.readouterr().err


def test_cli_postprocess(tmp_path):
    import json

    archive = _write_archive(tmp_path / "sensor_data.npz")
    out_dir = tmp_path / "postprocessed"
    main(["--postprocess", str(archive), "--output", str(out_dir)])
    assert (out_dir / "full_analysis.png").exists()
    report = json.loads((out_dir / "wave_physics/report.json").read_text())
    assert report["profile"]["provenance"] == "legacy"
    assert not report["profile"]["lamb_applicable"]
    assert (out_dir / "wave_physics/dispersion_and_modes.png").exists()


def test_cli_postprocess_unit_string_limits(tmp_path, monkeypatch):
    from wavesimfem import analysis

    captured_kwargs: dict = {}
    orig_plot = analysis.plot_full_analysis

    def wrapped_plot(*args, **kwargs):
        captured_kwargs.update(kwargs)
        return orig_plot(*args, **kwargs)

    monkeypatch.setattr(analysis, "plot_full_analysis", wrapped_plot)
    archive = _write_archive(tmp_path / "sensor_data.npz")
    out_dir = tmp_path / "limits"
    main(
        [
            "--postprocess",
            str(archive),
            "--output",
            str(out_dir),
            "--f-max",
            "1MHz",
            "--k-max",
            "3 rad/mm",
        ]
    )
    assert (out_dir / "full_analysis.png").exists()
    assert captured_kwargs["f_max"] == pytest.approx(1e6)
    assert captured_kwargs["k_max"] == pytest.approx(3000.0)


def test_cli_postprocess_honors_config_output_dir(tmp_path):
    archive = _write_archive(tmp_path / "sensor_data.npz")
    configured_out = tmp_path / "configured_dir"
    cfg_path = tmp_path / "post_dir.yaml"
    cfg_path.write_text(
        f"output:\n  output_dir: {configured_out}\n  figure_formats: [png]\n  usetex: false\n",
        encoding="utf-8",
    )
    main(["-c", str(cfg_path), "--postprocess", str(archive)])
    assert (configured_out / "full_analysis.png").exists()
    assert not (tmp_path / "full_analysis.png").exists()


def test_cli_bad_limit_unit_is_clean_error(tmp_path, capsys):
    archive = _write_archive(tmp_path / "sensor_data.npz")
    with pytest.raises(SystemExit) as exc_info:
        main(["--postprocess", str(archive), "--f-max", "2 rad/mm"])
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "unknown frequency unit" in err and "Traceback" not in err


def test_cli_postprocess_respects_config_formats(tmp_path):
    archive = _write_archive(tmp_path / "sensor_data.npz")
    cfg_path = tmp_path / "post.yaml"
    cfg_path.write_text("output:\n  figure_formats: [png]\n  usetex: false\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    main(["-c", str(cfg_path), "--postprocess", str(archive), "--output", str(out_dir)])
    assert sorted(p.suffix for p in out_dir.glob("full_analysis.*")) == [".png"]
    assert sorted(p.suffix for p in out_dir.glob("wave_physics/dispersion_and_modes.*")) == [".png"]


def test_cli_structure_report_can_be_disabled(tmp_path):
    archive = _write_archive(tmp_path / "sensor_data.npz")
    config = tmp_path / "post.yaml"
    config.write_text(
        "postprocess:\n  structure_analysis: false\n"
        "output:\n  figure_formats: [png]\n  usetex: false\n",
        encoding="utf-8",
    )
    destination = tmp_path / "out"
    main(["-c", str(config), "--postprocess", str(archive), "--output", str(destination)])
    assert (destination / "full_analysis.png").exists()
    assert not (destination / "wave_physics").exists()


def test_cli_postprocess_missing_file(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--postprocess", str(tmp_path / "missing.npz")])
    assert exc_info.value.code == 2
    assert "sensor data file not found" in capsys.readouterr().err


def test_cli_frequency_overrides_dry_run(capsys):
    # Verify that overriding max_frequency below YAML min_frequency cleanly adapts
    main(["-c", str(CONFIG_01), "--max-frequency", "500000", "--dry-run"])
    out = capsys.readouterr().out
    assert "Dry run complete" in out
    assert "500 kHz" in out or "0.5 MHz" in out or "500.0" in out

    # Verify explicit --min-frequency override using absolute CONFIG_DIR path
    main(
        [
            "-c",
            str(CONFIG_DIR / "03_halfspace_steel_rayleigh.yaml"),
            "--min-frequency",
            "100000",
            "--max-frequency",
            "500000",
            "--dry-run",
        ]
    )
    out = capsys.readouterr().out
    assert "Dry run complete" in out
    assert "500" in out


def test_cli_no_usetex_overrides_config(tmp_path):
    archive = _write_archive(tmp_path / "sensor_data.npz")
    config = tmp_path / "usetex_on.yaml"
    config.write_text("output:\n  figure_formats: [png]\n  usetex: true\n", encoding="utf-8")
    destination = tmp_path / "out"
    main(
        [
            "-c",
            str(config),
            "--postprocess",
            str(archive),
            "--output",
            str(destination),
            "--no-usetex",
        ]
    )
    assert (destination / "full_analysis.png").exists()
    readme = (destination / "full_analysis_README.md").read_text(encoding="utf-8")
    assert "built-in serif/mathtext" in readme


def test_cli_pressure_postprocess_with_omitted_component(tmp_path):
    import json

    t = np.arange(256) * 1e-7
    x = np.arange(16) * 0.001
    sig = np.sin(2 * np.pi * 5e5 * t[:, None] - 1000 * x[None, :])
    archive = tmp_path / "pressure.npz"
    np.savez(
        archive,
        times=t,
        sensor_x=x,
        sensor_data_pressure=sig,
        sensor_observable="pressure",
        sensor_units="Pa",
        f_center=5e5,
        c_L=1500.0,
    )
    config = tmp_path / "pressure_analysis.yaml"
    config.write_text(
        "postprocess:\n  wave_characterisation:\n    enabled: true\n"
        "output:\n  figure_formats: [png]\n  usetex: false\n",
        encoding="utf-8",
    )
    destination = tmp_path / "out"
    main(["-c", str(config), "--postprocess", str(archive), "--output", str(destination)])
    report = json.loads((destination / "characterisation/metrics.json").read_text())
    assert report["options"]["component"] == "pressure"


def test_cli_postprocess_missing_required_key_exits_cleanly(tmp_path, capsys):
    bad = tmp_path / "bad.npz"
    np.savez(bad, times=np.arange(32) * 1e-7)
    with pytest.raises(SystemExit) as exc_info:
        main(["--postprocess", str(bad)])
    assert exc_info.value.code == 2
    assert "missing required key" in capsys.readouterr().err


def test_cli_rejects_postprocess_with_config_and_dry_run(tmp_path, capsys):
    archive = _write_archive(tmp_path / "sensor_data.npz")
    config = tmp_path / "post.yaml"
    config.write_text("mesh:\n  max_frequency: '20 MHz'\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc_info:
        main(["-c", str(config), "--postprocess", str(archive), "--dry-run"])
    assert exc_info.value.code == 2
    assert "--postprocess and --dry-run cannot be used together" in capsys.readouterr().err


def test_cli_device_unavailable_exits_with_code_3(monkeypatch, capsys):
    from wavesimfem import cli, device

    def _fail_run(*_args, **_kwargs):
        raise device.DeviceUnavailableError("CUDA device not available")

    monkeypatch.setattr(cli, "run_simulation", _fail_run, raising=False)
    with pytest.raises(SystemExit) as exc_info:
        main(["-c", str(CONFIG_01), "--device", "cuda"])
    assert exc_info.value.code == cli.EXIT_DEVICE_UNAVAILABLE
    err = capsys.readouterr().err
    assert "CUDA device not available" in err and "Traceback" not in err


def test_cli_restores_verbosity_across_programmatic_calls():
    from wavesimfem.reporting import logger

    before = logger.level
    main(["-c", str(CONFIG_01), "--dry-run", "--quiet"])
    assert logger.level == before
    main(["-c", str(CONFIG_01), "--dry-run", "--verbose"])
    assert logger.level == before


def test_launcher_prints_guidance_for_missing_fem_module(monkeypatch, capsys):
    from wavesimfem import _launcher

    def _raise_missing(_argv=None):
        err = ModuleNotFoundError("No module named 'basix'")
        err.name = "basix"
        raise err

    monkeypatch.setattr("wavesimfem.cli.main", _raise_missing)
    with pytest.raises(SystemExit) as exc_info:
        _launcher.main()
    assert exc_info.value.code == 1
    assert "conda-forge" in capsys.readouterr().err


def test_cli_get_comm_detects_multinode_one_rank_per_node(monkeypatch):
    import sys
    import types

    from wavesimfem import cli

    fake_comm = types.SimpleNamespace(rank=1, size=2)
    fake_mpi = types.SimpleNamespace(MPI=types.SimpleNamespace(COMM_WORLD=fake_comm))
    monkeypatch.setitem(sys.modules, "mpi4py", fake_mpi)
    monkeypatch.setenv("OMPI_COMM_WORLD_LOCAL_SIZE", "1")
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "2")
    assert cli._get_comm() is fake_comm


def test_cli_refreshes_rank_after_runner_suppresses_postprocess_on_nonzero_rank(
    tmp_path, monkeypatch
):
    import types

    from wavesimfem import analysis, cli

    called = {"post": False}
    state = {"comm": cli._SERIAL_COMM}

    def fake_get_comm():
        return state["comm"]

    def fake_run_simulation(_args=None, *, cfg):
        # Simulate an unrecognized MPI launcher whose mpi4py is imported inside the runner.
        state["comm"] = types.SimpleNamespace(rank=1, size=2, Barrier=lambda: None)
        return str(tmp_path / "sensor_data.npz"), str(tmp_path)

    monkeypatch.setattr(cli, "_get_comm", fake_get_comm)
    monkeypatch.setattr(cli, "run_simulation", fake_run_simulation, raising=False)
    monkeypatch.setattr(
        analysis,
        "plot_full_analysis",
        lambda *_a, **_k: called.__setitem__("post", True),
    )
    main(["-c", str(CONFIG_01), "--output", str(tmp_path)])
    assert not called["post"]
