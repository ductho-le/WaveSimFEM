"""CLI interface and argument handling regression tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from wavesimfem import __version__
from wavesimfem.cli import main

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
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


@pytest.mark.parametrize("flag_value", ["certified", "lanczos"])
def test_cli_step_bound_accepts_certified_and_legacy_alias(flag_value, capsys, monkeypatch):
    from wavesimfem import cli

    seen_cfg: dict = {}
    orig_preflight = cli.preflight_estimate

    def capture_preflight(cfg, *args, **kwargs):
        seen_cfg.update(cfg)
        return orig_preflight(cfg, *args, **kwargs)

    monkeypatch.setattr(cli, "preflight_estimate", capture_preflight)
    main(["-c", str(CONFIG_01), "--dry-run", "--device", "cpu", "--step-bound", flag_value])
    assert "Dry run complete" in capsys.readouterr().out
    assert seen_cfg["step_bound"] == "certified"


def test_cli_step_bound_rejects_unknown(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["-c", str(CONFIG_01), "--dry-run", "--step-bound", "arnoldi"])
    assert exc_info.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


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


def test_cli_write_vtk_and_engine_flags():
    from wavesimfem import cli

    parser = cli.build_parser()
    ns = parser.parse_args(
        ["-c", str(CONFIG_01), "--engine", "matrix-free", "--write-vtk", "--no-postprocess"]
    )
    assert ns.engine == "matrix_free"
    assert ns.write_vtk is True

    ns_legacy = parser.parse_args(["-c", str(CONFIG_01), "--write-vtx"])
    assert ns_legacy.write_vtx is True
    assert ns_legacy.write_vtk is None

    from wavesimfem.config import parse_and_resolve_config

    with pytest.warns(DeprecationWarning, match="write_vtx"):
        resolved = parse_and_resolve_config(args=ns_legacy)
    assert resolved["write_vtk"] is True


def test_cli_non_finite_state_error_exits_cleanly(monkeypatch, capsys):
    from wavesimfem import cli
    from wavesimfem.errors import NonFiniteStateError

    def _fail_nan(**_kwargs):
        raise NonFiniteStateError("Non-finite state at step 3/10")

    monkeypatch.setattr(cli, "run_simulation", _fail_nan, raising=False)
    with pytest.raises(SystemExit) as exc_info:
        main(["-c", str(CONFIG_01)])
    assert exc_info.value.code == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "Non-finite state at step 3/10" in err and "Traceback" not in err


def test_cli_solver_flag_normalizes_case_and_mpi_rejects_csr(tmp_path, capsys):
    from wavesimfem import cli

    parser = cli.build_parser()
    ns = parser.parse_args(["-c", str(CONFIG_01), "--solver", "EXPLICIT"])
    assert ns.solver == "explicit"

    cfg_3d = Path(__file__).resolve().parents[2] / "configs" / "11_plate_3d_aluminum_lamb_sh.yaml"
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "-c",
                str(cfg_3d),
                "--mpi",
                "--engine",
                "csr",
                "--step-bound",
                "gershgorin",
                "--dry-run",
            ]
        )
    assert exc_info.value.code == cli.EXIT_USAGE
    assert "not 'csr'" in capsys.readouterr().err


def test_print_structure_table_custom_mesh_no_truncation_and_scoped_verbosity(capsys):
    from wavesimfem.reporting import _scoped_verbosity, logger, print_structure_table

    summary = {
        "structure_mode": "custom_mesh",
        "dimension": 2,
        "c_L_min": 6100.0,
        "c_L_max": 6100.0,
        "c_T_min": 3100.0,
        "c_T_max": 3100.0,
        "all_regions": [
            {
                "name": "plate",
                "thickness": 0.0,
                "material_model": "isotropic",
                "rho": 2700.0,
                "c_L": 6100.0,
                "c_T": 3100.0,
                "role": "Custom Region",
                "is_fluid": False,
                "is_acoustic": False,
                "is_legacy_fluid": False,
            }
        ],
        "plate_layers": [],
    }
    before = logger.level
    with _scoped_verbosity("INFO"):
        print_structure_table(summary, rank=0)
    out = capsys.readouterr().out
    assert "Custom Region" in out
    assert "Custom Regio " not in out
    assert "│ — " in out
    assert logger.level == before

    # Even when global verbosity was silenced to ERROR, default CLI / scoped INFO still logs & restores
    from wavesimfem.reporting import set_verbosity

    set_verbosity("ERROR")
    try:
        with _scoped_verbosity("INFO"):
            print_structure_table(summary, rank=0)
        assert "Custom Region" in capsys.readouterr().out
        assert logger.level == 40  # logging.ERROR restored
    finally:
        set_verbosity(before)
