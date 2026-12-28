"""Repository tools, packaging guards, and cross-module edge-case regressions."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]

_spec = importlib.util.spec_from_file_location("clean_junk", REPO / "tools" / "clean_junk.py")
clean_junk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(clean_junk)

JUNK = [
    "__pycache__/x.cpython-311.pyc",
    "src/wavesimfem/__pycache__/cli.cpython-311.pyc",
    "stray.pyc",
    ".pytest_cache/v/cache/nodeids",
    "tests/.ruff_cache/0.16.9/abc",
    ".mypy_cache/3.11/x.json",
    "notebooks/.ipynb_checkpoints/a-checkpoint.ipynb",
    "htmlcov/index.html",
    "src/wavesimfem.egg-info/PKG-INFO",
    "build/lib/x.py",
    "dist/wavesimfem-0.3.0.tar.gz",
    ".DS_Store",
    "configs/.DS_Store",
    "configs/._01_plate_aluminum_lamb.yaml",
    "Thumbs.db",
    "src/.cli.py.swp",
    "README.md~",
    ".coverage",
    ".coverage.host.1234",
    "coverage.xml",
]
KEEP = [
    "src/wavesimfem/cli.py",
    "configs/01_plate_aluminum_lamb.yaml",
    "README.md",
    "tools/clean_junk.py",
    "results_case01/sensor_data.npz",
    "results_case01/__pycache__/keep.pyc",  # results are never touched
    "nested/results_case02/sensor_data.npz",  # nested results_* are protected
    "manuscript/code/__pycache__/keep.pyc",  # manuscript subtree is protected
    "env.bak/lib/keep.pyc",  # backup envs are protected
    "venv.bak/lib/keep.pyc",
    ".dev/scratch/.DS_Store",  # protected scratch area
    ".venv/lib/x.pyc",  # virtual environments are never touched
    ".pixi/envs/default/lib/x.pyc",  # Pixi environments are never touched
    "src/build/keep.txt",  # build/ is junk only at the repository root
]


def _hooks() -> list[dict]:
    config = yaml.safe_load((REPO / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    return [hook for repo in config["repos"] for hook in repo["hooks"]]


def _forbid_regex() -> re.Pattern[str]:
    (hook,) = [hook for hook in _hooks() if hook["id"] == "forbid-junk"]
    return re.compile(hook["files"])


def test_hook_order_guard_first_cleaner_last():
    hooks = _hooks()
    ids = [hook["id"] for hook in hooks]
    assert ids[0] == "forbid-junk"
    assert ids[-1] == "clean-junk"  # must run after hooks that create caches (e.g. ruff)
    assert hooks[-1].get("stages") == ["manual"]


def _make_tree(root: Path, paths: list[str]) -> None:
    for rel in paths:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")


@pytest.mark.parametrize("path", JUNK)
def test_forbid_junk_regex_blocks_junk(path):
    assert _forbid_regex().search(path)


@pytest.mark.parametrize(
    "path", ["src/wavesimfem/cli.py", "configs/README.md", "tools/clean_junk.py", "LICENSE"]
)
def test_forbid_junk_regex_allows_sources(path):
    assert not _forbid_regex().search(path)


def test_cleaner_refuses_non_git_root_without_opt_in(tmp_path, capsys):
    _make_tree(tmp_path, JUNK + KEEP)
    assert clean_junk.main(["--root", str(tmp_path)]) == 1
    assert "--allow-non-git" in capsys.readouterr().err
    for rel in JUNK + KEEP:
        assert (tmp_path / rel).exists(), rel


def test_cleaner_removes_junk_and_keeps_everything_else(tmp_path, capsys):
    _make_tree(tmp_path, JUNK + KEEP)
    assert clean_junk.main(["--root", str(tmp_path), "--allow-non-git"]) == 0
    assert "clean-junk: Removed" in capsys.readouterr().out
    for rel in JUNK:
        assert not (tmp_path / rel).exists(), rel
    for rel in KEEP:
        assert (tmp_path / rel).exists(), rel
    assert not (tmp_path / "src" / "wavesimfem" / "__pycache__").exists()


def test_cleaner_dry_run_deletes_nothing(tmp_path, capsys):
    _make_tree(tmp_path, JUNK)
    assert clean_junk.main(["--root", str(tmp_path), "--allow-non-git", "--dry-run"]) == 0
    assert "Would remove" in capsys.readouterr().out
    for rel in JUNK:
        assert (tmp_path / rel).exists(), rel


def test_cleaner_never_deletes_tracked_files(tmp_path):
    _make_tree(tmp_path, ["tracked/__pycache__/vendored.pyc", "tracked/__pycache__/stray.pyc"])
    found = {
        p.relative_to(tmp_path).as_posix()
        for p in clean_junk.find_junk(tmp_path, frozenset({"tracked/__pycache__/vendored.pyc"}))
    }
    assert found == {"tracked/__pycache__/stray.pyc"}


def test_cleaner_reports_clean_tree(tmp_path, capsys):
    _make_tree(tmp_path, KEEP)
    assert clean_junk.main(["--root", str(tmp_path), "--allow-non-git"]) == 0
    assert "working tree is clean" in capsys.readouterr().out


def test_units_reject_numpy_boolean():
    import numpy as np

    from wavesimfem import units

    with pytest.raises(ValueError, match="got a boolean"):
        units.parse_quantity(np.bool_(True), "frequency")


def test_sources_reject_invalid_frequency_and_cycles():
    from wavesimfem import sources

    with pytest.raises(ValueError, match="f0 must be finite"):
        sources.ricker(0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="n_cycles must be >= 1"):
        sources.source_signal(0.0, "tone_burst", 1e6, n_cycles=0)
    with pytest.raises(ValueError, match="n_cycles must be >= 1"):
        sources.source_signal(0.0, "tone_burst", 1e6, n_cycles=True)


def test_device_canonicalizes_leading_zeros():
    from wavesimfem import device

    assert device.normalize_device_request("cuda:00") == "cuda:0"


def test_launcher_cap_blas_threads_respects_existing_env():
    from wavesimfem import _launcher

    env = {"OMP_NUM_THREADS": "4"}
    _launcher.cap_blas_threads(env, max_threads=2)
    assert env["OMP_NUM_THREADS"] == "4"
    assert env["OPENBLAS_NUM_THREADS"] == "2"
    assert "BLIS_NUM_THREADS" in env


def test_history_store_creates_missing_directory(tmp_path):
    import numpy as np

    from wavesimfem import storage

    disk_dir = tmp_path / "nested" / "scratch"
    with storage.HistoryStore("disk", directory=disk_dir) as store:
        arr = store.zeros((4, 2), np.float64)
        arr[0] = 1.0
        assert storage.all_finite_history(np.ones(4))
    assert store._scratch is None


def test_config_wraps_invalid_toml(tmp_path):
    from wavesimfem import config

    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text("[solver\ntype = 1", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid TOML"):
        config.load_config(str(bad_toml))


def test_auto_sensors_fit_without_lateral_sponge():
    from wavesimfem import config

    cfg = config.parse_and_resolve_config(
        custom_cfg={
            "sensing_length": 0.025,
            "absorb_length": 0.0,
            "single_layer": {
                "name": "Water",
                "thickness": 2e-3,
                "material_model": "fluid",
                "rho": 1000.0,
                "c": 1500.0,
            },
            "source_kind": "acoustic_normal_acceleration",
            "source_boundary": "top",
            "source_amplitude": 1e5,
            "f_center": 250e3,
            "nx": 50,
            "ny_per_region": [4],
            "CFL": 0.7,
        }
    )
    assert (
        cfg["source_x"] + cfg["sensor_offset"] + (cfg["n_sensors"] - 1) * cfg["sensor_pitch"]
        <= 0.025
    )


def test_cli_rejects_conflicting_postprocess_flags():
    from wavesimfem import cli

    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--postprocess", "a.npz", "--no-postprocess"])
    assert exc_info.value.code == cli.EXIT_USAGE


def test_characterisation_rejects_boolean_time_window():
    from wavesimfem.characterisation import validate_options

    with pytest.raises(ValueError, match="got a boolean"):
        validate_options({"time_window": [True, 1.0]})


def test_characterisation_rejects_motion_component_for_pressure(tmp_path):
    import numpy as np

    from wavesimfem.characterisation import write_characterisation

    pressure_npz = tmp_path / "pressure.npz"
    np.savez(
        pressure_npz,
        times=np.linspace(0.0, 31e-6, 32),
        sensor_x=np.linspace(0.0, 3e-3, 4),
        sensor_data_pressure=np.zeros((32, 4)),
        sensor_observable="pressure",
        sensor_units="Pa",
    )
    with pytest.raises(ValueError, match="Pressure archives"):
        write_characterisation(pressure_npz, tmp_path / "char_out", options={"component": "x"})


def test_legacy_regions_identify_fluid_and_rayleigh_speed():
    from wavesimfem.structure_analysis import _legacy_regions

    fluid_regs = _legacy_regions({"c_L": 1500.0, "c_T": 0.1, "plate_thickness": 2e-3}, "1_layer")
    assert fluid_regs[0]["material_model"] == "fluid"
    hs_regs = _legacy_regions(
        {"material_model": "isotropic", "c_L": 6000.0, "c_T": 3100.0, "total_depth": 5e-3},
        "halfspace",
    )
    assert hs_regs[0]["c_R_m_s"] is not None and hs_regs[0]["c_R_m_s"] > 0


def test_phase_velocity_recovers_single_traveling_wave():
    import numpy as np

    from wavesimfem.wave_spectra import phase_velocity_spectrum

    t = np.linspace(0.0, 40e-6, 256)
    x = np.linspace(0.0, 40e-3, 81)
    wave = np.cos(2 * np.pi * 200e3 * (t[:, None] - x[None, :] / 2500.0))
    spec = phase_velocity_spectrum(t, x, wave, np.linspace(1500.0, 3500.0, 81))
    idx = int(np.argmin(np.abs(spec["frequencies"] - 200e3)))
    assert spec["ridge_velocity"][idx] == pytest.approx(2500.0, rel=0.05)


def test_benchmark_rejects_reserved_override():
    import argparse

    bench_spec = importlib.util.spec_from_file_location(
        "benchmark", REPO / "tools" / "benchmark.py"
    )
    benchmark = importlib.util.module_from_spec(bench_spec)
    bench_spec.loader.exec_module(benchmark)

    with pytest.raises(argparse.ArgumentTypeError, match="managed by the benchmark harness"):
        benchmark.parse_override("output_dir=foo")


def test_compare_resolution_extracts_pressure_history(tmp_path):
    import numpy as np

    comp_spec = importlib.util.spec_from_file_location(
        "compare_resolution", REPO / "tools" / "compare_resolution.py"
    )
    compare_resolution = importlib.util.module_from_spec(comp_spec)
    comp_spec.loader.exec_module(compare_resolution)

    p_archive = tmp_path / "p.npz"
    np.savez(
        p_archive,
        times=np.linspace(0.0, 1e-5, 16),
        sensor_x=np.linspace(0.0, 1e-2, 4),
        sensor_data_pressure=np.ones((16, 4)),
        sensor_observable="pressure",
    )
    with np.load(p_archive, allow_pickle=False) as data:
        extracted = compare_resolution._extract_history(data)
    assert extracted.shape == (16, 4, 1)


@pytest.mark.parametrize("config_name", ["07_fluid_acoustic.yaml", "08_fluid_solid_acoustic.yaml"])
def test_structure_preview_creates_pressure_archive(tmp_path, monkeypatch, config_name):
    import sys

    import numpy as np

    prev_spec = importlib.util.spec_from_file_location(
        "preview_structure_reports", REPO / "tools" / "preview_structure_reports.py"
    )
    preview_structure_reports = importlib.util.module_from_spec(prev_spec)
    monkeypatch.setitem(sys.modules, prev_spec.name, preview_structure_reports)
    prev_spec.loader.exec_module(preview_structure_reports)
    archive_path, _ = preview_structure_reports.create_synthetic_archive(
        REPO / "configs" / config_name, tmp_path / config_name[:2]
    )
    with np.load(archive_path, allow_pickle=False) as data:
        assert "sensor_data_pressure" in data.files
        assert int(data["schema_version"]) == 2
        saved_cfg = yaml.safe_load(str(data["simulation_config_yaml"]))
        assert "sensor_sample_rate" in saved_cfg and "sample_rate" not in saved_cfg
        from wavesimfem.config import parse_and_resolve_config

        resolved = parse_and_resolve_config(custom_cfg=saved_cfg, validate_simulation=False)
        assert resolved["sensor_sample_rate"] > 0


def test_benchmark_write_report_uses_atomic_json(tmp_path):
    import json

    bench_spec = importlib.util.spec_from_file_location(
        "benchmark", REPO / "tools" / "benchmark.py"
    )
    benchmark = importlib.util.module_from_spec(bench_spec)
    bench_spec.loader.exec_module(benchmark)

    out = tmp_path / "benchmark.json"
    benchmark.write_report(out, {"b": 2, "a": 1})
    assert json.loads(out.read_text(encoding="utf-8")) == {"a": 1, "b": 2}


def test_units_roundtrip_rad_per_um():
    from wavesimfem import units

    assert units.parse_quantity("2 rad/μm", "wavenumber") == pytest.approx(2e6)
    assert units.parse_quantity("2 rad/um", "wavenumber") == pytest.approx(2e6)


def test_sources_reject_boolean_f0_and_nonfinite_t0():
    from wavesimfem import sources

    with pytest.raises(ValueError, match="f0 must be finite"):
        sources.ricker(0.0, True, 0.0)
    with pytest.raises(ValueError, match="t0 must be finite"):
        sources.ricker(0.0, 1e6, float("nan"))


def test_storage_post_close_raises_and_0d_finite_check(tmp_path):
    import numpy as np

    from wavesimfem import storage

    store = storage.HistoryStore("disk", directory=tmp_path)
    store.close()
    with pytest.raises(RuntimeError, match="closed HistoryStore"):
        store.zeros((2, 2))
    assert storage.all_finite_history(np.array(1.0)) is True
    assert storage.all_finite_history(np.array(np.nan)) is False


def test_materials_non_mapping_halfspace_and_zero_sponge_bounds():
    from wavesimfem import config, materials

    with pytest.raises(ValueError, match="mapping"):
        materials.normalize_structure(mode="halfspace", halfspace_input="invalid")
    with pytest.raises(ValueError, match="mapping"):
        materials.normalize_structure(
            mode="plate_on_halfspace",
            single_layer_input={"thickness": 1e-3, "rho": 2700.0, "E": 70e9, "nu": 0.33},
            bottom_hs_input=[1, 2, 3],
        )

    cfg_zero_sponge = config.parse_and_resolve_config(
        custom_cfg={
            "sensing_length": 0.02,
            "absorb_length": 0.0,
            "absorb_alpha": 1e7,
            "absorb_beta": 1e-8,
            "structure_mode": "1_layer",
            "single_layer": {
                "name": "Water",
                "thickness": 0.002,
                "material_model": "fluid",
                "rho": 1000.0,
                "c": 1500.0,
            },
            "source_kind": "acoustic_normal_acceleration",
            "source_amplitude": 1.0,
            "nx": 20,
            "ny_per_region": [2],
            "f_center": 5e5,
            "CFL": 0.8,
        }
    )
    summary = materials.structure_from_config(cfg_zero_sponge)
    layout = materials.compute_mesh_layout(cfg_zero_sponge, summary)
    _, b_c = materials.element_operator_bounds(cfg_zero_sponge, summary, layout)
    assert b_c == 0.0


def test_config_rejects_disp_k_min_above_nyquist():
    from wavesimfem import config

    with pytest.raises(ValueError, match="Nyquist"):
        config.parse_and_resolve_config(
            custom_cfg={
                "sensing_length": 0.05,
                "absorb_length": 0.01,
                "structure_mode": "1_layer",
                "single_layer": {"thickness": 0.002, "rho": 2700.0, "E": 70e9, "nu": 0.33},
                "nx": 50,
                "ny_per_region": [2],
                "f_center": 5e5,
                "CFL": 0.8,
                "sensor_pitch": 1e-3,  # k_nyquist = pi / 1e-3 ≈ 3141.6 rad/m
                "disp_k_min": 4000.0,
                "run_postprocess": True,
            }
        )


def test_device_summary_and_cupy_no_gpu_hint(monkeypatch):
    from wavesimfem import device

    info = device.DeviceInfo(
        backend="cupy",
        device="cuda:0",
        name="Test GPU",
        compute_capability=None,
        total_memory_bytes=16 * 1024**3,
    )
    assert "SM" not in info.summary()
    monkeypatch.setattr(device, "detect_available_devices", lambda: [device.CPU_DEVICE])
    monkeypatch.setattr(device.importlib.util, "find_spec", lambda name: object())
    with pytest.raises(
        device.DeviceUnavailableError, match="no compatible CUDA GPU/driver was detected"
    ):
        device.select_device("cuda")


def test_reporting_uses_reference_wavelength_for_anisotropic_halfspace(capsys):
    from wavesimfem import config, materials, reporting

    cfg = config.parse_and_resolve_config(
        custom_cfg={
            "sensing_length": 0.05,
            "absorb_length": 0.01,
            "structure_mode": "halfspace",
            "halfspace": {
                "name": "AnisoRock",
                "thickness": 0.02,
                "absorb_depth": 0.005,
                "material_model": "anisotropic",
                "rho": 2500.0,
                "C": [80e9, 20e9, 0.0, 60e9, 0.0, 15e9],
            },
            "nx": 40,
            "ny_per_region": [8],
            "f_center": 2e5,
            "CFL": 0.8,
        }
    )
    reporting.print_structure_table(materials.structure_from_config(cfg), f0=cfg["f_center"])
    out = capsys.readouterr().out
    assert "Reference wavelength" in out
    assert "Rayleigh wavelength" not in out


def test_preview_postprocessing_generates_png(tmp_path, monkeypatch):
    import sys

    preview_spec = importlib.util.spec_from_file_location(
        "preview_postprocessing", REPO / "tools" / "preview_postprocessing.py"
    )
    preview = importlib.util.module_from_spec(preview_spec)
    preview_spec.loader.exec_module(preview)

    out_dir = tmp_path / "preview"
    monkeypatch.setattr(sys, "argv", ["preview_postprocessing.py", "--output", str(out_dir)])
    preview.main()
    assert (out_dir / "quick_overview.png").is_file()
    assert (out_dir / "full_analysis.png").is_file()
    assert (out_dir / "lamb_modes" / "modal_resolution.png").is_file()


def test_cleaner_preserves_nested_build_when_root_is_subdirectory(tmp_path, monkeypatch):
    sub = tmp_path / "src"
    _make_tree(tmp_path, ["src/build/keep.txt", "src/__pycache__/a.pyc"])
    monkeypatch.setattr(clean_junk, "repository_root", lambda _p: tmp_path.resolve())
    monkeypatch.setattr(clean_junk, "tracked_paths", lambda _p: frozenset())
    assert clean_junk.main(["--root", str(sub), "-q"]) == 0
    assert (sub / "build" / "keep.txt").is_file()
    assert not (sub / "__pycache__").exists()


def test_benchmark_matrix_free_windowed_speedups_l2_and_external_baseline(tmp_path, monkeypatch):
    import json
    import sys

    import numpy as np

    bm_spec = importlib.util.spec_from_file_location(
        "benchmark_matrix_free", REPO / "tools" / "benchmark_matrix_free.py"
    )
    bm = importlib.util.module_from_spec(bm_spec)
    monkeypatch.setitem(sys.modules, bm_spec.name, bm)
    bm_spec.loader.exec_module(bm)

    # 1. Zero-norm reference raises ValueError instead of silently returning 0.0
    with pytest.raises(ValueError, match="zero norm"):
        bm._relative_l2(np.ones(4), np.zeros(4))

    # 2. Windowed CPU run never produces bogus 100x wall/loop speedups against full GPU window
    data = {
        "metadata": {"gpu_name": "Test GPU"},
        "records": [
            {
                "case": "01_alum_144k",
                "mode": "csr_gpu_fp64",
                "window_duration": 100e-6,
                "warm": {
                    "ndofs": 144000,
                    "n_steps": 10000,
                    "dt": 1e-8,
                    "setup_s": 1.0,
                    "loop_s": 10.0,
                    "wall_s": 11.0,
                    "ms_per_step": 1.0,
                    "steps_per_s": 1000.0,
                    "pool_vram_mb": 200.0,
                    "dev_vram_mb": 200.0,
                },
            },
            {
                "case": "01_alum_144k",
                "mode": "csr_cpu_fp64",
                "window_duration": 1e-6,
                "warm": {
                    "ndofs": 144000,
                    "n_steps": 100,
                    "dt": 1e-8,
                    "setup_s": 1.0,
                    "loop_s": 2.0,
                    "wall_s": 3.0,
                    "ms_per_step": 20.0,
                    "steps_per_s": 50.0,
                    "pool_vram_mb": 0.0,
                    "dev_vram_mb": 0.0,
                },
            },
        ],
    }
    rows = {r["mode"]: r for r in bm.build_summary_rows(data)}
    assert rows["csr_cpu_fp64"]["wall_speedup_vs_csr64"] is None
    assert rows["csr_cpu_fp64"]["loop_speedup_vs_cpu64"] == pytest.approx(1.0)
    assert rows["csr_gpu_fp64"]["loop_speedup_vs_cpu64"] == pytest.approx(20.0)

    # Legacy records without a window still contain a duration in dt * n_steps.
    short = {"warm": data["records"][1]["warm"]}
    long = {"warm": data["records"][0]["warm"]}
    assert not bm._same_window(short, long)
    assert bm._same_window(short, data["records"][1])
    assert not bm._same_window({}, {})
    samples = np.arange(3.0)
    with pytest.raises(ValueError, match="sampled interval"):
        bm._resample_to_ref(samples, samples[:, None] ** 2, np.arange(4.0))

    # 3. --plot-only merges --external-baseline cleanly
    res_json = tmp_path / "res.json"
    ext_json = tmp_path / "ext.json"
    res_json.write_text(
        json.dumps({"metadata": {"gpu_name": "Test"}, "records": [data["records"][0]]}),
        encoding="utf-8",
    )
    ext_json.write_text(json.dumps({"records": [data["records"][1]]}), encoding="utf-8")
    out_dir = tmp_path / "bm_out"
    assert (
        bm.main(
            [
                "--plot-only",
                str(res_json),
                "--external-baseline",
                str(ext_json),
                "--output",
                str(out_dir),
                "--formats",
                "png",
            ]
        )
        == 0
    )
    assert "csr_cpu_fp64" in (out_dir / "benchmark_summary.csv").read_text(encoding="utf-8")


def test_core_audit_regressions_newmark_ricker_exports_storage_dll_and_cli(
    tmp_path, monkeypatch, capsys
):
    import ast
    import os
    import stat
    import sys
    import warnings

    import numpy as np

    import wavesimfem
    from wavesimfem import cli, config, device, sources, storage

    # 1. Exact damped Newmark beta = 0.25*(gamma+0.5)^2 accepted despite IEEE-754 roundoff
    cfg_nm = config.parse_and_resolve_config(
        custom_cfg={
            "solver_type": "implicit",
            "gamma_val": 0.6,
            "beta_val": 0.3025,
            "sensing_length": 0.02,
            "absorb_length": 0.005,
            "structure_mode": "1_layer",
            "single_layer": {"thickness": 0.002, "rho": 2700.0, "E": 70e9, "nu": 0.33},
            "nx": 16,
            "ny_per_region": [2],
            "f_center": 5e5,
        }
    )
    assert cfg_nm["gamma_val"] == pytest.approx(0.6)
    assert cfg_nm["beta_val"] == pytest.approx(0.3025)

    # 2. ricker(np.inf, ...) returns 0.0 with no RuntimeWarning
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert float(sources.ricker(np.inf, 1e6, 1e-6)) == 0.0
        assert np.all(sources.ricker(np.array([-np.inf, np.inf]), 1e6, 1e-6) == 0.0)

    # 3. __init__.py TYPE_CHECKING imports match every symbol in _EXPORTS
    init_src = (REPO / "src" / "wavesimfem" / "__init__.py").read_text(encoding="utf-8")
    tree = ast.parse(init_src)
    tc_names: set[str] = set()
    for node in tree.body:
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "TYPE_CHECKING"
        ):
            for stmt in node.body:
                if isinstance(stmt, ast.ImportFrom):
                    for alias in stmt.names:
                        tc_names.add(alias.asname or alias.name)
    assert set(wavesimfem._EXPORTS).issubset(tc_names)

    # 4. atomic_output never leaks .tmp files on read-only target (Windows raises PermissionError cleanly)
    ro_file = tmp_path / "readonly.txt"
    ro_file.write_text("old", encoding="utf-8")
    os.chmod(ro_file, stat.S_IREAD)
    try:
        if sys.platform == "win32":
            with pytest.raises(PermissionError), storage.atomic_output(ro_file) as fh:
                fh.write("new")
            assert ro_file.read_text(encoding="utf-8") == "old"
        else:
            with storage.atomic_output(ro_file) as fh:
                fh.write("new")
            assert ro_file.read_text(encoding="utf-8") == "new"
        assert not list(tmp_path.glob("*.tmp"))
    finally:
        if ro_file.exists():
            os.chmod(ro_file, stat.S_IREAD | stat.S_IWRITE)

    # 5. ensure_cuda_dll_directories registers nvidia/*/bin dirs on mocked win32
    from types import SimpleNamespace

    fake_site = tmp_path / "site"
    dll_dir = fake_site / "nvidia" / "cuda_nvrtc" / "bin"
    dll_dir.mkdir(parents=True)
    registered: list[str] = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(device, "_CUDA_DLL_DIRS", None)
    monkeypatch.setattr(device, "_CUDA_DLL_DIR_HANDLES", [])
    monkeypatch.setattr(
        device.importlib.util,
        "find_spec",
        lambda name: (
            SimpleNamespace(submodule_search_locations=[str(fake_site / "nvidia")])
            if name == "nvidia"
            else None
        ),
    )
    monkeypatch.setattr(device, "_get_win32_path", lambda: str(dll_dir.resolve()))
    monkeypatch.setattr(
        os,
        "add_dll_directory",
        lambda path: registered.append(path) or object(),
        raising=False,
    )
    device.ensure_cuda_dll_directories()
    assert str(dll_dir.resolve()) in registered

    # 6. CLI --write-vtx emits deprecation warning only once (no double config resolution)
    # and custom_mesh dry-run with usetex=True does not require LaTeX
    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text(
        yaml.safe_dump(
            {
                "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1e-6},
                "structure": {
                    "mode": "custom_mesh",
                    "regions": [{"name": "plate", "rho": 2700.0, "E": 70e9, "nu": 0.33}],
                    "parametric": {
                        "geometry": "plate_with_defect",
                        "length": 0.02,
                        "thickness": 0.004,
                        "h_mesh": 0.003,
                    },
                },
                "mesh": {"source": "parametric_defect", "degree": 1},
                "excitation": {"f_center": 250e3},
                "sensors": {"observable": "displacement", "points": [[0.01, 0.002]]},
                "postprocess": {"run_postprocess": True},
                "output": {"usetex": True, "quick_plot": False},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("wavesimfem.analysis.latex_available", lambda: False)
    cli.main(["-c", str(custom_yaml), "--write-vtx", "--dry-run"])
    out_text = capsys.readouterr().out
    assert out_text.count("deprecated") == 1


@pytest.mark.ci
def test_manifest_in_includes_all_test_fixtures_and_goldens() -> None:
    """REL-F001 regression: MANIFEST.in packages fixtures, goldens, HPC templates, and git config."""
    manifest = (REPO / "MANIFEST.in").read_text(encoding="utf-8")
    for required in (
        ".gitattributes",
        ".gitignore",
        "recursive-include tools/hpc *.md *.sbatch",
        "recursive-include tests/fixtures *",
        "recursive-include tests/golden *",
    ):
        assert required in manifest, f"MANIFEST.in missing required rule: {required!r}"
    # Verify key fixture and golden directories are populated on disk
    assert (REPO / "tests" / "fixtures" / "api_surface.txt").is_file()
    assert (REPO / "tests" / "golden" / "manifest.json").is_file()
    assert list((REPO / "tools" / "hpc").glob("*.sbatch"))


@pytest.mark.ci
def test_mypy_config_has_no_unused_override_sections() -> None:
    """REL-F006 regression: pyproject.toml mypy overrides contain no unused wildcard sections."""
    import tomllib

    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    overrides = data.get("tool", {}).get("mypy", {}).get("overrides", [])
    declared: set[str] = set()
    for section in overrides:
        mods = section.get("module", [])
        if isinstance(mods, str):
            declared.add(mods)
        else:
            declared.update(str(m) for m in mods)
    unused_removed = {
        "cupy.*",
        "gmsh.*",
        "mpi4py.*",
        "mpl_toolkits",
        "psutil",
        "psutil.*",
        "pyamg.*",
    }
    assert declared.isdisjoint(unused_removed), (
        f"Unused mypy override entries still present: {sorted(declared & unused_removed)}"
    )


@pytest.mark.ci
def test_evaluate_coverage_rejects_zero_statements_or_branches(tmp_path: Path) -> None:
    """QA-F001 regression: evaluate_coverage must reject 0 statements or 0 branches (never 100%)."""
    import json
    import runpy

    full_mod = runpy.run_path(str(REPO / "tools" / "full_suite.py"))
    evaluate_coverage = full_mod["evaluate_coverage"]

    for name, stmts, br in (
        ("zero_both.json", 0, 0),
        ("zero_stmts.json", 0, 100),
        ("zero_branches.json", 100, 0),
    ):
        p = tmp_path / name
        p.write_text(
            json.dumps(
                {
                    "totals": {
                        "num_statements": stmts,
                        "covered_lines": 0,
                        "num_branches": br,
                        "covered_branches": 0,
                        "percent_covered": 100.0,
                    },
                    "files": {},
                }
            ),
            encoding="utf-8",
        )
        res = evaluate_coverage(p, min_line_cov=90.0, min_branch_cov=80.0, enforce_gate=True)
        assert res["passed"] is False, f"{name} must fail Gate G6"
        assert res["gate_met"] is False
        assert res["failures"], f"{name} must record failure reasons"
        if stmts == 0:
            assert res["line_pct"] == 0.0
        if br == 0:
            assert res["branch_pct"] == 0.0


@pytest.mark.ci
def test_compare_benchmarks_rejects_empty_nan_mismatch_and_fallback() -> None:
    """QA-F002 regression: compare_benchmarks rejects empty, noise-only, NaN, mismatch, and fallback."""
    import runpy

    full_mod = runpy.run_path(str(REPO / "tools" / "full_suite.py"))
    compare_benchmarks = full_mod["compare_benchmarks"]

    # 1. Empty baseline/current must fail
    res_empty = compare_benchmarks({"benchmarks": []}, {"benchmarks": []})
    assert res_empty["passed"] is False
    assert res_empty["active_compared_count"] == 0

    # 2. Noise-floor-only benchmarks (all < 10ms) must fail
    noise_base = {
        "benchmarks": [{"key": "tiny", "device": "cpu", "ms_per_step": None, "setup_s": 0.002}]
    }
    noise_cur = {
        "benchmarks": [{"key": "tiny", "device": "cpu", "ms_per_step": None, "setup_s": 0.500}]
    }
    res_noise = compare_benchmarks(noise_base, noise_cur)
    assert res_noise["passed"] is False

    # 3. NaN / Inf / negative timing must fail
    good_base = {
        "benchmarks": [
            {
                "key": "b1",
                "category": "structured_2d",
                "device": "cpu",
                "precision": "double",
                "ndofs": 1000,
                "n_steps": 50,
                "ms_per_step": 5.0,
                "setup_s": 0.05,
            }
        ]
    }
    for bad_val in (float("nan"), float("inf"), -1.0):
        bad_cur = {
            "benchmarks": [
                {
                    "key": "b1",
                    "category": "structured_2d",
                    "device": "cpu",
                    "precision": "double",
                    "ndofs": 1000,
                    "n_steps": 50,
                    "ms_per_step": bad_val,
                    "setup_s": 0.05,
                }
            ]
        }
        res_bad = compare_benchmarks(good_base, bad_cur)
        assert res_bad["passed"] is False
        assert res_bad["invalid_metrics"]

    # 4. Missing ms_per_step must NOT fall back to setup_s
    fallback_cur = {
        "benchmarks": [
            {
                "key": "b1",
                "category": "structured_2d",
                "device": "cpu",
                "precision": "double",
                "ndofs": 1000,
                "n_steps": 50,
                "ms_per_step": None,
                "setup_s": 0.002,
            }
        ]
    }
    res_fb = compare_benchmarks(good_base, fallback_cur)
    assert res_fb["passed"] is False
    assert res_fb["invalid_metrics"]

    # 5. Workload mismatch (ndofs / n_steps / precision / device) must fail
    mismatch_cur = {
        "benchmarks": [
            {
                "key": "b1",
                "category": "structured_2d",
                "device": "cpu",
                "precision": "single",
                "ndofs": 500,
                "n_steps": 10,
                "ms_per_step": 1.0,
                "setup_s": 0.05,
            }
        ]
    }
    res_mm = compare_benchmarks(good_base, mismatch_cur)
    assert res_mm["passed"] is False
    assert res_mm["workload_mismatches"]


@pytest.mark.ci
def test_verify_3d_suite_composes_m_flag_and_covers_verification() -> None:
    """QA-F006 regression: verify_3d_suite composes -m filters and covers tests/verification/."""
    import runpy

    v3 = runpy.run_path(str(REPO / "tools" / "verify_3d_suite.py"))
    targets = v3["TIER_TARGETS"]
    build_cmd = v3["build_tier_cmd"]

    # Every configured target file must exist on disk
    all_targets = [t for lst in targets.values() for t in lst]
    for target in all_targets:
        rel_file = target.split("::", 1)[0]
        assert (REPO / rel_file).is_file(), f"Missing verify_3d_suite target: {target}"

    # Must include verification parity, property, gradients, oracles, compat, golden
    joined = "\n".join(all_targets)
    for required in (
        "tests/verification/property/",
        "tests/verification/parity/test_parity_3d.py",
        "tests/verification/parity/test_parity_hex3d.py",
        "tests/verification/gradients/",
        "tests/verification/oracles/",
        "tests/verification/test_golden.py",
        "tests/verification/test_compat.py",
    ):
        assert required in joined, f"verify_3d_suite missing verification coverage: {required}"

    # Composing -m must combine expressions into a single pytest -m flag instead of overwriting
    cmd = build_cmd("1", ["-m", "not gpu", "-k", "parity"])
    pytest_args = cmd[3:]
    assert pytest_args.count("-m") == 1
    m_idx = pytest_args.index("-m")
    assert pytest_args[m_idx + 1] == "(not slow) and ((not gpu))"
    assert "-k" in pytest_args and "parity" in pytest_args


@pytest.mark.ci
def test_not_gpu_marker_contains_zero_unmarked_cuda_tests() -> None:
    """QA-F009 regression: no unmarked test function may require GPU or run live CUDA branches."""
    import ast

    def _has_gpu_mark(decorators: list[ast.expr]) -> bool:
        for dec in decorators:
            src = ast.unparse(dec)
            if "mark.gpu" in src or "pytest.mark.gpu" in src:
                return True
        return False

    def _has_gpu_skipif(decorators: list[ast.expr]) -> bool:
        for dec in decorators:
            src = ast.unparse(dec)
            if "skipif" in src and any(tok in src.upper() for tok in ("CUDA", "GPU", "CUPY")):
                return True
        return False

    def _module_has_gpu_pytestmark(tree: ast.Module) -> bool:
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if (
                        isinstance(tgt, ast.Name)
                        and tgt.id == "pytestmark"
                        and "mark.gpu" in ast.unparse(node.value)
                    ):
                        return True
        return False

    guard_tokens = re.compile(
        r"\b(?:if\s+(?:HAS_CUDA|HAS_GPU|_HAS_CUDA|_HAS_GPU|has_gpu|has_cuda|"
        r"_has_gpu\(\)|_has_cuda\(\)|torch\.cuda\.is_available\(\)|"
        r"cuda_available\(\)))\b"
    )
    unmarked: list[str] = []

    for test_file in sorted((REPO / "tests").rglob("test_*.py")):
        rel = test_file.relative_to(REPO).as_posix()
        src = test_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        if _module_has_gpu_pytestmark(tree):
            continue

        def _check_func(
            fn: ast.FunctionDef | ast.AsyncFunctionDef,
            prefix: str,
            inherited_gpu: bool,
            file_src: str = src,
        ) -> None:
            if not fn.name.startswith("test_"):
                return
            is_gpu = inherited_gpu or _has_gpu_mark(fn.decorator_list)
            if is_gpu:
                return
            node_id = f"{prefix}::{fn.name}"
            if _has_gpu_skipif(fn.decorator_list):
                unmarked.append(f"{node_id} (skipif GPU/CUDA without @pytest.mark.gpu)")
                return
            fn_src = ast.get_source_segment(file_src, fn) or ""
            # Ignore unit tests that mock CUDA/device behavior
            if "monkeypatch" in fn_src or "unittest.mock" in fn_src:
                return
            if guard_tokens.search(fn_src):
                unmarked.append(f"{node_id} (hybrid live-CUDA guard without @pytest.mark.gpu)")

        for item in tree.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _check_func(item, rel, False)
            elif isinstance(item, ast.ClassDef) and item.name.startswith("Test"):
                cls_gpu = _has_gpu_mark(item.decorator_list)
                for sub in item.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        _check_func(sub, f"{rel}::{item.name}", cls_gpu)

    assert not unmarked, (
        f"Found {len(unmarked)} unmarked GPU/hybrid-CUDA test(s) exposed to '-m not gpu':\n"
        + "\n".join(f"  - {u}" for u in unmarked)
    )
