"""Unit tests for ``tools/gen_release_metrics.py`` (WS10.1)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "tools" / "gen_release_metrics.py"


def _load_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gen_release_metrics", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.ci
def test_committed_baseline_reports_render_deterministically(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Running against the repo's committed baseline reports works when optional reports are absent."""
    mod = _load_module()
    metrics1 = mod.collect_release_metrics(
        reports_dir=REPO_ROOT / "reports",
        benchmarks_path=REPO_ROOT / "benchmarks" / "baseline.json",
    )
    metrics2 = mod.collect_release_metrics(
        reports_dir=REPO_ROOT / "reports",
        benchmarks_path=REPO_ROOT / "benchmarks" / "baseline.json",
    )

    assert metrics1 == metrics2
    assert metrics1["coverage_baseline"]["available"] is True
    assert metrics1["coverage_baseline"]["line_percent"] == pytest.approx(90.49)
    assert metrics1["coverage_baseline"]["branch_percent"] == pytest.approx(79.45)
    assert metrics1["benchmarks"]["available"] is True
    assert metrics1["benchmarks"]["count"] >= 30

    md1 = mod.render_markdown(metrics1)
    md2 = mod.render_markdown(metrics2)
    assert md1 == md2
    assert "## Release Metrics Summary" in md1
    assert "90.49%" in md1
    assert "79.45%" in md1
    assert "struct_2d_q2_cpu_fp64" in md1

    js1 = mod.render_json(metrics1)
    js2 = mod.render_json(metrics2)
    assert js1 == js2
    parsed = json.loads(js1)
    assert parsed["schema_version"] == 1
    assert parsed["coverage_baseline"]["line_percent"] == pytest.approx(90.49)

    rc = mod.main(
        [
            "--format",
            "json",
            "--reports-dir",
            str(REPO_ROOT / "reports"),
            "--benchmarks",
            str(REPO_ROOT / "benchmarks" / "baseline.json"),
        ]
    )
    assert rc == 0
    assert capsys.readouterr().out == js1


@pytest.mark.ci
def test_missing_optional_reports_handled_gracefully(tmp_path: Path) -> None:
    """Missing baseline, benchmark, full_suite, and HPC reports produce clean placeholders."""
    mod = _load_module()
    metrics = mod.collect_release_metrics(
        reports_dir=tmp_path / "empty_reports",
        benchmarks_path=tmp_path / "missing_benchmarks.json",
    )
    assert metrics["coverage_baseline"]["available"] is False
    assert metrics["benchmarks"]["available"] is False
    assert metrics["full_suite"]["available"] is False
    assert metrics["hpc"]["available"] is False

    md = mod.render_markdown(metrics)
    assert "Coverage baseline report not available" in md
    assert "Benchmark baseline report not available" in md
    assert "No offline full-suite reports committed yet" in md
    assert "No HPC validation report committed yet" in md

    parsed = json.loads(mod.render_json(metrics))
    assert parsed == metrics


@pytest.mark.ci
def test_full_reports_all_sections_and_out_file(tmp_path: Path) -> None:
    """Synthetic full suite + HPC + coverage + benchmark reports render every table cleanly."""
    mod = _load_module()
    reports_dir = tmp_path / "reports"
    (reports_dir / "baseline").mkdir(parents=True)
    (reports_dir / "full_suite").mkdir(parents=True)
    (reports_dir / "hpc").mkdir(parents=True)

    (reports_dir / "baseline" / "coverage_summary.json").write_text(
        json.dumps(
            {
                "baseline_tag": "v1.6.0",
                "git_commit": "abcdef1234567890",
                "python": "3.11.15",
                "platform": "Linux",
                "pytest_suite": {"passed": 1800, "skipped": 2, "failed": 0, "duration_s": 420.5},
                "totals": {
                    "num_statements": 1000,
                    "covered_lines": 925,
                    "line_percent": 92.5,
                    "num_branches": 400,
                    "covered_branches": 336,
                    "branch_percent": 84.0,
                    "combined_percent": 90.07,
                },
                "modules": {"a.py": {}, "b.py": {}},
            }
        ),
        encoding="utf-8",
    )
    bench_path = tmp_path / "baseline.json"
    bench_path.write_text(
        json.dumps(
            {
                "repeats": 3,
                "environment": {
                    "git_commit": "abcdef1234567890",
                    "platform": "Linux",
                    "cpu_count": 16,
                    "ram_total_gb": 64.0,
                    "gpu": {"available": True, "name": "RTX 3060 Ti", "vram_gb": 8.0},
                    "libraries": {"numpy": "2.4.4", "python": "3.11.15"},
                },
                "benchmarks": [
                    {
                        "key": "struct_3d_q4_gpu_fp64",
                        "category": "structured_3d",
                        "device": "cuda:0",
                        "precision": "double",
                        "ndofs": 250000,
                        "n_steps": 100,
                        "ms_per_step": 1.25,
                        "setup_s": 0.0312,
                        "peak_ram_mb": 410.5,
                        "peak_vram_mb": 22.0,
                    },
                    {
                        "key": "setup_coloring_uhex_3d_q3",
                        "category": "setup",
                        "device": "cpu",
                        "precision": "double",
                        "ndofs": 50000,
                        "n_steps": 0,
                        "ms_per_step": None,
                        "setup_s": 0.015,
                        "peak_ram_mb": 85.0,
                        "peak_vram_mb": 0.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    # Test both flat and nested git_trees schemas across full-suite reports
    (reports_dir / "full_suite" / "windows-host.json").write_text(
        json.dumps(
            {
                "passed": True,
                "quick_selftest": False,
                "git_commit": "abcdef1234567890",
                "git_src_tree": "1111222233334444",
                "git_tests_tree": "5555666677778888",
                "total_duration_s": 612.3,
                "environment": {"platform": "Windows-10"},
                "pytest": {
                    "passed": True,
                    "passed_count": 1820,
                    "tests": 1822,
                    "failures": 0,
                    "errors": 0,
                    "skipped": 2,
                },
                "coverage": {"passed": True, "line_pct": 92.5, "branch_pct": 84.0},
                "benchmarks": {
                    "passed": True,
                    "skipped": False,
                    "regressions": [],
                    "deltas": [{"key": "a", "delta_pct": -12.4}, {"key": "b", "delta_pct": 1.5}],
                },
                "docs": {"passed": True},
            }
        ),
        encoding="utf-8",
    )
    (reports_dir / "full_suite" / "macos-github.json").write_text(
        json.dumps(
            {
                "passed": True,
                "git_trees": {"src": "1111222233334444", "tests": "5555666677778888"},
                "environment": {"platform": "macOS-14"},
                "pytest": {"passed": True, "passed_count": 1500, "tests": 1500},
                "coverage": {"passed": True, "line_percent": 91.0, "branch_percent": 81.2},
                "benchmarks": {"passed": True, "skipped": True},
                "docs": {"passed": True},
            }
        ),
        encoding="utf-8",
    )
    (reports_dir / "hpc" / "hpc_report.json").write_text(
        json.dumps(
            {
                "passed": True,
                "git_commit": "abcdef1234567890",
                "git_src_tree": "1111222233334444",
                "git_tests_tree": "5555666677778888",
                "config": {
                    "device": "cuda",
                    "gpu_grid": [2, 2],
                    "modes": ["on", "off", "auto"],
                    "cpu_ranks": [1, 2, 4],
                    "local_test": False,
                },
                "checks": {
                    "parity": {
                        "passed": True,
                        "cases": [{"rel_linf": 1.2e-14}, {"rel_linf": 3.4e-14}],
                    },
                    "clean_abort": {"passed": True},
                    "scaling": {"passed": True},
                },
            }
        ),
        encoding="utf-8",
    )

    out_md = tmp_path / "out" / "metrics.md"
    rc = mod.main(
        [
            "--format",
            "markdown",
            "--reports-dir",
            str(reports_dir),
            "--benchmarks",
            str(bench_path),
            "--out",
            str(out_md),
        ]
    )
    assert rc == 0
    text = out_md.read_text(encoding="utf-8")
    assert "92.50%" in text
    assert "84.00%" in text
    assert "91.00%" in text
    assert "81.20%" in text
    assert "struct_3d_q4_gpu_fp64" in text
    assert "setup_coloring_uhex_3d_q3" in text
    assert "| `windows-host.json` |" in text
    assert "| `macos-github.json` |" in text
    assert "+1.50%" in text
    assert "3.40e-14" in text
    assert "| `clean_abort` | PASS |" in text

    # Determinism across repeated runs
    out_md2 = tmp_path / "out" / "metrics2.md"
    assert (
        mod.main(
            [
                "--format",
                "markdown",
                "--reports-dir",
                str(reports_dir),
                "--benchmarks",
                str(bench_path),
                "--out",
                str(out_md2),
            ]
        )
        == 0
    )
    assert out_md.read_text(encoding="utf-8") == out_md2.read_text(encoding="utf-8")
