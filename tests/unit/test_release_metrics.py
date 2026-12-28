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


def test_committed_baseline_reports_render_deterministically(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Running against local baseline reports works deterministically when present."""
    cov_path = REPO_ROOT / "reports" / "baseline" / "coverage_summary.json"
    bench_path = REPO_ROOT / "benchmarks" / "baseline.json"
    if not cov_path.is_file() or not bench_path.is_file():
        pytest.skip("Local-only reports/ and benchmarks/ baselines not present in checkout")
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
    assert 0.0 < float(metrics1["coverage_baseline"]["line_percent"]) <= 100.0
    assert 0.0 < float(metrics1["coverage_baseline"]["branch_percent"]) <= 100.0
    assert metrics1["benchmarks"]["available"] is True
    assert metrics1["benchmarks"]["count"] >= 30

    md1 = mod.render_markdown(metrics1)
    md2 = mod.render_markdown(metrics2)
    assert md1 == md2
    assert "## Release Metrics Summary" in md1
    assert "struct_2d_q2_cpu_fp64" in md1

    js1 = mod.render_json(metrics1)
    js2 = mod.render_json(metrics2)
    assert js1 == js2
    parsed = json.loads(js1)
    assert parsed["schema_version"] == 1
    assert parsed["coverage_baseline"]["line_percent"] == pytest.approx(
        metrics1["coverage_baseline"]["line_percent"]
    )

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
def test_ci_tests_do_not_depend_on_gitignored_local_directories(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """REL-F005 regression: @pytest.mark.ci tests run on clean checkouts without skipping on gitignored dirs."""
    import ast

    # 1. Verify deterministic rendering via synthetic clean-checkout fixtures (zero repo reports/ dependency)
    mod = _load_module()
    rep_dir = tmp_path / "reports"
    (rep_dir / "baseline").mkdir(parents=True)
    (rep_dir / "baseline" / "coverage_summary.json").write_text(
        json.dumps(
            {
                "baseline_tag": "v1.5.5",
                "git_commit": "0123456789abcdef",
                "python": "3.11.15",
                "platform": "Linux",
                "pytest_suite": {"passed": 2000, "skipped": 0, "failed": 0, "duration_s": 300.0},
                "totals": {
                    "num_statements": 1000,
                    "covered_lines": 912,
                    "line_percent": 91.2,
                    "num_branches": 400,
                    "covered_branches": 330,
                    "branch_percent": 82.5,
                    "combined_percent": 88.71,
                },
                "modules": {"a.py": {}},
            }
        ),
        encoding="utf-8",
    )
    bench_path = tmp_path / "baseline.json"
    bench_path.write_text(
        json.dumps(
            {
                "repeats": 3,
                "environment": {"git_commit": "0123456789abcdef", "platform": "Linux"},
                "benchmarks": [
                    {
                        "key": "struct_2d_q2_cpu_fp64",
                        "category": "structured_2d",
                        "device": "cpu",
                        "precision": "double",
                        "ndofs": 5000,
                        "n_steps": 50,
                        "ms_per_step": 0.42,
                        "setup_s": 0.02,
                        "peak_ram_mb": 42.0,
                        "peak_vram_mb": 0.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    m1 = mod.collect_release_metrics(reports_dir=rep_dir, benchmarks_path=bench_path)
    m2 = mod.collect_release_metrics(reports_dir=rep_dir, benchmarks_path=bench_path)
    assert m1 == m2
    assert mod.render_markdown(m1) == mod.render_markdown(m2)
    assert "91.20%" in mod.render_markdown(m1)
    assert "82.50%" in mod.render_markdown(m1)
    rc = mod.main(
        ["--format", "json", "--reports-dir", str(rep_dir), "--benchmarks", str(bench_path)]
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out) == m1

    # 2. Verify no @pytest.mark.ci test in test_docs_snippets.py or test_release_metrics.py calls pytest.skip
    #    on gitignored local-only paths (docs/, reports/, benchmarks/).
    for rel in ("tests/unit/test_docs_snippets.py", "tests/unit/test_release_metrics.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or not node.name.startswith("test_"):
                continue
            has_ci = any(
                isinstance(dec, ast.Attribute) and dec.attr == "ci" for dec in node.decorator_list
            )
            if not has_ci:
                continue
            has_skip_call = any(
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "skip"
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id == "pytest"
                for sub in ast.walk(node)
            )
            assert not has_skip_call, (
                f"{rel}::{node.name} is marked @pytest.mark.ci but calls pytest.skip()"
            )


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
                "baseline_tag": "v1.5.5",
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


def _load_tool(name: str, filename: str) -> ModuleType:
    path = REPO_ROOT / "tools" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.ci
def test_gate_g15_three_way_report_schema_contract(tmp_path: Path) -> None:
    """Real full_suite.py / hpc_validate.py-shaped 4-report bundle satisfies both check_release & gen_release_metrics."""
    gen_mod = _load_module()
    check_mod = _load_tool("check_release_contract", "check_release.py")
    full_mod = _load_tool("full_suite_contract", "full_suite.py")
    hpc_mod = _load_tool("hpc_validate_contract", "hpc_validate.py")

    assert hpc_mod.DEFAULT_OUT.relative_to(REPO_ROOT).as_posix() == "reports/hpc/hpc_report.json"

    src_tree = "a" * 40
    tests_tree = "b" * 40
    git_commit = "c" * 40

    # Generate pytest, coverage, and benchmark sections via tools/full_suite.py's own helpers
    junit_xml = tmp_path / "junit.xml"
    junit_xml.write_text(
        '<testsuite tests="1825" failures="0" errors="0" skipped="2" time="412.5" />\n',
        encoding="utf-8",
    )
    junit_counts = full_mod.parse_junit_xml(junit_xml)

    cov_raw = tmp_path / "coverage.json"
    cov_raw.write_text(
        json.dumps(
            {
                "totals": {
                    "num_statements": 10000,
                    "covered_lines": 9250,
                    "num_branches": 4000,
                    "covered_branches": 3320,
                    "percent_covered": 89.79,
                },
                "files": {
                    "src/wavesimfem/config.py": {
                        "summary": {
                            "num_statements": 1000,
                            "covered_lines": 950,
                            "num_branches": 400,
                            "covered_branches": 340,
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    cov_section = full_mod.evaluate_coverage(
        cov_raw, min_line_cov=90.0, min_branch_cov=80.0, enforce_gate=True
    )

    baseline_bench = {
        "benchmarks": [
            {
                "key": "struct_3d_q4_cpu_fp64",
                "device": "cpu",
                "ms_per_step": 10.0,
                "setup_s": 0.05,
            },
            {
                "key": "struct_3d_q4_gpu_fp64",
                "device": "cuda:0",
                "ms_per_step": 1.20,
                "setup_s": 0.03,
            },
        ]
    }
    current_bench = {
        "environment": {"gpu": {"available": True}},
        "benchmarks": [
            {
                "key": "struct_3d_q4_cpu_fp64",
                "device": "cpu",
                "ms_per_step": 2.50,
                "setup_s": 0.04,
            },
            {
                "key": "struct_3d_q4_gpu_fp64",
                "device": "cuda:0",
                "ms_per_step": 1.18,
                "setup_s": 0.03,
            },
        ],
    }
    bench_section = full_mod.compare_benchmarks(
        baseline_bench, current_bench, max_regression_pct=5.0
    )

    reports_dir = tmp_path / "reports"
    full_dir = reports_dir / "full_suite"
    hpc_dir = reports_dir / "hpc"
    full_dir.mkdir(parents=True)
    hpc_dir.mkdir(parents=True)

    # Note: full_suite.default_report_path() uses platform.system().lower(), which emits
    # darwin-<host>.json on macOS — check_release.py accepts both macos-*.json and darwin-*.json.
    platform_files = [
        ("windows-workstation.json", "Windows-10-10.0.22631"),
        ("linux-cluster.json", "Linux-6.8.0-x86_64"),
        ("darwin-macstudio.json", "macOS-14.6-arm64"),
    ]
    for fname, plat_str in platform_files:
        report_payload = {
            "schema_version": 1,
            "report_kind": "full_suite",
            "quick_selftest": False,
            "timestamp_utc": "2026-12-25T12:00:00+00:00",
            "total_duration_s": 510.25,
            "git_commit": git_commit,
            "git_src_tree": src_tree,
            "git_tests_tree": tests_tree,
            "environment": {"platform": plat_str},
            "pytest": {
                "passed": True,
                "returncode": 0,
                "duration_s": 412.5,
                **junit_counts,
            },
            "coverage": cov_section,
            "benchmarks": bench_section,
            "docs": {"passed": True},
            "extra_envs": {"passed": True, "runs": []},
            "passed": True,
        }
        (full_dir / fname).write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")

    hpc_payload = {
        "schema_version": 1,
        "report_kind": "hpc_validate",
        "timestamp_utc": "2026-12-25T12:05:00+00:00",
        "git_commit": git_commit,
        "git_src_tree": src_tree,
        "git_tests_tree": tests_tree,
        "config": {
            "modes": ["off", "on", "auto"],
            "cpu_ranks": [1, 2, 4, 6],
            "gpu_grid": [2, 2],
            "device": "cuda",
            "local_test": False,
        },
        "environment": {"mode": "mpi", "mpi_size": 4, "mpi_grid": [2, 2], "device": "cuda"},
        "checks": {
            "parity": {
                "passed": True,
                "cases": [
                    {"name": "rk4_fp64", "rel_linf": 1.1e-14, "passed": True},
                    {"name": "rkl2_fp64", "rel_linf": 4.2e-14, "passed": True},
                ],
            },
            "cpu_rank_sweep": {"passed": True},
            "device_binding": {"passed": True},
            "ucx_host_staging": {"passed": True},
            "scaling": {"passed": True},
            "memory_onp_and_publish": {"passed": True},
            "clean_abort": {"passed": True},
        },
        "passed": True,
    }
    hpc_path = hpc_dir / "hpc_report.json"
    hpc_path.write_text(json.dumps(hpc_payload, indent=2) + "\n", encoding="utf-8")

    # 1. check_release.py accepts the exact 4-report bundle
    verified = check_mod.check_release_reports(
        tmp_path,
        "reports",
        expected_src_tree=src_tree,
        expected_tests_tree=tests_tree,
    )
    assert set(verified.keys()) == {"windows", "linux", "macos", "hpc"}
    assert verified["windows"] == full_dir / "windows-workstation.json"
    assert verified["linux"] == full_dir / "linux-cluster.json"
    assert verified["macos"] == full_dir / "darwin-macstudio.json"
    assert verified["hpc"] == hpc_path

    # 2. gen_release_metrics.py extracts every field with zero None values
    metrics = gen_mod.collect_release_metrics(
        reports_dir=reports_dir,
        benchmarks_path=tmp_path / "absent_benchmarks.json",
    )
    assert metrics["full_suite"]["available"] is True
    assert metrics["full_suite"]["count"] == 3
    for rep in metrics["full_suite"]["reports"]:
        for key, val in rep.items():
            assert val is not None, f"full_suite report {rep['filename']} had None for {key!r}"
        assert rep["passed"] is True
        assert rep["quick_selftest"] is False
        assert rep["git_src_tree"] == src_tree
        assert rep["git_tests_tree"] == tests_tree
        assert rep["pytest_passed_count"] == 1823
        assert rep["pytest_tests"] == 1825
        assert rep["line_percent"] == pytest.approx(92.5)
        assert rep["branch_percent"] == pytest.approx(83.0)
        assert rep["max_benchmark_delta_pct"] == pytest.approx(-1.667, abs=1e-3)

    hpc = metrics["hpc"]
    assert hpc["available"] is True
    for key, val in hpc.items():
        assert val is not None, f"hpc summary had None for {key!r}"
    assert hpc["passed"] is True
    assert hpc["local_test"] is False
    assert hpc["parity_case_count"] == 2
    assert hpc["parity_max_rel_err"] == pytest.approx(4.2e-14)
    assert len(hpc["checks"]) == 7
    assert all(hpc["checks"].values())

    # 3. Rendered Markdown Full-Suite & HPC tables have zero missing-value placeholders ('—')
    md = gen_mod.render_markdown(metrics)
    fs_idx = md.index("### Offline Full-Suite Reports")
    rendered_tail = md[fs_idx:]
    assert "—" not in rendered_tail
    assert "92.50%" in rendered_tail
    assert "83.00%" in rendered_tail
    assert "-1.67%" in rendered_tail
    assert "4.20e-14" in rendered_tail
    assert "darwin-macstudio.json" in rendered_tail

    # 4. Gate G15 rejects selftest / local_test shortcuts
    bad_win = json.loads((full_dir / "windows-workstation.json").read_text(encoding="utf-8"))
    bad_win["quick_selftest"] = True
    (full_dir / "windows-workstation.json").write_text(json.dumps(bad_win), encoding="utf-8")
    with pytest.raises(ValueError, match="quick-selftest"):
        check_mod.check_release_reports(
            tmp_path, "reports", expected_src_tree=src_tree, expected_tests_tree=tests_tree
        )
    bad_win["quick_selftest"] = False
    (full_dir / "windows-workstation.json").write_text(json.dumps(bad_win), encoding="utf-8")

    bad_hpc = json.loads(hpc_path.read_text(encoding="utf-8"))
    bad_hpc["config"]["local_test"] = True
    hpc_path.write_text(json.dumps(bad_hpc), encoding="utf-8")
    with pytest.raises(ValueError, match="local-test"):
        check_mod.check_release_reports(
            tmp_path, "reports", expected_src_tree=src_tree, expected_tests_tree=tests_tree
        )
