"""Generate reproducible Markdown or JSON release metrics from committed reports (WS10.1).

Reads machine-generated evidence files under ``reports/`` and ``benchmarks/`` so
numeric claims in ``CHANGELOG.md`` and ``README.md`` are derived directly from
committed reports instead of hand-typing:

- ``<reports-dir>/baseline/coverage_summary.json``
- ``<benchmarks>`` (default: ``benchmarks/baseline.json``)
- ``<reports-dir>/full_suite/*.json`` (optional offline workstation/CI full-suite reports)
- ``<reports-dir>/hpc/hpc_report.json`` (optional cluster multi-GPU / MPI validation report)

Usage:
    python tools/gen_release_metrics.py
    python tools/gen_release_metrics.py --format json
    python tools/gen_release_metrics.py --reports-dir reports --benchmarks benchmarks/baseline.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORTS_DIR = REPO_ROOT / "reports"
DEFAULT_BENCHMARKS_PATH = REPO_ROOT / "benchmarks" / "baseline.json"


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _extract_git_trees(data: Mapping[str, Any]) -> tuple[str | None, str | None]:
    nested = data.get("git_trees")
    src_hash = data.get("git_src_tree")
    tests_hash = data.get("git_tests_tree")
    if isinstance(nested, Mapping):
        if src_hash is None:
            src_hash = nested.get("src")
        if tests_hash is None:
            tests_hash = nested.get("tests")
    return (
        str(src_hash) if src_hash is not None else None,
        str(tests_hash) if tests_hash is not None else None,
    )


def _as_mapping(val: Any) -> Mapping[str, Any]:
    return val if isinstance(val, Mapping) else {}


def _as_list(val: Any) -> list[Any]:
    return val if isinstance(val, list) else []


def _as_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    return float(val)


def _as_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    return int(val)


def _summarize_coverage(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"available": False, "path": path.as_posix()}
    raw = _load_json(path)
    totals = _as_mapping(raw.get("totals"))
    suite = _as_mapping(raw.get("pytest_suite"))
    modules = _as_mapping(raw.get("modules"))
    return {
        "available": True,
        "path": path.as_posix(),
        "baseline_tag": raw.get("baseline_tag"),
        "git_commit": raw.get("git_commit"),
        "platform": raw.get("platform"),
        "python": raw.get("python"),
        "module_count": len(modules),
        "pytest_passed": _as_int(suite.get("passed")),
        "pytest_skipped": _as_int(suite.get("skipped")),
        "pytest_failed": _as_int(suite.get("failed")),
        "pytest_duration_s": _as_float(suite.get("duration_s")),
        "num_statements": _as_int(totals.get("num_statements")),
        "covered_lines": _as_int(totals.get("covered_lines")),
        "line_percent": _as_float(totals.get("line_percent")),
        "num_branches": _as_int(totals.get("num_branches")),
        "covered_branches": _as_int(totals.get("covered_branches")),
        "branch_percent": _as_float(totals.get("branch_percent")),
        "combined_percent": _as_float(totals.get("combined_percent")),
    }


def _summarize_benchmarks(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"available": False, "path": path.as_posix(), "count": 0, "rows": []}
    raw = _load_json(path)
    env = _as_mapping(raw.get("environment"))
    gpu = _as_mapping(env.get("gpu"))
    libs = _as_mapping(env.get("libraries"))
    raw_rows = _as_list(raw.get("benchmarks"))
    rows: list[dict[str, Any]] = []
    for entry in raw_rows:
        if not isinstance(entry, Mapping):
            continue
        rows.append(
            {
                "key": str(entry.get("key", "")),
                "category": str(entry.get("category", "")),
                "device": str(entry.get("device", "")),
                "precision": str(entry.get("precision", "")),
                "ndofs": _as_int(entry.get("ndofs")),
                "n_steps": _as_int(entry.get("n_steps")),
                "ms_per_step": _as_float(entry.get("ms_per_step")),
                "setup_s": _as_float(entry.get("setup_s")),
                "peak_ram_mb": _as_float(entry.get("peak_ram_mb")),
                "peak_vram_mb": _as_float(entry.get("peak_vram_mb")),
            }
        )
    return {
        "available": True,
        "path": path.as_posix(),
        "repeats": _as_int(raw.get("repeats")),
        "git_commit": env.get("git_commit"),
        "platform": env.get("platform"),
        "cpu_count": _as_int(env.get("cpu_count")),
        "ram_total_gb": _as_float(env.get("ram_total_gb")),
        "gpu_name": gpu.get("name") if gpu.get("available") else None,
        "gpu_vram_gb": _as_float(gpu.get("vram_gb")) if gpu.get("available") else None,
        "libraries": {str(k): str(v) for k, v in sorted(libs.items())},
        "count": len(rows),
        "rows": rows,
    }


def _summarize_full_suite_reports(full_suite_dir: Path) -> dict[str, Any]:
    if not full_suite_dir.is_dir():
        return {"available": False, "count": 0, "reports": []}
    paths = sorted(p for p in full_suite_dir.glob("*.json") if p.is_file())
    if not paths:
        return {"available": False, "count": 0, "reports": []}
    reports: list[dict[str, Any]] = []
    for path in paths:
        raw = _load_json(path)
        src_tree, tests_tree = _extract_git_trees(raw)
        env = _as_mapping(raw.get("environment"))
        pt = _as_mapping(raw.get("pytest"))
        cov = _as_mapping(raw.get("coverage"))
        bench = _as_mapping(raw.get("benchmarks"))
        docs = _as_mapping(raw.get("docs"))
        regressions = bench.get("regressions")
        deltas = bench.get("deltas")
        max_delta: float | None = None
        if isinstance(deltas, list):
            numeric_deltas = [
                float(d["delta_pct"])
                for d in deltas
                if isinstance(d, Mapping)
                and d.get("delta_pct") is not None
                and not isinstance(d.get("delta_pct"), bool)
            ]
            if numeric_deltas:
                max_delta = max(numeric_deltas)
        reports.append(
            {
                "filename": path.name,
                "platform": env.get("platform") or path.stem,
                "passed": bool(raw.get("passed", False)),
                "quick_selftest": bool(raw.get("quick_selftest", False)),
                "git_commit": raw.get("git_commit"),
                "git_src_tree": src_tree,
                "git_tests_tree": tests_tree,
                "total_duration_s": _as_float(raw.get("total_duration_s")),
                "pytest_passed": bool(pt.get("passed", False)),
                "pytest_passed_count": _as_int(pt.get("passed_count")),
                "pytest_tests": _as_int(pt.get("tests")),
                "pytest_failures": _as_int(pt.get("failures")),
                "pytest_errors": _as_int(pt.get("errors")),
                "pytest_skipped": _as_int(pt.get("skipped")),
                "line_percent": _as_float(
                    cov.get("line_pct")
                    if cov.get("line_pct") is not None
                    else cov.get("line_percent")
                ),
                "branch_percent": _as_float(
                    cov.get("branch_pct")
                    if cov.get("branch_pct") is not None
                    else cov.get("branch_percent")
                ),
                "benchmarks_passed": bool(bench.get("passed", False)),
                "benchmarks_skipped": bool(bench.get("skipped", False)),
                "benchmark_regressions": len(regressions) if isinstance(regressions, list) else 0,
                "max_benchmark_delta_pct": max_delta,
                "docs_passed": bool(docs.get("passed", False)),
            }
        )
    return {"available": True, "count": len(reports), "reports": reports}


def _summarize_hpc(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"available": False, "path": path.as_posix()}
    raw = _load_json(path)
    src_tree, tests_tree = _extract_git_trees(raw)
    cfg = _as_mapping(raw.get("config"))
    checks_raw = _as_mapping(raw.get("checks"))
    checks = {
        str(name): bool(val.get("passed", False))
        for name, val in sorted(checks_raw.items())
        if isinstance(val, Mapping)
    }
    parity_raw = _as_mapping(checks_raw.get("parity"))
    parity_cases = _as_list(parity_raw.get("cases"))
    max_rel_err: float | None = None
    rel_errs: list[float] = []
    for c in parity_cases:
        if not isinstance(c, Mapping):
            continue
        raw_err = c.get("rel_linf") if c.get("rel_linf") is not None else c.get("rel_err")
        if raw_err is not None and not isinstance(raw_err, bool):
            rel_errs.append(float(raw_err))
    if rel_errs:
        max_rel_err = max(rel_errs)
    return {
        "available": True,
        "path": path.as_posix(),
        "passed": bool(raw.get("passed", False)),
        "local_test": bool(cfg.get("local_test", False)),
        "git_commit": raw.get("git_commit"),
        "git_src_tree": src_tree,
        "git_tests_tree": tests_tree,
        "device": cfg.get("device"),
        "gpu_grid": cfg.get("gpu_grid"),
        "modes": cfg.get("modes"),
        "cpu_ranks": cfg.get("cpu_ranks"),
        "checks": checks,
        "parity_case_count": len(parity_cases),
        "parity_max_rel_err": max_rel_err,
    }


def collect_release_metrics(
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
    benchmarks_path: Path | str = DEFAULT_BENCHMARKS_PATH,
) -> dict[str, Any]:
    """Collect deterministic release metrics from committed reports and benchmarks."""
    rdir = Path(reports_dir)
    bpath = Path(benchmarks_path)
    return {
        "schema_version": 1,
        "coverage_baseline": _summarize_coverage(rdir / "baseline" / "coverage_summary.json"),
        "benchmarks": _summarize_benchmarks(bpath),
        "full_suite": _summarize_full_suite_reports(rdir / "full_suite"),
        "hpc": _summarize_hpc(rdir / "hpc" / "hpc_report.json"),
    }


def _fmt_opt_float(val: float | None, fmt: str, suffix: str = "") -> str:
    return "—" if val is None else f"{format(val, fmt)}{suffix}"


def _fmt_opt_int(val: int | None) -> str:
    return "—" if val is None else f"{val:,}"


def _short_sha(sha: Any) -> str:
    if not sha:
        return "—"
    return str(sha)[:12]


def render_json(metrics: Mapping[str, Any]) -> str:
    """Serialize ``metrics`` to deterministic indented JSON."""
    return json.dumps(metrics, indent=2, sort_keys=True) + "\n"


def render_markdown(metrics: Mapping[str, Any]) -> str:
    """Render ``metrics`` as deterministic GitHub-Flavored Markdown tables."""
    lines: list[str] = ["## Release Metrics Summary", ""]

    # 1. Coverage baseline
    lines.append("### Coverage Baseline")
    lines.append("")
    cov = metrics["coverage_baseline"]
    if not cov.get("available"):
        lines.append("_Coverage baseline report not available._")
    else:
        lines.extend(
            [
                "| Metric | Value |",
                "| :--- | ---: |",
                f"| Baseline tag | `{cov.get('baseline_tag') or '—'}` |",
                f"| Commit | `{_short_sha(cov.get('git_commit'))}` |",
                f"| Python / Platform | {cov.get('python') or '—'} / {cov.get('platform') or '—'} |",
                f"| Pytest (passed / skipped / failed) | {_fmt_opt_int(cov.get('pytest_passed'))} / {_fmt_opt_int(cov.get('pytest_skipped'))} / {_fmt_opt_int(cov.get('pytest_failed'))} |",
                f"| Line coverage | {_fmt_opt_float(cov.get('line_percent'), '.2f', '%')} ({_fmt_opt_int(cov.get('covered_lines'))}/{_fmt_opt_int(cov.get('num_statements'))}) |",
                f"| Branch coverage | {_fmt_opt_float(cov.get('branch_percent'), '.2f', '%')} ({_fmt_opt_int(cov.get('covered_branches'))}/{_fmt_opt_int(cov.get('num_branches'))}) |",
                f"| Combined coverage | {_fmt_opt_float(cov.get('combined_percent'), '.2f', '%')} |",
                f"| Modules measured | {_fmt_opt_int(cov.get('module_count'))} |",
            ]
        )
    lines.append("")

    # 2. Benchmarks
    lines.append("### Benchmarks")
    lines.append("")
    bench = metrics["benchmarks"]
    if not bench.get("available"):
        lines.append("_Benchmark baseline report not available._")
    else:
        hw_bits = [
            f"Platform: `{bench.get('platform') or '—'}`",
            f"CPUs: `{_fmt_opt_int(bench.get('cpu_count'))}`",
            f"GPU: `{bench.get('gpu_name') or 'none'}`",
            f"Repeats: `{_fmt_opt_int(bench.get('repeats'))}`",
            f"Cases: `{bench.get('count', 0)}`",
        ]
        lines.append(" · ".join(hw_bits))
        lines.append("")
        lines.extend(
            [
                "| Benchmark | Device | Precision | DOFs | ms/step | Setup (s) | Peak RAM (MB) | Peak VRAM (MB) |",
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in bench.get("rows", []):
            lines.append(
                f"| `{row['key']}` | {row['device']} | {row['precision']} | "
                f"{_fmt_opt_int(row.get('ndofs'))} | "
                f"{_fmt_opt_float(row.get('ms_per_step'), '.3f')} | "
                f"{_fmt_opt_float(row.get('setup_s'), '.4f')} | "
                f"{_fmt_opt_float(row.get('peak_ram_mb'), '.1f')} | "
                f"{_fmt_opt_float(row.get('peak_vram_mb'), '.1f')} |"
            )
    lines.append("")

    # 3. Offline full-suite reports
    lines.append("### Offline Full-Suite Reports")
    lines.append("")
    fs = metrics["full_suite"]
    if not fs.get("available"):
        lines.append("_No offline full-suite reports committed yet (`reports/full_suite/*.json`)._")
    else:
        lines.extend(
            [
                "| Report | Platform | Status | Passed / Total | Line Cov | Branch Cov | Max Bench Δ | `src` Tree |",
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
            ]
        )
        for rep in fs.get("reports", []):
            status = "PASS" if rep.get("passed") else "FAIL"
            if rep.get("quick_selftest"):
                status += " (selftest)"
            max_delta = _fmt_opt_float(rep.get("max_benchmark_delta_pct"), "+.2f", "%")
            lines.append(
                f"| `{rep['filename']}` | {rep['platform']} | {status} | "
                f"{_fmt_opt_int(rep.get('pytest_passed_count'))} / {_fmt_opt_int(rep.get('pytest_tests'))} | "
                f"{_fmt_opt_float(rep.get('line_percent'), '.2f', '%')} | "
                f"{_fmt_opt_float(rep.get('branch_percent'), '.2f', '%')} | "
                f"{max_delta} | `{_short_sha(rep.get('git_src_tree'))}` |"
            )
    lines.append("")

    # 4. HPC validation report
    lines.append("### HPC Multi-GPU / MPI Validation")
    lines.append("")
    hpc = metrics["hpc"]
    if not hpc.get("available"):
        lines.append("_No HPC validation report committed yet (`reports/hpc/hpc_report.json`)._")
    else:
        status = "PASS" if hpc.get("passed") else "FAIL"
        if hpc.get("local_test"):
            status += " (local_test)"
        lines.extend(
            [
                "| Field | Value |",
                "| :--- | :--- |",
                f"| Overall status | {status} |",
                f"| Device / GPU grid | `{hpc.get('device') or '—'}` / `{hpc.get('gpu_grid')}` |",
                f"| Parity cases / max rel err | {hpc.get('parity_case_count', 0)} / {_fmt_opt_float(hpc.get('parity_max_rel_err'), '.2e')} |",
                f"| `src` / `tests` tree | `{_short_sha(hpc.get('git_src_tree'))}` / `{_short_sha(hpc.get('git_tests_tree'))}` |",
            ]
        )
        checks = hpc.get("checks") or {}
        if checks:
            lines.append("")
            lines.extend(["| HPC Check | Status |", "| :--- | :--- |"])
            for cname, cpassed in sorted(checks.items()):
                lines.append(f"| `{cname}` | {'PASS' if cpassed else 'FAIL'} |")
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate deterministic Markdown or JSON release metrics from committed reports."
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help=f"Directory containing baseline/full_suite/hpc reports (default: {DEFAULT_REPORTS_DIR}).",
    )
    parser.add_argument(
        "--benchmarks",
        type=Path,
        default=DEFAULT_BENCHMARKS_PATH,
        help=f"Path to benchmarks JSON file (default: {DEFAULT_BENCHMARKS_PATH}).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output file path (prints to stdout when omitted).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    metrics = collect_release_metrics(
        reports_dir=args.reports_dir,
        benchmarks_path=args.benchmarks,
    )
    rendered = render_json(metrics) if args.format == "json" else render_markdown(metrics)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
