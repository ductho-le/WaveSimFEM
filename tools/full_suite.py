#!/usr/bin/env python3
"""Offline full-suite verification runner for WaveSimFEM (WS9.2 / Gates G6, G8, G9, G14, G15).

Runs on the local GPU workstation (Windows) and HPC GPU nodes (Linux) to emit a
machine-readable release-evidence report under ``reports/full_suite/<os>-<host>.json``
carrying exact ``HEAD``, ``HEAD:src``, and ``HEAD:tests`` git tree hashes.

Stages executed:
  1. Full ``pytest`` suite with line & branch coverage gate (G6: >= 90% line, >= 80% branch).
  2. Performance & memory benchmark regression gate against ``benchmarks/baseline.json``
     (G8: no regression > 5%, G9: memory audit telemetry).
  3. Documentation & ``notebooks/quickstart.ipynb`` execution check (G14).
  4. Optional-dependency environment matrix hooks via repeatable ``--extra-env NAME=CMD`` (G12).

Usage::

    # Full offline release verification:
    python tools/full_suite.py

    # With optional-dependency environments:
    python tools/full_suite.py \\
        --extra-env pyamg="conda run -n pyamg pytest -p no:cacheprovider -k amg" \\
        --extra-env oldest_torch="conda run -n ws_oldest pytest -p no:cacheprovider tests/verification/gradients"

    # Fast self-test (no heavy GPU suite):
    python tools/full_suite.py --quick-selftest --out /tmp/full_suite_selftest.json
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import re
import shlex
import socket
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE = REPO_ROOT / "benchmarks" / "baseline.json"
DEFAULT_NOTEBOOK = "notebooks/quickstart.ipynb"


# ---------------------------------------------------------------------------
# Provenance & Environment Helpers
# ---------------------------------------------------------------------------
def _safe_slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", text.strip()).strip("-")
    return slug.lower() or "host"


def default_report_path(repo_root: Path = REPO_ROOT) -> Path:
    os_name = _safe_slug(platform.system() or sys.platform)
    host = _safe_slug(socket.gethostname() or "unknown")
    return repo_root / "reports" / "full_suite" / f"{os_name}-{host}.json"


def git_tree_hashes(repo_root: Path = REPO_ROOT) -> dict[str, str | None]:
    """Return ``HEAD``, ``HEAD:src``, and ``HEAD:tests`` git hashes for Gate G15."""
    out: dict[str, str | None] = {"head": None, "src_tree": None, "tests_tree": None}
    for key, ref in (("head", "HEAD"), ("src_tree", "HEAD:src"), ("tests_tree", "HEAD:tests")):
        try:
            proc = subprocess.run(
                ["git", "rev-parse", ref],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                out[key] = proc.stdout.strip()
        except OSError:
            pass
    return out


def _dist_version(*candidates: str) -> str | None:
    for dist in candidates:
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _probe_gpu(*, probe_cuda: bool = True) -> dict[str, Any]:
    info: dict[str, Any] = {
        "available": False,
        "probed": bool(probe_cuda),
        "count": 0,
        "name": None,
        "cuda_runtime": None,
        "vram_gb": None,
    }
    if not probe_cuda:
        return info
    with contextlib.suppress(ImportError, RuntimeError, OSError, AttributeError):
        from wavesimfem.device import ensure_cuda_dll_directories

        ensure_cuda_dll_directories()
        import cupy as cp

        if cp.cuda.is_available():
            cnt = int(cp.cuda.runtime.getDeviceCount())
            info["count"] = cnt
            if cnt > 0:
                props = cp.cuda.runtime.getDeviceProperties(0)
                raw_name = props["name"]
                info["available"] = True
                info["name"] = (
                    raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
                )
                info["vram_gb"] = round(float(props["totalGlobalMem"]) / (1024.0**3), 2)
                rt = int(cp.cuda.runtime.runtimeGetVersion())
                info["cuda_runtime"] = f"{rt // 1000}.{(rt % 1000) // 10}"
    return info


def collect_environment(*, probe_cuda: bool = True) -> dict[str, Any]:
    ram_total_gb: float | None = None
    try:
        import psutil

        ram_total_gb = round(float(psutil.virtual_memory().total) / (1024.0**3), 2)
    except ImportError:
        pass

    libs = {
        "wavesimfem": _dist_version("wavesimfem"),
        "python": platform.python_version(),
        "numpy": _dist_version("numpy"),
        "scipy": _dist_version("scipy"),
        "cupy": _dist_version("cupy", "cupy-cuda12x", "cupy-cuda11x"),
        "torch": _dist_version("torch"),
        "gmsh": _dist_version("gmsh"),
        "mpi4py": _dist_version("mpi4py"),
        "pyamg": _dist_version("pyamg"),
        "pytest": _dist_version("pytest"),
        "pytest_cov": _dist_version("pytest-cov"),
    }
    return {
        "os": platform.system(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "ram_total_gb": ram_total_gb,
        "gpu": _probe_gpu(probe_cuda=probe_cuda),
        "libraries": libs,
    }


# ---------------------------------------------------------------------------
# Pure Evaluation Helpers (unit-tested directly)
# ---------------------------------------------------------------------------
def parse_junit_xml(junit_path: Path) -> dict[str, Any]:
    """Extract test counts and elapsed time from a pytest JUnit XML report."""
    if not junit_path.is_file():
        return {"tests": 0, "failures": 0, "errors": 0, "skipped": 0, "time_s": 0.0}
    root = ET.parse(junit_path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    tests = sum(int(s.attrib.get("tests", 0)) for s in suites)
    failures = sum(int(s.attrib.get("failures", 0)) for s in suites)
    errors = sum(int(s.attrib.get("errors", 0)) for s in suites)
    skipped = sum(int(s.attrib.get("skipped", 0)) for s in suites)
    time_s = sum(float(s.attrib.get("time", 0.0)) for s in suites)
    passed_count = max(0, tests - failures - errors - skipped)
    return {
        "tests": tests,
        "passed_count": passed_count,
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
        "time_s": round(time_s, 3),
    }


def evaluate_coverage(
    coverage_json_path: Path | str,
    *,
    min_line_cov: float = 90.0,
    min_branch_cov: float = 80.0,
    enforce_gate: bool = True,
) -> dict[str, Any]:
    """Evaluate a ``pytest-cov`` JSON report against Gate G6 line and branch targets."""
    path = Path(coverage_json_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    totals = data.get("totals", {})

    num_stmts = int(totals.get("num_statements", 0))
    cov_lines = int(totals.get("covered_lines", 0))
    num_branches = int(totals.get("num_branches", 0))
    cov_branches = int(totals.get("covered_branches", 0))

    line_pct = (100.0 * cov_lines / num_stmts) if num_stmts > 0 else 0.0
    branch_pct = (100.0 * cov_branches / num_branches) if num_branches > 0 else 0.0
    total_denom = num_stmts + num_branches
    combined_pct = 100.0 * (cov_lines + cov_branches) / total_denom if total_denom > 0 else 0.0

    per_module: dict[str, dict[str, Any]] = {}
    for raw_name, file_entry in sorted(data.get("files", {}).items()):
        summary = file_entry.get("summary", {})
        f_stmts = int(summary.get("num_statements", 0))
        f_cov = int(summary.get("covered_lines", 0))
        f_br = int(summary.get("num_branches", 0))
        f_brcov = int(summary.get("covered_branches", 0))
        norm_name = str(raw_name).replace("\\", "/")
        per_module[norm_name] = {
            "num_statements": f_stmts,
            "covered_lines": f_cov,
            "line_pct": round((100.0 * f_cov / f_stmts) if f_stmts > 0 else 100.0, 2),
            "num_branches": f_br,
            "covered_branches": f_brcov,
            "branch_pct": round((100.0 * f_brcov / f_br) if f_br > 0 else 100.0, 2),
        }

    failures: list[str] = []
    if num_stmts <= 0:
        failures.append("no statements measured (num_statements == 0)")
    elif line_pct < min_line_cov:
        failures.append(f"line coverage {line_pct:.2f}% < {min_line_cov:.2f}%")
    if num_branches <= 0:
        failures.append("no branches measured (num_branches == 0)")
    elif branch_pct < min_branch_cov:
        failures.append(f"branch coverage {branch_pct:.2f}% < {min_branch_cov:.2f}%")
    gate_ok = len(failures) == 0

    return {
        "passed": bool(gate_ok) if enforce_gate else True,
        "gate_enforced": bool(enforce_gate),
        "gate_met": bool(gate_ok),
        "skipped": False,
        "min_line_cov": float(min_line_cov),
        "min_branch_cov": float(min_branch_cov),
        "num_statements": num_stmts,
        "covered_lines": cov_lines,
        "line_pct": round(line_pct, 2),
        "num_branches": num_branches,
        "covered_branches": cov_branches,
        "branch_pct": round(branch_pct, 2),
        "combined_pct": round(combined_pct, 2),
        "failures": failures,
        "module_count": len(per_module),
        "per_module": per_module,
    }


def compare_benchmarks(
    baseline_data: dict[str, Any],
    current_data: dict[str, Any],
    *,
    max_regression_pct: float = 5.0,
    setup_noise_floor_s: float = 0.01,
    allow_missing: bool = False,
) -> dict[str, Any]:
    """Compare current benchmarks against ``benchmarks/baseline.json`` (Gate G8 & G9).

    Flags any benchmark whose primary timing metric (``ms_per_step`` for solver
    benchmarks, or ``setup_s`` when ``ms_per_step`` is ``None`` and baseline
    ``setup_s >= setup_noise_floor_s``) slows down by more than
    ``max_regression_pct`` percent.
    """
    base_by_key = {str(row["key"]): row for row in baseline_data.get("benchmarks", [])}
    cur_by_key = {str(row["key"]): row for row in current_data.get("benchmarks", [])}
    cur_has_gpu = bool(current_data.get("environment", {}).get("gpu", {}).get("available", True))

    deltas: list[dict[str, Any]] = []
    regressions: list[dict[str, Any]] = []
    workload_mismatches: list[dict[str, Any]] = []
    invalid_metrics: list[dict[str, Any]] = []
    missing_in_current: list[str] = []
    skipped_no_gpu: list[str] = []
    memory_audit: list[dict[str, Any]] = []

    for key, base in base_by_key.items():
        if key not in cur_by_key:
            dev = str(base.get("device", "cpu"))
            if dev.startswith("cuda") and not cur_has_gpu:
                skipped_no_gpu.append(key)
            else:
                missing_in_current.append(key)
            continue

        cur = cur_by_key[key]
        for field in ("category", "device", "precision", "ndofs", "n_steps"):
            if field in base and field in cur and base[field] != cur[field]:
                workload_mismatches.append(
                    {
                        "key": key,
                        "field": field,
                        "baseline": base[field],
                        "current": cur[field],
                    }
                )

        base_ms = base.get("ms_per_step")
        cur_ms = cur.get("ms_per_step")
        noise_ignored = False

        if (base_ms is None) != (cur_ms is None):
            invalid_metrics.append(
                {
                    "key": key,
                    "reason": (
                        f"ms_per_step presence mismatch: baseline={base_ms!r}, current={cur_ms!r}"
                    ),
                }
            )
            continue

        if base_ms is not None and cur_ms is not None:
            metric = "ms_per_step"
            bval = float(base_ms)
            cval = float(cur_ms)
        else:
            metric = "setup_s"
            bval = float(base.get("setup_s", 0.0))
            cval = float(cur.get("setup_s", 0.0))
            if bval < setup_noise_floor_s:
                noise_ignored = True

        if not math.isfinite(bval) or not math.isfinite(cval) or bval < 0.0 or cval < 0.0:
            invalid_metrics.append(
                {
                    "key": key,
                    "metric": metric,
                    "reason": f"non-finite or negative timing: baseline={bval!r}, current={cval!r}",
                }
            )
            continue

        delta_pct = 100.0 * (cval - bval) / max(bval, 1e-12)
        regressed = (not noise_ignored) and (delta_pct > max_regression_pct)

        entry = {
            "key": key,
            "metric": metric,
            "baseline": round(bval, 6),
            "current": round(cval, 6),
            "delta_pct": round(delta_pct, 3),
            "noise_floor_ignored": noise_ignored,
            "regressed": regressed,
        }
        deltas.append(entry)
        if regressed:
            regressions.append(entry)

        preflight_mb = cur.get("preflight_mem_est_mb")
        if preflight_mb is not None and float(preflight_mb) > 0.0:
            is_gpu = str(cur.get("device", "cpu")).startswith("cuda")
            measured_mb = float(
                cur.get("peak_vram_mb", 0.0) if is_gpu else cur.get("ram_delta_mb", 0.0)
            )
            mem_err_pct = 100.0 * (measured_mb - float(preflight_mb)) / float(preflight_mb)
            memory_audit.append(
                {
                    "key": key,
                    "device": cur.get("device", "cpu"),
                    "preflight_mem_est_mb": round(float(preflight_mb), 3),
                    "measured_mb": round(measured_mb, 3),
                    "delta_pct": round(mem_err_pct, 2),
                }
            )

    active_compared = sum(1 for d in deltas if not d["noise_floor_ignored"])
    missing_ok = bool(allow_missing) or (len(missing_in_current) == 0)
    passed = (
        len(base_by_key) > 0
        and active_compared > 0
        and len(regressions) == 0
        and len(workload_mismatches) == 0
        and len(invalid_metrics) == 0
        and missing_ok
    )
    return {
        "passed": passed,
        "skipped": False,
        "allow_missing": bool(allow_missing),
        "max_regression_pct": float(max_regression_pct),
        "compared_count": len(deltas),
        "active_compared_count": active_compared,
        "regression_count": len(regressions),
        "regressions": regressions,
        "workload_mismatches": workload_mismatches,
        "invalid_metrics": invalid_metrics,
        "missing_in_current": missing_in_current,
        "skipped_no_gpu": skipped_no_gpu,
        "deltas": deltas,
        "memory_audit": memory_audit,
    }


def parse_extra_env(spec: str) -> tuple[str, str]:
    """Parse ``NAME=CMD`` into ``(name, cmd)``."""
    if "=" not in spec:
        raise ValueError(f"Invalid --extra-env {spec!r}; expected NAME=CMD")
    name, cmd = spec.split("=", 1)
    name = name.strip()
    cmd = cmd.strip()
    if not name or not cmd:
        raise ValueError(f"Invalid --extra-env {spec!r}; both NAME and CMD must be non-empty")
    return name, cmd


# ---------------------------------------------------------------------------
# Stage Runners
# ---------------------------------------------------------------------------
def _run_pytest_stage(
    *,
    repo_root: Path,
    tmp_dir: Path,
    extra_pytest_args: list[str],
    run_coverage: bool,
    min_line_cov: float,
    min_branch_cov: float,
    quick_selftest: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    junit_path = tmp_dir / "junit.xml"
    cov_json_path = tmp_dir / "coverage.json"
    cov_data_file = tmp_dir / ".coverage"

    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        f"--junitxml={junit_path}",
    ]
    if run_coverage:
        cmd.extend(
            [
                "--cov=wavesimfem",
                "--cov-branch",
                f"--cov-report=json:{cov_json_path}",
                "--cov-report=term",
            ]
        )
    if quick_selftest and not extra_pytest_args:
        cmd.extend(["tests/unit/test_units_sources.py", "-q"])
    else:
        cmd.extend(extra_pytest_args)

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["COVERAGE_FILE"] = str(cov_data_file)
    env.setdefault("MPLBACKEND", "Agg")

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    counts = parse_junit_xml(junit_path)
    pytest_ok = proc.returncode == 0

    pytest_result: dict[str, Any] = {
        "passed": pytest_ok,
        "returncode": int(proc.returncode),
        "duration_s": round(elapsed, 3),
        "command": cmd,
        **counts,
    }
    if not pytest_ok:
        pytest_result["stdout_tail"] = proc.stdout[-2000:]
        pytest_result["stderr_tail"] = proc.stderr[-2000:]

    if not run_coverage:
        cov_result: dict[str, Any] = {
            "passed": True,
            "skipped": True,
            "gate_enforced": False,
        }
    elif cov_json_path.is_file():
        cov_result = evaluate_coverage(
            cov_json_path,
            min_line_cov=min_line_cov,
            min_branch_cov=min_branch_cov,
            enforce_gate=not quick_selftest,
        )
    else:
        cov_result = {
            "passed": False,
            "skipped": False,
            "gate_enforced": not quick_selftest,
            "error": "pytest-cov did not emit coverage.json (is pytest-cov installed?)",
        }

    return pytest_result, cov_result


def _run_benchmarks_stage(
    *,
    repo_root: Path,
    tmp_dir: Path,
    baseline_path: Path,
    max_regression_pct: float,
    bench_repeats: int,
    bench_only: list[str],
    quick_selftest: bool,
) -> dict[str, Any]:
    if not baseline_path.is_file():
        return {
            "passed": False,
            "skipped": False,
            "baseline_path": str(baseline_path),
            "error": f"Baseline benchmark file not found: {baseline_path}",
        }

    baseline_data = json.loads(baseline_path.read_text(encoding="utf-8"))

    if quick_selftest:
        res = compare_benchmarks(
            baseline_data, baseline_data, max_regression_pct=max_regression_pct
        )
        res["mode"] = "quick_selftest"
        res["baseline_path"] = str(baseline_path)
        return res

    current_path = tmp_dir / "benchmarks_current.json"
    cmd = [
        sys.executable,
        str(repo_root / "tools" / "run_benchmarks.py"),
        "--output",
        str(current_path),
        "--repeats",
        str(bench_repeats),
    ]
    for key in bench_only:
        cmd.extend(["--only", key])

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0 or not current_path.is_file():
        return {
            "passed": False,
            "skipped": False,
            "baseline_path": str(baseline_path),
            "duration_s": round(elapsed, 3),
            "returncode": int(proc.returncode),
            "error": "tools/run_benchmarks.py failed",
            "stderr_tail": proc.stderr[-2000:],
        }

    current_data = json.loads(current_path.read_text(encoding="utf-8"))
    initial_res = compare_benchmarks(
        baseline_data,
        current_data,
        max_regression_pct=max_regression_pct,
        allow_missing=bool(bench_only),
    )
    res = initial_res

    retried_records: list[dict[str, Any]] = []
    if res["regressions"]:
        flagged_keys = [str(r["key"]) for r in res["regressions"]]
        initial_by_key = {str(r["key"]): r for r in res["regressions"]}
        retry_path = tmp_dir / "benchmarks_retry.json"
        retry_cmd = [
            sys.executable,
            str(repo_root / "tools" / "run_benchmarks.py"),
            "--output",
            str(retry_path),
            "--repeats",
            str(bench_repeats),
        ]
        for key in flagged_keys:
            retry_cmd.extend(["--only", key])
        retry_proc = subprocess.run(
            retry_cmd,
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if retry_proc.returncode == 0 and retry_path.is_file():
            retry_data = json.loads(retry_path.read_text(encoding="utf-8"))
            retry_by_key = {str(row["key"]): row for row in retry_data.get("benchmarks", [])}
            merged_rows = [
                retry_by_key.get(str(row["key"]), row) for row in current_data.get("benchmarks", [])
            ]
            current_data = {**current_data, "benchmarks": merged_rows}
            res = compare_benchmarks(
                baseline_data,
                current_data,
                max_regression_pct=max_regression_pct,
                allow_missing=bool(bench_only),
            )
            confirm_by_key = {str(d["key"]): d for d in res["deltas"]}
            for key in flagged_keys:
                if key in confirm_by_key:
                    init_rec = initial_by_key[key]
                    conf_rec = confirm_by_key[key]
                    retried_records.append(
                        {
                            "key": key,
                            "metric": init_rec["metric"],
                            "baseline": init_rec["baseline"],
                            "initial_current": init_rec["current"],
                            "initial_delta_pct": init_rec["delta_pct"],
                            "confirm_current": conf_rec["current"],
                            "confirm_delta_pct": conf_rec["delta_pct"],
                            "still_regressed": bool(conf_rec["regressed"]),
                        }
                    )

    elapsed = time.perf_counter() - t0
    res["mode"] = "full"
    res["baseline_path"] = str(baseline_path)
    res["duration_s"] = round(elapsed, 3)
    res["initial_deltas"] = list(initial_res["deltas"])
    res["initial_regressions"] = list(initial_res["regressions"])
    res["retried"] = retried_records
    return res


def run_docs_check(
    repo_root: Path = REPO_ROOT,
    *,
    notebook_relpath: str = DEFAULT_NOTEBOOK,
    quick: bool = False,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Validate ``notebooks/quickstart.ipynb`` and README examples (Gate G14)."""
    t0 = time.perf_counter()
    nb_path = repo_root / notebook_relpath
    if not nb_path.is_file():
        return {
            "passed": False,
            "skipped": False,
            "mode": "quick_syntax" if quick else "execute",
            "notebook": notebook_relpath,
            "error": f"Notebook not found: {nb_path}",
        }

    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "passed": False,
            "skipped": False,
            "mode": "quick_syntax" if quick else "execute",
            "notebook": notebook_relpath,
            "error": f"Failed to parse notebook JSON: {exc}",
        }

    code_cells: list[str] = []
    for idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        raw_src = cell.get("source", "")
        src = "".join(raw_src) if isinstance(raw_src, list) else str(raw_src)
        try:
            compile(src, f"{notebook_relpath}#cell{idx}", "exec")
        except SyntaxError as exc:
            return {
                "passed": False,
                "skipped": False,
                "mode": "quick_syntax" if quick else "execute",
                "notebook": notebook_relpath,
                "error": f"SyntaxError in cell {idx}: {exc}",
            }
        code_cells.append(src)

    readme_path = repo_root / "README.md"
    readme_yaml_blocks = 0
    if readme_path.is_file():
        readme_text = readme_path.read_text(encoding="utf-8")
        for block in re.findall(r"```yaml\r?\n(.*?)\r?\n```", readme_text, re.DOTALL):
            try:
                yaml.safe_load(block)
            except yaml.YAMLError as exc:
                return {
                    "passed": False,
                    "skipped": False,
                    "mode": "quick_syntax" if quick else "execute",
                    "notebook": notebook_relpath,
                    "error": f"Invalid YAML snippet in README.md: {exc}",
                }
            readme_yaml_blocks += 1

    if quick:
        return {
            "passed": True,
            "skipped": False,
            "mode": "quick_syntax",
            "notebook": notebook_relpath,
            "cells_checked": len(code_cells),
            "readme_yaml_blocks": readme_yaml_blocks,
            "duration_s": round(time.perf_counter() - t0, 3),
        }

    # Full execution mode: prefer pytest --nbmake if installed, else isolated cell runner
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MPLBACKEND"] = "Agg"

    use_nbmake = importlib.util.find_spec("nbmake") is not None
    if use_nbmake:
        nb_cmd = [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "--nbmake",
            str(nb_path),
        ]
        nb_mode = "pytest_nbmake"
    else:
        runner_code = (
            "import json, pathlib, matplotlib\n"
            "matplotlib.use('Agg')\n"
            "import matplotlib.pyplot as plt\n"
            "plt.show = lambda *a, **k: None\n"
            f"nb = json.loads(pathlib.Path({str(nb_path)!r}).read_text(encoding='utf-8'))\n"
            "ns = {}\n"
            "for i, cell in enumerate(nb.get('cells', [])):\n"
            "    if cell.get('cell_type') == 'code':\n"
            "        src = ''.join(cell.get('source', [])) if isinstance(cell.get('source'), list) "
            "else str(cell.get('source', ''))\n"
            "        exec(compile(src, f'quickstart.ipynb#cell{i}', 'exec'), ns)\n"
        )
        nb_cmd = [sys.executable, "-c", runner_code]
        nb_mode = "subprocess_exec"

    with tempfile.TemporaryDirectory(prefix="wavesim_nb_") as nb_tmp:
        nb_env = dict(env)
        nb_env["TMP"] = nb_tmp
        nb_env["TEMP"] = nb_tmp
        nb_env["TMPDIR"] = nb_tmp
        try:
            nb_proc = subprocess.run(
                nb_cmd,
                cwd=repo_root,
                env=nb_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            nb_ok = nb_proc.returncode == 0
            nb_err = nb_proc.stderr[-1500:] if not nb_ok else ""
        except subprocess.TimeoutExpired:
            nb_ok = False
            nb_err = f"Notebook execution timed out after {timeout_s}s"

    # Also verify README snippets via tests/unit/test_readme.py if present
    readme_test = repo_root / "tests" / "unit" / "test_readme.py"
    readme_ok = True
    readme_err = ""
    if readme_test.is_file():
        r_proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", str(readme_test), "-q"],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        readme_ok = r_proc.returncode == 0
        if not readme_ok:
            readme_err = (r_proc.stdout + "\n" + r_proc.stderr)[-1500:]

    res: dict[str, Any] = {
        "passed": bool(nb_ok and readme_ok),
        "skipped": False,
        "mode": nb_mode,
        "notebook": notebook_relpath,
        "cells_checked": len(code_cells),
        "notebook_passed": nb_ok,
        "readme_passed": readme_ok,
        "readme_yaml_blocks": readme_yaml_blocks,
        "duration_s": round(time.perf_counter() - t0, 3),
    }
    if nb_err:
        res["notebook_error"] = nb_err
    if readme_err:
        res["readme_error"] = readme_err
    return res


def run_extra_envs(
    specs: list[str],
    *,
    cwd: Path = REPO_ROOT,
    timeout_s: float = 1800.0,
) -> dict[str, Any]:
    """Run optional-dependency matrix hooks specified via ``--extra-env NAME=CMD``."""
    runs: list[dict[str, Any]] = []
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    for spec in specs:
        name, cmd = parse_extra_env(spec)
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            elapsed = time.perf_counter() - t0
            ok = proc.returncode == 0
            entry: dict[str, Any] = {
                "name": name,
                "command": cmd,
                "returncode": int(proc.returncode),
                "duration_s": round(elapsed, 3),
                "passed": ok,
            }
            if not ok:
                entry["stdout_tail"] = proc.stdout[-1000:]
                entry["stderr_tail"] = proc.stderr[-1000:]
            runs.append(entry)
        except subprocess.TimeoutExpired:
            runs.append(
                {
                    "name": name,
                    "command": cmd,
                    "returncode": None,
                    "duration_s": timeout_s,
                    "passed": False,
                    "error": f"Extra environment {name!r} timed out after {timeout_s}s",
                }
            )
    return {"passed": all(r["passed"] for r in runs), "runs": runs}


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON report path (default: reports/full_suite/<os>-<host>.json)",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=DEFAULT_BASELINE,
        help="Path to benchmarks/baseline.json for Gate G8 comparison",
    )
    parser.add_argument(
        "--max-regression-pct",
        type=float,
        default=5.0,
        help="Maximum allowed benchmark slowdown percent vs baseline (Gate G8, default: 5.0)",
    )
    parser.add_argument(
        "--min-line-cov",
        type=float,
        default=90.0,
        help="Minimum line coverage percent on src/wavesimfem (Gate G6, default: 90.0)",
    )
    parser.add_argument(
        "--min-branch-cov",
        type=float,
        default=80.0,
        help="Minimum branch coverage percent on src/wavesimfem (Gate G6, default: 80.0)",
    )
    parser.add_argument(
        "--pytest-args",
        default="",
        help="Additional arguments forwarded to pytest (quoted string)",
    )
    parser.add_argument(
        "--bench-repeats",
        type=int,
        default=5,
        help="Warm repeats per benchmark case (default: 5)",
    )
    parser.add_argument(
        "--bench-only",
        action="append",
        default=[],
        help="Restrict benchmark run to named key(s) (repeatable)",
    )
    parser.add_argument("--skip-coverage", action="store_true", help="Skip coverage collection")
    parser.add_argument("--skip-benchmarks", action="store_true", help="Skip benchmark gate")
    parser.add_argument("--skip-docs", action="store_true", help="Skip notebook & README check")
    parser.add_argument(
        "--extra-env",
        action="append",
        default=[],
        metavar="NAME=CMD",
        help="Repeatable optional-dependency test hook (e.g. pyamg='conda run -n pyamg pytest')",
    )
    parser.add_argument(
        "--quick-selftest",
        action="store_true",
        help="Run fast end-to-end self-test (single fast test + syntax docs check + schema verify)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Validate --extra-env syntax up front before running long stages
    for spec in args.extra_env:
        parse_extra_env(spec)

    out_path = (args.out if args.out is not None else default_report_path(REPO_ROOT)).resolve()
    extra_pytest_args = shlex.split(args.pytest_args) if args.pytest_args.strip() else []

    t_all = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="wavesim_full_suite_") as tmp_str:
        tmp_dir = Path(tmp_str)

        pytest_res, cov_res = _run_pytest_stage(
            repo_root=REPO_ROOT,
            tmp_dir=tmp_dir,
            extra_pytest_args=extra_pytest_args,
            run_coverage=not args.skip_coverage,
            min_line_cov=float(args.min_line_cov),
            min_branch_cov=float(args.min_branch_cov),
            quick_selftest=bool(args.quick_selftest),
        )

        if args.skip_benchmarks:
            bench_res: dict[str, Any] = {"passed": True, "skipped": True}
        else:
            bench_res = _run_benchmarks_stage(
                repo_root=REPO_ROOT,
                tmp_dir=tmp_dir,
                baseline_path=args.baseline,
                max_regression_pct=float(args.max_regression_pct),
                bench_repeats=int(args.bench_repeats),
                bench_only=list(args.bench_only),
                quick_selftest=bool(args.quick_selftest),
            )

        if args.skip_docs:
            docs_res: dict[str, Any] = {"passed": True, "skipped": True}
        else:
            docs_res = run_docs_check(repo_root=REPO_ROOT, quick=bool(args.quick_selftest))

        extra_res = run_extra_envs(list(args.extra_env), cwd=REPO_ROOT)

    total_s = time.perf_counter() - t_all
    hashes = git_tree_hashes(REPO_ROOT)
    overall_passed = all(
        bool(section["passed"]) for section in (pytest_res, cov_res, bench_res, docs_res, extra_res)
    )

    report = {
        "schema_version": 1,
        "report_kind": "full_suite",
        "quick_selftest": bool(args.quick_selftest),
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "total_duration_s": round(total_s, 3),
        "git_commit": hashes["head"],
        "git_src_tree": hashes["src_tree"],
        "git_tests_tree": hashes["tests_tree"],
        "environment": collect_environment(probe_cuda=not args.quick_selftest),
        "pytest": pytest_res,
        "coverage": cov_res,
        "benchmarks": bench_res,
        "docs": docs_res,
        "extra_envs": extra_res,
        "passed": overall_passed,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "full_suite_report": str(out_path),
                "passed": overall_passed,
                "pytest_passed": pytest_res["passed"],
                "coverage_passed": cov_res["passed"],
                "benchmarks_passed": bench_res["passed"],
                "docs_passed": docs_res["passed"],
                "extra_envs_passed": extra_res["passed"],
            }
        )
    )
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
