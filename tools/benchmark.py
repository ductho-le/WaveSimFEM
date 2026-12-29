#!/usr/bin/env python3
"""Run a configured WaveSimFEM case and record timing, peak RSS, and provenance.

Use a fresh output directory for each invocation. RSS is the operating-system
process-lifetime high-water mark (host memory only), not a GPU allocation
measurement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

try:
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None  # type: ignore[assignment]


def _windows_peak_working_set_bytes() -> int:
    """Return process peak working set in bytes on Windows via psutil or Win32 API."""
    try:
        import psutil

        mi = psutil.Process().memory_info()
        val = getattr(mi, "peak_wset", None)
        return int(mi.rss if val is None else val)
    except ImportError:
        pass

    import ctypes
    from ctypes import wintypes

    class _ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    pmc = _ProcessMemoryCounters()
    pmc.cb = ctypes.sizeof(pmc)
    windll_cls = getattr(ctypes, "WinDLL", None)
    if windll_cls is None:
        raise RuntimeError("WinDLL is unavailable on this platform")
    kernel32 = windll_cls("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    handle = kernel32.GetCurrentProcess()
    if not kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
        raise RuntimeError("K32GetProcessMemoryInfo failed while querying Windows peak RSS")
    return int(pmc.PeakWorkingSetSize)


def peak_rss_bytes(value: float | None = None, system: str | None = None) -> int:
    """Normalize process peak RSS bytes across macOS, Linux, and Windows hosts."""
    target_system = system or platform.system()
    if target_system not in {"Darwin", "Linux", "Windows"}:
        raise RuntimeError(f"Peak RSS units are not defined for this platform: {target_system}")
    if value is None:
        if target_system == "Windows":
            return _windows_peak_working_set_bytes()
        if resource is None:
            return 0
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    scale = 1024 if target_system == "Linux" else 1
    return int(value * scale)


_RESERVED_OVERRIDES = frozenset({"output_dir", "run_postprocess", "write_vtk", "write_vtx"})


def parse_override(text: str) -> tuple[str, object]:
    """Parse a flat config key and JSON value; config validation owns the schema."""
    key, separator, value = text.partition("=")
    if not separator or not key.strip():
        raise argparse.ArgumentTypeError("Expected KEY=JSON_VALUE, for example duration=1e-5")
    clean_key = key.strip()
    if clean_key in _RESERVED_OVERRIDES:
        raise argparse.ArgumentTypeError(
            f"Override key {clean_key!r} is managed by the benchmark harness"
        )
    try:
        return clean_key, json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"Invalid JSON override {text!r}: {exc.msg}") from exc


def summarize_ranks(ranks: list[dict]) -> dict:
    """Keep per-node peaks meaningful across process rows."""
    by_host: dict[str, int] = {}
    for row in ranks:
        by_host[row["hostname"]] = by_host.get(row["hostname"], 0) + row["peak_rss_bytes"]
    return {
        "mpi_ranks": len(ranks),
        "hosts": sorted(by_host),
        "wall_seconds_max": max(row["wall_seconds"] for row in ranks),
        "peak_rss_bytes_max_rank": max(row["peak_rss_bytes"] for row in ranks),
        "peak_rss_bytes_sum_rank_peaks_upper_bound": sum(by_host.values()),
        "peak_rss_bytes_by_host_upper_bound": by_host,
    }


def write_report(path: Path, report: dict) -> None:
    """Publish a complete JSON report, leaving an existing report intact on failure."""
    from wavesimfem.storage import atomic_output

    with atomic_output(path) as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", "-c", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True, help="New benchmark directory")
    result.add_argument(
        "--set",
        dest="overrides",
        type=parse_override,
        action="append",
        default=[],
        metavar="KEY=JSON",
    )
    result.add_argument(
        "--external-baseline",
        type=Path,
        default=None,
        help="Optional external baseline JSON (e.g. from benchmarks_fenicsx/) to embed for reference",
    )
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    from wavesimfem._launcher import THREAD_ENV_VARS, cap_blas_threads

    cap_blas_threads()
    import numpy as np
    import yaml

    from wavesimfem import load_config, parse_and_resolve_config, run_simulation, set_verbosity
    from wavesimfem.config import flatten_config

    output = args.output.resolve()
    cfg = flatten_config(load_config(str(args.config)))
    cfg.update(dict(args.overrides))
    cfg.pop("write_vtx", None)
    # Benchmark cost excludes plotting and VTK snapshots; output archives are included.
    cfg.update(output_dir=str(output / "simulation"), run_postprocess=False, write_vtk=False)
    parse_and_resolve_config(custom_cfg=dict(cfg))
    external_baseline = (
        json.loads(args.external_baseline.read_text(encoding="utf-8"))
        if args.external_baseline is not None
        else None
    )
    config_sha = hashlib.sha256(args.config.read_bytes()).hexdigest()
    output.mkdir(parents=True, exist_ok=False)

    set_verbosity("WARNING")
    baseline_rss = peak_rss_bytes() if platform.system() in {"Darwin", "Linux", "Windows"} else 0
    started = time.perf_counter()
    archive, _simulation_dir = run_simulation(cfg=cfg)
    wall = time.perf_counter() - started
    rss_now = peak_rss_bytes() if platform.system() in {"Darwin", "Linux", "Windows"} else 0

    host = socket.gethostname()
    row = {
        "rank": 0,
        "hostname": host,
        "pid": os.getpid(),
        "wall_seconds": wall,
        "peak_rss_bytes": rss_now,
        "baseline_peak_rss_bytes": baseline_rss,
        "thread_environment": {key: os.environ.get(key) for key in THREAD_ENV_VARS},
        "cpu_affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
    }
    ranks = [row]

    with np.load(archive, allow_pickle=False) as data:
        saved = yaml.safe_load(str(data["simulation_config_yaml"]))
    report: dict[str, object] = {
        "schema_version": 2,
        "configuration_file": str(args.config.resolve()),
        "configuration_file_sha256": config_sha,
        "overrides": dict(args.overrides),
        "effective_configuration": saved,
        "archive": str(Path(archive).resolve()),
        "archive_bytes": Path(archive).stat().st_size,
        "platform": platform.platform(),
        "python_executable": sys.executable,
        "measurement": {
            "includes": "FEM setup, solve, and output archive; no plots or VTK snapshots",
            "peak_rss": "OS process-lifetime host-memory high-water mark; excludes GPU memory",
            "cache_state": "Uncontrolled: repeat fresh processes and report cold/warm runs separately",
        },
        "summary": summarize_ranks(ranks),
        "ranks": ranks,
    }
    if external_baseline is not None:
        report["external_baseline"] = external_baseline
    write_report(output / "benchmark.json", report)
    print(json.dumps({"benchmark": str(output / "benchmark.json"), **report["summary"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
