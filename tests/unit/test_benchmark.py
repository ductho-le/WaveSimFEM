"""Benchmark reports preserve units, rank attribution, and valid atomic JSON."""

import argparse
import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "benchmark", Path(__file__).resolve().parents[2] / "tools" / "benchmark.py"
)
benchmark = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(benchmark)


def test_peak_rss_units_are_platform_specific():
    assert benchmark.peak_rss_bytes(1234, "Darwin") == 1234
    assert benchmark.peak_rss_bytes(1234, "Linux") == 1234 * 1024
    assert benchmark.peak_rss_bytes(1234, "Windows") == 1234
    with pytest.raises(RuntimeError, match="units are not defined"):
        benchmark.peak_rss_bytes(1234, "Unknown")


def test_report_distinguishes_node_and_rank_peaks():
    rows = [
        dict(hostname="node-a", peak_rss_bytes=100, wall_seconds=5),
        dict(hostname="node-b", peak_rss_bytes=150, wall_seconds=6),
        dict(hostname="node-a", peak_rss_bytes=120, wall_seconds=4),
    ]
    summary = benchmark.summarize_ranks(rows)
    assert summary["hosts"] == ["node-a", "node-b"]
    assert summary["mpi_ranks"] == 3
    assert summary["wall_seconds_max"] == 6
    assert summary["peak_rss_bytes_max_rank"] == 150
    assert summary["peak_rss_bytes_by_host_upper_bound"] == {"node-a": 220, "node-b": 150}
    assert summary["peak_rss_bytes_sum_rank_peaks_upper_bound"] == 370


@pytest.mark.parametrize("text", ["duration", "=2", "duration=1 ns", "duration="])
def test_override_requires_json_value(text):
    with pytest.raises(argparse.ArgumentTypeError):
        benchmark.parse_override(text)


def test_override_preserves_numbers_strings_and_booleans():
    assert benchmark.parse_override("duration=2e-6") == ("duration", 2e-6)
    assert benchmark.parse_override('history_storage="disk"') == ("history_storage", "disk")
    assert benchmark.parse_override("compress_output=false") == ("compress_output", False)


def test_failed_serialization_leaves_existing_report_intact(tmp_path):
    path = tmp_path / "benchmark.json"
    benchmark.write_report(path, {"complete": True})
    with pytest.raises(ValueError, match=r"Out of range float values|NaN"):
        benchmark.write_report(path, {"invalid": float("nan")})
    assert json.loads(path.read_text()) == {"complete": True}
    assert list(tmp_path.iterdir()) == [path]


def _load_tool(name: str):
    import sys

    mod_name = f"_test_tool_{name}"
    path = Path(__file__).resolve().parents[2] / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return mod


def test_setup_bounds_uhex_times_actual_rq_computation_above_noise_floor():
    """PERF-F001: setup_bounds_3d_uhex_q3 times full curved-hex RQ computation, not cached float read."""
    pytest.importorskip("gmsh")
    from wavesimfem.matrix_free.unstructured_hex3d import unstructured_hex3d_bounds
    from wavesimfem.solvers import build_problem

    rb = _load_tool("run_benchmarks")
    cfg = rb._cfg_curved_hex_q3(
        h_sphere=0.0025, h_fluid=0.0035, n_steps=5, dt=5.0e-10, device="cpu"
    )
    model = build_problem(cfg)
    cached = unstructured_hex3d_bounds(model)
    recomputed = rb._recompute_uhex_certified_bounds(model)
    assert recomputed["stiffness"] == pytest.approx(cached["stiffness"], rel=1e-12)
    assert recomputed["dt_limit"] == pytest.approx(cached["dt_limit"], rel=1e-12)

    trial = rb._run_one_trial("setup_bounds_3d_uhex_q3")
    assert trial["setup_s"] > 0.01, (
        f"setup_bounds_3d_uhex_q3 timed {trial['setup_s']:.6f}s (below 0.01s noise floor)"
    )
    assert trial["extra"]["stiffness_bound"] == pytest.approx(cached["stiffness"], rel=1e-12)


def test_benchmark_harnesses_cap_openblas_threads_before_numpy_import(tmp_path):
    """PERF-F002: benchmark tools cap BLAS threads before importing NumPy and record thread_environment."""
    import os
    import subprocess
    import sys

    from wavesimfem._launcher import THREAD_ENV_VARS

    repo_root = Path(__file__).resolve().parents[2]
    clean_env = {k: v for k, v in os.environ.items() if k not in THREAD_ENV_VARS}
    clean_env["CUDA_VISIBLE_DEVICES"] = "-1"
    clean_env["PYTHONPATH"] = str(repo_root / "src")

    # 1. tools/benchmark.py caps BLAS threads inside main() before importing numpy
    cfg_path = tmp_path / "mini.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "geometry:",
                "  sensing_length: 0.02",
                "  absorb_length: 0.004",
                "structure:",
                "  mode: 1_layer",
                "  single_layer:",
                "    name: al",
                "    thickness: 0.002",
                "    material_model: isotropic",
                "    rho: 2700.0",
                "    E: 70.0e9",
                "    nu: 0.33",
                "mesh:",
                "  nx: 8",
                "  ny_per_region: [2]",
                "  degree: 1",
                "excitation:",
                "  source_kind: traction",
                "  source_type: ricker",
                "  f_center: 500000.0",
                "  traction_max: 100000.0",
                "  excitation_width: 0.002",
                "sensors:",
                "  observable: displacement",
                "  n_sensors: 2",
                "  sensor_offset: 0.004",
                "  sensor_pitch: 0.002",
                "solver:",
                "  type: explicit",
                "  engine: matrix_free",
                "  CFL: 0.7",
                "  duration: 2.0e-7",
                "  device: cpu",
                "postprocess:",
                "  run_postprocess: false",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_bench = tmp_path / "bench_out"
    probe_bench = (
        "import importlib.util, json, os, sys\n"
        f"spec = importlib.util.spec_from_file_location('bm', {str(repo_root / 'tools' / 'benchmark.py')!r})\n"
        "bm = importlib.util.module_from_spec(spec); spec.loader.exec_module(bm)\n"
        f"rc = bm.main(['-c', {str(cfg_path)!r}, '--output', {str(out_bench)!r}])\n"
        "assert rc == 0\n"
        "info = {}\n"
        "try:\n"
        "    import threadpoolctl\n"
        "    info['pools'] = [{'api': p.get('user_api'), 'n': p.get('num_threads')} for p in threadpoolctl.threadpool_info()]\n"
        "except ImportError:\n"
        "    info['pools'] = []\n"
        "info['env'] = {k: os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS')}\n"
        "print('PROBE_JSON:' + json.dumps(info))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_bench],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    marker = [ln for ln in proc.stdout.splitlines() if ln.startswith("PROBE_JSON:")][-1]
    payload = json.loads(marker.removeprefix("PROBE_JSON:"))
    assert all(v == "1" for v in payload["env"].values())
    for pool in payload["pools"]:
        if pool["api"] == "blas":
            assert pool["n"] == 1, f"Expected BLAS num_threads==1, got {pool}"

    # 2. tools/run_benchmarks.py caps all 6 thread env vars and records thread_environment
    out_rb = tmp_path / "rb_out.json"
    proc_rb = subprocess.run(
        [
            sys.executable,
            str(repo_root / "tools" / "run_benchmarks.py"),
            "--only",
            "setup_coloring_uhex_3d_q3",
            "--repeats",
            "1",
            "--output",
            str(out_rb),
        ],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_rb.returncode == 0, proc_rb.stderr + proc_rb.stdout
    rb_data = json.loads(out_rb.read_text(encoding="utf-8"))
    t_env = rb_data["environment"]["thread_environment"]
    assert set(t_env.keys()) == set(THREAD_ENV_VARS)
    assert all(t_env[k] == "1" for k in THREAD_ENV_VARS)

    # 3. tools/benchmark_matrix_free.py caps all 6 thread env vars before numpy import
    probe_bmf = (
        "import importlib.util, json, os, sys\n"
        f"spec = importlib.util.spec_from_file_location('bmf', {str(repo_root / 'tools' / 'benchmark_matrix_free.py')!r})\n"
        "bmf = importlib.util.module_from_spec(spec); sys.modules['bmf'] = bmf; spec.loader.exec_module(bmf)\n"
        "assert 'numpy' not in sys.modules\n"
        "bmf.cap_blas_threads()\n"
        "import numpy\n"
        "pools = []\n"
        "try:\n"
        "    import threadpoolctl\n"
        "    pools = [{'api': p.get('user_api'), 'n': p.get('num_threads')} for p in threadpoolctl.threadpool_info()]\n"
        "except ImportError:\n"
        "    pass\n"
        "print(json.dumps({'env': {k: os.environ.get(k) for k in bmf.THREAD_ENV_VARS}, 'pools': pools}))\n"
    )
    proc_bmf = subprocess.run(
        [sys.executable, "-c", probe_bmf],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bmf.returncode == 0, proc_bmf.stderr + proc_bmf.stdout
    bmf_info = json.loads(proc_bmf.stdout.strip().splitlines()[-1])
    assert all(v == "1" for v in bmf_info["env"].values())
    for pool in bmf_info["pools"]:
        if pool["api"] == "blas":
            assert pool["n"] == 1


def test_benchmark_reports_nonzero_windows_rss_and_complete_trial_telemetry(tmp_path):
    """PERF-F003: Windows peak RSS is non-zero; run_benchmarks records complete trials[] & median extra."""
    import platform

    if platform.system() == "Windows":
        assert benchmark.peak_rss_bytes() > 0

    rb = _load_tool("run_benchmarks")

    # Median aggregation of numeric extra fields (not trials[0])
    agg = rb._aggregate_extra(
        [
            {"extra": {"forward_s": 0.90, "backward_s": 0.10, "n_cells": 64, "solver": "pcg"}},
            {"extra": {"forward_s": 0.20, "backward_s": 0.50, "n_cells": 64, "solver": "pcg"}},
            {"extra": {"forward_s": 0.30, "backward_s": 0.40, "n_cells": 64, "solver": "pcg"}},
        ]
    )
    assert agg["forward_s"] == pytest.approx(0.30)
    assert agg["backward_s"] == pytest.approx(0.40)
    assert agg["n_cells"] == 64 and isinstance(agg["n_cells"], int)
    assert agg["solver"] == "pcg"

    out_path = tmp_path / "worker_rec.json"
    rc = rb._worker_main("setup_coloring_uhex_3d_q3", repeats=2, out_path=out_path)
    assert rc == 0
    rec = json.loads(out_path.read_text(encoding="utf-8"))
    assert rec["ram_delta_mb"] > 0.0
    assert len(rec["trials"]) == 2
    for tr in rec["trials"]:
        for field in (
            "ram_delta_mb",
            "trial_rss_delta_mb",
            "cupy_pool_mb",
            "torch_peak_vram_mb",
            "cuda_dev_delta_mb",
        ):
            assert field in tr


def test_roofline_uses_nonzero_field_and_benchmark3d_fails_closed_without_gpu():
    """PERF-F004: benchmark_3d fails closed without GPU & has no bare asserts; roofline uses non-constant field & real max_blocks_per_sm."""
    import ast
    import os
    import subprocess
    import sys

    import numpy as np

    repo_root = Path(__file__).resolve().parents[2]
    b3d_path = repo_root / "tools" / "benchmark_3d.py"
    b3d_src = b3d_path.read_text(encoding="utf-8")
    tree = ast.parse(b3d_src)
    assert not any(isinstance(node, ast.Assert) for node in ast.walk(tree)), (
        "tools/benchmark_3d.py must not rely on bare assert statements (stripped under python -O)"
    )
    assert "wavesimfem.__version__" in b3d_src
    assert 'res_leak.runtime.get("cuda_graphs")' in b3d_src

    env_nogpu = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONPATH": str(repo_root / "src")}
    p_fail = subprocess.run(
        [sys.executable, str(b3d_path), "--skip-leak"],
        env=env_nogpu,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_fail.returncode == 2
    assert "ERROR" in p_fail.stderr

    p_skip = subprocess.run(
        [sys.executable, str(b3d_path), "--skip-leak", "--allow-skip"],
        env=env_nogpu,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_skip.returncode == 0

    rf = _load_tool("roofline_3d")
    rf_src = (repo_root / "tools" / "roofline_3d.py").read_text(encoding="utf-8")
    assert "cp.ones(" not in rf_src
    fld_a = rf._make_nonconstant_field((4, 4, 4), np.float64, seed=101)
    fld_b = rf._make_nonconstant_field((4, 4, 4), np.float64, seed=101)
    assert np.array_equal(fld_a, fld_b)
    assert float(np.std(fld_a)) > 0.1

    class _FakeRuntime:
        def getDeviceProperties(self, _dev_id):
            return {
                "name": b"Synthetic Future GPU",
                "major": 99,
                "minor": 0,
                "multiProcessorCount": 80,
                "memoryClockRate": 1000000,
                "memoryBusWidth": 256,
                "clockRate": 1500000,
                "maxThreadsPerMultiProcessor": 2048,
                "maxBlocksPerMultiProcessor": 32,
                "sharedMemPerMultiprocessor": 102400,
                "regsPerMultiprocessor": 65536,
                "l2CacheSize": 4 * 1024 * 1024,
            }

    class _FakeCuPy:
        class cuda:
            runtime = _FakeRuntime()

    with pytest.warns(UserWarning, match="not in _CORES_PER_SM"):
        specs = rf._query_gpu_specs(_FakeCuPy(), 0)
    assert specs["cores_per_sm_estimated"] is True
    assert specs["max_blocks_per_sm"] == 32
    # 64-thread block on 2048-thread SM with 32 max blocks/SM achieves 100% occupancy (would be capped at 50% if hardcoded to 16)
    occ = rf._theoretical_occupancy(64, 16, 0, specs)
    assert occ == pytest.approx(1.0)
