#!/usr/bin/env python3
"""Reproducible CPU/GPU benchmark suite and publication figure generator for WaveSimFEM.

Benchmarks the structured Q1/Q2 matrix-free explicit engine (classical RK4 and opt-in
``central_diff`` leapfrog with lagged damping, FP64 and FP32, Gershgorin and Lanczos bounds,
CUDA Graphs) head-to-head against pure-SciPy/CuPy assembled CSR on GPU (FP64 &
matched FP32) and CPU across five canonical problems spanning 144k to 2.72M DOFs,
with optional external baseline JSON import for FEniCSx comparisons.

Each ``(case, mode)`` pair runs in a fresh isolated subprocess so GPU VRAM
high-water marks and cold/warm startup timings are uncontaminated.

Usage
-----
Full paper suite on a CUDA GPU (writes JSON, CSV, Markdown tables, PNG/PDF figures)::

    python tools/benchmark_matrix_free.py --output bench_results --mode-group paper --include-accuracy

Quick live-GPU smoke test (~20 seconds)::

    python tools/benchmark_matrix_free.py --output bench_smoke --quick --mode-group quick

Regenerate CSV, Markdown tables, and publication figures from saved JSON (no GPU needed)::

    python tools/benchmark_matrix_free.py --plot-only bench_results/results.json --output bench_results
"""

from __future__ import annotations

import argparse
import csv
import datetime
import gc
import json
import math
import os
import platform
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from wavesimfem._launcher import THREAD_ENV_VARS, cap_blas_threads

if TYPE_CHECKING:
    import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Canonical Benchmark Cases & Modes
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BenchmarkCase:
    """One reproducible benchmark problem definition."""

    key: str
    short_label: str
    config_relpath: str
    physics_note: str
    overrides: dict[str, Any]
    quick_duration: float
    cpu_window_duration: float | None


BENCHMARK_CASES: dict[str, BenchmarkCase] = {
    "01_alum_144k": BenchmarkCase(
        key="01_alum_144k",
        short_label="01 Alum\n(144k)",
        config_relpath="configs/01_plate_aluminum_lamb.yaml",
        physics_note="Isotropic solid Q2 (125 µs)",
        overrides={},
        quick_duration=3.0e-6,
        cpu_window_duration=1.5e-6,
    ),
    "02_cfrp_436k": BenchmarkCase(
        key="02_cfrp_436k",
        short_label="02 CFRP\n(436k)",
        config_relpath="configs/02_plate_cfrp.yaml",
        physics_note="8-ply anisotropic viscoelastic Q2 (25 µs)",
        overrides={"duration": 25.0e-6},
        quick_duration=1.2e-6,
        cpu_window_duration=0.6e-6,
    ),
    "06_immersed_432k": BenchmarkCase(
        key="06_immersed_432k",
        short_label="06 Imm.\n(432k)",
        config_relpath="configs/06_plate_in_halfspaces_immersed_water.yaml",
        physics_note="Coupled 2-fluid-slab Q2 (32 µs)",
        overrides={"duration": 32.0e-6},
        quick_duration=1.8e-6,
        cpu_window_duration=1.0e-6,
    ),
    "08_acoustic_686k": BenchmarkCase(
        key="08_acoustic_686k",
        short_label="08 Coup.\n(686k)",
        config_relpath="configs/08_fluid_solid_acoustic.yaml",
        physics_note="Coupled plate-on-water Q2 (32 µs)",
        overrides={"duration": 32.0e-6},
        quick_duration=1.5e-6,
        cpu_window_duration=0.8e-6,
    ),
    "08_stress_2.72M": BenchmarkCase(
        key="08_stress_2.72M",
        short_label="08 Stress\n(2.72M)",
        config_relpath="configs/08_fluid_solid_acoustic.yaml",
        physics_note="Refined coupled Q2 stress mesh (4 µs)",
        overrides={"nx": 3250, "ny_per_region": [192, 8], "duration": 4.0e-6},
        quick_duration=0.45e-6,
        cpu_window_duration=0.25e-6,
    ),
}

CASE_ORDER: tuple[str, ...] = tuple(BENCHMARK_CASES.keys())


@dataclass(frozen=True)
class BenchmarkMode:
    """One solver execution configuration."""

    key: str
    label: str
    engine: str  # "csr" | "matrix_free"
    device: str  # "cuda" | "cpu"
    precision: str  # "double" | "single"
    integrator: str = "rk4"  # "rk4" | "central_diff"
    step_bound: str = "gershgorin"  # "gershgorin" | "lanczos"
    cuda_graphs: bool = True
    record_energy: bool = True


BENCHMARK_MODES: dict[str, BenchmarkMode] = {
    "csr_cpu_fp64": BenchmarkMode(
        key="csr_cpu_fp64",
        label="CSR FP64 (CPU)",
        engine="csr",
        device="cpu",
        precision="double",
        cuda_graphs=False,
        record_energy=True,
    ),
    "mf_cpu_fp64": BenchmarkMode(
        key="mf_cpu_fp64",
        label="MF RK4 FP64 (CPU)",
        engine="matrix_free",
        device="cpu",
        precision="double",
        integrator="rk4",
        step_bound="lanczos",
        cuda_graphs=False,
        record_energy=False,
    ),
    "cd2_cpu_fp64": BenchmarkMode(
        key="cd2_cpu_fp64",
        label="MF CD2 FP64 (CPU)",
        engine="matrix_free",
        device="cpu",
        precision="double",
        integrator="central_diff",
        step_bound="lanczos",
        cuda_graphs=False,
        record_energy=False,
    ),
    "csr_gpu_fp64": BenchmarkMode(
        key="csr_gpu_fp64",
        label="CSR FP64 (GPU)",
        engine="csr",
        device="cuda",
        precision="double",
        cuda_graphs=False,
        record_energy=True,
    ),
    "csr_gpu_fp32_E": BenchmarkMode(
        key="csr_gpu_fp32_E",
        label="CSR FP32 (GPU, E=on)",
        engine="csr",
        device="cuda",
        precision="single",
        cuda_graphs=False,
        record_energy=True,
    ),
    "csr_gpu_fp32_noE": BenchmarkMode(
        key="csr_gpu_fp32_noE",
        label="CSR FP32 (GPU, E=off)",
        engine="csr",
        device="cuda",
        precision="single",
        cuda_graphs=False,
        record_energy=False,
    ),
    "mf_gpu_fp64_nograph": BenchmarkMode(
        key="mf_gpu_fp64_nograph",
        label="MF RK4 FP64 (no graph)",
        engine="matrix_free",
        device="cuda",
        precision="double",
        integrator="rk4",
        step_bound="gershgorin",
        cuda_graphs=False,
        record_energy=True,
    ),
    "mf_gpu_fp64_graph": BenchmarkMode(
        key="mf_gpu_fp64_graph",
        label="MF RK4 FP64 (graphs)",
        engine="matrix_free",
        device="cuda",
        precision="double",
        integrator="rk4",
        step_bound="gershgorin",
        cuda_graphs=True,
        record_energy=True,
    ),
    "mf_gpu_fp64_lanczos_noE": BenchmarkMode(
        key="mf_gpu_fp64_lanczos_noE",
        label="MF RK4 FP64 (Lanczos, E=off)",
        engine="matrix_free",
        device="cuda",
        precision="double",
        integrator="rk4",
        step_bound="lanczos",
        cuda_graphs=True,
        record_energy=False,
    ),
    "mf_gpu_fp32_gersh_E": BenchmarkMode(
        key="mf_gpu_fp32_gersh_E",
        label="MF RK4 FP32 (graphs, E=on)",
        engine="matrix_free",
        device="cuda",
        precision="single",
        integrator="rk4",
        step_bound="gershgorin",
        cuda_graphs=True,
        record_energy=True,
    ),
    "mf_gpu_fp32_gersh_noE": BenchmarkMode(
        key="mf_gpu_fp32_gersh_noE",
        label="MF RK4 FP32 (graphs, E=off)",
        engine="matrix_free",
        device="cuda",
        precision="single",
        integrator="rk4",
        step_bound="gershgorin",
        cuda_graphs=True,
        record_energy=False,
    ),
    "mf_gpu_fp32_lanczos_noE": BenchmarkMode(
        key="mf_gpu_fp32_lanczos_noE",
        label="MF RK4 FP32 (Lanczos, E=off)",
        engine="matrix_free",
        device="cuda",
        precision="single",
        integrator="rk4",
        step_bound="lanczos",
        cuda_graphs=True,
        record_energy=False,
    ),
    "cd2_gpu_fp64_gersh": BenchmarkMode(
        key="cd2_gpu_fp64_gersh",
        label="MF CD2 FP64 (Gersh)",
        engine="matrix_free",
        device="cuda",
        precision="double",
        integrator="central_diff",
        step_bound="gershgorin",
        cuda_graphs=True,
        record_energy=True,
    ),
    "cd2_gpu_fp64_lanczos_noE": BenchmarkMode(
        key="cd2_gpu_fp64_lanczos_noE",
        label="MF CD2 FP64 (Lanczos, E=off)",
        engine="matrix_free",
        device="cuda",
        precision="double",
        integrator="central_diff",
        step_bound="lanczos",
        cuda_graphs=True,
        record_energy=False,
    ),
    "cd2_gpu_fp32_gersh_noE": BenchmarkMode(
        key="cd2_gpu_fp32_gersh_noE",
        label="MF CD2 FP32 (Gersh, E=off)",
        engine="matrix_free",
        device="cuda",
        precision="single",
        integrator="central_diff",
        step_bound="gershgorin",
        cuda_graphs=True,
        record_energy=False,
    ),
    "cd2_gpu_fp32_lanczos_noE": BenchmarkMode(
        key="cd2_gpu_fp32_lanczos_noE",
        label="MF CD2 FP32 (Lanczos, E=off)",
        engine="matrix_free",
        device="cuda",
        precision="single",
        integrator="central_diff",
        step_bound="lanczos",
        cuda_graphs=True,
        record_energy=False,
    ),
}

MODE_GROUPS: dict[str, tuple[str, ...]] = {
    "paper": (
        "csr_cpu_fp64",
        "csr_gpu_fp64",
        "csr_gpu_fp32_E",
        "csr_gpu_fp32_noE",
        "mf_gpu_fp64_nograph",
        "mf_gpu_fp64_graph",
        "mf_gpu_fp64_lanczos_noE",
        "mf_gpu_fp32_gersh_E",
        "mf_gpu_fp32_gersh_noE",
        "mf_gpu_fp32_lanczos_noE",
        "cd2_gpu_fp64_gersh",
        "cd2_gpu_fp64_lanczos_noE",
        "cd2_gpu_fp32_gersh_noE",
        "cd2_gpu_fp32_lanczos_noE",
    ),
    "gpu": (
        "csr_gpu_fp64",
        "csr_gpu_fp32_E",
        "csr_gpu_fp32_noE",
        "mf_gpu_fp64_nograph",
        "mf_gpu_fp64_graph",
        "mf_gpu_fp64_lanczos_noE",
        "mf_gpu_fp32_gersh_E",
        "mf_gpu_fp32_gersh_noE",
        "mf_gpu_fp32_lanczos_noE",
        "cd2_gpu_fp64_gersh",
        "cd2_gpu_fp64_lanczos_noE",
        "cd2_gpu_fp32_gersh_noE",
        "cd2_gpu_fp32_lanczos_noE",
    ),
    "mf": (
        "mf_gpu_fp64_graph",
        "mf_gpu_fp64_lanczos_noE",
        "mf_gpu_fp32_gersh_noE",
        "mf_gpu_fp32_lanczos_noE",
        "cd2_gpu_fp64_lanczos_noE",
        "cd2_gpu_fp32_gersh_noE",
        "cd2_gpu_fp32_lanczos_noE",
    ),
    "quick": (
        "csr_gpu_fp64",
        "csr_gpu_fp32_noE",
        "mf_gpu_fp64_lanczos_noE",
        "mf_gpu_fp32_lanczos_noE",
        "cd2_gpu_fp32_lanczos_noE",
    ),
    "cpu": (
        "csr_cpu_fp64",
        "mf_cpu_fp64",
        "cd2_cpu_fp64",
    ),
}


# ---------------------------------------------------------------------------
# Provenance & Isolated Subprocess Worker
# ---------------------------------------------------------------------------
def collect_metadata() -> dict[str, Any]:
    """Gather hardware, CUDA/CuPy, and WaveSimFEM version metadata."""
    import wavesimfem

    meta: dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "wavesimfem": getattr(wavesimfem, "__version__", "unknown"),
        "thread_environment": {key: os.environ.get(key) for key in THREAD_ENV_VARS},
        "gpu_name": "CPU-only",
        "compute_capability": None,
        "vram_gb": None,
        "cuda_runtime": None,
        "cupy": None,
    }
    try:
        import cupy as cp

        meta["cupy"] = cp.__version__
        if cp.cuda.is_available() and cp.cuda.runtime.getDeviceCount() > 0:
            props = cp.cuda.runtime.getDeviceProperties(0)
            raw_name = props["name"]
            meta["gpu_name"] = (
                raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
            )
            meta["compute_capability"] = f"{int(props['major'])}.{int(props['minor'])}"
            meta["vram_gb"] = round(float(props["totalGlobalMem"]) / (1024**3), 2)
            rt = int(cp.cuda.runtime.runtimeGetVersion())
            meta["cuda_runtime"] = f"{rt // 1000}.{(rt % 1000) // 10}"
    except ImportError:
        pass
    except RuntimeError as exc:
        print(f"Warning: CUDA metadata query failed ({exc})", file=sys.stderr)
    return meta


def _build_case_cfg(case: BenchmarkCase, mode: BenchmarkMode, *, quick: bool) -> dict[str, Any]:
    """Resolve one benchmark configuration dictionary."""
    from wavesimfem.config import flatten_config, load_config, parse_and_resolve_config

    cfg_path = REPO_ROOT / case.config_relpath
    raw = flatten_config(load_config(str(cfg_path)))
    raw.update(case.overrides)
    if quick:
        raw["duration"] = case.quick_duration
    elif mode.device == "cpu" and case.cpu_window_duration is not None:
        raw["duration"] = case.cpu_window_duration

    raw.update(
        {
            "engine": mode.engine,
            "device": mode.device,
            "precision": mode.precision,
            "integrator": mode.integrator,
            "step_bound": mode.step_bound,
            "cuda_graphs": mode.cuda_graphs,
            "record_energy": mode.record_energy,
            "run_postprocess": False,
            "write_vtk": False,
        }
    )
    raw.pop("write_vtx", None)
    return parse_and_resolve_config(custom_cfg=raw)


def _gpu_vram_snapshot() -> tuple[float, float]:
    """Return ``(cupy_pool_total_mb, cuda_used_mb)`` or ``(0.0, 0.0)`` on CPU."""
    try:
        import cupy as cp

        if not cp.cuda.is_available():
            return 0.0, 0.0
        pool_mb = cp.get_default_memory_pool().total_bytes() / (1024**2)
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        used_mb = (total_b - free_b) / (1024**2)
        return float(pool_mb), float(used_mb)
    except ImportError:
        return 0.0, 0.0
    except RuntimeError as exc:
        print(f"Warning: GPU VRAM query failed ({exc})", file=sys.stderr)
        return 0.0, 0.0


def _run_worker_once(
    case: BenchmarkCase, mode: BenchmarkMode, *, quick: bool, repeats: int = 1
) -> dict[str, Any]:
    """Execute cold + warm passes of one ``(case, mode)`` inside the worker process."""
    from wavesimfem.reporting import set_verbosity

    set_verbosity("ERROR")
    cfg = _build_case_cfg(case, mode, quick=quick)
    is_gpu = mode.device.startswith("cuda")

    if is_gpu:
        import cupy as cp

        cp.cuda.runtime.deviceSynchronize()
        _, dev_base_mb = _gpu_vram_snapshot()
    else:
        dev_base_mb = 0.0

    def _one_pass() -> dict[str, Any]:
        t0 = time.perf_counter()
        if mode.engine == "matrix_free":
            from wavesimfem.matrix_free import build_matrix_free_model, solve_matrix_free

            model = build_matrix_free_model(cfg)
            t_build = time.perf_counter() - t0
            res = solve_matrix_free(model, device=mode.device, quiet=True)
            if is_gpu:
                import cupy as cp

                cp.cuda.runtime.deviceSynchronize()
            wall_s = time.perf_counter() - t0
            setup_s = t_build + float(res.setup_seconds)
            loop_s = float(res.loop_seconds)
            n_steps = int(res.n_steps)
            dt = float(res.dt)
            ndofs = int(model.n_solid_dofs + model.n_fluid_dofs)
            used_graphs = bool(res.runtime.get("cuda_graphs", False))
        else:
            from wavesimfem.device import CPU_DEVICE, select_device
            from wavesimfem.solvers import build_problem, solve_explicit_csr

            dev = CPU_DEVICE if mode.device == "cpu" else select_device(mode.device)
            model = build_problem(cfg)
            t_build = time.perf_counter() - t0
            res = solve_explicit_csr(model, device=dev, quiet=True)
            if is_gpu:
                import cupy as cp

                cp.cuda.runtime.deviceSynchronize()
            wall_s = time.perf_counter() - t0
            setup_s = t_build + float(res.setup_seconds)
            loop_s = float(res.loop_seconds)
            n_steps = int(res.n_steps)
            dt = float(res.dt)
            ndofs = int(model.n_solid_dofs + model.n_fluid_dofs)
            used_graphs = False

        if is_gpu:
            pool_mb, dev_now_mb = _gpu_vram_snapshot()
            dev_delta_mb = max(0.0, dev_now_mb - dev_base_mb)
        else:
            pool_mb, dev_delta_mb = 0.0, 0.0

        return {
            "ndofs": ndofs,
            "n_steps": n_steps,
            "dt": dt,
            "setup_s": setup_s,
            "loop_s": loop_s,
            "wall_s": wall_s,
            "ms_per_step": 1000.0 * loop_s / max(1, n_steps),
            "steps_per_s": n_steps / max(1e-12, loop_s),
            "pool_vram_mb": pool_mb,
            "dev_vram_mb": dev_delta_mb,
            "cuda_graphs": used_graphs,
        }

    # Cold pass (warms JIT/CUDA caches)
    cold = _one_pass()
    if is_gpu:
        import cupy as cp

        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        cp.cuda.runtime.deviceSynchronize()
        _, dev_base_mb = _gpu_vram_snapshot()

    # Warm timed pass(es)
    n_rep = max(1, int(repeats))
    warm_trials: list[dict[str, Any]] = []
    for _ in range(n_rep):
        if is_gpu:
            import cupy as cp

            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            cp.cuda.runtime.deviceSynchronize()
            _, dev_base_mb = _gpu_vram_snapshot()
        warm_trials.append(_one_pass())

    if n_rep == 1:
        warm = warm_trials[0]
    else:

        def _med(field: str) -> float:
            return float(statistics.median(t[field] for t in warm_trials))

        def _mad(field: str, med: float) -> float:
            return float(statistics.median(abs(t[field] - med) for t in warm_trials))

        ms_med = _med("ms_per_step")
        wall_med = _med("wall_s")
        loop_med = _med("loop_s")
        warm = {
            **warm_trials[0],
            "setup_s": _med("setup_s"),
            "loop_s": loop_med,
            "wall_s": wall_med,
            "ms_per_step": ms_med,
            "steps_per_s": warm_trials[0]["n_steps"] / max(1e-12, loop_med),
            "pool_vram_mb": _med("pool_vram_mb"),
            "dev_vram_mb": _med("dev_vram_mb"),
            "ms_per_step_mad": _mad("ms_per_step", ms_med),
            "wall_s_mad": _mad("wall_s", wall_med),
            "repeats": n_rep,
        }

    out: dict[str, Any] = {
        "case": case.key,
        "mode": mode.key,
        "cold_setup_s": float(cold["setup_s"]),
        "window_duration": cfg.get("duration"),
        "warm": warm,
    }
    if n_rep > 1:
        out["warm_trials"] = warm_trials
    return out


def _run_subprocess_benchmark(
    case_key: str, mode_key: str, *, quick: bool, repeats: int = 1
) -> dict[str, Any]:
    """Invoke this script in isolated worker mode and parse its JSON record."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_json = Path(tf.name)
    try:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_worker-case",
            case_key,
            "--_worker-mode",
            mode_key,
            "--_worker-out",
            str(out_json),
            "--repeats",
            str(max(1, int(repeats))),
        ]
        if quick:
            cmd.append("--quick")
        env = dict(os.environ)
        cap_blas_threads(env)
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Worker failed for ({case_key}, {mode_key}) [rc={proc.returncode}]:\n"
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
        return json.loads(out_json.read_text(encoding="utf-8"))
    finally:
        out_json.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Live central_diff vs RK4 Accuracy and Time Refinement
# ---------------------------------------------------------------------------
def _extract_primary_signal(res: Any) -> np.ndarray:
    """Return the primary 2D ``(n_samples, n_sensors)`` array from a solve result."""
    import numpy as np

    if hasattr(res, "histories"):
        for key in (
            "sensor_data_pressure",
            "sensor_data_y",
            "sensor_data_vy",
            "sensor_data_x",
            "sensor_data_vx",
        ):
            if key in res.histories:
                return np.asarray(res.histories[key], dtype=np.float64)
        return np.asarray(next(iter(res.histories.values())), dtype=np.float64)
    return np.asarray(res.sensor_data_y, dtype=np.float64)


def _fk_spectrum_mag(arr: np.ndarray) -> np.ndarray:
    """2D FFT magnitude spectrum of a ``(nt, nx)`` sensor gather."""
    import numpy as np

    a = arr - np.mean(arr, axis=0, keepdims=True)
    return np.abs(np.fft.rfft2(a))


def _relative_l2(a: np.ndarray, b: np.ndarray) -> float:
    import numpy as np

    denom = float(np.linalg.norm(b))
    if denom == 0.0:
        raise ValueError(
            "Reference signal has zero norm; increase benchmark duration so the wave reaches the sensors"
        )
    return float(np.linalg.norm(a - b) / denom)


def _resample_to_ref(t_src: np.ndarray, y_src: np.ndarray, t_ref: np.ndarray) -> np.ndarray:
    """Cubic-spline interpolate each sensor column of ``y_src(t_src)`` onto ``t_ref``."""
    import numpy as np

    if t_src.shape == t_ref.shape and np.allclose(t_src, t_ref, rtol=1e-12, atol=0.0):
        return np.asarray(y_src, dtype=np.float64)
    from scipy.interpolate import CubicSpline

    if t_ref[0] < t_src[0] or t_ref[-1] > t_src[-1]:
        raise ValueError("Reference grid extends outside the sampled interval")
    return np.asarray(CubicSpline(t_src, y_src, axis=0, extrapolate=False)(t_ref), dtype=np.float64)


def run_accuracy_suite(
    case_keys: list[str], *, device: str = "cuda", quick: bool = False
) -> dict[str, Any]:
    """Measure ``central_diff`` waveform & f-k relative L2 errors vs RK4 reference FP64."""
    import numpy as np

    from wavesimfem.config import flatten_config, load_config, parse_and_resolve_config
    from wavesimfem.matrix_free import build_matrix_free_model, solve_matrix_free

    target_cases = [k for k in case_keys if k != "08_stress_2.72M"]
    rows: list[dict[str, Any]] = []
    convergence: list[dict[str, Any]] = []

    for ckey in target_cases:
        case = BENCHMARK_CASES[ckey]
        raw_base = flatten_config(load_config(str(REPO_ROOT / case.config_relpath)))
        raw_base.update(case.overrides)
        if quick:
            # Ensure physical wave packets arrive at the receiver array before computing L2 errors
            raw_base["duration"] = (
                18.0e-6 if ckey == "01_alum_144k" else max(case.quick_duration, 10.0e-6)
            )
        raw_base.update(
            {
                "engine": "matrix_free",
                "device": device,
                "precision": "double",
                "step_bound": "lanczos",
                "record_energy": False,
                "run_postprocess": False,
                "write_vtk": False,
            }
        )
        raw_base.pop("write_vtx", None)
        cfg_rk4 = parse_and_resolve_config(
            custom_cfg={**raw_base, "integrator": "rk4", "CFL": 0.8},
        )
        res_rk4 = solve_matrix_free(build_matrix_free_model(cfg_rk4), device=device, quiet=True)
        t_ref = np.asarray(res_rk4.times, dtype=np.float64)
        y_ref = _extract_primary_signal(res_rk4)

        cfl_list = [0.8, 0.4, 0.2] if ckey == "01_alum_144k" else [0.8]
        runs = []
        for cfl in cfl_list:
            cfg_cd = parse_and_resolve_config(
                custom_cfg={**raw_base, "integrator": "central_diff", "CFL": cfl},
            )
            res_cd = solve_matrix_free(build_matrix_free_model(cfg_cd), device=device, quiet=True)
            runs.append(
                (cfl, float(res_cd.dt), np.asarray(res_cd.times), _extract_primary_signal(res_cd))
            )

        # Different sample strides can truncate the final interval differently.
        # Use one common measured window for the entire refinement sequence.
        last = min(float(times[-1]) for _, _, times, _ in runs)
        stop = int(np.searchsorted(t_ref, last, side="right"))
        if stop < 2:
            raise ValueError("Accuracy comparison requires at least two common samples")
        t_ref, y_ref = t_ref[:stop], y_ref[:stop]
        fk_ref = _fk_spectrum_mag(y_ref)
        for cfl, dt, times, signal in runs:
            y_cd = _resample_to_ref(times, signal, t_ref)
            wf_err = _relative_l2(y_cd, y_ref)
            fk_err = _relative_l2(_fk_spectrum_mag(y_cd), fk_ref)
            entry = {
                "case": ckey,
                "cfl": float(cfl),
                "dt_ns": dt * 1e9,
                "duration_us": float(t_ref[-1]) * 1e6,
                "waveform_rel_l2": wf_err,
                "fk_rel_l2": fk_err,
            }
            if cfl == 0.8:
                rows.append(entry)
            if ckey == "01_alum_144k":
                convergence.append(entry)

    return {"cases": rows, "cfl_convergence": convergence}


# ---------------------------------------------------------------------------
# Derived Speedups, CSV Export & Markdown Tables
# ---------------------------------------------------------------------------
def _index_records(records: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(str(r["case"]), str(r["mode"])): r for r in records}


def _safe_ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den <= 0.0 or num <= 0.0:
        return None
    return float(num / den)


def _record_duration(rec: dict[str, Any]) -> float | None:
    """Return physical simulated duration for a benchmark record (explicit window or n_steps*dt)."""
    wd = rec.get("window_duration")
    if wd is not None:
        val = float(wd)
        if math.isfinite(val) and val > 0.0:
            return val
    w = rec.get("warm", {})
    dt = w.get("dt")
    n_steps = w.get("n_steps")
    if dt is not None and n_steps is not None:
        val = float(dt) * int(n_steps)
        if math.isfinite(val) and val > 0.0:
            return val
    return None


def _same_window(rec: dict[str, Any], base: dict[str, Any]) -> bool:
    """True when two records simulated the same physical time window."""
    d_rec = _record_duration(rec)
    d_base = _record_duration(base)
    if d_rec is not None and d_base is not None:
        return math.isclose(d_rec, d_base, rel_tol=1e-3, abs_tol=0.0)
    return False


def _cpu_equiv_loop_s(
    by_key: dict[tuple[str, str], dict[str, Any]],
    case_key: str,
    rec: dict[str, Any],
) -> float | None:
    """Equivalent CPU CSR FP64 loop seconds for ``rec``'s simulated time window."""
    cpu = by_key.get((case_key, "csr_cpu_fp64"))
    if cpu is None:
        return None
    cpu_loop = float(cpu["warm"]["loop_s"])
    d_rec = _record_duration(rec)
    d_cpu = _record_duration(cpu)
    if d_rec is not None and d_cpu is not None and d_cpu > 0.0:
        return cpu_loop * (d_rec / d_cpu)
    csr64 = by_key.get((case_key, "csr_gpu_fp64"))
    if csr64 is not None and _same_window(rec, csr64):
        return float(cpu["warm"]["ms_per_step"]) * int(csr64["warm"]["n_steps"]) / 1000.0
    if _same_window(rec, cpu):
        return cpu_loop
    return None


def build_summary_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute flat summary rows with derived speedups and VRAM ratios."""
    records = data.get("records", [])
    by_key = _index_records(records)
    cases_present = [c for c in CASE_ORDER if any(r["case"] == c for r in records)]
    for r in records:
        if r["case"] not in cases_present:
            cases_present.append(r["case"])

    rows: list[dict[str, Any]] = []
    for ckey in cases_present:
        csr64 = by_key.get((ckey, "csr_gpu_fp64"))
        csr32 = by_key.get((ckey, "csr_gpu_fp32_noE")) or by_key.get((ckey, "csr_gpu_fp32_E"))
        case_recs = [r for r in records if r["case"] == ckey]
        for rec in case_recs:
            w = rec["warm"]
            mkey = rec["mode"]
            csr64_w = csr64["warm"] if csr64 is not None else None
            csr32_w = csr32["warm"] if csr32 is not None else None
            csr64_wall = (
                csr64_w["wall_s"]
                if (csr64 is not None and csr64_w is not None and _same_window(rec, csr64))
                else None
            )
            csr32_wall = (
                csr32_w["wall_s"]
                if (csr32 is not None and csr32_w is not None and _same_window(rec, csr32))
                else None
            )
            cpu_loop = _cpu_equiv_loop_s(by_key, ckey, rec)
            stages_per_step = (
                1
                if (mkey in BENCHMARK_MODES and BENCHMARK_MODES[mkey].integrator == "central_diff")
                else 4
            )
            step_gdof_per_s = int(w["ndofs"]) * float(w["steps_per_s"]) / 1e9
            stage_gdof_per_s = step_gdof_per_s * float(stages_per_step)
            rows.append(
                {
                    "case": ckey,
                    "mode": mkey,
                    "label": BENCHMARK_MODES[mkey].label if mkey in BENCHMARK_MODES else mkey,
                    "ndofs": int(w["ndofs"]),
                    "n_steps": int(w["n_steps"]),
                    "cold_setup_s": float(rec.get("cold_setup_s", w["setup_s"])),
                    "warm_setup_s": float(w["setup_s"]),
                    "loop_s": float(w["loop_s"]),
                    "wall_s": float(w["wall_s"]),
                    "ms_per_step": float(w["ms_per_step"]),
                    "steps_per_s": float(w["steps_per_s"]),
                    "step_gdof_per_s": step_gdof_per_s,
                    "stage_gdof_per_s": stage_gdof_per_s,
                    "pool_vram_mb": float(w.get("pool_vram_mb", 0.0)),
                    "dev_vram_mb": float(w.get("dev_vram_mb", 0.0)),
                    "wall_speedup_vs_csr64": _safe_ratio(csr64_wall, w["wall_s"]),
                    "step_speedup_vs_csr64": _safe_ratio(
                        csr64_w["ms_per_step"] if csr64_w else None, w["ms_per_step"]
                    ),
                    "wall_speedup_vs_csr32": _safe_ratio(csr32_wall, w["wall_s"]),
                    "step_speedup_vs_csr32": _safe_ratio(
                        csr32_w["ms_per_step"] if csr32_w else None, w["ms_per_step"]
                    ),
                    "loop_speedup_vs_cpu64": _safe_ratio(cpu_loop, w["loop_s"]),
                    "vram_reduction_vs_csr64": _safe_ratio(
                        csr64_w.get("pool_vram_mb") if csr64_w else None,
                        w.get("pool_vram_mb"),
                    ),
                    "setup_speedup_vs_csr64": _safe_ratio(
                        csr64_w["setup_s"] if csr64_w else None, w["setup_s"]
                    ),
                }
            )
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """Write tidy flat CSV of all benchmark results and derived metrics."""
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _fmt_x(val: float | None, decimals: int = 2) -> str:
    return f"{val:.{decimals}f}×" if val is not None and math.isfinite(val) else "—"


def format_markdown_tables(data: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    """Format publication-ready GitHub-Flavored Markdown benchmark tables."""
    meta = data.get("metadata", {})
    gpu = meta.get("gpu_name", "Unknown GPU")
    cc = meta.get("compute_capability")
    vram = meta.get("vram_gb")
    hw_line = f"{gpu}" + (f" (SM {cc}, {vram} GB)" if cc and vram else "")

    sw_parts = [
        f"WaveSimFEM `{meta.get('wavesimfem', '?')}`",
        f"CuPy `{meta.get('cupy', '?')}`",
        f"CUDA `{meta.get('cuda_runtime', '?')}`",
    ]
    if meta.get("external_baseline"):
        sw_parts.append(f"External baseline `{meta['external_baseline']}`")
    lines: list[str] = [
        "# WaveSimFEM Matrix-Free Benchmark Summary",
        "",
        f"- **Hardware**: {hw_line}",
        f"- **Software**: {', '.join(sw_parts)}",
        "",
    ]

    cases_present: list[str] = []
    for r in rows:
        if r["case"] not in cases_present:
            cases_present.append(r["case"])

    for ckey in cases_present:
        crows = [r for r in rows if r["case"] == ckey]
        ndofs = crows[0]["ndofs"]
        note = BENCHMARK_CASES[ckey].physics_note if ckey in BENCHMARK_CASES else ""
        lines.append(f"## `{ckey}` — {ndofs:,} DOFs ({note})")
        lines.append("")
        lines.append(
            "| Mode | Steps | Setup (s) | Loop (s) | Wall (s) | ms/step | steps/s | "
            "VRAM pool (MB) | vs CSR64 (wall) | vs CSR32 (wall) | Loop vs CPU |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in crows:
            lines.append(
                f"| {r['label']} | {r['n_steps']:,} | {r['warm_setup_s']:.3f} | "
                f"{r['loop_s']:.2f} | {r['wall_s']:.2f} | {r['ms_per_step']:.3f} | "
                f"{r['steps_per_s']:,.1f} | {r['pool_vram_mb']:.1f} | "
                f"{_fmt_x(r['wall_speedup_vs_csr64'])} | "
                f"{_fmt_x(r['wall_speedup_vs_csr32'])} | "
                f"{_fmt_x(r['loop_speedup_vs_cpu64'], 1)} |"
            )
        lines.append("")

    acc = data.get("accuracy")
    if acc and (acc.get("cases") or acc.get("cfl_convergence")):
        lines.append("## `central_diff` Accuracy vs RK4 Reference (FP64)")
        lines.append("")
        if acc.get("cases"):
            lines.append(
                "| Case | Window (µs) | CFL | dt (ns) | Waveform Rel. $L_2$ | $f$–$k$ Spectrum Rel. $L_2$ |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|")
            for item in acc["cases"]:
                lines.append(
                    f"| `{item['case']}` | {item['duration_us']:.0f} | {item['cfl']:.2f} | "
                    f"{item['dt_ns']:.2f} | {100.0 * item['waveform_rel_l2']:.2f}% | "
                    f"{100.0 * item['fk_rel_l2']:.2f}% |"
                )
            lines.append("")
        if acc.get("cfl_convergence"):
            lines.append("### Measured CFL Convergence (`01_alum_144k`)")
            lines.append("")
            lines.append(
                "| CFL | dt (ns) | Waveform Rel. $L_2$ | $f$–$k$ Rel. $L_2$ | Empirical Order |"
            )
            lines.append("|---:|---:|---:|---:|---:|")
            prev = None
            for item in sorted(acc["cfl_convergence"], key=lambda x: -x["cfl"]):
                order_str = "—"
                if (
                    prev is not None
                    and item["waveform_rel_l2"] > 0.0
                    and prev["waveform_rel_l2"] > 0.0
                    and prev["dt_ns"] > 0.0
                    and item["dt_ns"] > 0.0
                    and prev["dt_ns"] != item["dt_ns"]
                ):
                    order = math.log(prev["waveform_rel_l2"] / item["waveform_rel_l2"]) / math.log(
                        prev["dt_ns"] / item["dt_ns"]
                    )
                    order_str = f"{order:.2f}"
                lines.append(
                    f"| {item['cfl']:.2f} | {item['dt_ns']:.2f} | "
                    f"{100.0 * item['waveform_rel_l2']:.2f}% | "
                    f"{100.0 * item['fk_rel_l2']:.2f}% | {order_str} |"
                )
                prev = item
            lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Publication-Quality Matplotlib Figures (Okabe-Ito Palette, 190 mm Width)
# ---------------------------------------------------------------------------
# Okabe-Ito colorblind-safe palette
_C_CHARCOAL = "#3B3B3B"
_C_GRAY = "#8C8C8C"
_C_BLUE = "#0072B2"
_C_CYAN = "#56B4E9"
_C_TEAL = "#009E73"
_C_ORANGE = "#E69F00"
_C_VERMILION = "#D55E00"
_C_PURPLE = "#CC79A7"


_PUB_RC_PARAMS: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.0,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#D0D0D0",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "text.usetex": False,
}


def _save_fig(fig: Any, out_dir: Path, stem: str, formats: tuple[str, ...]) -> list[Path]:
    saved: list[Path] = []
    for fmt in formats:
        p = out_dir / f"{stem}.{fmt}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.06)
        saved.append(p)
    return saved


def _short_case_label(ckey: str, ndofs: int) -> str:
    if ckey in BENCHMARK_CASES:
        return BENCHMARK_CASES[ckey].short_label
    return f"{ckey}\n({ndofs // 1000}k)"


def _plot_fig1_speedup(
    by_key: dict[tuple[str, str], dict[str, Any]],
    cases: list[str],
    gpu_tag: str,
    out_dir: Path,
    formats: tuple[str, ...],
) -> list[Path]:
    """Fig 1: Wall speedup vs GPU CSR FP64 (a) and matched-precision FP32 speedup vs CSR FP32 (b)."""
    import matplotlib.pyplot as plt
    import numpy as np

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.45), constrained_layout=True)
    try:
        x = np.arange(len(cases), dtype=float)
        labels = [
            _short_case_label(
                c, int(next(r["warm"]["ndofs"] for (ck, _), r in by_key.items() if ck == c))
            )
            for c in cases
        ]

        # Panel (a): Total wall-time speedup over GPU CSR FP64
        series_a = [
            ("mf_gpu_fp64_lanczos_noE", "MF RK4 FP64 (Lanczos)", _C_BLUE),
            ("cd2_gpu_fp64_lanczos_noE", "MF CD2 FP64 (Lanczos)", _C_CYAN),
            ("mf_gpu_fp32_lanczos_noE", "MF RK4 FP32 (Lanczos)", _C_TEAL),
            ("cd2_gpu_fp32_lanczos_noE", "MF CD2 FP32 (Lanczos)", _C_VERMILION),
        ]
        has_csr64 = any((c, "csr_gpu_fp64") in by_key for c in cases)
        if not has_csr64:
            return []
        avail_a = [s for s in series_a if any((c, s[0]) in by_key for c in cases)]
        if not avail_a:
            return []
        n_s = len(avail_a)
        width = 0.78 / n_s
        max_a = 1.0
        for idx, (mkey, lab, col) in enumerate(avail_a):
            vals = []
            for c in cases:
                b = by_key.get((c, "csr_gpu_fp64"))
                r = by_key.get((c, mkey))
                sp = (
                    _safe_ratio(b["warm"]["wall_s"], r["warm"]["wall_s"])
                    if (b and r and _same_window(r, b))
                    else None
                )
                vals.append(sp or 0.0)
            offs = x + (idx - (n_s - 1) / 2.0) * width
            bars = ax1.bar(
                offs,
                vals,
                width=width * 0.92,
                color=col,
                edgecolor="white",
                linewidth=0.5,
                label=lab,
            )
            for bar, v in zip(bars, vals, strict=True):
                if v > 0:
                    max_a = max(max_a, v)
                    txt = f"{v:.0f}×" if v >= 10 else f"{v:.1f}×"
                    ax1.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        v * 1.08,
                        txt,
                        ha="center",
                        va="bottom",
                        fontsize=6.5,
                        color="#222222",
                        fontweight="bold" if idx == n_s - 1 else "normal",
                    )
        ax1.axhline(1.0, color=_C_GRAY, linestyle="--", linewidth=0.8, zorder=0)
        ax1.set_yscale("log")
        ax1.set_ylim(0.8, max(12.0, max_a * 4.2))
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=7.6)
        ax1.set_ylabel("Wall-time speedup vs GPU CSR FP64")
        ax1.set_title(f"(a) Wall Speedup vs GPU CSR FP64 ({gpu_tag})")
        ax1.grid(axis="y", linestyle=":", alpha=0.35)
        ax1.legend(loc="upper left", ncol=2, fontsize=7.2, handlelength=1.1, columnspacing=0.8)

        # Panel (b): Matched-precision FP32 speedup over GPU CSR FP32 (E=off)
        series_b = [
            ("mf_gpu_fp32_gersh_noE", "MF RK4 FP32 (Gersh, per-step)", _C_ORANGE, "step"),
            ("mf_gpu_fp32_lanczos_noE", "MF RK4 FP32 (Lanczos, wall)", _C_TEAL, "wall"),
            ("cd2_gpu_fp32_lanczos_noE", "MF CD2 FP32 (Lanczos, wall)", _C_VERMILION, "wall"),
        ]
        avail_b = [
            s
            for s in series_b
            if any(
                (c, s[0]) in by_key
                and ((c, "csr_gpu_fp32_noE") in by_key or (c, "csr_gpu_fp32_E") in by_key)
                for c in cases
            )
        ]
        n_b = max(1, len(avail_b))
        width_b = 0.74 / n_b
        max_b = 1.0
        for idx, (mkey, lab, col, metric) in enumerate(avail_b):
            vals = []
            for c in cases:
                b = by_key.get((c, "csr_gpu_fp32_noE")) or by_key.get((c, "csr_gpu_fp32_E"))
                r = by_key.get((c, mkey))
                if b and r and (metric == "step" or _same_window(r, b)):
                    key_m = "ms_per_step" if metric == "step" else "wall_s"
                    sp = _safe_ratio(b["warm"][key_m], r["warm"][key_m])
                else:
                    sp = None
                vals.append(sp or 0.0)
            offs = x + (idx - (n_b - 1) / 2.0) * width_b
            bars = ax2.bar(
                offs,
                vals,
                width=width_b * 0.92,
                color=col,
                edgecolor="white",
                linewidth=0.5,
                label=lab,
            )
            for bar, v in zip(bars, vals, strict=True):
                if v > 0:
                    max_b = max(max_b, v)
                    txt = f"{v:.0f}×" if v >= 10 else f"{v:.1f}×"
                    ax2.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        v * 1.08,
                        txt,
                        ha="center",
                        va="bottom",
                        fontsize=6.8,
                        color="#222222",
                        fontweight="bold" if idx == n_b - 1 else "normal",
                    )
        ax2.axhline(1.0, color=_C_GRAY, linestyle="--", linewidth=0.8, zorder=0)
        ax2.set_yscale("log")
        ax2.set_ylim(0.8, max(12.0, max_b * 4.4))
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=7.6)
        ax2.set_ylabel("Speedup vs matched GPU CSR FP32")
        ax2.set_title("(b) Matched-Precision FP32 Speedup")
        ax2.grid(axis="y", linestyle=":", alpha=0.35)
        if avail_b:
            ax2.legend(loc="upper left", ncol=1, fontsize=7.3, handlelength=1.2)

        return _save_fig(fig, out_dir, "fig1_speedup_vs_dofs", formats)
    finally:
        plt.close(fig)


def _plot_fig2_vram_and_setup(
    by_key: dict[tuple[str, str], dict[str, Any]],
    cases: list[str],
    out_dir: Path,
    formats: tuple[str, ...],
) -> list[Path]:
    """Fig 2: Peak GPU VRAM scaling vs DOFs (a) and warm setup time comparison (b)."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import NullFormatter

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.45), constrained_layout=True)
    try:
        # Sort cases by DOF count for Panel (a) line scaling
        dof_map = {
            c: int(next(r["warm"]["ndofs"] for (ck, _), r in by_key.items() if ck == c))
            for c in cases
        }
        cases_sorted = sorted(cases, key=lambda c: dof_map[c])
        dofs_m = np.array([dof_map[c] / 1e6 for c in cases_sorted], dtype=float)

        vram_series = [
            ("csr_gpu_fp64", "CSR FP64 (GPU)", _C_CHARCOAL, "o", "-"),
            ("csr_gpu_fp32_E", "CSR FP32 (GPU, E=on)", _C_GRAY, "s", "--"),
            ("mf_gpu_fp64_graph", "MF RK4 FP64", _C_BLUE, "^", "-"),
            ("mf_gpu_fp32_gersh_noE", "MF RK4 FP32 (E=off)", _C_TEAL, "D", "-"),
            ("cd2_gpu_fp64_gersh", "MF CD2 FP64", _C_CYAN, "v", "--"),
            ("cd2_gpu_fp32_gersh_noE", "MF CD2 FP32 (E=off)", _C_VERMILION, "P", "-"),
        ]
        y_max = 0.0
        for mkey, lab, col, mk, ls in vram_series:
            xs, ys = [], []
            for c, dm in zip(cases_sorted, dofs_m, strict=True):
                rec = by_key.get((c, mkey))
                if rec and rec["warm"].get("pool_vram_mb", 0.0) > 0:
                    xs.append(dm)
                    ys.append(float(rec["warm"]["pool_vram_mb"]))
            if xs:
                y_max = max(y_max, max(ys))
                ax1.plot(
                    xs,
                    ys,
                    marker=mk,
                    linestyle=ls,
                    color=col,
                    linewidth=1.6,
                    markersize=5.2,
                    label=lab,
                )
        if y_max <= 0.0:
            return []

        # Annotate largest-mesh VRAM reduction callouts cleanly
        top_case = cases_sorted[-1]
        top_x = dofs_m[-1]
        csr64_top = by_key.get((top_case, "csr_gpu_fp64"))
        if csr64_top:
            c64_v = float(csr64_top["warm"]["pool_vram_mb"])
            ax1.annotate(
                f"{c64_v:,.0f} MB",
                xy=(top_x, c64_v),
                xytext=(-44, 6),
                textcoords="offset points",
                fontsize=7.3,
                fontweight="bold",
                color=_C_CHARCOAL,
            )
            for mkey, col, dx, dy in (
                ("mf_gpu_fp64_graph", _C_BLUE, -92, 9),
                ("mf_gpu_fp32_gersh_noE", _C_TEAL, -108, -17),
                ("cd2_gpu_fp32_gersh_noE", _C_VERMILION, -92, -16),
            ):
                rec = by_key.get((top_case, mkey))
                if rec and rec["warm"].get("pool_vram_mb", 0.0) > 0:
                    v = float(rec["warm"]["pool_vram_mb"])
                    ax1.annotate(
                        f"{v:.0f} MB ({c64_v / v:.1f}× less)",
                        xy=(top_x, v),
                        xytext=(dx, dy),
                        textcoords="offset points",
                        fontsize=6.8,
                        fontweight="bold",
                        color=col,
                        bbox={
                            "boxstyle": "round,pad=0.14",
                            "fc": "white",
                            "ec": "none",
                            "alpha": 0.85,
                        },
                    )

        ax1.set_xscale("log")
        ax1.set_yscale("log")
        ax1.set_ylim(10.0, y_max * 2.6)
        ax1.set_xlim(min(dofs_m) * 0.82, max(dofs_m) * 1.28)
        major_ticks = [
            t
            for t in (0.15, 0.3, 0.5, 1.0, 2.0, 3.0)
            if min(dofs_m) * 0.8 <= t <= max(dofs_m) * 1.3
        ]
        if major_ticks:
            ax1.set_xticks(major_ticks)
            ax1.set_xticklabels([f"{t:g}" for t in major_ticks])
        ax1.xaxis.set_minor_formatter(NullFormatter())
        ax1.set_xlabel("Degrees of freedom (millions)")
        ax1.set_ylabel("Peak GPU VRAM pool (MB)")
        ax1.set_title("(a) Peak GPU VRAM Scaling")
        ax1.grid(True, which="major", linestyle=":", alpha=0.35)
        ax1.legend(loc="upper left", ncol=1, fontsize=7.1, handlelength=1.6)

        # Panel (b): Warm setup time (CSR assembly vs Matrix-Free Gershgorin / Lanczos)
        x = np.arange(len(cases), dtype=float)
        labels = [_short_case_label(c, dof_map[c]) for c in cases]
        setup_series = [
            ("csr_gpu_fp64", "Sparse CSR assembly", _C_CHARCOAL),
            ("mf_gpu_fp64_graph", "Matrix-Free (Gershgorin)", _C_BLUE),
            ("mf_gpu_fp32_lanczos_noE", "Matrix-Free (GPU Lanczos)", _C_TEAL),
        ]
        avail_s = [s for s in setup_series if any((c, s[0]) in by_key for c in cases)]
        n_s = max(1, len(avail_s))
        w_s = 0.74 / n_s
        max_s = 1.0
        for idx, (mkey, lab, col) in enumerate(avail_s):
            vals = [
                float(by_key[(c, mkey)]["warm"]["setup_s"]) if (c, mkey) in by_key else 0.0
                for c in cases
            ]
            offs = x + (idx - (n_s - 1) / 2.0) * w_s
            bars = ax2.bar(
                offs,
                vals,
                width=w_s * 0.92,
                color=col,
                edgecolor="white",
                linewidth=0.5,
                label=lab,
            )
            for bar, v in zip(bars, vals, strict=True):
                if v > 0:
                    max_s = max(max_s, v)
                    txt = f"{v:.1f}s" if v >= 1.0 else f"{v * 1000:.0f}ms"
                    ax2.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        v * 1.15,
                        txt,
                        ha="center",
                        va="bottom",
                        fontsize=6.2,
                        color="#222222",
                    )
        ax2.set_yscale("log")
        ax2.set_ylim(0.008, max_s * 3.8)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=7.6)
        ax2.set_ylabel("Warm setup time (s)")
        ax2.set_title("(b) Setup Overhead: CSR vs Matrix-Free")
        ax2.grid(axis="y", linestyle=":", alpha=0.35)
        ax2.legend(loc="upper left", ncol=1, fontsize=7.3, handlelength=1.2)

        return _save_fig(fig, out_dir, "fig2_vram_and_setup", formats)
    finally:
        plt.close(fig)


def _plot_fig3_throughput(
    by_key: dict[tuple[str, str], dict[str, Any]],
    cases: list[str],
    out_dir: Path,
    formats: tuple[str, ...],
) -> list[Path]:
    """Fig 3: Hardware-agnostic time-step DOF throughput (step-GDOFs/s; 1x step rate, distinct from 4x RK4 stage-GDOFs/s)."""
    import matplotlib.pyplot as plt
    import numpy as np

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.45), constrained_layout=True)
    try:
        x = np.arange(len(cases), dtype=float)
        dof_map = {
            c: int(next(r["warm"]["ndofs"] for (ck, _), r in by_key.items() if ck == c))
            for c in cases
        }
        labels = [_short_case_label(c, dof_map[c]) for c in cases]
        plotted_any = False
        for ax, group, title in (
            (
                ax1,
                [
                    ("csr_gpu_fp64", "CSR FP64", _C_CHARCOAL),
                    ("mf_gpu_fp64_lanczos_noE", "MF RK4 FP64", _C_BLUE),
                    ("cd2_gpu_fp64_lanczos_noE", "MF CD2 FP64", _C_CYAN),
                    ("csr_cpu_fp64", "CSR FP64 (CPU)", _C_GRAY),
                    ("mf_cpu_fp64", "MF RK4 FP64 (CPU)", _C_ORANGE),
                    ("cd2_cpu_fp64", "MF CD2 FP64 (CPU)", _C_PURPLE),
                ],
                "(a) FP64 Step Throughput (step-GDOFs/s)",
            ),
            (
                ax2,
                [
                    ("csr_gpu_fp32_noE", "CSR FP32", _C_GRAY),
                    ("mf_gpu_fp32_lanczos_noE", "MF RK4 FP32", _C_TEAL),
                    ("cd2_gpu_fp32_lanczos_noE", "MF CD2 FP32", _C_VERMILION),
                ],
                "(b) FP32 Step Throughput (step-GDOFs/s)",
            ),
        ):
            avail = [g for g in group if any((c, g[0]) in by_key for c in cases)]
            w = 0.74 / max(1, len(avail))
            ax_has_pos = False
            for idx, (mkey, lab, col) in enumerate(avail):
                vals = []
                for c in cases:
                    rec = by_key.get((c, mkey))
                    vals.append(
                        (dof_map[c] * float(rec["warm"]["steps_per_s"]) / 1e9) if rec else 0.0
                    )
                if any(v > 0.0 for v in vals):
                    ax_has_pos = True
                    plotted_any = True
                offs = x + (idx - (len(avail) - 1) / 2.0) * w
                ax.bar(
                    offs,
                    vals,
                    width=w * 0.92,
                    color=col,
                    edgecolor="white",
                    linewidth=0.5,
                    label=lab,
                )
            if ax_has_pos:
                ax.set_yscale("log")
                ax.legend(loc="upper left")
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No data",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    color=_C_GRAY,
                )
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_ylabel("Step throughput (step-GDOFs / s)")
            ax.set_title(title)
            ax.grid(axis="y", linestyle=":", alpha=0.35)
        if not plotted_any:
            return []

        return _save_fig(fig, out_dir, "fig3_optimization_progression", formats)
    finally:
        plt.close(fig)


def _plot_fig4_accuracy(
    accuracy: dict[str, Any],
    out_dir: Path,
    formats: tuple[str, ...],
) -> list[Path]:
    """Fig 4: central_diff accuracy at CFL=0.8 (a) and measured convergence on 01_alum (b)."""
    import matplotlib.pyplot as plt
    import numpy as np

    cases_acc = accuracy.get("cases") or []
    conv = accuracy.get("cfl_convergence") or []
    if not cases_acc and not conv:
        return []

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.48, 3.2), constrained_layout=True)
    try:
        # Panel (a): Production configs at CFL=0.8
        if cases_acc:
            # Exclude long 125-cycle 01_alum or include all with clear annotation
            x = np.arange(len(cases_acc), dtype=float)
            w = 0.36
            wf_pct = [max(100.0 * float(r["waveform_rel_l2"]), 1e-4) for r in cases_acc]
            fk_pct = [max(100.0 * float(r["fk_rel_l2"]), 1e-4) for r in cases_acc]
            short_labs = [
                BENCHMARK_CASES[r["case"]].short_label.replace("\n", " ")
                if r["case"] in BENCHMARK_CASES
                else r["case"]
                for r in cases_acc
            ]
            b1 = ax1.bar(
                x - w / 2,
                fk_pct,
                width=w * 0.92,
                color=_C_TEAL,
                label="$f$–$k$ spectrum $L_2$ (%)",
            )
            b2 = ax1.bar(
                x + w / 2, wf_pct, width=w * 0.92, color=_C_BLUE, label="Waveform $L_2$ (%)"
            )
            for bar, v in list(zip(b1, fk_pct, strict=True)) + list(zip(b2, wf_pct, strict=True)):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v * 1.12,
                    f"{v:.2f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    color="#222222",
                )
            ax1.set_yscale("log")
            ymin_a = min(0.05, min([*wf_pct, *fk_pct]) * 0.5)
            ax1.set_ylim(max(1e-4, ymin_a), max([*wf_pct, *fk_pct, 1.0]) * 2.6)
            ax1.set_xticks(x)
            ax1.set_xticklabels(short_labs, rotation=14, ha="right")
            ax1.set_ylabel("Relative $L_2$ error vs RK4 reference (%)")
            ax1.set_title("(a) Central-Difference Accuracy (CFL = 0.8)")
            ax1.grid(axis="y", linestyle=":", alpha=0.35)
            ax1.legend(loc="upper left")

        # Panel (b): CFL convergence on 01_alum_144k
        if conv:
            conv_s = sorted(conv, key=lambda r: float(r["cfl"]))
            cfls = np.array([float(r["cfl"]) for r in conv_s], dtype=float)
            wf_e = np.array(
                [max(100.0 * float(r["waveform_rel_l2"]), 1e-4) for r in conv_s], dtype=float
            )
            fk_e = np.array([max(100.0 * float(r["fk_rel_l2"]), 1e-4) for r in conv_s], dtype=float)
            ax2.loglog(
                cfls,
                wf_e,
                "o-",
                color=_C_BLUE,
                linewidth=1.8,
                markersize=6,
                label="Waveform $L_2$ (%)",
            )
            ax2.loglog(
                cfls,
                fk_e,
                "s-",
                color=_C_TEAL,
                linewidth=1.8,
                markersize=6,
                label="$f$–$k$ spectrum $L_2$ (%)",
            )
            # Reference slope for an undamped second-order scheme.
            ref_x = np.array([cfls[0] * 0.9, cfls[-1] * 1.1])
            ref_y = wf_e[-1] * (ref_x / cfls[-1]) ** 2 * 1.65
            ax2.loglog(
                ref_x,
                ref_y,
                "--",
                color=_C_GRAY,
                linewidth=1.2,
                label="Second-order reference",
            )
            for cfl, we, fe in zip(cfls, wf_e, fk_e, strict=True):
                ax2.annotate(
                    f"{we:.2f}%",
                    (cfl, we),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.0,
                    color=_C_BLUE,
                )
                ax2.annotate(
                    f"{fe:.2f}%",
                    (cfl, fe),
                    xytext=(0, -12),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.0,
                    color=_C_TEAL,
                )
            ax2.set_xticks(cfls)
            ax2.set_xticklabels([f"{c:g}" for c in cfls])
            ax2.minorticks_off()
            ax2.set_xlim(cfls[0] * 0.78, cfls[-1] * 1.25)
            ax2.set_ylim(
                max(1e-4, min(float(min(fk_e)), float(min(wf_e))) * 0.4),
                max(float(max(wf_e)), float(max(fk_e))) * 3.0,
            )
            dur_us = float(conv_s[0].get("duration_us", 125.0))
            ax2.set_xlabel(f"CFL factor ({dur_us:.0f} µs window)")
            ax2.set_ylabel("Relative $L_2$ error vs RK4 reference (%)")
            ax2.set_title("(b) Time refinement (01 Alum)")
            ax2.grid(True, which="major", linestyle=":", alpha=0.35)
            ax2.legend(loc="upper left")

        return _save_fig(fig, out_dir, "fig4_cd2_accuracy_convergence", formats)
    finally:
        plt.close(fig)


def generate_artifacts(
    data: dict[str, Any], out_dir: Path, *, formats: tuple[str, ...] = ("png", "pdf")
) -> list[Path]:
    """Export CSV, Markdown tables, and publication Matplotlib figures into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = build_summary_rows(data)
    written: list[Path] = []

    if rows:
        csv_path = out_dir / "benchmark_summary.csv"
        write_csv(rows, csv_path)
        written.append(csv_path)

    md_path = out_dir / "benchmark_tables.md"
    md_path.write_text(format_markdown_tables(data, rows), encoding="utf-8")
    written.append(md_path)

    records = data.get("records", [])
    if not records:
        return written

    import matplotlib

    matplotlib.use("Agg")
    by_key = _index_records(records)
    cases = [c for c in CASE_ORDER if any(r["case"] == c for r in records)]
    for r in records:
        if r["case"] not in cases:
            cases.append(r["case"])
    gpu_name = str(data.get("metadata", {}).get("gpu_name", "GPU"))
    gpu_tag = gpu_name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")

    with matplotlib.rc_context(_PUB_RC_PARAMS):
        written.extend(_plot_fig1_speedup(by_key, cases, gpu_tag, out_dir, formats))
        written.extend(_plot_fig2_vram_and_setup(by_key, cases, out_dir, formats))
        written.extend(_plot_fig3_throughput(by_key, cases, out_dir, formats))
        if data.get("accuracy"):
            written.extend(_plot_fig4_accuracy(data["accuracy"], out_dir, formats))
    return written


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Reproducible WaveSimFEM matrix-free benchmark suite and publication figure generator."
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("bench_matrix_free_out"),
        help="Output directory for JSON, CSV, Markdown tables, and figures",
    )
    p.add_argument(
        "--cases",
        nargs="+",
        choices=list(CASE_ORDER),
        default=list(CASE_ORDER),
        help="Subset of canonical benchmark cases to run",
    )
    p.add_argument(
        "--mode-group",
        choices=["auto", *MODE_GROUPS.keys()],
        default="auto",
        help="Preset group of solver modes (default: 'auto' selects 'gpu' on CUDA hosts, else 'cpu'; ignored if --modes is given)",
    )
    p.add_argument(
        "--modes",
        nargs="+",
        choices=list(BENCHMARK_MODES.keys()),
        default=None,
        help="Explicit list of benchmark modes to run",
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="Run short smoke-test windows (~150-300 steps) for fast verification",
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Number of warm timed passes per (case, mode); median/MAD recorded when > 1",
    )
    p.add_argument(
        "--include-accuracy",
        action="store_true",
        help="Also run central_diff vs RK4 reference accuracy & CFL convergence check",
    )
    p.add_argument(
        "--formats",
        nargs="+",
        choices=("png", "pdf", "svg"),
        default=["png", "pdf"],
        help="Output figure formats (default: png pdf)",
    )
    p.add_argument(
        "--plot-only",
        type=Path,
        default=None,
        metavar="RESULTS_JSON",
        help="Skip live benchmarking and render tables/figures from an existing results.json",
    )
    p.add_argument(
        "--external-baseline",
        type=Path,
        default=None,
        metavar="BASELINE_JSON",
        help="Optional external baseline JSON (e.g., FEniCSx/PETSc records) to merge before plotting",
    )
    # Internal isolated worker flags (not part of public CLI usage)
    p.add_argument("--_worker-case", type=str, default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker-mode", type=str, default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker-out", type=Path, default=None, help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cap_blas_threads()

    # Internal isolated subprocess worker path
    if args._worker_case is not None:
        case = BENCHMARK_CASES[args._worker_case]
        mode = BENCHMARK_MODES[args._worker_mode]
        rec = _run_worker_once(case, mode, quick=args.quick, repeats=args.repeats)
        args._worker_out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        return 0

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    formats = tuple(args.formats)

    ext_records: list[dict[str, Any]] = []
    if args.external_baseline is not None:
        ext_data = json.loads(args.external_baseline.read_text(encoding="utf-8"))
        raw_ext = ext_data.get("records", [])
        if not isinstance(raw_ext, list):
            raise ValueError("--external-baseline JSON must contain a 'records' list")
        ext_records = list(raw_ext)

    if args.plot_only is not None:
        data = json.loads(args.plot_only.read_text(encoding="utf-8"))
        if ext_records:
            data = {**data, "records": [*data.get("records", []), *ext_records]}
            data["metadata"] = {
                **data.get("metadata", {}),
                "external_baseline": args.external_baseline.name,
            }
        written = generate_artifacts(data, out_dir, formats=formats)
        print(f"Rendered {len(written)} artifact(s) into {out_dir}")
        return 0

    meta = collect_metadata()
    if args.modes:
        mode_keys = list(args.modes)
    else:
        group_name = args.mode_group
        if group_name == "auto":
            group_name = "gpu" if meta.get("gpu_name") != "CPU-only" else "cpu"
        mode_keys = list(MODE_GROUPS[group_name])
    print(f"=== WaveSimFEM Matrix-Free Benchmark Suite ({meta['gpu_name']}) ===")
    print(f"Cases ({len(args.cases)}): {', '.join(args.cases)}")
    print(f"Modes ({len(mode_keys)}): {', '.join(mode_keys)}")

    records: list[dict[str, Any]] = []
    for ckey in args.cases:
        for mkey in mode_keys:
            print(f"  Running {ckey} | {mkey} ...", flush=True)
            rec = _run_subprocess_benchmark(ckey, mkey, quick=args.quick, repeats=args.repeats)
            w = rec["warm"]
            print(
                f"    -> steps={w['n_steps']:,}, setup={w['setup_s']:.3f}s, "
                f"loop={w['loop_s']:.2f}s, {w['ms_per_step']:.3f} ms/st, "
                f"VRAM={w['pool_vram_mb']:.1f} MB",
                flush=True,
            )
            records.append(rec)

    accuracy = None
    if args.include_accuracy:
        print(
            "  Running central_diff vs RK4 reference accuracy & convergence suite ...", flush=True
        )
        dev = (
            "cuda"
            if any(BENCHMARK_MODES[m].device.startswith("cuda") for m in mode_keys)
            else "cpu"
        )
        accuracy = run_accuracy_suite(list(args.cases), device=dev, quick=args.quick)

    if ext_records:
        records.extend(ext_records)
        meta["external_baseline"] = args.external_baseline.name

    data: dict[str, Any] = {
        "schema_version": 2,
        "metadata": meta,
        "quick": bool(args.quick),
        "records": records,
    }
    if accuracy is not None:
        data["accuracy"] = accuracy

    json_path = out_dir / "results.json"
    json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    written = generate_artifacts(data, out_dir, formats=formats)
    print(f"\nSaved {json_path} + {len(written)} tables/figures in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
