#!/usr/bin/env python3
"""Reproducible performance and memory baseline suite for WaveSimFEM (WS0 / Gates G8 & G9).

Measures the median of 5 warm runs (after 1 untimed warm-up) in an isolated
subprocess per benchmark case, recording:

- ``ms_per_step`` (time-integration loop milliseconds per step; ``null`` for pure setup benchmarks)
- ``setup_s`` (model build / assembly / bounds / preconditioning seconds)
- ``loop_s`` and ``wall_s``
- ``peak_ram_mb`` (OS process-lifetime high-water mark: Windows ``peak_wset`` or POSIX ``ru_maxrss``)
- ``peak_vram_mb`` (peak GPU memory footprint via CuPy pool + PyTorch peak + CUDA memGetInfo delta)
- ``preflight_mem_est_mb`` (when applicable, for Gate G9 memory-accuracy tracking)

Outputs ``benchmarks/baseline.json`` with full hardware, OS, and library version metadata.

Usage::

    python tools/run_benchmarks.py
    python tools/run_benchmarks.py --only struct_3d_q4_gpu_fp64
    python tools/run_benchmarks.py --output benchmarks/baseline.json
"""

from __future__ import annotations

import argparse
import contextlib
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
from typing import Any, cast

from wavesimfem._launcher import THREAD_ENV_VARS, cap_blas_threads

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO_ROOT / "benchmarks" / "baseline.json"
DEFAULT_REPEATS = 5


@dataclass(frozen=True)
class BenchSpec:
    """Metadata describing one benchmark case."""

    key: str
    category: str
    device: str  # "cpu" | "cuda:0"
    precision: str  # "double" | "single"
    description: str


BENCHMARK_SPECS: tuple[BenchSpec, ...] = (
    # 2D structured Q2 and Q4 (CPU & GPU, FP64 & FP32)
    BenchSpec(
        "struct_2d_q2_cpu_fp64",
        "structured_2d",
        "cpu",
        "double",
        "2D structured Q2 exact MF CPU FP64",
    ),
    BenchSpec(
        "struct_2d_q2_cpu_fp32",
        "structured_2d",
        "cpu",
        "single",
        "2D structured Q2 exact MF CPU FP32",
    ),
    BenchSpec(
        "struct_2d_q2_gpu_fp64",
        "structured_2d",
        "cuda:0",
        "double",
        "2D structured Q2 exact MF GPU FP64 (144k DOFs)",
    ),
    BenchSpec(
        "struct_2d_q2_gpu_fp32",
        "structured_2d",
        "cuda:0",
        "single",
        "2D structured Q2 exact MF GPU FP32 (144k DOFs)",
    ),
    BenchSpec(
        "struct_2d_q4_cpu_fp64",
        "structured_2d",
        "cpu",
        "double",
        "2D structured Q4 GLL MF CPU FP64",
    ),
    BenchSpec(
        "struct_2d_q4_cpu_fp32",
        "structured_2d",
        "cpu",
        "single",
        "2D structured Q4 GLL MF CPU FP32",
    ),
    BenchSpec(
        "struct_2d_q4_gpu_fp64",
        "structured_2d",
        "cuda:0",
        "double",
        "2D structured Q4 GLL MF GPU FP64 (144k DOFs)",
    ),
    BenchSpec(
        "struct_2d_q4_gpu_fp32",
        "structured_2d",
        "cuda:0",
        "single",
        "2D structured Q4 GLL MF GPU FP32 (144k DOFs)",
    ),
    # 3D structured Q2 and Q4 (CPU & GPU, FP64 & FP32)
    BenchSpec(
        "struct_3d_q2_cpu_fp64",
        "structured_3d",
        "cpu",
        "double",
        "3D structured Q2 GLL MF CPU FP64",
    ),
    BenchSpec(
        "struct_3d_q2_cpu_fp32",
        "structured_3d",
        "cpu",
        "single",
        "3D structured Q2 GLL MF CPU FP32",
    ),
    BenchSpec(
        "struct_3d_q2_gpu_fp64",
        "structured_3d",
        "cuda:0",
        "double",
        "3D structured Q2 GLL MF GPU FP64 (335k DOFs)",
    ),
    BenchSpec(
        "struct_3d_q2_gpu_fp32",
        "structured_3d",
        "cuda:0",
        "single",
        "3D structured Q2 GLL MF GPU FP32 (335k DOFs)",
    ),
    BenchSpec(
        "struct_3d_q4_cpu_fp64",
        "structured_3d",
        "cpu",
        "double",
        "3D structured Q4 GLL MF CPU FP64",
    ),
    BenchSpec(
        "struct_3d_q4_cpu_fp32",
        "structured_3d",
        "cpu",
        "single",
        "3D structured Q4 GLL MF CPU FP32",
    ),
    BenchSpec(
        "struct_3d_q4_gpu_fp64",
        "structured_3d",
        "cuda:0",
        "double",
        "3D structured Q4 GLL MF GPU FP64 (335k DOFs)",
    ),
    BenchSpec(
        "struct_3d_q4_gpu_fp32",
        "structured_3d",
        "cuda:0",
        "single",
        "3D structured Q4 GLL MF GPU FP32 (335k DOFs)",
    ),
    # CSR coupled
    BenchSpec(
        "csr_coupled_2d_cpu_fp64",
        "csr_coupled",
        "cpu",
        "double",
        "2D coupled plate-on-water Q2 CSR CPU FP64",
    ),
    BenchSpec(
        "csr_coupled_2d_gpu_fp64",
        "csr_coupled",
        "cuda:0",
        "double",
        "2D coupled plate-on-water Q2 CSR GPU FP64",
    ),
    BenchSpec(
        "csr_coupled_3d_gpu_fp64",
        "csr_coupled",
        "cuda:0",
        "double",
        "3D coupled solid+fluid Q2 CSR GPU FP64",
    ),
    # Curved hex Q3
    BenchSpec(
        "curved_hex_q3_cpu_fp64",
        "curved_hex",
        "cpu",
        "double",
        "3D curved sphere_in_fluid Hex64 Q3 CPU FP64",
    ),
    BenchSpec(
        "curved_hex_q3_gpu_fp64",
        "curved_hex",
        "cuda:0",
        "double",
        "3D curved sphere_in_fluid Hex64 Q3 GPU FP64",
    ),
    # Implicit 3D Q1 & Q2 iterative
    BenchSpec(
        "implicit_3d_q1_iter_cpu_fp64",
        "implicit_3d",
        "cpu",
        "double",
        "3D solid Q1 implicit Newmark PCG CPU FP64",
    ),
    BenchSpec(
        "implicit_3d_q2_iter_cpu_fp64",
        "implicit_3d",
        "cpu",
        "double",
        "3D solid Q2 implicit Newmark PCG CPU FP64",
    ),
    BenchSpec(
        "implicit_3d_q2_iter_gpu_fp64",
        "implicit_3d",
        "cuda:0",
        "double",
        "3D solid Q2 implicit Newmark PCG GPU FP64",
    ),
    # Adjoint Q3 forward + backward
    BenchSpec(
        "adjoint_3d_q3_cpu_fp64",
        "adjoint_3d",
        "cpu",
        "double",
        "3D Q3 matrix-free adjoint forward+backward CPU FP64",
    ),
    BenchSpec(
        "adjoint_3d_q3_gpu_fp64",
        "adjoint_3d",
        "cuda:0",
        "double",
        "3D Q3 matrix-free adjoint forward+backward GPU FP64",
    ),
    # MPI 2x2 via LocalMPIComm
    BenchSpec(
        "mpi_2x2_3d_q2_cpu_fp64",
        "mpi_local",
        "cpu",
        "double",
        "3D coupled Q2 MPI 2x2 via LocalMPIComm CPU FP64",
    ),
    BenchSpec(
        "mpi_2x2_3d_q3_gpu_fp64",
        "mpi_local",
        "cuda:0",
        "double",
        "3D coupled Q3 MPI 2x2 via LocalMPIComm GPU FP64",
    ),
    # Setup costs (meshing, assembly, coloring, bounds)
    BenchSpec(
        "setup_meshing_3d_tet15",
        "setup",
        "cpu",
        "double",
        "Setup: Gmsh 3D sphere_in_fluid Tet15-CJT meshing",
    ),
    BenchSpec(
        "setup_meshing_3d_hex64",
        "setup",
        "cpu",
        "double",
        "Setup: Gmsh 3D sphere_in_fluid curved Hex64 Q3 meshing",
    ),
    BenchSpec(
        "setup_assembly_3d_csr_coupled_q2",
        "setup",
        "cpu",
        "double",
        "Setup: 3D coupled Q2 CSR operator assembly",
    ),
    BenchSpec(
        "setup_coloring_uhex_3d_q3",
        "setup",
        "cpu",
        "double",
        "Setup: greedy cell coloring (4,096 Q3 hex cells)",
    ),
    BenchSpec(
        "setup_bounds_3d_mf_q4",
        "setup",
        "cpu",
        "double",
        "Setup: 3D structured Q4 certified bounds (335k DOFs)",
    ),
    BenchSpec(
        "setup_bounds_3d_uhex_q3",
        "setup",
        "cpu",
        "double",
        "Setup: 3D curved Hex64 Q3 stability bounds",
    ),
)

SPECS_BY_KEY: dict[str, BenchSpec] = {s.key: s for s in BENCHMARK_SPECS}


# ---------------------------------------------------------------------------
# System / Memory / GPU Telemetry
# ---------------------------------------------------------------------------
def _peak_ram_mb() -> float:
    """Process-lifetime peak resident RAM in MiB."""
    try:
        import psutil

        mi = psutil.Process().memory_info()
        val = getattr(mi, "peak_wset", None)
        if val is None:
            val = mi.rss
        return float(val) / (1024.0**2)
    except ImportError:
        pass
    try:
        import resource

        res_mod: Any = resource
        raw = float(res_mod.getrusage(res_mod.RUSAGE_SELF).ru_maxrss)
        scale = 1.0 if platform.system() == "Darwin" else 1024.0
        return (raw * scale) / (1024.0**2)
    except ImportError:
        return 0.0


def _current_ram_mb() -> float:
    try:
        import psutil

        return float(psutil.Process().memory_info().rss) / (1024.0**2)
    except ImportError:
        return 0.0


def _gpu_sync_and_vram(dev_idx: int = 0) -> tuple[float, float, float]:
    """Return ``(cupy_pool_total_mb, cuda_used_mb, torch_peak_mb)`` without importing unused libs."""
    pool_mb = 0.0
    used_mb = 0.0
    torch_mb = 0.0
    if "cupy" in sys.modules:
        with contextlib.suppress(RuntimeError, OSError, AttributeError):
            cp = sys.modules["cupy"]
            if cp.cuda.is_available():
                with cp.cuda.Device(dev_idx):
                    cp.cuda.runtime.deviceSynchronize()
                    pool_mb = float(cp.get_default_memory_pool().total_bytes()) / (1024.0**2)
                    free_b, total_b = cp.cuda.runtime.memGetInfo()
                    used_mb = float(total_b - free_b) / (1024.0**2)
    if "torch" in sys.modules:
        with contextlib.suppress(RuntimeError, OSError, AttributeError):
            torch = sys.modules["torch"]
            if torch.cuda.is_available():
                torch_mb = float(torch.cuda.max_memory_allocated(dev_idx)) / (1024.0**2)
    return pool_mb, used_mb, torch_mb


def _gpu_reset_pools(dev_idx: int = 0) -> None:
    gc.collect()
    if "cupy" in sys.modules:
        with contextlib.suppress(RuntimeError, OSError, AttributeError):
            cp = sys.modules["cupy"]
            if cp.cuda.is_available():
                with cp.cuda.Device(dev_idx):
                    cp.cuda.runtime.deviceSynchronize()
                    cp.get_default_memory_pool().free_all_blocks()
                    cp.get_default_pinned_memory_pool().free_all_blocks()
    if "torch" in sys.modules:
        with contextlib.suppress(RuntimeError, OSError, AttributeError):
            torch = sys.modules["torch"]
            if torch.cuda.is_available():
                torch.cuda.synchronize(dev_idx)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev_idx)


def _gpu_stabilize_clocks(dev_idx: int = 0, duration_s: float = 0.06) -> None:
    """Run a brief GPU matmul burst so clocks reach steady P0 boost before timed solves.

    Prevents Windows WDDM P8 idle-clock drops after multi-second CPU model setup
    (e.g. Gmsh meshing + curved-hex bounds) without polluting solver VRAM stats.
    """
    if "cupy" not in sys.modules:
        return
    with contextlib.suppress(RuntimeError, OSError, AttributeError):
        cp = sys.modules["cupy"]
        if not cp.cuda.is_available():
            return
        with cp.cuda.Device(dev_idx):
            a = cp.ones((1024, 1024), dtype=cp.float32)
            b = cp.ones((1024, 1024), dtype=cp.float32)
            c = cp.empty((1024, 1024), dtype=cp.float32)
            deadline = time.perf_counter() + float(duration_s)
            while time.perf_counter() < deadline:
                cp.matmul(a, b, out=c)
            cp.cuda.runtime.deviceSynchronize()
            del a, b, c
            cp.get_default_memory_pool().free_all_blocks()


def collect_environment() -> dict[str, Any]:
    """Collect hardware, OS, git commit, and library version provenance."""
    import numpy as np
    import scipy

    import wavesimfem

    git_commit = None
    try:
        p = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if p.returncode == 0:
            git_commit = p.stdout.strip()
    except OSError:
        pass

    cpu_count = os.cpu_count()
    ram_total_gb = None
    try:
        import psutil

        ram_total_gb = round(float(psutil.virtual_memory().total) / (1024.0**3), 2)
    except ImportError:
        pass

    libs: dict[str, str | None] = {
        "wavesimfem": getattr(wavesimfem, "__version__", "unknown"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cupy": None,
        "torch": None,
        "gmsh": None,
    }
    for mod in ("cupy", "torch", "gmsh"):
        try:
            m = __import__(mod)
            libs[mod] = getattr(m, "__version__", "installed")
        except ImportError:
            libs[mod] = None

    gpu: dict[str, Any] = {
        "available": False,
        "name": None,
        "compute_capability": None,
        "vram_gb": None,
        "cuda_runtime": None,
    }
    with contextlib.suppress(ImportError, RuntimeError, OSError, AttributeError):
        from wavesimfem.device import ensure_cuda_dll_directories

        ensure_cuda_dll_directories()
        import cupy as cp

        if cp.cuda.is_available() and cp.cuda.runtime.getDeviceCount() > 0:
            props = cp.cuda.runtime.getDeviceProperties(0)
            raw_name = props["name"]
            gpu["available"] = True
            gpu["name"] = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
            gpu["compute_capability"] = f"{int(props['major'])}.{int(props['minor'])}"
            gpu["vram_gb"] = round(float(props["totalGlobalMem"]) / (1024.0**3), 2)
            rt = int(cp.cuda.runtime.runtimeGetVersion())
            gpu["cuda_runtime"] = f"{rt // 1000}.{(rt % 1000) // 10}"

    return {
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "git_commit": git_commit,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": cpu_count,
        "ram_total_gb": ram_total_gb,
        "thread_environment": {key: os.environ.get(key) for key in THREAD_ENV_VARS},
        "gpu": gpu,
        "libraries": libs,
    }


# ---------------------------------------------------------------------------
# Benchmark Config Builders
# ---------------------------------------------------------------------------
def _cfg_struct_2d(
    *, degree: int, nx: int, ny: int, n_steps: int, dt: float, device: str, precision: str
) -> dict[str, Any]:
    from wavesimfem.config import parse_and_resolve_config

    return parse_and_resolve_config(
        custom_cfg={
            "geometry": {"sensing_length": 0.30, "absorb_length": 0.02},
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "al",
                    "thickness": 0.003,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70.0e9,
                    "nu": 0.33,
                },
            },
            "mesh": {
                "nx": nx,
                "ny_per_region": [ny],
                "degree": degree,
                "quadrature": "gll" if degree >= 3 else "exact",
            },
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 1.0e6,
                "traction_max": 1.0e6,
                "excitation_width": 2.0e-3,
                "source_fx": 1.0,
                "source_fy": 1.0,
            },
            "sensors": {
                "observable": "displacement",
                "n_sensors": 16,
                "sensor_offset": 0.02,
                "sensor_pitch": 0.002,
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "solver": {
                "type": "explicit",
                "engine": "matrix_free",
                "integrator": "rk4",
                "step_bound": "certified",
                "CFL": 0.75,
                "dt": dt,
                "duration": dt * n_steps,
                "device": device,
                "precision": precision,
                "cuda_graphs": True,
                "record_energy": False,
            },
            "postprocess": {"run_postprocess": False},
            "output": {"write_vtk": False, "quick_plot": False},
        }
    )


def _cfg_struct_3d(
    *,
    degree: int,
    nx: int,
    ny: int,
    nz: int,
    n_steps: int,
    dt: float,
    device: str,
    precision: str,
) -> dict[str, Any]:
    from wavesimfem.config import parse_and_resolve_config

    return parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.040,
                "absorb_length": 0.008,
                "sensing_width": 0.040,
                "absorb_width": 0.008,
            },
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "aluminum",
                    "thickness": 0.008,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70.0e9,
                    "nu": 0.33,
                },
            },
            "mesh": {
                "degree": degree,
                "quadrature": "gll",
                "nx": nx,
                "nz": nz,
                "ny_per_region": [ny],
            },
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "traction_max": 1.0e6,
                "source_x": 0.028,
                "source_z": 0.028,
                "excitation_width": 4.0e-3,
                "source_fx": 0.0,
                "source_fy": -1.0,
                "source_fz": 0.0,
                "source_boundary": "top",
            },
            "sensors": {
                "observable": "displacement",
                "n_sensors": 4,
                "sensor_offset": 0.004,
                "sensor_pitch": 0.003,
                "sensor_y": 0.008,
                "sensor_z": 0.028,
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "solver": {
                "type": "explicit",
                "engine": "matrix_free",
                "integrator": "rk4",
                "step_bound": "certified",
                "CFL": 0.7,
                "dt": dt,
                "duration": dt * n_steps,
                "device": device,
                "precision": precision,
                "cuda_graphs": True,
                "record_energy": False,
            },
            "postprocess": {"run_postprocess": False},
            "output": {"write_vtk": False, "quick_plot": False},
        }
    )


def _cfg_csr_coupled_2d(
    *, nx: int, ny_water: int, ny_al: int, n_steps: int, dt: float, device: str
) -> dict[str, Any]:
    from wavesimfem.config import parse_and_resolve_config

    return parse_and_resolve_config(
        custom_cfg={
            "geometry": {"sensing_length": 0.10, "absorb_length": 0.01},
            "structure": {
                "mode": "plate_on_halfspace",
                "layers": [
                    {
                        "name": "al",
                        "thickness": 0.001,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    }
                ],
                "substrate": {
                    "name": "water",
                    "thickness": 0.012,
                    "absorb_depth": 0.004,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            },
            "acoustic_boundaries": {
                "top": "rigid",
                "bottom": "radiation",
                "left": "radiation",
                "right": "radiation",
            },
            "mesh": {"nx": nx, "ny_per_region": [ny_water, ny_al], "degree": 2},
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "interface",
                "source_region": "al",
                "source_y": 0.0,
                "source_type": "ricker",
                "f_center": 800.0e3,
                "traction_max": 1.0e6,
                "source_x": 0.025,
                "excitation_width": 0.001,
                "source_fx": 0.5,
                "source_fy": 1.0,
            },
            "sensors": {
                "observable": "pressure",
                "region": "water",
                "n_sensors": 16,
                "sensor_offset": 0.01,
                "sensor_pitch": 0.001,
                "sensor_y": -0.001,
            },
            "absorbing_boundaries": {"alpha": 1.0e5, "beta": 0.0},
            "solver": {
                "type": "explicit",
                "engine": "csr",
                "integrator": "rk4",
                "CFL": 0.75,
                "dt": dt,
                "duration": dt * n_steps,
                "device": device,
                "precision": "double",
                "record_energy": True,
            },
            "postprocess": {"run_postprocess": False},
            "output": {"write_vtk": False, "quick_plot": False},
        }
    )


def _cfg_coupled_3d(
    *,
    degree: int,
    nx: int,
    ny_s: int,
    ny_f: int,
    nz: int,
    n_steps: int,
    dt: float,
    engine: str,
    device: str,
    step_bound: str = "certified",
) -> dict[str, Any]:
    from wavesimfem.config import parse_and_resolve_config

    return parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.020,
                "absorb_length": 0.004,
                "sensing_width": 0.020,
                "absorb_width": 0.004,
            },
            "structure": {
                "mode": "N_layers",
                "layers": [
                    {
                        "name": "plate",
                        "thickness": 0.003,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                    {
                        "name": "water",
                        "thickness": 0.005,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                ],
            },
            "acoustic_boundaries": {
                "top": "radiation",
                "bottom": "rigid",
                "left": "radiation",
                "right": "radiation",
                "back": "radiation",
                "front": "radiation",
            },
            "mesh": {
                "nx": nx,
                "nz": nz,
                "ny_per_region": [ny_s, ny_f],
                "degree": degree,
                "quadrature": "gll" if engine == "matrix_free" else "auto",
            },
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "bottom",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "traction_max": 1.0e6,
                "source_x": 0.014,
                "source_z": 0.014,
                "excitation_width": 0.003,
                "source_fx": 0.3,
                "source_fy": 1.0,
                "source_fz": 0.2,
            },
            "sensors": {
                "observable": "pressure",
                "region": "water",
                "n_sensors": 8,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.0015,
                "sensor_y": 0.005,
                "sensor_z": 0.014,
            },
            "absorbing_boundaries": {"alpha": 1.0e5, "beta": 0.0},
            "solver": {
                "type": "explicit",
                "engine": engine,
                "integrator": "rk4",
                "step_bound": step_bound,
                "CFL": 0.7,
                "dt": dt,
                "duration": dt * n_steps,
                "device": device,
                "precision": "double",
                "record_energy": True,
            },
            "postprocess": {"run_postprocess": False},
            "output": {"write_vtk": False, "quick_plot": False},
        }
    )


def _cfg_curved_hex_q3(
    *, h_sphere: float, h_fluid: float, n_steps: int, dt: float, device: str
) -> dict[str, Any]:
    from wavesimfem.config import parse_and_resolve_config

    return parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "sphere",
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                    {
                        "name": "fluid",
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                ],
                "parametric": {
                    "geometry": "sphere_in_fluid",
                    "radius_sphere": 0.004,
                    "radius_outer": 0.016,
                    "h_sphere": h_sphere,
                    "h_fluid": h_fluid,
                },
            },
            "acoustic_boundaries": {"outer": "radiation"},
            "mesh": {"source": "parametric_defect", "element_type": "hex", "degree": 3},
            "excitation": {
                "source_kind": "acoustic_volume",
                "source_region": "fluid",
                "source_type": "ricker",
                "f_center": 300.0e3,
                "source_amplitude": 1.0e5,
                "source_center": [-0.008, 0.0, 0.0],
                "excitation_width": 0.003,
            },
            "sensors": {
                "observable": "pressure",
                "region": "fluid",
                "points": [[-0.006, 0.003, 0.0], [0.0, 0.007, 0.0], [0.007, 0.0, 0.0]],
                "sample_rate": "20 MHz",
            },
            "solver": {
                "type": "explicit",
                "engine": "matrix_free",
                "integrator": "rk4",
                "step_bound": "certified",
                "CFL": 0.7,
                "dt": dt,
                "duration": dt * n_steps,
                "device": device,
                "precision": "double",
                "cuda_graphs": True,
                "record_energy": True,
            },
            "postprocess": {"run_postprocess": False},
            "output": {"write_vtk": False, "quick_plot": False},
        }
    )


def _cfg_implicit_3d(
    *, degree: int, nx: int, ny: int, nz: int, n_steps: int, device: str
) -> dict[str, Any]:
    from wavesimfem.config import parse_and_resolve_config

    dt = 1.25e-7
    return parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.016,
                "absorb_length": 0.0,
                "sensing_width": 0.016,
                "absorb_width": 0.0,
            },
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "plate",
                    "thickness": 0.004,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70.0e9,
                    "nu": 0.33,
                },
            },
            "solid_boundaries": {
                "top": "free",
                "bottom": "free",
                "left": "roller_x",
                "right": "free",
                "back": "roller_z",
                "front": "free",
            },
            "mesh": {"degree": degree, "nx": nx, "nz": nz, "ny_per_region": [ny]},
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "top",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "traction_max": 1.0e5,
                "source_x": 0.006,
                "source_z": 0.006,
                "excitation_width": 0.003,
                "source_fx": 0.3,
                "source_fy": -1.0,
                "source_fz": 0.4,
            },
            "sensors": {
                "observable": "displacement",
                "n_sensors": 4,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
                "sensor_y": 0.004,
                "sensor_z": 0.008,
            },
            "solver": {
                "type": "implicit",
                "beta": 0.25,
                "gamma": 0.5,
                "dt": dt,
                "duration": dt * n_steps,
                "device": device,
                "implicit_solver": "pcg",
                "implicit_precond": "block_jacobi",
                "implicit_tol": 1.0e-10,
            },
            "postprocess": {"run_postprocess": False},
            "output": {"write_vtk": False, "quick_plot": False},
        }
    )


def _cfg_adjoint_3d_q3(*, nx: int, ny: int, nz: int) -> dict[str, Any]:
    from wavesimfem.config import parse_and_resolve_config

    return parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.020,
                "absorb_length": 0.004,
                "sensing_width": 0.020,
                "absorb_width": 0.004,
            },
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "plate",
                    "thickness": 0.004,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70.0e9,
                    "nu": 0.33,
                },
            },
            "mesh": {"degree": 3, "quadrature": "gll", "nx": nx, "nz": nz, "ny_per_region": [ny]},
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "top",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "traction_max": 1.0e5,
                "source_x": 0.012,
                "source_z": 0.012,
                "excitation_width": 0.003,
                "source_fx": 0.3,
                "source_fy": -1.0,
                "source_fz": 0.2,
            },
            "sensors": {
                "observable": "displacement",
                "n_sensors": 4,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
                "sensor_y": 0.004,
                "sensor_z": 0.014,
            },
            "absorbing_boundaries": {"alpha": 1.0e5, "beta": 0.0},
            "solver": {
                "type": "explicit",
                "engine": "matrix_free",
                "integrator": "rk4",
                "step_bound": "certified",
                "CFL": 0.65,
                "duration": 1.0e-6,
            },
            "postprocess": {"run_postprocess": False},
            "output": {"write_vtk": False, "quick_plot": False},
        }
    )


def _recompute_uhex_certified_bounds(model: Any) -> dict[str, float]:
    """Recompute certified curved-hex element RQ bounds from ``model`` geometry & materials."""
    import numpy as np

    from wavesimfem.constitutive_3d import mandel_speed_bounds_3d, voigt21_to_matrix
    from wavesimfem.matrix_free._uhex.mesh import _eval_hex_jacobian_batch, _gll_1d_m11
    from wavesimfem.matrix_free._uhex.model import (
        _certified_fluid_elem_rq_bound,
        _certified_solid_elem_rq_bounds,
        _line_metric_upper_factor,
    )
    from wavesimfem.numerics import RK4_STABILITY_RADIUS, coupled_spectral_radius

    p = int(model.degree)
    p1 = p + 1
    _, w_gll, D_gll = _gll_1d_m11(p)
    w3_ref = np.einsum("k,j,i->kji", w_gll, w_gll, w_gll).ravel()
    K1 = (D_gll.T * w_gll[None, :]) @ D_gll
    inv_sw = 1.0 / np.sqrt(w_gll)
    K1_s = (K1 * inv_sw[:, None]) * inv_sw[None, :]
    lam1d_gll = float(np.linalg.eigvalsh(0.5 * (K1_s + K1_s.T))[-1])

    bk_s = 0.0
    bd_visco = 0.0
    if len(model.s_conn) > 0:
        reg_c2 = np.zeros(len(model.s_reg_D), dtype=np.float64)
        reg_cv2 = np.zeros(len(model.s_reg_D), dtype=np.float64)
        for ri in range(len(model.s_reg_D)):
            c6 = voigt21_to_matrix(model.s_reg_D[ri])
            _, c_hi = mandel_speed_bounds_3d(c6, 1.0)
            reg_c2[ri] = c_hi * c_hi
            if np.any(model.s_reg_Dv[ri] != 0.0):
                cv6 = voigt21_to_matrix(model.s_reg_Dv[ri])
                m_sc = np.array([1.0, 1.0, 1.0, math.sqrt(2.0), math.sqrt(2.0), math.sqrt(2.0)])
                cv_m = (m_sc[:, None] * cv6) * m_sc[None, :]
                reg_cv2[ri] = max(0.0, float(np.linalg.eigvalsh(0.5 * (cv_m + cv_m.T))[-1]))

        s_upper_k = np.zeros(len(model.s_conn), dtype=np.float64)
        s_upper_v = np.zeros(len(model.s_conn), dtype=np.float64)
        for start in range(0, len(model.s_conn), 256):
            end = min(len(model.s_conn), start + 256)
            c_blk = model.s_conn[start:end]
            xyz_b = model.s_nodes_gll[c_blk].reshape(end - start, p1, p1, p1, 3)
            _, det, invJ = _eval_hex_jacobian_batch(xyz_b, D_gll)
            fac = _line_metric_upper_factor(det, invJ, lam1d_gll) / model.s_cell_rho[start:end]
            r_blk = model.s_cell_reg[start:end]
            s_upper_k[start:end] = fac * reg_c2[r_blk]
            if np.any(reg_cv2[r_blk] > 0.0):
                s_upper_v[start:end] = fac * reg_cv2[r_blk]

        bk_s, bd_visco = _certified_solid_elem_rq_bounds(
            model.s_nodes_gll,
            model.s_conn,
            model.s_cell_reg,
            model.s_cell_rho,
            model.s_reg_D,
            model.s_reg_Dv,
            reg_c2,
            reg_cv2,
            s_upper_k,
            s_upper_v,
            p,
            D_gll,
            w3_ref,
        )

    bk_p = 0.0
    if len(model.f_conn) > 0:
        f_upper_k = np.zeros(len(model.f_conn), dtype=np.float64)
        for start in range(0, len(model.f_conn), 256):
            end = min(len(model.f_conn), start + 256)
            c_blk = model.f_conn[start:end]
            xyz_b = model.f_nodes_gll[c_blk].reshape(end - start, p1, p1, p1, 3)
            _, det, invJ = _eval_hex_jacobian_batch(xyz_b, D_gll)
            c2_f = model.f_cell_inv_rho[start:end] / model.f_cell_inv_K[start:end]
            f_upper_k[start:end] = _line_metric_upper_factor(det, invJ, lam1d_gll) * c2_f

        bk_p = _certified_fluid_elem_rq_bound(
            model.f_nodes_gll,
            model.f_conn,
            model.f_cell_inv_K,
            model.f_cell_inv_rho,
            f_upper_k,
            p,
            D_gll,
            w3_ref,
        )

    gs_a_max = float(np.max(model.s_gamma_alpha)) if len(model.s_gamma_alpha) > 0 else 0.0
    gs_b_max = (
        float(np.max(model.s_gamma))
        if (len(model.s_gamma) > 0 and np.any(model.s_cell_sponge != 0))
        else 0.0
    )
    gf_a_max = float(np.max(model.f_gamma_alpha)) if len(model.f_gamma_alpha) > 0 else 0.0
    gf_b_max = (
        float(np.max(model.f_gamma))
        if (len(model.f_gamma) > 0 and np.any(model.f_cell_sponge != 0))
        else 0.0
    )
    bd_s = float(bd_visco) + gs_a_max * model.alpha_sp + gs_b_max * model.beta_sp * bk_s
    rad_max = float(np.max(model.f_rad_diag)) if model.has_f_rad else 0.0
    bd_p = rad_max + gf_a_max * model.alpha_sp + gf_b_max * model.beta_sp * bk_p
    g_c = float(np.max(np.linalg.norm(model.iface_c, axis=1))) if model.n_ifaces > 0 else 0.0
    k_max = max(bk_s, bk_p)
    d_max = max(bd_s, bd_p)
    radius = coupled_spectral_radius(k_max, d_max, g_c)
    dt_limit = float(RK4_STABILITY_RADIUS / radius) if radius > 0.0 else float("inf")
    return {
        "stiffness": k_max,
        "stiffness_solid": bk_s,
        "stiffness_fluid": bk_p,
        "damping": d_max,
        "damping_solid": bd_s,
        "damping_fluid": bd_p,
        "coupling": g_c,
        "radius": radius,
        "dt_limit": dt_limit,
    }


def _aggregate_extra(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate ``extra`` dict across repeated trials using medians for numeric fields."""
    first = trials[0].get("extra")
    if not isinstance(first, dict) or not first:
        return {}
    out: dict[str, Any] = {}
    for k in first:
        vals = [
            t["extra"][k] for t in trials if isinstance(t.get("extra"), dict) and k in t["extra"]
        ]
        if not vals:
            continue
        if (
            all(isinstance(v, int) and not isinstance(v, bool) for v in vals)
            and len(set(vals)) == 1
        ):
            out[k] = int(vals[0])
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            out[k] = float(statistics.median(vals))
        else:
            out[k] = vals[0]
    return out


# ---------------------------------------------------------------------------
# Per-Case Execution Logic (returns one trial dict)
# ---------------------------------------------------------------------------
def _run_one_trial(
    key: str,
    *,
    setup_cache: dict[str, Any] | None = None,
    process_base_ram_mb: float | None = None,
) -> dict[str, Any]:
    """Execute one single measurement trial for benchmark ``key``."""
    spec = SPECS_BY_KEY[key]
    is_gpu = spec.device.startswith("cuda")
    if is_gpu:
        from wavesimfem.device import ensure_cuda_dll_directories

        ensure_cuda_dll_directories()
        import cupy as cp  # noqa: F401  # ensure cupy is loaded for baseline VRAM snapshot

        _gpu_reset_pools(0)
    else:
        gc.collect()
    ram_before = _current_ram_mb()
    _, vram_base, _ = _gpu_sync_and_vram(0) if is_gpu else (0.0, 0.0, 0.0)

    def _prepare_gpu_solve() -> None:
        nonlocal vram_base
        if is_gpu:
            _gpu_stabilize_clocks(0, duration_s=0.06)
            _gpu_reset_pools(0)
            _, vram_base, _ = _gpu_sync_and_vram(0)

    def _finish(
        *,
        setup_s: float,
        loop_s: float,
        wall_s: float,
        n_steps: int | None,
        ndofs: int | None,
        preflight_mb: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        pool_mb, vram_now, torch_mb = _gpu_sync_and_vram(0) if is_gpu else (0.0, 0.0, 0.0)
        dev_delta_mb = max(0.0, vram_now - vram_base) if is_gpu else 0.0
        peak_vram_mb = max(pool_mb + torch_mb, dev_delta_mb) if is_gpu else 0.0
        peak_ram_mb = _peak_ram_mb()
        ram_after = _current_ram_mb()
        ram_base_ref = ram_before if process_base_ram_mb is None else process_base_ram_mb
        ram_delta_mb = max(0.0, peak_ram_mb - ram_base_ref)
        trial_rss_delta_mb = max(0.0, ram_after - ram_before)
        ms_per_step = (1000.0 * loop_s / n_steps) if (n_steps is not None and n_steps > 0) else None
        out: dict[str, Any] = {
            "setup_s": float(setup_s),
            "loop_s": float(loop_s),
            "wall_s": float(wall_s),
            "ms_per_step": float(ms_per_step) if ms_per_step is not None else None,
            "n_steps": int(n_steps) if n_steps is not None else None,
            "ndofs": int(ndofs) if ndofs is not None else None,
            "peak_ram_mb": float(peak_ram_mb),
            "ram_delta_mb": float(ram_delta_mb),
            "trial_rss_delta_mb": float(trial_rss_delta_mb),
            "peak_vram_mb": float(peak_vram_mb),
            "cupy_pool_mb": float(pool_mb),
            "torch_peak_vram_mb": float(torch_mb),
            "cuda_dev_delta_mb": float(dev_delta_mb),
            "preflight_mem_est_mb": float(preflight_mb) if preflight_mb is not None else None,
        }
        if extra:
            out["extra"] = extra
        return out

    # --- 1. 2D structured Q2 / Q4 ---
    if key.startswith("struct_2d_"):
        from wavesimfem.materials import preflight_estimate, structure_from_config
        from wavesimfem.matrix_free import build_matrix_free_model, solve_matrix_free

        if setup_cache is not None and "model" in setup_cache:
            model = setup_cache["model"]
            t_build = 0.0
            preflight_mb = float(setup_cache["preflight_mb"])
        else:
            deg = 2 if "_q2_" in key else 4
            if is_gpu:
                nx, ny, n_steps, dt = (1440, 12, 200, 5.0e-9) if deg == 2 else (720, 6, 200, 5.0e-9)
            else:
                nx, ny, n_steps, dt = (240, 6, 50, 1.0e-8) if deg == 2 else (120, 3, 40, 1.0e-8)
            cfg = _cfg_struct_2d(
                degree=deg,
                nx=nx,
                ny=ny,
                n_steps=n_steps,
                dt=dt,
                device=spec.device,
                precision=spec.precision,
            )
            summary = structure_from_config(cfg)
            est = preflight_estimate(cfg, rank=1)
            preflight_mb = float(est["total_mem_est_mb"])
            t0 = time.perf_counter()
            model = build_matrix_free_model(cfg, summary)
            t_build = time.perf_counter() - t0
            if setup_cache is not None:
                setup_cache["model"] = model
                setup_cache["t_build"] = t_build
                setup_cache["preflight_mb"] = preflight_mb
        _prepare_gpu_solve()
        t_solve = time.perf_counter()
        res = solve_matrix_free(model, device=spec.device, quiet=True)
        wall_s = t_build + (time.perf_counter() - t_solve)
        return _finish(
            setup_s=t_build + float(res.setup_seconds),
            loop_s=float(res.loop_seconds),
            wall_s=wall_s,
            n_steps=int(res.n_steps),
            ndofs=int(model.n_solid_dofs + model.n_fluid_dofs),
            preflight_mb=preflight_mb,
        )

    # --- 2. 3D structured Q2 / Q4 ---
    if key.startswith("struct_3d_"):
        from wavesimfem.materials import preflight_estimate, structure_from_config
        from wavesimfem.matrix_free import build_matrix_free_model_3d, solve_matrix_free

        if setup_cache is not None and "model" in setup_cache:
            model = setup_cache["model"]
            t_build = 0.0
            preflight_mb = float(setup_cache["preflight_mb"])
        else:
            deg = 2 if "_q2_" in key else 4
            if is_gpu:
                nx, ny, nz, n_steps, dt = (
                    (40, 8, 40, 200, 5.0e-9) if deg == 2 else (20, 4, 20, 200, 5.0e-9)
                )
            else:
                nx, ny, nz, n_steps, dt = (
                    (8, 2, 8, 20, 1.0e-8) if deg == 2 else (4, 2, 4, 10, 5.0e-9)
                )
            cfg = _cfg_struct_3d(
                degree=deg,
                nx=nx,
                ny=ny,
                nz=nz,
                n_steps=n_steps,
                dt=dt,
                device=spec.device,
                precision=spec.precision,
            )
            summary = structure_from_config(cfg)
            est = preflight_estimate(cfg, rank=1)
            preflight_mb = float(est["total_mem_est_mb"])
            t0 = time.perf_counter()
            model = build_matrix_free_model_3d(cfg, summary)
            t_build = time.perf_counter() - t0
            if setup_cache is not None:
                setup_cache["model"] = model
                setup_cache["t_build"] = t_build
                setup_cache["preflight_mb"] = preflight_mb
        _prepare_gpu_solve()
        t_solve = time.perf_counter()
        res = solve_matrix_free(model, device=spec.device, quiet=True)
        wall_s = t_build + (time.perf_counter() - t_solve)
        ndofs = int(model.n_solid_dofs + model.n_fluid_dofs)
        return _finish(
            setup_s=t_build + float(res.setup_seconds),
            loop_s=float(res.loop_seconds),
            wall_s=wall_s,
            n_steps=int(res.n_steps),
            ndofs=ndofs,
            preflight_mb=preflight_mb,
            extra={
                "gdof_per_s": float(ndofs * res.n_steps * 4.0 / max(res.loop_seconds, 1e-12) / 1e9)
            },
        )

    # --- 3. CSR coupled ---
    if key.startswith("csr_coupled_2d_"):
        from wavesimfem.materials import preflight_estimate, structure_from_config
        from wavesimfem.solvers import build_problem, solve_explicit_csr

        if setup_cache is not None and "model" in setup_cache:
            model = setup_cache["model"]
            t_build = 0.0
            preflight_mb = float(setup_cache["preflight_mb"])
        else:
            if is_gpu:
                cfg = _cfg_csr_coupled_2d(
                    nx=400, ny_water=24, ny_al=4, n_steps=200, dt=5.0e-9, device=spec.device
                )
            else:
                cfg = _cfg_csr_coupled_2d(
                    nx=120, ny_water=16, ny_al=2, n_steps=50, dt=1.0e-8, device="cpu"
                )
            summary = structure_from_config(cfg)
            est = preflight_estimate(cfg, rank=1)
            preflight_mb = float(est["total_mem_est_mb"])
            t0 = time.perf_counter()
            model = build_problem(cfg, summary)
            t_build = time.perf_counter() - t0
            if setup_cache is not None:
                setup_cache["model"] = model
                setup_cache["t_build"] = t_build
                setup_cache["preflight_mb"] = preflight_mb
        _prepare_gpu_solve()
        t_solve = time.perf_counter()
        res = solve_explicit_csr(model, device=spec.device, quiet=True)
        wall_s = t_build + (time.perf_counter() - t_solve)
        return _finish(
            setup_s=t_build + float(res.setup_seconds),
            loop_s=float(res.loop_seconds),
            wall_s=wall_s,
            n_steps=int(res.n_steps),
            ndofs=int(model.n_solid_dofs + model.n_fluid_dofs),
            preflight_mb=preflight_mb,
        )

    if key == "csr_coupled_3d_gpu_fp64":
        from wavesimfem.materials import preflight_estimate, structure_from_config
        from wavesimfem.solvers import build_problem, solve_explicit_csr

        if setup_cache is not None and "model" in setup_cache:
            model = setup_cache["model"]
            t_build = 0.0
            preflight_mb = float(setup_cache["preflight_mb"])
        else:
            cfg = _cfg_coupled_3d(
                degree=2,
                nx=8,
                ny_s=2,
                ny_f=2,
                nz=8,
                n_steps=100,
                dt=1.0e-8,
                engine="csr",
                device="cuda:0",
                step_bound="gershgorin",
            )
            summary = structure_from_config(cfg)
            est = preflight_estimate(cfg, rank=1)
            preflight_mb = float(est["total_mem_est_mb"])
            t0 = time.perf_counter()
            model = build_problem(cfg, summary)
            t_build = time.perf_counter() - t0
            if setup_cache is not None:
                setup_cache["model"] = model
                setup_cache["t_build"] = t_build
                setup_cache["preflight_mb"] = preflight_mb
        _prepare_gpu_solve()
        t_solve = time.perf_counter()
        res = solve_explicit_csr(model, device="cuda:0", quiet=True)
        wall_s = t_build + (time.perf_counter() - t_solve)
        return _finish(
            setup_s=t_build + float(res.setup_seconds),
            loop_s=float(res.loop_seconds),
            wall_s=wall_s,
            n_steps=int(res.n_steps),
            ndofs=int(model.n_solid_dofs + model.n_fluid_dofs),
            preflight_mb=preflight_mb,
        )

    # --- 4. Curved hex Q3 ---
    if key.startswith("curved_hex_q3_"):
        from wavesimfem.matrix_free.unstructured_hex3d import solve_unstructured_hex_3d
        from wavesimfem.solvers import build_problem

        if setup_cache is not None and "model" in setup_cache:
            model = setup_cache["model"]
            t_build = 0.0
        else:
            if is_gpu:
                cfg = _cfg_curved_hex_q3(
                    h_sphere=0.0025, h_fluid=0.0035, n_steps=100, dt=5.0e-10, device="cuda:0"
                )
            else:
                cfg = _cfg_curved_hex_q3(
                    h_sphere=0.004, h_fluid=0.005, n_steps=10, dt=5.0e-10, device="cpu"
                )
            t0 = time.perf_counter()
            model = build_problem(cfg)
            t_build = time.perf_counter() - t0
            if setup_cache is not None:
                setup_cache["model"] = model
                setup_cache["t_build"] = t_build
        _prepare_gpu_solve()
        t_solve = time.perf_counter()
        res = solve_unstructured_hex_3d(model, device=spec.device, quiet=True)
        wall_s = t_build + (time.perf_counter() - t_solve)
        return _finish(
            setup_s=t_build + float(res.setup_seconds),
            loop_s=float(res.loop_seconds),
            wall_s=wall_s,
            n_steps=int(res.n_steps),
            ndofs=int(model.n_solid_dofs + model.n_fluid_dofs),
            extra={"n_cells": int(model.mesh.n_cells)},
        )

    # --- 5. Implicit 3D Q1 & Q2 iterative ---
    if key.startswith("implicit_3d_"):
        from wavesimfem.materials import preflight_estimate, structure_from_config
        from wavesimfem.solvers import build_problem, solve_implicit

        if setup_cache is not None and "model" in setup_cache:
            model = setup_cache["model"]
            t_build = 0.0
            preflight_mb = float(setup_cache["preflight_mb"])
        else:
            if key == "implicit_3d_q1_iter_cpu_fp64":
                cfg = _cfg_implicit_3d(degree=1, nx=8, ny=3, nz=8, n_steps=15, device="cpu")
            elif key == "implicit_3d_q2_iter_cpu_fp64":
                cfg = _cfg_implicit_3d(degree=2, nx=5, ny=2, nz=5, n_steps=12, device="cpu")
            else:
                cfg = _cfg_implicit_3d(degree=2, nx=6, ny=2, nz=6, n_steps=15, device="cuda:0")
            summary = structure_from_config(cfg)
            est = preflight_estimate(cfg, rank=1)
            preflight_mb = float(est["total_mem_est_mb"])
            t0 = time.perf_counter()
            model = build_problem(cfg, summary)
            t_build = time.perf_counter() - t0
            if setup_cache is not None:
                setup_cache["model"] = model
                setup_cache["t_build"] = t_build
                setup_cache["preflight_mb"] = preflight_mb
        _prepare_gpu_solve()
        t_solve = time.perf_counter()
        res = solve_implicit(model, device=spec.device, quiet=True)
        wall_s = t_build + (time.perf_counter() - t_solve)
        return _finish(
            setup_s=t_build + float(res.setup_seconds),
            loop_s=float(res.loop_seconds),
            wall_s=wall_s,
            n_steps=int(res.n_steps),
            ndofs=int(model.n_solid_dofs + model.n_fluid_dofs),
            preflight_mb=preflight_mb,
            extra={"linear_solver": res.runtime.get("linear_solver")},
        )

    # --- 6. Adjoint Q3 forward + backward ---
    if key.startswith("adjoint_3d_q3_"):
        import torch

        from wavesimfem.autograd import DifferentiableWaveSolver
        from wavesimfem.solvers import build_problem

        if is_gpu:
            n_steps = 40
            t_dev = torch.device("cuda:0")
        else:
            n_steps = 10
            t_dev = torch.device("cpu")

        if setup_cache is not None and "model" in setup_cache:
            model = setup_cache["model"]
            t_build = 0.0
        else:
            cfg = (
                _cfg_adjoint_3d_q3(nx=10, ny=2, nz=10)
                if is_gpu
                else _cfg_adjoint_3d_q3(nx=4, ny=1, nz=4)
            )
            t0 = time.perf_counter()
            model = build_problem(cfg)
            t_build = time.perf_counter() - t0
            if setup_cache is not None:
                setup_cache["model"] = model
                setup_cache["t_build"] = t_build

        _prepare_gpu_solve()
        t_solve = time.perf_counter()
        solver = DifferentiableWaveSolver(
            model,
            device=spec.device,
            backend="matrix_free",
            parameterization="scalar",
            n_steps=n_steps,
            sample_every=2,
            checkpoint_every=5,
        )
        setup_s = t_build + (time.perf_counter() - t_solve)

        stiff = torch.tensor([1.0], dtype=torch.float64, device=t_dev, requires_grad=True)
        dens = torch.tensor([1.0], dtype=torch.float64, device=t_dev, requires_grad=True)

        if is_gpu:
            torch.cuda.synchronize(0)
        t_fwd0 = time.perf_counter()
        out = solver(stiffness_scale=stiff, density_scale=dens)
        loss = torch.sum(out * out)
        if is_gpu:
            torch.cuda.synchronize(0)
        fwd_s = time.perf_counter() - t_fwd0

        t_bwd0 = time.perf_counter()
        cast(Any, loss).backward()
        if is_gpu:
            torch.cuda.synchronize(0)
        bwd_s = time.perf_counter() - t_bwd0
        wall_s = t_build + (time.perf_counter() - t_solve)
        assert stiff.grad is not None and torch.isfinite(stiff.grad).all()
        assert dens.grad is not None and torch.isfinite(dens.grad).all()

        return _finish(
            setup_s=setup_s,
            loop_s=fwd_s + bwd_s,
            wall_s=wall_s,
            n_steps=n_steps,
            ndofs=int(model.n_solid_dofs + model.n_fluid_dofs),
            extra={"forward_s": float(fwd_s), "backward_s": float(bwd_s)},
        )

    # --- 7. MPI 2x2 via LocalMPIComm ---
    if key.startswith("mpi_2x2_"):
        from wavesimfem.matrix_free.mpi_3d import run_local_mpi_3d

        if is_gpu:
            cfg = _cfg_coupled_3d(
                degree=3,
                nx=12,
                ny_s=2,
                ny_f=2,
                nz=12,
                n_steps=60,
                dt=5.0e-9,
                engine="matrix_free",
                device="cuda:0",
            )
        else:
            cfg = _cfg_coupled_3d(
                degree=2,
                nx=8,
                ny_s=2,
                ny_f=2,
                nz=8,
                n_steps=15,
                dt=1.0e-8,
                engine="matrix_free",
                device="cpu",
            )
        _prepare_gpu_solve()
        t0 = time.perf_counter()
        res = run_local_mpi_3d(cfg, mpi_grid=(2, 2), device=spec.device, quiet=True)
        wall_s = time.perf_counter() - t0
        ndofs = int(res.runtime.get("solid_dofs", 0)) + int(res.runtime.get("pressure_dofs", 0))
        return _finish(
            setup_s=float(res.setup_seconds),
            loop_s=float(res.loop_seconds),
            wall_s=wall_s,
            n_steps=int(res.n_steps),
            ndofs=ndofs if ndofs > 0 else None,
            extra={"mpi_grid": [2, 2]},
        )

    # --- 8. Setup costs ---
    if key == "setup_meshing_3d_tet15":
        from wavesimfem.meshing import build_sphere_in_fluid_mesh

        t0 = time.perf_counter()
        mesh = build_sphere_in_fluid_mesh(
            radius_sphere=0.004,
            radius_outer=0.016,
            h_sphere=0.0025,
            h_fluid=0.0035,
            element_type="tet",
            degree=2,
        )
        setup_s = time.perf_counter() - t0
        return _finish(
            setup_s=setup_s,
            loop_s=0.0,
            wall_s=setup_s,
            n_steps=None,
            ndofs=None,
            extra={"n_cells": int(mesh.n_cells), "n_nodes": int(mesh.n_nodes)},
        )

    if key == "setup_meshing_3d_hex64":
        from wavesimfem.meshing import build_sphere_in_fluid_mesh

        t0 = time.perf_counter()
        mesh = build_sphere_in_fluid_mesh(
            radius_sphere=0.004,
            radius_outer=0.016,
            h_sphere=0.0025,
            h_fluid=0.0035,
            element_type="hex",
            degree=3,
        )
        setup_s = time.perf_counter() - t0
        return _finish(
            setup_s=setup_s,
            loop_s=0.0,
            wall_s=setup_s,
            n_steps=None,
            ndofs=None,
            extra={"n_cells": int(mesh.n_cells), "n_nodes": int(mesh.n_nodes)},
        )

    if key == "setup_assembly_3d_csr_coupled_q2":
        from wavesimfem.solvers import build_problem
        from wavesimfem.sparse_ops import assemble_sparse_operators

        cfg = _cfg_coupled_3d(
            degree=2,
            nx=10,
            ny_s=2,
            ny_f=2,
            nz=10,
            n_steps=5,
            dt=1.0e-8,
            engine="csr",
            device="cpu",
            step_bound="gershgorin",
        )
        model = build_problem(cfg)
        t0 = time.perf_counter()
        ops = assemble_sparse_operators(model)
        setup_s = time.perf_counter() - t0
        return _finish(
            setup_s=setup_s,
            loop_s=0.0,
            wall_s=setup_s,
            n_steps=None,
            ndofs=int(ops.n_solid_dofs + ops.n_fluid_dofs),
            extra={"nnz_Ks": int(ops.K_s.nnz), "nnz_Kp": int(ops.K_p.nnz)},
        )

    if key == "setup_coloring_uhex_3d_q3":
        import numpy as np

        from wavesimfem.matrix_free._uhex.mesh import _greedy_color_cells

        # Build a synthetic structured 16x16x16 Q3 hex connectivity (4,096 cells, 64 nodes/cell)
        p = 3
        ex, ey, ez = 16, 16, 16
        nx_n, ny_n, nz_n = ex * p + 1, ey * p + 1, ez * p + 1
        n_nodes = nx_n * ny_n * nz_n
        ix = (
            np.arange(ex)[:, None, None, None, None, None] * p
            + np.arange(p + 1)[None, None, None, :, None, None]
        )
        iy = (
            np.arange(ey)[None, :, None, None, None, None] * p
            + np.arange(p + 1)[None, None, None, None, :, None]
        )
        iz = (
            np.arange(ez)[None, None, :, None, None, None] * p
            + np.arange(p + 1)[None, None, None, None, None, :]
        )
        g = (ix * ny_n + iy) * nz_n + iz
        conn = g.reshape(ex * ey * ez, (p + 1) ** 3).astype(np.int64)

        t0 = time.perf_counter()
        colors = _greedy_color_cells(conn, n_nodes)
        setup_s = time.perf_counter() - t0
        return _finish(
            setup_s=setup_s,
            loop_s=0.0,
            wall_s=setup_s,
            n_steps=None,
            ndofs=n_nodes * 3,
            extra={"n_cells": int(conn.shape[0]), "n_nodes": n_nodes, "n_colors": len(colors)},
        )

    if key == "setup_bounds_3d_mf_q4":
        from wavesimfem.matrix_free import build_matrix_free_model_3d
        from wavesimfem.matrix_free.bounds_3d import matrix_free_certified_bounds_3d

        cfg = _cfg_struct_3d(
            degree=4, nx=20, ny=4, nz=20, n_steps=5, dt=5.0e-9, device="cpu", precision="double"
        )
        model = build_matrix_free_model_3d(cfg)
        t0 = time.perf_counter()
        b = matrix_free_certified_bounds_3d(model)
        setup_s = time.perf_counter() - t0
        return _finish(
            setup_s=setup_s,
            loop_s=0.0,
            wall_s=setup_s,
            n_steps=None,
            ndofs=int(model.n_solid_dofs + model.n_fluid_dofs),
            extra={"stiffness_bound": float(b["stiffness"])},
        )

    if key == "setup_bounds_3d_uhex_q3":
        from wavesimfem.solvers import build_problem

        cfg = _cfg_curved_hex_q3(
            h_sphere=0.0025, h_fluid=0.0035, n_steps=5, dt=5.0e-10, device="cpu"
        )
        model = build_problem(cfg)
        t0 = time.perf_counter()
        b = _recompute_uhex_certified_bounds(model)
        setup_s = time.perf_counter() - t0
        return _finish(
            setup_s=setup_s,
            loop_s=0.0,
            wall_s=setup_s,
            n_steps=None,
            ndofs=int(model.n_solid_dofs + model.n_fluid_dofs),
            extra={
                "stiffness_bound": float(b["stiffness"]),
                "n_cells": int(model.mesh.n_cells),
            },
        )

    raise ValueError(f"Unknown benchmark key: {key!r}")


def _worker_main(key: str, repeats: int, out_path: Path) -> int:
    from wavesimfem.reporting import set_verbosity

    set_verbosity("ERROR")
    spec = SPECS_BY_KEY[key]
    setup_cache: dict[str, Any] | None = {} if spec.device.startswith("cuda") else None

    gc.collect()
    process_base_ram_mb = _current_ram_mb()

    # Untimed warm-up (compiles CUDA kernels / builds cached CPU model for GPU trials)
    cold = _run_one_trial(key, setup_cache=setup_cache, process_base_ram_mb=process_base_ram_mb)

    trials: list[dict[str, Any]] = []
    for _ in range(repeats):
        trials.append(
            _run_one_trial(key, setup_cache=setup_cache, process_base_ram_mb=process_base_ram_mb)
        )

    def _med(field: str) -> float | None:
        vals = [t[field] for t in trials if t[field] is not None]
        if not vals:
            return None
        return float(statistics.median(vals))

    cached_model_build_s = (
        float(setup_cache["t_build"])
        if (setup_cache is not None and "t_build" in setup_cache)
        else None
    )
    record: dict[str, Any] = {
        "key": spec.key,
        "category": spec.category,
        "device": spec.device,
        "precision": spec.precision,
        "description": spec.description,
        "repeats": repeats,
        "ndofs": trials[0]["ndofs"],
        "n_steps": trials[0]["n_steps"],
        "ms_per_step": _med("ms_per_step"),
        "setup_s": _med("setup_s"),
        "cold_setup_s": cold["setup_s"],
        "cached_model_build_s": cached_model_build_s,
        "loop_s": _med("loop_s"),
        "wall_s": _med("wall_s"),
        "peak_ram_mb": _med("peak_ram_mb"),
        "ram_delta_mb": _med("ram_delta_mb"),
        "peak_vram_mb": _med("peak_vram_mb"),
        "cupy_pool_mb": _med("cupy_pool_mb"),
        "torch_peak_vram_mb": _med("torch_peak_vram_mb"),
        "cuda_dev_delta_mb": _med("cuda_dev_delta_mb"),
        "preflight_mem_est_mb": trials[0]["preflight_mem_est_mb"],
        "extra": _aggregate_extra(trials),
        "trials": [
            {
                "ms_per_step": t["ms_per_step"],
                "setup_s": t["setup_s"],
                "loop_s": t["loop_s"],
                "wall_s": t["wall_s"],
                "peak_ram_mb": t["peak_ram_mb"],
                "ram_delta_mb": t["ram_delta_mb"],
                "trial_rss_delta_mb": t["trial_rss_delta_mb"],
                "peak_vram_mb": t["peak_vram_mb"],
                "cupy_pool_mb": t["cupy_pool_mb"],
                "torch_peak_vram_mb": t["torch_peak_vram_mb"],
                "cuda_dev_delta_mb": t["cuda_dev_delta_mb"],
            }
            for t in trials
        ],
    }
    out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return 0


def _run_subprocess(key: str, repeats: int) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_path = Path(tf.name)
    try:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_worker-key",
            key,
            "--repeats",
            str(repeats),
            "--_worker-out",
            str(out_path),
        ]
        env = dict(os.environ)
        cap_blas_threads(env)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Benchmark worker failed for {key} (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return dict(json.loads(out_path.read_text(encoding="utf-8")))
    finally:
        out_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", "-o", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument(
        "--only", action="append", default=[], help="Run only named benchmark key(s)"
    )
    parser.add_argument(
        "--list", action="store_true", help="List available benchmark keys and exit"
    )
    parser.add_argument("--_worker-key", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-out", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    cap_blas_threads()

    if args._worker_key is not None:
        return _worker_main(args._worker_key, args.repeats, Path(args._worker_out))

    if args.list:
        for s in BENCHMARK_SPECS:
            print(f"{s.key:36s} [{s.device:6s} {s.precision:6s}] {s.description}")
        return 0

    specs = list(BENCHMARK_SPECS)
    if args.only:
        want = set(args.only)
        specs = [s for s in specs if s.key in want]
        if not specs:
            raise SystemExit(f"No matching benchmark keys for --only {args.only}")

    env_info = collect_environment()
    has_gpu = bool(env_info["gpu"]["available"])

    results: list[dict[str, Any]] = []
    for i, s in enumerate(specs, start=1):
        if s.device.startswith("cuda") and not has_gpu:
            print(f"[{i:02d}/{len(specs):02d}] {s.key} ... SKIPPED (no CUDA GPU)", flush=True)
            continue
        print(f"[{i:02d}/{len(specs):02d}] {s.key} ...", flush=True)
        rec = _run_subprocess(s.key, args.repeats)
        results.append(rec)
        ms = f"{rec['ms_per_step']:.3f} ms/step" if rec["ms_per_step"] is not None else "setup-only"
        print(
            f"    OK ({ms}, setup={rec['setup_s']:.3f}s, "
            f"RAM={rec['peak_ram_mb']:.1f} MB, VRAM={rec['peak_vram_mb']:.1f} MB)",
            flush=True,
        )

    out_path = args.output.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1,
        "repeats": args.repeats,
        "environment": env_info,
        "benchmarks": results,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {len(results)} benchmark records to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
