#!/usr/bin/env python3
"""Multi-GPU / multi-node MPI validation kit for WaveSimFEM (WS7.2 / Gate G11).

Runs under real ``mpiexec`` / ``srun`` with ``mpi4py`` on an HPC cluster, and also
supports ``--local-test`` using :class:`wavesimfem.matrix_free.LocalMPIComm` so
every code path can be verified on a single workstation without ``mpi4py``.

Checks performed:
  (a) Parity vs. single-rank reference (<= 1e-12 FP64, <= 1e-5 FP32) for ``rk4``
      and ``rkl2_split``, coupled 3D Q2/Q3, periodic and non-periodic.
  (b) Node-local GPU device binding uniqueness (no two ranks on the same host
      share a GPU ordinal when ``n_gpus >= local_size``).
  (c) Host-staging fallback when ``UCX_TLS=rc,sm,^cuda`` with ``cuda_aware_mpi='auto'``.
  (d) Strong- and weak-scaling throughput (ms/step, GDOF/s, efficiency).
  (e) ``O(N/P)`` per-rank DOF/RAM/VRAM audit + rank-0 ``_mpi_model_meta`` archive publish.
  (f) Clean bounded-timeout abort (<= 60 s) when one rank raises mid-run.

Usage::

    # On an HPC cluster via Slurm / mpiexec:
    srun python tools/hpc_validate.py --gpu-grid 2x2 --modes off,on,auto --device cuda --out reports/hpc/hpc_2n2g.json

    # On a single workstation (no mpi4py required):
    python tools/hpc_validate.py --local-test --modes off,auto --device cpu --out reports/hpc/local_report.json
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import gc
import importlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "reports" / "hpc" / "hpc_report.json"


# ---------------------------------------------------------------------------
# CLI & Provenance Helpers
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--modes",
        default="off,on,auto",
        help="Comma-separated cuda_aware_mpi modes to test (subset of off,on,auto)",
    )
    parser.add_argument(
        "--cpu-ranks",
        default="1,2,4,6",
        help="Comma-separated CPU rank counts recorded in metadata / local-test sweep",
    )
    parser.add_argument(
        "--gpu-grid",
        default="auto",
        help="Cartesian process grid PXxPZ (e.g. 2x1, 2x2, 4x2) or 'auto'",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Target device for validation checks",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="Output path for machine-readable hpc_report.json",
    )
    parser.add_argument(
        "--local-test",
        action="store_true",
        help="Run in-process via LocalMPIComm (no mpi4py required; single workstation)",
    )
    parser.add_argument(
        "--abort-timeout",
        type=float,
        default=60.0,
        help="Maximum seconds allowed for the clean-abort subprocess check (<= 60 s)",
    )
    parser.add_argument(
        "--skip-abort",
        action="store_true",
        help="Skip spawning the clean-abort subprocess check",
    )
    parser.add_argument(
        "--min-scaling-efficiency",
        type=float,
        default=0.25,
        help="Minimum strong/weak scaling efficiency enforced in real MPI mode (default: 0.25)",
    )
    parser.add_argument("--_inject-abort", action="store_true", help=argparse.SUPPRESS)
    return parser


def parse_grid(spec: str, size: int | None = None) -> tuple[int, int]:
    """Parse ``PXxPZ`` or ``auto`` into a valid ``(Px, Pz)`` factorization of ``size``."""
    raw = spec.strip().lower()
    if raw == "auto":
        if size is None or size < 1:
            raise ValueError(f"MPI size must be >= 1, got {size}")
        best = (size, 1)
        for pz in range(1, int(size**0.5) + 1):
            if size % pz == 0:
                px = size // pz
                best = (px, pz)
        return best
    parts = raw.split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid --gpu-grid {spec!r}; expected 'auto' or 'PXxPZ' (e.g. '2x2')")
    px, pz = int(parts[0]), int(parts[1])
    if px <= 0 or pz <= 0:
        raise ValueError(f"Grid dimensions must be positive, got ({px}, {pz})")
    if size is not None and px * pz != size:
        raise ValueError(f"--gpu-grid {px}x{pz} requires {px * pz} ranks, but size={size}")
    return (px, pz)


def parse_modes(raw: str) -> list[str]:
    valid = {"off", "on", "auto"}
    modes = [m.strip().lower() for m in raw.split(",") if m.strip()]
    if not modes or any(m not in valid for m in modes):
        raise ValueError(
            f"Invalid --modes {raw!r}; choose comma-separated subset of {sorted(valid)}"
        )
    return modes


def parse_cpu_ranks(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"Invalid --cpu-ranks {raw!r}; expected positive integers")
    return vals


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


def _peak_ram_mb() -> float:
    try:
        psutil = importlib.import_module("psutil")

        mi = psutil.Process().memory_info()
        val = getattr(mi, "peak_wset", None)
        return float(val if val is not None else mi.rss) / (1024.0**2)
    except ImportError:
        pass
    if sys.platform != "win32":
        try:
            import resource

            raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            scale = 1.0 if platform.system() == "Darwin" else 1024.0
            return (raw * scale) / (1024.0**2)
        except ImportError:
            pass
    return 0.0


def _gpu_info(*, probe_cuda: bool = True) -> dict[str, Any]:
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


def _vram_pool_mb(dev_idx: int = 0) -> float:
    if "cupy" not in sys.modules:
        return 0.0
    with contextlib.suppress(RuntimeError, OSError, AttributeError):
        cp = sys.modules["cupy"]
        if cp.cuda.is_available():
            with cp.cuda.Device(dev_idx):
                cp.cuda.runtime.deviceSynchronize()
                return float(cp.get_default_memory_pool().total_bytes()) / (1024.0**2)
    return 0.0


def _collect_environment(
    *,
    mode: str,
    mpi_size: int,
    mpi_grid: tuple[int, int],
    device: str,
) -> dict[str, Any]:
    import scipy

    import wavesimfem

    libs: dict[str, str | None] = {
        "wavesimfem": getattr(wavesimfem, "__version__", "unknown"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cupy": None,
        "mpi4py": None,
    }
    for mod, dist_candidates in (
        ("cupy", ("cupy", "cupy-cuda12x", "cupy-cuda11x")),
        ("mpi4py", ("mpi4py",)),
    ):
        ver = None
        if mod in sys.modules:
            ver = getattr(sys.modules[mod], "__version__", "installed")
        else:
            for dist in dist_candidates:
                try:
                    ver = importlib.metadata.version(dist)
                    break
                except importlib.metadata.PackageNotFoundError:
                    continue
        libs[mod] = ver

    mpi_vendor = None
    if libs["mpi4py"] is not None and mode == "mpi":
        with contextlib.suppress(ImportError, RuntimeError, OSError, AttributeError):
            from mpi4py import MPI

            mpi_vendor = MPI.Get_library_version().splitlines()[0].strip()

    slurm = {
        k: os.environ.get(k)
        for k in (
            "SLURM_JOB_ID",
            "SLURM_NNODES",
            "SLURM_NTASKS",
            "SLURM_NTASKS_PER_NODE",
            "SLURM_JOB_PARTITION",
            "UCX_TLS",
        )
        if os.environ.get(k) is not None
    }
    return {
        "mode": mode,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "device_requested": device,
        "mpi_ranks": mpi_size,
        "mpi_grid": list(mpi_grid),
        "mpi_library": mpi_vendor,
        "slurm_env": slurm,
        "gpu": _gpu_info(probe_cuda=device != "cpu"),
        "libraries": libs,
    }


# ---------------------------------------------------------------------------
# Coupled 3D Test Configuration Builder
# ---------------------------------------------------------------------------
def _coupled_3d_cfg(
    *,
    nx: int = 6,
    nz: int = 6,
    ny_s: int = 2,
    ny_f: int = 2,
    degree: int = 2,
    integrator: str = "rk4",
    precision: str = "double",
    periodic: bool = False,
    n_steps: int = 12,
    dt: float = 1.0e-8,
    device: str = "cpu",
    cuda_aware_mpi: str | bool = "auto",
    observable: str = "pressure",
) -> dict[str, Any]:
    from wavesimfem.config import parse_and_resolve_config

    L_sens = 8.0e-3 if nx <= 32 else 0.5e-3 * float(nx)
    W_sens = 8.0e-3 if nz <= 32 else 0.5e-3 * float(nz)
    L_abs = 0.0 if periodic else (2.0e-3 if nx <= 32 else 0.125e-3 * float(nx))
    W_abs = 0.0 if periodic else (2.0e-3 if nz <= 32 else 0.125e-3 * float(nz))
    L_tot = L_sens + 2.0 * L_abs
    W_tot = W_sens + 2.0 * W_abs

    solid_layer: dict[str, Any] = {
        "name": "plate",
        "thickness": 2.0e-3,
        "rho": 2700.0,
    }
    if integrator == "rkl2_split":
        from wavesimfem.constitutive_3d import isotropic_voigt_3d

        c_mat = isotropic_voigt_3d(70.0e9, 0.33)
        solid_layer["material_model"] = "viscoelastic"
        solid_layer["C"] = c_mat.tolist()
        solid_layer["Cv"] = (2.0e-9 * c_mat).tolist()
    else:
        solid_layer["material_model"] = "isotropic"
        solid_layer["E"] = 70.0e9
        solid_layer["nu"] = 0.33

    sbcs = {
        "top": "free",
        "bottom": "free",
        "left": "periodic" if periodic else "free",
        "right": "periodic" if periodic else "free",
        "back": "periodic" if periodic else "free",
        "front": "periodic" if periodic else "free",
    }
    abcs = {
        "top": "radiation",
        "bottom": "rigid",
        "left": "periodic" if periodic else "radiation",
        "right": "periodic" if periodic else "radiation",
        "back": "periodic" if periodic else "radiation",
        "front": "periodic" if periodic else "radiation",
    }

    sens_y = 0.0032 if observable in ("pressure", "particle_velocity") else 0.0010
    sens_region = "water" if observable in ("pressure", "particle_velocity") else "plate"
    sensor_pts = [
        [0.25 * L_tot, sens_y, 0.25 * W_tot],
        [0.50 * L_tot, sens_y, 0.50 * W_tot],
        [0.75 * L_tot, sens_y, 0.75 * W_tot],
    ]
    return parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": L_sens,
                "absorb_length": L_abs,
                "sensing_width": W_sens,
                "absorb_width": W_abs,
            },
            "structure": {
                "mode": "N_layers",
                "layers": [
                    solid_layer,
                    {
                        "name": "water",
                        "thickness": 3.0e-3,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                ],
            },
            "solid_boundaries": sbcs,
            "acoustic_boundaries": abcs,
            "mesh": {
                "nx": nx,
                "nz": nz,
                "ny_per_region": [ny_s, ny_f],
                "degree": degree,
                "quadrature": "gll",
            },
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "bottom",
                "source_type": "ricker",
                "f_center": 450.0e3,
                "traction_max": 1.0e6,
                "source_x": 0.48 * L_tot,
                "source_z": 0.48 * W_tot,
                "excitation_width": 1.5e-3 if periodic else 2.2e-3,
                "source_fx": 0.3,
                "source_fy": 1.0,
                "source_fz": 0.2,
            },
            "sensors": {
                "observable": observable,
                "region": sens_region,
                "points": sensor_pts,
                "sample_rate": "50 MHz",
            },
            "absorbing_boundaries": (
                {"alpha": 0.0, "beta": 0.0} if periodic else {"alpha": 1.0e5, "beta": 0.0}
            ),
            "solver": {
                "type": "explicit",
                "engine": "matrix_free",
                "integrator": integrator,
                "step_bound": "certified",
                "CFL": 0.6,
                "dt": dt,
                "duration": dt * n_steps,
                "device": device,
                "precision": precision,
                "cuda_aware_mpi": cuda_aware_mpi,
                "record_energy": True,
            },
            "postprocess": {"run_postprocess": False},
            "output": {"write_vtk": False, "quick_plot": False},
        }
    )


def _extract_primary(res: Any) -> np.ndarray:
    if hasattr(res, "histories"):
        if "sensor_data_pressure" in res.histories:
            return np.asarray(res.histories["sensor_data_pressure"], dtype=np.float64)
        first_key = sorted(res.histories)[0]
        return np.asarray(res.histories[first_key], dtype=np.float64)
    return np.asarray(res.sensor_data_y, dtype=np.float64)


def _rel_linf(a: np.ndarray, b: np.ndarray) -> float:
    denom = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1e-30)
    return float(np.max(np.abs(a - b)) / denom)


def _compare_results(ref: Any, mpi: Any) -> tuple[float, dict[str, float], float]:
    """Compare all receiver history channels, time vector, and fluid_energy."""
    channel_errs: dict[str, float] = {}
    if hasattr(ref, "histories") and hasattr(mpi, "histories"):
        ref_keys = sorted(ref.histories)
        mpi_keys = sorted(mpi.histories)
        if ref_keys != mpi_keys:
            return float("inf"), {"key_mismatch": float("inf")}, float("inf")
        for key in ref_keys:
            ra = np.asarray(ref.histories[key], dtype=np.float64)
            ma = np.asarray(mpi.histories[key], dtype=np.float64)
            if ra.shape != ma.shape or not (np.isfinite(ra).all() and np.isfinite(ma).all()):
                channel_errs[key] = float("inf")
            else:
                channel_errs[key] = _rel_linf(ra, ma)
    else:
        channel_errs["primary"] = _rel_linf(_extract_primary(ref), _extract_primary(mpi))

    energy_err = 0.0
    ref_e = getattr(ref, "fluid_energy", None)
    mpi_e = getattr(mpi, "fluid_energy", None)
    if ref_e is not None and mpi_e is not None:
        re_arr = np.asarray(ref_e, dtype=np.float64)
        me_arr = np.asarray(mpi_e, dtype=np.float64)
        if re_arr.shape != me_arr.shape or not (
            np.isfinite(re_arr).all() and np.isfinite(me_arr).all()
        ):
            energy_err = float("inf")
        else:
            energy_err = _rel_linf(re_arr, me_arr)

    time_err = _rel_linf(
        np.asarray(ref.times, dtype=np.float64),
        np.asarray(mpi.times, dtype=np.float64),
    )
    overall = max([*channel_errs.values(), energy_err, time_err])
    return float(overall), channel_errs, float(energy_err)


# ---------------------------------------------------------------------------
# Individual Validation Checks (a)..(f)
# ---------------------------------------------------------------------------
def _run_parity_checks(
    *,
    local_test: bool,
    comm: Any | None,
    mpi_grid: tuple[int, int],
    modes: list[str],
    device: str,
) -> dict[str, Any]:
    """Check (a): multi-rank parity vs single-rank reference across integrators/orders/BCs/precisions."""
    from wavesimfem.matrix_free import build_matrix_free_model_3d, solve_matrix_free
    from wavesimfem.matrix_free.mpi_3d import run_local_mpi_3d, solve_matrix_free_mpi_3d

    if local_test:
        rank = 0
    else:
        assert comm is not None
        rank = int(comm.Get_rank())
    px, pz = mpi_grid
    nx = max(4, 2 * px * 2)
    nz = max(4, 2 * pz * 2)

    cases = [
        ("q2_rk4_nonperiodic_fp64", 2, "rk4", "double", False, 1e-12, "pressure"),
        ("q2_rk4_periodic_fp64", 2, "rk4", "double", True, 1e-12, "pressure"),
        ("q3_rk4_nonperiodic_fp64", 3, "rk4", "double", False, 1e-12, "pressure"),
        ("q2_rkl2_nonperiodic_fp64", 2, "rkl2_split", "double", False, 1e-12, "pressure"),
        ("q2_rk4_nonperiodic_fp32", 2, "rk4", "single", False, 1e-5, "pressure"),
        ("q2_rk4_displacement_fp64", 2, "rk4", "double", False, 1e-12, "displacement"),
    ]

    ca_modes = modes if device.startswith("cuda") else ["off"]
    rows: list[dict[str, Any]] = []
    all_ok = True

    for ca_mode in ca_modes:
        for name, deg, integ, prec, periodic, tol, obs in cases:
            cfg = _coupled_3d_cfg(
                nx=nx,
                nz=nz,
                degree=deg,
                integrator=integ,
                precision=prec,
                periodic=periodic,
                n_steps=8 if local_test else 20,
                dt=5.0e-9,
                device=device,
                cuda_aware_mpi=ca_mode,
                observable=obs,
            )
            ch_errs: dict[str, float] = {}
            e_err = 0.0
            if local_test:
                ref_model = build_matrix_free_model_3d(cfg)
                ref_res = solve_matrix_free(ref_model, device=device, quiet=True)
                mpi_res = run_local_mpi_3d(cfg, mpi_grid=mpi_grid, device=device, quiet=True)
                rel, ch_errs, e_err = _compare_results(ref_res, mpi_res)
                ok = bool(np.isfinite(rel) and rel <= tol)
            else:
                mpi_res = solve_matrix_free_mpi_3d(
                    cfg, comm=comm, mpi_grid=mpi_grid, cuda_aware=ca_mode, device=device, quiet=True
                )
                if rank == 0:
                    ref_model = build_matrix_free_model_3d(cfg)
                    ref_res = solve_matrix_free(ref_model, device=device, quiet=True)
                    rel, ch_errs, e_err = _compare_results(ref_res, mpi_res)
                    ok = bool(np.isfinite(rel) and rel <= tol)
                else:
                    rel = 0.0
                    ok = True
            if rank == 0:
                all_ok = all_ok and ok
                rows.append(
                    {
                        "case": name,
                        "observable": obs,
                        "cuda_aware_mode": ca_mode,
                        "cuda_aware_active": bool(mpi_res.runtime.get("cuda_aware_mpi", False)),
                        "precision": prec,
                        "rel_linf": rel,
                        "channel_errors": ch_errs,
                        "energy_rel_linf": e_err,
                        "tolerance": tol,
                        "passed": ok,
                    }
                )
    return {"passed": all_ok, "cases": rows}


def _run_device_binding_check(
    *,
    local_test: bool,
    comm: Any | None,
    device: str,
) -> dict[str, Any]:
    """Check (b): node-local GPU binding assigns distinct GPU ordinals per host when possible."""
    from wavesimfem.matrix_free.mpi_3d import _detect_local_rank, _wrap_comm

    gpu = _gpu_info(probe_cuda=device != "cpu")
    n_gpus = int(gpu["count"])
    host = socket.gethostname()

    if local_test:
        # Exercise _detect_local_rank across Slurm and OpenMPI env vars with simulated multi-GPU counts
        sim_results: list[dict[str, Any]] = []
        all_ok = True
        saved = {
            k: os.environ.get(k)
            for k in (
                "SLURM_LOCALID",
                "OMPI_COMM_WORLD_LOCAL_RANK",
                "PMI_LOCAL_RANK",
                "MV2_COMM_WORLD_LOCAL_RANK",
            )
        }
        try:
            for env_var, sim_ranks, sim_gpus in (
                ("SLURM_LOCALID", 2, 2),
                ("OMPI_COMM_WORLD_LOCAL_RANK", 4, 4),
            ):
                for k in saved:
                    os.environ.pop(k, None)
                bound: list[int] = []
                for r in range(sim_ranks):
                    os.environ[env_var] = str(r)
                    lr = _detect_local_rank(None)
                    bound.append(lr % sim_gpus)
                unique = len(set(bound)) == sim_ranks
                all_ok = all_ok and unique
                sim_results.append(
                    {
                        "env_var": env_var,
                        "local_ranks": sim_ranks,
                        "n_gpus": sim_gpus,
                        "ordinals": bound,
                        "unique": unique,
                    }
                )
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        return {
            "passed": all_ok,
            "local_emulated": True,
            "host_gpu_count": n_gpus,
            "simulations": sim_results,
        }

    # Real MPI mode: gather (rank, hostname, local_rank, gpu_ordinal, n_gpus)
    assert comm is not None
    wcomm = _wrap_comm(comm, cuda_aware="auto")
    rank = int(wcomm.Get_rank())
    local_rank = _detect_local_rank(wcomm)
    gpu_ord = (local_rank % n_gpus) if (device.startswith("cuda") and n_gpus > 0) else None
    entry = {
        "rank": rank,
        "hostname": host,
        "local_rank": local_rank,
        "gpu_ordinal": gpu_ord,
        "n_gpus": n_gpus,
    }
    gathered = wcomm.gather(entry, root=0)
    if rank != 0 or gathered is None:
        return {"passed": True}

    by_host: dict[str, list[dict[str, Any]]] = {}
    for row in gathered:
        by_host.setdefault(row["hostname"], []).append(row)

    collisions: list[str] = []
    for h_name, rows in by_host.items():
        h_gpus = rows[0]["n_gpus"]
        if device.startswith("cuda") and h_gpus >= len(rows):
            ords = [r["gpu_ordinal"] for r in rows]
            if len(set(ords)) != len(ords):
                collisions.append(f"{h_name}: duplicate GPU ordinals {ords}")
    return {
        "passed": len(collisions) == 0,
        "local_emulated": False,
        "hosts": by_host,
        "collisions": collisions,
    }


def _run_ucx_host_staging_check(
    *,
    local_test: bool,
    comm: Any | None,
    mpi_grid: tuple[int, int],
    device: str,
) -> dict[str, Any]:
    """Check (c): ``UCX_TLS=rc,sm,^cuda`` forces ``cuda_aware_mpi='auto'`` to host staging."""
    from wavesimfem.matrix_free import build_matrix_free_model_3d, solve_matrix_free
    from wavesimfem.matrix_free.mpi_3d import (
        _resolve_cuda_aware,
        run_local_mpi_3d,
        solve_matrix_free_mpi_3d,
    )

    if local_test:
        rank = 0
    else:
        assert comm is not None
        rank = int(comm.Get_rank())
    prev_ucx = os.environ.get("UCX_TLS")
    os.environ["UCX_TLS"] = "rc,sm,^cuda"
    try:
        resolved_flag = _resolve_cuda_aware("auto")
        px, pz = mpi_grid
        cfg = _coupled_3d_cfg(
            nx=max(4, 2 * px),
            nz=max(4, 2 * pz),
            degree=2,
            integrator="rk4",
            precision="double",
            periodic=False,
            n_steps=8,
            dt=5.0e-9,
            device=device,
            cuda_aware_mpi="auto",
        )
        if local_test:
            ref = solve_matrix_free(build_matrix_free_model_3d(cfg), device=device, quiet=True)
            res = run_local_mpi_3d(cfg, mpi_grid=mpi_grid, device=device, quiet=True)
            rel, _, _ = _compare_results(ref, res)
            ca_active = bool(res.runtime.get("cuda_aware_mpi", False))
            ok = (not resolved_flag) and (not ca_active) and (rel <= 1e-12)
        else:
            res = solve_matrix_free_mpi_3d(
                cfg, comm=comm, mpi_grid=mpi_grid, cuda_aware="auto", device=device, quiet=True
            )
            if rank == 0:
                ref = solve_matrix_free(build_matrix_free_model_3d(cfg), device=device, quiet=True)
                rel, _, _ = _compare_results(ref, res)
                ca_active = bool(res.runtime.get("cuda_aware_mpi", False))
                ok = (not resolved_flag) and (not ca_active) and (rel <= 1e-12)
            else:
                rel = 0.0
                ca_active = False
                ok = True
    finally:
        if prev_ucx is None:
            os.environ.pop("UCX_TLS", None)
        else:
            os.environ["UCX_TLS"] = prev_ucx

    return {
        "passed": ok,
        "ucx_tls": "rc,sm,^cuda",
        "resolved_cuda_aware": resolved_flag,
        "runtime_cuda_aware": ca_active,
        "rel_linf": rel,
    }


def _run_cpu_rank_sweep_check(
    *,
    local_test: bool,
    cpu_ranks: list[int],
) -> dict[str, Any]:
    """Verify CPU parity across requested rank counts (e.g. 1, 2, 4, 6) in local-test mode."""
    if not local_test:
        return {
            "passed": True,
            "local_emulated": False,
            "requested_cpu_ranks": cpu_ranks,
            "note": "In real MPI runs, invoke one srun/mpiexec step per CPU rank count.",
        }

    from wavesimfem.matrix_free import build_matrix_free_model_3d, solve_matrix_free
    from wavesimfem.matrix_free.mpi_3d import run_local_mpi_3d

    max_px = max(parse_grid("auto", r)[0] for r in cpu_ranks)
    max_pz = max(parse_grid("auto", r)[1] for r in cpu_ranks)
    nx = max(4, 2 * max_px)
    nz = max(4, 2 * max_pz)
    cfg = _coupled_3d_cfg(
        nx=nx,
        nz=nz,
        degree=2,
        integrator="rk4",
        precision="double",
        periodic=False,
        n_steps=6,
        dt=5.0e-9,
        device="cpu",
        cuda_aware_mpi="off",
    )
    ref_res = solve_matrix_free(build_matrix_free_model_3d(cfg), device="cpu", quiet=True)

    rows: list[dict[str, Any]] = []
    all_ok = True
    for n_ranks in cpu_ranks:
        grid = parse_grid("auto", n_ranks)
        mpi_res = run_local_mpi_3d(cfg, mpi_grid=grid, device="cpu", quiet=True)
        rel, ch_errs, e_err = _compare_results(ref_res, mpi_res)
        ok = bool(np.isfinite(rel) and rel <= 1e-12)
        all_ok = all_ok and ok
        rows.append(
            {
                "ranks": n_ranks,
                "grid": list(grid),
                "rel_linf": rel,
                "channel_errors": ch_errs,
                "energy_rel_linf": e_err,
                "tolerance": 1e-12,
                "passed": ok,
            }
        )
    return {"passed": all_ok, "local_emulated": True, "cases": rows}


def _measure_local_dofs_local_mpi(
    cfg: dict[str, Any],
    *,
    nx_global: int,
    nz_global: int,
    degree: int,
    mpi_grid: tuple[int, int],
) -> tuple[int, list[int]]:
    """Build real per-rank submodels via LocalMPIComm threads to measure O(N/P) local DOFs."""
    from wavesimfem.materials import structure_from_config
    from wavesimfem.matrix_free.mpi_3d import (
        CartesianDecomp3D,
        LocalMPIComm,
        build_local_submodel_3d,
    )

    px, pz = mpi_grid
    size = px * pz
    summary = structure_from_config(cfg)
    comms = LocalMPIComm.create_group(size)
    local_counts = [0] * size
    global_dofs = [0] * size
    errors: list[BaseException | None] = [None] * size

    def _worker(r: int) -> None:
        try:
            decomp = CartesianDecomp3D.build(
                r, size, nx_global, nz_global, degree, mpi_grid=mpi_grid
            )
            bundle = build_local_submodel_3d(cfg, decomp, comms[r], summary)
            local_counts[r] = int(bundle.model.n_solid_dofs + bundle.model.n_fluid_dofs)
            global_dofs[r] = int(bundle.ndofs_global)
        except BaseException as exc:  # noqa: BLE001 — capture worker thread exception, abort peers, re-raise on main thread
            errors[r] = exc
            comms[r]._abort(exc)

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    root_err = comms[0]._fabric._abort_exc
    if root_err is not None:
        raise root_err
    for err in errors:
        if err is not None:
            raise err
    return global_dofs[0], local_counts


def _run_scaling_and_memory_checks(
    *,
    local_test: bool,
    comm: Any | None,
    mpi_grid: tuple[int, int],
    device: str,
    min_scaling_efficiency: float = 0.25,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Checks (d) strong/weak scaling & (e) O(N/P) per-rank memory + rank-0 archive publish."""
    from wavesimfem._publishing import publish_simulation_result
    from wavesimfem.materials import structure_from_config
    from wavesimfem.matrix_free import build_matrix_free_model_3d, solve_matrix_free
    from wavesimfem.matrix_free.mpi_3d import (
        CartesianDecomp3D,
        _detect_local_rank,
        _wrap_comm,
        build_local_submodel_3d,
        run_local_mpi_3d,
        solve_matrix_free_mpi_3d,
    )

    if local_test:
        rank = 0
    else:
        assert comm is not None
        rank = int(comm.Get_rank())
    px, pz = mpi_grid
    size = px * pz

    # Strong scaling: fixed global grid sized to saturate real GPUs/CPUs
    is_real_gpu = (not local_test) and device.startswith("cuda")
    if local_test:
        base_nx = max(4, 2 * px * 2)
        base_nz = max(4, 2 * pz * 2)
        ny_s = ny_f = 2
        steps = 8
    elif is_real_gpu:
        # ~3.4M DOFs strong / up to ~13.7M DOFs weak (4 GPUs) so compute outweighs launch latency
        base_nx = max(128, 32 * px)
        base_nz = max(128, 32 * pz)
        ny_s = ny_f = 6
        steps = 20
    else:
        base_nx = max(8, 2 * px * 4)
        base_nz = max(8, 2 * pz * 4)
        ny_s = ny_f = 2
        steps = 20

    cfg_strong = _coupled_3d_cfg(
        nx=base_nx,
        nz=base_nz,
        ny_s=ny_s,
        ny_f=ny_f,
        degree=2,
        integrator="rk4",
        precision="double",
        n_steps=steps,
        dt=5.0e-9,
        device=device,
        cuda_aware_mpi="auto",
    )

    if local_test:
        m1 = build_matrix_free_model_3d(cfg_strong)
        r1 = solve_matrix_free(m1, device=device, quiet=True)
        strong_1_ms = 1000.0 * float(r1.loop_seconds) / max(1, r1.n_steps)
        global_dofs = int(m1.n_solid_dofs + m1.n_fluid_dofs)

        rp = run_local_mpi_3d(cfg_strong, mpi_grid=mpi_grid, device=device, quiet=True)
        strong_p_ms = 1000.0 * float(rp.loop_seconds) / max(1, rp.n_steps)

        # Weak scaling: multiply (nx, nz) by (px, pz)
        weak_nx = base_nx * px
        weak_nz = base_nz * pz
        cfg_weak = _coupled_3d_cfg(
            nx=weak_nx,
            nz=weak_nz,
            degree=2,
            integrator="rk4",
            precision="double",
            n_steps=steps,
            dt=5.0e-9,
            device=device,
            cuda_aware_mpi="auto",
        )
        rw = run_local_mpi_3d(cfg_weak, mpi_grid=mpi_grid, device=device, quiet=True)
        weak_p_ms = 1000.0 * float(rw.loop_seconds) / max(1, rw.n_steps)

        # O(N/P) local submodel DOF verification across every rank in the decomposition
        weak_dofs, local_dof_counts = _measure_local_dofs_local_mpi(
            cfg_weak,
            nx_global=weak_nx,
            nz_global=weak_nz,
            degree=2,
            mpi_grid=mpi_grid,
        )
        max_local_dofs = max(local_dof_counts)
        dof_ratio = max_local_dofs / max(1, weak_dofs)
        # Allow seam overlap margin on small grids (strictly < 0.85 when size > 1)
        onp_ok = (dof_ratio < 0.85) if size > 1 else True

        # Verify rank-0 archive publish via _mpi_model_meta without global model build
        pub_ok = False
        tmp_pub = Path(tempfile.mkdtemp(prefix="hpc_pub_"))
        try:
            meta = getattr(rp, "_mpi_model_meta", None)
            if meta is not None:
                npz_path, _ = publish_simulation_result(
                    dict(cfg_strong), meta, rp, str(tmp_pub), time.perf_counter(), "HPC_TEST"
                )
                with np.load(npz_path, allow_pickle=False) as z:
                    pub_ok = bool(
                        "sensor_data_pressure" in z.files
                        and np.isfinite(z["sensor_data_pressure"]).all()
                    )
        finally:
            shutil.rmtree(tmp_pub, ignore_errors=True)

        timings_ok = bool(
            math.isfinite(strong_1_ms)
            and strong_1_ms > 0.0
            and math.isfinite(strong_p_ms)
            and strong_p_ms > 0.0
            and math.isfinite(weak_p_ms)
            and weak_p_ms > 0.0
        )
        scaling = {
            "passed": timings_ok,
            "local_emulated": True,
            "threshold_enforced": False,
            "strong": {
                "ranks": size,
                "global_dofs": global_dofs,
                "single_rank_ms_per_step": round(strong_1_ms, 4),
                "mpi_ms_per_step": round(strong_p_ms, 4),
                "gdof_per_s": round(
                    global_dofs * steps * 4.0 / max(float(rp.loop_seconds), 1e-12) / 1e9, 4
                ),
                "speedup": round(strong_1_ms / max(strong_p_ms, 1e-9), 4),
                "efficiency": round((strong_1_ms / max(strong_p_ms, 1e-9)) / size, 4),
            },
            "weak": {
                "ranks": size,
                "global_dofs": weak_dofs,
                "single_rank_ms_per_step": round(strong_1_ms, 4),
                "mpi_ms_per_step": round(weak_p_ms, 4),
                "efficiency": round(strong_1_ms / max(weak_p_ms, 1e-9), 4),
            },
        }
        memory = {
            "passed": bool(onp_ok and pub_ok),
            "local_emulated": True,
            "weak_global_dofs": weak_dofs,
            "per_rank_local_dofs": local_dof_counts,
            "max_local_to_global_dof_ratio": round(dof_ratio, 4),
            "expected_ideal_ratio": round(1.0 / size, 4),
            "peak_ram_mb": round(_peak_ram_mb(), 2),
            "peak_vram_mb": round(_vram_pool_mb(0), 2),
            "rank0_meta_publish_ok": pub_ok,
        }
        return scaling, memory

    # Real MPI path: warm up 2 steps before timing so JIT / UCX init / pool growth aren't counted
    assert comm is not None
    cfg_strong_w = _coupled_3d_cfg(
        nx=base_nx,
        nz=base_nz,
        ny_s=ny_s,
        ny_f=ny_f,
        degree=2,
        integrator="rk4",
        precision="double",
        n_steps=2,
        dt=5.0e-9,
        device=device,
        cuda_aware_mpi="auto",
    )
    solve_matrix_free_mpi_3d(
        cfg_strong_w, comm=comm, mpi_grid=mpi_grid, cuda_aware="auto", device=device, quiet=True
    )
    comm.Barrier()
    rp = solve_matrix_free_mpi_3d(
        cfg_strong, comm=comm, mpi_grid=mpi_grid, cuda_aware="auto", device=device, quiet=True
    )
    strong_p_ms = 1000.0 * float(rp.loop_seconds) / max(1, rp.n_steps)
    meta_strong = getattr(rp, "_mpi_model_meta", None)
    global_dofs = int(meta_strong.ndofs_global) if meta_strong is not None else 0

    if rank == 0:
        solve_matrix_free(build_matrix_free_model_3d(cfg_strong_w), device=device, quiet=True)
        m1 = build_matrix_free_model_3d(cfg_strong)
        r1 = solve_matrix_free(m1, device=device, quiet=True)
        strong_1_ms = 1000.0 * float(r1.loop_seconds) / max(1, r1.n_steps)
    else:
        strong_1_ms = 0.0

    weak_nx = base_nx * px
    weak_nz = base_nz * pz
    cfg_weak_w = _coupled_3d_cfg(
        nx=weak_nx,
        nz=weak_nz,
        ny_s=ny_s,
        ny_f=ny_f,
        degree=2,
        integrator="rk4",
        precision="double",
        n_steps=2,
        dt=5.0e-9,
        device=device,
        cuda_aware_mpi="auto",
    )
    cfg_weak = _coupled_3d_cfg(
        nx=weak_nx,
        nz=weak_nz,
        ny_s=ny_s,
        ny_f=ny_f,
        degree=2,
        integrator="rk4",
        precision="double",
        n_steps=steps,
        dt=5.0e-9,
        device=device,
        cuda_aware_mpi="auto",
    )
    solve_matrix_free_mpi_3d(
        cfg_weak_w, comm=comm, mpi_grid=mpi_grid, cuda_aware="auto", device=device, quiet=True
    )
    comm.Barrier()
    rw = solve_matrix_free_mpi_3d(
        cfg_weak, comm=comm, mpi_grid=mpi_grid, cuda_aware="auto", device=device, quiet=True
    )
    weak_p_ms = 1000.0 * float(rw.loop_seconds) / max(1, rw.n_steps)

    wcomm = _wrap_comm(comm, cuda_aware="auto")
    summary_weak = structure_from_config(cfg_weak)
    decomp_weak = CartesianDecomp3D.build(rank, size, weak_nx, weak_nz, 2, mpi_grid=mpi_grid)
    bundle_weak = build_local_submodel_3d(cfg_weak, decomp_weak, wcomm, summary_weak)
    weak_dofs = int(bundle_weak.ndofs_global)
    local_solid = int(bundle_weak.model.n_solid_dofs)
    local_fluid = int(bundle_weak.model.n_fluid_dofs)

    gpu_count = int(_gpu_info(probe_cuda=device.startswith("cuda"))["count"])
    rank_gpu_ord: int | None = (
        (_detect_local_rank(wcomm) % gpu_count)
        if (device.startswith("cuda") and gpu_count > 0)
        else None
    )
    local_mem = {
        "rank": rank,
        "gpu_ordinal": rank_gpu_ord,
        "peak_ram_mb": round(_peak_ram_mb(), 2),
        "peak_vram_mb": round(_vram_pool_mb(rank_gpu_ord), 2) if rank_gpu_ord is not None else 0.0,
        "local_solid_dofs": local_solid,
        "local_fluid_dofs": local_fluid,
        "local_dofs": local_solid + local_fluid,
    }
    all_mem = comm.gather(local_mem, root=0)
    if rank != 0:
        return {"passed": True}, {"passed": True}

    max_local_dofs = max(r["local_dofs"] for r in all_mem)
    dof_ratio = max_local_dofs / max(1, weak_dofs)
    onp_ok = (dof_ratio < 0.85) if size > 1 else True

    pub_ok = False
    tmp_pub = Path(tempfile.mkdtemp(prefix="hpc_pub_"))
    try:
        if meta_strong is not None:
            npz_path, _ = publish_simulation_result(
                dict(cfg_strong), meta_strong, rp, str(tmp_pub), time.perf_counter(), "HPC_MPI"
            )
            with np.load(npz_path, allow_pickle=False) as z:
                pub_ok = bool(
                    "sensor_data_pressure" in z.files
                    and np.isfinite(z["sensor_data_pressure"]).all()
                )
    finally:
        shutil.rmtree(tmp_pub, ignore_errors=True)

    strong_eff = (strong_1_ms / max(strong_p_ms, 1e-9)) / size
    weak_eff = strong_1_ms / max(weak_p_ms, 1e-9)
    timings_ok = bool(
        math.isfinite(strong_1_ms)
        and strong_1_ms > 0.0
        and math.isfinite(strong_p_ms)
        and strong_p_ms > 0.0
        and math.isfinite(weak_p_ms)
        and weak_p_ms > 0.0
    )
    eff_ok = size == 1 or (
        strong_eff >= min_scaling_efficiency and weak_eff >= min_scaling_efficiency
    )
    scaling = {
        "passed": bool(timings_ok and eff_ok),
        "local_emulated": False,
        "threshold_enforced": True,
        "min_efficiency": float(min_scaling_efficiency),
        "strong": {
            "ranks": size,
            "global_dofs": global_dofs,
            "single_rank_ms_per_step": round(strong_1_ms, 4),
            "mpi_ms_per_step": round(strong_p_ms, 4),
            "gdof_per_s": round(
                global_dofs * steps * 4.0 / max(float(rp.loop_seconds), 1e-12) / 1e9, 4
            ),
            "speedup": round(strong_1_ms / max(strong_p_ms, 1e-9), 4),
            "efficiency": round(strong_eff, 4),
        },
        "weak": {
            "ranks": size,
            "global_dofs": weak_dofs,
            "single_rank_ms_per_step": round(strong_1_ms, 4),
            "mpi_ms_per_step": round(weak_p_ms, 4),
            "efficiency": round(weak_eff, 4),
        },
    }
    memory = {
        "passed": bool(onp_ok and pub_ok),
        "local_emulated": False,
        "weak_global_dofs": weak_dofs,
        "max_local_to_global_dof_ratio": round(dof_ratio, 4),
        "expected_ideal_ratio": round(1.0 / size, 4),
        "ranks": all_mem,
        "max_rank_ram_mb": max(r["peak_ram_mb"] for r in all_mem),
        "max_rank_vram_mb": max(r["peak_vram_mb"] for r in all_mem),
        "rank0_meta_publish_ok": pub_ok,
    }
    return scaling, memory


_INJECTED_ABORT_MARKER = "injected rank-1 abort failure"

_MPI_ENV_PREFIXES = (
    "PMIX_",
    "PMI_",
    "OPAL_",
    "MV2_",
    "HYDRA_",
    "I_MPI_",
    "MPIR_",
    "SLURM_",
)
# Strip OpenMPI runtime/job variables while preserving cluster fabric MCA config (btl/mtl/pml/coll).
_OMPI_RUNTIME_MCA_PREFIXES = (
    "OMPI_MCA_ORTE_",
    "OMPI_MCA_ESS",
    "OMPI_MCA_PMIX",
    "OMPI_MCA_PRTE_",
    "OMPI_MCA_RMAPS_",
    "OMPI_MCA_SHMEM_",
    "OMPI_MCA_INITIAL_WDIR",
    "OMPI_MCA_MPI_OVERSUBSCRIBE",
)
_MPI_ENV_EXACT = frozenset(
    {
        "SLURM_PROCID",
        "SLURM_LOCALID",
        "SLURM_NODEID",
        "SLURM_GTIDS",
        "SLURM_NTASKS",
        "SLURM_NPROCS",
        "SLURM_TASKS_PER_NODE",
        "SLURM_TOPOLOGY_ADDR",
    }
)


def _sanitized_mpi_subprocess_env() -> dict[str, str]:
    """Strip parent MPI/Slurm step variables while preserving cluster OMPI_MCA_* transport config."""
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        ku = k.upper()
        if ku in _MPI_ENV_EXACT or ku.startswith(_MPI_ENV_PREFIXES):
            continue
        if ku.startswith("OMPI_") and (
            not ku.startswith("OMPI_MCA_") or ku.startswith(_OMPI_RUNTIME_MCA_PREFIXES)
        ):
            continue
        env[k] = v
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("UCX_VFS_ENABLE", "n")
    return env


def _inject_abort_worker(*, local_test: bool = False) -> int:
    """Internal subprocess entry point that injects a failure on rank 1 during MPI execution."""
    if not local_test:
        try:
            from mpi4py import MPI

            from wavesimfem.matrix_free.mpi_3d import _MPI4PyWrapper, solve_matrix_free_mpi_3d

            class _AbortingMPIWrapper(_MPI4PyWrapper):
                def allreduce_max(self, value: float) -> float:
                    if self.Get_rank() == 1 or self.Get_size() == 1:
                        raise RuntimeError(_INJECTED_ABORT_MARKER)
                    return super().allreduce_max(value)

            comm = MPI.COMM_WORLD
            cfg = _coupled_3d_cfg(nx=4, nz=4, n_steps=4, device="cpu")
            try:
                solve_matrix_free_mpi_3d(
                    cfg,
                    comm=_AbortingMPIWrapper(comm, cuda_aware=False),
                    mpi_grid="auto",
                    device="cpu",
                    quiet=True,
                )
            except BaseException as exc:  # noqa: BLE001 — flush injected error and abort communicator cleanly
                sys.stderr.write(f"[rank {comm.Get_rank()}] {type(exc).__name__}: {exc}\n")
                sys.stderr.flush()
                comm.Abort(1)
                return 1
            return 0
        except ImportError:
            pass

    from wavesimfem.matrix_free.mpi_3d import LocalMPIComm, solve_matrix_free_mpi_3d

    abort_ev = threading.Event()

    class _AbortingComm(LocalMPIComm):
        def allreduce_max(self, value: float) -> float:
            if self.Get_rank() == 1:
                abort_ev.set()
                raise RuntimeError(_INJECTED_ABORT_MARKER)
            if abort_ev.wait(timeout=5.0):
                raise RuntimeError("peer rank-1 aborted")
            return super().allreduce_max(value)

    bases = LocalMPIComm.create_group(2)
    comms = [_AbortingComm(b.Get_rank(), b.Get_size(), b._fabric) for b in bases]
    cfg = _coupled_3d_cfg(nx=4, nz=4, n_steps=4, device="cpu")
    errors: list[BaseException | None] = [None, None]

    def _rank_worker(r: int) -> None:
        try:
            solve_matrix_free_mpi_3d(
                cfg,
                comm=comms[r],
                mpi_grid=(2, 1),
                device="cpu",
                quiet=True,
            )
        except BaseException as exc:  # noqa: BLE001 — capture worker thread exception to re-raise on main thread
            errors[r] = exc

    threads = [threading.Thread(target=_rank_worker, args=(r,)) for r in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors[1] is not None:
        raise errors[1] from None
    if errors[0] is not None:
        raise errors[0] from None
    return 0


def _build_mpi_abort_command(script: str) -> tuple[list[str], dict[str, str]] | None:
    """Select ``srun`` (inside Slurm) or ``mpiexec``/``mpirun`` for a 2-rank abort probe."""
    if os.environ.get("SLURM_JOB_ID"):
        srun = shutil.which("srun")
        if srun is not None:
            env = _sanitized_mpi_subprocess_env()
            for keep in (
                "SLURM_JOB_ID",
                "SLURM_JOB_NODELIST",
                "SLURM_NODELIST",
                "SLURM_JOB_NUM_NODES",
                "SLURM_NNODES",
                "SLURM_CLUSTER_NAME",
                "SLURM_JOB_PARTITION",
                "SLURM_JOB_ACCOUNT",
            ):
                if keep in os.environ:
                    env[keep] = os.environ[keep]
            return [
                srun,
                "--mpi=pmix",
                "--overlap",
                "-n",
                "2",
                sys.executable,
                script,
                "--_inject-abort",
            ], env
    launcher = shutil.which("mpiexec") or shutil.which("mpirun")
    if launcher is None:
        return None
    cmd = [launcher]
    try:
        ver = subprocess.run(
            [launcher, "--version"], capture_output=True, text=True, timeout=5.0, check=False
        )
        ver_txt = f"{ver.stdout}\n{ver.stderr}".lower()
        if any(tok in ver_txt for tok in ("open mpi", "open-mpi", "open-rte", "openrte")):
            cmd.append("--oversubscribe")
    except (OSError, subprocess.SubprocessError):
        pass
    cmd.extend(["-n", "2", sys.executable, script, "--_inject-abort"])
    return cmd, _sanitized_mpi_subprocess_env()


def _run_clean_abort_check(*, local_test: bool, timeout_s: float) -> dict[str, Any]:
    """Check (f): bounded-timeout subprocess exits non-zero with the injected failure marker."""
    script = str(Path(__file__).resolve())
    if local_test:
        cmd = [sys.executable, script, "--_inject-abort", "--local-test"]
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
    else:
        launch = _build_mpi_abort_command(script)
        if launch is None:
            return {
                "passed": False,
                "error": "Neither srun (Slurm) nor mpiexec/mpirun found in PATH for abort check",
            }
        cmd, env = launch

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
            check=False,
        )
        elapsed = time.perf_counter() - t0
        combined = f"{proc.stdout}\n{proc.stderr}"
        marker_found = _INJECTED_ABORT_MARKER in combined
        ok = (proc.returncode != 0) and marker_found
        res: dict[str, Any] = {
            "passed": ok,
            "local_emulated": local_test,
            "returncode": int(proc.returncode),
            "marker_found": marker_found,
            "expected_marker": _INJECTED_ABORT_MARKER,
            "elapsed_s": round(elapsed, 3),
            "timeout_s": timeout_s,
            "command": cmd,
        }
        if not ok:
            res["stderr_tail"] = proc.stderr[-1000:]
            res["stdout_tail"] = proc.stdout[-1000:]
        return res
    except subprocess.TimeoutExpired:
        return {
            "passed": False,
            "local_emulated": local_test,
            "returncode": None,
            "marker_found": False,
            "expected_marker": _INJECTED_ABORT_MARKER,
            "elapsed_s": timeout_s,
            "timeout_s": timeout_s,
            "error": f"Abort check hung beyond {timeout_s}s timeout",
        }


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args._inject_abort:
        return _inject_abort_worker(local_test=bool(args.local_test))

    from wavesimfem.reporting import set_verbosity

    set_verbosity("ERROR")
    modes = parse_modes(args.modes)
    cpu_ranks = parse_cpu_ranks(args.cpu_ranks)
    if not args.skip_abort and (
        not math.isfinite(float(args.abort_timeout)) or float(args.abort_timeout) <= 0.0
    ):
        raise ValueError(f"--abort-timeout must be finite and positive, got {args.abort_timeout!r}")

    if args.local_test:
        comm = None
        rank = 0
        mpi_grid = (
            parse_grid(args.gpu_grid, None) if args.gpu_grid.strip().lower() != "auto" else (2, 1)
        )
        mpi_size = mpi_grid[0] * mpi_grid[1]
    else:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        rank = int(comm.Get_rank())
        mpi_size = int(comm.Get_size())
        mpi_grid = parse_grid(args.gpu_grid, mpi_size)

    resolved_device = args.device
    if resolved_device == "auto":
        gpu = _gpu_info(probe_cuda=True)
        resolved_device = "cuda" if gpu["available"] else "cpu"

    parity = _run_parity_checks(
        local_test=args.local_test,
        comm=comm,
        mpi_grid=mpi_grid,
        modes=modes,
        device=resolved_device,
    )
    cpu_sweep = _run_cpu_rank_sweep_check(
        local_test=args.local_test,
        cpu_ranks=cpu_ranks,
    )
    binding = _run_device_binding_check(
        local_test=args.local_test,
        comm=comm,
        device=resolved_device,
    )
    ucx = _run_ucx_host_staging_check(
        local_test=args.local_test,
        comm=comm,
        mpi_grid=mpi_grid,
        device=resolved_device,
    )
    scaling, memory = _run_scaling_and_memory_checks(
        local_test=args.local_test,
        comm=comm,
        mpi_grid=mpi_grid,
        device=resolved_device,
        min_scaling_efficiency=float(args.min_scaling_efficiency),
    )

    exit_code = 0
    if rank == 0:
        abort = (
            {"passed": True, "skipped": True}
            if args.skip_abort
            else _run_clean_abort_check(
                local_test=args.local_test, timeout_s=float(args.abort_timeout)
            )
        )
        checks = {
            "parity": parity,
            "cpu_rank_sweep": cpu_sweep,
            "device_binding": binding,
            "ucx_host_staging": ucx,
            "scaling": scaling,
            "memory_onp_and_publish": memory,
            "clean_abort": abort,
        }
        overall_passed = all(bool(c["passed"]) for c in checks.values())
        hashes = git_tree_hashes(REPO_ROOT)
        report = {
            "schema_version": 1,
            "report_kind": "hpc_validate",
            "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "git_commit": hashes["head"],
            "git_src_tree": hashes["src_tree"],
            "git_tests_tree": hashes["tests_tree"],
            "config": {
                "modes": modes,
                "cpu_ranks": cpu_ranks,
                "gpu_grid": list(mpi_grid),
                "device": resolved_device,
                "local_test": bool(args.local_test),
            },
            "environment": _collect_environment(
                mode="local_test" if args.local_test else "mpi",
                mpi_size=mpi_size,
                mpi_grid=mpi_grid,
                device=resolved_device,
            ),
            "checks": checks,
            "passed": overall_passed,
        }
        out_path = args.out.resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        gc.collect()
        print(
            json.dumps(
                {
                    "hpc_report": str(out_path),
                    "passed": overall_passed,
                    "checks": {k: v["passed"] for k, v in checks.items()},
                }
            )
        )
        exit_code = 0 if overall_passed else 1

    if comm is not None:
        comm.Barrier()
        exit_code = int(comm.bcast(exit_code, root=0))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
