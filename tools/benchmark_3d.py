#!/usr/bin/env python3
"""Tier 3 GPU efficiency, kernel resource, memory-leak, and throughput gate for 3D GLL CUDA Graphs.

Verifies on an available CUDA GPU:
  1. Shared memory <= 6.0 KB FP64 and 0 B local register spills across Q1-Q5 3D solid/fluid kernels.
  2. Zero GPU memory pool leak across 5,000 CUDA-Graph RK4 steps.
  3. Measured GPU VRAM footprint compared against ``preflight_estimate``.
  4. Throughput report in GDOF/s and ms/step for FP64 and FP32.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

import wavesimfem
from wavesimfem.config import parse_and_resolve_config
from wavesimfem.device import ensure_cuda_dll_directories, select_device
from wavesimfem.materials import preflight_estimate, structure_from_config
from wavesimfem.matrix_free.adjoint_3d import _compile_mf_adj_3d_module
from wavesimfem.matrix_free.kernels._sem_gll_3d import compile_sem_gll_3d_module
from wavesimfem.matrix_free.model_3d import build_matrix_free_model_3d
from wavesimfem.matrix_free.runner import solve_matrix_free
from wavesimfem.matrix_free.unstructured_hex3d import _compile_uhex_3d_module


def _make_3d_bench_cfg(
    *,
    degree: int,
    nx: int,
    ny: int,
    nz: int,
    precision: str = "double",
    dt: float = 1.0e-8,
    n_steps: int = 100,
    device: str = "cuda:0",
) -> dict:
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
                "integrator": "rk4",
                "step_bound": "certified",
                "CFL": 0.7,
                "dt": dt,
                "duration": dt * n_steps,
                "device": device,
                "precision": precision,
            },
            "postprocess": {"run_postprocess": False},
        }
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5000, help="Leak-check CUDA-Graph step count")
    parser.add_argument("--skip-leak", action="store_true", help="Skip 5000-step leak test")
    parser.add_argument(
        "--allow-skip",
        action="store_true",
        help="Exit 0 instead of non-zero when no CUDA GPU is available",
    )
    args = parser.parse_args(argv)

    dev = select_device("auto", log_func=None)
    if not dev.is_gpu:
        if args.allow_skip:
            print("No CUDA GPU detected; Tier 3 GPU benchmark skipped (--allow-skip).")
            return 0
        print(
            "ERROR: No CUDA GPU detected; Tier 3 GPU gate requires a CUDA GPU "
            "(pass --allow-skip to exit 0 without running).",
            file=sys.stderr,
        )
        return 2

    ensure_cuda_dll_directories()
    import cupy as cp

    print(f"=== WaveSimFEM v{wavesimfem.__version__} Tier 3 3D GPU Gate ({dev.summary()}) ===")

    dev_idx = int(dev.device.split(":", 1)[1]) if ":" in dev.device else 0
    # 1. Kernel shared-memory & spill audit across Q1..Q5 (FP64 & FP32)
    print(
        "\n1. Kernel Resource Audit (Q1-Q5 3D Solid & Fluid GLL, FP64 <= 6.0 KB smem, 0 B spills):"
    )
    for deg in range(1, 6):
        for prec, dtype_name in (("double", "float64"), ("single", "float32")):
            mod = compile_sem_gll_3d_module(deg, dtype_name, dev_idx)
            for label, fn_name in (
                ("solid", "sem_gll_3d_solid_op"),
                ("fluid", "sem_gll_3d_fluid_op"),
            ):
                kern = mod.get_function(fn_name)
                smem = int(kern.attributes["shared_size_bytes"])
                local_b = int(kern.attributes["local_size_bytes"])
                regs = int(kern.attributes["num_regs"])
                print(
                    f"   Q{deg} {label:5s} {prec:6s}: smem={smem / 1024:4.2f} KB, "
                    f"regs={regs:2d}, local_spill={local_b} B"
                )
                if prec == "double" and smem > 6144:
                    raise RuntimeError(f"Q{deg} {label} FP64 smem {smem} B > 6144 B")
                if local_b != 0:
                    raise RuntimeError(f"Q{deg} {label} {prec} register spill {local_b} B != 0 B")

    print("\n1b. Adjoint Sensitivity & Curved Unstructured Hex Kernel Audit (0 B spills):")
    for deg in range(1, 6):
        mod_adj = _compile_mf_adj_3d_module(
            deg, "float64", dev_idx, periodic_x=False, periodic_z=False
        )
        ks_g = mod_adj.get_function("sem_gll_3d_solid_grad_op")
        kf_g = mod_adj.get_function("sem_gll_3d_fluid_grad_op")
        s_spill = int(ks_g.attributes["local_size_bytes"])
        f_spill = int(kf_g.attributes["local_size_bytes"])
        print(f"   Adjoint Q{deg} FP64: solid_grad spill={s_spill} B, fluid_grad spill={f_spill} B")
        if s_spill != 0:
            raise RuntimeError(f"Adjoint Q{deg} solid_grad register spill {s_spill} B != 0 B")
        if f_spill != 0:
            raise RuntimeError(f"Adjoint Q{deg} fluid_grad register spill {f_spill} B != 0 B")
    for deg in range(1, 5):
        mod_uh = _compile_uhex_3d_module(deg, "float64", dev_idx)
        ks_u = mod_uh.get_function("uhex_3d_solid_op")
        kf_u = mod_uh.get_function("uhex_3d_fluid_op")
        sm_u = int(ks_u.attributes["shared_size_bytes"])
        s_spill_u = int(ks_u.attributes["local_size_bytes"])
        f_spill_u = int(kf_u.attributes["local_size_bytes"])
        print(
            f"   Curved Hex Q{deg} FP64: smem={sm_u / 1024:4.2f} KB, "
            f"solid spill={s_spill_u} B, "
            f"fluid spill={f_spill_u} B"
        )
        if sm_u > 6144:
            raise RuntimeError(f"Curved Hex Q{deg} FP64 smem {sm_u} B > 6144 B")
        if s_spill_u != 0:
            raise RuntimeError(f"Curved Hex Q{deg} solid register spill {s_spill_u} B != 0 B")
        if f_spill_u != 0:
            raise RuntimeError(f"Curved Hex Q{deg} fluid register spill {f_spill_u} B != 0 B")

    # 2. Zero GPU memory leak over 5,000 CUDA-Graph steps (Q4)
    if not args.skip_leak:
        print(f"\n2. Zero GPU Memory Leak Gate ({args.steps} CUDA-Graph steps on Q4):")
        cfg_leak = _make_3d_bench_cfg(
            degree=4,
            nx=8,
            ny=2,
            nz=8,
            precision="double",
            dt=5.0e-9,
            n_steps=args.steps,
            device=dev.device,
        )
        m_leak = build_matrix_free_model_3d(cfg_leak)
        with cp.cuda.Device(dev_idx):
            pool = cp.get_default_memory_pool()
            # Warm-up compile & cache
            solve_matrix_free(m_leak, device=dev, quiet=True)
            cp.cuda.Device(dev_idx).synchronize()
            pool.free_all_blocks()
            before = int(pool.used_bytes())
            t0 = time.perf_counter()
            res_leak = solve_matrix_free(m_leak, device=dev, quiet=True)
            cp.cuda.Device(dev_idx).synchronize()
            elapsed = time.perf_counter() - t0
            pool.free_all_blocks()
            after = int(pool.used_bytes())
        delta = after - before
        n_dofs_leak = int(m_leak.Nx * m_leak.Nz * m_leak.Ny_s * 3)
        print(
            f"   DOFs={n_dofs_leak:,}, steps={res_leak.n_steps}, "
            f"elapsed={elapsed:.2f}s, used_before={before} B, used_after={after} B, delta={delta} B"
        )
        if res_leak.runtime.get("cuda_graphs") is not True:
            raise RuntimeError(
                "Expected CUDA Graphs to be active during leak gate, "
                f"got runtime={res_leak.runtime!r}"
            )
        if delta != 0:
            raise RuntimeError(f"GPU memory leak detected: {delta} B")

    # 3. Throughput & VRAM footprint vs. preflight_estimate (Q4 ~1M DOFs)
    print("\n3. Throughput & Preflight VRAM Audit (Q4 3D):")
    for prec in ("double", "single"):
        cfg_tp = _make_3d_bench_cfg(
            degree=4,
            nx=20,
            ny=4,
            nz=20,
            precision=prec,
            dt=5.0e-9,
            n_steps=200,
            device=dev.device,
        )
        summary = structure_from_config(cfg_tp)
        est = preflight_estimate(cfg_tp, summary)
        m_tp = build_matrix_free_model_3d(cfg_tp, summary)
        with cp.cuda.Device(dev_idx):
            pool = cp.get_default_memory_pool()
            pool.free_all_blocks()
            base_tot = int(pool.total_bytes())
            res_tp = solve_matrix_free(m_tp, device=dev, quiet=True)
            cp.cuda.Device(dev_idx).synchronize()
            pool_delta_mb = max(0, int(pool.total_bytes()) - base_tot) / (1024**2)
            used_mb = int(pool.used_bytes()) / (1024**2)
        est_mb = float(est["total_mem_est_mb"])
        n_dofs_tp = int(m_tp.Nx * m_tp.Nz * m_tp.Ny_s * 3)
        ms_per_step = 1e3 * res_tp.loop_seconds / max(1, res_tp.n_steps)
        gdof_s = (n_dofs_tp * res_tp.n_steps * 4.0) / max(res_tp.loop_seconds, 1e-12) / 1e9
        print(
            f"   Q4 {prec:6s}: DOFs={n_dofs_tp:,}, {ms_per_step:.3f} ms/RK4-step, "
            f"{gdof_s:.2f} GDOF/s (stages), pool_delta={pool_delta_mb:.1f} MB, "
            f"used={used_mb:.1f} MB (preflight={est_mb:.1f} MB)"
        )
        uy = (
            res_tp.histories["sensor_data_y"]
            if hasattr(res_tp, "histories")
            else res_tp.sensor_data_y
        )
        if not np.isfinite(uy).all():
            raise RuntimeError(f"Non-finite output detected in Q4 {prec} throughput check")

    print("\nTier 3 3D GPU efficiency gate PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
