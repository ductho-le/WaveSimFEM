"""High-level solver entrypoint for curved unstructured 3D matrix-free hexahedral models."""

from __future__ import annotations

import contextlib
import math
import time as pytime
from typing import Any, cast

import numpy as np

from wavesimfem._publishing import (
    MatrixFreeAcousticResult,
    MatrixFreeSolveResult,
    package_solve_result,
)
from wavesimfem.config_schema import normalize_subcycling
from wavesimfem.device import CPU_DEVICE, DeviceInfo, select_device
from wavesimfem.errors import NonFiniteStateError, StabilityBoundError
from wavesimfem.materials import sampled_time_grid
from wavesimfem.matrix_free._uhex.cpu import UnstructuredHexCPUExecutor3D
from wavesimfem.matrix_free._uhex.cuda import UnstructuredHexCUDAExecutor3D
from wavesimfem.matrix_free._uhex.model import UnstructuredHexModel3D, unstructured_hex3d_bounds
from wavesimfem.matrix_free.model import _normalize_precision
from wavesimfem.numerics import rkl2_stage_count, strang_split_dt_limit
from wavesimfem.reporting import log
from wavesimfem.storage import HistoryStore, all_finite_history
from wavesimfem.units import fmt_time


def solve_unstructured_hex_3d(
    model: UnstructuredHexModel3D,
    *,
    device: DeviceInfo | str | None = None,
    history_store: HistoryStore | None = None,
    quiet: bool = False,
    vtk_writer: Any | None = None,
) -> MatrixFreeSolveResult | MatrixFreeAcousticResult:
    """High-level solver entry point for curved 3D matrix-free hexahedral models (``Q1-Q4``)."""
    cfg = model.cfg
    if isinstance(device, DeviceInfo):
        dev = device
    else:
        req = str(cfg.get("device", "auto") if device is None else device)
        dev = CPU_DEVICE if req == "cpu" else select_device(req, log_func=None if quiet else log)

    precision = _normalize_precision(str(cfg.get("precision", "double")))
    integrator = str(cfg.get("integrator", "rk4")).lower().strip().replace("-", "_")
    if integrator not in ("rk4", "rkl2_split"):
        raise ValueError(
            f"3D unstructured hex matrix-free supports 'rk4' or 'rkl2_split', got {integrator!r}"
        )
    if normalize_subcycling(cfg.get("subcycling", "off")) != "off":
        raise ValueError(
            "solver.subcycling is not supported with 3D unstructured matrix_free hexahedra; "
            "set solver.subcycling='off'."
        )
    record_energy = bool(cfg.get("record_energy", True))
    cuda_graphs = bool(cfg.get("cuda_graphs", True))

    t_setup = pytime.perf_counter()
    bounds = unstructured_hex3d_bounds(model)
    dt_limit = (
        strang_split_dt_limit(
            bounds["stiffness"], bounds["coupling"] if model.field_layout else 0.0
        )
        if integrator == "rkl2_split"
        else float(bounds["dt_limit"])
    )
    raw_dt = cfg.get("dt")
    if raw_dt is not None:
        requested_dt = float(raw_dt)
    else:
        cfl = float(cfg["CFL"])
        if not math.isfinite(cfl) or cfl <= 0.0:
            raise ValueError(f"solver.CFL must be finite and positive, got {cfg['CFL']!r}")
        requested_dt = cfl * dt_limit
    if not math.isfinite(requested_dt) or requested_dt <= 0.0:
        raise ValueError(f"Requested dt must be finite and positive, got {requested_dt!r}")
    if requested_dt > dt_limit * (1.0 + 1e-12):
        raise StabilityBoundError(
            f"Requested dt={requested_dt:g} exceeds curved-hex stability limit {dt_limit:g}"
        )
    dt_val, n_steps, stride = sampled_time_grid(cfg, cast(Any, model.layout), requested_dt)
    s_solid = (
        rkl2_stage_count(dt_val, bounds["damping_solid"])
        if (integrator == "rkl2_split" and model.solid_has_damping)
        else 0
    )
    s_fluid = (
        rkl2_stage_count(dt_val, bounds["damping_fluid"])
        if (integrator == "rkl2_split" and model.fluid_has_damping)
        else 0
    )

    executor: UnstructuredHexCPUExecutor3D | UnstructuredHexCUDAExecutor3D
    if dev.is_gpu:
        executor = UnstructuredHexCUDAExecutor3D(
            model, dev, precision=precision, cuda_graphs=cuda_graphs
        )
    else:
        executor = UnstructuredHexCPUExecutor3D(model, precision=precision)
    setup_seconds = pytime.perf_counter() - t_setup

    if not quiet:
        n_sc = len(model.s_color_cells)
        n_fc = len(model.f_color_cells)
        log(
            f"  Curved 3D Matrix-Free Hex (Q{model.degree}, {n_sc}s/{n_fc}f colors): "
            f"{model.n_solid_dofs} solid + {model.n_fluid_dofs} fluid DOFs; "
            f"dt={fmt_time(dt_val)} (limit={fmt_time(dt_limit)}), "
            f"{n_steps} steps on {dev.summary()}"
        )

    save_every = max(1, n_steps // int(cfg["target_snapshots"]))
    want_vtk = bool(cfg.get("write_vtk", False) or cfg.get("write_vtx", False))
    with contextlib.ExitStack() as stack:
        active_vtk = vtk_writer
        if active_vtk is None and want_vtk:
            from wavesimfem.vtk_export import UnstructuredVTKWriter

            out_dir = cfg.get("output_dir") or "results_wavesim_uhex3d"
            active_vtk = stack.enter_context(UnstructuredVTKWriter(out_dir, model))
        times, raw_histories, fluid_energy, loop_seconds = executor.run(
            dt_val,
            n_steps,
            stride,
            integrator=integrator,
            record_energy=record_energy,
            history_store=history_store,
            report_every=max(1, n_steps // 10),
            log_func=None if quiet else log,
            vtk_writer=active_vtk,
            save_every=save_every,
            s_solid=s_solid,
            s_fluid=s_fluid,
        )

    if not all(all_finite_history(h) for h in raw_histories) or not np.isfinite(fluid_energy).all():
        raise NonFiniteStateError("Non-finite histories in curved 3D matrix-free hex simulation")

    runtime: dict[str, Any] = {
        "integrator": "RKL2-split" if integrator == "rkl2_split" else "RK4",
        "engine": executor.engine_name,
        "device": dev.device,
        "precision": executor.dtype.name,
        "quadrature": "gll",
        "cell_type": model.mesh.cell_type,
        "cuda_graphs": bool(executor.used_cuda_graphs),
        "fallbacks": list(getattr(executor, "_last_fallbacks", ())),
        "n_solid_colors": len(model.s_color_cells),
        "n_fluid_colors": len(model.f_color_cells),
        "stiffness_bound": float(bounds["stiffness"]),
        "damping_bound": float(bounds["damping"]),
        "dt_limit": dt_limit,
        "sample_stride": stride,
    }
    if integrator == "rkl2_split":
        runtime["rkl2_stages_solid"] = int(s_solid)
        runtime["rkl2_stages_fluid"] = int(s_fluid)

    return package_solve_result(
        model,
        times=times,
        histories=raw_histories,
        dt=dt_val,
        n_steps=n_steps,
        setup_seconds=setup_seconds,
        loop_seconds=loop_seconds,
        runtime=runtime,
        fluid_energy=fluid_energy,
        coupling_bound=float(bounds["coupling"]) if model.field_layout else None,
    )
