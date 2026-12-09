"""High-level single-run orchestration for the structured matrix-free engine."""

from __future__ import annotations

import contextlib
import math
import os
import time as pytime
from collections.abc import Mapping
from typing import Any

import numpy as np

from wavesimfem._publishing import (
    DAMPING_LIMITED_RATIO,
    ELASTIC_ARCHIVE_SCHEMA_VERSION,
    PACKAGE_DIR,
    MatrixFreeAcousticResult,
    MatrixFreeSolveResult,
    archive_fields,
    publish_archive,
    publish_simulation_result,
    runtime_record,
)
from wavesimfem.config import parse_and_resolve_config
from wavesimfem.device import CPU_DEVICE, DeviceInfo, select_device
from wavesimfem.materials import (
    preflight_estimate,
    sampled_time_grid,
    structure_from_config,
)
from wavesimfem.matrix_free.bounds import (
    _central_diff_dt_limit,
    matrix_free_gershgorin_bounds,
    matrix_free_lanczos_bounds,
)
from wavesimfem.matrix_free.cpu import MatrixFreeCPUExecutor
from wavesimfem.matrix_free.cuda import MatrixFreeCUDAExecutor
from wavesimfem.matrix_free.model import (
    StructuredWaveModel,
    _normalize_precision,
    build_matrix_free_model,
)
from wavesimfem.reporting import format_banner_box, log, print_structure_table, warn
from wavesimfem.sources import describe_source
from wavesimfem.storage import HistoryStore, all_finite_history
from wavesimfem.units import fmt_length, fmt_time

# Backward-compatible aliases retained for internal/test imports
_archive_fields_mf = archive_fields
_runtime_record_mf = runtime_record
_publish_results_mf = publish_archive

__all__ = [
    "DAMPING_LIMITED_RATIO",
    "ELASTIC_ARCHIVE_SCHEMA_VERSION",
    "PACKAGE_DIR",
    "MatrixFreeAcousticResult",
    "MatrixFreeSolveResult",
    "run_matrix_free_simulation",
    "solve_matrix_free",
]


def _resolve_mf_device(
    cfg: Mapping[str, Any],
    device: DeviceInfo | str | None,
    *,
    quiet: bool = False,
) -> DeviceInfo:
    if isinstance(device, DeviceInfo):
        return device
    req = cfg.get("device", "auto") if device is None else device
    if req == "cpu":
        return CPU_DEVICE
    return select_device(str(req), log_func=None if quiet else log)


def solve_matrix_free(
    model: StructuredWaveModel,
    *,
    device: DeviceInfo | str | None = None,
    history_store: HistoryStore | None = None,
    quiet: bool = False,
    stream: Any | None = None,
    vtk_writer: Any | None = None,
    _precomputed_bounds: Mapping[str, float] | None = None,
) -> MatrixFreeSolveResult | MatrixFreeAcousticResult:
    """Solve a :class:`StructuredWaveModel` using explicit lumped-mass RK4 or central_diff on CPU or CUDA."""
    cfg = model.cfg
    dev = _resolve_mf_device(cfg, device, quiet=quiet)
    precision = _normalize_precision(str(cfg.get("precision", "double")))
    integrator = str(cfg.get("integrator", "rk4")).lower().strip().replace("-", "_")
    if integrator not in ("rk4", "central_diff"):
        raise ValueError(f"Unknown integrator {integrator!r}; choose 'rk4' or 'central_diff'")
    step_bound = str(cfg.get("step_bound", "gershgorin")).lower().strip()
    record_energy = bool(cfg.get("record_energy", True))
    cuda_graphs = bool(cfg.get("cuda_graphs", True))

    t_setup = pytime.perf_counter()
    executor: MatrixFreeCPUExecutor | MatrixFreeCUDAExecutor
    if dev.is_gpu:
        executor = MatrixFreeCUDAExecutor(model, dev, precision=precision, cuda_graphs=cuda_graphs)
    else:
        executor = MatrixFreeCPUExecutor(model, precision=precision)

    if _precomputed_bounds is not None:
        bounds = {k: float(v) for k, v in _precomputed_bounds.items()}
    elif step_bound == "lanczos":
        bounds = matrix_free_lanczos_bounds(
            model,
            cuda_executor=executor if isinstance(executor, MatrixFreeCUDAExecutor) else None,
        )
    elif step_bound == "gershgorin":
        bounds = matrix_free_gershgorin_bounds(model)
    else:
        raise ValueError(f"Unknown step_bound {step_bound!r}; choose 'gershgorin' or 'lanczos'")

    if integrator == "central_diff":
        dt_limit = _central_diff_dt_limit(bounds, coupled=bool(model.field_layout))
    else:
        dt_limit = float(bounds["dt_limit"])
    requested_dt = float(cfg["dt"] or float(cfg["CFL"]) * dt_limit)
    if requested_dt > dt_limit * (1.0 + 1e-12):
        integ_label = "central-difference" if integrator == "central_diff" else "RK4"
        raise ValueError(
            f"Requested dt={requested_dt:g} exceeds the {integ_label} stability limit {dt_limit:g}"
        )
    dt_val, n_steps, stride = sampled_time_grid(cfg, model.layout, requested_dt)
    setup_seconds = pytime.perf_counter() - t_setup

    omega_max = math.sqrt(bounds["stiffness"])
    damping_bound = bounds["damping"]
    if not quiet:
        if model.field_layout:
            log(f"  Active DOFs: {model.n_solid_dofs} solid, {model.n_fluid_dofs} pressure")
            log(
                f"  Sensor observable: {model.observable}; material side: {model.sensor_region['name']}"
            )
            log(
                f"  Source: {cfg['source_kind']} at y={model.load_y:g} m; sensors at y={model.sensor_y:g} m"
            )
            log(
                f"  Coupled bounds ({step_bound}, {integrator}): ω_max={omega_max:.2e} rad/s, "
                f"damping={damping_bound:.2e} 1/s, coupling={bounds['coupling']:.2e} 1/s, "
                f"dt_limit={fmt_time(dt_limit)}"
            )
        else:
            log(f"  Frequency upper bound ({step_bound}) = {omega_max:.2e} rad/s")
            log(f"  Damping spectral bound = {damping_bound:.2e} 1/s")
            lim_label = (
                "CD2 stability limit  " if integrator == "central_diff" else "RK4 stability limit  "
            )
            log(f"  {lim_label} = {fmt_time(dt_limit)}")
            step_control = f"user dt={fmt_time(cfg['dt'])}" if cfg["dt"] else f"CFL={cfg['CFL']}"
            log(f"  Δt ({step_control}) = {fmt_time(dt_val)}")
        if omega_max > 0.0 and damping_bound > DAMPING_LIMITED_RATIO * omega_max:
            warn(
                f"Damping limits the explicit step {damping_bound / omega_max:.0f}x below "
                "the wave-speed limit. Reduce absorbing_boundaries.beta (stiffness-"
                "proportional sponge damping) or viscous Cv, or use the implicit solver."
            )
        log(f"  Time step: {dt_val:.6g} s; steps: {n_steps}; record stride: {stride}")
        log(
            f"\n{'═' * 58}\n  Starting MATRIX-FREE EXPLICIT ({integrator}) time-stepping on "
            f"{dev.summary()} ({n_steps} steps)\n{'═' * 58}"
        )

    save_every = max(1, n_steps // int(cfg["target_snapshots"]))
    want_vtk = bool(cfg.get("write_vtk", False) or cfg.get("write_vtx", False))
    with contextlib.ExitStack() as vtk_stack:
        active_vtk = vtk_writer
        if active_vtk is None and want_vtk:
            from wavesimfem.vtk_export import StructuredVTKWriter

            out_dir = (
                cfg.get("output_dir") or f"results_wavesim_{cfg.get('solver_type', 'explicit')}"
            )
            active_vtk = vtk_stack.enter_context(StructuredVTKWriter(out_dir, model))
        run_kwargs: dict[str, Any] = {
            "integrator": integrator,
            "record_energy": record_energy,
            "history_store": history_store,
            "report_every": max(1, n_steps // (10 if model.field_layout else 20)),
            "log_func": None if quiet else log,
            "vtk_writer": active_vtk,
            "save_every": save_every,
        }
        if isinstance(executor, MatrixFreeCUDAExecutor) and stream is not None:
            run_kwargs["stream"] = stream
        times, raw_histories, fluid_energy, loop_seconds = executor.run(
            dt_val, n_steps, stride, **run_kwargs
        )

    if not all(all_finite_history(h) for h in raw_histories) or not np.isfinite(fluid_energy).all():
        raise FloatingPointError("Non-finite sensor histories: matrix-free simulation failed")

    runtime: dict[str, Any] = {
        "integrator": "central_diff" if integrator == "central_diff" else "RK4",
        "engine": executor.engine_name,
        "device": dev.device,
        "precision": executor.dtype.name,
        "step_bound": step_bound,
        "cuda_graphs": bool(executor.used_cuda_graphs),
        "record_energy": record_energy,
        "stiffness_bound": float(bounds["stiffness"]),
        "damping_bound": float(bounds["damping"]),
        "dt_limit": dt_limit,
        "sample_stride": stride,
    }

    if not model.field_layout:
        return MatrixFreeSolveResult(
            times=times,
            sensor_data_x=raw_histories[0],
            sensor_data_y=raw_histories[1],
            dt=dt_val,
            n_steps=n_steps,
            setup_seconds=setup_seconds,
            loop_seconds=loop_seconds,
            runtime=runtime,
        )

    keys = {
        "pressure": ("sensor_data_pressure",),
        "displacement": ("sensor_data_x", "sensor_data_y"),
        "velocity": ("sensor_data_vx", "sensor_data_vy"),
        "particle_velocity": ("sensor_data_vx", "sensor_data_vy"),
    }[model.observable]
    runtime.update(
        coupling_bound=float(bounds["coupling"]),
        fluid_formulation=(
            "acoustic"
            if model.summary.get("has_acoustic")
            else ("regularized_elastic" if model.summary.get("has_fluid") else "none")
        ),
        solid_dofs=model.n_solid_dofs,
        pressure_dofs=model.n_fluid_dofs,
    )
    return MatrixFreeAcousticResult(
        times=times,
        histories=dict(zip(keys, raw_histories, strict=True)),
        dt=dt_val,
        n_steps=n_steps,
        setup_seconds=setup_seconds,
        loop_seconds=loop_seconds,
        runtime=runtime,
        fluid_energy=fluid_energy,
    )


def run_matrix_free_simulation(
    cfg: Mapping[str, Any],
    summary: Mapping[str, Any] | None = None,
    *,
    device: DeviceInfo | str | None = None,
) -> tuple[str, str]:
    """Run one complete simulation on the standalone matrix-free engine."""
    cfg_dict = dict(cfg) if "_config_source" in cfg else parse_and_resolve_config(custom_cfg=cfg)
    if cfg_dict["solver_type"] != "explicit":
        raise ValueError("engine='matrix_free' supports solver.type='explicit' only")
    if int(cfg_dict["degree"]) not in (1, 2):
        raise ValueError(
            f"engine='matrix_free' supports Q1 and Q2 elements (degree 1 or 2); "
            f"got degree={int(cfg_dict['degree'])}"
        )
    out_dir = cfg_dict.get("output_dir") or f"results_wavesim_{cfg_dict['solver_type']}"
    cfg_dict["output_dir"] = out_dir
    summary_dict = dict(summary) if summary is not None else structure_from_config(cfg_dict)
    dev = _resolve_mf_device(cfg_dict, device)

    wall_t0 = pytime.perf_counter()
    log(
        format_banner_box(
            [
                f"WaveSimFEM solver: EXPLICIT (matrix-free, {dev.device})",
                f"Mode: {summary_dict['structure_mode']}",
                f"Config: {cfg_dict.get('_config_source', 'Defaults')}",
            ]
        )
    )
    print_structure_table(summary_dict, rank=0, f0=cfg_dict["f_center"])
    preflight_estimate({**cfg_dict, "engine": "matrix_free", "device": dev.device}, rank=0)

    t_build = pytime.perf_counter()
    model = build_matrix_free_model(cfg_dict, summary_dict)
    build_seconds = pytime.perf_counter() - t_build
    layout = model.layout
    log(f"  Excitation: {describe_source(cfg_dict['source_type'], cfg_dict.get('n_cycles'))}")
    log(f"  Element size dx = {fmt_length(layout.h_x)}")
    log(f"  Element sizes dy by region = {', '.join(fmt_length(h) for h in layout.h_y_per_region)}")
    log(f"  Mesh: {layout.nx} × {layout.ny} elements, ny_per_region = {layout.ny_per_region}")
    log(f"  DOFs: {model.ndofs_global} global (matrix-free build {build_seconds * 1e3:.1f} ms)")
    if len(model.sensor_x) > 0:
        log(
            f"  Sensors: {len(model.sensor_x)} at y = {fmt_length(model.sensor_y)}, "
            f"x = {fmt_length(model.sensor_x[0])} … {fmt_length(model.sensor_x[-1])}; "
            f"load at y = {fmt_length(model.load_y)}, x = {fmt_length(cfg_dict['source_x'])}"
        )
    os.makedirs(out_dir, exist_ok=True)

    with HistoryStore(cfg_dict["history_storage"], directory=out_dir) as histories:
        result = solve_matrix_free(model, device=dev, history_store=histories)
        result.setup_seconds += build_seconds
        tag = "EXPLICIT, matrix-free" + (", acoustic" if model.field_layout else "")
        return publish_simulation_result(
            cfg_dict,
            model,
            result,
            out_dir,
            wall_t0,
            tag,
            setup_label="Setup / bounds   ",
        )
