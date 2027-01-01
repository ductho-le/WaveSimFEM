"""High-level single-run orchestration for the structured matrix-free engine."""

from __future__ import annotations

import contextlib
import math
import time as pytime
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from wavesimfem._publishing import (
    DAMPING_LIMITED_RATIO,
    ELASTIC_ARCHIVE_SCHEMA_VERSION,
    PACKAGE_DIR,
    MatrixFreeAcousticResult,
    MatrixFreeSolveResult,
    package_solve_result,
)
from wavesimfem.config import normalize_subcycling, parse_and_resolve_config
from wavesimfem.device import CPU_DEVICE, DeviceInfo, select_device
from wavesimfem.errors import NonFiniteStateError, StabilityBoundError
from wavesimfem.lts import build_slab_lts_partition
from wavesimfem.materials import sampled_time_grid
from wavesimfem.matrix_free.bounds import (
    _central_diff_dt_limit,
    matrix_free_gershgorin_bounds,
    matrix_free_lanczos_bounds,
)
from wavesimfem.matrix_free.bounds_3d import (
    matrix_free_certified_bounds_3d,
    matrix_free_gershgorin_bounds_3d,
)
from wavesimfem.matrix_free.cpu import MatrixFreeCPUExecutor
from wavesimfem.matrix_free.cpu_3d import MatrixFreeCPUExecutor3D
from wavesimfem.matrix_free.cuda import MatrixFreeCUDAExecutor
from wavesimfem.matrix_free.cuda_3d import MatrixFreeCUDAExecutor3D
from wavesimfem.matrix_free.model import StructuredWaveModel, _normalize_precision
from wavesimfem.matrix_free.model_3d import StructuredWaveModel3D
from wavesimfem.numerics import (
    normalize_step_bound,
    rkl2_stage_count,
    strang_split_dt_limit,
)
from wavesimfem.reporting import log, warn
from wavesimfem.storage import HistoryStore, all_finite_history
from wavesimfem.units import fmt_time

if TYPE_CHECKING:
    from wavesimfem.matrix_free.unstructured_hex3d import UnstructuredHexModel3D

__all__ = [
    "DAMPING_LIMITED_RATIO",
    "ELASTIC_ARCHIVE_SCHEMA_VERSION",
    "PACKAGE_DIR",
    "MatrixFreeAcousticResult",
    "MatrixFreeSolveResult",
    "run_matrix_free_simulation",
    "solve_matrix_free",
]


def _resolve_requested_dt(cfg: Mapping[str, Any], dt_limit: float) -> float:
    """Validate and resolve the requested time step from ``cfg['dt']`` or ``cfg['CFL'] * dt_limit``."""
    raw_dt = cfg.get("dt")
    if raw_dt is not None:
        if isinstance(raw_dt, (bool, np.bool_)):
            raise ValueError(f"dt must be a finite positive number, got {raw_dt!r}")
        dt_val = float(raw_dt)
        if not math.isfinite(dt_val) or dt_val <= 0.0:
            raise ValueError(f"dt must be finite and positive, got {raw_dt!r}")
        return dt_val
    raw_cfl = cfg["CFL"]
    if isinstance(raw_cfl, (bool, np.bool_)):
        raise ValueError(f"CFL must be a finite positive number, got {raw_cfl!r}")
    cfl_val = float(raw_cfl)
    if not math.isfinite(cfl_val) or cfl_val <= 0.0:
        raise ValueError(f"CFL must be finite and positive, got {raw_cfl!r}")
    return cfl_val * dt_limit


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
    model: StructuredWaveModel | StructuredWaveModel3D,
    *,
    device: DeviceInfo | str | None = None,
    history_store: HistoryStore | None = None,
    quiet: bool = False,
    stream: Any | None = None,
    vtk_writer: Any | None = None,
    _precomputed_bounds: Mapping[str, float] | None = None,
) -> MatrixFreeSolveResult | MatrixFreeAcousticResult:
    """Solve a 2D or 3D structured (or 3D curved hex) wave model via explicit matrix-free integration."""
    if getattr(model, "is_poroelastic", False):
        from wavesimfem._poro.explicit import solve_poro_explicit

        return solve_poro_explicit(
            model,  # type: ignore[arg-type]
            device=device,
            engine="matrix_free",
            history_store=history_store,
            quiet=quiet,
            vtk_writer=vtk_writer,
        )
    if getattr(model, "is_unstructured", False):
        if hasattr(model, "s_color_cells"):
            from wavesimfem.matrix_free.unstructured_hex3d import solve_unstructured_hex_3d

            return solve_unstructured_hex_3d(
                cast("UnstructuredHexModel3D", model),
                device=device,
                history_store=history_store,
                quiet=quiet,
                vtk_writer=vtk_writer,
            )
        raise ValueError(
            "solve_matrix_free supports structured layered models and 3D unstructured hexahedral "
            "models (UnstructuredHexModel3D); use solve_explicit_csr for UnstructuredWaveModel."
        )
    cfg = model.cfg
    is_3d = isinstance(model, StructuredWaveModel3D)
    dev = _resolve_mf_device(cfg, device, quiet=quiet)
    precision = _normalize_precision(str(cfg.get("precision", "double")))
    integrator = str(cfg.get("integrator", "rk4")).lower().strip().replace("-", "_")
    if integrator not in ("rk4", "central_diff", "rkl2_split"):
        raise ValueError(
            f"Unknown integrator {integrator!r}; choose 'rk4', 'central_diff', or 'rkl2_split'"
        )
    step_bound = normalize_step_bound(cfg.get("step_bound", "gershgorin"))
    subcycling = normalize_subcycling(cfg.get("subcycling", "off"))
    if subcycling != "off" and integrator != "rk4":
        raise ValueError("solver.subcycling is only supported with integrator='rk4'")
    record_energy = bool(cfg.get("record_energy", True))
    cuda_graphs = bool(cfg.get("cuda_graphs", True))

    t_setup = pytime.perf_counter()
    executor: (
        MatrixFreeCPUExecutor
        | MatrixFreeCUDAExecutor
        | MatrixFreeCPUExecutor3D
        | MatrixFreeCUDAExecutor3D
    )
    if isinstance(model, StructuredWaveModel3D):
        if dev.is_gpu:
            executor = MatrixFreeCUDAExecutor3D(
                model, dev, precision=precision, cuda_graphs=cuda_graphs
            )
        else:
            executor = MatrixFreeCPUExecutor3D(model, precision=precision)
    elif dev.is_gpu:
        executor = MatrixFreeCUDAExecutor(model, dev, precision=precision, cuda_graphs=cuda_graphs)
    else:
        executor = MatrixFreeCPUExecutor(model, precision=precision)

    if _precomputed_bounds is not None:
        bounds = {k: float(v) for k, v in _precomputed_bounds.items()}
    elif isinstance(model, StructuredWaveModel3D):
        if step_bound == "certified":
            bounds = matrix_free_certified_bounds_3d(model)
        elif step_bound == "gershgorin":
            bounds = matrix_free_gershgorin_bounds_3d(model)
        else:
            raise ValueError(
                f"Unknown step_bound {step_bound!r}; choose 'gershgorin' or 'certified'"
            )
    elif step_bound == "certified":
        bounds = matrix_free_lanczos_bounds(
            model,
            cuda_executor=executor if isinstance(executor, MatrixFreeCUDAExecutor) else None,
        )
    elif step_bound == "gershgorin":
        bounds = matrix_free_gershgorin_bounds(model)
    else:
        raise ValueError(f"Unknown step_bound {step_bound!r}; choose 'gershgorin' or 'certified'")

    runner_fallbacks: list[str] = []
    slab_part = (
        build_slab_lts_partition(model, bounds, subcycling, step_bound=step_bound)
        if subcycling != "off"
        else None
    )
    if subcycling not in ("off", "auto") and slab_part is None:
        fb_msg = (
            f"solver.subcycling={subcycling} could not separate coarse/fine slabs on this mesh; "
            "falling back to single-rate RK4."
        )
        runner_fallbacks.append(fb_msg)
        if not quiet:
            warn(fb_msg)
    if slab_part is not None:
        dt_limit = float(slab_part.dt_coarse_limit)
    elif integrator == "central_diff":
        dt_limit = _central_diff_dt_limit(bounds, coupled=bool(model.field_layout))
    elif integrator == "rkl2_split":
        dt_limit = strang_split_dt_limit(
            bounds["stiffness"], bounds["coupling"] if model.field_layout else 0.0
        )
    else:
        dt_limit = float(bounds["dt_limit"])
    requested_dt = _resolve_requested_dt(cfg, dt_limit)
    if requested_dt > dt_limit * (1.0 + 1e-12):
        integ_label = (
            "LTS-RK4"
            if slab_part is not None
            else (
                "central-difference"
                if integrator == "central_diff"
                else ("RKL2-split" if integrator == "rkl2_split" else "RK4")
            )
        )
        raise StabilityBoundError(
            f"Requested dt={requested_dt:g} exceeds the {integ_label} stability limit {dt_limit:g}"
        )
    dt_val, n_steps, stride = sampled_time_grid(cfg, model.layout, requested_dt)
    s_solid = 0
    s_fluid = 0
    if integrator == "rkl2_split":
        if model.Ny_s > 0 and model.solid_has_damping:
            s_solid = rkl2_stage_count(dt_val, bounds["damping_solid"])
        if model.Ny_f > 0 and model.fluid_has_damping:
            s_fluid = rkl2_stage_count(dt_val, bounds["damping_fluid"])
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
                f"  Source: {cfg['source_kind']} at y={model.load_y:g} m; "
                + (
                    f"sensors: {len(model.sensor_x)} 3D points"
                    if is_3d and np.ndim(model.sensor_y) > 0
                    else f"sensors at y={float(model.sensor_y):g} m"
                )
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
                "CD2 stability limit  "
                if integrator == "central_diff"
                else (
                    "RKL2-split dt limit  "
                    if integrator == "rkl2_split"
                    else "RK4 stability limit  "
                )
            )
            log(f"  {lim_label} = {fmt_time(dt_limit)}")
            step_control = (
                f"user dt={fmt_time(cfg['dt'])}"
                if cfg.get("dt") is not None
                else f"CFL={cfg['CFL']}"
            )
            log(f"  Δt ({step_control}) = {fmt_time(dt_val)}")
        if (
            integrator != "rkl2_split"
            and omega_max > 0.0
            and damping_bound > DAMPING_LIMITED_RATIO * omega_max
        ):
            warn(
                f"Damping limits the explicit step {damping_bound / omega_max:.0f}x below "
                "the wave-speed limit. Reduce absorbing_boundaries.beta (stiffness-"
                "proportional sponge damping) or viscous Cv, use integrator='rkl2_split', "
                "or use the implicit solver."
            )
        if integrator == "central_diff" and damping_bound > 0.0:
            log(
                "  Note: central_diff is 2nd-order undamped and 1st-order in damped regions "
                "(explicit lagged-velocity damping); use rk4 or rkl2_split for higher-order "
                "damped accuracy."
            )
        if integrator == "rkl2_split":
            log(f"  Strang(RKL2, Wave-RK4, RKL2): stages s_solid={s_solid}, s_fluid={s_fluid}")
        if slab_part is not None:
            log(
                f"  Slab LTS-RK4: p={slab_part.p}, coarse_rows={slab_part.n_coarse_rows}, "
                f"fine_fluid_rows={slab_part.n_fine_fluid_rows}, "
                f"est_work_reduction={slab_part.work_reduction:.2f}x"
            )
        log(f"  Time step: {dt_val:.6g} s; steps: {n_steps}; record stride: {stride}")
        integ_banner = (
            f"LTS-RK4 p={slab_part.p}"
            if slab_part is not None
            else (
                f"RKL2-split s=({s_solid},{s_fluid})" if integrator == "rkl2_split" else integrator
            )
        )
        log(
            f"\n{'═' * 58}\n  Starting MATRIX-FREE EXPLICIT ({integ_banner}) time-stepping on "
            f"{dev.summary()} ({n_steps} steps)\n{'═' * 58}"
        )

    save_every = max(1, n_steps // max(1, int(cfg.get("target_snapshots", 1))))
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
            "record_energy": record_energy,
            "history_store": history_store,
            "report_every": max(1, n_steps // (10 if model.field_layout else 20)),
            "log_func": None if quiet else log,
            "vtk_writer": active_vtk,
            "save_every": save_every,
        }
        if (
            isinstance(executor, (MatrixFreeCUDAExecutor, MatrixFreeCUDAExecutor3D))
            and stream is not None
        ):
            run_kwargs["stream"] = stream
        if slab_part is not None:
            times, raw_histories, fluid_energy, loop_seconds = executor.run_lts(
                dt_val, n_steps, stride, slab_part, **run_kwargs
            )
        else:
            if integrator == "rkl2_split":
                run_kwargs["s_solid"] = s_solid
                run_kwargs["s_fluid"] = s_fluid
            times, raw_histories, fluid_energy, loop_seconds = executor.run(
                dt_val, n_steps, stride, integrator=integrator, **run_kwargs
            )

    if not all(all_finite_history(h) for h in raw_histories) or not np.isfinite(fluid_energy).all():
        raise NonFiniteStateError("Non-finite sensor histories: matrix-free simulation failed")

    exec_meta: Any = executor
    runtime: dict[str, Any] = {
        "integrator": (
            "LTS-RK4"
            if slab_part is not None
            else (
                "central_diff"
                if integrator == "central_diff"
                else ("RKL2-split" if integrator == "rkl2_split" else "RK4")
            )
        ),
        "engine": exec_meta.engine_name,
        "device": dev.device,
        "precision": exec_meta.dtype.name,
        "quadrature": model.quadrature,
        "step_bound": step_bound,
        "cuda_graphs": bool(exec_meta.used_cuda_graphs),
        "fallbacks": [*runner_fallbacks, *list(getattr(exec_meta, "_last_fallbacks", ()))],
        "record_energy": record_energy,
        "stiffness_bound": float(bounds["stiffness"]),
        "damping_bound": float(bounds["damping"]),
        "dt_limit": dt_limit,
        "sample_stride": stride,
    }
    if integrator == "rkl2_split":
        runtime["rkl2_stages_solid"] = int(s_solid)
        runtime["rkl2_stages_fluid"] = int(s_fluid)
    if slab_part is not None:
        runtime["subcycling_ratio"] = int(slab_part.p)
        runtime["lts_coarse_rows"] = int(slab_part.n_coarse_rows)
        runtime["lts_fine_fluid_rows"] = int(slab_part.n_fine_fluid_rows)
        runtime["lts_work_reduction"] = float(slab_part.work_reduction)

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


def run_matrix_free_simulation(
    cfg: Mapping[str, Any],
    summary: Mapping[str, Any] | None = None,
    *,
    device: DeviceInfo | str | None = None,
) -> tuple[str, str]:
    """Run one complete simulation on the standalone matrix-free engine."""
    del summary  # run_simulation resolves structure consistently from cfg
    cfg_dict = (
        dict(cfg) if "_config_source" in cfg else parse_and_resolve_config(custom_cfg=dict(cfg))
    )
    is_unstruct = str(cfg_dict.get("mesh_source", "layered")).strip().lower() != "layered"
    dim = int(cfg_dict.get("dimension", 2))
    raw_elem = str(cfg_dict.get("element_type", "tet" if dim == 3 else "quad")).strip().lower()
    is_3d_hex = is_unstruct and dim == 3 and raw_elem in ("hex", "hexahedron")
    if is_unstruct and not is_3d_hex:
        raise ValueError(
            "engine='matrix_free' supports structured layered meshes and 3D unstructured "
            "hexahedral meshes (Hex8/27/64/125) only"
        )
    if cfg_dict["solver_type"] != "explicit":
        raise ValueError("engine='matrix_free' supports solver.type='explicit' only")
    allowed_deg = (1, 2, 3, 4) if is_3d_hex else (1, 2, 3, 4, 5)
    if int(cfg_dict["degree"]) not in allowed_deg:
        raise ValueError(
            f"engine='matrix_free' supports degree in {allowed_deg}; "
            f"got degree={int(cfg_dict['degree'])}"
        )
    dev = _resolve_mf_device(cfg_dict, device)
    from wavesimfem.solvers import run_simulation

    return run_simulation(cfg={**cfg_dict, "engine": "matrix_free", "device": dev.device})
