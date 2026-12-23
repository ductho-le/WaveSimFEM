"""Standalone finite element guided-wave solvers: matrix-free explicit, pure-SciPy CSR, and implicit Newmark-beta.

Pipeline
--------
1. :func:`build_problem` — builds a pure-NumPy :class:`~wavesimfem.matrix_free.StructuredWaveModel`.
2. :func:`solve_implicit` — pure-SciPy consistent-mass symmetric Newmark-beta (:mod:`wavesimfem.implicit`).
3. :func:`solve_explicit` / :func:`solve_explicit_csr` — explicit RK4 (or opt-in
   ``central_diff``) via the structured matrix-free CUDA/CPU engine
   (:mod:`wavesimfem.matrix_free`) or pure-SciPy/CuPy CSR (:mod:`wavesimfem.sparse_ops`
   + :mod:`wavesimfem.solvers_gpu`).
4. :func:`run_simulation` — unified orchestration, provenance, `.npz` archive,
   optional ParaView `.vtr`/`.pvd` export, and quick overview plotting.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import time as pytime
from collections.abc import Mapping
from typing import Any

import numpy as np

from wavesimfem import storage as _storage
from wavesimfem._publishing import (
    DAMPING_LIMITED_RATIO,
    ELASTIC_ARCHIVE_SCHEMA_VERSION,
    MatrixFreeAcousticResult,
    MatrixFreeSolveResult,
    package_solve_result,
    publish_archive,
    publish_simulation_result,
)
from wavesimfem.config import normalize_subcycling, parse_and_resolve_config
from wavesimfem.device import CPU_DEVICE, DeviceInfo, select_device
from wavesimfem.implicit import solve_implicit as _solve_implicit_native
from wavesimfem.materials import (
    AUTO_SAMPLES_PER_MESH_PERIOD,
    MIN_POSTPROCESS_SAMPLES,
    preflight_estimate,
    resolve_quadrature,
    sampled_time_grid,
    structure_from_config,
)
from wavesimfem.matrix_free.model import StructuredWaveModel, build_matrix_free_model
from wavesimfem.matrix_free.runner import solve_matrix_free
from wavesimfem.numerics import (
    normalize_step_bound,
    rkl2_stage_count,
    strang_split_dt_limit,
)
from wavesimfem.reporting import format_banner_box, log, print_structure_table, warn
from wavesimfem.solvers_gpu import (
    integrate_coupled_explicit_rk4,
    integrate_coupled_explicit_rk4_lts,
    integrate_coupled_rkl2_split,
    integrate_explicit_rk4,
    make_backend,
)
from wavesimfem.sources import compile_source, describe_source, ricker
from wavesimfem.sparse_ops import (
    SparseWaveOperators,
    assemble_sparse_operators,
    coupled_bounds_from_sparse,
    coupled_lanczos_bounds_from_sparse,
)
from wavesimfem.storage import HistoryStore, all_finite_history
from wavesimfem.units import fmt_length, fmt_time

SolveResult = MatrixFreeSolveResult
AcousticSolveResult = MatrixFreeAcousticResult
_publish_results = publish_archive

__all__ = [
    "AUTO_SAMPLES_PER_MESH_PERIOD",
    "DAMPING_LIMITED_RATIO",
    "ELASTIC_ARCHIVE_SCHEMA_VERSION",
    "MIN_POSTPROCESS_SAMPLES",
    "AcousticSolveResult",
    "SolveResult",
    "build_problem",
    "ricker",
    "run_simulation",
    "solve_explicit",
    "solve_explicit_csr",
    "solve_implicit",
]


def build_problem(cfg: Mapping[str, Any], summary: Mapping[str, Any] | None = None) -> Any:
    """Build a standalone :class:`StructuredWaveModel` or :class:`UnstructuredWaveModel`."""
    mesh_source = str(cfg.get("mesh_source", "layered")).strip().lower()
    if mesh_source != "layered":
        from wavesimfem.geometry_spec import parse_irregular_spec
        from wavesimfem.meshing import build_mesh_from_spec
        from wavesimfem.unstructured_ops import build_unstructured_model

        resolved_summary = summary if summary is not None else structure_from_config(cfg)
        spec = parse_irregular_spec(cfg, list(resolved_summary["all_regions"]))
        mesh = build_mesh_from_spec(spec, output_dir=cfg.get("output_dir"))
        return build_unstructured_model(cfg, resolved_summary, spec, mesh)
    return build_matrix_free_model(cfg, summary)


def _resolve_device(
    cfg: Mapping[str, Any], stype: str, *, quiet: bool = False
) -> DeviceInfo | None:
    """Validate and resolve the target compute device for ``solver_type``."""
    requested = str(cfg.get("device", "auto"))
    precision = str(cfg.get("precision", "double"))
    if stype == "implicit":
        if requested not in ("auto", "cpu") and not quiet:
            warn(f"device '{requested}' is ignored by the implicit solver (SciPy CPU).")
        if precision != "double" and not quiet:
            warn("precision 'single' is ignored by the implicit solver (float64).")
        return None
    if requested == "cpu":
        return CPU_DEVICE
    return select_device(requested, log_func=None if quiet else log)


def _resolve_explicit_engine(cfg: Mapping[str, Any], stype: str, device: DeviceInfo | None) -> str:
    """Resolve the execution engine (``'matrix_free'``, ``'csr'``, or ``'scipy'`` for implicit)."""
    is_unstructured = str(cfg.get("mesh_source", "layered")).strip().lower() != "layered"
    requested = str(cfg.get("engine", "auto")).lower().strip().replace("-", "_")
    step_bound = normalize_step_bound(cfg.get("step_bound", "gershgorin"))
    integrator = str(cfg.get("integrator", "rk4")).lower().strip().replace("-", "_")
    subcycling = normalize_subcycling(cfg.get("subcycling", "off"))
    if stype == "implicit":
        if requested in ("matrix_free", "csr"):
            raise ValueError(
                f"engine '{requested}' applies to explicit runs only; implicit runs use SciPy Newmark."
            )
        if integrator in ("central_diff", "rkl2_split"):
            raise ValueError(
                f"integrator='{integrator}' applies to explicit runs only; implicit runs use Newmark / Generalized-alpha."
            )
        if step_bound == "certified":
            raise ValueError(
                "step_bound='certified' applies to explicit runs only; implicit runs use Newmark."
            )
        if subcycling != "off":
            raise ValueError(
                "solver.subcycling applies to explicit RK4 runs only; implicit runs use Newmark."
            )
        return "scipy"
    if subcycling != "off" and integrator != "rk4":
        raise ValueError(
            f"solver.subcycling requires integrator='rk4' (not supported with '{integrator}')."
        )
    if is_unstructured:
        if requested == "matrix_free":
            raise ValueError(
                "engine='matrix_free' applies to flat layered grids only; use engine='auto' or "
                "'csr' for unstructured/CAD/Gmsh meshes."
            )
        if integrator == "central_diff":
            raise ValueError(
                "integrator='central_diff' is currently supported on layered matrix_free runs; "
                "use integrator='rk4' or 'rkl2_split' for unstructured meshes."
            )
        return "csr"
    if requested == "csr":
        if step_bound == "certified":
            raise ValueError("step_bound='certified' requires engine='matrix_free' (or 'auto').")
        if integrator == "central_diff":
            raise ValueError("integrator='central_diff' requires engine='matrix_free' (or 'auto').")
        return "csr"
    if requested == "matrix_free":
        return "matrix_free"
    if requested != "auto":
        raise ValueError(
            f"Unknown engine {requested!r}; choose from ('auto', 'matrix_free', 'csr')"
        )
    # requested == "auto": matrix-free on CUDA GPUs, Q3-Q5 / collocated GLL, certified bounds,
    # central_diff, or rkl2_split; compiled-C++ pure-SciPy CSR on CPU for default Q1/Q2 RK4 + Gershgorin.
    deg = int(cfg.get("degree", 2))
    quad = resolve_quadrature(deg, cfg.get("quadrature", "auto"))
    if device is not None and (
        device.is_gpu
        or deg >= 3
        or quad == "gll"
        or step_bound == "certified"
        or integrator in ("central_diff", "rkl2_split")
    ):
        return "matrix_free"
    return "csr"


def solve_implicit(
    problem: Any,
    ops: SparseWaveOperators | None = None,
    *,
    history_store: HistoryStore | None = None,
    quiet: bool = False,
    vtk_writer: Any | None = None,
) -> SolveResult | AcousticSolveResult:
    """Solve a structured or unstructured wave model via consistent-mass Newmark-beta."""
    cfg = problem.cfg
    want_vtk = bool(cfg.get("write_vtk", False) or cfg.get("write_vtx", False))
    with contextlib.ExitStack() as stack:
        active_vtk = vtk_writer
        if active_vtk is None and want_vtk:
            from wavesimfem.vtk_export import StructuredVTKWriter, UnstructuredVTKWriter

            out_dir = cfg.get("output_dir") or "results_wavesim_implicit"
            writer_cls = (
                UnstructuredVTKWriter
                if getattr(problem, "is_unstructured", False)
                else StructuredVTKWriter
            )
            active_vtk = stack.enter_context(writer_cls(out_dir, problem))
        return _solve_implicit_native(
            problem,
            ops,
            history_store=history_store,
            quiet=quiet,
            vtk_writer=active_vtk,
        )


def solve_explicit_csr(
    model: Any,
    ops: SparseWaveOperators | None = None,
    *,
    device: DeviceInfo | str | None = None,
    history_store: HistoryStore | None = None,
    quiet: bool = False,
    vtk_writer: Any | None = None,
) -> SolveResult | AcousticSolveResult:
    """Solve a structured or unstructured model using pure-SciPy/CuPy explicit CSR RK4."""
    cfg = model.cfg
    is_unstruct = bool(getattr(model, "is_unstructured", False))
    integrator = str(cfg.get("integrator", "rk4")).lower().strip().replace("-", "_")
    step_bound = normalize_step_bound(cfg.get("step_bound", "gershgorin"))
    subcycling = normalize_subcycling(cfg.get("subcycling", "off"))
    if integrator == "central_diff":
        raise ValueError(
            "engine='csr' supports RK4 and rkl2_split only; use engine='matrix_free' or 'auto' for integrator='central_diff'."
        )
    if integrator not in ("rk4", "rkl2_split"):
        raise ValueError(f"Unknown integrator {integrator!r}; choose 'rk4' or 'rkl2_split'")
    if subcycling != "off" and integrator != "rk4":
        raise ValueError("solver.subcycling is only supported with integrator='rk4'")
    if step_bound == "certified" and not is_unstruct:
        raise ValueError(
            "engine='csr' uses Gershgorin bounds only on layered grids; use engine='matrix_free' "
            "or 'auto' for step_bound='certified'."
        )

    if isinstance(device, DeviceInfo):
        dev = device
    else:
        req = cfg.get("device", "auto") if device is None else str(device)
        dev = (
            CPU_DEVICE if req == "cpu" else select_device(str(req), log_func=None if quiet else log)
        )

    t_setup = pytime.perf_counter()
    if ops is not None:
        sparse_ops = ops
    elif is_unstruct:
        from wavesimfem.unstructured_ops import assemble_unstructured_operators

        sparse_ops = assemble_unstructured_operators(model)
    else:
        sparse_ops = assemble_sparse_operators(model)
    backend = make_backend(dev, cfg["precision"], None if quiet else log)
    if step_bound == "certified":
        bounds = coupled_lanczos_bounds_from_sparse(sparse_ops, backend=backend)
    else:
        bounds = coupled_bounds_from_sparse(sparse_ops)

    lts_part = None
    if subcycling != "off":
        from wavesimfem.lts import build_lts_partition

        lts_part = build_lts_partition(sparse_ops, bounds, subcycling, step_bound=step_bound)
        if lts_part is None and subcycling != "auto" and not quiet:
            warn(
                f"solver.subcycling={subcycling} could not separate coarse/fine zones on this mesh; "
                "falling back to single-rate RK4."
            )

    if lts_part is not None:
        dt_limit = float(lts_part.dt_coarse_limit)
    elif integrator == "rkl2_split":
        dt_limit = strang_split_dt_limit(
            bounds["stiffness"], bounds["coupling"] if model.field_layout else 0.0
        )
    else:
        dt_limit = float(bounds["dt_limit"])
    requested_dt = float(cfg["dt"] or float(cfg["CFL"]) * dt_limit)
    if requested_dt > dt_limit * (1.0 + 1e-12):
        integ_label = "RKL2-split" if integrator == "rkl2_split" else "RK4"
        raise ValueError(
            f"Requested dt={requested_dt:g} exceeds the {integ_label} stability limit {dt_limit:g}"
        )
    dt_val, n_steps, stride = sampled_time_grid(cfg, model.layout, requested_dt)
    s_solid = 0
    s_fluid = 0
    if integrator == "rkl2_split":
        if sparse_ops.n_solid_dofs > 0 and sparse_ops.D_s.nnz > 0:
            s_solid = rkl2_stage_count(dt_val, bounds["damping_solid"])
        if sparse_ops.n_fluid_dofs > 0 and sparse_ops.D_p.nnz > 0:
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
                f"  Source: {cfg['source_kind']} at y={model.load_y:g} m; sensors at y={model.sensor_y:g} m"
            )
            log(
                f"  Coupled bounds: ω_max={omega_max:.2e} rad/s, "
                f"damping={damping_bound:.2e} 1/s, coupling={bounds['coupling']:.2e} 1/s, "
                f"dt_limit={fmt_time(dt_limit)}"
            )
        else:
            log(f"  Frequency upper bound = {omega_max:.2e} rad/s")
            log(f"  Damping spectral bound = {damping_bound:.2e} 1/s")
            lim_label = (
                "RKL2-split dt limit   " if integrator == "rkl2_split" else "RK4 stability limit   "
            )
            log(f"  {lim_label}= {fmt_time(dt_limit)}")
            step_control = f"user dt={fmt_time(cfg['dt'])}" if cfg["dt"] else f"CFL={cfg['CFL']}"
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
        if integrator == "rkl2_split":
            log(f"  Strang(RKL2, Wave-RK4, RKL2): stages s_solid={s_solid}, s_fluid={s_fluid}")
        if lts_part is not None:
            log(
                f"  CSR LTS-RK4: p={lts_part.p}, coarse_dofs={lts_part.n_coarse}, "
                f"fine_dofs={lts_part.n_fine}, est_work_reduction={lts_part.work_reduction:.2f}x"
            )
        log(f"  Time step: {dt_val:.6g} s; steps: {n_steps}; record stride: {stride}")
        integ_banner = (
            f"LTS-RK4 p={lts_part.p}"
            if lts_part is not None
            else (f"RKL2-split s=({s_solid},{s_fluid})" if integrator == "rkl2_split" else "RK4")
        )
        log(
            f"\n{'═' * 58}\n  Starting EXPLICIT CSR ({integ_banner}) time-stepping on "
            f"{dev.summary()} ({n_steps} steps)\n{'═' * 58}"
        )

    save_every = max(1, n_steps // int(cfg["target_snapshots"]))
    report_every = max(1, n_steps // (10 if model.field_layout else 20))
    record_energy = bool(cfg.get("record_energy", True))
    want_vtk = bool(cfg.get("write_vtk", False) or cfg.get("write_vtx", False))

    with contextlib.ExitStack() as vtk_stack:
        active_vtk = vtk_writer
        if active_vtk is None and want_vtk:
            from wavesimfem.vtk_export import StructuredVTKWriter, UnstructuredVTKWriter

            out_dir = cfg.get("output_dir") or "results_wavesim_explicit"
            writer_cls = UnstructuredVTKWriter if is_unstruct else StructuredVTKWriter
            active_vtk = vtk_stack.enter_context(writer_cls(out_dir, model))

        if integrator == "rkl2_split":
            res_c = integrate_coupled_rkl2_split(
                sparse_ops,
                dt_val,
                n_steps,
                backend,
                s_solid=s_solid,
                s_fluid=s_fluid,
                sample_every=stride,
                save_every=save_every,
                record_energy=record_energy,
                history_store=history_store,
                vtk_writer=active_vtk,
                report_interval=report_every,
                log_func=None if quiet else log,
                history_chunk_bytes=_storage.HISTORY_CHUNK_BYTES,
                cuda_graphs=bool(cfg.get("cuda_graphs", True)),
            )
            if (
                not all(all_finite_history(h) for h in res_c.histories)
                or not np.isfinite(res_c.fluid_energy).all()
            ):
                raise FloatingPointError("Non-finite CSR RKL2-split sensor histories")
            return package_solve_result(
                model,
                times=res_c.times,
                histories=res_c.histories,
                dt=dt_val,
                n_steps=n_steps,
                setup_seconds=setup_seconds,
                loop_seconds=res_c.loop_seconds,
                runtime={
                    "integrator": "RKL2-split",
                    "engine": backend.name,
                    "device": dev.device,
                    "precision": backend.dtype.name,
                    "step_bound": step_bound,
                    "cuda_graphs": bool(res_c.used_cuda_graphs),
                    "record_energy": record_energy,
                    "rkl2_stages_solid": int(s_solid),
                    "rkl2_stages_fluid": int(s_fluid),
                    "stiffness_bound": float(bounds["stiffness"]),
                    "damping_bound": float(bounds["damping"]),
                    "dt_limit": dt_limit,
                    "sample_stride": stride,
                },
                fluid_energy=res_c.fluid_energy,
                coupling_bound=float(bounds["coupling"]) if model.field_layout else None,
            )

        if lts_part is not None:
            res_c = integrate_coupled_explicit_rk4_lts(
                sparse_ops,
                dt_val,
                n_steps,
                lts_part,
                backend,
                sample_every=stride,
                save_every=save_every,
                record_energy=record_energy,
                history_store=history_store,
                vtk_writer=active_vtk,
                report_interval=report_every,
                log_func=None if quiet else log,
                history_chunk_bytes=_storage.HISTORY_CHUNK_BYTES,
                cuda_graphs=bool(cfg.get("cuda_graphs", True)),
            )
            if (
                not all(all_finite_history(h) for h in res_c.histories)
                or not np.isfinite(res_c.fluid_energy).all()
            ):
                raise FloatingPointError("Non-finite CSR LTS explicit sensor histories")
            return package_solve_result(
                model,
                times=res_c.times,
                histories=res_c.histories,
                dt=dt_val,
                n_steps=n_steps,
                setup_seconds=setup_seconds,
                loop_seconds=res_c.loop_seconds,
                runtime={
                    "integrator": "LTS-RK4",
                    "engine": backend.name,
                    "device": dev.device,
                    "precision": backend.dtype.name,
                    "step_bound": step_bound,
                    "cuda_graphs": bool(res_c.used_cuda_graphs),
                    "record_energy": record_energy,
                    "subcycling_ratio": int(lts_part.p),
                    "lts_coarse_dofs": int(lts_part.n_coarse),
                    "lts_fine_dofs": int(lts_part.n_fine),
                    "lts_work_reduction": float(lts_part.work_reduction),
                    "stiffness_bound": float(bounds["stiffness"]),
                    "damping_bound": float(bounds["damping"]),
                    "dt_limit": dt_limit,
                    "sample_stride": stride,
                },
                fluid_energy=res_c.fluid_energy,
                coupling_bound=float(bounds["coupling"]) if model.field_layout else None,
            )

        if not model.field_layout:
            source_fn = compile_source(
                cfg["source_type"], cfg["f_center"], cfg["traction_max"], cfg.get("n_cycles")
            )
            inv_mass = 1.0 / sparse_ops.M_s_lump
            load_shape = (
                sparse_ops.F_s_vec
                if sparse_ops.F_s_vec is not None
                else np.zeros(sparse_ops.n_solid_dofs, dtype=np.float64)
            )
            assert sparse_ops.S_disp is not None
            disk_history = history_store is not None and history_store.mode == "disk"
            if disk_history:
                assert history_store is not None
                shape = (n_steps // stride + 1, len(model.sensor_x))
                sensor_x = history_store.zeros(shape, dtype=backend.dtype)
                sensor_y = history_store.zeros(shape, dtype=backend.dtype)
            recorded = 0

            def _record_disk(_times: np.ndarray, values: np.ndarray) -> None:
                nonlocal recorded
                last = recorded + len(values)
                sensor_x[recorded:last] = values[:, 0::2]
                sensor_y[recorded:last] = values[:, 1::2]
                recorded = last

            res = integrate_explicit_rk4(
                sparse_ops.K_s,
                sparse_ops.D_s,
                inv_mass,
                load_shape,
                sparse_ops.S_disp,
                dt=dt_val,
                n_steps=n_steps,
                source=source_fn,
                backend=backend,
                save_every=save_every,
                sample_every=stride,
                report_interval=report_every,
                log_func=None if quiet else log,
                history_chunk_bytes=_storage.HISTORY_CHUNK_BYTES,
                history_callback=_record_disk if disk_history else None,
                retain_history=not disk_history,
                vtk_writer=active_vtk,
                solid_grid_shape=None if is_unstruct else (model.Ny_s, model.Nx),
            )
            sx_out = sensor_x if disk_history else res.sensor_data_x
            sy_out = sensor_y if disk_history else res.sensor_data_y
            if not (all_finite_history(sx_out) and all_finite_history(sy_out)):
                raise FloatingPointError("Non-finite CSR explicit sensor histories")
            return SolveResult(
                times=res.times,
                sensor_data_x=sx_out,
                sensor_data_y=sy_out,
                dt=dt_val,
                n_steps=n_steps,
                setup_seconds=setup_seconds,
                loop_seconds=res.loop_seconds,
                runtime={
                    "integrator": "RK4",
                    "engine": backend.name,
                    "device": dev.device,
                    "precision": backend.dtype.name,
                    "step_bound": step_bound,
                    "cuda_graphs": False,
                    "record_energy": record_energy,
                    "stiffness_bound": float(bounds["stiffness"]),
                    "damping_bound": float(bounds["damping"]),
                    "dt_limit": dt_limit,
                    "sample_stride": stride,
                },
            )

        res_c = integrate_coupled_explicit_rk4(
            sparse_ops,
            dt_val,
            n_steps,
            backend,
            sample_every=stride,
            save_every=save_every,
            record_energy=record_energy,
            history_store=history_store,
            vtk_writer=active_vtk,
            report_interval=report_every,
            log_func=None if quiet else log,
            history_chunk_bytes=_storage.HISTORY_CHUNK_BYTES,
            cuda_graphs=bool(cfg.get("cuda_graphs", True)),
        )

    if (
        not all(all_finite_history(h) for h in res_c.histories)
        or not np.isfinite(res_c.fluid_energy).all()
    ):
        raise FloatingPointError("Non-finite coupled CSR explicit sensor histories")

    return package_solve_result(
        model,
        times=res_c.times,
        histories=res_c.histories,
        dt=dt_val,
        n_steps=n_steps,
        setup_seconds=setup_seconds,
        loop_seconds=res_c.loop_seconds,
        runtime={
            "integrator": "RK4",
            "engine": backend.name,
            "device": dev.device,
            "precision": backend.dtype.name,
            "step_bound": step_bound,
            "cuda_graphs": bool(res_c.used_cuda_graphs),
            "record_energy": record_energy,
            "stiffness_bound": float(bounds["stiffness"]),
            "damping_bound": float(bounds["damping"]),
            "dt_limit": dt_limit,
            "sample_stride": stride,
        },
        fluid_energy=res_c.fluid_energy,
        coupling_bound=float(bounds["coupling"]),
    )


def solve_explicit(
    problem: StructuredWaveModel,
    device: DeviceInfo | str | None = None,
    history_store: HistoryStore | None = None,
    *,
    engine: str | None = None,
    quiet: bool = False,
    vtk_writer: Any | None = None,
) -> SolveResult | AcousticSolveResult:
    """Solve a :class:`StructuredWaveModel` explicitly (matrix-free or pure-SciPy/CuPy CSR)."""
    cfg = problem.cfg
    cfg_eff = cfg if engine is None else {**cfg, "engine": engine}
    dev = (
        device
        if isinstance(device, DeviceInfo)
        else _resolve_device(
            {**cfg_eff, "device": cfg_eff.get("device", "auto") if device is None else device},
            "explicit",
            quiet=quiet,
        )
    )
    resolved_engine = _resolve_explicit_engine(cfg_eff, "explicit", dev)
    if resolved_engine == "matrix_free":
        return solve_matrix_free(
            problem, device=dev, history_store=history_store, quiet=quiet, vtk_writer=vtk_writer
        )
    return solve_explicit_csr(
        problem, device=dev, history_store=history_store, quiet=quiet, vtk_writer=vtk_writer
    )


def run_simulation(
    args: argparse.Namespace | None = None,
    cfg: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Run one configured simulation and write its outputs.

    Parameters
    ----------
    args
        Parsed CLI namespace (overrides) and/or the ``config`` path.
    cfg
        Configuration dictionary (sectioned or flat). Takes precedence over
        ``args.config``.

    Returns
    -------
    (path to ``sensor_data.npz``, output directory)
    """
    if cfg is None:
        if args is None or not getattr(args, "config", None):
            raise ValueError("A configuration file (-c/--config) or dictionary must be provided.")
        resolved = parse_and_resolve_config(config_path=args.config, args=args)
    else:
        resolved = parse_and_resolve_config(args=args, custom_cfg=cfg)

    stype = resolved["solver_type"]
    out_dir = resolved["output_dir"] or f"results_wavesim_{stype}"
    resolved["output_dir"] = out_dir
    summary = structure_from_config(resolved)
    device = _resolve_device(resolved, stype)
    engine = _resolve_explicit_engine(resolved, stype, device)

    wall_t0 = pytime.perf_counter()
    dev_label = "cpu" if device is None else device.device
    log(
        format_banner_box(
            [
                f"WaveSimFEM solver: {stype.upper()} ({engine}, {dev_label})",
                f"Mode: {summary['structure_mode']}",
                f"Config: {resolved.get('_config_source', 'Defaults')}",
            ]
        )
    )
    print_structure_table(summary, rank=0, f0=resolved["f_center"])
    preflight_estimate({**resolved, "engine": engine, "device": dev_label}, rank=0, dry_run=False)

    t_build = pytime.perf_counter()
    model = build_problem(resolved, summary)
    if getattr(model, "is_unstructured", False):
        # Publish the same resolved source used for elimination and assembly so
        # archived configs reproduce inferred boundary positions exactly.
        for key in ("source_center", "source_x", "source_y", "source_physical_group"):
            resolved[key] = model.cfg.get(key)
    build_seconds = pytime.perf_counter() - t_build
    layout = model.layout
    log(f"  Excitation: {describe_source(resolved['source_type'], resolved.get('n_cycles'))}")
    if getattr(model, "is_unstructured", False):
        q = model.mesh.quality
        log(
            f"  Unstructured mesh: {q.cell_type}, {q.n_cells} cells, {q.n_nodes} nodes, "
            f"h in [{fmt_length(q.h_min)}, {fmt_length(q.h_max)}]"
        )
        log(f"  DOFs: {model.ndofs_global} global (mesh build {build_seconds * 1e3:.1f} ms)")
        if len(model.sensor_coords) > 0:
            log(f"  Sensors: {len(model.sensor_coords)} ({model.spec.sensors.layout} layout)")
    else:
        log(f"  Element size dx = {fmt_length(layout.h_x)}")
        log(
            f"  Element sizes dy by region = {', '.join(fmt_length(h) for h in layout.h_y_per_region)}"
        )
        log(f"  Mesh: {layout.nx} × {layout.ny} elements, ny_per_region = {layout.ny_per_region}")
        log(f"  DOFs: {model.ndofs_global} global (model build {build_seconds * 1e3:.1f} ms)")
        if len(model.sensor_x) > 0:
            log(
                f"  Sensors: {len(model.sensor_x)} at y = {fmt_length(model.sensor_y)}, "
                f"x = {fmt_length(model.sensor_x[0])} … {fmt_length(model.sensor_x[-1])}; "
                f"load at y = {fmt_length(model.load_y)}, x = {fmt_length(resolved['source_x'])}"
            )
    os.makedirs(out_dir, exist_ok=True)

    with HistoryStore(resolved["history_storage"], directory=out_dir) as histories:
        if stype == "implicit":
            result = solve_implicit(model, history_store=histories)
            imp_name = (
                "SciPy Generalized-alpha"
                if resolved.get("rho_inf") is not None
                else "SciPy Newmark"
            )
            label = f"IMPLICIT, {imp_name}" + (", acoustic" if model.field_layout else "")
            setup_label = "Assembly / setup "
        elif engine == "matrix_free":
            result = solve_matrix_free(model, device=device, history_store=histories)
            label = "EXPLICIT, matrix-free" + (", acoustic" if model.field_layout else "")
            setup_label = "Setup / bounds   "
        else:
            result = solve_explicit_csr(model, device=device, history_store=histories)
            label = f"EXPLICIT, CSR ({dev_label})" + (", acoustic" if model.field_layout else "")
            setup_label = "Assembly / setup "
        result.setup_seconds += build_seconds
        return publish_simulation_result(
            resolved, model, result, out_dir, wall_t0, label, setup_label=setup_label
        )
