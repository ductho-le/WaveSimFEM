"""Compatibility grouping, chunk sizing, and sweep orchestration for batched CUDA runs."""

from __future__ import annotations

import time as pytime
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from wavesimfem._publishing import (
    MatrixFreeAcousticResult,
    MatrixFreeSolveResult,
    package_solve_result,
)
from wavesimfem.config import flatten_config, parse_and_resolve_config
from wavesimfem.device import DeviceInfo
from wavesimfem.errors import NonFiniteStateError, StabilityBoundError
from wavesimfem.materials import sampled_time_grid, structure_from_config
from wavesimfem.matrix_free.bounds import (
    _central_diff_dt_limit,
    matrix_free_gershgorin_bounds,
    matrix_free_lanczos_bounds,
)
from wavesimfem.matrix_free.model import (
    StructuredWaveModel,
    _normalize_precision,
    build_matrix_free_model,
)
from wavesimfem.matrix_free.model_3d import (
    StructuredWaveModel3D,
    build_matrix_free_model_3d,
)
from wavesimfem.matrix_free.runner import (
    _resolve_mf_device,
    _resolve_requested_dt,
    solve_matrix_free,
)
from wavesimfem.numerics import normalize_step_bound
from wavesimfem.storage import all_finite_history


def _model_batch_compat_key(
    model: StructuredWaveModel,
    precision: str,
    integrator: str,
    step_bound: str,
    record_energy: bool,
    cuda_graphs: bool,
) -> tuple[Any, ...]:
    """Hashable compatibility signature for concurrent 3D-grid GPU batching."""
    cfg = model.cfg
    return (
        int(model.degree),
        str(model.quadrature),
        int(model.nx),
        tuple(int(v) for v in model.layout.ny_per_region),
        tuple(bool(rs.is_fluid) for rs in model.regions),
        bool(model.field_layout),
        str(model.observable),
        len(model.sensor_x),
        int(model.n_ifaces),
        tuple(model.interfaces),
        str(precision),
        str(integrator),
        str(step_bound),
        bool(record_energy),
        bool(cuda_graphs),
        f"{float(model.layout.duration):.12e}",
        f"{float(model.layout.mesh_frequency):.12e}",
        cfg.get("sensor_sample_rate"),
        bool(cfg.get("run_postprocess", False)),
    )


def _batched_chunk_time_grid(
    chunk_models: Sequence[StructuredWaveModel], dt_batch_req: float
) -> tuple[float, int, int]:
    """Compute a shared chunk time grid using the strictest Nyquist band across all models."""
    f_max_chunk = max(
        max(
            float(m.cfg.get("disp_f_max") or 2.0 * float(m.cfg["f_center"])),
            3.0 * float(m.cfg["f_center"]),
            float(m.layout.mesh_frequency),
        )
        for m in chunk_models
    )
    grid_cfg = {**chunk_models[0].cfg, "disp_f_max": f_max_chunk}
    return sampled_time_grid(grid_cfg, chunk_models[0].layout, dt_batch_req)


def _estimate_batch_sample_bytes(
    model: StructuredWaveModel,
    precision: str,
    integrator: str,
    record_energy: bool,
    step_bound: str = "gershgorin",
) -> int:
    del step_bound  # Certified bounds run without GPU Lanczos buffers.
    itemsize = 4 if _normalize_precision(precision) == "single" else 8
    ns = model.Ny_s * model.Nx
    nf = model.Ny_f * model.Nx
    do_energy = bool(record_energy and model.Ny_f > 0)
    need_p_int = bool(model.Ny_f > 0 and (model.observable == "particle_velocity" or do_energy))
    if integrator == "central_diff":
        s_vecs = 8 if model.Ny_s > 0 else 0
        f_vecs = (4 + (1 if need_p_int else 0)) if model.Ny_f > 0 else 0
    else:
        s_vecs = 16 if model.Ny_s > 0 else 0
        f_vecs = (8 + (2 if need_p_int else 0)) if model.Ny_f > 0 else 0
    state_bytes = (s_vecs * ns + f_vecs * nf) * itemsize
    static_bytes = (
        (2 * model.n_ifaces * model.Nx + 4 * model.Nx) * itemsize
        + (nf * (1 + itemsize) if model.Ny_f > 0 else 0)
        + (model.ny_s_cells * 40 + model.ny_f_cells * 24) * itemsize
        + 4 * 1024 * 1024  # small per-sample metadata + source table + ring headroom
    )
    return int(1.25 * (state_bytes + static_bytes))


def _package_mf_result(
    model: StructuredWaveModel,
    dev: DeviceInfo,
    dtype: np.dtype,
    *,
    times: np.ndarray,
    raw_histories: list[np.ndarray],
    fluid_energy: np.ndarray,
    dt_val: float,
    n_steps: int,
    stride: int,
    setup_seconds: float,
    loop_seconds: float,
    integrator: str,
    step_bound: str,
    record_energy: bool,
    used_cuda_graphs: bool,
    bounds: dict[str, float],
    dt_limit: float,
    batched: bool,
    batch_size: int,
    fallbacks: Sequence[str] = (),
) -> MatrixFreeSolveResult | MatrixFreeAcousticResult:
    if not all(all_finite_history(h) for h in raw_histories) or not np.isfinite(fluid_energy).all():
        raise NonFiniteStateError("Non-finite sensor histories: matrix-free simulation failed")
    return package_solve_result(
        model,
        times=times,
        histories=raw_histories,
        dt=dt_val,
        n_steps=n_steps,
        setup_seconds=setup_seconds,
        loop_seconds=loop_seconds,
        runtime={
            "integrator": "central_diff" if integrator == "central_diff" else "RK4",
            "engine": "matrix_free_cuda",
            "device": dev.device,
            "precision": dtype.name,
            "quadrature": model.quadrature,
            "step_bound": step_bound,
            "cuda_graphs": bool(used_cuda_graphs),
            "fallbacks": list(fallbacks),
            "record_energy": bool(record_energy),
            "stiffness_bound": float(bounds["stiffness"]),
            "damping_bound": float(bounds["damping"]),
            "dt_limit": float(dt_limit),
            "sample_stride": int(stride),
            "batched": bool(batched),
            "batch_size": int(batch_size),
        },
        fluid_energy=fluid_energy,
        coupling_bound=float(bounds["coupling"]) if model.field_layout else None,
    )


def run_batched_sweep(
    configs: Sequence[Mapping[str, Any]],
    *,
    device: str | DeviceInfo = "auto",
    precision: str | None = None,
    integrator: str | None = None,
    step_bound: str | None = None,
    record_energy: bool | None = None,
    cuda_graphs: bool | None = None,
    batch_size: int | str = "auto",
    quiet: bool = True,
) -> list[MatrixFreeSolveResult | MatrixFreeAcousticResult]:
    """Run a batch of explicit parameter/material/waveform configs with zero sparse assembly.

    Each configuration is built into a lightweight :class:`StructuredWaveModel`
    and solved in memory without writing intermediate files, reusing compiled
    CUDA kernel modules across all samples in the sweep.

    When running on CUDA with ``batch_size="auto"`` (or ``batch_size > 1``),
    topology-compatible configurations are executed concurrently on 3D CUDA
    grids (``blockIdx.z``) with CUDA Graphs and certified shared batch time
    steps; incompatible or single-sample groups transparently fall back to the
    single-run path.
    """
    if not configs:
        return []
    if isinstance(batch_size, str):
        if batch_size.lower().strip() != "auto":
            raise ValueError(f"batch_size must be 'auto' or a positive integer, got {batch_size!r}")
        bs_mode: int | str = "auto"
    elif isinstance(batch_size, (int, np.integer)) and not isinstance(batch_size, bool):
        if int(batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
        bs_mode = int(batch_size)
    else:
        raise ValueError(f"batch_size must be 'auto' or a positive integer, got {batch_size!r}")

    dev = _resolve_mf_device({"device": "auto"}, device, quiet=quiet)

    # Resolve configs & build lightweight pure-NumPy models first
    built_models: list[StructuredWaveModel | StructuredWaveModel3D] = []
    build_times: list[float] = []
    run_opts: list[tuple[str, str, str, bool, bool]] = []
    for raw in configs:
        merged = flatten_config(raw)
        if str(merged.get("solver_type", "explicit")).lower().strip() != "explicit":
            raise ValueError("run_batched_sweep supports solver.type='explicit' only")
        merged["engine"] = "matrix_free"
        if precision is not None:
            merged["precision"] = precision
        if integrator is not None:
            merged["integrator"] = integrator
        if step_bound is not None:
            merged["step_bound"] = step_bound
        if record_energy is not None:
            merged["record_energy"] = record_energy
        if cuda_graphs is not None:
            merged["cuda_graphs"] = cuda_graphs
        merged["run_postprocess"] = False
        merged["quick_plot"] = False
        resolved = parse_and_resolve_config(custom_cfg=merged)
        if resolved["solver_type"] != "explicit":
            raise ValueError("run_batched_sweep supports solver.type='explicit' only")
        if resolved.get("subcycling", "off") != "off":
            raise ValueError(
                "solver.subcycling is not supported by run_batched_sweep; "
                "use single-run solve_matrix_free() or solve_explicit_csr()."
            )
        if resolved.get("write_vtk", False) or resolved.get("write_vtx", False):
            raise ValueError(
                "write_vtk=True is not supported by run_batched_sweep; "
                "use run_simulation() or solve_matrix_free(..., vtk_writer=...) for VTK export."
            )
        t0 = pytime.perf_counter()
        resolved_summary = structure_from_config(resolved)
        if resolved_summary.get("has_poroelastic", False):
            raise ValueError(
                "run_batched_sweep does not support poroelastic configurations; "
                "use build_problem() and solve_matrix_free()."
            )
        if int(resolved.get("dimension", 2)) == 3:
            model: StructuredWaveModel | StructuredWaveModel3D = build_matrix_free_model_3d(
                resolved, resolved_summary
            )
        else:
            model = build_matrix_free_model(resolved, resolved_summary)
        build_times.append(pytime.perf_counter() - t0)
        built_models.append(model)
        prec_i = _normalize_precision(str(resolved.get("precision", "double")))
        integ_i = str(resolved.get("integrator", "rk4")).lower().strip().replace("-", "_")
        sb_i = normalize_step_bound(resolved.get("step_bound", "gershgorin"))
        rec_e_i = bool(resolved.get("record_energy", True))
        cg_i = bool(resolved.get("cuda_graphs", True))
        run_opts.append((prec_i, integ_i, sb_i, rec_e_i, cg_i))

    # Sequential path for CPU, explicit batch_size == 1, or single config
    if (not dev.is_gpu) or bs_mode == 1 or len(configs) == 1:
        results_seq: list[MatrixFreeSolveResult | MatrixFreeAcousticResult] = []
        for model, build_s in zip(built_models, build_times, strict=True):
            res = solve_matrix_free(model, device=dev, quiet=quiet)
            res.setup_seconds += build_s
            res.runtime.setdefault("batched", False)
            res.runtime.setdefault("batch_size", 1)
            results_seq.append(res)
        return results_seq

    import cupy as cp

    results: list[MatrixFreeSolveResult | MatrixFreeAcousticResult | None] = [None] * len(configs)
    models_2d: dict[int, StructuredWaveModel] = {}
    groups: dict[tuple[Any, ...], list[int]] = {}
    for idx, (built_m, opts) in enumerate(zip(built_models, run_opts, strict=True)):
        if isinstance(built_m, StructuredWaveModel3D):
            # 3D models run sequentially (reusing compiled 3D CUDA modules) while 2D items still batch
            res = solve_matrix_free(built_m, device=dev, quiet=quiet)
            res.setup_seconds += build_times[idx]
            res.runtime.setdefault("batched", False)
            res.runtime.setdefault("batch_size", 1)
            results[idx] = res
            continue
        models_2d[idx] = built_m
        key = _model_batch_compat_key(built_m, *opts)
        groups.setdefault(key, []).append(idx)

    dev_id = int(dev.device.split(":", 1)[1]) if ":" in dev.device else 0

    for idxs in groups.values():
        prec_g, integ_g, sb_g, rec_e_g, cg_g = run_opts[idxs[0]]
        m_rep = models_2d[idxs[0]]
        # BatchedMatrixFreeCUDAExecutor supports exact-GL Q1/Q2 RK4/CD2; transparently
        # fall back to sequential solve_matrix_free for GLL, Q3-Q5, RKL2-split, or singletons.
        if (
            len(idxs) == 1
            or m_rep.degree not in (1, 2)
            or m_rep.quadrature != "exact"
            or integ_g not in ("rk4", "central_diff")
        ):
            for i0 in idxs:
                res = solve_matrix_free(models_2d[i0], device=dev, quiet=quiet)
                res.setup_seconds += build_times[i0]
                res.runtime.setdefault("batched", False)
                res.runtime.setdefault("batch_size", 1)
                results[i0] = res
            continue
        sb_g = normalize_step_bound(sb_g)

        # Query VRAM and gridDim.z budgets safely
        with cp.cuda.Device(dev_id):
            free_b, _ = cp.cuda.runtime.memGetInfo()
            avail_b = int(free_b) + int(cp.get_default_memory_pool().free_bytes())
            max_grid_z = int(cp.cuda.runtime.getDeviceProperties(dev_id)["maxGridSize"][2])
        per_sample_b = _estimate_batch_sample_bytes(
            models_2d[idxs[0]], prec_g, integ_g, rec_e_g, sb_g
        )
        b_vram = max(1, int(0.60 * avail_b // max(per_sample_b, 1)))
        b_cap = (
            min(len(idxs), b_vram, max_grid_z)
            if bs_mode == "auto"
            else min(len(idxs), int(bs_mode), b_vram, max_grid_z)
        )
        if b_cap <= 1:
            for i0 in idxs:
                res = solve_matrix_free(models_2d[i0], device=dev, quiet=quiet)
                res.setup_seconds += build_times[i0]
                res.runtime.setdefault("batched", False)
                res.runtime.setdefault("batch_size", 1)
                results[i0] = res
            continue

        # Compute per-sample certified bounds without allocating GPU executors up front.
        t_bounds0 = pytime.perf_counter()
        bound_fn = (
            matrix_free_gershgorin_bounds if sb_g == "gershgorin" else matrix_free_lanczos_bounds
        )
        bounds_map: dict[int, dict[str, float]] = {i: bound_fn(models_2d[i]) for i in idxs}
        dt_lim_map: dict[int, float] = {}
        dt_req_map: dict[int, float] = {}
        bounds_elapsed = pytime.perf_counter() - t_bounds0

        for i in idxs:
            m = models_2d[i]
            bnd = bounds_map[i]
            dt_lim = (
                _central_diff_dt_limit(bnd, coupled=bool(m.field_layout))
                if integ_g == "central_diff"
                else float(bnd["dt_limit"])
            )
            dt_req = _resolve_requested_dt(m.cfg, dt_lim)
            if dt_req > dt_lim * (1.0 + 1e-12):
                integ_label = "central-difference" if integ_g == "central_diff" else "RK4"
                raise StabilityBoundError(
                    f"Requested dt={dt_req:g} exceeds the {integ_label} stability limit {dt_lim:g}"
                )
            dt_lim_map[i] = dt_lim
            dt_req_map[i] = dt_req

        # Bucket by requested dt so samples differing by > 2x never slow down softer samples
        sorted_idxs = sorted(idxs, key=lambda i: dt_req_map[i])
        buckets: list[list[int]] = []
        for i in sorted_idxs:
            if not buckets or dt_req_map[i] > 2.0 * dt_req_map[buckets[-1][0]]:
                buckets.append([i])
            else:
                buckets[-1].append(i)

        for bucket in buckets:
            for start in range(0, len(bucket), max(1, b_cap)):
                chunk = bucket[start : start + max(1, b_cap)]
                if len(chunk) == 1:
                    i0 = chunk[0]
                    res = solve_matrix_free(
                        models_2d[i0],
                        device=dev,
                        quiet=quiet,
                        _precomputed_bounds=bounds_map[i0],
                    )
                    res.setup_seconds += build_times[i0] + bounds_elapsed / len(idxs)
                    res.runtime.setdefault("batched", False)
                    res.runtime.setdefault("batch_size", 1)
                    results[i0] = res
                    continue

                chunk_models = [models_2d[i] for i in chunk]
                dt_batch_req = min(dt_req_map[i] for i in chunk)
                dt_val, n_steps, stride = _batched_chunk_time_grid(chunk_models, dt_batch_req)
                t_ex0 = pytime.perf_counter()
                from wavesimfem.matrix_free.batched import BatchedMatrixFreeCUDAExecutor

                exec_b = BatchedMatrixFreeCUDAExecutor(
                    chunk_models, dev, precision=prec_g, cuda_graphs=cg_g
                )
                exec_setup_s = pytime.perf_counter() - t_ex0
                times, hist_list, energy_list, loop_s = exec_b.run(
                    dt_val,
                    n_steps,
                    stride,
                    integrator=integ_g,
                    record_energy=rec_e_g,
                )
                used_cg = bool(exec_b.used_cuda_graphs)
                exec_fallbacks = list(getattr(exec_b, "_last_fallbacks", ()))
                dt_dtype = exec_b.dtype
                del exec_b

                B_now = len(chunk)
                shared_setup = (bounds_elapsed * (B_now / len(idxs)) + exec_setup_s) / B_now
                for k_local, orig_i in enumerate(chunk):
                    results[orig_i] = _package_mf_result(
                        models_2d[orig_i],
                        dev,
                        dt_dtype,
                        times=times.copy(),
                        raw_histories=hist_list[k_local],
                        fluid_energy=energy_list[k_local],
                        dt_val=dt_val,
                        n_steps=n_steps,
                        stride=stride,
                        setup_seconds=build_times[orig_i] + shared_setup,
                        loop_seconds=loop_s,
                        integrator=integ_g,
                        step_bound=sb_g,
                        record_energy=rec_e_g,
                        used_cuda_graphs=used_cg,
                        bounds=bounds_map[orig_i],
                        dt_limit=dt_lim_map[orig_i],
                        batched=True,
                        batch_size=B_now,
                        fallbacks=exec_fallbacks,
                    )

    return [r for r in results if r is not None]
