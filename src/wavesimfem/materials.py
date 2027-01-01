"""Structural geometry, constitutive models, mesh layout, and preflight estimation.

Supports:
  - Isotropic, anisotropic, Kelvin-Voigt viscoelastic, and acoustic fluids
  - Explicitly selected legacy regularized-elastic fluids
  - Single plates, multilayer laminates, semi-infinite elastic halfspaces, and
    plate-substrate systems
  - A shared mesh/time layout used by both the preflight estimator and the solver
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from wavesimfem._materials.constitutive import (
    _CONSTITUTIVE_FIELDS as _CONSTITUTIVE_FIELDS,
)
from wavesimfem._materials.constitutive import (
    _FLUID_BULK_KEYS as _FLUID_BULK_KEYS,
)
from wavesimfem._materials.constitutive import (
    _FLUID_SPEED_KEYS as _FLUID_SPEED_KEYS,
)
from wavesimfem._materials.constitutive import (
    _MODEL_FIELDS as _MODEL_FIELDS,
)
from wavesimfem._materials.constitutive import (
    DEFAULT_FLUID_SHEAR_REG as DEFAULT_FLUID_SHEAR_REG,
)
from wavesimfem._materials.constitutive import (
    DEFAULT_STEPS_PER_PERIOD as DEFAULT_STEPS_PER_PERIOD,
)
from wavesimfem._materials.constitutive import (
    FLUID_SHEAR_RATIO as FLUID_SHEAR_RATIO,
)
from wavesimfem._materials.constitutive import (
    MATERIAL_MODELS as MATERIAL_MODELS,
)
from wavesimfem._materials.constitutive import (
    REGION_KEYS as REGION_KEYS,
)
from wavesimfem._materials.constitutive import (
    STRUCTURE_MODES as STRUCTURE_MODES,
)
from wavesimfem._materials.constitutive import (
    _halfspace_absorb_depth as _halfspace_absorb_depth,
)
from wavesimfem._materials.constitutive import (
    _infer_model as _infer_model,
)
from wavesimfem._materials.constitutive import (
    _normalize_region as _normalize_region,
)
from wavesimfem._materials.constitutive import (
    _region_float as _region_float,
)
from wavesimfem._materials.constitutive import (
    _region_voigt as _region_voigt,
)
from wavesimfem._materials.constitutive import (
    _speed_summary as _speed_summary,
)
from wavesimfem._materials.constitutive import (
    _suggest as _suggest,
)
from wavesimfem._materials.constitutive import (
    canonicalize_mode as canonicalize_mode,
)
from wavesimfem._materials.constitutive import (
    compute_rayleigh_speed as compute_rayleigh_speed,
)
from wavesimfem._materials.constitutive import (
    normalize_structure as normalize_structure,
)
from wavesimfem._materials.constitutive import (
    structure_from_config as structure_from_config,
)
from wavesimfem._materials.layout import (
    AUTO_SAMPLES_PER_MESH_PERIOD as AUTO_SAMPLES_PER_MESH_PERIOD,
)
from wavesimfem._materials.layout import (
    MIN_POSTPROCESS_SAMPLES as MIN_POSTPROCESS_SAMPLES,
)
from wavesimfem._materials.layout import (
    MeshLayout as MeshLayout,
)
from wavesimfem._materials.layout import (
    _axis_is_periodic as _axis_is_periodic,
)
from wavesimfem._materials.layout import (
    _element_integrands as _element_integrands,
)
from wavesimfem._materials.layout import (
    _element_operator_bounds_3d as _element_operator_bounds_3d,
)
from wavesimfem._materials.layout import (
    _free_isotropic_plate as _free_isotropic_plate,
)
from wavesimfem._materials.layout import (
    _gll_1d as _gll_1d,
)
from wavesimfem._materials.layout import (
    _gll_reference_1d as _gll_reference_1d,
)
from wavesimfem._materials.layout import (
    _tensor_row_sums as _tensor_row_sums,
)
from wavesimfem._materials.layout import (
    _voigt_stiffness as _voigt_stiffness,
)
from wavesimfem._materials.layout import (
    _voigt_stiffness_3d as _voigt_stiffness_3d,
)
from wavesimfem._materials.layout import (
    a0_wavenumber as a0_wavenumber,
)
from wavesimfem._materials.layout import (
    compute_mesh_layout as compute_mesh_layout,
)
from wavesimfem._materials.layout import (
    duration_sizing_notes as duration_sizing_notes,
)
from wavesimfem._materials.layout import (
    element_operator_bounds as element_operator_bounds,
)
from wavesimfem._materials.layout import (
    explicit_time_step_estimate as explicit_time_step_estimate,
)
from wavesimfem._materials.layout import (
    implicit_time_step as implicit_time_step,
)
from wavesimfem._materials.layout import (
    mesh_resolution as mesh_resolution,
)
from wavesimfem._materials.layout import (
    mesh_vertical_tolerance as mesh_vertical_tolerance,
)
from wavesimfem._materials.layout import (
    reference_wave_speed as reference_wave_speed,
)
from wavesimfem._materials.layout import (
    resolve_quadrature as resolve_quadrature,
)
from wavesimfem._materials.layout import (
    resolve_sensor_region as resolve_sensor_region,
)
from wavesimfem._materials.layout import (
    restricted_field_dof_counts as restricted_field_dof_counts,
)
from wavesimfem._materials.layout import (
    sampled_time_grid as sampled_time_grid,
)
from wavesimfem._materials.layout import (
    sensor_region_candidates as sensor_region_candidates,
)
from wavesimfem._materials.layout import (
    sizing_group_velocity as sizing_group_velocity,
)
from wavesimfem._materials.layout import (
    sizing_wavelength as sizing_wavelength,
)
from wavesimfem.numerics import normalize_step_bound
from wavesimfem.reporting import format_banner_box, log, warn
from wavesimfem.sources import describe_source
from wavesimfem.storage import HISTORY_CHUNK_BYTES
from wavesimfem.units import fmt_frequency, fmt_length, fmt_time


def _resolve_layered_explicit_engine(
    cfg: Mapping[str, Any],
    *,
    has_poro: bool,
    is_gpu: bool,
    dim: int | None = None,
    degree: int | None = None,
    quadrature: str | None = None,
    integrator: str | None = None,
    step_bound: str | None = None,
) -> str:
    """Resolve the layered explicit execution engine (``'matrix_free'`` or ``'csr'``).

    Single source of truth shared by :func:`preflight_estimate` (``--dry-run``)
    and :func:`wavesimfem.solvers._resolve_explicit_engine` (live execution).
    """
    requested = str(cfg.get("engine", "auto")).lower().strip().replace("-", "_")
    if requested in ("csr", "matrix_free"):
        return requested
    if requested != "auto":
        raise ValueError(
            f"Unknown engine {requested!r}; choose from ('auto', 'matrix_free', 'csr')"
        )
    d = int(cfg.get("dimension", 2)) if dim is None else int(dim)
    deg = int(cfg.get("degree", 2)) if degree is None else int(degree)
    quad = (
        resolve_quadrature(deg, cfg.get("quadrature", "auto"), dim=d)
        if quadrature is None
        else quadrature
    )
    integ = (
        str(cfg.get("integrator", "rk4")).lower().strip().replace("-", "_")
        if integrator is None
        else integrator
    )
    sb = (
        normalize_step_bound(cfg.get("step_bound", "gershgorin"))
        if step_bound is None
        else step_bound
    )
    if deg in (1, 2, 3, 4, 5) and (
        has_poro
        or is_gpu
        or d == 3
        or deg >= 3
        or quad == "gll"
        or sb == "certified"
        or integ in ("central_diff", "rkl2_split")
    ):
        return "matrix_free"
    return "csr"


def preflight_estimate(
    cfg: dict[str, Any],
    rank: int = 0,
    *,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Report the configured mesh and estimate time steps, DOFs, and memory.

    When ``dry_run=False`` (live ``run_simulation``), preflight-only ``dt``
    caveats are suppressed because the solver immediately computes and enforces
    the certified assembled/matrix-free stability bound.
    """
    summary = structure_from_config(cfg)
    if str(cfg.get("mesh_source", "layered")) != "layered":
        stype = str(cfg.get("solver_type", "explicit")).upper()
        source_type = str(cfg.get("source_type") or "ricker")
        source_kind = str(cfg.get("source_kind") or "traction")
        if rank == 0:
            log(
                format_banner_box(
                    [
                        f"PREFLIGHT NUMERICAL ESTIMATE ({stype} — unstructured {cfg.get('mesh_source')})",
                        f"Excitation:    {source_kind} ({describe_source(source_type, cfg.get('n_cycles'))}, "
                        f"f₀ = {fmt_frequency(float(cfg['f_center']))})",
                        f"Element type:  {cfg.get('element_type', 'quad')} (degree={cfg.get('degree', 2)})",
                        f"Regions:       {', '.join(r['name'] for r in summary['all_regions'])}",
                        "Exact DOFs and stability limit are computed from assembled operators.",
                    ]
                )
            )
        return {
            "geometry_mode": "unstructured",
            "mesh_source": str(cfg.get("mesh_source")),
            "degree": int(cfg.get("degree", 2)),
            "dt_stability_status": "advisory_unstructured_requires_assembled_check",
            "warnings": [],
        }
    layout = compute_mesh_layout(cfg, summary)
    degree = int(cfg.get("degree", 2))
    dim = layout.dim
    has_poro = bool(summary.get("has_poroelastic", False))
    resolved_quad = resolve_quadrature(degree, cfg.get("quadrature", "auto"), dim=dim)
    quadrature = "gll" if has_poro else resolved_quad
    field_dofs = restricted_field_dof_counts(summary, layout, degree, cfg=cfg)
    ndofs_est = sum(field_dofs.values())

    stype = str(cfg.get("solver_type", "explicit")).lower()
    requested_dt = float(cfg["dt"]) if cfg.get("dt") is not None else None
    requested_engine = str(cfg.get("engine", "auto")).lower().strip().replace("-", "_")
    requested_device = str(cfg.get("device", "auto")).lower().strip()
    precision = str(cfg.get("precision", "double")).lower().strip()
    mf_eligible = degree in (1, 2, 3, 4, 5)
    if stype == "implicit":
        engine_est = "scipy"
        integrator = "generalized_alpha" if cfg.get("rho_inf") is not None else "newmark"
        step_bound = "not_applicable"
        effective_precision = "double"
    else:
        raw_integrator = str(cfg.get("integrator", "rk4")).lower().strip().replace("-", "_")
        integrator = (
            "poro_leapfrog_cn"
            if has_poro and raw_integrator in ("rk4", "auto", "poro_leapfrog_cn")
            else raw_integrator
        )
        step_bound = normalize_step_bound(cfg.get("step_bound", "gershgorin"))
        effective_precision = precision if precision in ("single", "double") else "double"
        engine_est = _resolve_layered_explicit_engine(
            cfg,
            has_poro=has_poro,
            is_gpu=requested_device.startswith("cuda"),
            dim=dim,
            degree=degree,
            quadrature=quadrature,
            integrator=integrator,
            step_bound=step_bound,
        )

    duration_basis, warnings = duration_sizing_notes(cfg, summary)
    dt_caveat_warnings: list[str] = []
    element_dt_limit = None
    dt_status = "not_applicable"
    if stype == "implicit":
        raw_spp = cfg.get("steps_per_period")
        steps_per_period = float(DEFAULT_STEPS_PER_PERIOD) if raw_spp is None else float(raw_spp)
        if requested_dt is not None:
            dt_est, dt_note = requested_dt, "user-requested maximum"
        else:
            dt_est = implicit_time_step(layout.mesh_frequency, steps_per_period)
            dt_note = f"accuracy, {steps_per_period:g} steps/period"
    else:
        cfl = float(cfg["CFL"])
        conservative_dt = explicit_time_step_estimate(cfg, summary, layout)
        integ_tag = (
            "central_diff element bound"
            if integrator == "central_diff"
            else ("rkl2_split element bound" if integrator == "rkl2_split" else "element bound")
        )
        if has_poro:
            dt_status = "advisory_uncoupled_requires_assembled_check"
            dt_est = requested_dt or conservative_dt
            dt_note = "advisory poroelastic estimate; coupled assembly required"
            if summary["has_acoustic"]:
                dt_caveat_warnings.append(
                    "Coupled acoustic/poroelastic preflight omits interface and Biot phase "
                    "coupling and does not certify explicit stability or a conservative step "
                    "count. The assembled coupled operator determines the actual timestep."
                )
            else:
                dt_caveat_warnings.append(
                    "Poroelastic preflight omits coupled Biot phase and interface dynamics and "
                    "does not certify explicit stability or a conservative step count. The "
                    "assembled coupled operator determines the actual timestep."
                )
        elif summary["has_acoustic"]:
            dt_status = "advisory_uncoupled_requires_assembled_check"
            dt_est = requested_dt or conservative_dt
            dt_note = (
                "advisory uncoupled central_diff estimate; coupled check required"
                if integrator == "central_diff"
                else (
                    "advisory uncoupled rkl2_split estimate; coupled check required"
                    if integrator == "rkl2_split"
                    else "advisory uncoupled estimate; coupled assembly required"
                )
            )
            dt_caveat_warnings.append(
                "Acoustic preflight omits interface coupling and does not certify explicit "
                "stability or a conservative step count. The assembled coupled operator "
                "determines the actual timestep."
            )
        else:
            element_dt_limit = conservative_dt / cfl
            dt_status = "certified_by_element_bound"
            if requested_dt is not None and requested_dt > element_dt_limit * (1 + 1e-12):
                dt_status = "requires_assembled_check"
                dt_est = conservative_dt
                dt_note = f"conservative resource estimate, {integ_tag}, CFL={cfl}"
                dt_caveat_warnings.append(
                    f"Requested explicit dt={fmt_time(requested_dt)} exceeds the conservative "
                    f"element stability certificate ({fmt_time(element_dt_limit)}). Preflight "
                    "cannot certify this request; the assembled-operator check may reject it. "
                    f"Resource estimates use {fmt_time(conservative_dt)} before grid rounding. "
                    "Exceeding the conservative certificate alone does not prove instability."
                )
            elif requested_dt is not None:
                dt_est, dt_note = requested_dt, f"user maximum, certified by {integ_tag}"
            else:
                dt_est, dt_note = conservative_dt, f"{integ_tag}, CFL={cfl}"
    if dry_run:
        warnings.extend(dt_caveat_warnings)
    dt_val, nsteps_est, stride = sampled_time_grid(cfg, layout, dt_est)

    n_samples = nsteps_est // stride + 1
    # Float64 is conservative for single precision and matches double-precision histories.
    observable = cfg.get("sensor_observable", "auto")
    if observable == "auto":
        _, candidates = sensor_region_candidates(cfg, summary)
        observable = (
            "pressure"
            if candidates and all(r["is_acoustic"] for r in candidates)
            else "displacement"
        )
    n_components = 1 if observable == "pressure" else dim
    bytes_per_scalar = 4 if effective_precision == "single" else 8
    poro_local_mb = 0.0
    if has_poro and stype != "implicit":
        p1 = degree + 1
        nz_eff = layout.nz if (dim == 3 and layout.nz is not None) else 1
        n_p_elems = sum(
            layout.nx * nz_eff * ny
            for r, ny in zip(summary["all_regions"], layout.ny_per_region, strict=True)
            if r.get("is_poroelastic", False) or r.get("is_acoustic", False)
        )
        max_jkd = max(
            (
                int(r.get("jkd_poles", 0))
                for r in summary["all_regions"]
                if r.get("is_poroelastic", False)
            ),
            default=0,
        )
        # Element-local Darcy velocity q + work buffer (2) and JKD memory poles (max_jkd)
        poro_local_mb = n_p_elems * (p1**dim) * dim * (2 + max_jkd) * bytes_per_scalar / 1024**2
    if engine_est == "matrix_free":
        vec_mem_mb = ndofs_est * bytes_per_scalar / 1024**2
        mat_mem_mb = 0.0
        if integrator == "central_diff":
            n_state_vecs = 5.5 if observable == "particle_velocity" else 5.0
        elif dim == 3:
            n_state_vecs = 10.0 if observable == "particle_velocity" else 9.0
        else:
            n_state_vecs = 11.0 if observable == "particle_velocity" else 10.0
        total_mem_est_mb = vec_mem_mb * n_state_vecs + poro_local_mb
        solver_overhead_mb = 0.5 * vec_mem_mb
    else:
        vec_mem_mb = ndofs_est * 8 / 1024**2
        nnz_per_row = ((2 * degree + 1) ** dim) * dim
        mat_mem_mb = ndofs_est * nnz_per_row * (8 + 4) / 1024**2
        n_mats = (
            (5 if stype == "implicit" else 6)
            if (summary["has_acoustic"] or has_poro)
            else (1 if stype == "implicit" else 2)
        )
        total_mem_est_mb = vec_mem_mb * 10 + mat_mem_mb * (n_mats + 1) + poro_local_mb
        if dim == 3 and stype == "implicit" and ndofs_est > 50_000:
            # Iterative PCG/MINRES avoids SuperLU 3D fill-in blowup
            solver_overhead_mb = 1.5 * mat_mem_mb
        else:
            solver_overhead_mb = (4.0 if stype == "implicit" else 2.0) * mat_mem_mb
        if dim == 3 and total_mem_est_mb > 8192.0:
            warnings.append(
                f"3D CSR memory estimate ({total_mem_est_mb / 1024:.2f} GB) exceeds 8 GB; "
                "prefer engine='matrix_free' for large 3D explicit runs."
            )
    if dim == 3 and cfg.get("write_vtk", False):
        vtk_mode = str(cfg.get("vtk_mode", "auto")).lower().strip()
        if vtk_mode == "volume":
            n_snap = int(cfg.get("target_snapshots", 200))
            vtk_disk_mb = n_snap * ndofs_est * 4 / 1024**2
            if vtk_disk_mb > 2048.0:
                warnings.append(
                    f"3D full-volume VTK output ({n_snap} snapshots) projects ~{vtk_disk_mb / 1024:.2f} GB "
                    "on disk; consider output.vtk_mode='slices' or 'surface'."
                )
    history_size_mb = n_components * int(cfg["n_sensors"]) * n_samples * 8 / 1024**2
    timestamp_mem_mb = n_samples * 8 / 1024**2
    history_storage = str(cfg.get("history_storage", "memory"))
    history_disk_mb = 0.0
    if history_storage == "disk":
        history_mem_mb = 0.0  # measurement payload is mapped; OS page cache is separate
        history_disk_mb = 2 * history_size_mb  # rank-local and root gathered scratch histories
        chunk_mb = min(
            history_size_mb,
            max(HISTORY_CHUNK_BYTES, n_components * int(cfg["n_sensors"]) * 8) / 1024**2,
        )
        transfer_mem_mb = 2 * chunk_mb  # device ring and temporary host copy
        collection_mem_mb = 2 * chunk_mb  # bounded send and receive buffers
    else:
        history_mem_mb = history_size_mb
        transfer_mem_mb = min(history_mem_mb, 64.0)
        collection_mem_mb = 2 * history_mem_mb  # component splitting and root gathering
    total_mem_est_mb += (
        history_mem_mb
        + transfer_mem_mb
        + collection_mem_mb
        + solver_overhead_mb
        + 2 * timestamp_mem_mb
    )

    estimates = {
        "dimension": dim,
        "mesh_frequency": layout.mesh_frequency,
        "h_x": layout.h_x,
        "h_y_per_region": layout.h_y_per_region,
        "h_min": layout.h_min,
        "nx": layout.nx,
        "ny_per_region": layout.ny_per_region,
        "total_elements": layout.total_elements,
        "ndofs_est": ndofs_est,
        "field_dofs_est": field_dofs,
        "sensor_components_est": n_components,
        "engine_est": engine_est,
        "integrator": integrator,
        "quadrature": quadrature,
        "step_bound": step_bound,
        "precision": effective_precision,
        "duration": layout.duration,
        "duration_basis": duration_basis,
        "warnings": warnings,
        "dt_requested": requested_dt,
        "dt_element_limit": element_dt_limit,
        "dt_stability_status": dt_status,
        "dt_est": dt_val,
        "nsteps_est": nsteps_est,
        "sample_stride_est": stride,
        "vec_mem_mb": vec_mem_mb,
        "mat_mem_mb": mat_mem_mb,
        "total_mem_est_mb": total_mem_est_mb,
        "n_samples_est": n_samples,
        "history_mem_mb": history_mem_mb,
        "history_size_mb": history_size_mb,
        "history_storage": history_storage,
        "history_disk_mb": history_disk_mb,
        "archive_payload_mb": history_size_mb + timestamp_mem_mb,
        "timestamp_mem_mb": timestamp_mem_mb,
        "transfer_mem_mb": transfer_mem_mb,
        "collection_mem_mb": collection_mem_mb,
        "solver_overhead_mb": solver_overhead_mb,
    }
    if dim == 3:
        estimates["nz"] = layout.nz
        estimates["h_z"] = layout.h_z
        estimates["plate_width"] = layout.plate_width

    if rank == 0:
        mem_str = (
            f"{total_mem_est_mb / 1024:.2f} GB"
            if total_mem_est_mb >= 1024
            else f"{total_mem_est_mb:.1f} MB"
        )
        source_type = str(cfg.get("source_type") or "ricker")
        if stype == "implicit":
            imp_solver_req = (
                str(cfg.get("implicit_solver", "auto")).strip().lower().replace("-", "_")
            )
            if imp_solver_req in ("pcg", "minres", "gmres", "iterative"):
                lin_tag = imp_solver_req.upper() if imp_solver_req != "iterative" else "iterative"
            elif dim == 3 and imp_solver_req != "direct" and ndofs_est > 50_000:
                lin_tag = "iterative"
            elif dim == 3 and imp_solver_req != "direct":
                lin_tag = "adaptive"
            else:
                lin_tag = "SuperLU"
            if cfg.get("rho_inf") is not None:
                engine_desc = (
                    f"scipy (Generalized-α ρ∞={float(cfg['rho_inf']):g}, {lin_tag}, double)"
                )
            else:
                engine_desc = f"scipy (Newmark-β {lin_tag}, double)"
        elif engine_est == "matrix_free":
            engine_desc = (
                f"matrix_free ({integrator}, {step_bound}, {effective_precision}; "
                "zero assembled matrices)"
            )
        elif requested_engine == "auto" and requested_device == "auto" and mf_eligible:
            engine_desc = (
                f"csr ({integrator}, {step_bound}, {effective_precision}; "
                "auto uses matrix_free on CUDA)"
            )
        else:
            engine_desc = f"{engine_est} ({integrator}, {step_bound}, {effective_precision})"
        mem_label = (
            "Estimated RAM/VRAM:   " if engine_est == "matrix_free" else "Estimated memory RAM: "
        )
        mem_note = (
            "Estimate covers matrix-free state buffers, histories, timestamps, and workspace."
            if engine_est == "matrix_free"
            else "RAM includes history buffers, timestamps and workspace; factorization fill may exceed it."
        )
        if dim == 3:
            assert layout.h_z is not None
            elem_size_line = (
                f"Element sizes:         dx = {fmt_length(layout.h_x)}, "
                f"dy by region = {', '.join(fmt_length(h) for h in layout.h_y_per_region)}, "
                f"dz = {fmt_length(float(layout.h_z))}"
            )
            grid_res_line = (
                f"Grid resolution:       {layout.nx} × {layout.ny} × {layout.nz} Q{degree} hex elements "
                f"({layout.total_elements:,} total; user-supplied)"
            )
        else:
            elem_size_line = (
                f"Element sizes:         dx = {fmt_length(layout.h_x)}, "
                f"dy by region = {', '.join(fmt_length(h) for h in layout.h_y_per_region)}"
            )
            grid_res_line = (
                f"Grid resolution:       {layout.nx} × {layout.ny} Q{degree} elements "
                f"({layout.nx * layout.ny:,} total; user-supplied)"
            )
        lines = [
            f"PREFLIGHT NUMERICAL ESTIMATE ({stype.upper()}{', 3D' if dim == 3 else ''})",
            f"Engine / integrator:   {engine_desc}",
            f"Excitation:            {describe_source(source_type, cfg.get('n_cycles'))}, "
            f"f₀ = {fmt_frequency(float(cfg['f_center']))}",
            f"Analysis max frequency: {fmt_frequency(layout.mesh_frequency)}",
            elem_size_line,
            grid_res_line,
            f"Estimated global DOFs: {ndofs_est:,}",
            f"Simulation duration:   {fmt_time(layout.duration)}",
            f"Duration basis:        {duration_basis}",
            f"Time step:             ~{fmt_time(dt_val)} ({dt_note})",
            f"Estimated step count:  ~{nsteps_est:,} steps",
            f"{mem_label} ~{mem_str} (single state vector: {vec_mem_mb:.1f} MB)",
            f"Recorded histories:   ~{history_size_mb:.1f} MB ({n_samples:,} samples, {history_storage})",
            mem_note,
        ]
        if history_storage == "disk":
            lines.extend(
                [
                    f"History scratch disk: ~{history_disk_mb:.1f} MB, plus the output archive.",
                    "Disk histories bound measurement buffers; OS page cache and FFT RAM are excluded.",
                ]
            )
        if stype == "explicit":
            if engine_est == "matrix_free" and step_bound == "certified":
                lines.append(
                    "Explicit Δt is finalized from the certified matrix-free spectral bound "
                    "(typically larger than Gershgorin)."
                )
            elif engine_est == "matrix_free":
                lines.append("Explicit Δt is finalized from the matrix-free operator bound.")
            else:
                lines.append("Explicit Δt is finalized from the assembled operator bound.")
        if _free_isotropic_plate(summary) is None and summary["structure_mode"] != "halfspace":
            lines.append(
                "Validate mesh convergence and arrival coverage for the guided modes of interest."
            )
        lines.insert(1, "─" * max(len(line) for line in lines))
        log(format_banner_box(lines, min_width=64))
        for message in warnings:
            warn(message)
    return estimates
