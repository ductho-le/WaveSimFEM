"""Multi-GPU CUDA-aware MPI 3D Cartesian slab/pencil domain-decomposition engine (Q1-Q5).

Decomposes a global structured 3D collocated GLL grid ``(nx, nz)`` across a 1D
or 2D Cartesian process grid ``(Px, Pz)`` with ``P = Px * Pz`` ranks:
  - Strictly ``O(N_global / P)`` memory per rank (no global 3D arrays allocated)
  - Exact shared-seam global collocated GLL mass weights ``wx``, ``wz`` and
    exact 2-pass dimension-split additive residual halo exchange (``x`` then
    ``z``), automatically summing all 4-way corner edge lines to machine
    precision without explicit diagonal corner messages
  - Full support for periodic ``x``/``z`` ring halos, coupled fluid-solid
    interfaces, 21-component anisotropic & viscoelastic solids, 6-face solid
    Dirichlet & fluid radiation BCs, 3D ALID sponges, ``rk4`` & Proposition 2
    ``rkl2_split``, CPU & 8-color CUDA execution
  - Transparent support for both real ``mpi4py`` (with automatic CUDA-aware
    detection and safe host-staging fallback) and an in-process deterministic
    :class:`LocalMPIComm` for live multi-rank parity testing on single-GPU nodes
  - Native ParaView Parallel RectilinearGrid (``.pvtr`` + per-rank ``.vtr`` +
    ``.pvd``) wavefield exporter.

This module is a backward-compatible facade re-exporting decomposed components
from :mod:`wavesimfem.matrix_free._mpi` alongside the top-level MPI entry points.
"""

from __future__ import annotations

import contextlib
import math
import sys
import threading
import time as pytime
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import numpy as np

from wavesimfem._publishing import (
    MatrixFreeAcousticResult,
    MatrixFreeSolveResult,
    package_solve_result,
)
from wavesimfem.config import (
    normalize_cuda_aware_mpi,
    normalize_mpi_grid,
    normalize_subcycling,
    parse_and_resolve_config,
)
from wavesimfem.device import (
    CPU_DEVICE,
    DeviceInfo,
    ensure_cuda_dll_directories,
    is_cupy_available,
    select_device,
)
from wavesimfem.errors import (
    ConfigError,
    MPIError,
    NonFiniteStateError,
    StabilityBoundError,
)
from wavesimfem.materials import (
    compute_mesh_layout,
    sampled_time_grid,
    structure_from_config,
)
from wavesimfem.matrix_free._mpi.comm import (
    _MISSING as _MISSING,
)
from wavesimfem.matrix_free._mpi.comm import (
    _TAG_XM as _TAG_XM,
)
from wavesimfem.matrix_free._mpi.comm import (
    _TAG_XP as _TAG_XP,
)
from wavesimfem.matrix_free._mpi.comm import (
    _TAG_ZM as _TAG_ZM,
)
from wavesimfem.matrix_free._mpi.comm import (
    _TAG_ZP as _TAG_ZP,
)
from wavesimfem.matrix_free._mpi.comm import (
    LocalMPIComm as LocalMPIComm,
)
from wavesimfem.matrix_free._mpi.comm import (
    _detect_local_rank as _detect_local_rank,
)
from wavesimfem.matrix_free._mpi.comm import (
    _LocalMPIAbortedError as _LocalMPIAbortedError,
)
from wavesimfem.matrix_free._mpi.comm import (
    _LocalMPIFabric as _LocalMPIFabric,
)
from wavesimfem.matrix_free._mpi.comm import (
    _LocalRequest as _LocalRequest,
)
from wavesimfem.matrix_free._mpi.comm import (
    _MPI4PyWrapper as _MPI4PyWrapper,
)
from wavesimfem.matrix_free._mpi.comm import (
    _probe_cuda_aware_mpi as _probe_cuda_aware_mpi,
)
from wavesimfem.matrix_free._mpi.comm import (
    _resolve_cuda_aware as _resolve_cuda_aware,
)
from wavesimfem.matrix_free._mpi.comm import (
    _wrap_comm as _wrap_comm,
)
from wavesimfem.matrix_free._mpi.decomp import (
    CartesianDecomp3D as CartesianDecomp3D,
)
from wavesimfem.matrix_free._mpi.decomp import (
    LocalSubmodelBundle3D as LocalSubmodelBundle3D,
)
from wavesimfem.matrix_free._mpi.decomp import (
    _choose_mpi_grid as _choose_mpi_grid,
)
from wavesimfem.matrix_free._mpi.decomp import (
    _split_range as _split_range,
)
from wavesimfem.matrix_free._mpi.decomp import (
    build_local_submodel_3d as build_local_submodel_3d,
)
from wavesimfem.matrix_free._mpi.executor import (
    MPIMatrixFreeExecutor3D as MPIMatrixFreeExecutor3D,
)
from wavesimfem.matrix_free._mpi.halo import (
    _halo_exchange_add_gpu as _halo_exchange_add_gpu,
)
from wavesimfem.matrix_free._mpi.halo import (
    _halo_exchange_add_host as _halo_exchange_add_host,
)
from wavesimfem.matrix_free._mpi.vtk import (
    ParallelStructuredVTKWriter as ParallelStructuredVTKWriter,
)
from wavesimfem.matrix_free.bounds_3d import (
    matrix_free_certified_bounds_3d,
    matrix_free_gershgorin_bounds_3d,
)
from wavesimfem.matrix_free.model import _normalize_precision
from wavesimfem.numerics import (
    RK4_STABILITY_RADIUS,
    coupled_spectral_radius,
    normalize_step_bound,
    rkl2_stage_count,
    strang_split_dt_limit,
)
from wavesimfem.reporting import log, logger
from wavesimfem.storage import HistoryStore, all_finite_history
from wavesimfem.units import fmt_time

__all__ = [
    "CartesianDecomp3D",
    "LocalMPIComm",
    "MPIMatrixFreeExecutor3D",
    "ParallelStructuredVTKWriter",
    "build_local_submodel_3d",
    "run_local_mpi_3d",
    "solve_matrix_free_mpi_3d",
]


# ---------------------------------------------------------------------------
# High-Level MPI Entry Points
# ---------------------------------------------------------------------------
def solve_matrix_free_mpi_3d(
    cfg: Mapping[str, Any],
    *,
    comm: Any | None = None,
    mpi_grid: str | tuple[int, int] | list[int] | None = None,
    cuda_aware: str | bool | None = None,
    device: DeviceInfo | str | None = None,
    history_store: HistoryStore | None = None,
    quiet: bool = False,
    vtk_writer: ParallelStructuredVTKWriter | None = None,
) -> MatrixFreeSolveResult | MatrixFreeAcousticResult:
    """Solve a structured 3D model across ``P = Px * Pz`` MPI ranks (CPU or multi-GPU)."""
    cfg_dict = (
        dict(cfg) if "_config_source" in cfg else parse_and_resolve_config(custom_cfg=dict(cfg))
    )
    if (
        int(cfg_dict.get("dimension", 2)) != 3
        or cfg_dict.get("mesh_source", "layered") != "layered"
    ):
        raise ConfigError("MPI 3D engine supports structured 3D layered meshes only")
    stype = str(cfg_dict.get("solver_type", "explicit")).lower().strip()
    if stype != "explicit":
        raise ConfigError(f"MPI 3D engine supports solver.type='explicit' only, got {stype!r}")
    req_engine = str(cfg_dict.get("engine", "auto")).lower().strip()
    if req_engine not in ("auto", "matrix_free"):
        raise ConfigError(
            f"MPI 3D engine supports engine='matrix_free' (or 'auto') only, got {req_engine!r}"
        )
    integrator = str(cfg_dict.get("integrator", "rk4")).lower().strip().replace("-", "_")
    if integrator not in ("rk4", "rkl2_split"):
        raise ConfigError(f"MPI 3D engine supports 'rk4' or 'rkl2_split', got {integrator!r}")
    if normalize_subcycling(cfg_dict.get("subcycling", "off")) != "off":
        raise ConfigError(
            "solver.subcycling is not supported with 3D MPI execution (--mpi); "
            "set solver.subcycling='off'."
        )
    grid_opt = normalize_mpi_grid(
        cfg_dict.get("mpi_grid", "auto") if mpi_grid is None else mpi_grid
    )
    raw_ca = cfg_dict.get("cuda_aware_mpi", "auto") if cuda_aware is None else cuda_aware
    try:
        ca_opt = normalize_cuda_aware_mpi(raw_ca)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    wcomm = _wrap_comm(comm, cuda_aware=ca_opt)
    rank = wcomm.Get_rank()
    size = wcomm.Get_size()

    summary = structure_from_config(cfg_dict)
    has_poro = bool(summary.get("has_poroelastic", False))
    if has_poro:
        if integrator == "rkl2_split":
            raise ConfigError(
                "MPI 3D poroelastic solver uses coupled leapfrog-Crank-Nicolson and does not "
                "support integrator='rkl2_split'; omit solver.integrator or use the default."
            )
        if vtk_writer is not None or bool(
            cfg_dict.get("write_vtk", False) or cfg_dict.get("write_vtx", False)
        ):
            raise ConfigError(
                "3D MPI VTK export (write_vtk / ParallelStructuredVTKWriter) is not supported "
                "for poroelastic models; disable write_vtk under --mpi or run single-rank."
            )
    layout = compute_mesh_layout(cfg_dict, summary)
    has_solid = any(not r.get("is_acoustic", False) for r in summary["all_regions"])
    has_acoustic = bool(summary.get("has_acoustic", False))
    sbcs = cfg_dict.get("solid_boundaries") or {}
    abcs = cfg_dict.get("acoustic_boundaries") or {}
    pbcs = cfg_dict.get("pore_boundaries") or {}
    periodic_x = (
        (has_solid and sbcs.get("left") == "periodic")
        or (has_acoustic and abcs.get("left") == "periodic")
        or (has_poro and pbcs.get("left") == "periodic")
    )
    periodic_z = (
        (has_solid and sbcs.get("back") == "periodic")
        or (has_acoustic and abcs.get("back") == "periodic")
        or (has_poro and pbcs.get("back") == "periodic")
    )
    if periodic_x and (int(layout.nx) < 2 or int(layout.nx) % 2 != 0):
        raise ConfigError(
            f"Periodic x-axis requires an even element count mesh.nx >= 2 (got {int(layout.nx)})"
        )
    if periodic_z and (int(layout.nz) < 2 or int(layout.nz) % 2 != 0):
        raise ConfigError(
            f"Periodic z-axis requires an even element count mesh.nz >= 2 (got {int(layout.nz)})"
        )
    decomp = CartesianDecomp3D.build(
        rank,
        size,
        int(layout.nx),
        int(layout.nz),
        int(cfg_dict["degree"]),
        periodic_x=periodic_x,
        periodic_z=periodic_z,
        mpi_grid=grid_opt,
    )

    t_setup = pytime.perf_counter()
    try:
        if isinstance(device, DeviceInfo):
            dev = device
        else:
            req = str(cfg_dict.get("device", "auto") if device is None else device)
            if req == "cpu":
                dev = CPU_DEVICE
            elif req in ("auto", "cuda"):
                local_rank = _detect_local_rank(wcomm)
                n_gpus = 0
                try:
                    ensure_cuda_dll_directories()
                    import cupy as cp

                    n_gpus = int(cp.cuda.runtime.getDeviceCount())
                except (ImportError, RuntimeError, OSError) as exc:
                    logger.debug(
                        "CUDA device count probe unavailable in MPI rank %d: %s", rank, exc
                    )
                    n_gpus = 0
                if n_gpus > 0:
                    gid = local_rank % n_gpus
                    dev = select_device(
                        f"cuda:{gid}", log_func=None if (quiet or rank != 0) else log
                    )
                else:
                    dev = select_device(req, log_func=None if (quiet or rank != 0) else log)
            else:
                dev = select_device(req, log_func=None if (quiet or rank != 0) else log)

        if summary.get("has_poroelastic", False):
            from wavesimfem._poro.mpi_3d import solve_poro_mpi_3d

            fallbacks_p: list[str] = []
            ca_p = bool(getattr(wcomm, "cuda_aware", False) and dev.is_gpu)
            ca_auto = ca_opt == "auto"
            if ca_p and ca_auto:
                dev_id = int(dev.device.split(":", 1)[1]) if ":" in dev.device else 0
                ca_p = _probe_cuda_aware_mpi(wcomm, dev_id, fallbacks=fallbacks_p)
            return solve_poro_mpi_3d(
                cfg_dict,
                summary,
                decomp,
                wcomm,
                dev=dev,
                cuda_aware=ca_p,
                fallbacks=fallbacks_p,
                history_store=history_store,
                quiet=quiet,
            )

        bundle = build_local_submodel_3d(cfg_dict, decomp, wcomm, summary)
        m = bundle.model
        step_bound = normalize_step_bound(cfg_dict.get("step_bound", "gershgorin"))
        precision = _normalize_precision(str(cfg_dict.get("precision", "double")))
        record_energy = bool(cfg_dict.get("record_energy", True))

        loc_bounds = (
            matrix_free_certified_bounds_3d(m)
            if step_bound == "certified"
            else matrix_free_gershgorin_bounds_3d(m)
        )
        # Exact global max spectral bounds across ranks so dt_limit & RKL2 match 1-rank bit-for-bit
        bk_glob = wcomm.allreduce_max(loc_bounds["stiffness"])
        bd_glob = wcomm.allreduce_max(loc_bounds["damping"])
        bds_glob = wcomm.allreduce_max(loc_bounds["damping_solid"])
        bdf_glob = wcomm.allreduce_max(loc_bounds["damping_fluid"])
        bc_glob = wcomm.allreduce_max(loc_bounds["coupling"]) if m.field_layout else 0.0
        dt_limit = (
            strang_split_dt_limit(bk_glob, bc_glob)
            if integrator == "rkl2_split"
            else RK4_STABILITY_RADIUS / coupled_spectral_radius(bk_glob, bd_glob, bc_glob)
        )

        raw_dt = cfg_dict.get("dt")
        if raw_dt is not None:
            requested_dt = float(raw_dt)
        else:
            cfl = float(cfg_dict["CFL"])
            if not math.isfinite(cfl) or cfl <= 0.0:
                raise ConfigError(
                    f"solver.CFL must be finite and positive, got {cfg_dict['CFL']!r}"
                )
            requested_dt = cfl * dt_limit
        if not math.isfinite(requested_dt) or requested_dt <= 0.0:
            raise ConfigError(f"Requested dt must be finite and positive, got {requested_dt!r}")
        if requested_dt > dt_limit * (1.0 + 1e-12):
            raise StabilityBoundError(
                f"Requested dt={requested_dt:g} exceeds 3D MPI stability limit {dt_limit:g}"
            )
        dt_val, n_steps, stride = sampled_time_grid(cfg_dict, layout, requested_dt)
        s_solid = (
            rkl2_stage_count(dt_val, bds_glob)
            if (integrator == "rkl2_split" and m.solid_has_damping)
            else 0
        )
        s_fluid = (
            rkl2_stage_count(dt_val, bdf_glob)
            if (integrator == "rkl2_split" and m.fluid_has_damping)
            else 0
        )

        fallbacks: list[str] = []
        ca_active = bool(getattr(wcomm, "cuda_aware", False) and dev.is_gpu)
        ca_is_auto = ca_opt == "auto"
        if ca_active and ca_is_auto:
            dev_id = int(dev.device.split(":", 1)[1]) if ":" in dev.device else 0
            ca_active = _probe_cuda_aware_mpi(wcomm, dev_id, fallbacks=fallbacks)
            if not ca_active and not fallbacks:
                fallbacks.append(
                    "CUDA-aware MPI probe failed; falling back to host-staged GPU halo exchanges."
                )
        executor = MPIMatrixFreeExecutor3D(
            bundle, wcomm, device=dev, precision=precision, cuda_aware=ca_active
        )
        setup_seconds = pytime.perf_counter() - t_setup

        if rank == 0 and not quiet:
            log(
                f"  3D MPI Matrix-Free ({decomp.px}x{decomp.pz} = {size} ranks, Q{m.degree}, "
                f"{'CUDA-aware' if ca_active else 'staged'}): {bundle.ndofs_global:,} global DOFs, "
                f"dt={fmt_time(dt_val)}, {n_steps} steps on {dev.summary()}"
            )

        save_every = max(1, n_steps // int(cfg_dict["target_snapshots"]))
        want_vtk = bool(cfg_dict.get("write_vtk", False) or cfg_dict.get("write_vtx", False))
        with contextlib.ExitStack() as stack:
            active_vtk = vtk_writer
            if active_vtk is None and want_vtk:
                out_dir = cfg_dict.get("output_dir") or "results_wavesim_mpi_3d"
                active_vtk = stack.enter_context(
                    ParallelStructuredVTKWriter(out_dir, bundle, wcomm)
                )
            times, histories, fluid_energy, loop_seconds = executor.run(
                dt_val,
                n_steps,
                stride,
                integrator=integrator,
                record_energy=record_energy,
                history_store=history_store if rank == 0 else None,
                vtk_writer=active_vtk,
                save_every=save_every,
                s_solid=s_solid,
                s_fluid=s_fluid,
            )

        local_finite = (
            1.0
            if (all(all_finite_history(h) for h in histories) and np.isfinite(fluid_energy).all())
            else 0.0
        )
        if not bool(wcomm.bcast(wcomm.allreduce_min(local_finite) >= 1.0, root=0)):
            raise NonFiniteStateError("Non-finite histories in 3D MPI matrix-free simulation")
    except BaseException as exc:
        if (
            isinstance(wcomm, _MPI4PyWrapper)
            and size > 1
            and not isinstance(exc, (ConfigError, StabilityBoundError, NonFiniteStateError))
        ):
            sys.stderr.write(
                f"[MPI rank {rank}/{size}] Unhandled {type(exc).__name__}: {exc}; "
                "aborting MPI communicator to prevent collective deadlock.\n"
            )
            sys.stderr.flush()
            wcomm.Abort(1)
        raise

    runtime: dict[str, Any] = {
        "integrator": "RKL2-split" if integrator == "rkl2_split" else "RK4",
        "engine": executor.engine_name,
        "device": dev.device,
        "precision": executor.dtype.name,
        "quadrature": "gll",
        "step_bound": step_bound,
        "mpi_ranks": size,
        "mpi_grid": [decomp.px, decomp.pz],
        "cuda_aware_mpi": ca_active,
        "fallbacks": list(fallbacks),
        "stiffness_bound": bk_glob,
        "damping_bound": bd_glob,
        "dt_limit": dt_limit,
        "sample_stride": stride,
    }
    if integrator == "rkl2_split":
        runtime["rkl2_stages_solid"] = int(s_solid)
        runtime["rkl2_stages_fluid"] = int(s_fluid)

    # Restore global sensor arrays & global DOF counts on model for clean result packaging
    m.sensor_coords = bundle.global_sensor_coords
    m.sensor_x = (
        bundle.global_sensor_coords[:, 0].copy() if bundle.n_sensors_global > 0 else np.empty(0)
    )
    m.n_solid_dofs = bundle.n_solid_dofs_global
    m.n_fluid_dofs = bundle.n_fluid_dofs_global
    res = package_solve_result(
        m,
        times=times,
        histories=histories,
        dt=dt_val,
        n_steps=n_steps,
        setup_seconds=setup_seconds,
        loop_seconds=loop_seconds,
        runtime=runtime,
        fluid_energy=fluid_energy,
        coupling_bound=bc_glob if m.field_layout else None,
    )
    if rank == 0:
        res_any: Any = res
        res_any._mpi_model_meta = SimpleNamespace(
            cfg=cfg_dict,
            summary=summary,
            layout=layout,
            dim=3,
            is_unstructured=False,
            field_layout=m.field_layout,
            observable=m.observable,
            sensor_region=m.sensor_region,
            sensor_x=m.sensor_x,
            sensor_y=m.sensor_y,
            sensor_z=m.sensor_z,
            sensor_coords=m.sensor_coords,
            sensor_grid_shape=m.sensor_grid_shape,
            load_y=m.load_y,
            ndofs_global=bundle.ndofs_global,
            n_solid_dofs=bundle.n_solid_dofs_global,
            n_fluid_dofs=bundle.n_fluid_dofs_global,
        )
    return res


def run_local_mpi_3d(
    cfg: Mapping[str, Any],
    *,
    mpi_grid: tuple[int, int] = (2, 1),
    device: DeviceInfo | str | None = None,
    history_store: HistoryStore | None = None,
    quiet: bool = True,
) -> MatrixFreeSolveResult | MatrixFreeAcousticResult:
    """Execute a genuine multi-rank 3D MPI solve in-process via :class:`LocalMPIComm` threads."""
    if any(isinstance(v, (bool, np.bool_)) for v in mpi_grid):
        raise MPIError(f"mpi_grid dimensions must be integers >= 1, got {mpi_grid!r}")
    px, pz = int(mpi_grid[0]), int(mpi_grid[1])
    if px < 1 or pz < 1:
        raise MPIError(f"mpi_grid dimensions must be >= 1, got ({px}, {pz})")
    # Warm CuPy availability once on the main thread before spawning worker threads:
    # upstream cupy.cuda.is_available() has a non-thread-safe check-then-set race on first init.
    if not isinstance(device, DeviceInfo):
        req_dev = (
            str(device)
            if device is not None
            else str(
                cfg.get("device")
                or (
                    cfg.get("solver", {}).get("device")
                    if isinstance(cfg.get("solver"), Mapping)
                    else None
                )
                or "auto"
            )
        )
        if req_dev.strip().lower() != "cpu":
            is_cupy_available()
    size = px * pz
    comms = LocalMPIComm.create_group(size)
    results: list[MatrixFreeSolveResult | MatrixFreeAcousticResult | None] = [None] * size
    errors: list[BaseException | None] = [None] * size

    def _worker(r: int) -> None:
        try:
            results[r] = solve_matrix_free_mpi_3d(
                cfg,
                comm=comms[r],
                mpi_grid=(px, pz),
                device=device,
                history_store=history_store if r == 0 else None,
                quiet=quiet or (r != 0),
            )
        except BaseException as exc:  # noqa: BLE001  # pragma: no cover - capture worker fault, abort peers, rethrow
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
    if results[0] is None:
        raise MPIError("Local MPI rank 0 completed without producing a result")
    return results[0]
