"""Shared simulation result containers and atomic archive publishing.

Used uniformly across the matrix-free explicit engine, pure-SciPy/CuPy sparse
CSR engine, and pure-SciPy consistent-mass implicit Newmark-beta solver so
every solver emits identical ``sensor_data.npz`` schemas, provenance metadata,
and optional quick-overview plots.

Heavy plotting dependencies (``matplotlib``) are imported lazily only when
``quick_plot`` and ``run_postprocess`` are both enabled.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import platform
import tempfile
import time as pytime
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from wavesimfem.config import dump_config, source_amplitude_units
from wavesimfem.reporting import log, warn
from wavesimfem.storage import _output_mode, atomic_output

if TYPE_CHECKING:
    from wavesimfem.matrix_free.model import StructuredWaveModel

PACKAGE_DIR = Path(__file__).resolve().parent
DAMPING_LIMITED_RATIO = 2.0
ELASTIC_ARCHIVE_SCHEMA_VERSION = 1

OBSERVABLE_HISTORY_KEYS: dict[str, tuple[str, ...]] = {
    "pressure": ("sensor_data_pressure",),
    "displacement": ("sensor_data_x", "sensor_data_y"),
    "velocity": ("sensor_data_vx", "sensor_data_vy"),
    "particle_velocity": ("sensor_data_vx", "sensor_data_vy"),
    "darcy_velocity": ("sensor_data_qx", "sensor_data_qy"),
}

OBSERVABLE_HISTORY_KEYS_3D: dict[str, tuple[str, ...]] = {
    "pressure": ("sensor_data_pressure",),
    "displacement": ("sensor_data_x", "sensor_data_y", "sensor_data_z"),
    "velocity": ("sensor_data_vx", "sensor_data_vy", "sensor_data_vz"),
    "particle_velocity": ("sensor_data_vx", "sensor_data_vy", "sensor_data_vz"),
    "darcy_velocity": ("sensor_data_qx", "sensor_data_qy", "sensor_data_qz"),
}


def observable_history_keys(observable: str, dim: int = 2) -> tuple[str, ...]:
    """Return archive history key tuple for ``observable`` in ``dim`` dimensions."""
    table = OBSERVABLE_HISTORY_KEYS_3D if int(dim) == 3 else OBSERVABLE_HISTORY_KEYS
    return table[observable]


__all__ = [
    "DAMPING_LIMITED_RATIO",
    "ELASTIC_ARCHIVE_SCHEMA_VERSION",
    "OBSERVABLE_HISTORY_KEYS",
    "OBSERVABLE_HISTORY_KEYS_3D",
    "PACKAGE_DIR",
    "MatrixFreeAcousticResult",
    "MatrixFreeSolveResult",
    "archive_fields",
    "observable_history_keys",
    "package_solve_result",
    "publish_archive",
    "publish_simulation_result",
    "runtime_record",
]


@dataclass
class MatrixFreeSolveResult:
    """Result container for pure-solid (elastic / viscoelastic) simulations."""

    times: np.ndarray
    sensor_data_x: np.ndarray
    sensor_data_y: np.ndarray
    dt: float
    n_steps: int
    setup_seconds: float
    loop_seconds: float
    runtime: dict[str, Any] = field(default_factory=dict)
    sensor_data_z: np.ndarray | None = None

    @property
    def sample_stride(self) -> int:
        return int(self.runtime.get("sample_stride", 1))


@dataclass
class MatrixFreeAcousticResult:
    """Result container for coupled fluid-solid and field-aware acoustic simulations."""

    times: np.ndarray
    histories: dict[str, np.ndarray]
    dt: float
    n_steps: int
    setup_seconds: float
    loop_seconds: float
    runtime: dict[str, Any] = field(default_factory=dict)
    fluid_energy: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))

    @property
    def sample_stride(self) -> int:
        return int(self.runtime.get("sample_stride", 1))


def package_solve_result(
    model: Any,
    *,
    times: np.ndarray,
    histories: list[np.ndarray],
    dt: float,
    n_steps: int,
    setup_seconds: float,
    loop_seconds: float,
    runtime: dict[str, Any],
    fluid_energy: np.ndarray | None = None,
    coupling_bound: float | None = None,
) -> MatrixFreeSolveResult | MatrixFreeAcousticResult:
    """Build a standard elastic or field-aware solve result with consistent metadata."""
    rt = dict(runtime)
    dim = int(getattr(model, "dim", model.cfg.get("dimension", 2)))
    if not model.field_layout:
        return MatrixFreeSolveResult(
            times=times,
            sensor_data_x=histories[0],
            sensor_data_y=histories[1],
            sensor_data_z=histories[2] if dim == 3 and len(histories) >= 3 else None,
            dt=dt,
            n_steps=n_steps,
            setup_seconds=setup_seconds,
            loop_seconds=loop_seconds,
            runtime=rt,
        )
    keys = observable_history_keys(model.observable, dim)
    if coupling_bound is not None:
        rt["coupling_bound"] = float(coupling_bound)
    rt.update(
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
        histories=dict(zip(keys, histories, strict=True)),
        dt=dt,
        n_steps=n_steps,
        setup_seconds=setup_seconds,
        loop_seconds=loop_seconds,
        runtime=rt,
        fluid_energy=fluid_energy if fluid_energy is not None else np.empty((0, 2)),
    )


def _material_fields(region: Mapping[str, Any]) -> dict[str, Any]:
    model = region["material_model"]
    if model == "isotropic":
        return {"E": region["E"], "nu": region["nu"]}
    if model == "fluid":
        return {"c_fluid": region["c_fluid"], "K": region["K"]}
    if model == "poroelastic":
        out: dict[str, Any] = {
            "phi": region["phi"],
            "alpha": region["alpha"],
            "rho_s": region["rho_s"],
            "rho_f": region["rho_f"],
            "Kf": region["Kf"],
            "Rf": region["Rf"],
            "C_ij": region["C_mat"],
        }
        if region.get("Cv_mat") is not None:
            out["Cv_ij"] = region["Cv_mat"]
        return out
    fields: dict[str, Any] = {"C_ij": region["C_mat"]}
    if model == "viscoelastic":
        fields["Cv_ij"] = region["Cv_mat"]
    return fields


def archive_fields(model: Any) -> dict[str, Any]:
    """Build standard physical/geometry metadata fields for ``sensor_data.npz``."""
    cfg, s = model.cfg, model.summary
    dim = int(getattr(model, "dim", cfg.get("dimension", 2)))
    if getattr(model, "is_unstructured", False):
        mesh = model.mesh
        q = mesh.quality
        regions = s["all_regions"]
        fields: dict[str, Any] = {
            "geometry_mode": "unstructured",
            "mesh_source": model.spec.mesh_source,
            "mesh_cell_type": q.cell_type,
            "mesh_n_nodes": q.n_nodes,
            "mesh_n_cells": q.n_cells,
            "mesh_h_min": q.h_min,
            "mesh_h_max": q.h_max,
            "mesh_bbox": np.array(q.bbox, dtype=np.float64),
            "sensor_x": model.sensor_x,
            "sensor_y": model.sensor_y,
            "sensor_coords": model.sensor_coords,
            "sensor_layout": model.spec.sensors.layout,
            "sensor_regions": np.asarray(model.sensor_regions, dtype="U"),
            "load_y": model.load_y,
            "f_center": cfg["f_center"],
            "f_centers": np.array([cfg["f_center"]]),
            "plate_length": model.layout.plate_length,
            "has_fluid": s.get("has_fluid", False),
            "has_acoustic": s.get("has_acoustic", False),
            "has_poroelastic": s.get("has_poroelastic", False),
            "structure_mode": s["structure_mode"],
            "all_regions_names": np.array([r["name"] for r in regions], dtype="U"),
            "all_regions_models": np.array([r["material_model"] for r in regions], dtype="U"),
            "source_type": cfg["source_type"],
            "n_cycles": int(cfg.get("n_cycles") or 0),
            "config_source": str(cfg.get("_config_source", "")),
        }
        if dim == 3:
            fields["dimension"] = 3
            if hasattr(model, "sensor_z"):
                fields["sensor_z"] = model.sensor_z
            if model.spec.sensors.grid_shape is not None:
                fields["sensor_grid_shape"] = np.array(
                    model.spec.sensors.grid_shape, dtype=np.int64
                )
            if model.spec.sensors.phi is not None:
                fields["sensor_phi"] = model.spec.sensors.phi
        if model.spec.sensors.angles is not None:
            fields["sensor_angles"] = model.spec.sensors.angles
        if model.spec.sensors.radius is not None:
            fields["sensor_radius"] = float(model.spec.sensors.radius)
        if model.spec.sensors.center is not None:
            fields["sensor_center"] = np.array(model.spec.sensors.center, dtype=np.float64)
        return fields
    plate, regions = s["plate_layers"], s["all_regions"]
    mode = s["structure_mode"]
    top = plate[-1] if plate else s["bottom_halfspace"]
    n_plate = len(plate)
    if dim == 3:
        if hasattr(model, "sensor_coords"):
            sensor_coords = np.asarray(model.sensor_coords, dtype=np.float64)
            sensor_z_val = getattr(model, "sensor_z", sensor_coords[:, 2])
        else:
            sz = float(getattr(model, "sensor_z", cfg.get("sensor_z") or 0.0))
            sensor_coords = np.column_stack(
                [
                    model.sensor_x,
                    np.full_like(model.sensor_x, model.sensor_y),
                    np.full_like(model.sensor_x, sz),
                ]
            )
            sensor_z_val = sz
    else:
        sensor_coords = np.column_stack(
            [model.sensor_x, np.full_like(model.sensor_x, model.sensor_y)]
        )
        sensor_z_val = None
    fields = {
        "sensor_x": model.sensor_x,
        "sensor_y": model.sensor_y,
        "sensor_coords": sensor_coords,
        "load_y": model.load_y,
        "f_center": cfg["f_center"],
        "f_centers": np.array([cfg["f_center"]]),
        "plate_length": model.layout.plate_length,
        "plate_thickness": s["H_plate"],
        "rho": s["rho_plate_top"],
        "c_L": s["c_L_plate_top"],
        "c_T": s["c_T_plate_top"],
        "has_fluid": s["has_fluid"],
        "is_fluid_top": bool(top.get("is_fluid", False)),
        "structure_mode": mode,
        "material_model": (
            f"{mode} ({n_plate} plate layers)"
            if n_plate > 1 or mode != "1_layer"
            else plate[0]["material_model"]
        ),
        "n_layers": n_plate,
        "layers_names": np.array([r["name"] for r in plate], dtype="U"),
        "layers_thicknesses": np.array([r["thickness"] for r in plate]),
        "layers_rhos": np.array([r["rho"] for r in plate]),
        "layers_models": np.array([r["material_model"] for r in plate], dtype="U"),
        "all_regions_names": np.array([r["name"] for r in regions], dtype="U"),
        "all_regions_thicknesses": np.array([r["thickness"] for r in regions]),
        "all_regions_roles": np.array([r["role"] for r in regions], dtype="U"),
        "all_regions_models": np.array([r["material_model"] for r in regions], dtype="U"),
        "fluid_formulations": np.array(
            [r.get("fluid_formulation") or "" for r in regions], dtype="U"
        ),
        "has_acoustic": s.get("has_acoustic", False),
        "has_poroelastic": s.get("has_poroelastic", False),
        "has_legacy_fluid": s.get("has_legacy_fluid", s["has_fluid"]),
        "has_bottom_halfspace": s["has_bottom_halfspace"],
        "has_top_halfspace": s["has_top_halfspace"],
        "y_min": s["y_min"],
        "y_max": s["y_max"],
        "source_x": cfg["source_x"],
        "sensor_offset": cfg["sensor_offset"],
        "sensor_pitch": cfg["sensor_pitch"],
        "source_type": cfg["source_type"],
        "n_cycles": int(cfg.get("n_cycles") or 0),
        "disp_f_min": cfg["disp_f_min"],
        "disp_f_max": cfg["disp_f_max"],
        "disp_k_min": cfg["disp_k_min"],
        "disp_k_max": cfg["disp_k_max"],
        "config_source": str(cfg.get("_config_source", "")),
    }
    if fields["c_T"] is None:
        del fields["c_T"]
    if s.get("c_fluid_min") is not None:
        fields["c_fluid"] = s["c_fluid_min"]
    if n_plate == 1:
        fields.update(_material_fields(plate[0]))
    elif mode == "halfspace":
        hs = s["bottom_halfspace"]
        if hs.get("c_R") is not None:
            fields["c_R"] = hs["c_R"]
        fields.update(_material_fields(hs))
        fields.update(
            total_depth=s["H_domain"],
            halfspace_depth=s["H_domain"] - hs["absorb_depth"],
            absorb_depth_bottom=hs["absorb_depth"],
        )
    if dim == 3:
        fields["dimension"] = 3
        fields["sensor_z"] = sensor_z_val
        fields["nz"] = int(model.layout.nz)
        if model.layout.h_z is not None:
            fields["h_z"] = float(model.layout.h_z)
        if model.layout.plate_width is not None:
            fields["plate_width"] = float(model.layout.plate_width)
        if cfg.get("source_z") is not None:
            fields["source_z"] = float(cfg["source_z"])
        if getattr(model, "sensor_grid_shape", None) is not None:
            fields["sensor_grid_shape"] = np.array(model.sensor_grid_shape, dtype=np.int64)
    return fields


def runtime_record(
    model: StructuredWaveModel,
    result: MatrixFreeSolveResult | MatrixFreeAcousticResult,
) -> dict[str, Any]:
    """Assemble runtime provenance metadata including package source SHA-256 hashes."""
    import scipy

    from wavesimfem import __version__

    source_hashes = {
        p.relative_to(PACKAGE_DIR).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(PACKAGE_DIR.rglob("*.py"))
        if "__pycache__" not in p.parts
    }
    record: dict[str, Any] = {
        "wavesimfem": __version__,
        "dt": result.dt,
        "steps": result.n_steps,
        "duration": result.n_steps * result.dt,
        "nx": model.layout.nx,
        "ny_per_region": model.layout.ny_per_region,
        "h_x": model.layout.h_x,
        "h_y_per_region": model.layout.h_y_per_region,
        "ndofs": model.ndofs_global,
        "history_storage": model.cfg["history_storage"],
        "run_id": str(uuid.uuid4()),
        "mesh_frequency": model.layout.mesh_frequency,
        **result.runtime,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "source_sha256": source_hashes,
    }
    if int(getattr(model, "dim", model.cfg.get("dimension", 2))) == 3:
        record["dimension"] = 3
        nz = getattr(model.layout, "nz", None)
        if nz is not None:
            record["nz"] = int(nz)
        h_z = getattr(model.layout, "h_z", None)
        if h_z is not None:
            record["h_z"] = float(h_z)
    return record


def publish_archive(cfg: dict[str, Any], archive: dict[str, Any], out_dir: str) -> str:
    """Atomically write ``sensor_data.npz`` and ``simulation_config.yaml``."""
    os.makedirs(out_dir, exist_ok=True)
    saved_npz = os.path.join(out_dir, "sensor_data.npz")
    saved_cfg = os.path.join(out_dir, "simulation_config.yaml")
    with tempfile.TemporaryDirectory(prefix=".wavesim-output-", dir=out_dir) as staging:
        staged_cfg = os.path.join(staging, "simulation_config.yaml")
        staged_npz = os.path.join(staging, "sensor_data.npz")
        dump_config(cfg, staged_cfg)
        with open(staged_cfg, encoding="utf-8") as stream:
            config_text = stream.read()
        complete = {**archive, "simulation_config_yaml": config_text}
        with atomic_output(staged_npz, binary=True) as stream:
            writer = np.savez_compressed if cfg["compress_output"] else np.savez
            writer(stream, **complete)
        if os.name != "nt":
            os.chmod(staged_npz, _output_mode(Path(saved_npz)))
            os.chmod(staged_cfg, _output_mode(Path(saved_cfg)))
        os.replace(staged_npz, saved_npz)
        try:
            os.replace(staged_cfg, saved_cfg)
        except OSError as exc:
            warn(
                f"Sensor archive committed, but configuration sidecar could not be updated: {exc}. "
                "Use the archive's simulation_config_yaml for this run."
            )
        else:
            log(f"  Saved simulation configuration: {saved_cfg}")
    log(f"  Saved simulation sensor data: {saved_npz}")
    return saved_npz


def _is_uniform_increasing(axis: np.ndarray) -> bool:
    arr = np.asarray(axis, dtype=float)
    if arr.ndim != 1 or len(arr) < 2 or not np.isfinite(arr).all():
        return False
    diffs = np.diff(arr)
    return bool(np.all(diffs > 0) and np.allclose(diffs, diffs[0], rtol=1e-7, atol=0.0))


def _can_emit_quick_overview(model: Any, times: np.ndarray) -> bool:
    """Return True when ``times`` and ``model.sensor_x`` satisfy ``plot_quick_overview``."""
    return (
        not getattr(model, "is_unstructured", False)
        and _is_uniform_increasing(times)
        and _is_uniform_increasing(model.sensor_x)
    )


def _prefer_z_quick_field(y_field: np.ndarray, z_field: np.ndarray | None) -> bool:
    """Select transverse ``z`` for quick overview when ``y`` is absent or roundoff noise."""
    if z_field is None or z_field.size == 0 or y_field.size == 0:
        return False
    max_z = float(np.max(np.abs(z_field)))
    if max_z <= 0.0:
        return False
    return float(np.max(np.abs(y_field))) <= 1e-12 * max_z


def _emit_quick_overview(
    times: np.ndarray,
    sensor_x: np.ndarray,
    plot_field: np.ndarray,
    cfg: Mapping[str, Any],
    out_dir: str,
    *,
    observable: str | None = None,
) -> None:
    """Emit ``quick_results.png``, removing any stale plot if plotting fails after archive commit."""
    from wavesimfem.analysis import plot_quick_overview

    plot_path = os.path.join(out_dir, "quick_results.png")
    kwargs: dict[str, Any] = {
        "source_type": cfg["source_type"],
        "n_cycles": cfg.get("n_cycles"),
        "usetex": cfg["usetex"],
    }
    if observable is not None:
        kwargs["observable"] = observable
    try:
        plot_quick_overview(
            times,
            sensor_x,
            plot_field,
            cfg["f_center"],
            cfg["source_x"],
            plot_path,
            **kwargs,
        )
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(plot_path)
        raise


def publish_simulation_result(
    cfg: dict[str, Any],
    model: StructuredWaveModel,
    result: MatrixFreeSolveResult | MatrixFreeAcousticResult,
    out_dir: str,
    wall_t0: float,
    label: str,
    *,
    setup_label: str = "Setup / factorise",
) -> tuple[str, str]:
    """Log performance summary, publish ``sensor_data.npz`` + YAML, and emit quick plot."""
    wall = pytime.perf_counter() - wall_t0
    loop = max(result.loop_seconds, 1e-12)
    log(f"\n{'═' * 58}\n  Performance Summary ({label})\n{'═' * 58}")
    log(f"  Total wall time:     {wall:.2f} s")
    log(f"  ├─ {setup_label}: {result.setup_seconds:.3f} s")
    log(f"  ├─ Time-step loop:    {result.loop_seconds:.2f} s")
    log(f"  └─ Per-step average:  {loop / max(1, result.n_steps) * 1e3:.3f} ms/step")
    log(f"  Throughput:           {result.n_steps / loop:.0f} steps/s\n{'═' * 58}")

    dim = int(getattr(model, "dim", cfg.get("dimension", 2)))
    if np.ndim(model.sensor_y) == 0:
        cfg["sensor_y"] = float(model.sensor_y)
    cfg["load_y"] = float(model.load_y)
    if dim == 3 and hasattr(model, "sensor_z") and np.ndim(model.sensor_z) == 0:
        cfg["sensor_z"] = float(model.sensor_z)
    cfg["runtime"] = runtime_record(model, result)

    if not model.field_layout:
        assert isinstance(result, MatrixFreeSolveResult)
        archive = {
            "schema_version": 2 if dim == 3 else ELASTIC_ARCHIVE_SCHEMA_VERSION,
            "times": result.times,
            "dt": result.dt,
            "sample_stride": result.runtime["sample_stride"],
            "sensor_data_x": result.sensor_data_x,
            "sensor_data_y": result.sensor_data_y,
            "run_id": cfg["runtime"]["run_id"],
            **archive_fields(model),
        }
        if dim == 3 and result.sensor_data_z is not None:
            archive["sensor_data_z"] = result.sensor_data_z
            archive["sensor_components"] = np.array(["x", "y", "z"])
        saved_npz = publish_archive(cfg, archive, out_dir)
        if (
            cfg["quick_plot"]
            and cfg["run_postprocess"]
            and _can_emit_quick_overview(model, result.times)
        ):
            plot_field = result.sensor_data_y
            plot_obs: str | None = None
            if dim == 3 and _prefer_z_quick_field(plot_field, result.sensor_data_z):
                assert result.sensor_data_z is not None
                plot_field = result.sensor_data_z
                plot_obs = "displacement_z"
            _emit_quick_overview(
                result.times, model.sensor_x, plot_field, cfg, out_dir, observable=plot_obs
            )
        return saved_npz, out_dir

    assert isinstance(result, MatrixFreeAcousticResult)
    unit = {
        "pressure": "Pa",
        "displacement": "m",
        "velocity": "m/s",
        "particle_velocity": "m/s",
        "darcy_velocity": "m/s",
    }[model.observable]
    # Preserve the user's cfg["sensor_region"] (including None) so saved configs
    # replay cleanly on duplicate-name stacks, multi-region sensor_points, and
    # irregular meshes; the resolved sensor_region is recorded in the archive below.
    cfg["sensor_observable"] = model.observable
    comp_labels = (
        ["pressure"]
        if model.observable == "pressure"
        else (["x", "y", "z"] if dim == 3 else ["x", "y"])
    )
    energy_unit = "J" if dim == 3 else "J/m"
    energy_desc = (
        (
            "Physical 3D acoustic pressure and particle-velocity energy [J]; "
            "velocity integrated from rest. Sponge-domain energy is affected by "
            "numerical truncation."
            if dim == 3
            else "Physical acoustic pressure and particle-velocity energy per unit out-of-plane "
            "length; velocity integrated from rest. Sponge-domain energy is affected by "
            "numerical truncation."
        )
        if cfg.get("record_energy", True)
        else "Fluid energy diagnostics disabled (solver.record_energy: false); arrays are zero."
    )
    archive = {
        **archive_fields(model),
        **result.histories,
        "schema_version": 2,
        "times": result.times,
        "dt": result.dt,
        "sample_stride": result.runtime["sample_stride"],
        "run_id": cfg["runtime"]["run_id"],
        "sensor_observable": model.observable,
        "sensor_units": unit,
        "sensor_region": model.sensor_region["name"],
        "sensor_components": np.array(comp_labels),
        "source_kind": cfg["source_kind"],
        "source_units": cfg.get("source_units", "Pa"),
        "source_amplitude_units": source_amplitude_units(cfg),
        "initial_state": "rest",
        "fluid_pressure_energy": result.fluid_energy[:, 0],
        "fluid_kinetic_energy": result.fluid_energy[:, 1],
        "energy_units": energy_unit,
        "energy_description": energy_desc,
    }
    saved_npz = publish_archive(cfg, archive, out_dir)
    if (
        cfg["quick_plot"]
        and cfg["run_postprocess"]
        and _can_emit_quick_overview(model, result.times)
    ):
        plot_obs = model.observable
        if "sensor_data_pressure" in result.histories:
            plot_field = result.histories["sensor_data_pressure"]
        elif "sensor_data_y" in result.histories:
            plot_field = result.histories["sensor_data_y"]
            if _prefer_z_quick_field(plot_field, result.histories.get("sensor_data_z")):
                plot_field = result.histories["sensor_data_z"]
                plot_obs = f"{model.observable}_z"
        elif "sensor_data_vy" in result.histories:
            plot_field = result.histories["sensor_data_vy"]
            if _prefer_z_quick_field(plot_field, result.histories.get("sensor_data_vz")):
                plot_field = result.histories["sensor_data_vz"]
                plot_obs = f"{model.observable}_z"
        elif "sensor_data_qy" in result.histories:
            plot_field = result.histories["sensor_data_qy"]
            if _prefer_z_quick_field(plot_field, result.histories.get("sensor_data_qz")):
                plot_field = result.histories["sensor_data_qz"]
                plot_obs = f"{model.observable}_z"
        else:
            plot_field = list(result.histories.values())[-1]
        _emit_quick_overview(
            result.times,
            model.sensor_x,
            plot_field,
            cfg,
            out_dir,
            observable=plot_obs,
        )
    return saved_npz, out_dir
