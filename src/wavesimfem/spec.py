"""Shared boundary, source, and sensor specification resolution across WaveSimFEM engines.

This module provides a single source of truth for interpreting resolved configuration
dictionaries into immutable :class:`BoundarySpec`, :class:`SourceSpec`, and
:class:`SensorSpec` records consumed by the structured 2D, structured 3D, and
MPI 3D wave engines (and shared mesh-resolution helpers for unstructured engines).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from wavesimfem.geometry_spec import generate_sensor_coordinates
from wavesimfem.materials import MeshLayout, resolve_sensor_region

__all__ = [
    "BoundarySpec",
    "SensorSpec",
    "SourceSpec",
    "eval_axis_sponge_1d",
    "eval_vertical_sponge_1d",
    "locate_axis_cells_1d",
    "resolve_structured_boundaries",
    "resolve_structured_sensors",
    "resolve_structured_source",
]

_SIDES_2D: tuple[str, ...] = ("top", "bottom", "left", "right")
_SIDES_3D: tuple[str, ...] = ("top", "bottom", "left", "right", "back", "front")
_LATERAL_2D: tuple[str, ...] = ("left", "right")
_LATERAL_3D: tuple[str, ...] = ("left", "right", "back", "front")

_FACE_NORMALS_3D: dict[str, tuple[float, float, float]] = {
    "left": (-1.0, 0.0, 0.0),
    "right": (1.0, 0.0, 0.0),
    "bottom": (0.0, -1.0, 0.0),
    "top": (0.0, 1.0, 0.0),
    "interface": (0.0, 1.0, 0.0),
    "back": (0.0, 0.0, -1.0),
    "front": (0.0, 0.0, 1.0),
}


@dataclass(frozen=True)
class BoundarySpec:
    """Resolved exterior boundary conditions and ALID sponge parameters for structured models."""

    dim: int
    solid_boundaries: Mapping[str, str]
    fluid_boundaries: Mapping[str, str]
    periodic_x: bool
    periodic_z: bool
    alpha_sp: float
    beta_sp: float
    absorb_length: float
    absorb_width: float
    has_bottom_halfspace: bool
    has_top_halfspace: bool
    bot_absorb_depth: float
    top_absorb_depth: float
    y_min: float
    y_max: float
    plate_length: float
    plate_width: float


@dataclass(frozen=True)
class SourceSpec:
    """Resolved spatial forcing specification for structured 2D/3D models."""

    dim: int
    kind: str
    face: str
    profile: str
    region_name: str | None
    eligible_region_names: tuple[str, ...]
    load_y: float
    source_x: float
    source_z: float
    sigma: float
    piston_radius: float
    orientation: str
    direction: tuple[float, float, float]


@dataclass(frozen=True)
class SensorSpec:
    """Resolved sensor coordinates, observable, and per-sensor vertical cell metadata."""

    dim: int
    observable: str
    coords: np.ndarray
    sensor_x: np.ndarray
    sensor_y: float | np.ndarray
    sensor_z: float | np.ndarray | None
    grid_shape: tuple[int, int] | None
    primary_region: Mapping[str, Any]
    region_names: tuple[str, ...]
    region_indices: np.ndarray
    y_element_local: np.ndarray
    eta: np.ndarray
    hy: np.ndarray
    densities: np.ndarray


# ---------------------------------------------------------------------------
# Internal helpers for accepting either RegionSlice objects or raw region dicts
# ---------------------------------------------------------------------------
def _reg_name(reg: Any) -> str:
    return str(reg["name"]) if isinstance(reg, Mapping) else str(reg.name)


def _reg_is_fluid(reg: Any) -> bool:
    if isinstance(reg, Mapping):
        return bool(reg.get("fluid_formulation") == "acoustic")
    return bool(reg.is_fluid)


def _reg_y_bounds(reg: Any) -> tuple[float, float]:
    if isinstance(reg, Mapping):
        return float(reg["y_bot"]), float(reg["y_top"])
    return float(reg.y_bot), float(reg.y_top)


def _reg_dict(reg: Any) -> Mapping[str, Any]:
    return reg if isinstance(reg, Mapping) else reg.region


def _reg_ny_hy(reg: Any, idx: int, layout: MeshLayout | None) -> tuple[int, float]:
    if not isinstance(reg, Mapping):
        return int(reg.ny), float(reg.hy)
    if layout is not None:
        return int(layout.ny_per_region[idx]), float(layout.h_y_per_region[idx])
    y_bot, y_top = float(reg["y_bot"]), float(reg["y_top"])
    return 1, y_top - y_bot


# ---------------------------------------------------------------------------
# Pure Structured Boundary, Sponge, Source, and Sensor Resolvers
# ---------------------------------------------------------------------------
def resolve_structured_boundaries(
    cfg: Mapping[str, Any],
    summary: Mapping[str, Any],
    layout: MeshLayout,
) -> BoundarySpec:
    """Resolve exterior solid/fluid BCs, periodicity flags, and ALID sponge parameters."""
    dim = int(cfg.get("dimension", 2))
    if dim not in (2, 3):
        raise ValueError(f"Structured boundary resolution requires dimension 2 or 3, got {dim}")

    sides = _SIDES_3D if dim == 3 else _SIDES_2D
    raw_sb = cfg.get("solid_boundaries") or {}
    raw_ab = cfg.get("acoustic_boundaries") or {}
    solid_boundaries = MappingProxyType({s: str(raw_sb.get(s, "free")) for s in sides})
    fluid_boundaries = MappingProxyType({s: str(raw_ab.get(s, "rigid")) for s in sides})

    regions_raw = summary["all_regions"]
    has_solid = any(reg.get("fluid_formulation") != "acoustic" for reg in regions_raw)
    has_fluid = any(reg.get("fluid_formulation") == "acoustic" for reg in regions_raw)

    if dim == 3:
        periodic_x = (
            has_solid
            and (solid_boundaries["left"] == "periodic" or solid_boundaries["right"] == "periodic")
        ) or (
            has_fluid
            and (fluid_boundaries["left"] == "periodic" or fluid_boundaries["right"] == "periodic")
        )
        periodic_z = (
            has_solid
            and (solid_boundaries["back"] == "periodic" or solid_boundaries["front"] == "periodic")
        ) or (
            has_fluid
            and (fluid_boundaries["back"] == "periodic" or fluid_boundaries["front"] == "periodic")
        )
        nx, nz = int(layout.nx), int(layout.nz)
        if periodic_x and (nx < 2 or nx % 2 != 0):
            raise ValueError(
                f"Periodic x-axis requires an even element count nx >= 2 (got nx={nx})"
            )
        if periodic_z and (nz < 2 or nz % 2 != 0):
            raise ValueError(
                f"Periodic z-axis requires an even element count nz >= 2 (got nz={nz})"
            )
    else:
        periodic_x = False
        periodic_z = False

    has_bot_hs = bool(
        summary.get("has_bottom_halfspace", summary.get("bottom_halfspace") is not None)
    )
    has_top_hs = bool(summary.get("has_top_halfspace", summary.get("top_halfspace") is not None))
    bot_depth = float(summary["bottom_halfspace"]["absorb_depth"]) if has_bot_hs else 0.0
    top_depth = float(summary["top_halfspace"]["absorb_depth"]) if has_top_hs else 0.0

    return BoundarySpec(
        dim=dim,
        solid_boundaries=solid_boundaries,
        fluid_boundaries=fluid_boundaries,
        periodic_x=periodic_x,
        periodic_z=periodic_z,
        alpha_sp=float(cfg["absorb_alpha"]),
        beta_sp=float(cfg["absorb_beta"]),
        absorb_length=float(cfg["absorb_length"]),
        absorb_width=float(cfg.get("absorb_width", 0.0)) if dim == 3 else 0.0,
        has_bottom_halfspace=has_bot_hs,
        has_top_halfspace=has_top_hs,
        bot_absorb_depth=bot_depth,
        top_absorb_depth=top_depth,
        y_min=float(summary["y_min"]),
        y_max=float(summary["y_max"]),
        plate_length=float(layout.plate_length),
        plate_width=float(layout.plate_width) if dim == 3 else 0.0,
    )


def eval_axis_sponge_1d(
    coords: np.ndarray,
    total_len: float,
    abs_w: float,
    *,
    periodic: bool = False,
) -> np.ndarray:
    """Evaluate the quintic additive ALID sponge profile along one horizontal axis."""
    out = np.zeros_like(coords, dtype=np.float64)
    if periodic or abs_w <= 0.0:
        return out
    x_right = total_len - abs_w
    left = coords < abs_w
    right = coords > x_right
    if np.any(left):
        out[left] += ((abs_w - coords[left]) / abs_w) ** 5
    if np.any(right):
        out[right] += ((coords[right] - x_right) / abs_w) ** 5
    return out


def eval_vertical_sponge_1d(yq: np.ndarray, boundary_spec: BoundarySpec) -> np.ndarray:
    """Evaluate the quintic additive ALID vertical half-space sponge profile."""
    out = np.zeros_like(yq, dtype=np.float64)
    if boundary_spec.has_bottom_halfspace and boundary_spec.bot_absorb_depth > 0.0:
        edge = boundary_spec.y_min + boundary_spec.bot_absorb_depth
        mask = yq < edge
        if np.any(mask):
            out[mask] += ((edge - yq[mask]) / boundary_spec.bot_absorb_depth) ** 5
    if boundary_spec.has_top_halfspace and boundary_spec.top_absorb_depth > 0.0:
        edge = boundary_spec.y_max - boundary_spec.top_absorb_depth
        mask = yq > edge
        if np.any(mask):
            out[mask] += ((yq[mask] - edge) / boundary_spec.top_absorb_depth) ** 5
    return out


def resolve_structured_source(
    cfg: Mapping[str, Any],
    summary: Mapping[str, Any],
    boundary_spec: BoundarySpec,
    regions: Sequence[Any],
    tol: float,
) -> SourceSpec:
    """Resolve spatial forcing kind, face, profile, eligible regions, and unit direction."""
    dim = boundary_spec.dim
    lateral_faces = _LATERAL_3D if dim == 3 else _LATERAL_2D
    valid_faces = ("bottom", "top", *lateral_faces)

    source_kind = str(cfg.get("source_kind", "traction")).strip().lower()
    source_face = str(cfg.get("source_boundary", "auto")).strip().lower()
    if source_face == "auto":
        source_face = (
            "interface" if source_kind == "traction" and boundary_spec.has_top_halfspace else "top"
        )

    profile = (
        str(cfg.get("spatial_profile", "gaussian")).strip().lower() if dim == 3 else "gaussian"
    )
    piston_r = (
        float(cfg["piston_radius"]) if dim == 3 and cfg.get("piston_radius") is not None else 0.0
    )
    sigma = float(cfg["excitation_width"]) / 3.0
    source_x = float(cfg["source_x"])
    source_z = float(cfg["source_z"]) if dim == 3 else 0.0
    source_y_cfg = cfg.get("source_y")
    source_region_name = cfg.get("source_region")

    target_regions = [
        rs for rs in regions if source_region_name is None or _reg_name(rs) == source_region_name
    ]
    if not target_regions:
        raise ValueError(f"Unknown source_region {source_region_name!r}")

    y_min, y_max = boundary_spec.y_min, boundary_spec.y_max
    face_y_map = {"bottom": y_min, "top": y_max}

    if source_kind == "acoustic_volume":
        if dim == 3 and profile == "piston":
            raise ValueError(
                "spatial_profile='piston' is a 2D face profile and does not apply to "
                "source_kind='acoustic_volume'; use 'gaussian', 'line_z', or 'uniform'"
            )
        if dim == 2:
            if (
                source_region_name is None
                or len(target_regions) != 1
                or not _reg_is_fluid(target_regions[0])
            ):
                raise ValueError("acoustic_volume requires an acoustic source_region")
            rs = target_regions[0]
            y_bot, y_top = _reg_y_bounds(rs)
            load_y = 0.5 * (y_bot + y_top)
        else:
            if not target_regions or not _reg_is_fluid(target_regions[0]):
                raise ValueError("acoustic_volume requires source_region naming an acoustic fluid")
            rs = target_regions[0]
            y_bot, y_top = _reg_y_bounds(rs)
            load_y = float(source_y_cfg) if source_y_cfg is not None else 0.5 * (y_bot + y_top)
            if not (y_bot - tol <= load_y <= y_top + tol):
                raise ValueError(
                    f"acoustic_volume source_y={load_y:g} m lies outside source_region "
                    f"'{_reg_name(rs)}' [{y_bot:g}, {y_top:g}] m"
                )
        return SourceSpec(
            dim=dim,
            kind=source_kind,
            face=source_face,
            profile=profile,
            region_name=str(source_region_name) if source_region_name is not None else None,
            eligible_region_names=(_reg_name(rs),),
            load_y=float(load_y),
            source_x=source_x,
            source_z=source_z,
            sigma=sigma,
            piston_radius=piston_r,
            orientation="global",
            direction=(0.0, 0.0, 0.0),
        )

    if source_face == "interface":
        load_y = float(summary["H_plate"] if source_y_cfg is None else source_y_cfg)
        if not any(np.isclose(load_y, _reg_y_bounds(r)[1], atol=tol, rtol=0) for r in regions[:-1]):
            raise ValueError("source_y must identify an internal material interface")
        if source_kind != "traction":
            raise ValueError(
                "Internal coupled interfaces accept solid traction sources; "
                "acoustic boundary drives must be exterior"
            )
    elif source_face in valid_faces:
        if (
            dim == 2
            and source_y_cfg is not None
            and (
                source_face in lateral_faces
                or not np.isclose(float(source_y_cfg), face_y_map[source_face], atol=tol, rtol=0)
            )
        ):
            raise ValueError(
                f"source_y={float(source_y_cfg):g} m does not apply to source_boundary "
                f"{source_face!r}; use source_boundary: interface for an internal load or "
                "remove source_y"
            )
        load_y = (
            float(face_y_map[source_face]) if source_face in face_y_map else 0.5 * (y_min + y_max)
        )
    else:
        raise ValueError(f"Unknown source_boundary {source_face!r}")

    def _touching(want_fluid: bool) -> list[Any]:
        out: list[Any] = []
        for rs in target_regions:
            if _reg_is_fluid(rs) != want_fluid:
                continue
            y_bot, y_top = _reg_y_bounds(rs)
            if source_face in lateral_faces or (y_bot - tol <= load_y <= y_top + tol):
                out.append(rs)
        return out

    def _lateral_load_y(elig: list[Any]) -> float:
        y_lo = min(_reg_y_bounds(r)[0] for r in elig)
        y_hi = max(_reg_y_bounds(r)[1] for r in elig)
        if source_y_cfg is not None:
            yv = float(source_y_cfg)
            if not (y_lo - tol <= yv <= y_hi + tol):
                raise ValueError(
                    f"source_y={yv:g} m lies outside eligible lateral region range "
                    f"[{y_lo:g}, {y_hi:g}] m"
                )
            return yv
        return 0.5 * (y_lo + y_hi)

    if source_kind == "traction":
        eligible = _touching(want_fluid=False)
        if not eligible:
            raise ValueError(
                "A traction source must act on a solid or explicitly regularized_elastic region; "
                "choose an acoustic source_kind for fluid"
            )
        if dim == 3 and source_face in lateral_faces:
            load_y = _lateral_load_y(eligible)

        orient = (
            str(cfg.get("source_orientation", "global")).strip().lower() if dim == 3 else "global"
        )
        if orient == "global":
            fx = float(cfg["source_fx"])
            fy = float(cfg["source_fy"])
            if dim == 2:
                norm = float(math.hypot(fx, fy))
                if not math.isfinite(norm) or norm <= 0.0:
                    raise ValueError("source_fx and source_fy must not both be zero")
                direction = (fx / norm, fy / norm, 0.0)
            else:
                fz = float(cfg["source_fz"])
                norm = math.sqrt(fx * fx + fy * fy + fz * fz)
                if not math.isfinite(norm) or norm <= 0.0:
                    raise ValueError("source_fx, source_fy, and source_fz must not all be zero")
                direction = (fx / norm, fy / norm, fz / norm)
        elif orient in ("normal", "inward_normal"):
            sgn = -1.0 if orient == "inward_normal" else 1.0
            nx0, ny0, nz0 = _FACE_NORMALS_3D[source_face]
            direction = (sgn * nx0, sgn * ny0, sgn * nz0)
        else:
            raise ValueError(f"Unknown source_orientation {orient!r}")

        return SourceSpec(
            dim=dim,
            kind=source_kind,
            face=source_face,
            profile=profile,
            region_name=str(source_region_name) if source_region_name is not None else None,
            eligible_region_names=tuple(_reg_name(r) for r in eligible),
            load_y=float(load_y),
            source_x=source_x,
            source_z=source_z,
            sigma=sigma,
            piston_radius=piston_r,
            orientation=orient,
            direction=direction,
        )

    if source_kind in ("acoustic_pressure", "acoustic_normal_acceleration"):
        eligible = _touching(want_fluid=True)
        if not eligible:
            raise ValueError("Acoustic boundary source does not touch an acoustic fluid")
        if boundary_spec.fluid_boundaries.get(source_face, "rigid") != "rigid":
            raise ValueError(
                "A driven pressure face must not also specify pressure_release or radiation"
                if source_kind == "acoustic_pressure"
                else "A prescribed normal-acceleration face cannot also specify pressure release or radiation"
            )
        if dim == 3 and source_face in lateral_faces:
            load_y = _lateral_load_y(eligible)

        return SourceSpec(
            dim=dim,
            kind=source_kind,
            face=source_face,
            profile=profile,
            region_name=str(source_region_name) if source_region_name is not None else None,
            eligible_region_names=tuple(_reg_name(r) for r in eligible),
            load_y=float(load_y),
            source_x=source_x,
            source_z=source_z,
            sigma=sigma,
            piston_radius=piston_r,
            orientation="global",
            direction=(0.0, 0.0, 0.0),
        )

    raise ValueError(f"Unknown source_kind {source_kind!r}")


def locate_axis_cells_1d(
    coords: np.ndarray,
    h: float,
    n_cells: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Locate 1D element index and local coordinate in ``[0, 1]`` with lower-index face tie-breaking."""
    u = coords / h
    e_idx = np.floor(u).astype(np.int64)
    on_face = (e_idx >= 1) & np.isclose(u, e_idx, rtol=0.0, atol=1e-12)
    e_idx = np.clip(np.where(on_face, e_idx - 1, e_idx), 0, n_cells - 1)
    xi = np.clip((coords - e_idx * h) / h, 0.0, 1.0)
    return e_idx, xi


def _locate_vertical_cell(y_val: float, y_bot: float, ny: int, hy: float) -> tuple[int, float]:
    """Locate local vertical element index and coordinate ``eta`` with lower-index tie-breaking."""
    u_y = (y_val - y_bot) / hy
    ey_loc = math.floor(u_y)
    if ey_loc >= 1 and math.isclose(u_y, ey_loc, rel_tol=0.0, abs_tol=1e-12):
        ey_loc -= 1
    ey_loc = int(np.clip(ey_loc, 0, ny - 1))
    eta = float(np.clip((y_val - (y_bot + ey_loc * hy)) / hy, 0.0, 1.0))
    return ey_loc, eta


def resolve_structured_sensors(
    cfg: Mapping[str, Any],
    summary: Mapping[str, Any],
    regions: Sequence[Any],
    tol: float,
    *,
    dim: int,
    field_layout: bool,
    load_y: float,
    plate_width: float = 0.0,
    layout: MeshLayout | None = None,
) -> SensorSpec:
    """Resolve sensor coordinates, observable, and per-sensor vertical region/cell mapping."""
    if dim not in (2, 3):
        raise ValueError(f"Structured sensor resolution requires dimension 2 or 3, got {dim}")

    has_top_hs = bool(summary.get("has_top_halfspace", summary.get("top_halfspace") is not None))
    y_max = float(summary["y_max"])
    grid_shape: tuple[int, int] | None = None

    if dim == 2:
        n_sensors = int(cfg["n_sensors"])
        sensor_x = (
            float(cfg["source_x"])
            + float(cfg["sensor_offset"])
            + np.arange(n_sensors, dtype=np.float64) * float(cfg["sensor_pitch"])
        )
        if field_layout:
            sensor_y_scalar, observable, selected_reg = resolve_sensor_region(cfg, summary)
        else:
            sensor_y_scalar = float(
                cfg["sensor_y"]
                if cfg.get("sensor_y") is not None
                else (summary["H_plate"] if has_top_hs else y_max)
            )
            observable = "displacement"
            _, _, selected_reg = resolve_sensor_region(
                {**cfg, "sensor_y": sensor_y_scalar, "sensor_observable": "displacement"},
                summary,
            )
        sensor_y_arr = np.full(n_sensors, sensor_y_scalar, dtype=np.float64)
        coords = np.column_stack([sensor_x, sensor_y_arr]) if n_sensors > 0 else np.empty((0, 2))

        sel_idx = next(
            i
            for i, rs in enumerate(regions)
            if _reg_dict(rs) is selected_reg or _reg_name(rs) == str(selected_reg["name"])
        )
        sel_rs = regions[sel_idx]
        y_bot, _ = _reg_y_bounds(sel_rs)
        ny_r, hy_r = _reg_ny_hy(sel_rs, sel_idx, layout)
        if n_sensors > 0:
            ey_loc, eta_val = _locate_vertical_cell(float(sensor_y_scalar), y_bot, ny_r, hy_r)
            reg_indices = np.full(n_sensors, sel_idx, dtype=np.int32)
            y_elem = np.full(n_sensors, ey_loc, dtype=np.int32)
            eta_arr = np.full(n_sensors, eta_val, dtype=np.float64)
            hy_arr = np.full(n_sensors, hy_r, dtype=np.float64)
            rho_arr = np.full(n_sensors, float(selected_reg["rho"]), dtype=np.float64)
            region_names = tuple(_reg_name(sel_rs) for _ in range(n_sensors))
        else:
            reg_indices = np.empty(0, dtype=np.int32)
            y_elem = np.empty(0, dtype=np.int32)
            eta_arr = np.empty(0, dtype=np.float64)
            hy_arr = np.empty(0, dtype=np.float64)
            rho_arr = np.empty(0, dtype=np.float64)
            region_names = ()

        return SensorSpec(
            dim=2,
            observable=observable,
            coords=coords,
            sensor_x=sensor_x,
            sensor_y=float(sensor_y_scalar),
            sensor_z=None,
            grid_shape=None,
            primary_region=dict(selected_reg),
            region_names=region_names,
            region_indices=reg_indices,
            y_element_local=y_elem,
            eta=eta_arr,
            hy=hy_arr,
            densities=rho_arr,
        )

    # dim == 3
    custom_3d_sensors = cfg.get("sensor_points") is not None or cfg.get("sensor_layout") is not None
    if custom_3d_sensors:
        s_spec = generate_sensor_coordinates(cfg)
        coords = np.asarray(s_spec.coords, dtype=np.float64).reshape(-1, 3)
        n_sensors = len(coords)
        sensor_x = coords[:, 0].copy()
        sensor_y_arr = coords[:, 1].copy()
        sensor_z_arr = coords[:, 2].copy()
        grid_shape = s_spec.grid_shape
        ref_y = float(sensor_y_arr[0]) if n_sensors > 0 else float(load_y)
        if field_layout:
            _, observable, selected_reg = resolve_sensor_region({**cfg, "sensor_y": ref_y}, summary)
        else:
            observable = "displacement"
            _, _, selected_reg = resolve_sensor_region(
                {**cfg, "sensor_y": ref_y, "sensor_observable": "displacement"}, summary
            )
        sensor_y_out: float | np.ndarray = (
            float(ref_y) if n_sensors == 0 or np.allclose(sensor_y_arr, ref_y) else sensor_y_arr
        )
        sensor_z_out: float | np.ndarray = (
            float(sensor_z_arr[0])
            if n_sensors > 0 and np.allclose(sensor_z_arr, sensor_z_arr[0])
            else (sensor_z_arr if n_sensors > 0 else 0.5 * plate_width)
        )
    else:
        n_sensors = int(cfg["n_sensors"])
        sensor_x = (
            float(cfg["source_x"])
            + float(cfg["sensor_offset"])
            + np.arange(n_sensors, dtype=np.float64) * float(cfg["sensor_pitch"])
        )
        if field_layout:
            sensor_y_scalar, observable, selected_reg = resolve_sensor_region(cfg, summary)
        else:
            sensor_y_scalar = float(
                cfg["sensor_y"]
                if cfg.get("sensor_y") is not None
                else (summary["H_plate"] if has_top_hs else y_max)
            )
            observable = "displacement"
            _, _, selected_reg = resolve_sensor_region(
                {**cfg, "sensor_y": sensor_y_scalar, "sensor_observable": "displacement"},
                summary,
            )
        sensor_z_scalar = float(
            cfg["sensor_z"] if cfg.get("sensor_z") is not None else 0.5 * plate_width
        )
        sensor_y_arr = np.full(n_sensors, sensor_y_scalar, dtype=np.float64)
        sensor_z_arr = np.full(n_sensors, sensor_z_scalar, dtype=np.float64)
        coords = np.column_stack([sensor_x, sensor_y_arr, sensor_z_arr])
        sensor_y_out = float(sensor_y_scalar)
        sensor_z_out = float(sensor_z_scalar)

    reg_indices = np.empty(n_sensors, dtype=np.int32)
    y_elem = np.empty(n_sensors, dtype=np.int32)
    eta_arr = np.empty(n_sensors, dtype=np.float64)
    hy_arr = np.empty(n_sensors, dtype=np.float64)
    rho_arr = np.empty(n_sensors, dtype=np.float64)
    region_names_list: list[str] = []

    if n_sensors > 0:
        want_fluid = observable in ("pressure", "particle_velocity")
        pref_reg_name = cfg.get("sensor_region")
        for k in range(n_sensors):
            yk = float(sensor_y_arr[k])
            cands = [
                (idx, rs)
                for idx, rs in enumerate(regions)
                if _reg_is_fluid(rs) == want_fluid
                and _reg_y_bounds(rs)[0] - tol <= yk <= _reg_y_bounds(rs)[1] + tol
                and (pref_reg_name is None or _reg_name(rs) == pref_reg_name)
            ]
            if not cands:
                raise ValueError(
                    f"3D sensor[{k}] at y={yk:g} m does not lie inside any compatible "
                    f"{'acoustic' if want_fluid else 'solid'} region"
                )
            r_idx, rs_k = cands[0]
            y_bot, _ = _reg_y_bounds(rs_k)
            ny_r, hy_r = _reg_ny_hy(rs_k, r_idx, layout)
            ey_loc, eta_k = _locate_vertical_cell(yk, y_bot, ny_r, hy_r)
            region_names_list.append(_reg_name(rs_k))
            reg_indices[k] = r_idx
            y_elem[k] = ey_loc
            eta_arr[k] = eta_k
            hy_arr[k] = hy_r
            rho_arr[k] = float(_reg_dict(rs_k)["rho"])

    return SensorSpec(
        dim=3,
        observable=observable,
        coords=coords,
        sensor_x=sensor_x,
        sensor_y=sensor_y_out,
        sensor_z=sensor_z_out,
        grid_shape=grid_shape,
        primary_region=dict(selected_reg),
        region_names=tuple(region_names_list),
        region_indices=reg_indices,
        y_element_local=y_elem,
        eta=eta_arr,
        hy=hy_arr,
        densities=rho_arr,
    )
