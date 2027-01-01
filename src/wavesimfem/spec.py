"""Shared boundary, source, and sensor specification resolution across WaveSimFEM engines.

This module provides a single source of truth for interpreting resolved configuration
dictionaries into immutable :class:`BoundarySpec`, :class:`SourceSpec`, and
:class:`SensorSpec` records consumed by the structured 2D, structured 3D, and
MPI 3D wave engines (and shared mesh-resolution helpers for unstructured engines).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from wavesimfem.geometry_spec import IrregularGeometrySpec, generate_sensor_coordinates
from wavesimfem.materials import MeshLayout, resolve_sensor_region
from wavesimfem.meshing import UnstructuredMesh

__all__ = [
    "BoundarySpec",
    "SensorSpec",
    "SourceSpec",
    "UnstructuredBoundarySpec",
    "UnstructuredRegionBinding",
    "UnstructuredSensorSpec",
    "UnstructuredSourceFacets",
    "eval_axis_sponge_1d",
    "eval_vertical_sponge_1d",
    "locate_axis_cells_1d",
    "locate_points_in_mesh_cells",
    "resolve_structured_boundaries",
    "resolve_structured_sensors",
    "resolve_structured_source",
    "resolve_unstructured_boundaries",
    "resolve_unstructured_layout_params",
    "resolve_unstructured_regions",
    "resolve_unstructured_sensors",
    "resolve_unstructured_source_facets",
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
    raw_pb = cfg.get("pore_boundaries") or {}
    solid_boundaries = MappingProxyType(
        {
            s: str(raw_sb.get(s) if raw_sb.get(s) is not None else "free").strip().lower()
            for s in sides
        }
    )
    fluid_boundaries = MappingProxyType(
        {
            s: str(raw_ab.get(s) if raw_ab.get(s) is not None else "rigid").strip().lower()
            for s in sides
        }
    )
    pore_boundaries = {
        s: str(raw_pb.get(s) if raw_pb.get(s) is not None else "sealed").strip().lower()
        for s in sides
    }

    regions_raw = summary["all_regions"]
    has_solid = any(reg.get("fluid_formulation") != "acoustic" for reg in regions_raw)
    has_fluid = any(reg.get("fluid_formulation") == "acoustic" for reg in regions_raw)
    has_poro = bool(summary.get("has_poroelastic", False)) or any(
        bool(reg.get("is_poroelastic", False)) for reg in regions_raw
    )

    if dim == 3:
        periodic_x = (
            (
                has_solid
                and (
                    solid_boundaries["left"] == "periodic"
                    or solid_boundaries["right"] == "periodic"
                )
            )
            or (
                has_fluid
                and (
                    fluid_boundaries["left"] == "periodic"
                    or fluid_boundaries["right"] == "periodic"
                )
            )
            or (
                has_poro
                and (
                    pore_boundaries["left"] == "periodic" or pore_boundaries["right"] == "periodic"
                )
            )
        )
        periodic_z = (
            (
                has_solid
                and (
                    solid_boundaries["back"] == "periodic"
                    or solid_boundaries["front"] == "periodic"
                )
            )
            or (
                has_fluid
                and (
                    fluid_boundaries["back"] == "periodic"
                    or fluid_boundaries["front"] == "periodic"
                )
            )
            or (
                has_poro
                and (
                    pore_boundaries["back"] == "periodic" or pore_boundaries["front"] == "periodic"
                )
            )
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

    plate_width = 0.0
    if dim == 3:
        assert layout.plate_width is not None
        plate_width = float(layout.plate_width)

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
        plate_width=plate_width,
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
            if (
                source_region_name is None
                or len(target_regions) != 1
                or not _reg_is_fluid(target_regions[0])
            ):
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

    if source_kind == "pore_volume":
        if dim == 3 and profile == "piston":
            raise ValueError(
                "spatial_profile='piston' is a 2D face profile and does not apply to "
                "source_kind='pore_volume'; use 'gaussian', 'line_z', or 'uniform'"
            )
        poro_targets = [
            rs for rs in target_regions if bool(_reg_dict(rs).get("is_poroelastic", False))
        ]
        if not poro_targets:
            raise ValueError("source_kind 'pore_volume' requires a poroelastic source_region")
        if source_region_name is None and len(poro_targets) > 1:
            raise ValueError(
                "source_kind 'pore_volume' with multiple poroelastic regions requires excitation.source_region"
            )
        rs = poro_targets[0]
        y_bot, y_top = _reg_y_bounds(rs)
        load_y = float(source_y_cfg) if source_y_cfg is not None else 0.5 * (y_bot + y_top)
        if not (y_bot - tol <= load_y <= y_top + tol):
            raise ValueError(
                f"pore_volume source_y={load_y:g} m lies outside source_region "
                f"'{_reg_name(rs)}' [{y_bot:g}, {y_top:g}] m"
            )
        return SourceSpec(
            dim=dim,
            kind=source_kind,
            face=source_face,
            profile=profile,
            region_name=_reg_name(rs),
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
                norm = float(math.hypot(fx, fy, fz))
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

    if source_kind in ("pore_pressure", "pore_flux"):
        eligible = [
            rs
            for rs in target_regions
            if bool(_reg_dict(rs).get("is_poroelastic", False))
            and (
                source_face in lateral_faces
                or (_reg_y_bounds(rs)[0] - tol <= load_y <= _reg_y_bounds(rs)[1] + tol)
            )
        ]
        if not eligible:
            raise ValueError(f"source_kind '{source_kind}' does not touch a poroelastic region")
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
            (i for i, rs in enumerate(regions) if _reg_dict(rs) is selected_reg),
            None,
        )
        if sel_idx is None:
            sel_yb, sel_yt = float(selected_reg["y_bot"]), float(selected_reg["y_top"])
            sel_idx = next(
                i
                for i, rs in enumerate(regions)
                if _reg_name(rs) == str(selected_reg["name"])
                and math.isclose(_reg_y_bounds(rs)[0], sel_yb, rel_tol=0.0, abs_tol=tol)
                and math.isclose(_reg_y_bounds(rs)[1], sel_yt, rel_tol=0.0, abs_tol=tol)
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
        want_darcy = observable == "darcy_velocity"
        pref_reg_name = cfg.get("sensor_region")

        def _compat_region(rs: Any) -> bool:
            is_po = bool(_reg_dict(rs).get("is_poroelastic", False))
            if want_darcy:
                return is_po
            if want_fluid:
                return _reg_is_fluid(rs) or is_po
            return not _reg_is_fluid(rs)

        for k in range(n_sensors):
            yk = float(sensor_y_arr[k])
            cands = [
                (idx, rs)
                for idx, rs in enumerate(regions)
                if _compat_region(rs)
                and _reg_y_bounds(rs)[0] - tol <= yk <= _reg_y_bounds(rs)[1] + tol
                and (pref_reg_name is None or _reg_name(rs) == pref_reg_name)
            ]
            if not cands:
                raise ValueError(
                    f"3D sensor[{k}] at y={yk:g} m does not lie inside any compatible "
                    f"{'poroelastic' if want_darcy else ('acoustic/poroelastic' if want_fluid else 'solid')} region"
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


# ---------------------------------------------------------------------------
# Shared Unstructured 2D/3D & Curved Hex3D Resolution Layer
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class UnstructuredRegionBinding:
    """Validated material-region to mesh-tag binding and solid/fluid phase partition."""

    dim: int
    region_tags: Mapping[str, int]
    cell_tag_to_region: Mapping[int, dict[str, Any]]
    solid_cells: np.ndarray
    fluid_cells: np.ndarray
    solid_node_ids: np.ndarray
    fluid_node_ids: np.ndarray
    global_to_solid: np.ndarray
    global_to_fluid: np.ndarray


@dataclass(frozen=True)
class UnstructuredBoundarySpec:
    """Validated solid/fluid boundary masks, non-rigid fluid tags, and radiation groups."""

    dim: int
    solid_fixed_mask: np.ndarray  # (n_solid_nodes, dim) bool
    fluid_fixed_mask: np.ndarray  # (n_fluid_nodes,) bool
    nonrigid_fluid_tags: Mapping[int, str]
    radiation_groups: tuple[tuple[str, np.ndarray, np.ndarray], ...]


@dataclass(frozen=True)
class UnstructuredSourceFacets:
    """Validated unstructured boundary source facets, adjacent cells, and driven fluid nodes."""

    kind: str
    group: str
    facet_indices: np.ndarray | None
    facets: np.ndarray | None
    cells: np.ndarray | None
    driven_fluid_nodes: np.ndarray | None


@dataclass(frozen=True)
class UnstructuredSensorSpec:
    """Resolved unstructured observable, coordinates, primary region, and candidate cells."""

    dim: int
    observable: str
    on_fluid: bool
    coords: np.ndarray
    primary_region: dict[str, Any]
    candidate_cells: np.ndarray


def resolve_unstructured_regions(
    spec: IrregularGeometrySpec,
    mesh: UnstructuredMesh,
) -> UnstructuredRegionBinding:
    """Bind ``spec.regions`` onto ``mesh`` and partition solid/fluid cells and nodes."""
    dim = int(mesh.dim)
    if dim not in (2, 3):
        raise ValueError(f"Unstructured region binding requires 2D or 3D mesh, got dim={dim}")
    dim_lbl = "3D" if dim == 3 else "2D"
    cell_lbl = "volume" if dim == 3 else "2D cell"

    region_tags: dict[str, int] = {}
    cell_tag_to_region: dict[int, dict[str, Any]] = {}
    for rspec in spec.regions:
        tag = (
            rspec.physical_tag
            if rspec.physical_tag is not None
            else mesh.physical_tag(rspec.name, dim=dim)
        )
        if rspec.name in region_tags:
            raise ValueError(f"Duplicate {dim_lbl} material region name {rspec.name!r}")
        if tag in cell_tag_to_region:
            raise ValueError(
                f"Multiple material regions resolve to {dim_lbl} Physical Group tag {tag}"
            )
        region_tags[rspec.name] = int(tag)
        cell_tag_to_region[int(tag)] = {**rspec.material, "name": rspec.name, "tag": int(tag)}

    mesh_tags = set(map(int, np.unique(mesh.cell_tags)))
    missing_tags = sorted(mesh_tags - set(cell_tag_to_region))
    if missing_tags:
        raise ValueError(
            f"{dim_lbl} mesh contains {cell_lbl} Physical Group tag(s) {missing_tags} with no "
            "assigned material in structure.regions"
        )
    unused_tags = sorted(set(cell_tag_to_region) - mesh_tags)
    if unused_tags:
        raise ValueError(
            f"Configured {dim_lbl} Physical Group tag(s) {unused_tags} have no mesh cells"
        )

    fluid_tags = [tag for tag, reg in cell_tag_to_region.items() if reg.get("is_acoustic")]
    is_fluid_cell = np.isin(mesh.cell_tags, fluid_tags)
    solid_cells = np.flatnonzero(~is_fluid_cell).astype(np.int64)
    fluid_cells = np.flatnonzero(is_fluid_cell).astype(np.int64)

    solid_node_ids = (
        np.unique(mesh.cells[solid_cells].ravel()).astype(np.int64)
        if len(solid_cells) > 0
        else np.zeros(0, dtype=np.int64)
    )
    fluid_node_ids = (
        np.unique(mesh.cells[fluid_cells].ravel()).astype(np.int64)
        if len(fluid_cells) > 0
        else np.zeros(0, dtype=np.int64)
    )

    global_to_solid = np.full(mesh.n_nodes, -1, dtype=np.int64)
    global_to_solid[solid_node_ids] = np.arange(len(solid_node_ids), dtype=np.int64)
    global_to_fluid = np.full(mesh.n_nodes, -1, dtype=np.int64)
    global_to_fluid[fluid_node_ids] = np.arange(len(fluid_node_ids), dtype=np.int64)

    return UnstructuredRegionBinding(
        dim=dim,
        region_tags=MappingProxyType(region_tags),
        cell_tag_to_region=MappingProxyType(cell_tag_to_region),
        solid_cells=solid_cells,
        fluid_cells=fluid_cells,
        solid_node_ids=solid_node_ids,
        fluid_node_ids=fluid_node_ids,
        global_to_solid=global_to_solid,
        global_to_fluid=global_to_fluid,
    )


def resolve_unstructured_boundaries(
    spec: IrregularGeometrySpec,
    mesh: UnstructuredMesh,
    binding: UnstructuredRegionBinding,
    *,
    facet_adjacent_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> UnstructuredBoundarySpec:
    """Validate every solid/fluid boundary Physical Group against phase-adjacent facets.

    All boundary kinds (including ``free`` and ``rigid``) are validated uniformly across
    unstructured 2D CSR, 3D CSR, and 3D curved-hex engines so unknown Physical Groups
    or phase-mismatched boundary assignments are always rejected consistently.
    """
    dim = binding.dim
    facet_lbl = "2D facets" if dim == 3 else "facets"

    solid_fixed_mask = np.zeros((len(binding.solid_node_ids), dim), dtype=bool)
    for bc in spec.solid_boundaries:
        if dim == 3 and bc.kind == "periodic":
            raise ValueError(
                "Periodic boundaries are not supported on unstructured 3D meshes; "
                "use mesh.source='layered' for periodic 3D domains."
            )
        f_idx = mesh.facet_indices(bc.physical_group)
        adj = facet_adjacent_fn(f_idx, binding.solid_cells)
        valid = adj >= 0
        if not np.any(valid):
            raise ValueError(
                f"Boundary Physical Group '{bc.physical_group}' has no {facet_lbl} "
                "adjacent to solid cells"
            )
        if bc.kind == "free":
            continue
        s_nodes = np.unique(binding.global_to_solid[mesh.facets[f_idx[valid]]].ravel())
        if bc.kind in ("fixed", "roller_x"):
            solid_fixed_mask[s_nodes, 0] = True
        if bc.kind in ("fixed", "roller_y"):
            solid_fixed_mask[s_nodes, 1] = True
        if dim == 3 and bc.kind in ("fixed", "roller_z"):
            solid_fixed_mask[s_nodes, 2] = True

    fluid_fixed_mask = np.zeros(len(binding.fluid_node_ids), dtype=bool)
    nonrigid_fluid_tags: dict[int, str] = {}
    radiation_groups: list[tuple[str, np.ndarray, np.ndarray]] = []
    for bc in spec.fluid_boundaries:
        if dim == 3 and bc.kind == "periodic":
            raise ValueError(
                "Periodic boundaries are not supported on unstructured 3D meshes; "
                "use mesh.source='layered' for periodic 3D domains."
            )
        f_idx = mesh.facet_indices(bc.physical_group)
        adj = facet_adjacent_fn(f_idx, binding.fluid_cells)
        valid = adj >= 0
        if not np.any(valid):
            raise ValueError(
                f"Boundary Physical Group '{bc.physical_group}' has no {facet_lbl} "
                "adjacent to fluid cells"
            )
        btag = mesh.physical_tag(bc.physical_group, dim=dim - 1)
        if bc.kind != "rigid":
            nonrigid_fluid_tags[btag] = bc.kind
        if bc.kind == "pressure_release":
            f_nodes = np.unique(binding.global_to_fluid[mesh.facets[f_idx[valid]]].ravel())
            fluid_fixed_mask[f_nodes] = True
        elif bc.kind == "radiation":
            radiation_groups.append((bc.physical_group, f_idx[valid], adj[valid]))

    return UnstructuredBoundarySpec(
        dim=dim,
        solid_fixed_mask=solid_fixed_mask,
        fluid_fixed_mask=fluid_fixed_mask,
        nonrigid_fluid_tags=MappingProxyType(nonrigid_fluid_tags),
        radiation_groups=tuple(radiation_groups),
    )


def resolve_unstructured_source_facets(
    cfg: Mapping[str, Any],
    mesh: UnstructuredMesh,
    binding: UnstructuredRegionBinding,
    boundary_spec: UnstructuredBoundarySpec,
    *,
    facet_adjacent_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    source_group_fn: Callable[[Mapping[str, Any]], str],
) -> UnstructuredSourceFacets:
    """Filter unstructured boundary source facets by phase/region and check fluid BC conflicts."""
    dim = binding.dim
    src_kind = str(cfg.get("source_kind", "traction")).strip().lower()
    if src_kind not in ("traction", "acoustic_pressure", "acoustic_normal_acceleration"):
        return UnstructuredSourceFacets(
            kind=src_kind,
            group="",
            facet_indices=None,
            facets=None,
            cells=None,
            driven_fluid_nodes=None,
        )

    pg = source_group_fn(cfg)
    raw_f_idx = mesh.facet_indices(pg)
    if len(raw_f_idx) == 0:
        raise ValueError(f"Source Physical Group '{pg}' has no {'2D ' if dim == 3 else ''}facets")

    allowed = binding.solid_cells if src_kind == "traction" else binding.fluid_cells
    target_reg = cfg.get("source_region")
    if target_reg is not None:
        reg_name = str(target_reg)
        if reg_name not in binding.region_tags:
            raise ValueError(f"Unknown excitation.source_region {target_reg!r}")
        tag = binding.region_tags[reg_name]
        allowed = allowed[mesh.cell_tags[allowed] == tag]

    adj = facet_adjacent_fn(raw_f_idx, allowed)
    valid = adj >= 0
    if not np.any(valid):
        phase = "solid" if src_kind == "traction" else "fluid"
        prefix = "3D " if dim == 3 else ""
        facet_lbl = "2D facets" if dim == 3 else "facets"
        raise ValueError(
            f"{prefix}Source Physical Group '{pg}' has no {facet_lbl} adjacent to {phase} cells "
            "in the selected region"
        )

    kept_f_idx = raw_f_idx[valid]
    kept_facets = mesh.facets[kept_f_idx]
    kept_cells = adj[valid]

    driven_fluid_nodes: np.ndarray | None = None
    if src_kind in ("acoustic_pressure", "acoustic_normal_acceleration"):
        src_tag = mesh.physical_tag(pg, dim=dim - 1)
        conflict = boundary_spec.nonrigid_fluid_tags.get(src_tag)
        if conflict is not None:
            dim_tag = "3D " if dim == 3 else ""
            raise ValueError(
                f"A driven '{src_kind}' {dim_tag}boundary ('{pg}') cannot also specify '{conflict}'"
            )
        if src_kind == "acoustic_pressure":
            f_nodes = np.unique(binding.global_to_fluid[kept_facets].ravel())
            f_nodes = f_nodes[f_nodes >= 0]
            if np.any(boundary_spec.fluid_fixed_mask[f_nodes]):
                raise ValueError(
                    f"Driven acoustic_pressure boundary '{pg}' shares nodes with a "
                    "pressure_release boundary; keep Dirichlet pressure boundaries disjoint"
                )
            driven_fluid_nodes = f_nodes

    return UnstructuredSourceFacets(
        kind=src_kind,
        group=pg,
        facet_indices=kept_f_idx,
        facets=kept_facets,
        cells=kept_cells,
        driven_fluid_nodes=driven_fluid_nodes,
    )


def resolve_unstructured_sensors(
    spec: IrregularGeometrySpec,
    mesh: UnstructuredMesh,
    binding: UnstructuredRegionBinding,
) -> UnstructuredSensorSpec:
    """Resolve observable, primary sensor region, and candidate phase/region cells."""
    dim = binding.dim
    obs = str(spec.sensors.observable)
    sel_reg_name = spec.sensors.region

    if sel_reg_name is not None and str(sel_reg_name) not in binding.region_tags:
        raise ValueError(f"Unknown sensors.region {sel_reg_name!r}")

    if obs == "auto":
        on_fluid = len(binding.solid_cells) == 0
        if sel_reg_name is not None:
            rtag = binding.region_tags[str(sel_reg_name)]
            on_fluid = bool(binding.cell_tag_to_region[rtag].get("is_acoustic", False))
        obs = "pressure" if on_fluid else "displacement"

    if obs not in ("displacement", "velocity", "pressure", "particle_velocity"):
        raise ValueError(
            f"Unsupported unstructured sensor_observable {obs!r}; "
            "choose 'auto', 'displacement', 'velocity', 'pressure', or 'particle_velocity'"
        )
    on_fluid = obs in ("pressure", "particle_velocity")
    if on_fluid and len(binding.fluid_cells) == 0:
        raise ValueError(f"sensor_observable='{obs}' requires at least one acoustic fluid region")
    if (not on_fluid) and len(binding.solid_cells) == 0:
        raise ValueError(f"sensor_observable='{obs}' requires at least one solid region")

    coords = np.asarray(spec.sensors.coords, dtype=np.float64).reshape(-1, dim)
    cand_cells = binding.fluid_cells if on_fluid else binding.solid_cells

    if sel_reg_name is not None:
        rtag = binding.region_tags[str(sel_reg_name)]
        sensor_reg = binding.cell_tag_to_region[rtag]
        cand_cells = cand_cells[mesh.cell_tags[cand_cells] == rtag]
        if len(cand_cells) == 0 and len(coords) > 0:
            phase = "fluid" if on_fluid else "solid"
            raise ValueError(
                f"sensors.region='{sel_reg_name}' has no matching {phase} cells for "
                f"observable='{obs}'"
            )
    else:
        sensor_reg = next(
            r
            for r in binding.cell_tag_to_region.values()
            if bool(r.get("is_acoustic", False)) == on_fluid
        )

    return UnstructuredSensorSpec(
        dim=dim,
        observable=obs,
        on_fluid=on_fluid,
        coords=coords,
        primary_region=sensor_reg,
        candidate_cells=cand_cells,
    )


def locate_points_in_mesh_cells(
    centroids: np.ndarray,
    coords: np.ndarray,
    try_cell_fn: Callable[[int, np.ndarray], Any],
    bbox_hits_fn: Callable[[np.ndarray], np.ndarray],
    *,
    k_try: int,
    dim: int,
    phase_label: str,
) -> list[tuple[int, Any]]:
    """Locate each point in ``coords`` via KDTree top-k search plus lazy bbox fallback."""
    if len(coords) == 0:
        return []
    if len(centroids) == 0:
        raise ValueError(f"No matching {phase_label} cells available for sensor placement")

    tree = cKDTree(centroids)
    k = min(int(k_try), len(centroids))
    results: list[tuple[int, Any]] = []

    for si, pt in enumerate(coords):
        _, idxs = tree.query(pt, k=k)
        tried = np.atleast_1d(idxs)
        hit_idx = -1
        hit_val: Any = None
        for idx_np in tried:
            idx = int(idx_np)
            res = try_cell_fn(idx, pt)
            if res is not None:
                hit_idx = idx
                hit_val = res
                break
        if hit_val is None:
            tried_set = {int(i) for i in tried}
            for idx_np in bbox_hits_fn(pt):
                idx = int(idx_np)
                if idx in tried_set:
                    continue
                res = try_cell_fn(idx, pt)
                if res is not None:
                    hit_idx = idx
                    hit_val = res
                    break
        if hit_val is None:
            if dim == 3:
                raise ValueError(
                    f"3D sensor {si} at ({pt[0]:g}, {pt[1]:g}, {pt[2]:g}) m does not lie inside "
                    f"any matching {phase_label} cell"
                )
            raise ValueError(
                f"Sensor {si} at ({pt[0]:g}, {pt[1]:g}) m does not lie inside any "
                f"matching {phase_label} cell"
            )
        results.append((hit_idx, hit_val))

    return results


def resolve_unstructured_layout_params(
    cfg: Mapping[str, Any],
    mesh: UnstructuredMesh,
) -> tuple[float, float, float, float, float]:
    """Return ``(duration, mesh_frequency, plate_length, h_min, h_max)`` for an unstructured mesh."""
    f0 = float(cfg["f_center"])
    mesh_freq = float(cfg.get("max_frequency") or 3.0 * f0)
    bbox = mesh.quality.bbox
    if int(mesh.dim) == 3:
        plate_len = max(bbox[1] - bbox[0], bbox[3] - bbox[2], bbox[5] - bbox[4])
    else:
        plate_len = max(bbox[1] - bbox[0], bbox[3] - bbox[2])
    duration = float(cfg["duration"]) if cfg.get("duration") is not None else float(10.0 / f0)
    return (
        duration,
        mesh_freq,
        float(plate_len),
        float(mesh.quality.h_min),
        float(mesh.quality.h_max),
    )
