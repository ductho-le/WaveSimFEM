"""Pure-NumPy geometry, material-region, defect, sponge, and sensor specs for irregular 2D domains.

This module intentionally has zero Gmsh or GPU imports so configuration
validation, ``--dry-run`` checks, and unit tests remain lightweight and fast.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

MESH_SOURCES = ("layered", "msh", "cad", "parametric_defect")
ELEMENT_TYPES = ("quad", "triangle")
LUMPING_MODES = ("auto", "gll", "row_sum", "hrz", "cjt")
SOLID_BC_KINDS = ("free", "fixed", "roller_x", "roller_y")
FLUID_BC_KINDS = ("rigid", "pressure_release", "radiation")
SPONGE_TYPES = ("none", "box", "radial", "regions")
PARAMETRIC_GEOMETRIES = ("cylinder_in_fluid", "plate_with_defect", "irregular_cavity")

__all__ = [
    "ELEMENT_TYPES",
    "FLUID_BC_KINDS",
    "LUMPING_MODES",
    "MESH_SOURCES",
    "PARAMETRIC_GEOMETRIES",
    "SOLID_BC_KINDS",
    "SPONGE_TYPES",
    "BoundarySpec",
    "CrackSpec",
    "IrregularGeometrySpec",
    "PhysicalRegionSpec",
    "SensorLayoutSpec",
    "SpongeSpec",
    "generate_sensor_coordinates",
    "parse_irregular_spec",
    "validate_mesh_source",
]


@dataclass(frozen=True)
class PhysicalRegionSpec:
    """Mapping from one 2D Gmsh Physical Group to a normalized WaveSimFEM material."""

    name: str
    material: dict[str, Any]
    physical_tag: int | None = None


@dataclass(frozen=True)
class BoundarySpec:
    """Boundary condition bound to a named 1D Physical Group."""

    physical_group: str
    kind: str
    phase: str  # "solid" | "fluid"


@dataclass(frozen=True)
class CrackSpec:
    """Zero-thickness slit crack or delamination split via Gmsh ``Plugin(Crack)``."""

    name: str
    physical_group: str | None = None
    endpoints: tuple[tuple[float, float], tuple[float, float]] | None = None
    open_tips: str = "auto"  # "auto" | "both" | "start" | "end" | "none"
    fluid_bc: str = "rigid"


@dataclass(frozen=True)
class SpongeSpec:
    """Generalized quintic absorbing layer definition."""

    kind: str = "none"  # "none" | "box" | "radial" | "regions"
    # Box sponge: inner undamped [x_min, x_max] x [y_min, y_max] and per-side widths
    box_inner: tuple[float, float, float, float] | None = None
    box_widths: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # (L, R, B, T)
    # Radial sponge: center (cx, cy), inner radius r_in, outer radius r_out
    radial_center: tuple[float, float] = (0.0, 0.0)
    radial_r_in: float = 0.0
    radial_r_out: float = 0.0
    # Region-based sponge: physical surface names + distance_from physical curve + thickness
    region_names: tuple[str, ...] = ()
    distance_from: str | None = None
    region_thickness: float = 0.0


@dataclass(frozen=True)
class SensorLayoutSpec:
    """2D sensor coordinates and optional polar/line metadata."""

    coords: np.ndarray  # (N, 2) float64
    layout: str = "points"  # "points" | "line" | "circle" | "arc"
    angles: np.ndarray | None = None  # (N,) radians for circle/arc layouts
    center: tuple[float, float] | None = None
    radius: float | None = None
    observable: str = "auto"
    region: str | None = None


@dataclass(frozen=True)
class IrregularGeometrySpec:
    """Validated specification for a non-layered 2D mesh simulation."""

    mesh_source: str  # "msh" | "cad" | "parametric_defect"
    mesh_file: str | None
    element_type: str  # "quad" | "triangle"
    degree: int  # 1 | 2
    lumping: str  # "auto" | "gll" | "row_sum" | "hrz" | "cjt"
    cad_units: str  # "M" | "MM" | "CM" | ""
    unit_scale: float
    mesh_size: float | None
    defect_mesh_size: float | None
    save_mesh: bool
    regions: tuple[PhysicalRegionSpec, ...]
    solid_boundaries: tuple[BoundarySpec, ...]
    fluid_boundaries: tuple[BoundarySpec, ...]
    cracks: tuple[CrackSpec, ...]
    sponge: SpongeSpec
    sensors: SensorLayoutSpec
    parametric: dict[str, Any] = field(default_factory=dict)
    region_surfaces: dict[str, tuple[int, ...]] = field(default_factory=dict)
    boundary_curves: dict[str, tuple[int, ...]] = field(default_factory=dict)


_LENGTH_UNITS = {
    "m": 1.0,
    "cm": 1e-2,
    "mm": 1e-3,
    "um": 1e-6,
    "µm": 1e-6,
    "μm": 1e-6,
}


def _parse_length(val: Any, label: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{label} must be a length quantity, got {val!r}")
    if isinstance(val, str):
        text = val.strip()
        for suffix, scale in sorted(_LENGTH_UNITS.items(), key=lambda kv: -len(kv[0])):
            if text.endswith(suffix):
                num_part = text[: -len(suffix)].strip()
                try:
                    out = float(num_part) * scale
                    break
                except ValueError:
                    pass
        else:
            out = float(text)
    else:
        out = float(val)
    if not np.isfinite(out):
        raise ValueError(f"{label} must be finite, got {val!r}")
    return out


def _as_length(val: Any, label: str, *, allow_zero: bool = False) -> float:
    out = _parse_length(val, label)
    if allow_zero:
        if out < 0.0:
            raise ValueError(f"{label} must be non-negative, got {out}")
    elif out <= 0.0:
        raise ValueError(f"{label} must be positive, got {out}")
    return out


def _as_point2(val: Any, label: str) -> tuple[float, float]:
    if isinstance(val, (str, bytes, Mapping)) or np.shape(val) != (2,):
        raise ValueError(f"{label} must be a 2-element [x, y] coordinate pair")
    x = _parse_length(val[0], f"{label}[0]")
    y = _parse_length(val[1], f"{label}[1]")
    return (x, y)


def validate_mesh_source(value: Any) -> str:
    """Normalize and validate ``mesh.source``."""
    src = str(value if value is not None else "layered").strip().lower().replace("-", "_")
    if src not in MESH_SOURCES:
        raise ValueError(f"mesh.source must be one of {MESH_SOURCES}, got {value!r}")
    return src


_VALID_OBSERVABLES = ("auto", "displacement", "velocity", "pressure", "particle_velocity")


def _require_keys(data: Mapping[str, Any], section: str, *keys: str) -> None:
    for key in keys:
        if data.get(key) is None:
            raise ValueError(f"{section}.{key} is required")


def _sensor_count(n_pts: Any, label: str) -> int:
    if (
        isinstance(n_pts, (bool, np.bool_))
        or not isinstance(n_pts, (int, np.integer, float, np.floating))
        or not np.isfinite(n_pts)
        or n_pts < 1
        or int(n_pts) != n_pts
    ):
        raise ValueError(f"{label} must be a positive integer, got {n_pts!r}")
    return int(n_pts)


def generate_sensor_coordinates(
    cfg: Mapping[str, Any],
) -> SensorLayoutSpec:
    """Resolve 2D sensor coordinates from ``sensors.points`` or ``sensors.layout``."""
    observable = str(cfg.get("sensor_observable", "auto")).strip().lower()
    if observable not in _VALID_OBSERVABLES:
        raise ValueError(
            f"sensors.observable must be one of {_VALID_OBSERVABLES}, got {observable!r}"
        )
    region = cfg.get("sensor_region")
    region_str = str(region) if region is not None else None

    points_raw = cfg.get("sensor_points")
    layout_raw = cfg.get("sensor_layout")

    if points_raw is not None and layout_raw is not None:
        raise ValueError("Specify either sensors.points or sensors.layout")
    if points_raw is not None:
        pts = np.asarray(
            [_as_point2(p, f"sensors.points[{i}]") for i, p in enumerate(points_raw)],
            dtype=np.float64,
        )
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) == 0:
            raise ValueError("sensors.points must be a non-empty list of [x, y] pairs")
        return SensorLayoutSpec(
            coords=pts,
            layout="points",
            observable=observable,
            region=region_str,
        )

    if layout_raw is not None:
        if not isinstance(layout_raw, Mapping):
            raise ValueError("sensors.layout must be a mapping")
        kind = str(layout_raw.get("type", "line")).strip().lower()
        raw_n = layout_raw.get("n_sensors")
        if raw_n is None:
            raw_n = cfg.get("n_sensors")
        n_pts = 32 if raw_n is None else raw_n
        n_pts = _sensor_count(n_pts, "sensors.layout.n_sensors")

        if kind in ("circle", "arc"):
            center = _as_point2(layout_raw.get("center", [0.0, 0.0]), "sensors.layout.center")
            _require_keys(layout_raw, "sensors.layout", "radius")
            radius = _as_length(layout_raw["radius"], "sensors.layout.radius")
            start_deg = float(layout_raw.get("start_deg", 0.0))
            end_deg = float(layout_raw.get("end_deg", 180.0))
            if not (np.isfinite(start_deg) and np.isfinite(end_deg)):
                raise ValueError("sensors.layout angles must be finite")
            if kind == "circle":
                angles = np.deg2rad(start_deg) + np.linspace(
                    0.0, 2.0 * np.pi, n_pts, endpoint=False, dtype=np.float64
                )
            else:
                angles = np.deg2rad(np.linspace(start_deg, end_deg, n_pts, dtype=np.float64))
            coords = np.column_stack(
                [
                    center[0] + radius * np.cos(angles),
                    center[1] + radius * np.sin(angles),
                ]
            )
            return SensorLayoutSpec(
                coords=coords,
                layout=kind,
                angles=angles,
                center=center,
                radius=radius,
                observable=observable,
                region=region_str,
            )

        if kind == "line":
            _require_keys(layout_raw, "sensors.layout", "start", "end")
            start = _as_point2(layout_raw["start"], "sensors.layout.start")
            end = _as_point2(layout_raw["end"], "sensors.layout.end")
            t = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
            coords = np.column_stack(
                [
                    start[0] + t * (end[0] - start[0]),
                    start[1] + t * (end[1] - start[1]),
                ]
            )
            return SensorLayoutSpec(
                coords=coords,
                layout="line",
                observable=observable,
                region=region_str,
            )

        raise ValueError(
            f"Unknown sensors.layout.type {kind!r}; choose from ('line', 'circle', 'arc')"
        )

    # Fallback: construct 1D horizontal sensor line from standard layered keys if provided
    if cfg.get("n_sensors") is not None and cfg.get("sensor_y") is not None:
        n_sensors = _sensor_count(cfg["n_sensors"], "sensors.n_sensors")
        sx0 = float(cfg.get("source_x") or 0.0) + float(cfg.get("sensor_offset") or 0.0)
        pitch = float(cfg.get("sensor_pitch") or 0.0)
        y = float(cfg["sensor_y"])
        if not np.isfinite([sx0, pitch, y]).all() or (n_sensors > 1 and pitch <= 0):
            raise ValueError("Sensor line requires finite coordinates and positive sensor_pitch")
        xs = sx0 + np.arange(n_sensors, dtype=np.float64) * pitch
        ys = np.full_like(xs, y)
        return SensorLayoutSpec(
            coords=np.column_stack([xs, ys]),
            layout="line",
            observable=observable,
            region=region_str,
        )

    return SensorLayoutSpec(
        coords=np.zeros((0, 2), dtype=np.float64),
        layout="points",
        observable=observable,
        region=region_str,
    )


def _parse_sponge_spec(cfg: Mapping[str, Any]) -> SpongeSpec:
    kind = str(cfg.get("absorb_type") or "none").strip().lower()
    if kind not in SPONGE_TYPES:
        raise ValueError(f"absorbing_boundaries.type must be one of {SPONGE_TYPES}, got {kind!r}")
    if kind == "none":
        return SpongeSpec(kind="none")
    if kind == "radial":
        rad = cfg.get("absorb_radial")
        if not isinstance(rad, Mapping):
            raise ValueError(
                "absorbing_boundaries.type='radial' requires absorbing_boundaries.radial "
                "with keys 'center', 'r_in', and 'r_out'"
            )
        center = _as_point2(rad.get("center", [0.0, 0.0]), "absorbing_boundaries.radial.center")
        _require_keys(rad, "absorbing_boundaries.radial", "r_in", "r_out")
        r_in = _as_length(rad["r_in"], "absorbing_boundaries.radial.r_in", allow_zero=True)
        r_out = _as_length(rad["r_out"], "absorbing_boundaries.radial.r_out")
        if r_out <= r_in:
            raise ValueError(
                f"absorbing_boundaries.radial requires r_out > r_in (got {r_in} >= {r_out})"
            )
        return SpongeSpec(
            kind="radial",
            radial_center=center,
            radial_r_in=r_in,
            radial_r_out=r_out,
        )
    if kind == "box":
        box = cfg.get("absorb_box")
        if not isinstance(box, Mapping):
            raise ValueError(
                "absorbing_boundaries.type='box' requires absorbing_boundaries.box "
                "with keys 'x_min', 'x_max', 'y_min', 'y_max' and side widths"
            )
        _require_keys(box, "absorbing_boundaries.box", "x_min", "x_max", "y_min", "y_max")
        x0 = _parse_length(box["x_min"], "absorbing_boundaries.box.x_min")
        x1 = _parse_length(box["x_max"], "absorbing_boundaries.box.x_max")
        y0 = _parse_length(box["y_min"], "absorbing_boundaries.box.y_min")
        y1 = _parse_length(box["y_max"], "absorbing_boundaries.box.y_max")
        if x1 <= x0 or y1 <= y0:
            raise ValueError("absorbing_boundaries.box requires x_max > x_min and y_max > y_min")
        w_l = _as_length(box.get("left", 0.0), "absorbing_boundaries.box.left", allow_zero=True)
        w_r = _as_length(box.get("right", 0.0), "absorbing_boundaries.box.right", allow_zero=True)
        w_b = _as_length(box.get("bottom", 0.0), "absorbing_boundaries.box.bottom", allow_zero=True)
        w_t = _as_length(box.get("top", 0.0), "absorbing_boundaries.box.top", allow_zero=True)
        return SpongeSpec(
            kind="box",
            box_inner=(x0, x1, y0, y1),
            box_widths=(w_l, w_r, w_b, w_t),
        )
    # kind == "regions"
    reg = cfg.get("absorb_regions")
    if not isinstance(reg, Mapping):
        raise ValueError(
            "absorbing_boundaries.type='regions' requires absorbing_boundaries.regions "
            "with keys 'names', 'distance_from', and 'thickness'"
        )
    names_raw = reg.get("names")
    if not names_raw or isinstance(names_raw, (str, bytes)):
        raise ValueError("absorbing_boundaries.regions.names must be a non-empty list of strings")
    names = tuple(str(n) for n in names_raw)
    _require_keys(reg, "absorbing_boundaries.regions", "distance_from", "thickness")
    dist_from = str(reg["distance_from"])
    thickness = _as_length(reg["thickness"], "absorbing_boundaries.regions.thickness")
    return SpongeSpec(
        kind="regions",
        region_names=names,
        distance_from=dist_from,
        region_thickness=thickness,
    )


def _parse_cracks(raw_cracks: Any) -> tuple[CrackSpec, ...]:
    if not raw_cracks:
        return ()
    if isinstance(raw_cracks, (str, bytes, Mapping)):
        raise ValueError("structure.cracks must be a list of crack specifications")
    specs: list[CrackSpec] = []
    for i, item in enumerate(raw_cracks):
        if not isinstance(item, Mapping):
            raise ValueError(f"structure.cracks[{i}] must be a mapping")
        name = str(item.get("name", f"crack_{i}"))
        pg = item.get("physical_group")
        ep_raw = item.get("endpoints")
        endpoints: tuple[tuple[float, float], tuple[float, float]] | None = None
        if ep_raw is not None:
            if len(ep_raw) != 2:
                raise ValueError(f"Crack '{name}' endpoints must be [[x0, y0], [x1, y1]]")
            p0 = _as_point2(ep_raw[0], f"crack '{name}' start")
            p1 = _as_point2(ep_raw[1], f"crack '{name}' end")
            endpoints = (p0, p1)
        if pg is None and endpoints is None:
            raise ValueError(f"Crack '{name}' must specify 'physical_group' or 'endpoints'")
        open_tips = str(item.get("open_tips", "auto")).strip().lower()
        if open_tips not in ("auto", "both", "start", "end", "none"):
            raise ValueError(
                f"Crack '{name}' open_tips must be auto|both|start|end|none, got {open_tips!r}"
            )
        fluid_bc = str(item.get("fluid_bc", "rigid")).strip().lower()
        if fluid_bc not in ("rigid", "pressure_release"):
            raise ValueError(f"Crack '{name}' fluid_bc must be rigid|pressure_release")
        specs.append(
            CrackSpec(
                name=name,
                physical_group=str(pg) if pg is not None else None,
                endpoints=endpoints,
                open_tips=open_tips,
                fluid_bc=fluid_bc,
            )
        )
    return tuple(specs)


def parse_irregular_spec(
    cfg: Mapping[str, Any],
    regions_normalized: list[dict[str, Any]],
) -> IrregularGeometrySpec:
    """Build a validated :class:`IrregularGeometrySpec` from resolved config + material regions."""
    mesh_source = validate_mesh_source(cfg.get("mesh_source", "layered"))
    if mesh_source == "layered":
        raise ValueError("parse_irregular_spec requires mesh_source != 'layered'")

    mesh_file = cfg.get("mesh_file")
    if mesh_source in ("msh", "cad") and not mesh_file:
        raise ValueError(f"mesh.source='{mesh_source}' requires mesh.file pointing to the input")
    mesh_file_str = str(mesh_file) if mesh_file is not None else None

    element_type = str(cfg.get("element_type", "quad")).strip().lower()
    if element_type not in ELEMENT_TYPES:
        raise ValueError(f"mesh.element_type must be one of {ELEMENT_TYPES}, got {element_type!r}")

    degree = int(cfg.get("degree", 2))
    if degree not in (1, 2):
        raise ValueError(f"Unstructured mesh supports degree 1 or 2, got {degree}")

    lumping = str(cfg.get("lumping", "auto")).strip().lower()
    if lumping not in LUMPING_MODES:
        raise ValueError(f"mesh.lumping must be one of {LUMPING_MODES}, got {lumping!r}")
    if element_type == "triangle" and degree == 2 and lumping == "row_sum":
        raise ValueError(
            "Row-sum mass lumping is invalid on P2 triangles (zero vertex weights); "
            "use mesh.lumping='hrz' (or 'auto')."
        )
    if element_type == "triangle" and lumping == "gll":
        raise ValueError(
            "GLL mass lumping applies to quadrilateral elements only; "
            "use mesh.lumping='hrz', 'cjt' (P2), 'row_sum' (P1), or 'auto' for triangles."
        )
    if lumping == "cjt" and not (element_type == "triangle" and degree == 2):
        raise ValueError(
            "CJT mass lumping requires triangle elements with degree=2 "
            f"(got element_type={element_type!r}, degree={degree})."
        )

    cad_units = str(cfg.get("cad_units", "M")).strip().upper()
    if cad_units not in ("M", "MM", "CM", ""):
        raise ValueError(f"mesh.cad_units must be 'M', 'MM', 'CM', or '', got {cad_units!r}")
    unit_scale = float(cfg.get("unit_scale", 1.0))
    if not np.isfinite(unit_scale) or unit_scale <= 0.0:
        raise ValueError(f"mesh.unit_scale must be positive, got {unit_scale!r}")

    mesh_size = (
        _as_length(cfg["mesh_size"], "mesh.mesh_size") if cfg.get("mesh_size") is not None else None
    )
    defect_mesh_size = (
        _as_length(cfg["defect_mesh_size"], "mesh.defect_mesh_size")
        if cfg.get("defect_mesh_size") is not None
        else None
    )
    save_mesh = cfg.get("save_mesh", False)
    if not isinstance(save_mesh, (bool, np.bool_)):
        raise ValueError("mesh.save_mesh must be true or false")

    def _entity_map(key: str) -> dict[str, tuple[int, ...]]:
        raw = cfg.get(key)
        if raw is None:
            raw = {}
        if not isinstance(raw, Mapping):
            raise ValueError(f"mesh.{key} must map names to lists of CAD entity tags")
        result = {}
        for name, tags in raw.items():
            if not isinstance(tags, (list, tuple)) or not tags:
                raise ValueError(f"mesh.{key}[{name!r}] must be a non-empty list of entity tags")
            if any(isinstance(t, bool) or not isinstance(t, int) or t < 1 for t in tags):
                raise ValueError(f"mesh.{key}[{name!r}] requires positive integer entity tags")
            result[str(name)] = tuple(tags)
        if result and mesh_source != "cad":
            raise ValueError(f"mesh.{key} applies only to mesh.source='cad'")
        return result

    region_surfaces = _entity_map("region_surfaces")
    boundary_curves = _entity_map("boundary_curves")

    region_specs: list[PhysicalRegionSpec] = []
    for reg in regions_normalized:
        raw_tag = reg.get("physical_tag")
        region_specs.append(
            PhysicalRegionSpec(
                name=str(reg["name"]),
                material=dict(reg),
                physical_tag=int(raw_tag) if raw_tag is not None else None,
            )
        )

    if len({r.name for r in region_specs}) != len(region_specs):
        raise ValueError("Duplicate material region name in structure.regions")
    explicit_tags = [r.physical_tag for r in region_specs if r.physical_tag is not None]
    if len(set(explicit_tags)) != len(explicit_tags):
        raise ValueError("Duplicate physical_tag in structure.regions")

    solid_bcs: list[BoundarySpec] = []
    raw_solid_bcs = cfg.get("solid_boundaries") or {}
    if not isinstance(raw_solid_bcs, Mapping):
        raise ValueError("solid_boundaries must map 1D Physical Group names to boundary kinds")
    for pg_name, kind_raw in raw_solid_bcs.items():
        kind = str(kind_raw).strip().lower()
        if kind not in SOLID_BC_KINDS:
            raise ValueError(
                f"solid_boundaries['{pg_name}'] must be one of {SOLID_BC_KINDS}, got {kind_raw!r}"
            )
        solid_bcs.append(BoundarySpec(physical_group=str(pg_name), kind=kind, phase="solid"))

    fluid_bcs: list[BoundarySpec] = []
    raw_fluid_bcs = cfg.get("acoustic_boundaries")
    if raw_fluid_bcs is None:
        raw_fluid_bcs = {}
    if not isinstance(raw_fluid_bcs, Mapping):
        raise ValueError("acoustic_boundaries must map 1D Physical Group names to boundary kinds")
    for pg_name, kind_raw in raw_fluid_bcs.items():
        if kind_raw is None:
            continue
        kind = str(kind_raw).strip().lower()
        if kind not in FLUID_BC_KINDS:
            raise ValueError(
                f"acoustic_boundaries['{pg_name}'] must be one of {FLUID_BC_KINDS}, "
                f"got {kind_raw!r}"
            )
        fluid_bcs.append(BoundarySpec(physical_group=str(pg_name), kind=kind, phase="fluid"))

    cracks = _parse_cracks(cfg.get("cracks"))
    for crack in cracks:
        if mesh_source == "msh" and crack.physical_group is None:
            raise ValueError(f"MSH crack '{crack.name}' requires an embedded physical_group")
        if mesh_source == "parametric_defect":
            geom = (cfg.get("parametric") or {}).get("geometry")
            if geom != "plate_with_defect":
                raise ValueError("Parametric cracks are supported only by plate_with_defect")
            if crack.endpoints is None:
                raise ValueError(f"Parametric crack '{crack.name}' requires endpoints")
        if crack.fluid_bc == "pressure_release":
            fluid_bcs.append(
                BoundarySpec(crack.physical_group or crack.name, "pressure_release", "fluid")
            )
    sponge = _parse_sponge_spec(cfg)
    sensors = generate_sensor_coordinates(cfg)
    parametric = dict(cfg.get("parametric") or {})
    if mesh_source == "parametric_defect":
        geom_name = str(parametric.get("geometry", "plate_with_defect")).strip().lower()
        if geom_name not in PARAMETRIC_GEOMETRIES:
            raise ValueError(
                f"structure.parametric.geometry must be one of {PARAMETRIC_GEOMETRIES}, "
                f"got {geom_name!r}"
            )
        if geom_name == "cylinder_in_fluid":
            _require_keys(parametric, "structure.parametric", "radius_cylinder", "radius_outer")
        elif geom_name == "plate_with_defect":
            _require_keys(parametric, "structure.parametric", "length", "thickness")
        parametric["geometry"] = geom_name

    return IrregularGeometrySpec(
        mesh_source=mesh_source,
        mesh_file=mesh_file_str,
        element_type=element_type,
        degree=degree,
        lumping=lumping,
        cad_units=cad_units,
        unit_scale=unit_scale,
        mesh_size=mesh_size,
        defect_mesh_size=defect_mesh_size,
        save_mesh=bool(save_mesh),
        regions=tuple(region_specs),
        solid_boundaries=tuple(solid_bcs),
        fluid_boundaries=tuple(fluid_bcs),
        cracks=cracks,
        sponge=sponge,
        sensors=sensors,
        parametric=parametric,
        region_surfaces=region_surfaces,
        boundary_curves=boundary_curves,
    )
