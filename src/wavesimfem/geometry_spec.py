"""Pure-NumPy geometry, material-region, defect, sponge, and sensor specs for irregular 2D/3D domains.

This module intentionally has zero Gmsh or GPU imports so configuration
validation, ``--dry-run`` checks, and unit tests remain lightweight and fast.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from wavesimfem.errors import ConfigError

_MAX_SENSOR_COUNT = 1_000_000
_MAX_TAG_INT = 2**31 - 1

MESH_SOURCES = ("layered", "msh", "cad", "parametric_defect")
ELEMENT_TYPES = ("quad", "triangle")
ELEMENT_TYPES_3D = ("tet", "hex")
LUMPING_MODES = ("auto", "gll", "row_sum", "hrz", "cjt")
SOLID_BC_KINDS = ("free", "fixed", "roller_x", "roller_y")
SOLID_BC_KINDS_3D = ("free", "fixed", "roller_x", "roller_y", "roller_z", "periodic")
FLUID_BC_KINDS = ("rigid", "pressure_release", "radiation")
FLUID_BC_KINDS_3D = ("rigid", "pressure_release", "radiation", "periodic")
SPONGE_TYPES = ("none", "box", "radial", "regions")
SPONGE_TYPES_3D = ("none", "box", "radial", "spherical", "cylindrical", "regions")
PARAMETRIC_GEOMETRIES = ("cylinder_in_fluid", "plate_with_defect", "irregular_cavity")
PARAMETRIC_GEOMETRIES_3D = ("sphere_in_fluid", "plate_with_defect_3d", "irregular_cavity_3d")

_PARAMETRIC_ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "sphere_in_fluid": frozenset(
        {
            "geometry",
            "radius_sphere",
            "radius_outer",
            "radius_inner_sponge",
            "center",
            "h_sphere",
            "h_fluid",
            "h_mesh",
            "h_outer",
        }
    ),
    "plate_with_defect_3d": frozenset(
        {"geometry", "length", "thickness", "width", "h_mesh", "h_defect", "defect"}
    ),
    "irregular_cavity_3d": frozenset(
        {"geometry", "width", "height", "depth", "interface_amplitude", "h_mesh"}
    ),
    "cylinder_in_fluid": frozenset(
        {
            "geometry",
            "radius_cylinder",
            "radius_outer",
            "radius_inner_sponge",
            "center",
            "h_cylinder",
            "h_fluid",
            "h_mesh",
            "h_outer",
        }
    ),
    "plate_with_defect": frozenset(
        {"geometry", "length", "thickness", "h_mesh", "h_defect", "defect"}
    ),
    "irregular_cavity": frozenset({"geometry", "width", "height", "interface_amplitude", "h_mesh"}),
}

__all__ = [
    "ELEMENT_TYPES",
    "ELEMENT_TYPES_3D",
    "FLUID_BC_KINDS",
    "FLUID_BC_KINDS_3D",
    "LUMPING_MODES",
    "MESH_SOURCES",
    "PARAMETRIC_GEOMETRIES",
    "PARAMETRIC_GEOMETRIES_3D",
    "SOLID_BC_KINDS",
    "SOLID_BC_KINDS_3D",
    "SPONGE_TYPES",
    "SPONGE_TYPES_3D",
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
    """Mapping from one 2D or 3D Gmsh Physical Group to a normalized WaveSimFEM material."""

    name: str
    material: dict[str, Any]
    physical_tag: int | None = None


@dataclass(frozen=True)
class BoundarySpec:
    """Boundary condition bound to a named boundary Physical Group (1D in 2D, 2D in 3D)."""

    physical_group: str
    kind: str
    phase: str  # "solid" | "fluid"


@dataclass(frozen=True)
class CrackSpec:
    """Zero-thickness slit crack or planar delamination split via Gmsh ``Plugin(Crack)``."""

    name: str
    physical_group: str | None = None
    endpoints: tuple[tuple[float, float], tuple[float, float]] | None = None
    open_tips: str = "auto"  # "auto" | "both" | "start" | "end" | "none"
    fluid_bc: str = "rigid"
    # 3D planar / penny-shaped crack parameters (used when dim == 3)
    center: tuple[float, float, float] | None = None
    radius: float | None = None
    normal: tuple[float, float, float] | None = None
    polygon: tuple[tuple[float, float, float], ...] | None = None


@dataclass(frozen=True)
class SpongeSpec:
    """Generalized quintic absorbing layer definition (2D or 3D)."""

    kind: str = "none"  # "none" | "box" | "radial" | "spherical" | "cylindrical" | "regions"
    # Box sponge: 2D (x0, x1, y0, y1) or 3D (x0, x1, y0, y1, z0, z1)
    box_inner: tuple[float, ...] | None = None
    box_widths: tuple[float, ...] = (
        0.0,
        0.0,
        0.0,
        0.0,
    )  # (L, R, B, T) or (L, R, B, T, Back, Front)
    # Radial / spherical / cylindrical sponge
    radial_center: tuple[float, ...] = (0.0, 0.0)
    radial_r_in: float = 0.0
    radial_r_out: float = 0.0
    # Region-based sponge: physical region names + distance_from boundary group + thickness
    region_names: tuple[str, ...] = ()
    distance_from: str | None = None
    region_thickness: float = 0.0
    cylindrical_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    dim: int = 2


@dataclass(frozen=True)
class SensorLayoutSpec:
    """2D or 3D sensor coordinates and optional polar/spherical/grid metadata."""

    coords: np.ndarray  # (N, dim) float64
    layout: str = "points"  # "points" | "line" | "grid" | "circle" | "arc" | "sphere"
    angles: np.ndarray | None = None  # (N,) radians (polar theta for circle/arc/sphere)
    center: tuple[float, ...] | None = None
    radius: float | None = None
    observable: str = "auto"
    region: str | None = None
    grid_shape: tuple[int, int] | None = None
    phi: np.ndarray | None = None  # (N,) radians azimuth for 3D sphere layouts
    dim: int = 2


@dataclass(frozen=True)
class IrregularGeometrySpec:
    """Validated specification for a non-layered 2D or 3D mesh simulation."""

    mesh_source: str  # "msh" | "cad" | "parametric_defect"
    mesh_file: str | None
    element_type: str  # 2D: "quad"|"triangle"; 3D: "tet"|"hex"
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
    dim: int = 2
    region_volumes: dict[str, tuple[int, ...]] = field(default_factory=dict)
    boundary_surfaces: dict[str, tuple[int, ...]] = field(default_factory=dict)


_LENGTH_UNITS = {
    "m": 1.0,
    "cm": 1e-2,
    "mm": 1e-3,
    "um": 1e-6,
    "µm": 1e-6,
    "μm": 1e-6,
}


def _as_finite_float(val: Any, label: str, *, positive: bool = False) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise ConfigError(f"{label} must be a finite number, got {val!r}")
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError):
        raise ConfigError(f"{label} must be a finite number, got {val!r}") from None
    if not np.isfinite(out):
        raise ConfigError(f"{label} must be finite, got {val!r}")
    if positive and out <= 0.0:
        raise ConfigError(f"{label} must be positive, got {out}")
    return out


def _parse_length(val: Any, label: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise ConfigError(f"{label} must be a length quantity, got {val!r}")
    if isinstance(val, str):
        text = val.strip()
        parsed_val: float | None = None
        for suffix, scale in sorted(_LENGTH_UNITS.items(), key=lambda kv: -len(kv[0])):
            if text.endswith(suffix):
                num_part = text[: -len(suffix)].strip()
                with contextlib.suppress(ValueError):
                    parsed_val = float(num_part) * scale
                    break
        if parsed_val is not None:
            out = parsed_val
        else:
            try:
                out = float(text)
            except ValueError:
                raise ConfigError(f"{label} must be a length quantity, got {val!r}") from None
    else:
        try:
            out = float(val)
        except (TypeError, ValueError, OverflowError):
            raise ConfigError(f"{label} must be a length quantity, got {val!r}") from None
    if not np.isfinite(out):
        raise ConfigError(f"{label} must be finite, got {val!r}")
    return out


def _as_length(val: Any, label: str, *, allow_zero: bool = False) -> float:
    out = _parse_length(val, label)
    if allow_zero:
        if out < 0.0:
            raise ConfigError(f"{label} must be non-negative, got {out}")
    elif out <= 0.0:
        raise ConfigError(f"{label} must be positive, got {out}")
    return out


def _as_point2(val: Any, label: str) -> tuple[float, float]:
    if (
        not isinstance(val, (list, tuple, np.ndarray))
        or (isinstance(val, np.ndarray) and val.ndim != 1)
        or len(val) != 2
    ):
        raise ConfigError(f"{label} must be a 2-element [x, y] coordinate pair")
    x = _parse_length(val[0], f"{label}[0]")
    y = _parse_length(val[1], f"{label}[1]")
    return (x, y)


def _as_point3(val: Any, label: str) -> tuple[float, float, float]:
    if (
        not isinstance(val, (list, tuple, np.ndarray))
        or (isinstance(val, np.ndarray) and val.ndim != 1)
        or len(val) != 3
    ):
        raise ConfigError(f"{label} must be a 3-element [x, y, z] coordinate triple")
    x = _parse_length(val[0], f"{label}[0]")
    y = _parse_length(val[1], f"{label}[1]")
    z = _parse_length(val[2], f"{label}[2]")
    return (x, y, z)


def _as_unit_vec3(val: Any, label: str) -> tuple[float, float, float]:
    v = np.asarray(_as_point3(val, label), dtype=np.float64)
    nrm = float(np.linalg.norm(v))
    if not np.isfinite(nrm) or nrm <= 0.0:
        raise ConfigError(f"{label} must be a finite non-zero 3D vector")
    v = v / nrm
    return (float(v[0]), float(v[1]), float(v[2]))


def _orthonormal_basis_from_normal(
    normal: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    n = np.asarray(normal, dtype=np.float64)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, ref)
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(n, e1)
    return e1, e2


def validate_mesh_source(value: Any) -> str:
    """Normalize and validate ``mesh.source``."""
    src = str(value if value is not None else "layered").strip().lower().replace("-", "_")
    if src not in MESH_SOURCES:
        raise ValueError(f"mesh.source must be one of {MESH_SOURCES}, got {value!r}")
    return src


_VALID_OBSERVABLES = (
    "auto",
    "displacement",
    "velocity",
    "pressure",
    "particle_velocity",
    "darcy_velocity",
)


def _require_keys(data: Mapping[str, Any], section: str, *keys: str) -> None:
    for key in keys:
        if data.get(key) is None:
            raise ValueError(f"{section}.{key} is required")


def _sensor_count(n_pts: Any, label: str) -> int:
    if isinstance(n_pts, (bool, np.bool_)):
        raise ConfigError(f"{label} must be a positive integer, got {n_pts!r}")
    if isinstance(n_pts, (int, np.integer)):
        iv = int(n_pts)
    elif isinstance(n_pts, (float, np.floating)):
        fv = float(n_pts)
        if not math.isfinite(fv) or not fv.is_integer():
            raise ConfigError(f"{label} must be a positive integer, got {n_pts!r}")
        if fv < 1 or fv > _MAX_SENSOR_COUNT:
            raise ConfigError(
                f"{label} must be an integer in [1, {_MAX_SENSOR_COUNT}], got {n_pts!r}"
            )
        iv = int(fv)
    else:
        raise ConfigError(f"{label} must be a positive integer, got {n_pts!r}")
    if iv < 1 or iv > _MAX_SENSOR_COUNT:
        raise ConfigError(f"{label} must be an integer in [1, {_MAX_SENSOR_COUNT}], got {n_pts!r}")
    return iv


def generate_sensor_coordinates(
    cfg: Mapping[str, Any],
) -> SensorLayoutSpec:
    """Resolve 2D or 3D sensor coordinates from ``sensors.points`` or ``sensors.layout``."""
    dim = int(cfg.get("dimension", 2))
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
        if (
            not isinstance(points_raw, (list, tuple, np.ndarray))
            or (isinstance(points_raw, np.ndarray) and points_raw.ndim != 2)
            or len(points_raw) == 0
        ):
            raise ConfigError(
                f"sensors.points must be a non-empty list of {dim}-element coordinate lists"
            )
        parser = _as_point3 if dim == 3 else _as_point2
        pts = np.asarray(
            [parser(p, f"sensors.points[{i}]") for i, p in enumerate(points_raw)],
            dtype=np.float64,
        )
        if pts.ndim != 2 or pts.shape[1] != dim or len(pts) == 0:
            raise ConfigError(
                f"sensors.points must be a non-empty list of {dim}-element coordinate lists"
            )
        return SensorLayoutSpec(
            coords=pts,
            layout="points",
            observable=observable,
            region=region_str,
            dim=dim,
        )

    if layout_raw is not None:
        if not isinstance(layout_raw, Mapping):
            raise ValueError("sensors.layout must be a mapping")
        kind = str(layout_raw.get("type", "line")).strip().lower()
        raw_n = layout_raw.get("n_sensors")
        if raw_n is None:
            raw_n = cfg.get("n_sensors")
        n_pts = 32 if raw_n is None else raw_n

        if kind in ("circle", "arc"):
            n_pts = _sensor_count(n_pts, "sensors.layout.n_sensors")
            _require_keys(layout_raw, "sensors.layout", "radius")
            radius = _as_length(layout_raw["radius"], "sensors.layout.radius")
            start_deg = _as_finite_float(
                layout_raw.get("start_deg", 0.0), "sensors.layout.start_deg"
            )
            end_deg = _as_finite_float(layout_raw.get("end_deg", 180.0), "sensors.layout.end_deg")
            if kind == "circle":
                angles = np.deg2rad(start_deg) + np.linspace(
                    0.0, 2.0 * np.pi, n_pts, endpoint=False, dtype=np.float64
                )
            else:
                angles = np.deg2rad(np.linspace(start_deg, end_deg, n_pts, dtype=np.float64))
            if dim == 3:
                center3 = _as_point3(
                    layout_raw.get("center", [0.0, 0.0, 0.0]), "sensors.layout.center"
                )
                normal = _as_unit_vec3(
                    layout_raw.get("normal", [0.0, 0.0, 1.0]), "sensors.layout.normal"
                )
                e1, e2 = _orthonormal_basis_from_normal(normal)
                c_vec = np.asarray(center3, dtype=np.float64)
                coords = c_vec[None, :] + radius * (
                    np.cos(angles)[:, None] * e1[None, :] + np.sin(angles)[:, None] * e2[None, :]
                )
                if not np.isfinite(coords).all():
                    raise ConfigError("sensors.layout coordinates overflowed")
                return SensorLayoutSpec(
                    coords=coords,
                    layout=kind,
                    angles=angles,
                    center=center3,
                    radius=radius,
                    observable=observable,
                    region=region_str,
                    dim=3,
                )
            center = _as_point2(layout_raw.get("center", [0.0, 0.0]), "sensors.layout.center")
            coords = np.column_stack(
                [
                    center[0] + radius * np.cos(angles),
                    center[1] + radius * np.sin(angles),
                ]
            )
            if not np.isfinite(coords).all():
                raise ConfigError("sensors.layout coordinates overflowed")
            return SensorLayoutSpec(
                coords=coords,
                layout=kind,
                angles=angles,
                center=center,
                radius=radius,
                observable=observable,
                region=region_str,
                dim=2,
            )

        if kind == "line":
            n_pts = _sensor_count(n_pts, "sensors.layout.n_sensors")
            _require_keys(layout_raw, "sensors.layout", "start", "end")
            t = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
            if dim == 3:
                s3 = np.asarray(_as_point3(layout_raw["start"], "sensors.layout.start"))
                e3 = np.asarray(_as_point3(layout_raw["end"], "sensors.layout.end"))
                coords = s3[None, :] + t[:, None] * (e3 - s3)[None, :]
            else:
                start = _as_point2(layout_raw["start"], "sensors.layout.start")
                end = _as_point2(layout_raw["end"], "sensors.layout.end")
                coords = np.column_stack(
                    [
                        start[0] + t * (end[0] - start[0]),
                        start[1] + t * (end[1] - start[1]),
                    ]
                )
            if not np.isfinite(coords).all():
                raise ConfigError("sensors.layout.line coordinates overflowed")
            return SensorLayoutSpec(
                coords=coords,
                layout="line",
                observable=observable,
                region=region_str,
                dim=dim,
            )

        if kind == "grid":
            if dim != 3:
                raise ConfigError("sensors.layout.type='grid' requires geometry.dimension=3")
            _require_keys(layout_raw, "sensors.layout", "origin", "axis1", "axis2", "n1", "n2")
            origin = np.asarray(_as_point3(layout_raw["origin"], "sensors.layout.origin"))
            a1 = np.asarray(_as_point3(layout_raw["axis1"], "sensors.layout.axis1"))
            a2 = np.asarray(_as_point3(layout_raw["axis2"], "sensors.layout.axis2"))
            n1 = _sensor_count(layout_raw["n1"], "sensors.layout.n1")
            n2 = _sensor_count(layout_raw["n2"], "sensors.layout.n2")
            if n1 * n2 > _MAX_SENSOR_COUNT:
                raise ConfigError(
                    f"sensors.layout grid n1*n2={n1 * n2} exceeds maximum {_MAX_SENSOR_COUNT}"
                )
            u = np.linspace(0.0, 1.0, n1, dtype=np.float64) if n1 > 1 else np.array([0.0])
            v = np.linspace(0.0, 1.0, n2, dtype=np.float64) if n2 > 1 else np.array([0.0])
            uu, vv = np.meshgrid(u, v, indexing="ij")
            coords = (
                origin[None, :]
                + uu.ravel()[:, None] * a1[None, :]
                + vv.ravel()[:, None] * a2[None, :]
            )
            if not np.isfinite(coords).all():
                raise ConfigError("sensors.layout.grid coordinates overflowed")
            return SensorLayoutSpec(
                coords=coords,
                layout="grid",
                observable=observable,
                region=region_str,
                grid_shape=(n1, n2),
                dim=3,
            )

        if kind == "sphere":
            if dim != 3:
                raise ConfigError("sensors.layout.type='sphere' requires geometry.dimension=3")
            center3 = _as_point3(layout_raw.get("center", [0.0, 0.0, 0.0]), "sensors.layout.center")
            _require_keys(layout_raw, "sensors.layout", "radius")
            radius = _as_length(layout_raw["radius"], "sensors.layout.radius")
            c_vec = np.asarray(center3, dtype=np.float64)
            if layout_raw.get("n_fibonacci") is not None:
                n_fib = _sensor_count(layout_raw["n_fibonacci"], "sensors.layout.n_fibonacci")
                idx = np.arange(n_fib, dtype=np.float64)
                cos_th = 1.0 - 2.0 * (idx + 0.5) / float(n_fib)
                theta = np.arccos(np.clip(cos_th, -1.0, 1.0))
                phi = np.mod(np.pi * (3.0 - np.sqrt(5.0)) * idx, 2.0 * np.pi)
            else:
                n_th = _sensor_count(layout_raw.get("n_theta", 9), "sensors.layout.n_theta")
                n_ph = _sensor_count(layout_raw.get("n_phi", 16), "sensors.layout.n_phi")
                if n_th * n_ph > _MAX_SENSOR_COUNT:
                    raise ConfigError(
                        f"sensors.layout sphere n_theta*n_phi={n_th * n_ph} exceeds maximum {_MAX_SENSOR_COUNT}"
                    )
                th_1d = np.linspace(0.0, np.pi, n_th, dtype=np.float64)
                ph_1d = np.linspace(0.0, 2.0 * np.pi, n_ph, endpoint=False, dtype=np.float64)
                th_g, ph_g = np.meshgrid(th_1d, ph_1d, indexing="ij")
                theta = th_g.ravel()
                phi = ph_g.ravel()
            sin_th = np.sin(theta)
            dirs = np.column_stack([np.cos(theta), sin_th * np.cos(phi), sin_th * np.sin(phi)])
            coords = c_vec[None, :] + radius * dirs
            if not np.isfinite(coords).all():
                raise ConfigError("sensors.layout.sphere coordinates overflowed")
            return SensorLayoutSpec(
                coords=coords,
                layout="sphere",
                angles=theta,
                phi=phi,
                center=center3,
                radius=radius,
                observable=observable,
                region=region_str,
                dim=3,
            )

        valid_layouts = (
            ("line", "grid", "circle", "arc", "sphere") if dim == 3 else ("line", "circle", "arc")
        )
        raise ValueError(f"Unknown sensors.layout.type {kind!r}; choose from {valid_layouts}")

    # Fallback: construct 1D horizontal sensor line from standard layered keys if provided
    if cfg.get("n_sensors") is not None and cfg.get("sensor_y") is not None:
        n_sensors = _sensor_count(cfg["n_sensors"], "sensors.n_sensors")
        sx_base = _as_finite_float(
            0.0 if cfg.get("source_x") is None else cfg["source_x"], "excitation.source_x"
        )
        s_off = _as_finite_float(
            0.0 if cfg.get("sensor_offset") is None else cfg["sensor_offset"],
            "sensors.sensor_offset",
        )
        sx0 = sx_base + s_off
        pitch = _as_finite_float(
            0.0 if cfg.get("sensor_pitch") is None else cfg["sensor_pitch"],
            "sensors.sensor_pitch",
        )
        y = _as_finite_float(cfg["sensor_y"], "sensors.sensor_y")
        if not np.isfinite([sx0, pitch, y]).all() or (n_sensors > 1 and pitch <= 0):
            raise ConfigError("Sensor line requires finite coordinates and positive sensor_pitch")
        xs = sx0 + np.arange(n_sensors, dtype=np.float64) * pitch
        if not np.isfinite(xs).all():
            raise ConfigError("Sensor line coordinates overflowed")
        ys = np.full_like(xs, y)
        if dim == 3:
            z = _as_finite_float(
                0.0 if cfg.get("sensor_z") is None else cfg["sensor_z"], "sensors.sensor_z"
            )
            zs = np.full_like(xs, z)
            coords = np.column_stack([xs, ys, zs])
        else:
            coords = np.column_stack([xs, ys])
        return SensorLayoutSpec(
            coords=coords,
            layout="line",
            observable=observable,
            region=region_str,
            dim=dim,
        )

    return SensorLayoutSpec(
        coords=np.zeros((0, dim), dtype=np.float64),
        layout="points",
        observable=observable,
        region=region_str,
        dim=dim,
    )


def _parse_sponge_spec(cfg: Mapping[str, Any], *, dim: int = 2) -> SpongeSpec:
    kind = str(cfg.get("absorb_type") or "none").strip().lower()
    valid = SPONGE_TYPES_3D if dim == 3 else SPONGE_TYPES
    if kind not in valid:
        raise ValueError(f"absorbing_boundaries.type must be one of {valid}, got {kind!r}")
    if kind == "none":
        return SpongeSpec(kind="none", dim=dim)
    if kind in ("radial", "spherical", "cylindrical"):
        rad = cfg.get("absorb_radial")
        if not isinstance(rad, Mapping):
            raise ValueError(
                f"absorbing_boundaries.type='{kind}' requires absorbing_boundaries.radial "
                "with keys 'center', 'r_in', and 'r_out'"
            )
        if dim == 3:
            center: tuple[float, ...] = _as_point3(
                rad.get("center", [0.0, 0.0, 0.0]), "absorbing_boundaries.radial.center"
            )
        else:
            center = _as_point2(rad.get("center", [0.0, 0.0]), "absorbing_boundaries.radial.center")
        _require_keys(rad, "absorbing_boundaries.radial", "r_in", "r_out")
        r_in = _as_length(rad["r_in"], "absorbing_boundaries.radial.r_in", allow_zero=True)
        r_out = _as_length(rad["r_out"], "absorbing_boundaries.radial.r_out")
        if r_out <= r_in:
            raise ValueError(
                f"absorbing_boundaries.radial requires r_out > r_in (got {r_in} >= {r_out})"
            )
        axis = (
            _as_unit_vec3(rad.get("axis", [0.0, 0.0, 1.0]), "absorbing_boundaries.radial.axis")
            if kind == "cylindrical"
            else (0.0, 0.0, 1.0)
        )
        canonical_kind = "spherical" if (dim == 3 and kind == "radial") else kind
        return SpongeSpec(
            kind=canonical_kind,
            radial_center=center,
            radial_r_in=r_in,
            radial_r_out=r_out,
            cylindrical_axis=axis,
            dim=dim,
        )
    if kind == "box":
        box = cfg.get("absorb_box")
        if not isinstance(box, Mapping):
            raise ValueError(
                "absorbing_boundaries.type='box' requires absorbing_boundaries.box "
                "with inner bounds and side widths"
            )
        req = (
            ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
            if dim == 3
            else ("x_min", "x_max", "y_min", "y_max")
        )
        _require_keys(box, "absorbing_boundaries.box", *req)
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
        if dim == 3:
            z0 = _parse_length(box["z_min"], "absorbing_boundaries.box.z_min")
            z1 = _parse_length(box["z_max"], "absorbing_boundaries.box.z_max")
            if z1 <= z0:
                raise ValueError("absorbing_boundaries.box requires z_max > z_min")
            w_bk = _as_length(
                box.get("back", 0.0), "absorbing_boundaries.box.back", allow_zero=True
            )
            w_fr = _as_length(
                box.get("front", 0.0), "absorbing_boundaries.box.front", allow_zero=True
            )
            return SpongeSpec(
                kind="box",
                box_inner=(x0, x1, y0, y1, z0, z1),
                box_widths=(w_l, w_r, w_b, w_t, w_bk, w_fr),
                dim=3,
            )
        return SpongeSpec(
            kind="box",
            box_inner=(x0, x1, y0, y1),
            box_widths=(w_l, w_r, w_b, w_t),
            dim=2,
        )
    # kind == "regions"
    reg = cfg.get("absorb_regions")
    if not isinstance(reg, Mapping):
        raise ValueError(
            "absorbing_boundaries.type='regions' requires absorbing_boundaries.regions "
            "with keys 'names', 'distance_from', and 'thickness'"
        )
    names_raw = reg.get("names")
    if not isinstance(names_raw, (list, tuple)) or not names_raw:
        raise ConfigError("absorbing_boundaries.regions.names must be a non-empty list of strings")
    if any(not isinstance(n, str) or not n.strip() for n in names_raw):
        raise ConfigError("absorbing_boundaries.regions.names entries must be non-empty strings")
    names = tuple(names_raw)
    _require_keys(reg, "absorbing_boundaries.regions", "distance_from", "thickness")
    dist_from = str(reg["distance_from"])
    thickness = _as_length(reg["thickness"], "absorbing_boundaries.regions.thickness")
    return SpongeSpec(
        kind="regions",
        region_names=names,
        distance_from=dist_from,
        region_thickness=thickness,
        dim=dim,
    )


def _parse_cracks(raw_cracks: Any, *, dim: int = 2) -> tuple[CrackSpec, ...]:
    if raw_cracks is None:
        return ()
    if not isinstance(raw_cracks, (list, tuple)):
        raise ConfigError("structure.cracks must be a list of crack specifications")
    if not raw_cracks:
        return ()
    specs: list[CrackSpec] = []
    for i, item in enumerate(raw_cracks):
        if not isinstance(item, Mapping):
            raise ConfigError(f"structure.cracks[{i}] must be a mapping")
        name = str(item.get("name", f"crack_{i}"))
        pg = item.get("physical_group")
        ep_raw = item.get("endpoints")
        endpoints: tuple[tuple[float, float], tuple[float, float]] | None = None
        center3: tuple[float, float, float] | None = None
        radius3: float | None = None
        normal3: tuple[float, float, float] | None = None
        polygon3: tuple[tuple[float, float, float], ...] | None = None
        if dim == 3:
            if ep_raw is not None:
                raise ConfigError(
                    f"3D crack '{name}' uses 'physical_group', 'center'+'radius'+'normal', or 'polygon' (not 2D endpoints)"
                )
            if item.get("center") is not None or item.get("radius") is not None:
                _require_keys(item, f"structure.cracks[{i}]", "center", "radius")
                center3 = _as_point3(item["center"], f"crack '{name}' center")
                radius3 = _as_length(item["radius"], f"crack '{name}' radius")
                normal3 = _as_unit_vec3(
                    item.get("normal", [0.0, 1.0, 0.0]), f"crack '{name}' normal"
                )
            if item.get("polygon") is not None:
                poly_raw = item["polygon"]
                if not isinstance(poly_raw, (list, tuple)) or len(poly_raw) < 3:
                    raise ConfigError(
                        f"3D crack '{name}' polygon must have at least 3 [x, y, z] vertices"
                    )
                polygon3 = tuple(
                    _as_point3(pt, f"crack '{name}' polygon[{j}]") for j, pt in enumerate(poly_raw)
                )
            if center3 is not None and polygon3 is not None:
                raise ConfigError(
                    f"3D crack '{name}' cannot specify both 'center'+'radius' and 'polygon'"
                )
            if pg is None and center3 is None and polygon3 is None:
                raise ConfigError(
                    f"3D crack '{name}' must specify 'physical_group', 'center'+'radius', or 'polygon'"
                )
        else:
            if ep_raw is not None:
                if not isinstance(ep_raw, (list, tuple)) or len(ep_raw) != 2:
                    raise ConfigError(f"Crack '{name}' endpoints must be [[x0, y0], [x1, y1]]")
                p0 = _as_point2(ep_raw[0], f"crack '{name}' start")
                p1 = _as_point2(ep_raw[1], f"crack '{name}' end")
                if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) == 0.0:
                    raise ConfigError(f"Crack '{name}' endpoints must be distinct")
                endpoints = (p0, p1)
            if pg is None and endpoints is None:
                raise ConfigError(f"Crack '{name}' must specify 'physical_group' or 'endpoints'")
        open_tips = str(item.get("open_tips", "auto")).strip().lower()
        valid_open_tips = (
            ("auto", "both", "none") if dim == 3 else ("auto", "both", "start", "end", "none")
        )
        if open_tips not in valid_open_tips:
            opts = "|".join(valid_open_tips)
            suffix = " for 3D cracks" if dim == 3 else ""
            raise ValueError(f"Crack '{name}' open_tips must be {opts}{suffix}, got {open_tips!r}")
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
                center=center3,
                radius=radius3,
                normal=normal3,
                polygon=polygon3,
            )
        )
    return tuple(specs)


def _validate_parametric_fields(parametric: Mapping[str, Any], geom_name: str, *, dim: int) -> None:
    """Validate numeric/structural fields of ``structure.parametric`` before mesh generation."""

    def _check_coord(val: Any, label: str) -> None:
        if (
            not isinstance(val, (list, tuple, np.ndarray))
            or (isinstance(val, np.ndarray) and val.ndim != 1)
            or len(val) != dim
        ):
            raise ConfigError(f"{label} must be a {dim}-element coordinate sequence")
        for i, entry in enumerate(val):
            _as_finite_float(entry, f"{label}[{i}]")

    if geom_name in ("cylinder_in_fluid", "sphere_in_fluid"):
        r_key = "radius_sphere" if dim == 3 else "radius_cylinder"
        r_in = _as_finite_float(parametric[r_key], f"structure.parametric.{r_key}", positive=True)
        r_out = _as_finite_float(
            parametric["radius_outer"], "structure.parametric.radius_outer", positive=True
        )
        if r_out <= r_in:
            raise ConfigError(f"Require 0 < {r_key} ({r_in}) < radius_outer ({r_out})")
        if "radius_inner_sponge" in parametric and parametric["radius_inner_sponge"] is not None:
            _as_finite_float(
                parametric["radius_inner_sponge"],
                "structure.parametric.radius_inner_sponge",
                positive=True,
            )
        if parametric.get("center") is not None:
            _check_coord(parametric["center"], "structure.parametric.center")
        for key in ("h_cylinder", "h_sphere", "h_fluid", "h_mesh", "h_outer"):
            if parametric.get(key) is not None:
                _as_finite_float(parametric[key], f"structure.parametric.{key}", positive=True)
        return

    if geom_name in ("plate_with_defect", "plate_with_defect_3d"):
        req = ("length", "thickness", "width") if dim == 3 else ("length", "thickness")
        for key in req:
            _as_finite_float(parametric[key], f"structure.parametric.{key}", positive=True)
        for key in ("h_mesh", "h_defect"):
            if parametric.get(key) is not None:
                _as_finite_float(parametric[key], f"structure.parametric.{key}", positive=True)
        defect = parametric.get("defect")
        if defect is None:
            return
        if not isinstance(defect, Mapping):
            raise ConfigError("structure.parametric.defect must be a mapping")
        if not defect:
            return
        _require_keys(defect, "structure.parametric.defect", "type")
        dkind = str(defect["type"]).strip().lower()
        if dim == 2:
            if dkind == "notch":
                _require_keys(defect, "structure.parametric.defect", "x_center", "width", "depth")
                _as_finite_float(defect["x_center"], "structure.parametric.defect.x_center")
                _as_finite_float(
                    defect["width"], "structure.parametric.defect.width", positive=True
                )
                _as_finite_float(
                    defect["depth"], "structure.parametric.defect.depth", positive=True
                )
                raw_side = defect.get("side")
                side = "top" if raw_side is None else raw_side
                if not isinstance(side, str) or side.strip().lower() not in ("top", "bottom"):
                    raise ConfigError("structure.parametric.defect.side must be 'top' or 'bottom'")
            elif dkind in ("hole", "inclusion"):
                _require_keys(defect, "structure.parametric.defect", "x_center")
                _as_finite_float(defect["x_center"], "structure.parametric.defect.x_center")
                if defect.get("y_center") is not None:
                    _as_finite_float(defect["y_center"], "structure.parametric.defect.y_center")
                raw_rx = (
                    defect.get("radius") if defect.get("radius") is not None else defect.get("rx")
                )
                if raw_rx is None:
                    raise ConfigError("structure.parametric.defect requires 'radius' or 'rx'")
                _as_finite_float(raw_rx, "structure.parametric.defect.radius", positive=True)
                if defect.get("ry") is not None:
                    _as_finite_float(defect["ry"], "structure.parametric.defect.ry", positive=True)
            else:
                raise ConfigError(
                    f"Unsupported plate defect type {dkind!r}; choose 'notch', 'hole', or 'inclusion'"
                )
        else:
            if dkind in ("hole", "cylindrical_hole"):
                _require_keys(defect, "structure.parametric.defect", "x_center", "radius")
                _as_finite_float(defect["x_center"], "structure.parametric.defect.x_center")
                _as_finite_float(
                    defect["radius"], "structure.parametric.defect.radius", positive=True
                )
                if defect.get("z_center") is not None:
                    _as_finite_float(defect["z_center"], "structure.parametric.defect.z_center")
            elif dkind in ("spherical_cavity", "void", "inclusion"):
                _require_keys(defect, "structure.parametric.defect", "x_center", "radius")
                _as_finite_float(defect["x_center"], "structure.parametric.defect.x_center")
                _as_finite_float(
                    defect["radius"], "structure.parametric.defect.radius", positive=True
                )
                for ck in ("y_center", "z_center"):
                    if defect.get(ck) is not None:
                        _as_finite_float(defect[ck], f"structure.parametric.defect.{ck}")
            elif dkind == "notch":
                _require_keys(defect, "structure.parametric.defect", "x_center", "width", "depth")
                _as_finite_float(defect["x_center"], "structure.parametric.defect.x_center")
                _as_finite_float(
                    defect["width"], "structure.parametric.defect.width", positive=True
                )
                _as_finite_float(
                    defect["depth"], "structure.parametric.defect.depth", positive=True
                )
                raw_side = defect.get("side")
                side = "top" if raw_side is None else raw_side
                if not isinstance(side, str) or side.strip().lower() not in ("top", "bottom"):
                    raise ConfigError("structure.parametric.defect.side must be 'top' or 'bottom'")
                if defect.get("z_center") is not None:
                    _as_finite_float(defect["z_center"], "structure.parametric.defect.z_center")
                if defect.get("z_width") is not None:
                    _as_finite_float(
                        defect["z_width"], "structure.parametric.defect.z_width", positive=True
                    )
            else:
                raise ConfigError(
                    f"Unsupported 3D plate defect type {dkind!r}; choose 'hole', "
                    "'spherical_cavity', 'notch', or 'inclusion'"
                )
        return

    if geom_name in ("irregular_cavity", "irregular_cavity_3d"):
        h_val = (
            _as_finite_float(parametric["height"], "structure.parametric.height", positive=True)
            if parametric.get("height") is not None
            else 1.0
        )
        for key in ("width", "depth", "h_mesh") if dim == 3 else ("width", "h_mesh"):
            if parametric.get(key) is not None:
                _as_finite_float(parametric[key], f"structure.parametric.{key}", positive=True)
        if parametric.get("interface_amplitude") is not None:
            amp = _as_finite_float(
                parametric["interface_amplitude"], "structure.parametric.interface_amplitude"
            )
            if abs(amp) >= 0.5 * h_val:
                raise ConfigError(
                    "structure.parametric.interface_amplitude must be smaller in magnitude than height/2"
                )


def parse_irregular_spec(
    cfg: Mapping[str, Any],
    regions_normalized: list[dict[str, Any]],
) -> IrregularGeometrySpec:
    """Build a validated :class:`IrregularGeometrySpec` from resolved config + material regions."""
    dim = int(cfg.get("dimension", 2))
    mesh_source = validate_mesh_source(cfg.get("mesh_source", "layered"))
    if mesh_source == "layered":
        raise ValueError("parse_irregular_spec requires mesh_source != 'layered'")

    mesh_file = cfg.get("mesh_file")
    if mesh_source in ("msh", "cad") and not mesh_file:
        raise ValueError(f"mesh.source='{mesh_source}' requires mesh.file pointing to the input")
    mesh_file_str = str(mesh_file) if mesh_file is not None else None

    raw_elem = str(cfg.get("element_type", "tet" if dim == 3 else "quad")).strip().lower()
    if dim == 3:
        elem_aliases = {"tetrahedron": "tet", "tetra": "tet", "hexahedron": "hex"}
        element_type = elem_aliases.get(raw_elem, raw_elem)
        if element_type not in ELEMENT_TYPES_3D:
            raise ValueError(
                f"3D mesh.element_type must be one of {ELEMENT_TYPES_3D}, got {raw_elem!r}"
            )
    else:
        element_type = raw_elem
        if element_type not in ELEMENT_TYPES:
            raise ValueError(
                f"mesh.element_type must be one of {ELEMENT_TYPES}, got {element_type!r}"
            )

    raw_degree = cfg.get("degree", 2)
    if isinstance(raw_degree, (bool, np.bool_)) or not isinstance(raw_degree, (int, np.integer)):
        raise ValueError(f"Unstructured mesh degree must be an integer, got {raw_degree!r}")
    degree = int(raw_degree)
    allowed_unstruct_deg = (1, 2, 3, 4) if (dim == 3 and element_type == "hex") else (1, 2)
    if degree not in allowed_unstruct_deg:
        raise ValueError(
            f"Unstructured {dim}D {element_type} mesh supports degree in {allowed_unstruct_deg}, got {degree}"
        )

    lumping = str(cfg.get("lumping", "auto")).strip().lower()
    if lumping not in LUMPING_MODES:
        raise ValueError(f"mesh.lumping must be one of {LUMPING_MODES}, got {lumping!r}")
    if element_type == "triangle" and degree == 2 and lumping == "row_sum":
        raise ValueError(
            "Row-sum mass lumping is invalid on P2 triangles (zero vertex weights); "
            "use mesh.lumping='hrz' (or 'auto')."
        )
    if element_type == "tet" and degree == 2 and lumping == "row_sum":
        raise ValueError(
            "Row-sum mass lumping is invalid on Tet10 tetrahedra (negative vertex weights); "
            "use mesh.lumping='cjt', 'hrz', or 'auto'."
        )
    if element_type in ("triangle", "tet") and lumping == "gll":
        raise ValueError(
            "GLL mass lumping applies to quad/hex elements only; "
            f"use mesh.lumping='cjt' (P2), 'hrz', 'row_sum' (P1), or 'auto' for {element_type}."
        )
    if lumping == "cjt" and not (element_type in ("triangle", "tet") and degree == 2):
        raise ValueError(
            "CJT mass lumping requires triangle (2D) or tet (3D) elements with degree=2 "
            f"(got element_type={element_type!r}, degree={degree})."
        )

    cad_units = str(cfg.get("cad_units", "M")).strip().upper()
    if cad_units not in ("M", "MM", "CM", "UM", "IN"):
        raise ValueError(
            f"mesh.cad_units must be one of ('M', 'MM', 'CM', 'UM', 'IN'), got {cad_units!r}"
        )
    raw_unit_scale = cfg.get("unit_scale", 1.0)
    unit_scale = _as_finite_float(
        1.0 if raw_unit_scale is None else raw_unit_scale, "mesh.unit_scale", positive=True
    )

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
            if any(
                isinstance(t, (bool, np.bool_))
                or not isinstance(t, (int, np.integer))
                or t < 1
                or t > _MAX_TAG_INT
                for t in tags
            ):
                raise ConfigError(f"mesh.{key}[{name!r}] requires positive integer entity tags")
            result[str(name)] = tuple(int(t) for t in tags)
        if result and mesh_source != "cad":
            raise ValueError(f"mesh.{key} applies only to mesh.source='cad'")
        return result

    region_surfaces = _entity_map("region_surfaces")
    boundary_curves = _entity_map("boundary_curves")
    region_volumes = _entity_map("region_volumes")
    boundary_surfaces = _entity_map("boundary_surfaces")
    if dim == 3 and (region_surfaces or boundary_curves):
        raise ValueError(
            "3D CAD uses mesh.region_volumes and mesh.boundary_surfaces "
            "(not 2D region_surfaces/boundary_curves)"
        )
    if dim == 2 and (region_volumes or boundary_surfaces):
        raise ValueError(
            "mesh.region_volumes and mesh.boundary_surfaces require geometry.dimension=3"
        )

    region_specs: list[PhysicalRegionSpec] = []
    for reg in regions_normalized:
        raw_tag = reg.get("physical_tag")
        if raw_tag is not None:
            if (
                isinstance(raw_tag, (bool, np.bool_))
                or not isinstance(raw_tag, (int, np.integer))
                or int(raw_tag) < 1
                or int(raw_tag) > _MAX_TAG_INT
            ):
                raise ConfigError(
                    f"structure.regions[{reg['name']!r}].physical_tag must be a positive integer "
                    f"<= {_MAX_TAG_INT}, got {raw_tag!r}"
                )
            tag_val: int | None = int(raw_tag)
        else:
            tag_val = None
        region_specs.append(
            PhysicalRegionSpec(
                name=str(reg["name"]),
                material=dict(reg),
                physical_tag=tag_val,
            )
        )

    if len({r.name for r in region_specs}) != len(region_specs):
        raise ValueError("Duplicate material region name in structure.regions")
    explicit_tags = [r.physical_tag for r in region_specs if r.physical_tag is not None]
    if len(set(explicit_tags)) != len(explicit_tags):
        raise ValueError("Duplicate physical_tag in structure.regions")

    valid_solid_bcs = SOLID_BC_KINDS_3D if dim == 3 else SOLID_BC_KINDS
    valid_fluid_bcs = FLUID_BC_KINDS_3D if dim == 3 else FLUID_BC_KINDS
    solid_bcs: list[BoundarySpec] = []
    raw_solid_bcs = cfg.get("solid_boundaries") or {}
    if not isinstance(raw_solid_bcs, Mapping):
        raise ValueError("solid_boundaries must map Physical Group names to boundary kinds")
    for pg_name, kind_raw in raw_solid_bcs.items():
        kind = str(kind_raw).strip().lower()
        if kind not in valid_solid_bcs:
            raise ValueError(
                f"solid_boundaries['{pg_name}'] must be one of {valid_solid_bcs}, got {kind_raw!r}"
            )
        solid_bcs.append(BoundarySpec(physical_group=str(pg_name), kind=kind, phase="solid"))

    fluid_bcs: list[BoundarySpec] = []
    raw_fluid_bcs = cfg.get("acoustic_boundaries")
    if raw_fluid_bcs is None:
        raw_fluid_bcs = {}
    if not isinstance(raw_fluid_bcs, Mapping):
        raise ValueError("acoustic_boundaries must map Physical Group names to boundary kinds")
    for pg_name, kind_raw in raw_fluid_bcs.items():
        if kind_raw is None:
            continue
        kind = str(kind_raw).strip().lower()
        if kind not in valid_fluid_bcs:
            raise ValueError(
                f"acoustic_boundaries['{pg_name}'] must be one of {valid_fluid_bcs}, "
                f"got {kind_raw!r}"
            )
        fluid_bcs.append(BoundarySpec(physical_group=str(pg_name), kind=kind, phase="fluid"))

    raw_parametric = cfg.get("parametric")
    if raw_parametric is None:
        parametric: dict[str, Any] = {}
    elif isinstance(raw_parametric, Mapping):
        parametric = dict(raw_parametric)
    else:
        raise ConfigError("structure.parametric must be a mapping")

    cracks = _parse_cracks(cfg.get("cracks"), dim=dim)
    for crack in cracks:
        if mesh_source == "msh" and crack.physical_group is None:
            raise ConfigError(f"MSH crack '{crack.name}' requires an embedded physical_group")
        if mesh_source == "parametric_defect":
            default_geom = "plate_with_defect_3d" if dim == 3 else "plate_with_defect"
            raw_geom = parametric.get("geometry")
            geom = str(default_geom if raw_geom is None else raw_geom).strip().lower()
            if dim == 3:
                if geom != "plate_with_defect_3d":
                    raise ConfigError(
                        "3D parametric cracks are supported only by plate_with_defect_3d"
                    )
                if crack.center is None and crack.polygon is None:
                    raise ConfigError(
                        f"3D parametric crack '{crack.name}' requires center+radius or polygon"
                    )
            else:
                if geom != "plate_with_defect":
                    raise ConfigError("Parametric cracks are supported only by plate_with_defect")
                if crack.endpoints is None:
                    raise ConfigError(f"Parametric crack '{crack.name}' requires endpoints")
        if crack.fluid_bc == "pressure_release":
            fluid_bcs.append(
                BoundarySpec(crack.physical_group or crack.name, "pressure_release", "fluid")
            )
    sponge = _parse_sponge_spec(cfg, dim=dim)
    sensors = generate_sensor_coordinates(cfg)
    if mesh_source == "parametric_defect":
        raw_geom = parametric.get("geometry")
        if dim == 3:
            geom_name = (
                str("plate_with_defect_3d" if raw_geom is None else raw_geom).strip().lower()
            )
            if geom_name not in PARAMETRIC_GEOMETRIES_3D:
                raise ConfigError(
                    f"3D structure.parametric.geometry must be one of {PARAMETRIC_GEOMETRIES_3D}, "
                    f"got {geom_name!r}"
                )
            if geom_name == "sphere_in_fluid":
                _require_keys(parametric, "structure.parametric", "radius_sphere", "radius_outer")
            elif geom_name == "plate_with_defect_3d":
                _require_keys(parametric, "structure.parametric", "length", "thickness", "width")
        else:
            geom_name = str("plate_with_defect" if raw_geom is None else raw_geom).strip().lower()
            if geom_name not in PARAMETRIC_GEOMETRIES:
                raise ConfigError(
                    f"structure.parametric.geometry must be one of {PARAMETRIC_GEOMETRIES}, "
                    f"got {geom_name!r}"
                )
            if geom_name == "cylinder_in_fluid":
                _require_keys(parametric, "structure.parametric", "radius_cylinder", "radius_outer")
            elif geom_name == "plate_with_defect":
                _require_keys(parametric, "structure.parametric", "length", "thickness")
        allowed_keys = _PARAMETRIC_ALLOWED_KEYS[geom_name]
        unknown_keys = sorted(set(parametric) - allowed_keys)
        if unknown_keys:
            raise ConfigError(
                f"Unknown structure.parametric key(s) for '{geom_name}': "
                f"{', '.join(unknown_keys)}. Allowed keys: {sorted(allowed_keys)}"
            )
        parametric["geometry"] = geom_name
        _validate_parametric_fields(parametric, geom_name, dim=dim)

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
        dim=dim,
        region_volumes=region_volumes,
        boundary_surfaces=boundary_surfaces,
    )
