"""Configuration loading, schema validation, resolution, and serialization.

Supports:
  - YAML (.yaml, .yml), TOML (.toml), and JSON (.json)
  - Hierarchical (sectioned) and flat parameter layouts
  - Strict schema: unknown keys are rejected with "did you mean" suggestions
  - CLI overrides (highest precedence) and a single table of defaults
  - Commented YAML template generation (driven by :mod:`wavesimfem.config_schema`)
"""

from __future__ import annotations

import argparse
import contextlib
import os
import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np

from wavesimfem._poro.physics import validate_observable_compatibility, validate_poro_config
from wavesimfem.config_schema import (
    _IMPLICIT_PRECONDS as _IMPLICIT_PRECONDS,
)
from wavesimfem.config_schema import (
    _IMPLICIT_SOLVERS as _IMPLICIT_SOLVERS,
)
from wavesimfem.config_schema import (
    ABSORB_ALPHA_REF,
    ABSORB_BETA_REF,
    ABSORB_REFERENCE_FREQUENCY,
    CONFIG_SCHEMA,
    DEFAULTS,
    DISPERSION_KEYS,
    FIGURE_FORMATS,
    FLAT_KEYS,
    LEGACY_DISPERSION_KEYS,
    MAX_AUTO_SENSORS,
    MIN_STEPS_PER_PERIOD,
    PROVENANCE_KEYS,
    SCHEMA_BY_FLAT_KEY,
    SCHEMA_BY_SECTION_KEY,
    SECTION_KEYS,
    TEMPLATE_CONFIG,
    ConfigKeySpec,
    _auto_sensor_count,
    _bool,
    _check_excitation_sigma,
    _float,
    _int,
    _resolve_dispersion_limits,
    _source_units_map,
    _validate_common_numerics,
    _validate_output_options,
    _validate_solver_options,
    dump_config,
    flatten_config,
    generate_template_config,
    load_config,
    normalize_cuda_aware_mpi,
    normalize_mpi_grid,
    normalize_subcycling,
    source_amplitude_units,
)
from wavesimfem.config_schema import (
    _sanitize as _sanitize,
)
from wavesimfem.config_schema import (
    _suggest as _suggest,
)
from wavesimfem.config_schema import (
    _unique_json_pairs as _unique_json_pairs,
)
from wavesimfem.config_schema import (
    _UniqueSafeLoader as _UniqueSafeLoader,
)
from wavesimfem.device import DEVICE_CHOICES_HELP, normalize_device_request
from wavesimfem.errors import ConfigError
from wavesimfem.materials import (
    DEFAULT_STEPS_PER_PERIOD,
    canonicalize_mode,
    mesh_resolution,
    mesh_vertical_tolerance,
    resolve_quadrature,
    resolve_sensor_region,
    sizing_wavelength,
    structure_from_config,
)
from wavesimfem.numerics import normalize_step_bound, validate_uniform_axis
from wavesimfem.reporting import warn
from wavesimfem.sources import DEFAULT_N_CYCLES, SOURCE_TYPES
from wavesimfem.units import parse_quantity

__all__ = [
    "ABSORB_ALPHA_REF",
    "ABSORB_BETA_REF",
    "ABSORB_REFERENCE_FREQUENCY",
    "CONFIG_SCHEMA",
    "DEFAULTS",
    "DEFAULT_STEPS_PER_PERIOD",
    "DISPERSION_KEYS",
    "FIGURE_FORMATS",
    "FLAT_KEYS",
    "LEGACY_DISPERSION_KEYS",
    "MAX_AUTO_SENSORS",
    "MIN_STEPS_PER_PERIOD",
    "PROVENANCE_KEYS",
    "SCHEMA_BY_FLAT_KEY",
    "SCHEMA_BY_SECTION_KEY",
    "SECTION_KEYS",
    "TEMPLATE_CONFIG",
    "ConfigKeySpec",
    "dump_config",
    "flatten_config",
    "generate_template_config",
    "load_config",
    "normalize_cuda_aware_mpi",
    "normalize_mpi_grid",
    "normalize_subcycling",
    "parse_and_resolve_config",
    "resolve_and_apply_config",
    "source_amplitude_units",
]


def _resolve_source(cfg: dict[str, Any]) -> None:
    source_type = str(cfg["source_type"]).lower().strip().replace("-", "_")
    if source_type not in SOURCE_TYPES:
        raise ValueError(f"source_type must be one of {SOURCE_TYPES}, got {cfg['source_type']!r}")
    cfg["source_type"] = source_type
    if source_type == "tone_burst":
        if cfg.get("n_cycles") is None:
            cfg["n_cycles"] = DEFAULT_N_CYCLES
        _int(cfg, "n_cycles", 1)
    elif cfg.get("n_cycles") is not None:
        raise ValueError("'n_cycles' only applies to source_type 'tone_burst'")


_SIDES_2D = ("top", "bottom", "left", "right")
_SIDES_3D = ("top", "bottom", "left", "right", "back", "front")
_SOLID_BC_3D = ("free", "fixed", "roller_x", "roller_y", "roller_z", "periodic")
_FLUID_BC_3D = ("rigid", "pressure_release", "radiation", "periodic")
_PERIODIC_SEAM_DECAY_SIGMAS = float(
    np.sqrt(2.0 * np.log(1.0e12))
)  # ~7.434 sigma -> exp(-d^2/2s^2) <= 1e-12


def _validate_acoustic_options(cfg: dict[str, Any], summary: dict[str, Any]) -> None:
    """Validate source, 4-face (2D) or 6-face (3D) boundaries, and observable semantics before assembly."""
    dim = int(cfg.get("dimension", 2))
    kinds = {k: v for k, v in _source_units_map(dim).items() if k != "body_force"}
    kind = str(cfg["source_kind"]).strip().lower()
    if kind not in kinds:
        raise ValueError(f"source_kind must be one of {tuple(kinds)}, got {kind!r}")
    cfg["source_kind"] = kind
    cfg["source_units"] = kinds[kind]

    orient = str(cfg.get("source_orientation", "global")).strip().lower()
    if dim == 3:
        if orient == "tangent":
            raise ValueError(
                "source_orientation='tangent' is ambiguous in 3D; use 'global' with "
                "(source_fx, source_fy, source_fz), or 'normal'/'inward_normal'"
            )
        if orient not in ("global", "normal", "inward_normal"):
            raise ValueError(
                f"3D source_orientation must be global|normal|inward_normal, got {orient!r}"
            )
        cfg["source_orientation"] = orient
        if kind != "traction" and orient != "global":
            raise ValueError("source_orientation applies only to boundary traction")
        profile = str(cfg.get("spatial_profile", "gaussian")).strip().lower()
        if profile not in ("gaussian", "piston", "line_z", "uniform"):
            raise ValueError(
                f"3D layered spatial_profile must be gaussian|piston|line_z|uniform, got {profile!r}"
            )
        cfg["spatial_profile"] = profile
        if profile == "piston":
            if kind == "acoustic_volume":
                raise ValueError(
                    "spatial_profile='piston' is a 2D face profile and does not apply to "
                    "source_kind='acoustic_volume'; use 'gaussian', 'line_z', or 'uniform'"
                )
            if cfg.get("piston_radius") is None:
                raise ValueError("spatial_profile='piston' requires excitation.piston_radius > 0")
            _float(cfg, "piston_radius", positive=True)
        elif cfg.get("piston_radius") is not None:
            raise ValueError("excitation.piston_radius applies only to spatial_profile='piston'")

    if kind == "traction":
        if cfg.get("source_amplitude") is not None:
            raise ValueError(
                "source_amplitude applies to acoustic sources; use traction_max for traction"
            )
        if orient == "global":
            if dim == 3:
                if cfg["source_fx"] == 0 and cfg["source_fy"] == 0 and cfg["source_fz"] == 0:
                    raise ValueError(
                        "Source direction (source_fx, source_fy, source_fz) cannot be zero"
                    )
            elif cfg["source_fx"] == 0 and cfg["source_fy"] == 0:
                raise ValueError("Source direction (source_fx, source_fy) cannot be zero")
    else:
        req = (
            summary.get("has_poroelastic", False)
            if kind in ("pore_pressure", "pore_flux", "pore_volume")
            else summary["has_acoustic"]
        )
        if not req:
            phase = "poroelastic" if kind.startswith("pore_") else "acoustic fluid"
            raise ValueError(f"source_kind '{kind}' requires a {phase} region")
        if cfg.get("source_amplitude") is None:
            raise ValueError(
                f"source_kind '{kind}' requires excitation.source_amplitude in SI {kinds[kind]}"
            )
        _float(cfg, "source_amplitude")
    boundary = str(cfg["source_boundary"]).strip().lower()
    valid_boundaries = (
        ("auto", "top", "bottom", "left", "right", "back", "front", "interface")
        if dim == 3
        else ("auto", "top", "bottom", "left", "right", "interface")
    )
    if boundary not in valid_boundaries:
        raise ValueError(f"source_boundary must be one of {valid_boundaries}, got {boundary!r}")
    cfg["source_boundary"] = boundary
    if cfg.get("source_y") is not None:
        y = _float(cfg, "source_y")
        if not summary["y_min"] <= y <= summary["y_max"]:
            raise ValueError("source_y must lie inside the domain")
    if boundary == "interface" and cfg.get("source_y") is None:
        raise ValueError("source_boundary: interface requires excitation.source_y")
    names = {r["name"]: r for r in summary["all_regions"]}
    if len(names) != len(summary["all_regions"]) and (
        summary["has_acoustic"]
        or cfg.get("source_region") is not None
        or cfg.get("sensor_region") is not None
    ):
        raise ValueError(
            "Material region names must be unique for acoustic runs or when selecting a source or sensor region"
        )
    for key in ("source_region", "sensor_region"):
        name = cfg.get(key)
        if name is not None and (not isinstance(name, str) or name not in names):
            raise ValueError(f"{key} must name one material region from {tuple(names)}")
    if kind == "acoustic_volume":
        name = cfg.get("source_region")
        if name is None or not names[name]["is_acoustic"]:
            raise ValueError("acoustic_volume requires source_region naming an acoustic fluid")
        if boundary != "auto" or (dim == 2 and cfg.get("source_y") is not None):
            raise ValueError(
                "acoustic_volume is a body source; source_boundary"
                + ("/source_y do not apply" if dim == 2 else " does not apply")
            )
        if cfg.get("source_y") is not None:
            reg = names[name]
            tol_v = mesh_vertical_tolerance(cfg, summary)
            sy_val = float(cfg["source_y"])
            if not (reg["y_bot"] - tol_v <= sy_val <= reg["y_top"] + tol_v):
                raise ValueError(
                    f"excitation.source_y={sy_val:g} m lies outside acoustic_volume "
                    f"source_region {name!r} [{reg['y_bot']:g}, {reg['y_top']:g}] m"
                )
    observable = str(cfg["sensor_observable"]).strip().lower()
    observables = (
        "auto",
        "displacement",
        "velocity",
        "pressure",
        "particle_velocity",
        "darcy_velocity",
    )
    if observable not in observables:
        raise ValueError(f"sensor_observable must be one of {observables}, got {observable!r}")
    cfg["sensor_observable"] = observable
    validate_observable_compatibility(observable, summary, names, cfg.get("sensor_region"))
    validate_poro_config(cfg, summary)
    boundaries = cfg["acoustic_boundaries"]
    sides = _SIDES_3D if dim == 3 else _SIDES_2D
    if not isinstance(boundaries, Mapping):
        raise ValueError(f"acoustic_boundaries must map {sides} to boundary types")
    unknown = set(boundaries) - set(sides)
    if unknown:
        raise ValueError(f"Unknown acoustic boundary side(s): {sorted(unknown)}")
    valid_fluid_bcs = _FLUID_BC_3D if dim == 3 else ("rigid", "pressure_release", "radiation")
    resolved = {
        side: str(boundaries.get(side) if boundaries.get(side) is not None else "rigid")
        .strip()
        .lower()
        for side in sides
    }
    if any(value not in valid_fluid_bcs for value in resolved.values()):
        raise ValueError(f"Acoustic boundary types must be one of {valid_fluid_bcs}")
    cfg["acoustic_boundaries"] = resolved

    resolved_solid: dict[str, str] | None = None
    periodic_x = False
    periodic_z = False
    if dim == 3:
        raw_sb = cfg.get("solid_boundaries")
        if raw_sb is None:
            raw_sb = {}
        if not isinstance(raw_sb, Mapping):
            raise ValueError(f"3D layered solid_boundaries must map {sides} to boundary kinds")
        unknown_s = set(raw_sb) - set(sides)
        if unknown_s:
            raise ValueError(f"Unknown solid boundary side(s): {sorted(unknown_s)}")
        resolved_solid = {
            side: str(raw_sb.get(side) if raw_sb.get(side) is not None else "free").strip().lower()
            for side in sides
        }
        if any(value not in _SOLID_BC_3D for value in resolved_solid.values()):
            raise ValueError(f"3D solid_boundaries values must be one of {_SOLID_BC_3D}")
        cfg["solid_boundaries"] = resolved_solid

        # Enforce periodic boundary invariants (even-n, matching opposite faces, zero sponge)
        has_solid = any(not r.get("is_acoustic", False) for r in summary["all_regions"])
        has_acoustic = bool(summary["has_acoustic"])
        for side in _SIDES_3D:
            if not has_acoustic and resolved[side] == "periodic":
                raise ValueError(
                    f"acoustic_boundaries['{side}']='periodic' cannot be set when the model "
                    "has no acoustic fluid regions"
                )
            if not has_solid and resolved_solid[side] == "periodic":
                raise ValueError(
                    f"solid_boundaries['{side}']='periodic' cannot be set when the model "
                    "has no solid regions"
                )
        for side in ("top", "bottom"):
            if resolved[side] == "periodic" or resolved_solid[side] == "periodic":
                raise ValueError(
                    f"Periodic boundary condition is not allowed on vertical face '{side}'; "
                    "only left/right (x) and back/front (z) may be periodic"
                )
        for axis, pair, n_key, abs_key in (
            ("x", ("left", "right"), "nx", "absorb_length"),
            ("z", ("back", "front"), "nz", "absorb_width"),
        ):
            s0, s1 = pair
            active_vals: list[str] = []
            if has_acoustic:
                active_vals.extend([resolved[s0], resolved[s1]])
            if has_solid:
                active_vals.extend([resolved_solid[s0], resolved_solid[s1]])
            if any(v == "periodic" for v in active_vals):
                if not all(v == "periodic" for v in active_vals):
                    raise ValueError(
                        f"Periodic {axis}-axis requires both '{s0}' and '{s1}' to be 'periodic' "
                        "across all active solid/acoustic phases"
                    )
                if float(cfg[abs_key]) != 0.0:
                    raise ValueError(
                        f"Periodic {axis}-axis requires geometry.{abs_key} == 0 "
                        f"(got {cfg[abs_key]:g})"
                    )
                n_elem = int(cfg[n_key])
                if n_elem < 2 or n_elem % 2 != 0:
                    raise ValueError(
                        f"Periodic {axis}-axis requires an even element count mesh.{n_key} >= 2 "
                        f"for race-free 8-color GPU scatter (got {n_elem})"
                    )
                if axis == "x":
                    periodic_x = True
                else:
                    periodic_z = True

        # Warn if symmetry-plane roller_x/roller_z BCs are paired with non-mirror-symmetric solids
        if has_solid:
            if "roller_x" in resolved_solid.values():
                bad_x = [
                    r["name"]
                    for r in summary["all_regions"]
                    if not r.get("is_acoustic", False) and not r.get("x_mirror_symmetric", True)
                ]
                if bad_x:
                    warn(
                        f"solid_boundaries uses 'roller_x' on 3D solid region(s) {bad_x} without "
                        "x-mirror symmetry; a symmetry-plane roller BC is only exact for "
                        "x-mirror-symmetric elasticity tensors."
                    )
            if "roller_z" in resolved_solid.values():
                bad_z = [
                    r["name"]
                    for r in summary["all_regions"]
                    if not r.get("is_acoustic", False) and not r.get("z_mirror_symmetric", True)
                ]
                if bad_z:
                    warn(
                        f"solid_boundaries uses 'roller_z' on 3D solid region(s) {bad_z} without "
                        "z-mirror symmetry; a symmetry-plane roller BC is only exact for "
                        "z-mirror-symmetric elasticity tensors."
                    )

    # Validate source location, material compatibility, and boundary-condition
    # conflicts here so --dry-run catches invalid setups before mesh assembly.
    regions = summary["all_regions"]
    tol = mesh_vertical_tolerance(cfg, summary)
    source_face = (
        "interface"
        if boundary == "auto" and kind == "traction" and summary["has_top_halfspace"]
        else ("top" if boundary == "auto" else boundary)
    )
    if kind not in ("acoustic_volume", "pore_volume"):
        source_y = cfg.get("source_y")
        if source_face == "interface":
            source_y = summary["H_plate"] if source_y is None else source_y
            if not any(np.isclose(source_y, r["y_top"], atol=tol, rtol=0) for r in regions[:-1]):
                raise ValueError("source_y must identify an internal material interface")
            if kind != "traction":
                raise ValueError(
                    "Internal coupled interfaces accept solid traction sources; "
                    "acoustic boundary drives must be exterior"
                )
        else:
            face_y = {"bottom": summary["y_min"], "top": summary["y_max"]}.get(source_face)
            is_3d_lateral = dim == 3 and source_face in ("left", "right", "back", "front")
            if source_y is not None:
                if is_3d_lateral:
                    if not (summary["y_min"] - tol <= source_y <= summary["y_max"] + tol):
                        raise ValueError(
                            f"source_y={source_y:g} m must lie inside "
                            f"[{summary['y_min']:g}, {summary['y_max']:g}] m"
                        )
                elif face_y is None or not np.isclose(source_y, face_y, atol=tol, rtol=0):
                    raise ValueError(
                        f"source_y={source_y:g} m does not apply to source_boundary {source_face!r}; "
                        "use source_boundary: interface for an internal load or remove source_y"
                    )
            if source_y is None:
                source_y = (
                    face_y if face_y is not None else 0.5 * (summary["y_min"] + summary["y_max"])
                )
        source_region = cfg.get("source_region")
        target = [r for r in regions if source_region is None or r["name"] == source_region]

        def touching(fluid: bool) -> list[dict[str, Any]]:
            return [
                r
                for r in target
                if bool(r.get("is_acoustic")) == fluid
                and (
                    source_face in ("left", "right", "back", "front")
                    or r["y_bot"] - tol <= source_y <= r["y_top"] + tol
                )
            ]

        if kind == "traction":
            eligible = touching(fluid=False)
            if not eligible:
                raise ValueError(
                    "A traction source must act on a solid or explicitly regularized_elastic "
                    "region; choose an acoustic source_kind for fluid"
                )
            if (
                dim == 3
                and source_face in ("left", "right", "back", "front")
                and cfg.get("source_y") is not None
            ):
                y_lo = min(r["y_bot"] for r in eligible)
                y_hi = max(r["y_top"] for r in eligible)
                if not (y_lo - tol <= source_y <= y_hi + tol):
                    raise ValueError(
                        f"source_y={source_y:g} m lies outside eligible lateral region range "
                        f"[{y_lo:g}, {y_hi:g}] m"
                    )
            if dim == 3 and source_face != "interface" and resolved_solid is not None:
                sb = resolved_solid[source_face]
                if sb == "periodic":
                    raise ValueError(
                        f"Cannot prescribe exterior traction on periodic face '{source_face}'"
                    )
                if sb == "fixed":
                    raise ValueError(
                        f"Traction source on '{source_face}' conflicts with solid_boundaries['{source_face}']='fixed'"
                    )
                if orient == "global":
                    dir_vec = (
                        float(cfg["source_fx"]),
                        float(cfg["source_fy"]),
                        float(cfg["source_fz"]),
                    )
                else:
                    face_normals = {
                        "left": (-1.0, 0.0, 0.0),
                        "right": (1.0, 0.0, 0.0),
                        "bottom": (0.0, -1.0, 0.0),
                        "top": (0.0, 1.0, 0.0),
                        "back": (0.0, 0.0, -1.0),
                        "front": (0.0, 0.0, 1.0),
                    }
                    sign = -1.0 if orient == "inward_normal" else 1.0
                    nrm = face_normals[source_face]
                    dir_vec = (sign * nrm[0], sign * nrm[1], sign * nrm[2])
                if (
                    (sb == "roller_x" and dir_vec[0] != 0.0)
                    or (sb == "roller_y" and dir_vec[1] != 0.0)
                    or (sb == "roller_z" and dir_vec[2] != 0.0)
                ):
                    raise ValueError(
                        f"Traction source on '{source_face}' has nonzero force along constrained "
                        f"DOF of solid_boundaries['{source_face}']='{sb}'"
                    )
        elif kind in ("pore_pressure", "pore_flux"):
            eligible = [
                r
                for r in target
                if bool(r.get("is_poroelastic"))
                and (
                    source_face in ("left", "right", "back", "front")
                    or r["y_bot"] - tol <= source_y <= r["y_top"] + tol
                )
            ]
            if not eligible:
                raise ValueError(f"source_kind '{kind}' does not touch a poroelastic region")
        elif kind in ("acoustic_pressure", "acoustic_normal_acceleration"):
            eligible = touching(fluid=True)
            if not eligible:
                raise ValueError("Acoustic boundary source does not touch an acoustic fluid")
            if (
                dim == 3
                and source_face in ("left", "right", "back", "front")
                and cfg.get("source_y") is not None
            ):
                y_lo = min(r["y_bot"] for r in eligible)
                y_hi = max(r["y_top"] for r in eligible)
                if not (y_lo - tol <= source_y <= y_hi + tol):
                    raise ValueError(
                        f"source_y={source_y:g} m lies outside eligible lateral region range "
                        f"[{y_lo:g}, {y_hi:g}] m"
                    )
            if resolved[source_face] != "rigid":
                raise ValueError(
                    "A driven pressure face must not also specify pressure_release, radiation, or periodic"
                    if kind == "acoustic_pressure"
                    else "A prescribed normal-acceleration face cannot also specify pressure release, radiation, or periodic"
                )
            if kind == "acoustic_pressure":
                if source_face in ("top", "bottom"):
                    adj_sides = (
                        ("left", "right", "back", "front") if dim == 3 else ("left", "right")
                    )
                    intersects = any(resolved[adj] == "pressure_release" for adj in adj_sides)
                else:
                    horiz_adj = (
                        ("back", "front") if source_face in ("left", "right") else ("left", "right")
                    )
                    intersects = (
                        dim == 3 and any(resolved[adj] == "pressure_release" for adj in horiz_adj)
                    ) or any(
                        resolved[adj] == "pressure_release"
                        and any(r["y_bot"] - tol <= adj_y <= r["y_top"] + tol for r in eligible)
                        for adj, adj_y in (
                            ("bottom", summary["y_min"]),
                            ("top", summary["y_max"]),
                        )
                    )
                if intersects:
                    raise ValueError(
                        "Driven pressure intersects a pressure-release boundary; "
                        "prescribe compatible boundary data on shared nodes"
                    )

        # Periodic seam decay check for 3D boundary sources
        if dim == 3:
            profile = cfg["spatial_profile"]
            sigma = float(cfg["excitation_width"]) / 3.0
            length_x = 2.0 * float(cfg["absorb_length"]) + float(cfg["sensing_length"])
            length_z = 2.0 * float(cfg["absorb_width"]) + float(cfg["sensing_width"])
            if periodic_x and profile != "uniform":
                d_seam_x = min(float(cfg["source_x"]), length_x - float(cfg["source_x"]))
                if profile == "piston":
                    if d_seam_x <= float(cfg["piston_radius"]):
                        raise ValueError(
                            "Piston source overlaps periodic x-seam; shrink piston_radius or center source_x"
                        )
                elif d_seam_x / sigma < _PERIODIC_SEAM_DECAY_SIGMAS:
                    raise ValueError(
                        "Boundary source on periodic x-axis must be 'uniform' or decay to < 1e-12 "
                        f"at the periodic seam (need clearance >= {_PERIODIC_SEAM_DECAY_SIGMAS:.2f}*sigma)"
                    )
            if periodic_z and profile not in ("uniform", "line_z"):
                d_seam_z = min(float(cfg["source_z"]), length_z - float(cfg["source_z"]))
                if profile == "piston":
                    if d_seam_z <= float(cfg["piston_radius"]):
                        raise ValueError(
                            "Piston source overlaps periodic z-seam; shrink piston_radius or center source_z"
                        )
                elif d_seam_z / sigma < _PERIODIC_SEAM_DECAY_SIGMAS:
                    raise ValueError(
                        "Boundary source on periodic z-axis must be 'line_z'/'uniform' or decay to "
                        f"< 1e-12 at the periodic seam (need clearance >= {_PERIODIC_SEAM_DECAY_SIGMAS:.2f}*sigma)"
                    )


def _resolve_automatic_values(cfg: dict[str, Any], summary: Mapping[str, Any]) -> None:
    """Fill frequency-scaled sponge damping and dispersion plot limits left as ``null``."""
    f0 = cfg["f_center"]
    scale = f0 / ABSORB_REFERENCE_FREQUENCY
    if cfg["absorb_alpha"] is None:
        cfg["absorb_alpha"] = ABSORB_ALPHA_REF * scale
    if cfg["absorb_beta"] is None:
        cfg["absorb_beta"] = ABSORB_BETA_REF / scale
    for key in ("absorb_alpha", "absorb_beta"):
        _float(cfg, key, nonneg=True)

    if cfg["disp_f_min"] is None:
        cfg["disp_f_min"] = 0.0
    if cfg["disp_f_max"] is None:
        cfg["disp_f_max"] = max(2.0 * f0, 1.5 * cfg["disp_f_min"])
    if not np.isfinite(cfg["disp_f_max"]) or cfg["disp_f_max"] <= 0.0:
        raise ConfigError(f"'postprocess.f_max' resolved to invalid value {cfg['disp_f_max']!r}")
    if cfg["disp_k_min"] is None:
        cfg["disp_k_min"] = 0.0
    k_nyquist = np.pi / cfg["sensor_pitch"]
    if not np.isfinite(k_nyquist) or k_nyquist <= 0.0:
        raise ConfigError(
            f"Spatial Nyquist wavenumber overflowed for sensor_pitch={cfg['sensor_pitch']!r}"
        )
    if cfg.get("run_postprocess", True) and cfg["disp_k_min"] >= k_nyquist:
        raise ConfigError(
            f"'postprocess.k_min' ({cfg['disp_k_min']:g} rad/m) must be below spatial "
            f"Nyquist ({k_nyquist:g} rad/m for sensor_pitch={cfg['sensor_pitch']:g} m)"
        )
    if cfg["disp_k_max"] is None:
        k_wave = 2.0 * np.pi / sizing_wavelength(cfg, summary, cfg["disp_f_max"])
        if not np.isfinite(k_wave) or k_wave <= 0.0:
            raise ConfigError(
                f"Automatic 'postprocess.k_max' overflowed for f_max={cfg['disp_f_max']!r}"
            )
        if cfg["disp_k_min"] < k_nyquist:
            disp_k_max = float(min(k_nyquist, max(k_wave, 1.5 * cfg["disp_k_min"])))
            if disp_k_max <= cfg["disp_k_min"]:
                disp_k_max = float(k_nyquist)
        else:
            disp_k_max = float(max(k_wave, 1.5 * cfg["disp_k_min"]))
        if not np.isfinite(disp_k_max) or disp_k_max <= 0.0:
            raise ConfigError(f"Automatic 'postprocess.k_max' overflowed: {disp_k_max!r}")
        cfg["disp_k_max"] = disp_k_max
    _resolve_dispersion_limits(cfg)  # re-check ordering with the automatic values


def _resolve_layout_defaults(
    cfg: dict[str, Any],
    summary: Mapping[str, Any],
    *,
    custom_3d_sensors: bool = False,
) -> None:
    """Fill source/sensor geometry using the center-frequency sizing wavelength.

    Sensor pitch also resolves the shortest retained-band wavelength. A0 is
    included for free isotropic plates; other guided structures need explicit
    conservative bounds. Domain-fraction caps keep the layout inside the mesh.
    """
    wavelength = sizing_wavelength(cfg, summary, cfg["f_center"])
    sensing = cfg["sensing_length"]
    if cfg["excitation_width"] is None:
        cfg["excitation_width"] = min(0.5 * wavelength, 0.1 * sensing)
    _check_excitation_sigma(_float(cfg, "excitation_width", positive=True))
    length = 2 * cfg["absorb_length"] + sensing
    if not np.isfinite(length) or length <= 0.0:
        raise ConfigError("Total domain length (2*absorb_length + sensing_length) overflowed")
    boundary = str(cfg["source_boundary"]).strip().lower()
    if boundary in ("left", "right"):
        boundary_x = 0.0 if boundary == "left" else length
        if cfg["source_x"] is not None:
            supplied_x = _float(cfg, "source_x")
            if not np.isclose(supplied_x, boundary_x, rtol=0.0, atol=1e-12 * length):
                raise ValueError(
                    f"source_boundary: {boundary} requires source_x={boundary_x:g} m; "
                    f"got {supplied_x:g} m"
                )
        cfg["source_x"] = boundary_x
    elif cfg["source_x"] is None:
        gap = min(max(wavelength, cfg["excitation_width"]), 0.125 * sensing)
        cfg["source_x"] = cfg["absorb_length"] + max(gap, 0.5 * cfg["excitation_width"])
    _float(cfg, "source_x")
    if not 0 <= cfg["source_x"] <= length:
        raise ValueError(f"source_x={cfg['source_x']} must lie inside [0, {length}]")
    if int(cfg.get("dimension", 2)) == 3:
        width = 2.0 * cfg["absorb_width"] + cfg["sensing_width"]
        if not np.isfinite(width) or width <= 0.0:
            raise ConfigError("Total domain width (2*absorb_width + sensing_width) overflowed")
        if boundary in ("back", "front"):
            boundary_z = 0.0 if boundary == "back" else width
            if cfg["source_z"] is not None:
                supplied_z = _float(cfg, "source_z")
                if not np.isclose(supplied_z, boundary_z, rtol=0.0, atol=1e-12 * width):
                    raise ValueError(
                        f"source_boundary: {boundary} requires source_z={boundary_z:g} m; "
                        f"got {supplied_z:g} m"
                    )
            cfg["source_z"] = boundary_z
        elif cfg["source_z"] is None:
            cfg["source_z"] = 0.5 * width
        _float(cfg, "source_z")
        if not 0.0 <= cfg["source_z"] <= width:
            raise ValueError(f"source_z={cfg['source_z']} must lie inside [0, {width}]")
        if cfg.get("sensor_z") is None:
            cfg["sensor_z"] = 0.5 * width
        _float(cfg, "sensor_z")
        if not 0.0 <= cfg["sensor_z"] <= width:
            raise ValueError(f"sensor_z={cfg['sensor_z']} must lie inside [0, {width}]")
    if cfg["sensor_pitch"] is None:
        shortest = sizing_wavelength(cfg, summary, cfg.get("max_frequency") or 3 * cfg["f_center"])
        cfg["sensor_pitch"] = min(wavelength / 8.0, shortest / 4.0, 0.01 * sensing)
    _float(cfg, "sensor_pitch", positive=True)
    sensor_gap = min(2.0 * wavelength, 0.25 * sensing)
    if custom_3d_sensors:
        if cfg["sensor_offset"] is None:
            cfg["sensor_offset"] = sensor_gap
        _float(cfg, "sensor_offset")
        return
    if boundary == "right" and cfg["sensor_offset"] is None:
        # Receivers remain ordered in increasing x for FFT processing. Place the
        # last receiver to the left of a right-boundary source, then fill leftward.
        last = min(length - sensor_gap, cfg["absorb_length"] + sensing)
        if cfg["n_sensors"] is None:
            span = last - cfg["absorb_length"]
            count = min(_auto_sensor_count(span, cfg["sensor_pitch"]), MAX_AUTO_SENSORS)
            while count > 2 and last - (count - 1) * cfg["sensor_pitch"] < 0.0:
                count -= 1
            if count < 3:
                raise ConfigError("The automatic sensor array does not fit in the sensing region")
            cfg["n_sensors"] = count
        count = _int(cfg, "n_sensors", 2)
        first_pos = last - (count - 1) * cfg["sensor_pitch"]
        if -1e-12 * length <= first_pos < 0.0:
            first_pos = 0.0
        cfg["sensor_offset"] = first_pos - cfg["source_x"]
    elif cfg["sensor_offset"] is None:
        cfg["sensor_offset"] = sensor_gap
    _float(cfg, "sensor_offset")
    if cfg["n_sensors"] is None:
        first = cfg["source_x"] + cfg["sensor_offset"]
        span = cfg["absorb_length"] + sensing - first
        count = min(_auto_sensor_count(span, cfg["sensor_pitch"]), MAX_AUTO_SENSORS)
        while count > 2 and first + (count - 1) * cfg["sensor_pitch"] > length:
            count -= 1
        if count < 3:
            raise ValueError(
                "The automatic sensor array does not fit in the sensing region; set "
                "sensors.n_sensors / sensor_offset / sensor_pitch or enlarge sensing_length"
            )
        cfg["n_sensors"] = count


def _validate_unstructured_simulation(
    cfg: dict[str, Any],
    source: str,
    *,
    explicit_beta: bool = False,
    explicit_gamma: bool = False,
    explicit_implicit_tol: bool = False,
    allow_default_implicit_tol: bool = False,
    is_provenance_reload: bool = False,
) -> dict[str, Any]:
    """Validate an unstructured/CAD/Gmsh/parametric configuration without layered assumptions."""
    from wavesimfem.geometry_spec import parse_irregular_spec

    dim = int(cfg.get("dimension", 2))
    if dim == 2:
        for key in (
            "sensing_width",
            "absorb_width",
            "nz",
            "region_volumes",
            "boundary_surfaces",
            "source_z",
            "piston_radius",
            "sensor_z",
        ):
            if cfg.get(key) is not None:
                raise ValueError(f"'{key}' requires geometry.dimension=3")
        if _float(cfg, "source_fz") != 0.0:
            raise ConfigError("'source_fz' requires geometry.dimension=3")

    for key in (
        "nx",
        "ny_per_region",
        "nz",
        "sensing_length",
        "absorb_length",
        "sensing_width",
        "absorb_width",
        "vtk_slices",
    ):
        if cfg.get(key) is not None:
            raise ValueError(
                f"'{key}' applies to structured layered meshes only (mesh.source == 'layered')"
            )
    if cfg.get("vtk_mode", "auto") != "auto":
        raise ValueError(
            "'output.vtk_mode' applies to structured 3D layered meshes only "
            "(unstructured meshes always write full .vtu files)"
        )
    if (
        dim == 3
        and cfg.get("sensor_z") is not None
        and (
            cfg.get("sensor_points") is not None
            or cfg.get("sensor_layout") is not None
            or cfg.get("n_sensors") is None
            or cfg.get("sensor_y") is None
        )
    ):
        raise ValueError(
            "'sensors.sensor_z' is ignored on unstructured meshes when sensors.points or "
            "sensors.layout is used (or when n_sensors/sensor_y are omitted)"
        )

    raw_elem = str(cfg.get("element_type", "tet" if dim == 3 else "quad")).strip().lower()
    is_3d_hex = dim == 3 and raw_elem in ("hex", "hexahedron")
    allowed_deg = (1, 2, 3, 4) if is_3d_hex else (1, 2)
    deg_msg = (
        "'degree' must be 1..4 for 3D unstructured hex meshes, got {!r}"
        if is_3d_hex
        else "'degree' must be 1 or 2 for unstructured meshes, got {!r}"
    )
    _validate_common_numerics(cfg, source, degree_msg=deg_msg, allowed_degrees=allowed_deg)
    quad_raw = str(cfg.get("quadrature", "auto")).lower().strip()
    if quad_raw != "auto":
        raise ValueError(
            "mesh.quadrature applies to structured layered meshes only; "
            "use mesh.lumping for unstructured meshes."
        )
    cfg["quadrature"] = quad_raw
    for key in ("dt", "duration", "excitation_width"):
        if cfg.get(key) is not None:
            val = _float(cfg, key, positive=True)
            if key == "excitation_width":
                _check_excitation_sigma(val)
    for key in ("source_fx", "source_fy", "source_fz", "traction_max"):
        _float(cfg, key)
    for key in ("source_x", "source_y", "source_z"):
        if cfg.get(key) is not None:
            _float(cfg, key)
    _resolve_source(cfg)

    units_map = _source_units_map(dim)
    kind = str(cfg.get("source_kind", "traction")).strip().lower()
    if kind not in units_map:
        raise ValueError(f"source_kind must be one of {tuple(units_map)}, got {kind!r}")
    cfg["source_kind"] = kind
    cfg["source_units"] = units_map[kind]
    if kind in ("traction", "body_force"):
        if cfg.get("source_amplitude") is not None:
            raise ValueError("Use traction_max for traction/body_force, not source_amplitude")
        if cfg.get("source_orientation", "global") == "global" or kind == "body_force":
            if dim == 3:
                if cfg["source_fx"] == 0.0 and cfg["source_fy"] == 0.0 and cfg["source_fz"] == 0.0:
                    raise ValueError(
                        "Source direction (source_fx, source_fy, source_fz) cannot be zero"
                    )
            elif cfg["source_fx"] == 0.0 and cfg["source_fy"] == 0.0:
                raise ValueError("Source direction (source_fx, source_fy) cannot be zero")
    valid_profiles = ("gaussian", "piston", "uniform") if dim == 3 else ("gaussian", "uniform")
    if cfg.get("spatial_profile") not in valid_profiles:
        raise ValueError(f"spatial_profile must be one of {valid_profiles}")
    if cfg.get("spatial_profile") == "piston":
        if kind in ("acoustic_volume", "body_force", "pore_volume"):
            raise ValueError(
                f"spatial_profile='piston' is a 2D face profile and does not apply to "
                f"source_kind={kind!r}; use 'gaussian' or 'uniform'"
            )
        if cfg.get("piston_radius") is None:
            raise ValueError("spatial_profile='piston' requires excitation.piston_radius > 0")
        _float(cfg, "piston_radius", positive=True)
    elif cfg.get("piston_radius") is not None:
        raise ValueError("excitation.piston_radius applies only to spatial_profile='piston'")
    if dim == 3 and cfg.get("source_orientation") == "tangent":
        raise ValueError(
            "source_orientation='tangent' is ambiguous in 3D; use 'global' with "
            "(source_fx, source_fy, source_fz), or 'normal'/'inward_normal'"
        )
    valid_orients = (
        ("global", "normal", "inward_normal")
        if dim == 3
        else ("global", "normal", "inward_normal", "tangent")
    )
    if cfg.get("source_orientation") not in valid_orients:
        raise ValueError(f"source_orientation must be one of {valid_orients}")
    if kind != "traction" and cfg.get("source_orientation") != "global":
        raise ValueError("source_orientation applies only to boundary traction")
    if kind in (
        "acoustic_pressure",
        "acoustic_normal_acceleration",
        "acoustic_volume",
        "pore_pressure",
        "pore_flux",
        "pore_volume",
    ):
        if cfg.get("source_amplitude") is None:
            raise ValueError(f"source_kind '{kind}' requires excitation.source_amplitude")
        _float(cfg, "source_amplitude")
    if cfg.get("source_center") is not None:
        sc = cfg["source_center"]
        if (
            not isinstance(sc, (list, tuple, np.ndarray))
            or (isinstance(sc, np.ndarray) and sc.ndim != 1)
            or len(sc) != dim
        ):
            raise ConfigError(f"excitation.source_center must be a {dim}-element coordinate list")
        sc_vals = [_float({"v": v}, "v") for v in sc]
        if (
            dim == 3
            and cfg.get("source_z") is not None
            and not (
                is_provenance_reload
                and np.isclose(float(cfg["source_z"]), sc_vals[2], rtol=0.0, atol=1e-12)
            )
        ):
            raise ConfigError(
                "excitation.source_z cannot be combined with excitation.source_center on "
                "unstructured 3D meshes"
            )

    if cfg.get("structure_mode") == "N_layers" and cfg.get("regions") is not None:
        cfg["structure_mode"] = "custom_mesh"
    summary = structure_from_config(cfg)

    has_solid = any(not r["is_acoustic"] for r in summary["all_regions"])
    has_acoustic = bool(summary["has_acoustic"])
    has_poro = bool(summary.get("has_poroelastic", False))
    region_by_name = {str(r["name"]): r for r in summary["all_regions"]}
    if kind in ("acoustic_pressure", "acoustic_normal_acceleration", "acoustic_volume"):
        if not has_acoustic:
            raise ValueError(f"source_kind '{kind}' requires an acoustic fluid region")
    elif kind in ("pore_pressure", "pore_flux", "pore_volume"):
        if not has_poro:
            raise ValueError(f"source_kind '{kind}' requires a poroelastic region")
    elif not has_solid:
        raise ValueError(f"source_kind '{kind}' requires a solid region")

    src_reg = cfg.get("source_region")
    if src_reg is not None:
        reg_obj = region_by_name.get(str(src_reg))
        if reg_obj is None:
            raise ValueError(
                f"Unknown excitation.source_region {src_reg!r}; available: {sorted(region_by_name)}"
            )
        if kind in ("acoustic_pressure", "acoustic_normal_acceleration", "acoustic_volume"):
            if not reg_obj["is_acoustic"]:
                raise ValueError(
                    f"source_kind '{kind}' requires an acoustic fluid source_region, got {src_reg!r}"
                )
        elif kind in ("pore_pressure", "pore_flux", "pore_volume"):
            if not reg_obj.get("is_poroelastic", False):
                raise ValueError(
                    f"source_kind '{kind}' requires a poroelastic source_region, got {src_reg!r}"
                )
        elif reg_obj["is_acoustic"]:
            raise ValueError(
                f"source_kind '{kind}' requires a solid source_region, got {src_reg!r}"
            )

    sens_reg = cfg.get("sensor_region")
    if sens_reg is not None and str(sens_reg) not in region_by_name:
        raise ValueError(
            f"Unknown sensors.region {sens_reg!r}; available: {sorted(region_by_name)}"
        )

    # Clear default layered acoustic_boundaries dict if user did not specify custom fluid BCs
    # on a custom mesh (layered defaults use 'top'/'bottom'/'left'/'right' which may not exist).
    raw_ab = cfg.get("acoustic_boundaries")
    if raw_ab == {side: "rigid" for side in ("top", "bottom", "left", "right")}:
        cfg["acoustic_boundaries"] = {}

    spec = parse_irregular_spec(cfg, list(summary["all_regions"]))
    validate_observable_compatibility(spec.sensors.observable, summary, region_by_name, sens_reg)
    validate_poro_config(cfg, summary)

    _validate_solver_options(
        cfg,
        is_unstructured=True,
        explicit_beta=explicit_beta,
        explicit_gamma=explicit_gamma,
        explicit_implicit_tol=explicit_implicit_tol,
        allow_default_implicit_tol=allow_default_implicit_tol,
    )

    # Fill frequency-scaled sponge weights if omitted
    f0 = cfg["f_center"]
    scale = f0 / ABSORB_REFERENCE_FREQUENCY
    if cfg["absorb_alpha"] is None:
        cfg["absorb_alpha"] = ABSORB_ALPHA_REF * scale
    if cfg["absorb_beta"] is None:
        cfg["absorb_beta"] = ABSORB_BETA_REF / scale
    for key in ("absorb_alpha", "absorb_beta"):
        _float(cfg, key, nonneg=True)
    return summary


def _validate_simulation(
    cfg: dict[str, Any],
    source: str,
    *,
    explicit_beta: bool = False,
    explicit_gamma: bool = False,
    explicit_implicit_tol: bool = False,
    allow_default_implicit_tol: bool = False,
    is_provenance_reload: bool = False,
) -> dict[str, Any]:
    mesh_source = str(cfg.get("mesh_source") or "layered").strip().lower().replace("-", "_")
    cfg["mesh_source"] = mesh_source
    if mesh_source != "layered":
        return _validate_unstructured_simulation(
            cfg,
            source,
            explicit_beta=explicit_beta,
            explicit_gamma=explicit_gamma,
            explicit_implicit_tol=explicit_implicit_tol,
            allow_default_implicit_tol=allow_default_implicit_tol,
            is_provenance_reload=is_provenance_reload,
        )

    dim = int(cfg.get("dimension", 2))
    if dim == 2:
        for key in (
            "sensing_width",
            "absorb_width",
            "nz",
            "region_volumes",
            "boundary_surfaces",
            "source_z",
            "piston_radius",
            "sensor_z",
        ):
            if cfg.get(key) is not None:
                raise ValueError(f"'{key}' requires geometry.dimension=3")
        if _float(cfg, "source_fz") != 0.0:
            raise ConfigError("'source_fz' requires geometry.dimension=3")

    # These inputs change the physical problem or mesh discretization. Ignoring
    # them on a layered grid would silently run a different model.
    if str(cfg.get("structure_mode") or "").strip().lower() in (
        "custom_mesh",
        "custom",
        "unstructured",
        "cad",
        "gmsh",
    ):
        raise ValueError(
            "structure.mode='custom_mesh' requires an irregular mesh (mesh.source != 'layered')"
        )
    irregular_only_keys = [
        "mesh_file",
        "element_type",
        "lumping",
        "cad_units",
        "unit_scale",
        "mesh_size",
        "defect_mesh_size",
        "save_mesh",
        "region_surfaces",
        "boundary_curves",
        "region_volumes",
        "boundary_surfaces",
        "parametric",
        "regions",
        "source_center",
        "source_physical_group",
        "cracks",
        "absorb_type",
        "absorb_box",
        "absorb_radial",
        "absorb_regions",
    ]
    if dim == 2:
        irregular_only_keys.extend(
            [
                "source_orientation",
                "spatial_profile",
                "sensor_points",
                "sensor_layout",
                "solid_boundaries",
            ]
        )
    for key in irregular_only_keys:
        value = cfg.get(key)
        default = DEFAULTS[key]
        if value is not None and (
            default is None
            or isinstance(value, bool) != isinstance(default, bool)
            or value != default
        ):
            raise ValueError(f"{key} requires an irregular mesh (mesh.source != 'layered')")

    req_geom: tuple[str, ...] = (
        ("sensing_length", "absorb_length", "sensing_width", "absorb_width", "f_center")
        if dim == 3
        else ("sensing_length", "absorb_length", "f_center")
    )
    for key in req_geom:
        if cfg.get(key) is None:
            raise ValueError(f"Configuration '{source}' must specify '{key}'.")

    req_mesh = ("nx", "ny_per_region", "nz") if dim == 3 else ("nx", "ny_per_region")
    for key in req_mesh:
        if cfg.get(key) is None:
            raise ValueError(f"Configuration '{source}' must specify 'mesh.{key}'.")
    _validate_common_numerics(
        cfg,
        source,
        allowed_degrees=(1, 2, 3, 4, 5),
        degree_msg="'degree' must be 1..5 (structured Q1-Q5 elements), got {!r}",
    )
    quad_raw = str(cfg.get("quadrature", "auto")).lower().strip()
    resolve_quadrature(cfg["degree"], quad_raw, dim=dim)
    cfg["quadrature"] = quad_raw

    _float(cfg, "sensing_length", positive=True)
    _float(cfg, "absorb_length", nonneg=True)
    if dim == 3:
        _float(cfg, "sensing_width", positive=True)
        _float(cfg, "absorb_width", nonneg=True)
        _int(cfg, "nz", 1)
    for key in ("dt", "duration", "min_wavelength", "min_group_velocity"):
        if cfg.get(key) is not None:
            _float(cfg, key, positive=True)

    summary = structure_from_config(cfg)
    if dim == 2 and not summary["has_acoustic"] and cfg["absorb_length"] == 0:
        raise ValueError("absorb_length must be positive for the elastic solver")
    cfg["nx"], cfg["ny_per_region"] = mesh_resolution(cfg, summary)
    if dim == 3 and cfg.get("vtk_slices") is not None:
        length_v = 2.0 * cfg["absorb_length"] + cfg["sensing_length"]
        width_v = 2.0 * cfg["absorb_width"] + cfg["sensing_width"]
        tol_v = 1e-12 * max(length_v, width_v, summary["H_domain"])
        axis_bounds = {
            "x": (0.0, length_v),
            "y": (float(summary["y_min"]), float(summary["y_max"])),
            "z": (0.0, width_v),
        }
        for axis, vals in cfg["vtk_slices"].items():
            lo, hi = axis_bounds[axis]
            for v in vals:
                if not (lo - tol_v <= v <= hi + tol_v):
                    raise ValueError(
                        f"'output.vtk_slices.{axis}' value {v:g} m lies outside domain "
                        f"[{lo:g}, {hi:g}] m"
                    )

    custom_3d_sensors = dim == 3 and (
        cfg.get("sensor_points") is not None or cfg.get("sensor_layout") is not None
    )
    s_spec_3d = None
    if custom_3d_sensors:
        from wavesimfem.geometry_spec import generate_sensor_coordinates

        s_spec_3d = generate_sensor_coordinates(cfg)
        if len(s_spec_3d.coords) == 0:
            raise ValueError("3D sensors.points / sensors.layout produced zero sensors")
        length = 2.0 * cfg["absorb_length"] + cfg["sensing_length"]
        width = 2.0 * cfg["absorb_width"] + cfg["sensing_width"]
        tol_b = 1e-12 * max(length, width, summary["H_domain"])
        xs, ys, zs = s_spec_3d.coords[:, 0], s_spec_3d.coords[:, 1], s_spec_3d.coords[:, 2]
        if (
            np.any(xs < -tol_b)
            or np.any(xs > length + tol_b)
            or np.any(ys < summary["y_min"] - tol_b)
            or np.any(ys > summary["y_max"] + tol_b)
            or np.any(zs < -tol_b)
            or np.any(zs > width + tol_b)
        ):
            raise ValueError(
                f"3D sensor coordinates must lie inside [0, {length:g}] x "
                f"[{summary['y_min']:g}, {summary['y_max']:g}] x [0, {width:g}] m"
            )
        # Synchronize n_sensors to the resolved 3D sensor array count
        cfg["n_sensors"] = len(s_spec_3d.coords)
    _resolve_layout_defaults(cfg, summary, custom_3d_sensors=custom_3d_sensors)
    _int(cfg, "n_sensors", 1 if custom_3d_sensors else 2)
    for key in ("source_fx", "source_fy", "source_fz", "traction_max"):
        _float(cfg, key)
    _resolve_source(cfg)
    _validate_acoustic_options(cfg, summary)
    for key in ("absorb_alpha", "absorb_beta"):
        if cfg[key] is not None:
            _float(cfg, key, nonneg=True)

    _validate_solver_options(
        cfg,
        is_unstructured=False,
        explicit_beta=explicit_beta,
        explicit_gamma=explicit_gamma,
        explicit_implicit_tol=explicit_implicit_tol,
        allow_default_implicit_tol=allow_default_implicit_tol,
    )

    if not custom_3d_sensors:
        length = 2 * cfg["absorb_length"] + cfg["sensing_length"]
        sensor_start = cfg["source_x"] + cfg["sensor_offset"]
        sensor_end = sensor_start + (cfg["n_sensors"] - 1) * cfg["sensor_pitch"]
        bound_tol = 1e-12 * length
        if (
            not (np.isfinite(sensor_start) and np.isfinite(sensor_end))
            or sensor_start < -bound_tol
            or sensor_end > length + bound_tol
        ):
            raise ConfigError(
                f"Sensor array [{sensor_start:.4g}, {sensor_end:.4g}] m must lie inside [0, {length:.4g}] m"
            )
        if cfg["run_postprocess"] and cfg["n_sensors"] < 3:
            raise ValueError("Postprocessing requires at least three sensors")
    else:
        assert s_spec_3d is not None
        if cfg["run_postprocess"] or cfg.get("lamb_modes"):
            min_n = 8 if cfg.get("lamb_modes") else 3
            validate_uniform_axis(
                s_spec_3d.coords[:, 0],
                min_len=min_n,
                message=(
                    f"Postprocessing{' / lamb_modes' if cfg.get('lamb_modes') else ''} requires at "
                    f"least {min_n} sensors with uniform strictly increasing x-coordinates "
                    "(set postprocess.run_postprocess: false for 2D/3D sensor grids or custom points)"
                ),
            )

    if cfg.get("sensor_y") is not None:
        y = _float(cfg, "sensor_y")
        if not summary["y_min"] <= y <= summary["y_max"]:
            raise ValueError(
                f"sensor_y={y} must lie inside the domain [{summary['y_min']}, {summary['y_max']}]"
            )
    if custom_3d_sensors:
        assert s_spec_3d is not None
        ys_3d = s_spec_3d.coords[:, 1]
        _, eff_obs, _ = resolve_sensor_region({**cfg, "sensor_y": float(ys_3d[0])}, summary)
        for yk in np.unique(ys_3d):
            resolve_sensor_region(
                {**cfg, "sensor_y": float(yk), "sensor_observable": eff_obs}, summary
            )
    else:
        resolve_sensor_region(cfg, summary)
    _resolve_automatic_values(cfg, summary)
    return summary


def _effective_sensor_observable(cfg: Mapping[str, Any], summary: Mapping[str, Any]) -> str:
    """Resolve ``sensors.observable`` as the solver will record it."""
    observable = str(cfg.get("sensor_observable", "auto"))
    if observable != "auto":
        return observable
    if not summary.get("has_acoustic"):
        return "displacement"
    if int(cfg.get("dimension", 2)) == 3 and (
        cfg.get("sensor_points") is not None or cfg.get("sensor_layout") is not None
    ):
        from wavesimfem.geometry_spec import generate_sensor_coordinates

        s_spec = generate_sensor_coordinates(cfg)
        if len(s_spec.coords) > 0:
            return resolve_sensor_region({**cfg, "sensor_y": float(s_spec.coords[0, 1])}, summary)[
                1
            ]
    return resolve_sensor_region(cfg, summary)[1]


def _apply_cli_overrides(resolved: dict[str, Any], args: argparse.Namespace) -> None:
    overrides = {
        "solver": "solver_type",
        "structure_mode": "structure_mode",
        "output": "output_dir",
        "f_min": "disp_f_min",
        "f_max": "disp_f_max",
        "k_min": "disp_k_min",
        "k_max": "disp_k_max",
        "min_frequency": "min_frequency",
        "max_frequency": "max_frequency",
        "duration": "duration",
        "dt": "dt",
        "cfl": "CFL",
        "device": "device",
        "precision": "precision",
        "engine": "engine",
        "integrator": "integrator",
        "step_bound": "step_bound",
        "record_energy": "record_energy",
        "cuda_graphs": "cuda_graphs",
        "subcycling": "subcycling",
        "degree": "degree",
        "quadrature": "quadrature",
        "rho_inf": "rho_inf",
        "write_vtk": "write_vtk",
        "vtk_mode": "vtk_mode",
        "dimension": "dimension",
        "implicit_solver": "implicit_solver",
        "implicit_precond": "implicit_precond",
        "mpi_grid": "mpi_grid",
        "usetex": "usetex",
    }
    legacy_for = {key: legacy for legacy, (key, _) in LEGACY_DISPERSION_KEYS.items()}
    for attr, key in overrides.items():
        value = getattr(args, attr, None)
        if value is not None:
            resolved[key] = value
            resolved.pop(legacy_for.get(key, ""), None)  # CLI wins over legacy file keys
    legacy_vtx_arg = getattr(args, "write_vtx", None)
    if legacy_vtx_arg is not None:
        if not isinstance(legacy_vtx_arg, (bool, np.bool_)):
            raise ValueError(f"'write_vtx' must be true or false, got {legacy_vtx_arg!r}")
        explicit_vtk_arg = getattr(args, "write_vtk", None)
        if explicit_vtk_arg is not None and bool(explicit_vtk_arg) != bool(legacy_vtx_arg):
            raise ValueError("Specify only one of '--write-vtk' and deprecated alias '--write-vtx'")
        msg = (
            "write_vtx (--write-vtx) is deprecated and mapped to write_vtk (--write-vtk) "
            "(writes native binary ParaView .vtr/.pvd files)."
        )
        warn(msg)
        warnings.warn(msg, DeprecationWarning, stacklevel=2)
        if explicit_vtk_arg is None:
            resolved["write_vtk"] = bool(legacy_vtx_arg)
    if (
        getattr(args, "max_frequency", None) is not None
        and getattr(args, "min_frequency", None) is None
    ):
        min_f = resolved.get("min_frequency")
        if min_f is not None:
            with contextlib.suppress(ValueError, TypeError):
                if parse_quantity(min_f, "frequency") >= parse_quantity(
                    resolved["max_frequency"], "frequency"
                ):
                    resolved["min_frequency"] = None
    if getattr(args, "no_postprocess", False):
        resolved["run_postprocess"] = False


def parse_and_resolve_config(
    config_path: str | os.PathLike[str] | None = None,
    args: argparse.Namespace | None = None,
    custom_cfg: dict[str, Any] | None = None,
    validate_simulation: bool = True,
) -> dict[str, Any]:
    """Load, flatten, apply defaults and CLI overrides, and validate a configuration.

    Precedence: CLI overrides > configuration file/dictionary > :data:`DEFAULTS`.
    """
    if custom_cfg is not None:
        if not isinstance(custom_cfg, Mapping):
            raise TypeError("Configuration must be a mapping")
        raw_cfg = custom_cfg
        config_source = str(custom_cfg.get("_config_source", "Supplied Dictionary"))
    elif config_path is not None:
        config_source = os.fspath(config_path)
        raw_cfg = load_config(config_source)
    elif args is not None and getattr(args, "config", None):
        config_source = os.fspath(args.config)
        raw_cfg = load_config(config_source)
    else:
        raise ValueError("A configuration file path or configuration dictionary must be provided.")

    resolved = flatten_config(raw_cfg)

    # Smooth backward-compatible alias: output.write_vtx -> output.write_vtk
    # Resolved before CLI overrides so --write-vtk / --no-write-vtk always win cleanly.
    raw_vtk = resolved.get("write_vtk")
    raw_vtx = resolved.pop("write_vtx", None)
    if raw_vtx is not None:
        if not isinstance(raw_vtx, (bool, np.bool_)):
            raise ValueError(f"'write_vtx' must be true or false, got {raw_vtx!r}")
        if raw_vtk is not None and bool(raw_vtk) != bool(raw_vtx):
            raise ValueError(
                "Specify only one of 'output.write_vtk' and deprecated alias 'output.write_vtx'"
            )
        msg = (
            "output.write_vtx is deprecated and mapped to output.write_vtk "
            "(writes native binary ParaView .vtr/.pvd files)."
        )
        warn(msg)
        warnings.warn(msg, DeprecationWarning, stacklevel=2)
        if raw_vtk is None:
            resolved["write_vtk"] = bool(raw_vtx)

    if args is not None:
        _apply_cli_overrides(resolved, args)

    explicit_beta = resolved.get("beta_val") is not None
    explicit_gamma = resolved.get("gamma_val") is not None
    explicit_implicit_tol = resolved.get("implicit_tol") is not None
    is_provenance_reload = (
        "_config_source" in raw_cfg or "runtime" in raw_cfg or "source_units" in raw_cfg
    )
    allow_default_implicit_tol = is_provenance_reload
    explicit_element_type = resolved.get("element_type") is not None
    explicit_acoustic_boundaries = resolved.get("acoustic_boundaries") is not None

    for key, value in DEFAULTS.items():
        if resolved.get(key) is None:
            resolved[key] = (
                list(value)
                if isinstance(value, list)
                else dict(value)
                if isinstance(value, Mapping)
                else value
            )

    dim = _int(resolved, "dimension", 2)
    if dim not in (2, 3):
        raise ValueError(f"geometry.dimension must be 2 or 3, got {dim}")
    mesh_src_preview = (
        str(resolved.get("mesh_source") or "layered").strip().lower().replace("-", "_")
    )
    if dim == 3:
        if mesh_src_preview != "layered" and not explicit_element_type:
            resolved["element_type"] = "tet"
        if mesh_src_preview != "layered" and not explicit_acoustic_boundaries:
            resolved["acoustic_boundaries"] = {}
        elif mesh_src_preview == "layered" and not explicit_acoustic_boundaries:
            resolved["acoustic_boundaries"] = {side: "rigid" for side in _SIDES_3D}

    # Halfspace aliases
    for alias, canonical in (("substrate", "bottom_halfspace"), ("superstrate", "top_halfspace")):
        if resolved.get(alias) is not None:
            if resolved.get(canonical) is not None:
                raise ValueError(f"Specify only one of '{alias}' and '{canonical}'")
            resolved[canonical] = resolved.pop(alias)
        else:
            resolved.pop(alias, None)

    resolved["_config_source"] = config_source
    resolved["solver_type"] = str(resolved["solver_type"]).lower().strip()
    if resolved["solver_type"] not in ("implicit", "explicit"):
        raise ValueError("solver_type must be 'explicit' or 'implicit'")
    try:
        resolved["device"] = normalize_device_request(resolved["device"])
    except ValueError:
        raise ValueError(
            f"Invalid device '{resolved['device']}'. Choose from: {DEVICE_CHOICES_HELP}."
        ) from None
    resolved["precision"] = str(resolved["precision"]).lower().strip()
    if resolved["precision"] not in ("double", "single"):
        raise ValueError(f"precision must be 'double' or 'single', got '{resolved['precision']}'")
    resolved["engine"] = str(resolved["engine"]).lower().strip().replace("-", "_")
    if resolved["engine"] not in ("auto", "matrix_free", "csr"):
        raise ValueError(
            f"engine must be one of ('auto', 'matrix_free', 'csr'), got '{resolved['engine']}'"
        )
    resolved["integrator"] = str(resolved["integrator"]).lower().strip().replace("-", "_")
    if resolved["integrator"] not in ("rk4", "central_diff", "rkl2_split"):
        raise ValueError(
            f"integrator must be 'rk4', 'central_diff', or 'rkl2_split', got '{resolved['integrator']}'"
        )
    resolved["step_bound"] = normalize_step_bound(resolved["step_bound"])
    resolved["subcycling"] = normalize_subcycling(resolved["subcycling"])
    _bool(resolved, "record_energy")
    _bool(resolved, "cuda_graphs")
    resolved["structure_mode"] = canonicalize_mode(resolved["structure_mode"])

    _validate_output_options(resolved)
    from wavesimfem.characterisation import validate_options

    resolved["wave_characterisation"] = validate_options(resolved["wave_characterisation"], dim=dim)
    if not isinstance(resolved["lamb_modes"], (bool, np.bool_)):
        raise ValueError("postprocess.lamb_modes must be boolean")
    resolved["lamb_modes"] = bool(resolved["lamb_modes"])
    if validate_simulation:
        summary = _validate_simulation(
            resolved,
            config_source,
            explicit_beta=explicit_beta,
            explicit_gamma=explicit_gamma,
            explicit_implicit_tol=explicit_implicit_tol,
            allow_default_implicit_tol=allow_default_implicit_tol,
            is_provenance_reload=is_provenance_reload,
        )
        if resolved["run_postprocess"] and resolved["mesh_source"] == "layered":
            if resolved["lamb_modes"]:
                # Fail before the solve rather than after hours of compute.
                from wavesimfem.lamb import lamb_eligibility_error

                reason = lamb_eligibility_error(resolved, summary)
                if reason is not None:
                    raise ValueError(f"postprocess.lamb_modes: {reason}")
            wc = resolved["wave_characterisation"]
            if wc and wc["enabled"]:
                observable = _effective_sensor_observable(resolved, summary)
                if observable == "pressure":
                    if wc["component"] in ("x", "y", "z"):
                        raise ValueError(
                            "postprocess.wave_characterisation: Pressure archives do not "
                            "contain horizontal/vertical motion components"
                        )
                    wc["component"] = "pressure"
                elif wc["component"] == "pressure":
                    raise ValueError(
                        "postprocess.wave_characterisation: The selected archive does not "
                        "contain pressure sensors"
                    )
                elif wc["component"] is None:
                    wc["component"] = "y"
    return resolved


# Backward-compatibility alias
resolve_and_apply_config = parse_and_resolve_config
