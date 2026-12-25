"""Structural geometry, constitutive models, mesh layout, and preflight estimation.

Supports:
  - Isotropic, anisotropic, Kelvin-Voigt viscoelastic, and acoustic fluids
  - Explicitly selected legacy regularized-elastic fluids
  - Single plates, multilayer laminates, semi-infinite elastic halfspaces, and
    plate-substrate systems
  - A shared mesh/time layout used by both the preflight estimator and the solver
"""

from __future__ import annotations

import difflib
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from wavesimfem.constitutive_3d import (
    bunge_zxz_rotation_matrix,
    christoffel_speed_bounds_3d,
    has_x_mirror_symmetry,
    has_z_mirror_symmetry,
    isotropic_voigt_3d,
    lame_voigt_3d,
    mandel_speed_bounds_3d,
    matrix_to_voigt21,
    rotate_voigt_3d,
    rotation_matrix_y,
    validate_tensor_3d,
)
from wavesimfem.numerics import (
    RK4_STABILITY_RADIUS,
    normalize_step_bound,
    sample_stride,
    strang_split_dt_limit,
    time_grid,
    validate_tensor,
)
from wavesimfem.reporting import format_banner_box, log, warn
from wavesimfem.sources import describe_source, source_duration
from wavesimfem.storage import HISTORY_CHUNK_BYTES
from wavesimfem.units import fmt_frequency, fmt_length, fmt_time

STRUCTURE_MODES = (
    "1_layer",
    "N_layers",
    "halfspace",
    "plate_on_halfspace",
    "plate_in_halfspaces",
    "custom_mesh",
)
MATERIAL_MODELS = ("isotropic", "anisotropic", "viscoelastic", "fluid")
FLUID_SHEAR_RATIO = 0.01

_FLUID_SPEED_KEYS = ("c", "c_sound", "c_fluid", "speed")
_FLUID_BULK_KEYS = ("K", "bulk_modulus", "bulk_mod")
REGION_KEYS = frozenset(
    {
        "name",
        "thickness",
        "material_model",
        "rho",
        "E",
        "nu",
        "C",
        "Cv",
        "ply_angle_deg",
        "orientation_deg",
        "fluid_shear_reg",
        "fluid_formulation",
        "absorb_depth",
        "physical_tag",
        *_FLUID_SPEED_KEYS,
        *_FLUID_BULK_KEYS,
    }
)

#: Constitutive fields accepted by each material model (others are rejected so
#: that parameters are never silently ignored).
_MODEL_FIELDS: dict[str, frozenset[str]] = {
    "isotropic": frozenset({"E", "nu"}),
    "anisotropic": frozenset({"C", "ply_angle_deg", "orientation_deg"}),
    "viscoelastic": frozenset({"C", "Cv", "ply_angle_deg", "orientation_deg"}),
    "fluid": frozenset(
        {"E", "nu", "fluid_formulation", "fluid_shear_reg", *_FLUID_SPEED_KEYS, *_FLUID_BULK_KEYS}
    ),
}
_CONSTITUTIVE_FIELDS = frozenset().union(*_MODEL_FIELDS.values())

DEFAULT_FLUID_SHEAR_REG = 1e-8

#: Default number of implicit (Newmark) steps per period at the analysis-band
#: frequency. Trapezoidal Newmark (beta = 1/4, gamma = 1/2) is unconditionally
#: stable; its relative period error is about (omega dt)^2 / 12, i.e. 0.2 % at
#: ``max_frequency`` and 0.05 % at half of it for 40 steps per period.
DEFAULT_STEPS_PER_PERIOD = 40


# ---------------------------------------------------------------------------
# Small validation helpers
# ---------------------------------------------------------------------------
def _suggest(key: str, allowed: set[str] | frozenset[str]) -> str:
    match = difflib.get_close_matches(key, sorted(allowed), n=1)
    return f" Did you mean '{match[0]}'?" if match else ""


def _region_float(item: Mapping[str, Any], key: str, name: str) -> float:
    if key not in item or item[key] is None:
        raise ValueError(f"Region '{name}' is missing required field '{key}'")
    raw = item[key]
    if isinstance(raw, (bool, np.bool_)):
        raise ValueError(f"Region '{name}' field '{key}' must be a number, got {raw!r}")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"Region '{name}' field '{key}' must be a number, got {raw!r}") from None
    if not np.isfinite(value):
        raise ValueError(f"Region '{name}' field '{key}' must be finite, got {value}")
    return value


def _region_voigt(item: Mapping[str, Any], key: str, name: str) -> list[float]:
    if key not in item or item[key] is None:
        raise ValueError(f"Region '{name}' is missing required field '{key}'")
    raw = item[key]
    if isinstance(raw, (str, bytes, Mapping)):
        raise ValueError(
            f"Region '{name}' field '{key}' must be a list of six numbers "
            "[X11, X12, X16, X22, X26, X66]"
        )
    try:
        values: list[float] = []
        for entry in raw:
            if isinstance(entry, (bool, np.bool_)):
                raise ValueError("boolean in Voigt tensor")
            val = float(entry)
            if not np.isfinite(val):
                raise ValueError("non-finite entry in Voigt tensor")
            values.append(val)
    except (TypeError, ValueError):
        raise ValueError(
            f"Region '{name}' field '{key}' must be a list of six finite numbers "
            "[X11, X12, X16, X22, X26, X66]"
        ) from None
    if len(values) != 6:
        raise ValueError(
            f"Region '{name}' field '{key}' must have 6 entries "
            f"[X11, X12, X16, X22, X26, X66], got {len(values)}"
        )
    return values


def canonicalize_mode(mode_str: str | None) -> str:
    """Normalize a user-provided structure mode to its canonical identifier.

    Raises
    ------
    ValueError
        If ``mode_str`` does not match a recognized structural category.
    """
    if mode_str is None:
        return "N_layers"
    s = str(mode_str).strip().lower().replace("-", "_").replace(" ", "_")
    if s in ("1_layer", "1layer", "single", "single_layer", "1", "one_layer"):
        return "1_layer"
    if s in ("n_layers", "nlayers", "multilayer", "multi_layer", "n"):
        return "N_layers"
    if s in ("halfspace", "half_space", "rayleigh", "single_halfspace", "halfspace_only"):
        return "halfspace"
    if any(
        k in s for k in ("on_halfspace", "over_halfspace", "over_a_halfspace", "on_a_halfspace")
    ):
        return "plate_on_halfspace"
    if any(
        k in s for k in ("between_2_halfspaces", "between_halfspaces", "in_halfspaces", "embedded")
    ):
        return "plate_in_halfspaces"
    if s in ("custom_mesh", "custom", "unstructured", "cad", "gmsh"):
        return "custom_mesh"
    raise ValueError(
        f"Unknown structure_mode '{mode_str}'. Choose from: {', '.join(STRUCTURE_MODES)}."
    )


def compute_rayleigh_speed(c_T: float, c_L: float | None = None, nu: float | None = None) -> float:
    """Rayleigh surface-wave speed of an isotropic solid.

    Solves Rayleigh's cubic ``ξ³ - 8ξ² + 8(3 - 2η)ξ - 16(1 - η) = 0`` with
    ``ξ = (c_R/c_T)²`` and ``η = (c_T/c_L)² = (1 - 2ν)/(2(1 - ν))``, returning the
    unique physical root in ``(0, 1)``. Falls back to Viktorov's approximation.
    """
    if isinstance(c_T, (bool, np.bool_)) or not np.isfinite(float(c_T)) or float(c_T) <= 0.0:
        raise ValueError(f"c_T must be finite and positive, got {c_T!r}")
    c_t_val = float(c_T)
    if nu is not None:
        if isinstance(nu, (bool, np.bool_)) or not np.isfinite(float(nu)):
            raise ValueError(f"nu must be finite and in (-1, 0.5), got {nu!r}")
        nu_val = float(nu)
        if not -1.0 < nu_val < 0.5:
            raise ValueError(f"nu must satisfy -1 < nu < 0.5, got {nu!r}")
        eta = (1.0 - 2.0 * nu_val) / (2.0 * (1.0 - nu_val))
    elif c_L is not None:
        if isinstance(c_L, (bool, np.bool_)) or not np.isfinite(float(c_L)) or float(c_L) <= 0.0:
            raise ValueError(f"c_L must be finite and positive, got {c_L!r}")
        c_l_val = float(c_L)
        if 3.0 * c_l_val**2 <= 4.0 * c_t_val**2:
            raise ValueError(
                f"Isotropic Rayleigh speed requires c_L > (2/sqrt(3)) * c_T (-1 < nu < 0.5), "
                f"got c_L={c_L!r}, c_T={c_T!r}"
            )
        eta = (c_t_val / c_l_val) ** 2
    else:
        return 0.92 * c_t_val
    roots = np.roots([1.0, -8.0, 8.0 * (3.0 - 2.0 * eta), -16.0 * (1.0 - eta)])
    valid = [r.real for r in roots if abs(r.imag) < 1e-10 and 0.0 < r.real < 1.0]
    if valid:
        return float(c_t_val * np.sqrt(valid[0]))
    return float(c_t_val * (0.862 + 1.14 * nu) / (1.0 + nu)) if nu is not None else 0.92 * c_t_val


def _infer_model(item: Mapping[str, Any]) -> str:
    """Infer the constitutive model when ``material_model`` is omitted."""
    if "Cv" in item:
        return "viscoelastic"
    if "C" in item:
        return "anisotropic"
    if any(k in item for k in (*_FLUID_SPEED_KEYS, *_FLUID_BULK_KEYS)):
        return "fluid"
    if "E" in item and "nu" in item:
        return "isotropic"
    raise ValueError("cannot infer 'material_model'; please specify it explicitly")


def _normalize_region(
    item: Mapping[str, Any],
    default_name: str,
    role: str,
    is_halfspace: bool,
    halfspace_type: str | None,
    y_bot: float,
    *,
    require_thickness: bool = True,
    dim: int = 2,
) -> dict[str, Any]:
    """Validate one subdomain region and precompute its material constants."""
    if not isinstance(item, Mapping):
        raise ValueError(f"{role} definition must be a mapping, got {type(item).__name__}")
    dim_int = int(dim)
    if dim_int not in (2, 3):
        raise ValueError(f"dimension must be 2 or 3, got {dim!r}")
    name = str(item.get("name", default_name))
    if "min_elems_y" in item:
        raise ValueError(
            f"Region '{name}': min_elems_y is no longer supported. Specify exact "
            "mesh.ny_per_region counts for all regions in bottom-to-top order."
        )
    unknown = set(item) - REGION_KEYS
    if unknown:
        key = sorted(unknown)[0]
        raise ValueError(
            f"Region '{name}' has unknown field(s) {sorted(unknown)}.{_suggest(key, REGION_KEYS)}"
        )
    if "absorb_depth" in item and not is_halfspace:
        raise ValueError(f"Region '{name}': 'absorb_depth' is only valid for halfspaces")
    if dim_int == 2 and ("ply_angle_deg" in item or "orientation_deg" in item):
        raise ValueError(
            f"Region '{name}': 'ply_angle_deg' and 'orientation_deg' require geometry.dimension=3"
        )

    if require_thickness or item.get("thickness") is not None:
        h = _region_float(item, "thickness", name)
        if h <= 0:
            raise ValueError(f"Region '{name}' thickness must be positive, got {h}")
    else:
        h = 0.0
    rho = _region_float(item, "rho", name)
    if rho <= 0:
        raise ValueError(f"Region '{name}' density rho must be positive, got {rho}")

    raw_model = item.get("material_model")
    try:
        model = _infer_model(item) if raw_model is None else str(raw_model).lower().strip()
    except ValueError as exc:
        raise ValueError(f"Region '{name}': {exc}") from None
    if model in ("acoustic_fluid", "water", "acoustic"):
        model = "fluid"
    if model not in MATERIAL_MODELS:
        raise ValueError(
            f"Region '{name}' has unknown material_model '{raw_model}'. "
            f"Must be one of {', '.join(MATERIAL_MODELS)}."
        )
    ignored = sorted((set(item) & _CONSTITUTIVE_FIELDS) - _MODEL_FIELDS[model])
    if ignored:
        raise ValueError(
            f"Region '{name}': field(s) {ignored} are not used by material_model '{model}'"
            + ("; use 'viscoelastic' for Kelvin-Voigt damping (C + Cv)" if "Cv" in ignored else "")
        )

    entry: dict[str, Any] = {
        "name": name,
        "role": role,
        "thickness": h,
        "material_model": model,
        "rho": rho,
        "y_bot": y_bot,
        "y_top": y_bot + h,
        "is_halfspace": is_halfspace,
        "halfspace_type": halfspace_type,
        "is_fluid": model == "fluid",
        "is_acoustic": False,
        "is_legacy_fluid": False,
    }
    if item.get("physical_tag") is not None:
        raw_tag = item["physical_tag"]
        if isinstance(raw_tag, (bool, np.bool_)) or not isinstance(raw_tag, (int, np.integer)):
            raise ValueError(f"Region '{name}': physical_tag must be a positive integer")
        tag_int = int(raw_tag)
        if tag_int <= 0:
            raise ValueError(f"Region '{name}': physical_tag must be positive, got {tag_int}")
        entry["physical_tag"] = tag_int

    if model == "fluid":
        speed_keys = [k for k in _FLUID_SPEED_KEYS if k in item]
        bulk_keys = [k for k in _FLUID_BULK_KEYS if k in item]
        elastic_keys = [k for k in ("E", "nu") if k in item]
        if len(speed_keys) > 1 or len(bulk_keys) > 1:
            raise ValueError(f"Fluid '{name}': duplicate aliases {speed_keys + bulk_keys}")
        if sum(bool(keys) for keys in (speed_keys, bulk_keys, elastic_keys)) != 1:
            raise ValueError(
                f"Fluid '{name}': specify exactly one of sound speed, bulk modulus, or E and nu"
            )
        if elastic_keys and len(elastic_keys) != 2:
            raise ValueError(f"Fluid '{name}': E and nu must be supplied together")
        speed_key = next((k for k in _FLUID_SPEED_KEYS if item.get(k) is not None), None)
        bulk_key = next((k for k in _FLUID_BULK_KEYS if item.get(k) is not None), None)
        if speed_key is not None:
            c_sound = _region_float(item, speed_key, name)
            if c_sound <= 0:
                raise ValueError(f"Fluid '{name}' sound speed must be positive, got {c_sound}")
            K_val = rho * c_sound**2
        elif bulk_key is not None:
            K_val = _region_float(item, bulk_key, name)
            if K_val <= 0:
                raise ValueError(f"Fluid '{name}' bulk modulus must be positive, got {K_val}")
            c_sound = float(np.sqrt(K_val / rho))
        elif "E" in item and "nu" in item:
            E = _region_float(item, "E", name)
            nu = _region_float(item, "nu", name)
            if E <= 0 or not -1 < nu < 0.5:
                raise ValueError(f"Fluid '{name}' requires E > 0 and -1 < nu < 0.5")
            K_val = E / (3.0 * (1.0 - 2.0 * nu))
            c_sound = float(np.sqrt(K_val / rho))
        else:
            raise ValueError(f"Fluid '{name}' requires a sound speed 'c' or bulk modulus 'K'")

        formulation = str(item.get("fluid_formulation", "acoustic")).lower().strip()
        if formulation not in ("acoustic", "regularized_elastic"):
            raise ValueError(
                f"Fluid '{name}' fluid_formulation must be 'acoustic' or 'regularized_elastic'"
            )
        if formulation == "acoustic" and "fluid_shear_reg" in item:
            raise ValueError(
                f"Fluid '{name}': fluid_shear_reg is unused by acoustic pressure physics; "
                "remove it or explicitly set fluid_formulation: regularized_elastic"
            )
        entry.update(
            c_fluid=c_sound,
            c_L=c_sound,
            K=K_val,
            c_physical_min=c_sound,
            fluid_formulation=formulation,
            is_acoustic=formulation == "acoustic",
            is_legacy_fluid=formulation == "regularized_elastic",
        )
        if dim_int == 3:
            entry.update(
                z_mirror_symmetric=True,
                x_mirror_symmetric=True,
            )
        if formulation == "regularized_elastic":
            fluid_shear_reg = _region_float(
                {"fluid_shear_reg": item.get("fluid_shear_reg", DEFAULT_FLUID_SHEAR_REG)},
                "fluid_shear_reg",
                name,
            )
            if not 0 < fluid_shear_reg <= 1e-2:
                raise ValueError(
                    f"Fluid '{name}' fluid_shear_reg must be in (0, 0.01], got {fluid_shear_reg}"
                )
            mu = fluid_shear_reg * K_val
            lmbda = K_val - (2.0 / 3.0) * mu
            nu_eff = lmbda / (2.0 * (lmbda + mu))
            entry.update(
                fluid_shear_reg=fluid_shear_reg,
                E=2.0 * mu * (1.0 + nu_eff),
                nu=nu_eff,
                mu=mu,
                lmbda=lmbda,
                c_L=float(np.sqrt((lmbda + 2 * mu) / rho)),
                c_T=float(np.sqrt(mu / rho)),
            )
            if dim_int == 3:
                entry["C_mat"] = lame_voigt_3d(lmbda, mu)
    elif model == "isotropic":
        E = _region_float(item, "E", name)
        nu = _region_float(item, "nu", name)
        if E <= 0 or not -1.0 < nu < 0.5:
            raise ValueError(f"Region '{name}': require finite E > 0 and -1 < nu < 0.5")
        mu = E / (2.0 * (1.0 + nu))
        lmbda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        c_T = float(np.sqrt(mu / rho))
        entry.update(
            E=E,
            nu=nu,
            mu=mu,
            lmbda=lmbda,
            c_L=float(np.sqrt((lmbda + 2.0 * mu) / rho)),
            c_T=c_T,
            c_physical_min=c_T,
        )
        if dim_int == 3:
            entry.update(
                C_mat=isotropic_voigt_3d(E, nu),
                z_mirror_symmetric=True,
                x_mirror_symmetric=True,
            )
    elif dim_int == 3:
        if "C" not in item or item["C"] is None:
            raise ValueError(f"Region '{name}' is missing required field 'C'")
        C_mat = validate_tensor_3d(item["C"], f"Region '{name}' C", positive=True)
        has_ply = item.get("ply_angle_deg") is not None
        has_ori = item.get("orientation_deg") is not None
        if has_ply and has_ori:
            raise ValueError(
                f"Region '{name}': specify at most one of 'ply_angle_deg' and 'orientation_deg'"
            )
        rot: np.ndarray | None = None
        if has_ply:
            rot = rotation_matrix_y(_region_float(item, "ply_angle_deg", name))
            entry["ply_angle_deg"] = float(item["ply_angle_deg"])
        elif has_ori:
            raw_ori = item["orientation_deg"]
            if isinstance(raw_ori, (str, bytes, Mapping)):
                raise ValueError(
                    f"Region '{name}' orientation_deg must be a 3-element list [phi1, Phi, phi2]"
                )
            try:
                ori_vals = list(raw_ori)
            except TypeError as exc:
                raise ValueError(
                    f"Region '{name}' orientation_deg must be a 3-element list [phi1, Phi, phi2]"
                ) from exc
            if len(ori_vals) != 3 or any(isinstance(v, (bool, np.bool_)) for v in ori_vals):
                raise ValueError(
                    f"Region '{name}' orientation_deg must have 3 finite angles [phi1, Phi, phi2]"
                )
            try:
                ori_floats = [float(v) for v in ori_vals]
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Region '{name}' orientation_deg must have 3 finite angles [phi1, Phi, phi2]"
                ) from exc
            rot = bunge_zxz_rotation_matrix(*ori_floats)
            entry["orientation_deg"] = ori_floats
        C_local_mat = C_mat
        if rot is not None:
            entry["C_local_mat"] = C_local_mat
            entry["orientation_R"] = rot
            C_mat = rotate_voigt_3d(C_local_mat, rot)
        # Evaluate bulk-speed bounds on unrotated C_local_mat so c_L/c_T/c_physical_min are SO(3)-invariant.
        c_mandel_min, c_mandel_max = mandel_speed_bounds_3d(C_local_mat, rho)
        c_min, c_max = christoffel_speed_bounds_3d(C_local_mat, rho)
        z_sym = has_z_mirror_symmetry(C_mat)
        x_sym = has_x_mirror_symmetry(C_mat)
        entry.update(
            C=matrix_to_voigt21(C_mat).tolist(),
            C_mat=C_mat,
            c_L=c_max,
            c_T=c_min,
            c_physical_min=c_min,
            c_mandel_min=c_mandel_min,
            c_mandel_max=c_mandel_max,
            z_mirror_symmetric=z_sym,
            x_mirror_symmetric=x_sym,
        )
        if model == "viscoelastic":
            if "Cv" not in item or item["Cv"] is None:
                raise ValueError(f"Region '{name}' is missing required field 'Cv'")
            Cv_mat = validate_tensor_3d(item["Cv"], f"Region '{name}' Cv", positive=False)
            if rot is not None:
                entry["Cv_local_mat"] = Cv_mat
                Cv_mat = rotate_voigt_3d(Cv_mat, rot)
            entry.update(
                Cv=matrix_to_voigt21(Cv_mat).tolist(),
                Cv_mat=Cv_mat,
                z_mirror_symmetric=z_sym and has_z_mirror_symmetry(Cv_mat),
                x_mirror_symmetric=x_sym and has_x_mirror_symmetry(Cv_mat),
            )
    else:
        C = _region_voigt(item, "C", name)
        C_mat = validate_tensor(C, f"Region '{name}' C")
        # Bounds from the orthonormal (Kelvin) strain representation.
        scale = np.diag([1.0, 1.0, np.sqrt(2.0)])
        eig = np.linalg.eigvalsh(scale @ C_mat @ scale)
        c_T = float(np.sqrt(eig[0] / (2 * rho)))
        entry.update(
            C=C,
            C_mat=C_mat,
            c_L=float(np.sqrt(eig[-1] / rho)),
            c_T=c_T,
            c_physical_min=c_T,
        )
        if model == "viscoelastic":
            Cv = _region_voigt(item, "Cv", name)
            entry.update(Cv=Cv, Cv_mat=validate_tensor(Cv, f"Region '{name}' Cv", positive=False))
    return entry


def _halfspace_absorb_depth(
    cfg: Mapping[str, Any], h: float, default_frac: float, label: str
) -> float:
    raw = cfg.get("absorb_depth")
    if raw is None:
        raw = default_frac * h
    if isinstance(raw, (bool, np.bool_)):
        raise ValueError(f"{label} absorb_depth must be a finite number in (0, {h}], got {raw!r}")
    try:
        absorb_depth = float(raw)
    except (TypeError, ValueError):
        raise ValueError(
            f"{label} absorb_depth must be a finite number in (0, {h}], got {raw!r}"
        ) from None
    if not np.isfinite(absorb_depth) or absorb_depth <= 0 or absorb_depth > h:
        raise ValueError(f"{label} absorb_depth must be in (0, {h}], got {absorb_depth}")
    return absorb_depth


def _speed_summary(regions: list[dict[str, Any]], prefix: str) -> dict[str, float | None]:
    solids = [r for r in regions if not r.get("is_fluid", False)]
    shear_regions = solids or [r for r in regions if r.get("is_legacy_fluid", False)]
    return {
        f"c_T_{prefix}min": min((r["c_T"] for r in shear_regions), default=None),
        f"c_T_{prefix}max": max((r["c_T"] for r in shear_regions), default=None),
        f"c_L_{prefix}min": min(r["c_L"] for r in regions),
        f"c_L_{prefix}max": max(r["c_L"] for r in regions),
    }


def normalize_structure(
    mode: str | None = None,
    single_layer_input: dict[str, Any] | None = None,
    layers_input: list[dict[str, Any]] | None = None,
    halfspace_input: dict[str, Any] | None = None,
    bottom_hs_input: dict[str, Any] | None = None,
    top_hs_input: dict[str, Any] | None = None,
    regions_input: list[dict[str, Any]] | None = None,
    parametric_input: Mapping[str, Any] | None = None,
    *,
    dim: int = 2,
) -> dict[str, Any]:
    """Normalize plates, a pristine halfspace, plate-halfspace, or custom-mesh systems.

    Returns a summary dictionary with all regions ordered bottom-to-top, the
    domain extents, and wave-speed bounds used for mesh and time-step sizing.
    """
    mode = canonicalize_mode(mode or "N_layers")
    dim_int = int(dim)

    if mode == "custom_mesh":
        if not regions_input or not isinstance(regions_input, list):
            raise ValueError(
                "structure.mode is 'custom_mesh', so structure.regions must be a non-empty list."
            )
        norm_regions: list[dict[str, Any]] = []
        for idx, reg in enumerate(regions_input):
            entry = _normalize_region(
                reg,
                f"Region {idx + 1}",
                "Custom Region",
                False,
                None,
                0.0,
                require_thickness=False,
                dim=dim_int,
            )
            entry["tag"] = int(entry.get("physical_tag", idx + 1))
            norm_regions.append(entry)
        first = norm_regions[0]
        # Characteristic vertical extent before external mesh loading
        y_min_est, y_max_est = 0.0, 1.0
        if isinstance(parametric_input, Mapping):
            geom = str(parametric_input.get("geometry", "")).strip().lower()
            if (
                geom in ("cylinder_in_fluid", "sphere_in_fluid")
                and "radius_outer" in parametric_input
            ):
                r_out = float(parametric_input["radius_outer"])
                center = parametric_input.get("center", (0.0, 0.0, 0.0))
                cy = (
                    float(center[1])
                    if isinstance(center, (list, tuple)) and len(center) >= 2
                    else 0.0
                )
                y_min_est, y_max_est = cy - r_out, cy + r_out
            elif (
                geom in ("plate_with_defect", "plate_with_defect_3d")
                and "thickness" in parametric_input
            ):
                y_min_est, y_max_est = 0.0, float(parametric_input["thickness"])
            elif geom in ("irregular_cavity", "irregular_cavity_3d"):
                y_min_est, y_max_est = 0.0, float(parametric_input.get("height", 1.0))
        elif sum(r["thickness"] for r in norm_regions) > 0.0:
            y_min_est, y_max_est = 0.0, float(sum(r["thickness"] for r in norm_regions))
        h_domain_est = max(y_max_est - y_min_est, 1e-12)
        return {
            "dimension": dim_int,
            "structure_mode": mode,
            "all_regions": norm_regions,
            "plate_layers": norm_regions,
            "bottom_halfspace": None,
            "top_halfspace": None,
            "has_bottom_halfspace": False,
            "has_top_halfspace": False,
            "H_plate": 0.0,
            "y_min": y_min_est,
            "y_max": y_max_est,
            "H_domain": h_domain_est,
            **_speed_summary(norm_regions, ""),
            "c_wave_min": min(r["c_physical_min"] for r in norm_regions),
            "has_fluid": any(r["is_fluid"] for r in norm_regions),
            "has_acoustic": any(r["is_acoustic"] for r in norm_regions),
            "has_legacy_fluid": any(r["is_legacy_fluid"] for r in norm_regions),
            "c_fluid_min": min((r["c_fluid"] for r in norm_regions if r["is_fluid"]), default=None),
            **_speed_summary(norm_regions, "plate_"),
            "c_L_plate_top": first["c_L"],
            "c_T_plate_top": first.get("c_T"),
            "rho_plate_top": first["rho"],
        }

    if mode == "halfspace":
        if halfspace_input is not None and bottom_hs_input is not None:
            raise ValueError("Specify only one of 'halfspace' and 'substrate'/'bottom_halfspace'")
        hs_cfg = halfspace_input if halfspace_input is not None else bottom_hs_input
        if hs_cfg is None:
            raise ValueError(
                "structure.mode is 'halfspace', but 'halfspace' (or 'substrate') is not defined."
            )
        if not isinstance(hs_cfg, Mapping):
            raise ValueError(f"Halfspace definition must be a mapping, got {type(hs_cfg).__name__}")
        h_hs = _region_float(hs_cfg, "thickness", str(hs_cfg.get("name", "Halfspace")))
        norm_hs = _normalize_region(
            hs_cfg, "Halfspace", "Halfspace", True, "bottom", -h_hs, dim=dim_int
        )
        norm_hs["absorb_depth"] = _halfspace_absorb_depth(hs_cfg, h_hs, 0.6, "Halfspace")
        norm_hs["tag"] = 1
        is_solid_iso = norm_hs["material_model"] == "isotropic"
        c_R = (
            compute_rayleigh_speed(norm_hs["c_T"], c_L=norm_hs["c_L"], nu=norm_hs["nu"])
            if is_solid_iso
            else None
        )
        norm_hs["c_R"] = c_R
        speeds = _speed_summary([norm_hs], "")
        return {
            "dimension": dim_int,
            "structure_mode": mode,
            "all_regions": [norm_hs],
            "plate_layers": [],
            "bottom_halfspace": norm_hs,
            "top_halfspace": None,
            "has_bottom_halfspace": True,
            "has_top_halfspace": False,
            "H_plate": 0.0,
            "y_min": -h_hs,
            "y_max": 0.0,
            "H_domain": h_hs,
            **speeds,
            "c_wave_min": norm_hs["c_physical_min"],
            "has_fluid": norm_hs["is_fluid"],
            "has_acoustic": norm_hs["is_acoustic"],
            "has_legacy_fluid": norm_hs["is_legacy_fluid"],
            "c_fluid_min": norm_hs.get("c_fluid"),
            "c_R": c_R,
            "c_T_plate_min": norm_hs.get("c_T"),
            "c_T_plate_max": norm_hs.get("c_T"),
            "c_L_plate_min": norm_hs["c_L"],
            "c_L_plate_max": norm_hs["c_L"],
            "c_L_plate_top": norm_hs["c_L"],
            "c_T_plate_top": norm_hs.get("c_T"),
            "rho_plate_top": norm_hs["rho"],
        }

    if layers_input is not None and not isinstance(layers_input, list):
        raise ValueError("'layers' must be a list of region definitions")
    if single_layer_input is not None and layers_input is not None:
        raise ValueError("Specify only one of 'single_layer' and 'layers'")
    if mode == "1_layer":
        if single_layer_input is not None:
            plate_cfg = [single_layer_input]
        elif layers_input:
            if len(layers_input) != 1:
                raise ValueError(
                    f"structure.mode '1_layer' requires exactly one layer, got "
                    f"{len(layers_input)}; use mode 'N_layers' for laminates."
                )
            plate_cfg = list(layers_input)
        else:
            raise ValueError("structure.mode is '1_layer', but 'single_layer' is not defined.")
    elif layers_input:
        plate_cfg = list(layers_input)
    elif single_layer_input is not None:
        plate_cfg = [single_layer_input]
    else:
        raise ValueError(f"structure.mode is '{mode}', but the 'layers' list is not defined.")

    bot_hs_dict = top_hs_dict = None
    if mode in ("plate_on_halfspace", "plate_in_halfspaces"):
        if bottom_hs_input is not None and halfspace_input is not None:
            raise ValueError("Specify only one of 'halfspace' and 'substrate'/'bottom_halfspace'")
        bot_hs_dict = bottom_hs_input if bottom_hs_input is not None else halfspace_input
        if bot_hs_dict is None:
            raise ValueError(
                f"structure.mode is '{mode}', but 'substrate' (or 'bottom_halfspace') is not defined."
            )
    if mode == "plate_in_halfspaces":
        top_hs_dict = top_hs_input
        if top_hs_dict is None:
            raise ValueError(
                "structure.mode is 'plate_in_halfspaces', but 'superstrate' "
                "(or 'top_halfspace') is not defined."
            )

    norm_plate_layers = []
    y_curr = 0.0
    for idx, lyr in enumerate(plate_cfg):
        role = f"Plate L{idx + 1}" if len(plate_cfg) > 1 else "Plate (Single)"
        entry = _normalize_region(lyr, f"Layer {idx + 1}", role, False, None, y_curr, dim=dim_int)
        y_curr += entry["thickness"]
        norm_plate_layers.append(entry)
    H_plate = y_curr

    norm_bot_hs = norm_top_hs = None
    if bot_hs_dict is not None:
        if not isinstance(bot_hs_dict, Mapping):
            raise ValueError(
                f"Substrate definition must be a mapping, got {type(bot_hs_dict).__name__}"
            )
        h_sub = _region_float(
            bot_hs_dict, "thickness", str(bot_hs_dict.get("name", "Bottom Substrate"))
        )
        norm_bot_hs = _normalize_region(
            bot_hs_dict, "Bottom Substrate", "Substrate", True, "bottom", -h_sub, dim=dim_int
        )
        norm_bot_hs["absorb_depth"] = _halfspace_absorb_depth(
            bot_hs_dict, h_sub, 0.75, "Bottom halfspace"
        )
    if top_hs_dict is not None:
        if not isinstance(top_hs_dict, Mapping):
            raise ValueError(
                f"Superstrate definition must be a mapping, got {type(top_hs_dict).__name__}"
            )
        h_sup = _region_float(
            top_hs_dict, "thickness", str(top_hs_dict.get("name", "Top Superstrate"))
        )
        norm_top_hs = _normalize_region(
            top_hs_dict, "Top Superstrate", "Superstrate", True, "top", H_plate, dim=dim_int
        )
        norm_top_hs["absorb_depth"] = _halfspace_absorb_depth(
            top_hs_dict, h_sup, 0.75, "Top halfspace"
        )

    all_regions = [r for r in (norm_bot_hs, *norm_plate_layers, norm_top_hs) if r is not None]
    for idx, reg in enumerate(all_regions):
        reg["tag"] = idx + 1

    y_min = all_regions[0]["y_bot"]
    y_max = all_regions[-1]["y_top"]
    top_plate = norm_plate_layers[-1]
    return {
        "dimension": dim_int,
        "structure_mode": mode,
        "all_regions": all_regions,
        "plate_layers": norm_plate_layers,
        "bottom_halfspace": norm_bot_hs,
        "top_halfspace": norm_top_hs,
        "has_bottom_halfspace": norm_bot_hs is not None,
        "has_top_halfspace": norm_top_hs is not None,
        "H_plate": H_plate,
        "y_min": y_min,
        "y_max": y_max,
        "H_domain": y_max - y_min,
        **_speed_summary(all_regions, ""),
        "c_wave_min": min(r["c_physical_min"] for r in all_regions),
        "has_fluid": any(r["is_fluid"] for r in all_regions),
        "has_acoustic": any(r["is_acoustic"] for r in all_regions),
        "has_legacy_fluid": any(r["is_legacy_fluid"] for r in all_regions),
        "c_fluid_min": min((r["c_fluid"] for r in all_regions if r["is_fluid"]), default=None),
        **_speed_summary(norm_plate_layers, "plate_"),
        "c_L_plate_top": top_plate["c_L"],
        "c_T_plate_top": top_plate.get("c_T"),
        "rho_plate_top": top_plate["rho"],
    }


def structure_from_config(cfg: Mapping[str, Any], mode: str | None = None) -> dict[str, Any]:
    """Normalize the structure described by a resolved (flat) configuration."""
    return normalize_structure(
        mode=mode or cfg.get("structure_mode", "N_layers"),
        single_layer_input=cfg.get("single_layer"),
        layers_input=cfg.get("layers"),
        halfspace_input=cfg.get("halfspace"),
        bottom_hs_input=cfg.get("bottom_halfspace"),
        top_hs_input=cfg.get("top_halfspace"),
        regions_input=cfg.get("regions"),
        parametric_input=cfg.get("parametric"),
        dim=int(cfg.get("dimension", 2)),
    )


# ---------------------------------------------------------------------------
# Mesh / time layout shared by the solver and the preflight estimator
# ---------------------------------------------------------------------------
@lru_cache(maxsize=256)
def a0_wavenumber(frequency: float, thickness: float, c_L: float, c_T: float) -> float:
    """Fundamental antisymmetric Rayleigh–Lamb root for a free isotropic plate.

    Solve the real, sub-shear branch using half-thickness-scaled variables.
    At very small/large frequency-thickness use its thin-plate/Rayleigh limit,
    avoiding cancellation of the characteristic equation in those limits.
    """
    from scipy.optimize import brentq

    if (
        any(isinstance(v, (bool, np.bool_)) for v in (frequency, thickness, c_L, c_T))
        or not all(np.isfinite(v) and v > 0 for v in (frequency, thickness, c_L, c_T))
        or 3.0 * float(c_L) ** 2 <= 4.0 * float(c_T) ** 2
    ):
        raise ValueError(
            "A0 requires positive finite frequency/thickness and c_L > (2/sqrt(3)) * c_T (-1 < nu < 0.5)"
        )
    half = thickness / 2
    omega = 2 * np.pi * frequency
    s = omega * half / c_T
    ratio = c_T / c_L
    rayleigh = compute_rayleigh_speed(c_T, c_L=c_L)
    if s > 30:
        return omega / rayleigh
    # omega = B k², B = h*c_T*sqrt((1-c_T²/c_L²)/3)
    bending = thickness * c_T * np.sqrt((1 - ratio**2) / 3)
    thin = np.sqrt(omega / bending)
    if s < 1e-5:
        return thin

    def residual(x: float) -> float:
        p = np.sqrt(x * x - (s * ratio) ** 2)
        q = np.sqrt(x * x - s * s)
        return np.tanh(q) / np.tanh(p) - (x * x + q * q) ** 2 / (4 * x * x * p * q)

    lower = s * (1 + 1e-9)
    upper = max(2 * thin * half, 2 * s * c_T / rayleigh)
    while residual(upper) <= 0.0:
        upper *= 2.0
    return brentq(residual, lower, upper, xtol=1e-13, rtol=1e-12) / half


def _free_isotropic_plate(summary: Mapping[str, Any]) -> Mapping[str, Any] | None:
    regions = summary["all_regions"]
    if (
        len(regions) == 1
        and not regions[0]["is_halfspace"]
        and regions[0]["material_model"] == "isotropic"
    ):
        return regions[0]
    return None


def sizing_wavelength(
    cfg: Mapping[str, Any], summary: Mapping[str, Any], frequency: float
) -> float:
    """Shortest sizing wavelength, including A0 for a free isotropic plate.

    ``min_wavelength`` is a user-supplied conservative bound across the entire
    retained band, also used for sensor sampling and dispersion display.
    """
    wavelength = reference_wave_speed(summary) / frequency
    plate = _free_isotropic_plate(summary)
    if plate is not None:
        wavelength = min(
            wavelength,
            2 * np.pi / a0_wavenumber(frequency, plate["thickness"], plate["c_L"], plate["c_T"]),
        )
    if cfg.get("min_wavelength") is not None:
        wavelength = min(wavelength, float(cfg["min_wavelength"]))
    return wavelength


def sizing_group_velocity(cfg: Mapping[str, Any], summary: Mapping[str, Any]) -> float:
    """A0/reference packet-speed estimate over the arrival-sizing band.

    This is not an all-mode lower bound: higher Lamb modes can have arbitrarily
    small group velocities near their cutoffs. ``min_group_velocity`` supplies
    an independent lower bound for the particular modes/frequencies of interest.
    """
    speed = reference_wave_speed(summary)
    plate = _free_isotropic_plate(summary)
    if plate is not None:
        high = float(cfg.get("max_frequency") or 3 * float(cfg["f_center"]))
        low = float(cfg.get("min_frequency") or min(float(cfg["f_center"]) / 5, 0.5 * high))
        for frequency in np.geomspace(low, high, 32):
            delta = frequency * 1e-3
            args = (plate["thickness"], plate["c_L"], plate["c_T"])
            derivative = (
                a0_wavenumber(frequency + delta, *args) - a0_wavenumber(frequency - delta, *args)
            ) / (2 * delta)
            speed = min(speed, 2 * np.pi / derivative)
    if cfg.get("min_group_velocity") is not None:
        speed = min(speed, float(cfg["min_group_velocity"]))
    return speed


def duration_sizing_notes(
    cfg: Mapping[str, Any], summary: Mapping[str, Any]
) -> tuple[str, list[str]]:
    """Describe the arrival-window contract and identify unsupported guarantees.

    A finite recording window cannot capture every packet at a mode cutoff.
    User-provided duration or group velocity expresses the selected recording
    target; an automatic A0 window is only an estimate for that branch.
    """
    if cfg.get("duration") is not None:
        return "user-specified duration", []
    if cfg.get("min_group_velocity") is not None:
        return "user-supplied group-velocity bound with A0/reference estimate", []
    plate = _free_isotropic_plate(summary)
    if plate is not None:
        # First nonzero thickness resonance: a shear half-wave across the full
        # plate thickness (the A1 cutoff); c_L > c_T for a stable isotropic solid.
        cutoff = plate["c_T"] / (2 * plate["thickness"])
        high = float(cfg.get("max_frequency") or 3 * float(cfg["f_center"]))
        warnings = []
        if high >= cutoff:
            warnings.append(
                "Automatic duration estimates A0 arrivals only. The arrival-sizing band "
                f"extends to {fmt_frequency(high)}, reaching higher Lamb modes "
                f"(first cutoff {fmt_frequency(cutoff)}). Their group velocities can "
                "approach zero near cutoffs, so this window may truncate their arrivals. "
                "Set solver.duration or solver.min_group_velocity from the modes and "
                "frequencies you intend to retain; no finite window covers every cutoff."
            )
        return "A0/reference estimate over the arrival-sizing band", warnings
    if summary["structure_mode"] != "halfspace":
        return "bulk/reference estimate", [
            "Automatic duration uses a bulk/reference speed and does not bound guided-mode "
            "arrivals for this structure. Set solver.duration or solver.min_group_velocity "
            "from an independent dispersion calculation for the modes and frequencies "
            "you intend to retain."
        ]
    return "halfspace reference-speed estimate", []


@dataclass(frozen=True)
class MeshLayout:
    """Exact configured mesh counts and their resulting physical cell dimensions.

    ``mesh_frequency`` is the analysis/time-sampling band retained for API
    compatibility; it never determines the mesh counts.
    """

    mesh_frequency: float
    h_x: float
    h_y_per_region: list[float]
    plate_length: float
    nx: int
    ny_per_region: list[int]
    h_min: float
    duration: float
    nz: int = 1
    h_z: float | None = None
    plate_width: float | None = None
    dim: int = 2

    @property
    def ny(self) -> int:
        return sum(self.ny_per_region)

    @property
    def total_elements(self) -> int:
        return self.nx * self.ny * self.nz


def mesh_resolution(cfg: Mapping[str, Any], summary: Mapping[str, Any]) -> tuple[int, list[int]]:
    """Validate explicit element counts without selecting or refining a mesh."""

    def count(value: Any, name: str) -> int:
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
            or value < 1
            or int(value) != value
        ):
            raise ValueError(f"'{name}' must be a positive integer, got {value!r}")
        return int(value)

    if cfg.get("nx") is None or cfg.get("ny_per_region") is None:
        raise ValueError(
            "Specify mesh.nx and mesh.ny_per_region explicitly; automatic mesh sizing "
            "is no longer supported."
        )
    nx = count(cfg["nx"], "mesh.nx")
    values = cfg["ny_per_region"]
    if not isinstance(values, list):
        raise ValueError("'mesh.ny_per_region' must be a list of positive integers")
    regions = summary["all_regions"]
    if len(values) != len(regions):
        names = ", ".join(region["name"] for region in regions)
        raise ValueError(
            f"'mesh.ny_per_region' must have {len(regions)} entries in bottom-to-top "
            f"order ({names}); got {len(values)}"
        )
    return nx, [count(value, f"mesh.ny_per_region[{i}]") for i, value in enumerate(values)]


def mesh_vertical_tolerance(cfg: Mapping[str, Any], summary: Mapping[str, Any]) -> float:
    """Geometric tolerance shared by sensor selection and mesh assembly."""
    _, rows = mesh_resolution(cfg, summary)
    return min(r["thickness"] / n for r, n in zip(summary["all_regions"], rows, strict=True)) * 1e-6


def sensor_region_candidates(
    cfg: Mapping[str, Any], summary: Mapping[str, Any]
) -> tuple[float, list[dict[str, Any]]]:
    """Resolve receiver height and touching regions using the mesh tolerance."""
    y = cfg.get("sensor_y")
    y = (
        float(summary["H_plate"] if summary["has_top_halfspace"] else summary["y_max"])
        if y is None
        else float(y)
    )
    tol = mesh_vertical_tolerance(cfg, summary)
    candidates = [
        r
        for r in summary["all_regions"]
        if r["y_bot"] - tol <= y <= r["y_top"] + tol
        and (cfg.get("sensor_region") is None or r["name"] == cfg["sensor_region"])
    ]
    return y, candidates


def resolve_sensor_region(
    cfg: Mapping[str, Any], summary: Mapping[str, Any]
) -> tuple[float, str, dict[str, Any]]:
    """Validate the receiver observable and select its material side."""
    y, candidates = sensor_region_candidates(cfg, summary)
    if not candidates:
        raise ValueError(
            f"sensor_region {cfg['sensor_region']!r} does not contain or touch sensor_y={y:g}"
            if cfg.get("sensor_region") is not None
            else f"No region at sensor_y={y:g}"
        )
    observable = cfg.get("sensor_observable", "auto")
    if observable == "auto":
        observable = (
            "pressure" if all(r.get("is_acoustic", False) for r in candidates) else "displacement"
        )
    compatible = [
        r
        for r in candidates
        if r.get("is_acoustic", False) == (observable in ("pressure", "particle_velocity"))
    ]
    if not compatible:
        raise ValueError(f"No region at sensor_y={y:g} supports sensor_observable {observable!r}")
    if (
        len(compatible) > 1
        and observable == "particle_velocity"
        and cfg.get("sensor_region") is None
    ):
        raise ValueError(
            "Particle velocity at a fluid-fluid interface requires sensors.region to select a side"
        )
    return y, observable, compatible[0]


def compute_mesh_layout(cfg: Mapping[str, Any], summary: Mapping[str, Any]) -> MeshLayout:
    """Use the exact user-supplied mesh, preserving every material interface."""
    dim = int(cfg.get("dimension", summary.get("dimension", 2)))
    f_center = float(cfg["f_center"])
    mesh_frequency = float(cfg.get("max_frequency") or 3.0 * f_center)
    plate_length = 2.0 * float(cfg["absorb_length"]) + float(cfg["sensing_length"])
    nx, ny_per_region = mesh_resolution(cfg, summary)
    regions = summary["all_regions"]
    h_x = plate_length / nx
    h_y_per_region = [r["thickness"] / n for r, n in zip(regions, ny_per_region, strict=True)]
    if dim == 3:
        if cfg.get("nz") is None:
            raise ValueError("3D structured mesh requires mesh.nz")
        nz = int(cfg["nz"])
        if nz < 1:
            raise ValueError(f"mesh.nz must be a positive integer, got {cfg['nz']!r}")
        plate_width: float | None = 2.0 * float(cfg["absorb_width"]) + float(cfg["sensing_width"])
        h_z: float | None = plate_width / nz
        h_min = min(h_x, *h_y_per_region, h_z)
    else:
        nz = 1
        plate_width = None
        h_z = None
        h_min = min(h_x, *h_y_per_region)
    if cfg.get("duration") is not None:
        duration = float(cfg["duration"])
    else:
        speed_for_T = sizing_group_velocity(cfg, summary)
        first = float(cfg.get("sensor_offset") or 0)
        last = first + (int(cfg.get("n_sensors") or 1) - 1) * float(cfg.get("sensor_pitch") or 0)
        travel_distance = max(float(cfg["sensing_length"]), abs(first), abs(last))
        pulse = source_duration(
            str(cfg.get("source_type") or "ricker"), f_center, cfg.get("n_cycles")
        )
        duration = travel_distance / speed_for_T * float(cfg["time_factor"]) + pulse
    return MeshLayout(
        mesh_frequency=mesh_frequency,
        h_x=h_x,
        h_y_per_region=h_y_per_region,
        plate_length=plate_length,
        nx=nx,
        ny_per_region=ny_per_region,
        h_min=h_min,
        duration=duration,
        nz=nz,
        h_z=h_z,
        plate_width=plate_width,
        dim=dim,
    )


def reference_wave_speed(summary: Mapping[str, Any]) -> float:
    """Bulk reference speed, using ``c_R`` for a halfspace when available.

    Sizing helpers tighten this reference with A0 dispersion and user-supplied
    conservative bounds; the reference alone does not bound all guided modes.
    """
    return float(summary.get("c_R") or summary["c_wave_min"])


def implicit_time_step(mesh_frequency: float, steps_per_period: float) -> float:
    """Accuracy-driven Newmark step ``1 / (steps_per_period · max_frequency)``.

    Trapezoidal Newmark is unconditionally stable, so the step is set by temporal
    accuracy at the highest resolved frequency only. It is deliberately independent
    of the smallest element: thin layers (adhesives, coatings) no longer force tiny
    steps.
    """
    if not (mesh_frequency > 0 and steps_per_period > 0):
        raise ValueError("mesh_frequency and steps_per_period must be positive")
    return 1.0 / (steps_per_period * mesh_frequency)


def _voigt_stiffness(region: Mapping[str, Any]) -> np.ndarray:
    if region["material_model"] in ("isotropic", "fluid"):
        lam, mu = float(region["lmbda"]), float(region["mu"])
        return np.array([[lam + 2 * mu, lam, 0.0], [lam, lam + 2 * mu, 0.0], [0.0, 0.0, mu]])
    return np.asarray(region["C_mat"], dtype=float)


def resolve_quadrature(degree: int, quadrature: str | None = "auto", *, dim: int = 2) -> str:
    """Resolve element quadrature mode to ``'exact'`` or ``'gll'``.

    In 2D, ``'auto'`` preserves exact Gauss-Legendre integration for Q1/Q2
    (bit-identical to v1.4.0) and selects collocated GLL for Q3-Q5.
    In 3D, ``'auto'`` selects collocated GLL across Q1-Q5.
    """
    deg = int(degree)
    if deg < 1:
        raise ValueError(f"Element degree must be >= 1, got {degree}")
    q = "auto" if quadrature is None else str(quadrature).lower().strip()
    if q not in ("auto", "exact", "gll"):
        raise ValueError(f"quadrature must be 'auto', 'exact', or 'gll', got {quadrature!r}")
    if q == "auto":
        if int(dim) == 3:
            return "gll"
        return "exact" if deg <= 2 else "gll"
    if q == "exact" and deg >= 3:
        raise ValueError(
            f"quadrature='exact' is only supported for Q1/Q2 (degree <= 2); "
            f"Q{deg} requires collocated GLL quadrature ('gll' or 'auto')"
        )
    return q


@lru_cache(maxsize=16)
def _gll_1d(degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1D Gauss-Lobatto-Legendre nodes, weights, and differentiation matrix on ``[0, 1]``.

    Returns ``(nodes, weights, D1)`` where ``D1[q, b] = dL_b/dxi(nodes[q])`` on ``[0, 1]``.
    """
    from numpy.polynomial.legendre import Legendre

    deg = int(degree)
    if deg < 1:
        raise ValueError(f"Element degree must be >= 1, got {degree}")
    if deg == 1:
        nodes = np.array([0.0, 1.0], dtype=np.float64)
        weights = np.array([0.5, 0.5], dtype=np.float64)
        d1 = np.array([[-1.0, 1.0], [-1.0, 1.0]], dtype=np.float64)
        return nodes, weights, d1

    p_leg = Legendre.basis(deg)
    interior = np.sort(p_leg.deriv().roots().real)
    xi = np.concatenate(([-1.0], interior, [1.0]))
    nodes = 0.5 * (1.0 + xi)
    nodes[0] = 0.0
    nodes[-1] = 1.0
    p_vals = p_leg(xi)
    weights = 1.0 / (deg * (deg + 1) * (p_vals**2))
    # Enforce exact symmetry and unit sum
    weights = 0.5 * (weights + weights[::-1])
    weights /= float(np.sum(weights))

    n1 = deg + 1
    d1 = np.zeros((n1, n1), dtype=np.float64)
    for q in range(n1):
        for b in range(n1):
            if q != b:
                d1[q, b] = (p_vals[q] / p_vals[b]) / (nodes[q] - nodes[b])
        d1[q, q] = -float(np.sum(d1[q]))
    return nodes, weights, d1


@lru_cache(maxsize=16)
def _gll_reference_1d(degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1D Gauss-Legendre weights and GLL Lagrange basis/derivatives on ``[0, 1]``."""
    from numpy.polynomial.legendre import leggauss

    nodes, _, _ = _gll_1d(degree)
    xi_q, w_q = leggauss(degree + 1)
    tq = 0.5 * (1.0 + xi_q)
    wq = 0.5 * w_q
    n1 = len(nodes)
    nq1 = len(tq)
    basis = np.ones((nq1, n1), dtype=float)
    dbasis = np.zeros((nq1, n1), dtype=float)
    for i in range(n1):
        for j in range(n1):
            if j != i:
                basis[:, i] *= (tq - nodes[j]) / (nodes[i] - nodes[j])
        for k in range(n1):
            if k == i:
                continue
            prod = np.full(nq1, 1.0 / (nodes[i] - nodes[k]), dtype=float)
            for j in range(n1):
                if j != i and j != k:
                    prod *= (tq - nodes[j]) / (nodes[i] - nodes[j])
            dbasis[:, i] += prod
    return wq, basis, dbasis


def _element_integrands(
    hx: float, hy: float, degree: int, *, quadrature: str = "exact"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quadrature weights, scalar shape values and strain operators on an ``hx × hy`` cell.

    Supports exact Gauss-Legendre integration (``quadrature='exact'``) and
    collocated Gauss-Lobatto-Legendre spectral quadrature (``quadrature='gll'``).
    """
    quad = resolve_quadrature(degree, quadrature)
    if quad == "gll":
        _, wq, dbasis = _gll_1d(int(degree))
        basis = np.eye(len(wq), dtype=float)
    else:
        wq, basis, dbasis = _gll_reference_1d(int(degree))
    nq1, n1 = basis.shape
    weights = np.outer(wq, wq).ravel() * (hx * hy)
    shape = np.einsum("ai,bj->abij", basis, basis).reshape(nq1 * nq1, n1 * n1)
    d_dx = np.einsum("ai,bj->abij", dbasis, basis).reshape(nq1 * nq1, n1 * n1) / hx
    d_dy = np.einsum("ai,bj->abij", basis, dbasis).reshape(nq1 * nq1, n1 * n1) / hy
    strain = np.zeros((nq1 * nq1, 3, 2 * n1 * n1))  # [e_xx, e_yy, 2 e_xy], interleaved (u_x, u_y)
    strain[:, 0, 0::2] = d_dx
    strain[:, 1, 1::2] = d_dy
    strain[:, 2, 0::2] = d_dy
    strain[:, 2, 1::2] = d_dx
    return weights, shape, strain


def _tensor_row_sums(
    weights: np.ndarray, strain: np.ndarray, tensor: np.ndarray, *, absolute_integrand: bool
) -> np.ndarray:
    """Absolute row sums of ``∫ Bᵀ D B``; optionally of ``∫ |Bᵀ D B|`` (entry-wise bound)."""
    per_q = np.einsum("qai,ab,qbj->qij", strain, tensor, strain)
    if absolute_integrand:
        return np.einsum("q,qij->i", weights, np.abs(per_q))
    return np.abs(np.einsum("q,qij->ij", weights, per_q)).sum(axis=1)


def _voigt_stiffness_3d(region: Mapping[str, Any]) -> np.ndarray:
    if "C_mat" in region:
        return np.asarray(region["C_mat"], dtype=np.float64)
    return lame_voigt_3d(float(region["lmbda"]), float(region["mu"]))


def _element_operator_bounds_3d(
    cfg: Mapping[str, Any], summary: Mapping[str, Any], layout: MeshLayout
) -> tuple[float, float]:
    """Memory-lean exact 3D element Gershgorin bounds ``(B_K, B_C)`` for Q1-Q5 hexes."""
    degree = int(cfg.get("degree", 2))
    quadrature = resolve_quadrature(degree, cfg.get("quadrature", "auto"), dim=3)
    alpha = float(cfg.get("absorb_alpha") or 0.0)
    beta = float(cfg.get("absorb_beta") or 0.0)
    hx = layout.h_x
    hz = float(layout.h_z)
    if quadrature == "gll":
        _, wq, dbasis = _gll_1d(degree)
        basis = np.eye(len(wq), dtype=np.float64)
    else:
        wq, basis, dbasis = _gll_reference_1d(degree)
    nq1, n1 = basis.shape
    nq = nq1**3
    nn = n1**3
    w_ref = np.einsum("a,b,c->abc", wq, wq, wq).ravel()  # (nq,)
    shape = np.einsum("ai,bj,ck->abcijk", basis, basis, basis).reshape(nq, nn)
    dx_ref = np.einsum("ai,bj,ck->abcijk", dbasis, basis, basis).reshape(nq, nn)
    dy_ref = np.einsum("ai,bj,ck->abcijk", basis, dbasis, basis).reshape(nq, nn)
    dz_ref = np.einsum("ai,bj,ck->abcijk", basis, basis, dbasis).reshape(nq, nn)
    m_ref = np.einsum("q,qi,qj->i", w_ref, shape, shape)
    abs_m_ref = np.einsum("q,qi,qj->i", w_ref, np.abs(shape), np.abs(shape))

    has_x = float(float(cfg.get("absorb_length") or 0.0) > 0.0)
    has_z = float(float(cfg.get("absorb_width") or 0.0) > 0.0)
    bound_k = bound_c = 0.0

    def _row_sums_chunked(
        b_mat: np.ndarray, tensor: np.ndarray, weights: np.ndarray, *, abs_integrand: bool
    ) -> np.ndarray:
        """Compute exact row sums of ``sum_q w_q B_q^T D B_q`` (or entrywise abs) in O(chunk) RAM."""
        ndof = b_mat.shape[2]
        ncomp = b_mat.shape[1]
        if not abs_integrand:
            # Form (nq*ncomp, ndof) scaled by w_q and D using BLAS GEMM
            db = np.einsum("ab,qbj->qaj", tensor, b_mat) * weights[:, None, None]
            k_e = b_mat.reshape(nq * ncomp, ndof).T @ db.reshape(nq * ncomp, ndof)
            return np.sum(np.abs(k_e), axis=1)
        row_sum = np.zeros(ndof, dtype=np.float64)
        chunk = 16
        for q0 in range(0, nq, chunk):
            bq = b_mat[q0 : q0 + chunk]  # (c, ncomp, ndof)
            wq_c = weights[q0 : q0 + chunk]
            dbq = np.einsum("ab,qbj->qaj", tensor, bq)
            ke_q = np.einsum("qai,qaj->qij", bq, dbq)
            row_sum += np.einsum("q,qij->i", wq_c, np.abs(ke_q))
        return row_sum

    for region, ny in zip(summary["all_regions"], layout.ny_per_region, strict=True):
        hy = region["thickness"] / ny
        vol = hx * hy * hz
        weights = w_ref * vol
        d_dx = dx_ref / hx
        d_dy = dy_ref / hy
        d_dz = dz_ref / hz
        if region.get("is_acoustic", False):
            factor = 1.0 / float(region["K"])
            mass_rows = factor * vol * m_ref
            abs_mass_rows = factor * vol * abs_m_ref
            grad = np.stack((d_dx, d_dy, d_dz), axis=1)  # (nq, 3, nn)
            scalar_tensor = np.eye(3, dtype=np.float64) / float(region["rho"])
            k_rows = _row_sums_chunked(grad, scalar_tensor, weights, abs_integrand=False)
            abs_k_rows = _row_sums_chunked(grad, scalar_tensor, weights, abs_integrand=True)
        else:
            rho = float(region["rho"])
            mass_rows = np.repeat(rho * vol * m_ref, 3)
            abs_mass_rows = np.repeat(rho * vol * abs_m_ref, 3)
            strain = np.zeros((nq, 6, 3 * nn), dtype=np.float64)
            # IEEE-176: [exx, eyy, ezz, gyz, gxz, gxy]
            strain[:, 0, 0::3] = d_dx
            strain[:, 1, 1::3] = d_dy
            strain[:, 2, 2::3] = d_dz
            strain[:, 3, 1::3] = d_dz
            strain[:, 3, 2::3] = d_dy
            strain[:, 4, 0::3] = d_dz
            strain[:, 4, 2::3] = d_dx
            strain[:, 5, 0::3] = d_dy
            strain[:, 5, 1::3] = d_dx
            stiffness = _voigt_stiffness_3d(region)
            k_rows = _row_sums_chunked(strain, stiffness, weights, abs_integrand=False)
            abs_k_rows = _row_sums_chunked(strain, stiffness, weights, abs_integrand=True)
        bound_k = max(bound_k, float(np.max(k_rows / mass_rows)))
        indicator = has_x + has_z + float(bool(region.get("is_halfspace")))
        damping_rows = indicator * (alpha * abs_mass_rows + beta * abs_k_rows)
        if region["material_model"] == "viscoelastic":
            damping_rows = damping_rows + _row_sums_chunked(
                strain, np.asarray(region["Cv_mat"], dtype=np.float64), weights, abs_integrand=False
            )
        bound_c = max(bound_c, float(np.max(damping_rows / mass_rows)))
    return bound_k, bound_c


def element_operator_bounds(
    cfg: Mapping[str, Any], summary: Mapping[str, Any], layout: MeshLayout
) -> tuple[float, float]:
    """Uncoupled element bounds ``B_K`` and ``B_C`` before meshing.

    With acoustic regions these omit interface coupling and are advisory only.

    For row-sum lumping, ``Σ_j |Σ_e Aᵉ_ij| / Σ_e mᵉ_i ≤ max_e Σ_j |Aᵉ_ij| / mᵉ_i``,
    so element-level bounds of each region's (uniform) cell bound the solver's
    assembled values from above. The sponge indicator is bounded by the number of
    active sponge axes (lateral when ``absorb_length > 0``, transverse when
    ``absorb_width > 0`` in 3D, plus vertical in halfspace regions); integrands
    are bounded entry-wise by their absolute values.

    Returns
    -------
    (B_K, B_C)
        Bounds of ``ρ(M_L⁻¹K)`` [rad²/s²] and ``ρ(M_L⁻¹C)`` [1/s].
    """
    if layout.dim == 3:
        return _element_operator_bounds_3d(cfg, summary, layout)
    degree = int(cfg.get("degree", 2))
    quadrature = resolve_quadrature(degree, cfg.get("quadrature", "auto"))
    alpha = float(cfg.get("absorb_alpha") or 0.0)
    beta = float(cfg.get("absorb_beta") or 0.0)
    hx = layout.plate_length / layout.nx
    bound_k = bound_c = 0.0
    regions = summary["all_regions"]
    for region, ny in zip(regions, layout.ny_per_region, strict=True):
        weights, shape, strain = _element_integrands(
            hx, region["thickness"] / ny, degree, quadrature=quadrature
        )
        if region.get("is_acoustic", False):
            factor = 1.0 / float(region["K"])
            mass_rows = factor * np.einsum("q,qi,qj->i", weights, shape, shape)
            abs_mass_rows = factor * np.einsum("q,qi,qj->i", weights, np.abs(shape), np.abs(shape))
            gradient = np.stack((strain[:, 0, 0::2], strain[:, 1, 1::2]), axis=1)
            scalar_tensor = np.eye(2) / float(region["rho"])
            k_rows = _tensor_row_sums(weights, gradient, scalar_tensor, absolute_integrand=False)
            abs_k_rows = _tensor_row_sums(weights, gradient, scalar_tensor, absolute_integrand=True)
        else:
            rho = float(region["rho"])
            mass_rows = np.repeat(rho * np.einsum("q,qi,qj->i", weights, shape, shape), 2)
            abs_mass_rows = np.repeat(
                rho * np.einsum("q,qi,qj->i", weights, np.abs(shape), np.abs(shape)), 2
            )
            stiffness = _voigt_stiffness(region)
            k_rows = _tensor_row_sums(weights, strain, stiffness, absolute_integrand=False)
            abs_k_rows = _tensor_row_sums(weights, strain, stiffness, absolute_integrand=True)
        bound_k = max(bound_k, float(np.max(k_rows / mass_rows)))
        has_lateral = float(float(cfg.get("absorb_length") or 0.0) > 0.0)
        indicator = has_lateral + float(bool(region.get("is_halfspace")))
        damping_rows = indicator * (alpha * abs_mass_rows + beta * abs_k_rows)
        if region["material_model"] == "viscoelastic":  # exact: Cv is not indicator-weighted
            damping_rows = damping_rows + _tensor_row_sums(
                weights, strain, np.asarray(region["Cv_mat"]), absolute_integrand=False
            )
        bound_c = max(bound_c, float(np.max(damping_rows / mass_rows)))
    return bound_k, bound_c


def explicit_time_step_estimate(
    cfg: Mapping[str, Any], summary: Mapping[str, Any], layout: MeshLayout
) -> float:
    """Pre-assembly explicit step from element bounds.

    Uses ``CFL · R_RK4 / max(√B_K, B_C)`` for ``integrator="rk4"``, the Jury
    bound ``CFL · 2 / (hypot(√B_K, B_C / 2) + B_C / 2)`` for
    ``integrator="central_diff"``, and ``CFL · 2√2 / √B_K`` for
    ``integrator="rkl2_split"`` (damping handled unconditionally by RKL2).

    For elastic-only models this is a conservative certificate. Acoustic models
    require a coupled assembled check; this estimate has no stability guarantee.
    """
    bound_k, bound_c = element_operator_bounds(cfg, summary, layout)
    integrator = str(cfg.get("integrator", "rk4")).lower().strip().replace("-", "_")
    if integrator == "central_diff":
        w0 = float(np.sqrt(max(0.0, bound_k)))
        denom = float(np.hypot(w0, 0.5 * bound_c) + 0.5 * bound_c)
        return float(cfg["CFL"]) * (2.0 / denom) if denom > 0.0 else float("inf")
    if integrator == "rkl2_split":
        return float(cfg["CFL"]) * strang_split_dt_limit(bound_k, 0.0)
    return float(cfg["CFL"]) * RK4_STABILITY_RADIUS / max(np.sqrt(bound_k), bound_c)


#: Minimum number of time samples required by the FFT post-processing.
MIN_POSTPROCESS_SAMPLES = 32
#: Default sensor sampling rate in multiples of the analysis maximum frequency.
AUTO_SAMPLES_PER_MESH_PERIOD = 20


def sampled_time_grid(
    cfg: Mapping[str, Any], layout: MeshLayout, requested_dt: float
) -> tuple[float, int, int]:
    """Shared solver/preflight grid with uniform samples ending at the duration.

    Round the step count up to a multiple of the recording stride. This can only
    reduce the requested maximum step, preserving its stability/accuracy limit.
    """
    dt, n_steps = time_grid(layout.duration, requested_dt)
    min_samples = MIN_POSTPROCESS_SAMPLES if cfg.get("run_postprocess", True) else 2
    if cfg.get("run_postprocess", True) and n_steps + 1 < min_samples:
        raise ValueError(
            f"Postprocessing requires at least {min_samples} time samples "
            f"(got {n_steps + 1}); reduce dt or disable postprocessing"
        )
    stride = sample_stride(
        dt,
        n_steps,
        float(
            cfg.get("sensor_sample_rate") or AUTO_SAMPLES_PER_MESH_PERIOD * layout.mesh_frequency
        ),
        # Keep the whole meshed band alias-free, not only the source band.
        f_max=max(
            float(cfg.get("disp_f_max") or 2 * cfg["f_center"]),
            3 * cfg["f_center"],
            float(layout.mesh_frequency),
        ),
        min_samples=min_samples,
    )
    if n_steps % stride:
        n_steps = -(-n_steps // stride) * stride
        dt = layout.duration / n_steps
    return dt, n_steps, stride


def _axis_is_periodic(
    cfg: Mapping[str, Any] | None,
    axis: str,
    *,
    has_solid: bool = True,
    has_acoustic: bool = True,
) -> bool:
    if not cfg:
        return False
    sides = ("left", "right") if axis == "x" else ("back", "front")
    keys: list[str] = []
    if has_solid:
        keys.append("solid_boundaries")
    if has_acoustic:
        keys.append("acoustic_boundaries")
    for key in keys:
        bcs = cfg.get(key)
        if isinstance(bcs, Mapping) and any(
            str(bcs.get(side, "")).strip().lower() == "periodic" for side in sides
        ):
            return True
    return False


def restricted_field_dof_counts(
    summary: Mapping[str, Any],
    layout: MeshLayout,
    degree: int,
    *,
    cfg: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    """Exact unconstrained Q-degree field counts on the layered conforming mesh.

    Adjacent regions with the same field share their interface nodes. Solid and
    pressure fields have separate interface nodes; separated components retain
    their own rows, without unused degrees of freedom in other material cells.
    """
    row_counts = {"displacement": 0, "pressure": 0}
    previous_field = None
    for region, ny in zip(summary["all_regions"], layout.ny_per_region, strict=True):
        field = "pressure" if region.get("is_acoustic", False) else "displacement"
        row_counts[field] += degree * ny + int(field != previous_field)
        previous_field = field
    if layout.dim == 3:
        has_solid = row_counts["displacement"] > 0
        has_acoustic = row_counts["pressure"] > 0
        nx_nodes = degree * layout.nx + (
            0 if _axis_is_periodic(cfg, "x", has_solid=has_solid, has_acoustic=has_acoustic) else 1
        )
        nz_nodes = degree * layout.nz + (
            0 if _axis_is_periodic(cfg, "z", has_solid=has_solid, has_acoustic=has_acoustic) else 1
        )
        return {
            "displacement": 3 * nx_nodes * nz_nodes * row_counts["displacement"],
            "pressure": nx_nodes * nz_nodes * row_counts["pressure"],
        }
    nx_nodes = degree * layout.nx + 1
    return {
        "displacement": 2 * nx_nodes * row_counts["displacement"],
        "pressure": nx_nodes * row_counts["pressure"],
    }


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
    quadrature = resolve_quadrature(degree, cfg.get("quadrature", "auto"), dim=dim)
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
        integrator = str(cfg.get("integrator", "rk4")).lower().strip().replace("-", "_")
        step_bound = normalize_step_bound(cfg.get("step_bound", "gershgorin"))
        effective_precision = precision if precision in ("single", "double") else "double"
        if requested_engine in ("csr", "matrix_free"):
            engine_est = requested_engine
        elif mf_eligible and (
            dim == 3
            or degree >= 3
            or requested_device.startswith("cuda")
            or step_bound == "certified"
            or integrator in ("central_diff", "rkl2_split")
        ):
            engine_est = "matrix_free"
        else:
            engine_est = "csr"

    duration_basis, warnings = duration_sizing_notes(cfg, summary)
    dt_caveat_warnings: list[str] = []
    element_dt_limit = None
    dt_status = "not_applicable"
    if stype == "implicit":
        steps_per_period = float(cfg.get("steps_per_period") or DEFAULT_STEPS_PER_PERIOD)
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
        if summary["has_acoustic"]:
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
    if engine_est == "matrix_free":
        bytes_per_scalar = 4 if effective_precision == "single" else 8
        vec_mem_mb = ndofs_est * bytes_per_scalar / 1024**2
        mat_mem_mb = 0.0
        if integrator == "central_diff":
            n_state_vecs = 5.5 if observable == "particle_velocity" else 5.0
        elif dim == 3:
            n_state_vecs = 10.0 if observable == "particle_velocity" else 9.0
        else:
            n_state_vecs = 11.0 if observable == "particle_velocity" else 10.0
        total_mem_est_mb = vec_mem_mb * n_state_vecs
        solver_overhead_mb = 0.5 * vec_mem_mb
    else:
        vec_mem_mb = ndofs_est * 8 / 1024**2
        nnz_per_row = ((2 * degree + 1) ** dim) * dim
        mat_mem_mb = ndofs_est * nnz_per_row * (8 + 4) / 1024**2
        n_mats = (
            (5 if stype == "implicit" else 6)
            if summary["has_acoustic"]
            else (1 if stype == "implicit" else 2)
        )
        total_mem_est_mb = vec_mem_mb * 10 + mat_mem_mb * (n_mats + 1)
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
            if cfg.get("rho_inf") is not None:
                engine_desc = f"scipy (Generalized-α ρ∞={float(cfg['rho_inf']):g}, SuperLU, double)"
            else:
                engine_desc = "scipy (Newmark-β SuperLU, double)"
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
