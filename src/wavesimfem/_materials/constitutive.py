"""Structural geometry normalization and constitutive material models."""

from __future__ import annotations

import difflib
from collections.abc import Mapping
from typing import Any

import numpy as np

from wavesimfem._poro.physics import (
    PORO_MODEL_FIELDS,
    PORO_REGION_KEYS,
    normalize_poroelastic_region,
)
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
from wavesimfem.errors import ConfigError
from wavesimfem.numerics import validate_tensor

_MAX_TAG_INT = 2**31 - 1

STRUCTURE_MODES = (
    "1_layer",
    "N_layers",
    "halfspace",
    "plate_on_halfspace",
    "plate_in_halfspaces",
    "custom_mesh",
)
MATERIAL_MODELS = ("isotropic", "anisotropic", "viscoelastic", "fluid", "poroelastic")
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
        *PORO_REGION_KEYS,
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
    "poroelastic": PORO_MODEL_FIELDS,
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
        raise ConfigError(f"Region '{name}' is missing required field '{key}'")
    raw = item[key]
    if isinstance(raw, (bool, np.bool_)):
        raise ConfigError(f"Region '{name}' field '{key}' must be a number, got {raw!r}")
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        raise ConfigError(f"Region '{name}' field '{key}' must be a number, got {raw!r}") from None
    if not np.isfinite(value):
        raise ConfigError(f"Region '{name}' field '{key}' must be finite, got {value}")
    return value


def _param_float(raw: Any, label: str, *, positive: bool = False) -> float:
    if isinstance(raw, (bool, np.bool_)):
        raise ConfigError(f"{label} must be a number, got {raw!r}")
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        raise ConfigError(f"{label} must be a number, got {raw!r}") from None
    if not np.isfinite(value):
        raise ConfigError(f"{label} must be finite, got {raw!r}")
    if positive and value <= 0.0:
        raise ConfigError(f"{label} must be positive, got {value}")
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
    except (TypeError, ValueError, OverflowError):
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
    if c_L is not None:
        if isinstance(c_L, (bool, np.bool_)) or not np.isfinite(float(c_L)) or float(c_L) <= 0.0:
            raise ValueError(f"c_L must be finite and positive, got {c_L!r}")
        c_l_val = float(c_L)
        if 3.0 * (c_l_val / c_t_val) ** 2 <= 4.0:
            raise ValueError(
                f"Isotropic Rayleigh speed requires c_L > (2/sqrt(3)) * c_T (-1 < nu < 0.5), "
                f"got c_L={c_L!r}, c_T={c_T!r}"
            )
    if nu is not None:
        if isinstance(nu, (bool, np.bool_)) or not np.isfinite(float(nu)):
            raise ValueError(f"nu must be finite and in (-1, 0.5), got {nu!r}")
        nu_val = float(nu)
        if not -1.0 < nu_val < 0.5:
            raise ValueError(f"nu must satisfy -1 < nu < 0.5, got {nu!r}")
        eta = (1.0 - 2.0 * nu_val) / (2.0 * (1.0 - nu_val))
    elif c_L is not None:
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
    if item.get("phi") is not None or item.get("graded") is not None:
        return "poroelastic"
    if item.get("Cv") is not None:
        return "viscoelastic"
    if item.get("C") is not None:
        return "anisotropic"
    if any(item.get(k) is not None for k in (*_FLUID_SPEED_KEYS, *_FLUID_BULK_KEYS)):
        return "fluid"
    if item.get("E") is not None and item.get("nu") is not None:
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
    if item.get("absorb_depth") is not None and not is_halfspace:
        raise ValueError(f"Region '{name}': 'absorb_depth' is only valid for halfspaces")
    if dim_int == 2 and (
        item.get("ply_angle_deg") is not None or item.get("orientation_deg") is not None
    ):
        raise ValueError(
            f"Region '{name}': 'ply_angle_deg' and 'orientation_deg' require geometry.dimension=3"
        )

    if require_thickness or item.get("thickness") is not None:
        h = _region_float(item, "thickness", name)
        if h <= 0:
            raise ValueError(f"Region '{name}' thickness must be positive, got {h}")
    else:
        h = 0.0
    if not np.isfinite(y_bot + h):
        raise ConfigError(
            f"Region '{name}' vertical extent overflowed (y_bot={y_bot}, thickness={h})"
        )

    raw_model = item.get("material_model")
    try:
        model = _infer_model(item) if raw_model is None else str(raw_model).lower().strip()
    except ValueError as exc:
        raise ValueError(f"Region '{name}': {exc}") from None
    if model in ("acoustic_fluid", "water", "acoustic"):
        model = "fluid"
    if model in ("biot", "porous", "biot_poroelastic"):
        model = "poroelastic"
    if model not in MATERIAL_MODELS:
        raise ValueError(
            f"Region '{name}' has unknown material_model '{raw_model}'. "
            f"Must be one of {', '.join(MATERIAL_MODELS)}."
        )
    non_null_keys = {k for k, v in item.items() if v is not None}
    ignored = sorted((non_null_keys & _CONSTITUTIVE_FIELDS) - _MODEL_FIELDS[model])
    if ignored:
        raise ValueError(
            f"Region '{name}': field(s) {ignored} are not used by material_model '{model}'"
            + ("; use 'viscoelastic' for Kelvin-Voigt damping (C + Cv)" if "Cv" in ignored else "")
        )

    if model == "poroelastic":
        if "rho" in item and item["rho"] is not None:
            raise ValueError(
                f"Region '{name}': poroelastic regions use 'rho_s' (or 'rho_1') and 'rho_f'; "
                "bulk density 'rho' is computed automatically."
            )
        poro_fields = normalize_poroelastic_region(item, name, y_bot=y_bot, h=h, dim=dim_int)
        rho = float(poro_fields["rho"])
    else:
        rho = _region_float(item, "rho", name)
        if rho <= 0 or not np.isfinite(1.0 / rho):
            raise ConfigError(
                f"Region '{name}' density rho must be positive and non-underflowing, got {rho}"
            )
        poro_fields = {}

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
        "is_poroelastic": model == "poroelastic",
    }
    if item.get("physical_tag") is not None:
        raw_tag = item["physical_tag"]
        if isinstance(raw_tag, (bool, np.bool_)) or not isinstance(raw_tag, (int, np.integer)):
            raise ValueError(f"Region '{name}': physical_tag must be a positive integer")
        tag_int = int(raw_tag)
        if tag_int <= 0 or tag_int > _MAX_TAG_INT:
            raise ConfigError(
                f"Region '{name}': physical_tag must be in [1, {_MAX_TAG_INT}], got {tag_int}"
            )
        entry["physical_tag"] = tag_int

    if model == "poroelastic":
        entry.update(poro_fields)
    elif model == "fluid":
        speed_keys = [k for k in _FLUID_SPEED_KEYS if item.get(k) is not None]
        bulk_keys = [k for k in _FLUID_BULK_KEYS if item.get(k) is not None]
        elastic_keys = [k for k in ("E", "nu") if item.get(k) is not None]
        if len(speed_keys) > 1 or len(bulk_keys) > 1:
            raise ValueError(f"Fluid '{name}': duplicate aliases {speed_keys + bulk_keys}")
        if sum(bool(keys) for keys in (speed_keys, bulk_keys, elastic_keys)) != 1:
            raise ValueError(
                f"Fluid '{name}': specify exactly one of sound speed, bulk modulus, or E and nu"
            )
        if elastic_keys and len(elastic_keys) != 2:
            raise ValueError(f"Fluid '{name}': E and nu must be supplied together")
        speed_key = speed_keys[0] if speed_keys else None
        bulk_key = bulk_keys[0] if bulk_keys else None
        if speed_key is not None:
            c_sound = _region_float(item, speed_key, name)
            if c_sound <= 0:
                raise ConfigError(f"Fluid '{name}' sound speed must be positive, got {c_sound}")
            K_val = rho * (c_sound * c_sound)
        elif bulk_key is not None:
            K_val = _region_float(item, bulk_key, name)
            if K_val <= 0:
                raise ConfigError(f"Fluid '{name}' bulk modulus must be positive, got {K_val}")
            c_sound = float(np.sqrt(K_val / rho))
        elif len(elastic_keys) == 2:
            E = _region_float(item, "E", name)
            nu = _region_float(item, "nu", name)
            if E <= 0 or not -1 < nu < 0.5:
                raise ConfigError(f"Fluid '{name}' requires E > 0 and -1 < nu < 0.5")
            K_val = E / (3.0 * (1.0 - 2.0 * nu))
            c_sound = float(np.sqrt(K_val / rho))
        else:
            raise ConfigError(f"Fluid '{name}' requires a sound speed 'c' or bulk modulus 'K'")
        if (
            not np.isfinite(K_val)
            or K_val <= 0.0
            or not np.isfinite(1.0 / K_val)
            or not np.isfinite(c_sound)
            or c_sound <= 0.0
            or not np.isfinite(c_sound * c_sound)
            or (c_sound * c_sound) <= 0.0
        ):
            raise ConfigError(
                f"Fluid '{name}' bulk modulus / sound speed overflowed or underflowed "
                f"(rho={rho:g}, K={K_val:g}, c={c_sound:g})"
            )

        formulation = str(item.get("fluid_formulation", "acoustic")).lower().strip()
        if formulation not in ("acoustic", "regularized_elastic"):
            raise ValueError(
                f"Fluid '{name}' fluid_formulation must be 'acoustic' or 'regularized_elastic'"
            )
        if formulation == "acoustic" and item.get("fluid_shear_reg") is not None:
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
            c_l_reg = float(np.sqrt((lmbda + 2 * mu) / rho))
            c_t_reg = float(np.sqrt(mu / rho))
            if not (
                np.isfinite(c_l_reg) and c_l_reg > 0.0 and np.isfinite(c_t_reg) and c_t_reg > 0.0
            ):
                raise ConfigError(
                    f"Fluid '{name}' regularized_elastic wave speeds overflowed or underflowed"
                )
            entry.update(
                fluid_shear_reg=fluid_shear_reg,
                E=2.0 * mu * (1.0 + nu_eff),
                nu=nu_eff,
                mu=mu,
                lmbda=lmbda,
                c_L=c_l_reg,
                c_T=c_t_reg,
            )
            if dim_int == 3:
                entry["C_mat"] = lame_voigt_3d(lmbda, mu)
    elif model == "isotropic":
        E = _region_float(item, "E", name)
        nu = _region_float(item, "nu", name)
        if E <= 0 or not -1.0 < nu < 0.5:
            raise ConfigError(f"Region '{name}': require finite E > 0 and -1 < nu < 0.5")
        mu = E / (2.0 * (1.0 + nu))
        lmbda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        c_L = float(np.sqrt((lmbda + 2.0 * mu) / rho))
        c_T = float(np.sqrt(mu / rho))
        if not (
            np.isfinite(mu)
            and mu > 0.0
            and np.isfinite(lmbda)
            and np.isfinite(c_L)
            and c_L > 0.0
            and np.isfinite(c_T)
            and c_T > 0.0
        ):
            raise ConfigError(
                f"Region '{name}': Lame parameters or wave speeds overflowed/underflowed"
            )
        entry.update(
            E=E,
            nu=nu,
            mu=mu,
            lmbda=lmbda,
            c_L=c_L,
            c_T=c_T,
            c_physical_min=c_T,
        )
        if dim_int == 3:
            c_iso = isotropic_voigt_3d(E, nu)
            try:
                validate_tensor_3d(c_iso, f"Region '{name}' C", positive=True)
            except ValueError as exc:
                raise ConfigError(
                    f"Region '{name}': isotropic stiffness tensor is ill-conditioned for nu={nu!r} ({exc})"
                ) from exc
            entry.update(
                C_mat=c_iso,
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
            except (TypeError, ValueError, OverflowError) as exc:
                raise ConfigError(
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
        if eig[-1] <= 0.0 or eig[0] <= 1e-12 * eig[-1]:
            raise ValueError(
                f"Region '{name}' C must be positive definite (min_eig={eig[0]:.3e}, max_eig={eig[-1]:.3e})"
            )
        with np.errstate(over="ignore"):
            c_T = float(np.sqrt(eig[0] / (2.0 * rho)))
            c_L = float(np.sqrt(eig[-1] / rho))
        if not (np.isfinite(c_L) and c_L > 0.0 and np.isfinite(c_T) and c_T > 0.0):
            raise ConfigError(
                f"Region '{name}': anisotropic wave speeds overflowed/underflowed "
                f"(rho={rho:g}, c_L={c_L:g}, c_T={c_T:g})"
            )
        entry.update(
            C=C,
            C_mat=C_mat,
            c_L=c_L,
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
    except (TypeError, ValueError, OverflowError):
        raise ConfigError(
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
            raw_geom = parametric_input.get("geometry")
            geom = (
                ("plate_with_defect_3d" if dim_int == 3 else "plate_with_defect")
                if raw_geom is None
                else str(raw_geom).strip().lower()
            )
            if (
                geom in ("cylinder_in_fluid", "sphere_in_fluid")
                and "radius_outer" in parametric_input
            ):
                r_out = _param_float(
                    parametric_input["radius_outer"],
                    "structure.parametric.radius_outer",
                    positive=True,
                )
                center = parametric_input.get("center", (0.0, 0.0, 0.0))
                cy = (
                    _param_float(center[1], "structure.parametric.center[1]")
                    if isinstance(center, (list, tuple)) and len(center) >= 2
                    else 0.0
                )
                y_min_est, y_max_est = cy - r_out, cy + r_out
            elif (
                geom in ("plate_with_defect", "plate_with_defect_3d")
                and "thickness" in parametric_input
            ):
                y_min_est = 0.0
                y_max_est = _param_float(
                    parametric_input["thickness"],
                    "structure.parametric.thickness",
                    positive=True,
                )
            elif geom in ("irregular_cavity", "irregular_cavity_3d"):
                y_min_est = 0.0
                y_max_est = _param_float(
                    parametric_input.get("height", 1.0),
                    "structure.parametric.height",
                    positive=True,
                )
            if not (
                np.isfinite(y_min_est)
                and np.isfinite(y_max_est)
                and np.isfinite(y_max_est - y_min_est)
            ):
                raise ConfigError("structure.parametric vertical extent overflowed")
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
            "has_poroelastic": any(r.get("is_poroelastic", False) for r in norm_regions),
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
            "has_poroelastic": bool(norm_hs.get("is_poroelastic", False)),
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
        "has_poroelastic": any(r.get("is_poroelastic", False) for r in all_regions),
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
