"""Structure-specific interpretation and reference curves for receiver reports.

References are physical context, not automatic identifications of measured peaks.
Free-plate Rayleigh--Lamb curves reuse :mod:`wavesimfem.lamb`; layered and
fluid-loaded structures require independent dispersion solutions. Source URLs are
included in each serializable profile so exported reports retain their provenance.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import yaml

from wavesimfem.materials import (
    FLUID_SHEAR_RATIO,
    a0_wavenumber,
    canonicalize_mode,
    compute_rayleigh_speed,
    structure_from_config,
)
from wavesimfem.storage import (
    _ARCHIVE_OBSERVABLE_SPEC as _ARCHIVE_OBSERVABLE_SPEC,
)
from wavesimfem.storage import (
    _ARCHIVE_OBSERVABLE_Z_KEY as _ARCHIVE_OBSERVABLE_Z_KEY,
)
from wavesimfem.storage import (
    _number as _number,
)
from wavesimfem.storage import (
    _scalar as _scalar,
)
from wavesimfem.storage import (
    resolve_archive_observable as resolve_archive_observable,
)
from wavesimfem.storage import (
    resolve_archive_observable_components as resolve_archive_observable_components,
)

_SOURCES = {
    "lamb": {
        "title": "Lamb (1917), On waves in an elastic plate",
        "url": "https://doi.org/10.1098/rspa.1917.0008",
    },
    "surface": {
        "title": "USGS: Body waves and surface waves",
        "url": "https://earthquake.usgs.gov/earthquakes/events/1906calif/18april/earthwaves.php",
    },
    "fluid": {
        "title": "Carcione et al. (2018), Waves at fluid-solid interfaces",
        "url": "https://doi.org/10.1093/gji/ggy262",
    },
    "anisotropic": {
        "title": "COMSOL: Christoffel equation and anisotropic wave speeds",
        "url": "https://doc.comsol.com/6.4/doc/com.comsol.help.sme/sme_ug_theory.06.026.html",
    },
}


def axial_christoffel_speeds(
    c11: float, c16: float, c66: float, rho: float
) -> tuple[float, float] | None:
    """Return axial ``(c_qP, c_qSV)`` Christoffel speeds along x, or ``None`` if invalid."""
    if not all(np.isfinite(v) for v in (c11, c16, c66, rho)) or rho <= 0.0:
        return None
    vals, vecs = np.linalg.eigh([[float(c11), float(c16)], [float(c16), float(c66)]])
    if not np.all(vals > 0.0):
        return None
    # Assign qP/qSV by polarization along propagation axis x, not eigenvalue
    # order, so materials with C66 > C11 do not swap longitudinal and shear.
    p_idx = int(np.argmax(np.abs(vecs[0])))
    s_idx = 1 - p_idx
    return float(np.sqrt(vals[p_idx] / rho)), float(np.sqrt(vals[s_idx] / rho))


def _configuration(data: Mapping[str, Any]) -> dict[str, Any] | None:
    """Read only structure fields, accepting resolved and original sectioned YAML.

    Unrelated schema additions in future archives must not break interpretation.
    An invalid present configuration raises; silently guessing its physics from
    legacy scalar metadata would conceal a corrupt or incompatible provenance.
    """
    raw = _scalar(data, "simulation_config_yaml")
    if raw is None or raw == "":
        return None
    try:
        cfg = yaml.safe_load(raw)
    except (yaml.YAMLError, TypeError) as exc:
        raise ValueError("Invalid archived simulation_config_yaml") from exc
    if not isinstance(cfg, Mapping):
        raise ValueError("Archived simulation_config_yaml must contain a mapping")
    section = cfg.get("structure", cfg)
    if not isinstance(section, Mapping):
        raise ValueError("Archived structure configuration must contain a mapping")
    flat = dict(section)
    if "mode" in flat:
        flat["structure_mode"] = flat["mode"]
    for alias, key in (("substrate", "bottom_halfspace"), ("superstrate", "top_halfspace")):
        if alias in flat and key not in flat:
            flat[key] = flat[alias]
    if "solid_boundaries" in cfg and "solid_boundaries" not in flat:
        flat["solid_boundaries"] = cfg["solid_boundaries"]
    if "dimension" not in flat:
        raw_dim = cfg.get("dimension")
        if raw_dim is None and isinstance(cfg.get("geometry"), Mapping):
            raw_dim = cfg["geometry"].get("dimension")
        if raw_dim is not None:
            flat["dimension"] = raw_dim
    return flat


def _region(region: Mapping[str, Any]) -> dict[str, Any]:
    model = region["material_model"]
    result = {
        "name": str(region["name"]),
        "role": str(region["role"]),
        "material_model": model,
        "thickness_m": float(region["thickness"]),
        "y_bot_m": float(region["y_bot"]),
        "y_top_m": float(region["y_top"]),
        "density_kg_m3": float(region["rho"]),
        "is_halfspace": bool(region["is_halfspace"]),
        "halfspace_type": region["halfspace_type"],
        "is_fluid": bool(region["is_fluid"]),
        "fluid_formulation": region.get("fluid_formulation"),
        "absorb_depth_m": _number(region, "absorb_depth", positive=True),
        "c_L_m_s": float(region["c_L"]) if model == "isotropic" else None,
        "c_T_m_s": float(region["c_T"]) if model == "isotropic" else None,
        "c_fluid_m_s": _number(region, "c_fluid", positive=True),
        "c_R_m_s": None,
    }
    if model == "isotropic":
        result["c_R_m_s"] = compute_rayleigh_speed(region["c_T"], c_L=region["c_L"])
    elif model == "fluid":
        # The artificial shear branch is not an acoustic propagation reference.
        if region.get("fluid_formulation") == "regularized_elastic":
            result["numerical_shear_speed_m_s"] = float(region["c_T"])
    elif model == "poroelastic":
        result["porosity"] = float(region["phi"])
        result["c_fast_m_s"] = float(region["c_fast"])
        result["c_slow_m_s"] = float(region["c_slow"])
        result["c_shear_m_s"] = float(region["c_T"])
    else:
        # In the solver these are Kelvin-tensor sizing bounds, not P/S speeds.
        result["sizing_c_L_m_s"] = float(region["c_L"])
        result["sizing_c_T_m_s"] = float(region["c_T"])
        c_mat = region.get("C_mat")
        if c_mat is not None and np.asarray(c_mat).shape == (6, 6):
            from wavesimfem.constitutive_3d import christoffel_speeds_3d

            speeds_3d, pols = christoffel_speeds_3d(
                np.asarray(c_mat, dtype=float), float(region["rho"]), [1.0, 0.0, 0.0]
            )
            c_qp, c_qs1, c_qs2 = (float(speeds_3d[0]), float(speeds_3d[1]), float(speeds_3d[2]))
            # Match qSV to the shear eigenvector with larger vertical (y) polarization.
            qsv_idx = 1 if abs(float(pols[1, 1])) >= abs(float(pols[1, 2])) else 2
            qsh_idx = 3 - qsv_idx
            result["axial_qP_m_s"] = c_qp
            result["axial_qSV_m_s"] = float(speeds_3d[qsv_idx])
            result["axial_qSH_m_s"] = float(speeds_3d[qsh_idx])
            result["axial_qS1_m_s"] = c_qs1
            result["axial_qS2_m_s"] = c_qs2
        else:
            c11, _, c16, _, _, c66 = region["C"]
            speeds = axial_christoffel_speeds(c11, c16, c66, region["rho"])
            if speeds is not None:
                result["axial_qP_m_s"], result["axial_qSV_m_s"] = speeds
    return result


def _legacy_regions(data: Mapping[str, Any], mode: str) -> list[dict[str, Any]]:
    """Recover geometry without assigning the top layer's speeds to every layer."""

    def vector(key: str) -> list[Any]:
        return np.asarray(data[key]).reshape(-1).tolist() if key in data else []

    names, thicknesses, models, roles = [
        vector("all_regions_" + key) for key in ("names", "thicknesses", "models", "roles")
    ]
    formulations = vector("fluid_formulations")
    if not names:
        names, thicknesses, models = [
            vector("layers_" + key) for key in ("names", "thicknesses", "models")
        ]
    if not names:
        depth = _number(data, "total_depth", positive=True)
        names = ["Archived medium" if mode == "halfspace" else "Archived plate"]
        thicknesses = [depth if mode == "halfspace" else _number(data, "plate_thickness")]
        models = [str(_scalar(data, "material_model", "unknown"))]
    if len(thicknesses) != len(names):
        thicknesses = [None] * len(names)
    y = _number(data, "y_min")
    if y is None and mode in ("1_layer", "N_layers"):
        y = 0.0
    regions = []
    for i, name in enumerate(names):
        model = str(models[i]) if i < len(models) else "unknown"
        role = str(roles[i]) if i < len(roles) else "Unknown"
        halfspace = mode == "halfspace" or role in ("Halfspace", "Substrate", "Superstrate")
        h = _number({"h": thicknesses[i]}, "h", positive=True)
        top = y + h if y is not None and h is not None else None
        raw_form = str(formulations[i]).strip() if i < len(formulations) else ""
        regions.append(
            {
                "name": str(name),
                "role": role,
                "material_model": model,
                "thickness_m": h,
                "y_bot_m": y,
                "y_top_m": top,
                "density_kg_m3": None,
                "is_halfspace": halfspace,
                "halfspace_type": "top"
                if role == "Superstrate"
                else "bottom"
                if halfspace
                else None,
                "is_fluid": model == "fluid",
                "fluid_formulation": (
                    raw_form if raw_form else ("regularized_elastic" if model == "fluid" else None)
                ),
                "absorb_depth_m": None,
                "c_L_m_s": None,
                "c_T_m_s": None,
                "c_fluid_m_s": None,
                "c_R_m_s": None,
            }
        )
        y = top
    # Scalar speeds refer to the top finite layer, or the sole halfspace.
    target = next((r for r in reversed(regions) if not r["is_halfspace"]), regions[-1])
    c_l_val = _number(data, "c_L", positive=True)
    c_t_val = _number(data, "c_T", positive=True)
    is_legacy_fluid = bool(
        _scalar(data, "is_fluid_top", False)
        or target["is_fluid"]
        or (
            c_l_val is not None
            and "c_T" in data
            and (c_t_val is None or c_t_val < FLUID_SHEAR_RATIO * c_l_val)
        )
    )
    if is_legacy_fluid:
        target.update(is_fluid=True, material_model="fluid")
        if not target.get("fluid_formulation"):
            target["fluid_formulation"] = "regularized_elastic"
        target["c_fluid_m_s"] = _number(data, "c_fluid", positive=True) or c_l_val
    elif target["material_model"] == "isotropic":
        target["c_L_m_s"] = c_l_val
        target["c_T_m_s"] = c_t_val
        if mode == "halfspace":
            target["c_R_m_s"] = _number(data, "c_R", positive=True) or (
                compute_rayleigh_speed(c_t_val, c_L=c_l_val)
                if c_l_val is not None and c_t_val is not None
                else None
            )
    target["density_kg_m3"] = _number(data, "rho", positive=True)
    return regions


def _identity(
    mode: str, regions: list[dict[str, Any]], exact: bool, *, dim: int = 2
) -> tuple[str, str, list[str]]:
    if mode == "custom_mesh":
        return "custom_mesh", f"Unstructured {dim}D domain", ["Unclassified measured waves"]
    if mode not in (
        "1_layer",
        "N_layers",
        "halfspace",
        "plate_on_halfspace",
        "plate_in_halfspaces",
    ):
        return "unknown", "Structure not established by archive", ["Unclassified measured waves"]
    models = {r["material_model"] for r in regions}
    fluids = any(r["is_fluid"] for r in regions)
    if "poroelastic" in models:
        return (
            "poroelastic_waveguide",
            "Biot poroelastic waveguide · fast, slow & shear waves",
            ["Biot P1 (fast)", "Biot P2 (slow)", "Shear / guided waves"],
        )
    if models == {"fluid"}:
        if mode == "halfspace":
            return "fluid_halfspace", "Acoustic halfspace", ["Acoustic P waves"]
        return "acoustic_waveguide", "Layered acoustic waveguide", ["Acoustic guided waves"]
    if mode == "halfspace":
        if models == {"isotropic"}:
            return (
                "solid_halfspace",
                "Solid halfspace · Rayleigh and bulk waves",
                ["Rayleigh", "P", "SV"],
            )
        if models == {"viscoelastic"}:
            return (
                "viscoelastic_halfspace",
                "Viscoelastic halfspace · surface and bulk waves",
                ["Surface-wave candidates", "Viscoelastic P-SV waves"],
            )
        if "anisotropic" not in models:
            return (
                "unknown_halfspace",
                "Halfspace · material model not established",
                ["Unclassified measured waves"],
            )
        return (
            "anisotropic_halfspace",
            "Solid halfspace · surface and quasi-bulk waves",
            ["Surface-wave candidates", "Quasi-P", "Quasi-SV"],
        )
    if any(r["is_halfspace"] and r["is_fluid"] for r in regions):
        return (
            "fluid_loaded_plate",
            "Fluid-loaded plate · guided and interface waves",
            ["Fluid-loaded guided waves", "Interface-wave candidates", "Acoustic radiation"],
        )
    if fluids:
        return (
            "solid_fluid_waveguide",
            "Solid-fluid layers · coupled guided waves",
            ["Coupled guided P-SV waves", "Acoustic waves", "Interface-wave candidates"],
        )
    if mode == "plate_on_halfspace":
        return (
            "layered_halfspace",
            "Layered halfspace · dispersive surface waves",
            ["Dispersive Rayleigh-type waves", "P-SV body waves"],
        )
    if mode == "plate_in_halfspaces":
        return (
            "embedded_plate",
            "Embedded solid layers · guided and radiating waves",
            ["Guided P-SV candidates", "Bulk radiation", "Interface-wave candidates"],
        )
    if exact:
        return (
            "free_isotropic_plate",
            "Free isotropic plate · Lamb waves",
            ["A0", "S0", "Higher Lamb modes if excited"],
        )
    if len(regions) == 1 and models == {"viscoelastic"}:
        return (
            "viscoelastic_plate",
            "Viscoelastic plate · guided P-SV waves",
            ["Viscoelastic guided waves"],
        )
    if len(regions) == 1 and "anisotropic" in models:
        return (
            "anisotropic_plate",
            "Anisotropic plate · guided P-SV waves",
            ["Anisotropic guided waves"],
        )
    if len(regions) == 1:
        return (
            "single_plate",
            "Single plate · guided P-SV waves",
            ["Guided / quasi-Lamb waves"],
        )
    return "layered_plate", "Layered plate · guided P-SV waves", ["Guided / quasi-Lamb waves"]


def _archived_fluid_formulation(item: Mapping[str, Any]) -> dict[str, Any]:
    """Mark a fluid from an older archive as the elastic approximation."""
    item = dict(item)
    model = str(item.get("material_model", "")).strip().lower()
    fluid = model in ("fluid", "acoustic_fluid", "water", "acoustic") or (
        not model
        and any(
            k in item for k in ("c", "c_sound", "c_fluid", "speed", "K", "bulk_modulus", "bulk_mod")
        )
    )
    if fluid:
        item.setdefault("fluid_formulation", "regularized_elastic")
    return item


def structure_profile(data: Mapping[str, Any]) -> dict[str, Any]:
    """Return JSON-safe physics context from an NPZ archive or metadata mapping.

    Exact Lamb applicability requires archived material and boundary provenance.
    Legacy metadata can provide constituent reference lines, but never authorizes
    free-plate mode labels or anisotropic sizing bounds as measured wave speeds.
    """
    cfg = _configuration(data)
    raw_dim = _scalar(data, "dimension", None)
    if raw_dim is not None:
        dim = int(raw_dim)
    elif cfg is not None and cfg.get("dimension") is not None:
        dim = int(cfg["dimension"])
    else:
        coords_raw = data.get("sensor_coords")
        has_3d_coords = (
            coords_raw is not None
            and np.asarray(coords_raw).ndim == 2
            and np.asarray(coords_raw).shape[1] == 3
        )
        has_3d_comp = any(
            key in data for key in ("sensor_data_z", "sensor_data_vz", "sensor_data_qz", "sensor_z")
        )
        dim = 3 if (has_3d_coords or has_3d_comp) else 2
    thickness: float | None
    if cfg is not None:
        cfg.setdefault("dimension", dim)
        # Archives written before pressure support used regularized elasticity,
        # even when their material was called "acoustic". Preserve that physics
        # rather than reinterpreting old configuration under the new default.
        if int(_scalar(data, "schema_version", 1)) < 2:
            for key in ("single_layer", "halfspace", "bottom_halfspace", "top_halfspace"):
                item = cfg.get(key)
                if isinstance(item, Mapping):
                    cfg[key] = _archived_fluid_formulation(item)
            if isinstance(cfg.get("layers"), list):
                cfg["layers"] = [_archived_fluid_formulation(item) for item in cfg["layers"]]
        summary = structure_from_config(cfg)
        mode = summary["structure_mode"]
        regions = [_region(r) for r in summary["all_regions"]]
        thickness = float(summary["H_plate"])
    else:
        try:
            raw_mode = _scalar(data, "structure_mode", "unknown")
            mode = canonicalize_mode(raw_mode) if raw_mode != "unknown" else "unknown"
        except ValueError:
            mode = "unknown"
        regions = _legacy_regions(data, mode)
        thickness = _number(data, "plate_thickness", positive=True)
    solid_bcs = cfg.get("solid_boundaries") if isinstance(cfg, Mapping) else None
    free_plate_faces = True
    if isinstance(solid_bcs, Mapping):
        top_raw = solid_bcs.get("top")
        bot_raw = solid_bcs.get("bottom")
        top_bc = "free" if top_raw is None else str(top_raw).strip().lower()
        bot_bc = "free" if bot_raw is None else str(bot_raw).strip().lower()
        free_plate_faces = top_bc == "free" and bot_bc == "free"
    exact = bool(
        cfg is not None
        and mode in ("1_layer", "N_layers")
        and len(regions) == 1
        and regions[0]["material_model"] == "isotropic"
        and free_plate_faces
    )
    family, title, waves = _identity(mode, regions, exact, dim=dim)
    if dim == 3 and family == "free_isotropic_plate":
        waves = ["A0", "S0", "SH0", "Higher Lamb and SH modes if excited"]
    has_legacy_fluid = any(r.get("fluid_formulation") == "regularized_elastic" for r in regions)
    if has_legacy_fluid:
        title += " · legacy fluid approximation"
    interpretations = [
        "Spectral ridges and component ratios describe measured motion; mode identity needs a matching dispersion solution."
    ]
    exclusions = (
        []
        if dim == 3
        else ["Plane strain resolves x-y motion only; SH and Love waves are outside this model."]
    )
    if dim == 3:
        interpretations.append(
            "3D elasticity resolves full (u_x, u_y, u_z) vector motion including SH and quasi-shear waves."
        )
    if not exact:
        exclusions.append(
            "Free isotropic A0/S0 curves and free-plate modal labels do not apply to this profile."
        )
    if cfg is None:
        exclusions.append(
            "Full archived configuration is unavailable; region properties and boundary conditions are incomplete."
        )
    if family == "free_isotropic_plate":
        interpretations += [
            "Compare A0/S0 phase-velocity dispersion with free-plate theory; packet arrivals follow group velocity.",
            "A0/S0 reference curves do not account for higher modes or prove modal separation.",
        ]
    elif family == "solid_halfspace":
        interpretations += [
            "Compare the surface branch with the homogeneous Rayleigh speed and distinguish earlier P/SV arrivals.",
            "A Rayleigh interpretation requires surface localization; check truncation-depth convergence.",
        ]
    elif family == "layered_halfspace":
        interpretations += [
            "Inspect frequency-dependent phase velocity and x/y polarization together; multiple Rayleigh-type branches can coexist.",
            "Constituent Rayleigh speeds are comparison values, not the dispersion solution or guaranteed bounds of the layered system.",
        ]
    elif family == "fluid_loaded_plate":
        interpretations += [
            "Fluid sound-speed lines mark the onset of propagating acoustic radiation for a real horizontal phase velocity above c_f.",
            "Below c_f the corresponding fluid field is evanescent; this alone does not identify a Scholte or guided mode.",
        ]
    elif family in ("fluid_halfspace", "acoustic_waveguide"):
        interpretations += [
            "Interpret longitudinal acoustic propagation using the physical sound speed and the archived pressure or motion observable."
        ]
        exclusions.append("An inviscid acoustic fluid has no physical shear or Rayleigh branch.")
    elif family == "custom_mesh":
        interpretations += [
            f"Unstructured {dim}D domain; interpret scattered, diffracted, and guided arrivals "
            "against the modeled geometry rather than 1D layered waveguide theory."
        ]
    else:
        interpretations += [
            "Track coupled guided branches and dispersion without assigning homogeneous-plate A/S symmetry labels."
        ]
    if any(r.get("fluid_formulation") == "regularized_elastic" for r in regions):
        exclusions.append(
            "Regularized-fluid displacement coupling enforces tangential continuity; quantitative interface-wave and leakage predictions require independent validation."
        )
    if any(r["material_model"] == "viscoelastic" for r in regions):
        interpretations.append(
            "Axial quasi-bulk speeds use elastic C only; Kelvin-Voigt Cv produces frequency-dependent dispersion and attenuation."
        )
        exclusions.append(
            "Receiver amplitude decay alone does not isolate intrinsic material attenuation from spreading, leakage or modal interference."
        )
    references = []

    def reference(
        region: dict[str, Any],
        region_index: int,
        key: str,
        label: str,
        kind: str,
        applies: str,
    ) -> None:
        speed = region.get(key)
        if speed is not None and np.isfinite(speed) and speed > 0:
            references.append(
                {
                    "label": label,
                    "kind": kind,
                    "speed_m_s": float(speed),
                    "region": region["name"],
                    "region_index": region_index,
                    "applicability": applies,
                }
            )

    for region_index, region in enumerate(regions, 1):
        suffix = f" · {region['name']}" if len(regions) > 1 else ""
        if region["is_fluid"]:
            radiation = region["is_halfspace"] and family == "fluid_loaded_plate"
            reference(
                region,
                region_index,
                "c_fluid_m_s",
                "Acoustic c_f" + suffix,
                "acoustic_radiation" if radiation else "acoustic",
                "Acoustic radiation threshold in this exterior fluid."
                if radiation
                else "Physical longitudinal sound speed in this constituent fluid.",
            )
        elif region["material_model"] == "isotropic":
            for key, label in (("c_L_m_s", "Bulk P"), ("c_T_m_s", "Bulk SV")):
                reference(
                    region,
                    region_index,
                    key,
                    label + suffix,
                    "bulk",
                    "Bulk constituent speed, not a guided-mode dispersion curve.",
                )
            if family == "solid_halfspace":
                reference(
                    region,
                    region_index,
                    "c_R_m_s",
                    "Rayleigh",
                    "rayleigh",
                    "Homogeneous isotropic traction-free halfspace; finite-depth effects are excluded.",
                )
            elif family == "layered_halfspace":
                reference(
                    region,
                    region_index,
                    "c_R_m_s",
                    "Constituent Rayleigh" + suffix,
                    "constituent_rayleigh",
                    "Rayleigh speed of this material in isolation, not a layered-system branch.",
                )
        elif region["material_model"] == "poroelastic":
            for key, label in (
                ("c_fast_m_s", "Biot fast P1"),
                ("c_shear_m_s", "Biot shear S"),
                ("c_slow_m_s", "Biot slow P2"),
            ):
                reference(
                    region,
                    region_index,
                    key,
                    label + suffix,
                    "bulk",
                    "High-frequency Biot bulk wave speed, not a guided-mode dispersion curve.",
                )
        else:
            q_pairs = (
                (
                    ("axial_qP_m_s", "Axial qP (elastic)"),
                    ("axial_qS1_m_s", "Axial qS1 (elastic)"),
                    ("axial_qS2_m_s", "Axial qS2 (elastic)"),
                )
                if "axial_qS2_m_s" in region
                else (
                    ("axial_qP_m_s", "Axial qP (elastic)"),
                    ("axial_qSV_m_s", "Axial qSV (elastic)"),
                )
            )
            for key, label in q_pairs:
                reference(
                    region,
                    region_index,
                    key,
                    label + suffix,
                    "quasi_bulk",
                    "Christoffel speed along x from elastic C; not a guided mode or a viscoelastic phase speed.",
                )
    sensor_y, load_y = _number(data, "sensor_y"), _number(data, "load_y")
    sensor_y_vals: np.ndarray | None = None
    if "sensor_y" in data:
        try:
            sy_arr = np.atleast_1d(np.asarray(data["sensor_y"], dtype=float)).ravel()
        except (TypeError, ValueError):
            sy_arr = np.array([], dtype=float)
        sy_arr = sy_arr[np.isfinite(sy_arr)]
        if sy_arr.size:
            sensor_y_vals = sy_arr
            if sensor_y is None and np.allclose(sy_arr, sy_arr[0], rtol=0.0, atol=1e-15):
                sensor_y = float(sy_arr[0])
    elif "sensor_coords" in data:
        try:
            sc_arr = np.asarray(data["sensor_coords"], dtype=float)
        except (TypeError, ValueError):
            sc_arr = np.array([], dtype=float)
        if sc_arr.ndim == 2 and sc_arr.shape[1] >= 2 and sc_arr.shape[0] > 0:
            sy_arr = sc_arr[:, 1]
            sy_arr = sy_arr[np.isfinite(sy_arr)]
            if sy_arr.size:
                sensor_y_vals = sy_arr
                if sensor_y is None and np.allclose(sy_arr, sy_arr[0], rtol=0.0, atol=1e-15):
                    sensor_y = float(sy_arr[0])
    sensor_regions = []
    for r in regions:
        if sensor_y_vals is None or r["y_bot_m"] is None or r["y_top_m"] is None:
            continue
        tol = 1e-9 * max(
            abs(r["y_bot_m"]), abs(r["y_top_m"]), abs(r["y_top_m"] - r["y_bot_m"]), 1.0
        )
        if np.any((r["y_bot_m"] - tol <= sensor_y_vals) & (sensor_y_vals <= r["y_top_m"] + tol)):
            sensor_regions.append(r["name"])
    sources = [_SOURCES["surface"]]
    if exact:
        sources.append(_SOURCES["lamb"])
    if any(r["is_fluid"] for r in regions):
        sources.append(_SOURCES["fluid"])
    if any(r["material_model"] in ("anisotropic", "viscoelastic") for r in regions):
        sources.append(_SOURCES["anisotropic"])
    return {
        "dimension": dim,
        "family": family,
        "title": title,
        "structure_mode": mode,
        "provenance": "archived_config" if cfg is not None else "legacy",
        "regions": regions,
        "has_acoustic": any(r.get("fluid_formulation") == "acoustic" for r in regions),
        "has_legacy_fluid": has_legacy_fluid,
        "sensor_observable": str(_scalar(data, "sensor_observable", "displacement")),
        "sensor_units": str(_scalar(data, "sensor_units", "m")),
        "wave_families": waves,
        "interpretation": interpretations,
        "exclusions": exclusions,
        "references": references,
        "sources": sources,
        "lamb_applicable": exact,
        "plate_thickness_m": thickness,
        "preferred_component": "auto" if all(r["is_fluid"] for r in regions) else "y",
        "sensor_y_m": sensor_y,
        "load_y_m": load_y,
        "sensor_regions": sensor_regions,
        "homogeneous_plate": {
            "thickness_m": thickness,
            "c_L_m_s": regions[0]["c_L_m_s"],
            "c_T_m_s": regions[0]["c_T_m_s"],
        }
        if exact
        else None,
    }


def reference_dispersion(profile: Mapping[str, Any], frequencies_hz: Any) -> list[dict[str, Any]]:
    """Return JSON-safe constant-speed guides and applicable A0/S0 theory curves.

    Zero frequency is excluded because phase velocity is undefined there. The
    returned wavenumber is positive; callers choose propagation-direction signs.
    """
    f = np.asarray(frequencies_hz, dtype=float)
    if f.ndim != 1 or not np.isfinite(f).all() or np.any(f < 0):
        raise ValueError("Reference frequencies must be a finite nonnegative vector")
    f = np.unique(f[f > 0])
    result = []
    for ref in profile["references"]:
        speed = ref["speed_m_s"]
        result.append(
            {
                **ref,
                "frequency_hz": f.tolist(),
                "wavenumber_rad_m": (2 * np.pi * f / speed).tolist(),
                "phase_velocity_m_s": np.full(len(f), speed).tolist(),
            }
        )
    if profile["lamb_applicable"]:
        from wavesimfem.lamb import s0_wavenumber, sh_dispersion_curves

        plate = profile["homogeneous_plate"]
        args = (plate["thickness_m"], plate["c_L_m_s"], plate["c_T_m_s"])
        for label, root in (("A0", a0_wavenumber), ("S0", s0_wavenumber)):
            k = np.array([root(float(freq), *args) for freq in f])
            result.append(
                {
                    "label": label,
                    "kind": "lamb",
                    "frequency_hz": f.tolist(),
                    "wavenumber_rad_m": k.tolist(),
                    "phase_velocity_m_s": (2 * np.pi * f / k).tolist(),
                    "applicability": "Free homogeneous isotropic elastic plate; fundamental branch only.",
                }
            )
        if int(profile.get("dimension", 2)) == 3 and len(f) > 0:
            result.extend(
                sh_dispersion_curves(f, plate["thickness_m"], plate["c_T_m_s"], max_mode=2)
            )
    return result
