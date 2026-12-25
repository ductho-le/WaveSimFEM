"""Configuration loading, schema validation, resolution, and serialization.

Supports:
  - YAML (.yaml, .yml), TOML (.toml), and JSON (.json)
  - Hierarchical (sectioned) and flat parameter layouts
  - Strict schema: unknown keys are rejected with "did you mean" suggestions
  - CLI overrides (highest precedence) and a single table of defaults
  - Commented YAML template generation
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import tomllib
import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
import yaml

from wavesimfem.device import DEVICE_CHOICES_HELP, normalize_device_request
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
from wavesimfem.storage import atomic_output
from wavesimfem.units import parse_quantity

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
#: Section name -> {section key: flat key}
SECTION_KEYS: dict[str, dict[str, str]] = {
    "solver": {
        "type": "solver_type",
        "CFL": "CFL",
        "steps_per_period": "steps_per_period",
        "time_factor": "time_factor",
        "beta": "beta_val",
        "gamma": "gamma_val",
        "rho_inf": "rho_inf",
        "dt": "dt",
        "duration": "duration",
        "device": "device",
        "precision": "precision",
        "engine": "engine",
        "integrator": "integrator",
        "step_bound": "step_bound",
        "record_energy": "record_energy",
        "cuda_graphs": "cuda_graphs",
        "subcycling": "subcycling",
        "min_group_velocity": "min_group_velocity",
        "implicit_solver": "implicit_solver",
        "implicit_precond": "implicit_precond",
        "implicit_tol": "implicit_tol",
        "mpi_grid": "mpi_grid",
        "cuda_aware_mpi": "cuda_aware_mpi",
    },
    "geometry": {
        "dimension": "dimension",
        "sensing_length": "sensing_length",
        "absorb_length": "absorb_length",
        "sensing_width": "sensing_width",
        "absorb_width": "absorb_width",
    },
    "structure": {
        "mode": "structure_mode",
        "single_layer": "single_layer",
        "layers": "layers",
        "halfspace": "halfspace",
        "substrate": "substrate",
        "superstrate": "superstrate",
        "bottom_halfspace": "bottom_halfspace",
        "top_halfspace": "top_halfspace",
        "regions": "regions",
        "cracks": "cracks",
        "parametric": "parametric",
    },
    "absorbing_boundaries": {
        "alpha": "absorb_alpha",
        "beta": "absorb_beta",
        "type": "absorb_type",
        "box": "absorb_box",
        "radial": "absorb_radial",
        "regions": "absorb_regions",
    },
    "excitation": {
        k: k
        for k in (
            "source_type",
            "f_center",
            "n_cycles",
            "traction_max",
            "excitation_width",
            "source_x",
            "source_fx",
            "source_fy",
            "source_fz",
            "source_kind",
            "source_amplitude",
            "source_boundary",
            "source_y",
            "source_z",
            "piston_radius",
            "source_region",
            "source_physical_group",
            "source_orientation",
            "source_center",
            "spatial_profile",
        )
    },
    "mesh": {
        **{
            k: k
            for k in (
                "nx",
                "ny_per_region",
                "nz",
                "degree",
                "quadrature",
                "max_frequency",
                "min_frequency",
                "min_wavelength",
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
            )
        },
        "source": "mesh_source",
        "file": "mesh_file",
    },
    "sensors": {
        **{k: k for k in ("n_sensors", "sensor_offset", "sensor_pitch", "sensor_y", "sensor_z")},
        "sample_rate": "sensor_sample_rate",
        "observable": "sensor_observable",
        "region": "sensor_region",
        "points": "sensor_points",
        "layout": "sensor_layout",
    },
    "postprocess": {
        "wave_characterisation": "wave_characterisation",
        "structure_analysis": "structure_analysis",
        "lamb_modes": "lamb_modes",
        "run_postprocess": "run_postprocess",
        # SI numbers (Hz, rad/m) or unit strings ("2 MHz", "3 rad/mm"); null = automatic
        "f_min": "disp_f_min",
        "f_max": "disp_f_max",
        "k_min": "disp_k_min",
        "k_max": "disp_k_max",
        # Legacy (<= 0.2) keys in MHz and rad/mm, converted on load
        "f_min_disp_MHz": "f_min_disp_MHz",
        "f_max_disp_MHz": "f_max_disp_MHz",
        "k_min_disp": "k_min_disp",
        "k_max_disp": "k_max_disp",
    },
    "output": {
        k: k
        for k in (
            "output_dir",
            "target_snapshots",
            "write_vtk",
            "write_vtx",
            "vtk_mode",
            "vtk_slices",
            "quick_plot",
            "compress_output",
            "history_storage",
            "figure_formats",
            "usetex",
        )
    },
}

#: Keys written by the solver into ``simulation_config.yaml`` (accepted on reload).
PROVENANCE_KEYS = frozenset({"runtime", "load_y", "source_units"})
FLAT_KEYS = (
    frozenset({flat for section in SECTION_KEYS.values() for flat in section.values()})
    | PROVENANCE_KEYS
    | {"acoustic_boundaries", "solid_boundaries"}
)

FIGURE_FORMATS = ("png", "pdf", "svg", "eps")

#: Single source of truth for defaults.
DEFAULTS: dict[str, Any] = {
    "solver_type": "explicit",
    "device": "auto",
    "precision": "double",
    "engine": "auto",  # auto | matrix_free | csr
    "integrator": "rk4",  # rk4 | central_diff | rkl2_split (Proposition 2 Strang(RKL2, Wave-RK4, RKL2))
    "step_bound": "gershgorin",  # gershgorin (row-sum) | certified (element/sparse norm bound; alias: lanczos)
    "record_energy": True,  # record consistent fluid pressure/kinetic energy diagnostics
    "cuda_graphs": True,  # capture multi-step CUDA Graphs on the GPU matrix-free engine
    "subcycling": "off",  # off | auto | int >= 2 (2-level LTS-RK4 local time stepping)
    "implicit_solver": "auto",  # auto | direct | pcg | minres | gmres
    "implicit_precond": "auto",  # auto | block_jacobi | schur | spilu | amg
    "implicit_tol": 1.0e-10,  # relative tolerance for iterative 3D implicit solvers
    "mpi_grid": "auto",  # auto | [Px, Pz] Cartesian process grid for 3D MPI runs
    "cuda_aware_mpi": "auto",  # auto | true | false (direct GPU pointer MPI transfers)
    "dimension": 2,  # 2 (plane-strain 2D) | 3 (full 3D)
    "sensing_width": None,  # 3D transverse observation width [m]
    "absorb_width": None,  # 3D transverse sponge width [m] on each side (0 allowed)
    "CFL": None,  # required for explicit: user-selected fraction of the stability certificate
    "steps_per_period": DEFAULT_STEPS_PER_PERIOD,  # implicit: steps per max_frequency period
    "time_factor": 1.2,
    "beta_val": 0.25,
    "gamma_val": 0.5,
    "rho_inf": None,  # implicit only: null = Newmark-beta; [0, 1] = Chung-Hulbert Generalized-alpha
    "dt": None,
    "duration": None,
    "structure_mode": "N_layers",
    "absorb_alpha": None,  # auto: ABSORB_ALPHA_REF * f_center / 1 MHz
    "absorb_beta": None,  # auto: ABSORB_BETA_REF * 1 MHz / f_center
    "source_type": "ricker",
    "source_kind": "traction",
    "source_amplitude": None,  # SI: Pa, m/s² or s^-2 according to source_kind
    "source_boundary": "auto",
    "source_y": None,
    "source_z": None,
    "piston_radius": None,
    "source_region": None,
    "source_physical_group": None,
    "source_orientation": "global",
    "source_center": None,
    "spatial_profile": "gaussian",
    "acoustic_boundaries": {side: "rigid" for side in ("top", "bottom", "left", "right")},
    "solid_boundaries": None,
    "mesh_source": "layered",
    "mesh_file": None,
    "element_type": "quad",
    "lumping": "auto",
    "cad_units": "M",
    "unit_scale": 1.0,
    "mesh_size": None,
    "defect_mesh_size": None,
    "save_mesh": False,
    "region_surfaces": None,
    "boundary_curves": None,
    "region_volumes": None,
    "boundary_surfaces": None,
    "absorb_type": None,
    "absorb_box": None,
    "absorb_radial": None,
    "absorb_regions": None,
    "regions": None,
    "cracks": None,
    "parametric": None,
    "sensor_points": None,
    "sensor_layout": None,
    "n_cycles": None,  # tone_burst only (default DEFAULT_N_CYCLES)
    "traction_max": 1.0e6,
    # λ_ref is the center-frequency sizing wavelength, including A0 for free isotropic
    # plates and any supplied min_wavelength bound (see _resolve_layout_defaults).
    "excitation_width": None,  # auto: min(λ_ref / 2, sensing_length / 10)
    "source_x": None,  # auto: absorb_length + max(min(max(λ_ref, width), L / 8), width / 2)
    "source_fx": 0.0,
    "source_fy": 1.0,
    "source_fz": 0.0,
    "nx": None,  # required exact longitudinal element count
    "ny_per_region": None,  # required exact counts in bottom-to-top region order
    "nz": None,  # required exact transverse element count for 3D structured meshes
    "degree": 2,
    "quadrature": "auto",  # auto (exact GL for Q1/Q2, collocated GLL for Q3-Q5) | exact | gll
    "max_frequency": None,
    "min_frequency": None,  # arrival-sizing lower edge (default f_center / 5; no filtering)
    "min_wavelength": None,  # conservative wavelength bound across retained band [m]
    "min_group_velocity": None,  # conservative packet travel speed [m/s]
    "n_sensors": None,  # auto: fill the sensing region up to MAX_AUTO_SENSORS
    "sensor_offset": None,  # auto: min(2 λ_ref, sensing_length / 4)
    "sensor_pitch": None,  # auto: min(λ_ref / 8, λ_mesh / 4, sensing_length / 100)
    "sensor_y": None,
    "sensor_z": None,
    "sensor_observable": "auto",
    "sensor_region": None,
    "sensor_sample_rate": None,  # auto: 20 × mesh frequency (solvers.AUTO_SAMPLES_PER_MESH_PERIOD)
    "run_postprocess": True,
    "structure_analysis": True,  # structure-aware dispersion, polarization and propagation report
    "wave_characterisation": None,
    "lamb_modes": False,
    "disp_f_min": None,  # auto: 0
    "disp_f_max": None,  # auto: 2 * f_center
    "disp_k_min": None,  # auto: 0
    "disp_k_max": None,  # auto: sizing wavenumber at disp_f_max, limited by spatial Nyquist
    "output_dir": None,
    "target_snapshots": 200,
    "write_vtk": False,
    "vtk_mode": "auto",  # auto (2D full / 3D layered slices / 3D unstructured volume) | slices | surface | volume
    "vtk_slices": None,  # optional 3D slice planes: {x: [...], y: [...], z: [...]}
    "quick_plot": True,
    "compress_output": False,
    "history_storage": "memory",  # disk: scratch-backed histories with bounded collection RAM
    "figure_formats": list(FIGURE_FORMATS),
    "usetex": False,
}

#: Upper limit for the automatic sensor count (``sensors.n_sensors: null``).
MAX_AUTO_SENSORS = 1001
#: Smallest accepted ``solver.steps_per_period`` (period error ≈ 20 % at 4).
MIN_STEPS_PER_PERIOD = 4.0
#: Sponge damping peaks at the 1 MHz reference; auto values scale so that
#: ``alpha / f_center`` and ``beta * f_center`` stay constant across frequency scales.
#: Mass-proportional ``alpha`` provides the absorption (damping ratio ≈ 0.8 at f0);
#: ``beta`` is kept small because stiffness-proportional damping grows with the
#: mesh frequency and would otherwise limit the explicit time step.
ABSORB_REFERENCE_FREQUENCY = 1.0e6
ABSORB_ALPHA_REF = 1.0e7
ABSORB_BETA_REF = 1.0e-9

#: Canonical dispersion-limit keys -> (quantity kind, user-facing name).
DISPERSION_KEYS: dict[str, tuple[str, str]] = {
    "disp_f_min": ("frequency", "postprocess.f_min"),
    "disp_f_max": ("frequency", "postprocess.f_max"),
    "disp_k_min": ("wavenumber", "postprocess.k_min"),
    "disp_k_max": ("wavenumber", "postprocess.k_max"),
}
#: Legacy dispersion keys -> (canonical key, factor to SI).
LEGACY_DISPERSION_KEYS: dict[str, tuple[str, float]] = {
    "f_min_disp_MHz": ("disp_f_min", 1e6),
    "f_max_disp_MHz": ("disp_f_max", 1e6),
    "k_min_disp": ("disp_k_min", 1e3),
    "k_max_disp": ("disp_k_max", 1e3),
}


def _suggest(key: str, candidates: set[str] | frozenset[str]) -> str:
    match = difflib.get_close_matches(key, sorted(candidates), n=1)
    return f" Did you mean '{match[0]}'?" if match else ""


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------
class _UniqueSafeLoader(yaml.SafeLoader):
    """Validate original mapping keys before SafeLoader expands YAML merges."""

    def construct_document(self, node: Any) -> Any:
        # flatten_mapping mutates merge-source nodes, including aliased nodes.
        # Inspect the entire original graph first so inherited overrides remain
        # valid and duplicate keys cannot disappear during merge expansion.
        pending = [node]
        visited = set()
        while pending:
            current = pending.pop()
            if current in visited:
                continue
            visited.add(current)
            if isinstance(current, yaml.MappingNode):
                self._validate_mapping_keys(current)
                for key_node, value_node in current.value:
                    pending.extend((key_node, value_node))
            elif isinstance(current, yaml.SequenceNode):
                pending.extend(current.value)
        return super().construct_document(node)

    def _mapping_key(self, key_node: yaml.Node) -> Any:
        if key_node.tag == "tag:yaml.org,2002:value":
            # SafeLoader normalizes the plain '=' key to a string on flattening.
            return self.construct_scalar(key_node)
        return self.construct_object(key_node, deep=True)

    def _validate_mapping_keys(self, node: yaml.MappingNode) -> None:
        seen = {}
        merge_key = object()
        for key_node, _ in node.value:
            if not isinstance(key_node, yaml.ScalarNode):
                raise ValueError(f"Invalid mapping key at {key_node.start_mark}")
            if key_node.tag == "tag:yaml.org,2002:merge":
                # A merge directive and a quoted literal "<<" key are distinct.
                key = merge_key
            else:
                key = self._mapping_key(key_node)
            try:
                if key in seen:
                    label = "<<" if key is merge_key else key
                    raise ValueError(
                        f"Duplicate key {label!r} at {key_node.start_mark}; "
                        f"first defined at {seen[key]}"
                    )
                seen[key] = key_node.start_mark
            except TypeError as exc:
                raise ValueError(f"Invalid mapping key at {key_node.start_mark}") from exc

    def flatten_mapping(self, node: yaml.MappingNode) -> None:
        """Expand YAML 1.1 merge keys with strict first-wins precedence and key deduplication.

        Overrides SafeConstructor.flatten_mapping so merge precedence stays
        spec-compliant and bounded against repeated-alias blowup across PyYAML
        versions (including PyYAML 6.0.4, whose ``id()``-based deduplication
        inverts sequence precedence and drops overrides on interned keys).
        """
        merge_sources: list[list[tuple[yaml.Node, yaml.Node]]] = []
        index = 0
        while index < len(node.value):
            key_node, value_node = node.value[index]
            if key_node.tag == "tag:yaml.org,2002:merge":
                del node.value[index]
                if isinstance(value_node, yaml.MappingNode):
                    self.flatten_mapping(value_node)
                    merge_sources.append(list(value_node.value))
                elif isinstance(value_node, yaml.SequenceNode):
                    for subnode in value_node.value:
                        if not isinstance(subnode, yaml.MappingNode):
                            raise yaml.constructor.ConstructorError(
                                "while constructing a mapping",
                                node.start_mark,
                                f"expected a mapping for merging, but found {subnode.id}",
                                subnode.start_mark,
                            )
                        self.flatten_mapping(subnode)
                        merge_sources.append(list(subnode.value))
                else:
                    raise yaml.constructor.ConstructorError(
                        "while constructing a mapping",
                        node.start_mark,
                        f"expected a mapping or list of mappings for merging, but found {value_node.id}",
                        value_node.start_mark,
                    )
            elif key_node.tag == "tag:yaml.org,2002:value":
                key_node.tag = "tag:yaml.org,2002:str"
                index += 1
            else:
                index += 1
        if merge_sources:
            seen = {self._mapping_key(k) for k, _ in node.value}
            inherited: list[tuple[yaml.Node, yaml.Node]] = []
            for source_pairs in merge_sources:
                for pair in source_pairs:
                    key = self._mapping_key(pair[0])
                    if key not in seen:
                        seen.add(key)
                        inherited.append(pair)
            node.value = inherited + node.value


def _unique_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r} in the same object")
        result[key] = value
    return result


def load_config(config_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a configuration mapping from a YAML, TOML, or JSON file."""
    path_str = os.fspath(config_path)
    if not os.path.exists(path_str):
        raise FileNotFoundError(f"Configuration file not found: {path_str}")

    ext = os.path.splitext(path_str)[1].lower()
    if ext in (".yaml", ".yml"):
        with open(path_str, encoding="utf-8") as f:
            try:
                data = yaml.load(f, Loader=_UniqueSafeLoader)
            except yaml.YAMLError as exc:
                raise ValueError(f"Invalid YAML in {path_str}: {exc}") from exc
    elif ext == ".toml":
        with open(path_str, "rb") as f:
            try:
                data = tomllib.load(f)
            except tomllib.TOMLDecodeError as exc:
                raise ValueError(f"Invalid TOML in {path_str}: {exc}") from exc
    elif ext == ".json":
        with open(path_str, encoding="utf-8") as f:
            try:
                data = json.load(f, object_pairs_hook=_unique_json_pairs)
            except ValueError as exc:
                raise ValueError(f"Invalid JSON in {path_str}: {exc}") from exc
    else:
        raise ValueError(
            f"Unsupported configuration format '{ext}'. Supported: .yaml, .yml, .toml, .json"
        )
    if not isinstance(data, dict):
        raise TypeError(f"Configuration root in {path_str} must be a key-value mapping.")
    return data


def _sanitize(item: Any) -> Any:
    if isinstance(item, np.ndarray):
        return item.tolist()
    if isinstance(item, os.PathLike):
        return os.fspath(item)
    if isinstance(item, (bool, np.bool_)):
        return bool(item)
    if isinstance(item, (np.floating, float)):
        return float(item)
    if isinstance(item, (np.integer, int)):
        return int(item)
    if isinstance(item, Mapping):
        return {k: _sanitize(v) for k, v in item.items() if not str(k).startswith("_")}
    if isinstance(item, (list, tuple)):
        return [_sanitize(v) for v in item]
    return item


def dump_config(cfg_dict: dict[str, Any], out_path: str | os.PathLike[str]) -> None:
    """Serialize a configuration to YAML (``.yaml``/``.yml``) or JSON (otherwise).

    Keys starting with ``_`` are internal and are not written.
    """
    path_str = os.fspath(out_path)
    cleaned = _sanitize(cfg_dict)
    with atomic_output(path_str) as f:
        if os.path.splitext(path_str)[1].lower() in (".yaml", ".yml"):
            yaml.safe_dump(cleaned, f, default_flow_style=False, sort_keys=False)
        else:
            json.dump(cleaned, f, indent=2)


# ---------------------------------------------------------------------------
# Flattening
# ---------------------------------------------------------------------------
def flatten_config(cfg_in: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a sectioned configuration into a flat parameter mapping.

    Raises
    ------
    ValueError
        On unknown keys (with a suggestion), malformed sections, or a parameter
        defined both inside a section and at the top level.
    """
    if not isinstance(cfg_in, Mapping):
        raise TypeError("Configuration must be a mapping")
    flat: dict[str, Any] = {}
    origin: dict[str, str] = {}

    def _reject_removed_mesh_key(key: str, where: str) -> None:
        if key in {"elems_per_wavelength", "min_elems_x", "min_elems_y"}:
            raise ValueError(
                f"'{where}' is no longer supported: automatic mesh sizing has been removed. "
                "Specify exact counts with 'mesh.nx' and 'mesh.ny_per_region' "
                "(one count for each region, ordered bottom-to-top)."
            )

    def _put(flat_key: str, value: Any, where: str) -> None:
        if flat_key in flat:
            raise ValueError(
                f"Parameter '{flat_key}' is defined twice ({origin[flat_key]} and {where})"
            )
        flat[flat_key] = value
        origin[flat_key] = where

    for key, value in cfg_in.items():
        key = str(key)
        if key.startswith("_"):
            flat[key] = value  # internal metadata (e.g. _config_source)
            continue
        _reject_removed_mesh_key(key, key)
        if key in SECTION_KEYS:
            if not isinstance(value, Mapping):
                raise ValueError(f"Section '{key}' must be a mapping, got {type(value).__name__}")
            mapping = SECTION_KEYS[key]
            for sub_key, sub_value in value.items():
                if key == "mesh":
                    _reject_removed_mesh_key(str(sub_key), f"mesh.{sub_key}")
                if sub_key not in mapping:
                    raise ValueError(
                        f"Unknown key '{key}.{sub_key}'.{_suggest(str(sub_key), set(mapping))}"
                    )
                _put(mapping[sub_key], sub_value, f"'{key}.{sub_key}'")
        elif key in FLAT_KEYS:
            _put(key, value, f"top-level '{key}'")
        else:
            raise ValueError(
                f"Unknown configuration key '{key}'.{_suggest(key, FLAT_KEYS | set(SECTION_KEYS))}"
            )
    return flat


# ---------------------------------------------------------------------------
# Typed validation helpers
# ---------------------------------------------------------------------------
def _float(cfg: dict[str, Any], key: str, *, positive: bool = False, nonneg: bool = False) -> float:
    value = cfg[key]
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"'{key}' must be a number, got a boolean")
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"'{key}' must be a number, got {value!r}") from None
    if not np.isfinite(out):
        raise ValueError(f"'{key}' must be finite, got {value!r}")
    if positive and out <= 0:
        raise ValueError(f"'{key}' must be positive, got {out}")
    if nonneg and out < 0:
        raise ValueError(f"'{key}' must be nonnegative, got {out}")
    cfg[key] = out
    return out


def _int(cfg: dict[str, Any], key: str, minimum: int) -> int:
    value = cfg[key]
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"'{key}' must be an integer >= {minimum}, got {value!r}")
    if not np.isfinite(value) or int(value) != value or value < minimum:
        raise ValueError(f"'{key}' must be an integer >= {minimum}, got {value!r}")
    cfg[key] = int(value)
    return int(value)


def _bool(cfg: dict[str, Any], key: str) -> bool:
    value = cfg[key]
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"'{key}' must be true or false, got {value!r}")
    cfg[key] = bool(value)
    return bool(value)


def _validate_output_options(cfg: dict[str, Any]) -> None:
    for key in (
        "run_postprocess",
        "structure_analysis",
        "write_vtk",
        "quick_plot",
        "compress_output",
    ):
        _bool(cfg, key)
    history_storage = cfg["history_storage"]
    if not isinstance(history_storage, str) or history_storage.strip().lower() not in (
        "memory",
        "disk",
    ):
        raise ValueError("'history_storage' must be 'memory' or 'disk'")
    cfg["history_storage"] = history_storage.strip().lower()
    formats = cfg["figure_formats"]
    if isinstance(formats, str):
        formats = [s.strip() for s in formats.split(",") if s.strip()]
    if not isinstance(formats, (list, tuple)) or not formats:
        raise ValueError(f"'figure_formats' must be a non-empty list from {FIGURE_FORMATS}")
    formats = [str(f).lower().lstrip(".") for f in formats]
    bad = [f for f in formats if f not in FIGURE_FORMATS]
    if bad:
        raise ValueError(f"Unsupported figure format(s) {bad}; choose from {FIGURE_FORMATS}")
    cfg["figure_formats"] = list(dict.fromkeys(formats))
    usetex = cfg["usetex"]
    if isinstance(usetex, str) and usetex.lower() == "auto":
        cfg["usetex"] = "auto"
    elif isinstance(usetex, (bool, np.bool_)):
        cfg["usetex"] = bool(usetex)
    else:
        raise ValueError(f"'usetex' must be 'auto', true or false, got {usetex!r}")
    if cfg["output_dir"] is not None:
        if isinstance(cfg["output_dir"], os.PathLike):
            cfg["output_dir"] = os.fspath(cfg["output_dir"])
        if not isinstance(cfg["output_dir"], str):
            raise ValueError("'output_dir' must be a string or null")
    vtk_mode = str(cfg.get("vtk_mode", "auto")).strip().lower()
    if vtk_mode not in ("auto", "slices", "surface", "volume"):
        raise ValueError(
            f"'output.vtk_mode' must be 'auto', 'slices', 'surface', or 'volume', got {cfg.get('vtk_mode')!r}"
        )
    dim = int(cfg.get("dimension", 2))
    if dim == 2 and vtk_mode != "auto":
        raise ValueError(f"'output.vtk_mode={vtk_mode!r}' applies to 3D simulations only")
    cfg["vtk_mode"] = vtk_mode
    vtk_slices = cfg.get("vtk_slices")
    if vtk_slices is not None:
        if dim == 2:
            raise ValueError("'output.vtk_slices' applies to 3D simulations only")
        if (
            not isinstance(vtk_slices, Mapping)
            or not vtk_slices
            or not set(vtk_slices).issubset({"x", "y", "z"})
        ):
            raise ValueError(
                "'output.vtk_slices' must be a non-empty mapping with keys from {'x', 'y', 'z'}"
            )
        cleaned_slices: dict[str, list[float]] = {}
        for axis, positions in vtk_slices.items():
            if isinstance(positions, (int, float, np.integer, np.floating)) and not isinstance(
                positions, (bool, np.bool_)
            ):
                positions = [positions]
            elif not isinstance(positions, (list, tuple)) or len(positions) == 0:
                raise ValueError(
                    f"'output.vtk_slices.{axis}' must be a non-empty list of finite numbers"
                )
            vals: list[float] = []
            for p in positions:
                if isinstance(p, (bool, np.bool_)):
                    raise ValueError(f"'output.vtk_slices.{axis}' entries must be finite numbers")
                try:
                    pf = float(p)
                except (TypeError, ValueError):
                    raise ValueError(
                        f"'output.vtk_slices.{axis}' entries must be finite numbers"
                    ) from None
                if not np.isfinite(pf):
                    raise ValueError(f"'output.vtk_slices.{axis}' entries must be finite numbers")
                vals.append(pf)
            cleaned_slices[axis] = vals
        cfg["vtk_slices"] = cleaned_slices
    _resolve_dispersion_limits(cfg)


def _resolve_dispersion_limits(cfg: dict[str, Any]) -> None:
    """Convert legacy keys and unit strings to SI (Hz, rad/m); ``None`` stays automatic."""
    for legacy, (key, factor) in LEGACY_DISPERSION_KEYS.items():
        value = cfg.pop(legacy, None)
        if value is None:
            continue
        if cfg.get(key) is not None:
            name = DISPERSION_KEYS[key][1]
            raise ValueError(f"Specify only one of '{name}' and the legacy '{legacy}'")
        cfg[key] = _float({legacy: value}, legacy) * factor
    for key, (kind, name) in DISPERSION_KEYS.items():
        if cfg.get(key) is None:
            continue
        try:
            value = parse_quantity(cfg[key], kind)  # type: ignore[arg-type]
        except ValueError as exc:
            raise ValueError(f"'{name}': {exc}") from None
        if value < 0:
            raise ValueError(f"'{name}' must be nonnegative, got {cfg[key]!r}")
        cfg[key] = value
    for low, high in (("disp_f_min", "disp_f_max"), ("disp_k_min", "disp_k_max")):
        lo, hi = cfg.get(low), cfg.get(high)
        if lo is not None and hi is not None and not lo < hi:
            raise ValueError(
                f"Require {DISPERSION_KEYS[low][1]} < {DISPERSION_KEYS[high][1]}, got {lo:g} and {hi:g}"
            )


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


_SOURCE_UNITS: dict[str, str] = {
    "traction": "Pa",
    "body_force": "N/m",
    "acoustic_pressure": "Pa",
    "acoustic_normal_acceleration": "m/s^2",
    "acoustic_volume": "s^-2",
}


def _source_units_map(dim: int) -> dict[str, str]:
    units = dict(_SOURCE_UNITS)
    if int(dim) == 3:
        units["body_force"] = "N"
    return units


_IMPLICIT_SOLVERS = ("auto", "direct", "pcg", "minres", "gmres")
_IMPLICIT_PRECONDS = ("auto", "block_jacobi", "schur", "spilu", "amg")
_SIDES_2D = ("top", "bottom", "left", "right")
_SIDES_3D = ("top", "bottom", "left", "right", "back", "front")
_SOLID_BC_3D = ("free", "fixed", "roller_x", "roller_y", "roller_z", "periodic")
_FLUID_BC_3D = ("rigid", "pressure_release", "radiation", "periodic")
_PERIODIC_SEAM_DECAY_SIGMAS = float(
    np.sqrt(2.0 * np.log(1.0e12))
)  # ~7.434 sigma -> exp(-d^2/2s^2) <= 1e-12


def _validate_common_numerics(
    cfg: dict[str, Any],
    source: str,
    *,
    degree_msg: str,
    allowed_degrees: tuple[int, ...] = (1, 2),
) -> None:
    """Validate frequency, time-stepping, and polynomial degree shared by all meshes."""
    if cfg.get("f_center") is None:
        raise ValueError(f"Configuration '{source}' must specify 'f_center'.")
    _float(cfg, "f_center", positive=True)
    _float(cfg, "time_factor", positive=True)
    if cfg["solver_type"] == "explicit" and cfg.get("CFL") is None:
        raise ValueError(f"Configuration '{source}' must specify 'solver.CFL' for explicit runs.")
    if cfg.get("CFL") is not None and _float(cfg, "CFL", positive=True) > 1:
        raise ValueError("CFL must be in (0, 1] (fraction of the explicit stability limit)")
    if _float(cfg, "steps_per_period", positive=True) < MIN_STEPS_PER_PERIOD:
        raise ValueError(
            f"'steps_per_period' must be >= {MIN_STEPS_PER_PERIOD:g}, got {cfg['steps_per_period']}"
        )
    for key in ("max_frequency", "min_frequency"):
        if cfg.get(key) is None:
            continue
        try:
            freq = parse_quantity(cfg[key], "frequency")
        except ValueError as exc:
            raise ValueError(f"'mesh.{key}': {exc}") from None
        if not freq > 0:
            raise ValueError(f"'mesh.{key}' must be positive, got {freq}")
        cfg[key] = freq
    max_freq = cfg.get("max_frequency") or 3 * cfg["f_center"]
    min_freq = cfg.get("min_frequency") or min(cfg["f_center"] / 5, 0.5 * max_freq)
    if min_freq >= max_freq:
        raise ValueError("min_frequency must be less than max_frequency")
    if cfg.get("sensor_sample_rate") is not None:
        try:
            rate = parse_quantity(cfg["sensor_sample_rate"], "frequency")
        except ValueError as exc:
            raise ValueError(f"'sensors.sample_rate': {exc}") from None
        if not rate > 0:
            raise ValueError(f"'sensors.sample_rate' must be positive, got {rate}")
        cfg["sensor_sample_rate"] = rate
    _int(cfg, "target_snapshots", 1)
    _int(cfg, "degree", 1)
    if cfg["degree"] not in allowed_degrees:
        raise ValueError(degree_msg.format(cfg["degree"]))


def normalize_subcycling(value: Any) -> str | int:
    """Normalize ``solver.subcycling`` to ``'off'``, ``'auto'``, or an integer ``>= 2``."""
    if value is None or value is False or (isinstance(value, np.bool_) and not bool(value)):
        return "off"
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"solver.subcycling must be 'off', 'auto', or integer >= 2, got {value!r}")
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("off", "false", "none"):
            return "off"
        if text == "auto":
            return "auto"
        try:
            n = int(text)
        except ValueError:
            raise ValueError(
                f"solver.subcycling must be 'off', 'auto', or integer >= 2, got {value!r}"
            ) from None
        if n < 2:
            raise ValueError(f"solver.subcycling integer ratio must be >= 2, got {n}")
        return n
    if isinstance(value, (int, np.integer)):
        n = int(value)
        if n < 2:
            raise ValueError(f"solver.subcycling integer ratio must be >= 2, got {n}")
        return n
    raise ValueError(f"solver.subcycling must be 'off', 'auto', or integer >= 2, got {value!r}")


def normalize_mpi_grid(value: Any) -> str | list[int]:
    """Normalize ``solver.mpi_grid`` to ``'auto'`` or ``[px, pz]`` positive integers."""
    if value is None:
        return "auto"
    if isinstance(value, str):
        text = value.strip().lower()
        if text == "auto":
            return "auto"
        sep = "x" if "x" in text else ("," if "," in text else None)
        if sep is not None:
            parts = [p.strip() for p in text.split(sep)]
            if len(parts) == 2:
                try:
                    px, pz = int(parts[0]), int(parts[1])
                except ValueError:
                    pass
                else:
                    if px >= 1 and pz >= 1:
                        return [px, pz]
        raise ValueError(
            f"solver.mpi_grid must be 'auto', 'PXxPZ', or [px, pz] of integers >= 1, got {value!r}"
        )
    if isinstance(value, (list, tuple)) and len(value) == 2:
        dims: list[int] = []
        for v in value:
            if isinstance(v, (bool, np.bool_)) or not isinstance(
                v, (int, float, np.integer, np.floating)
            ):
                raise ValueError(f"solver.mpi_grid entries must be integers >= 1, got {value!r}")
            if not np.isfinite(v) or int(v) != v or v < 1:
                raise ValueError(f"solver.mpi_grid entries must be integers >= 1, got {value!r}")
            dims.append(int(v))
        return dims
    raise ValueError(f"solver.mpi_grid must be 'auto' or [px, pz] of integers >= 1, got {value!r}")


def normalize_cuda_aware_mpi(value: Any) -> str | bool:
    """Normalize ``solver.cuda_aware_mpi`` to ``'auto'``, ``True``, or ``False``."""
    if value is None:
        return "auto"
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text == "auto":
            return "auto"
        if text in ("true", "1", "yes", "on"):
            return True
        if text in ("false", "0", "no", "off"):
            return False
    raise ValueError(f"solver.cuda_aware_mpi must be 'auto', true, or false, got {value!r}")


def _validate_solver_options(
    cfg: dict[str, Any],
    *,
    is_unstructured: bool,
    explicit_beta: bool = False,
    explicit_gamma: bool = False,
    explicit_implicit_tol: bool = False,
    allow_default_implicit_tol: bool = False,
) -> None:
    """Validate explicit/implicit engine, integrator, step-bound, and Newmark / Generalized-alpha stability."""
    solver = cfg["solver_type"]
    engine = cfg["engine"]
    integrator = cfg["integrator"]
    dim = int(cfg.get("dimension", 2))
    step_bound = normalize_step_bound(cfg["step_bound"])
    subcycling = normalize_subcycling(cfg.get("subcycling", "off"))
    cfg["subcycling"] = subcycling
    cfg["mpi_grid"] = normalize_mpi_grid(cfg.get("mpi_grid", "auto"))
    cfg["cuda_aware_mpi"] = normalize_cuda_aware_mpi(cfg.get("cuda_aware_mpi", "auto"))
    if (dim == 2 or is_unstructured) and cfg["mpi_grid"] != "auto":
        raise ValueError("'solver.mpi_grid' applies to 3D structured layered simulations only")
    if (dim == 2 or is_unstructured) and cfg["cuda_aware_mpi"] != "auto":
        raise ValueError(
            "'solver.cuda_aware_mpi' applies to 3D structured layered simulations only"
        )

    imp_solver = str(cfg.get("implicit_solver", "auto")).strip().lower().replace("-", "_")
    if imp_solver not in _IMPLICIT_SOLVERS:
        raise ValueError(
            f"solver.implicit_solver must be one of {_IMPLICIT_SOLVERS}, got {cfg.get('implicit_solver')!r}"
        )
    cfg["implicit_solver"] = imp_solver
    imp_precond = str(cfg.get("implicit_precond", "auto")).strip().lower().replace("-", "_")
    if imp_precond not in _IMPLICIT_PRECONDS:
        raise ValueError(
            f"solver.implicit_precond must be one of {_IMPLICIT_PRECONDS}, got {cfg.get('implicit_precond')!r}"
        )
    cfg["implicit_precond"] = imp_precond
    imp_tol = _float(cfg, "implicit_tol", positive=True)
    if imp_tol >= 1.0:
        raise ValueError(f"solver.implicit_tol must be in (0, 1), got {imp_tol}")
    if solver != "implicit" and (
        imp_solver != "auto"
        or imp_precond != "auto"
        or (
            explicit_implicit_tol
            and (
                not np.isclose(imp_tol, DEFAULTS["implicit_tol"], rtol=0.0, atol=0.0)
                or not allow_default_implicit_tol
            )
        )
    ):
        raise ValueError(
            "solver.implicit_solver, solver.implicit_precond, and solver.implicit_tol "
            "apply to implicit runs only"
        )
    if dim == 3 and solver == "implicit" and int(cfg["degree"]) > 2:
        raise ValueError(
            "3D implicit solver supports degree <= 2 (Q1/Q2, Tet4/10, Hex8/27) because 3D "
            "consistent-mass CSR fill-in explodes on Q3-Q5 (2,187+ DOFs/row); use "
            "solver.type='explicit' with matrix_free Q3-Q5 or reduce mesh.degree to 1 or 2."
        )
    if (
        dim == 3
        and not is_unstructured
        and solver == "explicit"
        and engine != "csr"
        and str(cfg.get("quadrature", "auto")).strip().lower() == "exact"
    ):
        raise ValueError(
            "3D structured matrix_free solver uses collocated GLL quadrature ('gll' or 'auto'); "
            "set mesh.quadrature='gll' (or engine='csr' for degree <= 2)."
        )
    rho_inf = cfg.get("rho_inf")
    if rho_inf is not None:
        if solver != "implicit":
            raise ValueError(
                "solver.rho_inf applies to implicit runs only; omit or set rho_inf: null for explicit runs."
            )
        r = _float(cfg, "rho_inf")
        if not (0.0 <= r <= 1.0):
            raise ValueError(f"solver.rho_inf must be in [0, 1], got {r}")
        alpha_m = (2.0 * r - 1.0) / (r + 1.0)
        alpha_f = r / (r + 1.0)
        gamma_ga = 0.5 - alpha_m + alpha_f
        beta_ga = 0.25 * (1.0 - alpha_m + alpha_f) ** 2
        if explicit_beta and not np.isclose(_float(cfg, "beta_val"), beta_ga, rtol=0.0, atol=1e-12):
            raise ValueError(
                "solver.rho_inf (Generalized-alpha) sets beta and gamma automatically; "
                "omit or set solver.beta and solver.gamma to null when using solver.rho_inf."
            )
        if explicit_gamma and not np.isclose(
            _float(cfg, "gamma_val"), gamma_ga, rtol=0.0, atol=1e-12
        ):
            raise ValueError(
                "solver.rho_inf (Generalized-alpha) sets beta and gamma automatically; "
                "omit or set solver.beta and solver.gamma to null when using solver.rho_inf."
            )
        cfg["beta_val"] = beta_ga
        cfg["gamma_val"] = gamma_ga

    if solver == "implicit":
        if engine in ("matrix_free", "csr"):
            raise ValueError(
                f"engine '{engine}' applies to explicit runs only; implicit runs use Newmark / Generalized-alpha."
            )
        if integrator in ("central_diff", "rkl2_split"):
            raise ValueError(
                f"integrator='{integrator}' applies to explicit runs only; implicit runs use Newmark / Generalized-alpha."
            )
        if step_bound == "certified":
            raise ValueError(
                "step_bound='certified' applies to explicit runs only; implicit runs use Newmark."
            )
        if subcycling != "off":
            raise ValueError(
                "solver.subcycling applies to explicit RK4 runs only; implicit runs use Newmark."
            )
    elif is_unstructured:
        raw_elem = str(cfg.get("element_type", "tet" if dim == 3 else "quad")).strip().lower()
        is_3d_hex = dim == 3 and raw_elem in ("hex", "hexahedron")
        deg = int(cfg.get("degree", 2))
        if engine == "matrix_free" and not is_3d_hex:
            raise ValueError(
                "engine='matrix_free' requires a layered mesh or 3D unstructured hexahedra "
                "(Hex8/27/64/125); use engine='auto' or 'csr' for 2D or 3D tetrahedral meshes."
            )
        if is_3d_hex and deg >= 3 and engine == "csr":
            raise ValueError(
                f"3D unstructured hex degree={deg} (Hex64/Hex125) uses engine='matrix_free' or 'auto' "
                "(CSR fill-in explodes on Q3-Q4 hexes)."
            )
        if is_3d_hex and (engine == "matrix_free" or deg >= 3) and subcycling != "off":
            raise ValueError(
                "solver.subcycling is not supported with 3D unstructured matrix_free hexahedra; "
                "set solver.subcycling='off'."
            )
        if integrator == "central_diff":
            raise ValueError(
                "integrator='central_diff' is supported on layered matrix_free runs; use 'rk4' or 'rkl2_split'."
            )
    elif engine == "csr":
        if step_bound == "certified":
            raise ValueError("step_bound='certified' requires engine='matrix_free' (or 'auto').")
        if integrator == "central_diff":
            raise ValueError("integrator='central_diff' requires engine='matrix_free' (or 'auto').")
    if subcycling != "off" and integrator != "rk4":
        raise ValueError(
            f"solver.subcycling requires integrator='rk4' (not supported with '{integrator}')."
        )
    beta, gamma = _float(cfg, "beta_val"), _float(cfg, "gamma_val")
    if (
        solver == "implicit"
        and rho_inf is None
        and (gamma < 0.5 or beta < 0.25 * (gamma + 0.5) ** 2 - 1e-12)
    ):
        raise ValueError("Newmark requires gamma >= 0.5 and beta >= (gamma+0.5)^2/4")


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
        if not summary["has_acoustic"]:
            raise ValueError(f"source_kind '{kind}' requires an acoustic fluid region")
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
    observables = ("auto", "displacement", "velocity", "pressure", "particle_velocity")
    if observable not in observables:
        raise ValueError(f"sensor_observable must be one of {observables}, got {observable!r}")
    cfg["sensor_observable"] = observable
    if observable in ("pressure", "particle_velocity") and not summary["has_acoustic"]:
        raise ValueError(f"sensor_observable '{observable}' requires an acoustic fluid region")
    if cfg.get("sensor_region") is not None:
        region = names[cfg["sensor_region"]]
        if observable in ("pressure", "particle_velocity") and not region["is_acoustic"]:
            raise ValueError(f"sensor_observable '{observable}' requires an acoustic sensor_region")
        if observable in ("displacement", "velocity") and region["is_acoustic"]:
            raise ValueError(
                f"sensor_observable '{observable}' requires a solid/legacy sensor_region"
            )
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
    if kind != "acoustic_volume":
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
    if cfg["disp_k_min"] is None:
        cfg["disp_k_min"] = 0.0
    k_nyquist = np.pi / cfg["sensor_pitch"]
    if cfg.get("run_postprocess", True) and cfg["disp_k_min"] >= k_nyquist:
        raise ValueError(
            f"'postprocess.k_min' ({cfg['disp_k_min']:g} rad/m) must be below spatial "
            f"Nyquist ({k_nyquist:g} rad/m for sensor_pitch={cfg['sensor_pitch']:g} m)"
        )
    if cfg["disp_k_max"] is None:
        k_wave = 2.0 * np.pi / sizing_wavelength(cfg, summary, cfg["disp_f_max"])
        if cfg["disp_k_min"] < k_nyquist:
            cfg["disp_k_max"] = float(min(k_nyquist, max(k_wave, 1.5 * cfg["disp_k_min"])))
            if cfg["disp_k_max"] <= cfg["disp_k_min"]:
                cfg["disp_k_max"] = float(k_nyquist)
        else:
            cfg["disp_k_max"] = float(max(k_wave, 1.5 * cfg["disp_k_min"]))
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
    _float(cfg, "excitation_width", positive=True)
    length = 2 * cfg["absorb_length"] + sensing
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
            count = int(np.floor(span / cfg["sensor_pitch"] * (1.0 + 1e-9))) + 1
            count = min(count, MAX_AUTO_SENSORS)
            while count > 2 and last - (count - 1) * cfg["sensor_pitch"] < 0.0:
                count -= 1
            if count < 3:
                raise ValueError("The automatic sensor array does not fit in the sensing region")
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
        count = int(np.floor(span / cfg["sensor_pitch"] * (1.0 + 1e-9))) + 1 if span > 0 else 0
        count = min(count, MAX_AUTO_SENSORS)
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
        if float(cfg.get("source_fz") or 0.0) != 0.0:
            raise ValueError("'source_fz' requires geometry.dimension=3")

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
            _float(cfg, key, positive=True)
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
    if kind in ("acoustic_pressure", "acoustic_normal_acceleration", "acoustic_volume"):
        if cfg.get("source_amplitude") is None:
            raise ValueError(f"source_kind '{kind}' requires excitation.source_amplitude")
        _float(cfg, "source_amplitude")
    if cfg.get("source_center") is not None:
        sc = cfg["source_center"]
        if isinstance(sc, (str, bytes, Mapping)) or np.shape(sc) != (dim,):
            raise ValueError(f"excitation.source_center must be a {dim}-element coordinate list")
        if (
            dim == 3
            and cfg.get("source_z") is not None
            and not (
                is_provenance_reload
                and np.isclose(float(cfg["source_z"]), float(sc[2]), rtol=0.0, atol=1e-12)
            )
        ):
            raise ValueError(
                "excitation.source_z cannot be combined with excitation.source_center on "
                "unstructured 3D meshes"
            )

    if cfg.get("structure_mode") == "N_layers" and cfg.get("regions") is not None:
        cfg["structure_mode"] = "custom_mesh"
    summary = structure_from_config(cfg)

    has_solid = any(not r["is_acoustic"] for r in summary["all_regions"])
    has_acoustic = bool(summary["has_acoustic"])
    region_by_name = {str(r["name"]): r for r in summary["all_regions"]}
    if kind in ("acoustic_pressure", "acoustic_normal_acceleration", "acoustic_volume"):
        if not has_acoustic:
            raise ValueError(f"source_kind '{kind}' requires an acoustic fluid region")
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
    obs = spec.sensors.observable
    if obs in ("pressure", "particle_velocity") and not has_acoustic:
        raise ValueError(f"sensors.observable='{obs}' requires an acoustic fluid region")
    if obs in ("displacement", "velocity") and not has_solid:
        raise ValueError(f"sensors.observable='{obs}' requires a solid region")
    if sens_reg is not None and obs != "auto":
        s_is_fluid = bool(region_by_name[str(sens_reg)]["is_acoustic"])
        if s_is_fluid and obs in ("displacement", "velocity"):
            raise ValueError(
                f"sensors.observable='{obs}' is incompatible with fluid region {sens_reg!r}"
            )
        if not s_is_fluid and obs in ("pressure", "particle_velocity"):
            raise ValueError(
                f"sensors.observable='{obs}' is incompatible with solid region {sens_reg!r}"
            )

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
        if float(cfg.get("source_fz") or 0.0) != 0.0:
            raise ValueError("'source_fz' requires geometry.dimension=3")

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

    req_geom = ("sensing_length", "absorb_length", "f_center")
    if dim == 3:
        req_geom = ("sensing_length", "absorb_length", "sensing_width", "absorb_width", "f_center")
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
        if sensor_start < -bound_tol or sensor_end > length + bound_tol:
            raise ValueError(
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
            try:
                if parse_quantity(min_f, "frequency") >= parse_quantity(
                    resolved["max_frequency"], "frequency"
                ):
                    resolved["min_frequency"] = None
            except (ValueError, TypeError):
                pass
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
        if raw_vtk is None:
            msg = (
                "output.write_vtx is deprecated and mapped to output.write_vtk "
                "(writes native binary ParaView .vtr/.pvd files)."
            )
            warn(msg)
            warnings.warn(msg, DeprecationWarning, stacklevel=2)
            resolved["write_vtk"] = bool(raw_vtx)

    if args is not None:
        _apply_cli_overrides(resolved, args)

    explicit_beta = resolved.get("beta_val") is not None
    explicit_gamma = resolved.get("gamma_val") is not None
    explicit_implicit_tol = resolved.get("implicit_tol") is not None
    is_provenance_reload = "_config_source" in raw_cfg or "runtime" in raw_cfg
    allow_default_implicit_tol = is_provenance_reload or "solver" not in raw_cfg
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


TEMPLATE_CONFIG = """# ==============================================================================
# WaveSimFEM: A GPU-accelerated finite element framework for coupled
# acoustic-elastic wave propagation and scattering
# ==============================================================================

solver:
  type: "explicit"              # "explicit" (lumped-mass RK4/CD2/RKL2) or "implicit" (Newmark / Generalized-alpha)
  CFL: 0.8                      # Required for explicit: fraction (0, 1] of the stability certificate
  steps_per_period: 40          # Implicit only: Newmark steps per period at max_frequency
  time_factor: 1.2              # Travel-time margin plus source pulse length
  min_group_velocity: null     # [m/s] Independent bound for the modes/frequencies to retain
  # Automatic duration estimates A0 only for a free isotropic plate; it cannot
  # guarantee higher-mode arrivals near cutoffs. Set duration or this bound.
  beta: 0.25                    # Newmark-beta (implicit only)
  gamma: 0.5                    # Newmark-gamma (implicit only)
  rho_inf: null                 # Implicit only: null = Newmark-beta; [0, 1] = Chung-Hulbert Generalized-alpha
  dt: null                      # Optional maximum time step [s]; explicit stability checked at setup
  duration: null                # Optional duration [s]; overrides time_factor
  device: "auto"                # Compute device (explicit & 3D implicit): auto | cpu | cuda | cuda:N
  precision: "double"           # Explicit precision: "double" or "single"
  engine: "auto"                # Explicit engine: auto | matrix_free | csr
  integrator: "rk4"             # Explicit integrator: rk4 | central_diff | rkl2_split
  step_bound: "gershgorin"      # Explicit bound: gershgorin (row-sum) | certified (element/sparse norm bound)
  record_energy: true           # Record fluid pressure/kinetic energy diagnostics
  cuda_graphs: true             # Enable CUDA Graph capture on GPU matrix-free runs
  subcycling: "off"             # 2-level LTS-RK4 local time stepping: off | auto | int >= 2
  # Optional 3D implicit controls (type: "implicit"):
  # implicit_solver: "auto"     # auto | direct | pcg | minres | gmres
  # implicit_precond: "auto"    # auto | block_jacobi | schur | spilu | amg
  # implicit_tol: 1.0e-10       # Iterative relative tolerance in (0, 1)
  # Optional 3D multi-GPU MPI controls (dimension: 3, launched with --mpi):
  # mpi_grid: "auto"            # auto | "PXxPZ" | [Px, Pz]
  # cuda_aware_mpi: "auto"      # auto | true | false

geometry:
  dimension: 2                  # Spatial dimension: 2 (plane-strain 2D) or 3 (full 3D)
  sensing_length: 0.08          # [m] Pristine observation region length
  absorb_length: 0.03           # [m] Lateral sponge width; zero allowed for acoustic/3D configurations
  # 3D layered transverse dimensions (required when dimension: 3):
  # sensing_width: 0.04         # [m] Transverse observation width (z)
  # absorb_width: 0.015         # [m] Transverse sponge width on each side (0 allowed)

structure:
  # Modes: "1_layer", "N_layers", "halfspace", "plate_on_halfspace", "plate_in_halfspaces"
  mode: "1_layer"
  single_layer:
    name: "Aluminum Plate"
    thickness: 1.0e-3           # [m]
    material_model: "isotropic" # "isotropic", "anisotropic", "viscoelastic", or "fluid"
    rho: 2700.0                 # [kg/m^3]
    E: 70.0e9                   # [Pa]
    nu: 0.33                    # [-]
  # Fluid alternative (replace E/nu with c): material_model: fluid, rho: 1000, c: 1480.
  # fluid_formulation: acoustic is the default, with scalar pressure and zero shear.
  # To reproduce old runs, explicitly set fluid_formulation: regularized_elastic
  # and optionally fluid_shear_reg: 1e-8. Acoustic materials reject fluid_shear_reg.

absorbing_boundaries:
  alpha: null                   # [1/s] Peak mass-proportional damping (null = 1e7 * f_center / 1 MHz)
  beta: null                    # [s] Peak stiffness-proportional damping (null = 1e-9 * 1 MHz / f_center)

# Optional 3D layered or irregular-mesh solid boundaries:
# solid_boundaries:             # 3D faces: top | bottom | left | right | back | front
#   top: "free"                 # free | fixed | roller_x | roller_y | roller_z | periodic

acoustic_boundaries:            # Exterior acoustic boundaries (3D also supports back, front, periodic)
  top: "rigid"                 # rigid | pressure_release | radiation
  bottom: "rigid"
  left: "rigid"
  right: "rigid"

excitation:
  source_kind: "traction"       # traction | acoustic_pressure | acoustic_normal_acceleration | acoustic_volume
  source_amplitude: null        # Acoustic kinds require SI amplitude: Pa | m/s^2 | s^-2
  source_boundary: "auto"       # auto | top | bottom | left | right | interface (3D: + back | front)
  source_y: null                # [m] Required with source_boundary: interface (optional on 3D lateral/volume)
  source_region: null           # Region name: required for acoustic_volume; selects an interface side
  source_type: "ricker"         # "ricker" (broadband) or "tone_burst" (Hann-windowed, narrowband)
  f_center: 5.0e5               # [Hz] Centre frequency
  n_cycles: null                # tone_burst only: number of cycles (null = 5)
  traction_max: 1.0e6           # [Pa] Peak traction amplitude
  # lambda_ref is the sizing wavelength at f_center: bulk/Rayleigh reference,
  # tightened by A0 for a free isotropic plate and by mesh.min_wavelength if set.
  excitation_width: null        # [m] sigma = width / 3; auto min(lambda_ref / 2, L_sensing / 10)
  source_x: null                # [m] Auto sponge clearance; left/right sources resolve to 0/Lx
  source_fx: 0.0                # Tangential traction direction component (x)
  source_fy: 1.0                # Normal traction direction component (y; default: normal load)
  # 3D excitation controls (dimension: 3):
  # source_fz: 0.0              # Transverse traction direction component (z)
  # source_z: null              # [m] Transverse source coordinate (null = Lz / 2)
  # spatial_profile: "gaussian" # gaussian | piston | line_z | uniform
  # piston_radius: null         # [m] Required when spatial_profile: "piston"
  # Auto source_x = absorb_length + max(min(max(lambda_ref, width), L_sensing/8), width/2).

mesh:
  nx: 640                      # Required exact longitudinal element count; verify mesh convergence
  ny_per_region: [6]           # Required exact counts, bottom-to-top (including any halfspaces)
  # nz: 28                     # Required exact transverse element count for 3D structured meshes
  degree: 2                     # Structured Lagrange/GLL order (1..5 for Q1-Q5 elements)
  quadrature: "auto"            # auto (exact GL for Q1/Q2, collocated GLL for Q3-Q5) | exact | gll
  # Frequency and wavelength controls below support time stepping, arrival
  # estimates, source/sensor defaults, and plots; they never change mesh counts.
  max_frequency: null           # [Hz] Analysis/time-step band edge (null = 3 * f_center)
  min_frequency: null           # [Hz] Arrival-sizing band edge (null = f_center / 5)
  min_wavelength: null          # [m] Conservative shortest retained-band wavelength

sensors:
  observable: "auto"            # auto | displacement | velocity | pressure | particle_velocity
  region: null                  # Material region name; selects a side for discontinuous particle velocity
  n_sensors: null               # Measurement points (null = fill the sensing region, max 1001)
  sensor_offset: null           # [m] Source to first sensor (null = min(2 lambda_ref, L_sensing / 4))
  # For a right-boundary source, automatic offsets instead place the array to its left.
  sensor_pitch: null            # [m] Auto min(lambda_ref/8, lambda_mesh/4, L_sensing/100)
  # lambda_mesh is the reference wavelength at mesh.max_frequency, not an element size.
  sensor_y: null                # [m] Sensor line height (null = loaded surface/interface)
  # 3D sensor options (dimension: 3):
  # sensor_z: null              # [m] Transverse line coordinate (null = Lz / 2)
  # points: null                # Explicit [[x, y, z], ...] receiver coordinates
  # layout: null                # Structured 3D receiver layout (e.g. {type: grid, ...})
  sample_rate: null             # [Hz] Stored sampling rate, e.g. "20 MHz" (null = 20 * max_frequency)

postprocess:
  structure_analysis: true     # Physics-aware multi-panel reports selected from archived structure
  lamb_modes: false             # Exact Rayleigh-Lamb dispersion report (free isotropic plates only)
  wave_characterisation: null   # Optional arrival/velocity/attenuation characterisation mapping
  run_postprocess: true         # 2D FFT dispersion analysis and figures
  # Plot limits: SI numbers (Hz, rad/m) or strings with units ("2 MHz", "3 rad/mm").
  f_min: null                   # null = 0
  f_max: null                   # null = 2 * f_center
  k_min: null                   # null = 0
  k_max: null                   # Auto sizing wavenumber at f_max, limited by spatial Nyquist

output:
  output_dir: null              # null = results_wavesim_{solver}
  write_vtk: false              # Native binary VTK (.vtr / .pvd) wavefield snapshots for ParaView
  # vtk_mode: "auto"            # 3D structured VTK mode: auto | slices | surface | volume
  # vtk_slices: null            # Optional 3D slice planes: {x: [...], y: [...], z: [...]}
  target_snapshots: 200         # VTK snapshot count
  quick_plot: true              # Overview figure (disabled by --no-postprocess)
  compress_output: false        # Write sensor_data.npz with zlib compression
  history_storage: memory       # memory | disk (temporary maps; FFT postprocess still needs RAM)
  figure_formats: [png, pdf, svg, eps]
  usetex: false                 # true = external LaTeX; false = built-in serif/mathtext
"""


def generate_template_config(
    output_path: str | os.PathLike[str], *, overwrite: bool = False
) -> None:
    """Write the annotated YAML template configuration.

    Raises
    ------
    FileExistsError
        If ``output_path`` exists and ``overwrite`` is false, so an edited
        configuration is never replaced by accident.
    """
    path_str = os.fspath(output_path)
    if not overwrite and os.path.lexists(path_str):
        raise FileExistsError(f"{path_str} already exists (use --force to overwrite)")
    with atomic_output(path_str) as f:
        f.write(TEMPLATE_CONFIG)
