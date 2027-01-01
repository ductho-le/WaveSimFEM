"""Single machine-readable configuration schema, I/O, and template/docs generators (WS8.3).

:data:`CONFIG_SCHEMA` is the authoritative table of every WaveSimFEM configuration
section and key. It drives:

1. ``SECTION_KEYS``, ``FLAT_KEYS``, ``DEFAULTS``, and strict unknown-key rejection
   in :mod:`wavesimfem.config`;
2. ``TEMPLATE_CONFIG`` emitted by ``wavesim --generate-config``;
3. ``configs/template.yaml`` (generated via ``tools/gen_config_docs.py --write``);
4. ``docs/config_reference.md`` (generated via ``tools/gen_config_docs.py --write``).
"""

from __future__ import annotations

import contextlib
import difflib
import json
import math
import os
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import yaml

from wavesimfem.errors import ConfigError
from wavesimfem.materials import DEFAULT_STEPS_PER_PERIOD
from wavesimfem.numerics import normalize_step_bound
from wavesimfem.storage import atomic_output
from wavesimfem.units import parse_quantity

_MAX_CONFIG_INT = 2**31 - 1

_NO_DEFAULT: Any = object()
_USE_DEFAULT: Any = object()

FIGURE_FORMATS: tuple[str, ...] = ("png", "pdf", "svg", "eps")
PROVENANCE_KEYS: frozenset[str] = frozenset({"runtime", "load_y", "source_units"})

MAX_AUTO_SENSORS = 1001
MIN_STEPS_PER_PERIOD = 4.0
ABSORB_REFERENCE_FREQUENCY = 1.0e6
ABSORB_ALPHA_REF = 1.0e7
ABSORB_BETA_REF = 1.0e-9

DISPERSION_KEYS: dict[str, tuple[str, str]] = {
    "disp_f_min": ("frequency", "postprocess.f_min"),
    "disp_f_max": ("frequency", "postprocess.f_max"),
    "disp_k_min": ("wavenumber", "postprocess.k_min"),
    "disp_k_max": ("wavenumber", "postprocess.k_max"),
}
LEGACY_DISPERSION_KEYS: dict[str, tuple[str, float]] = {
    "f_min_disp_MHz": ("disp_f_min", 1e6),
    "f_max_disp_MHz": ("disp_f_max", 1e6),
    "k_min_disp": ("disp_k_min", 1e3),
    "k_max_disp": ("disp_k_max", 1e3),
}

_IMPLICIT_SOLVERS = ("auto", "direct", "pcg", "minres", "gmres")
_IMPLICIT_PRECONDS = ("auto", "block_jacobi", "schur", "spilu", "amg")

SECTION_ORDER: tuple[str, ...] = (
    "solver",
    "geometry",
    "structure",
    "absorbing_boundaries",
    "solid_boundaries",
    "acoustic_boundaries",
    "pore_boundaries",
    "pore_interfaces",
    "excitation",
    "mesh",
    "sensors",
    "postprocess",
    "output",
)


class _RawYaml:
    """Emit an exact unquoted YAML token (preserving v1.5.0 template SHA-256 parity)."""

    __slots__ = ("text",)

    def __init__(self, text: str) -> None:
        self.text = text


_STARTER_SINGLE_LAYER: dict[str, Any] = {
    "name": "Aluminum Plate",
    "thickness": _RawYaml("1.0e-3"),
    "material_model": "isotropic",
    "rho": 2700.0,
    "E": _RawYaml("70.0e9"),
    "nu": 0.33,
}
_REFERENCE_SINGLE_LAYER: dict[str, Any] = {
    "name": "Aluminium plate",
    "thickness": _RawYaml("1.0e-3"),
    "material_model": "isotropic",
    "rho": 2700.0,
    "E": _RawYaml("70.0e9"),
    "nu": 0.33,
}
_REFERENCE_WAVE_CHAR: dict[str, Any] = {
    "enabled": True,
    "component": "y",
    "frequency_band": ["0.3 MHz", "0.8 MHz"],
    "time_window": None,
    "min_relative_amplitude": 0.01,
}
_DEFAULT_ACOUSTIC_BCS: tuple[tuple[str, str], ...] = (
    ("top", "rigid"),
    ("bottom", "rigid"),
    ("left", "rigid"),
    ("right", "rigid"),
)


@dataclass(frozen=True)
class ConfigKeySpec:
    """Machine-readable schema record for one WaveSimFEM configuration parameter."""

    section: str
    key: str
    flat_key: str
    value_type: str
    default: Any = _NO_DEFAULT
    choices: tuple[Any, ...] = ()
    value_range: str = ""
    dimensions: tuple[int, ...] = (2, 3)
    mesh_modes: tuple[str, ...] = ("layered", "unstructured")
    solver_types: tuple[str, ...] = ("explicit", "implicit")
    description: str = ""
    starter_mode: str = "active"
    starter_value: Any = _USE_DEFAULT
    reference_mode: str = "active"
    reference_value: Any = _USE_DEFAULT
    deprecated: bool = False
    alias_of: str | None = None


# Compact table: section -> rows of (key, type, default, desc, meta_dict)
# fmt: off
_EX = ("explicit",)
_IM = ("implicit",)
_LAY = ("layered",)
_UNS = ("unstructured",)
_MODES = ("1_layer", "N_layers", "halfspace", "plate_on_halfspace", "plate_in_halfspaces", "custom_mesh")
_SRCS = (
    "traction",
    "body_force",
    "acoustic_pressure",
    "acoustic_normal_acceleration",
    "acoustic_volume",
    "pore_pressure",
    "pore_flux",
    "pore_volume",
)
_FACES = ("auto", "top", "bottom", "left", "right", "back", "front", "interface")

_SECTION_ROWS: dict[str, tuple[tuple[Any, ...], ...]] = {
    "solver": (
        ("type", "str", "explicit", "Explicit lumped-mass or implicit Newmark/Generalized-alpha.", {"flat": "solver_type", "ch": ("explicit", "implicit")}),
        ("CFL", "float", None, "Required explicit stability fraction (0, 1].", {"rng": "(0, 1]", "solvers": _EX, "sv": 0.8, "rv": 0.8}),
        ("steps_per_period", "float", DEFAULT_STEPS_PER_PERIOD, "Implicit steps per period at max_frequency when dt is null.", {"rng": ">= 4", "solvers": _IM}),
        ("time_factor", "float", 1.2, "Travel-time multiplier used when duration is null.", {"rng": "> 0"}),
        ("min_group_velocity", "float | null", None, "Slowest packet group speed [m/s] for automatic duration.", {"rng": "> 0", "meshes": _LAY}),
        ("beta", "float", 0.25, "Newmark-beta parameter (0.25 = average acceleration).", {"flat": "beta_val", "rng": ">= (gamma+0.5)^2/4", "solvers": _IM}),
        ("gamma", "float", 0.5, "Newmark-gamma parameter (0.5 = zero numerical damping).", {"flat": "gamma_val", "rng": ">= 0.5", "solvers": _IM}),
        ("rho_inf", "float | null", None, "Generalized-alpha spectral radius in [0, 1] (null = Newmark).", {"rng": "[0, 1]", "solvers": _IM}),
        ("dt", "float | null", None, "Optional max time step [s]; explicit values certified at setup.", {"rng": "> 0"}),
        ("duration", "float | null", None, "Optional recording duration [s]; overrides time_factor.", {"rng": "> 0"}),
        ("device", "str", "auto", "Compute device for explicit and 3D iterative implicit solves.", {"ch": ("auto", "cpu", "cuda", "cuda:N"), "rv": "cpu"}),
        ("precision", "str", "double", "Working precision; bounds, coords, and energies stay FP64.", {"ch": ("double", "single"), "solvers": _EX}),
        ("engine", "str", "auto", "Explicit backend (auto picks MF in 3D/CUDA/Q3-Q5, CSR on 2D CPU).", {"ch": ("auto", "matrix_free", "csr"), "solvers": _EX}),
        ("integrator", "str", "rk4", "Explicit integrator: rk4, central_diff, or Prop. 2 rkl2_split.", {"ch": ("rk4", "central_diff", "rkl2_split"), "solvers": _EX}),
        ("step_bound", "str", "gershgorin", "Explicit spectral bound (legacy alias 'lanczos' -> 'certified').", {"ch": ("gershgorin", "certified"), "solvers": _EX}),
        ("record_energy", "bool", True, "Record consistent fluid pressure and kinetic energy diagnostics.", {}),
        ("cuda_graphs", "bool", True, "Capture multi-step CUDA Graphs on GPU explicit executors.", {"solvers": _EX}),
        ("subcycling", "str | int", "off", "Two-level LTS-RK4 local time-stepping ratio.", {"ch": ("off", "auto", "int >= 2"), "solvers": _EX}),
        ("implicit_solver", "str", "auto", "Linear solver for 3D implicit time steps.", {"ch": _IMPLICIT_SOLVERS, "solvers": _IM, "sm": "commented", "rm": "commented"}),
        ("implicit_precond", "str", "auto", "Preconditioner for 3D iterative implicit Krylov solves.", {"ch": _IMPLICIT_PRECONDS, "solvers": _IM, "sm": "commented", "rm": "commented"}),
        ("implicit_tol", "float", 1.0e-10, "Relative tolerance for 3D iterative implicit Krylov solves.", {"rng": "(0, 1)", "solvers": _IM, "sm": "commented", "rm": "commented"}),
        ("mpi_grid", "str | list[int]", "auto", "Cartesian (Px, Pz) process grid for 3D MPI runs.", {"ch": ("auto", "PXxPZ", "[Px, Pz]"), "dims": (3,), "meshes": _LAY, "solvers": _EX, "sm": "commented", "rm": "commented"}),
        ("cuda_aware_mpi", "str | bool", "auto", "Direct GPU-pointer MPI halo transfers (auto probes UCX/MPI).", {"ch": ("auto", True, False), "dims": (3,), "meshes": _LAY, "solvers": _EX, "sm": "commented", "rm": "commented"}),
    ),
    "geometry": (
        ("dimension", "int", 2, "Spatial dimension: 2 (plane-strain) or 3 (full 3D).", {"ch": (2, 3)}),
        ("sensing_length", "float", _NO_DEFAULT, "Observation length along x [m], excluding lateral sponges.", {"rng": "> 0", "meshes": _LAY, "sv": 0.08, "rv": 0.08}),
        ("absorb_length", "float", _NO_DEFAULT, "Lateral sponge width [m] on each x side (0 allowed).", {"rng": ">= 0", "meshes": _LAY, "sv": 0.03, "rv": 0.03}),
        ("sensing_width", "float | null", None, "3D transverse observation width along z [m].", {"rng": "> 0", "dims": (3,), "meshes": _LAY, "sm": "commented", "sv": 0.04, "rm": "commented", "rv": 0.04}),
        ("absorb_width", "float | null", None, "3D transverse sponge width [m] on each z side (0 allowed).", {"rng": ">= 0", "dims": (3,), "meshes": _LAY, "sm": "commented", "sv": 0.015, "rm": "commented", "rv": 0.015}),
    ),
    "structure": (
        ("mode", "str", "N_layers", "Structural geometry mode.", {"flat": "structure_mode", "ch": _MODES, "sv": "1_layer", "rv": "1_layer"}),
        ("single_layer", "mapping", _NO_DEFAULT, "Material and thickness for structure.mode='1_layer'.", {"meshes": _LAY, "sv": _STARTER_SINGLE_LAYER, "rv": _REFERENCE_SINGLE_LAYER}),
        ("layers", "list[mapping]", _NO_DEFAULT, "Bottom-to-top layer list (N_layers / plate_* modes).", {"meshes": _LAY, "sm": "omit", "rm": "commented"}),
        ("halfspace", "mapping", _NO_DEFAULT, "Truncated halfspace definition for mode='halfspace'.", {"meshes": _LAY, "sm": "omit", "rm": "commented"}),
        ("substrate", "mapping", _NO_DEFAULT, "Bottom halfspace for plate_on_halfspace / plate_in_halfspaces.", {"meshes": _LAY, "sm": "omit", "rm": "commented"}),
        ("superstrate", "mapping", _NO_DEFAULT, "Top halfspace for plate_in_halfspaces.", {"meshes": _LAY, "sm": "omit", "rm": "commented"}),
        ("bottom_halfspace", "mapping", _NO_DEFAULT, "Alias for structure.substrate.", {"meshes": _LAY, "sm": "omit", "rm": "commented", "alias": "structure.substrate"}),
        ("top_halfspace", "mapping", _NO_DEFAULT, "Alias for structure.superstrate.", {"meshes": _LAY, "sm": "omit", "rm": "commented", "alias": "structure.superstrate"}),
        ("regions", "list[mapping] | null", None, "Named material subdomains for structure.mode='custom_mesh'.", {"meshes": _UNS, "sm": "omit", "rm": "commented"}),
        ("cracks", "list[mapping] | null", None, "Zero-thickness crack/slit entries for Gmsh Plugin(Crack).", {"meshes": _UNS, "sm": "omit", "rm": "commented"}),
        ("parametric", "mapping | null", None, "Built-in geometry parameters for mesh.source='parametric_defect'.", {"meshes": _UNS, "sm": "omit", "rm": "commented"}),
    ),
    "absorbing_boundaries": (
        ("alpha", "float | null", None, "Peak mass-proportional sponge damping [1/s] (null scales with f_center).", {"flat": "absorb_alpha", "rng": ">= 0"}),
        ("beta", "float | null", None, "Peak stiffness-proportional sponge damping [s] (null scales with 1/f_center).", {"flat": "absorb_beta", "rng": ">= 0"}),
        ("type", "str | null", None, "Irregular-mesh absorbing sponge type.", {"flat": "absorb_type", "ch": ("radial", "box", "regions", "none"), "meshes": _UNS, "sm": "omit", "rm": "commented"}),
        ("box", "mapping | null", None, "Box sponge bounds for absorbing_boundaries.type='box'.", {"flat": "absorb_box", "meshes": _UNS, "sm": "omit", "rm": "commented"}),
        ("radial", "mapping | null", None, "Radial sponge {center, r_in, r_out} for type='radial'.", {"flat": "absorb_radial", "meshes": _UNS, "sm": "omit", "rm": "commented"}),
        ("regions", "mapping | null", None, "Region-based sponge definition for type='regions'.", {"flat": "absorb_regions", "meshes": _UNS, "sm": "omit", "rm": "commented"}),
    ),
    "": (
        ("solid_boundaries", "mapping | null", None, "Exterior solid BCs per face (3D layered) or Physical Group.", {"ch": ("free", "fixed", "roller_x", "roller_y", "roller_z", "periodic"), "sm": "commented", "rm": "commented"}),
        ("acoustic_boundaries", "mapping", _DEFAULT_ACOUSTIC_BCS, "Exterior fluid BCs per face or Physical Group.", {"ch": ("rigid", "pressure_release", "radiation", "periodic")}),
        ("pore_boundaries", "mapping | null", None, "Exterior poroelastic pore BCs per face or Physical Group (default: sealed).", {"ch": ("sealed", "open", "radiation", "periodic"), "sm": "commented", "rm": "commented"}),
        ("pore_interfaces", "str | mapping | list | null", None, "Deresiewicz-Skalak pore interface BCs: open | sealed | {mode: imperfect, kappa_s}.", {"sm": "commented", "rm": "commented"}),
    ),
    "excitation": (
        ("source_kind", "str", "traction", "Physical excitation kind applied to solid or fluid phase.", {"ch": _SRCS}),
        ("source_amplitude", "float | null", None, "SI amplitude for acoustic/poroelastic sources (Pa, m/s, m/s^2, s^-1, s^-2, or m^d/s^2).", {}),
        ("source_boundary", "str", "auto", "Driven boundary face (layered) or Physical Group fallback.", {"ch": _FACES}),
        ("source_y", "float | null", None, "Vertical source coordinate [m] (required for interface traction).", {}),
        ("source_region", "str | null", None, "Target region name (required for acoustic_volume / pore_volume / interface side).", {}),
        ("source_physical_group", "str | null", None, "Gmsh Physical Group name of driven boundary on custom meshes.", {"meshes": _UNS, "sm": "omit", "rm": "commented"}),
        ("source_orientation", "str", "global", "Traction orientation frame on curved custom-mesh boundaries.", {"ch": ("global", "normal", "inward_normal", "tangent"), "meshes": _UNS, "sm": "omit", "rm": "commented"}),
        ("source_center", "list[float] | null", None, "Source center [x, y] or [x, y, z] [m] on custom meshes.", {"meshes": _UNS, "sm": "omit", "rm": "commented"}),
        ("spatial_profile", "str", "gaussian", "Spatial footprint distribution across source face or region.", {"ch": ("gaussian", "uniform", "piston", "line_z"), "sm": "commented", "rm": "commented"}),
        ("source_type", "str", "ricker", "Temporal waveform: Ricker wavelet or Hann-windowed tone burst.", {"ch": ("ricker", "tone_burst")}),
        ("f_center", "float", _NO_DEFAULT, "Required center excitation frequency [Hz].", {"rng": "> 0", "sv": _RawYaml("5.0e5"), "rv": _RawYaml("500.0e3")}),
        ("n_cycles", "int | null", None, "Cycle count for tone_burst (null = 5; must be null for ricker).", {"rng": ">= 1"}),
        ("traction_max", "float", 1.0e6, "Peak solid traction [Pa] or body force resultant [N/m or N].", {"sv": _RawYaml("1.0e6"), "rv": _RawYaml("1.0e6")}),
        ("excitation_width", "float | null", None, "Gaussian footprint width [m] (sigma = width/3; null = auto).", {"rng": "> 0", "rv": _RawYaml("2.0e-3")}),
        ("source_x", "float | null", None, "Source x-coordinate [m] (null places outside left sponge).", {"meshes": _LAY}),
        ("source_fx", "float", 0.0, "Solid traction direction x-component (normalized internally).", {}),
        ("source_fy", "float", 1.0, "Solid traction direction y-component (normalized internally).", {}),
        ("source_fz", "float", 0.0, "3D solid traction direction z-component (normalized internally).", {"dims": (3,), "sm": "commented", "rm": "commented"}),
        ("source_z", "float | null", None, "3D transverse source coordinate z [m] (null = Lz/2).", {"dims": (3,), "meshes": _LAY, "sm": "commented", "rm": "commented"}),
        ("piston_radius", "float | null", None, "Circular piston radius [m] for 3D spatial_profile='piston'.", {"rng": "> 0", "dims": (3,), "meshes": _LAY, "sm": "commented", "rm": "commented"}),
    ),
    "mesh": (
        ("source", "str", "layered", "Mesh source: structured layered grid or Gmsh/CAD/parametric.", {"flat": "mesh_source", "ch": ("layered", "msh", "cad", "parametric_defect"), "sm": "omit", "rm": "commented"}),
        ("file", "str | null", None, "Path to external .msh or STEP/IGES/BREP CAD file.", {"flat": "mesh_file", "meshes": _UNS, "sm": "omit", "rm": "commented"}),
        ("nx", "int | null", None, "Exact longitudinal element count along x (including sponges).", {"rng": ">= 1", "meshes": _LAY, "sv": 640, "rv": 640}),
        ("ny_per_region", "list[int] | null", None, "Exact vertical element counts per region bottom-to-top.", {"rng": ">= 1", "meshes": _LAY, "sv": [6], "rv": [6]}),
        ("nz", "int | null", None, "Exact 3D transverse element count along z (even if periodic).", {"rng": ">= 1", "dims": (3,), "meshes": _LAY, "sm": "commented", "sv": 28, "rm": "commented", "rv": 28}),
        ("degree", "int", 2, "Element polynomial degree (layered Q1-Q5; Tri/Quad/Tet 1-2, Hex 1-4).", {"ch": (1, 2, 3, 4, 5), "rng": "1..5"}),
        ("quadrature", "str", "auto", "Structured quadrature (auto, exact GL Q1/Q2, or collocated GLL).", {"ch": ("auto", "exact", "gll"), "meshes": _LAY}),
        ("max_frequency", "quantity | null", None, "Analysis/sizing upper frequency [Hz or unit string] (null = 3*f_center).", {"rng": "> 0", "rv": _RawYaml("1.0e6")}),
        ("min_frequency", "quantity | null", None, "Arrival-sizing lower frequency [Hz or unit string] (null = f_center/5).", {"rng": "> 0", "rv": _RawYaml("0.1e6")}),
        ("min_wavelength", "float | null", None, "Shortest wavelength bound [m] for automatic layout sizing.", {"rng": "> 0", "meshes": _LAY}),
        ("element_type", "str", "quad", "Unstructured element family (2D: triangle/quad; 3D: tet/hex).", {"ch": ("quad", "triangle", "tet", "hex"), "meshes": _UNS, "sm": "omit", "rm": "commented"}),
        ("lumping", "str", "auto", "Unstructured diagonal mass lumping (cjt enables Tri7/Tet15 at p=2).", {"ch": ("auto", "gll", "row_sum", "hrz", "cjt"), "meshes": _UNS, "sm": "omit", "rm": "commented"}),
        ("cad_units", "str", "M", "OpenCASCADE CAD import length unit.", {"ch": ("M", "MM", "CM", "UM", "IN"), "meshes": _UNS, "sm": "omit", "rm": "commented"}),
        ("unit_scale", "float", 1.0, "Coordinate multiplier applied after mesh/CAD import.", {"rng": "> 0", "meshes": _UNS, "sm": "omit", "rm": "commented"}),
        ("mesh_size", "float | null", None, "Target element size [m] for CAD meshing.", {"rng": "> 0", "meshes": _UNS, "sm": "omit", "rm": "commented"}),
        ("defect_mesh_size", "float | null", None, "Refined element size [m] near defects/cracks.", {"rng": "> 0", "meshes": _UNS, "sm": "omit", "rm": "commented"}),
        ("save_mesh", "bool", False, "Save generated Gmsh mesh.msh into output_dir.", {"meshes": _UNS, "sm": "omit", "rm": "commented"}),
        ("region_surfaces", "mapping | null", None, "Map of region names to 2D CAD surface entity tag lists.", {"dims": (2,), "meshes": _UNS, "sm": "omit", "rm": "commented"}),
        ("boundary_curves", "mapping | null", None, "Map of boundary names to 2D CAD curve entity tag lists.", {"dims": (2,), "meshes": _UNS, "sm": "omit", "rm": "commented"}),
        ("region_volumes", "mapping | null", None, "Map of region names to 3D CAD volume entity tag lists.", {"dims": (3,), "meshes": _UNS, "sm": "omit", "rm": "commented"}),
        ("boundary_surfaces", "mapping | null", None, "Map of boundary names to 3D CAD surface entity tag lists.", {"dims": (3,), "meshes": _UNS, "sm": "omit", "rm": "commented"}),
    ),
    "sensors": (
        ("observable", "str", "auto", "Recorded observable (auto = displacement in solid/poro, pressure in fluid).", {"flat": "sensor_observable", "ch": ("auto", "displacement", "velocity", "pressure", "particle_velocity", "darcy_velocity")}),
        ("region", "str | null", None, "Material region name for receiver sampling.", {"flat": "sensor_region"}),
        ("n_sensors", "int | null", None, "Receiver count in linear array (null fills sensing_length, max 1001).", {"rng": ">= 2", "meshes": _LAY, "rv": 241}),
        ("sensor_offset", "float | null", None, "Signed x-offset [m] from source_x to first receiver (null = auto).", {"meshes": _LAY, "rv": 0.01}),
        ("sensor_pitch", "float | null", None, "Receiver spacing [m] along x (null = auto).", {"rng": "> 0", "meshes": _LAY, "rv": _RawYaml("0.25e-3")}),
        ("sensor_y", "float | null", None, "Vertical receiver coordinate y [m] (null = loaded surface/interface).", {"meshes": _LAY}),
        ("sensor_z", "float | null", None, "3D transverse receiver coordinate z [m] (null = Lz/2).", {"dims": (3,), "meshes": _LAY, "sm": "commented", "rm": "commented"}),
        ("points", "list[list[float]] | null", None, "Explicit receiver coordinates [[x, y], ...] or [[x, y, z], ...] [m].", {"flat": "sensor_points", "sm": "commented", "rm": "commented"}),
        ("layout", "mapping | null", None, "Parametric receiver layout (line, circle, arc; 3D adds grid, sphere).", {"flat": "sensor_layout", "sm": "commented", "rm": "commented"}),
        ("sample_rate", "quantity | null", None, "Stored sampling rate [Hz or unit string] (null = 20*max_frequency).", {"flat": "sensor_sample_rate", "rng": "> 0", "rv": "10 MHz"}),
    ),
    "postprocess": (
        ("structure_analysis", "bool", True, "Generate structure-aware dispersion, polarization, and propagation reports.", {"meshes": _LAY}),
        ("lamb_modes", "bool", False, "Theory-guided A0/S0 Lamb-mode separation (free single isotropic 2D plate).", {"dims": (2,), "meshes": _LAY, "rv": True}),
        ("wave_characterisation", "mapping | null", None, "Arrival, group-velocity, attenuation, and spectrogram characterisation.", {"meshes": _LAY, "rv": _REFERENCE_WAVE_CHAR}),
        ("run_postprocess", "bool", True, "Run automatic 2D FFT dispersion plotting after solving.", {"meshes": _LAY}),
        ("f_min", "quantity | null", None, "Lower dispersion frequency [Hz or unit string] (null = 0).", {"flat": "disp_f_min", "rng": ">= 0", "meshes": _LAY}),
        ("f_max", "quantity | null", None, "Upper dispersion frequency [Hz or unit string] (null = 2*f_center).", {"flat": "disp_f_max", "rng": "> f_min", "meshes": _LAY, "rv": "1 MHz"}),
        ("k_min", "quantity | null", None, "Lower dispersion wavenumber [rad/m or unit string] (null = 0).", {"flat": "disp_k_min", "rng": ">= 0", "meshes": _LAY}),
        ("k_max", "quantity | null", None, "Upper dispersion wavenumber [rad/m or unit string] (null = auto).", {"flat": "disp_k_max", "rng": "> k_min", "meshes": _LAY}),
        ("f_min_disp_MHz", "float | null", _NO_DEFAULT, "Legacy alias for postprocess.f_min in MHz.", {"rng": ">= 0", "meshes": _LAY, "sm": "omit", "rm": "commented", "dep": True, "alias": "postprocess.f_min"}),
        ("f_max_disp_MHz", "float | null", _NO_DEFAULT, "Legacy alias for postprocess.f_max in MHz.", {"rng": "> 0", "meshes": _LAY, "sm": "omit", "rm": "commented", "dep": True, "alias": "postprocess.f_max"}),
        ("k_min_disp", "float | null", _NO_DEFAULT, "Legacy alias for postprocess.k_min in rad/mm.", {"rng": ">= 0", "meshes": _LAY, "sm": "omit", "rm": "commented", "dep": True, "alias": "postprocess.k_min"}),
        ("k_max_disp", "float | null", _NO_DEFAULT, "Legacy alias for postprocess.k_max in rad/mm.", {"rng": "> 0", "meshes": _LAY, "sm": "omit", "rm": "commented", "dep": True, "alias": "postprocess.k_max"}),
    ),
    "output": (
        ("output_dir", "str | null", None, "Output directory path (null = results_wavesim_{solver}).", {"rv": "results_template"}),
        ("write_vtk", "bool", False, "Write binary VTK (.vtr/.pvtr/.vtu) + ParaView (.pvd) snapshots.", {}),
        ("write_vtx", "bool", _NO_DEFAULT, "Deprecated alias for output.write_vtk.", {"sm": "omit", "rm": "commented", "dep": True, "alias": "output.write_vtk"}),
        ("vtk_mode", "str", "auto", "3D VTK export mode (auto, slices, surface, volume).", {"ch": ("auto", "slices", "surface", "volume"), "dims": (3,), "sm": "commented", "rm": "commented"}),
        ("vtk_slices", "mapping | null", None, "Optional 3D orthogonal slice planes {x: [...], y: [...], z: [...]}.", {"dims": (3,), "meshes": _LAY, "sm": "commented", "rm": "commented"}),
        ("target_snapshots", "int", 200, "Target VTK snapshot count when write_vtk is true.", {"rng": ">= 1"}),
        ("quick_plot", "bool", True, "Emit quick_results.png overview figure after solving.", {"meshes": _LAY}),
        ("compress_output", "bool", False, "Write sensor_data.npz with zlib compression.", {}),
        ("history_storage", "str", "memory", "Receiver history buffer storage mode ('disk' bounds RAM).", {"ch": ("memory", "disk")}),
        ("figure_formats", "list[str]", FIGURE_FORMATS, "Output figure file formats to generate.", {"ch": FIGURE_FORMATS, "rv": ["png"]}),
        ("usetex", "bool | 'auto'", False, "Use external LaTeX for Matplotlib figures (false = mathtext).", {"ch": (False, True, "auto")}),
    ),
}
# fmt: on


def _expand_schema() -> tuple[ConfigKeySpec, ...]:
    specs: list[ConfigKeySpec] = []
    for section, rows in _SECTION_ROWS.items():
        for key, vtype, default, desc, meta in rows:
            specs.append(
                ConfigKeySpec(
                    section=section,
                    key=key,
                    flat_key=meta.get("flat", key),
                    value_type=vtype,
                    default=default,
                    choices=meta.get("ch", ()),
                    value_range=meta.get("rng", ""),
                    dimensions=meta.get("dims", (2, 3)),
                    mesh_modes=meta.get("meshes", ("layered", "unstructured")),
                    solver_types=meta.get("solvers", ("explicit", "implicit")),
                    description=desc,
                    starter_mode=meta.get("sm", "active"),
                    starter_value=meta.get("sv", _USE_DEFAULT),
                    reference_mode=meta.get("rm", "active"),
                    reference_value=meta.get("rv", _USE_DEFAULT),
                    deprecated=meta.get("dep", False),
                    alias_of=meta.get("alias"),
                )
            )
    return tuple(specs)


#: Complete machine-readable schema for all 9 sections and 4 top-level boundary blocks (123 entries).
CONFIG_SCHEMA: tuple[ConfigKeySpec, ...] = _expand_schema()


# ---------------------------------------------------------------------------
# Derived lookup tables (single source of truth for config.py)
# ---------------------------------------------------------------------------
def _build_section_keys() -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for spec in CONFIG_SCHEMA:
        if spec.section:
            out.setdefault(spec.section, {})[spec.key] = spec.flat_key
    return out


def _build_defaults() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for spec in CONFIG_SCHEMA:
        if spec.default is _NO_DEFAULT:
            continue
        if spec.flat_key == "acoustic_boundaries":
            out[spec.flat_key] = dict(spec.default)
        elif spec.flat_key == "figure_formats":
            out[spec.flat_key] = list(spec.default)
        else:
            out[spec.flat_key] = spec.default
    return out


SECTION_KEYS: dict[str, dict[str, str]] = _build_section_keys()
FLAT_KEYS: frozenset[str] = (
    frozenset({flat for section in SECTION_KEYS.values() for flat in section.values()})
    | PROVENANCE_KEYS
    | {"acoustic_boundaries", "solid_boundaries", "pore_boundaries", "pore_interfaces"}
)
DEFAULTS: dict[str, Any] = _build_defaults()
SCHEMA_BY_SECTION_KEY: dict[tuple[str, str], ConfigKeySpec] = {
    (s.section, s.key): s for s in CONFIG_SCHEMA
}
SCHEMA_BY_FLAT_KEY: dict[str, ConfigKeySpec] = {s.flat_key: s for s in CONFIG_SCHEMA}


def _suggest(key: str, candidates: set[str] | frozenset[str]) -> str:
    match = difflib.get_close_matches(key, sorted(candidates), n=1)
    return f" Did you mean '{match[0]}'?" if match else ""


# ---------------------------------------------------------------------------
# Schema-driven YAML Template & Markdown Docs Generators
# ---------------------------------------------------------------------------
def _yaml_scalar(value: Any) -> str:
    if isinstance(value, _RawYaml):
        return value.text
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != 0.0 and (abs(value) >= 1.0e5 or abs(value) < 1.0e-3):
            mant, exp = f"{value:.6e}".split("e")
            mant = mant.rstrip("0")
            if mant.endswith("."):
                mant += "0"
            return f"{mant}e{exp}"
        return repr(value)
    if isinstance(value, (list, tuple)):
        if all(not isinstance(x, (dict, list, tuple)) for x in value):
            return f"[{', '.join(_yaml_scalar(x) for x in value)}]"
        return yaml.safe_dump(list(value), default_flow_style=True).strip()
    if isinstance(value, str):
        if value in ("off", "on", "yes", "no", "true", "false", "null", "y", "n") or any(
            ch in value for ch in (":", "#", " ", "[", "]", "{", "}")
        ):
            return json.dumps(value)
        return value
    return yaml.safe_dump(value, default_flow_style=True).strip()


def _render_yaml_entry(key: str, value: Any, comment: str, *, commented: bool = False) -> list[str]:
    prefix = "  # " if commented else "  "
    if isinstance(value, dict):
        lines = [f"{prefix}{key}:"]
        for k2, v2 in value.items():
            sub_prefix = "  #   " if commented else "    "
            lines.append(f"{sub_prefix}{k2}: {_yaml_scalar(v2)}")
        return lines
    raw = f"{prefix}{key}: {_yaml_scalar(value)}"
    if comment:
        pad = max(2, 34 - len(raw))
        return [f"{raw}{' ' * pad}# {comment}"]
    return [raw]


def _render_template(*, variant: str) -> str:
    is_ref = variant == "reference"
    lines: list[str] = [
        "# ==============================================================================",
        "# WaveSimFEM: A differentiable, GPU-accelerated finite and spectral element",
        "# framework for coupled acoustic, viscoelastic, and poroelastic wave modeling",
        "# Generated from src/wavesimfem/config_schema.py via tools/gen_config_docs.py.",
        "# ==============================================================================",
    ]
    if is_ref:
        lines.extend(
            [
                "# Application: reference A0/S0 dispersion in a free 1 mm aluminium plate.",
                "# Usage: wavesim -c configs/template.yaml [--dry-run | --device cuda]",
                "# Conventions: SI units (m, s, Hz, Pa, kg/m^3); null selects documented defaults;",
                "# unknown keys are rejected immediately. See configs/README.md.",
            ]
        )
    lines.append("")

    by_section: dict[str, list[ConfigKeySpec]] = {}
    for spec in CONFIG_SCHEMA:
        by_section.setdefault(spec.section or spec.key, []).append(spec)

    for sec in SECTION_ORDER:
        specs = by_section.get(sec, [])
        if sec == "solid_boundaries":
            lines.append(
                "# Optional 3D layered or custom-mesh solid boundaries "
                "(free | fixed | roller_x | roller_y | roller_z | periodic):"
            )
            lines.append("# solid_boundaries: {top: free}")
            lines.append("")
            continue
        if sec == "acoustic_boundaries":
            lines.append(
                "acoustic_boundaries:  # Exterior fluid BCs: rigid | pressure_release | radiation | periodic"
            )
            for side, bc in _DEFAULT_ACOUSTIC_BCS:
                lines.append(f"  {side}: {bc}")
            lines.append("")
            continue
        if sec == "pore_boundaries":
            lines.append(
                "# Optional exterior poroelastic pore boundaries (sealed | open | radiation | periodic):"
            )
            lines.append("# pore_boundaries: {top: open, bottom: open}")
            lines.append("")
            continue
        if sec == "pore_interfaces":
            lines.append(
                "# Optional Deresiewicz-Skalak pore interfaces (open | sealed | {mode: imperfect, kappa_s: 1e-6}):"
            )
            lines.append("# pore_interfaces: open")
            lines.append("")
            continue

        lines.append(f"{sec}:")
        for spec in specs:
            mode = spec.reference_mode if is_ref else spec.starter_mode
            if mode == "omit":
                continue
            val = spec.reference_value if is_ref else spec.starter_value
            if val is _USE_DEFAULT:
                if spec.default is _NO_DEFAULT:
                    val = None
                elif spec.flat_key == "figure_formats":
                    val = list(spec.default)
                else:
                    val = spec.default
            lines.extend(
                _render_yaml_entry(spec.key, val, spec.description, commented=(mode == "commented"))
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_starter_template() -> str:
    """Render the starter YAML configuration written by ``wavesim --generate-config``."""
    return _render_template(variant="starter")


def render_reference_template() -> str:
    """Render the complete reference ``configs/template.yaml`` driven by :data:`CONFIG_SCHEMA`."""
    return _render_template(variant="reference")


def _fmt_default_md(spec: ConfigKeySpec) -> str:
    if spec.default is _NO_DEFAULT:
        return "*(required / block)*" if not spec.alias_of else f"*(alias of `{spec.alias_of}`)*"
    if spec.flat_key == "acoustic_boundaries":
        return "`{top, bottom, left, right: rigid}`"
    if spec.flat_key == "figure_formats":
        return "`[png, pdf, svg, eps]`"
    return f"`{_yaml_scalar(spec.default)}`"


def _fmt_applicability(spec: ConfigKeySpec) -> str:
    parts: list[str] = [
        "2D" if spec.dimensions == (2,) else ("3D" if spec.dimensions == (3,) else "2D/3D")
    ]
    if spec.mesh_modes == ("layered",):
        parts.append("layered")
    elif spec.mesh_modes == ("unstructured",):
        parts.append("unstructured")
    if spec.solver_types == ("explicit",):
        parts.append("explicit")
    elif spec.solver_types == ("implicit",):
        parts.append("implicit")
    if spec.deprecated:
        parts.append("deprecated")
    return ", ".join(parts)


def render_config_reference_md() -> str:
    """Render ``docs/config_reference.md`` directly from :data:`CONFIG_SCHEMA`."""
    lines: list[str] = [
        "# WaveSimFEM Configuration Reference",
        "",
        "<!-- Generated from src/wavesimfem/config_schema.py by tools/gen_config_docs.py. Do not edit by hand. -->",
        "",
        f"Total schema entries: **{len(CONFIG_SCHEMA)}** across **{len(SECTION_ORDER)}** top-level sections/blocks.",
        "",
        "Numeric inputs use SI units (`m`, `s`, `Hz`, `Pa`, `kg/m^3`, `Pa*s`). Unknown keys are",
        "rejected with closest-match suggestions. Provenance keys (`runtime`, `load_y`,",
        "`source_units`) are accepted on archive reload.",
        "",
    ]

    by_section: dict[str, list[ConfigKeySpec]] = {}
    for spec in CONFIG_SCHEMA:
        by_section.setdefault(spec.section or spec.key, []).append(spec)

    for sec in SECTION_ORDER:
        specs = by_section.get(sec, [])
        if not specs:
            continue
        lines.extend(
            [
                f"## `{sec}`",
                "",
                "| Key | Flat key | Type / Choices | Range | Default | Scope | Description |",
                "| :-- | :-- | :-- | :-- | :-- | :-- | :-- |",
            ]
        )
        for spec in specs:
            type_str = f"`{spec.value_type}`"
            if spec.choices:
                type_str = f"{type_str} ({', '.join(f'`{c}`' for c in spec.choices)})"
            rng = f"`{spec.value_range}`" if spec.value_range else "—"
            desc = spec.description.replace("|", "\\|")
            lines.append(
                f"| `{spec.key}` | `{spec.flat_key}` | {type_str} | {rng} | "
                f"{_fmt_default_md(spec)} | {_fmt_applicability(spec)} | {desc} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


TEMPLATE_CONFIG: str = render_starter_template()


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


# ---------------------------------------------------------------------------
# File I/O & Flattening
# ---------------------------------------------------------------------------
class _UniqueSafeLoader(yaml.SafeLoader):
    """Validate original mapping keys before SafeLoader expands YAML merges."""

    def construct_document(self, node: Any) -> Any:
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
        if key_node.tag == "tag:yaml.org,2002:value" and isinstance(key_node, yaml.ScalarNode):
            return self.construct_scalar(key_node)
        return self.construct_object(key_node, deep=True)

    def _validate_mapping_keys(self, node: yaml.MappingNode) -> None:
        seen: dict[Any, yaml.Mark] = {}
        merge_key = object()
        for key_node, _ in node.value:
            if not isinstance(key_node, yaml.ScalarNode):
                raise ValueError(f"Invalid mapping key at {key_node.start_mark}")
            key = (
                merge_key
                if key_node.tag == "tag:yaml.org,2002:merge"
                else self._mapping_key(key_node)
            )
            try:
                if key in seen:
                    label = "<<" if key is merge_key else key
                    raise ValueError(
                        f"Duplicate key {label!r} at {key_node.start_mark}; first defined at {seen[key]}"
                    )
                seen[key] = key_node.start_mark
            except TypeError as exc:
                raise ValueError(f"Invalid mapping key at {key_node.start_mark}") from exc

    def flatten_mapping(self, node: yaml.MappingNode) -> None:
        """Expand YAML 1.1 merge keys with strict first-wins precedence and key deduplication."""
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


def _sanitize(item: Any, *, strip_private: bool = True) -> Any:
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
        return {
            k: _sanitize(v, strip_private=False)
            for k, v in item.items()
            if not (strip_private and str(k).startswith("_"))
        }
    if isinstance(item, (list, tuple)):
        return [_sanitize(v, strip_private=False) for v in item]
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


def flatten_config(cfg_in: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a sectioned configuration into a flat parameter mapping."""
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
            flat[key] = value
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
# Typed Option Validators & Normalizers
# ---------------------------------------------------------------------------
def _float(cfg: dict[str, Any], key: str, *, positive: bool = False, nonneg: bool = False) -> float:
    value = cfg[key]
    if isinstance(value, (bool, np.bool_)):
        raise ConfigError(f"'{key}' must be a number, got a boolean")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ConfigError(f"'{key}' must be a number, got {value!r}") from None
    if not np.isfinite(out):
        raise ConfigError(f"'{key}' must be finite, got {value!r}")
    if positive and out <= 0:
        raise ConfigError(f"'{key}' must be positive, got {out}")
    if nonneg and out < 0:
        raise ConfigError(f"'{key}' must be nonnegative, got {out}")
    cfg[key] = out
    return out


def _check_int_value(
    value: Any,
    label: str,
    minimum: int,
    *,
    maximum: int = _MAX_CONFIG_INT,
) -> int:
    """Validate an integer scalar in ``[minimum, maximum]`` without ``np.isfinite`` overflow."""
    if isinstance(value, (bool, np.bool_)):
        raise ConfigError(f"{label} must be an integer >= {minimum}, got {value!r}")
    if isinstance(value, (int, np.integer)):
        iv = int(value)
    elif isinstance(value, (float, np.floating)):
        fv = float(value)
        if not math.isfinite(fv) or not fv.is_integer():
            raise ConfigError(f"{label} must be an integer >= {minimum}, got {value!r}")
        if fv < minimum or fv > maximum:
            raise ConfigError(
                f"{label} must be an integer in [{minimum}, {maximum}], got {value!r}"
            )
        iv = int(fv)
    else:
        raise ConfigError(f"{label} must be an integer >= {minimum}, got {value!r}")
    if iv < minimum or iv > maximum:
        raise ConfigError(f"{label} must be an integer in [{minimum}, {maximum}], got {value!r}")
    return iv


def _check_excitation_sigma(width: float) -> None:
    """Reject ``excitation_width`` values whose Gaussian variance underflows or overflows."""
    sigma = width / 3.0
    sigma2 = sigma * sigma
    if not np.isfinite(sigma2) or sigma2 <= 0.0 or not np.isfinite(1.0 / sigma2):
        raise ConfigError(
            f"'excitation.excitation_width' ({width:g} m) causes Gaussian variance underflow/overflow"
        )


def _auto_sensor_count(span: float, pitch: float) -> int:
    """Compute automatic sensor count along ``span`` at spacing ``pitch``, guarding overflow."""
    if span <= 0.0:
        return 0
    ratio = (span / pitch) * (1.0 + 1e-9)
    if not np.isfinite(ratio):
        raise ConfigError(
            "Automatic sensor count overflowed (sensing_length / sensor_pitch is non-finite)"
        )
    return int(np.floor(ratio)) + 1


def _int(cfg: dict[str, Any], key: str, minimum: int) -> int:
    iv = _check_int_value(cfg[key], f"'{key}'", minimum)
    cfg[key] = iv
    return iv


def _bool(cfg: dict[str, Any], key: str) -> bool:
    value = cfg[key]
    if not isinstance(value, (bool, np.bool_)):
        raise ConfigError(f"'{key}' must be true or false, got {value!r}")
    cfg[key] = bool(value)
    return bool(value)


def _resolve_dispersion_limits(cfg: dict[str, Any]) -> None:
    """Convert legacy keys and unit strings to SI (Hz, rad/m); ``None`` stays automatic."""
    for legacy, (key, factor) in LEGACY_DISPERSION_KEYS.items():
        value = cfg.pop(legacy, None)
        if value is None:
            continue
        if cfg.get(key) is not None:
            name = DISPERSION_KEYS[key][1]
            raise ConfigError(f"Specify only one of '{name}' and the legacy '{legacy}'")
        scaled = _float({legacy: value}, legacy) * factor
        if not np.isfinite(scaled):
            raise ConfigError(f"'{legacy}' scaled value must be finite, got {value!r}")
        cfg[key] = scaled
    for key, (kind, name) in DISPERSION_KEYS.items():
        if cfg.get(key) is None:
            continue
        try:
            value = parse_quantity(cfg[key], kind)  # type: ignore[arg-type]
        except ValueError as exc:
            raise ConfigError(f"'{name}': {exc}") from None
        if not np.isfinite(value) or value < 0:
            raise ConfigError(f"'{name}' must be finite and nonnegative, got {cfg[key]!r}")
        if key in ("disp_f_max", "disp_k_max") and value <= 0:
            raise ConfigError(f"'{name}' must be positive, got {cfg[key]!r}")
        cfg[key] = value
    for low, high in (("disp_f_min", "disp_f_max"), ("disp_k_min", "disp_k_max")):
        lo, hi = cfg.get(low), cfg.get(high)
        if lo is not None and hi is not None and not lo < hi:
            raise ConfigError(
                f"Require {DISPERSION_KEYS[low][1]} < {DISPERSION_KEYS[high][1]}, got {lo:g} and {hi:g}"
            )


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
    formats = [str(f).strip().lower().lstrip(".") for f in formats]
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
                except (TypeError, ValueError, OverflowError):
                    raise ConfigError(
                        f"'output.vtk_slices.{axis}' entries must be finite numbers"
                    ) from None
                if not np.isfinite(pf):
                    raise ValueError(f"'output.vtk_slices.{axis}' entries must be finite numbers")
                vals.append(pf)
            cleaned_slices[axis] = vals
        cfg["vtk_slices"] = cleaned_slices
    _resolve_dispersion_limits(cfg)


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
    if not (np.isfinite(max_freq) and np.isfinite(min_freq)) or min_freq >= max_freq:
        raise ConfigError("min_frequency must be finite and less than max_frequency")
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
        raise ConfigError(
            f"solver.subcycling must be 'off', 'auto', or integer >= 2, got {value!r}"
        )
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("off", "false", "none"):
            return "off"
        if text == "auto":
            return "auto"
        try:
            n = int(text)
        except ValueError:
            raise ConfigError(
                f"solver.subcycling must be 'off', 'auto', or integer >= 2, got {value!r}"
            ) from None
        if n < 2 or n > _MAX_CONFIG_INT:
            raise ConfigError(
                f"solver.subcycling integer ratio must be in [2, {_MAX_CONFIG_INT}], got {n}"
            )
        return n
    if isinstance(value, (int, np.integer)):
        n = int(value)
        if n < 2 or n > _MAX_CONFIG_INT:
            raise ConfigError(
                f"solver.subcycling integer ratio must be in [2, {_MAX_CONFIG_INT}], got {n}"
            )
        return n
    raise ConfigError(f"solver.subcycling must be 'off', 'auto', or integer >= 2, got {value!r}")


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
                with contextlib.suppress(ValueError):
                    px, pz = int(parts[0]), int(parts[1])
                    if 1 <= px <= _MAX_CONFIG_INT and 1 <= pz <= _MAX_CONFIG_INT:
                        return [px, pz]
        raise ConfigError(
            f"solver.mpi_grid must be 'auto', 'PXxPZ', or [px, pz] of integers >= 1, got {value!r}"
        )
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return [_check_int_value(v, "solver.mpi_grid", 1) for v in value]
    raise ConfigError(f"solver.mpi_grid must be 'auto' or [px, pz] of integers >= 1, got {value!r}")


_SOURCE_UNITS: dict[str, str] = {
    "traction": "Pa",
    "body_force": "N/m",
    "acoustic_pressure": "Pa",
    "acoustic_normal_acceleration": "m/s^2",
    "acoustic_volume": "s^-2",
    "pore_pressure": "Pa",
    "pore_flux": "m/s",
    "pore_volume": "1/s",
}


def _source_units_map(dim: int) -> dict[str, str]:
    units = dict(_SOURCE_UNITS)
    if int(dim) == 3:
        units["body_force"] = "N"
    return units


def source_amplitude_units(cfg: Mapping[str, Any]) -> str:
    """Return physical SI units of the configured source amplitude parameter."""
    dim = int(cfg.get("dimension", 2))
    kind = str(cfg.get("source_kind", "traction")).strip().lower()
    mesh_src = str(cfg.get("mesh_source", "layered")).strip().lower().replace("-", "_")
    profile = str(cfg.get("spatial_profile", "gaussian")).strip().lower()
    if (
        kind == "acoustic_volume"
        and (mesh_src != "layered" or dim == 3)
        and profile == "gaussian"
        and cfg.get("excitation_width") is not None
    ):
        return f"m^{dim}/s^2"
    return str(cfg.get("source_units") or _source_units_map(dim).get(kind, "Pa"))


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


def _validate_layered_pressure_source(
    cfg: Mapping[str, Any],
    summary: Mapping[str, Any],
    eligible: Sequence[Mapping[str, Any]],
    *,
    kind: str,
    source_face: str,
    source_y: float,
    tol: float,
    dim: int,
    boundaries: Mapping[str, str],
    required_bc: str,
    dirichlet_bc: str,
    dirichlet_kind: str,
    bc_error_dirichlet: str,
    bc_error_flux: str,
    intersect_error: str,
) -> None:
    """Validate 3D lateral source_y and boundary-condition conflicts for fluid/pore face sources."""
    if (
        dim == 3
        and source_face in ("left", "right", "back", "front")
        and cfg.get("source_y") is not None
    ):
        y_lo = min(float(r["y_bot"]) for r in eligible)
        y_hi = max(float(r["y_top"]) for r in eligible)
        if not (y_lo - tol <= source_y <= y_hi + tol):
            raise ValueError(
                f"source_y={source_y:g} m lies outside eligible lateral region range "
                f"[{y_lo:g}, {y_hi:g}] m"
            )
    if boundaries.get(source_face, required_bc) != required_bc:
        raise ValueError(bc_error_dirichlet if kind == dirichlet_kind else bc_error_flux)
    if kind == dirichlet_kind:
        if source_face in ("top", "bottom"):
            adj_sides: tuple[str, ...] = (
                ("left", "right", "back", "front") if dim == 3 else ("left", "right")
            )
            intersects = any(boundaries.get(adj, required_bc) == dirichlet_bc for adj in adj_sides)
        else:
            horiz_adj: tuple[str, ...] = (
                ("back", "front") if source_face in ("left", "right") else ("left", "right")
            )
            intersects = (
                dim == 3
                and any(boundaries.get(adj, required_bc) == dirichlet_bc for adj in horiz_adj)
            ) or any(
                boundaries.get(adj, required_bc) == dirichlet_bc
                and any(
                    float(r["y_bot"]) - tol <= float(adj_y) <= float(r["y_top"]) + tol
                    for r in eligible
                )
                for adj, adj_y in (
                    ("bottom", float(summary["y_min"])),
                    ("top", float(summary["y_max"])),
                )
            )
        if intersects:
            raise ValueError(intersect_error)


def _validate_3d_periodic_boundaries(
    cfg: Mapping[str, Any],
    summary: Mapping[str, Any],
    resolved_fluid: Mapping[str, str],
    resolved_solid: Mapping[str, str],
    resolved_pore: Mapping[str, str],
) -> tuple[bool, bool]:
    """Validate 3D layered periodic BCs across active solid/acoustic/poroelastic phases."""
    has_solid = any(not r.get("is_acoustic", False) for r in summary["all_regions"])
    has_acoustic = bool(summary["has_acoustic"])
    has_poro = bool(summary.get("has_poroelastic", False))
    for side in ("top", "bottom", "left", "right", "back", "front"):
        if not has_acoustic and resolved_fluid[side] == "periodic":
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
        if (
            resolved_fluid[side] == "periodic"
            or resolved_solid[side] == "periodic"
            or (has_poro and resolved_pore.get(side) == "periodic")
        ):
            raise ValueError(
                f"Periodic boundary condition is not allowed on vertical face '{side}'; "
                "only left/right (x) and back/front (z) may be periodic"
            )
    periodic_x = False
    periodic_z = False
    for axis, pair, n_key, abs_key in (
        ("x", ("left", "right"), "nx", "absorb_length"),
        ("z", ("back", "front"), "nz", "absorb_width"),
    ):
        s0, s1 = pair
        active_vals: list[str] = []
        if has_acoustic:
            active_vals.extend([resolved_fluid[s0], resolved_fluid[s1]])
        if has_solid:
            active_vals.extend([resolved_solid[s0], resolved_solid[s1]])
        if has_poro:
            active_vals.extend([resolved_pore.get(s0, "sealed"), resolved_pore.get(s1, "sealed")])
        if any(v == "periodic" for v in active_vals):
            if not all(v == "periodic" for v in active_vals):
                raise ValueError(
                    f"Periodic {axis}-axis requires both '{s0}' and '{s1}' to be 'periodic' "
                    "across all active solid/acoustic/poroelastic phases"
                )
            if float(cfg[abs_key]) != 0.0:
                raise ValueError(
                    f"Periodic {axis}-axis requires geometry.{abs_key} == 0 (got {cfg[abs_key]:g})"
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
    return periodic_x, periodic_z
