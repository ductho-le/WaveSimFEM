"""Cross-engine parity matrix generator and configuration builders.

Generates ~600 compact, deterministic test configurations spanning:
  - 2D structured layered (pairwise over all valid combos + multi-layer + FP32 + RKL2)
  - 3D structured layered (pairwise over all valid combos + exhaustive high-risk slices
    for multi-layer sensors, lateral pistons, and periodic boundaries + FP32 + RKL2)
  - 3D unstructured / curved hexahedral meshes (warped multi-layer pure-NumPy hexes +
    Gmsh curved cavity / sphere-in-fluid across Q1-Q4, source_region, lateral pistons,
    multi-layer sensors, FP64/FP32, RK4/RKL2)
  - Cross-engine rejection parity (invalid configs rejected with identical error classes)
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.constitutive_3d import matrix_to_voigt21, rotate_voigt_3d, rotation_matrix_y
from wavesimfem.matrix_free.unstructured_hex3d import (
    HEX_TENSOR_TO_GMSH,
    QUAD_TENSOR_TO_GMSH,
)
from wavesimfem.meshing import MeshQualityReport, UnstructuredMesh

# ---------------------------------------------------------------------------
# Generic deterministic all-pairs (pairwise) covering-array generator
# ---------------------------------------------------------------------------


def generate_pairwise_combinations(
    factors: Sequence[tuple[str, Sequence[Any]]],
    is_valid: Callable[[dict[str, Any]], bool],
) -> list[dict[str, Any]]:
    """Return a deterministic minimal-ish covering array covering 100% of achievable pairs.

    Enumerates all valid Cartesian combinations of ``factors`` and greedily picks
    rows covering the largest number of uncovered factor-value pairs (ties broken
    deterministically by lexicographic order).
    """
    names = [name for name, _ in factors]
    domains = [list(vals) for _, vals in factors]
    n_f = len(names)

    valid_rows: list[tuple[Any, ...]] = []
    for tup in itertools.product(*domains):
        combo = dict(zip(names, tup, strict=True))
        if is_valid(combo):
            valid_rows.append(tup)

    if not valid_rows:
        return []

    # Collect all achievable pairs across valid combinations
    pair_indices = [(i, j) for i in range(n_f) for j in range(i + 1, n_f)]
    uncovered: set[tuple[int, Any, int, Any]] = set()
    row_pairs: list[list[tuple[int, Any, int, Any]]] = []
    for tup in valid_rows:
        ps = [(i, tup[i], j, tup[j]) for i, j in pair_indices]
        row_pairs.append(ps)
        uncovered.update(ps)

    selected: list[dict[str, Any]] = []
    used_idx: set[int] = set()
    while uncovered:
        best_idx = -1
        best_gain = -1
        for idx, ps in enumerate(row_pairs):
            if idx in used_idx:
                continue
            gain = sum(1 for p in ps if p in uncovered)
            if gain > best_gain:
                best_gain = gain
                best_idx = idx
        if best_idx < 0 or best_gain <= 0:
            break
        used_idx.add(best_idx)
        selected.append(dict(zip(names, valid_rows[best_idx], strict=True)))
        uncovered.difference_update(row_pairs[best_idx])

    return selected


# ---------------------------------------------------------------------------
# Material library (small, physically realistic, deterministic)
# ---------------------------------------------------------------------------


def _al_layer(
    thickness: float, *, name: str = "Al", visco: bool = False, dim: int = 2
) -> dict[str, Any]:
    if not visco:
        return {
            "name": name,
            "thickness": thickness,
            "material_model": "isotropic",
            "rho": 2700.0,
            "E": 70.0e9,
            "nu": 0.33,
        }
    if dim == 3:
        from wavesimfem.constitutive_3d import isotropic_voigt_3d

        c6 = isotropic_voigt_3d(70.0e9, 0.33)
        return {
            "name": name,
            "thickness": thickness,
            "material_model": "viscoelastic",
            "rho": 2700.0,
            "C": matrix_to_voigt21(c6).tolist(),
            "Cv": matrix_to_voigt21(3.0e-10 * c6).tolist(),
        }
    return {
        "name": name,
        "thickness": thickness,
        "material_model": "viscoelastic",
        "rho": 2700.0,
        "C": [1.036e11, 5.10e10, 0.0, 1.036e11, 0.0, 2.63e10],
        "Cv": [1.0e2, 4.0e1, 0.0, 1.0e2, 0.0, 2.5e1],
    }


def _steel_layer(thickness: float, *, name: str = "Steel") -> dict[str, Any]:
    return {
        "name": name,
        "thickness": thickness,
        "material_model": "isotropic",
        "rho": 7800.0,
        "E": 200.0e9,
        "nu": 0.29,
    }


def _aniso_3d_layer(
    thickness: float, *, name: str = "Aniso", visco: bool = False, mirror_sym: bool = False
) -> dict[str, Any]:
    c_ortho = np.zeros((6, 6), dtype=np.float64)
    c_ortho[0, 0] = 120.0e9
    c_ortho[1, 1] = 28.0e9
    c_ortho[2, 2] = 32.0e9
    c_ortho[0, 1] = c_ortho[1, 0] = 9.0e9
    c_ortho[0, 2] = c_ortho[2, 0] = 8.5e9
    c_ortho[1, 2] = c_ortho[2, 1] = 8.0e9
    c_ortho[3, 3] = 7.0e9
    c_ortho[4, 4] = 9.5e9
    c_ortho[5, 5] = 8.5e9
    c_mat = c_ortho if mirror_sym else rotate_voigt_3d(c_ortho, rotation_matrix_y(20.0))
    layer: dict[str, Any] = {
        "name": name,
        "thickness": thickness,
        "material_model": "viscoelastic" if visco else "anisotropic",
        "rho": 2200.0,
        "C": matrix_to_voigt21(c_mat).tolist(),
    }
    if visco:
        layer["Cv"] = matrix_to_voigt21(3.0e-10 * c_mat).tolist()
    return layer


def _fluid_layer(
    thickness: float, *, name: str = "Water", rho: float = 1000.0, c: float = 1480.0
) -> dict[str, Any]:
    return {
        "name": name,
        "thickness": thickness,
        "material_model": "fluid",
        "fluid_formulation": "acoustic",
        "rho": rho,
        "c": c,
    }


# ---------------------------------------------------------------------------
# Case specifications
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StructuredParityCase:
    """One deterministic structured 2D or 3D cross-engine parity configuration."""

    case_id: str
    dim: int  # 2 | 3
    layering: str  # solid | fluid | coupled | multi_solid_fluid | multi_fluid_solid_fluid
    source_kind: (
        str  # traction | acoustic_pressure | acoustic_normal_acceleration | acoustic_volume
    )
    face: str  # top | bottom | left | right | back | front | interface | volume
    spatial_profile: str  # gaussian | piston | line_z | uniform
    observable: str  # displacement | velocity | pressure | particle_velocity
    bc_set: str  # free | fixed | roller | periodic_x | periodic_z | periodic_xz | radiation
    degree: int  # 1..5
    quadrature: str = "auto"  # auto | exact | gll
    precision: str = "double"  # double | single
    integrator: str = "rk4"  # rk4 | rkl2_split | central_diff
    step_bound: str = "gershgorin"  # gershgorin | certified
    subcycling: str | int = "off"  # off | auto | int >= 2
    source_type: str = "tone_burst"  # tone_burst | ricker
    source_orientation: str = "global"  # global | normal | inward_normal
    source_region: str | None = None
    multi_layer_sensors: bool = False
    sensor_region: str | None = None
    anisotropic: bool = False
    check_implicit: bool = False
    check_uhex_flat: bool = False
    is_ci: bool = False
    is_slow: bool = False
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class HexParityCase:
    """One deterministic unstructured / curved 3D hex cross-engine parity configuration."""

    case_id: str
    mesh_kind: str  # warped_solid | warped_fluid | warped_coupled | warped_multi_solid | warped_multi_fluid | gmsh_cavity | gmsh_sphere
    source_kind: str  # traction | body_force | acoustic_pressure | acoustic_normal_acceleration | acoustic_volume
    face: str  # top | bottom | left | right | back | front | outer | volume
    spatial_profile: str  # gaussian | piston | uniform
    observable: str  # displacement | velocity | pressure | particle_velocity
    bc_set: str  # free | fixed | roller | radiation | sponge
    degree: int  # 1..4
    precision: str = "double"
    integrator: str = "rk4"
    source_region: str | None = None
    sensor_region: str | None = None
    multi_layer_sensors: bool = False
    anisotropic: bool = False
    check_implicit: bool = False
    is_ci: bool = False
    is_slow: bool = False
    tags: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Layer stack metadata helpers
# ---------------------------------------------------------------------------


def _layer_stack_meta(layering: str) -> dict[str, Any]:
    """Return structural metadata (solid/fluid names, face phases, y-intervals) for a layering."""
    if layering == "solid":
        return {
            "has_solid": True,
            "has_fluid": False,
            "top_phase": "solid",
            "bot_phase": "solid",
            "has_interface": False,
            "interface_y": None,
            "solid_names": ("Al",),
            "fluid_names": (),
            "y_ranges": {"Al": (0.0, 2.0e-3)},
            "height": 2.0e-3,
            "ny": [1],
        }
    if layering == "fluid":
        return {
            "has_solid": False,
            "has_fluid": True,
            "top_phase": "fluid",
            "bot_phase": "fluid",
            "has_interface": False,
            "interface_y": None,
            "solid_names": (),
            "fluid_names": ("Water",),
            "y_ranges": {"Water": (0.0, 2.0e-3)},
            "height": 2.0e-3,
            "ny": [1],
        }
    if layering == "coupled":
        return {
            "has_solid": True,
            "has_fluid": True,
            "top_phase": "fluid",
            "bot_phase": "solid",
            "has_interface": True,
            "interface_y": 1.2e-3,
            "solid_names": ("Al",),
            "fluid_names": ("Water",),
            "y_ranges": {"Al": (0.0, 1.2e-3), "Water": (1.2e-3, 2.4e-3)},
            "height": 2.4e-3,
            "ny": [1, 1],
        }
    if layering == "multi_solid_fluid":
        return {
            "has_solid": True,
            "has_fluid": True,
            "top_phase": "fluid",
            "bot_phase": "solid",
            "has_interface": True,
            "interface_y": 2.4e-3,  # Steel/Water interface
            "solid_names": ("Al", "Steel"),
            "fluid_names": ("Water",),
            "y_ranges": {
                "Al": (0.0, 1.2e-3),
                "Steel": (1.2e-3, 2.4e-3),
                "Water": (2.4e-3, 3.6e-3),
            },
            "height": 3.6e-3,
            "ny": [1, 1, 1],
        }
    if layering == "multi_fluid_solid_fluid":
        return {
            "has_solid": True,
            "has_fluid": True,
            "top_phase": "fluid",
            "bot_phase": "fluid",
            "has_interface": True,
            "interface_y": 2.4e-3,  # Al/OilTop interface
            "solid_names": ("Al",),
            "fluid_names": ("WaterBot", "OilTop"),
            "y_ranges": {
                "WaterBot": (0.0, 1.2e-3),
                "Al": (1.2e-3, 2.4e-3),
                "OilTop": (2.4e-3, 3.6e-3),
            },
            "height": 3.6e-3,
            "ny": [1, 1, 1],
        }
    raise ValueError(f"Unknown layering {layering!r}")


# ---------------------------------------------------------------------------
# Validity predicates for pairwise reduction
# ---------------------------------------------------------------------------


def is_valid_2d_combo(c: Mapping[str, Any]) -> bool:
    meta = _layer_stack_meta(c["layering"])
    sk = c["source_kind"]
    face = c["face"]
    obs = c["observable"]
    bc = c["bc_set"]

    # Observable vs phase
    if obs in ("displacement", "velocity") and not meta["has_solid"]:
        return False
    if obs in ("pressure", "particle_velocity") and not meta["has_fluid"]:
        return False

    # Source kind vs phase & face
    if sk == "acoustic_volume":
        if not meta["has_fluid"] or face != "volume":
            return False
    else:
        if face == "volume":
            return False
        if sk == "traction":
            if not meta["has_solid"]:
                return False
            if face == "top" and meta["top_phase"] != "solid":
                return False
            if face == "bottom" and meta["bot_phase"] != "solid":
                return False
            if face == "interface" and not meta["has_interface"]:
                return False
        else:
            # acoustic_pressure or acoustic_normal_acceleration
            if not meta["has_fluid"] or face == "interface":
                return False
            if face == "top" and meta["top_phase"] != "fluid":
                return False
            if face == "bottom" and meta["bot_phase"] != "fluid":
                return False

    # BC compatibility in 2D: fixed means pressure_release on a non-conflicting fluid face;
    # radiation means radiation on fluid faces. Only meaningful when fluid exists.
    return not (bc in ("fixed", "radiation") and not meta["has_fluid"])


def is_valid_3d_combo(c: Mapping[str, Any]) -> bool:
    meta = _layer_stack_meta(c["layering"])
    sk = c["source_kind"]
    face = c["face"]
    prof = c["spatial_profile"]
    obs = c["observable"]
    bc = c["bc_set"]

    # Observable vs phase
    if obs in ("displacement", "velocity") and not meta["has_solid"]:
        return False
    if obs in ("pressure", "particle_velocity") and not meta["has_fluid"]:
        return False

    # Source kind vs phase & face & profile
    if sk == "acoustic_volume":
        if not meta["has_fluid"] or face != "volume" or prof == "piston":
            return False
    else:
        if face == "volume":
            return False
        if sk == "traction":
            if not meta["has_solid"]:
                return False
            if face == "top" and meta["top_phase"] != "solid":
                return False
            if face == "bottom" and meta["bot_phase"] != "solid":
                return False
            if face == "interface" and not meta["has_interface"]:
                return False
        else:
            if not meta["has_fluid"] or face == "interface":
                return False
            if face == "top" and meta["top_phase"] != "fluid":
                return False
            if face == "bottom" and meta["bot_phase"] != "fluid":
                return False

    # Periodic axes cannot host exterior boundary sources on their periodic faces
    if bc in ("periodic_x", "periodic_xz") and face in ("left", "right"):
        return False
    if bc in ("periodic_z", "periodic_xz") and face in ("back", "front"):
        return False

    # BC vs phase applicability
    if bc == "roller" and not meta["has_solid"]:
        return False
    if bc == "radiation" and not meta["has_fluid"]:
        return False
    # Exclude physically degenerate zero-gradient state: spatially uniform volume source in
    # a pure fluid with rigid/periodic boundaries produces spatially constant p(t) => grad(p) === 0.
    return not (
        c["layering"] == "fluid"
        and sk == "acoustic_volume"
        and prof == "uniform"
        and obs == "particle_velocity"
        and bc in ("free", "periodic_x", "periodic_z", "periodic_xz")
    )


def is_valid_hex_combo(c: Mapping[str, Any]) -> bool:
    mk = c["mesh_kind"]
    sk = c["source_kind"]
    face = c["face"]
    prof = c["spatial_profile"]
    obs = c["observable"]
    bc = c["bc_set"]

    is_sphere = mk == "gmsh_sphere"
    has_solid = mk not in ("warped_fluid", "warped_multi_fluid")
    has_fluid = mk not in ("warped_solid", "warped_multi_solid")

    if obs in ("displacement", "velocity") and not has_solid:
        return False
    if obs in ("pressure", "particle_velocity") and not has_fluid:
        return False

    if sk in ("body_force", "acoustic_volume"):
        if face != "volume":
            return False
        if sk == "body_force" and not has_solid:
            return False
        if sk == "acoustic_volume" and not has_fluid:
            return False
        if prof == "piston":
            return False
    else:
        if face == "volume":
            return False
        if is_sphere:
            if face != "outer":
                return False
            if sk == "traction":
                return False  # outer surface of sphere-in-fluid touches fluid only
        else:
            if face == "outer":
                return False
            if sk == "traction":
                if not has_solid:
                    return False
                if face == "top" and mk in ("warped_coupled", "gmsh_cavity", "warped_multi_fluid"):
                    return False
                if face == "bottom" and mk == "warped_multi_fluid":
                    return False
            else:
                if not has_fluid:
                    return False
                if face == "bottom" and mk in ("warped_coupled", "gmsh_cavity"):
                    return False

    if bc == "roller" and not has_solid:
        return False
    if bc == "radiation" and not has_fluid:
        return False
    if is_sphere and bc in ("fixed", "roller"):
        return False
    return not (
        is_sphere
        and bc == "radiation"
        and sk in ("acoustic_pressure", "acoustic_normal_acceleration")
    )


# ---------------------------------------------------------------------------
# Structured 2D & 3D Config Builder
# ---------------------------------------------------------------------------


def build_structured_config(
    case: StructuredParityCase,
    *,
    dt: float | None = None,
    duration: float | None = None,
    sample_rate: float | None = None,
    solver_type: str = "explicit",
) -> dict[str, Any]:
    """Build a resolved WaveSimFEM config dict for a :class:`StructuredParityCase`."""
    meta = _layer_stack_meta(case.layering)
    dim = case.dim
    visco = case.integrator == "rkl2_split" or (case.anisotropic and case.layering != "fluid")
    mirror_sym = case.bc_set == "roller"

    # Build layers list
    if case.layering == "solid":
        if dim == 3 and case.anisotropic:
            layers = [_aniso_3d_layer(2.0e-3, name="Al", visco=visco, mirror_sym=mirror_sym)]
        else:
            layers = [_al_layer(2.0e-3, name="Al", visco=visco, dim=dim)]
    elif case.layering == "fluid":
        layers = [_fluid_layer(2.0e-3, name="Water", rho=1000.0, c=1480.0)]
    elif case.layering == "coupled":
        s_lyr = (
            _aniso_3d_layer(1.2e-3, name="Al", visco=visco, mirror_sym=mirror_sym)
            if (dim == 3 and case.anisotropic)
            else _al_layer(1.2e-3, name="Al", visco=visco, dim=dim)
        )
        layers = [s_lyr, _fluid_layer(1.2e-3, name="Water", rho=1000.0, c=1480.0)]
    elif case.layering == "multi_solid_fluid":
        s0 = (
            _aniso_3d_layer(1.2e-3, name="Al", visco=visco, mirror_sym=mirror_sym)
            if (dim == 3 and case.anisotropic)
            else _al_layer(1.2e-3, name="Al", visco=visco, dim=dim)
        )
        layers = [
            s0,
            _steel_layer(1.2e-3, name="Steel"),
            _fluid_layer(1.2e-3, name="Water", rho=1000.0, c=1480.0),
        ]
    elif case.layering == "multi_fluid_solid_fluid":
        s_mid = (
            _aniso_3d_layer(1.2e-3, name="Al", visco=visco, mirror_sym=mirror_sym)
            if (dim == 3 and case.anisotropic)
            else _al_layer(1.2e-3, name="Al", visco=visco, dim=dim)
        )
        layers = [
            _fluid_layer(1.2e-3, name="WaterBot", rho=1000.0, c=1480.0),
            s_mid,
            _fluid_layer(1.2e-3, name="OilTop", rho=850.0, c=1350.0),
        ]
    else:
        raise ValueError(f"Unknown layering {case.layering!r}")

    # Domain geometry: tiny & clean so every explicit case runs in < 0.25 s
    periodic_x = case.bc_set in ("periodic_x", "periodic_xz")
    periodic_z = case.bc_set in ("periodic_z", "periodic_xz")
    use_sponge = case.bc_set == "radiation" or case.integrator == "rkl2_split"
    if dim == 2:
        # 2D pure solid requires absorb_length > 0; keep alpha=beta=0 unless sponge requested
        sens_x = 6.0e-3
        abs_x = 1.5e-3 if use_sponge else (0.5e-3 if not meta["has_fluid"] else 0.0)
        L_x = sens_x + 2.0 * abs_x
        W_z = 0.0
        nx = 6
        nz = 0
    else:
        sens_x = 6.0e-3
        abs_x = 0.0 if (periodic_x or not use_sponge) else 1.5e-3
        sens_z = 6.0e-3
        abs_z = 0.0 if (periodic_z or not use_sponge) else 1.5e-3
        L_x = sens_x + 2.0 * abs_x
        W_z = sens_z + 2.0 * abs_z
        # nx=6, nz=2: even on both axes (valid for periodic) and divisible by 1x1, 2x2, 3x2 MPI!
        nx = 6
        nz = 2

    alpha_sp = 5.0e5 if use_sponge else 0.0
    beta_sp = 2.0e-9 if use_sponge else 0.0

    # Boundary conditions (carefully avoiding source/BC conflicts)
    sides = (
        ("top", "bottom", "left", "right", "back", "front")
        if dim == 3
        else ("top", "bottom", "left", "right")
    )
    abcs: dict[str, str] = {s: "rigid" for s in sides}
    sbcs: dict[str, str] = {s: "free" for s in sides}

    opp_face = {
        "top": "bottom",
        "bottom": "top",
        "left": "right",
        "right": "left",
        "back": "front",
        "front": "back",
    }

    if meta["has_fluid"]:
        if case.bc_set == "fixed":
            # Put pressure_release on the face OPPOSITE the source so acoustic_pressure never intersects it
            pr_face = opp_face.get(case.face, "right")
            if case.source_kind == "acoustic_pressure" and case.face in ("top", "bottom"):
                # Opposite vertical face is disjoint from top/bottom
                abcs[pr_face] = "pressure_release"
            elif case.source_kind == "acoustic_pressure" and case.face in (
                "left",
                "right",
                "back",
                "front",
            ):
                abcs[pr_face] = "pressure_release"
            else:
                abcs[pr_face] = "pressure_release"
        elif case.bc_set == "radiation":
            for s in sides:
                if s != case.face:
                    abcs[s] = "radiation"
        if periodic_x:
            abcs["left"] = "periodic"
            abcs["right"] = "periodic"
        if periodic_z:
            abcs["back"] = "periodic"
            abcs["front"] = "periodic"

    if dim == 3 and meta["has_solid"]:
        if case.bc_set == "fixed":
            fix_face = opp_face.get(case.face, "bottom")
            # Make sure fixed face actually touches a solid region
            if fix_face == "top" and meta["top_phase"] != "solid":
                fix_face = "right" if case.face != "right" else "left"
            if fix_face == "bottom" and meta["bot_phase"] != "solid":
                fix_face = "right" if case.face != "right" else "left"
            sbcs[fix_face] = "fixed"
        elif case.bc_set == "roller":
            # Put roller_z on back/front (unless source is there) and roller_x on right (unless source is there)
            if case.face != "back":
                sbcs["back"] = "roller_z"
            if case.face != "right":
                sbcs["right"] = "roller_x"
            if case.face in ("back", "right") and case.face != "front":
                sbcs["front"] = "roller_z"
        if periodic_x:
            sbcs["left"] = "periodic"
            sbcs["right"] = "periodic"
        if periodic_z:
            sbcs["back"] = "periodic"
            sbcs["front"] = "periodic"

    # Excitation setup
    # Scale f_center mildly with degree so tone_burst produces strong non-zero signal within 8-12 steps
    f_center = 1.0e6 * max(1, case.degree)
    exc_width = (
        0.9e-3 if (periodic_x or periodic_z) else 1.4e-3
    )  # >= 10*sigma clearance to periodic seams
    source_x = 0.0 if case.face == "left" else (L_x if case.face == "right" else 0.5 * L_x)
    source_z = 0.0 if case.face == "back" else (W_z if case.face == "front" else 0.5 * W_z)

    exc: dict[str, Any] = {
        "source_type": case.source_type,
        "f_center": f_center,
        "source_kind": case.source_kind,
        "excitation_width": exc_width,
        "source_x": source_x,
    }
    if case.source_type == "tone_burst":
        exc["n_cycles"] = 2
    if dim == 3:
        exc["source_z"] = source_z
        exc["spatial_profile"] = case.spatial_profile
        if case.spatial_profile == "piston":
            exc["piston_radius"] = 1.2e-3
        if case.source_kind == "traction" and case.source_orientation != "global":
            exc["source_orientation"] = case.source_orientation

    # Choose source_region and source_y carefully
    src_reg = case.source_region
    if case.source_kind == "acoustic_volume":
        if src_reg is None:
            src_reg = meta["fluid_names"][0]
        exc["source_region"] = src_reg
        exc["source_boundary"] = "auto"
        exc["source_amplitude"] = 1.0e5
        if dim == 3:
            yb, yt = meta["y_ranges"][src_reg]
            exc["source_y"] = 0.5 * (yb + yt)
    else:
        exc["source_boundary"] = case.face
        if src_reg is not None:
            exc["source_region"] = src_reg
        if case.source_kind == "traction":
            exc["traction_max"] = 1.0e6
            # Choose non-zero direction compatible with roller BCs if source sits on a roller face
            fx, fy, fz = 0.35, 0.90, 0.25
            if dim == 3:
                sb_here = sbcs.get(case.face, "free")
                if sb_here == "roller_x":
                    fx = 0.0
                elif sb_here == "roller_y":
                    fy = 0.0
                elif sb_here == "roller_z":
                    fz = 0.0
                exc["source_fx"] = fx
                exc["source_fy"] = fy
                exc["source_fz"] = fz
            else:
                exc["source_fx"] = 0.35
                exc["source_fy"] = 0.90
            if case.face == "interface":
                exc["source_y"] = meta["interface_y"]
                if src_reg is None:
                    # Pick solid touching interface_y
                    for sn in meta["solid_names"]:
                        yb, yt = meta["y_ranges"][sn]
                        if np.isclose(yt, meta["interface_y"]) or np.isclose(
                            yb, meta["interface_y"]
                        ):
                            exc["source_region"] = sn
                            break
            elif dim == 3 and case.face in ("left", "right", "back", "front"):
                if src_reg is not None:
                    yb, yt = meta["y_ranges"][src_reg]
                    exc["source_y"] = 0.5 * (yb + yt)
                else:
                    yb, yt = meta["y_ranges"][meta["solid_names"][0]]
                    exc["source_y"] = 0.5 * (yb + yt)
        else:
            exc["source_amplitude"] = 1.0e4
            if dim == 3 and case.face in ("left", "right", "back", "front"):
                f_name = src_reg if src_reg is not None else meta["fluid_names"][0]
                yb, yt = meta["y_ranges"][f_name]
                exc["source_y"] = 0.5 * (yb + yt)

    # Sensor placement: near source + across seams + across multiple layers when requested!
    want_fluid_obs = case.observable in ("pressure", "particle_velocity")
    if dim == 2:
        if case.sensor_region is not None:
            sreg = case.sensor_region
        else:
            sreg = meta["fluid_names"][-1] if want_fluid_obs else meta["solid_names"][0]
        yb, yt = meta["y_ranges"][sreg]
        sy = 0.5 * (yb + yt)
        # Keep sensors strictly inside [0, L_x] and near source_x so signal arrives quickly
        if case.face == "right":
            s_off = -2.2e-3
            s_pitch = 0.7e-3
        elif case.face == "left":
            s_off = 0.6e-3
            s_pitch = 0.7e-3
        else:
            s_off = -0.8e-3
            s_pitch = 0.8e-3
        sensors: dict[str, Any] = {
            "observable": case.observable,
            "region": sreg,
            "sensor_y": sy,
            "n_sensors": 3,
            "sensor_offset": s_off,
            "sensor_pitch": s_pitch,
        }
    else:
        # 3D sensors: include seam points (0.5*L_x, 0.5*W_z) AND near-source point!
        # When multi_layer_sensors is True, place sensors across ALL regions of the active phase!
        target_phase_names = meta["fluid_names"] if want_fluid_obs else meta["solid_names"]
        if case.sensor_region is not None:
            s_names = [case.sensor_region]
        elif case.multi_layer_sensors and len(target_phase_names) >= 2:
            s_names = list(target_phase_names)
        else:
            s_names = [target_phase_names[0]]

        # Choose x-positions near source AND across 2x2 / 3x2 MPI seams (L/3, L/2, 2L/3).
        # For flat-box UHex particle_velocity cross-checks, keep sensors strictly in element
        # interiors because grad(p) is discontinuous across C0 element boundaries.
        near_x = (
            0.12 * L_x
            if case.face == "left"
            else (0.88 * L_x if case.face == "right" else 0.42 * L_x)
        )
        near_z = (
            0.18 * W_z
            if case.face == "back"
            else (0.82 * W_z if case.face == "front" else 0.45 * W_z)
        )
        if case.check_uhex_flat and case.observable == "particle_velocity":
            seam_xs = [near_x, 0.58 * L_x, 0.72 * L_x]
            seam_zs = [near_z, 0.35 * W_z, 0.72 * W_z]
            corner_pt = (0.28 * L_x, 0.65 * W_z)
        else:
            seam_xs = [near_x, 0.50 * L_x, 0.67 * L_x]
            seam_zs = [near_z, 0.50 * W_z, 0.75 * W_z]
            corner_pt = (0.50 * L_x, 0.50 * W_z)

        pts: list[list[float]] = []
        near_iface_grad = (
            case.source_kind == "acoustic_volume"
            and case.spatial_profile == "uniform"
            and case.observable == "particle_velocity"
        )
        for idx_r, rname in enumerate(s_names):
            yb, yt = meta["y_ranges"][rname]
            ym = 0.5 * (yb + yt)
            if near_iface_grad and meta["has_interface"]:
                # Place first sensor close to the fluid-solid interface so dp/dy is O(1e-4)
                # immediately instead of cancelling to round-off in the uniform fluid interior.
                iy = float(meta["interface_y"])
                y_first = (
                    yb + 0.15 * (yt - yb) if abs(yb - iy) <= abs(yt - iy) else yt - 0.15 * (yt - yb)
                )
            else:
                y_first = ym
            pts.append([seam_xs[idx_r % len(seam_xs)], y_first, seam_zs[idx_r % len(seam_zs)]])
            pts.append(
                [seam_xs[(idx_r + 1) % len(seam_xs)], ym, seam_zs[(idx_r + 1) % len(seam_zs)]]
            )
        # Add one explicit 4-way corner seam point (or interior point for flat UHex grad(p))
        yb0, yt0 = meta["y_ranges"][s_names[0]]
        pts.append([corner_pt[0], 0.5 * (yb0 + yt0), corner_pt[1]])

        sensors = {
            "observable": case.observable,
            "points": pts,
        }
        if case.sensor_region is not None:
            sensors["region"] = case.sensor_region

    if sample_rate is not None:
        sensors["sample_rate"] = sample_rate

    geom: dict[str, Any] = {
        "dimension": dim,
        "sensing_length": sens_x,
        "absorb_length": abs_x,
    }
    if dim == 3:
        geom["sensing_width"] = sens_z
        geom["absorb_width"] = abs_z

    mesh_cfg: dict[str, Any] = {
        "nx": nx,
        "ny_per_region": list(meta["ny"]),
        "degree": case.degree,
        "quadrature": "gll" if dim == 3 else case.quadrature,
    }
    if dim == 3:
        mesh_cfg["nz"] = nz

    solver_cfg: dict[str, Any] = {
        "type": solver_type,
        "device": "cpu",
        "precision": case.precision if solver_type == "explicit" else "double",
        "duration": 1.0e-6 if duration is None else float(duration),
        "record_energy": True,
    }
    if solver_type == "explicit":
        solver_cfg["CFL"] = 0.45
        solver_cfg["integrator"] = case.integrator
        solver_cfg["step_bound"] = case.step_bound
        if case.subcycling != "off":
            solver_cfg["subcycling"] = case.subcycling
        if dt is not None:
            solver_cfg["dt"] = float(dt)
    else:
        if dt is not None:
            solver_cfg["dt"] = float(dt)

    raw: dict[str, Any] = {
        "solver": solver_cfg,
        "geometry": geom,
        "absorbing_boundaries": {"alpha": alpha_sp, "beta": beta_sp},
        "structure": {"mode": "N_layers", "layers": layers},
        "acoustic_boundaries": abcs,
        "excitation": exc,
        "mesh": mesh_cfg,
        "sensors": sensors,
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False, "write_vtk": False},
    }
    if dim == 3:
        raw["solid_boundaries"] = sbcs
    return parse_and_resolve_config(custom_cfg=raw)


# ---------------------------------------------------------------------------
# Pure-NumPy Structured & Warped Hex Mesh Builders (for UHex3D & UCSR parity)
# ---------------------------------------------------------------------------


def build_box_hex_mesh(
    *,
    nx: int,
    ny_per_region: Sequence[int],
    nz: int,
    lx: float,
    thicknesses: Sequence[float],
    lz: float,
    region_names: Sequence[str],
    degree: int,
    warp: float = 0.0,
) -> UnstructuredMesh:
    """Construct a conforming multi-layer Hex8/27/64/125 :class:`UnstructuredMesh` in pure NumPy.

    When ``warp == 0.0``, the geometry is bit-identical to a structured 3D layered
    grid of the same ``(nx, ny_per_region, nz, degree)``. When ``warp > 0.0``, a
    smooth C1 interior-preserving diffeomorphism curves elements and interfaces.
    """
    p = int(degree)
    p1 = p + 1
    ny_tot = int(sum(ny_per_region))
    Nx = nx * p + 1
    Ny = ny_tot * p + 1
    Nz = nz * p + 1

    # Equidistant reference nodes per element (unstructured_hex3d remaps p>=3 to GLL)
    x_1d = np.linspace(0.0, lx, Nx, dtype=np.float64)
    z_1d = np.linspace(0.0, lz, Nz, dtype=np.float64)
    y_parts: list[np.ndarray] = []
    y_cur = 0.0
    for r_idx, (ny_r, th_r) in enumerate(zip(ny_per_region, thicknesses, strict=True)):
        n_pts = ny_r * p + 1
        seg = np.linspace(y_cur, y_cur + th_r, n_pts, dtype=np.float64)
        y_parts.append(seg if r_idx == 0 else seg[1:])
        y_cur += th_r
    y_1d = np.concatenate(y_parts)
    ly = float(y_cur)

    # Node ordering: gid = (iz * Ny + iy) * Nx + ix
    zz, yy, xx = np.meshgrid(z_1d, y_1d, x_1d, indexing="ij")
    pts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

    if warp > 0.0:
        # Smooth curvature vanishing on x/z exterior faces so boundary planes stay clean
        u = pts[:, 0] / max(lx, 1e-30)
        v = pts[:, 1] / max(ly, 1e-30)
        w = pts[:, 2] / max(lz, 1e-30)
        pts[:, 1] += warp * ly * np.sin(np.pi * u) * np.sin(np.pi * w) * np.sin(np.pi * v)
        pts[:, 0] += 0.5 * warp * lx * np.sin(np.pi * u) * np.sin(np.pi * v)

    grid_ids = np.arange(Nx * Ny * Nz, dtype=np.int64).reshape(Nz, Ny, Nx)
    t2g = np.asarray(HEX_TENSOR_TO_GMSH[p], dtype=np.int64)
    g2t = np.argsort(t2g)

    cells_list: list[np.ndarray] = []
    cell_tags_list: list[int] = []
    ey_offset = 0
    for r_idx, ny_r in enumerate(ny_per_region):
        tag = r_idx + 1
        for ey_loc in range(ny_r):
            ey = ey_offset + ey_loc
            y0 = ey * p
            for ez in range(nz):
                z0 = ez * p
                for ex in range(nx):
                    x0 = ex * p
                    # Tensor order: (k, j, i) = (z, y, x)
                    patch = grid_ids[z0 : z0 + p1, y0 : y0 + p1, x0 : x0 + p1].ravel()
                    cells_list.append(patch[g2t])
                    cell_tags_list.append(tag)
        ey_offset += ny_r

    cells = np.asarray(cells_list, dtype=np.int64)
    cell_tags = np.asarray(cell_tags_list, dtype=np.int32)

    # 6 exterior boundary face physical groups in Gmsh quad order
    q_t2g = np.asarray(QUAD_TENSOR_TO_GMSH[p], dtype=np.int64)
    q_g2t = np.argsort(q_t2g)
    face_tags_map = {
        "bottom": 101,
        "top": 102,
        "left": 103,
        "right": 104,
        "back": 105,
        "front": 106,
    }
    facets_list: list[np.ndarray] = []
    ftags_list: list[int] = []

    def _add_face(grid_2d: np.ndarray, n_a: int, n_b: int, tag: int) -> None:
        for ea in range(n_a):
            a0 = ea * p
            for eb in range(n_b):
                b0 = eb * p
                fp = grid_2d[a0 : a0 + p1, b0 : b0 + p1].ravel()
                facets_list.append(fp[q_g2t])
                ftags_list.append(tag)

    _add_face(grid_ids[:, 0, :], nz, nx, face_tags_map["bottom"])
    _add_face(grid_ids[:, Ny - 1, :], nz, nx, face_tags_map["top"])
    _add_face(grid_ids[:, :, 0], nz, ny_tot, face_tags_map["left"])
    _add_face(grid_ids[:, :, Nx - 1], nz, ny_tot, face_tags_map["right"])
    _add_face(grid_ids[0, :, :], ny_tot, nx, face_tags_map["back"])
    _add_face(grid_ids[Nz - 1, :, :], ny_tot, nx, face_tags_map["front"])

    facets = np.asarray(facets_list, dtype=np.int64)
    facet_tags = np.asarray(ftags_list, dtype=np.int32)

    phys: dict[str, tuple[int, int]] = {}
    phys_by_dim: dict[tuple[int, str], int] = {}
    for r_idx, rname in enumerate(region_names):
        phys[rname] = (3, r_idx + 1)
        phys_by_dim[(3, rname)] = r_idx + 1
    for fname, ftag in face_tags_map.items():
        phys[fname] = (2, ftag)
        phys_by_dim[(2, fname)] = ftag

    ct = {1: "hex8", 2: "hex27", 3: "hex64", 4: "hex125"}[p]
    ft = {1: "quad4", 2: "quad9", 3: "quad16", 4: "quad25"}[p]
    bbox = (
        float(pts[:, 0].min()),
        float(pts[:, 0].max()),
        float(pts[:, 1].min()),
        float(pts[:, 1].max()),
        float(pts[:, 2].min()),
        float(pts[:, 2].max()),
    )
    h_vals = [lx / nx, lz / nz] + [
        th / ny_r for th, ny_r in zip(thicknesses, ny_per_region, strict=True)
    ]
    qual = MeshQualityReport(
        cell_type=ct,
        degree=p,
        n_nodes=len(pts),
        n_cells=len(cells),
        n_facets=len(facets),
        h_min=float(min(h_vals)),
        h_max=float(max(h_vals)),
        min_jacobian=1.0,
        bbox=bbox,
        physical_groups=phys,
        dim=3,
    )
    return UnstructuredMesh(
        nodes=pts,
        cell_type=ct,
        degree=p,
        cells=cells,
        cell_tags=cell_tags,
        facets=facets,
        facet_tags=facet_tags,
        physical_groups=phys,
        quality=qual,
        source_description=f"synthetic_box_{ct}_warp{warp:g}",
        physical_groups_by_dim=phys_by_dim,
        dim=3,
        facet_type=ft,
    )


def build_flat_uhex_equiv(
    cfg_layered: Mapping[str, Any], model_3d: Any
) -> tuple[dict[str, Any], UnstructuredMesh]:
    """Convert a non-periodic structured 3D layered model into an equivalent UHex3D config + mesh."""
    regions_raw = model_3d.summary["all_regions"]
    region_names = [str(r["name"]) for r in regions_raw]
    thicknesses = [float(r["y_top"] - r["y_bot"]) for r in regions_raw]
    ny_list = [int(rs.ny) for rs in model_3d.regions]
    mesh = build_box_hex_mesh(
        nx=int(model_3d.nx),
        ny_per_region=ny_list,
        nz=int(model_3d.nz),
        lx=float(model_3d.layout.plate_length),
        thicknesses=thicknesses,
        lz=float(model_3d.layout.plate_width),
        region_names=region_names,
        degree=int(model_3d.degree),
        warp=0.0,
    )

    u_regions: list[dict[str, Any]] = []
    for idx_r, r in enumerate(regions_raw):
        if r.get("is_acoustic", False):
            u_regions.append(
                {
                    "name": r["name"],
                    "physical_tag": idx_r + 1,
                    "material_model": "fluid",
                    "rho": float(r["rho"]),
                    "c_fluid": float(r["c_fluid"]),
                }
            )
        else:
            entry: dict[str, Any] = {
                "name": r["name"],
                "physical_tag": idx_r + 1,
                "rho": float(r["rho"]),
            }
            if "C_mat" in r:
                entry["material_model"] = (
                    "viscoelastic" if r.get("Cv_mat") is not None else "anisotropic"
                )
                entry["C"] = matrix_to_voigt21(r["C_mat"]).tolist()
                if r.get("Cv_mat") is not None:
                    entry["Cv"] = matrix_to_voigt21(r["Cv_mat"]).tolist()
            else:
                entry["material_model"] = "isotropic"
                entry["E"] = float(r["E"])
                entry["nu"] = float(r["nu"])
            u_regions.append(entry)

    exc_u: dict[str, Any] = {
        "source_type": cfg_layered["source_type"],
        "f_center": float(cfg_layered["f_center"]),
        "source_kind": cfg_layered["source_kind"],
        "spatial_profile": cfg_layered["spatial_profile"],
        "excitation_width": float(cfg_layered["excitation_width"]),
    }
    if cfg_layered["source_type"] == "tone_burst":
        exc_u["n_cycles"] = int(cfg_layered["n_cycles"])
    if cfg_layered["source_kind"] == "traction":
        exc_u["traction_max"] = float(cfg_layered["traction_max"])
        exc_u["source_orientation"] = str(cfg_layered.get("source_orientation", "global"))
        exc_u["source_fx"] = float(cfg_layered["source_fx"])
        exc_u["source_fy"] = float(cfg_layered["source_fy"])
        exc_u["source_fz"] = float(cfg_layered["source_fz"])
        exc_u["source_boundary"] = cfg_layered["source_boundary"]
    else:
        exc_u["source_amplitude"] = float(cfg_layered["source_amplitude"])
        if cfg_layered["source_kind"] != "acoustic_volume":
            exc_u["source_boundary"] = cfg_layered["source_boundary"]
    if cfg_layered.get("source_region") is not None:
        exc_u["source_region"] = cfg_layered["source_region"]
    if cfg_layered["spatial_profile"] == "piston":
        exc_u["piston_radius"] = float(cfg_layered["piston_radius"])
    exc_u["source_center"] = [
        float(cfg_layered["source_x"]),
        float(model_3d.load_y),
        float(cfg_layered["source_z"]),
    ]

    sbcs_in = cfg_layered.get("solid_boundaries") or {}
    abcs_in = cfg_layered.get("acoustic_boundaries") or {}
    sbcs_u = {k: v for k, v in sbcs_in.items() if v != "free"}
    abcs_u = {k: v for k, v in abcs_in.items() if v != "rigid"}

    raw_u: dict[str, Any] = {
        "geometry": {"dimension": 3},
        "mesh": {
            "source": "msh",
            "file": "synthetic_flat_box.msh",
            "element_type": "hex",
            "degree": int(model_3d.degree),
            "lumping": "gll",
        },
        "structure": {"mode": "custom_mesh", "regions": u_regions},
        "solid_boundaries": sbcs_u,
        "acoustic_boundaries": abcs_u,
        "absorbing_boundaries": {"type": "none"},
        "excitation": exc_u,
        "sensors": {
            "points": np.asarray(model_3d.sensor_coords, dtype=np.float64).tolist(),
            "observable": model_3d.observable,
            **(
                {"region": cfg_layered["sensor_region"]} if cfg_layered.get("sensor_region") else {}
            ),
            **(
                {"sample_rate": float(cfg_layered["sensor_sample_rate"])}
                if cfg_layered.get("sensor_sample_rate")
                else {}
            ),
        },
        "solver": {
            "type": "explicit",
            "engine": "matrix_free",
            "integrator": cfg_layered["integrator"],
            "CFL": float(cfg_layered["CFL"]),
            "dt": float(cfg_layered["dt"]) if cfg_layered.get("dt") is not None else None,
            "duration": float(cfg_layered["duration"]),
            "precision": cfg_layered["precision"],
            "record_energy": True,
        },
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False, "write_vtk": False},
    }
    return parse_and_resolve_config(custom_cfg=raw_u), mesh


# ---------------------------------------------------------------------------
# Catalog Builders (~600 cases total across 2D, 3D, Hex3D, Rejection)
# ---------------------------------------------------------------------------


def _build_structured_2d_cases() -> list[StructuredParityCase]:
    factors = [
        ("layering", ["solid", "fluid", "coupled", "multi_solid_fluid", "multi_fluid_solid_fluid"]),
        (
            "source_kind",
            ["traction", "acoustic_pressure", "acoustic_normal_acceleration", "acoustic_volume"],
        ),
        ("face", ["top", "bottom", "left", "right", "interface", "volume"]),
        ("observable", ["displacement", "velocity", "pressure", "particle_velocity"]),
        ("bc_set", ["free", "fixed", "radiation"]),
        ("degree", [1, 2, 3, 4, 5]),
    ]
    pw = generate_pairwise_combinations(factors, is_valid_2d_combo)
    cases: list[StructuredParityCase] = []
    seen_keys: set[tuple[Any, ...]] = set()

    def _add(case: StructuredParityCase) -> None:
        key = (
            case.layering,
            case.source_kind,
            case.face,
            case.observable,
            case.bc_set,
            case.degree,
            case.quadrature,
            case.precision,
            case.integrator,
            case.step_bound,
            case.subcycling,
            case.source_type,
            case.source_region,
            case.sensor_region,
        )
        if key not in seen_keys:
            seen_keys.add(key)
            cases.append(case)

    for idx, c in enumerate(pw):
        deg = int(c["degree"])
        quad = "gll" if (deg >= 3 or idx % 2 == 1) else "exact"
        _add(
            StructuredParityCase(
                case_id=f"2d_pw_{idx:03d}_{c['layering']}_{c['source_kind']}_{c['face']}_{c['observable']}_{c['bc_set']}_q{deg}_{quad}",
                dim=2,
                layering=c["layering"],
                source_kind=c["source_kind"],
                face=c["face"],
                spatial_profile="gaussian",
                observable=c["observable"],
                bc_set=c["bc_set"],
                degree=deg,
                quadrature=quad,
                check_implicit=(quad == "gll" and deg <= 2 and idx % 3 == 0),
                is_ci=(idx < 6 and deg <= 3),
                tags=("pairwise", "2d"),
            )
        )

    # High-risk 2D multi-layer sensors & source_region combinations (all 5 degrees + exact/gll)
    ml_2d_specs = [
        (
            "multi_solid_fluid",
            "traction",
            "bottom",
            "displacement",
            "free",
            1,
            "exact",
            "Al",
            "Steel",
            False,
        ),
        (
            "multi_solid_fluid",
            "traction",
            "bottom",
            "displacement",
            "free",
            2,
            "gll",
            "Al",
            "Steel",
            True,
        ),
        (
            "multi_solid_fluid",
            "traction",
            "left",
            "velocity",
            "radiation",
            2,
            "exact",
            "Steel",
            "Al",
            False,
        ),
        (
            "multi_solid_fluid",
            "traction",
            "left",
            "velocity",
            "radiation",
            3,
            "gll",
            "Steel",
            "Al",
            True,
        ),
        (
            "multi_solid_fluid",
            "traction",
            "right",
            "displacement",
            "fixed",
            4,
            "gll",
            "Al",
            "Steel",
            False,
        ),
        (
            "multi_solid_fluid",
            "traction",
            "interface",
            "velocity",
            "free",
            5,
            "gll",
            "Steel",
            "Al",
            False,
        ),
        (
            "multi_solid_fluid",
            "acoustic_pressure",
            "top",
            "pressure",
            "fixed",
            1,
            "exact",
            "Water",
            "Water",
            False,
        ),
        (
            "multi_solid_fluid",
            "acoustic_pressure",
            "top",
            "pressure",
            "fixed",
            2,
            "gll",
            "Water",
            "Water",
            False,
        ),
        (
            "multi_solid_fluid",
            "acoustic_normal_acceleration",
            "left",
            "particle_velocity",
            "radiation",
            3,
            "gll",
            "Water",
            "Water",
            False,
        ),
        (
            "multi_solid_fluid",
            "acoustic_volume",
            "volume",
            "particle_velocity",
            "radiation",
            4,
            "gll",
            "Water",
            "Water",
            False,
        ),
        (
            "multi_fluid_solid_fluid",
            "acoustic_pressure",
            "top",
            "particle_velocity",
            "free",
            1,
            "exact",
            "OilTop",
            "WaterBot",
            False,
        ),
        (
            "multi_fluid_solid_fluid",
            "acoustic_pressure",
            "top",
            "particle_velocity",
            "free",
            2,
            "gll",
            "OilTop",
            "WaterBot",
            True,
        ),
        (
            "multi_fluid_solid_fluid",
            "acoustic_pressure",
            "bottom",
            "pressure",
            "radiation",
            3,
            "gll",
            "WaterBot",
            "OilTop",
            False,
        ),
        (
            "multi_fluid_solid_fluid",
            "acoustic_normal_acceleration",
            "bottom",
            "pressure",
            "radiation",
            2,
            "exact",
            "WaterBot",
            "OilTop",
            False,
        ),
        (
            "multi_fluid_solid_fluid",
            "acoustic_normal_acceleration",
            "bottom",
            "pressure",
            "radiation",
            3,
            "gll",
            "WaterBot",
            "OilTop",
            True,
        ),
        (
            "multi_fluid_solid_fluid",
            "acoustic_normal_acceleration",
            "left",
            "particle_velocity",
            "free",
            4,
            "gll",
            "WaterBot",
            "OilTop",
            False,
        ),
        (
            "multi_fluid_solid_fluid",
            "acoustic_volume",
            "volume",
            "particle_velocity",
            "fixed",
            2,
            "gll",
            "WaterBot",
            "OilTop",
            False,
        ),
        (
            "multi_fluid_solid_fluid",
            "acoustic_volume",
            "volume",
            "pressure",
            "radiation",
            5,
            "gll",
            "OilTop",
            "WaterBot",
            False,
        ),
        (
            "multi_fluid_solid_fluid",
            "traction",
            "interface",
            "velocity",
            "radiation",
            5,
            "gll",
            "Al",
            "Al",
            False,
        ),
        (
            "multi_fluid_solid_fluid",
            "traction",
            "left",
            "pressure",
            "radiation",
            1,
            "gll",
            "Al",
            "WaterBot",
            False,
        ),
        (
            "multi_fluid_solid_fluid",
            "traction",
            "right",
            "particle_velocity",
            "fixed",
            2,
            "gll",
            "Al",
            "OilTop",
            False,
        ),
        (
            "multi_fluid_solid_fluid",
            "acoustic_normal_acceleration",
            "right",
            "displacement",
            "fixed",
            4,
            "gll",
            "OilTop",
            "Al",
            False,
        ),
    ]
    for idx, (lay, sk, face, obs, bc, deg, quad, sreg, sens_reg, ci_flag) in enumerate(ml_2d_specs):
        _add(
            StructuredParityCase(
                case_id=f"2d_ml_{idx:02d}_{lay}_{sk}_{face}_{obs}_q{deg}_{quad}",
                dim=2,
                layering=lay,
                source_kind=sk,
                face=face,
                spatial_profile="gaussian",
                observable=obs,
                bc_set=bc,
                degree=deg,
                quadrature=quad,
                source_region=sreg,
                sensor_region=sens_reg,
                multi_layer_sensors=True,
                check_implicit=(quad == "gll" and deg <= 2 and idx % 2 == 0),
                is_ci=ci_flag,
                tags=("multilayer", "2d"),
            )
        )

    # 2D exact vs GLL Q1/Q2 + FP32 + RKL2-split cross-engine coverage
    extra_2d = [
        ("solid", "traction", "top", "displacement", "free", 1, "gll", "double", "rk4"),
        ("solid", "traction", "bottom", "velocity", "free", 2, "gll", "double", "rk4"),
        (
            "fluid",
            "acoustic_normal_acceleration",
            "left",
            "particle_velocity",
            "radiation",
            1,
            "gll",
            "double",
            "rk4",
        ),
        ("coupled", "traction", "interface", "pressure", "fixed", 2, "exact", "double", "rk4"),
        ("coupled", "acoustic_pressure", "top", "velocity", "free", 2, "gll", "double", "rk4"),
        ("solid", "traction", "top", "displacement", "free", 2, "exact", "single", "rk4"),
        ("fluid", "acoustic_pressure", "top", "pressure", "radiation", 2, "gll", "single", "rk4"),
        (
            "coupled",
            "traction",
            "bottom",
            "particle_velocity",
            "radiation",
            3,
            "gll",
            "single",
            "rk4",
        ),
        (
            "multi_solid_fluid",
            "traction",
            "left",
            "displacement",
            "radiation",
            2,
            "gll",
            "single",
            "rk4",
        ),
        (
            "multi_fluid_solid_fluid",
            "acoustic_normal_acceleration",
            "bottom",
            "velocity",
            "radiation",
            4,
            "gll",
            "single",
            "rk4",
        ),
        ("coupled", "acoustic_volume", "volume", "pressure", "fixed", 5, "gll", "single", "rk4"),
        ("solid", "traction", "top", "velocity", "free", 2, "gll", "double", "rkl2_split"),
        (
            "fluid",
            "acoustic_normal_acceleration",
            "top",
            "pressure",
            "radiation",
            2,
            "gll",
            "double",
            "rkl2_split",
        ),
        (
            "coupled",
            "traction",
            "bottom",
            "pressure",
            "radiation",
            2,
            "gll",
            "double",
            "rkl2_split",
        ),
        (
            "multi_solid_fluid",
            "traction",
            "interface",
            "particle_velocity",
            "radiation",
            3,
            "gll",
            "double",
            "rkl2_split",
        ),
        (
            "multi_fluid_solid_fluid",
            "acoustic_pressure",
            "top",
            "displacement",
            "radiation",
            2,
            "gll",
            "double",
            "rkl2_split",
        ),
        (
            "coupled",
            "traction",
            "bottom",
            "velocity",
            "radiation",
            2,
            "gll",
            "single",
            "rkl2_split",
        ),
        ("solid", "traction", "top", "displacement", "free", 2, "gll", "double", "central_diff"),
        (
            "coupled",
            "traction",
            "bottom",
            "pressure",
            "radiation",
            3,
            "gll",
            "double",
            "central_diff",
        ),
        (
            "coupled",
            "acoustic_pressure",
            "top",
            "velocity",
            "free",
            2,
            "gll",
            "single",
            "central_diff",
        ),
    ]
    for idx, (lay, sk, face, obs, bc, deg, quad, prec, integ) in enumerate(extra_2d):
        _add(
            StructuredParityCase(
                case_id=f"2d_ex_{idx:02d}_{lay}_{sk}_{obs}_q{deg}_{quad}_{prec}_{integ}",
                dim=2,
                layering=lay,
                source_kind=sk,
                face=face,
                spatial_profile="gaussian",
                observable=obs,
                bc_set=bc,
                degree=deg,
                quadrature=quad,
                precision=prec,
                integrator=integ,
                step_bound=("certified" if integ == "central_diff" else "gershgorin"),
                source_type=("ricker" if idx in (1, 8, 17) else "tone_burst"),
                check_implicit=(
                    quad == "gll" and deg <= 2 and prec == "double" and integ == "rk4" and idx < 5
                ),
                is_ci=(idx in (7, 13)),
                tags=(
                    "extra",
                    "2d",
                    prec,
                    integ,
                    *(() if integ != "central_diff" else ("certified",)),
                ),
            )
        )
    return cases


def _build_structured_3d_cases() -> list[StructuredParityCase]:
    factors = [
        ("layering", ["solid", "fluid", "coupled", "multi_solid_fluid", "multi_fluid_solid_fluid"]),
        (
            "source_kind",
            ["traction", "acoustic_pressure", "acoustic_normal_acceleration", "acoustic_volume"],
        ),
        ("face", ["top", "bottom", "left", "right", "back", "front", "interface", "volume"]),
        ("spatial_profile", ["gaussian", "piston", "line_z", "uniform"]),
        ("observable", ["displacement", "velocity", "pressure", "particle_velocity"]),
        (
            "bc_set",
            ["free", "fixed", "roller", "periodic_x", "periodic_z", "periodic_xz", "radiation"],
        ),
        ("degree", [1, 2, 3, 4, 5]),
    ]
    pw = generate_pairwise_combinations(factors, is_valid_3d_combo)
    cases: list[StructuredParityCase] = []
    seen_keys: set[tuple[Any, ...]] = set()

    def _add(case: StructuredParityCase) -> None:
        key = (
            case.layering,
            case.source_kind,
            case.face,
            case.spatial_profile,
            case.observable,
            case.bc_set,
            case.degree,
            case.precision,
            case.integrator,
            case.step_bound,
            case.subcycling,
            case.source_type,
            case.source_orientation,
            case.source_region,
            case.multi_layer_sensors,
            case.anisotropic,
        )
        if key not in seen_keys:
            seen_keys.add(key)
            cases.append(case)

    for idx, c in enumerate(pw):
        deg = int(c["degree"])
        non_per = c["bc_set"] not in ("periodic_x", "periodic_z", "periodic_xz")
        flat_ok = (
            non_per
            and c["spatial_profile"] == "uniform"
            and c["source_kind"]
            in ("traction", "acoustic_normal_acceleration", "acoustic_pressure")
            and c["face"] != "interface"
            and c["bc_set"] != "radiation"  # no sponge in flat uhex comparison
            and deg <= 4
        )
        use_cert = deg >= 3 and not flat_ok and (idx % 3 == 0)
        _add(
            StructuredParityCase(
                case_id=f"3d_pw_{idx:03d}_{c['layering']}_{c['source_kind']}_{c['face']}_{c['spatial_profile']}_{c['observable']}_{c['bc_set']}_q{deg}",
                dim=3,
                layering=c["layering"],
                source_kind=c["source_kind"],
                face=c["face"],
                spatial_profile=c["spatial_profile"],
                observable=c["observable"],
                bc_set=c["bc_set"],
                degree=deg,
                quadrature="gll",
                step_bound="certified" if use_cert else "gershgorin",
                anisotropic=(idx % 4 == 0 and c["layering"] != "fluid"),
                check_implicit=(deg <= 2 and idx % 5 == 0),
                check_uhex_flat=(flat_ok and idx % 2 == 0),
                is_slow=(deg >= 4),
                tags=("pairwise", "3d", *(() if not use_cert else ("certified",))),
            )
        )

    # HIGH-RISK SLICE 1: Multi-layer sensors (exhaustive over high-risk combinations across Q1-Q5)
    # Sensors simultaneously span Al+Steel (multi_solid_fluid) or WaterBot+OilTop (multi_fluid_solid_fluid)
    ml_idx = 0
    for lay, obs_list, sk_face_list in (
        (
            "multi_solid_fluid",
            ("displacement", "velocity"),
            (
                ("traction", "bottom", "gaussian", "Al"),
                ("traction", "left", "piston", "Steel"),
                ("traction", "right", "piston", "Al"),
                ("traction", "interface", "gaussian", "Steel"),
                ("acoustic_pressure", "top", "uniform", "Water"),
                ("acoustic_volume", "volume", "gaussian", "Water"),
            ),
        ),
        (
            "multi_fluid_solid_fluid",
            ("pressure", "particle_velocity"),
            (
                ("acoustic_pressure", "top", "gaussian", "OilTop"),
                ("acoustic_pressure", "left", "piston", "WaterBot"),
                ("acoustic_normal_acceleration", "bottom", "piston", "WaterBot"),
                ("acoustic_normal_acceleration", "back", "piston", "OilTop"),
                ("acoustic_volume", "volume", "gaussian", "WaterBot"),
                ("traction", "interface", "uniform", "Al"),
            ),
        ),
    ):
        for obs in obs_list:
            for sk, face, prof, sreg in sk_face_list:
                for bc in ("free", "fixed", "roller", "periodic_x", "periodic_z", "radiation"):
                    combo = {
                        "layering": lay,
                        "source_kind": sk,
                        "face": face,
                        "spatial_profile": prof,
                        "observable": obs,
                        "bc_set": bc,
                    }
                    if not is_valid_3d_combo(combo):
                        continue
                    deg = (ml_idx % 5) + 1
                    if ml_idx < 12:
                        deg = (ml_idx % 3) + 1
                    _add(
                        StructuredParityCase(
                            case_id=f"3d_ml_{ml_idx:03d}_{lay}_{sk}_{face}_{obs}_{bc}_q{deg}",
                            dim=3,
                            layering=lay,
                            source_kind=sk,
                            face=face,
                            spatial_profile=prof,
                            observable=obs,
                            bc_set=bc,
                            degree=deg,
                            quadrature="gll",
                            source_region=sreg,
                            multi_layer_sensors=True,
                            anisotropic=(ml_idx % 3 == 0),
                            check_implicit=(deg <= 2 and ml_idx % 5 == 0),
                            is_ci=(ml_idx < 7 and deg <= 2),
                            is_slow=(deg >= 4),
                            tags=("high_risk", "multilayer_sensors", "3d"),
                        )
                    )
                    ml_idx += 1

    # HIGH-RISK SLICE 2: Lateral pistons (left/right/back/front x piston x source_kind x layering x bc x deg)
    lp_idx = 0
    for face in ("left", "right", "back", "front"):
        for lay in ("solid", "fluid", "coupled", "multi_solid_fluid", "multi_fluid_solid_fluid"):
            meta = _layer_stack_meta(lay)
            for sk in ("traction", "acoustic_pressure", "acoustic_normal_acceleration"):
                if sk == "traction" and not meta["has_solid"]:
                    continue
                if sk != "traction" and not meta["has_fluid"]:
                    continue
                bc_orth = "periodic_z" if face in ("left", "right") else "periodic_x"
                bc_pair = (
                    ("free", bc_orth)
                    if (lp_idx % 2 == 0)
                    else ("radiation" if meta["has_fluid"] else "roller", "fixed")
                )
                for bc in bc_pair:
                    obs = (
                        ("displacement", "velocity")[lp_idx % 2]
                        if (sk == "traction" or not meta["has_fluid"])
                        else ("pressure", "particle_velocity")[lp_idx % 2]
                    )
                    if obs in ("displacement", "velocity") and not meta["has_solid"]:
                        obs = "pressure"
                    if obs in ("pressure", "particle_velocity") and not meta["has_fluid"]:
                        obs = "displacement"
                    combo = {
                        "layering": lay,
                        "source_kind": sk,
                        "face": face,
                        "spatial_profile": "piston",
                        "observable": obs,
                        "bc_set": bc,
                    }
                    if not is_valid_3d_combo(combo):
                        continue
                    deg = (lp_idx % 5) + 1
                    sreg = None
                    if lay == "multi_solid_fluid" and sk == "traction":
                        sreg = ("Al", "Steel", None)[lp_idx % 3]
                    elif lay == "multi_fluid_solid_fluid" and sk != "traction":
                        sreg = ("WaterBot", "OilTop", None)[lp_idx % 3]
                    _add(
                        StructuredParityCase(
                            case_id=f"3d_lp_{lp_idx:03d}_{face}_{sk}_{lay}_{obs}_{bc}_q{deg}",
                            dim=3,
                            layering=lay,
                            source_kind=sk,
                            face=face,
                            spatial_profile="piston",
                            observable=obs,
                            bc_set=bc,
                            degree=deg,
                            quadrature="gll",
                            source_region=sreg,
                            multi_layer_sensors=(lay.startswith("multi")),
                            check_implicit=(deg <= 2 and lp_idx % 8 == 0),
                            is_ci=(lp_idx < 8 and deg <= 2),
                            is_slow=(deg >= 4),
                            tags=("high_risk", "lateral_piston", "3d"),
                        )
                    )
                    lp_idx += 1

    # HIGH-RISK SLICE 3: Periodic boundaries (periodic_x, periodic_z, periodic_xz x layerings x sources x profiles x degrees)
    per_idx = 0
    for bc in ("periodic_x", "periodic_z", "periodic_xz"):
        for lay in ("solid", "fluid", "coupled", "multi_solid_fluid", "multi_fluid_solid_fluid"):
            meta = _layer_stack_meta(lay)
            for sk in (
                "traction",
                "acoustic_pressure",
                "acoustic_normal_acceleration",
                "acoustic_volume",
            ):
                if sk == "traction" and not meta["has_solid"]:
                    continue
                if sk != "traction" and not meta["has_fluid"]:
                    continue
                if sk == "acoustic_volume":
                    face = "volume"
                    profs = ("gaussian", "line_z", "uniform")
                elif sk == "traction":
                    if meta["bot_phase"] == "solid":
                        face = "bottom"
                    elif meta["top_phase"] == "solid":
                        face = "top"
                    else:
                        face = "interface"
                    profs = ("uniform", "line_z", "gaussian", "piston")
                else:
                    face = "top" if meta["top_phase"] == "fluid" else "bottom"
                    profs = ("uniform", "line_z", "gaussian", "piston")
                # Include 2 profiles per (bc, lay, sk) to cover periodic wrap across profiles thoroughly
                for p_step in range(2):
                    prof = profs[(per_idx + p_step) % len(profs)]
                    obs_pool = (["displacement", "velocity"] if meta["has_solid"] else []) + (
                        ["pressure", "particle_velocity"] if meta["has_fluid"] else []
                    )
                    obs = obs_pool[per_idx % len(obs_pool)]
                    combo = {
                        "layering": lay,
                        "source_kind": sk,
                        "face": face,
                        "spatial_profile": prof,
                        "observable": obs,
                        "bc_set": bc,
                    }
                    if not is_valid_3d_combo(combo):
                        continue
                    deg = (per_idx % 5) + 1
                    _add(
                        StructuredParityCase(
                            case_id=f"3d_per_{per_idx:03d}_{bc}_{lay}_{sk}_{prof}_{obs}_q{deg}",
                            dim=3,
                            layering=lay,
                            source_kind=sk,
                            face=face,
                            spatial_profile=prof,
                            observable=obs,
                            bc_set=bc,
                            degree=deg,
                            quadrature="gll",
                            multi_layer_sensors=(lay.startswith("multi") and per_idx % 2 == 0),
                            anisotropic=(meta["has_solid"] and per_idx % 3 == 0),
                            check_implicit=(deg <= 2 and per_idx % 8 == 0),
                            is_ci=(per_idx < 7 and deg <= 2),
                            is_slow=(deg >= 4),
                            tags=("high_risk", "periodic", "3d"),
                        )
                    )
                    per_idx += 1

    # EXTRA 3D: FP32, RKL2-split, and flat-box UHex3D cross-checks across Q1..Q4
    extra_3d = [
        # (lay, sk, face, prof, obs, bc, deg, prec, integ, uhex_flat, ci)
        (
            "solid",
            "traction",
            "top",
            "uniform",
            "displacement",
            "fixed",
            1,
            "double",
            "rk4",
            True,
            True,
        ),
        (
            "solid",
            "traction",
            "top",
            "uniform",
            "velocity",
            "roller",
            2,
            "double",
            "rk4",
            True,
            True,
        ),
        (
            "fluid",
            "acoustic_normal_acceleration",
            "top",
            "uniform",
            "pressure",
            "fixed",
            2,
            "double",
            "rk4",
            True,
            False,
        ),
        (
            "coupled",
            "traction",
            "bottom",
            "uniform",
            "particle_velocity",
            "free",
            3,
            "double",
            "rk4",
            True,
            False,
        ),
        (
            "multi_solid_fluid",
            "traction",
            "bottom",
            "uniform",
            "displacement",
            "free",
            2,
            "double",
            "rk4",
            True,
            False,
        ),
        (
            "multi_fluid_solid_fluid",
            "acoustic_pressure",
            "top",
            "uniform",
            "pressure",
            "free",
            2,
            "double",
            "rk4",
            True,
            False,
        ),
        (
            "solid",
            "traction",
            "top",
            "uniform",
            "displacement",
            "fixed",
            4,
            "double",
            "rk4",
            True,
            False,
        ),
        # FP32 3D parity (CPU vs CUDA, CSR, MPI)
        (
            "solid",
            "traction",
            "top",
            "gaussian",
            "displacement",
            "free",
            2,
            "single",
            "rk4",
            False,
            True,
        ),
        (
            "fluid",
            "acoustic_pressure",
            "top",
            "piston",
            "pressure",
            "radiation",
            2,
            "single",
            "rk4",
            False,
            False,
        ),
        (
            "coupled",
            "traction",
            "left",
            "piston",
            "particle_velocity",
            "periodic_z",
            2,
            "single",
            "rk4",
            False,
            False,
        ),
        (
            "multi_solid_fluid",
            "traction",
            "bottom",
            "gaussian",
            "velocity",
            "periodic_x",
            3,
            "single",
            "rk4",
            False,
            False,
        ),
        (
            "multi_fluid_solid_fluid",
            "acoustic_volume",
            "volume",
            "gaussian",
            "pressure",
            "radiation",
            3,
            "single",
            "rk4",
            False,
            False,
        ),
        (
            "coupled",
            "traction",
            "bottom",
            "uniform",
            "displacement",
            "free",
            4,
            "single",
            "rk4",
            False,
            False,
        ),
        # RKL2-split 3D parity
        (
            "solid",
            "traction",
            "top",
            "gaussian",
            "velocity",
            "radiation",
            2,
            "double",
            "rkl2_split",
            False,
            True,
        ),
        (
            "coupled",
            "traction",
            "bottom",
            "piston",
            "pressure",
            "radiation",
            2,
            "double",
            "rkl2_split",
            False,
            False,
        ),
        (
            "coupled",
            "traction",
            "left",
            "piston",
            "particle_velocity",
            "periodic_z",
            2,
            "double",
            "rkl2_split",
            False,
            False,
        ),
        (
            "multi_solid_fluid",
            "traction",
            "bottom",
            "gaussian",
            "displacement",
            "radiation",
            3,
            "double",
            "rkl2_split",
            False,
            False,
        ),
        (
            "multi_fluid_solid_fluid",
            "acoustic_normal_acceleration",
            "top",
            "gaussian",
            "velocity",
            "radiation",
            2,
            "double",
            "rkl2_split",
            False,
            False,
        ),
        (
            "coupled",
            "traction",
            "bottom",
            "gaussian",
            "displacement",
            "radiation",
            2,
            "single",
            "rkl2_split",
            False,
            False,
        ),
        # Central-difference explicit (CPU vs CUDA parity)
        (
            "solid",
            "traction",
            "top",
            "gaussian",
            "displacement",
            "free",
            2,
            "double",
            "central_diff",
            False,
            False,
        ),
        (
            "coupled",
            "traction",
            "bottom",
            "piston",
            "pressure",
            "radiation",
            2,
            "double",
            "central_diff",
            False,
            False,
        ),
        (
            "coupled",
            "acoustic_pressure",
            "top",
            "uniform",
            "velocity",
            "free",
            3,
            "single",
            "central_diff",
            False,
            False,
        ),
    ]
    for idx, (lay, sk, face, prof, obs, bc, deg, prec, integ, uhex_flat, ci_flag) in enumerate(
        extra_3d
    ):
        use_cert_ex = (integ == "central_diff") or (deg >= 3 and not uhex_flat)
        _add(
            StructuredParityCase(
                case_id=f"3d_ex_{idx:02d}_{lay}_{sk}_{face}_{obs}_q{deg}_{prec}_{integ}",
                dim=3,
                layering=lay,
                source_kind=sk,
                face=face,
                spatial_profile=prof,
                observable=obs,
                bc_set=bc,
                degree=deg,
                quadrature="gll",
                precision=prec,
                integrator=integ,
                step_bound="certified" if use_cert_ex else "gershgorin",
                source_type=("ricker" if idx in (2, 8, 19) else "tone_burst"),
                multi_layer_sensors=lay.startswith("multi"),
                anisotropic=(lay != "fluid" and idx % 2 == 0),
                check_implicit=(deg <= 2 and prec == "double" and integ == "rk4" and idx % 3 == 0),
                check_uhex_flat=uhex_flat,
                is_ci=ci_flag,
                is_slow=(deg >= 4),
                tags=("extra", "3d", prec, integ, *(() if not use_cert_ex else ("certified",))),
            )
        )

    # Normal & inward_normal surface traction across all 6 faces (MF, CSR, MPI, GPU, Flat UHex)
    orient_3d = [
        ("solid", "top", "normal", "displacement", "free", 2, True),
        ("solid", "bottom", "inward_normal", "velocity", "fixed", 2, True),
        ("coupled", "left", "normal", "pressure", "free", 2, True),
        ("coupled", "right", "inward_normal", "displacement", "free", 3, True),
        ("multi_solid_fluid", "back", "normal", "velocity", "free", 2, True),
        ("multi_solid_fluid", "front", "inward_normal", "displacement", "free", 2, True),
        ("coupled", "left", "inward_normal", "pressure", "periodic_z", 2, False),
        ("solid", "top", "normal", "velocity", "periodic_xz", 3, False),
    ]
    for idx, (lay, face, orient, obs, bc, deg, uhex_flat) in enumerate(orient_3d):
        _add(
            StructuredParityCase(
                case_id=f"3d_or_{idx:02d}_{lay}_{face}_{orient}_{obs}_q{deg}",
                dim=3,
                layering=lay,
                source_kind="traction",
                face=face,
                spatial_profile="uniform",
                observable=obs,
                bc_set=bc,
                degree=deg,
                quadrature="gll",
                source_type="ricker" if idx % 2 == 0 else "tone_burst",
                source_orientation=orient,
                multi_layer_sensors=lay.startswith("multi"),
                check_uhex_flat=uhex_flat,
                is_ci=(idx == 2),
                tags=("extra", "orientation", "3d"),
            )
        )
    return cases


def _build_unstructured_hex_cases() -> list[HexParityCase]:
    factors = [
        (
            "mesh_kind",
            [
                "warped_solid",
                "warped_fluid",
                "warped_coupled",
                "warped_multi_solid",
                "warped_multi_fluid",
                "gmsh_cavity",
                "gmsh_sphere",
            ],
        ),
        (
            "source_kind",
            [
                "traction",
                "body_force",
                "acoustic_pressure",
                "acoustic_normal_acceleration",
                "acoustic_volume",
            ],
        ),
        ("face", ["top", "bottom", "left", "right", "back", "front", "outer", "volume"]),
        ("spatial_profile", ["gaussian", "piston", "uniform"]),
        ("observable", ["displacement", "velocity", "pressure", "particle_velocity"]),
        ("bc_set", ["free", "fixed", "roller", "radiation", "sponge"]),
        ("degree", [1, 2, 3, 4]),
    ]
    pw = generate_pairwise_combinations(factors, is_valid_hex_combo)
    cases: list[HexParityCase] = []
    seen_keys: set[tuple[Any, ...]] = set()

    def _add(case: HexParityCase) -> None:
        key = (
            case.mesh_kind,
            case.source_kind,
            case.face,
            case.spatial_profile,
            case.observable,
            case.bc_set,
            case.degree,
            case.precision,
            case.integrator,
            case.source_region,
            case.sensor_region,
            case.multi_layer_sensors,
        )
        if key not in seen_keys:
            seen_keys.add(key)
            cases.append(case)

    for idx, c in enumerate(pw):
        mk = c["mesh_kind"]
        deg = int(c["degree"])
        sreg = None
        if mk == "warped_multi_solid" and c["source_kind"] in ("traction", "body_force"):
            sreg = (
                "Al"
                if c["face"] == "bottom"
                else ("Steel" if c["face"] == "top" else ("Al", "Steel", None)[idx % 3])
            )
        elif mk == "warped_multi_fluid" and c["source_kind"] in (
            "acoustic_pressure",
            "acoustic_normal_acceleration",
            "acoustic_volume",
        ):
            sreg = (
                "WaterBot"
                if c["face"] == "bottom"
                else ("OilTop" if c["face"] == "top" else ("WaterBot", "OilTop")[idx % 2])
            )
        elif mk in ("warped_coupled", "gmsh_cavity", "gmsh_sphere"):
            if c["source_kind"] == "acoustic_volume":
                sreg = "fluid"
            elif c["source_kind"] == "body_force":
                sreg = "sphere" if mk == "gmsh_sphere" else "solid"

        _add(
            HexParityCase(
                case_id=f"hex_pw_{idx:03d}_{mk}_{c['source_kind']}_{c['face']}_{c['spatial_profile']}_{c['observable']}_{c['bc_set']}_q{deg}",
                mesh_kind=mk,
                source_kind=c["source_kind"],
                face=c["face"],
                spatial_profile=c["spatial_profile"],
                observable=c["observable"],
                bc_set=c["bc_set"],
                degree=deg,
                source_region=sreg,
                multi_layer_sensors=(mk in ("warped_multi_solid", "warped_multi_fluid")),
                anisotropic=(idx % 3 == 0 and mk != "warped_fluid"),
                check_implicit=(deg <= 2 and idx % 4 == 0 and not mk.startswith("gmsh")),
                is_ci=(idx < 6 and deg <= 2 and not mk.startswith("gmsh")),
                is_slow=(deg == 4 or mk == "gmsh_sphere"),
                tags=("pairwise", "hex3d"),
            )
        )

    # High-risk curved hex combos: source_region + lateral pistons + multi-layer sensors + FP32 + RKL2
    hr_hex = [
        (
            "warped_multi_solid",
            "traction",
            "left",
            "piston",
            "displacement",
            "fixed",
            2,
            "double",
            "rk4",
            "Al",
            None,
            True,
            True,
        ),
        (
            "warped_multi_solid",
            "traction",
            "right",
            "piston",
            "velocity",
            "roller",
            3,
            "double",
            "rk4",
            "Steel",
            "Al",
            False,
            False,
        ),
        (
            "warped_multi_fluid",
            "acoustic_pressure",
            "left",
            "piston",
            "pressure",
            "free",
            2,
            "double",
            "rk4",
            "WaterBot",
            None,
            True,
            True,
        ),
        (
            "warped_multi_fluid",
            "acoustic_normal_acceleration",
            "back",
            "piston",
            "particle_velocity",
            "radiation",
            3,
            "double",
            "rk4",
            "OilTop",
            "WaterBot",
            False,
            False,
        ),
        (
            "warped_multi_fluid",
            "acoustic_volume",
            "volume",
            "gaussian",
            "particle_velocity",
            "sponge",
            2,
            "double",
            "rk4",
            "WaterBot",
            None,
            True,
            False,
        ),
        (
            "warped_coupled",
            "traction",
            "left",
            "piston",
            "pressure",
            "radiation",
            2,
            "single",
            "rk4",
            "solid",
            None,
            False,
            False,
        ),
        (
            "warped_coupled",
            "body_force",
            "volume",
            "gaussian",
            "velocity",
            "sponge",
            3,
            "double",
            "rkl2_split",
            "solid",
            None,
            False,
            False,
        ),
        (
            "warped_coupled",
            "acoustic_pressure",
            "top",
            "piston",
            "displacement",
            "sponge",
            2,
            "double",
            "rkl2_split",
            "fluid",
            None,
            False,
            False,
        ),
        (
            "gmsh_cavity",
            "acoustic_volume",
            "volume",
            "gaussian",
            "pressure",
            "radiation",
            3,
            "double",
            "rk4",
            "fluid",
            None,
            False,
            False,
        ),
        (
            "gmsh_cavity",
            "traction",
            "bottom",
            "piston",
            "particle_velocity",
            "sponge",
            2,
            "double",
            "rkl2_split",
            "solid",
            None,
            False,
            False,
        ),
        (
            "gmsh_cavity",
            "acoustic_normal_acceleration",
            "top",
            "gaussian",
            "velocity",
            "free",
            3,
            "single",
            "rk4",
            "fluid",
            None,
            False,
            False,
        ),
        (
            "gmsh_sphere",
            "acoustic_volume",
            "volume",
            "gaussian",
            "pressure",
            "sponge",
            3,
            "double",
            "rk4",
            "fluid",
            None,
            False,
            False,
        ),
        (
            "gmsh_sphere",
            "acoustic_pressure",
            "outer",
            "gaussian",
            "displacement",
            "free",
            2,
            "single",
            "rk4",
            "fluid",
            None,
            False,
            False,
        ),
        (
            "gmsh_sphere",
            "body_force",
            "volume",
            "gaussian",
            "particle_velocity",
            "radiation",
            3,
            "double",
            "rkl2_split",
            "sphere",
            None,
            False,
            False,
        ),
    ]
    for idx, (
        mk,
        sk,
        face,
        prof,
        obs,
        bc,
        deg,
        prec,
        integ,
        sreg,
        sens_reg,
        ml,
        ci_flag,
    ) in enumerate(hr_hex):
        _add(
            HexParityCase(
                case_id=f"hex_hr_{idx:02d}_{mk}_{sk}_{face}_{prof}_{obs}_q{deg}_{prec}_{integ}",
                mesh_kind=mk,
                source_kind=sk,
                face=face,
                spatial_profile=prof,
                observable=obs,
                bc_set=bc,
                degree=deg,
                precision=prec,
                integrator=integ,
                source_region=sreg,
                sensor_region=sens_reg,
                multi_layer_sensors=ml,
                anisotropic=(mk != "warped_fluid" and idx % 2 == 0),
                check_implicit=(
                    deg <= 2 and prec == "double" and integ == "rk4" and not mk.startswith("gmsh")
                ),
                is_ci=ci_flag,
                is_slow=(deg >= 3 and mk.startswith("gmsh")) or deg == 4,
                tags=("high_risk", "hex3d", prec, integ),
            )
        )
    return cases


STRUCTURED_2D_CASES: tuple[StructuredParityCase, ...] = tuple(_build_structured_2d_cases())
STRUCTURED_3D_CASES: tuple[StructuredParityCase, ...] = tuple(_build_structured_3d_cases())
UNSTRUCTURED_HEX_CASES: tuple[HexParityCase, ...] = tuple(_build_unstructured_hex_cases())
