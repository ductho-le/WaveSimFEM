"""Cross-engine rejection parity tests.

Verifies that any invalid configuration rejected by one engine is rejected by EVERY
engine sharing that feature with the exact same exception class.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest
from tests.verification.parity._matrix import build_box_hex_mesh
from tests.verification.parity._runner import make_pytest_param

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.geometry_spec import parse_irregular_spec
from wavesimfem.materials import structure_from_config
from wavesimfem.matrix_free import (
    build_matrix_free_model,
    build_matrix_free_model_3d,
    build_unstructured_hex_model_3d,
    run_local_mpi_3d,
    solve_matrix_free,
    solve_unstructured_hex_3d,
)
from wavesimfem.solvers import solve_explicit_csr, solve_implicit
from wavesimfem.unstructured_ops_3d import build_unstructured_model_3d


@dataclass(frozen=True)
class RejectionCase:
    """One invalid configuration tested across all engines sharing the feature."""

    case_id: str
    family: str  # 2d | 3d | hex3d
    expected_exc: type[BaseException]
    build_raw: Callable[[], dict[str, Any]]
    stage: str = "full"  # full (config->model->solve) | model_solve (bypasses parse_and_resolve_config if needed)
    is_ci: bool = False
    is_slow: bool = False


# ---------------------------------------------------------------------------
# Base valid templates (mutated by each rejection case)
# ---------------------------------------------------------------------------


def _base_2d_coupled() -> dict[str, Any]:
    return {
        "solver": {"type": "explicit", "CFL": 0.45, "duration": 2e-7, "device": "cpu"},
        "geometry": {"dimension": 2, "sensing_length": 6e-3, "absorb_length": 0.0},
        "structure": {
            "mode": "N_layers",
            "layers": [
                {
                    "name": "Al",
                    "thickness": 1.5e-3,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70e9,
                    "nu": 0.33,
                },
                {
                    "name": "Water",
                    "thickness": 1.5e-3,
                    "material_model": "fluid",
                    "fluid_formulation": "acoustic",
                    "rho": 1000.0,
                    "c": 1480.0,
                },
            ],
        },
        "acoustic_boundaries": {
            "top": "rigid",
            "bottom": "rigid",
            "left": "rigid",
            "right": "rigid",
        },
        "excitation": {
            "source_kind": "traction",
            "source_boundary": "bottom",
            "f_center": 1e6,
            "source_x": 3e-3,
        },
        "mesh": {"nx": 4, "ny_per_region": [1, 1], "degree": 2, "quadrature": "gll"},
        "sensors": {
            "n_sensors": 3,
            "sensor_y": 0.75e-3,
            "sensor_offset": -0.5e-3,
            "sensor_pitch": 0.5e-3,
            "observable": "displacement",
        },
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False},
    }


def _base_3d_coupled() -> dict[str, Any]:
    return {
        "solver": {"type": "explicit", "CFL": 0.45, "duration": 2e-7, "device": "cpu"},
        "geometry": {
            "dimension": 3,
            "sensing_length": 6e-3,
            "absorb_length": 0.0,
            "sensing_width": 6e-3,
            "absorb_width": 0.0,
        },
        "structure": {
            "mode": "N_layers",
            "layers": [
                {
                    "name": "Al",
                    "thickness": 1.2e-3,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70e9,
                    "nu": 0.33,
                },
                {
                    "name": "Steel",
                    "thickness": 1.2e-3,
                    "material_model": "isotropic",
                    "rho": 7800.0,
                    "E": 200e9,
                    "nu": 0.29,
                },
                {
                    "name": "Water",
                    "thickness": 1.2e-3,
                    "material_model": "fluid",
                    "fluid_formulation": "acoustic",
                    "rho": 1000.0,
                    "c": 1480.0,
                },
            ],
        },
        "solid_boundaries": {
            s: "free" for s in ("top", "bottom", "left", "right", "back", "front")
        },
        "acoustic_boundaries": {
            s: "rigid" for s in ("top", "bottom", "left", "right", "back", "front")
        },
        "excitation": {
            "source_kind": "traction",
            "source_boundary": "bottom",
            "spatial_profile": "gaussian",
            "f_center": 1e6,
            "source_x": 3e-3,
            "source_z": 3e-3,
        },
        "mesh": {"nx": 4, "ny_per_region": [1, 1, 1], "nz": 2, "degree": 2, "quadrature": "gll"},
        "sensors": {
            "observable": "displacement",
            "points": [[2e-3, 0.6e-3, 3e-3], [4e-3, 1.8e-3, 3e-3]],
        },
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False},
    }


def _base_hex3d_coupled() -> dict[str, Any]:
    return {
        "geometry": {"dimension": 3},
        "mesh": {
            "source": "msh",
            "file": "reject_box.msh",
            "element_type": "hex",
            "degree": 2,
            "lumping": "gll",
        },
        "structure": {
            "mode": "custom_mesh",
            "regions": [
                {
                    "name": "solid",
                    "physical_tag": 1,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70e9,
                    "nu": 0.33,
                },
                {
                    "name": "fluid",
                    "physical_tag": 2,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c_fluid": 1480.0,
                },
            ],
        },
        "solid_boundaries": {},
        "acoustic_boundaries": {},
        "absorbing_boundaries": {"type": "none"},
        "excitation": {
            "source_type": "ricker",
            "f_center": 1e6,
            "source_kind": "traction",
            "source_boundary": "bottom",
            "spatial_profile": "uniform",
            "traction_max": 1e5,
            "source_center": [2e-3, 0.0, 2e-3],
        },
        "sensors": {"points": [[2e-3, 0.75e-3, 2e-3]], "observable": "displacement"},
        "solver": {"type": "explicit", "engine": "matrix_free", "CFL": 0.45, "duration": 2e-7},
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False},
    }


def _mut(
    base_fn: Callable[[], dict[str, Any]], mutate: Callable[[dict[str, Any]], None]
) -> Callable[[], dict[str, Any]]:
    def _factory() -> dict[str, Any]:
        d = copy.deepcopy(base_fn())
        mutate(d)
        return d

    return _factory


# ---------------------------------------------------------------------------
# Rejection catalog (~45 invalid configs across 2D, 3D+MPI, and Hex3D)
# ---------------------------------------------------------------------------


def _build_rejection_cases() -> list[RejectionCase]:
    cases: list[RejectionCase] = []

    # --- 2D structured rejection parity (MF CPU vs CSR CPU vs Implicit) ---
    cases.extend(
        [
            RejectionCase(
                "rej_2d_traction_on_fluid_face",
                "2d",
                ValueError,
                _mut(
                    _base_2d_coupled, lambda d: d["excitation"].update({"source_boundary": "top"})
                ),
                is_ci=True,
            ),
            RejectionCase(
                "rej_2d_acoustic_press_on_solid_face",
                "2d",
                ValueError,
                _mut(
                    _base_2d_coupled,
                    lambda d: d["excitation"].update(
                        {
                            "source_kind": "acoustic_pressure",
                            "source_amplitude": 1e4,
                            "source_boundary": "bottom",
                        }
                    ),
                ),
            ),
            RejectionCase(
                "rej_2d_acoustic_press_on_radiation",
                "2d",
                ValueError,
                _mut(
                    _base_2d_coupled,
                    lambda d: (
                        d["acoustic_boundaries"].update({"top": "radiation"}),
                        d["excitation"].update(
                            {
                                "source_kind": "acoustic_pressure",
                                "source_amplitude": 1e4,
                                "source_boundary": "top",
                            }
                        ),
                    ),
                ),
            ),
            RejectionCase(
                "rej_2d_acoustic_press_intersects_pr",
                "2d",
                ValueError,
                _mut(
                    _base_2d_coupled,
                    lambda d: (
                        d["acoustic_boundaries"].update({"left": "pressure_release"}),
                        d["excitation"].update(
                            {
                                "source_kind": "acoustic_pressure",
                                "source_amplitude": 1e4,
                                "source_boundary": "top",
                            }
                        ),
                    ),
                ),
            ),
            RejectionCase(
                "rej_2d_acoustic_vol_with_boundary",
                "2d",
                ValueError,
                _mut(
                    _base_2d_coupled,
                    lambda d: d["excitation"].update(
                        {
                            "source_kind": "acoustic_volume",
                            "source_amplitude": 1e5,
                            "source_region": "Water",
                            "source_boundary": "top",
                        }
                    ),
                ),
            ),
            RejectionCase(
                "rej_2d_acoustic_vol_solid_region",
                "2d",
                ValueError,
                _mut(
                    _base_2d_coupled,
                    lambda d: d["excitation"].update(
                        {
                            "source_kind": "acoustic_volume",
                            "source_amplitude": 1e5,
                            "source_region": "Al",
                            "source_boundary": "auto",
                        }
                    ),
                ),
            ),
            RejectionCase(
                "rej_2d_sensor_obs_wrong_region",
                "2d",
                ValueError,
                _mut(
                    _base_2d_coupled,
                    lambda d: d["sensors"].update({"observable": "pressure", "region": "Al"}),
                ),
            ),
            RejectionCase(
                "rej_2d_sensor_y_outside_domain",
                "2d",
                ValueError,
                _mut(_base_2d_coupled, lambda d: d["sensors"].update({"sensor_y": 5.0e-3})),
            ),
            RejectionCase(
                "rej_2d_dt_exceeds_stability",
                "2d",
                ValueError,
                _mut(
                    _base_2d_coupled,
                    lambda d: d["solver"].update({"dt": 1.0e-3, "duration": 2.0e-3}),
                ),
                stage="explicit_only",
                is_ci=True,
            ),
            RejectionCase(
                "rej_2d_unknown_source_region",
                "2d",
                ValueError,
                _mut(
                    _base_2d_coupled,
                    lambda d: d["excitation"].update({"source_region": "NoSuchLayer"}),
                ),
            ),
        ]
    )

    # --- 3D structured + MPI rejection parity (MF CPU vs CSR CPU vs MPI 1x1 vs MPI 2x2) ---
    cases.extend(
        [
            RejectionCase(
                "rej_3d_traction_on_fixed_face",
                "3d",
                ValueError,
                _mut(_base_3d_coupled, lambda d: d["solid_boundaries"].update({"bottom": "fixed"})),
                is_ci=True,
            ),
            RejectionCase(
                "rej_3d_traction_along_roller_dof",
                "3d",
                ValueError,
                _mut(
                    _base_3d_coupled,
                    lambda d: (
                        d["solid_boundaries"].update({"bottom": "roller_y"}),
                        d["excitation"].update({"source_fy": 1.0}),
                    ),
                ),
            ),
            RejectionCase(
                "rej_3d_traction_on_periodic_face",
                "3d",
                ValueError,
                _mut(
                    _base_3d_coupled,
                    lambda d: (
                        d["solid_boundaries"].update({"left": "periodic", "right": "periodic"}),
                        d["acoustic_boundaries"].update({"left": "periodic", "right": "periodic"}),
                        d["excitation"].update({"source_boundary": "left", "source_x": 0.0}),
                    ),
                ),
            ),
            RejectionCase(
                "rej_3d_periodic_odd_nx",
                "3d",
                ValueError,
                _mut(
                    _base_3d_coupled,
                    lambda d: (
                        d["mesh"].update({"nx": 3}),
                        d["solid_boundaries"].update({"left": "periodic", "right": "periodic"}),
                        d["acoustic_boundaries"].update({"left": "periodic", "right": "periodic"}),
                        d["excitation"].update({"spatial_profile": "uniform"}),
                    ),
                ),
                is_ci=True,
            ),
            RejectionCase(
                "rej_3d_periodic_nonzero_sponge",
                "3d",
                ValueError,
                _mut(
                    _base_3d_coupled,
                    lambda d: (
                        d["geometry"].update({"absorb_length": 1e-3}),
                        d["solid_boundaries"].update({"left": "periodic", "right": "periodic"}),
                        d["acoustic_boundaries"].update({"left": "periodic", "right": "periodic"}),
                        d["excitation"].update({"spatial_profile": "uniform"}),
                    ),
                ),
            ),
            RejectionCase(
                "rej_3d_periodic_mismatched_phases",
                "3d",
                ValueError,
                _mut(
                    _base_3d_coupled,
                    lambda d: (
                        d["solid_boundaries"].update({"left": "periodic", "right": "periodic"}),
                        d["excitation"].update({"spatial_profile": "uniform"}),
                    ),
                ),
            ),
            RejectionCase(
                "rej_3d_periodic_vertical_face",
                "3d",
                ValueError,
                _mut(
                    _base_3d_coupled,
                    lambda d: d["solid_boundaries"].update(
                        {"top": "periodic", "bottom": "periodic"}
                    ),
                ),
            ),
            RejectionCase(
                "rej_3d_periodic_piston_overlaps_seam",
                "3d",
                ValueError,
                _mut(
                    _base_3d_coupled,
                    lambda d: (
                        d["solid_boundaries"].update({"left": "periodic", "right": "periodic"}),
                        d["acoustic_boundaries"].update({"left": "periodic", "right": "periodic"}),
                        d["excitation"].update(
                            {"spatial_profile": "piston", "piston_radius": 3.5e-3}
                        ),
                    ),
                ),
            ),
            RejectionCase(
                "rej_3d_periodic_gaussian_slow_decay",
                "3d",
                ValueError,
                _mut(
                    _base_3d_coupled,
                    lambda d: (
                        d["solid_boundaries"].update({"left": "periodic", "right": "periodic"}),
                        d["acoustic_boundaries"].update({"left": "periodic", "right": "periodic"}),
                        d["excitation"].update(
                            {"spatial_profile": "gaussian", "excitation_width": 2.5e-3}
                        ),
                    ),
                ),
            ),
            RejectionCase(
                "rej_3d_acoustic_vol_piston_profile",
                "3d",
                ValueError,
                _mut(
                    _base_3d_coupled,
                    lambda d: d["excitation"].update(
                        {
                            "source_kind": "acoustic_volume",
                            "source_amplitude": 1e5,
                            "source_boundary": "auto",
                            "source_region": "Water",
                            "spatial_profile": "piston",
                            "piston_radius": 0.5e-3,
                        }
                    ),
                ),
            ),
            RejectionCase(
                "rej_3d_acoustic_vol_source_y_outside_region",
                "3d",
                ValueError,
                _mut(
                    _base_3d_coupled,
                    lambda d: d["excitation"].update(
                        {
                            "source_kind": "acoustic_volume",
                            "source_amplitude": 1e5,
                            "source_boundary": "auto",
                            "source_region": "Water",
                            "source_y": 0.5e-3,
                        }
                    ),
                ),
            ),
            RejectionCase(
                "rej_3d_lateral_source_y_outside_region",
                "3d",
                ValueError,
                _mut(
                    _base_3d_coupled,
                    lambda d: d["excitation"].update(
                        {
                            "source_kind": "traction",
                            "source_boundary": "left",
                            "source_x": 0.0,
                            "source_region": "Al",
                            "source_y": 2.0e-3,  # lies in Steel, outside Al [0, 1.2e-3]
                        }
                    ),
                ),
                is_ci=True,
            ),
            RejectionCase(
                "rej_3d_acoustic_press_intersects_pr",
                "3d",
                ValueError,
                _mut(
                    _base_3d_coupled,
                    lambda d: (
                        d["acoustic_boundaries"].update({"front": "pressure_release"}),
                        d["excitation"].update(
                            {
                                "source_kind": "acoustic_pressure",
                                "source_amplitude": 1e4,
                                "source_boundary": "top",
                            }
                        ),
                    ),
                ),
            ),
            RejectionCase(
                "rej_3d_sensor_points_mixed_phase",
                "3d",
                ValueError,
                _mut(
                    _base_3d_coupled,
                    lambda d: d["sensors"].update(
                        {
                            "observable": "displacement",
                            "points": [[2e-3, 0.6e-3, 3e-3], [4e-3, 3.0e-3, 3e-3]],
                        }
                    ),
                ),
            ),
            RejectionCase(
                "rej_3d_sensor_points_outside_domain",
                "3d",
                ValueError,
                _mut(
                    _base_3d_coupled,
                    lambda d: d["sensors"].update({"points": [[2e-3, 0.6e-3, 9.0e-3]]}),
                ),
            ),
            RejectionCase(
                "rej_3d_piston_missing_radius",
                "3d",
                ValueError,
                _mut(
                    _base_3d_coupled,
                    lambda d: d["excitation"].update({"spatial_profile": "piston"}),
                ),
            ),
            RejectionCase(
                "rej_3d_dt_exceeds_stability",
                "3d",
                ValueError,
                _mut(
                    _base_3d_coupled,
                    lambda d: d["solver"].update({"dt": 1.0e-3, "duration": 2.0e-3}),
                ),
                stage="explicit_only",
            ),
            RejectionCase(
                "rej_3d_interface_source_non_interface_y",
                "3d",
                ValueError,
                _mut(
                    _base_3d_coupled,
                    lambda d: d["excitation"].update(
                        {"source_boundary": "interface", "source_y": 0.6e-3}
                    ),
                ),
            ),
            RejectionCase(
                "rej_3d_acoustic_nacc_on_radiation",
                "3d",
                ValueError,
                _mut(
                    _base_3d_coupled,
                    lambda d: (
                        d["acoustic_boundaries"].update({"top": "radiation"}),
                        d["excitation"].update(
                            {
                                "source_kind": "acoustic_normal_acceleration",
                                "source_amplitude": 1e4,
                                "source_boundary": "top",
                            }
                        ),
                    ),
                ),
            ),
            RejectionCase(
                "rej_3d_zero_traction_direction",
                "3d",
                ValueError,
                _mut(
                    _base_3d_coupled,
                    lambda d: d["excitation"].update(
                        {"source_fx": 0.0, "source_fy": 0.0, "source_fz": 0.0}
                    ),
                ),
            ),
        ]
    )

    # --- Unstructured 3D Hex rejection parity (UHex3D vs UCSR on identical hex27 mesh) ---
    cases.extend(
        [
            RejectionCase(
                "rej_hex_source_region_disjoint_from_boundary",
                "hex3d",
                ValueError,
                _mut(
                    _base_hex3d_coupled,
                    lambda d: d["excitation"].update(
                        {
                            "source_kind": "traction",
                            "source_boundary": "top",
                            "source_region": "solid",
                        }
                    ),
                ),
                is_ci=True,
            ),
            RejectionCase(
                "rej_hex_sensor_outside_mesh",
                "hex3d",
                ValueError,
                _mut(
                    _base_hex3d_coupled,
                    lambda d: d["sensors"].update({"points": [[5.5e-3, 0.75e-3, 2e-3]]}),
                ),
                is_ci=True,
            ),
            RejectionCase(
                "rej_hex_sensor_outside_selected_region",
                "hex3d",
                ValueError,
                _mut(
                    _base_hex3d_coupled,
                    lambda d: d["sensors"].update(
                        {
                            "points": [[2e-3, 2.25e-3, 2e-3]],
                            "observable": "displacement",
                            "region": "solid",
                        }
                    ),
                ),
            ),
            RejectionCase(
                "rej_hex_acoustic_press_on_radiation",
                "hex3d",
                ValueError,
                _mut(
                    _base_hex3d_coupled,
                    lambda d: (
                        d["acoustic_boundaries"].update({"top": "radiation"}),
                        d["excitation"].update(
                            {
                                "source_kind": "acoustic_pressure",
                                "source_amplitude": 1e4,
                                "source_boundary": "top",
                                "source_center": [2e-3, 3e-3, 2e-3],
                            }
                        ),
                    ),
                ),
            ),
            RejectionCase(
                "rej_hex_acoustic_press_intersects_pr",
                "hex3d",
                ValueError,
                _mut(
                    _base_hex3d_coupled,
                    lambda d: (
                        d["acoustic_boundaries"].update({"left": "pressure_release"}),
                        d["excitation"].update(
                            {
                                "source_kind": "acoustic_pressure",
                                "source_amplitude": 1e4,
                                "source_boundary": "top",
                                "source_center": [2e-3, 3e-3, 2e-3],
                            }
                        ),
                    ),
                ),
            ),
            RejectionCase(
                "rej_hex_acoustic_nacc_on_pr",
                "hex3d",
                ValueError,
                _mut(
                    _base_hex3d_coupled,
                    lambda d: (
                        d["acoustic_boundaries"].update({"top": "pressure_release"}),
                        d["excitation"].update(
                            {
                                "source_kind": "acoustic_normal_acceleration",
                                "source_amplitude": 1e4,
                                "source_boundary": "top",
                                "source_center": [2e-3, 3e-3, 2e-3],
                            }
                        ),
                    ),
                ),
            ),
            RejectionCase(
                "rej_hex_periodic_solid_bc",
                "hex3d",
                ValueError,
                _mut(
                    _base_hex3d_coupled,
                    lambda d: d["solid_boundaries"].update(
                        {"left": "periodic", "right": "periodic"}
                    ),
                ),
            ),
            RejectionCase(
                "rej_hex_periodic_fluid_bc",
                "hex3d",
                ValueError,
                _mut(
                    _base_hex3d_coupled,
                    lambda d: d["acoustic_boundaries"].update(
                        {"left": "periodic", "right": "periodic"}
                    ),
                ),
            ),
            RejectionCase(
                "rej_hex_traction_on_fluid_boundary",
                "hex3d",
                ValueError,
                _mut(
                    _base_hex3d_coupled,
                    lambda d: d["excitation"].update(
                        {
                            "source_kind": "traction",
                            "source_boundary": "top",
                            "source_center": [2e-3, 3e-3, 2e-3],
                        }
                    ),
                ),
            ),
            RejectionCase(
                "rej_hex_acoustic_nacc_on_solid_boundary",
                "hex3d",
                ValueError,
                _mut(
                    _base_hex3d_coupled,
                    lambda d: d["excitation"].update(
                        {
                            "source_kind": "acoustic_normal_acceleration",
                            "source_amplitude": 1e4,
                            "source_boundary": "bottom",
                            "source_center": [2e-3, 0.0, 2e-3],
                        }
                    ),
                ),
            ),
            RejectionCase(
                "rej_hex_source_region_wrong_phase",
                "hex3d",
                ValueError,
                _mut(
                    _base_hex3d_coupled,
                    lambda d: d["excitation"].update({"source_region": "fluid"}),
                ),
            ),
            RejectionCase(
                "rej_hex_obs_incompatible_with_sensor_region",
                "hex3d",
                ValueError,
                _mut(
                    _base_hex3d_coupled,
                    lambda d: d["sensors"].update({"observable": "pressure", "region": "solid"}),
                ),
            ),
            RejectionCase(
                "rej_hex_unknown_boundary_group",
                "hex3d",
                ValueError,
                _mut(
                    _base_hex3d_coupled,
                    lambda d: d["excitation"].update({"source_boundary": "nonexistent_face"}),
                ),
            ),
            RejectionCase(
                "rej_hex_dt_exceeds_stability",
                "hex3d",
                ValueError,
                _mut(
                    _base_hex3d_coupled,
                    lambda d: d["solver"].update({"dt": 1.0e-2, "duration": 2.0e-2}),
                ),
                stage="explicit_only",
            ),
            RejectionCase(
                "rej_hex_piston_missing_radius",
                "hex3d",
                ValueError,
                _mut(
                    _base_hex3d_coupled,
                    lambda d: d["excitation"].update({"spatial_profile": "piston"}),
                ),
            ),
            # Resolved PARITY-01 regressions: UHex3D vs UCSR boundary-group validation parity
            RejectionCase(
                "rej_hex_fluid_bc_on_solid_only_face",
                "hex3d",
                ValueError,
                _mut(
                    _base_hex3d_coupled,
                    lambda d: d["acoustic_boundaries"].update({"bottom": "radiation"}),
                ),
            ),
            RejectionCase(
                "rej_hex_solid_bc_on_fluid_only_face",
                "hex3d",
                ValueError,
                _mut(_base_hex3d_coupled, lambda d: d["solid_boundaries"].update({"top": "fixed"})),
            ),
            RejectionCase(
                "rej_hex_unknown_free_or_rigid_bc_group",
                "hex3d",
                ValueError,
                _mut(
                    _base_hex3d_coupled,
                    lambda d: d["solid_boundaries"].update({"nonexistent_bc": "free"}),
                ),
            ),
        ]
    )
    return cases


REJECTION_CASES: tuple[RejectionCase, ...] = tuple(_build_rejection_cases())

_HEX_REJECT_MESH = build_box_hex_mesh(
    nx=2,
    ny_per_region=[1, 1],
    nz=2,
    lx=4.0e-3,
    thicknesses=[1.5e-3, 1.5e-3],
    lz=4.0e-3,
    region_names=["solid", "fluid"],
    degree=2,
    warp=0.0,
)


def _run_engine_expect_error(fn: Callable[[], Any]) -> type[BaseException] | None:
    try:
        fn()
    except BaseException as exc:
        return type(exc)
    return None


@pytest.mark.ci
def test_base_rejection_templates_are_valid() -> None:
    """Every base template in test_rejection_parity resolves and solves cleanly unmutated."""
    from tests.verification.parity._runner import compute_history_rel_error

    # 2D base template
    c2 = parse_and_resolve_config(custom_cfg=_base_2d_coupled())
    m2 = build_matrix_free_model(c2)
    r2 = solve_matrix_free(m2, device="cpu", quiet=True)
    _, pk2 = compute_history_rel_error(r2, r2)
    assert pk2 > 0.0

    # 3D base template
    c3 = parse_and_resolve_config(custom_cfg=_base_3d_coupled())
    m3 = build_matrix_free_model_3d(c3)
    r3 = solve_matrix_free(m3, device="cpu", quiet=True)
    _, pk3 = compute_history_rel_error(r3, r3)
    assert pk3 > 0.0

    # Hex3D base template
    ch = parse_and_resolve_config(custom_cfg=_base_hex3d_coupled())
    sh = structure_from_config(ch)
    sph = parse_irregular_spec(ch, list(sh["all_regions"]))
    mh = build_unstructured_hex_model_3d(ch, sh, sph, _HEX_REJECT_MESH)
    rh = solve_unstructured_hex_3d(mh, device="cpu", quiet=True)
    _, pkh = compute_history_rel_error(rh, rh)
    assert pkh > 0.0


@pytest.mark.parametrize(
    "case",
    [make_pytest_param(c, scope="reject") for c in REJECTION_CASES],
)
def test_cross_engine_rejection_parity(case: RejectionCase) -> None:
    """Every engine sharing a feature rejects the same invalid config with the same error class."""
    raw = case.build_raw()
    if case.stage == "explicit_only":
        # Solver-stage rejection cases (e.g. dt > stability limit) MUST pass config resolution
        # first so we truly test solver rejection parity rather than a broken config template.
        parse_and_resolve_config(custom_cfg=copy.deepcopy(raw))
    results: dict[str, type[BaseException] | None] = {}

    if case.family == "2d":

        def _run_2d_mf() -> None:
            c = parse_and_resolve_config(custom_cfg=copy.deepcopy(raw))
            m = build_matrix_free_model(c)
            solve_matrix_free(m, device="cpu", quiet=True)

        def _run_2d_csr() -> None:
            c = parse_and_resolve_config(custom_cfg=copy.deepcopy(raw))
            m = build_matrix_free_model(c)
            solve_explicit_csr(m, device="cpu", quiet=True)

        results["mf_cpu"] = _run_engine_expect_error(_run_2d_mf)
        results["csr_cpu"] = _run_engine_expect_error(_run_2d_csr)
        if case.stage != "explicit_only":

            def _run_2d_imp() -> None:
                r_imp = copy.deepcopy(raw)
                r_imp["solver"] = {
                    "type": "implicit",
                    "dt": 1e-7,
                    "duration": 2e-7,
                    "device": "cpu",
                }
                c = parse_and_resolve_config(custom_cfg=r_imp)
                m = build_matrix_free_model(c)
                solve_implicit(m, device="cpu", quiet=True)

            results["implicit"] = _run_engine_expect_error(_run_2d_imp)

    elif case.family == "3d":

        def _run_3d_mf() -> None:
            c = parse_and_resolve_config(custom_cfg=copy.deepcopy(raw))
            m = build_matrix_free_model_3d(c)
            solve_matrix_free(m, device="cpu", quiet=True)

        def _run_3d_csr() -> None:
            c = parse_and_resolve_config(custom_cfg=copy.deepcopy(raw))
            m = build_matrix_free_model_3d(c)
            solve_explicit_csr(m, device="cpu", quiet=True)

        def _run_3d_mpi1() -> None:
            c = parse_and_resolve_config(custom_cfg=copy.deepcopy(raw))
            run_local_mpi_3d(c, mpi_grid=(1, 1), device="cpu", quiet=True)

        def _run_3d_mpi2() -> None:
            c = parse_and_resolve_config(custom_cfg=copy.deepcopy(raw))
            run_local_mpi_3d(c, mpi_grid=(2, 2), device="cpu", quiet=True)

        results["mf_cpu"] = _run_engine_expect_error(_run_3d_mf)
        results["csr_cpu"] = _run_engine_expect_error(_run_3d_csr)
        results["mpi_1x1"] = _run_engine_expect_error(_run_3d_mpi1)
        results["mpi_2x2"] = _run_engine_expect_error(_run_3d_mpi2)
        if case.stage != "explicit_only":

            def _run_3d_imp() -> None:
                r_imp = copy.deepcopy(raw)
                r_imp["solver"] = {
                    "type": "implicit",
                    "dt": 1e-7,
                    "duration": 2e-7,
                    "device": "cpu",
                }
                c = parse_and_resolve_config(custom_cfg=r_imp)
                m = build_matrix_free_model_3d(c)
                solve_implicit(m, device="cpu", quiet=True)

            results["implicit"] = _run_engine_expect_error(_run_3d_imp)

    elif case.family == "hex3d":

        def _run_uhex() -> None:
            r_u = copy.deepcopy(raw)
            r_u["solver"]["engine"] = "matrix_free"
            c = parse_and_resolve_config(custom_cfg=r_u)
            s = structure_from_config(c)
            sp = parse_irregular_spec(c, list(s["all_regions"]))
            m = build_unstructured_hex_model_3d(c, s, sp, _HEX_REJECT_MESH)
            solve_unstructured_hex_3d(m, device="cpu", quiet=True)

        def _run_ucsr() -> None:
            r_c = copy.deepcopy(raw)
            r_c["solver"]["engine"] = "csr"
            c = parse_and_resolve_config(custom_cfg=r_c)
            s = structure_from_config(c)
            sp = parse_irregular_spec(c, list(s["all_regions"]))
            m = build_unstructured_model_3d(c, s, sp, _HEX_REJECT_MESH)
            solve_explicit_csr(m, device="cpu", quiet=True)

        results["uhex_cpu"] = _run_engine_expect_error(_run_uhex)
        results["ucsr_cpu"] = _run_engine_expect_error(_run_ucsr)
    else:
        raise ValueError(f"Unknown rejection family {case.family!r}")

    # Every engine MUST raise, and every engine MUST raise the same error class!
    accepted = [eng for eng, exc_cls in results.items() if exc_cls is None]
    assert not accepted, (
        f"[{case.case_id}] Engine(s) {accepted} accepted invalid config; outcomes={results}"
    )
    unique_classes = set(results.values())
    assert len(unique_classes) == 1, (
        f"[{case.case_id}] Error-class mismatch across engines: {results}"
    )
    actual_cls = next(iter(unique_classes))
    assert actual_cls is not None and issubclass(actual_cls, case.expected_exc), (
        f"[{case.case_id}] Expected {case.expected_exc.__name__}, got {actual_cls}"
    )
