#!/usr/bin/env python3
"""Generate and verify CPU FP64 golden regression archives for WaveSimFEM (WS0 / Gate G5).

Runs every shipped ``configs/*.yaml`` (with deterministic CPU speed overrides) plus
40 small feature-combination configurations on CPU FP64. Every case is executed twice
in fresh isolated subprocesses to verify cross-process bit-identity:

- Bit-identical cases are recorded with ``determinism: "bit_identical"`` and asserted
  with ``np.array_equal`` in ``tests/verification/test_golden.py``.
- Every unstructured Gmsh case freezes its ``.msh`` file under
  ``tests/golden/meshes/`` and verifies bit-identity from the frozen mesh so
  golden replay is deterministic across Linux, macOS, Windows, and Gmsh versions.
- Any case that still shows sub-``1e-12`` floating-point drift is recorded with
  ``determinism: "rtol"`` (``rtol: 1e-12``) and an explicit ``tolerance_reason``.

Usage::

    python tools/make_goldens.py
    python tools/make_goldens.py --validate-only
    python tools/make_goldens.py --only feat_2d_solid_q1_csr_rk4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_DIR = REPO_ROOT / "tests" / "golden"
DATA_DIR = GOLDEN_DIR / "data"
MESH_DIR = GOLDEN_DIR / "meshes"
MANIFEST_PATH = GOLDEN_DIR / "manifest.json"
DEFAULT_MAX_SAMPLES = 64
SLOW_THRESHOLD_SECONDS = 2.0
MAX_TOTAL_BYTES = 20 * 1024 * 1024  # 20 MB hard cap

GOLDEN_THREAD_ENV: dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
GOLDEN_BLAS_THREADS = 1

CI_CASE_IDS = frozenset(
    {
        "feat_2d_solid_q1_csr_rk4",
        "feat_2d_solid_q2_mf_rk4",
        "feat_2d_fluid_q2_mf_cd2",
        "feat_2d_coupled_q2_csr_rk4",
        "feat_3d_solid_q1_mf_rk4",
    }
)
LOCAL_ONLY_CASE_IDS = frozenset({"cfg_09_plate_poroelastic_bone"})


@dataclass(frozen=True)
class GoldenCaseSpec:
    """Definition of one CPU FP64 golden regression case."""

    case_id: str
    group: str  # "shipped_config" | "feature_matrix"
    description: str
    config_file: str | None = None  # repo-relative path for shipped configs
    overrides: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] | None = None  # full config dict for feature_matrix cases
    requires_gmsh: bool = False
    max_samples: int = DEFAULT_MAX_SAMPLES


def _aniso_3d_voigt(scale_x: float = 1.25, scale_z: float = 0.88) -> list[list[float]]:
    from wavesimfem.constitutive_3d import (
        bunge_zxz_rotation_matrix,
        isotropic_voigt_3d,
        rotate_voigt_3d,
    )

    c_mat = isotropic_voigt_3d(60.0e9, 0.31)
    c_mat[0, 0] *= scale_x
    c_mat[2, 2] *= scale_z
    c_rot = rotate_voigt_3d(c_mat, bunge_zxz_rotation_matrix(22.0, 15.0, 10.0))
    return c_rot.tolist()


def _visco_3d_cv(scale: float = 3.0e3) -> list[list[float]]:
    from wavesimfem.constitutive_3d import isotropic_voigt_3d

    return isotropic_voigt_3d(scale, 0.30).tolist()


def _shipped_config_cases() -> list[GoldenCaseSpec]:
    """Build golden specs for every configs/*.yaml with deterministic CPU speed overrides."""
    override_table: dict[str, tuple[dict[str, Any], bool, str]] = {
        "template.yaml": (
            {
                "nx": 120,
                "ny_per_region": [3],
                "n_sensors": 21,
                "sensor_offset": 0.005,
                "sensor_pitch": 0.002,
                "duration": 6.0e-6,
            },
            False,
            "Shipped template.yaml: 2D 1 mm Al plate Q2 CSR explicit",
        ),
        "01_plate_aluminum_lamb.yaml": (
            {
                "nx": 140,
                "ny_per_region": [4],
                "n_sensors": 21,
                "sensor_offset": 0.008,
                "sensor_pitch": 0.002,
                "duration": 6.0e-6,
            },
            False,
            "Shipped 01_plate_aluminum_lamb.yaml: 2D 3 mm Al Lamb plate",
        ),
        "02_plate_cfrp.yaml": (
            {
                "nx": 140,
                "ny_per_region": [1, 1, 1, 1, 1, 1, 1, 1],
                "n_sensors": 21,
                "sensor_offset": 0.006,
                "sensor_pitch": 0.002,
                "duration": 4.0e-6,
            },
            False,
            "Shipped 02_plate_cfrp.yaml: 2D 8-ply anisotropic CFRP cross-ply",
        ),
        "03_halfspace_steel_rayleigh.yaml": (
            {
                "nx": 110,
                "ny_per_region": [12],
                "n_sensors": 21,
                "sensor_offset": 0.006,
                "sensor_pitch": 0.002,
                "duration": 5.0e-6,
            },
            False,
            "Shipped 03_halfspace_steel_rayleigh.yaml: 2D steel halfspace Rayleigh",
        ),
        "04_plate_on_halfspace_soil_bedrock.yaml": (
            {
                "nx": 100,
                "ny_per_region": [8, 4],
                "n_sensors": 21,
                "sensor_offset": 12.0,
                "sensor_pitch": 4.0,
                "duration": 0.25,
            },
            False,
            "Shipped 04_plate_on_halfspace_soil_bedrock.yaml: 2D seismic soil-bedrock",
        ),
        "05_layers_bone_qus.yaml": (
            {
                "nx": 110,
                "ny_per_region": [2, 4, 2],
                "n_sensors": 21,
                "sensor_offset": 0.005,
                "sensor_pitch": 0.002,
                "duration": 6.0e-6,
            },
            False,
            "Shipped 05_layers_bone_qus.yaml: 2D marrow-bone-tissue viscoelastic coupled",
        ),
        "06_plate_in_halfspaces_immersed_water.yaml": (
            {
                "nx": 100,
                "ny_per_region": [6, 2, 6],
                "n_sensors": 21,
                "sensor_offset": 0.005,
                "sensor_pitch": 0.002,
                "duration": 5.0e-6,
            },
            False,
            "Shipped 06_plate_in_halfspaces_immersed_water.yaml: 2D immersed Al plate",
        ),
        "07_fluid_acoustic.yaml": (
            {
                "nx": 140,
                "ny_per_region": [6],
                "n_sensors": 21,
                "sensor_offset": 0.005,
                "sensor_pitch": 0.001,
                "duration": 8.0e-6,
            },
            False,
            "Shipped 07_fluid_acoustic.yaml: 2D pure water acoustic channel",
        ),
        "08_fluid_solid_acoustic.yaml": (
            {
                "nx": 120,
                "ny_per_region": [14, 2],
                "n_sensors": 21,
                "sensor_offset": 0.005,
                "sensor_pitch": 0.002,
                "duration": 5.0e-6,
            },
            False,
            "Shipped 08_fluid_solid_acoustic.yaml: 2D Al plate on water halfspace",
        ),
        "09_plate_poroelastic_bone.yaml": (
            {
                "nx": 60,
                "ny_per_region": [4],
                "n_sensors": 21,
                "sensor_offset": 0.006,
                "sensor_pitch": 0.002,
                "duration": 10.0e-6,
            },
            False,
            "Shipped 09_plate_poroelastic_bone.yaml: 2D Biot-JKD cancellous bone plate",
        ),
        "10_cylinder_faran_scattering.yaml": (
            {
                "parametric": {
                    "h_cylinder": 0.0025,
                    "h_fluid": 0.003,
                    "h_outer": 0.0055,
                },
                "duration": 7.0e-6,
            },
            True,
            "Shipped 10_cylinder_faran_scattering.yaml: 2D curved Q2 cylinder scattering",
        ),
        "11_plate_3d_aluminum_lamb_sh.yaml": (
            {
                "nx": 10,
                "nz": 8,
                "ny_per_region": [1],
                "n_sensors": 9,
                "sensor_offset": 0.008,
                "sensor_pitch": 0.003,
                "duration": 4.0e-6,
            },
            False,
            "Shipped 11_plate_3d_aluminum_lamb_sh.yaml: 3D Q3 GLL Al Lamb/SH plate",
        ),
        "12_plate_3d_cfrp_anisotropic.yaml": (
            {
                "nx": 4,
                "nz": 4,
                "ny_per_region": [1, 1, 1, 1, 1, 1, 1, 1],
                "sensor_layout": {
                    "type": "grid",
                    "origin": [0.032, 0.002, 0.032],
                    "axis1": [0.020, 0.0, 0.0],
                    "axis2": [0.0, 0.0, 0.020],
                    "n1": 5,
                    "n2": 5,
                },
                "duration": 1.2e-6,
            },
            False,
            "Shipped 12_plate_3d_cfrp_anisotropic.yaml: 3D 8-ply Bond-rotated CFRP Q3",
        ),
        "13_immersed_plate_3d_water.yaml": (
            {
                "nx": 8,
                "nz": 6,
                "ny_per_region": [2, 1, 2],
                "n_sensors": 9,
                "sensor_offset": 0.005,
                "sensor_pitch": 0.002,
                "duration": 4.0e-6,
            },
            False,
            "Shipped 13_immersed_plate_3d_water.yaml: 3D immersed Al plate in water Q3",
        ),
        "14_sphere_3d_faran_scattering.yaml": (
            {
                "parametric": {
                    "h_sphere": 0.0045,
                    "h_fluid": 0.0055,
                    "h_outer": 0.0095,
                },
                "duration": 6.0e-6,
            },
            True,
            "Shipped 14_sphere_3d_faran_scattering.yaml: 3D Tet15-CJT sphere scattering",
        ),
        "15_plate_3d_penny_crack.yaml": (
            {
                "parametric": {
                    "h_mesh": 0.0055,
                    "h_defect": 0.003,
                },
                "duration": 2.5e-6,
            },
            True,
            "Shipped 15_plate_3d_penny_crack.yaml: 3D Tet15-CJT penny crack + LTS",
        ),
    }

    configs_dir = REPO_ROOT / "configs"
    found = sorted(p.name for p in configs_dir.glob("*.yaml"))
    missing = [name for name in found if name not in override_table]
    if missing:
        raise RuntimeError(f"configs/*.yaml files missing from override_table: {missing}")

    cases: list[GoldenCaseSpec] = []
    for name in found:
        overrides, req_gmsh, desc = override_table[name]
        stem = Path(name).stem
        cases.append(
            GoldenCaseSpec(
                case_id=f"cfg_{stem}",
                group="shipped_config",
                description=desc,
                config_file=f"configs/{name}",
                overrides=overrides,
                requires_gmsh=req_gmsh,
            )
        )
    return cases


def _feature_matrix_cases() -> list[GoldenCaseSpec]:
    """40 small feature-combination cases spanning all dimensions, sources, BCs, engines, integrators."""
    c3d_aniso = _aniso_3d_voigt()
    cv3d = _visco_3d_cv(4.0e3)
    cv3d_stiff = _visco_3d_cv(8.0e4)

    cases: list[GoldenCaseSpec] = [
        # --- 1..5: 5 smallest CI cases ---
        GoldenCaseSpec(
            case_id="feat_2d_solid_q1_csr_rk4",
            group="feature_matrix",
            description="2D isotropic solid Q1 CSR RK4 displacement lossless (alpha=beta=0)",
            config={
                "geometry": {"sensing_length": 0.014, "absorb_length": 0.002},
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "al",
                        "thickness": 0.002,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                },
                "mesh": {"nx": 20, "ny_per_region": [3], "degree": 1},
                "excitation": {
                    "source_kind": "traction",
                    "source_type": "ricker",
                    "f_center": 500.0e3,
                    "traction_max": 1.0e6,
                    "source_x": 0.006,
                    "excitation_width": 0.002,
                    "source_fx": 0.5,
                    "source_fy": 1.0,
                },
                "sensors": {
                    "observable": "displacement",
                    "n_sensors": 5,
                    "sensor_offset": 0.002,
                    "sensor_pitch": 0.002,
                    "sensor_y": 0.002,
                },
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "solver": {
                    "type": "explicit",
                    "engine": "csr",
                    "integrator": "rk4",
                    "CFL": 0.7,
                    "duration": 2.5e-6,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_2d_solid_q2_mf_rk4",
            group="feature_matrix",
            description="2D isotropic solid Q2 exact matrix_free RK4 tone_burst velocity",
            config={
                "geometry": {"sensing_length": 0.016, "absorb_length": 0.004},
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "al",
                        "thickness": 0.002,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                },
                "mesh": {"nx": 16, "ny_per_region": [2], "degree": 2, "quadrature": "exact"},
                "excitation": {
                    "source_kind": "traction",
                    "source_type": "tone_burst",
                    "n_cycles": 3,
                    "f_center": 500.0e3,
                    "traction_max": 1.0e6,
                    "source_x": 0.008,
                    "excitation_width": 0.002,
                    "source_fx": 0.2,
                    "source_fy": -1.0,
                },
                "sensors": {
                    "observable": "velocity",
                    "n_sensors": 5,
                    "sensor_offset": 0.002,
                    "sensor_pitch": 0.002,
                    "sensor_y": 0.002,
                },
                "absorbing_boundaries": {"alpha": 1.0e5, "beta": 0.0},
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "CFL": 0.7,
                    "duration": 2.5e-6,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_2d_fluid_q2_mf_cd2",
            group="feature_matrix",
            description="2D pure fluid Q2 matrix_free central_diff acoustic_normal_acceleration pressure radiation",
            config={
                "geometry": {"sensing_length": 0.012, "absorb_length": 0.002},
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "water",
                        "thickness": 0.004,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                },
                "acoustic_boundaries": {
                    "top": "rigid",
                    "bottom": "radiation",
                    "left": "radiation",
                    "right": "radiation",
                },
                "mesh": {"nx": 14, "ny_per_region": [4], "degree": 2},
                "excitation": {
                    "source_kind": "acoustic_normal_acceleration",
                    "source_boundary": "top",
                    "source_type": "ricker",
                    "f_center": 500.0e3,
                    "source_amplitude": 1.0e5,
                    "source_x": 0.006,
                    "excitation_width": 0.002,
                },
                "sensors": {
                    "observable": "pressure",
                    "region": "water",
                    "n_sensors": 5,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0015,
                    "sensor_y": 0.002,
                },
                "absorbing_boundaries": {"alpha": 1.0e5, "beta": 0.0},
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "central_diff",
                    "step_bound": "certified",
                    "CFL": 0.6,
                    "duration": 3.5e-6,
                    "record_energy": True,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_2d_coupled_q2_csr_rk4",
            group="feature_matrix",
            description="2D coupled solid+fluid Q2 CSR RK4 acoustic_volume particle_velocity pressure_release",
            config={
                "geometry": {"sensing_length": 0.012, "absorb_length": 0.002},
                "structure": {
                    "mode": "N_layers",
                    "layers": [
                        {
                            "name": "plate",
                            "thickness": 0.0015,
                            "material_model": "isotropic",
                            "rho": 2700.0,
                            "E": 70.0e9,
                            "nu": 0.33,
                        },
                        {
                            "name": "water",
                            "thickness": 0.003,
                            "material_model": "fluid",
                            "rho": 1000.0,
                            "c": 1500.0,
                        },
                    ],
                },
                "acoustic_boundaries": {
                    "top": "pressure_release",
                    "bottom": "rigid",
                    "left": "rigid",
                    "right": "radiation",
                },
                "mesh": {"nx": 12, "ny_per_region": [2, 3], "degree": 2},
                "excitation": {
                    "source_kind": "acoustic_volume",
                    "source_region": "water",
                    "source_type": "ricker",
                    "f_center": 500.0e3,
                    "source_amplitude": 1.0e6,
                    "source_x": 0.006,
                    "excitation_width": 0.002,
                },
                "sensors": {
                    "observable": "particle_velocity",
                    "region": "water",
                    "n_sensors": 4,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0015,
                    "sensor_y": 0.003,
                },
                "absorbing_boundaries": {"alpha": 5.0e4, "beta": 0.0},
                "solver": {
                    "type": "explicit",
                    "engine": "csr",
                    "integrator": "rk4",
                    "CFL": 0.7,
                    "duration": 3.0e-6,
                    "record_energy": True,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_solid_q1_mf_rk4",
            group="feature_matrix",
            description="3D isotropic solid Q1 GLL matrix_free RK4 fixed+roller_z displacement",
            config={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.012,
                    "absorb_length": 0.0,
                    "sensing_width": 0.010,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "plate",
                        "thickness": 0.003,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                },
                "solid_boundaries": {
                    "top": "free",
                    "bottom": "fixed",
                    "left": "free",
                    "right": "free",
                    "back": "roller_z",
                    "front": "free",
                },
                "mesh": {"nx": 6, "nz": 5, "ny_per_region": [2], "degree": 1, "quadrature": "gll"},
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "top",
                    "source_type": "ricker",
                    "f_center": 500.0e3,
                    "traction_max": 1.0e6,
                    "source_x": 0.004,
                    "source_z": 0.005,
                    "excitation_width": 0.0025,
                    "source_fx": 0.3,
                    "source_fy": -1.0,
                    "source_fz": 0.2,
                },
                "sensors": {
                    "observable": "displacement",
                    "n_sensors": 4,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.002,
                    "sensor_y": 0.003,
                    "sensor_z": 0.005,
                },
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "CFL": 0.7,
                    "duration": 2.0e-6,
                },
            },
        ),
        # --- 6..17: 2D high-order, integrators, multi-layer, implicit, unstructured ---
        GoldenCaseSpec(
            case_id="feat_2d_solid_q3_mf_gll",
            group="feature_matrix",
            description="2D anisotropic solid Q3 GLL matrix_free RK4 certified velocity sponges",
            config={
                "geometry": {"sensing_length": 0.014, "absorb_length": 0.003},
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "cfrp",
                        "thickness": 0.002,
                        "material_model": "anisotropic",
                        "rho": 1600.0,
                        "C": [140.0e9, 6.2e9, 0.0, 13.3e9, 0.0, 5.7e9],
                    },
                },
                "mesh": {"nx": 10, "ny_per_region": [2], "degree": 3, "quadrature": "gll"},
                "excitation": {
                    "source_kind": "traction",
                    "source_type": "ricker",
                    "f_center": 500.0e3,
                    "traction_max": 1.0e6,
                    "source_x": 0.007,
                    "excitation_width": 0.002,
                    "source_fx": 1.0,
                    "source_fy": 0.5,
                },
                "sensors": {
                    "observable": "velocity",
                    "n_sensors": 5,
                    "sensor_offset": 0.0015,
                    "sensor_pitch": 0.0015,
                    "sensor_y": 0.002,
                },
                "absorbing_boundaries": {"alpha": 2.0e5, "beta": 1.0e-9},
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "CFL": 0.7,
                    "duration": 2.5e-6,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_2d_solid_q4_mf_rkl2",
            group="feature_matrix",
            description="2D viscoelastic solid Q4 GLL matrix_free rkl2_split displacement",
            config={
                "geometry": {"sensing_length": 0.012, "absorb_length": 0.003},
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "visco_al",
                        "thickness": 0.002,
                        "material_model": "viscoelastic",
                        "rho": 2000.0,
                        "C": [32.0e9, 13.0e9, 0.0, 20.0e9, 0.0, 6.5e9],
                        "Cv": [8.0e3, 3.0e3, 0.0, 5.0e3, 0.0, 1.5e3],
                    },
                },
                "mesh": {"nx": 8, "ny_per_region": [1], "degree": 4, "quadrature": "gll"},
                "excitation": {
                    "source_kind": "traction",
                    "source_type": "ricker",
                    "f_center": 400.0e3,
                    "traction_max": 1.0e6,
                    "source_x": 0.006,
                    "excitation_width": 0.002,
                    "source_fx": 0.4,
                    "source_fy": 1.0,
                },
                "sensors": {
                    "observable": "displacement",
                    "n_sensors": 5,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0015,
                    "sensor_y": 0.002,
                },
                "absorbing_boundaries": {"alpha": 2.0e5, "beta": 5.0e-9},
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "rkl2_split",
                    "step_bound": "certified",
                    "CFL": 0.7,
                    "duration": 3.0e-6,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_2d_solid_q5_mf_gll",
            group="feature_matrix",
            description="2D isotropic solid Q5 GLL matrix_free RK4 certified displacement",
            config={
                "geometry": {"sensing_length": 0.012, "absorb_length": 0.002},
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "al",
                        "thickness": 0.002,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                },
                "mesh": {"nx": 6, "ny_per_region": [1], "degree": 5, "quadrature": "gll"},
                "excitation": {
                    "source_kind": "traction",
                    "source_type": "ricker",
                    "f_center": 500.0e3,
                    "traction_max": 1.0e6,
                    "source_x": 0.006,
                    "excitation_width": 0.002,
                    "source_fx": 0.0,
                    "source_fy": 1.0,
                },
                "sensors": {
                    "observable": "displacement",
                    "n_sensors": 5,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0015,
                    "sensor_y": 0.002,
                },
                "absorbing_boundaries": {"alpha": 1.0e5, "beta": 0.0},
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "CFL": 0.7,
                    "duration": 2.0e-6,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_2d_fluid_2layer_pressure_src",
            group="feature_matrix",
            description="2D 2-fluid layers Q2 CSR RK4 acoustic_pressure top particle_velocity",
            config={
                "geometry": {"sensing_length": 0.012, "absorb_length": 0.002},
                "structure": {
                    "mode": "N_layers",
                    "layers": [
                        {
                            "name": "water",
                            "thickness": 0.002,
                            "material_model": "fluid",
                            "rho": 1000.0,
                            "c": 1500.0,
                        },
                        {
                            "name": "oil",
                            "thickness": 0.002,
                            "material_model": "fluid",
                            "rho": 850.0,
                            "c": 1300.0,
                        },
                    ],
                },
                "acoustic_boundaries": {
                    "top": "rigid",
                    "bottom": "radiation",
                    "left": "rigid",
                    "right": "radiation",
                },
                "mesh": {"nx": 14, "ny_per_region": [2, 2], "degree": 2},
                "excitation": {
                    "source_kind": "acoustic_pressure",
                    "source_boundary": "top",
                    "source_region": "oil",
                    "source_type": "ricker",
                    "f_center": 500.0e3,
                    "source_amplitude": 1.0e5,
                    "source_x": 0.006,
                    "excitation_width": 0.002,
                },
                "sensors": {
                    "observable": "particle_velocity",
                    "region": "water",
                    "n_sensors": 5,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0015,
                    "sensor_y": 0.001,
                },
                "absorbing_boundaries": {"alpha": 1.0e5, "beta": 0.0},
                "solver": {
                    "type": "explicit",
                    "engine": "csr",
                    "integrator": "rk4",
                    "CFL": 0.7,
                    "duration": 4.0e-6,
                    "record_energy": True,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_2d_coupled_multilayer_rkl2_csr",
            group="feature_matrix",
            description="2D 3-layer fluid-viscoelastic-fluid Q2 CSR rkl2_split interface traction",
            config={
                "geometry": {"sensing_length": 0.012, "absorb_length": 0.002},
                "structure": {
                    "mode": "N_layers",
                    "layers": [
                        {
                            "name": "fluid_bot",
                            "thickness": 0.0015,
                            "material_model": "fluid",
                            "rho": 950.0,
                            "c": 1450.0,
                        },
                        {
                            "name": "bone",
                            "thickness": 0.002,
                            "material_model": "viscoelastic",
                            "rho": 1900.0,
                            "C": [30.0e9, 12.0e9, 0.0, 20.0e9, 0.0, 6.0e9],
                            "Cv": [5.0e3, 2.0e3, 0.0, 3.0e3, 0.0, 1.0e3],
                        },
                        {
                            "name": "fluid_top",
                            "thickness": 0.0015,
                            "material_model": "fluid",
                            "rho": 1000.0,
                            "c": 1500.0,
                        },
                    ],
                },
                "acoustic_boundaries": {
                    "top": "radiation",
                    "bottom": "radiation",
                    "left": "rigid",
                    "right": "rigid",
                },
                "mesh": {"nx": 10, "ny_per_region": [2, 2, 2], "degree": 2},
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "interface",
                    "source_region": "bone",
                    "source_y": 0.0035,
                    "source_type": "ricker",
                    "f_center": 450.0e3,
                    "traction_max": 1.0e6,
                    "source_x": 0.006,
                    "excitation_width": 0.002,
                    "source_fx": 0.3,
                    "source_fy": 1.0,
                },
                "sensors": {
                    "observable": "pressure",
                    "region": "fluid_top",
                    "n_sensors": 4,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0015,
                    "sensor_y": 0.0042,
                },
                "absorbing_boundaries": {"alpha": 2.0e5, "beta": 5.0e-9},
                "solver": {
                    "type": "explicit",
                    "engine": "csr",
                    "integrator": "rkl2_split",
                    "CFL": 0.7,
                    "duration": 3.0e-6,
                    "record_energy": True,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_2d_coupled_lts_csr",
            group="feature_matrix",
            description="2D plate_on_halfspace Q2 CSR RK4 LTS subcycling=2 pressure",
            config={
                "geometry": {"sensing_length": 0.020, "absorb_length": 0.004},
                "structure": {
                    "mode": "plate_on_halfspace",
                    "layers": [
                        {
                            "name": "plate",
                            "thickness": 0.001,
                            "material_model": "isotropic",
                            "rho": 2700.0,
                            "E": 70.0e9,
                            "nu": 0.33,
                        }
                    ],
                    "substrate": {
                        "name": "water",
                        "thickness": 0.010,
                        "absorb_depth": 0.003,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1480.0,
                    },
                },
                "acoustic_boundaries": {
                    "top": "rigid",
                    "bottom": "radiation",
                    "left": "rigid",
                    "right": "rigid",
                },
                "mesh": {"nx": 16, "ny_per_region": [8, 2], "degree": 2},
                "excitation": {
                    "source_kind": "traction",
                    "source_type": "ricker",
                    "f_center": 400.0e3,
                    "traction_max": 1.0e6,
                    "source_x": 0.010,
                    "excitation_width": 0.002,
                    "source_fx": 0.5,
                    "source_fy": 1.0,
                },
                "sensors": {
                    "observable": "pressure",
                    "region": "water",
                    "n_sensors": 4,
                    "sensor_offset": 0.002,
                    "sensor_pitch": 0.002,
                    "sensor_y": -0.002,
                },
                "absorbing_boundaries": {"alpha": 1.0e5, "beta": 0.0},
                "solver": {
                    "type": "explicit",
                    "engine": "csr",
                    "integrator": "rk4",
                    "subcycling": 2,
                    "CFL": 0.75,
                    "duration": 4.0e-6,
                    "record_energy": True,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_2d_coupled_lts_mf",
            group="feature_matrix",
            description="2D plate_on_halfspace Q2 matrix_free RK4 certified LTS subcycling=2 displacement",
            config={
                "geometry": {"sensing_length": 0.020, "absorb_length": 0.004},
                "structure": {
                    "mode": "plate_on_halfspace",
                    "layers": [
                        {
                            "name": "plate",
                            "thickness": 0.001,
                            "material_model": "isotropic",
                            "rho": 2700.0,
                            "E": 70.0e9,
                            "nu": 0.33,
                        }
                    ],
                    "substrate": {
                        "name": "water",
                        "thickness": 0.010,
                        "absorb_depth": 0.003,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1480.0,
                    },
                },
                "acoustic_boundaries": {
                    "top": "rigid",
                    "bottom": "radiation",
                    "left": "rigid",
                    "right": "rigid",
                },
                "mesh": {"nx": 16, "ny_per_region": [8, 2], "degree": 2},
                "excitation": {
                    "source_kind": "traction",
                    "source_type": "ricker",
                    "f_center": 400.0e3,
                    "traction_max": 1.0e6,
                    "source_x": 0.010,
                    "excitation_width": 0.002,
                    "source_fx": 0.5,
                    "source_fy": 1.0,
                },
                "sensors": {
                    "observable": "displacement",
                    "region": "plate",
                    "n_sensors": 4,
                    "sensor_offset": 0.002,
                    "sensor_pitch": 0.002,
                    "sensor_y": 0.001,
                },
                "absorbing_boundaries": {"alpha": 1.0e5, "beta": 0.0},
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "subcycling": 2,
                    "CFL": 0.75,
                    "duration": 4.0e-6,
                    "record_energy": True,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_2d_solid_left_traction_mf",
            group="feature_matrix",
            description="2D solid Q2 matrix_free left-boundary traction displacement",
            config={
                "geometry": {"sensing_length": 0.012, "absorb_length": 0.002},
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "al",
                        "thickness": 0.003,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                },
                "mesh": {"nx": 14, "ny_per_region": [3], "degree": 2},
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "left",
                    "source_type": "ricker",
                    "f_center": 500.0e3,
                    "traction_max": 1.0e6,
                    "excitation_width": 0.0015,
                    "source_fx": 1.0,
                    "source_fy": 0.3,
                },
                "sensors": {
                    "observable": "displacement",
                    "n_sensors": 5,
                    "sensor_offset": 0.002,
                    "sensor_pitch": 0.002,
                    "sensor_y": 0.0015,
                },
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "rk4",
                    "CFL": 0.7,
                    "duration": 2.5e-6,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_2d_solid_implicit_newmark",
            group="feature_matrix",
            description="2D viscoelastic solid Q2 implicit Newmark-beta displacement",
            config={
                "geometry": {"sensing_length": 0.012, "absorb_length": 0.002},
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "visco_plate",
                        "thickness": 0.002,
                        "material_model": "viscoelastic",
                        "rho": 1950.0,
                        "C": [31.7e9, 13.4e9, 0.0, 20.2e9, 0.0, 6.38e9],
                        "Cv": [1.0e3, 0.4e3, 0.0, 0.6e3, 0.0, 0.2e3],
                    },
                },
                "mesh": {"nx": 12, "ny_per_region": [2], "degree": 2},
                "excitation": {
                    "source_kind": "traction",
                    "source_type": "ricker",
                    "f_center": 400.0e3,
                    "traction_max": 1.0e6,
                    "source_x": 0.006,
                    "excitation_width": 0.002,
                    "source_fx": 0.5,
                    "source_fy": 1.0,
                },
                "sensors": {
                    "observable": "displacement",
                    "n_sensors": 5,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0015,
                    "sensor_y": 0.002,
                },
                "absorbing_boundaries": {"alpha": 1.0e5, "beta": 0.0},
                "solver": {
                    "type": "implicit",
                    "beta": 0.25,
                    "gamma": 0.5,
                    "steps_per_period": 20,
                    "duration": 3.0e-6,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_2d_coupled_implicit_rho_inf",
            group="feature_matrix",
            description="2D coupled solid+fluid Q2 implicit Generalized-alpha rho_inf=0.6 acoustic_pressure",
            config={
                "geometry": {"sensing_length": 0.012, "absorb_length": 0.002},
                "structure": {
                    "mode": "N_layers",
                    "layers": [
                        {
                            "name": "plate",
                            "thickness": 0.0015,
                            "material_model": "isotropic",
                            "rho": 2700.0,
                            "E": 70.0e9,
                            "nu": 0.33,
                        },
                        {
                            "name": "water",
                            "thickness": 0.0025,
                            "material_model": "fluid",
                            "rho": 1000.0,
                            "c": 1500.0,
                        },
                    ],
                },
                "acoustic_boundaries": {
                    "top": "rigid",
                    "bottom": "rigid",
                    "left": "radiation",
                    "right": "radiation",
                },
                "mesh": {"nx": 10, "ny_per_region": [2, 2], "degree": 2},
                "excitation": {
                    "source_kind": "acoustic_pressure",
                    "source_boundary": "top",
                    "source_region": "water",
                    "source_type": "ricker",
                    "f_center": 400.0e3,
                    "source_amplitude": 1.0e5,
                    "source_x": 0.006,
                    "excitation_width": 0.002,
                },
                "sensors": {
                    "observable": "pressure",
                    "region": "water",
                    "n_sensors": 4,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0015,
                    "sensor_y": 0.0028,
                },
                "absorbing_boundaries": {"alpha": 5.0e4, "beta": 0.0},
                "solver": {
                    "type": "implicit",
                    "rho_inf": 0.6,
                    "steps_per_period": 20,
                    "duration": 3.5e-6,
                    "record_energy": True,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_2d_unstruct_tri7_body_force",
            group="feature_matrix",
            description="2D unstructured Tri7-CJT plate_with_defect body_force uniform fixed BC displacement",
            requires_gmsh=True,
            config={
                "geometry": {"dimension": 2},
                "structure": {
                    "mode": "custom_mesh",
                    "regions": [
                        {
                            "name": "plate",
                            "material_model": "isotropic",
                            "rho": 2700.0,
                            "E": 70.0e9,
                            "nu": 0.33,
                        }
                    ],
                    "parametric": {
                        "geometry": "plate_with_defect",
                        "length": 0.016,
                        "thickness": 0.004,
                        "h_mesh": 0.0015,
                        "h_defect": 0.001,
                        "defect": {
                            "type": "hole",
                            "x_center": 0.008,
                            "y_center": 0.002,
                            "radius": 0.0008,
                        },
                    },
                },
                "solid_boundaries": {"left": "fixed", "right": "roller_x"},
                "mesh": {
                    "source": "parametric_defect",
                    "element_type": "triangle",
                    "degree": 2,
                    "lumping": "cjt",
                },
                "excitation": {
                    "source_kind": "body_force",
                    "source_region": "plate",
                    "source_type": "ricker",
                    "f_center": 400.0e3,
                    "traction_max": 1.0e4,
                    "source_center": [0.004, 0.002],
                    "excitation_width": 0.002,
                    "spatial_profile": "uniform",
                    "source_fx": 0.3,
                    "source_fy": 1.0,
                },
                "sensors": {
                    "observable": "displacement",
                    "region": "plate",
                    "points": [[0.006, 0.0038], [0.010, 0.0038], [0.012, 0.002]],
                    "sample_rate": "20 MHz",
                },
                "solver": {
                    "type": "explicit",
                    "engine": "csr",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "CFL": 0.7,
                    "duration": 2.5e-6,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_2d_unstruct_quad9_cavity_acoustic",
            group="feature_matrix",
            description="2D unstructured Quad9 irregular_cavity coupled traction tangent + particle_velocity",
            requires_gmsh=True,
            config={
                "geometry": {"dimension": 2},
                "structure": {
                    "mode": "custom_mesh",
                    "regions": [
                        {
                            "name": "solid",
                            "material_model": "isotropic",
                            "rho": 2700.0,
                            "E": 70.0e9,
                            "nu": 0.33,
                        },
                        {
                            "name": "fluid",
                            "material_model": "fluid",
                            "rho": 1000.0,
                            "c": 1500.0,
                        },
                    ],
                    "parametric": {
                        "geometry": "irregular_cavity",
                        "width": 0.012,
                        "height": 0.008,
                        "interface_amplitude": 0.0005,
                        "h_mesh": 0.0018,
                    },
                },
                "acoustic_boundaries": {"top": "radiation"},
                "mesh": {
                    "source": "parametric_defect",
                    "element_type": "quad",
                    "degree": 2,
                    "lumping": "gll",
                },
                "excitation": {
                    "source_kind": "traction",
                    "source_physical_group": "bottom",
                    "source_orientation": "tangent",
                    "source_type": "ricker",
                    "f_center": 400.0e3,
                    "traction_max": 1.0e6,
                    "source_center": [0.006, 0.0],
                    "excitation_width": 0.0025,
                    "spatial_profile": "gaussian",
                },
                "sensors": {
                    "observable": "particle_velocity",
                    "region": "fluid",
                    "points": [[0.004, 0.006], [0.006, 0.006], [0.008, 0.006]],
                    "sample_rate": "20 MHz",
                },
                "solver": {
                    "type": "explicit",
                    "engine": "csr",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "CFL": 0.7,
                    "duration": 4.0e-6,
                    "record_energy": True,
                },
            },
        ),
        # --- 18..33: 3D layered (CSR, MF, Q2..Q5, profiles, BCs, coupled, RKL2, implicit) ---
        GoldenCaseSpec(
            case_id="feat_3d_solid_q2_csr_rk4",
            group="feature_matrix",
            description="3D isotropic solid Q2 CSR RK4 roller_x+roller_z displacement",
            config={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.010,
                    "absorb_length": 0.0,
                    "sensing_width": 0.010,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "plate",
                        "thickness": 0.003,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                },
                "solid_boundaries": {
                    "top": "free",
                    "bottom": "free",
                    "left": "roller_x",
                    "right": "free",
                    "back": "roller_z",
                    "front": "free",
                },
                "mesh": {"nx": 4, "nz": 4, "ny_per_region": [2], "degree": 2},
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "top",
                    "source_type": "ricker",
                    "f_center": 500.0e3,
                    "traction_max": 1.0e6,
                    "source_x": 0.004,
                    "source_z": 0.005,
                    "excitation_width": 0.0025,
                    "source_fx": 0.3,
                    "source_fy": -1.0,
                    "source_fz": 0.4,
                },
                "sensors": {
                    "observable": "displacement",
                    "n_sensors": 4,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0015,
                    "sensor_y": 0.003,
                    "sensor_z": 0.005,
                },
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "solver": {
                    "type": "explicit",
                    "engine": "csr",
                    "integrator": "rk4",
                    "CFL": 0.7,
                    "duration": 1.8e-6,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_solid_q2_mf_cd2",
            group="feature_matrix",
            description="3D Bunge-rotated anisotropic solid Q2 GLL matrix_free central_diff tone_burst velocity",
            config={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.010,
                    "absorb_length": 0.002,
                    "sensing_width": 0.010,
                    "absorb_width": 0.002,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "aniso_plate",
                        "thickness": 0.003,
                        "material_model": "anisotropic",
                        "rho": 2400.0,
                        "C": c3d_aniso,
                    },
                },
                "mesh": {"nx": 5, "nz": 5, "ny_per_region": [2], "degree": 2, "quadrature": "gll"},
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "top",
                    "source_type": "tone_burst",
                    "n_cycles": 3,
                    "f_center": 500.0e3,
                    "traction_max": 1.0e6,
                    "source_x": 0.006,
                    "source_z": 0.006,
                    "excitation_width": 0.0025,
                    "source_fx": 0.5,
                    "source_fy": -1.0,
                    "source_fz": 0.3,
                },
                "sensors": {
                    "observable": "velocity",
                    "n_sensors": 4,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0015,
                    "sensor_y": 0.003,
                    "sensor_z": 0.007,
                },
                "absorbing_boundaries": {"alpha": 1.0e5, "beta": 0.0},
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "central_diff",
                    "step_bound": "certified",
                    "CFL": 0.6,
                    "duration": 1.8e-6,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_solid_q3_mf_piston",
            group="feature_matrix",
            description="3D solid Q3 GLL matrix_free spatial_profile=piston source_orientation=inward_normal",
            config={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.010,
                    "absorb_length": 0.0,
                    "sensing_width": 0.010,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "plate",
                        "thickness": 0.003,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                },
                "solid_boundaries": {
                    "top": "free",
                    "bottom": "roller_y",
                    "left": "free",
                    "right": "free",
                    "back": "free",
                    "front": "free",
                },
                "mesh": {"nx": 4, "nz": 4, "ny_per_region": [1], "degree": 3, "quadrature": "gll"},
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "top",
                    "source_orientation": "inward_normal",
                    "spatial_profile": "piston",
                    "piston_radius": 0.002,
                    "source_type": "ricker",
                    "f_center": 500.0e3,
                    "traction_max": 1.0e6,
                    "source_x": 0.005,
                    "source_z": 0.005,
                },
                "sensors": {
                    "observable": "displacement",
                    "n_sensors": 4,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0012,
                    "sensor_y": 0.003,
                    "sensor_z": 0.005,
                },
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "CFL": 0.7,
                    "duration": 1.6e-6,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_solid_q4_mf_line_z",
            group="feature_matrix",
            description="3D solid Q4 GLL matrix_free spatial_profile=line_z roller_z velocity",
            config={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.010,
                    "absorb_length": 0.0,
                    "sensing_width": 0.008,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "plate",
                        "thickness": 0.003,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                },
                "solid_boundaries": {
                    "top": "free",
                    "bottom": "free",
                    "left": "free",
                    "right": "free",
                    "back": "roller_z",
                    "front": "roller_z",
                },
                "mesh": {"nx": 3, "nz": 2, "ny_per_region": [1], "degree": 4, "quadrature": "gll"},
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "top",
                    "spatial_profile": "line_z",
                    "source_type": "ricker",
                    "f_center": 500.0e3,
                    "traction_max": 1.0e6,
                    "source_x": 0.004,
                    "source_z": 0.004,
                    "excitation_width": 0.002,
                    "source_fx": 0.4,
                    "source_fy": -1.0,
                    "source_fz": 0.0,
                },
                "sensors": {
                    "observable": "velocity",
                    "n_sensors": 4,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0012,
                    "sensor_y": 0.003,
                    "sensor_z": 0.004,
                },
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "CFL": 0.7,
                    "duration": 1.4e-6,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_solid_q5_mf_uniform",
            group="feature_matrix",
            description="3D solid Q5 GLL matrix_free spatial_profile=uniform fixed bottom displacement",
            config={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.008,
                    "absorb_length": 0.0,
                    "sensing_width": 0.008,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "plate",
                        "thickness": 0.003,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                },
                "solid_boundaries": {
                    "top": "free",
                    "bottom": "fixed",
                    "left": "free",
                    "right": "free",
                    "back": "free",
                    "front": "free",
                },
                "mesh": {"nx": 2, "nz": 2, "ny_per_region": [1], "degree": 5, "quadrature": "gll"},
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "top",
                    "spatial_profile": "uniform",
                    "source_orientation": "normal",
                    "source_type": "ricker",
                    "f_center": 500.0e3,
                    "traction_max": 1.0e6,
                },
                "sensors": {
                    "observable": "displacement",
                    "n_sensors": 3,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0015,
                    "sensor_y": 0.003,
                    "sensor_z": 0.004,
                },
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "CFL": 0.7,
                    "duration": 1.2e-6,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_solid_periodic_xz",
            group="feature_matrix",
            description="3D anisotropic solid Q2 GLL matrix_free periodic x & z displacement",
            config={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.010,
                    "absorb_length": 0.0,
                    "sensing_width": 0.010,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "plate",
                        "thickness": 0.003,
                        "material_model": "anisotropic",
                        "rho": 2400.0,
                        "C": c3d_aniso,
                    },
                },
                "solid_boundaries": {
                    "top": "free",
                    "bottom": "free",
                    "left": "periodic",
                    "right": "periodic",
                    "back": "periodic",
                    "front": "periodic",
                },
                "mesh": {"nx": 4, "nz": 4, "ny_per_region": [2], "degree": 2, "quadrature": "gll"},
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "top",
                    "source_type": "ricker",
                    "f_center": 500.0e3,
                    "traction_max": 1.0e6,
                    "source_x": 0.005,
                    "source_z": 0.005,
                    "excitation_width": 0.0015,
                    "source_fx": 0.3,
                    "source_fy": -1.0,
                    "source_fz": 0.4,
                },
                "sensors": {
                    "observable": "displacement",
                    "n_sensors": 4,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0012,
                    "sensor_y": 0.003,
                    "sensor_z": 0.005,
                },
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "CFL": 0.7,
                    "duration": 1.8e-6,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_fluid_q2_mf_acoustic_pressure",
            group="feature_matrix",
            description="3D pure fluid Q2 GLL matrix_free acoustic_pressure top pressure radiation",
            config={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.010,
                    "absorb_length": 0.002,
                    "sensing_width": 0.010,
                    "absorb_width": 0.002,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "water",
                        "thickness": 0.004,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                },
                "acoustic_boundaries": {
                    "top": "rigid",
                    "bottom": "radiation",
                    "left": "radiation",
                    "right": "radiation",
                    "back": "radiation",
                    "front": "radiation",
                },
                "mesh": {"nx": 5, "nz": 5, "ny_per_region": [3], "degree": 2, "quadrature": "gll"},
                "excitation": {
                    "source_kind": "acoustic_pressure",
                    "source_boundary": "top",
                    "source_region": "water",
                    "source_type": "ricker",
                    "f_center": 400.0e3,
                    "source_amplitude": 1.0e5,
                    "source_x": 0.007,
                    "source_z": 0.007,
                    "excitation_width": 0.0025,
                },
                "sensors": {
                    "observable": "pressure",
                    "region": "water",
                    "n_sensors": 4,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0015,
                    "sensor_y": 0.0025,
                    "sensor_z": 0.007,
                },
                "absorbing_boundaries": {"alpha": 1.0e5, "beta": 0.0},
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "CFL": 0.7,
                    "duration": 3.0e-6,
                    "record_energy": True,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_fluid_q2_mf_normal_accel_piston",
            group="feature_matrix",
            description="3D pure fluid Q2 GLL matrix_free acoustic_normal_acceleration piston particle_velocity",
            config={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.010,
                    "absorb_length": 0.0,
                    "sensing_width": 0.010,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "water",
                        "thickness": 0.004,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                },
                "acoustic_boundaries": {
                    "top": "rigid",
                    "bottom": "pressure_release",
                    "left": "radiation",
                    "right": "radiation",
                    "back": "rigid",
                    "front": "rigid",
                },
                "mesh": {"nx": 5, "nz": 5, "ny_per_region": [3], "degree": 2, "quadrature": "gll"},
                "excitation": {
                    "source_kind": "acoustic_normal_acceleration",
                    "source_boundary": "top",
                    "source_region": "water",
                    "spatial_profile": "piston",
                    "piston_radius": 0.002,
                    "source_type": "ricker",
                    "f_center": 400.0e3,
                    "source_amplitude": 1.0e4,
                    "source_x": 0.005,
                    "source_z": 0.005,
                },
                "sensors": {
                    "observable": "particle_velocity",
                    "region": "water",
                    "n_sensors": 4,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0012,
                    "sensor_y": 0.0025,
                    "sensor_z": 0.005,
                },
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "CFL": 0.7,
                    "duration": 3.0e-6,
                    "record_energy": True,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_fluid_2layer_csr_volume",
            group="feature_matrix",
            description="3D 2-fluid layers Q2 CSR RK4 acoustic_volume periodic x + radiation",
            config={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.010,
                    "absorb_length": 0.0,
                    "sensing_width": 0.010,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "N_layers",
                    "layers": [
                        {
                            "name": "water",
                            "thickness": 0.0025,
                            "material_model": "fluid",
                            "rho": 1000.0,
                            "c": 1500.0,
                        },
                        {
                            "name": "oil",
                            "thickness": 0.0025,
                            "material_model": "fluid",
                            "rho": 850.0,
                            "c": 1280.0,
                        },
                    ],
                },
                "acoustic_boundaries": {
                    "top": "radiation",
                    "bottom": "rigid",
                    "left": "periodic",
                    "right": "periodic",
                    "back": "radiation",
                    "front": "radiation",
                },
                "mesh": {"nx": 4, "nz": 4, "ny_per_region": [2, 2], "degree": 2},
                "excitation": {
                    "source_kind": "acoustic_volume",
                    "source_region": "water",
                    "source_type": "ricker",
                    "f_center": 400.0e3,
                    "source_amplitude": 1.0e7,
                    "source_x": 0.005,
                    "source_y": 0.0012,
                    "source_z": 0.005,
                    "excitation_width": 0.0015,
                },
                "sensors": {
                    "observable": "pressure",
                    "region": "oil",
                    "n_sensors": 4,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0012,
                    "sensor_y": 0.0035,
                    "sensor_z": 0.005,
                },
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "solver": {
                    "type": "explicit",
                    "engine": "csr",
                    "integrator": "rk4",
                    "CFL": 0.7,
                    "duration": 3.0e-6,
                    "record_energy": True,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_coupled_q2_mf_periodic",
            group="feature_matrix",
            description="3D coupled solid+fluid Q2 GLL matrix_free periodic x & z + radiation top",
            config={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.010,
                    "absorb_length": 0.0,
                    "sensing_width": 0.010,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "N_layers",
                    "layers": [
                        {
                            "name": "plate",
                            "thickness": 0.002,
                            "material_model": "isotropic",
                            "rho": 2700.0,
                            "E": 70.0e9,
                            "nu": 0.33,
                        },
                        {
                            "name": "water",
                            "thickness": 0.003,
                            "material_model": "fluid",
                            "rho": 1000.0,
                            "c": 1500.0,
                        },
                    ],
                },
                "solid_boundaries": {
                    "top": "free",
                    "bottom": "free",
                    "left": "periodic",
                    "right": "periodic",
                    "back": "periodic",
                    "front": "periodic",
                },
                "acoustic_boundaries": {
                    "top": "radiation",
                    "bottom": "rigid",
                    "left": "periodic",
                    "right": "periodic",
                    "back": "periodic",
                    "front": "periodic",
                },
                "mesh": {
                    "nx": 4,
                    "nz": 4,
                    "ny_per_region": [2, 2],
                    "degree": 2,
                    "quadrature": "gll",
                },
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "bottom",
                    "source_type": "ricker",
                    "f_center": 450.0e3,
                    "traction_max": 1.0e6,
                    "source_x": 0.005,
                    "source_z": 0.005,
                    "excitation_width": 0.0015,
                    "source_fx": 0.3,
                    "source_fy": 1.0,
                    "source_fz": 0.2,
                },
                "sensors": {
                    "observable": "pressure",
                    "region": "water",
                    "n_sensors": 4,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0012,
                    "sensor_y": 0.0035,
                    "sensor_z": 0.005,
                },
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "CFL": 0.7,
                    "duration": 2.5e-6,
                    "record_energy": True,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_coupled_multilayer_visco_rkl2",
            group="feature_matrix",
            description="3D 3-layer fluid-viscoelastic-fluid Q2 GLL matrix_free rkl2_split particle_velocity",
            config={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.010,
                    "absorb_length": 0.002,
                    "sensing_width": 0.010,
                    "absorb_width": 0.002,
                },
                "structure": {
                    "mode": "N_layers",
                    "layers": [
                        {
                            "name": "fluid_bot",
                            "thickness": 0.0015,
                            "material_model": "fluid",
                            "rho": 950.0,
                            "c": 1450.0,
                        },
                        {
                            "name": "visco_plate",
                            "thickness": 0.002,
                            "material_model": "viscoelastic",
                            "rho": 2000.0,
                            "C": c3d_aniso,
                            "Cv": cv3d_stiff,
                        },
                        {
                            "name": "fluid_top",
                            "thickness": 0.0015,
                            "material_model": "fluid",
                            "rho": 1000.0,
                            "c": 1500.0,
                        },
                    ],
                },
                "acoustic_boundaries": {
                    "top": "radiation",
                    "bottom": "radiation",
                    "left": "radiation",
                    "right": "radiation",
                    "back": "radiation",
                    "front": "radiation",
                },
                "mesh": {
                    "nx": 4,
                    "nz": 4,
                    "ny_per_region": [1, 2, 1],
                    "degree": 2,
                    "quadrature": "gll",
                },
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "interface",
                    "source_region": "visco_plate",
                    "source_y": 0.0035,
                    "source_type": "ricker",
                    "f_center": 400.0e3,
                    "traction_max": 1.0e6,
                    "source_x": 0.007,
                    "source_z": 0.007,
                    "excitation_width": 0.0025,
                    "source_fx": 0.3,
                    "source_fy": 1.0,
                    "source_fz": 0.2,
                },
                "sensors": {
                    "observable": "particle_velocity",
                    "region": "fluid_top",
                    "n_sensors": 4,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0012,
                    "sensor_y": 0.0042,
                    "sensor_z": 0.007,
                },
                "absorbing_boundaries": {"alpha": 2.0e5, "beta": 5.0e-9},
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "rkl2_split",
                    "step_bound": "certified",
                    "CFL": 0.65,
                    "duration": 2.5e-6,
                    "record_energy": True,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_coupled_q2_csr_rkl2",
            group="feature_matrix",
            description="3D coupled viscoelastic+fluid Q2 CSR rkl2_split acoustic_volume displacement",
            config={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.010,
                    "absorb_length": 0.0,
                    "sensing_width": 0.010,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "N_layers",
                    "layers": [
                        {
                            "name": "visco_plate",
                            "thickness": 0.002,
                            "material_model": "viscoelastic",
                            "rho": 2000.0,
                            "C": c3d_aniso,
                            "Cv": cv3d,
                        },
                        {
                            "name": "water",
                            "thickness": 0.003,
                            "material_model": "fluid",
                            "rho": 1000.0,
                            "c": 1500.0,
                        },
                    ],
                },
                "acoustic_boundaries": {
                    "top": "radiation",
                    "bottom": "rigid",
                    "left": "rigid",
                    "right": "rigid",
                    "back": "rigid",
                    "front": "rigid",
                },
                "mesh": {"nx": 4, "nz": 4, "ny_per_region": [1, 2], "degree": 2},
                "excitation": {
                    "source_kind": "acoustic_volume",
                    "source_region": "water",
                    "source_type": "ricker",
                    "f_center": 400.0e3,
                    "source_amplitude": 1.0e7,
                    "source_x": 0.005,
                    "source_y": 0.0032,
                    "source_z": 0.005,
                    "excitation_width": 0.002,
                },
                "sensors": {
                    "observable": "displacement",
                    "region": "visco_plate",
                    "n_sensors": 4,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0012,
                    "sensor_y": 0.001,
                    "sensor_z": 0.005,
                },
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "solver": {
                    "type": "explicit",
                    "engine": "csr",
                    "integrator": "rkl2_split",
                    "CFL": 0.65,
                    "duration": 2.5e-6,
                    "record_energy": True,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_solid_implicit_newmark_pcg",
            group="feature_matrix",
            description="3D orthotropic solid Q1 implicit Newmark PCG block_jacobi roller_x+roller_z",
            config={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.012,
                    "absorb_length": 0.0,
                    "sensing_width": 0.012,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "plate",
                        "thickness": 0.004,
                        "material_model": "anisotropic",
                        "rho": 2700.0,
                        "C": [
                            [125.0e9, 55.0e9, 52.0e9, 0.0, 0.0, 0.0],
                            [55.0e9, 108.0e9, 54.0e9, 0.0, 0.0, 0.0],
                            [52.0e9, 54.0e9, 98.0e9, 0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0, 26.0e9, 0.0, 0.0],
                            [0.0, 0.0, 0.0, 0.0, 24.0e9, 0.0],
                            [0.0, 0.0, 0.0, 0.0, 0.0, 28.0e9],
                        ],
                    },
                },
                "solid_boundaries": {
                    "top": "free",
                    "bottom": "free",
                    "left": "roller_x",
                    "right": "free",
                    "back": "roller_z",
                    "front": "free",
                },
                "mesh": {"nx": 5, "nz": 5, "ny_per_region": [2], "degree": 1},
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "top",
                    "source_type": "ricker",
                    "f_center": 400.0e3,
                    "traction_max": 1.0e5,
                    "source_x": 0.004,
                    "source_z": 0.004,
                    "excitation_width": 0.0025,
                    "source_fx": 0.3,
                    "source_fy": -1.0,
                    "source_fz": 0.4,
                },
                "sensors": {
                    "observable": "displacement",
                    "n_sensors": 4,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0015,
                    "sensor_y": 0.004,
                    "sensor_z": 0.006,
                },
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "solver": {
                    "type": "implicit",
                    "beta": 0.25,
                    "gamma": 0.5,
                    "steps_per_period": 16,
                    "duration": 3.0e-6,
                    "implicit_solver": "pcg",
                    "implicit_precond": "block_jacobi",
                    "implicit_tol": 1.0e-12,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_coupled_implicit_newmark_minres",
            group="feature_matrix",
            description="3D coupled solid+fluid Q1 implicit Newmark MINRES Schur pressure",
            config={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.010,
                    "absorb_length": 0.0,
                    "sensing_width": 0.010,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "N_layers",
                    "layers": [
                        {
                            "name": "plate",
                            "thickness": 0.002,
                            "material_model": "isotropic",
                            "rho": 2700.0,
                            "E": 70.0e9,
                            "nu": 0.33,
                        },
                        {
                            "name": "water",
                            "thickness": 0.003,
                            "material_model": "fluid",
                            "rho": 1000.0,
                            "c": 1500.0,
                        },
                    ],
                },
                "acoustic_boundaries": {
                    "top": "rigid",
                    "bottom": "rigid",
                    "left": "rigid",
                    "right": "rigid",
                    "back": "rigid",
                    "front": "rigid",
                },
                "mesh": {"nx": 4, "nz": 4, "ny_per_region": [2, 2], "degree": 1},
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "bottom",
                    "source_type": "ricker",
                    "f_center": 400.0e3,
                    "traction_max": 1.0e5,
                    "source_x": 0.005,
                    "source_z": 0.005,
                    "excitation_width": 0.0025,
                    "source_fx": 0.0,
                    "source_fy": 1.0,
                    "source_fz": 0.0,
                },
                "sensors": {
                    "observable": "pressure",
                    "region": "water",
                    "n_sensors": 4,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0012,
                    "sensor_y": 0.0035,
                    "sensor_z": 0.005,
                },
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "solver": {
                    "type": "implicit",
                    "beta": 0.25,
                    "gamma": 0.5,
                    "steps_per_period": 16,
                    "duration": 3.0e-6,
                    "implicit_solver": "minres",
                    "implicit_precond": "schur",
                    "implicit_tol": 1.0e-12,
                    "record_energy": True,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_solid_implicit_rho_inf_q2",
            group="feature_matrix",
            description="3D isotropic solid Q2 implicit Generalized-alpha rho_inf=0.7 PCG velocity",
            config={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.010,
                    "absorb_length": 0.0,
                    "sensing_width": 0.010,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "plate",
                        "thickness": 0.003,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                },
                "solid_boundaries": {
                    "top": "free",
                    "bottom": "fixed",
                    "left": "free",
                    "right": "free",
                    "back": "free",
                    "front": "free",
                },
                "mesh": {"nx": 3, "nz": 3, "ny_per_region": [1], "degree": 2},
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "top",
                    "source_type": "ricker",
                    "f_center": 400.0e3,
                    "traction_max": 1.0e5,
                    "source_x": 0.005,
                    "source_z": 0.005,
                    "excitation_width": 0.0025,
                    "source_fx": 0.4,
                    "source_fy": -1.0,
                    "source_fz": 0.3,
                },
                "sensors": {
                    "observable": "velocity",
                    "n_sensors": 4,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0012,
                    "sensor_y": 0.003,
                    "sensor_z": 0.005,
                },
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "solver": {
                    "type": "implicit",
                    "rho_inf": 0.7,
                    "steps_per_period": 16,
                    "duration": 2.5e-6,
                    "implicit_solver": "pcg",
                    "implicit_precond": "block_jacobi",
                    "implicit_tol": 1.0e-12,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_fluid_implicit_rho_inf_direct",
            group="feature_matrix",
            description="3D pure fluid Q1 implicit Generalized-alpha rho_inf=0.5 direct acoustic_pressure",
            config={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.010,
                    "absorb_length": 0.0,
                    "sensing_width": 0.010,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "water",
                        "thickness": 0.005,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                },
                "acoustic_boundaries": {
                    "top": "rigid",
                    "bottom": "radiation",
                    "left": "rigid",
                    "right": "rigid",
                    "back": "rigid",
                    "front": "rigid",
                },
                "mesh": {"nx": 4, "nz": 4, "ny_per_region": [3], "degree": 1},
                "excitation": {
                    "source_kind": "acoustic_pressure",
                    "source_boundary": "top",
                    "source_region": "water",
                    "source_type": "ricker",
                    "f_center": 400.0e3,
                    "source_amplitude": 1.0e5,
                    "source_x": 0.005,
                    "source_z": 0.005,
                    "excitation_width": 0.0025,
                },
                "sensors": {
                    "observable": "pressure",
                    "region": "water",
                    "n_sensors": 4,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.0012,
                    "sensor_y": 0.003,
                    "sensor_z": 0.005,
                },
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "solver": {
                    "type": "implicit",
                    "rho_inf": 0.5,
                    "steps_per_period": 16,
                    "duration": 3.5e-6,
                    "implicit_solver": "direct",
                    "record_energy": True,
                },
            },
        ),
        # --- 34..40: 3D unstructured tet & hex via Gmsh ---
        GoldenCaseSpec(
            case_id="feat_3d_unstruct_tet4_body_force",
            group="feature_matrix",
            description="3D unstructured Tet4 plate_with_defect_3d CSR RK4 body_force fixed BC velocity",
            requires_gmsh=True,
            config={
                "geometry": {"dimension": 3},
                "structure": {
                    "mode": "custom_mesh",
                    "regions": [
                        {
                            "name": "plate",
                            "material_model": "isotropic",
                            "rho": 2700.0,
                            "E": 70.0e9,
                            "nu": 0.33,
                        }
                    ],
                    "parametric": {
                        "geometry": "plate_with_defect_3d",
                        "length": 0.016,
                        "thickness": 0.004,
                        "width": 0.012,
                        "h_mesh": 0.0032,
                    },
                },
                "solid_boundaries": {"left": "fixed", "back": "roller_z"},
                "mesh": {
                    "source": "parametric_defect",
                    "element_type": "tet",
                    "degree": 1,
                },
                "excitation": {
                    "source_kind": "body_force",
                    "source_region": "plate",
                    "source_type": "ricker",
                    "f_center": 400.0e3,
                    "traction_max": 1.0e3,
                    "source_center": [0.006, 0.002, 0.006],
                    "excitation_width": 0.003,
                    "source_fx": 0.3,
                    "source_fy": 1.0,
                    "source_fz": 0.2,
                },
                "sensors": {
                    "observable": "velocity",
                    "region": "plate",
                    "points": [
                        [0.008, 0.004, 0.006],
                        [0.010, 0.004, 0.006],
                        [0.012, 0.002, 0.006],
                    ],
                    "sample_rate": "20 MHz",
                },
                "solver": {
                    "type": "explicit",
                    "engine": "csr",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "CFL": 0.7,
                    "duration": 2.5e-6,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_unstruct_tet15_cavity_rkl2",
            group="feature_matrix",
            description="3D unstructured Tet15-CJT irregular_cavity_3d CSR rkl2_split radiation pressure",
            requires_gmsh=True,
            config={
                "geometry": {"dimension": 3},
                "structure": {
                    "mode": "custom_mesh",
                    "regions": [
                        {
                            "name": "solid",
                            "material_model": "viscoelastic",
                            "rho": 2000.0,
                            "C": c3d_aniso,
                            "Cv": cv3d,
                        },
                        {
                            "name": "fluid",
                            "material_model": "fluid",
                            "rho": 1000.0,
                            "c": 1500.0,
                        },
                    ],
                    "parametric": {
                        "geometry": "irregular_cavity_3d",
                        "width": 0.010,
                        "height": 0.008,
                        "depth": 0.008,
                        "interface_amplitude": 0.0004,
                        "h_mesh": 0.0035,
                    },
                },
                "acoustic_boundaries": {"top": "radiation"},
                "mesh": {
                    "source": "parametric_defect",
                    "element_type": "tet",
                    "degree": 2,
                    "lumping": "cjt",
                },
                "excitation": {
                    "source_kind": "acoustic_volume",
                    "source_region": "fluid",
                    "source_type": "ricker",
                    "f_center": 400.0e3,
                    "source_amplitude": 1.0e5,
                    "source_center": [0.005, 0.006, 0.004],
                    "excitation_width": 0.0025,
                },
                "sensors": {
                    "observable": "pressure",
                    "region": "fluid",
                    "points": [
                        [0.003, 0.006, 0.004],
                        [0.005, 0.0055, 0.004],
                        [0.007, 0.006, 0.004],
                    ],
                    "sample_rate": "20 MHz",
                },
                "solver": {
                    "type": "explicit",
                    "engine": "csr",
                    "integrator": "rkl2_split",
                    "step_bound": "certified",
                    "CFL": 0.7,
                    "duration": 2.5e-6,
                    "record_energy": True,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_unstruct_tet15_lts",
            group="feature_matrix",
            description="3D unstructured Tet15-CJT sphere_in_fluid CSR RK4 LTS subcycling=2 pressure",
            requires_gmsh=True,
            config={
                "geometry": {"dimension": 3},
                "structure": {
                    "mode": "custom_mesh",
                    "regions": [
                        {
                            "name": "sphere",
                            "material_model": "isotropic",
                            "rho": 2700.0,
                            "E": 70.0e9,
                            "nu": 0.33,
                        },
                        {
                            "name": "fluid",
                            "material_model": "fluid",
                            "rho": 1000.0,
                            "c": 1500.0,
                        },
                    ],
                    "parametric": {
                        "geometry": "sphere_in_fluid",
                        "radius_sphere": 0.004,
                        "radius_outer": 0.016,
                        "h_sphere": 0.0035,
                        "h_fluid": 0.0045,
                        "h_outer": 0.0065,
                    },
                },
                "acoustic_boundaries": {"outer": "radiation"},
                "mesh": {
                    "source": "parametric_defect",
                    "element_type": "tet",
                    "degree": 2,
                    "lumping": "cjt",
                },
                "excitation": {
                    "source_kind": "acoustic_volume",
                    "source_region": "fluid",
                    "source_type": "ricker",
                    "f_center": 300.0e3,
                    "source_amplitude": 1.0e5,
                    "source_center": [-0.008, 0.0, 0.0],
                    "excitation_width": 0.003,
                },
                "sensors": {
                    "observable": "pressure",
                    "region": "fluid",
                    "points": [[-0.006, 0.003, 0.0], [0.0, 0.007, 0.0], [0.007, 0.0, 0.0]],
                    "sample_rate": "20 MHz",
                },
                "solver": {
                    "type": "explicit",
                    "engine": "csr",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "subcycling": 2,
                    "CFL": 0.7,
                    "duration": 4.0e-6,
                    "record_energy": True,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_unstruct_hex8_csr",
            group="feature_matrix",
            description="3D unstructured Hex8 irregular_cavity_3d CSR RK4 acoustic_normal_acceleration particle_velocity",
            requires_gmsh=True,
            config={
                "geometry": {"dimension": 3},
                "structure": {
                    "mode": "custom_mesh",
                    "regions": [
                        {
                            "name": "fluid",
                            "material_model": "fluid",
                            "rho": 1000.0,
                            "c": 1500.0,
                        }
                    ],
                    "parametric": {
                        "geometry": "irregular_cavity_3d",
                        "width": 0.010,
                        "height": 0.008,
                        "depth": 0.008,
                        "interface_amplitude": 0.0,
                        "h_mesh": 0.0028,
                    },
                },
                "acoustic_boundaries": {"bottom": "radiation"},
                "mesh": {
                    "source": "parametric_defect",
                    "element_type": "hex",
                    "degree": 1,
                },
                "excitation": {
                    "source_kind": "acoustic_normal_acceleration",
                    "source_physical_group": "top",
                    "source_region": "fluid",
                    "spatial_profile": "piston",
                    "piston_radius": 0.0025,
                    "source_type": "ricker",
                    "f_center": 400.0e3,
                    "source_amplitude": 1.0e4,
                    "source_center": [0.005, 0.008, 0.004],
                },
                "sensors": {
                    "observable": "particle_velocity",
                    "region": "fluid",
                    "points": [
                        [0.005, 0.005, 0.004],
                        [0.003, 0.005, 0.004],
                        [0.007, 0.005, 0.004],
                    ],
                    "sample_rate": "20 MHz",
                },
                "solver": {
                    "type": "explicit",
                    "engine": "csr",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "CFL": 0.7,
                    "duration": 3.5e-6,
                    "record_energy": True,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_unstruct_hex27_mf_coupled",
            group="feature_matrix",
            description="3D curved unstructured Hex27 Q2 sphere_in_fluid matrix_free RK4 radial sponge",
            requires_gmsh=True,
            config={
                "geometry": {"dimension": 3},
                "structure": {
                    "mode": "custom_mesh",
                    "regions": [
                        {
                            "name": "sphere",
                            "material_model": "isotropic",
                            "rho": 2700.0,
                            "E": 70.0e9,
                            "nu": 0.33,
                        },
                        {
                            "name": "fluid",
                            "material_model": "fluid",
                            "rho": 1000.0,
                            "c": 1500.0,
                        },
                    ],
                    "parametric": {
                        "geometry": "sphere_in_fluid",
                        "radius_sphere": 0.004,
                        "radius_outer": 0.016,
                        "radius_inner_sponge": 0.011,
                        "h_sphere": 0.004,
                        "h_fluid": 0.005,
                    },
                },
                "absorbing_boundaries": {
                    "type": "radial",
                    "radial": {"center": [0.0, 0.0, 0.0], "r_in": 0.011, "r_out": 0.016},
                },
                "acoustic_boundaries": {"outer": "radiation"},
                "mesh": {
                    "source": "parametric_defect",
                    "element_type": "hex",
                    "degree": 2,
                },
                "excitation": {
                    "source_kind": "acoustic_volume",
                    "source_region": "fluid",
                    "source_type": "ricker",
                    "f_center": 300.0e3,
                    "source_amplitude": 1.0e5,
                    "source_center": [-0.008, 0.0, 0.0],
                    "excitation_width": 0.003,
                },
                "sensors": {
                    "observable": "pressure",
                    "region": "fluid",
                    "points": [[-0.006, 0.003, 0.0], [0.0, 0.007, 0.0], [0.007, 0.0, 0.0]],
                    "sample_rate": "20 MHz",
                },
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "CFL": 0.7,
                    "duration": 3.0e-6,
                    "record_energy": True,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_unstruct_hex64_mf_q3_rkl2",
            group="feature_matrix",
            description="3D curved unstructured Hex64 Q3 sphere_in_fluid matrix_free rkl2_split viscoelastic",
            requires_gmsh=True,
            config={
                "geometry": {"dimension": 3},
                "structure": {
                    "mode": "custom_mesh",
                    "regions": [
                        {
                            "name": "sphere",
                            "material_model": "viscoelastic",
                            "rho": 2700.0,
                            "C": c3d_aniso,
                            "Cv": cv3d,
                        },
                        {
                            "name": "fluid",
                            "material_model": "fluid",
                            "rho": 1000.0,
                            "c": 1500.0,
                        },
                    ],
                    "parametric": {
                        "geometry": "sphere_in_fluid",
                        "radius_sphere": 0.004,
                        "radius_outer": 0.014,
                        "h_sphere": 0.0045,
                        "h_fluid": 0.0055,
                    },
                },
                "acoustic_boundaries": {"outer": "radiation"},
                "mesh": {
                    "source": "parametric_defect",
                    "element_type": "hex",
                    "degree": 3,
                },
                "excitation": {
                    "source_kind": "acoustic_volume",
                    "source_region": "fluid",
                    "source_type": "ricker",
                    "f_center": 300.0e3,
                    "source_amplitude": 1.0e5,
                    "source_center": [-0.007, 0.0, 0.0],
                    "excitation_width": 0.003,
                },
                "sensors": {
                    "observable": "pressure",
                    "region": "fluid",
                    "points": [[-0.0055, 0.003, 0.0], [0.0, 0.0065, 0.0], [0.0065, 0.0, 0.0]],
                    "sample_rate": "20 MHz",
                },
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "rkl2_split",
                    "step_bound": "certified",
                    "CFL": 0.7,
                    "duration": 5.0e-7,
                    "record_energy": True,
                },
            },
        ),
        GoldenCaseSpec(
            case_id="feat_3d_unstruct_hex125_mf_q4",
            group="feature_matrix",
            description="3D curved unstructured Hex125 Q4 irregular_cavity_3d matrix_free RK4 pressure",
            requires_gmsh=True,
            config={
                "geometry": {"dimension": 3},
                "structure": {
                    "mode": "custom_mesh",
                    "regions": [
                        {
                            "name": "fluid",
                            "material_model": "fluid",
                            "rho": 1000.0,
                            "c": 1500.0,
                        }
                    ],
                    "parametric": {
                        "geometry": "irregular_cavity_3d",
                        "width": 0.010,
                        "height": 0.008,
                        "depth": 0.008,
                        "interface_amplitude": 0.0,
                        "h_mesh": 0.005,
                    },
                },
                "acoustic_boundaries": {"top": "radiation"},
                "mesh": {
                    "source": "parametric_defect",
                    "element_type": "hex",
                    "degree": 4,
                },
                "excitation": {
                    "source_kind": "acoustic_volume",
                    "source_region": "fluid",
                    "source_type": "ricker",
                    "f_center": 400.0e3,
                    "source_amplitude": 1.0e5,
                    "source_center": [0.005, 0.004, 0.004],
                    "excitation_width": 0.0025,
                },
                "sensors": {
                    "observable": "pressure",
                    "region": "fluid",
                    "points": [
                        [0.003, 0.004, 0.004],
                        [0.005, 0.006, 0.004],
                        [0.007, 0.004, 0.004],
                    ],
                    "sample_rate": "20 MHz",
                },
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "CFL": 0.7,
                    "duration": 2.0e-6,
                    "record_energy": True,
                },
            },
        ),
    ]
    return cases


def all_golden_cases() -> list[GoldenCaseSpec]:
    """Return every shipped config golden case followed by the 40 feature-matrix cases."""
    cases = [*_shipped_config_cases(), *_feature_matrix_cases()]
    ids = [c.case_id for c in cases]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate golden case_id detected")
    return cases


def build_raw_cfg(
    spec: GoldenCaseSpec,
    repo_root: Path,
    *,
    frozen_mesh_relpath: str | None = None,
) -> dict[str, Any]:
    """Construct the flat CPU FP64 config dict for one golden case."""
    from wavesimfem.config import flatten_config, load_config

    if spec.config_file is not None:
        raw = flatten_config(load_config(str(repo_root / spec.config_file)))
        for k, v in spec.overrides.items():
            if (
                k == "parametric"
                and isinstance(v, dict)
                and isinstance(raw.get("parametric"), dict)
            ):
                merged = dict(raw["parametric"])
                merged.update(v)
                raw["parametric"] = merged
            else:
                raw[k] = v
    elif spec.config is not None:
        raw = flatten_config(spec.config)
    else:
        raise ValueError(f"Case {spec.case_id} has neither config_file nor config")

    raw["device"] = "cpu"
    raw["precision"] = "double"
    raw["run_postprocess"] = False
    raw["write_vtk"] = False
    raw["quick_plot"] = False
    raw["save_mesh"] = False
    raw.pop("write_vtx", None)
    raw.pop("output_dir", None)

    if frozen_mesh_relpath is not None:
        raw["mesh_source"] = "msh"
        raw["mesh_file"] = str((repo_root / frozen_mesh_relpath).resolve())
        raw.pop("parametric", None)
        raw.pop("cracks", None)

    return raw


def canonical_resolved_yaml(resolved: dict[str, Any], repo_root: Path) -> str:
    """Serialize a resolved config deterministically without machine-specific absolute paths."""
    from wavesimfem.config import dump_config

    clean = {k: v for k, v in sorted(resolved.items()) if not k.startswith("_")}
    clean.pop("output_dir", None)
    clean["save_mesh"] = False
    mf = clean.get("mesh_file")
    if isinstance(mf, str) and mf:
        try:
            clean["mesh_file"] = Path(mf).resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            clean["mesh_file"] = Path(mf).name
    with tempfile.TemporaryDirectory(prefix="golden_cfg_") as tmp:
        out_path = Path(tmp) / "resolved.yaml"
        dump_config(clean, out_path)
        return out_path.read_text(encoding="utf-8")


def decimate_indices(n_samples: int, max_samples: int) -> np.ndarray:
    """Return deterministic uniform decimation indices always including endpoints."""
    if n_samples <= 0:
        raise ValueError("Cannot decimate empty time series")
    if n_samples <= max_samples:
        return np.arange(n_samples, dtype=np.int64)
    stride = max(1, math.ceil(n_samples / max_samples))
    idx = np.arange(0, n_samples, stride, dtype=np.int64)
    if idx[-1] != n_samples - 1:
        idx = np.append(idx, n_samples - 1)
    return idx


def execute_golden_case(
    spec: GoldenCaseSpec,
    repo_root: Path,
    *,
    frozen_mesh_relpath: str | None = None,
    save_mesh_path: Path | None = None,
) -> tuple[dict[str, np.ndarray], str, float]:
    """Run one golden case on CPU FP64 and return ``(arrays, canonical_yaml, wall_s)``."""
    from wavesimfem.config import parse_and_resolve_config
    from wavesimfem.device import CPU_DEVICE
    from wavesimfem.reporting import set_verbosity
    from wavesimfem.solvers import build_problem, solve_explicit, solve_implicit

    set_verbosity("ERROR")
    raw = build_raw_cfg(spec, repo_root, frozen_mesh_relpath=frozen_mesh_relpath)

    tmp_mesh_dir: Path | None = None
    if save_mesh_path is not None:
        tmp_mesh_dir = Path(tempfile.mkdtemp(prefix=f"golden_mesh_{spec.case_id}_"))
        raw["save_mesh"] = True
        raw["output_dir"] = str(tmp_mesh_dir)

    try:
        resolved = parse_and_resolve_config(custom_cfg=raw)
        canon_yaml = canonical_resolved_yaml(resolved, repo_root)

        t0 = time.perf_counter()
        model = build_problem(resolved)
        if save_mesh_path is not None and tmp_mesh_dir is not None:
            generated_msh = tmp_mesh_dir / "mesh.msh"
            if generated_msh.is_file():
                save_mesh_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(generated_msh, save_mesh_path)

        if resolved["solver_type"] == "implicit":
            res = solve_implicit(model, device=CPU_DEVICE, quiet=True)
        else:
            res = solve_explicit(model, device=CPU_DEVICE, quiet=True)
        wall_s = time.perf_counter() - t0
    finally:
        if tmp_mesh_dir is not None:
            shutil.rmtree(tmp_mesh_dir, ignore_errors=True)

    times_full = np.asarray(res.times, dtype=np.float64)
    idx = decimate_indices(len(times_full), spec.max_samples)

    arrays: dict[str, np.ndarray] = {
        "times": times_full[idx],
        "dt": np.array(float(res.dt), dtype=np.float64),
        "n_steps": np.array(int(res.n_steps), dtype=np.int64),
        "n_samples_raw": np.array(len(times_full), dtype=np.int64),
        "decimate_indices": idx,
        "resolved_config_yaml": np.array(canon_yaml),
    }

    max_abs = 0.0
    if hasattr(res, "histories"):
        for key in sorted(res.histories):
            arr = np.asarray(res.histories[key], dtype=np.float64)[idx]
            arrays[key] = arr
            if arr.size:
                max_abs = max(max_abs, float(np.max(np.abs(arr))))
    else:
        for key, val in (
            ("sensor_data_x", res.sensor_data_x),
            ("sensor_data_y", res.sensor_data_y),
            ("sensor_data_z", getattr(res, "sensor_data_z", None)),
        ):
            if val is not None:
                arr = np.asarray(val, dtype=np.float64)[idx]
                arrays[key] = arr
                if arr.size:
                    max_abs = max(max_abs, float(np.max(np.abs(arr))))

    if hasattr(res, "fluid_energy"):
        fe = np.asarray(res.fluid_energy, dtype=np.float64)
        if fe.size > 0:
            arrays["fluid_energy"] = fe[idx] if fe.shape[0] == len(times_full) else fe

    for k, arr in arrays.items():
        if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
            raise FloatingPointError(f"{spec.case_id}: non-finite values in '{k}'")
    if max_abs == 0.0:
        raise ValueError(
            f"{spec.case_id}: all sensor histories are identically zero; check duration/sensor placement"
        )

    return arrays, canon_yaml, wall_s


def _compare_runs(
    a: dict[str, np.ndarray], b: dict[str, np.ndarray]
) -> tuple[bool, float, list[str]]:
    """Compare two golden runs; return ``(bit_identical, max_rel_diff, diff_keys)``."""
    keys_a = sorted(a.keys())
    keys_b = sorted(b.keys())
    if keys_a != keys_b:
        return False, float("inf"), [f"keys:{keys_a}!={keys_b}"]

    bit_identical = True
    max_rel = 0.0
    diff_keys: list[str] = []
    for k in keys_a:
        va, vb = a[k], b[k]
        if k == "resolved_config_yaml":
            if str(va.item()) != str(vb.item()):
                bit_identical = False
                diff_keys.append(k)
            continue
        if va.shape != vb.shape or va.dtype != vb.dtype:
            return False, float("inf"), [f"shape_or_dtype:{k}"]
        if not np.array_equal(va, vb):
            bit_identical = False
            diff_keys.append(k)
            if np.issubdtype(va.dtype, np.floating):
                denom = max(float(np.max(np.abs(va))), float(np.max(np.abs(vb))), 1e-30)
                rel = float(np.max(np.abs(va - vb))) / denom
                max_rel = max(max_rel, rel)
            else:
                max_rel = float("inf")
    return bit_identical, max_rel, diff_keys


def _run_subprocess_case(
    case_id: str,
    *,
    out_npz: Path,
    out_meta: Path,
    frozen_mesh_relpath: str | None = None,
    save_mesh_path: Path | None = None,
) -> dict[str, Any]:
    """Run one golden case in a fresh Python subprocess."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_worker-case",
        case_id,
        "--_worker-npz",
        str(out_npz),
        "--_worker-meta",
        str(out_meta),
    ]
    if frozen_mesh_relpath is not None:
        cmd.extend(["--_worker-frozen-mesh", frozen_mesh_relpath])
    if save_mesh_path is not None:
        cmd.extend(["--_worker-save-mesh", str(save_mesh_path)])

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONHASHSEED"] = "0"
    env.update(GOLDEN_THREAD_ENV)
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker failed for {case_id} (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(out_meta.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_npz_dict(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _worker_main(args: argparse.Namespace) -> int:
    by_id = {c.case_id: c for c in all_golden_cases()}
    spec = by_id[args._worker_case]
    save_mesh = Path(args._worker_save_mesh) if args._worker_save_mesh else None
    arrays, canon_yaml, wall_s = execute_golden_case(
        spec,
        REPO_ROOT,
        frozen_mesh_relpath=args._worker_frozen_mesh,
        save_mesh_path=save_mesh,
    )
    out_npz = Path(args._worker_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **arrays)
    meta = {
        "case_id": spec.case_id,
        "wall_s": wall_s,
        "config_sha256": hashlib.sha256(canon_yaml.encode("utf-8")).hexdigest(),
        "dt": float(arrays["dt"].item()),
        "n_steps": int(arrays["n_steps"].item()),
        "n_samples_raw": int(arrays["n_samples_raw"].item()),
        "n_samples_stored": len(arrays["times"]),
        "history_keys": sorted(k for k in arrays if k.startswith("sensor_data_")),
        "has_fluid_energy": "fluid_energy" in arrays,
    }
    Path(args._worker_meta).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


def _validate_only(cases: list[GoldenCaseSpec]) -> int:
    from wavesimfem.config import parse_and_resolve_config

    print(f"Validating {len(cases)} golden case configs...")
    for spec in cases:
        raw = build_raw_cfg(spec, REPO_ROOT)
        parse_and_resolve_config(custom_cfg=raw)
    print(f"All {len(cases)} configs resolved cleanly.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true", help="Only resolve all configs")
    parser.add_argument(
        "--only", action="append", default=[], help="Generate only named case_id(s)"
    )
    parser.add_argument("--_worker-case", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-npz", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-meta", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-frozen-mesh", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-save-mesh", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args._worker_case is not None:
        return _worker_main(args)

    cases = all_golden_cases()
    if args.only:
        want = set(args.only)
        cases = [c for c in cases if c.case_id in want]
        if not cases:
            raise SystemExit(f"No matching cases for --only {args.only}")

    if args.validate_only:
        return _validate_only(cases)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    old_manifest: dict[str, Any] = {}
    existing_entries: dict[str, dict[str, Any]] = {}
    if args.only and MANIFEST_PATH.is_file():
        old_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        for entry in old_manifest.get("cases", []):
            existing_entries[entry["id"]] = entry

    work_dir = Path(tempfile.mkdtemp(prefix="wavesim_make_goldens_"))
    entries: list[dict[str, Any]] = []
    try:
        for i, spec in enumerate(cases, start=1):
            print(f"[{i:02d}/{len(cases):02d}] {spec.case_id} ...", flush=True)
            npz1 = work_dir / f"{spec.case_id}_r1.npz"
            meta1_p = work_dir / f"{spec.case_id}_r1.json"
            npz2 = work_dir / f"{spec.case_id}_r2.npz"
            meta2_p = work_dir / f"{spec.case_id}_r2.json"

            frozen_mesh_rel: str | None = None
            determinism = "bit_identical"
            rtol = 0.0
            tolerance_reason: str | None = None

            if spec.requires_gmsh:
                # Always freeze Gmsh .msh files so golden replay is reproducible across
                # Linux/macOS/Windows and Gmsh versions (live 3D Delaunay/OCC meshes differ).
                MESH_DIR.mkdir(parents=True, exist_ok=True)
                frozen_mesh_path = MESH_DIR / f"{spec.case_id}.msh"
                if not frozen_mesh_path.is_file():
                    mesh_tmp_npz = work_dir / f"{spec.case_id}_gen.npz"
                    mesh_tmp_meta = work_dir / f"{spec.case_id}_gen.json"
                    _run_subprocess_case(
                        spec.case_id,
                        out_npz=mesh_tmp_npz,
                        out_meta=mesh_tmp_meta,
                        save_mesh_path=frozen_mesh_path,
                    )
                if not frozen_mesh_path.is_file():
                    raise RuntimeError(f"{spec.case_id}: failed to save frozen Gmsh mesh")
                frozen_mesh_rel = frozen_mesh_path.relative_to(REPO_ROOT).as_posix()
                meta1 = _run_subprocess_case(
                    spec.case_id,
                    out_npz=npz1,
                    out_meta=meta1_p,
                    frozen_mesh_relpath=frozen_mesh_rel,
                )
                meta2 = _run_subprocess_case(
                    spec.case_id,
                    out_npz=npz2,
                    out_meta=meta2_p,
                    frozen_mesh_relpath=frozen_mesh_rel,
                )
                arr1 = _load_npz_dict(npz1)
                arr2 = _load_npz_dict(npz2)
                same, max_rel, diff_keys = _compare_runs(arr1, arr2)
                final_npz_src = npz1
                final_meta = meta1
                if same:
                    determinism = "bit_identical"
                    rtol = 0.0
                    tolerance_reason = (
                        "Froze .msh mesh file for cross-OS and cross-Gmsh-version replay"
                    )
                elif max_rel <= 1e-12:
                    determinism = "rtol"
                    rtol = 1e-12
                    tolerance_reason = (
                        f"Frozen .msh plus cross-process FP jitter "
                        f"(max_rel={max_rel:.2e} on {diff_keys})"
                    )
                else:
                    raise RuntimeError(
                        f"{spec.case_id}: even with frozen mesh, "
                        f"max_rel={max_rel:.2e} > 1e-12 ({diff_keys})"
                    )
            else:
                meta1 = _run_subprocess_case(spec.case_id, out_npz=npz1, out_meta=meta1_p)
                meta2 = _run_subprocess_case(spec.case_id, out_npz=npz2, out_meta=meta2_p)
                arr1 = _load_npz_dict(npz1)
                arr2 = _load_npz_dict(npz2)
                same, max_rel, diff_keys = _compare_runs(arr1, arr2)
                final_npz_src = npz1
                final_meta = meta1
                if not same:
                    if max_rel <= 1e-12:
                        determinism = "rtol"
                        rtol = 1e-12
                        tolerance_reason = (
                            f"Cross-process floating-point reduction jitter "
                            f"(max_rel={max_rel:.2e} on {diff_keys})"
                        )
                    else:
                        raise RuntimeError(
                            f"{spec.case_id}: non-deterministic beyond 1e-12 "
                            f"(max_rel={max_rel:.2e} on {diff_keys})"
                        )

            dest_npz = DATA_DIR / f"{spec.case_id}.npz"
            shutil.copy2(final_npz_src, dest_npz)

            wall_s = round(0.5 * (float(meta1["wall_s"]) + float(meta2["wall_s"])), 3)
            if frozen_mesh_rel is not None:
                wall_s = round(float(final_meta["wall_s"]), 3)

            markers: list[str] = []
            if spec.case_id in CI_CASE_IDS:
                markers.append("ci")
            elif wall_s > SLOW_THRESHOLD_SECONDS:
                markers.append("slow")

            entry: dict[str, Any] = {
                "id": spec.case_id,
                "group": spec.group,
                "description": spec.description,
                "config_file": spec.config_file,
                "overrides": spec.overrides if spec.config_file is not None else None,
                "config": spec.config if spec.config_file is None else None,
                "frozen_mesh": frozen_mesh_rel,
                "frozen_mesh_sha256": (
                    _sha256_file(REPO_ROOT / frozen_mesh_rel) if frozen_mesh_rel else None
                ),
                "requires_gmsh": spec.requires_gmsh,
                "decimate_max_samples": spec.max_samples,
                "npz_file": f"data/{spec.case_id}.npz",
                "npz_sha256": _sha256_file(dest_npz),
                "npz_bytes": dest_npz.stat().st_size,
                "config_sha256": final_meta["config_sha256"],
                "dt": final_meta["dt"],
                "n_steps": final_meta["n_steps"],
                "n_samples_raw": final_meta["n_samples_raw"],
                "n_samples_stored": final_meta["n_samples_stored"],
                "history_keys": final_meta["history_keys"],
                "has_fluid_energy": final_meta["has_fluid_energy"],
                "determinism": determinism,
                "rtol": rtol,
                "tolerance_reason": tolerance_reason,
                "markers": markers,
                **({"local_only": True} if spec.case_id in LOCAL_ONLY_CASE_IDS else {}),
                **({"local_only": True} if spec.case_id in LOCAL_ONLY_CASE_IDS else {}),
                "baseline_wall_s": wall_s,
            }
            entries.append(entry)
            existing_entries[spec.case_id] = entry
            print(
                f"    OK ({wall_s:.2f}s, {dest_npz.stat().st_size / 1024:.1f} KB, "
                f"{determinism}, markers={markers})",
                flush=True,
            )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    ordered_ids = [c.case_id for c in all_golden_cases()]
    merged = [existing_entries[cid] for cid in ordered_ids if cid in existing_entries]

    total_bytes = sum(p.stat().st_size for p in GOLDEN_DIR.rglob("*") if p.is_file())
    if total_bytes > MAX_TOTAL_BYTES:
        raise RuntimeError(
            f"tests/golden total size {total_bytes / (1024**2):.2f} MB exceeds 20 MB budget"
        )

    import platform

    import scipy

    import wavesimfem

    gmsh_ver: str | None = None
    try:
        import gmsh

        gmsh_ver = str(getattr(gmsh, "__version__", getattr(gmsh, "GMSH_API_VERSION", ""))) or None
    except ImportError:
        gmsh_ver = None

    if args.only and old_manifest:
        manifest = {
            **old_manifest,
            "n_cases": len(merged),
            "total_data_bytes": sum(e["npz_bytes"] for e in merged),
            "cases": merged,
        }
    else:
        manifest = {
            "schema_version": 1,
            "baseline_version": getattr(wavesimfem, "__version__", "1.5.5"),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "gmsh": gmsh_ver,
            "blas_threads": GOLDEN_BLAS_THREADS,
            "thread_env": dict(GOLDEN_THREAD_ENV),
            "n_cases": len(merged),
            "total_data_bytes": sum(e["npz_bytes"] for e in merged),
            "cases": merged,
        }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    total_with_manifest = sum(p.stat().st_size for p in GOLDEN_DIR.rglob("*") if p.is_file())
    print(
        f"\nWrote {len(merged)} golden cases to {GOLDEN_DIR} "
        f"(total size: {total_with_manifest / (1024**2):.2f} MB)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
