"""Comprehensive machine-precision verification of the structured Q1/Q2 matrix-free engine.

Cross-verifies every operator, boundary condition, ALID sponge, constitutive law
(including monoclinic anisotropy D16/D26 != 0 and Kelvin-Voigt viscoelasticity),
multi-slab fluid-solid coupling, Dirichlet pressure lifting, sensor observable
(displacement, velocity, pressure, particle_velocity), consistent fluid energy,
Gershgorin bound, Lanczos bound, archive schema, CLI integration, and batched
sweep API directly against live DOLFINx 0.10.0 / PETSc / SciPy CSR reference runs.
"""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from wavesimfem import (
    build_matrix_free_model,
    load_config,
    matrix_free_gershgorin_bounds,
    matrix_free_lanczos_bounds,
    parse_and_resolve_config,
    run_batched_sweep,
    run_matrix_free_simulation,
    run_simulation,
    solve_matrix_free,
)
from wavesimfem._mf_cuda_kernels import get_cuda_source
from wavesimfem.device import is_cupy_available
from wavesimfem.matrix_free import _apply_fluid_phys_op, _apply_solid_phys_op


# ---------------------------------------------------------------------------
# Helpers: Exact DOF coordinate maps between structured grid and DOLFINx
# ---------------------------------------------------------------------------
def _solid_node_coords(model) -> np.ndarray:
    """Return physical (x, y) coordinates of every node in the solid (Ny_s, Nx) grid."""
    x_nodes = np.linspace(0.0, model.layout.plate_length, model.Nx)
    y_nodes = np.zeros(model.Ny_s, dtype=np.float64)
    for rs in model.regions:
        if rs.is_fluid:
            continue
        n_r = rs.node_row_end - rs.node_row_start + 1
        y_nodes[rs.node_row_start : rs.node_row_end + 1] = np.linspace(rs.y_bot, rs.y_top, n_r)
    xx, yy = np.meshgrid(x_nodes, y_nodes)
    return np.column_stack([xx.ravel(), yy.ravel()])


def _fluid_node_coords(model) -> np.ndarray:
    """Return physical (x, y) coordinates of every node in the fluid (Ny_f, Nx) grid."""
    x_nodes = np.linspace(0.0, model.layout.plate_length, model.Nx)
    y_nodes = np.zeros(model.Ny_f, dtype=np.float64)
    for rs in model.regions:
        if not rs.is_fluid:
            continue
        n_r = rs.node_row_end - rs.node_row_start + 1
        y_nodes[rs.node_row_start : rs.node_row_end + 1] = np.linspace(rs.y_bot, rs.y_top, n_r)
    xx, yy = np.meshgrid(x_nodes, y_nodes)
    return np.column_stack([xx.ravel(), yy.ravel()])


def _match_coords(src_xy: np.ndarray, dst_xy: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Return index ``idx`` such that ``dst_xy[idx[k]] == src_xy[k]``."""
    # Quantize coordinates on a fine integer grid for O(N) exact matching
    scale = max(float(np.ptp(dst_xy[:, 0])), float(np.ptp(dst_xy[:, 1])), 1.0)
    q = 1.0 / (tol * scale)
    lookup = {(round(float(x) * q), round(float(y) * q)): i for i, (x, y) in enumerate(dst_xy)}
    out = np.empty(len(src_xy), dtype=np.intp)
    for k, (x, y) in enumerate(src_xy):
        key = (round(float(x) * q), round(float(y) * q))
        out[k] = lookup[key]
    return out


def _petsc_to_dense_vec_apply(mat, vec_np: np.ndarray) -> np.ndarray:
    x = mat.createVecRight()
    y = mat.createVecLeft()
    try:
        x.array[:] = vec_np
        mat.mult(x, y)
        return y.array_r.copy()
    finally:
        x.destroy()
        y.destroy()


def _base_plate_cfg(tmp_path, *, degree: int = 2, nx: int = 16, ny: int = 3) -> dict:
    return {
        "solver_type": "explicit",
        "device": "cpu",
        "sensing_length": 0.012,
        "absorb_length": 0.0045,  # intentionally non-cell-aligned sponge!
        "f_center": 5e5,
        "source_x": 0.006,
        "sensor_offset": 0.0015,
        "sensor_pitch": 0.001,
        "n_sensors": 5,
        "duration": 4e-6,
        "max_frequency": 1e6,
        "nx": nx,
        "ny_per_region": [ny],
        "CFL": 0.75,
        "degree": degree,
        "run_postprocess": False,
        "quick_plot": False,
        "output_dir": str(tmp_path),
        "structure_mode": "1_layer",
        "single_layer": {
            "name": "Aluminum",
            "thickness": 0.001,
            "rho": 2700.0,
            "E": 70e9,
            "nu": 0.33,
            "material_model": "isotropic",
        },
    }


def _trilayer_coupled_cfg(tmp_path, *, degree: int = 2) -> dict:
    """Fluid-bottom / anisotropic-viscoelastic-solid / fluid-top stack (2 disconnected fluid slabs!)."""
    return {
        "solver_type": "explicit",
        "device": "cpu",
        "sensing_length": 0.010,
        "absorb_length": 0.0033,  # non-cell-aligned
        "f_center": 5e5,
        "source_kind": "traction",
        "source_boundary": "interface",
        "source_y": 0.001,
        "source_region": "plate",
        "source_fx": 0.4,
        "source_fy": 0.9,
        "source_x": 0.005,
        "sensor_offset": 0.0015,
        "sensor_pitch": 0.001,
        "n_sensors": 4,
        "sensor_y": 0.001,
        "sensor_region": "plate",
        "sensor_observable": "velocity",
        "duration": 3.5e-6,
        "max_frequency": 1e6,
        "nx": 14,
        "ny_per_region": [3, 2, 3],
        "CFL": 0.7,
        "degree": degree,
        "run_postprocess": False,
        "quick_plot": False,
        "output_dir": str(tmp_path),
        "structure_mode": "plate_in_halfspaces",
        "bottom_halfspace": {
            "name": "water_bot",
            "thickness": 0.002,
            "absorb_depth": 0.0009,  # non-cell-aligned vertical sponge
            "material_model": "fluid",
            "fluid_formulation": "acoustic",
            "rho": 1000.0,
            "c": 1480.0,
        },
        "layers": [
            {
                "name": "plate",
                "thickness": 0.001,
                "material_model": "viscoelastic",
                "rho": 1600.0,
                # Monoclinic symmetric positive-definite C and Cv with nonzero D16, D26!
                "C": [1.1e11, 1.2e10, 4.5e9, 1.8e10, -2.5e9, 7.0e9],
                "Cv": [80.0, 12.0, 5.0, 20.0, -3.0, 9.0],
            }
        ],
        "top_halfspace": {
            "name": "oil_top",
            "thickness": 0.0018,
            "absorb_depth": 0.00075,
            "material_model": "fluid",
            "fluid_formulation": "acoustic",
            "rho": 850.0,
            "c": 1350.0,
        },
        "acoustic_boundaries": {
            "top": "radiation",
            "bottom": "radiation",
            "left": "rigid",
            "right": "radiation",
        },
    }


def _pure_fluid_prescribed_cfg(tmp_path, *, degree: int = 2, observable: str = "pressure") -> dict:
    return {
        "solver_type": "explicit",
        "device": "cpu",
        "sensing_length": 0.010,
        "absorb_length": 0.0027,
        "f_center": 4e5,
        "source_kind": "acoustic_pressure",
        "source_amplitude": 2.5e4,
        "source_boundary": "top",
        "source_x": 0.0045,
        "sensor_offset": 0.0012,
        "sensor_pitch": 0.001,
        "n_sensors": 5,
        "sensor_y": 0.0011,
        "sensor_observable": observable,
        "duration": 4e-6,
        "max_frequency": 1e6,
        "nx": 14,
        "ny_per_region": [4],
        "CFL": 0.75,
        "degree": degree,
        "run_postprocess": False,
        "quick_plot": False,
        "output_dir": str(tmp_path),
        "structure_mode": "1_layer",
        "single_layer": {
            "name": "water",
            "thickness": 0.0025,
            "material_model": "fluid",
            "fluid_formulation": "acoustic",
            "rho": 1000.0,
            "c": 1480.0,
        },
        "acoustic_boundaries": {
            "top": "rigid",
            "bottom": "pressure_release",
            "left": "radiation",
            "right": "radiation",
        },
    }


# ---------------------------------------------------------------------------
# 1. Zero-DOLFINx Import Hygiene & CUDA Source Sanity
# ---------------------------------------------------------------------------
def test_matrix_free_import_does_not_load_dolfinx_or_mpi():
    code = (
        "import sys\n"
        "import wavesimfem.matrix_free\n"
        "for mod in ('dolfinx', 'petsc4py', 'mpi4py', 'ufl'):\n"
        "    assert mod not in sys.modules, f'Unexpected heavy import: {mod}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("dtype_name", ["float64", "float32"])
def test_cuda_kernel_source_generation_sanity(degree, dtype_name):
    src = get_cuda_source(degree, dtype_name)
    assert f"#define DEG {degree}" in src
    assert f"#define REAL {'float' if dtype_name == 'float32' else 'double'}" in src
    for entry in (
        "solid_rk4_stage",
        "fluid_rk4_stage",
        "solid_cd2_step",
        "fluid_cd2_step",
        "solid_scaled_matvec",
        "fluid_scaled_matvec",
        "sample_sensors_kernel",
        "sample_velocity_blend_kernel",
        "fluid_energy_cells_kernel",
        "bump_int_kernel",
        "zero_energy_row_kernel",
    ):
        assert f"__global__ void {entry}(" in src
    assert src.count("{") == src.count("}")


# ---------------------------------------------------------------------------
# 2. Exact Operator, Load, Lifting & Gershgorin Parity Against DOLFINx 0.10.0
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("degree", [1, 2])
def test_coupled_monoclinic_visco_operators_and_bounds_match_dolfinx(tmp_path, degree):
    from wavesimfem.acoustic_time import _mass_lump, _pressure_lumped_mass, coupled_rk4_bounds
    from wavesimfem.acoustics import build_acoustic_problem

    cfg = parse_and_resolve_config(custom_cfg=_trilayer_coupled_cfg(tmp_path, degree=degree))
    model = build_matrix_free_model(cfg)
    prob = build_acoustic_problem(cfg)
    try:
        assert model.n_solid_dofs == prob.operators.Ms.getSize()[0]
        assert model.n_fluid_dofs == prob.operators.Mp.getSize()[0]

        # Build coordinate permutation from structured grid -> DOLFINx restricted vectors
        s_coords = _solid_node_coords(model)
        u_xy_dolfinx = prob.u_coords[0::2, :2]
        s_map = _match_coords(u_xy_dolfinx, s_coords)  # dolfinx_node -> mf_flat_node

        f_coords = _fluid_node_coords(model)
        f_map = _match_coords(prob.p_coords[:, :2], f_coords)  # dolfinx_p_dof -> mf_flat_node

        # 1. Exact pre-elimination lumped masses
        ms_dolfinx = _mass_lump(prob.operators.Ms)
        ms_mf_grid = (model.wy_s[:, None] * model.wx[None, :]).ravel()
        np.testing.assert_allclose(ms_mf_grid[s_map], ms_dolfinx[0::2], rtol=1e-13, atol=1e-18)
        np.testing.assert_allclose(ms_mf_grid[s_map], ms_dolfinx[1::2], rtol=1e-13, atol=1e-18)

        mp_dolfinx = _pressure_lumped_mass(prob.operators)
        mp_mf_grid = (model.wy_p[:, None] * model.wx[None, :]).ravel()
        np.testing.assert_allclose(mp_mf_grid[f_map], mp_dolfinx, rtol=1e-13, atol=1e-24)

        # 2. Exact Ks, Ds (monoclinic + visco + 4-side sponges), Kp, Dp (sponges + radiation)
        rng = np.random.default_rng(42)
        u1 = rng.standard_normal((model.Ny_s, model.Nx))
        u2 = rng.standard_normal((model.Ny_s, model.Nx))
        u_dolfinx = np.empty(model.n_solid_dofs, dtype=np.float64)
        u_dolfinx[0::2] = u1.ravel()[s_map]
        u_dolfinx[1::2] = u2.ravel()[s_map]

        r1_k, r2_k = _apply_solid_phys_op(model, u1, u2, include_k=True, include_d=False)
        ks_dolfinx = _petsc_to_dense_vec_apply(prob.operators.Ks, u_dolfinx)
        np.testing.assert_allclose(r1_k.ravel()[s_map], ks_dolfinx[0::2], rtol=1e-12, atol=1e-6)
        np.testing.assert_allclose(r2_k.ravel()[s_map], ks_dolfinx[1::2], rtol=1e-12, atol=1e-6)

        r1_d, r2_d = _apply_solid_phys_op(model, u1, u2, include_k=False, include_d=True)
        ds_dolfinx = _petsc_to_dense_vec_apply(prob.operators.Ds, u_dolfinx)
        np.testing.assert_allclose(r1_d.ravel()[s_map], ds_dolfinx[0::2], rtol=1e-12, atol=1e-6)
        np.testing.assert_allclose(r2_d.ravel()[s_map], ds_dolfinx[1::2], rtol=1e-12, atol=1e-6)

        p_grid = rng.standard_normal((model.Ny_f, model.Nx)) * model.free_p_mask
        p_dolfinx = p_grid.ravel()[f_map]

        rp_k = _apply_fluid_phys_op(model, p_grid, include_k=True, include_d=False)
        kp_dolfinx = _petsc_to_dense_vec_apply(prob.operators.Kp, p_dolfinx)
        np.testing.assert_allclose(rp_k.ravel()[f_map], kp_dolfinx, rtol=1e-12, atol=1e-12)

        rp_d = _apply_fluid_phys_op(model, p_grid, include_k=False, include_d=True)
        dp_dolfinx = _petsc_to_dense_vec_apply(prob.operators.Dp, p_dolfinx)
        np.testing.assert_allclose(rp_d.ravel()[f_map], dp_dolfinx, rtol=1e-12, atol=1e-12)

        # 3. Exact spatial traction load on internal interface
        ls_dolfinx = prob.forcing.solid[0].array_r
        sqrt_ms = np.sqrt(model.wy_s[:, None] * model.wx[None, :])
        ls1_mf = (model.load_u1 * sqrt_ms).ravel()[s_map]
        ls2_mf = (model.load_u2 * sqrt_ms).ravel()[s_map]
        np.testing.assert_allclose(ls1_mf, ls_dolfinx[0::2], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(ls2_mf, ls_dolfinx[1::2], rtol=1e-12, atol=1e-14)

        # 4. Exact Gershgorin bounds parity
        b_dolfinx = coupled_rk4_bounds(prob.operators)
        b_mf = matrix_free_gershgorin_bounds(model)
        for key in ("stiffness", "damping", "coupling", "radius", "dt_limit"):
            np.testing.assert_allclose(b_mf[key], b_dolfinx[key], rtol=1e-12, atol=0.0)
    finally:
        prob.destroy()


@pytest.mark.parametrize("degree", [1, 2])
def test_prescribed_pressure_lifting_and_bounds_match_dolfinx(tmp_path, degree):
    from wavesimfem.acoustic_time import coupled_rk4_bounds
    from wavesimfem.acoustics import build_acoustic_problem

    cfg = parse_and_resolve_config(custom_cfg=_pure_fluid_prescribed_cfg(tmp_path, degree=degree))
    model = build_matrix_free_model(cfg)
    prob = build_acoustic_problem(cfg)
    try:
        assert model.n_fluid_dofs == prob.operators.Mp.getSize()[0]
        f_coords = _fluid_node_coords(model)
        f_map = _match_coords(prob.p_coords[:, :2], f_coords)
        sqrt_mp = np.sqrt(model.wy_p[:, None] * model.wx[None, :])

        # Check press_0 = -Kp * p_D and lift_dp = Dp * p_D
        p0_dolfinx = prob.forcing.lumped_pressure[0].array_r
        p0_mf = (model.load_p0 * sqrt_mp).ravel()[f_map]
        np.testing.assert_allclose(p0_mf, p0_dolfinx, rtol=1e-12, atol=1e-12)

        dp_dolfinx = prob.forcing.lumped_pressure[2].array_r
        dp_mf = (model.load_dp * sqrt_mp).ravel()[f_map]
        np.testing.assert_allclose(dp_mf, dp_dolfinx, rtol=1e-12, atol=1e-12)

        # Exact Gershgorin bounds with mixed pressure_release + radiation + prescribed_pressure
        b_dolfinx = coupled_rk4_bounds(prob.operators)
        b_mf = matrix_free_gershgorin_bounds(model)
        for key in ("stiffness", "damping", "coupling", "radius", "dt_limit"):
            np.testing.assert_allclose(b_mf[key], b_dolfinx[key], rtol=1e-12, atol=0.0)
    finally:
        prob.destroy()


@pytest.mark.parametrize(
    "source_kind,source_boundary",
    [
        ("acoustic_normal_acceleration", "top"),
        ("acoustic_normal_acceleration", "left"),
        ("acoustic_volume", "auto"),
        ("acoustic_pressure", "left"),
    ],
)
def test_all_acoustic_source_kinds_match_dolfinx(tmp_path, source_kind, source_boundary):
    from wavesimfem.acoustics import build_acoustic_problem

    cfg_raw = _pure_fluid_prescribed_cfg(tmp_path, degree=2)
    cfg_raw["source_kind"] = source_kind
    cfg_raw["source_boundary"] = source_boundary
    cfg_raw["acoustic_boundaries"] = {
        "top": "rigid",
        "bottom": "rigid",
        "left": "rigid",
        "right": "radiation",
    }
    if source_boundary == "left":
        cfg_raw["source_x"] = 0.0
    if source_kind == "acoustic_volume":
        cfg_raw["source_region"] = "water"
        cfg_raw["source_boundary"] = "auto"

    cfg = parse_and_resolve_config(custom_cfg=cfg_raw)
    model = build_matrix_free_model(cfg)
    prob = build_acoustic_problem(cfg)
    try:
        f_coords = _fluid_node_coords(model)
        f_map = _match_coords(prob.p_coords[:, :2], f_coords)
        sqrt_mp = np.sqrt(model.wy_p[:, None] * model.wx[None, :])

        p0_dolfinx = prob.forcing.lumped_pressure[0].array_r
        p0_mf = (model.load_p0 * sqrt_mp).ravel()[f_map]
        np.testing.assert_allclose(p0_mf, p0_dolfinx, rtol=1e-12, atol=1e-14)
    finally:
        prob.destroy()


# ---------------------------------------------------------------------------
# 3. End-to-End RK4 Simulation Parity (Waveforms, Energy, Archives)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("source_type", ["ricker", "tone_burst"])
def test_solid_plate_end_to_end_parity_vs_dolfinx_csr(tmp_path, degree, source_type):
    cfg_csr = _base_plate_cfg(tmp_path / "csr", degree=degree)
    cfg_csr["source_type"] = source_type
    cfg_csr["engine"] = "csr"
    npz_csr, _ = run_simulation(cfg=cfg_csr)

    cfg_mf = _base_plate_cfg(tmp_path / "mf", degree=degree)
    cfg_mf["source_type"] = source_type
    cfg_mf["engine"] = "matrix_free"
    npz_mf, _ = run_simulation(cfg=cfg_mf)

    saved_mf = load_config(str(tmp_path / "mf" / "simulation_config.yaml"))
    assert saved_mf["runtime"]["engine"] == "matrix_free_cpu"
    assert saved_mf["runtime"]["step_bound"] == "gershgorin"

    with np.load(npz_csr) as d_csr, np.load(npz_mf) as d_mf:
        assert int(d_mf["schema_version"]) == 1
        assert d_mf["dt"] == pytest.approx(d_csr["dt"], rel=1e-12)
        np.testing.assert_allclose(d_mf["times"], d_csr["times"], rtol=1e-13, atol=0.0)
        scale_x = max(float(np.max(np.abs(d_csr["sensor_data_x"]))), 1e-20)
        scale_y = max(float(np.max(np.abs(d_csr["sensor_data_y"]))), 1e-20)
        assert scale_y > 0.0
        np.testing.assert_allclose(
            d_mf["sensor_data_x"], d_csr["sensor_data_x"], rtol=1e-11, atol=1e-12 * scale_x
        )
        np.testing.assert_allclose(
            d_mf["sensor_data_y"], d_csr["sensor_data_y"], rtol=1e-11, atol=1e-12 * scale_y
        )


@pytest.mark.parametrize(
    "observable,sensor_y,sensor_region",
    [
        ("velocity", 0.001, "plate"),
        ("displacement", 0.0005, "plate"),
        ("pressure", -0.0006, "water_bot"),
        ("particle_velocity", 0.0016, "oil_top"),
    ],
)
def test_coupled_trilayer_all_observables_and_fluid_energy_match_dolfinx(
    tmp_path, observable, sensor_y, sensor_region
):
    cfg_csr = _trilayer_coupled_cfg(tmp_path / "csr", degree=2)
    cfg_csr.update(
        sensor_observable=observable,
        sensor_y=sensor_y,
        sensor_region=sensor_region,
        engine="csr",
    )
    npz_csr, _ = run_simulation(cfg=cfg_csr)

    cfg_mf = _trilayer_coupled_cfg(tmp_path / "mf", degree=2)
    cfg_mf.update(
        sensor_observable=observable,
        sensor_y=sensor_y,
        sensor_region=sensor_region,
        engine="matrix_free",
    )
    npz_mf, _ = run_simulation(cfg=cfg_mf)

    keys = {
        "pressure": ("sensor_data_pressure",),
        "displacement": ("sensor_data_x", "sensor_data_y"),
        "velocity": ("sensor_data_vx", "sensor_data_vy"),
        "particle_velocity": ("sensor_data_vx", "sensor_data_vy"),
    }[observable]

    with np.load(npz_csr) as d_csr, np.load(npz_mf) as d_mf:
        assert int(d_mf["schema_version"]) == 2
        assert str(d_mf["sensor_observable"]) == observable
        assert d_mf["dt"] == pytest.approx(d_csr["dt"], rel=1e-12)
        for key in keys:
            ref = d_csr[key]
            got = d_mf[key]
            peak = max(float(np.max(np.abs(ref))), 1e-20)
            assert peak > 0.0
            np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12 * peak)
        # Exact consistent fluid pressure & kinetic energy parity!
        for ekey in ("fluid_pressure_energy", "fluid_kinetic_energy"):
            eref = d_csr[ekey]
            egot = d_mf[ekey]
            epeak = max(float(np.max(np.abs(eref))), 1e-30)
            assert epeak > 0.0
            np.testing.assert_allclose(egot, eref, rtol=1e-11, atol=1e-12 * epeak)


@pytest.mark.parametrize("observable", ["pressure", "particle_velocity"])
def test_prescribed_pressure_end_to_end_and_energy_match_dolfinx(tmp_path, observable):
    cfg_csr = _pure_fluid_prescribed_cfg(tmp_path / "csr", degree=2, observable=observable)
    cfg_csr["engine"] = "csr"
    npz_csr, _ = run_simulation(cfg=cfg_csr)

    cfg_mf = _pure_fluid_prescribed_cfg(tmp_path / "mf", degree=2, observable=observable)
    cfg_mf["engine"] = "matrix_free"
    npz_mf, _ = run_simulation(cfg=cfg_mf)

    keys = (
        ("sensor_data_pressure",)
        if observable == "pressure"
        else ("sensor_data_vx", "sensor_data_vy")
    )
    with np.load(npz_csr) as d_csr, np.load(npz_mf) as d_mf:
        for key in keys:
            ref = d_csr[key]
            peak = max(float(np.max(np.abs(ref))), 1e-20)
            assert peak > 0.0
            np.testing.assert_allclose(d_mf[key], ref, rtol=1e-11, atol=1e-12 * peak)
        for ekey in ("fluid_pressure_energy", "fluid_kinetic_energy"):
            eref = d_csr[ekey]
            epeak = max(float(np.max(np.abs(eref))), 1e-30)
            assert epeak > 0.0
            np.testing.assert_allclose(d_mf[ekey], eref, rtol=1e-11, atol=1e-12 * epeak)


def test_matrix_free_fp32_and_disk_history(tmp_path):
    cfg64 = _base_plate_cfg(tmp_path / "fp64", degree=2)
    cfg64.update(engine="matrix_free", precision="double")
    p64, _ = run_simulation(cfg=cfg64)

    cfg32 = _base_plate_cfg(tmp_path / "fp32", degree=2)
    cfg32.update(engine="matrix_free", precision="single", history_storage="disk")
    p32, _ = run_simulation(cfg=cfg32)

    with np.load(p64) as d64, np.load(p32) as d32:
        assert d32["sensor_data_y"].dtype == np.float32
        peak = float(np.max(np.abs(d64["sensor_data_y"])))
        rel_err = float(np.max(np.abs(d32["sensor_data_y"] - d64["sensor_data_y"]))) / peak
        assert rel_err < 1e-4
    assert not list((tmp_path / "fp32").glob(".wavesim-history-*"))


def test_record_energy_false_on_matrix_free_and_csr(tmp_path):
    for eng in ("csr", "matrix_free"):
        cfg_on = _trilayer_coupled_cfg(tmp_path / f"{eng}_on", degree=1)
        cfg_on.update(engine=eng, record_energy=True)
        p_on, _ = run_simulation(cfg=cfg_on)

        cfg_off = _trilayer_coupled_cfg(tmp_path / f"{eng}_off", degree=1)
        cfg_off.update(engine=eng, record_energy=False)
        p_off, _ = run_simulation(cfg=cfg_off)

        with np.load(p_on) as d_on, np.load(p_off) as d_off:
            np.testing.assert_array_equal(d_off["sensor_data_vy"], d_on["sensor_data_vy"])
            assert float(np.max(np.abs(d_on["fluid_pressure_energy"]))) > 0.0
            assert float(np.max(np.abs(d_off["fluid_pressure_energy"]))) == 0.0
            assert float(np.max(np.abs(d_off["fluid_kinetic_energy"]))) == 0.0


# ---------------------------------------------------------------------------
# 4. Tight Lanczos Spectral Bound Verification (vs Exact Eigenvalues & Gershgorin)
# ---------------------------------------------------------------------------
def test_lanczos_bound_tighter_than_gershgorin_and_certified_above_exact_rho(tmp_path):
    from scipy.sparse.linalg import eigsh

    from wavesimfem.acoustic_time import _mass_lump, _pressure_lumped_mass
    from wavesimfem.acoustics import build_acoustic_problem

    # Test on Q2 coupled trilayer where Gershgorin overestimates substantially
    cfg = parse_and_resolve_config(custom_cfg=_trilayer_coupled_cfg(tmp_path, degree=2))
    model = build_matrix_free_model(cfg)
    b_g = matrix_free_gershgorin_bounds(model)
    b_l = matrix_free_lanczos_bounds(model)

    # Lanczos must be strictly <= Gershgorin and noticeably larger dt_limit on Q2!
    assert b_l["stiffness"] <= b_g["stiffness"] * (1.0 + 1e-12)
    assert b_l["damping"] <= b_g["damping"] * (1.0 + 1e-12)
    assert b_l["coupling"] <= b_g["coupling"] * (1.0 + 1e-12)
    assert b_l["dt_limit"] > 1.25 * b_g["dt_limit"]

    # Verify Lanczos >= exact top eigenvalue of M_L^{-1/2} K M_L^{-1/2} from DOLFINx!
    import scipy.sparse as sp

    prob = build_acoustic_problem(cfg)
    try:
        ms = _mass_lump(prob.operators.Ms)
        mp = _pressure_lumped_mass(prob.operators)
        for mat, mass, key in (
            (prob.operators.Ks, ms, "stiffness_solid"),
            (prob.operators.Ds, ms, "damping_solid"),
            (prob.operators.Kp, mp, "stiffness_fluid"),
            (prob.operators.Dp, mp, "damping_fluid"),
        ):
            indptr, indices, vals = mat.getValuesCSR()
            csr = sp.csr_matrix((vals, indices, indptr), shape=mat.getSize())
            inv_s = sp.diags(1.0 / np.sqrt(mass))
            sym = (inv_s @ csr @ inv_s).tocsr()
            exact_rho = float(eigsh(sym, k=1, which="LA", return_eigenvectors=False)[0])
            assert b_l[key] >= exact_rho * (1.0 - 1e-6), f"{key}: {b_l[key]} < {exact_rho}"
            assert b_l[key] <= b_g[key] * (1.0 + 1e-12)
    finally:
        prob.destroy()

    # Verify RK4 with step_bound="lanczos" runs stably with fewer steps and matches Gershgorin!
    res_g = solve_matrix_free(model, device="cpu", quiet=True)
    cfg_l = parse_and_resolve_config(
        custom_cfg={**_trilayer_coupled_cfg(tmp_path / "l", degree=2), "step_bound": "lanczos"}
    )
    res_l = solve_matrix_free(build_matrix_free_model(cfg_l), device="cpu", quiet=True)
    assert res_l.n_steps < res_g.n_steps
    assert np.isfinite(res_l.histories["sensor_data_vy"]).all()
    # Interpolate coarse-step Lanczos waveform onto Gershgorin times: RK4 is O(dt^4) accurate!
    interp_l = np.interp(res_g.times, res_l.times, res_l.histories["sensor_data_vy"][:, 0])
    peak = float(np.max(np.abs(res_g.histories["sensor_data_vy"][:, 0])))
    rel_diff = float(np.max(np.abs(interp_l - res_g.histories["sensor_data_vy"][:, 0]))) / peak
    assert rel_diff < 5e-3


# ---------------------------------------------------------------------------
# 5. Batched Sweep API, CLI Integration, and Validation Guards
# ---------------------------------------------------------------------------
def test_run_batched_sweep_matches_individual_runs(tmp_path):
    freqs = [4e5, 5e5, 6e5]
    cfgs = []
    for f0 in freqs:
        c = _base_plate_cfg(tmp_path / f"f_{int(f0)}", degree=1, nx=10, ny=2)
        c["f_center"] = f0
        cfgs.append(c)
    results = run_batched_sweep(cfgs, device="cpu", precision="double")
    assert len(results) == 3
    for cfg, res in zip(cfgs, results, strict=True):
        ref = solve_matrix_free(build_matrix_free_model(cfg), device="cpu", quiet=True)
        np.testing.assert_allclose(res.sensor_data_y, ref.sensor_data_y, rtol=1e-13, atol=0.0)


def test_cli_matrix_free_flags_and_zero_dolfinx_path(tmp_path):
    from wavesimfem.cli import main
    from wavesimfem.config import dump_config

    cfg_path = tmp_path / "plate.yaml"
    out_dir = tmp_path / "out"
    raw = _base_plate_cfg(out_dir, degree=2, nx=10, ny=2)
    dump_config(raw, cfg_path)

    main(
        [
            "-c",
            str(cfg_path),
            "--device",
            "cpu",
            "--engine",
            "matrix_free",
            "--step-bound",
            "lanczos",
            "--no-record-energy",
            "--no-cuda-graphs",
            "--no-postprocess",
            "--output",
            str(out_dir),
            "-q",
        ]
    )
    saved = load_config(str(out_dir / "simulation_config.yaml"))
    assert saved["runtime"]["engine"] == "matrix_free_cpu"
    assert saved["runtime"]["step_bound"] == "lanczos"
    assert saved["runtime"]["record_energy"] is False
    assert saved["runtime"]["cuda_graphs"] is False
    assert (out_dir / "sensor_data.npz").is_file()


def test_engine_and_option_validation_errors(tmp_path):
    # Implicit + matrix_free rejected
    cfg_imp = _base_plate_cfg(tmp_path / "imp", degree=2)
    cfg_imp.update(solver_type="implicit", engine="matrix_free")
    with pytest.raises(ValueError, match="explicit runs only"):
        run_simulation(cfg=cfg_imp)

    # Degree 3 + matrix_free rejected
    cfg_q3 = _base_plate_cfg(tmp_path / "q3", degree=3)
    cfg_q3.update(engine="matrix_free")
    with pytest.raises(ValueError, match="Q1 and Q2"):
        run_simulation(cfg=cfg_q3)

    # write_vtx=True + explicit engine="matrix_free" rejected
    cfg_vtx = _base_plate_cfg(tmp_path / "vtx", degree=2)
    cfg_vtx.update(engine="matrix_free", write_vtx=True)
    with pytest.raises(ValueError, match="write_vtx"):
        run_matrix_free_simulation(cfg_vtx)

    # step_bound="lanczos" + engine="csr" rejected
    cfg_bad_l = _base_plate_cfg(tmp_path / "bad_l", degree=2)
    cfg_bad_l.update(engine="csr", step_bound="lanczos")
    with pytest.raises(ValueError, match="step_bound='lanczos'"):
        run_simulation(cfg=cfg_bad_l)


def test_solid_fluid_solid_two_solid_slabs_and_coupled_pressure_lift_match_dolfinx(tmp_path):
    """Two disconnected solid slabs separated by an acoustic fluid + prescribed left pressure."""
    cfg_raw = {
        "solver_type": "explicit",
        "device": "cpu",
        "sensing_length": 0.008,
        "absorb_length": 0.0025,
        "f_center": 4e5,
        "source_kind": "acoustic_pressure",
        "source_amplitude": 1.5e4,
        "source_boundary": "left",
        "source_region": "water_mid",
        "source_x": 0.0,
        "sensor_offset": 0.003,
        "sensor_pitch": 0.001,
        "n_sensors": 4,
        "sensor_y": 0.0025,
        "sensor_region": "plate_top",
        "sensor_observable": "displacement",
        "duration": 3e-6,
        "max_frequency": 8e5,
        "nx": 10,
        "ny_per_region": [2, 2, 2],
        "CFL": 0.75,
        "degree": 2,
        "run_postprocess": False,
        "quick_plot": False,
        "structure_mode": "N_layers",
        "layers": [
            {
                "name": "plate_bot",
                "thickness": 0.001,
                "material_model": "isotropic",
                "rho": 2700.0,
                "E": 70e9,
                "nu": 0.33,
            },
            {
                "name": "water_mid",
                "thickness": 0.001,
                "material_model": "fluid",
                "fluid_formulation": "acoustic",
                "rho": 1000.0,
                "c": 1480.0,
            },
            {
                "name": "plate_top",
                "thickness": 0.001,
                "material_model": "isotropic",
                "rho": 7800.0,
                "E": 200e9,
                "nu": 0.30,
            },
        ],
        "acoustic_boundaries": {
            "top": "rigid",
            "bottom": "rigid",
            "left": "rigid",
            "right": "radiation",
        },
    }
    npz_csr, _ = run_simulation(
        cfg={**cfg_raw, "engine": "csr", "output_dir": str(tmp_path / "csr")}
    )
    npz_mf, _ = run_simulation(
        cfg={**cfg_raw, "engine": "matrix_free", "output_dir": str(tmp_path / "mf")}
    )
    with np.load(npz_csr) as d_csr, np.load(npz_mf) as d_mf:
        assert d_mf["dt"] == pytest.approx(d_csr["dt"], rel=1e-12)
        for key in ("sensor_data_x", "sensor_data_y"):
            peak = max(float(np.max(np.abs(d_csr[key]))), 1e-20)
            assert peak > 0.0
            np.testing.assert_allclose(d_mf[key], d_csr[key], rtol=1e-11, atol=1e-12 * peak)
        for ekey in ("fluid_pressure_energy", "fluid_kinetic_energy"):
            epeak = max(float(np.max(np.abs(d_csr[ekey]))), 1e-30)
            assert epeak > 0.0
            np.testing.assert_allclose(d_mf[ekey], d_csr[ekey], rtol=1e-11, atol=1e-12 * epeak)


def test_halfspace_and_legacy_regularized_fluid_match_dolfinx(tmp_path):
    """Rayleigh halfspace and legacy regularized_elastic fluid regions match DOLFINx to 1e-11."""
    hs_cfg = {
        "solver_type": "explicit",
        "device": "cpu",
        "sensing_length": 0.010,
        "absorb_length": 0.003,
        "f_center": 4e5,
        "source_x": 0.0045,
        "sensor_offset": 0.0015,
        "sensor_pitch": 0.001,
        "n_sensors": 4,
        "duration": 3e-6,
        "max_frequency": 8e5,
        "nx": 12,
        "ny_per_region": [4],
        "CFL": 0.75,
        "degree": 2,
        "run_postprocess": False,
        "quick_plot": False,
        "structure_mode": "halfspace",
        "halfspace": {
            "name": "Steel",
            "thickness": 0.004,
            "absorb_depth": 0.0015,
            "material_model": "isotropic",
            "rho": 7850.0,
            "E": 200e9,
            "nu": 0.30,
        },
    }
    p_csr, _ = run_simulation(
        cfg={**hs_cfg, "engine": "csr", "output_dir": str(tmp_path / "hs_csr")}
    )
    p_mf, _ = run_simulation(
        cfg={**hs_cfg, "engine": "matrix_free", "output_dir": str(tmp_path / "hs_mf")}
    )
    with np.load(p_csr) as d_csr, np.load(p_mf) as d_mf:
        peak = float(np.max(np.abs(d_csr["sensor_data_y"])))
        assert peak > 0.0
        np.testing.assert_allclose(
            d_mf["sensor_data_y"], d_csr["sensor_data_y"], rtol=1e-11, atol=1e-12 * peak
        )

    reg_cfg = {
        "solver_type": "explicit",
        "device": "cpu",
        "sensing_length": 0.010,
        "absorb_length": 0.003,
        "f_center": 5e5,
        "source_x": 0.005,
        "sensor_offset": 0.001,
        "sensor_pitch": 0.001,
        "n_sensors": 4,
        "duration": 3e-6,
        "max_frequency": 8e5,
        "nx": 10,
        "ny_per_region": [2, 2],
        "CFL": 0.75,
        "degree": 2,
        "run_postprocess": False,
        "quick_plot": False,
        "structure_mode": "plate_on_halfspace",
        "bottom_halfspace": {
            "name": "legacy_water",
            "thickness": 0.002,
            "absorb_depth": 0.0008,
            "material_model": "fluid",
            "fluid_formulation": "regularized_elastic",
            "rho": 1000.0,
            "c": 1480.0,
        },
        "layers": [
            {
                "name": "plate",
                "thickness": 0.001,
                "material_model": "isotropic",
                "rho": 2700.0,
                "E": 70e9,
                "nu": 0.33,
            }
        ],
    }
    p_rc, _ = run_simulation(
        cfg={**reg_cfg, "engine": "csr", "output_dir": str(tmp_path / "r_csr")}
    )
    p_rm, _ = run_simulation(
        cfg={**reg_cfg, "engine": "matrix_free", "output_dir": str(tmp_path / "r_mf")}
    )
    with np.load(p_rc) as d_csr, np.load(p_rm) as d_mf:
        peak = float(np.max(np.abs(d_csr["sensor_data_y"])))
        assert peak > 0.0
        np.testing.assert_allclose(
            d_mf["sensor_data_y"], d_csr["sensor_data_y"], rtol=1e-11, atol=1e-12 * peak
        )


@pytest.mark.parametrize("source_boundary", ["bottom", "right"])
def test_bottom_and_right_solid_traction_match_dolfinx(tmp_path, source_boundary):
    cfg = _base_plate_cfg(tmp_path, degree=2, nx=10, ny=2)
    cfg["source_boundary"] = source_boundary
    cfg["source_fx"] = 0.3
    cfg["source_fy"] = -0.7
    if source_boundary == "right":
        cfg["source_x"] = None
        cfg["sensor_offset"] = None
    p_csr, _ = run_simulation(cfg={**cfg, "engine": "csr", "output_dir": str(tmp_path / "csr")})
    p_mf, _ = run_simulation(
        cfg={**cfg, "engine": "matrix_free", "output_dir": str(tmp_path / "mf")}
    )
    with np.load(p_csr) as d_csr, np.load(p_mf) as d_mf:
        for key in ("sensor_data_x", "sensor_data_y"):
            peak = max(float(np.max(np.abs(d_csr[key]))), 1e-20)
            assert peak > 0.0
            np.testing.assert_allclose(d_mf[key], d_csr[key], rtol=1e-11, atol=1e-12 * peak)


# ---------------------------------------------------------------------------
# 6. Live CUDA Hardware Verification (executed on NVIDIA GPU nodes)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
@pytest.mark.parametrize("cuda_graphs", [True, False])
@pytest.mark.parametrize("precision", ["double", "single"])
def test_cuda_matrix_free_matches_cpu_reference_on_gpu(tmp_path, cuda_graphs, precision):
    cfg_cpu = _trilayer_coupled_cfg(tmp_path / "cpu", degree=2)
    cfg_cpu.update(engine="matrix_free", device="cpu", precision="double")
    p_cpu, _ = run_simulation(cfg=cfg_cpu)

    cfg_gpu = _trilayer_coupled_cfg(tmp_path / "gpu", degree=2)
    cfg_gpu.update(
        engine="matrix_free",
        device="cuda",
        precision=precision,
        cuda_graphs=cuda_graphs,
    )
    p_gpu, _ = run_simulation(cfg=cfg_gpu)

    saved = load_config(str(tmp_path / "gpu" / "simulation_config.yaml"))
    assert saved["runtime"]["engine"] == "matrix_free_cuda"
    assert saved["runtime"]["cuda_graphs"] is cuda_graphs

    tol = 1e-11 if precision == "double" else 5e-4
    with np.load(p_cpu) as d_cpu, np.load(p_gpu) as d_gpu:
        for key in ("sensor_data_vx", "sensor_data_vy"):
            peak = max(float(np.max(np.abs(d_cpu[key]))), 1e-20)
            np.testing.assert_allclose(d_gpu[key], d_cpu[key], rtol=tol, atol=tol * peak)
        for ekey in ("fluid_pressure_energy", "fluid_kinetic_energy"):
            epeak = max(float(np.max(np.abs(d_cpu[ekey]))), 1e-30)
            np.testing.assert_allclose(d_gpu[ekey], d_cpu[ekey], rtol=tol, atol=tol * epeak)


@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_auto_engine_and_lanczos_on_gpu(tmp_path):
    cfg_gpu = _pure_fluid_prescribed_cfg(tmp_path / "gpu", degree=2, observable="particle_velocity")
    cfg_gpu.update(device="cuda", engine="auto", step_bound="lanczos")
    p_gpu, _ = run_simulation(cfg=cfg_gpu)
    saved = load_config(str(tmp_path / "gpu" / "simulation_config.yaml"))
    assert saved["runtime"]["engine"] == "matrix_free_cuda"
    assert saved["runtime"]["step_bound"] == "lanczos"
    assert saved["runtime"]["cuda_graphs"] is True
    with np.load(p_gpu) as data:
        assert np.isfinite(data["sensor_data_vy"]).all()
        assert float(np.max(np.abs(data["sensor_data_vy"]))) > 0.0


def test_lanczos_nonfinite_matvec_falls_back_to_gershgorin_cap():
    from wavesimfem.matrix_free import _lanczos_max_eig

    v0 = np.array([1.0, -1.0, 0.5, 0.25], dtype=np.float64)
    cap = 123.45
    assert _lanczos_max_eig(lambda x: x * np.inf, v0, np, cap) == cap
    assert _lanczos_max_eig(lambda x: x * np.nan, v0, np, cap) == cap


@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_graph_strides_tail_steps_and_ring_multiflush_exact(tmp_path, monkeypatch):
    import wavesimfem.matrix_free as mf_mod
    from wavesimfem.device import select_device
    from wavesimfem.matrix_free import MatrixFreeCPUExecutor, MatrixFreeCUDAExecutor

    dev = select_device("cuda")
    model = build_matrix_free_model(_trilayer_coupled_cfg(tmp_path, degree=2))
    dt = 0.7 * matrix_free_gershgorin_bounds(model)["dt_limit"]

    # stride == 1, stride == 7 (non-divisor of 64), stride == 80 (> 64), and tail steps (145 % 7 != 0)
    for stride, n_steps in ((1, 100), (7, 140), (80, 160), (7, 145)):
        ex_g = MatrixFreeCUDAExecutor(model, dev, precision="double", cuda_graphs=True)
        ex_ng = MatrixFreeCUDAExecutor(model, dev, precision="double", cuda_graphs=False)
        tg, hg, eg, _ = ex_g.run(dt, n_steps, stride, record_energy=True)
        tng, hng, eng, _ = ex_ng.run(dt, n_steps, stride, record_energy=True)
        assert ex_g.used_cuda_graphs is True
        assert ex_ng.used_cuda_graphs is False
        np.testing.assert_array_equal(tg, tng)
        for a, b in zip(hg, hng, strict=True):
            peak = max(float(np.max(np.abs(b))), 1e-20)
            np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-13 * peak)
        epeak = max(float(np.max(np.abs(eng))), 1e-30)
        np.testing.assert_allclose(eg, eng, rtol=1e-13, atol=1e-13 * epeak)

    # Tiny ring buffer forcing multiple _flush_ring() + d_row resets mid-graph-loop,
    # including prescribed-pressure sensors on the driven top boundary (d_sample_idx tracking).
    pres_cfg = _pure_fluid_prescribed_cfg(tmp_path / "pres", degree=2, observable="pressure")
    pres_cfg["sensor_y"] = 0.0025  # on driven top boundary so sens_pres_val != 0
    m_pres = build_matrix_free_model(pres_cfg)
    assert m_pres.sens_pres_val is not None
    dt_p = 0.75 * matrix_free_gershgorin_bounds(m_pres)["dt_limit"]
    monkeypatch.setattr(mf_mod, "HISTORY_CHUNK_BYTES", 168)  # chunk_rows = 3 for 5 sensors + energy
    ex_pg = MatrixFreeCUDAExecutor(m_pres, dev, precision="double", cuda_graphs=True)
    ex_pc = MatrixFreeCPUExecutor(m_pres, precision="double")
    _, hpg, epg, _ = ex_pg.run(dt_p, 120, 3, record_energy=True)
    _, hpc, epc, _ = ex_pc.run(dt_p, 120, 3, record_energy=True)
    assert ex_pg.used_cuda_graphs is True
    np.testing.assert_allclose(
        hpg[0], hpc[0], rtol=1e-12, atol=1e-12 * max(float(np.max(np.abs(hpc[0]))), 1e-20)
    )
    np.testing.assert_allclose(
        epg, epc, rtol=1e-12, atol=1e-12 * max(float(np.max(np.abs(epc))), 1e-30)
    )


@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_disk_history_and_record_energy_toggle(tmp_path):
    cfg_on = _trilayer_coupled_cfg(tmp_path / "on", degree=2)
    cfg_on.update(device="cuda", engine="matrix_free", record_energy=True, history_storage="memory")
    p_on, _ = run_simulation(cfg=cfg_on)

    cfg_off = _trilayer_coupled_cfg(tmp_path / "off", degree=2)
    cfg_off.update(device="cuda", engine="matrix_free", record_energy=False, history_storage="disk")
    p_off, _ = run_simulation(cfg=cfg_off)

    with np.load(p_on) as d_on, np.load(p_off) as d_off:
        np.testing.assert_array_equal(d_off["sensor_data_vx"], d_on["sensor_data_vx"])
        np.testing.assert_array_equal(d_off["sensor_data_vy"], d_on["sensor_data_vy"])
        assert float(np.max(np.abs(d_on["fluid_pressure_energy"]))) > 0.0
        assert float(np.max(np.abs(d_off["fluid_pressure_energy"]))) == 0.0
        assert float(np.max(np.abs(d_off["fluid_kinetic_energy"]))) == 0.0
    assert not list((tmp_path / "off").glob(".wavesim-history-*"))


@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_fp32_lanczos_runs_on_gpu_and_matches_fp64_bounds(tmp_path, monkeypatch):
    import wavesimfem.matrix_free as mf_mod
    from wavesimfem.device import select_device
    from wavesimfem.matrix_free import MatrixFreeCUDAExecutor

    dev = select_device("cuda")
    model = build_matrix_free_model(_trilayer_coupled_cfg(tmp_path, degree=2))
    ex64 = MatrixFreeCUDAExecutor(model, dev, precision="double")
    ex32 = MatrixFreeCUDAExecutor(model, dev, precision="single")

    b_g = matrix_free_gershgorin_bounds(model)
    b_64 = matrix_free_lanczos_bounds(model, cuda_executor=ex64)

    # Ensure FP32 GPU Lanczos does NOT fall back to CPU operator evaluation
    def _forbid_cpu(*_args, **_kwargs):
        raise AssertionError("FP32 GPU Lanczos unexpectedly fell back to CPU operator!")

    monkeypatch.setattr(mf_mod, "_apply_solid_phys_op", _forbid_cpu)
    monkeypatch.setattr(mf_mod, "_apply_fluid_phys_op", _forbid_cpu)
    b_32 = matrix_free_lanczos_bounds(model, cuda_executor=ex32)

    assert b_32["dt_limit"] > 1.25 * b_g["dt_limit"]
    assert b_32["stiffness"] <= b_g["stiffness"] * (1.0 + 1e-12)
    assert b_32["damping"] <= b_g["damping"] * (1.0 + 1e-12)
    assert b_32["dt_limit"] == pytest.approx(b_64["dt_limit"], rel=1e-4)


@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_batched_sweep_reuses_module_without_vram_leak(tmp_path):
    import gc

    import cupy as cp

    from wavesimfem._mf_cuda_kernels import compile_cuda_module

    gc.collect()
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    used_before = pool.used_bytes()

    cfgs = []
    for idx in range(10):
        c = _base_plate_cfg(tmp_path / f"s_{idx}", degree=2, nx=14, ny=2)
        c["f_center"] = 4.5e5 + idx * 1.5e4
        cfgs.append(c)

    # 1. Sequential mode (batch_size=1): compiles once, 9 cache hits, 0 B leak
    compile_cuda_module.cache_clear()
    results_seq = run_batched_sweep(
        cfgs,
        device="cuda",
        precision="single",
        step_bound="lanczos",
        cuda_graphs=True,
        batch_size=1,
    )
    assert len(results_seq) == 10
    assert all(
        r.runtime["engine"] == "matrix_free_cuda"
        and r.runtime["cuda_graphs"]
        and r.runtime["batched"] is False
        and r.runtime["batch_size"] == 1
        for r in results_seq
    )
    cinfo_seq = compile_cuda_module.cache_info()
    assert cinfo_seq.misses == 1 and cinfo_seq.hits == 9
    del results_seq
    gc.collect()
    assert pool.used_bytes() == used_before

    # 2. Concurrent 3D-grid batched mode (batch_size="auto"): compiles once, batched=True, 0 B leak
    compile_cuda_module.cache_clear()
    results_b = run_batched_sweep(
        cfgs,
        device="cuda",
        precision="single",
        step_bound="lanczos",
        cuda_graphs=True,
        batch_size="auto",
    )
    assert len(results_b) == 10
    assert all(
        r.runtime["engine"] == "matrix_free_cuda"
        and r.runtime["cuda_graphs"]
        and r.runtime["batched"] is True
        and r.runtime["batch_size"] == 10
        for r in results_b
    )
    cinfo_b = compile_cuda_module.cache_info()
    assert cinfo_b.misses == 1
    del results_b
    gc.collect()
    assert pool.used_bytes() == used_before


@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
@pytest.mark.parametrize("integrator", ["rk4", "central_diff"])
@pytest.mark.parametrize("precision", ["double", "single"])
def test_cuda_batched_sweep_heterogeneous_parity_solid_and_coupled(tmp_path, integrator, precision):
    import copy
    import gc

    import cupy as cp

    tol = 1e-13 if precision == "double" else 1e-6

    def _assert_rel_l2(a: np.ndarray, b: np.ndarray) -> None:
        denom = max(float(np.linalg.norm(b)), 1e-20)
        assert float(np.linalg.norm(a - b)) / denom < tol

    # 1. Solid elastic (Ex. 01 style) varying f_center, E, rho, and thickness
    solid_cfgs = []
    for idx in range(8):
        c = _base_plate_cfg(tmp_path / f"sol_{idx}", degree=2, nx=18, ny=3)
        c["f_center"] = 4.2e5 + idx * 2.5e4
        c["single_layer"] = dict(c["single_layer"])
        c["single_layer"]["E"] = 70e9 * (0.92 + 0.025 * idx)
        c["single_layer"]["rho"] = 2700.0 * (1.05 - 0.015 * idx)
        c["single_layer"]["thickness"] = 0.001 * (0.94 + 0.018 * idx)
        solid_cfgs.append(c)

    res_b = run_batched_sweep(
        solid_cfgs,
        device="cuda",
        precision=precision,
        integrator=integrator,
        step_bound="lanczos",
        record_energy=False,
        cuda_graphs=True,
        batch_size=8,
    )
    assert len(res_b) == 8
    assert all(r.runtime["batched"] is True and r.runtime["batch_size"] == 8 for r in res_b)
    dt_batch = res_b[0].dt
    solid_cfgs_matched = [{**copy.deepcopy(c), "dt": dt_batch} for c in solid_cfgs]
    res_seq = run_batched_sweep(
        solid_cfgs_matched,
        device="cuda",
        precision=precision,
        integrator=integrator,
        step_bound="lanczos",
        record_energy=False,
        cuda_graphs=True,
        batch_size=1,
    )
    for rb, rs in zip(res_b, res_seq, strict=True):
        assert rb.n_steps == rs.n_steps
        np.testing.assert_array_equal(rb.times, rs.times)
        assert float(np.linalg.norm(rs.sensor_data_y)) > 0.0
        _assert_rel_l2(rb.sensor_data_x, rs.sensor_data_x)
        _assert_rel_l2(rb.sensor_data_y, rs.sensor_data_y)

    # 2. Coupled fluid-solid (Ex. 08 style) varying f_center, E, rho, and thickness (+ energy!)
    coupled_cfgs = []
    for idx in range(8):
        c = _trilayer_coupled_cfg(tmp_path / f"cpl_{idx}", degree=2)
        c["f_center"] = 4.5e5 + idx * 2.0e4
        c["layers"] = [dict(c["layers"][0])]
        scale_c = 0.93 + 0.02 * idx
        c["layers"][0]["C"] = [v * scale_c for v in c["layers"][0]["C"]]
        c["layers"][0]["rho"] = 1600.0 * (1.04 - 0.012 * idx)
        c["layers"][0]["thickness"] = 0.001 * (0.95 + 0.015 * idx)
        # Keep sensor_y inside top surface of plate (updated to match thickness!)
        c["source_y"] = c["layers"][0]["thickness"]
        c["sensor_y"] = c["layers"][0]["thickness"]
        coupled_cfgs.append(c)

    res_cb = run_batched_sweep(
        coupled_cfgs,
        device="cuda",
        precision=precision,
        integrator=integrator,
        step_bound="lanczos",
        record_energy=True,
        cuda_graphs=True,
        batch_size=8,
    )
    assert len(res_cb) == 8
    assert all(r.runtime["batched"] is True and r.runtime["batch_size"] == 8 for r in res_cb)
    dt_cb = res_cb[0].dt
    coupled_cfgs_matched = [{**copy.deepcopy(c), "dt": dt_cb} for c in coupled_cfgs]
    res_cs = run_batched_sweep(
        coupled_cfgs_matched,
        device="cuda",
        precision=precision,
        integrator=integrator,
        step_bound="lanczos",
        record_energy=True,
        cuda_graphs=True,
        batch_size=1,
    )
    for rb, rs in zip(res_cb, res_cs, strict=True):
        assert rb.n_steps == rs.n_steps
        for k in rs.histories:
            assert float(np.linalg.norm(rs.histories[k])) > 0.0
            _assert_rel_l2(rb.histories[k], rs.histories[k])
        assert float(np.linalg.norm(rs.fluid_energy)) > 0.0
        _assert_rel_l2(rb.fluid_energy, rs.fluid_energy)

    del res_b, res_seq, res_cb, res_cs
    gc.collect()
    assert cp.get_default_memory_pool().used_bytes() >= 0


@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_batched_sweep_mixed_topology_fallback_and_dt_bucketing(tmp_path):
    from wavesimfem.matrix_free import MatrixFreeSolveResult

    # Mix two topologies (nx=12 elastic, nx=16 elastic, and coupled acoustic) + >2x stiffness jump
    c_a0 = _base_plate_cfg(tmp_path / "a0", degree=2, nx=12, ny=2)
    c_a1 = _base_plate_cfg(tmp_path / "a1", degree=2, nx=12, ny=2)
    c_a1["f_center"] = 5.5e5
    c_b_only = _base_plate_cfg(tmp_path / "b0", degree=2, nx=16, ny=2)
    c_cpl = _trilayer_coupled_cfg(tmp_path / "cpl", degree=2)
    # Very stiff sample (16x E => 4x smaller dt_limit) in same nx=12 topology -> separate bucket!
    c_stiff = _base_plate_cfg(tmp_path / "stiff", degree=2, nx=12, ny=2)
    c_stiff["single_layer"] = dict(c_stiff["single_layer"], E=70e9 * 16.0)

    mixed = [c_a0, c_b_only, c_cpl, c_a1, c_stiff]
    res = run_batched_sweep(
        mixed,
        device="cuda",
        precision="double",
        step_bound="gershgorin",
        cuda_graphs=True,
        batch_size="auto",
    )
    assert len(res) == 5
    # c_a0 (idx 0) and c_a1 (idx 3) batched together; c_b_only (1), c_cpl (2), c_stiff (4) solo fallback!
    assert res[0].runtime["batched"] is True and res[0].runtime["batch_size"] == 2
    assert res[3].runtime["batched"] is True and res[3].runtime["batch_size"] == 2
    assert res[1].runtime["batched"] is False and res[1].runtime["batch_size"] == 1
    assert res[2].runtime["batched"] is False and res[2].runtime["batch_size"] == 1
    assert res[4].runtime["batched"] is False and res[4].runtime["batch_size"] == 1
    # Soft samples were NOT slowed down by stiff sample!
    assert res[0].dt > 2.5 * res[4].dt
    # Verify exact parity with sequential for every entry in original order
    seq = run_batched_sweep(
        mixed,
        device="cuda",
        precision="double",
        step_bound="gershgorin",
        cuda_graphs=True,
        batch_size=1,
    )
    for rb, rs in zip(res, seq, strict=True):
        assert type(rb) is type(rs)
        if isinstance(rs, MatrixFreeSolveResult):
            denom = max(float(np.linalg.norm(rs.sensor_data_y)), 1e-20)
            assert float(np.linalg.norm(rb.sensor_data_y - rs.sensor_data_y)) / denom < 1e-13
        else:
            for k in rs.histories:
                denom = max(float(np.linalg.norm(rs.histories[k])), 1e-20)
                assert float(np.linalg.norm(rb.histories[k] - rs.histories[k])) / denom < 1e-13


@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_cli_zero_dolfinx_fast_path(tmp_path):
    from wavesimfem.config import dump_config

    cfg_path = tmp_path / "plate.yaml"
    out_dir = tmp_path / "out"
    raw = _base_plate_cfg(out_dir, degree=2, nx=12, ny=2)
    dump_config(raw, cfg_path)

    code = (
        "import sys\n"
        "from wavesimfem.cli import main\n"
        f"main(['-c', {str(cfg_path)!r}, '--device', 'cuda', '--engine', 'matrix_free', "
        f"'--step-bound', 'lanczos', '--no-postprocess', '--output', {str(out_dir)!r}, '-q'])\n"
        "heavy = [m for m in ('dolfinx', 'petsc4py', 'mpi4py', 'ufl') if m in sys.modules]\n"
        "assert not heavy, f'Unexpected heavy imports: {heavy}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    saved = load_config(str(out_dir / "simulation_config.yaml"))
    assert saved["runtime"]["engine"] == "matrix_free_cuda"
    assert saved["runtime"]["step_bound"] == "lanczos"
    assert saved["runtime"]["cuda_graphs"] is True
    assert (out_dir / "sensor_data.npz").is_file()


@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_compact_row_band_forcing_horizontal_and_vertical(tmp_path):
    from wavesimfem.device import select_device
    from wavesimfem.matrix_free import MatrixFreeCPUExecutor, MatrixFreeCUDAExecutor

    dev = select_device("cuda")

    # 1. Single-row horizontal traction on solid plate: compact band collapses to 1 row
    cfg_h = _base_plate_cfg(tmp_path / "horiz", degree=2, nx=12, ny=4)
    m_h = build_matrix_free_model(cfg_h)
    ex_h = MatrixFreeCUDAExecutor(m_h, dev, precision="double", cuda_graphs=True)
    assert ex_h._s_load_row_lo == ex_h._s_load_row_hi == m_h.Ny_s - 1
    assert ex_h._d_load_u2 is not None and ex_h._d_load_u2.size == m_h.Nx

    # 2. Full-height vertical traction on right edge: band spans full height, matches CPU
    cfg_v = _base_plate_cfg(tmp_path / "vert", degree=2, nx=10, ny=3)
    cfg_v["source_boundary"] = "right"
    cfg_v["source_x"] = None
    cfg_v["sensor_offset"] = None
    cfg_v["source_fx"] = 0.4
    cfg_v["source_fy"] = -0.6
    m_v = build_matrix_free_model(cfg_v)
    ex_vg = MatrixFreeCUDAExecutor(m_v, dev, precision="double", cuda_graphs=True)
    ex_vc = MatrixFreeCPUExecutor(m_v, precision="double")
    assert ex_vg._s_load_row_lo == 0 and ex_vg._s_load_row_hi == m_v.Ny_s - 1
    dt_v = 0.7 * matrix_free_gershgorin_bounds(m_v)["dt_limit"]
    _, h_vg, _, _ = ex_vg.run(dt_v, 60, 2, record_energy=False)
    _, h_vc, _, _ = ex_vc.run(dt_v, 60, 2, record_energy=False)
    for a, b in zip(h_vg, h_vc, strict=True):
        peak = max(float(np.max(np.abs(b))), 1e-20)
        assert peak > 0.0
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12 * peak)

    # 3. Fluid left-wall normal acceleration (vertical fluid band) matches CPU
    cfg_f = _pure_fluid_prescribed_cfg(tmp_path / "fluid_left", degree=2, observable="pressure")
    cfg_f["source_kind"] = "acoustic_normal_acceleration"
    cfg_f["source_boundary"] = "left"
    cfg_f["source_x"] = None
    cfg_f["sensor_offset"] = None
    cfg_f["acoustic_boundaries"] = {
        "top": "radiation",
        "bottom": "radiation",
        "left": "rigid",
        "right": "radiation",
    }
    m_f = build_matrix_free_model(cfg_f)
    ex_fg = MatrixFreeCUDAExecutor(m_f, dev, precision="double", cuda_graphs=True)
    ex_fc = MatrixFreeCPUExecutor(m_f, precision="double")
    assert ex_fg._f_load_row_lo == 0 and ex_fg._f_load_row_hi == m_f.Ny_f - 1
    dt_f = 0.7 * matrix_free_gershgorin_bounds(m_f)["dt_limit"]
    _, h_fg, e_fg, _ = ex_fg.run(dt_f, 60, 2, record_energy=True)
    _, h_fc, e_fc, _ = ex_fc.run(dt_f, 60, 2, record_energy=True)
    peak = max(float(np.max(np.abs(h_fc[0]))), 1e-20)
    assert peak > 0.0
    np.testing.assert_allclose(h_fg[0], h_fc[0], rtol=1e-12, atol=1e-12 * peak)
    epeak = max(float(np.max(np.abs(e_fc))), 1e-30)
    np.testing.assert_allclose(e_fg, e_fc, rtol=1e-12, atol=1e-12 * epeak)


# ---------------------------------------------------------------------------
# 7. Opt-in Central-Difference (Leapfrog) Integrator (CPU + Live CUDA)
# ---------------------------------------------------------------------------
def test_central_diff_config_validation_and_cpu_second_order_convergence(tmp_path):
    # Invalid integrator name rejected at config parse time
    with pytest.raises(ValueError, match="integrator must be 'rk4' or 'central_diff'"):
        parse_and_resolve_config(
            custom_cfg={**_base_plate_cfg(tmp_path, degree=2), "integrator": "euler"}
        )

    # central_diff rejected explicitly with engine='csr' or 'petsc'
    for eng in ("csr", "petsc"):
        with pytest.raises(ValueError, match="integrator='central_diff'"):
            run_simulation(
                cfg={
                    **_base_plate_cfg(tmp_path / eng, degree=2, nx=8, ny=2),
                    "engine": eng,
                    "integrator": "central_diff",
                }
            )

    # Auto engine routes central_diff to matrix_free and shows O(dt^2) convergence to RK4
    base = _base_plate_cfg(tmp_path / "rk4", degree=2, nx=12, ny=2)
    base["duration"] = 5.0e-6
    m = build_matrix_free_model(base)
    dt_cd = 0.7 * matrix_free_gershgorin_bounds(m)["dt_limit"] * 0.6
    r_rk4 = solve_matrix_free(
        build_matrix_free_model({**base, "integrator": "rk4", "dt": dt_cd / 2.0}),
        device="cpu",
        quiet=True,
    )
    r_cd1 = solve_matrix_free(
        build_matrix_free_model({**base, "integrator": "central_diff", "dt": dt_cd}),
        device="cpu",
        quiet=True,
    )
    r_cd2 = solve_matrix_free(
        build_matrix_free_model({**base, "integrator": "central_diff", "dt": dt_cd / 2.0}),
        device="cpu",
        quiet=True,
    )
    assert r_cd1.runtime["integrator"] == "central_diff"
    # Align on common sample timestamps (t = k * stride * dt)
    ref1 = np.column_stack(
        [
            np.interp(r_cd1.times, r_rk4.times, r_rk4.sensor_data_y[:, s])
            for s in range(r_cd1.sensor_data_y.shape[1])
        ]
    )
    ref2 = np.column_stack(
        [
            np.interp(r_cd2.times, r_rk4.times, r_rk4.sensor_data_y[:, s])
            for s in range(r_cd2.sensor_data_y.shape[1])
        ]
    )
    err1 = float(np.linalg.norm(r_cd1.sensor_data_y - ref1) / np.linalg.norm(ref1))
    err2 = float(np.linalg.norm(r_cd2.sensor_data_y - ref2) / np.linalg.norm(ref2))
    assert err1 < 5e-2
    assert err2 < err1 / 3.0  # clear O(dt^2) ~4x error drop


@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_central_diff_graphs_strides_flush_observables_and_cli(tmp_path, monkeypatch):
    import wavesimfem.matrix_free as mf_mod
    from wavesimfem.config import dump_config
    from wavesimfem.device import select_device
    from wavesimfem.matrix_free import MatrixFreeCPUExecutor, MatrixFreeCUDAExecutor

    dev = select_device("cuda")

    # 1. All 4 observables, even/odd/large strides, tail steps, minimal runs, graph == no-graph == CPU
    for obs, sy, sreg in (
        ("displacement", 0.0005, "plate"),
        ("velocity", 0.001, "plate"),
        ("pressure", -0.0006, "water_bot"),
        ("particle_velocity", 0.0016, "oil_top"),
    ):
        cfg = _trilayer_coupled_cfg(tmp_path / obs, degree=2)
        cfg["sensor_observable"] = obs
        cfg["sensor_y"] = sy
        cfg["sensor_region"] = sreg
        m = build_matrix_free_model(cfg)
        dt = 0.7 * mf_mod._central_diff_dt_limit(matrix_free_gershgorin_bounds(m), coupled=True)
        ex_g = MatrixFreeCUDAExecutor(m, dev, precision="double", cuda_graphs=True)
        ex_ng = MatrixFreeCUDAExecutor(m, dev, precision="double", cuda_graphs=False)
        ex_c = MatrixFreeCPUExecutor(m, precision="double")
        cases = (
            ((1, 40), (2, 40), (7, 145), (80, 160), (1, 1), (10, 5))
            if obs == "velocity"
            else ((1, 40), (7, 145))
        )
        for stride, n_steps in cases:
            tg, hg, eg, _ = ex_g.run(
                dt, n_steps, stride, integrator="central_diff", record_energy=True
            )
            tng, hng, eng, _ = ex_ng.run(
                dt, n_steps, stride, integrator="central_diff", record_energy=True
            )
            _, hc, ec, _ = ex_c.run(
                dt, n_steps, stride, integrator="central_diff", record_energy=True
            )
            np.testing.assert_array_equal(tg, tng)
            for a, b, c in zip(hg, hng, hc, strict=True):
                peak = max(float(np.max(np.abs(c))), 1e-20)
                np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-13 * peak)
                np.testing.assert_allclose(a, c, rtol=1e-12, atol=1e-12 * peak)
            epeak = max(float(np.max(np.abs(ec))), 1e-30)
            np.testing.assert_allclose(eg, eng, rtol=1e-13, atol=1e-13 * epeak)
            np.testing.assert_allclose(eg, ec, rtol=1e-12, atol=1e-12 * epeak)

    # 2. Dead-P_int skip (record_energy=False on pressure observable) matches record_energy=True bit-identically
    cfg_p = _trilayer_coupled_cfg(tmp_path / "no_pint", degree=2)
    cfg_p["sensor_observable"] = "pressure"
    cfg_p["sensor_y"] = -0.0006
    cfg_p["sensor_region"] = "water_bot"
    mp = build_matrix_free_model(cfg_p)
    dtp = 0.7 * mf_mod._central_diff_dt_limit(matrix_free_gershgorin_bounds(mp), coupled=True)
    ex_p = MatrixFreeCUDAExecutor(mp, dev, precision="double", cuda_graphs=True)
    _, h_on, e_on, _ = ex_p.run(dtp, 60, 3, integrator="central_diff", record_energy=True)
    _, h_off, e_off, _ = ex_p.run(dtp, 60, 3, integrator="central_diff", record_energy=False)
    np.testing.assert_array_equal(h_on[0], h_off[0])
    assert float(np.max(np.abs(e_on))) > 0.0
    assert float(np.max(np.abs(e_off))) == 0.0

    # 3. Ring-buffer multi-flush (chunk_rows=1, 2, 3) with prescribed boundary pressure
    pres_cfg = _pure_fluid_prescribed_cfg(tmp_path / "pres_cd2", degree=2, observable="pressure")
    pres_cfg["sensor_y"] = 0.0025
    m_pres = build_matrix_free_model(pres_cfg)
    dt_pr = 0.75 * mf_mod._central_diff_dt_limit(
        matrix_free_gershgorin_bounds(m_pres), coupled=True
    )
    for cr in (1, 2, 3):
        monkeypatch.setattr(mf_mod, "HISTORY_CHUNK_BYTES", cr * (5 * 8 + 16))
        ex_pg = MatrixFreeCUDAExecutor(m_pres, dev, precision="double", cuda_graphs=True)
        ex_pc = MatrixFreeCPUExecutor(m_pres, precision="double")
        _, hpg, epg, _ = ex_pg.run(dt_pr, 91, 3, integrator="central_diff", record_energy=True)
        _, hpc, epc, _ = ex_pc.run(dt_pr, 91, 3, integrator="central_diff", record_energy=True)
        np.testing.assert_allclose(
            hpg[0], hpc[0], rtol=1e-12, atol=1e-12 * max(float(np.max(np.abs(hpc[0]))), 1e-20)
        )
        np.testing.assert_allclose(
            epg, epc, rtol=1e-12, atol=1e-12 * max(float(np.max(np.abs(epc))), 1e-30)
        )

    # 4. Zero-DOLFINx CLI --integrator central_diff --step-bound lanczos fast path
    cfg_path = tmp_path / "cd2_cli.yaml"
    out_dir = tmp_path / "cd2_cli_out"
    dump_config(_base_plate_cfg(out_dir, degree=2, nx=12, ny=2), cfg_path)
    code = (
        "import sys\n"
        "from wavesimfem.cli import main\n"
        f"main(['-c', {str(cfg_path)!r}, '--device', 'cuda', '--integrator', 'central_diff', "
        f"'--step-bound', 'lanczos', '--no-postprocess', '--output', {str(out_dir)!r}, '-q'])\n"
        "heavy = [m for m in ('dolfinx', 'petsc4py', 'mpi4py', 'ufl') if m in sys.modules]\n"
        "assert not heavy, f'Unexpected heavy imports: {heavy}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    saved = load_config(str(out_dir / "simulation_config.yaml"))
    assert saved["runtime"]["integrator"] == "central_diff"
    assert saved["runtime"]["engine"] == "matrix_free_cuda"
    assert saved["runtime"]["cuda_graphs"] is True
    assert (out_dir / "sensor_data.npz").is_file()


@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_tile_thin_parity_q1_q2_odd_even_and_physics(tmp_path):
    import wavesimfem.matrix_free as mf_mod
    from wavesimfem.device import select_device
    from wavesimfem.matrix_free import MatrixFreeCPUExecutor, MatrixFreeCUDAExecutor

    dev = select_device("cuda")

    def _assert_rel_l2(a: np.ndarray, b: np.ndarray, tol: float = 1e-13) -> None:
        denom = max(float(np.linalg.norm(b)), 1e-20)
        assert float(np.linalg.norm(a - b)) / denom < tol

    # 1. Q1 & Q2 odd/even nx/ny monoclinic viscoelastic solid with sponges (RK4 + CD2 + Lanczos)
    for deg, nx, ny in ((1, 33, 5), (2, 33, 5), (2, 32, 4)):
        cfg = _base_plate_cfg(tmp_path / f"visco_q{deg}_{nx}_{ny}", degree=deg, nx=nx, ny=ny)
        cfg["structure_mode"] = "1_layer"
        cfg["single_layer"] = {
            "name": "mono_visco",
            "thickness": 0.002,
            "material_model": "viscoelastic",
            "rho": 1600.0,
            "C": [42e9, 10e9, 3.5e9, 14e9, -1.8e9, 6.5e9],
            "Cv": [60.0, 10.0, 4.0, 18.0, -2.5e0, 8.0],
        }
        m = build_matrix_free_model(cfg)
        ex_std = MatrixFreeCUDAExecutor(
            m, dev, precision="double", cuda_graphs=True, tile_thin=False
        )
        ex_thin = MatrixFreeCUDAExecutor(
            m, dev, precision="double", cuda_graphs=True, tile_thin=True
        )
        ex_cpu = MatrixFreeCPUExecutor(m, precision="double")

        b_std = matrix_free_lanczos_bounds(m, cuda_executor=ex_std)
        b_thin = matrix_free_lanczos_bounds(m, cuda_executor=ex_thin)
        assert b_thin["dt_limit"] == pytest.approx(b_std["dt_limit"], rel=1e-12)

        for integ in ("rk4", "central_diff"):
            dt_lim = (
                mf_mod._central_diff_dt_limit(b_std, coupled=False)
                if integ == "central_diff"
                else b_std["dt_limit"]
            )
            dt = 0.7 * dt_lim
            _, h_std, _, _ = ex_std.run(dt, 45, 3, integrator=integ, record_energy=False)
            _, h_thin, _, _ = ex_thin.run(dt, 45, 3, integrator=integ, record_energy=False)
            _, h_cpu, _, _ = ex_cpu.run(dt, 45, 3, integrator=integ, record_energy=False)
            for a, b, c in zip(h_thin, h_std, h_cpu, strict=True):
                assert float(np.linalg.norm(c)) > 0.0
                _assert_rel_l2(a, b, 1e-13)
                _assert_rel_l2(a, c, 1e-12)

    # 2. Pure fluid with Dirichlet + radiation BCs (Q1 & Q2)
    for deg in (1, 2):
        cfg_f = _pure_fluid_prescribed_cfg(
            tmp_path / f"fluid_q{deg}", degree=deg, observable="pressure"
        )
        cfg_f["nx"] = 33
        cfg_f["ny_per_region"] = [5]
        m_f = build_matrix_free_model(cfg_f)
        dt_f = 0.7 * matrix_free_gershgorin_bounds(m_f)["dt_limit"]
        ex_std = MatrixFreeCUDAExecutor(
            m_f, dev, precision="double", cuda_graphs=True, tile_thin=False
        )
        ex_thin = MatrixFreeCUDAExecutor(
            m_f, dev, precision="double", cuda_graphs=True, tile_thin=True
        )
        _, h_s, e_s, _ = ex_std.run(dt_f, 40, 2, record_energy=True)
        _, h_t, e_t, _ = ex_thin.run(dt_f, 40, 2, record_energy=True)
        _assert_rel_l2(h_t[0], h_s[0], 1e-13)
        _assert_rel_l2(e_t, e_s, 1e-13)

    # 3. Coupled trilayer with mixed independent tiles (solid=thin, fluid=std) and (thin, thin)
    cfg_c = _trilayer_coupled_cfg(tmp_path / "coupled_mixed", degree=2)
    cfg_c["nx"] = 33
    cfg_c["ny_per_region"] = [5, 3, 5]
    m_c = build_matrix_free_model(cfg_c)
    dt_c = 0.7 * matrix_free_gershgorin_bounds(m_c)["dt_limit"]
    ex_00 = MatrixFreeCUDAExecutor(
        m_c, dev, precision="double", cuda_graphs=True, tile_thin=(False, False)
    )
    ex_10 = MatrixFreeCUDAExecutor(
        m_c, dev, precision="double", cuda_graphs=True, tile_thin=(True, False)
    )
    ex_11 = MatrixFreeCUDAExecutor(
        m_c, dev, precision="double", cuda_graphs=True, tile_thin=(True, True)
    )
    assert ex_10._tile_thin_s is True and ex_10._tile_thin_f is False
    _, h00, e00, _ = ex_00.run(dt_c, 42, 3, record_energy=True)
    for ex_x in (ex_10, ex_11):
        _, hx, ex_e, _ = ex_x.run(dt_c, 42, 3, record_energy=True)
        for a, b in zip(hx, h00, strict=True):
            _assert_rel_l2(a, b, 1e-13)
        _assert_rel_l2(ex_e, e00, 1e-13)


# ---------------------------------------------------------------------------
# 8. Preflight Estimates & Reproducible Benchmark Kit Unit Tests
# ---------------------------------------------------------------------------
def test_preflight_estimate_matrix_free_and_central_diff(tmp_path, capsys):
    from wavesimfem.materials import preflight_estimate

    base = _base_plate_cfg(tmp_path / "pf", degree=2, nx=40, ny=4)
    base["duration"] = 20.0e-6

    est_csr = preflight_estimate({**base, "engine": "csr", "device": "cpu"}, rank=1)
    est_mf_rk4_64 = preflight_estimate(
        {**base, "engine": "matrix_free", "precision": "double", "integrator": "rk4"}, rank=1
    )
    est_mf_rk4_32 = preflight_estimate(
        {**base, "engine": "matrix_free", "precision": "single", "integrator": "rk4"}, rank=1
    )
    est_mf_cd2_32 = preflight_estimate(
        {
            **base,
            "engine": "auto",
            "device": "cuda",
            "precision": "single",
            "integrator": "central_diff",
            "step_bound": "lanczos",
        },
        rank=0,
    )
    banner = capsys.readouterr().out

    # Metadata & engine resolution
    assert est_csr["engine_est"] == "csr"
    assert est_mf_rk4_64["engine_est"] == "matrix_free"
    assert est_mf_cd2_32["engine_est"] == "matrix_free"
    assert est_mf_cd2_32["integrator"] == "central_diff"
    assert est_mf_cd2_32["step_bound"] == "lanczos"
    assert est_mf_cd2_32["precision"] == "single"

    # Zero assembled matrices and realistic memory reduction
    assert est_csr["mat_mem_mb"] > 0.0
    assert est_mf_rk4_64["mat_mem_mb"] == 0.0
    assert est_mf_rk4_64["total_mem_est_mb"] < est_csr["total_mem_est_mb"]
    assert est_mf_rk4_32["vec_mem_mb"] == pytest.approx(0.5 * est_mf_rk4_64["vec_mem_mb"])
    assert est_mf_rk4_32["total_mem_est_mb"] < est_mf_rk4_64["total_mem_est_mb"]

    # central_diff Jury stability limit is smaller than RK4 (more steps for same CFL)
    assert est_mf_cd2_32["dt_element_limit"] < est_mf_rk4_64["dt_element_limit"]
    assert est_mf_cd2_32["nsteps_est"] > est_mf_rk4_64["nsteps_est"]

    # Banner displays engine/integrator/step_bound and Lanczos note cleanly
    assert "matrix_free (central_diff, lanczos, single" in banner
    assert "Lanczos spectral bound" in banner


def test_benchmark_matrix_free_plot_only_and_exports(tmp_path):
    import importlib.util
    import json
    from pathlib import Path

    tool_path = Path(__file__).resolve().parent.parent / "tools" / "benchmark_matrix_free.py"
    spec = importlib.util.spec_from_file_location("benchmark_matrix_free", tool_path)
    assert spec is not None and spec.loader is not None
    bmf = importlib.util.module_from_spec(spec)
    sys.modules["benchmark_matrix_free"] = bmf
    spec.loader.exec_module(bmf)

    # Synthetic multi-case dataset verifying CSV, Markdown tables, and all 4 figures on CPU-only hosts
    def _rec(case: str, mode: str, ndofs: int, steps: int, setup: float, loop: float, vram: float):
        return {
            "case": case,
            "mode": mode,
            "cold_setup_s": setup * 1.1,
            "warm": {
                "ndofs": ndofs,
                "n_steps": steps,
                "dt": 1e-8,
                "setup_s": setup,
                "loop_s": loop,
                "wall_s": setup + loop,
                "ms_per_step": 1000.0 * loop / steps,
                "steps_per_s": steps / loop,
                "pool_vram_mb": vram,
                "dev_vram_mb": vram + 12.0,
                "cuda_graphs": mode.startswith(("mf_", "cd2_")),
            },
        }

    payload = {
        "schema_version": 1,
        "metadata": {
            "gpu_name": "Synthetic GPU",
            "compute_capability": "8.6",
            "vram_gb": 8.0,
            "wavesimfem": "1.0.0",
            "cupy": "14.0",
            "cuda_runtime": "12.9",
            "dolfinx": "0.10.0",
        },
        "records": [
            _rec("01_alum_144k", "csr_cpu_fp64", 144050, 1000, 0.5, 20.0, 0.0),
            _rec("01_alum_144k", "csr_gpu_fp64", 144050, 1000, 0.5, 1.0, 80.0),
            _rec("01_alum_144k", "csr_gpu_fp32_noE", 144050, 1000, 0.5, 0.6, 55.0),
            _rec("01_alum_144k", "mf_gpu_fp64_graph", 144050, 1000, 0.02, 0.7, 25.0),
            _rec("01_alum_144k", "mf_gpu_fp64_lanczos_noE", 144050, 620, 0.04, 0.43, 25.0),
            _rec("01_alum_144k", "mf_gpu_fp32_gersh_noE", 144050, 1000, 0.02, 0.085, 20.0),
            _rec("01_alum_144k", "mf_gpu_fp32_lanczos_noE", 144050, 620, 0.04, 0.053, 20.0),
            _rec("01_alum_144k", "cd2_gpu_fp64_lanczos_noE", 144050, 880, 0.04, 0.14, 20.0),
            _rec("01_alum_144k", "cd2_gpu_fp32_gersh_noE", 144050, 1450, 0.02, 0.025, 18.0),
            _rec("01_alum_144k", "cd2_gpu_fp32_lanczos_noE", 144050, 880, 0.04, 0.015, 18.0),
            _rec("08_acoustic_686k", "csr_gpu_fp64", 685961, 1000, 6.5, 5.1, 508.0),
            _rec("08_acoustic_686k", "csr_gpu_fp32_noE", 685961, 1000, 6.0, 3.0, 170.0),
            _rec("08_acoustic_686k", "mf_gpu_fp64_graph", 685961, 1000, 0.07, 2.5, 65.0),
            _rec("08_acoustic_686k", "mf_gpu_fp64_lanczos_noE", 685961, 620, 0.20, 1.5, 79.0),
            _rec("08_acoustic_686k", "mf_gpu_fp32_gersh_noE", 685961, 1000, 0.06, 0.43, 32.0),
            _rec("08_acoustic_686k", "mf_gpu_fp32_lanczos_noE", 685961, 620, 0.18, 0.27, 56.0),
            _rec("08_acoustic_686k", "cd2_gpu_fp64_lanczos_noE", 685961, 800, 0.20, 0.46, 58.0),
            _rec("08_acoustic_686k", "cd2_gpu_fp32_gersh_noE", 685961, 1280, 0.07, 0.10, 21.0),
            _rec("08_acoustic_686k", "cd2_gpu_fp32_lanczos_noE", 685961, 800, 0.18, 0.066, 45.0),
        ],
        "accuracy": {
            "cases": [
                {
                    "case": "08_acoustic_686k",
                    "cfl": 0.8,
                    "dt_ns": 5.84,
                    "duration_us": 32.0,
                    "waveform_rel_l2": 1.2e-2,
                    "fk_rel_l2": 4.5e-3,
                },
                {
                    "case": "01_alum_144k",
                    "cfl": 0.8,
                    "dt_ns": 10.3,
                    "duration_us": 125.0,
                    "waveform_rel_l2": 9.3e-2,
                    "fk_rel_l2": 2.9e-2,
                },
            ],
            "cfl_convergence": [
                {
                    "case": "01_alum_144k",
                    "cfl": 0.8,
                    "dt_ns": 10.3,
                    "duration_us": 125.0,
                    "waveform_rel_l2": 9.3e-2,
                    "fk_rel_l2": 2.9e-2,
                },
                {
                    "case": "01_alum_144k",
                    "cfl": 0.4,
                    "dt_ns": 5.16,
                    "duration_us": 125.0,
                    "waveform_rel_l2": 2.4e-2,
                    "fk_rel_l2": 7.6e-3,
                },
                {
                    "case": "01_alum_144k",
                    "cfl": 0.2,
                    "dt_ns": 2.58,
                    "duration_us": 125.0,
                    "waveform_rel_l2": 6.5e-3,
                    "fk_rel_l2": 2.1e-3,
                },
            ],
        },
    }
    in_json = tmp_path / "synthetic.json"
    out_dir = tmp_path / "out"
    in_json.write_text(json.dumps(payload), encoding="utf-8")

    rc = bmf.main(["--plot-only", str(in_json), "--output", str(out_dir), "--formats", "png"])
    assert rc == 0
    for name in (
        "benchmark_summary.csv",
        "benchmark_tables.md",
        "fig1_speedup_vs_dofs.png",
        "fig2_vram_and_setup.png",
        "fig3_optimization_progression.png",
        "fig4_cd2_accuracy_convergence.png",
    ):
        p = out_dir / name
        assert p.is_file() and p.stat().st_size > 100
    md_text = (out_dir / "benchmark_tables.md").read_text(encoding="utf-8")
    assert (
        "Synthetic GPU" in md_text
        and "08_acoustic_686k" in md_text
        and "Empirical Order" in md_text
    )


def test_batch_compat_key_handles_auto_duration_and_max_freq_and_rejects_vtx(tmp_path):
    from wavesimfem.matrix_free import _model_batch_compat_key, run_batched_sweep

    # Auto-sized duration=None and max_frequency=None must never crash _model_batch_compat_key
    base = _base_plate_cfg(tmp_path / "auto_dur", degree=2, nx=12, ny=2)
    base["duration"] = None
    base["max_frequency"] = None
    cfg_a = parse_and_resolve_config(custom_cfg=base)
    cfg_b = parse_and_resolve_config(custom_cfg={**base, "source_x": base["source_x"] + 1e-4})
    # Changing f_center with max_frequency=None alters layout.mesh_frequency (and auto duration)
    cfg_c = parse_and_resolve_config(custom_cfg={**base, "f_center": base["f_center"] * 1.2})

    m_a = build_matrix_free_model(cfg_a)
    m_b = build_matrix_free_model(cfg_b)
    m_c = build_matrix_free_model(cfg_c)

    k_a = _model_batch_compat_key(m_a, "double", "rk4", "gershgorin", False, True)
    k_b = _model_batch_compat_key(m_b, "double", "rk4", "gershgorin", False, True)
    k_c = _model_batch_compat_key(m_c, "double", "rk4", "gershgorin", False, True)
    assert k_a == k_b
    assert k_a != k_c

    # write_vtx=True must be rejected consistently before any batched CUDA dispatch
    vtx_cfg = _base_plate_cfg(tmp_path / "vtx_batch", degree=2, nx=12, ny=2)
    vtx_cfg["write_vtx"] = True
    with pytest.raises(ValueError, match="write_vtx=True is not supported"):
        run_batched_sweep([vtx_cfg, vtx_cfg], device="cpu", batch_size="auto")

    # solver_type='implicit' must be rejected consistently in run_batched_sweep
    imp_cfg = _base_plate_cfg(tmp_path / "imp_batch", degree=2, nx=12, ny=2)
    imp_cfg["solver_type"] = "implicit"
    with pytest.raises(ValueError, match=r"solver\.type='explicit' only"):
        run_batched_sweep([imp_cfg], device="cpu", batch_size="auto")


def test_batched_chunk_time_grid_uses_strictest_nyquist_across_chunk(tmp_path):
    from wavesimfem.materials import sampled_time_grid
    from wavesimfem.matrix_free import _batched_chunk_time_grid, _model_batch_compat_key

    base = _base_plate_cfg(tmp_path / "nyq", degree=2, nx=16, ny=4)
    base.update(
        {"f_center": 100e3, "max_frequency": 300e3, "duration": 20e-6, "sensor_sample_rate": 1e6}
    )
    c_lo = parse_and_resolve_config(custom_cfg={**base, "disp_f_max": 300e3})
    c_hi = parse_and_resolve_config(custom_cfg={**base, "disp_f_max": 1.2e6})
    m_lo, m_hi = build_matrix_free_model(c_lo), build_matrix_free_model(c_hi)

    assert _model_batch_compat_key(m_lo, "double", "rk4", "gershgorin", False, True) == (
        _model_batch_compat_key(m_hi, "double", "rk4", "gershgorin", False, True)
    )
    _, _, stride_lo = sampled_time_grid(m_lo.cfg, m_lo.layout, 1e-8)
    _, _, stride_hi = sampled_time_grid(m_hi.cfg, m_hi.layout, 1e-8)
    assert stride_hi < stride_lo

    _, _, stride_chunk = _batched_chunk_time_grid([m_lo, m_hi], 1e-8)
    assert stride_chunk == stride_hi


def test_audit_hardenings_upfront_validation_hyphen_normalization_and_benchmark_signal(tmp_path):
    import importlib.util
    from pathlib import Path

    from wavesimfem import matrix_free as mf
    from wavesimfem.device import CPU_DEVICE
    from wavesimfem.materials import preflight_estimate
    from wavesimfem.solvers import _resolve_explicit_engine

    assert "BatchedMatrixFreeCUDAExecutor" in mf.__all__

    # Upfront rejection in run_matrix_free_simulation must not create output_dir
    out_vtx = tmp_path / "should_not_exist_vtx"
    cfg_vtx = _base_plate_cfg(out_vtx, degree=2, nx=12, ny=2)
    cfg_vtx["write_vtx"] = True
    with pytest.raises(ValueError, match="write_vtx=True is not supported"):
        mf.run_matrix_free_simulation(cfg_vtx, device="cpu")
    assert not out_vtx.exists()

    out_q3 = tmp_path / "should_not_exist_q3"
    cfg_q3 = _base_plate_cfg(out_q3, degree=3, nx=12, ny=2)
    with pytest.raises(ValueError, match="Q1 and Q2 elements"):
        mf.run_matrix_free_simulation(cfg_q3, device="cpu")
    assert not out_q3.exists()

    # Hyphenated engine / integrator names must normalize consistently outside parse_and_resolve_config
    raw_ok = parse_and_resolve_config(
        custom_cfg=_base_plate_cfg(tmp_path / "hyph", degree=2, nx=12, ny=2)
    )
    est = preflight_estimate({**raw_ok, "engine": "matrix-free", "integrator": "rk4"}, rank=1)
    assert est["engine_est"] == "matrix_free"
    assert (
        _resolve_explicit_engine(
            {**raw_ok, "engine": "matrix-free"}, "explicit", CPU_DEVICE, size=1
        )
        == "matrix_free"
    )
    assert (
        _resolve_explicit_engine(
            {**raw_ok, "integrator": "central-diff"}, "explicit", CPU_DEVICE, size=1
        )
        == "matrix_free"
    )

    # tools/benchmark_matrix_free.py:_extract_primary_signal must prefer vertical / pressure keys
    spec = importlib.util.spec_from_file_location(
        "benchmark_matrix_free_extract_test",
        Path(__file__).resolve().parent.parent / "tools" / "benchmark_matrix_free.py",
    )
    assert spec is not None and spec.loader is not None
    bmod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bmod
    try:
        spec.loader.exec_module(bmod)
    finally:
        sys.modules.pop(spec.name, None)

    class _FakeRes:
        def __init__(self, histories):
            self.histories = histories

    x_arr = np.ones((4, 3))
    y_arr = np.full((4, 3), 2.0)
    p_arr = np.full((4, 3), 3.0)
    assert np.array_equal(
        bmod._extract_primary_signal(_FakeRes({"sensor_data_x": x_arr, "sensor_data_y": y_arr})),
        y_arr,
    )
    assert np.array_equal(
        bmod._extract_primary_signal(_FakeRes({"sensor_data_vx": x_arr, "sensor_data_vy": y_arr})),
        y_arr,
    )
    assert np.array_equal(
        bmod._extract_primary_signal(_FakeRes({"sensor_data_pressure": p_arr})),
        p_arr,
    )


@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_zero_steps_and_batched_invalid_integrator(tmp_path):
    from wavesimfem.device import select_device
    from wavesimfem.matrix_free import BatchedMatrixFreeCUDAExecutor, MatrixFreeCUDAExecutor

    dev = select_device("cuda")
    cfg = parse_and_resolve_config(
        custom_cfg=_base_plate_cfg(tmp_path / "zstep", degree=2, nx=12, ny=2)
    )
    m = build_matrix_free_model(cfg)
    ex = MatrixFreeCUDAExecutor(m, dev, precision="double")
    for integ in ("rk4", "central_diff"):
        t, h, fe, ls = ex.run(1e-8, 0, 1, integrator=integ)
        assert len(t) == 1 and ls == 0.0 and fe.shape == (1, 2)
        assert all(arr.shape == (1, len(m.sensor_x)) and np.all(arr == 0.0) for arr in h)

    bex = BatchedMatrixFreeCUDAExecutor([m, m], dev, precision="double")
    for integ in ("rk4", "central_diff"):
        t, hl, fel, ls = bex.run(1e-8, 0, 1, integrator=integ)
        assert len(t) == 1 and ls == 0.0 and len(hl) == 2 and len(fel) == 2
    with pytest.raises(ValueError, match="Unknown integrator"):
        bex.run(1e-8, 2, 1, integrator="invalid_scheme")


def test_central_diff_coupled_damped_dt_limit_certificate():
    """Verify _central_diff_dt_limit is sharp & strictly stable (rho <= 1) under damping + coupling."""
    from wavesimfem.matrix_free import _central_diff_dt_limit

    def _coupled_leapfrog_rho(
        ks: float, kp: float, ds: float, dp: float, g: float, dt: float
    ) -> float:
        # Exact discrete state transition [u, v, p, w] of MatrixFreeCPUExecutor._run_central_diff
        # and CUDA solid_cd2_step / fluid_cd2_step:
        #   a_s = -ks*u - ds*v - g*p;   v_new = v + dt*a_s;  u_new = u + dt*v_new
        #   a_p = -kp*p - dp*w + g*a_s; w_new = w + dt*a_p;  p_new = p + dt*w_new
        M = np.zeros((4, 4), dtype=np.float64)
        for j in range(4):
            e = np.zeros(4, dtype=np.float64)
            e[j] = 1.0
            u, v, p, w = e
            a_s = -ks * u - ds * v - g * p
            v_new = v + dt * a_s
            u_new = u + dt * v_new
            a_p = -kp * p - dp * w + g * a_s
            w_new = w + dt * a_p
            p_new = p + dt * w_new
            M[:, j] = [u_new, v_new, p_new, w_new]
        return float(np.max(np.abs(np.linalg.eigvals(M))))

    # Critical corner cases including simultaneous damping + coupling where old bound exploded (rho ~ 1.55-1.99)
    corners = [
        (0.0, 0.0, 1.0, 1.0, 1.0),
        (1.0, 1.0, 1.0, 1.0, 1.0),
        (1.0, 0.25, 2.0, 0.5, 1.5),
        (1.0, 1.0, 0.0, 0.0, 10.0),
        (1e12, 5e11, 1e6, 5e5, 8e5),
        (1e10, 1e10, 0.0, 0.0, 1e5),
        (1e10, 1e10, 1e5, 1e5, 0.0),
    ]
    for ks, kp, ds, dp, g in corners:
        bounds = {"stiffness": max(ks, kp), "damping": max(ds, dp), "coupling": g}
        dt = _central_diff_dt_limit(bounds, coupled=True)
        assert math.isfinite(dt) and dt > 0.0
        rho_interior = _coupled_leapfrog_rho(ks, kp, ds, dp, g, 0.999 * dt)
        assert rho_interior <= 1.0 + 1e-11, (
            f"Unstable leapfrog rho={rho_interior} for {(ks, kp, ds, dp, g)} at 0.999*dt"
        )
        rho_edge = _coupled_leapfrog_rho(ks, kp, ds, dp, g, dt)
        assert rho_edge <= 1.0 + 1e-6, (
            f"Unstable boundary leapfrog rho={rho_edge} for {(ks, kp, ds, dp, g)} at dt={dt}"
        )
    # Verify exact closed-form sharpness at (ks=kp=1, ds=dp=1, g=1): dt = 2 / (sqrt(2) + 1)
    assert math.isclose(
        _central_diff_dt_limit({"stiffness": 1.0, "damping": 1.0, "coupling": 1.0}, coupled=True),
        2.0 / (math.sqrt(2.0) + 1.0),
        rel_tol=1e-14,
    )


def test_lanczos_scale_invariant_small_eigenvalues():
    """Verify _lanczos_max_eig converges accurately on tiny eigenvalues (<< 1.0)."""
    from wavesimfem.matrix_free import _lanczos_max_eig

    rng = np.random.default_rng(12345)
    for scale in (1e-6, 1e-10):
        diag = np.linspace(0.05 * scale, scale, 48)
        v0 = rng.standard_normal(48)
        est = _lanczos_max_eig(lambda x, d=diag: d * x, v0, np, gershgorin_cap=2.0 * scale)
        assert scale * 0.999 <= est <= 1.02 * scale


def test_run_batched_sweep_accepts_sectioned_yaml_dicts_and_overrides(tmp_path):
    """Verify run_batched_sweep flattens sectioned YAML configs before applying kwarg overrides."""
    import copy

    from wavesimfem.config import load_config
    from wavesimfem.matrix_free import run_batched_sweep

    raw = load_config("configs/01_plate_aluminum_lamb.yaml")
    raw["mesh"]["nx"] = 16
    raw["mesh"]["ny_per_region"] = [2]
    raw["solver"]["duration"] = 2.0e-6
    raw["sensors"]["n_sensors"] = 4
    raw["output"]["quick_plot"] = True
    raw["output"]["output_dir"] = str(tmp_path / "sect_sweep")

    cfgs = []
    for f0 in (0.8e6, 1.0e6):
        c = copy.deepcopy(raw)
        c["excitation"]["f_center"] = f0
        cfgs.append(c)

    results = run_batched_sweep(
        cfgs,
        device="cpu",
        precision="single",
        integrator="rk4",
        step_bound="gershgorin",
        batch_size=1,
        quiet=True,
    )
    assert len(results) == 2
    assert all(r.runtime["precision"] == "float32" for r in results)


def test_audit_batch_c_validation_dispatch_cli_and_parallel(tmp_path):
    """Verify Batch C cross-validation, PETSc precision/device checks, hyphenated CLI, and MPI vars."""
    from wavesimfem import cli, parallel
    from wavesimfem.device import CPU_DEVICE, DeviceInfo
    from wavesimfem.materials import preflight_estimate
    from wavesimfem.matrix_free import MatrixFreeCPUExecutor
    from wavesimfem.solvers import _resolve_device, _resolve_explicit_engine

    base = _base_plate_cfg(tmp_path / "val", degree=2, nx=12, ny=2)

    # Invalid precision rejected by MatrixFreeCPUExecutor
    m_ok = build_matrix_free_model(parse_and_resolve_config(custom_cfg=base))
    with pytest.raises(ValueError, match="precision must be 'double' or 'single'"):
        MatrixFreeCPUExecutor(m_ok, precision="fp16")

    # Config static cross-validation
    for bad_overrides, pat in (
        ({"solver_type": "implicit", "engine": "matrix_free"}, "explicit runs only"),
        ({"solver_type": "implicit", "engine": "csr"}, "explicit runs only"),
        ({"solver_type": "implicit", "integrator": "central_diff"}, "explicit runs only"),
        ({"solver_type": "implicit", "step_bound": "lanczos"}, "explicit runs only"),
        ({"engine": "petsc", "device": "cuda"}, "CPU only"),
        ({"engine": "petsc", "integrator": "central_diff"}, "engine='matrix_free'"),
        ({"engine": "petsc", "step_bound": "lanczos"}, "engine='matrix_free'"),
        ({"engine": "csr", "integrator": "central_diff"}, "engine='matrix_free'"),
        ({"engine": "csr", "step_bound": "lanczos"}, "engine='matrix_free'"),
        ({"engine": "matrix_free", "degree": 3}, "Q1 and Q2"),
        ({"engine": "matrix_free", "write_vtx": True}, "write_vtx=True is not supported"),
        ({"engine": "auto", "integrator": "central_diff", "degree": 3}, "Q1/Q2 elements"),
        ({"engine": "auto", "step_bound": "lanczos", "write_vtx": True}, "write_vtx=False"),
    ):
        with pytest.raises(ValueError, match=pat):
            parse_and_resolve_config(custom_cfg={**base, **bad_overrides})

    # _resolve_device & _resolve_explicit_engine for PETSc
    cfg_petsc = parse_and_resolve_config(
        custom_cfg={**base, "engine": "petsc", "precision": "single"}
    )
    assert _resolve_device(cfg_petsc, "explicit", size=1, quiet=True) is None
    fake_gpu = DeviceInfo(device="cuda:0", backend="cupy", name="FakeGPU")
    with pytest.raises(ValueError, match="CPU only"):
        _resolve_explicit_engine(cfg_petsc, "explicit", fake_gpu, size=1)
    with pytest.raises(ValueError, match="CPU only"):
        _resolve_device({**cfg_petsc, "device": "cuda"}, "explicit", size=1, quiet=True)

    # preflight_estimate reports double precision for PETSc even when cfg precision is single
    est_petsc = preflight_estimate(cfg_petsc, rank=1)
    assert est_petsc["engine_est"] == "petsc"
    assert est_petsc["precision"] == "double"

    # CLI accepts hyphenated engine & integrator flags
    ns = cli.build_parser().parse_args(
        ["-c", "dummy.yaml", "--engine", "matrix-free", "--integrator", "central-diff"]
    )
    assert ns.engine == "matrix_free"
    assert ns.integrator == "central_diff"

    # Parallel launcher env detection (preserving salloc SLURM_NTASKS guard)
    assert parallel.ranks_per_node({"PALS_LOCAL_SIZE": "4"}) == 4
    assert parallel.world_size({"FLUX_JOB_SIZE": "8"}) == 8
    assert parallel.world_size({"LSB_DJOB_NUMPROC": "16"}) == 16
    assert parallel.world_size({"SLURM_NTASKS": "12"}) == 1
    assert parallel.world_size({"SLURM_NTASKS": "12", "SLURM_PROCID": "0"}) == 12
    assert (
        _resolve_explicit_engine(
            {**parse_and_resolve_config(custom_cfg=base), "engine": "csr"},
            "explicit",
            CPU_DEVICE,
            size=1,
        )
        == "csr"
    )


def test_solve_explicit_and_solve_acoustic_reject_central_diff_and_lanczos(tmp_path):
    """Direct calls to solve_explicit / solve_acoustic reject matrix-free-only options."""
    from wavesimfem.acoustics import build_acoustic_problem, solve_acoustic
    from wavesimfem.device import CPU_DEVICE
    from wavesimfem.solvers import build_problem, solve_explicit

    cfg_s = parse_and_resolve_config(
        custom_cfg=_base_plate_cfg(tmp_path / "se", degree=1, nx=8, ny=2)
    )
    prob_s = build_problem(cfg_s)
    try:
        prob_s.cfg["integrator"] = "central_diff"
        with pytest.raises(ValueError, match="solve_explicit\\(\\) supports RK4 only"):
            solve_explicit(prob_s, device=CPU_DEVICE)
        prob_s.cfg["integrator"] = "rk4"
        prob_s.cfg["step_bound"] = "lanczos"
        with pytest.raises(ValueError, match="Gershgorin bounds only"):
            solve_explicit(prob_s, device=CPU_DEVICE)
    finally:
        if hasattr(prob_s, "destroy"):
            prob_s.destroy()

    cfg_a = parse_and_resolve_config(
        custom_cfg=_pure_fluid_prescribed_cfg(tmp_path / "sa", degree=1)
    )
    prob_a = build_acoustic_problem(cfg_a)
    try:
        prob_a.cfg["integrator"] = "central_diff"
        with pytest.raises(ValueError, match="solve_acoustic\\(\\) supports RK4 only"):
            solve_acoustic(prob_a, solver_type="explicit", device=CPU_DEVICE)
        prob_a.cfg["integrator"] = "rk4"
        prob_a.cfg["step_bound"] = "lanczos"
        with pytest.raises(ValueError, match="Gershgorin bounds only"):
            solve_acoustic(prob_a, solver_type="explicit", device=CPU_DEVICE)
    finally:
        prob_a.destroy()


@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_audit_regressions_has_f_dir_masked_rad_batched_validation_and_graph_recovery(
    tmp_path, monkeypatch
):
    """Live-CUDA regression suite for HAS_F_DIR, masked rad matvec, batched validation, Lanczos, and graph fallback."""
    import copy

    import cupy as cp

    import wavesimfem._mf_cuda_kernels as mf_kern
    from wavesimfem.config import load_config
    from wavesimfem.device import select_device
    from wavesimfem.matrix_free import (
        BatchedMatrixFreeCUDAExecutor,
        MatrixFreeCUDAExecutor,
        _batched_lanczos_max_eig,
        run_batched_sweep,
    )

    dev = select_device("cuda")

    # 1. HAS_F_DIR must be False on pure-rigid/radiation fluid (previously ~int8(1) == -2 made it always True)
    cfg_rad = parse_and_resolve_config(
        custom_cfg={
            **_pure_fluid_prescribed_cfg(tmp_path / "rad_nodir", degree=2),
            "source_kind": "acoustic_volume",
            "source_boundary": "auto",
            "source_region": "water",
            "acoustic_boundaries": {
                "left": "rigid",
                "right": "rigid",
                "top": "radiation",
                "bottom": "radiation",
            },
        }
    )
    m_rad = build_matrix_free_model(cfg_rad)
    assert np.all(m_rad.free_p_mask == 1)
    seen_has_f_dir: list[bool] = []
    orig_compile = mf_kern.compile_cuda_module

    def _spy_compile(*a, **kw):
        seen_has_f_dir.append(bool(kw.get("has_f_dir", True)))
        return orig_compile(*a, **kw)

    monkeypatch.setattr(mf_kern, "compile_cuda_module", _spy_compile)
    ex_rad = MatrixFreeCUDAExecutor(m_rad, dev, precision="double")
    assert ex_rad._mod_f is not None
    assert seen_has_f_dir == [False]
    monkeypatch.setattr(mf_kern, "compile_cuda_module", orig_compile)
    # Verify exact parity with CPU reference on radiation-only fluid with HAS_F_DIR=0
    res_gpu_rad = solve_matrix_free(m_rad, device=dev, quiet=True)
    res_cpu_rad = solve_matrix_free(m_rad, device="cpu", quiet=True)
    p_gpu = res_gpu_rad.histories["sensor_data_pressure"]
    p_cpu = res_cpu_rad.histories["sensor_data_pressure"]
    assert float(np.linalg.norm(p_gpu - p_cpu) / np.linalg.norm(p_cpu)) < 1e-13

    # 2. Masked horizontal radiation in fluid_scaled_matvec (mode==1) with non-zero Dirichlet garbage
    cfg_dir = parse_and_resolve_config(
        custom_cfg={
            **_pure_fluid_prescribed_cfg(tmp_path / "rad_dir", degree=2),
            "source_kind": "acoustic_volume",
            "source_boundary": "auto",
            "source_region": "water",
            "acoustic_boundaries": {
                "left": "pressure_release",
                "right": "rigid",
                "top": "radiation",
                "bottom": "rigid",
            },
        }
    )
    m_dir = build_matrix_free_model(cfg_dir)
    assert np.any(m_dir.free_p_mask == 0)
    ex_dir = MatrixFreeCUDAExecutor(m_dir, dev, precision="double")
    rng = np.random.default_rng(77)
    x_clean = rng.standard_normal((m_dir.Ny_f, m_dir.Nx)) * m_dir.free_p_mask.astype(np.float64)
    x_dirty = x_clean.copy()
    x_dirty[m_dir.free_p_mask == 0] = 1e6  # huge non-zero values on constrained nodes
    y_clean = cp.asnumpy(ex_dir._scaled_fluid_matvec(cp.asarray(x_clean.ravel()), mode=1))
    y_dirty = cp.asnumpy(ex_dir._scaled_fluid_matvec(cp.asarray(x_dirty.ravel()), mode=1))
    assert np.max(np.abs(y_clean - y_dirty)) < 1e-14

    # 3. BatchedMatrixFreeCUDAExecutor rejects mismatched topology/observable and invalid precision
    m_plate_a = build_matrix_free_model(
        parse_and_resolve_config(custom_cfg=_base_plate_cfg(tmp_path / "ba", degree=2, nx=12, ny=2))
    )
    m_plate_b = build_matrix_free_model(
        parse_and_resolve_config(custom_cfg=_base_plate_cfg(tmp_path / "bb", degree=2, nx=14, ny=2))
    )
    with pytest.raises(ValueError, match="does not share topology"):
        BatchedMatrixFreeCUDAExecutor([m_plate_a, m_plate_b], dev, precision="double")
    with pytest.raises(ValueError, match="precision must be 'double' or 'single'"):
        BatchedMatrixFreeCUDAExecutor([m_plate_a, m_plate_a], dev, precision="bfloat16")

    # 4. _batched_lanczos_max_eig with zero-cap lane + tiny-eigenvalue lane (no Inf/NaN overflow)
    diag_small = cp.linspace(1e-7, 1e-6, 32, dtype=cp.float64)
    diag_big = cp.linspace(1e2, 1e4, 32, dtype=cp.float64)
    diag_batch = cp.stack([cp.zeros(32, dtype=cp.float64), diag_small, diag_big], axis=0)
    v0_b = cp.asarray(rng.standard_normal((3, 32)), dtype=cp.float64)
    ests = _batched_lanczos_max_eig(
        lambda x: diag_batch * x,
        v0_b,
        cp,
        [0.0, 2e-6, 2e4],
    )
    assert ests[0] == 0.0
    assert 0.999e-6 <= ests[1] <= 1.02e-6
    assert 0.999e4 <= ests[2] <= 1.02e4

    # 5. CUDA Graph capture failure recovery leaves stream usable and matches non-graph exactly
    ex_rec = MatrixFreeCUDAExecutor(m_plate_a, dev, precision="double", cuda_graphs=True)
    ex_ref = MatrixFreeCUDAExecutor(m_plate_a, dev, precision="double", cuda_graphs=False)
    dt_test = 1e-8
    _, h_ref, _, _ = ex_ref.run(dt_test, 10, 2, integrator="rk4")

    class _TrackedCaptureStream:
        def __init__(self, inner):
            self._inner = inner
            self._in_cap = False
            self._end_calls = 0

        def __enter__(self):
            return self._inner.__enter__()

        def __exit__(self, *a):
            return self._inner.__exit__(*a)

        def begin_capture(self):
            self._inner.begin_capture()
            self._in_cap = True

        def end_capture(self):
            self._end_calls += 1
            self._in_cap = False
            return self._inner.end_capture()

        def synchronize(self):
            return self._inner.synchronize()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    raw_stream = cp.cuda.Stream(non_blocking=True)
    wrapped_stream = _TrackedCaptureStream(raw_stream)
    orig_bump = ex_rec._k_bump_all
    failed_once = {"flag": False}

    def _fail_mid_capture(*a, **kw):
        if wrapped_stream._in_cap and not failed_once["flag"]:
            failed_once["flag"] = True
            raise RuntimeError("injected mid-capture kernel launch failure")
        return orig_bump(*a, **kw)

    ex_rec._k_bump_all = _fail_mid_capture
    try:
        _, h_rec, _, _ = ex_rec.run(dt_test, 10, 2, integrator="rk4", stream=wrapped_stream)
    finally:
        ex_rec._k_bump_all = orig_bump
    assert failed_once["flag"] is True
    assert ex_rec.used_cuda_graphs is False
    assert wrapped_stream._in_cap is False
    assert wrapped_stream._end_calls >= 1
    assert float(np.linalg.norm(h_rec[1] - h_ref[1]) / max(np.linalg.norm(h_ref[1]), 1e-30)) < 1e-14

    # 6. run_batched_sweep on GPU with raw sectioned YAML dicts executes concurrently
    raw_yaml = load_config("configs/01_plate_aluminum_lamb.yaml")
    raw_yaml["mesh"]["nx"] = 24
    raw_yaml["mesh"]["ny_per_region"] = [2]
    raw_yaml["solver"]["duration"] = 2.0e-6
    raw_yaml["sensors"]["n_sensors"] = 4
    raw_yaml["output"]["output_dir"] = str(tmp_path / "gpu_sect")
    y_cfgs = []
    for f0 in (0.9e6, 1.0e6, 1.1e6):
        c = copy.deepcopy(raw_yaml)
        c["excitation"]["f_center"] = f0
        y_cfgs.append(c)
    res_gpu_sect = run_batched_sweep(
        y_cfgs,
        device=dev,
        precision="double",
        integrator="rk4",
        step_bound="lanczos",
        batch_size="auto",
    )
    assert len(res_gpu_sect) == 3
    assert all(r.runtime["batched"] is True and r.runtime["batch_size"] == 3 for r in res_gpu_sect)
