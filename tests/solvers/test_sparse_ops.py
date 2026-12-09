"""Dedicated unit and parity tests for pure-SciPy wavesimfem.sparse_ops."""

from __future__ import annotations

import numpy as np
import pytest

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.device import CPU_DEVICE, is_cupy_available, select_device
from wavesimfem.matrix_free import (
    _apply_fluid_phys_op,
    _apply_solid_phys_op,
    build_matrix_free_model,
    matrix_free_gershgorin_bounds,
    solve_matrix_free,
)
from wavesimfem.solvers import solve_explicit_csr
from wavesimfem.sparse_ops import (
    assemble_sparse_operators,
    coupled_bounds_from_sparse,
    operator_bound,
)


def _coupled_monoclinic_cfg(degree: int, observable: str = "pressure", sensor_y: float = -0.0005):
    return parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "device": "cpu", "CFL": 0.7, "duration": 2.5e-6},
            "geometry": {"sensing_length": 0.010, "absorb_length": 0.0031},
            "structure": {
                "mode": "plate_in_halfspaces",
                "bottom_halfspace": {
                    "name": "water_bot",
                    "thickness": 0.0018,
                    "absorb_depth": 0.0007,
                    "material_model": "fluid",
                    "fluid_formulation": "acoustic",
                    "rho": 1000.0,
                    "c": 1480.0,
                },
                "layers": [
                    {
                        "name": "mono_plate",
                        "thickness": 0.0012,
                        "material_model": "viscoelastic",
                        "rho": 1650.0,
                        "C": [1.05e11, 1.1e10, 4.2e9, 1.9e10, -2.3e9, 6.8e9],
                        "Cv": [75.0, 11.0, 4.5, 19.0, -2.7, 8.5],
                    }
                ],
                "top_halfspace": {
                    "name": "oil_top",
                    "thickness": 0.0016,
                    "absorb_depth": 0.0006,
                    "material_model": "fluid",
                    "fluid_formulation": "acoustic",
                    "rho": 860.0,
                    "c": 1360.0,
                },
            },
            "acoustic_boundaries": {
                "top": "radiation",
                "bottom": "radiation",
                "left": "pressure_release",
                "right": "radiation",
            },
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "interface",
                "source_y": 0.0012,
                "source_region": "mono_plate",
                "source_fx": 0.35,
                "source_fy": 0.85,
                "source_x": 0.005,
                "f_center": 4.5e5,
            },
            "mesh": {"nx": 12, "ny_per_region": [2, 2, 2], "degree": degree, "max_frequency": 9e5},
            "sensors": {
                "observable": observable,
                "sensor_y": sensor_y,
                "n_sensors": 4,
                "sensor_offset": 0.0015,
                "sensor_pitch": 0.001,
            },
            "postprocess": {"run_postprocess": False},
        }
    )


@pytest.mark.parametrize("degree", [1, 2])
def test_sparse_operators_symmetry_and_machine_precision_matrix_free_parity(degree):
    cfg = _coupled_monoclinic_cfg(degree)
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)

    # Symmetry of all self-adjoint FEM operators
    for name, mat in (
        ("M_s", ops.M_s),
        ("K_s", ops.K_s),
        ("D_s", ops.D_s),
        ("M_p", ops.M_p),
        ("K_p", ops.K_p),
        ("D_p", ops.D_p),
    ):
        asym = (mat - mat.T).data
        norm = max(float(np.linalg.norm(mat.data)), 1.0)
        assert (float(np.linalg.norm(asym)) / norm if asym.size else 0.0) < 1e-14, name

    assert np.all(ops.M_s_lump > 0.0)
    assert np.all(ops.M_p_lump > 0.0)

    # Operator action parity against matrix-free kernels (< 1e-13)
    rng = np.random.default_rng(100 + degree)
    u1 = rng.standard_normal((model.Ny_s, model.Nx))
    u2 = rng.standard_normal((model.Ny_s, model.Nx))
    u_vec = np.empty(ops.n_solid_dofs, dtype=np.float64)
    u_vec[0::2] = u1.ravel()
    u_vec[1::2] = u2.ravel()

    r1_k, r2_k = _apply_solid_phys_op(model, u1, u2, include_k=True, include_d=False)
    ks_u = ops.K_s @ u_vec
    assert np.linalg.norm(r1_k.ravel() - ks_u[0::2]) / np.linalg.norm(ks_u[0::2]) < 1e-13
    assert np.linalg.norm(r2_k.ravel() - ks_u[1::2]) / np.linalg.norm(ks_u[1::2]) < 1e-13

    r1_d, r2_d = _apply_solid_phys_op(model, u1, u2, include_k=False, include_d=True)
    ds_u = ops.D_s @ u_vec
    assert np.linalg.norm(r1_d.ravel() - ds_u[0::2]) / np.linalg.norm(ds_u[0::2]) < 1e-13
    assert np.linalg.norm(r2_d.ravel() - ds_u[1::2]) / np.linalg.norm(ds_u[1::2]) < 1e-13

    p_grid = rng.standard_normal((model.Ny_f, model.Nx)) * model.free_p_mask
    p_free = p_grid.ravel()[ops.free_p_idx]

    rp_k = _apply_fluid_phys_op(model, p_grid, include_k=True, include_d=False)
    kp_p = ops.K_p @ p_free
    assert np.linalg.norm(rp_k.ravel()[ops.free_p_idx] - kp_p) / np.linalg.norm(kp_p) < 1e-13

    rp_d = _apply_fluid_phys_op(model, p_grid, include_k=False, include_d=True)
    dp_p = ops.D_p @ p_free
    assert np.linalg.norm(rp_d.ravel()[ops.free_p_idx] - dp_p) / np.linalg.norm(dp_p) < 1e-13

    # Interface coupling C parity: C * p acts on solid u2 along interfaces
    cp_vec = ops.C @ p_free
    assert np.max(np.abs(cp_vec[0::2])) == 0.0  # pure normal coupling (no tangential traction)
    assert np.max(np.abs(cp_vec[1::2])) > 0.0
    # Verify bounds parity
    b_mf = matrix_free_gershgorin_bounds(model)
    b_sp = coupled_bounds_from_sparse(ops)
    for k in ("stiffness", "damping", "coupling", "radius", "dt_limit"):
        np.testing.assert_allclose(b_sp[k], b_mf[k], rtol=1e-13, atol=0.0)


@pytest.mark.parametrize("degree", [1, 2])
def test_sparse_sensor_matrices_exact_for_pressure_and_particle_velocity(degree):
    cfg = _coupled_monoclinic_cfg(degree, observable="particle_velocity", sensor_y=-0.0005)
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)
    assert ops.S_pvel_x is not None and ops.S_pvel_y is not None

    # Exact polynomial pressure impulse Z(x, y) in water_bot (rho=1000): v = -(1/rho) grad(Z)
    xx, yy = np.meshgrid(ops.x_coords, ops.y_fluid)
    if degree == 1:
        z_full = (2.3 * xx - 1.7 * yy + 0.5).ravel()
        vx_exp = np.full(len(model.sensor_x), -2.3 / 1000.0)
        vy_exp = np.full(len(model.sensor_x), +1.7 / 1000.0)
    else:
        z_full = (1.5 * xx**2 - 2.1 * yy**2 + 0.8 * xx * yy).ravel()
        sx, sy = model.sensor_x, model.sensor_y
        vx_exp = -(3.0 * sx + 0.8 * sy) / 1000.0
        vy_exp = -(-4.2 * sy + 0.8 * sx) / 1000.0

    # Zero out constrained left boundary; sensors lie well inside x > 0 so unaffected
    z_free = z_full[ops.free_p_idx]
    np.testing.assert_allclose(ops.S_pvel_x @ z_free, vx_exp, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(ops.S_pvel_y @ z_free, vy_exp, rtol=1e-12, atol=1e-14)

    # Pressure sensor check
    cfg_p = _coupled_monoclinic_cfg(degree, observable="pressure", sensor_y=-0.0005)
    ops_p = assemble_sparse_operators(build_matrix_free_model(cfg_p))
    assert ops_p.S_pres is not None
    if degree == 1:
        p_exp = 2.3 * model.sensor_x - 1.7 * model.sensor_y + 0.5
    else:
        p_exp = (
            1.5 * model.sensor_x**2
            - 2.1 * model.sensor_y**2
            + 0.8 * model.sensor_x * model.sensor_y
        )
    np.testing.assert_allclose(ops_p.S_pres @ z_free, p_exp, rtol=1e-12, atol=1e-14)


def test_sparse_dirichlet_lifting_operators_consistent_and_lumped():
    cfg = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "device": "cpu", "CFL": 0.7, "duration": 2e-6},
            "geometry": {"sensing_length": 0.01, "absorb_length": 0.002},
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "water",
                    "thickness": 0.002,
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
            },
            "excitation": {
                "source_kind": "acoustic_pressure",
                "source_boundary": "top",
                "source_amplitude": 1e3,
                "f_center": 4e5,
                "source_x": 0.005,
            },
            "mesh": {"nx": 10, "ny_per_region": [3], "degree": 2, "max_frequency": 8e5},
            "sensors": {
                "observable": "pressure",
                "sensor_y": 0.002,
                "n_sensors": 4,
                "sensor_offset": 0.001,
                "sensor_pitch": 0.001,
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    ops = assemble_sparse_operators(build_matrix_free_model(cfg))
    assert ops.pres_vec is not None
    assert ops.F_p0_vec is not None
    assert ops.F_p_ddp_vec is not None
    assert ops.F_p_dp_vec is not None
    # Verify exact matrix-vector identities: F_p0 = -K_{p,fD} p_D, F_p_ddp = M_{p,fD} p_D, F_p_dp = D_{p,fD} p_D
    np.testing.assert_allclose(
        ops.F_p0_vec, -(ops.K_p_full @ ops.pres_vec)[ops.free_p_idx], rtol=1e-13, atol=1e-15
    )
    np.testing.assert_allclose(
        ops.F_p_ddp_vec, (ops.M_p_full @ ops.pres_vec)[ops.free_p_idx], rtol=1e-13, atol=1e-24
    )
    np.testing.assert_allclose(
        ops.F_p_dp_vec, (ops.D_p_full @ ops.pres_vec)[ops.free_p_idx], rtol=1e-13, atol=1e-20
    )
    # Sensors on the driven top boundary have unit-amplitude prescribed offset > 0
    assert ops.sens_pres_val is not None and np.max(np.abs(ops.sens_pres_val)) > 0.0


@pytest.mark.parametrize("degree", [1, 2])
def test_sparse_csr_vs_matrix_free_trajectory_parity_cpu_and_cuda(degree):
    cfg = _coupled_monoclinic_cfg(degree, observable="pressure", sensor_y=-0.0005)
    model = build_matrix_free_model(cfg)
    res_csr = solve_explicit_csr(model, device=CPU_DEVICE, quiet=True)
    res_mf_cpu = solve_matrix_free(model, device=CPU_DEVICE, quiet=True)
    p_csr = res_csr.histories["sensor_data_pressure"]
    p_cpu = res_mf_cpu.histories["sensor_data_pressure"]
    rel_cpu = float(np.linalg.norm(p_cpu - p_csr) / np.linalg.norm(p_csr))
    assert rel_cpu < 1e-13

    if is_cupy_available():
        dev = select_device("cuda")
        res_mf_gpu = solve_matrix_free(model, device=dev, quiet=True)
        p_gpu = res_mf_gpu.histories["sensor_data_pressure"]
        rel_gpu = float(np.linalg.norm(p_gpu - p_csr) / np.linalg.norm(p_csr))
        assert rel_gpu < 1e-13


def test_operator_bound_edge_cases():
    import scipy.sparse as sp

    empty = sp.csr_matrix((0, 0), dtype=np.float64)
    assert operator_bound(empty, np.empty(0)) == 0.0
    zero = sp.csr_matrix((4, 4), dtype=np.float64)
    assert operator_bound(zero, np.ones(4)) == 0.0
    with pytest.raises(ValueError, match="positive"):
        operator_bound(sp.eye(3, format="csr"), np.array([1.0, 0.0, 1.0]))


def test_fluid_mass_and_stiffness_do_not_alias_csr_arrays_on_square_q2():
    """Exact zero-cancellation in K_p on square Q2 cells must never corrupt M_p indices."""
    cfg = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "device": "cpu", "CFL": 0.7, "duration": 1e-4},
            "geometry": {"sensing_length": 1.0, "absorb_length": 0.0},
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "water",
                    "thickness": 1.0,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            },
            "excitation": {
                "source_kind": "acoustic_normal_acceleration",
                "source_amplitude": 0.0,
                "source_boundary": "top",
                "f_center": 300.0,
                "source_x": 0.5,
                "excitation_width": 0.1,
            },
            "mesh": {"nx": 12, "ny_per_region": [12], "degree": 2, "max_frequency": 600.0},
            "sensors": {
                "observable": "pressure",
                "n_sensors": 2,
                "sensor_offset": 0.2,
                "sensor_pitch": 0.2,
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    ops = assemble_sparse_operators(build_matrix_free_model(cfg))
    assert ops.M_p.indices is not ops.K_p.indices
    assert ops.M_p.indptr is not ops.K_p.indptr
    assert float(abs(ops.M_p - ops.M_p.T).max()) == 0.0
    assert float(abs(ops.K_p - ops.K_p.T).max()) == 0.0
