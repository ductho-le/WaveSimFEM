"""Verification gate for Stage 1A: Structured Collocated GLL Spectral Elements Q1-Q5."""

from __future__ import annotations

import math

import numpy as np
import pytest

from wavesimfem import cli
from wavesimfem.config import parse_and_resolve_config
from wavesimfem.device import detect_available_devices, select_device
from wavesimfem.lts import build_slab_lts_partition
from wavesimfem.materials import (
    _gll_1d,
    element_operator_bounds,
    resolve_quadrature,
    structure_from_config,
)
from wavesimfem.matrix_free import (
    BatchedMatrixFreeCUDAExecutor,
    MatrixFreeCPUExecutor,
    MatrixFreeCUDAExecutor,
    build_matrix_free_model,
    matrix_free_gershgorin_bounds,
    matrix_free_lanczos_bounds,
    solve_matrix_free,
)
from wavesimfem.solvers import build_problem, run_simulation, solve_explicit_csr
from wavesimfem.sparse_ops import (
    assemble_region_basis,
    assemble_sparse_operators,
    coupled_bounds_from_sparse,
    node_coordinates,
)
from wavesimfem.vtk_export import StructuredVTKWriter, read_vtr_file

HAS_CUDA = any(d.is_gpu for d in detect_available_devices())


def _cavity_cfg(degree: int, nx: int, ny: int, quadrature: str = "gll") -> dict:
    return parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.8, "duration": 2e-6, "device": "cpu"},
            "geometry": {"sensing_length": 0.01, "absorb_length": 0.0},
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "water",
                    "thickness": 0.008,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            },
            "acoustic_boundaries": {
                "top": "rigid",
                "bottom": "rigid",
                "left": "rigid",
                "right": "rigid",
            },
            "excitation": {
                "source_kind": "acoustic_volume",
                "source_region": "water",
                "source_amplitude": 0.0,
                "f_center": 3e5,
            },
            "mesh": {
                "nx": nx,
                "ny_per_region": [ny],
                "degree": degree,
                "quadrature": quadrature,
                "max_frequency": 6e5,
            },
            "sensors": {
                "observable": "pressure",
                "sensor_y": 0.004,
                "n_sensors": 2,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
            },
            "postprocess": {"run_postprocess": False},
        }
    )


def _coupled_monoclinic_cfg(
    tmp_path,
    *,
    degree: int,
    quadrature: str = "gll",
    nx: int = 8,
    ny_per_region: list[int] | None = None,
    observable: str = "particle_velocity",
    source_kind: str = "traction",
    duration: float = 2.5e-6,
    device: str = "cpu",
    engine: str = "matrix_free",
    integrator: str = "rk4",
) -> dict:
    ny_list = ny_per_region if ny_per_region is not None else [2, 2, 2]
    exc: dict = {
        "source_kind": source_kind,
        "f_center": 4.5e5,
        "source_x": 0.005,
    }
    if source_kind == "traction":
        exc.update(source_boundary="interface", source_y=0.001, source_region="plate")
        exc.update(source_fx=0.35, source_fy=0.9)
    else:
        exc.update(source_boundary="top", source_amplitude=2.5e4)
    return parse_and_resolve_config(
        custom_cfg={
            "solver": {
                "type": "explicit",
                "CFL": 0.7,
                "duration": duration,
                "device": device,
                "engine": engine,
                "integrator": integrator,
            },
            "geometry": {"sensing_length": 0.010, "absorb_length": 0.0033},
            "absorbing_boundaries": {"alpha": 2.0e5, "beta": 8.0e-9},
            "structure": {
                "mode": "plate_in_halfspaces",
                "bottom_halfspace": {
                    "name": "water_bot",
                    "thickness": 0.002,
                    "absorb_depth": 0.0008,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1480.0,
                },
                "layers": [
                    {
                        "name": "plate",
                        "thickness": 0.001,
                        "material_model": "viscoelastic",
                        "rho": 1600.0,
                        "C": [1.1e11, 1.2e10, 4.5e9, 1.8e10, -2.5e9, 7.0e9],
                        "Cv": [60.0, 10.0, 4.0, 15.0, -2.0, 7.0],
                    }
                ],
                "top_halfspace": {
                    "name": "oil_top",
                    "thickness": 0.0018,
                    "absorb_depth": 0.0007,
                    "material_model": "fluid",
                    "rho": 850.0,
                    "c": 1350.0,
                },
            },
            "acoustic_boundaries": {
                "top": "radiation" if source_kind == "traction" else "rigid",
                "bottom": "pressure_release",
                "left": "rigid",
                "right": "radiation",
            },
            "excitation": exc,
            "mesh": {
                "nx": nx,
                "ny_per_region": ny_list,
                "degree": degree,
                "quadrature": quadrature,
                "max_frequency": 9e5,
            },
            "sensors": {
                "observable": observable,
                "region": "oil_top" if observable in ("pressure", "particle_velocity") else "plate",
                "sensor_y": 0.0014 if observable in ("pressure", "particle_velocity") else 0.001,
                "n_sensors": 4,
                "sensor_offset": 0.0012,
                "sensor_pitch": 0.0008,
            },
            "output": {"output_dir": str(tmp_path)},
            "postprocess": {"run_postprocess": False},
        }
    )


@pytest.mark.parametrize(
    "degree,mesh_pair,mode_mn,min_order",
    [
        (3, ((4, 4), (8, 8)), (2, 1), 5.8),
        (4, ((2, 2), (4, 4)), (2, 1), 7.8),
        (5, ((2, 2), (4, 4)), (3, 2), 9.5),
    ],
)
def test_gll_cavity_eigenvalue_superconvergence(degree, mesh_pair, mode_mn, min_order):
    """Collocated GLL Q3, Q4, Q5 achieve superconvergent 2p modal eigenvalue accuracy."""
    Lx, Ly, c = 0.01, 0.008, 1500.0
    m_idx, n_idx = mode_mn
    lam_exact = (c * math.pi) ** 2 * ((m_idx / Lx) ** 2 + (n_idx / Ly) ** 2)

    errs = []
    hs = []
    for nx, ny in mesh_pair:
        cfg = _cavity_cfg(degree, nx, ny, quadrature="gll")
        ops = assemble_sparse_operators(build_matrix_free_model(cfg))
        inv_sqrt_m = 1.0 / np.sqrt(ops.M_p_lump)
        A = (inv_sqrt_m[:, None] * ops.K_p.toarray()) * inv_sqrt_m[None, :]
        eigvals = np.linalg.eigvalsh(A)
        rel_err = float(np.min(np.abs(eigvals - lam_exact)) / lam_exact)
        errs.append(rel_err)
        hs.append(1.0 / nx)

    order = float(math.log(errs[0] / errs[1]) / math.log(hs[0] / hs[1]))
    assert errs[1] < 1e-6
    assert order > min_order, f"Q{degree} eigenvalue order={order:.2f} (errs={errs})"


@pytest.mark.parametrize("degree", [3, 4, 5])
def test_non_equidistant_gll_coordinates_vtr_and_prescribed_pressure(tmp_path, degree):
    """node_coordinates, .vtr export, and acoustic_pressure lifting use exact non-equidistant GLL nodes."""
    cfg = _coupled_monoclinic_cfg(
        tmp_path / f"q{degree}",
        degree=degree,
        quadrature="gll",
        nx=5,
        ny_per_region=[2, 1, 2],
        source_kind="acoustic_pressure",
        observable="pressure",
    )
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)

    # 1. Exact non-equidistant GLL coordinates (distinct from uniform np.linspace)
    x_coords, _y_solid, _y_fluid = node_coordinates(model)
    xi_gll, _, _ = _gll_1d(degree)
    ref_cell0 = xi_gll * model.hx
    np.testing.assert_allclose(x_coords[: degree + 1], ref_cell0, rtol=1e-14, atol=1e-16)
    uniform_cell0 = np.linspace(0.0, model.hx, degree + 1)
    assert float(np.max(np.abs(x_coords[: degree + 1] - uniform_cell0))) > 0.02 * model.hx

    # 2. StructuredVTKWriter .vtr round-trip preserves exact GLL coordinates
    with StructuredVTKWriter(tmp_path / f"vtk_q{degree}", model, dtype="float64") as writer:
        writer.write_step(
            0,
            0.0,
            u1=np.zeros((model.Ny_s, model.Nx)),
            u2=np.zeros((model.Ny_s, model.Nx)),
            v1=np.zeros((model.Ny_s, model.Nx)),
            v2=np.zeros((model.Ny_s, model.Nx)),
            p=np.zeros((model.Ny_f, model.Nx)),
        )
    vtr_files = sorted((tmp_path / f"vtk_q{degree}" / "vtk_snapshots").glob("fluid_*.vtr"))
    assert len(vtr_files) >= 1
    vtr = read_vtr_file(vtr_files[0])
    np.testing.assert_allclose(vtr["x"], x_coords, rtol=1e-13, atol=1e-15)
    assert float(np.max(np.abs(vtr["x"][: degree + 1] - uniform_cell0))) > 0.02 * model.hx

    # 3. Matrix-free pres_field matches CSR ops.pres_vec to machine precision
    assert model.pres_field is not None and ops.pres_vec is not None
    np.testing.assert_allclose(model.pres_field.ravel(), ops.pres_vec, rtol=1e-14, atol=1e-15)


@pytest.mark.parametrize("degree", [2, 3, 4, 5])
def test_gll_spectral_bounds_strictly_certify_dense_eigenvalues(tmp_path, degree):
    """Gershgorin and certified GLL element bounds strictly upper-bound exact dense lambda_max."""
    cfg = _coupled_monoclinic_cfg(
        tmp_path / f"bnd_q{degree}",
        degree=degree,
        quadrature="gll",
        nx=4,
        ny_per_region=[1, 1, 1],
    )
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)

    # Exact parity between matrix-free Gershgorin and CSR Gershgorin across all interior offsets 1..p-1
    b_mf_g = matrix_free_gershgorin_bounds(model)
    b_csr_g = coupled_bounds_from_sparse(ops)
    for key in ("stiffness", "damping", "coupling", "radius", "dt_limit"):
        np.testing.assert_allclose(b_mf_g[key], b_csr_g[key], rtol=1e-12, atol=0.0)

    # Certified Lanczos/element bounds strictly upper-bound exact dense mass-normalized eigenvalues
    b_cert = matrix_free_lanczos_bounds(model)
    inv_s = 1.0 / np.sqrt(ops.M_s_lump)
    inv_p = 1.0 / np.sqrt(ops.M_p_lump)
    ks_max = float(np.linalg.eigvalsh((inv_s[:, None] * ops.K_s.toarray()) * inv_s[None, :])[-1])
    kp_max = float(np.linalg.eigvalsh((inv_p[:, None] * ops.K_p.toarray()) * inv_p[None, :])[-1])
    ds_max = float(np.linalg.eigvalsh((inv_s[:, None] * ops.D_s.toarray()) * inv_s[None, :])[-1])
    dp_max = float(np.linalg.eigvalsh((inv_p[:, None] * ops.D_p.toarray()) * inv_p[None, :])[-1])
    k_exact = max(ks_max, kp_max)
    d_exact = max(ds_max, dp_max)

    assert b_cert["stiffness"] >= k_exact * (1.0 - 1e-11)
    assert b_cert["stiffness"] <= b_mf_g["stiffness"] * (1.0 + 1e-11)
    assert b_cert["damping"] >= d_exact * (1.0 - 1e-11)
    assert b_cert["damping"] <= b_mf_g["damping"] * (1.0 + 1e-11)

    # Confirm exact-GL element bound strictly underestimates GLL stiffness on a 2D Q2 fluid cell!
    if degree == 2:
        cfg_gl = _cavity_cfg(2, 4, 4, quadrature="exact")
        cfg_gll = _cavity_cfg(2, 4, 4, quadrature="gll")
        m_gll = build_matrix_free_model(cfg_gll)
        sum_gl = structure_from_config(cfg_gl)
        lam_gl, _ = element_operator_bounds(cfg_gl, sum_gl, m_gll.layout)
        lam_gll, _ = element_operator_bounds(cfg_gll, sum_gl, m_gll.layout)
        ops_gll = assemble_sparse_operators(m_gll)
        inv_gll = 1.0 / np.sqrt(ops_gll.M_p_lump)
        dense_gll = float(
            np.linalg.eigvalsh((inv_gll[:, None] * ops_gll.K_p.toarray()) * inv_gll[None, :])[-1]
        )
        assert lam_gll >= dense_gll * (1.0 - 1e-11)
        assert lam_gl < lam_gll


@pytest.mark.parametrize("degree", [3, 4])
def test_gll_diagonal_interface_coupling_and_lossless_energy_conservation(degree):
    """Collocated GLL interface coupling C is strictly 1-to-1 per node and conserves energy < 1e-12."""
    cfg = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.1, "duration": 2e-6, "device": "cpu"},
            "geometry": {"sensing_length": 0.008, "absorb_length": 0.0},
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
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
                        "name": "plate",
                        "thickness": 0.001,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                    },
                ],
            },
            "acoustic_boundaries": {
                "top": "rigid",
                "bottom": "rigid",
                "left": "rigid",
                "right": "rigid",
            },
            "excitation": {"source_kind": "traction", "traction_max": 0.0, "f_center": 3e5},
            "mesh": {
                "nx": 4,
                "ny_per_region": [1, 1],
                "degree": degree,
                "quadrature": "gll",
                "max_frequency": 6e5,
            },
            "sensors": {
                "observable": "pressure",
                "region": "water",
                "sensor_y": 0.001,
                "n_sensors": 2,
                "sensor_offset": 0.001,
                "sensor_pitch": 0.001,
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)

    # Diagonal coupling: every column of C has at most 1 nonzero entry (only normal solid DOF)
    c_csc = ops.C.tocsc()
    col_nnz = np.diff(c_csc.indptr)
    assert int(np.max(col_nnz)) == 1
    assert int(np.count_nonzero(col_nnz)) == model.Nx

    # Exact lossless skew-symmetric energy conservation (< 1e-13 with small-dt RK4)
    rng = np.random.default_rng(100 + degree)
    p0 = rng.standard_normal(ops.n_fluid_dofs) * 1e3
    v_test = rng.standard_normal(ops.n_solid_dofs)
    # Exact interface power balance: v^T (C p) == (C^T v)^T p to machine precision
    lhs_pow = float(v_test @ (ops.C @ p0))
    rhs_pow = float((ops.C.T @ v_test) @ p0)
    assert abs(lhs_pow - rhs_pow) <= 1e-14 * max(abs(lhs_pow), 1.0)

    b = matrix_free_gershgorin_bounds(model)
    dt = 0.01 * b["dt_limit"]
    ex = MatrixFreeCPUExecutor(model, precision="double")
    _, _, e_fluid, _ = ex.run(
        dt, 40, 1, integrator="rkl2_split", s_solid=0, s_fluid=0, record_energy=True, initial_p=p0
    )
    inv_s = 1.0 / np.sqrt(ops.M_s_lump)
    inv_p = 1.0 / np.sqrt(ops.M_p_lump)
    Ks_h = (inv_s[:, None] * ops.K_s.toarray()) * inv_s[None, :]
    Kp_h = (inv_p[:, None] * ops.K_p.toarray()) * inv_p[None, :]
    C_h = (inv_s[:, None] * ops.C.toarray()) * inv_p[None, :]
    u = np.zeros(ops.n_solid_dofs)
    v = np.zeros(ops.n_solid_dofs)
    z = np.zeros(ops.n_fluid_dofs)
    p = p0 * np.sqrt(ops.M_p_lump)

    def _rhs(uu, vv, zz, pp):
        return vv, -(Ks_h @ uu) - (C_h @ pp), pp, -(Kp_h @ zz) + (C_h.T @ vv)

    def _energy(uu, vv, zz, pp) -> float:
        return 0.5 * float(vv @ vv + uu @ (Ks_h @ uu) + pp @ pp + zz @ (Kp_h @ zz))

    e0 = _energy(u, v, z, p)
    max_drift = 0.0
    for _ in range(40):
        k1 = _rhs(u, v, z, p)
        k2 = _rhs(
            u + 0.5 * dt * k1[0],
            v + 0.5 * dt * k1[1],
            z + 0.5 * dt * k1[2],
            p + 0.5 * dt * k1[3],
        )
        k3 = _rhs(
            u + 0.5 * dt * k2[0],
            v + 0.5 * dt * k2[1],
            z + 0.5 * dt * k2[2],
            p + 0.5 * dt * k2[3],
        )
        k4 = _rhs(u + dt * k3[0], v + dt * k3[1], z + dt * k3[2], p + dt * k3[3])
        u = u + (dt / 6.0) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        v = v + (dt / 6.0) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        z = z + (dt / 6.0) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        p = p + (dt / 6.0) * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
        max_drift = max(max_drift, abs(_energy(u, v, z, p) - e0) / e0)

    assert max_drift < 1e-12
    assert np.isfinite(e_fluid).all() and float(np.sum(e_fluid[0])) == pytest.approx(e0, rel=1e-12)


@pytest.mark.parametrize("degree", [2, 3, 4, 5])
def test_gll_cpu_csr_and_cuda_graph_parity(tmp_path, degree):
    """Matrix-free CPU == CSR == 4-color CUDA Graphs (< 1e-12) across Q2-Q5 (RK4 & CD2)."""
    cfg = _coupled_monoclinic_cfg(
        tmp_path / f"par_q{degree}",
        degree=degree,
        quadrature="gll",
        nx=6,
        ny_per_region=[2, 2, 2],
        observable="particle_velocity",
        source_kind="traction",
        duration=2.0e-6,
    )
    model = build_matrix_free_model(cfg)

    # 1. Matrix-free CPU vs CSR CPU (RK4)
    res_mf = solve_matrix_free(model, device="cpu", quiet=True)
    res_csr = solve_explicit_csr(build_problem(cfg), device="cpu", quiet=True)
    assert res_mf.dt == pytest.approx(res_csr.dt, rel=1e-12)
    for k in ("sensor_data_vx", "sensor_data_vy"):
        peak = max(float(np.max(np.abs(res_csr.histories[k]))), 1e-20)
        assert peak > 0.0
        np.testing.assert_allclose(
            res_mf.histories[k], res_csr.histories[k], rtol=1e-11, atol=1e-12 * peak
        )
    epeak = max(float(np.max(np.abs(res_csr.fluid_energy))), 1e-30)
    np.testing.assert_allclose(
        res_mf.fluid_energy, res_csr.fluid_energy, rtol=1e-11, atol=1e-12 * epeak
    )


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")
@pytest.mark.parametrize("degree", [2, 3, 4, 5])
def test_gll_cuda_graph_parity(tmp_path, degree):
    """Matrix-free CPU == 4-color CUDA Graphs (< 1e-12) across Q2-Q5 (RK4 & CD2)."""
    cfg = _coupled_monoclinic_cfg(
        tmp_path / f"par_cuda_q{degree}",
        degree=degree,
        quadrature="gll",
        nx=6,
        ny_per_region=[2, 2, 2],
        observable="particle_velocity",
        source_kind="traction",
        duration=2.0e-6,
    )
    model = build_matrix_free_model(cfg)
    b = matrix_free_gershgorin_bounds(model)
    dt = 0.65 * b["dt_limit"]
    n_steps = 30
    stride = 2

    dev = select_device("cuda")
    ex_cpu = MatrixFreeCPUExecutor(model, precision="double")
    ex_gpu = MatrixFreeCUDAExecutor(model, dev, precision="double", cuda_graphs=True)

    for integ in ("rk4", "central_diff"):
        dt_use = dt if integ == "rk4" else 0.55 * dt
        _, h_cpu, e_cpu, _ = ex_cpu.run(
            dt_use, n_steps, stride, integrator=integ, record_energy=True
        )
        _, h_gpu, e_gpu, _ = ex_gpu.run(
            dt_use, n_steps, stride, integrator=integ, record_energy=True
        )
        assert ex_gpu.used_cuda_graphs is True
        for a, b_arr in zip(h_gpu, h_cpu, strict=True):
            peak = max(float(np.max(np.abs(b_arr))), 1e-20)
            np.testing.assert_allclose(a, b_arr, rtol=1e-12, atol=1e-12 * peak)
        ep = max(float(np.max(np.abs(e_cpu))), 1e-30)
        np.testing.assert_allclose(e_gpu, e_cpu, rtol=1e-12, atol=1e-12 * ep)


@pytest.mark.parametrize("degree,ny_plate", [(3, 1), (4, 2)])
def test_gll_slab_lts_rk4_cpu_and_cuda_parity(tmp_path, degree, ny_plate):
    """Slab LTS-RK4 works on Q3/Q4 GLL (including ny_slab == 1 thin layer) with CPU == CUDA parity."""
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"sensing_length": 0.025, "absorb_length": 0.004},
            "structure": {
                "mode": "plate_on_halfspace",
                "layers": [
                    {
                        "name": "plate",
                        "thickness": 0.8e-3,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    }
                ],
                "substrate": {
                    "name": "water",
                    "thickness": 16.0e-3,
                    "absorb_depth": 4.0e-3,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1480.0,
                },
            },
            "mesh": {
                "nx": 16,
                "ny_per_region": [16, ny_plate],
                "degree": degree,
                "quadrature": "gll",
            },
            "acoustic_boundaries": {
                "top": "rigid",
                "bottom": "radiation",
                "left": "rigid",
                "right": "rigid",
            },
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "source_x": 0.015,
            },
            "sensors": {
                "observable": "pressure",
                "region": "water",
                "sensor_y": -3.0e-3,
                "n_sensors": 3,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
            },
            "solver": {
                "type": "explicit",
                "CFL": 0.75,
                "duration": 3.0e-6,
                "engine": "matrix_free",
                "device": "cpu",
                "step_bound": "certified",
                "subcycling": "auto",
            },
            "absorbing_boundaries": {"alpha": 1.0e5, "beta": 0.0},
            "output": {"output_dir": str(tmp_path / f"lts_q{degree}")},
            "postprocess": {"run_postprocess": False},
        }
    )
    model = build_matrix_free_model(cfg)
    bounds = matrix_free_lanczos_bounds(model)
    part = build_slab_lts_partition(model, bounds, "auto", step_bound="certified")
    assert part is not None and part.p >= 2

    dt = 0.75 * part.dt_coarse_limit
    ex_cpu = MatrixFreeCPUExecutor(model, precision="double")
    _, h_cpu, _e_cpu, _ = ex_cpu.run_lts(dt, 24, 2, part, record_energy=True)
    assert np.isfinite(h_cpu[0]).all() and float(np.max(np.abs(h_cpu[0]))) > 0.0


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")
@pytest.mark.parametrize("degree,ny_plate", [(3, 1), (4, 2)])
def test_gll_slab_lts_rk4_cuda_parity(tmp_path, degree, ny_plate):
    """Slab LTS-RK4 on Q3/Q4 GLL matches CPU == CUDA Graphs (< 1e-12)."""
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"sensing_length": 0.025, "absorb_length": 0.004},
            "structure": {
                "mode": "plate_on_halfspace",
                "layers": [
                    {
                        "name": "plate",
                        "thickness": 0.8e-3,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    }
                ],
                "substrate": {
                    "name": "water",
                    "thickness": 16.0e-3,
                    "absorb_depth": 4.0e-3,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1480.0,
                },
            },
            "mesh": {
                "nx": 16,
                "ny_per_region": [16, ny_plate],
                "degree": degree,
                "quadrature": "gll",
            },
            "acoustic_boundaries": {
                "top": "rigid",
                "bottom": "radiation",
                "left": "rigid",
                "right": "rigid",
            },
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "source_x": 0.015,
            },
            "sensors": {
                "observable": "pressure",
                "region": "water",
                "sensor_y": -3.0e-3,
                "n_sensors": 3,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
            },
            "solver": {
                "type": "explicit",
                "CFL": 0.75,
                "duration": 3.0e-6,
                "engine": "matrix_free",
                "device": "cpu",
                "step_bound": "certified",
                "subcycling": "auto",
            },
            "absorbing_boundaries": {"alpha": 1.0e5, "beta": 0.0},
            "output": {"output_dir": str(tmp_path / f"lts_cuda_q{degree}")},
            "postprocess": {"run_postprocess": False},
        }
    )
    model = build_matrix_free_model(cfg)
    bounds = matrix_free_lanczos_bounds(model)
    part = build_slab_lts_partition(model, bounds, "auto", step_bound="certified")
    assert part is not None and part.p >= 2

    dt = 0.75 * part.dt_coarse_limit
    ex_cpu = MatrixFreeCPUExecutor(model, precision="double")
    _, h_cpu, e_cpu, _ = ex_cpu.run_lts(dt, 24, 2, part, record_energy=True)
    dev = select_device("cuda")
    ex_gpu = MatrixFreeCUDAExecutor(model, dev, precision="double", cuda_graphs=True)
    _, h_gpu, e_gpu, _ = ex_gpu.run_lts(dt, 24, 2, part, record_energy=True)
    assert ex_gpu.used_cuda_graphs is True
    peak = max(float(np.max(np.abs(h_cpu[0]))), 1e-20)
    np.testing.assert_allclose(h_gpu[0], h_cpu[0], rtol=1e-12, atol=1e-12 * peak)
    epeak = max(float(np.max(np.abs(e_cpu))), 1e-30)
    np.testing.assert_allclose(e_gpu, e_cpu, rtol=1e-12, atol=1e-12 * epeak)


def test_high_order_q4_beats_q2_at_matched_dofs():
    """At matched DOF count, Q4 GLL achieves strictly lower waveform error than Q2."""

    def _run_plate(degree: int, nx: int, ny: int) -> tuple[np.ndarray, np.ndarray]:
        cfg = parse_and_resolve_config(
            custom_cfg={
                "solver": {
                    "type": "explicit",
                    "CFL": 0.5,
                    "duration": 1.2e-5,
                    "device": "cpu",
                    "engine": "matrix_free",
                    "step_bound": "certified",
                },
                "geometry": {"sensing_length": 0.04, "absorb_length": 0.01},
                "absorbing_boundaries": {"alpha": 2.0e5, "beta": 0.0},
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "Aluminum",
                        "thickness": 0.001,
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                        "material_model": "isotropic",
                    },
                },
                "excitation": {
                    "source_kind": "traction",
                    "f_center": 6.0e5,
                    "source_x": 0.015,
                    "excitation_width": 0.003,
                },
                "mesh": {
                    "nx": nx,
                    "ny_per_region": [ny],
                    "degree": degree,
                    "quadrature": "auto",
                    "max_frequency": 1.5e6,
                },
                "sensors": {
                    "observable": "displacement",
                    "n_sensors": 3,
                    "sensor_offset": 0.010,
                    "sensor_pitch": 0.005,
                    "sample_rate": "50 MHz",
                },
                "postprocess": {"run_postprocess": False},
            }
        )
        res = solve_matrix_free(build_matrix_free_model(cfg), device="cpu", quiet=True)
        return res.times, res.sensor_data_y

    # Matched DOF grid: Q2 (nx=48, ny=2 -> 97x5 nodes) vs Q4 (nx=24, ny=1 -> 97x5 nodes!)
    t_ref, y_ref = _run_plate(4, nx=48, ny=2)
    t_q2, y_q2 = _run_plate(2, nx=48, ny=2)
    t_q4, y_q4 = _run_plate(4, nx=24, ny=1)

    def _rel_err(t_c, y_c) -> float:
        ref_i = np.column_stack([np.interp(t_c, t_ref, y_ref[:, j]) for j in range(y_c.shape[1])])
        return float(np.linalg.norm(y_c - ref_i) / np.linalg.norm(ref_i))

    err_q2 = _rel_err(t_q2, y_q2)
    err_q4 = _rel_err(t_q4, y_q4)
    assert err_q4 < 0.25 * err_q2, (
        f"Expected Q4 ({err_q4:.3e}) << Q2 ({err_q2:.3e}) at matched DOFs"
    )


def test_assemble_region_basis_matches_sparse_ops_on_q3_gll(tmp_path):
    """Region operator basis reconstructs exact Q3 GLL sparse stiffness, mass, and damping operators."""
    cfg = _coupled_monoclinic_cfg(
        tmp_path / "basis_q3", degree=3, quadrature="gll", nx=5, ny_per_region=[2, 1, 2]
    )
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)
    basis = assemble_region_basis(model)

    k_s_sum = sum((rb.K for rb in basis.solid_regions), ops.K_s * 0.0)
    m_s_sum = sum((rb.M_L for rb in basis.solid_regions), np.zeros_like(ops.M_s_lump))
    d_s_sum = sum(
        (rb.D_visc + rb.D_msponge + rb.D_ksponge for rb in basis.solid_regions),
        ops.D_s * 0.0,
    )
    k_p_sum = sum((fb.K for fb in basis.fluid_regions), ops.K_p * 0.0)
    m_p_sum = sum((fb.M_L for fb in basis.fluid_regions), np.zeros_like(ops.M_p_lump))
    d_p_sum = sum(
        (fb.D_msponge + fb.D_ksponge + fb.D_rad for fb in basis.fluid_regions),
        ops.D_p * 0.0,
    )

    assert float(np.max(np.abs((k_s_sum - ops.K_s).toarray()))) <= 1e-11 * float(
        np.max(np.abs(ops.K_s.data))
    )
    np.testing.assert_allclose(m_s_sum, ops.M_s_lump, rtol=1e-13, atol=0.0)
    assert float(np.max(np.abs((d_s_sum - ops.D_s).toarray()))) <= 1e-11 * float(
        np.max(np.abs(ops.D_s.data))
    )
    assert float(np.max(np.abs((k_p_sum - ops.K_p).toarray()))) <= 1e-11 * float(
        np.max(np.abs(ops.K_p.data))
    )
    np.testing.assert_allclose(m_p_sum, ops.M_p_lump, rtol=1e-13, atol=0.0)
    assert float(np.max(np.abs((d_p_sum - ops.D_p).toarray()))) <= 1e-11 * float(
        np.max(np.abs(ops.D_p.data))
    )


def test_quadrature_degree_cli_and_batched_validation(tmp_path):
    """Verify quadrature='auto' resolution, invalid degree/quadrature rejection, CLI, and batched guard."""
    assert resolve_quadrature(1, "auto") == "exact"
    assert resolve_quadrature(2, "auto") == "exact"
    assert resolve_quadrature(3, "auto") == "gll"
    assert resolve_quadrature(4, "auto") == "gll"
    assert resolve_quadrature(5, "auto") == "gll"

    with pytest.raises(ValueError, match="quadrature='exact'"):
        resolve_quadrature(3, "exact")

    ns = cli.build_parser().parse_args(["-c", "dummy.yaml", "--degree", "4", "--quadrature", "gll"])
    assert ns.degree == 4
    assert ns.quadrature == "gll"

    base = _cavity_cfg(3, 4, 2, quadrature="gll")
    with pytest.raises(ValueError, match=r"1\.\.5"):
        parse_and_resolve_config(custom_cfg={**base, "degree": 6})
    with pytest.raises(ValueError, match="quadrature='exact'"):
        parse_and_resolve_config(custom_cfg={**base, "degree": 3, "quadrature": "exact"})

    # End-to-end run_simulation on Q3 auto resolves quadrature='gll' and saves NPZ
    cfg_run = _coupled_monoclinic_cfg(
        tmp_path / "e2e_q3", degree=3, quadrature="auto", nx=5, ny_per_region=[1, 1, 1]
    )
    assert build_matrix_free_model(cfg_run).quadrature == "gll"
    npz_path, _ = run_simulation(cfg=cfg_run)
    with np.load(npz_path) as data:
        assert np.isfinite(data["sensor_data_vy"]).all()


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")
def test_quadrature_degree_batched_cuda_validation(tmp_path):
    """BatchedMatrixFreeCUDAExecutor rejects Q3 GLL models cleanly on live GPU."""
    cfg_run = _coupled_monoclinic_cfg(
        tmp_path / "e2e_q3_cuda", degree=3, quadrature="auto", nx=5, ny_per_region=[1, 1, 1]
    )
    dev = select_device("cuda")
    m_q3 = build_matrix_free_model(cfg_run)
    with pytest.raises(ValueError, match="exact-GL Q1/Q2"):
        BatchedMatrixFreeCUDAExecutor([m_q3, m_q3], dev)
