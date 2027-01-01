"""Phase 2 3D unstructured Gmsh/CAD, Tet15, 3D crack, and generalized CSR V&V gates.

Covers V&V Gates:
  - V0.2: Tet15 closed-form basis, curved Tet10 invariance, Conical Gauss-Jacobi positivity
  - V0.3: Machine-verified 3D .vtu Gmsh -> VTK node bijection (tet4/10/15, hex8/27)
  - V1.3: Structured MF-3D == CSR-3D (Q1/Q2) + Unstructured 3D CSR CPU == CUDA Graph
          across Tet4/10/15, Hex8/27, RK4, RKL2-split, and 2-level LTS-RK4
  - V1.7: 3D lossless coupled energy conservation on curved sphere_in_fluid
  - V2.1: 3D cubic cavity eigenmode superconvergence (Tet15-CJT vs. Tet10-HRZ)
  - V2.6: 3D embedded penny-shaped delamination crack (Plugin(Crack) Dim=2)
  - 3D .msh round-trip, inspect_mesh, and 3D CAD (.step) import with region_volumes
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.constitutive_3d import isotropic_voigt_3d
from wavesimfem.device import CPU_DEVICE, detect_available_devices, select_device
from wavesimfem.matrix_free.model_3d import build_matrix_free_model_3d
from wavesimfem.matrix_free.runner import solve_matrix_free
from wavesimfem.meshing import (
    build_cad_mesh,
    build_irregular_cavity_3d_mesh,
    inspect_mesh,
    load_msh,
)
from wavesimfem.solvers import build_problem, run_simulation, solve_explicit_csr
from wavesimfem.unstructured_ops_3d import (
    _tet15_cjt_nodes_weights,
    assemble_unstructured_operators_3d,
    conical_gauss_jacobi_tet,
    enrich_tet10_to_tet15,
    eval_reference_basis_3d,
)
from wavesimfem.vtk_export import UnstructuredVTKWriter, read_vtu_file

try:
    import gmsh as _gmsh  # noqa: F401

    HAS_GMSH = True
except ImportError:
    HAS_GMSH = False

requires_gmsh = pytest.mark.skipif(
    not HAS_GMSH, reason="gmsh is required for 3D unstructured meshing tests"
)


def _require_cuda_device():
    if not any(d.is_gpu for d in detect_available_devices()):
        pytest.skip("CUDA GPU unavailable")
    return select_device("cuda", log_func=None)


def _rel_linf(a: np.ndarray, b: np.ndarray) -> float:
    denom = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1e-30)
    return float(np.max(np.abs(a - b)) / denom)


# ---------------------------------------------------------------------------
# Gate V0.2: Tet15 Basis, Curved Invariance & Conical Gauss-Jacobi Positivity
# ---------------------------------------------------------------------------
def test_v02_tet15_basis_curved_invariance_and_conical_quadrature() -> None:
    """Verify Tet15 Kronecker delta, curved Tet10 invariance, and Conical GJ rules."""
    xi_n, eta_n, zeta_n, w_cjt = _tet15_cjt_nodes_weights()
    N_nod, dxi, deta, dzeta = eval_reference_basis_3d("tet15", xi_n, eta_n, zeta_n)

    # 1. Exact Kronecker delta at all 15 nodes & partition of unity
    assert np.max(np.abs(N_nod - np.eye(15))) < 1e-14
    assert np.max(np.abs(np.sum(N_nod, axis=-1) - 1.0)) < 1e-14
    assert np.max(np.abs(np.sum(dxi, axis=-1))) < 1e-13
    assert np.max(np.abs(np.sum(deta, axis=-1))) < 1e-13
    assert np.max(np.abs(np.sum(dzeta, axis=-1))) < 1e-13

    # 2. CJT nodal weights strictly positive, sum to 1/6, exact on P3 polynomials
    assert np.all(w_cjt > 0.0)
    assert abs(float(np.sum(w_cjt)) - 1.0 / 6.0) < 1e-15
    for p, q, r in ((3, 0, 0), (2, 1, 0), (1, 1, 1), (0, 2, 1)):
        exact = (
            math.factorial(p)
            * math.factorial(q)
            * math.factorial(r)
            / math.factorial(p + q + r + 3)
        )
        approx = float(np.sum(w_cjt * (xi_n**p) * (eta_n**q) * (zeta_n**r)))
        assert abs(approx - exact) < 1e-14

    # 3. Curved Tet10 isoparametric mapping invariance: x_tet15(xi) == x_tet10(xi)
    rng = np.random.default_rng(42)
    ref10 = np.column_stack([xi_n[:10], eta_n[:10], zeta_n[:10]])
    # Apply smooth nonlinear quadratic deformation to the 10-node tet
    x10 = np.column_stack(
        [
            ref10[:, 0] + 0.12 * ref10[:, 1] * ref10[:, 2],
            ref10[:, 1] + 0.09 * ref10[:, 0] * ref10[:, 0],
            ref10[:, 2] - 0.08 * ref10[:, 0] * ref10[:, 1],
        ]
    )
    # Build enriched 15-node coordinates using the exact curved formula
    faces_opp = ((1, 2, 3, 5, 8, 9), (0, 3, 2, 7, 8, 6), (0, 1, 3, 4, 9, 7), (0, 2, 1, 6, 5, 4))
    f_pts = np.array(
        [
            (-1.0 / 9.0) * (x10[v0] + x10[v1] + x10[v2])
            + (4.0 / 9.0) * (x10[e0] + x10[e1] + x10[e2])
            for v0, v1, v2, e0, e1, e2 in faces_opp
        ]
    )
    c_pt = (-0.125) * np.sum(x10[:4], axis=0) + 0.25 * np.sum(x10[4:10], axis=0)
    x15 = np.vstack([x10, f_pts, c_pt[None, :]])

    # Compare at 32 random interior points
    u = rng.dirichlet([1.0, 1.0, 1.0, 1.0], size=32)
    N10, d10x, d10y, d10z = eval_reference_basis_3d("tet10", u[:, 1], u[:, 2], u[:, 3])
    N15, d15x, d15y, d15z = eval_reference_basis_3d("tet15", u[:, 1], u[:, 2], u[:, 3])
    assert np.max(np.abs(N15 @ x15 - N10 @ x10)) < 1e-15
    assert np.max(np.abs(d15x @ x15 - d10x @ x10)) < 1e-14
    assert np.max(np.abs(d15y @ x15 - d10y @ x10)) < 1e-14
    assert np.max(np.abs(d15z @ x15 - d10z @ x10)) < 1e-14

    # 4. Conical Gauss-Jacobi rules: strictly positive, exact on P5 / P7 / b_c^2 (P8)
    for n, deg_exact in ((3, 5), (4, 7), (5, 9)):
        qx, _qy, _qz, qw = conical_gauss_jacobi_tet(n)
        assert len(qw) == n**3
        assert np.all(qw > 0.0)
        assert abs(float(np.sum(qw)) - 1.0 / 6.0) < 1e-15
        exact = math.factorial(deg_exact) / math.factorial(deg_exact + 3)
        assert abs(float(np.sum(qw * (qx**deg_exact))) - exact) < 1e-14

    # Exact integral of b_c^2 = (256 l0 l1 l2 l3)^2 on unit tet:
    # 256^2 * (2!^4 / 11!) = 65536 * 16 / 39916800 = 16384 / 623700
    qx5, qy5, qz5, qw5 = conical_gauss_jacobi_tet(5)
    l0 = 1.0 - qx5 - qy5 - qz5
    bc2 = (256.0 * l0 * qx5 * qy5 * qz5) ** 2
    exact_bc2 = (256.0**2) * (math.factorial(2) ** 4) / math.factorial(11)
    assert abs(float(np.sum(qw5 * bc2)) - exact_bc2) < 1e-14


# ---------------------------------------------------------------------------
# Gate V0.3: Machine-Verified 3D .vtu Gmsh -> VTK Node Permutations
# ---------------------------------------------------------------------------
@requires_gmsh
@pytest.mark.parametrize(
    ("elem_type", "degree", "enrich", "expected_vtk_code", "expected_n_vtk"),
    [
        ("tet", 1, False, 10, 4),
        ("tet", 2, False, 24, 10),
        ("tet", 2, True, 24, 10),
        ("hex", 1, False, 12, 8),
        ("hex", 2, False, 29, 27),
    ],
)
def test_v03_3d_vtu_node_bijection_and_permutations(
    tmp_path: Path,
    elem_type: str,
    degree: int,
    enrich: bool,
    expected_vtk_code: int,
    expected_n_vtk: int,
) -> None:
    """Verify exact Gmsh -> VTK 3D cell connectivity permutations and field round-trip."""
    mesh = build_irregular_cavity_3d_mesh(
        width=1.0,
        height=1.0,
        depth=1.0,
        interface_amplitude=0.0,
        h_mesh=0.5,
        element_type=elem_type,
        degree=degree,
        single_region_name="solid",
    )
    if enrich:
        mesh = enrich_tet10_to_tet15(mesh)

    class _DummyModel:
        def __init__(self, m: Any) -> None:
            self.mesh = m
            self.solid_cells = np.arange(m.n_cells, dtype=np.int64)
            self.fluid_cells = np.zeros(0, dtype=np.int64)
            self.solid_node_ids = np.arange(m.n_nodes, dtype=np.int64)
            self.fluid_node_ids = np.zeros(0, dtype=np.int64)
            self.global_to_solid = np.arange(m.n_nodes, dtype=np.int64)
            self.global_to_fluid = np.full(m.n_nodes, -1, dtype=np.int64)

    dm = _DummyModel(mesh)
    pts = mesh.nodes
    u1, u2, u3 = pts[:, 0], 10.0 * pts[:, 1], 100.0 * pts[:, 2]
    with UnstructuredVTKWriter(tmp_path, dm, dtype="float64") as writer:
        writer.write_step(0, 0.0, u1=u1, u2=u2, u3=u3)

    vtu_path = tmp_path / "vtk_snapshots" / "solid_step0000000.vtu"
    data = read_vtu_file(vtu_path)
    assert data["n_cells"] == mesh.n_cells
    assert np.all(data["types"] == expected_vtk_code)
    conn = data["connectivity"].reshape(mesh.n_cells, expected_n_vtk)
    p = data["points"]
    # Every exported VTK point must be referenced (zero orphan points, incl. tet15)
    assert len(np.unique(conn)) == data["n_points"]
    if enrich:
        assert data["n_points"] < mesh.n_nodes

    # Check exact field round-trip
    disp = data["point_data"]["displacement"]
    assert np.max(np.abs(disp[:, 0] - p[:, 0])) == 0.0
    assert np.max(np.abs(disp[:, 1] - 10.0 * p[:, 1])) == 0.0
    assert np.max(np.abs(disp[:, 2] - 100.0 * p[:, 2])) == 0.0

    # Check exact VTK edge/face/center geometry on every cell!
    if expected_vtk_code == 24:
        # VTK_QUADRATIC_TETRA: 4=(0,1), 5=(1,2), 6=(2,0), 7=(0,3), 8=(1,3), 9=(2,3)
        vtk_edges = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
        for k, (a, b) in enumerate(vtk_edges):
            mid = 0.5 * (p[conn[:, a]] + p[conn[:, b]])
            assert np.max(np.abs(p[conn[:, 4 + k]] - mid)) < 1e-12
    elif expected_vtk_code == 29:
        # VTK_TRIQUADRATIC_HEXAHEDRON edge, face, and body midpoints
        vtk_edges = (
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        )
        for k, (a, b) in enumerate(vtk_edges):
            mid = 0.5 * (p[conn[:, a]] + p[conn[:, b]])
            assert np.max(np.abs(p[conn[:, 8 + k]] - mid)) < 1e-12
        vtk_faces = (
            (0, 3, 7, 4),  # 20: -x
            (1, 2, 6, 5),  # 21: +x
            (0, 1, 5, 4),  # 22: -y
            (3, 2, 6, 7),  # 23: +y
            (0, 1, 2, 3),  # 24: -z
            (4, 5, 6, 7),  # 25: +z
        )
        for k, fverts in enumerate(vtk_faces):
            fmid = 0.25 * sum(p[conn[:, v]] for v in fverts)
            assert np.max(np.abs(p[conn[:, 20 + k]] - fmid)) < 1e-12
        center = 0.125 * sum(p[conn[:, v]] for v in range(8))
        assert np.max(np.abs(p[conn[:, 26]] - center)) < 1e-12


# ---------------------------------------------------------------------------
# Gate V1.3 (Part A): Structured 3D MF-3D == CSR-3D on Q1 & Q2
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("integrator", ["rk4", "rkl2_split"])
def test_v13_structured_3d_mf_vs_csr_parity(degree: int, integrator: str) -> None:
    """Verify MF-3D == CSR-3D (< 1e-12) on coupled anisotropic viscoelastic 3D Q1/Q2."""
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.008,
                "sensing_width": 0.006,
                "absorb_length": 0.004,
                "absorb_width": 0.003,
            },
            "structure": {
                "mode": "N_layers",
                "layers": [
                    {
                        "name": "plate",
                        "thickness": 0.002,
                        "material_model": "viscoelastic",
                        "rho": 2700.0,
                        "C": isotropic_voigt_3d(70e9, 0.33).tolist(),
                        "ply_angle_deg": 25.0,
                        "Cv": [
                            [200.0, 50.0, 40.0, 0.0, 0.0, 0.0],
                            [50.0, 200.0, 40.0, 0.0, 0.0, 0.0],
                            [40.0, 40.0, 180.0, 0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0, 60.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0, 0.0, 60.0, 0.0],
                            [0.0, 0.0, 0.0, 0.0, 0.0, 70.0],
                        ],
                    },
                    {
                        "name": "water",
                        "thickness": 0.003,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c_fluid": 1500.0,
                    },
                ],
            },
            "solid_boundaries": {"left": "roller_x", "back": "roller_z"},
            "acoustic_boundaries": {"top": "radiation", "right": "radiation"},
            "mesh": {"degree": degree, "nx": 4, "nz": 4, "ny_per_region": [2, 2]},
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "bottom",
                "source_type": "ricker",
                "f_center": 400e3,
                "traction_max": 1e5,
                "source_x": 0.006,
                "source_z": 0.004,
                "source_fx": 0.3,
                "source_fy": 0.8,
                "source_fz": 0.5,
                "excitation_width": 0.003,
            },
            "sensors": {
                "observable": "displacement",
                "n_sensors": 3,
                "sensor_offset": 0.001,
                "sensor_pitch": 0.001,
                "sensor_y": 0.001,
                "sensor_z": 0.004,
            },
            "absorbing_boundaries": {"alpha": 1e4, "beta": 1e-8},
            "solver": {
                "type": "explicit",
                "integrator": integrator,
                "step_bound": "gershgorin",
                "CFL": 0.5,
                "dt": 2.0e-8 if degree == 2 else 4.0e-8,
                "duration": 1.2e-6,
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    model = build_matrix_free_model_3d(cfg)
    res_mf = solve_matrix_free(model, device=CPU_DEVICE, quiet=True)
    res_csr_cpu = solve_explicit_csr(model, device=CPU_DEVICE, quiet=True)

    for key in ("sensor_data_x", "sensor_data_y", "sensor_data_z"):
        err = _rel_linf(res_mf.histories[key], res_csr_cpu.histories[key])
        assert err < 1e-12, f"MF vs CSR CPU mismatch ({key}, p={degree}, {integrator}): {err:.2e}"


@pytest.mark.gpu
@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("integrator", ["rk4", "rkl2_split"])
def test_v13_structured_3d_csr_cpu_vs_gpu_parity(degree: int, integrator: str) -> None:
    """Verify CSR-3D CPU == CUDA Graph (< 1e-12) on coupled anisotropic viscoelastic 3D Q1/Q2."""
    dev_gpu = _require_cuda_device()
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.008,
                "sensing_width": 0.006,
                "absorb_length": 0.004,
                "absorb_width": 0.003,
            },
            "structure": {
                "mode": "N_layers",
                "layers": [
                    {
                        "name": "plate",
                        "thickness": 0.002,
                        "material_model": "viscoelastic",
                        "rho": 2700.0,
                        "C": isotropic_voigt_3d(70e9, 0.33).tolist(),
                        "ply_angle_deg": 25.0,
                        "Cv": [
                            [200.0, 50.0, 40.0, 0.0, 0.0, 0.0],
                            [50.0, 200.0, 40.0, 0.0, 0.0, 0.0],
                            [40.0, 40.0, 180.0, 0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0, 60.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0, 0.0, 60.0, 0.0],
                            [0.0, 0.0, 0.0, 0.0, 0.0, 70.0],
                        ],
                    },
                    {
                        "name": "water",
                        "thickness": 0.003,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c_fluid": 1500.0,
                    },
                ],
            },
            "solid_boundaries": {"left": "roller_x", "back": "roller_z"},
            "acoustic_boundaries": {"top": "radiation", "right": "radiation"},
            "mesh": {"degree": degree, "nx": 4, "nz": 4, "ny_per_region": [2, 2]},
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "bottom",
                "source_type": "ricker",
                "f_center": 400e3,
                "traction_max": 1e5,
                "source_x": 0.006,
                "source_z": 0.004,
                "source_fx": 0.3,
                "source_fy": 0.8,
                "source_fz": 0.5,
                "excitation_width": 0.003,
            },
            "sensors": {
                "observable": "displacement",
                "n_sensors": 3,
                "sensor_offset": 0.001,
                "sensor_pitch": 0.001,
                "sensor_y": 0.001,
                "sensor_z": 0.004,
            },
            "absorbing_boundaries": {"alpha": 1e4, "beta": 1e-8},
            "solver": {
                "type": "explicit",
                "integrator": integrator,
                "step_bound": "gershgorin",
                "CFL": 0.5,
                "dt": 2.0e-8 if degree == 2 else 4.0e-8,
                "duration": 1.2e-6,
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    model = build_matrix_free_model_3d(cfg)
    res_csr_cpu = solve_explicit_csr(model, device=CPU_DEVICE, quiet=True)
    res_csr_gpu = solve_explicit_csr(model, device=dev_gpu, quiet=True)
    assert res_csr_gpu.runtime["cuda_graphs"] is True
    for key in ("sensor_data_x", "sensor_data_y", "sensor_data_z"):
        err = _rel_linf(res_csr_cpu.histories[key], res_csr_gpu.histories[key])
        assert err < 1e-12, f"CSR CPU vs GPU mismatch ({key}, p={degree}, {integrator}): {err:.2e}"


def test_v13_structured_3d_periodic_acoustic_pressure_mf_vs_csr() -> None:
    """Verify MF-3D == CSR-3D (< 1e-12) on periodic_x + periodic_z acoustic_pressure lifting."""
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.008,
                "sensing_width": 0.008,
                "absorb_length": 0.0,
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
                        "E": 70e9,
                        "nu": 0.33,
                    },
                    {
                        "name": "water",
                        "thickness": 0.004,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c_fluid": 1500.0,
                    },
                ],
            },
            "solid_boundaries": {
                "left": "periodic",
                "right": "periodic",
                "back": "periodic",
                "front": "periodic",
            },
            "acoustic_boundaries": {
                "left": "periodic",
                "right": "periodic",
                "back": "periodic",
                "front": "periodic",
                "top": "rigid",
            },
            "mesh": {"degree": 2, "nx": 4, "nz": 4, "ny_per_region": [2, 2]},
            "excitation": {
                "source_kind": "acoustic_pressure",
                "source_boundary": "top",
                "spatial_profile": "uniform",
                "source_type": "ricker",
                "f_center": 400e3,
                "source_amplitude": 1e4,
            },
            "sensors": {
                "observable": "particle_velocity",
                "n_sensors": 2,
                "sensor_offset": 0.0,
                "sensor_pitch": 0.002,
                "sensor_y": 0.004,
                "sensor_z": 0.004,
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "solver": {
                "type": "explicit",
                "integrator": "rk4",
                "step_bound": "gershgorin",
                "CFL": 0.5,
                "dt": 2.0e-8,
                "duration": 1.0e-6,
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    model = build_matrix_free_model_3d(cfg)
    res_mf = solve_matrix_free(model, device=CPU_DEVICE, quiet=True)
    res_csr = solve_explicit_csr(model, device=CPU_DEVICE, quiet=True)
    scale = max(
        float(np.max(np.abs(res_mf.histories[k])))
        for k in ("sensor_data_vx", "sensor_data_vy", "sensor_data_vz")
    )
    assert scale > 0.0
    for key in ("sensor_data_vx", "sensor_data_vy", "sensor_data_vz"):
        err = float(np.max(np.abs(res_mf.histories[key] - res_csr.histories[key]))) / scale
        assert err < 1e-12, f"Periodic acoustic_pressure MF vs CSR ({key}): {err:.2e}"


# ---------------------------------------------------------------------------
# Gate V1.3 (Part B): Unstructured 3D CSR CPU == CUDA Graph Across All Elements
# ---------------------------------------------------------------------------
def _cavity_3d_config(
    elem_type: str,
    degree: int,
    lumping: str,
    *,
    integrator: str = "rk4",
    observable: str = "displacement",
    visco: bool = False,
) -> dict[str, Any]:
    solid_mat: dict[str, Any] = {
        "name": "solid",
        "rho": 2700.0,
        "material_model": "viscoelastic" if visco else "isotropic",
    }
    if visco:
        solid_mat["C"] = isotropic_voigt_3d(70e9, 0.33).tolist()
        solid_mat["Cv"] = [
            [8e4, 2e4, 2e4, 0.0, 0.0, 0.0],
            [2e4, 8e4, 2e4, 0.0, 0.0, 0.0],
            [2e4, 2e4, 8e4, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 3e4, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 3e4, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 3e4],
        ]
    else:
        solid_mat["E"] = 70e9
        solid_mat["nu"] = 0.33
    return parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "mesh": {
                "source": "parametric_defect",
                "element_type": elem_type,
                "degree": degree,
                "lumping": lumping,
                "mesh_size": 0.5,
            },
            "structure": {
                "mode": "custom_mesh",
                "parametric": {
                    "geometry": "irregular_cavity_3d",
                    "width": 1.0,
                    "height": 1.0,
                    "depth": 1.0,
                    "interface_amplitude": 0.0,
                    "h_mesh": 0.5,
                },
                "regions": [
                    solid_mat,
                    {
                        "name": "fluid",
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c_fluid": 1500.0,
                    },
                ],
            },
            "solid_boundaries": {"bottom": "roller_y"},
            "acoustic_boundaries": {"top": "radiation"},
            "excitation": {
                "source_kind": "body_force",
                "source_type": "ricker",
                "f_center": 1500.0,
                "traction_max": 1e5,
                "source_center": [0.5, 0.25, 0.5],
                "source_fx": 0.4,
                "source_fy": 0.7,
                "source_fz": -0.5,
                "excitation_width": 0.35,
                "source_region": "solid",
            },
            "sensors": {
                "observable": observable,
                "points": (
                    [[0.35, 0.75, 0.5], [0.65, 0.75, 0.4]]
                    if observable in ("pressure", "particle_velocity")
                    else [[0.35, 0.25, 0.5], [0.65, 0.25, 0.4]]
                ),
            },
            "absorbing_boundaries": {"type": "none", "alpha": 0.0, "beta": 0.0},
            "solver": {
                "type": "explicit",
                "integrator": integrator,
                "step_bound": "certified",
                "CFL": 0.5,
                "duration": 2.5e-4,
            },
            "postprocess": {"run_postprocess": False},
        }
    )


@requires_gmsh
@pytest.mark.parametrize(
    ("elem_type", "degree", "lumping", "expected_cell"),
    [
        ("tet", 1, "row_sum", "tet4"),
        ("tet", 2, "hrz", "tet10"),
        ("tet", 2, "cjt", "tet15"),
        ("hex", 1, "gll", "hex8"),
        ("hex", 2, "gll", "hex27"),
    ],
)
def test_v13_unstructured_3d_elements_cpu(
    elem_type: str, degree: int, lumping: str, expected_cell: str
) -> None:
    """Verify 3D unstructured CSR CPU solves cleanly across Tet4/10/15 and Hex8/27."""
    cfg = _cavity_3d_config(elem_type, degree, lumping, observable="displacement")
    model = build_problem(cfg)
    assert model.mesh.cell_type == expected_cell
    assert model.dim == 3

    res_cpu = solve_explicit_csr(model, device=CPU_DEVICE, quiet=True)
    assert set(res_cpu.histories) == {"sensor_data_x", "sensor_data_y", "sensor_data_z"}
    assert float(np.max(np.abs(res_cpu.histories["sensor_data_z"]))) > 0.0


@requires_gmsh
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("elem_type", "degree", "lumping", "expected_cell"),
    [
        ("tet", 1, "row_sum", "tet4"),
        ("tet", 2, "hrz", "tet10"),
        ("tet", 2, "cjt", "tet15"),
        ("hex", 1, "gll", "hex8"),
        ("hex", 2, "gll", "hex27"),
    ],
)
def test_v13_unstructured_3d_elements_cpu_vs_gpu_parity(
    elem_type: str, degree: int, lumping: str, expected_cell: str
) -> None:
    """Verify 3D unstructured CSR CPU == CUDA Graph (< 1e-12) across Tet4/10/15 and Hex8/27."""
    dev_gpu = _require_cuda_device()
    cfg = _cavity_3d_config(elem_type, degree, lumping, observable="displacement")
    model = build_problem(cfg)
    assert model.mesh.cell_type == expected_cell
    res_cpu = solve_explicit_csr(model, device=CPU_DEVICE, quiet=True)
    res_gpu = solve_explicit_csr(model, device=dev_gpu, quiet=True)
    assert res_gpu.runtime["cuda_graphs"] is True
    for key in ("sensor_data_x", "sensor_data_y", "sensor_data_z"):
        err = _rel_linf(res_cpu.histories[key], res_gpu.histories[key])
        assert err < 1e-12, f"{expected_cell} CPU vs GPU ({key}): {err:.2e}"


@requires_gmsh
def test_v13_unstructured_3d_rkl2_and_particle_velocity_cpu() -> None:
    """Verify 3D unstructured RKL2-split and 3-component fluid particle_velocity on CPU."""
    cfg = _cavity_3d_config(
        "tet", 2, "cjt", integrator="rkl2_split", observable="particle_velocity", visco=True
    )
    model = build_problem(cfg)
    res_cpu = solve_explicit_csr(model, device=CPU_DEVICE, quiet=True)
    assert set(res_cpu.histories) == {"sensor_data_vx", "sensor_data_vy", "sensor_data_vz"}
    assert res_cpu.runtime["rkl2_stages_solid"] >= 3
    assert float(np.max(np.abs(res_cpu.histories["sensor_data_vz"]))) > 0.0


@requires_gmsh
@pytest.mark.gpu
def test_v13_unstructured_3d_rkl2_and_particle_velocity_cpu_vs_gpu() -> None:
    """Verify 3D unstructured RKL2-split and 3-component fluid particle_velocity CPU == GPU."""
    dev_gpu = _require_cuda_device()
    cfg = _cavity_3d_config(
        "tet", 2, "cjt", integrator="rkl2_split", observable="particle_velocity", visco=True
    )
    model = build_problem(cfg)
    res_cpu = solve_explicit_csr(model, device=CPU_DEVICE, quiet=True)
    res_gpu = solve_explicit_csr(model, device=dev_gpu, quiet=True)
    assert res_gpu.runtime["cuda_graphs"] is True
    for key in ("sensor_data_vx", "sensor_data_vy", "sensor_data_vz"):
        err = _rel_linf(res_cpu.histories[key], res_gpu.histories[key])
        assert err < 1e-12, f"RKL2 3D CPU vs GPU ({key}): {err:.2e}"


# ---------------------------------------------------------------------------
# Gate V1.7: 3D Coupled Lossless Energy Conservation on Curved sphere_in_fluid
# ---------------------------------------------------------------------------
def _v17_curved_sphere_cfg(elem_type: str, lumping: str) -> dict:
    return parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "mesh": {
                "source": "parametric_defect",
                "element_type": elem_type,
                "degree": 2,
                "lumping": lumping,
                "mesh_size": 0.008,
            },
            "structure": {
                "mode": "custom_mesh",
                "parametric": {
                    "geometry": "sphere_in_fluid",
                    "radius_sphere": 0.005,
                    "radius_outer": 0.015,
                    "h_sphere": 0.004,
                    "h_fluid": 0.005,
                    "h_outer": 0.006,
                },
                "regions": [
                    {
                        "name": "sphere",
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                    },
                    {
                        "name": "fluid",
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c_fluid": 1500.0,
                    },
                ],
            },
            "acoustic_boundaries": {"outer": "rigid"},
            "excitation": {
                "source_kind": "acoustic_volume",
                "source_type": "ricker",
                "f_center": 150e3,
                "source_amplitude": 1e9,
                "source_center": [-0.009, 0.0, 0.0],
                "excitation_width": 0.004,
                "source_region": "fluid",
            },
            "sensors": {
                "observable": "pressure",
                "layout": {
                    "type": "sphere",
                    "center": [0.0, 0.0, 0.0],
                    "radius": 0.010,
                    "n_fibonacci": 8,
                },
            },
            "absorbing_boundaries": {"type": "none", "alpha": 0.0, "beta": 0.0},
            "solver": {
                "type": "explicit",
                "integrator": "rk4",
                "step_bound": "certified",
                "CFL": 0.5,
                "duration": 1.0e-6,
            },
            "postprocess": {"run_postprocess": False},
        }
    )


@requires_gmsh
@pytest.mark.parametrize(("elem_type", "lumping"), [("tet", "cjt"), ("hex", "gll")])
def test_v17_curved_sphere_in_fluid_energy_conservation(elem_type: str, lumping: str) -> None:
    """Verify exact lossless energy conservation (< 1e-8 drift) on curved 3D sphere_in_fluid."""
    cfg = _v17_curved_sphere_cfg(elem_type, lumping)
    model = build_problem(cfg)
    ops = assemble_unstructured_operators_3d(model)
    assert ops.C.nnz > 0
    assert ops.D_s.nnz == 0 and ops.D_p.nnz == 0

    # Measure discrete coupled energy conservation on a free ring-down (zero forcing)
    # using a smooth nonzero initial pressure perturbation p0 -> zero external work!
    ns, np_ = ops.n_solid_dofs, ops.n_fluid_dofs
    inv_ms = 1.0 / ops.M_s_lump
    inv_mp = 1.0 / ops.M_p_lump
    from wavesimfem.sparse_ops import coupled_lanczos_bounds_from_sparse

    bounds = coupled_lanczos_bounds_from_sparse(ops)
    dt = 0.12 * bounds["dt_limit"]

    # Smooth initial state in fluid & solid
    f_pts = model.mesh.nodes[model.fluid_node_ids[model.free_p_idx]]
    r2 = np.sum((f_pts - np.array([-0.009, 0.0, 0.0])) ** 2, axis=1)
    p = np.exp(-r2 / (2.0 * 0.002**2))
    w = np.zeros(np_, dtype=np.float64)
    z_int = np.zeros(np_, dtype=np.float64)
    u = np.zeros(ns, dtype=np.float64)
    v = np.zeros(ns, dtype=np.float64)

    def _energy() -> float:
        es = 0.5 * (float(np.dot(v, ops.M_s_lump * v)) + float(np.dot(u, ops.K_s @ u)))
        ep = 0.5 * (float(np.dot(p, ops.M_p_lump * p)) + float(np.dot(z_int, ops.K_p @ z_int)))
        return es + ep

    def _rhs(
        uu: np.ndarray, vv: np.ndarray, pp: np.ndarray, ww: np.ndarray
    ) -> tuple[np.ndarray, ...]:
        au = inv_ms * (-(ops.K_s @ uu) - (ops.C @ pp))
        ap = inv_mp * (-(ops.K_p @ pp) + (ops.C.T @ au))
        return vv, au, ww, ap

    e0 = _energy()
    assert e0 > 0.0
    for _ in range(40):
        k1 = _rhs(u, v, p, w)
        k2 = _rhs(
            u + 0.5 * dt * k1[0], v + 0.5 * dt * k1[1], p + 0.5 * dt * k1[2], w + 0.5 * dt * k1[3]
        )
        k3 = _rhs(
            u + 0.5 * dt * k2[0], v + 0.5 * dt * k2[1], p + 0.5 * dt * k2[2], w + 0.5 * dt * k2[3]
        )
        k4 = _rhs(u + dt * k3[0], v + dt * k3[1], p + dt * k3[2], w + dt * k3[3])
        z_int += (dt / 6.0) * (
            p + 2.0 * (p + 0.5 * dt * k1[2]) + 2.0 * (p + 0.5 * dt * k2[2]) + (p + dt * k3[2])
        )
        u += (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        v += (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        p += (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
        w += (dt / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
    e_end = _energy()
    drift = abs(e_end - e0) / e0
    assert drift < 1e-8, f"Curved 3D sphere ({elem_type}) energy drift={drift:.2e}"

    # Verify solid acquired nonzero energy through curved C coupling
    e_solid = 0.5 * (float(np.dot(v, ops.M_s_lump * v)) + float(np.dot(u, ops.K_s @ u)))
    assert e_solid > 0.0

    # Also verify full explicit CSR solve runs cleanly on CPU
    res_cpu = solve_explicit_csr(model, ops=ops, device=CPU_DEVICE, quiet=True)
    assert res_cpu.histories["sensor_data_pressure"].shape[1] == 8


@requires_gmsh
@pytest.mark.gpu
@pytest.mark.parametrize(("elem_type", "lumping"), [("tet", "cjt"), ("hex", "gll")])
def test_v17_curved_sphere_in_fluid_cpu_vs_gpu_parity(elem_type: str, lumping: str) -> None:
    """Verify curved 3D sphere_in_fluid explicit CSR CPU == GPU (< 1e-12)."""
    dev_gpu = _require_cuda_device()
    cfg = _v17_curved_sphere_cfg(elem_type, lumping)
    model = build_problem(cfg)
    ops = assemble_unstructured_operators_3d(model)
    res_cpu = solve_explicit_csr(model, ops=ops, device=CPU_DEVICE, quiet=True)
    res_gpu = solve_explicit_csr(model, ops=ops, device=dev_gpu, quiet=True)
    assert (
        _rel_linf(
            res_cpu.histories["sensor_data_pressure"], res_gpu.histories["sensor_data_pressure"]
        )
        < 1e-12
    )


# ---------------------------------------------------------------------------
# Gate V2.1: 3D Cubic Cavity Eigenmode Superconvergence (Tet15 vs Tet10-HRZ)
# ---------------------------------------------------------------------------
def _cube_split_tet_mesh(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Structured N^3 Kuhn-split (6 tets/cube) Tet10 mesh on [0, 1]^3 for clean h-convergence."""
    from wavesimfem.meshing import MeshQualityReport, UnstructuredMesh, _orient_cells_positive_3d

    # Build vertices on 2*n+1 grid so all edge midpoints exist cleanly
    m = 2 * n + 1
    xs = np.linspace(0.0, 1.0, m)
    gx, gy, gz = np.meshgrid(xs, xs, xs, indexing="ij")
    nodes = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    def nid(ix: int, iy: int, iz: int) -> int:
        return (ix * m + iy) * m + iz

    # 6 Kuhn tetrahedra per sub-cube using corners (0..7)
    # Cube local corners (dx, dy, dz) in {0, 2}^3
    kuhn_tets = (
        ((0, 0, 0), (2, 0, 0), (2, 2, 0), (2, 2, 2)),
        ((0, 0, 0), (2, 0, 0), (2, 2, 2), (2, 0, 2)),
        ((0, 0, 0), (2, 2, 0), (0, 2, 0), (2, 2, 2)),
        ((0, 0, 0), (0, 2, 0), (0, 2, 2), (2, 2, 2)),
        ((0, 0, 0), (0, 2, 2), (0, 0, 2), (2, 2, 2)),
        ((0, 0, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2)),
    )
    edges = ((0, 1), (1, 2), (2, 0), (0, 3), (2, 3), (1, 3))
    cells_list = []
    for cx in range(n):
        for cy in range(n):
            for cz in range(n):
                bx, by, bz = 2 * cx, 2 * cy, 2 * cz
                for tet in kuhn_tets:
                    vs = [(bx + dx, by + dy, bz + dz) for dx, dy, dz in tet]
                    row = [nid(*v) for v in vs]
                    for a, b in edges:
                        va, vb = vs[a], vs[b]
                        row.append(
                            nid((va[0] + vb[0]) // 2, (va[1] + vb[1]) // 2, (va[2] + vb[2]) // 2)
                        )
                    cells_list.append(row)
    cells_raw = np.asarray(cells_list, dtype=np.int64)
    cells, vol6 = _orient_cells_positive_3d(nodes, cells_raw, "tet10")
    q = MeshQualityReport(
        cell_type="tet10",
        degree=2,
        n_nodes=len(nodes),
        n_cells=len(cells),
        n_facets=0,
        h_min=1.0 / n,
        h_max=math.sqrt(3.0) / n,
        min_jacobian=float(np.min(vol6)),
        bbox=(0.0, 1.0, 0.0, 1.0, 0.0, 1.0),
        physical_groups={"fluid": (3, 1)},
        dim=3,
    )
    mesh = UnstructuredMesh(
        nodes=nodes,
        cell_type="tet10",
        degree=2,
        cells=cells,
        cell_tags=np.ones(len(cells), dtype=np.int32),
        facets=np.zeros((0, 6), dtype=np.int64),
        facet_tags=np.zeros(0, dtype=np.int32),
        physical_groups={"fluid": (3, 1)},
        quality=q,
        physical_groups_by_dim={(3, "fluid"): 1},
        dim=3,
        facet_type="tri6",
    )
    return mesh, nodes


@pytest.mark.slow
def test_v21_tet15_cubic_cavity_superconvergence_vs_tet10_hrz() -> None:
    """Verify Tet15-CJT achieves order > 3.5 on [0,1]^3 Neumann mode (1,0,0) and beats Tet10-HRZ."""
    from wavesimfem.geometry_spec import parse_irregular_spec
    from wavesimfem.materials import structure_from_config
    from wavesimfem.unstructured_ops_3d import build_unstructured_model_3d

    errs_15: list[float] = []
    errs_10: list[float] = []
    ns_grid = (2, 3, 4)

    for n in ns_grid:
        mesh10, _ = _cube_split_tet_mesh(n)
        for lumping, bucket in (("cjt", errs_15), ("hrz", errs_10)):
            cfg = parse_and_resolve_config(
                custom_cfg={
                    "geometry": {"dimension": 3},
                    "mesh": {
                        "source": "parametric_defect",
                        "element_type": "tet",
                        "degree": 2,
                        "lumping": lumping,
                    },
                    "structure": {
                        "mode": "custom_mesh",
                        "parametric": {"geometry": "irregular_cavity_3d"},
                        "regions": [
                            {
                                "name": "fluid",
                                "material_model": "fluid",
                                "rho": 1.0,
                                "c_fluid": 1.0,
                            }
                        ],
                    },
                    "excitation": {
                        "source_kind": "acoustic_volume",
                        "source_type": "ricker",
                        "f_center": 1.0,
                        "source_amplitude": 1.0,
                        "source_center": [0.5, 0.5, 0.5],
                        "excitation_width": 0.2,
                    },
                    "sensors": {"observable": "pressure", "points": [[0.5, 0.5, 0.5]]},
                    "absorbing_boundaries": {"type": "none", "alpha": 0.0, "beta": 0.0},
                    "solver": {"type": "explicit", "CFL": 0.5, "duration": 1.0},
                    "postprocess": {"run_postprocess": False},
                }
            )
            summary = structure_from_config(cfg)
            spec = parse_irregular_spec(cfg, list(summary["all_regions"]))
            model = build_unstructured_model_3d(cfg, summary, spec, mesh10)
            ops = assemble_unstructured_operators_3d(model)
            # First nonzero Neumann eigenvalue of unit cube: lambda = pi^2 (multiplicity 3)
            inv_sq = 1.0 / np.sqrt(ops.M_p_lump)
            A = (sp.diags(inv_sq) @ ops.K_p @ sp.diags(inv_sq)).tocsr()
            # Shift-invert around pi^2 - 0.5 to get lowest nonzero modes accurately
            eigs = spla.eigsh(A, k=6, sigma=5.0, which="LM", return_eigenvectors=False)
            eigs = np.sort(eigs[eigs > 1.0])
            exact = math.pi**2
            bucket.append(abs(float(eigs[0]) - exact) / exact)

    # Order from N=2 -> N=4 (h ratio = 2)
    order_15 = math.log(errs_15[0] / errs_15[-1]) / math.log(ns_grid[-1] / ns_grid[0])
    order_10 = math.log(errs_10[0] / errs_10[-1]) / math.log(ns_grid[-1] / ns_grid[0])
    assert order_15 > 3.5, f"Tet15-CJT order={order_15:.2f} (errs={errs_15})"
    assert errs_15[-1] < errs_10[-1] / 25.0, (
        f"Expected Tet15 ({errs_15[-1]:.2e}) >> better than Tet10-HRZ ({errs_10[-1]:.2e}, ord={order_10:.2f})"
    )


# ---------------------------------------------------------------------------
# Gate V2.6: 3D Embedded Penny-Shaped Delamination Crack & LTS-RK4
# ---------------------------------------------------------------------------
@requires_gmsh
def test_v26_3d_penny_crack_zero_leakage_symmetry_and_lts() -> None:
    """Verify 3D Plugin(Crack) Dim=2 penny delamination: zero early leakage, symmetry & LTS-RK4."""
    L, H, W = 0.056, 0.008, 0.040
    cx, cy, cz = 0.5 * L, 0.5 * H, 0.5 * W
    r_crack = 0.0045
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "mesh": {
                "source": "parametric_defect",
                "element_type": "tet",
                "degree": 2,
                "lumping": "cjt",
                "mesh_size": 0.0060,
                "defect_mesh_size": 0.0020,
            },
            "structure": {
                "mode": "custom_mesh",
                "parametric": {
                    "geometry": "plate_with_defect_3d",
                    "length": L,
                    "thickness": H,
                    "width": W,
                    "h_mesh": 0.0060,
                    "h_defect": 0.0020,
                },
                "regions": [
                    {
                        "name": "plate",
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                    }
                ],
                "cracks": [
                    {
                        "name": "delam",
                        "center": [cx, cy, cz],
                        "radius": r_crack,
                        "normal": [0.0, 1.0, 0.0],
                        "open_tips": "none",
                    }
                ],
            },
            "excitation": {
                "source_kind": "traction",
                "source_physical_group": "top",
                "source_type": "ricker",
                "f_center": 500e3,
                "traction_max": 1e6,
                "source_center": [cx, H, cz],
                "source_fx": 0.0,
                "source_fy": -1.0,
                "source_fz": 0.0,
                "excitation_width": 0.0045,
            },
            "sensors": {
                "observable": "displacement",
                "points": [
                    [cx, cy + 0.0012, cz],  # 0: just above penny crack
                    [cx, cy - 0.0012, cz],  # 1: directly beneath penny crack (shadow zone!)
                    [cx + 0.005, H - 0.0005, cz],  # 2: +x symmetric sensor
                    [cx - 0.005, H - 0.0005, cz],  # 3: -x symmetric sensor
                ],
            },
            "absorbing_boundaries": {"type": "none", "alpha": 0.0, "beta": 0.0},
            "solver": {
                "type": "explicit",
                "integrator": "rk4",
                "step_bound": "certified",
                "subcycling": "off",
                "CFL": 0.6,
                "duration": 4.5e-6,
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    model = build_problem(cfg)
    assert model.mesh.cell_type == "tet15"
    # Verify Plugin(Crack) created duplicated interior nodes at y = cy inside r < r_crack
    crack_nodes = model.mesh.nodes[np.abs(model.mesh.nodes[:, 1] - cy) < 1e-6]
    r_cn = np.hypot(crack_nodes[:, 0] - cx, crack_nodes[:, 2] - cz)
    interior_cn = crack_nodes[r_cn < r_crack - 1e-4]
    _, counts = np.unique(np.round(interior_cn, 8), axis=0, return_counts=True)
    assert np.any(counts == 2), "3D penny crack did not duplicate interior slit nodes!"

    ops = assemble_unstructured_operators_3d(model)
    res_rk4 = solve_explicit_csr(model, ops=ops, device=CPU_DEVICE, quiet=True)
    uy = res_rk4.histories["sensor_data_y"]

    # Direct P-wave reaches sensor 0 (above crack, dist=2.8mm) at t ~ 0.45 us + Ricker peak (~1.2 us)
    # Shadow sensor 1 (beneath crack) must see strongly attenuated signal vs sensor 0!
    peak_above = float(np.max(np.abs(uy[:, 0])))
    peak_below = float(np.max(np.abs(uy[:, 1])))
    assert peak_above > 0.0
    assert peak_below < 0.35 * peak_above, (
        f"Expected strong penny-crack shielding: above={peak_above:.2e}, below={peak_below:.2e}"
    )

    # Symmetric +x / -x diffraction signals should have matching energy and waveform
    energy_px = float(np.linalg.norm(uy[:, 2]))
    energy_mx = float(np.linalg.norm(uy[:, 3]))
    assert abs(energy_px - energy_mx) / max(energy_px, energy_mx) < 0.2
    assert float(np.corrcoef(uy[:, 2], uy[:, 3])[0, 1]) > 0.9

    # Verify graded 3D penny-crack mesh runs stably with 2-level LTS-RK4 on CPU and CUDA GPU!
    cfg_lts = {**cfg, "subcycling": 2}
    model_lts = model
    model_lts.cfg = cfg_lts
    res_lts_cpu = solve_explicit_csr(model_lts, ops=ops, device=CPU_DEVICE, quiet=True)
    assert res_lts_cpu.runtime["integrator"] == "LTS-RK4"
    uy_lts = res_lts_cpu.histories["sensor_data_y"]
    uy_ref_interp = np.column_stack(
        [np.interp(res_lts_cpu.times, res_rk4.times, uy[:, k]) for k in range(uy.shape[1])]
    )
    assert _rel_linf(uy_lts, uy_ref_interp) < 5e-2


@requires_gmsh
@pytest.mark.gpu
def test_v26_3d_penny_crack_lts_cpu_vs_gpu_parity() -> None:
    """Verify graded 3D penny-crack LTS-RK4 CPU == CUDA Graph (< 1e-12)."""
    dev_gpu = _require_cuda_device()
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "mesh": {
                "source": "parametric_defect",
                "element_type": "tet",
                "degree": 2,
                "lumping": "cjt",
                "mesh_size": 0.005,
                "defect_mesh_size": 0.0018,
            },
            "structure": {
                "mode": "custom_mesh",
                "parametric": {
                    "geometry": "plate_with_defect_3d",
                    "length": 0.024,
                    "thickness": 0.012,
                    "width": 0.024,
                    "h_mesh": 0.005,
                    "h_defect": 0.0018,
                },
                "regions": [
                    {
                        "name": "plate",
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    }
                ],
                "cracks": [
                    {
                        "name": "penny",
                        "center": [0.012, 0.006, 0.012],
                        "radius": 0.0035,
                        "normal": [0.0, 1.0, 0.0],
                    }
                ],
            },
            "excitation": {
                "source_kind": "traction",
                "source_physical_group": "top",
                "source_center": [0.012, 0.012, 0.012],
                "excitation_width": 0.005,
                "source_type": "ricker",
                "f_center": 400e3,
                "source_fx": 0.0,
                "source_fy": -1.0,
                "source_fz": 0.0,
            },
            "sensors": {
                "observable": "displacement",
                "region": "plate",
                "points": [
                    [0.012, 0.0092, 0.012],
                    [0.012, 0.0028, 0.012],
                    [0.017, 0.006, 0.012],
                    [0.007, 0.006, 0.012],
                ],
            },
            "absorbing_boundaries": {"type": "none", "alpha": 0.0, "beta": 0.0},
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 2.0e-6, "subcycling": 2},
            "postprocess": {"run_postprocess": False},
        }
    )
    model = build_problem(cfg)
    ops = assemble_unstructured_operators_3d(model)
    res_lts_cpu = solve_explicit_csr(model, ops=ops, device=CPU_DEVICE, quiet=True)
    res_lts_gpu = solve_explicit_csr(model, ops=ops, device=dev_gpu, quiet=True)
    assert res_lts_gpu.runtime["cuda_graphs"] is True
    for key in ("sensor_data_x", "sensor_data_y", "sensor_data_z"):
        err = _rel_linf(res_lts_cpu.histories[key], res_lts_gpu.histories[key])
        assert err < 1e-12, f"3D LTS-RK4 CPU vs GPU ({key}): {err:.2e}"


def test_nonconforming_3d_p2_fsi_mismatched_midnode_raises_mesh_error() -> None:
    """3D P2 FSI facets sharing corners with mismatched mid-nodes must raise MeshError (CSR-F003)."""
    from wavesimfem._unstructured.elements_3d import (
        _HEX27_GRID_POS,
        _discover_fluid_solid_facets_3d,
    )
    from wavesimfem.errors import MeshError
    from wavesimfem.meshing import MeshQualityReport, UnstructuredMesh

    # Build two conforming unit hex27 cells stacked along y: cell 0 in [0,1]^3, cell 1 in [0,1]x[1,2]x[0,1]
    node_map: dict[tuple[float, float, float], int] = {}
    coords: list[list[float]] = []

    def _add(x: float, y: float, z: float) -> int:
        key = (round(x, 6), round(y, 6), round(z, 6))
        if key not in node_map:
            node_map[key] = len(coords)
            coords.append([x, y, z])
        return node_map[key]

    cell0 = [_add(0.5 * (xi + 1), 0.5 * (et + 1), 0.5 * (ze + 1)) for xi, et, ze in _HEX27_GRID_POS]
    cell1 = [
        _add(0.5 * (xi + 1), 1.0 + 0.5 * (et + 1), 0.5 * (ze + 1)) for xi, et, ze in _HEX27_GRID_POS
    ]

    pg = {"solid": (3, 1), "fluid": (3, 2)}
    mesh_ok = UnstructuredMesh(
        dim=3,
        nodes=np.asarray(coords, dtype=np.float64),
        cells=np.asarray([cell0, cell1], dtype=np.int64),
        cell_type="hex27",
        degree=2,
        cell_tags=np.array([1, 2], dtype=np.int32),
        facets=np.empty((0, 9), dtype=np.int64),
        facet_tags=np.empty(0, dtype=np.int32),
        physical_groups=pg,
        quality=MeshQualityReport(
            cell_type="hex27",
            degree=2,
            n_nodes=len(coords),
            n_cells=2,
            n_facets=0,
            h_min=1.0,
            h_max=1.0,
            min_jacobian=0.125,
            bbox=(0.0, 1.0, 0.0, 2.0, 0.0, 1.0),
            physical_groups=pg,
            dim=3,
        ),
    )
    facets_ok, cids_ok = _discover_fluid_solid_facets_3d(
        mesh_ok, np.array([True, False]), np.array([False, True])
    )
    assert len(facets_ok) == 1 and int(cids_ok[0]) == 0

    # Split the shared interface mid-face node (0.5, 1.0, 0.5) on cell1 -> nonconforming FSI!
    dup_id = len(coords)
    coords_bad = [*coords, [0.5, 1.0, 0.5]]
    cell1_bad = list(cell1)
    # Local node 21 in _HEX27_GRID_POS is (0, -1, 0) -> bottom face center of cell1 at (0.5, 1.0, 0.5)
    cell1_bad[21] = dup_id
    mesh_bad = UnstructuredMesh(
        dim=3,
        nodes=np.asarray(coords_bad, dtype=np.float64),
        cells=np.asarray([cell0, cell1_bad], dtype=np.int64),
        cell_type="hex27",
        degree=2,
        cell_tags=np.array([1, 2], dtype=np.int32),
        facets=np.empty((0, 9), dtype=np.int64),
        facet_tags=np.empty(0, dtype=np.int32),
        physical_groups=pg,
        quality=MeshQualityReport(
            cell_type="hex27",
            degree=2,
            n_nodes=len(coords_bad),
            n_cells=2,
            n_facets=0,
            h_min=1.0,
            h_max=1.0,
            min_jacobian=0.125,
            bbox=(0.0, 1.0, 0.0, 2.0, 0.0, 1.0),
            physical_groups=pg,
            dim=3,
        ),
    )
    with pytest.raises(MeshError, match="Nonconforming 3D fluid-solid interface"):
        _discover_fluid_solid_facets_3d(mesh_bad, np.array([True, False]), np.array([False, True]))


# ---------------------------------------------------------------------------
# 3D .msh Round-Trip, inspect_mesh & 3D CAD (.step) Import + run_simulation
# ---------------------------------------------------------------------------
@requires_gmsh
def test_3d_msh_and_step_cad_import_and_end_to_end_run(tmp_path: Path) -> None:
    """Verify 3D .msh save/load, inspect_mesh, 3D STEP CAD region_volumes, and run_simulation."""
    import gmsh

    # 1. Export a 2-volume 3D STEP file directly from OpenCASCADE (in mm -> converted to M on import)
    step_path = tmp_path / "coupled_block.step"
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("step_export")
        # OpenCASCADE STEP export writes coordinates in mm; 10 x 5 x 10 mm == 0.01 x 0.005 x 0.01 m
        v1 = gmsh.model.occ.addBox(0.0, 0.0, 0.0, 10.0, 5.0, 10.0)
        v2 = gmsh.model.occ.addBox(0.0, 5.0, 0.0, 10.0, 5.0, 10.0)
        gmsh.model.occ.fragment([(3, v1)], [(3, v2)])
        gmsh.model.occ.synchronize()
        gmsh.write(str(step_path))
    finally:
        gmsh.finalize()

    info_cad = inspect_mesh(step_path)
    assert info_cad["kind"] == "cad"
    assert info_cad["dim"] == 3
    assert info_cad["n_volumes"] == 2

    msh_saved = tmp_path / "from_cad.msh"
    mesh_cad = build_cad_mesh(
        step_path,
        region_volumes={
            "solid": [info_cad["volume_tags"][0]],
            "fluid": [info_cad["volume_tags"][1]],
        },
        element_type="tet",
        degree=2,
        mesh_size=0.005,
        save_msh_path=msh_saved,
        dim=3,
    )
    assert mesh_cad.dim == 3
    assert mesh_cad.cell_type == "tet10"
    assert msh_saved.is_file()

    # 2. Reload saved .msh and verify inspect_mesh + load_msh
    info_msh = inspect_mesh(msh_saved)
    assert info_msh["kind"] == "msh"
    assert info_msh["dim"] == 3
    assert info_msh["cell_type"] == "tet10"

    mesh_reloaded = load_msh(msh_saved)
    assert mesh_reloaded.dim == 3
    assert mesh_reloaded.n_cells == mesh_cad.n_cells

    # 3. End-to-end run_simulation on the 3D .msh file with VTK export
    out_dir = tmp_path / "run_out"
    npz_path, _ = run_simulation(
        cfg={
            "geometry": {"dimension": 3},
            "mesh": {
                "source": "msh",
                "file": str(msh_saved),
                "element_type": "tet",
                "degree": 2,
                "lumping": "cjt",
            },
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "solid",
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                    },
                    {
                        "name": "fluid",
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c_fluid": 1500.0,
                    },
                ],
            },
            "excitation": {
                "source_kind": "body_force",
                "source_type": "ricker",
                "f_center": 300e3,
                "traction_max": 1e5,
                "source_center": [0.005, 0.0025, 0.005],
                "source_fx": 0.0,
                "source_fy": 1.0,
                "source_fz": 0.0,
                "excitation_width": 0.003,
                "source_region": "solid",
            },
            "sensors": {
                "observable": "pressure",
                "points": [[0.005, 0.0075, 0.005]],
            },
            "absorbing_boundaries": {"type": "none", "alpha": 0.0, "beta": 0.0},
            "solver": {
                "type": "explicit",
                "integrator": "rk4",
                "step_bound": "certified",
                "CFL": 0.5,
                "duration": 1.0e-6,
            },
            "postprocess": {"run_postprocess": False},
            "output": {
                "output_dir": str(out_dir),
                "write_vtk": True,
                "target_snapshots": 2,
                "quick_plot": False,
            },
        }
    )
    arc = np.load(npz_path, allow_pickle=False)
    assert int(arc["dimension"]) == 3
    assert str(arc["mesh_cell_type"]) == "tet15"
    assert arc["sensor_coords"].shape == (1, 3)
    assert (out_dir / "solid_wavefield.pvd").is_file()
    assert (out_dir / "fluid_pressure.pvd").is_file()


# ---------------------------------------------------------------------------
# Phase 2 Regression Tests (v1.5.0 Audit Findings)
# ---------------------------------------------------------------------------
@requires_gmsh
def test_tet15_closed_crack_does_not_reweld_and_steps(tmp_path: Path) -> None:
    """[P0-10]/[P2-24] enrich_tet10_to_tet15 keeps split crack face centroids distinct."""
    import gmsh

    from wavesimfem.geometry_spec import CrackSpec
    from wavesimfem.unstructured_ops_3d import _TET10_FACES_OPP, _facet_adjacent_cells_3d

    # Build a 2-triangle closed crack whose 4 corners all lie on the un-split crack front
    # (1 interior diagonal edge duplicated by Plugin(Crack), zero interior vertices).
    msh_file = tmp_path / "closed_2tri_crack.msh"
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("closed_2tri")
        occ = gmsh.model.occ
        b = occ.addBox(0.0, 0.0, 0.0, 0.03, 0.01, 0.02)
        rect = occ.addRectangle(0.010, 0.005, 0.007, 0.010, 0.006)
        occ.rotate([(2, rect)], 0.010, 0.005, 0.007, 1.0, 0.0, 0.0, math.pi / 2.0)
        _, out_map = occ.fragment([(3, b)], [(2, rect)])
        occ.synchronize()
        vol_tags = [t for d, t in out_map[0] if d == 3]
        cr_tags = [t for d, t in out_map[1] if d == 2]
        gmsh.model.addPhysicalGroup(3, vol_tags, name="plate")
        gmsh.model.addPhysicalGroup(2, cr_tags, name="delam")
        bnd_c = [
            abs(t)
            for d, t in gmsh.model.getBoundary([(2, s) for s in cr_tags], oriented=False)
            if d == 1
        ]
        for ctag in bnd_c:
            gmsh.model.mesh.setTransfiniteCurve(ctag, 2)
        gmsh.model.mesh.setTransfiniteSurface(cr_tags[0])
        gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.008)
        gmsh.option.setNumber("Mesh.ElementOrder", 2)
        gmsh.model.mesh.generate(3)
        gmsh.model.mesh.setOrder(2)
        gmsh.write(str(msh_file))
    finally:
        gmsh.finalize()

    mesh10 = load_msh(
        msh_file,
        degree=2,
        cracks=(CrackSpec(name="delam", physical_group="delam", open_tips="none"),),
        dim=3,
    )
    mesh15 = enrich_tet10_to_tet15(mesh10)
    assert mesh15.cell_type == "tet15"

    # Find pairs of cell faces sharing all 3 corners but differing in edge midpoints
    f_idx = np.asarray(_TET10_FACES_OPP, dtype=np.int64)
    faces10 = mesh10.cells[:, f_idx].reshape(-1, 6)
    fc_ids = mesh15.cells[:, 10:14].reshape(-1)
    by_3v: dict[tuple[int, int, int], list[tuple[tuple[int, ...], int]]] = {}
    for row6, fc in zip(faces10, fc_ids, strict=True):
        k3 = tuple(sorted(int(v) for v in row6[:3]))
        k6 = tuple(sorted(int(v) for v in row6))
        by_3v.setdefault(k3, []).append((k6, int(fc)))

    split_same_3v = 0
    rewelded = 0
    for entries in by_3v.values():
        distinct_k6 = {k6 for k6, _ in entries}
        if len(distinct_k6) >= 2:
            split_same_3v += 1
            distinct_fc = {fc for _, fc in entries}
            if len(distinct_fc) < len(distinct_k6):
                rewelded += 1
    assert split_same_3v == 2, f"Expected 2 split closed-crack triangles, got {split_same_3v}"
    assert rewelded == 0, f"Detected {rewelded} re-welded tet15 face centroids across crack!"

    # Also verify _facet_adjacent_cells_3d maps every split crack facet cleanly
    crack_facets = mesh15.facets[mesh15.facet_indices("delam")]
    adj = _facet_adjacent_cells_3d(mesh15, crack_facets, np.arange(mesh15.n_cells, dtype=np.int64))
    assert len(adj) == 4 and np.all(adj >= 0) and len(set(adj.tolist())) == 4

    # Also exercise a short tet15 penny-crack solve end-to-end ([P2-24])
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "mesh": {
                "source": "parametric_defect",
                "element_type": "tet",
                "degree": 2,
                "lumping": "cjt",
                "mesh_size": 0.008,
                "defect_mesh_size": 0.004,
            },
            "structure": {
                "mode": "custom_mesh",
                "parametric": {
                    "geometry": "plate_with_defect_3d",
                    "length": 0.024,
                    "thickness": 0.008,
                    "width": 0.020,
                    "h_mesh": 0.008,
                    "h_defect": 0.004,
                },
                "regions": [
                    {
                        "name": "plate",
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                    }
                ],
                "cracks": [
                    {
                        "name": "penny",
                        "center": [0.012, 0.004, 0.010],
                        "radius": 0.0035,
                        "normal": [0.0, 1.0, 0.0],
                        "open_tips": "none",
                    }
                ],
            },
            "excitation": {
                "source_kind": "traction",
                "source_physical_group": "top",
                "source_type": "ricker",
                "f_center": 600e3,
                "traction_max": 1e6,
                "source_center": [0.012, 0.008, 0.010],
                "source_fx": 0.0,
                "source_fy": -1.0,
                "source_fz": 0.0,
                "excitation_width": 0.004,
            },
            "sensors": {"observable": "displacement", "points": [[0.012, 0.006, 0.010]]},
            "absorbing_boundaries": {"type": "none", "alpha": 0.0, "beta": 0.0},
            "solver": {
                "type": "explicit",
                "integrator": "rk4",
                "step_bound": "gershgorin",
                "CFL": 0.5,
                "duration": 2.0e-7,
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    model = build_problem(cfg)
    assert model.mesh.cell_type == "tet15"
    res = solve_explicit_csr(model, device=CPU_DEVICE, quiet=True)
    assert np.all(np.isfinite(res.histories["sensor_data_y"]))


@requires_gmsh
def test_3d_cad_boundary_surfaces_with_crack_and_hex27_fast(tmp_path: Path) -> None:
    """[P0-11]/[P1-17] 3D CAD boundary_surfaces + crack survives fragment; Hex27 does not hang."""
    import time

    import gmsh

    from wavesimfem.geometry_spec import CrackSpec

    brep_path = tmp_path / "box1.brep"
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("brep_box")
        gmsh.model.occ.addBox(0.0, 0.0, 0.0, 0.02, 0.01, 0.015)
        gmsh.model.occ.synchronize()
        gmsh.write(str(brep_path))
    finally:
        gmsh.finalize()

    # [P0-11]: boundary_surfaces combined with an interior 3D penny crack
    crack = CrackSpec(
        name="penny",
        center=(0.01, 0.005, 0.0075),
        radius=0.003,
        normal=(0.0, 1.0, 0.0),
        open_tips="none",
    )
    mesh_cr = build_cad_mesh(
        brep_path,
        boundary_surfaces={"face1": [1], "face2": [2]},
        cracks=(crack,),
        element_type="tet",
        degree=2,
        mesh_size=0.006,
        dim=3,
    )
    assert "face1" in mesh_cr.physical_groups and "face2" in mesh_cr.physical_groups
    assert len(mesh_cr.facet_indices("face1")) > 0
    assert len(mesh_cr.facet_indices("face2")) > 0

    # [P1-17]: non-transfinite SubdivisionAlgorithm=2 Hex27 completes rapidly with positive Jacobian
    t0 = time.perf_counter()
    mesh_hex = build_cad_mesh(
        brep_path,
        element_type="hex",
        degree=2,
        mesh_size=0.008,
        dim=3,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0, f"SubdivisionAlgorithm=2 Hex27 CAD took {elapsed:.1f}s"
    assert mesh_hex.cell_type == "hex27"
    assert mesh_hex.quality.min_jacobian > 0.0


@requires_gmsh
def test_irregular_cavity_3d_preserves_all_faces_at_small_scale() -> None:
    """[P0-12] build_irregular_cavity_3d_mesh tags all 6 faces at cm/mm scales."""
    mesh = build_irregular_cavity_3d_mesh(
        width=0.02,
        height=0.02,
        depth=0.02,
        interface_amplitude=0.002,
        h_mesh=0.008,
        element_type="tet",
        degree=1,
    )
    expected = {"top", "bottom", "left", "right", "back", "front", "interface"}
    present = {name for (d, name) in mesh.physical_groups_by_dim if d == 2}
    assert expected <= present, f"Missing 2D Physical Groups: {expected - present}"
    for name in expected:
        assert len(mesh.facet_indices(name)) > 0


@requires_gmsh
def test_load_msh_rejects_2d_degree3_without_writing_output(tmp_path: Path) -> None:
    """[P1-16] load_msh(2d_msh, degree=3) fails before setOrder and leaves no save_msh_path."""
    from wavesimfem.meshing import build_plate_with_defect_mesh

    msh_in = tmp_path / "plate_2d.msh"
    msh_out = tmp_path / "should_not_exist.msh"
    build_plate_with_defect_mesh(
        length=0.02,
        thickness=0.004,
        h_mesh=0.004,
        element_type="quad",
        degree=1,
        save_msh_path=msh_in,
    )
    with pytest.raises(ValueError, match="degree must be in"):
        load_msh(msh_in, degree=3, save_msh_path=msh_out)
    assert not msh_out.exists()


def test_positional_constructor_compat_and_parametric_key_validation() -> None:
    """[P0-08]/[P1-11] v1.4.0 positional SpongeSpec/UnstructuredLayout and strict parametric keys."""
    from wavesimfem.geometry_spec import SpongeSpec
    from wavesimfem.unstructured_ops import UnstructuredLayout

    sp = SpongeSpec("regions", None, (0, 0, 0, 0), (0, 0), 0.0, 0.0, ("sponge",), "iface", 0.01)
    assert sp.region_names == ("sponge",)
    assert sp.distance_from == "iface"
    assert sp.region_thickness == 0.01
    assert sp.cylindrical_axis == (0.0, 0.0, 1.0)

    lay = UnstructuredLayout(1e-5, 250e3, 0.03, 1e-3, 2e-3, 30, 6, (6,), 1e-3, (1e-3,))
    assert lay.ny_per_region == (6,)
    assert lay.h_x == 1e-3
    assert lay.h_y_per_region == (1e-3,)
    assert lay.nz is None

    with pytest.raises(ValueError, match="h_plate"):
        parse_and_resolve_config(
            custom_cfg={
                "geometry": {"dimension": 3},
                "mesh": {"source": "parametric_defect", "element_type": "tet", "degree": 1},
                "structure": {
                    "mode": "custom_mesh",
                    "parametric": {
                        "geometry": "plate_with_defect_3d",
                        "length": 0.02,
                        "thickness": 0.004,
                        "width": 0.02,
                        "h_plate": 0.004,
                    },
                    "regions": [
                        {
                            "name": "plate",
                            "material_model": "isotropic",
                            "rho": 2700.0,
                            "E": 70e9,
                            "nu": 0.33,
                        }
                    ],
                },
                "excitation": {
                    "source_kind": "body_force",
                    "f_center": 200e3,
                    "source_center": [0.01, 0.002, 0.01],
                    "excitation_width": 0.004,
                },
                "sensors": {"points": [[0.01, 0.002, 0.01]]},
                "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-6},
                "postprocess": {"run_postprocess": False},
            }
        )


def test_structured_vtk_3d_slices_parts_validation_and_parity(tmp_path: Path) -> None:
    """[P1-18]/[P2-07] Monotonic .pvd part IDs (>16 slices), validation, and slice-before-copy."""
    import tracemalloc
    import xml.etree.ElementTree as ET

    from wavesimfem.vtk_export import StructuredVTKWriter, read_vtr_file

    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.008,
                "sensing_width": 0.006,
                "absorb_length": 0.002,
                "absorb_width": 0.002,
            },
            "structure": {
                "mode": "plate_in_halfspaces",
                "bottom_halfspace": {
                    "name": "w_bot",
                    "thickness": 0.002,
                    "absorb_depth": 0.001,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c_fluid": 1500.0,
                },
                "layers": [
                    {
                        "name": "plate",
                        "thickness": 0.002,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                    }
                ],
                "top_halfspace": {
                    "name": "w_top",
                    "thickness": 0.002,
                    "absorb_depth": 0.001,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c_fluid": 1500.0,
                },
            },
            "mesh": {"degree": 1, "nx": 20, "nz": 4, "ny_per_region": [2, 2, 2]},
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "interface",
                "source_y": 0.002,
                "source_region": "plate",
                "f_center": 400e3,
                "source_x": 0.005,
                "source_z": 0.005,
            },
            "sensors": {
                "observable": "pressure",
                "n_sensors": 2,
                "sensor_offset": 0.001,
                "sensor_pitch": 0.001,
                "sensor_y": -0.001,
                "sensor_z": 0.005,
            },
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 1.0e-6},
            "postprocess": {"run_postprocess": False},
        }
    )
    model = build_matrix_free_model_3d(cfg)
    assert len(model.fluid_slabs) == 2

    # [P1-18]: reject invalid vtk_mode and invalid vtk_slices keys
    with pytest.raises(ValueError, match="vtk_mode"):
        StructuredVTKWriter(tmp_path / "bad_mode", model, vtk_mode="vol")
    with pytest.raises(ValueError, match="vtk_slices"):
        StructuredVTKWriter(
            tmp_path / "bad_axis", model, vtk_mode="slices", vtk_slices={"depth": [0.0]}
        )

    # [P1-18]: >16 slices across 2 slabs must not collide on .pvd part IDs
    xs = np.linspace(0.0, 0.012, 18).tolist()
    rng = np.random.default_rng(11)
    p = rng.standard_normal((model.Ny_f, model.Nz, model.Nx))
    u1 = rng.standard_normal((model.Ny_s, model.Nz, model.Nx))
    u2 = rng.standard_normal((model.Ny_s, model.Nz, model.Nx))
    u3 = rng.standard_normal((model.Ny_s, model.Nz, model.Nx))
    with StructuredVTKWriter(
        tmp_path / "many_slices", model, dtype="float32", vtk_mode="slices", vtk_slices={"x": xs}
    ) as writer:
        writer.write_step(0, 0.0, u1=u1, u2=u2, u3=u3, p=p)
    pvd = ET.parse(tmp_path / "many_slices" / "fluid_pressure.pvd").getroot()
    parts = [ds.attrib["part"] for ds in pvd.iter("DataSet")]
    assert len(parts) == 36
    assert len(set(parts)) == 36

    # [P2-07]: bit-exact parity of slices/surface against volume + low peak memory
    with StructuredVTKWriter(tmp_path / "vol", model, dtype="float32", vtk_mode="volume") as wv:
        wv.write_step(0, 0.0, u1=u1, u2=u2, u3=u3, p=p)
    vol_s = read_vtr_file(tmp_path / "vol" / "vtk_snapshots" / "solid_step0000000_slab0.vtr")
    vol_disp = vol_s["point_data"]["displacement"].reshape(
        len(vol_s["z"]), len(vol_s["y"]), len(vol_s["x"]), 3
    )
    sl_0 = read_vtr_file(
        tmp_path / "many_slices" / "vtk_snapshots" / "solid_step0000000_slab0_slice_x0.vtr"
    )
    sl_disp = sl_0["point_data"]["displacement"].reshape(
        len(sl_0["z"]), len(sl_0["y"]), len(sl_0["x"]), 3
    )
    np.testing.assert_array_equal(sl_disp, vol_disp[:, :, 0:1, :])

    # Verify slice-before-copy peak allocation stays well below 1x full 3-comp float32 volume
    ny_b, nz_b, nx_b = 21, 41, 41
    big_u = np.ones((ny_b, nz_b, nx_b), dtype=np.float64)

    class _SlabStub:
        slab_id = 0
        node_row_start = 0
        node_row_end = ny_b - 1

    class _BigModelStub:
        def __init__(self) -> None:
            self.dim = 3
            self.Ny_s = ny_b
            self.Ny_f = 0
            self.Nx = nx_b
            self.Nz = nz_b
            self.solid_slabs = (_SlabStub(),)
            self.fluid_slabs = ()
            self.periodic_x = False
            self.periodic_z = False
            self.cfg = {"vtk_mode": "slices"}

    # Construct writer and inject coordinates directly to isolate write_step memory
    w_big = StructuredVTKWriter.__new__(StructuredVTKWriter)
    w_big.output_dir = tmp_path / "mem"
    w_big.snap_dir = w_big.output_dir / "vtk_snapshots"
    w_big.snap_dir.mkdir(parents=True, exist_ok=True)
    w_big.model = _BigModelStub()
    w_big.field_dtype = np.dtype("<f4")
    w_big.compression_level = 1
    w_big._solid_entries = []
    w_big._fluid_entries = []
    w_big.dim = 3
    w_big.x_coords = np.linspace(0.0, 1.0, nx_b)
    w_big.y_solid = np.linspace(0.0, 1.0, ny_b)
    w_big.y_fluid = np.empty(0)
    w_big.z_coords = np.linspace(0.0, 1.0, nz_b)
    w_big._periodic_x = False
    w_big._periodic_z = False
    w_big.vtk_mode = "slices"
    w_big.vtk_slices = None

    vol_bytes = ny_b * nz_b * nx_b * 3 * 4
    tracemalloc.start()
    try:
        w_big.write_step(0, 0.0, u1=big_u, u2=big_u, u3=big_u, v1=big_u, v2=big_u, v3=big_u)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < vol_bytes, f"slices peak alloc {peak} >= 1x volume {vol_bytes}"


def test_lts_closure_unconverged_returns_none() -> None:
    """[P2-09] Non-converged CSR interface closure returns None instead of dropping C terms."""
    from types import SimpleNamespace

    from wavesimfem.lts import build_lts_partition

    n = 60
    # 1D chain stiffnesses; stiff spike at node 0 so F0 starts at node 0
    diag = np.full(n, 2.0, dtype=np.float64)
    off = np.full(n - 1, -1.0, dtype=np.float64)
    K_s = sp.diags([off, diag, off], [-1, 0, 1], format="csr").tolil()
    K_s[0, 0] = 400.0
    K_s = K_s.tocsr()
    K_p = sp.diags([off, diag, off], [-1, 0, 1], format="csr")
    # Six spaced interfaces (every 4 hops): 4 closure iterations cannot close all 6
    iface = np.array([4, 8, 12, 16, 20, 24], dtype=np.int64)
    C = sp.csr_matrix((np.full(len(iface), 0.1), (iface, iface)), shape=(n, n))
    zero = sp.csr_matrix((n, n), dtype=np.float64)
    ones = np.ones(n, dtype=np.float64)
    ops = SimpleNamespace(
        M_s=sp.diags(ones, format="csr"),
        M_s_lump=ones.copy(),
        K_s=K_s,
        D_s=zero,
        M_p=sp.diags(ones, format="csr"),
        M_p_lump=ones.copy(),
        K_p=K_p,
        D_p=zero,
        C=C,
        F_s_vec=None,
        F_p0_vec=None,
        F_p_dp_vec=None,
        n_solid_dofs=n,
        n_fluid_dofs=n,
        element_bounds=None,
    )
    bounds = {"radius": 20.1, "dt_limit": 2.78529 / 20.1}
    assert build_lts_partition(ops, bounds, 2, step_bound="gershgorin") is None


def test_invert_point_in_cell_3d_collapsed_centroid_returns_false():
    """3D point inversion returns ok=False (not LinAlgError) when target hits a collapsed cell."""
    from wavesimfem._unstructured.elements_3d import _invert_point_in_cell_3d

    collapsed = np.tile(np.array([1.0, 2.0, 3.0]), (4, 1))
    ok, _, dnx, dny, dnz = _invert_point_in_cell_3d("tet4", collapsed, np.array([1.0, 2.0, 3.0]))
    assert ok is False
    assert np.isfinite(dnx).all() and np.isfinite(dny).all() and np.isfinite(dnz).all()


def test_facet_adjacent_cells_3d_rejects_nonconforming_p2_facet() -> None:
    """Nonconforming 3D P2 boundary facet (matching corners, mismatched mid-node) raises MeshError."""
    from types import SimpleNamespace

    from wavesimfem._unstructured.elements_3d import _facet_adjacent_cells_3d
    from wavesimfem.errors import MeshError
    from wavesimfem.meshing import UnstructuredMesh

    nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.01, 0.0],
        ],
        dtype=np.float64,
    )
    quality = SimpleNamespace(
        cell_type="tet10",
        n_nodes=len(nodes),
        n_cells=1,
        h_min=1.0,
        h_max=1.0,
        min_jacobian=1.0,
        bbox=(0.0, 1.0, 0.0, 1.0, 0.0, 1.0),
    )
    mesh = UnstructuredMesh(
        dim=3,
        degree=2,
        cell_type="tet10",
        facet_type="tri6",
        nodes=nodes,
        cells=np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]], dtype=np.int64),
        cell_tags=np.array([1], dtype=np.int64),
        facets=np.array([[0, 2, 1, 6, 5, 10]], dtype=np.int64),
        facet_tags=np.array([10], dtype=np.int64),
        physical_groups={(3, 1): "solid", (2, 10): "bot"},
        quality=quality,  # type: ignore[arg-type]
    )
    with pytest.raises(MeshError, match="Nonconforming 3D boundary facet"):
        _facet_adjacent_cells_3d(mesh, mesh.facets, np.array([0], dtype=np.int64))
