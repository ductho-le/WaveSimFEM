"""Phase 3 scalable adaptive 3D implicit Newmark / Generalized-alpha V&V gates.

Covers V&V Gates:
  - V1.5: 3D implicit direct (splu) == iterative (PCG + 3x3 BJ / MINRES + Schur)
          on CPU and CUDA GPU across pure solid (with roller/fixed BCs), pure fluid,
          coupled 3D layered Q2, and curved 3D unstructured Tet10/Hex27 for both
          Newmark-beta and Generalized-alpha; temporal convergence order > 1.95 on
          3D acoustic_pressure Dirichlet lifting; coarse-dt adaptive escalation to
          zero-dependency Block-Triangular spilu GMRES; > 30k-DOF auto-iterative
          scalability; pyamg ImportError; and 3D .vtr/.vtu VTK export.
  - V1.7: Lossless 3D Newmark energy conservation < 1e-12 on both coupled layered
          3D and curved sphere_in_fluid (Tet10 and O-grid Hex27).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from tests.harness_3d import assert_convergence_order, assert_parity

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.constitutive_3d import isotropic_voigt_3d
from wavesimfem.device import CPU_DEVICE, select_device
from wavesimfem.implicit import ImplicitNewmarkStepper
from wavesimfem.implicit_precond import (
    AdaptiveImplicitLinearSolver,
    build_nodal_block_jacobi_inv,
    preconditioned_cg,
    preconditioned_minres,
)
from wavesimfem.solvers import build_problem, run_simulation, solve_implicit
from wavesimfem.sparse_ops import assemble_sparse_operators
from wavesimfem.unstructured_ops_3d import assemble_unstructured_operators_3d
from wavesimfem.vtk_export import read_vtr_file, read_vtu_file

HAS_CUDA = select_device("auto", log_func=None).is_gpu
HAS_GMSH = importlib.util.find_spec("gmsh") is not None
HAS_PYAMG = importlib.util.find_spec("pyamg") is not None


def _solid_3d_cfg(
    *,
    degree: int = 2,
    nx: int = 4,
    ny: int = 2,
    nz: int = 4,
    implicit_solver: str = "direct",
    implicit_precond: str = "auto",
    device: str = "cpu",
    rho_inf: float | None = None,
    steps_per_period: float = 20.0,
    dt: float | None = None,
    duration: float = 3.0e-6,
    write_vtk: bool = False,
    output_dir: str | None = None,
) -> dict[str, Any]:
    C_al = isotropic_voigt_3d(70.0e9, 0.33)
    C_aniso = C_al.copy()
    C_aniso[0, 0] *= 1.15
    C_aniso[2, 2] *= 0.90
    raw: dict[str, Any] = {
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.012,
            "absorb_length": 0.0,
            "sensing_width": 0.012,
            "absorb_width": 0.0,
        },
        "structure": {
            "mode": "N_layers",
            "layers": [
                {
                    "name": "plate",
                    "thickness": 0.004,
                    "rho": 2700.0,
                    "material_model": "anisotropic",
                    "C": C_aniso.tolist(),
                }
            ],
        },
        "solid_boundaries": {
            "left": "roller_x",
            "right": "free",
            "bottom": "free",
            "top": "free",
            "back": "roller_z",
            "front": "free",
        },
        "mesh": {"degree": degree, "nx": nx, "nz": nz, "ny_per_region": [ny]},
        "excitation": {
            "source_kind": "traction",
            "source_type": "ricker",
            "f_center": 500.0e3,
            "traction_max": 1.0e5,
            "source_x": 0.004,
            "source_z": 0.004,
            "excitation_width": 0.002,
            "source_fx": 0.3,
            "source_fy": -1.0,
            "source_fz": 0.4,
            "source_boundary": "top",
        },
        "sensors": {
            "n_sensors": 4,
            "observable": "displacement",
            "sensor_offset": 0.001,
            "sensor_pitch": 0.0015,
            "sensor_y": 0.004,
            "sensor_z": 0.006,
        },
        "solver": {
            "type": "implicit",
            "duration": duration,
            "dt": dt,
            "steps_per_period": steps_per_period,
            "device": device,
            "rho_inf": rho_inf,
            "implicit_solver": implicit_solver,
            "implicit_precond": implicit_precond,
            "implicit_tol": 1e-13,
        },
        "output": {
            "write_vtk": write_vtk,
            "vtk_mode": "volume",
            "target_snapshots": 2,
        },
        "postprocess": {"run_postprocess": False},
    }
    if output_dir is not None:
        raw["output"]["output_dir"] = output_dir
    return parse_and_resolve_config(custom_cfg=raw)


def _fluid_3d_cfg(
    *,
    observable: str = "pressure",
    source_kind: str = "acoustic_volume",
    implicit_solver: str = "direct",
    device: str = "cpu",
    rho_inf: float | None = None,
    dt: float | None = None,
    steps_per_period: float = 20.0,
    duration: float = 3.0e-6,
    nx: int = 4,
    ny: int = 4,
    nz: int = 4,
) -> dict[str, Any]:
    exc: dict[str, Any] = {
        "source_kind": source_kind,
        "source_type": "ricker",
        "f_center": 500.0e3,
        "source_amplitude": 1.0e6 if source_kind == "acoustic_pressure" else 1.0e4,
        "source_x": 0.006,
        "source_z": 0.006,
        "excitation_width": 0.002,
    }
    if source_kind == "acoustic_volume":
        exc["source_y"] = 0.004
        exc["source_region"] = "water"
    else:
        exc["source_boundary"] = "top"

    raw: dict[str, Any] = {
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.012,
            "absorb_length": 0.0,
            "sensing_width": 0.012,
            "absorb_width": 0.0,
        },
        "structure": {
            "mode": "N_layers",
            "layers": [
                {
                    "name": "water",
                    "material_model": "fluid",
                    "thickness": 0.008,
                    "rho": 1000.0,
                    "c_fluid": 1500.0,
                }
            ],
        },
        "acoustic_boundaries": {
            "left": "radiation" if source_kind != "acoustic_pressure" else "rigid",
            "right": "radiation" if source_kind != "acoustic_pressure" else "rigid",
            "bottom": "rigid",
            "top": "rigid",
            "back": "radiation" if source_kind != "acoustic_pressure" else "rigid",
            "front": "radiation" if source_kind != "acoustic_pressure" else "rigid",
        },
        "mesh": {"degree": 2, "nx": nx, "nz": nz, "ny_per_region": [ny]},
        "excitation": exc,
        "sensors": {
            "n_sensors": 4,
            "observable": observable,
            "sensor_y": 0.003,
            "sensor_offset": 0.001,
            "sensor_pitch": 0.001,
            "sensor_z": 0.006,
        },
        "solver": {
            "type": "implicit",
            "duration": duration,
            "dt": dt,
            "steps_per_period": steps_per_period,
            "device": device,
            "rho_inf": rho_inf,
            "implicit_solver": implicit_solver,
            "implicit_precond": "auto",
            "implicit_tol": 1e-12,
        },
        "output": {"write_vtk": False},
        "postprocess": {"run_postprocess": False},
    }
    return parse_and_resolve_config(custom_cfg=raw)


def _coupled_3d_cfg(
    *,
    observable: str = "displacement",
    implicit_solver: str = "direct",
    implicit_precond: str = "auto",
    device: str = "cpu",
    rho_inf: float | None = None,
    dt: float | None = None,
    steps_per_period: float = 20.0,
    duration: float = 2.5e-6,
    nx: int = 4,
    ny_s: int = 2,
    ny_f: int = 2,
    nz: int = 4,
    lossless: bool = False,
    write_vtk: bool = False,
    output_dir: str | None = None,
    Lx: float = 0.012,
    Lz: float = 0.012,
    h_s: float = 0.003,
    h_f: float = 0.004,
) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "geometry": {
            "dimension": 3,
            "sensing_length": Lx,
            "absorb_length": 0.0,
            "sensing_width": Lz,
            "absorb_width": 0.0,
        },
        "structure": {
            "mode": "N_layers",
            "layers": [
                {
                    "name": "aluminum",
                    "material_model": "isotropic",
                    "thickness": h_s,
                    "rho": 2700.0,
                    "E": 70.0e9,
                    "nu": 0.33,
                },
                {
                    "name": "water",
                    "material_model": "fluid",
                    "thickness": h_f,
                    "rho": 1000.0,
                    "c_fluid": 1500.0,
                },
            ],
        },
        "solid_boundaries": {
            "left": "free" if lossless else "roller_x",
            "right": "free",
            "bottom": "free",
            "top": "free",
            "back": "free" if lossless else "roller_z",
            "front": "free",
        },
        "acoustic_boundaries": {
            "left": "rigid" if lossless else "radiation",
            "right": "rigid" if lossless else "radiation",
            "bottom": "rigid",
            "top": "rigid" if lossless else "radiation",
            "back": "rigid" if lossless else "radiation",
            "front": "rigid" if lossless else "radiation",
        },
        "mesh": {"degree": 2, "nx": nx, "nz": nz, "ny_per_region": [ny_s, ny_f]},
        "excitation": {
            "source_kind": "traction",
            "source_type": "ricker",
            "f_center": 500.0e3,
            "traction_max": 0.0 if lossless else 1.0e5,
            "source_x": 0.4 * Lx,
            "source_z": 0.4 * Lz,
            "excitation_width": 0.18 * Lx,
            "source_fx": 0.2,
            "source_fy": 1.0,
            "source_fz": 0.3,
            "source_boundary": "bottom",
        },
        "sensors": {
            "n_sensors": 4,
            "observable": observable,
            "region": "aluminum" if observable in ("displacement", "velocity") else "water",
            "sensor_y": 0.5 * h_s
            if observable in ("displacement", "velocity")
            else h_s + 0.5 * h_f,
            "sensor_offset": 0.1 * Lx,
            "sensor_pitch": 0.1 * Lx,
            "sensor_z": 0.5 * Lz,
        },
        "solver": {
            "type": "implicit",
            "duration": duration,
            "dt": dt,
            "steps_per_period": steps_per_period,
            "device": device,
            "rho_inf": rho_inf,
            "implicit_solver": implicit_solver,
            "implicit_precond": implicit_precond,
            "implicit_tol": 1e-13,
        },
        "output": {
            "write_vtk": write_vtk,
            "vtk_mode": "slices",
            "target_snapshots": 2,
        },
        "postprocess": {"run_postprocess": False},
    }
    if output_dir is not None:
        raw["output"]["output_dir"] = output_dir
    return parse_and_resolve_config(custom_cfg=raw)


def _sphere_3d_implicit_cfg(
    *,
    elem_type: str = "tet",
    implicit_solver: str = "direct",
    implicit_precond: str = "auto",
    device: str = "cpu",
    duration: float = 5.0e-7,
    dt: float = 2.5e-8,
    write_vtk: bool = False,
    output_dir: str | None = None,
) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "geometry": {"dimension": 3},
        "mesh": {
            "source": "parametric_defect",
            "element_type": elem_type,
            "degree": 2,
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
                    "E": 70.0e9,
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
            "f_center": 150.0e3,
            "source_amplitude": 1.0e9,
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
                "n_fibonacci": 6,
            },
        },
        "absorbing_boundaries": {"type": "none", "alpha": 0.0, "beta": 0.0},
        "solver": {
            "type": "implicit",
            "duration": duration,
            "dt": dt,
            "device": device,
            "implicit_solver": implicit_solver,
            "implicit_precond": implicit_precond,
            "implicit_tol": 1e-13,
        },
        "output": {
            "write_vtk": write_vtk,
            "target_snapshots": 2,
        },
        "postprocess": {"run_postprocess": False},
    }
    if output_dir is not None:
        raw["output"]["output_dir"] = output_dir
    return parse_and_resolve_config(custom_cfg=raw)


# ---------------------------------------------------------------------------
# Gate V1.5 (Unit): Nodal 3x3 Block-Jacobi with Mixed Roller/Fixed Masks
# ---------------------------------------------------------------------------
def test_v15_nodal_block_jacobi_handles_roller_and_fixed_constraints() -> None:
    """Verify exact nodal block inversion across 3-DOF, 2-DOF (roller), and 1-DOF nodes."""
    rng = np.random.default_rng(7)
    n_nodes = 12
    B_list = []
    for _ in range(n_nodes):
        G = rng.standard_normal((3, 3))
        B_list.append(G @ G.T + 2.0 * np.eye(3))
    A_full = sp.block_diag(B_list, format="csr")
    off = sp.random(3 * n_nodes, 3 * n_nodes, density=0.05, random_state=7, format="csr")
    A_full = (A_full + 0.05 * (off + off.T) + 5.0 * sp.eye(3 * n_nodes)).tocsr()

    # Eliminate node 0 completely (fixed), node 1 comp 0 (roller_x), node 2 comps 0 & 2
    keep_mask = np.ones(3 * n_nodes, dtype=bool)
    keep_mask[0:3] = False
    keep_mask[3] = False
    keep_mask[6] = False
    keep_mask[8] = False
    free_idx = np.flatnonzero(keep_mask)
    A_red = A_full[free_idx, :][:, free_idx].tocsr()

    M_inv = build_nodal_block_jacobi_inv(A_red, dim=3, free_s_idx=free_idx)
    assert M_inv.shape == A_red.shape
    assert M_inv.nnz <= 3 * A_red.shape[0]
    M_dense = M_inv.toarray()
    A_dense = A_red.toarray()
    assert np.max(np.abs(M_dense - M_dense.T)) < 1e-14
    for raw_node in range(1, n_nodes):
        pos = np.flatnonzero((free_idx // 3) == raw_node)
        prod = M_dense[np.ix_(pos, pos)] @ A_dense[np.ix_(pos, pos)]
        assert np.max(np.abs(prod - np.eye(len(pos)))) < 1e-13


# ---------------------------------------------------------------------------
# Gate V1.5: Pure Solid & Pure Fluid 3D PCG Parity (CPU & RTX 3060 Ti GPU)
# ---------------------------------------------------------------------------
def test_v15_pure_solid_3d_pcg_cpu_and_gpu_parity() -> None:
    """3D Q2 anisotropic solid with roller_x/roller_z: splu == PCG (CPU & GPU) < 1e-10."""
    cfg_ref = _solid_3d_cfg(implicit_solver="direct", device="cpu")
    model = build_problem(cfg_ref)
    ops = assemble_sparse_operators(model)
    res_dir = solve_implicit(model, ops, device=CPU_DEVICE, quiet=True)
    for k in ("sensor_data_x", "sensor_data_y", "sensor_data_z"):
        assert k in res_dir.histories
    assert np.max(np.abs(res_dir.histories["sensor_data_z"])) > 0.0

    # CPU iterative PCG + 3x3 Block-Jacobi
    cfg_cpu = _solid_3d_cfg(implicit_solver="pcg", device="cpu")
    res_cpu = solve_implicit(build_problem(cfg_cpu), ops, device=CPU_DEVICE, quiet=True)
    assert "PCG + 3x3 Block-Jacobi" in res_cpu.runtime["linear_solver"]
    assert res_cpu.runtime["mean_krylov_iters"] < 50
    for k in ("sensor_data_x", "sensor_data_y", "sensor_data_z"):
        assert_parity(
            res_dir.histories[k], res_cpu.histories[k], rtol=1e-10, label=f"solid3d_cpu_{k}"
        )


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")
def test_v15_pure_solid_3d_pcg_gpu_parity() -> None:
    """3D Q2 anisotropic solid with roller_x/roller_z: splu == GPU PCG < 1e-10."""
    cfg_ref = _solid_3d_cfg(implicit_solver="direct", device="cpu")
    model = build_problem(cfg_ref)
    ops = assemble_sparse_operators(model)
    res_dir = solve_implicit(model, ops, device=CPU_DEVICE, quiet=True)

    gpu_dev = select_device("cuda:0", log_func=None)
    cfg_gpu = _solid_3d_cfg(implicit_solver="pcg", device="cuda:0")
    res_gpu = solve_implicit(build_problem(cfg_gpu), ops, device=gpu_dev, quiet=True)
    assert res_gpu.runtime["engine"] == "cupy"
    assert res_gpu.runtime["device"].startswith("cuda")
    assert res_gpu.runtime["mean_krylov_iters"] < 50
    for k in ("sensor_data_x", "sensor_data_y", "sensor_data_z"):
        assert_parity(
            res_dir.histories[k],
            res_gpu.histories[k],
            rtol=1e-10,
            label=f"solid3d_gpu_{k}",
        )


@pytest.mark.parametrize("observable", ["pressure", "particle_velocity"])
def test_v15_pure_fluid_3d_pcg_cpu_and_gpu_parity(observable: str) -> None:
    """3D Q2 fluid with radiation: splu == PCG (CPU & GPU) < 1e-10 on p and 3-comp v."""
    cfg_dir = _fluid_3d_cfg(observable=observable, implicit_solver="direct", device="cpu")
    model = build_problem(cfg_dir)
    ops = assemble_sparse_operators(model)
    res_dir = solve_implicit(model, ops, device=CPU_DEVICE, quiet=True)

    cfg_cpu = _fluid_3d_cfg(observable=observable, implicit_solver="pcg", device="cpu")
    res_cpu = solve_implicit(build_problem(cfg_cpu), ops, device=CPU_DEVICE, quiet=True)
    assert "PCG + Jacobi" in res_cpu.runtime["linear_solver"]

    keys = (
        ("sensor_data_pressure",)
        if observable == "pressure"
        else ("sensor_data_vx", "sensor_data_vy", "sensor_data_vz")
    )
    for k in keys:
        assert_parity(
            res_dir.histories[k], res_cpu.histories[k], rtol=1e-10, label=f"fluid3d_cpu_{k}"
        )


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")
@pytest.mark.parametrize("observable", ["pressure", "particle_velocity"])
def test_v15_pure_fluid_3d_pcg_gpu_parity(observable: str) -> None:
    """3D Q2 fluid with radiation: splu == GPU PCG < 1e-10 on p and 3-comp v."""
    cfg_dir = _fluid_3d_cfg(observable=observable, implicit_solver="direct", device="cpu")
    model = build_problem(cfg_dir)
    ops = assemble_sparse_operators(model)
    res_dir = solve_implicit(model, ops, device=CPU_DEVICE, quiet=True)

    keys = (
        ("sensor_data_pressure",)
        if observable == "pressure"
        else ("sensor_data_vx", "sensor_data_vy", "sensor_data_vz")
    )
    gpu_dev = select_device("cuda:0", log_func=None)
    cfg_gpu = _fluid_3d_cfg(observable=observable, implicit_solver="pcg", device="cuda:0")
    res_gpu = solve_implicit(build_problem(cfg_gpu), ops, device=gpu_dev, quiet=True)
    assert res_gpu.runtime["engine"] == "cupy"
    for k in keys:
        assert_parity(
            res_dir.histories[k], res_gpu.histories[k], rtol=1e-10, label=f"fluid3d_gpu_{k}"
        )


# ---------------------------------------------------------------------------
# Gate V1.5: Coupled 3D Layered Newmark & Generalized-alpha (CPU & GPU)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rho_inf", [None, 0.8])
@pytest.mark.parametrize("observable", ["displacement", "pressure", "particle_velocity"])
def test_v15_coupled_3d_structured_minres_cpu_and_gpu(
    rho_inf: float | None, observable: str
) -> None:
    """Coupled 3D aluminum+water Q2: splu == MINRES + BJ/Schur (CPU & GPU) < 1e-10."""
    cfg_dir = _coupled_3d_cfg(
        observable=observable, implicit_solver="direct", device="cpu", rho_inf=rho_inf
    )
    model = build_problem(cfg_dir)
    ops = assemble_sparse_operators(model)
    res_dir = solve_implicit(model, ops, device=CPU_DEVICE, quiet=True)

    cfg_cpu = _coupled_3d_cfg(
        observable=observable, implicit_solver="minres", device="cpu", rho_inf=rho_inf
    )
    res_cpu = solve_implicit(build_problem(cfg_cpu), ops, device=CPU_DEVICE, quiet=True)
    assert "MINRES" in res_cpu.runtime["linear_solver"]

    keys = (
        ("sensor_data_x", "sensor_data_y", "sensor_data_z")
        if observable == "displacement"
        else (
            ("sensor_data_pressure",)
            if observable == "pressure"
            else ("sensor_data_vx", "sensor_data_vy", "sensor_data_vz")
        )
    )
    for k in keys:
        assert_parity(
            res_dir.histories[k],
            res_cpu.histories[k],
            rtol=1e-10,
            label=f"coupled3d_cpu_ri{rho_inf}_{k}",
        )


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")
@pytest.mark.parametrize("rho_inf", [None, 0.8])
@pytest.mark.parametrize("observable", ["displacement", "pressure", "particle_velocity"])
def test_v15_coupled_3d_structured_minres_gpu(rho_inf: float | None, observable: str) -> None:
    """Coupled 3D aluminum+water Q2: splu == GPU MINRES + BJ/Schur < 1e-10."""
    cfg_dir = _coupled_3d_cfg(
        observable=observable, implicit_solver="direct", device="cpu", rho_inf=rho_inf
    )
    model = build_problem(cfg_dir)
    ops = assemble_sparse_operators(model)
    res_dir = solve_implicit(model, ops, device=CPU_DEVICE, quiet=True)

    keys = (
        ("sensor_data_x", "sensor_data_y", "sensor_data_z")
        if observable == "displacement"
        else (
            ("sensor_data_pressure",)
            if observable == "pressure"
            else ("sensor_data_vx", "sensor_data_vy", "sensor_data_vz")
        )
    )
    gpu_dev = select_device("cuda:0", log_func=None)
    cfg_gpu = _coupled_3d_cfg(
        observable=observable, implicit_solver="minres", device="cuda:0", rho_inf=rho_inf
    )
    res_gpu = solve_implicit(build_problem(cfg_gpu), ops, device=gpu_dev, quiet=True)
    assert res_gpu.runtime["engine"] == "cupy"
    for k in keys:
        assert_parity(
            res_dir.histories[k],
            res_gpu.histories[k],
            rtol=1e-10,
            label=f"coupled3d_gpu_ri{rho_inf}_{k}",
        )


# ---------------------------------------------------------------------------
# Gate V1.5 & V1.7: Curved 3D Unstructured Tet10 & O-Grid Hex27 Implicit
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not HAS_GMSH, reason="gmsh required")
@pytest.mark.parametrize("elem_type", ["tet", "hex"])
def test_v15_v17_unstructured_sphere_3d_implicit_parity_and_energy(elem_type: str) -> None:
    """Curved 3D sphere_in_fluid (Tet10 & Hex27): direct == MINRES (CPU & GPU) + E drift < 1e-12."""
    cfg_dir = _sphere_3d_implicit_cfg(elem_type=elem_type, implicit_solver="direct")
    model = build_problem(cfg_dir)
    if elem_type == "tet":
        assert model.mesh.cell_type == "tet10"
    else:
        assert model.mesh.cell_type == "hex27"
    ops = assemble_unstructured_operators_3d(model)

    res_dir = solve_implicit(model, ops, device=CPU_DEVICE, quiet=True)
    cfg_cpu = _sphere_3d_implicit_cfg(elem_type=elem_type, implicit_solver="minres")
    res_cpu = solve_implicit(build_problem(cfg_cpu), ops, device=CPU_DEVICE, quiet=True)
    assert_parity(
        res_dir.histories["sensor_data_pressure"],
        res_cpu.histories["sensor_data_pressure"],
        rtol=1e-10,
        label=f"sphere_{elem_type}_cpu",
    )

    # V1.7: Lossless coupled Newmark energy conservation < 1e-12
    # Start from rest (v=0, pdot=0, z=0) so the first-integral constant M_p pdot + K_p z - C^T v == 0.
    rng = np.random.default_rng(123)
    p0 = rng.standard_normal(ops.n_fluid_dofs) * 1e-2
    u0 = rng.standard_normal(ops.n_solid_dofs) * 1e-8
    stepper = ImplicitNewmarkStepper(
        ops,
        dt=1.0e-7,
        use_model_forcing=False,
        initial={"p": p0, "u": u0},
        implicit_solver="minres",
        implicit_tol=1e-13,
        device=CPU_DEVICE,
    )
    e0 = sum(stepper.solid_energy()) + sum(stepper.fluid_energy())
    assert e0 > 0.0
    max_drift = 0.0
    for step_i in range(25):
        stepper.step(step_i * 1.0e-7)
        e_now = sum(stepper.solid_energy()) + sum(stepper.fluid_energy())
        max_drift = max(max_drift, abs(e_now - e0) / e0)
    assert max_drift < 1e-12, f"{elem_type} lossless Newmark energy drift {max_drift:.3e} >= 1e-12"


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA or not HAS_GMSH, reason="CUDA GPU and gmsh required")
@pytest.mark.parametrize("elem_type", ["tet", "hex"])
def test_v15_v17_unstructured_sphere_3d_implicit_gpu_parity(elem_type: str) -> None:
    """Curved 3D sphere_in_fluid (Tet10 & Hex27): direct == GPU MINRES < 1e-10."""
    cfg_dir = _sphere_3d_implicit_cfg(elem_type=elem_type, implicit_solver="direct")
    model = build_problem(cfg_dir)
    ops = assemble_unstructured_operators_3d(model)
    res_dir = solve_implicit(model, ops, device=CPU_DEVICE, quiet=True)

    gpu_dev = select_device("cuda:0", log_func=None)
    cfg_gpu = _sphere_3d_implicit_cfg(
        elem_type=elem_type,
        implicit_solver="minres",
        implicit_precond="block_jacobi",
        device="cuda:0",
    )
    res_gpu = solve_implicit(build_problem(cfg_gpu), ops, device=gpu_dev, quiet=True)
    assert res_gpu.runtime["engine"] == "cupy"
    assert_parity(
        res_dir.histories["sensor_data_pressure"],
        res_gpu.histories["sensor_data_pressure"],
        rtol=1e-10,
        label=f"sphere_{elem_type}_gpu",
    )


# ---------------------------------------------------------------------------
# Gate V1.5: Temporal Convergence Order > 1.95 on 3D acoustic_pressure Lifting
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rho_inf", [None, 0.8])
def test_v15_3d_acoustic_pressure_lifting_temporal_order(rho_inf: float | None) -> None:
    """Verify second-order (> 1.95) temporal convergence on 3D Dirichlet pressure lifting."""
    T = 2.0e-6
    dts = [2.0e-7, 1.0e-7, 5.0e-8, 2.5e-8]
    cfg0 = _fluid_3d_cfg(
        observable="pressure",
        source_kind="acoustic_pressure",
        implicit_solver="direct",
        rho_inf=rho_inf,
        dt=dts[-1],
        duration=T,
        nx=3,
        ny=3,
        nz=3,
    )
    model = build_problem(cfg0)
    ops = assemble_sparse_operators(model)

    final_p: list[np.ndarray] = []
    for dt in dts:
        cfg_dt = _fluid_3d_cfg(
            observable="pressure",
            source_kind="acoustic_pressure",
            implicit_solver="direct",
            rho_inf=rho_inf,
            dt=dt,
            duration=T,
            nx=3,
            ny=3,
            nz=3,
        )
        res = solve_implicit(build_problem(cfg_dt), ops, device=CPU_DEVICE, quiet=True)
        final_p.append(res.histories["sensor_data_pressure"][-1].copy())

    ref = final_p[-1]
    errs = [float(np.linalg.norm(p - ref) / max(np.linalg.norm(ref), 1e-30)) for p in final_p[:-1]]
    assert_convergence_order(
        dts[:-1],
        errs,
        expected_order=2.0,
        tol=0.05,
        label=f"3d_acoustic_pressure_ri{rho_inf}",
    )


# ---------------------------------------------------------------------------
# Gate V1.5: Coarse-dt Adaptive Escalation to Block-Triangular spilu GMRES
# ---------------------------------------------------------------------------
def test_v15_coarse_dt_adaptive_escalation_to_spilu_gmres() -> None:
    """Coarse-dt high-AR coupled 3D system auto-escalates > 80 iters to spilu GMRES and matches splu."""
    cfg_dir = _coupled_3d_cfg(
        observable="pressure",
        implicit_solver="direct",
        device="cpu",
        Lx=0.030,
        Lz=0.030,
        h_s=0.001,
        h_f=0.003,
        nx=4,
        ny_s=2,
        ny_f=3,
        nz=4,
        dt=5.0e-7,
        duration=4.0e-6,
    )
    model = build_problem(cfg_dir)
    ops = assemble_sparse_operators(model)
    res_dir = solve_implicit(model, ops, device=CPU_DEVICE, quiet=True)

    cfg_auto = _coupled_3d_cfg(
        observable="pressure",
        implicit_solver="minres",
        implicit_precond="auto",
        device="cpu",
        Lx=0.030,
        Lz=0.030,
        h_s=0.001,
        h_f=0.003,
        nx=4,
        ny_s=2,
        ny_f=3,
        nz=4,
        dt=5.0e-7,
        duration=4.0e-6,
    )
    res_auto = solve_implicit(build_problem(cfg_auto), ops, device=CPU_DEVICE, quiet=True)
    assert res_auto.runtime["escalated"] is True
    assert (
        "spilu" in res_auto.runtime["linear_solver"] or "AMG" in res_auto.runtime["linear_solver"]
    )
    assert res_auto.runtime["mean_krylov_iters"] < 40
    assert_parity(
        res_dir.histories["sensor_data_pressure"],
        res_auto.histories["sensor_data_pressure"],
        rtol=1e-9,
        label="coarse_dt_escalated",
    )

    # Explicit implicit_precond="spilu" / implicit_solver="gmres" also matches splu directly
    cfg_ilu = _coupled_3d_cfg(
        observable="pressure",
        implicit_solver="gmres",
        implicit_precond="spilu",
        device="cpu",
        Lx=0.030,
        Lz=0.030,
        h_s=0.001,
        h_f=0.003,
        nx=4,
        ny_s=2,
        ny_f=3,
        nz=4,
        dt=5.0e-7,
        duration=4.0e-6,
    )
    res_ilu = solve_implicit(build_problem(cfg_ilu), ops, device=CPU_DEVICE, quiet=True)
    assert "GMRES + Block-Triangular spilu" in res_ilu.runtime["linear_solver"]
    assert_parity(
        res_dir.histories["sensor_data_pressure"],
        res_ilu.histories["sensor_data_pressure"],
        rtol=1e-9,
        label="explicit_ilu",
    )


# ---------------------------------------------------------------------------
# Gate V1.7: Lossless Layered 3D Coupled Newmark Energy Conservation < 1e-12
# ---------------------------------------------------------------------------
def test_v17_lossless_layered_3d_coupled_newmark_energy_conservation() -> None:
    """Lossless coupled 3D layered Q2 Newmark conserves discrete energy to < 1e-12."""
    cfg = _coupled_3d_cfg(lossless=True, implicit_solver="minres", device="cpu")
    model = build_problem(cfg)
    ops = assemble_sparse_operators(model)

    rng = np.random.default_rng(99)
    u0 = rng.standard_normal(ops.n_solid_dofs) * 1e-8
    p0 = rng.standard_normal(ops.n_fluid_dofs) * 1e-2

    stepper = ImplicitNewmarkStepper(
        ops,
        dt=8.0e-8,
        use_model_forcing=False,
        initial={"u": u0, "p": p0},
        implicit_solver="minres",
        implicit_tol=1e-13,
        device=CPU_DEVICE,
    )
    e0 = sum(stepper.solid_energy()) + sum(stepper.fluid_energy())
    assert e0 > 0.0
    max_drift = 0.0
    for step_i in range(30):
        stepper.step(step_i * 8.0e-8)
        e_now = sum(stepper.solid_energy()) + sum(stepper.fluid_energy())
        max_drift = max(max_drift, abs(e_now - e0) / e0)
    assert max_drift < 1e-12, (
        f"Layered 3D Newmark ({CPU_DEVICE.device}) energy drift {max_drift:.3e} >= 1e-12"
    )


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")
def test_v17_lossless_layered_3d_coupled_newmark_energy_conservation_gpu() -> None:
    """Lossless coupled 3D layered Q2 Newmark on CUDA GPU conserves discrete energy to < 1e-12."""
    cfg = _coupled_3d_cfg(lossless=True, implicit_solver="minres", device="cpu")
    model = build_problem(cfg)
    ops = assemble_sparse_operators(model)

    rng = np.random.default_rng(99)
    u0 = rng.standard_normal(ops.n_solid_dofs) * 1e-8
    p0 = rng.standard_normal(ops.n_fluid_dofs) * 1e-2
    gpu_dev = select_device("cuda:0", log_func=None)
    stepper = ImplicitNewmarkStepper(
        ops,
        dt=8.0e-8,
        use_model_forcing=False,
        initial={"u": u0, "p": p0},
        implicit_solver="minres",
        implicit_tol=1e-13,
        device=gpu_dev,
    )
    e0 = sum(stepper.solid_energy()) + sum(stepper.fluid_energy())
    assert e0 > 0.0
    max_drift = 0.0
    for step_i in range(30):
        stepper.step(step_i * 8.0e-8)
        e_now = sum(stepper.solid_energy()) + sum(stepper.fluid_energy())
        max_drift = max(max_drift, abs(e_now - e0) / e0)
    assert max_drift < 1e-12, (
        f"Layered 3D Newmark ({gpu_dev.device}) energy drift {max_drift:.3e} >= 1e-12"
    )


# ---------------------------------------------------------------------------
# Gate V1.5: >30k-DOF Auto-Iterative Scalability & Missing pyamg Guard
# ---------------------------------------------------------------------------
@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")
def test_v15_auto_iterative_scalability_above_30k_dofs() -> None:
    """3D solid > 30k DOFs auto-selects GPU PCG without splu blowup."""
    cfg = _solid_3d_cfg(
        degree=1,
        nx=24,
        ny=18,
        nz=24,
        implicit_solver="auto",
        device="cuda:0",
        dt=5.0e-8,
        duration=2.5e-7,
    )
    model = build_problem(cfg)
    assert model.n_solid_dofs > 30_000
    gpu_dev = select_device("cuda:0", log_func=None)
    res = solve_implicit(model, device=gpu_dev, quiet=True)
    for k in ("sensor_data_x", "sensor_data_y", "sensor_data_z"):
        assert np.isfinite(res.histories[k]).all()
    assert res.runtime["engine"] == "cupy"
    assert "PCG + 3x3 Block-Jacobi" in res.runtime["linear_solver"]
    assert res.runtime["mean_krylov_iters"] < 30


def test_v15_auto_iterative_cpu_threshold_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU auto-selection switches to PCG + 3x3 Block-Jacobi above CPU_AUTO_NDOFS_THRESHOLD."""
    import wavesimfem.implicit_precond as imp_pc

    monkeypatch.setattr(imp_pc, "CPU_AUTO_NDOFS_THRESHOLD", 100)
    cfg = _solid_3d_cfg(
        degree=1,
        nx=4,
        ny=2,
        nz=4,
        implicit_solver="auto",
        device="cpu",
        dt=1.0e-7,
        duration=4.0e-7,
    )
    model = build_problem(cfg)
    assert model.n_solid_dofs > 100
    res = solve_implicit(model, device=CPU_DEVICE, quiet=True)
    assert res.runtime["engine"] == "scipy"
    assert "PCG + 3x3 Block-Jacobi" in res.runtime["linear_solver"]
    for k in ("sensor_data_x", "sensor_data_y", "sensor_data_z"):
        assert np.isfinite(res.histories[k]).all()


@pytest.mark.skipif(HAS_PYAMG, reason="pyamg is installed in this environment")
def test_v15_amg_precond_raises_clean_import_error_without_pyamg() -> None:
    """Requesting implicit_precond='amg' without pyamg gives actionable ImportError."""
    A = sp.eye(9, format="csr")
    with pytest.raises(ImportError, match=r"wavesimfem\[amg\]"):
        AdaptiveImplicitLinearSolver(
            As=A,
            Ap=None,
            C_eq=None,
            dim=3,
            solver_mode="iterative",
            precond_mode="amg",
        )


# ---------------------------------------------------------------------------
# Gate V1.5: 3D Implicit VTK Export (.vtr and .vtu) & run_simulation Integration
# ---------------------------------------------------------------------------
def test_v15_3d_implicit_vtk_export_and_run_simulation(tmp_path: Path) -> None:
    """End-to-end 3D implicit run_simulation on CPU with .vtr (volume) and .vtu (Tet10) round-trip."""
    out_struct = tmp_path / "implicit_struct_3d"
    cfg_s = _solid_3d_cfg(
        implicit_solver="pcg",
        device="cpu",
        duration=6.0e-7,
        dt=2.0e-7,
        write_vtk=True,
        output_dir=str(out_struct),
    )
    archive_s, _ = run_simulation(cfg=cfg_s)
    with np.load(archive_s) as d_s:
        assert "sensor_data_z" in d_s and np.isfinite(d_s["sensor_data_z"]).all()
    vtr_files = sorted(out_struct.rglob("*.vtr"))
    assert len(vtr_files) >= 2
    vtr_data = read_vtr_file(vtr_files[-1])
    assert "displacement" in vtr_data["point_data"]
    assert vtr_data["point_data"]["displacement"].shape[-1] == 3

    if HAS_GMSH:
        out_unstruct = tmp_path / "implicit_sphere_3d"
        cfg_u = _sphere_3d_implicit_cfg(
            elem_type="tet",
            implicit_solver="minres",
            device="cpu",
            duration=4.0e-7,
            dt=2.0e-7,
            write_vtk=True,
            output_dir=str(out_unstruct),
        )
        archive_u, _ = run_simulation(cfg=cfg_u)
        with np.load(archive_u) as d_u:
            assert "sensor_data_pressure" in d_u and np.isfinite(d_u["sensor_data_pressure"]).all()
        vtu_files = sorted(out_unstruct.rglob("*.vtu"))
        assert len(vtu_files) >= 2
        vtu_data = read_vtu_file(vtu_files[-1])
        assert vtu_data["points"].shape[1] == 3


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")
def test_v15_3d_implicit_vtk_export_and_run_simulation_gpu(tmp_path: Path) -> None:
    """End-to-end 3D implicit run_simulation on CUDA GPU with .vtr volume round-trip."""
    out_struct = tmp_path / "imp_gpu_3d"
    cfg_s = _solid_3d_cfg(
        implicit_solver="pcg",
        device="cuda:0",
        duration=6.0e-7,
        dt=2.0e-7,
        write_vtk=True,
        output_dir=str(out_struct),
    )
    archive_s, _ = run_simulation(cfg=cfg_s)
    with np.load(archive_s) as d_s:
        assert "sensor_data_z" in d_s and np.isfinite(d_s["sensor_data_z"]).all()
    vtr_files = sorted(out_struct.rglob("*.vtr"))
    assert len(vtr_files) >= 2
    vtr_data = read_vtr_file(vtr_files[-1])
    assert vtr_data["point_data"]["displacement"].shape[-1] == 3


# ---------------------------------------------------------------------------
# Phase 2 Regression Tests (P0-19/20, P1-24..27, P2-12..14)
# ---------------------------------------------------------------------------
def test_implicit_nan_rhs_rejected_immediately() -> None:
    """Non-finite RHS raises FloatingPointError across PCG, MINRES, GMRES, and stepper."""
    A = sp.diags([4.0] * 9, format="csr")
    b_nan = np.ones(9, dtype=np.float64)
    b_nan[3] = np.nan

    for mode, pc in (("pcg", "block_jacobi"), ("minres", "block_jacobi"), ("gmres", "spilu")):
        solver = AdaptiveImplicitLinearSolver(
            As=A, Ap=None, C_eq=None, dim=3, solver_mode=mode, precond_mode=pc, tol=1e-10
        )
        with pytest.raises(FloatingPointError):
            solver.solve(b_nan)

    # End-to-end stepper with NaN custom forcing never silently returns finite zeros
    cfg = _solid_3d_cfg(degree=1, nx=2, ny=1, nz=2, implicit_solver="minres", device="cpu")
    ops = assemble_sparse_operators(build_problem(cfg))
    stepper = ImplicitNewmarkStepper(
        ops,
        dt=1.0e-7,
        forcing=lambda t: (np.full(ops.n_solid_dofs, np.nan if t > 0.0 else 0.0), None),
        implicit_solver="minres",
        implicit_precond="block_jacobi",
        device=CPU_DEVICE,
    )
    with pytest.raises(FloatingPointError):
        stepper.step(0.0)


def test_implicit_unconverged_maxiter_and_breakdown_rejected() -> None:
    """Unconverged Krylov solves raise RuntimeError; MINRES breakdown reports actual iteration."""
    n = 180
    diag = np.full(n, 2.0)
    off = np.full(n - 1, -1.0)
    A = sp.diags([off, diag, off], [-1, 0, 1], format="csr")
    b = np.ones(n, dtype=np.float64)
    _, it_cg, rel_cg, conv_cg = preconditioned_cg(lambda x: A @ x, b, rtol=1e-12, maxiter=20)
    assert not conv_cg and it_cg == 20 and rel_cg > 1e-12

    # AdaptiveImplicitLinearSolver rejects unconverged maxiter instead of silently accepting rel<=1e-6
    rng = np.random.default_rng(11)
    n2 = 800
    A_hard = sp.diags(
        [np.full(n2 - 1, -1.0), np.full(n2, 2.0), np.full(n2 - 1, -1.0)],
        [-1, 0, 1],
        format="csr",
    )
    solver_hard = AdaptiveImplicitLinearSolver(
        As=A_hard,
        Ap=None,
        C_eq=None,
        dim=1,
        solver_mode="pcg",
        precond_mode="block_jacobi",
        tol=1e-12,
    )
    with pytest.raises(RuntimeError, match="failed to converge"):
        solver_hard.solve(rng.standard_normal(n2))

    # Non-SPD preconditioner breakdown in MINRES returns actual iteration it (not maxiter=500)
    _, it_bd, _, conv_bd = preconditioned_minres(
        lambda x: A @ x,
        b,
        precond=lambda r: np.where(np.arange(n) % 2 == 0, r, -r),
        rtol=1e-10,
        maxiter=500,
    )
    assert not conv_bd
    assert it_bd < 500


def test_implicit_pcg_true_residual_restart_on_amplitude_drop() -> None:
    """Warm-started PCG verifies true residual and drops/restarts on huge RHS amplitude drops."""
    n = 60
    A = sp.diags(
        [np.full(n - 1, -0.49), np.full(n, 1.0), np.full(n - 1, -0.49)],
        [-1, 0, 1],
        format="csr",
    )
    solver = AdaptiveImplicitLinearSolver(
        As=A, Ap=None, C_eq=None, dim=1, solver_mode="pcg", precond_mode="block_jacobi", tol=1e-12
    )
    rng = np.random.default_rng(7)
    b1 = rng.standard_normal(n) * 1.0e8
    b2 = rng.standard_normal(n)
    x1 = solver.solve(b1)
    assert np.linalg.norm(b1 - A @ x1) / np.linalg.norm(b1) <= 1e-12
    x2 = solver.solve(b2)
    true_rel2 = float(np.linalg.norm(b2 - A @ x2) / np.linalg.norm(b2))
    assert true_rel2 <= 1e-12, f"PCG warm-start true residual drift: {true_rel2:.3e}"


def test_implicit_coupled_minres_roundoff_floor_and_gmres_refinement() -> None:
    """Coupled MINRES avoids 500-iter roundoff stall when b_p=0; GMRES refines weak fluid block."""
    ns, np_ = 60, 40
    As = sp.diags(
        [np.full(ns - 1, -0.2), np.full(ns, 1.0), np.full(ns - 1, -0.2)],
        [-1, 0, 1],
        format="csr",
    )
    Ap = -sp.diags(
        [np.full(np_ - 1, -0.2), np.full(np_, 1.0), np.full(np_ - 1, -0.2)],
        [-1, 0, 1],
        format="csr",
    )
    C = sp.lil_matrix((ns, np_), dtype=np.float64)
    for i in range(min(ns, np_)):
        C[i, i] = 0.1
    C_csr = C.tocsr()

    # 1. Zero fluid RHS at tol=1e-13 must converge quickly (not burn 500 iters!)
    rng = np.random.default_rng(5)
    b_zero_p = np.concatenate([rng.standard_normal(ns), np.zeros(np_)])
    solver_minres = AdaptiveImplicitLinearSolver(
        As=As,
        Ap=Ap,
        C_eq=C_csr,
        dim=1,
        solver_mode="minres",
        precond_mode="auto",
        tol=1e-13,
    )
    x_m = solver_minres.solve(b_zero_p)
    assert solver_minres.mean_iterations < 80
    assert not solver_minres._escalated
    assert np.isfinite(x_m).all()

    # 2. GMRES + Block-Triangular spilu refines weak fluid block (||b_p|| = 1e-8 ||b_s||)
    b_weak_p = np.concatenate([rng.standard_normal(ns), rng.standard_normal(np_) * 1.0e-8])
    A_mono = sp.bmat([[As, C_csr], [C_csr.T, Ap]], format="csc")
    x_exact = sp.linalg.spsolve(A_mono, b_weak_p)
    solver_gmres = AdaptiveImplicitLinearSolver(
        As=As,
        Ap=Ap,
        C_eq=C_csr,
        dim=1,
        solver_mode="gmres",
        precond_mode="spilu",
        tol=1e-10,
    )
    x_g = solver_gmres.solve(b_weak_p)
    r_g = b_weak_p - A_mono @ x_g
    b_norm = float(np.linalg.norm(b_weak_p))
    assert float(np.linalg.norm(r_g[ns:])) <= max(1e-10 * 1e-6 * b_norm, 2e-13 * b_norm)
    p_rel_err = float(np.linalg.norm(x_g[ns:] - x_exact[ns:]) / np.linalg.norm(x_exact[ns:]))
    assert p_rel_err < 1e-10


def test_implicit_escalation_keeps_converged_prior_and_recovers_spilu_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed escalation keeps prior converged PCG iterate; spilu error falls back to Block-Jacobi."""
    import wavesimfem.implicit_precond as imp_pc

    cfg = _solid_3d_cfg(degree=1, nx=3, ny=2, nz=3, implicit_solver="pcg", device="cpu")
    cfg["solid_boundaries"] = {
        k: "free" for k in ("left", "right", "bottom", "top", "back", "front")
    }
    ops = assemble_sparse_operators(build_problem(cfg))

    def _bad_spilu(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("Factor is exactly singular")

    monkeypatch.setattr(imp_pc.spla, "spilu", _bad_spilu)

    # 1. Escalation triggered on step 1 (threshold=1) -> spilu fails -> warns & keeps converged PCG!
    stepper = ImplicitNewmarkStepper(
        ops,
        dt=1.0e-7,
        implicit_solver="pcg",
        implicit_precond="auto",
        implicit_tol=1e-11,
        device=CPU_DEVICE,
        escalation_threshold=1,
    )
    with pytest.warns(RuntimeWarning, match="keeping converged prior solver"):
        stepper.step(0.0)
    assert stepper.all_finite()
    assert "PCG + 3x3 Block-Jacobi" in stepper.linear_solver_description
    # Step 2 succeeds cleanly with no further escalation attempts
    stepper.step(1.0e-7)
    assert stepper.all_finite()

    # 2. Direct splu OOM + spilu RuntimeError falls back cleanly to Block-Jacobi
    def _oom_splu(*_a: Any, **_kw: Any) -> Any:
        raise MemoryError("simulated splu OOM")

    monkeypatch.setattr(imp_pc.spla, "splu", _oom_splu)
    with pytest.warns(RuntimeWarning, match="falling back to Block-Jacobi"):
        stepper_fb = ImplicitNewmarkStepper(
            ops, dt=1.0e-7, implicit_solver="direct", device=CPU_DEVICE
        )
    assert "Block-Jacobi" in stepper_fb.linear_solver_description
    stepper_fb.step(0.0)
    assert stepper_fb.all_finite()


def test_implicit_2d_option_validation_labels_and_property() -> None:
    """2D normalizes/validates options, uses '2x2 Block-Jacobi', rejects bad pairs, clears direct mats."""
    from wavesimfem.matrix_free import build_matrix_free_model

    cfg_2d = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "implicit", "duration": 2.0e-6, "dt": 2.0e-7},
            "geometry": {"sensing_length": 0.01, "absorb_length": 0.002},
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "plate",
                    "thickness": 0.002,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70.0e9,
                    "nu": 0.33,
                },
            },
            "excitation": {"source_kind": "traction", "traction_max": 1e5, "f_center": 3e5},
            "mesh": {"nx": 6, "ny_per_region": [2], "degree": 1, "max_frequency": 5e5},
            "sensors": {
                "observable": "displacement",
                "sensor_y": 0.001,
                "n_sensors": 2,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    ops_2d = assemble_sparse_operators(build_matrix_free_model(cfg_2d))

    # Invalid strings rejected in 2D
    with pytest.raises(ValueError, match="implicit_solver"):
        ImplicitNewmarkStepper(ops_2d, 2.0e-7, implicit_solver="totally_invalid")
    with pytest.raises(ValueError, match="implicit_precond"):
        ImplicitNewmarkStepper(ops_2d, 2.0e-7, implicit_precond="bogus_pc")

    # Uppercase/hyphenated honored in 2D with "2x2 Block-Jacobi" label
    st_2d = ImplicitNewmarkStepper(
        ops_2d, 2.0e-7, implicit_solver="MINRES", implicit_precond="block-jacobi"
    )
    assert "MINRES + 2x2 Block-Jacobi" in st_2d.linear_solver_description
    st_2d.step(0.0)
    assert st_2d.all_finite()

    # direct + amg skips pyamg ImportError and releases cached CSR matrices
    A = sp.eye(9, format="csr")
    sol_dir = AdaptiveImplicitLinearSolver(
        As=A, Ap=None, C_eq=None, dim=3, solver_mode="direct", precond_mode="amg"
    )
    assert "SuperLU" in sol_dir.description
    assert sol_dir._As is None and sol_dir._Ap is None and sol_dir._C is None

    # Incompatible explicit pairs rejected
    for s_m, p_m in (("gmres", "block_jacobi"), ("minres", "spilu"), ("gmres", "amg")):
        with pytest.raises(ValueError):
            AdaptiveImplicitLinearSolver(
                As=A, Ap=None, C_eq=None, dim=3, solver_mode=s_m, precond_mode=p_m
            )

    # Dynamic @property linear_solver_description updates immediately after escalation
    st_esc = ImplicitNewmarkStepper(
        ops_2d,
        2.0e-7,
        implicit_solver="pcg",
        implicit_precond="auto",
        escalation_threshold=1,
    )
    assert "PCG + 2x2 Block-Jacobi" in st_esc.linear_solver_description
    st_esc.step(0.0)
    assert "spilu" in st_esc.linear_solver_description or "AMG" in st_esc.linear_solver_description


# ---------------------------------------------------------------------------
# WS5.1 / WS6.2 / WS7.4: Error Classes, Elasticity BSR+RBM AMG, and BJ RAM
# ---------------------------------------------------------------------------
def test_implicit_error_classes_convergence_and_nonfinite() -> None:
    """Implicit solvers raise ConvergenceError and NonFiniteStateError with legacy base compat."""
    from wavesimfem.errors import ConvergenceError, NonFiniteStateError, WaveSimFEMError

    A = sp.diags([4.0] * 9, format="csr")
    b_nan = np.ones(9, dtype=np.float64)
    b_nan[2] = np.nan

    for mode, pc in (("pcg", "block_jacobi"), ("minres", "block_jacobi"), ("gmres", "spilu")):
        solver = AdaptiveImplicitLinearSolver(
            As=A, Ap=None, C_eq=None, dim=3, solver_mode=mode, precond_mode=pc, tol=1e-10
        )
        with pytest.raises(NonFiniteStateError) as exc_info:
            solver.solve(b_nan)
        assert isinstance(exc_info.value, FloatingPointError)
        assert isinstance(exc_info.value, WaveSimFEMError)

    # Unconverged Krylov raises ConvergenceError (also a RuntimeError & WaveSimFEMError)
    rng = np.random.default_rng(19)
    n_hard = 800
    A_hard = sp.diags(
        [np.full(n_hard - 1, -1.0), np.full(n_hard, 2.0), np.full(n_hard - 1, -1.0)],
        [-1, 0, 1],
        format="csr",
    )
    solver_hard = AdaptiveImplicitLinearSolver(
        As=A_hard,
        Ap=None,
        C_eq=None,
        dim=1,
        solver_mode="pcg",
        precond_mode="block_jacobi",
        tol=1e-12,
    )
    with pytest.raises(ConvergenceError, match="failed to converge") as conv_info:
        solver_hard.solve(rng.standard_normal(n_hard))
    assert isinstance(conv_info.value, RuntimeError)
    assert isinstance(conv_info.value, WaveSimFEMError)


def test_elasticity_amg_bsr_and_rigid_body_near_nullspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BSR-(dim,dim) + 6-RBM/3-RBM near-nullspace satisfies K_s @ B ~ 0 and honors minres."""
    import types

    import wavesimfem.implicit_precond as imp_pc
    from wavesimfem.implicit import _extract_solid_node_coords
    from wavesimfem.implicit_precond import build_rigid_body_near_nullspace

    # 1. Free-free 3D solid: exact 6-mode orthonormal RBM nullspace (unscaled & equilibrated)
    cfg_free = _solid_3d_cfg(degree=1, nx=3, ny=2, nz=3, implicit_solver="minres", device="cpu")
    cfg_free["solid_boundaries"] = {
        k: "free" for k in ("left", "right", "bottom", "top", "back", "front")
    }
    ops_free = assemble_sparse_operators(build_problem(cfg_free))
    coords_3d = _extract_solid_node_coords(ops_free, 3)
    assert coords_3d is not None and coords_3d.shape == (ops_free.n_solid_dofs // 3, 3)

    B_raw = build_rigid_body_near_nullspace(coords_3d, dim=3, n_dofs=ops_free.n_solid_dofs)
    assert B_raw is not None and B_raw.shape == (ops_free.n_solid_dofs, 6)
    np.testing.assert_allclose(B_raw.T @ B_raw, np.eye(6), rtol=0.0, atol=1e-13)
    k_norm = float(sp.linalg.norm(ops_free.K_s, "fro"))
    rel_res_raw = float(np.linalg.norm(ops_free.K_s @ B_raw) / (k_norm * np.linalg.norm(B_raw)))
    assert rel_res_raw < 1e-12, f"Free-free 3D solid K_s @ B residual too large: {rel_res_raw:.3e}"

    # Equilibrated stiffness D_s K_s D_s with scale_s = 1 / sqrt(diag(K_eff))
    k_eff = (ops_free.K_s + 1e14 * ops_free.M_s).tocsr()
    scale_s = 1.0 / np.sqrt(k_eff.diagonal())
    ds = sp.diags(scale_s)
    Ks_eq = (ds @ ops_free.K_s @ ds).tocsr()
    B_eq = build_rigid_body_near_nullspace(
        coords_3d, dim=3, n_dofs=ops_free.n_solid_dofs, scale_s=scale_s
    )
    assert B_eq is not None and B_eq.shape == (ops_free.n_solid_dofs, 6)
    np.testing.assert_allclose(B_eq.T @ B_eq, np.eye(6), rtol=0.0, atol=1e-13)
    rel_res_eq = float(
        np.linalg.norm(Ks_eq @ B_eq) / (float(sp.linalg.norm(Ks_eq, "fro")) * np.linalg.norm(B_eq))
    )
    assert rel_res_eq < 1e-12, f"Equilibrated 3D K_s @ B_eq residual too large: {rel_res_eq:.3e}"

    # 2. Monkeypatched pyamg verifies BSR-(3,3) + B are passed and solver_mode='minres' is honored
    captured_sa: list[tuple[Any, Any]] = []
    captured_rs: list[Any] = []
    krylov_calls: list[str] = []

    class _FakeML:
        def __init__(self, mat: sp.spmatrix) -> None:
            d = mat.tocsr().diagonal()
            self._inv_d = np.where(np.abs(d) > 0.0, 1.0 / d, 1.0)
            self._n = mat.shape[0]

        def aspreconditioner(self, cycle: str = "V") -> sp.linalg.LinearOperator:
            assert cycle == "V"
            return sp.linalg.LinearOperator(
                (self._n, self._n), matvec=lambda r: self._inv_d * r, dtype=np.float64
            )

    fake_pyamg = types.SimpleNamespace(
        smoothed_aggregation_solver=lambda A, B=None: (captured_sa.append((A, B)), _FakeML(A))[1],
        ruge_stuben_solver=lambda A: (captured_rs.append(A), _FakeML(A))[1],
    )
    monkeypatch.setattr(imp_pc, "_try_import_pyamg", lambda: fake_pyamg)

    orig_minres = imp_pc.preconditioned_minres
    orig_cg = imp_pc.preconditioned_cg

    def _spy_minres(*a: Any, **kw: Any) -> Any:
        krylov_calls.append("minres")
        return orig_minres(*a, **kw)

    def _spy_cg(*a: Any, **kw: Any) -> Any:
        krylov_calls.append("pcg")
        return orig_cg(*a, **kw)

    monkeypatch.setattr(imp_pc, "preconditioned_minres", _spy_minres)
    monkeypatch.setattr(imp_pc, "preconditioned_cg", _spy_cg)

    stepper_minres = ImplicitNewmarkStepper(
        ops_free,
        dt=1.0e-7,
        implicit_solver="minres",
        implicit_precond="amg",
        implicit_tol=1e-11,
        device=CPU_DEVICE,
    )
    assert len(captured_sa) == 1
    A_sa, B_sa = captured_sa[0]
    assert isinstance(A_sa, sp.bsr_matrix)
    assert A_sa.blocksize == (3, 3)
    assert B_sa is not None and B_sa.shape == (ops_free.n_solid_dofs, 6)
    np.testing.assert_allclose(B_sa.T @ B_sa, np.eye(6), rtol=0.0, atol=1e-13)
    assert "MINRES" in stepper_minres.linear_solver_description
    assert "BSR-3x3 AMG" in stepper_minres.linear_solver_description
    stepper_minres.step(0.0)
    assert krylov_calls == ["minres"]
    assert stepper_minres.all_finite()

    # 3. Partial roller BCs (non-block-aligned free_s_idx) gracefully fall back to scalar CSR
    cfg_roller = _solid_3d_cfg(degree=1, nx=3, ny=2, nz=3, implicit_solver="pcg", device="cpu")
    ops_roller = assemble_sparse_operators(build_problem(cfg_roller))
    captured_sa.clear()
    krylov_calls.clear()
    stepper_roller = ImplicitNewmarkStepper(
        ops_roller,
        dt=1.0e-7,
        implicit_solver="pcg",
        implicit_precond="amg",
        implicit_tol=1e-11,
        device=CPU_DEVICE,
    )
    assert len(captured_sa) == 1
    A_rol, B_rol = captured_sa[0]
    assert isinstance(A_rol, sp.csr_matrix)
    assert B_rol is not None and B_rol.shape[0] == ops_roller.n_solid_dofs
    assert "PCG" in stepper_roller.linear_solver_description
    stepper_roller.step(0.0)
    assert krylov_calls == ["pcg"]
    assert stepper_roller.all_finite()

    # 4. Coupled 3D fluid-solid passes BSR-(3,3) + B for free solid and ruge_stuben for Schur
    cfg_coup = _coupled_3d_cfg(nx=2, ny_s=1, ny_f=1, nz=2, lossless=True)
    ops_coup = assemble_sparse_operators(build_problem(cfg_coup))
    captured_sa.clear()
    captured_rs.clear()
    stepper_coup = ImplicitNewmarkStepper(
        ops_coup,
        dt=1.0e-7,
        implicit_solver="minres",
        implicit_precond="amg",
        implicit_tol=1e-11,
        device=CPU_DEVICE,
    )
    assert len(captured_sa) == 1 and len(captured_rs) == 1
    A_cs, B_cs = captured_sa[0]
    assert isinstance(A_cs, sp.bsr_matrix) and A_cs.blocksize == (3, 3)
    assert B_cs is not None and B_cs.shape == (ops_coup.n_solid_dofs, 6)
    stepper_coup.step(0.0)
    assert stepper_coup.all_finite()


def test_block_jacobi_inv_peak_ram_within_1_2x_matrix_size() -> None:
    """build_nodal_block_jacobi_inv peak host RAM stays <= 1.2x As size (WS6.2 memory gate)."""
    import tracemalloc

    rng = np.random.default_rng(123)
    n_nodes = 5000
    dim = 3
    ns = n_nodes * dim
    offsets = np.arange(-40, 41)
    diags = [rng.standard_normal(ns) * 0.01 for _ in offsets]
    As = sp.diags(diags, offsets, shape=(ns, ns), format="csr")
    As = (As + As.T) * 0.5 + sp.eye(ns, format="csr") * 10.0
    As.sort_indices()
    as_bytes = As.data.nbytes + As.indices.nbytes + As.indptr.nbytes

    tracemalloc.start()
    M_inv = build_nodal_block_jacobi_inv(As, dim=dim)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak <= 1.2 * as_bytes, (
        f"build_nodal_block_jacobi_inv peak RAM {peak / 1e6:.2f} MB exceeded "
        f"1.2x As ({1.2 * as_bytes / 1e6:.2f} MB)"
    )
    # Verify exact 3x3 block inverse on sampled nodes
    for nid in (0, 123, n_nodes - 1):
        sl = slice(3 * nid, 3 * nid + 3)
        blk = As[sl, sl].toarray()
        inv_blk = M_inv[sl, sl].toarray()
        np.testing.assert_allclose(blk @ inv_blk, np.eye(3), rtol=0.0, atol=1e-12)

    # Also verify partial Dirichlet elimination (roller BCs) stays well under 1.2x As
    free_s_idx = np.delete(np.arange(ns, dtype=np.int64), np.arange(0, ns, 17))
    As_sub = As[free_s_idx][:, free_s_idx].tocsr()
    as_sub_bytes = As_sub.data.nbytes + As_sub.indices.nbytes + As_sub.indptr.nbytes

    tracemalloc.start()
    M_inv_sub = build_nodal_block_jacobi_inv(As_sub, dim=dim, free_s_idx=free_s_idx)
    _, peak_sub = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak_sub <= 1.2 * as_sub_bytes
    assert M_inv_sub.shape == As_sub.shape


def test_gpu_escalation_records_device_fallback_cpu_unit() -> None:
    """IMP-F002: escalating from a GPU active_device to CPU spilu GMRES appends to fallbacks."""
    n = 18
    A = sp.diags(
        [np.full(n - 1, -0.2), np.full(n, 4.0), np.full(n - 1, -0.2)],
        [-1, 0, 1],
        format="csr",
    )
    solver = AdaptiveImplicitLinearSolver(
        As=A,
        Ap=None,
        C_eq=None,
        dim=3,
        solver_mode="pcg",
        precond_mode="auto",
        tol=1e-12,
        device=CPU_DEVICE,
    )
    # Control: CPU->CPU escalation does not log a GPU->CPU device-migration fallback
    b = np.ones(n, dtype=np.float64)
    solver._escalate_and_resolve(b)
    assert solver.fallbacks == []

    # Simulated GPU->CPU escalation records the device migration in fallbacks
    solver_gpu = AdaptiveImplicitLinearSolver(
        As=A,
        Ap=None,
        C_eq=None,
        dim=3,
        solver_mode="pcg",
        precond_mode="auto",
        tol=1e-12,
        device=CPU_DEVICE,
    )
    solver_gpu._mode = "gpu_pcg"
    solver_gpu.device_label = "cuda:0"
    assert solver_gpu.active_device == "cuda:0"
    sol = solver_gpu._escalate_and_resolve(b)
    assert np.isfinite(sol).all()
    assert solver_gpu.active_device == "cpu"
    assert any("cuda:0" in msg and "Escalated" in msg for msg in solver_gpu.fallbacks)


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")
def test_gpu_escalation_records_device_fallback() -> None:
    """IMP-F002 (live GPU): coarse-dt GPU->CPU escalation records fallback in runtime['fallbacks']."""
    gpu_dev = select_device("cuda:0", log_func=None)
    cfg = _coupled_3d_cfg(
        observable="pressure",
        implicit_solver="minres",
        implicit_precond="auto",
        device="cuda:0",
        Lx=0.030,
        Lz=0.030,
        h_s=0.001,
        h_f=0.003,
        nx=4,
        ny_s=2,
        ny_f=3,
        nz=4,
        dt=5.0e-7,
        duration=4.0e-6,
    )
    res = solve_implicit(build_problem(cfg), device=gpu_dev, quiet=True)
    assert res.runtime["escalated"] is True
    assert res.runtime["device"] == "cpu"
    assert any("cuda:0" in msg for msg in res.runtime["fallbacks"])


def test_implicit_nonfinite_state_aborts_before_vtk_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FAULT-F002: non-finite implicit state raises NonFiniteStateError before vtk_writer.write_step."""
    from wavesimfem.errors import NonFiniteStateError

    cfg = _solid_3d_cfg(
        degree=1,
        nx=2,
        ny=1,
        nz=2,
        implicit_solver="direct",
        device="cpu",
        dt=1.0e-7,
        duration=3.0e-7,
    )
    model = build_problem(cfg)
    ops = assemble_sparse_operators(model)

    written_steps: list[int] = []

    class _SpyVTK:
        def write_step(self, step_idx: int, t_now: float, **kw: Any) -> None:
            for arr in kw.values():
                if arr is not None:
                    assert np.isfinite(arr).all(), f"NaN reached VTK writer at step {step_idx}"
            written_steps.append(step_idx)

    orig_step = ImplicitNewmarkStepper.step

    def _poison_step(self: ImplicitNewmarkStepper, t: float, dt: float | None = None) -> None:
        orig_step(self, t, dt)
        if t > 0.0:
            self.u[0] = np.nan

    monkeypatch.setattr(ImplicitNewmarkStepper, "step", _poison_step)
    with pytest.raises(NonFiniteStateError):
        solve_implicit(model, ops, device=CPU_DEVICE, quiet=True, vtk_writer=_SpyVTK())
    assert 0 in written_steps and 2 not in written_steps


def test_preconditioned_minres_singular_breakdown_no_nan() -> None:
    """Singular breakdown (gbar=0, beta=0) must exit cleanly without 0*inf NaN corruption."""
    A = np.diag([0.0, 1.0])
    b = np.array([1.0, 0.0])
    x, iters, rel, converged = preconditioned_minres(
        lambda u: A @ u, b, precond=lambda r: 1e20 * r, maxiter=5
    )
    assert converged is False
    assert iters == 1
    assert np.isfinite(x).all()
    assert np.isfinite(rel) and rel == pytest.approx(1.0)
