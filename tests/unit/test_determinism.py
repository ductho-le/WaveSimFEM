"""Exact bit-determinism tests across every WaveSimFEM engine on CPU and CUDA (WS5.7).

Every engine runs identical inputs twice in sequence and asserts exact
bit-identity (``np.array_equal``) on all sensor histories (and gradients for
the 3D adjoint engine), confirming deterministic execution with zero
non-deterministic floating-point atomics on outputs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.device import is_cupy_available
from wavesimfem.geometry_spec import parse_irregular_spec
from wavesimfem.materials import structure_from_config
from wavesimfem.matrix_free import (
    build_matrix_free_model,
    build_matrix_free_model_3d,
    solve_matrix_free,
)
from wavesimfem.matrix_free.mpi_3d import run_local_mpi_3d
from wavesimfem.matrix_free.unstructured_hex3d import (
    build_unstructured_hex_model_3d,
    solve_unstructured_hex_3d,
)
from wavesimfem.meshing import MeshQualityReport, UnstructuredMesh
from wavesimfem.solvers import build_problem, solve_explicit_csr, solve_implicit


def _cfg_2d(engine: str = "matrix_free", *, solver_type: str = "explicit") -> dict[str, Any]:
    solver_block: dict[str, Any] = {
        "type": solver_type,
        "engine": engine,
        "integrator": "rk4",
        "CFL": 0.5,
        "dt": 1.5e-8,
        "duration": 3.0e-7,
        "device": "cpu",
        "record_energy": True,
    }
    if engine == "matrix_free":
        solver_block["step_bound"] = "certified"
    return parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 2, "sensing_length": 0.016, "absorb_length": 0.002},
            "structure": {
                "mode": "N_layers",
                "layers": [
                    {
                        "name": "water",
                        "thickness": 0.003,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                    {
                        "name": "plate",
                        "thickness": 0.002,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                ],
            },
            "mesh": {"degree": 2, "quadrature": "gll", "nx": 10, "ny_per_region": [2, 2]},
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "traction_max": 1.0e6,
                "source_x": 0.006,
                "excitation_width": 0.0025,
                "source_fx": 0.2,
                "source_fy": -1.0,
            },
            "sensors": {
                "observable": "displacement",
                "n_sensors": 4,
                "sensor_offset": 0.004,
                "sensor_pitch": 0.002,
                "sensor_y": 0.005,
            },
            "absorbing_boundaries": {"alpha": 2.0e5, "beta": 0.0},
            "solver": solver_block,
            "postprocess": {"run_postprocess": False},
            "output": {"write_vtk": False, "quick_plot": False},
        }
    )


def _cfg_3d(
    engine: str = "matrix_free",
    *,
    solver_type: str = "explicit",
    nx: int = 4,
    nz: int = 4,
    ny: int = 2,
    degree: int = 2,
    n_steps: int = 12,
    dt: float = 2.0e-8,
) -> dict[str, Any]:
    solver_block: dict[str, Any] = {
        "type": solver_type,
        "dt": dt,
        "duration": dt * n_steps,
        "device": "cpu",
        "record_energy": False,
    }
    if solver_type == "explicit":
        solver_block.update(
            {
                "engine": engine,
                "integrator": "rk4",
                "CFL": 0.5,
            }
        )
        if engine == "matrix_free":
            solver_block["step_bound"] = "certified"
    else:
        solver_block.update(
            {
                "implicit_solver": "pcg",
                "implicit_precond": "block_jacobi",
                "implicit_tol": 1.0e-10,
            }
        )
    return parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.016,
                "absorb_length": 0.0,
                "sensing_width": 0.016,
                "absorb_width": 0.0,
            },
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "aluminum",
                    "thickness": 0.004,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70.0e9,
                    "nu": 0.33,
                },
            },
            "mesh": {
                "degree": degree,
                "quadrature": "gll",
                "nx": nx,
                "nz": nz,
                "ny_per_region": [ny],
            },
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "traction_max": 1.0e6,
                "source_x": 0.004,
                "source_z": 0.008,
                "excitation_width": 0.003,
                "source_fx": 0.3,
                "source_fy": -1.0,
                "source_fz": 0.1,
                "source_boundary": "top",
            },
            "sensors": {
                "observable": "displacement",
                "n_sensors": 3,
                "sensor_offset": 0.003,
                "sensor_pitch": 0.002,
                "sensor_y": 0.004,
                "sensor_z": 0.008,
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "solver": solver_block,
            "postprocess": {"run_postprocess": False},
            "output": {"write_vtk": False, "quick_plot": False},
        }
    )


def _synthetic_hex27_mesh(
    nx: int = 2,
    ny: int = 2,
    nz: int = 2,
    *,
    lx: float = 0.012,
    ly: float = 0.008,
    lz: float = 0.012,
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> UnstructuredMesh:
    """Build a pure-NumPy Gmsh-ordered Hex27 (Q2) structured box UnstructuredMesh."""
    # Exact Gmsh type-12 Hex27 local (ix, iy, iz) in {0, 1, 2}^3
    gmsh_hex27_ijk = [
        (0, 0, 0),
        (2, 0, 0),
        (2, 2, 0),
        (0, 2, 0),
        (0, 0, 2),
        (2, 0, 2),
        (2, 2, 2),
        (0, 2, 2),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (2, 1, 0),
        (2, 0, 1),
        (1, 2, 0),
        (2, 2, 1),
        (0, 2, 1),
        (1, 0, 2),
        (0, 1, 2),
        (2, 1, 2),
        (1, 2, 2),
        (1, 1, 0),
        (1, 0, 1),
        (0, 1, 1),
        (2, 1, 1),
        (1, 2, 1),
        (1, 1, 2),
        (1, 1, 1),
    ]
    # Gmsh type-10 Quad9 local (ia, ib) in {0, 1, 2}^2
    gmsh_quad9_ab = [
        (0, 0),
        (2, 0),
        (2, 2),
        (0, 2),
        (1, 0),
        (2, 1),
        (1, 2),
        (0, 1),
        (1, 1),
    ]
    Nx, Ny, Nz = 2 * nx + 1, 2 * ny + 1, 2 * nz + 1
    xs = shift[0] + np.linspace(0.0, lx, Nx)
    ys = shift[1] + np.linspace(0.0, ly, Ny)
    zs = shift[2] + np.linspace(0.0, lz, Nz)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    nodes = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]).astype(np.float64)

    def nid(ix: int, iy: int, iz: int) -> int:
        return (ix * Ny + iy) * Nz + iz

    cells = []
    for ex in range(nx):
        for ey in range(ny):
            for ez in range(nz):
                cells.append(
                    [nid(2 * ex + di, 2 * ey + dj, 2 * ez + dk) for di, dj, dk in gmsh_hex27_ijk]
                )
    cells_arr = np.asarray(cells, dtype=np.int64)

    # Top face (iy = Ny - 1, tag 101) and bottom face (iy = 0, tag 102)
    facets = []
    ftags = []
    for ex in range(nx):
        for ez in range(nz):
            facets.append([nid(2 * ex + da, Ny - 1, 2 * ez + db) for da, db in gmsh_quad9_ab])
            ftags.append(101)
            facets.append([nid(2 * ex + da, 0, 2 * ez + db) for da, db in gmsh_quad9_ab])
            ftags.append(102)
    facets_arr = np.asarray(facets, dtype=np.int64)
    ftags_arr = np.asarray(ftags, dtype=np.int32)
    pgs = {"solid": (3, 1), "top": (2, 101), "bottom": (2, 102)}
    h_min = min(lx / nx, ly / ny, lz / nz)
    h_max = max(lx / nx, ly / ny, lz / nz)
    quality = MeshQualityReport(
        cell_type="hex27",
        degree=2,
        n_nodes=len(nodes),
        n_cells=len(cells_arr),
        n_facets=len(facets_arr),
        h_min=h_min,
        h_max=h_max,
        min_jacobian=1.0,
        bbox=(
            float(xs[0]),
            float(xs[-1]),
            float(ys[0]),
            float(ys[-1]),
            float(zs[0]),
            float(zs[-1]),
        ),
        physical_groups=pgs,
        dim=3,
    )
    return UnstructuredMesh(
        nodes=nodes,
        cell_type="hex27",
        degree=2,
        cells=cells_arr,
        cell_tags=np.ones(len(cells_arr), dtype=np.int32),
        facets=facets_arr,
        facet_tags=ftags_arr,
        physical_groups=pgs,
        quality=quality,
        source_description="synthetic_hex27",
        physical_groups_by_dim={(2, "top"): 101, (2, "bottom"): 102, (3, "solid"): 1},
        dim=3,
        facet_type="quad9",
    )


def _uhex_model_from_mesh(
    mesh: UnstructuredMesh,
    *,
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
    precision: str = "double",
    engine: str = "matrix_free",
) -> Any:
    sx, sy, sz = shift
    solver_block: dict[str, Any] = {
        "type": "explicit",
        "engine": engine,
        "integrator": "rk4",
        "CFL": 0.5,
        "dt": 2.0e-8,
        "duration": 2.0e-7,
        "device": "cpu",
        "precision": precision,
        "record_energy": False,
    }
    if engine == "matrix_free":
        solver_block["step_bound"] = "certified"
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "solid",
                        "physical_tag": 1,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    }
                ],
            },
            "mesh": {"source": "msh", "file": "synthetic.msh", "element_type": "hex", "degree": 2},
            "solid_boundaries": {"bottom": "fixed"},
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 300.0e3,
                "traction_max": 1.0e6,
                "source_physical_group": "top",
                "source_center": [sx + 0.006, sy + 0.008, sz + 0.006],
                "excitation_width": 0.004,
                "source_fx": 0.0,
                "source_fy": -1.0,
                "source_fz": 0.0,
            },
            "sensors": {
                "observable": "displacement",
                "region": "solid",
                "points": [
                    [sx + 0.004, sy + 0.006, sz + 0.006],
                    [sx + 0.008, sy + 0.006, sz + 0.006],
                ],
                "sample_rate": "50 MHz",
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "solver": solver_block,
            "postprocess": {"run_postprocess": False},
            "output": {"write_vtk": False, "quick_plot": False},
        }
    )
    summary = structure_from_config(cfg)
    spec = parse_irregular_spec(cfg, summary["all_regions"])
    return build_unstructured_hex_model_3d(cfg, summary, spec, mesh)


def _extract_histories(res: Any) -> dict[str, np.ndarray]:
    if hasattr(res, "histories"):
        return {k: np.asarray(v) for k, v in res.histories.items()}
    return {
        k: np.asarray(v)
        for k, v in (
            ("sensor_data_x", getattr(res, "sensor_data_x", None)),
            ("sensor_data_y", getattr(res, "sensor_data_y", None)),
            ("sensor_data_z", getattr(res, "sensor_data_z", None)),
        )
        if v is not None
    }


def _assert_bit_identical(r1: Any, r2: Any) -> None:
    h1 = _extract_histories(r1)
    h2 = _extract_histories(r2)
    assert sorted(h1) == sorted(h2)
    found_nonzero = False
    for k, a in h1.items():
        b = h2[k]
        assert np.isfinite(a).all()
        assert np.array_equal(a, b), f"{k} differed between identical runs"
        if a.size and float(np.max(np.abs(a))) > 0.0:
            found_nonzero = True
    assert found_nonzero, "Expected non-zero wavefield signal"
    e1 = getattr(r1, "fluid_energy", None)
    e2 = getattr(r2, "fluid_energy", None)
    if e1 is not None and e2 is not None and np.asarray(e1).size > 0:
        a1 = np.asarray(e1)
        a2 = np.asarray(e2)
        assert np.isfinite(a1).all()
        assert np.array_equal(a1, a2), "fluid_energy differed between identical runs"


@pytest.mark.ci
def test_determinism_mf_2d_cpu() -> None:
    cfg = _cfg_2d("matrix_free")
    model = build_matrix_free_model(cfg, structure_from_config(cfg))
    r1 = solve_matrix_free(model, device="cpu", quiet=True)
    r2 = solve_matrix_free(model, device="cpu", quiet=True)
    _assert_bit_identical(r1, r2)


@pytest.mark.gpu
def test_determinism_mf_2d_cuda() -> None:
    if not is_cupy_available():
        pytest.skip("CUDA device not available")
    cfg = _cfg_2d("matrix_free")
    model = build_matrix_free_model(cfg, structure_from_config(cfg))
    r1 = solve_matrix_free(model, device="cuda:0", quiet=True)
    r2 = solve_matrix_free(model, device="cuda:0", quiet=True)
    _assert_bit_identical(r1, r2)


@pytest.mark.ci
def test_determinism_mf_3d_cpu() -> None:
    cfg = _cfg_3d("matrix_free")
    model = build_matrix_free_model_3d(cfg, structure_from_config(cfg))
    r1 = solve_matrix_free(model, device="cpu", quiet=True)
    r2 = solve_matrix_free(model, device="cpu", quiet=True)
    _assert_bit_identical(r1, r2)


@pytest.mark.gpu
def test_determinism_mf_3d_cuda() -> None:
    if not is_cupy_available():
        pytest.skip("CUDA device not available")
    cfg = _cfg_3d("matrix_free")
    model = build_matrix_free_model_3d(cfg, structure_from_config(cfg))
    r1 = solve_matrix_free(model, device="cuda:0", quiet=True)
    r2 = solve_matrix_free(model, device="cuda:0", quiet=True)
    _assert_bit_identical(r1, r2)


@pytest.mark.ci
def test_determinism_csr_2d_cpu() -> None:
    cfg = _cfg_2d("csr")
    model = build_problem(cfg)
    r1 = solve_explicit_csr(model, device="cpu", quiet=True)
    r2 = solve_explicit_csr(model, device="cpu", quiet=True)
    _assert_bit_identical(r1, r2)


@pytest.mark.gpu
def test_determinism_csr_2d_cuda() -> None:
    if not is_cupy_available():
        pytest.skip("CUDA device not available")
    cfg = _cfg_2d("csr")
    model = build_problem(cfg)
    r1 = solve_explicit_csr(model, device="cuda:0", quiet=True)
    r2 = solve_explicit_csr(model, device="cuda:0", quiet=True)
    _assert_bit_identical(r1, r2)


def test_determinism_csr_3d_cpu() -> None:
    cfg = _cfg_3d("csr", nx=3, nz=3, ny=1, degree=1, n_steps=8)
    model = build_problem(cfg)
    r1 = solve_explicit_csr(model, device="cpu", quiet=True)
    r2 = solve_explicit_csr(model, device="cpu", quiet=True)
    _assert_bit_identical(r1, r2)


@pytest.mark.gpu
def test_determinism_csr_3d_cuda() -> None:
    if not is_cupy_available():
        pytest.skip("CUDA device not available")
    cfg = _cfg_3d("csr", nx=3, nz=3, ny=1, degree=2, n_steps=8)
    model = build_problem(cfg)
    r1 = solve_explicit_csr(model, device="cuda:0", quiet=True)
    r2 = solve_explicit_csr(model, device="cuda:0", quiet=True)
    _assert_bit_identical(r1, r2)


def test_determinism_uhex_3d_cpu() -> None:
    mesh = _synthetic_hex27_mesh()
    model = _uhex_model_from_mesh(mesh)
    r1 = solve_unstructured_hex_3d(model, device="cpu", quiet=True)
    r2 = solve_unstructured_hex_3d(model, device="cpu", quiet=True)
    _assert_bit_identical(r1, r2)


@pytest.mark.gpu
def test_determinism_uhex_3d_cuda() -> None:
    if not is_cupy_available():
        pytest.skip("CUDA device not available")
    mesh = _synthetic_hex27_mesh()
    model = _uhex_model_from_mesh(mesh)
    r1 = solve_unstructured_hex_3d(model, device="cuda:0", quiet=True)
    r2 = solve_unstructured_hex_3d(model, device="cuda:0", quiet=True)
    _assert_bit_identical(r1, r2)


@pytest.mark.ci
def test_determinism_mpi_2x2_cpu() -> None:
    cfg = _cfg_3d("matrix_free", nx=4, nz=4, ny=1, degree=2, n_steps=8)
    r1 = run_local_mpi_3d(cfg, mpi_grid=(2, 2), device="cpu", quiet=True)
    r2 = run_local_mpi_3d(cfg, mpi_grid=(2, 2), device="cpu", quiet=True)
    _assert_bit_identical(r1, r2)


@pytest.mark.gpu
def test_determinism_mpi_2x2_cuda() -> None:
    if not is_cupy_available():
        pytest.skip("CUDA device not available")
    cfg = _cfg_3d("matrix_free", nx=4, nz=4, ny=1, degree=2, n_steps=8)
    r1 = run_local_mpi_3d(cfg, mpi_grid=(2, 2), device="cuda:0", quiet=True)
    r2 = run_local_mpi_3d(cfg, mpi_grid=(2, 2), device="cuda:0", quiet=True)
    _assert_bit_identical(r1, r2)


def test_determinism_implicit_3d_cpu() -> None:
    cfg = _cfg_3d("csr", solver_type="implicit", nx=3, nz=3, ny=1, degree=1, n_steps=6, dt=5.0e-8)
    model = build_problem(cfg)
    r1 = solve_implicit(model, device="cpu", quiet=True)
    r2 = solve_implicit(model, device="cpu", quiet=True)
    _assert_bit_identical(r1, r2)


@pytest.mark.gpu
def test_determinism_implicit_3d_cuda() -> None:
    if not is_cupy_available():
        pytest.skip("CUDA device not available")
    cfg = _cfg_3d("csr", solver_type="implicit", nx=3, nz=3, ny=1, degree=1, n_steps=6, dt=5.0e-8)
    model = build_problem(cfg)
    r1 = solve_implicit(model, device="cuda:0", quiet=True)
    r2 = solve_implicit(model, device="cuda:0", quiet=True)
    _assert_bit_identical(r1, r2)


def _run_adjoint_pair(device: str) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    torch = pytest.importorskip("torch")
    from wavesimfem.autograd import DifferentiableWaveSolver

    cfg = _cfg_3d("matrix_free", nx=4, nz=4, ny=1, degree=2, n_steps=8, dt=2.0e-8)
    model = build_matrix_free_model_3d(cfg, structure_from_config(cfg))
    solver = DifferentiableWaveSolver(
        model, device=device, backend="matrix_free", checkpoint_every=4
    )
    results = []
    for _ in range(2):
        stiff = torch.tensor([1.05], dtype=torch.float64, requires_grad=True)
        dens = torch.tensor([0.97], dtype=torch.float64, requires_grad=True)
        out = solver.forward(stiffness_scale=stiff, density_scale=dens)
        loss = (out**2).sum()
        loss.backward()
        assert stiff.grad is not None and dens.grad is not None
        results.append(
            (
                out.detach().cpu().numpy().copy(),
                stiff.grad.detach().cpu().numpy().copy(),
                dens.grad.detach().cpu().numpy().copy(),
            )
        )
    return results[0], results[1]


def test_determinism_adjoint_3d_cpu() -> None:
    (o1, gs1, gd1), (o2, gs2, gd2) = _run_adjoint_pair("cpu")
    assert np.max(np.abs(o1)) > 0.0
    assert np.array_equal(o1, o2)
    assert np.array_equal(gs1, gs2)
    assert np.array_equal(gd1, gd2)


@pytest.mark.gpu
def test_determinism_adjoint_3d_cuda() -> None:
    if not is_cupy_available():
        pytest.skip("CUDA device not available")
    (o1, gs1, gd1), (o2, gs2, gd2) = _run_adjoint_pair("cuda:0")
    assert np.max(np.abs(o1)) > 0.0
    assert np.array_equal(o1, o2)
    assert np.array_equal(gs1, gs2)
    assert np.array_equal(gd1, gd2)


def _cfg_3d_coupled_energy(
    engine: str = "matrix_free", *, nx: int = 8, nz: int = 4
) -> dict[str, Any]:
    solver_block: dict[str, Any] = {
        "type": "explicit",
        "engine": engine,
        "integrator": "rk4",
        "CFL": 0.5,
        "dt": 1.5e-8,
        "duration": 1.5e-7,
        "device": "cpu",
        "record_energy": True,
    }
    if engine == "matrix_free":
        solver_block["step_bound"] = "certified"
    return parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.016,
                "absorb_length": 0.0,
                "sensing_width": 0.008,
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
                        "thickness": 0.008,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                ],
            },
            "mesh": {
                "degree": 2,
                "quadrature": "gll",
                "nx": nx,
                "nz": nz,
                "ny_per_region": [1, 4],
            },
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "bottom",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "traction_max": 1.0e6,
                "source_x": 0.008,
                "source_z": 0.004,
                "excitation_width": 0.003,
                "source_fx": 0.0,
                "source_fy": 1.0,
                "source_fz": 0.0,
            },
            "sensors": {
                "observable": "pressure",
                "region": "water",
                "n_sensors": 3,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
                "sensor_y": 0.005,
                "sensor_z": 0.004,
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "solver": solver_block,
            "postprocess": {"run_postprocess": False},
            "output": {"write_vtk": False, "quick_plot": False},
        }
    )


def test_determinism_mf_3d_coupled_energy_cpu() -> None:
    """CU3-F001: coupled 3D MF histories and fluid_energy are bit-exact on CPU."""
    cfg = _cfg_3d_coupled_energy("matrix_free", nx=4, nz=2)
    model = build_matrix_free_model_3d(cfg, structure_from_config(cfg))
    r1 = solve_matrix_free(model, device="cpu", quiet=True)
    r2 = solve_matrix_free(model, device="cpu", quiet=True)
    assert float(np.max(np.abs(r1.fluid_energy))) > 0.0
    _assert_bit_identical(r1, r2)


@pytest.mark.gpu
def test_determinism_mf_3d_coupled_energy_cuda() -> None:
    """CU3-F001: coupled 3D MF histories and multi-block fluid_energy are bit-exact on CUDA."""
    if not is_cupy_available():
        pytest.skip("CUDA device not available")
    cfg = _cfg_3d_coupled_energy("matrix_free", nx=8, nz=4)
    model = build_matrix_free_model_3d(cfg, structure_from_config(cfg))
    r1 = solve_matrix_free(model, device="cuda:0", quiet=True)
    r2 = solve_matrix_free(model, device="cuda:0", quiet=True)
    assert float(np.max(np.abs(r1.fluid_energy))) > 0.0
    _assert_bit_identical(r1, r2)


@pytest.mark.gpu
def test_determinism_csr_3d_coupled_energy_cuda() -> None:
    """GPU-F004: coupled 3D CSR histories and multi-block fluid_energy are bit-exact on CUDA."""
    if not is_cupy_available():
        pytest.skip("CUDA device not available")
    cfg = _cfg_3d_coupled_energy("csr", nx=4, nz=4)
    model = build_problem(cfg)
    r1 = solve_explicit_csr(model, device="cuda:0", quiet=True)
    r2 = solve_explicit_csr(model, device="cuda:0", quiet=True)
    assert float(np.max(np.abs(r1.fluid_energy))) > 0.0
    _assert_bit_identical(r1, r2)
