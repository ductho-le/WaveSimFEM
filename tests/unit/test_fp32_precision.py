"""FP32 accuracy vs FP64 across engines on mm-scale, m-scale, and +1000 m translated meshes (WS5.4).

Verifies the precision policy (Gate G1 FP32 tolerance ``<= 1e-5`` relative L_inf):
  - Coordinates, Jacobians, energies, bounds, and sensor weights stay in FP64
    (or centered local coordinates) so translating an unstructured mesh by
    ``+1000 m`` never introduces single-precision catastrophic cancellation.
  - Both mm-scale ultrasonic meshes and m-scale geophysical/structural meshes
    stay within ``<= 1e-5`` of CPU/GPU FP64 across structured 2D/3D MF, CSR,
    curved Hex3D, and MPI ``LocalMPIComm``.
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
from wavesimfem.solvers import build_problem, solve_explicit_csr
from wavesimfem.unstructured_ops import build_unstructured_model
from wavesimfem.unstructured_ops_3d import build_unstructured_model_3d

FP32_RTOL = 1.0e-5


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


def _assert_fp32_matches_fp64(ref_f64: Any, got_f32: Any, *, tol: float = FP32_RTOL) -> None:
    h64 = _extract_histories(ref_f64)
    h32 = _extract_histories(got_f32)
    assert sorted(h64) == sorted(h32)
    peak_vec = max((float(np.max(np.abs(a))) for a in h64.values() if a.size), default=0.0)
    assert peak_vec > 0.0, "Expected non-zero FP64 reference signal"
    for k, a in h64.items():
        b = h32[k]
        assert np.isfinite(b).all(), f"{k} has non-finite FP32 values"
        err = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) / max(
            peak_vec, 1.0e-30
        )
        assert err <= tol, f"{k} FP32 vs FP64 rel_Linf={err:.3e} > {tol:.1e}"


def _scaled_2d_cfg(
    scale: float, *, engine: str = "matrix_free", precision: str = "double"
) -> dict[str, Any]:
    """Build a 2D aluminum plate config scaled by ``scale`` (1.0=mm-scale, 1000.0=m-scale)."""
    dt = 2.0e-8 * scale
    solver_block: dict[str, Any] = {
        "type": "explicit",
        "engine": engine,
        "integrator": "rk4",
        "CFL": 0.5,
        "dt": dt,
        "duration": dt * 15,
        "device": "cpu",
        "precision": precision,
        "record_energy": False,
    }
    if engine == "matrix_free":
        solver_block["step_bound"] = "certified"
    return parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 2,
                "sensing_length": 0.016 * scale,
                "absorb_length": 0.002 * scale,
            },
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "aluminum",
                    "thickness": 0.003 * scale,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70.0e9,
                    "nu": 0.33,
                },
            },
            "mesh": {"degree": 2, "quadrature": "gll", "nx": 10, "ny_per_region": [2]},
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 400.0e3 / scale,
                "traction_max": 1.0e6,
                "source_x": 0.006 * scale,
                "excitation_width": 0.0025 * scale,
                "source_fx": 0.0,
                "source_fy": -1.0,
            },
            "sensors": {
                "observable": "displacement",
                "n_sensors": 4,
                "sensor_offset": 0.004 * scale,
                "sensor_pitch": 0.002 * scale,
                "sensor_y": 0.003 * scale,
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "solver": solver_block,
            "postprocess": {"run_postprocess": False},
            "output": {"write_vtk": False, "quick_plot": False},
        }
    )


def _scaled_3d_cfg(
    scale: float, *, engine: str = "matrix_free", precision: str = "double"
) -> dict[str, Any]:
    """Build a 3D aluminum plate config scaled by ``scale`` (1.0=mm-scale, 1000.0=m-scale)."""
    dt = 2.0e-8 * scale
    solver_block: dict[str, Any] = {
        "type": "explicit",
        "engine": engine,
        "integrator": "rk4",
        "CFL": 0.5,
        "dt": dt,
        "duration": dt * 12,
        "device": "cpu",
        "precision": precision,
        "record_energy": False,
    }
    if engine == "matrix_free":
        solver_block["step_bound"] = "certified"
    return parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.016 * scale,
                "absorb_length": 0.0,
                "sensing_width": 0.016 * scale,
                "absorb_width": 0.0,
            },
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "aluminum",
                    "thickness": 0.004 * scale,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70.0e9,
                    "nu": 0.33,
                },
            },
            "mesh": {"degree": 2, "quadrature": "gll", "nx": 4, "nz": 4, "ny_per_region": [2]},
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 400.0e3 / scale,
                "traction_max": 1.0e6,
                "source_x": 0.004 * scale,
                "source_z": 0.008 * scale,
                "excitation_width": 0.003 * scale,
                "source_fx": 0.0,
                "source_fy": -1.0,
                "source_fz": 0.0,
                "source_boundary": "top",
            },
            "sensors": {
                "observable": "displacement",
                "n_sensors": 3,
                "sensor_offset": 0.003 * scale,
                "sensor_pitch": 0.002 * scale,
                "sensor_y": 0.004 * scale,
                "sensor_z": 0.008 * scale,
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "solver": solver_block,
            "postprocess": {"run_postprocess": False},
            "output": {"write_vtk": False, "quick_plot": False},
        }
    )


def _synthetic_quad9_mesh(
    nx: int = 4,
    ny: int = 2,
    *,
    lx: float = 0.016,
    ly: float = 0.004,
    shift: tuple[float, float] = (0.0, 0.0),
) -> UnstructuredMesh:
    """Build a pure-NumPy Gmsh-ordered Quad9 (Q2) 2D box mesh shifted by ``shift``."""
    gmsh_q9 = [(0, 0), (2, 0), (2, 2), (0, 2), (1, 0), (2, 1), (1, 2), (0, 1), (1, 1)]
    Nx, Ny = 2 * nx + 1, 2 * ny + 1
    xs = shift[0] + np.linspace(0.0, lx, Nx)
    ys = shift[1] + np.linspace(0.0, ly, Ny)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    nodes = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64)

    def nid(ix: int, iy: int) -> int:
        return ix * Ny + iy

    cells = [
        [nid(2 * ex + da, 2 * ey + db) for da, db in gmsh_q9]
        for ex in range(nx)
        for ey in range(ny)
    ]
    facets = []
    ftags = []
    for ex in range(nx):
        facets.append([nid(2 * ex, Ny - 1), nid(2 * ex + 2, Ny - 1), nid(2 * ex + 1, Ny - 1)])
        ftags.append(101)
        facets.append([nid(2 * ex, 0), nid(2 * ex + 2, 0), nid(2 * ex + 1, 0)])
        ftags.append(102)
    pgs = {"solid": (2, 1), "top": (1, 101), "bottom": (1, 102)}
    quality = MeshQualityReport(
        cell_type="quad9",
        degree=2,
        n_nodes=len(nodes),
        n_cells=len(cells),
        n_facets=len(facets),
        h_min=min(lx / nx, ly / ny),
        h_max=max(lx / nx, ly / ny),
        min_jacobian=1.0,
        bbox=(float(xs[0]), float(xs[-1]), float(ys[0]), float(ys[-1])),
        physical_groups=pgs,
        dim=2,
    )
    return UnstructuredMesh(
        nodes=nodes,
        cell_type="quad9",
        degree=2,
        cells=np.asarray(cells, dtype=np.int64),
        cell_tags=np.ones(len(cells), dtype=np.int32),
        facets=np.asarray(facets, dtype=np.int64),
        facet_tags=np.asarray(ftags, dtype=np.int32),
        physical_groups=pgs,
        quality=quality,
        source_description="synthetic_quad9",
        physical_groups_by_dim={(1, "top"): 101, (1, "bottom"): 102, (2, "solid"): 1},
        dim=2,
        facet_type="line3",
    )


def _unstruct_2d_model(
    shift: tuple[float, float], scale: float = 1.0, *, precision: str = "double"
) -> Any:
    sx, sy = shift
    mesh = _synthetic_quad9_mesh(lx=0.016 * scale, ly=0.004 * scale, shift=shift)
    dt = 2.0e-8 * scale
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 2},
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
            "mesh": {"source": "msh", "file": "synthetic.msh", "element_type": "quad", "degree": 2},
            "solid_boundaries": {"bottom": "fixed"},
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 400.0e3 / scale,
                "traction_max": 1.0e6,
                "source_physical_group": "top",
                "source_center": [sx + 0.008 * scale, sy + 0.004 * scale],
                "excitation_width": 0.003 * scale,
                "source_fx": 0.0,
                "source_fy": -1.0,
            },
            "sensors": {
                "observable": "displacement",
                "region": "solid",
                "points": [
                    [sx + 0.004 * scale, sy + 0.003 * scale],
                    [sx + 0.012 * scale, sy + 0.003 * scale],
                ],
                "sample_rate": f"{50.0 / scale} MHz",
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "solver": {
                "type": "explicit",
                "engine": "csr",
                "integrator": "rk4",
                "CFL": 0.5,
                "dt": dt,
                "duration": dt * 12,
                "device": "cpu",
                "precision": precision,
                "record_energy": False,
            },
            "postprocess": {"run_postprocess": False},
            "output": {"write_vtk": False, "quick_plot": False},
        }
    )
    summary = structure_from_config(cfg)
    spec = parse_irregular_spec(cfg, summary["all_regions"])
    return build_unstructured_model(cfg, summary, spec, mesh)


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

    cells = [
        [nid(2 * ex + di, 2 * ey + dj, 2 * ez + dk) for di, dj, dk in gmsh_hex27_ijk]
        for ex in range(nx)
        for ey in range(ny)
        for ez in range(nz)
    ]
    facets = []
    ftags = []
    for ex in range(nx):
        for ez in range(nz):
            facets.append([nid(2 * ex + da, Ny - 1, 2 * ez + db) for da, db in gmsh_quad9_ab])
            ftags.append(101)
            facets.append([nid(2 * ex + da, 0, 2 * ez + db) for da, db in gmsh_quad9_ab])
            ftags.append(102)
    pgs = {"solid": (3, 1), "top": (2, 101), "bottom": (2, 102)}
    quality = MeshQualityReport(
        cell_type="hex27",
        degree=2,
        n_nodes=len(nodes),
        n_cells=len(cells),
        n_facets=len(facets),
        h_min=min(lx / nx, ly / ny, lz / nz),
        h_max=max(lx / nx, ly / ny, lz / nz),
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
        cells=np.asarray(cells, dtype=np.int64),
        cell_tags=np.ones(len(cells), dtype=np.int32),
        facets=np.asarray(facets, dtype=np.int64),
        facet_tags=np.asarray(ftags, dtype=np.int32),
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
) -> Any:
    sx, sy, sz = shift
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
            "solver": {
                "type": "explicit",
                "engine": "matrix_free",
                "integrator": "rk4",
                "step_bound": "certified",
                "CFL": 0.5,
                "dt": 2.0e-8,
                "duration": 2.0e-7,
                "device": "cpu",
                "precision": precision,
                "record_energy": False,
            },
            "postprocess": {"run_postprocess": False},
            "output": {"write_vtk": False, "quick_plot": False},
        }
    )
    summary = structure_from_config(cfg)
    spec = parse_irregular_spec(cfg, summary["all_regions"])
    return build_unstructured_hex_model_3d(cfg, summary, spec, mesh)


@pytest.mark.ci
@pytest.mark.parametrize("scale", [1.0, 1000.0], ids=["mm_scale", "m_scale"])
def test_fp32_precision_structured_2d_cpu(scale: float) -> None:
    c64 = _scaled_2d_cfg(scale, engine="matrix_free", precision="double")
    c32 = _scaled_2d_cfg(scale, engine="matrix_free", precision="single")
    r64 = solve_matrix_free(
        build_matrix_free_model(c64, structure_from_config(c64)), device="cpu", quiet=True
    )
    r32 = solve_matrix_free(
        build_matrix_free_model(c32, structure_from_config(c32)), device="cpu", quiet=True
    )
    _assert_fp32_matches_fp64(r64, r32)


@pytest.mark.gpu
@pytest.mark.parametrize("scale", [1.0, 1000.0], ids=["mm_scale", "m_scale"])
def test_fp32_precision_structured_2d_cuda(scale: float) -> None:
    if not is_cupy_available():
        pytest.skip("CUDA device not available")
    c64 = _scaled_2d_cfg(scale, engine="matrix_free", precision="double")
    c32 = _scaled_2d_cfg(scale, engine="matrix_free", precision="single")
    r64 = solve_matrix_free(
        build_matrix_free_model(c64, structure_from_config(c64)), device="cuda:0", quiet=True
    )
    r32 = solve_matrix_free(
        build_matrix_free_model(c32, structure_from_config(c32)), device="cuda:0", quiet=True
    )
    _assert_fp32_matches_fp64(r64, r32)


@pytest.mark.ci
@pytest.mark.parametrize("scale", [1.0, 1000.0], ids=["mm_scale", "m_scale"])
def test_fp32_precision_structured_3d_cpu(scale: float) -> None:
    c64 = _scaled_3d_cfg(scale, engine="matrix_free", precision="double")
    c32 = _scaled_3d_cfg(scale, engine="matrix_free", precision="single")
    r64 = solve_matrix_free(
        build_matrix_free_model_3d(c64, structure_from_config(c64)), device="cpu", quiet=True
    )
    r32 = solve_matrix_free(
        build_matrix_free_model_3d(c32, structure_from_config(c32)), device="cpu", quiet=True
    )
    _assert_fp32_matches_fp64(r64, r32)


@pytest.mark.gpu
@pytest.mark.parametrize("scale", [1.0, 1000.0], ids=["mm_scale", "m_scale"])
def test_fp32_precision_structured_3d_cuda(scale: float) -> None:
    if not is_cupy_available():
        pytest.skip("CUDA device not available")
    c64 = _scaled_3d_cfg(scale, engine="matrix_free", precision="double")
    c32 = _scaled_3d_cfg(scale, engine="matrix_free", precision="single")
    r64 = solve_matrix_free(
        build_matrix_free_model_3d(c64, structure_from_config(c64)), device="cuda:0", quiet=True
    )
    r32 = solve_matrix_free(
        build_matrix_free_model_3d(c32, structure_from_config(c32)), device="cuda:0", quiet=True
    )
    _assert_fp32_matches_fp64(r64, r32)


@pytest.mark.ci
@pytest.mark.parametrize("scale", [1.0, 1000.0], ids=["mm_scale", "m_scale"])
def test_fp32_precision_mpi_2x2_cpu(scale: float) -> None:
    c64 = _scaled_3d_cfg(scale, engine="matrix_free", precision="double")
    c32 = _scaled_3d_cfg(scale, engine="matrix_free", precision="single")
    r64 = run_local_mpi_3d(c64, mpi_grid=(2, 2), device="cpu", quiet=True)
    r32 = run_local_mpi_3d(c32, mpi_grid=(2, 2), device="cpu", quiet=True)
    _assert_fp32_matches_fp64(r64, r32)


@pytest.mark.gpu
@pytest.mark.parametrize("scale", [1.0, 1000.0], ids=["mm_scale", "m_scale"])
def test_fp32_precision_mpi_2x2_cuda(scale: float) -> None:
    if not is_cupy_available():
        pytest.skip("CUDA device not available")
    c64 = _scaled_3d_cfg(scale, engine="matrix_free", precision="double")
    c32 = _scaled_3d_cfg(scale, engine="matrix_free", precision="single")
    r64 = run_local_mpi_3d(c64, mpi_grid=(2, 2), device="cuda:0", quiet=True)
    r32 = run_local_mpi_3d(c32, mpi_grid=(2, 2), device="cuda:0", quiet=True)
    _assert_fp32_matches_fp64(r64, r32)


@pytest.mark.gpu
@pytest.mark.parametrize("scale", [1.0, 1000.0], ids=["mm_scale", "m_scale"])
def test_fp32_precision_csr_structured_cuda(scale: float) -> None:
    if not is_cupy_available():
        pytest.skip("CUDA device not available")
    c64 = _scaled_2d_cfg(scale, engine="csr", precision="double")
    c32 = _scaled_2d_cfg(scale, engine="csr", precision="single")
    r64 = solve_explicit_csr(build_problem(c64), device="cuda:0", quiet=True)
    r32 = solve_explicit_csr(build_problem(c32), device="cuda:0", quiet=True)
    _assert_fp32_matches_fp64(r64, r32)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("shift", "scale"),
    [((0.0, 0.0), 1.0), ((1000.0, 1000.0), 1.0), ((1000.0, 1000.0), 1000.0)],
    ids=["origin_mm", "translated_1000m_mm", "translated_1000m_m"],
)
def test_fp32_precision_unstructured_2d_csr_translated_cuda(
    shift: tuple[float, float], scale: float
) -> None:
    if not is_cupy_available():
        pytest.skip("CUDA device not available")
    model_orig = _unstruct_2d_model((0.0, 0.0), scale=scale, precision="double")
    model_shift = _unstruct_2d_model(shift, scale=scale, precision="single")
    r64 = solve_explicit_csr(model_orig, device="cuda:0", quiet=True)
    r32 = solve_explicit_csr(model_shift, device="cuda:0", quiet=True)
    _assert_fp32_matches_fp64(r64, r32)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "shift",
    [(0.0, 0.0, 0.0), (1000.0, 1000.0, 1000.0)],
    ids=["origin_mm", "translated_1000m_mm"],
)
def test_fp32_precision_uhex_3d_translated_cuda(shift: tuple[float, float, float]) -> None:
    """Curved Hex3D CUDA FP32 must stay <= 1e-5 of FP64 even on a +1000 m translated mm-scale mesh."""
    if not is_cupy_available():
        pytest.skip("CUDA device not available")
    mesh_orig = _synthetic_hex27_mesh(shift=(0.0, 0.0, 0.0))
    mesh_shift = _synthetic_hex27_mesh(shift=shift)
    m_orig = _uhex_model_from_mesh(mesh_orig, shift=(0.0, 0.0, 0.0), precision="double")
    m_shift = _uhex_model_from_mesh(mesh_shift, shift=shift, precision="single")
    r64 = solve_unstructured_hex_3d(m_orig, device="cuda:0", quiet=True)
    r32 = solve_unstructured_hex_3d(m_shift, device="cuda:0", quiet=True)
    _assert_fp32_matches_fp64(r64, r32)


@pytest.mark.gpu
def test_fp32_precision_unstructured_3d_csr_translated_cuda() -> None:
    """3D unstructured CSR CUDA FP32 on a +1000 m translated mm-scale Hex27 mesh stays <= 1e-5."""
    if not is_cupy_available():
        pytest.skip("CUDA device not available")
    shift = (1000.0, 1000.0, 1000.0)
    mesh_orig = _synthetic_hex27_mesh(shift=(0.0, 0.0, 0.0))
    mesh_shift = _synthetic_hex27_mesh(shift=shift)
    uhex_orig = _uhex_model_from_mesh(mesh_orig, shift=(0.0, 0.0, 0.0), precision="double")
    uhex_shift = _uhex_model_from_mesh(mesh_shift, shift=shift, precision="single")
    m_orig = build_unstructured_model_3d(
        uhex_orig.cfg, uhex_orig.summary, uhex_orig.spec, mesh_orig
    )
    m_shift = build_unstructured_model_3d(
        uhex_shift.cfg, uhex_shift.summary, uhex_shift.spec, mesh_shift
    )
    r64 = solve_explicit_csr(m_orig, device="cuda:0", quiet=True)
    r32 = solve_explicit_csr(m_shift, device="cuda:0", quiet=True)
    _assert_fp32_matches_fp64(r64, r32)
