"""Gate G2 analytical oracle: 3D cubic acoustic cavity eigenmode convergence orders.

Verifies 3-resolution eigenvalue convergence within +-0.3 of the exact theoretical
FEM/SEM superconvergence order:
  - 3D structured GLL Q1 -> O(h^2), Q2 -> O(h^4), Q3 -> O(h^6) for mode (1,1,1), k^2 = 3*pi^2.
  - 3D unstructured Tet15-CJT -> O(h^4) for mode (1,0,0), k^2 = pi^2.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from tests.verification.oracles._helpers import assert_convergence_order_band

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.geometry_spec import parse_irregular_spec
from wavesimfem.materials import _gll_1d, structure_from_config
from wavesimfem.matrix_free.cpu_3d import _apply_fluid_phys_op_3d
from wavesimfem.matrix_free.model_3d import build_matrix_free_model_3d
from wavesimfem.meshing import MeshQualityReport, UnstructuredMesh
from wavesimfem.sparse_ops import assemble_sparse_operators
from wavesimfem.unstructured_ops_3d import (
    assemble_unstructured_operators_3d,
    build_unstructured_model_3d,
)


def _cube_cavity_cfg(n_el: int, degree: int) -> dict:
    return parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 1.0e-4},
            "geometry": {
                "dimension": 3,
                "sensing_length": 1.0,
                "absorb_length": 0.0,
                "sensing_width": 1.0,
                "absorb_width": 0.0,
            },
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "Air",
                    "thickness": 1.0,
                    "material_model": "fluid",
                    "rho": 1.0,
                    "c": 1.0,
                },
            },
            "excitation": {
                "source_kind": "acoustic_volume",
                "source_amplitude": 0.0,
                "source_region": "Air",
                "f_center": 1.0,
                "excitation_width": 0.2,
                "source_x": 0.5,
                "source_z": 0.5,
            },
            "mesh": {
                "nx": n_el,
                "ny_per_region": [n_el],
                "nz": n_el,
                "degree": degree,
                "quadrature": "gll",
            },
            "sensors": {
                "observable": "pressure",
                "n_sensors": 2,
                "sensor_offset": 0.0,
                "sensor_pitch": 0.1,
                "sample_rate": 100.0,
            },
            "postprocess": {"run_postprocess": False},
            "output": {"quick_plot": False},
        }
    )


def _cube_split_tet10_mesh(n: int) -> UnstructuredMesh:
    """Build a Kuhn 6-tet-per-hex quadratic Tet10 mesh on [0, 1]^3 with n subdivisions/axis."""
    h = 1.0 / n
    nv_ax = n + 1
    xs = np.linspace(0.0, 1.0, nv_ax)
    gx, gy, gz = np.meshgrid(xs, xs, xs, indexing="ij")
    v_coords = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    def vid(i: int, j: int, k: int) -> int:
        return (i * nv_ax + j) * nv_ax + k

    kuhn = (
        ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)),
        ((0, 0, 0), (1, 0, 0), (1, 1, 1), (1, 0, 1)),
        ((0, 0, 0), (1, 0, 1), (1, 1, 1), (0, 0, 1)),
        ((0, 0, 0), (0, 1, 0), (1, 1, 1), (1, 1, 0)),
        ((0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 1, 1), (0, 0, 1), (1, 1, 1)),
    )
    tet4_list: list[tuple[int, int, int, int]] = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for t in kuhn:
                    v = [vid(i + dx, j + dy, k + dz) for dx, dy, dz in t]
                    p = v_coords[v]
                    if float(np.linalg.det(p[1:] - p[0])) < 0.0:
                        v[2], v[3] = v[3], v[2]
                    tet4_list.append((v[0], v[1], v[2], v[3]))

    edge_map: dict[tuple[int, int], int] = {}
    extra_pts: list[np.ndarray] = []
    n_base = len(v_coords)

    def mid_node(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        idx = edge_map.get(key)
        if idx is None:
            idx = n_base + len(extra_pts)
            edge_map[key] = idx
            extra_pts.append(0.5 * (v_coords[a] + v_coords[b]))
        return idx

    # Gmsh Tet10 edge ordering: (0,1), (1,2), (2,0), (0,3), (2,3), (1,3)
    tet10_cells = np.empty((len(tet4_list), 10), dtype=np.int64)
    for ci, (v0, v1, v2, v3) in enumerate(tet4_list):
        tet10_cells[ci] = [
            v0,
            v1,
            v2,
            v3,
            mid_node(v0, v1),
            mid_node(v1, v2),
            mid_node(v2, v0),
            mid_node(v0, v3),
            mid_node(v2, v3),
            mid_node(v1, v3),
        ]

    nodes = np.vstack([v_coords, np.asarray(extra_pts, dtype=np.float64)])
    tags = np.ones(len(tet10_cells), dtype=np.int32)
    empty_facets = np.empty((0, 6), dtype=np.int64)
    empty_ftags = np.empty((0,), dtype=np.int32)
    pgs = {"fluid": (3, 1)}
    report = MeshQualityReport(
        cell_type="tet10",
        degree=2,
        n_nodes=len(nodes),
        n_cells=len(tet10_cells),
        n_facets=0,
        h_min=h,
        h_max=math.sqrt(3.0) * h,
        min_jacobian=h**3 / 6.0,
        bbox=(0.0, 1.0, 0.0, 1.0, 0.0, 1.0),
        physical_groups=pgs,
        dim=3,
    )
    return UnstructuredMesh(
        nodes=nodes,
        cell_type="tet10",
        degree=2,
        cells=tet10_cells,
        cell_tags=tags,
        facets=empty_facets,
        facet_tags=empty_ftags,
        physical_groups=pgs,
        physical_groups_by_dim={(3, "fluid"): 1},
        quality=report,
        dim=3,
        facet_type="tri6",
    )


@pytest.mark.ci
@pytest.mark.parametrize(
    ("degree", "n_list", "expected_order", "max_final_err"),
    [
        (1, [4, 6, 8], 2.0, 2.0e-2),
        (2, [2, 3, 4], 4.0, 5.0e-4),
    ],
)
def test_oracle_cubic_cavity_3d_csr_eigenmodes(
    degree: int, n_list: list[int], expected_order: float, max_final_err: float
) -> None:
    """Full 3D assembled CSR rigid-cavity (1,0,0) eigenvalue converges at O(h^(2p))."""
    exact = math.pi**2
    hs: list[float] = []
    errs: list[float] = []
    for n_el in n_list:
        model = build_matrix_free_model_3d(_cube_cavity_cfg(n_el, degree))
        ops = assemble_sparse_operators(model)
        inv_sq = 1.0 / np.sqrt(ops.M_p_lump)
        A = (sp.diags(inv_sq) @ ops.K_p @ sp.diags(inv_sq)).tocsr()
        eigs = spla.eigsh(A, k=5, sigma=exact - 1.0, which="LM", return_eigenvectors=False)
        nonzero = np.sort(eigs[eigs > 1.0])
        hs.append(1.0 / n_el)
        errs.append(abs(float(nonzero[0]) - exact) / exact)

    assert_convergence_order_band(
        hs,
        errs,
        expected_order,
        tol=0.3,
        max_final_err=max_final_err,
        label=f"3D cubic cavity CSR Q{degree}",
    )


def test_oracle_cubic_cavity_3d_gll_q3_superconvergence() -> None:
    """3D Q3 GLL rigid-cavity (1,1,1) mode converges at O(h^6) and matches 3D MF operator."""
    degree = 3
    k2_exact = 3.0 * (math.pi**2)
    hs: list[float] = []
    errs: list[float] = []

    for n_el in (2, 3, 4):
        h = 1.0 / n_el
        _, gll_w, d1 = _gll_1d(degree)
        n_nodes = n_el * degree + 1
        m1 = np.zeros(n_nodes)
        k1 = np.zeros((n_nodes, n_nodes))
        ke = (d1.T @ (gll_w[:, None] * d1)) / h
        for e in range(n_el):
            b = e * degree
            m1[b : b + degree + 1] += h * gll_w
            k1[b : b + degree + 1, b : b + degree + 1] += ke
        inv_sm = 1.0 / np.sqrt(m1)
        eigvals, eigvecs = np.linalg.eigh((inv_sm[:, None] * k1) * inv_sm[None, :])
        lam1 = float(eigvals[1])
        v1 = eigvecs[:, 1] * inv_sm
        k2_num = 3.0 * lam1

        # Verify actual 3D matrix-free operator reproduces k2_num to machine precision
        m3 = build_matrix_free_model_3d(_cube_cavity_cfg(n_el, degree))
        p3 = v1[:, None, None] * v1[None, :, None] * v1[None, None, :]
        kp3 = _apply_fluid_phys_op_3d(m3, p3, include_k=True, include_d=False)
        m_diag = m3.wy_p[:, None, None] * m3.wz[None, :, None] * m3.wx[None, None, :]
        rayleigh = float(np.sum(p3 * kp3) / np.sum(m_diag * p3 * p3))
        assert abs(rayleigh - k2_num) / k2_num < 1e-13

        hs.append(h)
        errs.append(abs(rayleigh - k2_exact) / k2_exact)

    assert_convergence_order_band(
        hs,
        errs,
        6.0,
        tol=0.3,
        max_final_err=1.0e-5,
        label="3D cubic cavity MF Q3",
    )


@pytest.mark.slow
def test_oracle_cubic_cavity_3d_tet15_cjt_convergence() -> None:
    """3D unstructured Tet15-CJT rigid-cavity (1,0,0) eigenvalue converges at O(h^4)."""
    exact = math.pi**2
    hs: list[float] = []
    errs: list[float] = []
    for n in (2, 3, 4):
        mesh10 = _cube_split_tet10_mesh(n)
        cfg = parse_and_resolve_config(
            custom_cfg={
                "geometry": {"dimension": 3},
                "mesh": {
                    "source": "parametric_defect",
                    "element_type": "tet",
                    "degree": 2,
                    "lumping": "cjt",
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
        inv_sq = 1.0 / np.sqrt(ops.M_p_lump)
        A = (sp.diags(inv_sq) @ ops.K_p @ sp.diags(inv_sq)).tocsr()
        eigs = spla.eigsh(A, k=6, sigma=5.0, which="LM", return_eigenvectors=False)
        nonzero = np.sort(eigs[eigs > 1.0])
        hs.append(1.0 / n)
        errs.append(abs(float(nonzero[0]) - exact) / exact)

    assert_convergence_order_band(
        hs,
        errs,
        4.0,
        tol=0.3,
        max_final_err=5.0e-4,
        label="3D cubic cavity Tet15-CJT",
    )
