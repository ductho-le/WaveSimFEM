"""Property tests for structured 4-color / 8-color and unstructured greedy element coloring."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.matrix_free import build_matrix_free_model, build_matrix_free_model_3d
from wavesimfem.matrix_free.unstructured_hex3d import _greedy_color_cells


def _assert_valid_partition_and_conflict_free(
    color_buckets: list[np.ndarray],
    cell_nodes: list[set[int]],
    n_cells: int,
) -> None:
    """Assert buckets partition 0..n_cells-1 exactly and no two same-color cells share a node."""
    seen_cells: list[int] = []
    for c_idx, bucket in enumerate(color_buckets):
        used_nodes: set[int] = set()
        for cell_id in bucket:
            cid = int(cell_id)
            seen_cells.append(cid)
            nodes = cell_nodes[cid]
            overlap = used_nodes & nodes
            assert not overlap, (
                f"Color {c_idx} has node conflict at cell {cid}: shared nodes {sorted(overlap)[:5]}"
            )
            used_nodes.update(nodes)
    assert sorted(seen_cells) == list(range(n_cells)), (
        f"Coloring did not partition all {n_cells} cells cleanly (got {len(seen_cells)})"
    )


@pytest.mark.ci
@settings(max_examples=40, derandomize=True, database=None, deadline=None)
@given(
    n_cells=st.integers(0, 60),
    n_nodes_per_cell=st.integers(2, 12),
    n_pool=st.integers(4, 40),
    seed=st.integers(0, 100_000),
)
def test_unstructured_greedy_coloring_conflict_free_random_hypergraph(
    n_cells: int, n_nodes_per_cell: int, n_pool: int, seed: int
) -> None:
    """_greedy_color_cells produces a deterministic, conflict-free exact partition on random meshes."""
    rng = np.random.default_rng(seed)
    n_nodes = max(n_pool, n_nodes_per_cell)
    if n_cells == 0:
        conn = np.empty((0, n_nodes_per_cell), dtype=np.int32)
    else:
        conn = np.vstack(
            [
                rng.choice(n_nodes, size=n_nodes_per_cell, replace=False).astype(np.int32)
                for _ in range(n_cells)
            ]
        )

    buckets_1 = _greedy_color_cells(conn, n_nodes)
    buckets_2 = _greedy_color_cells(conn, n_nodes)
    assert len(buckets_1) == len(buckets_2)
    for b1, b2 in zip(buckets_1, buckets_2, strict=True):
        np.testing.assert_array_equal(b1, b2)

    cell_nodes = [set(int(v) for v in conn[e]) for e in range(n_cells)]
    _assert_valid_partition_and_conflict_free(buckets_1, cell_nodes, n_cells)


@settings(max_examples=20, derandomize=True, database=None, deadline=None)
@given(
    nx=st.integers(1, 7),
    ny_layers=st.lists(st.integers(1, 3), min_size=1, max_size=3),
    degree=st.integers(1, 5),
)
def test_structured_2d_4color_conflict_free(nx: int, ny_layers: list[int], degree: int) -> None:
    """Structured 2D 4-color (cy, cx) schedule from cuda.py never collides on shared GLL nodes."""
    # Alternate solid and fluid slabs so multi-slab y-coloring is exercised
    layers = []
    for k, _ in enumerate(ny_layers):
        if k % 2 == 0:
            layers.append(
                {
                    "name": f"Solid{k}",
                    "thickness": 1.0e-3,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70e9,
                    "nu": 0.33,
                }
            )
        else:
            layers.append(
                {
                    "name": f"Fluid{k}",
                    "thickness": 1.0e-3,
                    "material_model": "fluid",
                    "fluid_formulation": "acoustic",
                    "rho": 1000.0,
                    "c": 1500.0,
                }
            )
    cfg = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-6, "device": "cpu"},
            "geometry": {"dimension": 2, "sensing_length": 6e-3, "absorb_length": 1e-3},
            "structure": {"mode": "N_layers", "layers": layers},
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "bottom",
                "f_center": 5e5,
                "source_x": 3e-3,
            },
            "mesh": {"nx": nx, "ny_per_region": ny_layers, "degree": degree, "quadrature": "gll"},
            "sensors": {"n_sensors": 2, "sensor_offset": 1e-3, "sensor_pitch": 1e-3},
            "postprocess": {"run_postprocess": False},
            "output": {"quick_plot": False},
        }
    )
    model = build_matrix_free_model(cfg)
    p1 = degree + 1

    # Exact 4-color schedule matching MatrixFreeCUDAExecutor._build_ey_by_cy + cx in (0, 1)
    for slabs, cell_node_base, ny_cells in (
        (model.solid_slabs, model.s_cell_node_base, model.ny_s_cells),
        (model.fluid_slabs, model.f_cell_node_base, model.ny_f_cells),
    ):
        if ny_cells == 0:
            continue
        ey_by_cy: list[list[int]] = [[], []]
        for slab in slabs:
            c0, c1 = slab.cell_row_start, slab.cell_row_end
            for ey in range(c0, c1):
                ey_by_cy[(ey - c0) & 1].append(ey)

        n_cells = ny_cells * nx
        cell_nodes: list[set[int]] = []
        for ey in range(ny_cells):
            yb = int(cell_node_base[ey])
            for ex in range(nx):
                xb = ex * degree
                nodes = {(yb + ay) * model.Nx + (xb + ax) for ay in range(p1) for ax in range(p1)}
                cell_nodes.append(nodes)

        buckets: list[np.ndarray] = []
        for cy in (0, 1):
            for cx in (0, 1):
                ex_list = list(range(cx, nx, 2))
                cids = [ey * nx + ex for ey in ey_by_cy[cy] for ex in ex_list]
                buckets.append(np.asarray(cids, dtype=np.int32))
        _assert_valid_partition_and_conflict_free(buckets, cell_nodes, n_cells)


@settings(max_examples=20, derandomize=True, database=None, deadline=None)
@given(
    nx=st.integers(1, 6),
    nz=st.integers(1, 6),
    ny_layers=st.lists(st.integers(1, 2), min_size=1, max_size=3),
    degree=st.integers(1, 5),
    periodic_x=st.booleans(),
    periodic_z=st.booleans(),
)
def test_structured_3d_8color_conflict_free(
    nx: int,
    nz: int,
    ny_layers: list[int],
    degree: int,
    periodic_x: bool,
    periodic_z: bool,
) -> None:
    """Structured 3D 8-color (cy, cz, cx) schedule never collides on nodes, including periodic seams."""
    # Periodic axes require even element counts >= 2 (enforced by config & cuda_3d)
    nx_eff = max(2, nx + (nx % 2)) if periodic_x else nx
    nz_eff = max(2, nz + (nz % 2)) if periodic_z else nz

    layers = []
    for k, _ in enumerate(ny_layers):
        if k % 2 == 0:
            layers.append(
                {
                    "name": f"S{k}",
                    "thickness": 1.0e-3,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70e9,
                    "nu": 0.33,
                }
            )
        else:
            layers.append(
                {
                    "name": f"F{k}",
                    "thickness": 1.0e-3,
                    "material_model": "fluid",
                    "fluid_formulation": "acoustic",
                    "rho": 1000.0,
                    "c": 1500.0,
                }
            )
    has_f = any(r.get("material_model") == "fluid" for r in layers)
    sbcs = {
        "top": "free",
        "bottom": "free",
        "left": "periodic" if periodic_x else "free",
        "right": "periodic" if periodic_x else "free",
        "back": "periodic" if periodic_z else "free",
        "front": "periodic" if periodic_z else "free",
    }
    abcs = (
        {
            "top": "rigid",
            "bottom": "rigid",
            "left": "periodic" if periodic_x else "rigid",
            "right": "periodic" if periodic_x else "rigid",
            "back": "periodic" if periodic_z else "rigid",
            "front": "periodic" if periodic_z else "rigid",
        }
        if has_f
        else {}
    )
    cfg = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.4, "duration": 1e-7, "device": "cpu"},
            "geometry": {
                "dimension": 3,
                "sensing_length": 4e-3,
                "absorb_length": 0.0,
                "sensing_width": 4e-3,
                "absorb_width": 0.0,
            },
            "structure": {"mode": "N_layers", "layers": layers},
            "solid_boundaries": sbcs,
            "acoustic_boundaries": abcs,
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "bottom",
                "spatial_profile": "uniform",
                "f_center": 5e5,
            },
            "mesh": {
                "nx": nx_eff,
                "ny_per_region": ny_layers,
                "nz": nz_eff,
                "degree": degree,
                "quadrature": "gll",
            },
            "sensors": {"n_sensors": 2, "sensor_offset": 0.5e-3, "sensor_pitch": 0.5e-3},
            "postprocess": {"run_postprocess": False},
            "output": {"quick_plot": False},
        }
    )
    model = build_matrix_free_model_3d(cfg)
    p1 = degree + 1

    # Exact 8-color schedule matching MatrixFreeCUDAExecutor3D._build_y_colors + cz, cx in (0, 1)
    for slabs, cell_node_base, ny_cells in (
        (model.solid_slabs, model.s_cell_node_base, model.ny_s_cells),
        (model.fluid_slabs, model.f_cell_node_base, model.ny_f_cells),
    ):
        if ny_cells == 0:
            continue
        ey_by_cy: list[list[int]] = [[], []]
        for slab in slabs:
            for e_loc, ey in enumerate(range(slab.cell_row_start, slab.cell_row_end)):
                ey_by_cy[e_loc & 1].append(ey)

        n_cells = ny_cells * nz_eff * nx_eff
        cell_nodes: list[set[int]] = []
        for ey in range(ny_cells):
            yb = int(cell_node_base[ey])
            for ez in range(nz_eff):
                zb = ez * degree
                for ex in range(nx_eff):
                    xb = ex * degree
                    nodes = {
                        ((yb + ay) * model.Nz + ((zb + az) % model.Nz if periodic_z else zb + az))
                        * model.Nx
                        + ((xb + ax) % model.Nx if periodic_x else xb + ax)
                        for ay in range(p1)
                        for az in range(p1)
                        for ax in range(p1)
                    }
                    cell_nodes.append(nodes)

        buckets: list[np.ndarray] = []
        for cy in (0, 1):
            for cz in (0, 1):
                ez_list = list(range(cz, nz_eff, 2))
                for cx in (0, 1):
                    ex_list = list(range(cx, nx_eff, 2))
                    cids = [
                        (ey * nz_eff + ez) * nx_eff + ex
                        for ey in ey_by_cy[cy]
                        for ez in ez_list
                        for ex in ex_list
                    ]
                    buckets.append(np.asarray(cids, dtype=np.int32))
        _assert_valid_partition_and_conflict_free(buckets, cell_nodes, n_cells)


@pytest.mark.gpu
def test_live_cuda_executors_color_tables_conflict_free() -> None:
    """Verify the live CUDA 4-color (2D) and 8-color (3D) executor tables have zero node conflicts."""
    from wavesimfem.device import select_device
    from wavesimfem.matrix_free import MatrixFreeCUDAExecutor, MatrixFreeCUDAExecutor3D

    dev = select_device("auto", log_func=None)
    if not dev.is_gpu:
        pytest.skip("CUDA GPU required")
    import cupy as cp

    # 2D multi-slab coupled model
    cfg2 = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-6, "device": "cuda"},
            "geometry": {"dimension": 2, "sensing_length": 6e-3, "absorb_length": 1e-3},
            "structure": {
                "mode": "N_layers",
                "layers": [
                    {
                        "name": "S0",
                        "thickness": 1e-3,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                    },
                    {
                        "name": "F0",
                        "thickness": 1e-3,
                        "material_model": "fluid",
                        "fluid_formulation": "acoustic",
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                ],
            },
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "bottom",
                "f_center": 5e5,
                "source_x": 3e-3,
            },
            "mesh": {"nx": 5, "ny_per_region": [3, 2], "degree": 3, "quadrature": "gll"},
            "sensors": {"n_sensors": 2, "sensor_offset": 1e-3, "sensor_pitch": 1e-3},
            "postprocess": {"run_postprocess": False},
            "output": {"quick_plot": False},
        }
    )
    m2 = build_matrix_free_model(cfg2)
    exe2 = MatrixFreeCUDAExecutor(m2, dev, precision="double")
    p1 = m2.degree + 1
    for d_ey_pair, node_base, ny_c in (
        (exe2._d_s_ey_by_cy, m2.s_cell_node_base, m2.ny_s_cells),
        (exe2._d_f_ey_by_cy, m2.f_cell_node_base, m2.ny_f_cells),
    ):
        cell_nodes = [
            {
                (int(node_base[ey]) + ay) * m2.Nx + (ex * m2.degree + ax)
                for ay in range(p1)
                for ax in range(p1)
            }
            for ey in range(ny_c)
            for ex in range(m2.nx)
        ]
        buckets = []
        for cy in (0, 1):
            ey_list = cp.asnumpy(d_ey_pair[cy]).tolist() if d_ey_pair[cy] is not None else []
            for cx in (0, 1):
                buckets.append(
                    np.asarray(
                        [ey * m2.nx + ex for ey in ey_list for ex in range(cx, m2.nx, 2)],
                        dtype=np.int32,
                    )
                )
        _assert_valid_partition_and_conflict_free(buckets, cell_nodes, ny_c * m2.nx)

    # 3D periodic multi-slab model
    cfg3 = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.4, "duration": 1e-7, "device": "cuda"},
            "geometry": {
                "dimension": 3,
                "sensing_length": 4e-3,
                "absorb_length": 0.0,
                "sensing_width": 4e-3,
                "absorb_width": 0.0,
            },
            "structure": {
                "mode": "N_layers",
                "layers": [
                    {
                        "name": "S0",
                        "thickness": 1e-3,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                    },
                    {
                        "name": "F0",
                        "thickness": 1e-3,
                        "material_model": "fluid",
                        "fluid_formulation": "acoustic",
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
                "top": "rigid",
                "bottom": "rigid",
                "left": "periodic",
                "right": "periodic",
                "back": "periodic",
                "front": "periodic",
            },
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "bottom",
                "spatial_profile": "uniform",
                "f_center": 5e5,
            },
            "mesh": {"nx": 4, "ny_per_region": [2, 3], "nz": 4, "degree": 2, "quadrature": "gll"},
            "sensors": {"n_sensors": 2, "sensor_offset": 0.5e-3, "sensor_pitch": 0.5e-3},
            "postprocess": {"run_postprocess": False},
            "output": {"quick_plot": False},
        }
    )
    m3 = build_matrix_free_model_3d(cfg3)
    exe3 = MatrixFreeCUDAExecutor3D(m3, dev, precision="double")
    p1_3 = m3.degree + 1
    for y_lists, node_base, ny_c in (
        (exe3._s_y_lists, m3.s_cell_node_base, m3.ny_s_cells),
        (exe3._f_y_lists, m3.f_cell_node_base, m3.ny_f_cells),
    ):
        cell_nodes = [
            {
                ((int(node_base[ey]) + ay) * m3.Nz + ((ez * m3.degree + az) % m3.Nz)) * m3.Nx
                + ((ex * m3.degree + ax) % m3.Nx)
                for ay in range(p1_3)
                for az in range(p1_3)
                for ax in range(p1_3)
            }
            for ey in range(ny_c)
            for ez in range(m3.nz)
            for ex in range(m3.nx)
        ]
        buckets = []
        for cy in (0, 1):
            ey_list = cp.asnumpy(y_lists[cy]).tolist() if len(y_lists[cy]) > 0 else []
            for cz in (0, 1):
                for cx in (0, 1):
                    buckets.append(
                        np.asarray(
                            [
                                (ey * m3.nz + ez) * m3.nx + ex
                                for ey in ey_list
                                for ez in range(cz, m3.nz, 2)
                                for ex in range(cx, m3.nx, 2)
                            ],
                            dtype=np.int32,
                        )
                    )
        _assert_valid_partition_and_conflict_free(buckets, cell_nodes, ny_c * m3.nz * m3.nx)
