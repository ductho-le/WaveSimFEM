"""Memory-footprint and orphan-point regression tests for VTK exporters (WS6.2)."""

from __future__ import annotations

import gc
import tracemalloc
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.materials import structure_from_config
from wavesimfem.matrix_free import build_matrix_free_model_3d
from wavesimfem.meshing import MeshQualityReport, UnstructuredMesh
from wavesimfem.vtk_export import (
    StructuredVTKWriter,
    UnstructuredVTKWriter,
    read_vtr_file,
    read_vtu_file,
)


def _build_3d_structured_plate(*, nx: int = 24, ny: int = 16, nz: int = 24, degree: int = 2) -> Any:
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.04,
                "absorb_length": 0.0,
                "sensing_width": 0.04,
                "absorb_width": 0.0,
            },
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "aluminum",
                    "thickness": 0.016,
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
                "source_x": 0.02,
                "source_z": 0.02,
                "excitation_width": 4.0e-3,
                "source_fx": 0.0,
                "source_fy": -1.0,
                "source_fz": 0.0,
                "source_boundary": "top",
            },
            "sensors": {
                "observable": "displacement",
                "n_sensors": 2,
                "sensor_offset": 0.01,
                "sensor_pitch": 0.005,
                "sensor_y": 0.016,
                "sensor_z": 0.02,
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "solver": {
                "type": "explicit",
                "engine": "matrix_free",
                "integrator": "rk4",
                "step_bound": "certified",
                "CFL": 0.5,
                "dt": 1.0e-8,
                "duration": 1.0e-7,
                "device": "cpu",
                "record_energy": False,
            },
            "postprocess": {"run_postprocess": False},
            "output": {"write_vtk": False, "quick_plot": False},
        }
    )
    return build_matrix_free_model_3d(cfg, structure_from_config(cfg))


def _measure_write_peak_bytes(writer: StructuredVTKWriter, fields: dict[str, np.ndarray]) -> int:
    gc.collect()
    tracemalloc.start()
    try:
        writer.write_step(0, 0.0, **fields)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return int(peak)


@pytest.mark.ci
def test_structured_3d_vtk_slices_and_surface_memory_below_full_volume(tmp_path: Path) -> None:
    """3D ``slices`` and ``surface`` VTK modes slice before casting and allocate << 1x full volume."""
    model = _build_3d_structured_plate(nx=24, ny=16, nz=24, degree=2)
    shape = (model.Ny_s, model.Nz, model.Nx)
    n_nodes = int(np.prod(shape))
    # 6 float64 fields (displacement + velocity); 1x full-volume float32 cast = 6 * n_nodes * 4 B
    full_vol_f32_bytes = 6 * n_nodes * 4
    assert full_vol_f32_bytes > 1_500_000

    rng = np.random.default_rng(7)
    fields = {k: rng.standard_normal(shape) for k in ("u1", "u2", "u3", "v1", "v2", "v3")}

    w_slices = StructuredVTKWriter(tmp_path / "slices", model, dtype="float32", vtk_mode="slices")
    peak_slices = _measure_write_peak_bytes(w_slices, fields)
    w_slices.close()

    w_surface = StructuredVTKWriter(
        tmp_path / "surface", model, dtype="float32", vtk_mode="surface"
    )
    peak_surface = _measure_write_peak_bytes(w_surface, fields)
    w_surface.close()

    w_volume = StructuredVTKWriter(tmp_path / "volume", model, dtype="float32", vtk_mode="volume")
    peak_volume = _measure_write_peak_bytes(w_volume, fields)
    w_volume.close()

    # Slice-first guarantees peak allocation stays well below a single full-volume cast
    assert peak_slices < 0.35 * full_vol_f32_bytes, (
        f"slices peak {peak_slices:,} B >= 0.35 * full volume ({full_vol_f32_bytes:,} B)"
    )
    assert peak_surface < 0.45 * full_vol_f32_bytes, (
        f"surface peak {peak_surface:,} B >= 0.45 * full volume ({full_vol_f32_bytes:,} B)"
    )
    assert peak_slices < 0.25 * peak_volume, (
        f"slices peak {peak_slices:,} B should be << volume peak {peak_volume:,} B"
    )
    assert peak_surface < 0.35 * peak_volume, (
        f"surface peak {peak_surface:,} B should be << volume peak {peak_volume:,} B"
    )

    # Verify written slice VTR files decompress cleanly and match exact input values
    slice_files = sorted((tmp_path / "slices" / "vtk_snapshots").glob("*.vtr"))
    assert len(slice_files) == 3
    vtr_x = read_vtr_file(
        tmp_path / "slices" / "vtk_snapshots" / "solid_step0000000_slab0_slice_x0.vtr"
    )
    assert len(vtr_x["x"]) == 1
    assert len(vtr_x["y"]) == model.Ny_s
    assert len(vtr_x["z"]) == model.Nz
    ix = int(np.argmin(np.abs(w_slices.x_coords - float(vtr_x["x"][0]))))
    disp_read = vtr_x["point_data"]["displacement"].reshape(model.Nz, model.Ny_s, 3)
    np.testing.assert_allclose(
        disp_read[:, :, 0], fields["u1"][:, :, ix].T.astype(np.float32), rtol=0.0, atol=0.0
    )


def _make_synthetic_tet15_model() -> SimpleNamespace:
    """Construct a minimal 2-cell 3D Tet15-CJT UnstructuredMesh (23 nodes: 14 primary + 9 bubbles)."""
    # Two tets sharing face (v0, v1, v2)
    v0 = np.array([0.0, 0.0, 0.0])
    v1 = np.array([1.0, 0.0, 0.0])
    v2 = np.array([0.0, 1.0, 0.0])
    v3 = np.array([0.0, 0.0, 1.0])
    v4 = np.array([0.0, 0.0, -1.0])

    # Edge midpoints (unique across the 2 tets)
    e01 = 0.5 * (v0 + v1)
    e12 = 0.5 * (v1 + v2)
    e20 = 0.5 * (v2 + v0)
    e03 = 0.5 * (v0 + v3)
    e23 = 0.5 * (v2 + v3)
    e13 = 0.5 * (v1 + v3)
    e04 = 0.5 * (v0 + v4)
    e24 = 0.5 * (v2 + v4)
    e14 = 0.5 * (v1 + v4)

    # Face bubbles (7 total: 1 shared + 3 on tet0 + 3 on tet1) + 2 interior bubbles = 9 dropped nodes
    fb_shared = (v0 + v1 + v2) / 3.0
    fb_t0 = [(v0 + v1 + v3) / 3.0, (v1 + v2 + v3) / 3.0, (v2 + v0 + v3) / 3.0]
    fb_t1 = [(v0 + v1 + v4) / 3.0, (v1 + v2 + v4) / 3.0, (v2 + v0 + v4) / 3.0]
    ib_t0 = (v0 + v1 + v2 + v3) / 4.0
    ib_t1 = (v0 + v1 + v2 + v4) / 4.0

    nodes = np.vstack(
        [
            v0,
            v1,
            v2,
            v3,
            v4,
            e01,
            e12,
            e20,
            e03,
            e23,
            e13,
            e04,
            e24,
            e14,
            fb_shared,
            *fb_t0,
            *fb_t1,
            ib_t0,
            ib_t1,
        ]
    )
    # 15 nodes per tet: 4 vertices + 6 edge midpoints + 4 face bubbles + 1 interior bubble
    cells = np.array(
        [
            [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 21],
            [0, 2, 1, 4, 7, 6, 5, 11, 13, 12, 14, 20, 19, 18, 22],
        ],
        dtype=np.int64,
    )
    n_nodes = len(nodes)
    quality = MeshQualityReport(
        cell_type="tet15",
        degree=2,
        n_nodes=n_nodes,
        n_cells=2,
        n_facets=0,
        h_min=1.0,
        h_max=1.5,
        min_jacobian=1.0,
        bbox=(0.0, 1.0, 0.0, 1.0, -1.0, 1.0),
        physical_groups={"solid": (3, 1)},
        dim=3,
    )
    mesh = UnstructuredMesh(
        nodes=nodes,
        cell_type="tet15",
        degree=2,
        cells=cells,
        cell_tags=np.array([1, 1], dtype=np.int32),
        facets=np.zeros((0, 7), dtype=np.int64),
        facet_tags=np.zeros(0, dtype=np.int32),
        physical_groups={"solid": (3, 1)},
        quality=quality,
        source_description="synthetic_tet15",
        dim=3,
    )
    all_ids = np.arange(n_nodes, dtype=np.int64)
    return SimpleNamespace(
        mesh=mesh,
        solid_cells=np.array([0, 1], dtype=np.int64),
        fluid_cells=np.zeros(0, dtype=np.int64),
        solid_node_ids=all_ids,
        fluid_node_ids=np.zeros(0, dtype=np.int64),
        global_to_solid=all_ids,
        global_to_fluid=np.full(n_nodes, -1, dtype=np.int64),
    )


@pytest.mark.ci
def test_unstructured_vtk_tet15_zero_orphan_points(tmp_path: Path) -> None:
    """``UnstructuredVTKWriter`` compacts Tet15 bubble nodes so VTU output has 0 orphan points."""
    model = _make_synthetic_tet15_model()
    n_all = len(model.mesh.nodes)
    assert n_all == 23

    writer = UnstructuredVTKWriter(tmp_path, model, dtype="float64")
    u1 = np.arange(n_all, dtype=np.float64) * 1.0
    u2 = np.arange(n_all, dtype=np.float64) * 2.0
    u3 = np.arange(n_all, dtype=np.float64) * 3.0
    writer.write_step(0, 0.0, u1=u1, u2=u2, u3=u3)
    writer.close()

    vtu = read_vtu_file(tmp_path / "vtk_snapshots" / "solid_step0000000.vtu")
    used_pts = np.unique(vtu["connectivity"])
    # Strictly 0 orphan points: every point in Points is referenced by at least one cell
    assert len(used_pts) == vtu["n_points"]
    assert np.array_equal(used_pts, np.arange(vtu["n_points"], dtype=used_pts.dtype))
    # All 9 face/interior bubble nodes were compacted away (23 -> 14 primary quadratic nodes)
    assert vtu["n_points"] == 14
    assert vtu["n_cells"] == 2
    assert np.all(vtu["types"] == 24)  # VTK_QUADRATIC_TETRA
    # Point field values match retained primary nodes
    disp = vtu["point_data"]["displacement"]
    np.testing.assert_array_equal(disp[:, 0], np.arange(14, dtype=np.float64))
    np.testing.assert_array_equal(disp[:, 1], 2.0 * np.arange(14, dtype=np.float64))
    np.testing.assert_array_equal(disp[:, 2], 3.0 * np.arange(14, dtype=np.float64))
