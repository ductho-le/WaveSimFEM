"""Unit tests for the shared wavesimfem.spec resolution layer."""

from __future__ import annotations

import threading
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.geometry_spec import parse_irregular_spec
from wavesimfem.materials import compute_mesh_layout, mesh_vertical_tolerance, structure_from_config
from wavesimfem.matrix_free.model import build_matrix_free_model
from wavesimfem.matrix_free.model_3d import build_matrix_free_model_3d
from wavesimfem.matrix_free.mpi_3d import CartesianDecomp3D, LocalMPIComm, build_local_submodel_3d
from wavesimfem.matrix_free.unstructured_hex3d import build_unstructured_hex_model_3d
from wavesimfem.meshing import MeshQualityReport, UnstructuredMesh
from wavesimfem.spec import (
    BoundarySpec,
    SensorSpec,
    SourceSpec,
    UnstructuredRegionBinding,
    eval_axis_sponge_1d,
    eval_vertical_sponge_1d,
    locate_axis_cells_1d,
    locate_points_in_mesh_cells,
    resolve_structured_boundaries,
    resolve_structured_sensors,
    resolve_structured_source,
    resolve_unstructured_regions,
    resolve_unstructured_sensors,
)
from wavesimfem.unstructured_ops_3d import build_unstructured_model_3d


def _base_2d_coupled_cfg(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "geometry": {
            "dimension": 2,
            "sensing_length": 0.03,
            "absorb_length": 0.005,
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
                    "fluid_formulation": "acoustic",
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            ],
        },
        "mesh": {"nx": 8, "ny_per_region": [2, 2], "degree": 2, "quadrature": "gll"},
        "excitation": {
            "source_type": "ricker",
            "f_center": 500e3,
            "traction_max": 1e6,
            "source_kind": "traction",
            "source_boundary": "bottom",
            "source_x": 0.015,
            "source_fx": 0.0,
            "source_fy": -1.0,
            "excitation_width": 0.003,
        },
        "sensors": {
            "n_sensors": 4,
            "sensor_offset": 0.005,
            "sensor_pitch": 0.002,
            "sensor_y": 0.001,
            "observable": "displacement",
        },
        "solver": {"CFL": 0.45, "duration": 1e-6},
    }
    for section, vals in overrides.items():
        if isinstance(vals, dict) and isinstance(cfg.get(section), dict):
            cfg[section] = {**cfg[section], **vals}
        else:
            cfg[section] = vals
    return parse_and_resolve_config(custom_cfg=cfg)


def _base_3d_coupled_cfg(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.014,
            "absorb_length": 0.003,
            "sensing_width": 0.008,
            "absorb_width": 0.002,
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
                    "fluid_formulation": "acoustic",
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            ],
        },
        "mesh": {"nx": 6, "nz": 4, "ny_per_region": [2, 2], "degree": 2, "quadrature": "gll"},
        "excitation": {
            "source_type": "ricker",
            "f_center": 400e3,
            "traction_max": 1e6,
            "source_kind": "traction",
            "source_boundary": "bottom",
            "source_x": 0.008,
            "source_z": 0.006,
            "source_fx": 0.0,
            "source_fy": -1.0,
            "source_fz": 0.0,
            "excitation_width": 0.003,
        },
        "sensors": {
            "n_sensors": 3,
            "sensor_offset": 0.002,
            "sensor_pitch": 0.002,
            "sensor_y": 0.001,
            "sensor_z": 0.006,
            "observable": "displacement",
        },
        "solver": {"CFL": 0.45, "duration": 1e-6},
    }
    for section, vals in overrides.items():
        if isinstance(vals, dict) and isinstance(cfg.get(section), dict):
            cfg[section] = {**cfg[section], **vals}
        else:
            cfg[section] = vals
    return parse_and_resolve_config(custom_cfg=cfg)


def test_boundary_spec_2d_and_sponge_profiles() -> None:
    cfg = _base_2d_coupled_cfg()
    summary = structure_from_config(cfg)
    layout = compute_mesh_layout(cfg, summary)
    bspec = resolve_structured_boundaries(cfg, summary, layout)

    assert isinstance(bspec, BoundarySpec)
    assert bspec.dim == 2
    assert not bspec.periodic_x and not bspec.periodic_z
    assert set(bspec.solid_boundaries.keys()) == {"top", "bottom", "left", "right"}
    assert set(bspec.fluid_boundaries.keys()) == {"top", "bottom", "left", "right"}
    assert np.isclose(bspec.plate_length, 0.04)

    with pytest.raises(FrozenInstanceError):
        bspec.dim = 3  # type: ignore[misc]
    with pytest.raises(TypeError):
        bspec.fluid_boundaries["top"] = "radiation"  # type: ignore[index]

    coords = np.array([0.0, 0.0025, 0.02, 0.0375, 0.04], dtype=np.float64)
    gx = eval_axis_sponge_1d(coords, bspec.plate_length, bspec.absorb_length)
    np.testing.assert_allclose(gx, [1.0, 0.5**5, 0.0, 0.5**5, 1.0], rtol=0.0, atol=1e-14)
    np.testing.assert_array_equal(
        eval_axis_sponge_1d(coords, bspec.plate_length, bspec.absorb_length, periodic=True),
        np.zeros_like(coords),
    )

    # Vertical half-space sponge profile
    bspec_hs = BoundarySpec(
        **{
            **bspec.__dict__,
            "has_bottom_halfspace": True,
            "has_top_halfspace": True,
            "bot_absorb_depth": 0.002,
            "top_absorb_depth": 0.002,
            "y_min": -0.004,
            "y_max": 0.010,
        }
    )
    yq = np.array([-0.004, -0.003, 0.002, 0.009, 0.010], dtype=np.float64)
    gy = eval_vertical_sponge_1d(yq, bspec_hs)
    np.testing.assert_allclose(gy, [1.0, 0.5**5, 0.0, 0.5**5, 1.0], rtol=0.0, atol=1e-15)


def test_boundary_spec_3d_periodic_validation() -> None:
    cfg = _base_3d_coupled_cfg(
        geometry={
            "absorb_length": 0.0,
            "absorb_width": 0.0,
        },
        solid_boundaries={
            "top": "free",
            "bottom": "free",
            "left": "periodic",
            "right": "periodic",
            "back": "free",
            "front": "free",
        },
        acoustic_boundaries={
            "top": "rigid",
            "bottom": "rigid",
            "left": "periodic",
            "right": "periodic",
            "back": "rigid",
            "front": "rigid",
        },
        excitation={"spatial_profile": "uniform"},
    )
    summary = structure_from_config(cfg)
    layout = compute_mesh_layout(cfg, summary)
    bspec = resolve_structured_boundaries(cfg, summary, layout)
    assert bspec.periodic_x is True
    assert bspec.periodic_z is False

    odd_layout = SimpleNamespace(**{**layout.__dict__, "nx": 3})
    with pytest.raises(ValueError, match="even element count nx"):
        resolve_structured_boundaries(cfg, summary, odd_layout)  # type: ignore[arg-type]


def test_source_spec_2d_and_3d_resolution_and_rejections() -> None:
    cfg2 = _base_2d_coupled_cfg()
    s2 = structure_from_config(cfg2)
    l2 = compute_mesh_layout(cfg2, s2)
    b2 = resolve_structured_boundaries(cfg2, s2, l2)
    tol2 = mesh_vertical_tolerance(cfg2, s2)
    src2 = resolve_structured_source(cfg2, s2, b2, s2["all_regions"], tol2)

    assert isinstance(src2, SourceSpec)
    assert src2.kind == "traction"
    assert src2.face == "bottom"
    assert src2.eligible_region_names == ("plate",)
    assert src2.direction == (0.0, -1.0, 0.0)
    assert np.isclose(src2.load_y, 0.0)

    # Reject zero traction vector
    bad_zero = {**cfg2, "source_fx": 0.0, "source_fy": 0.0}
    with pytest.raises(ValueError, match="must not both be zero"):
        resolve_structured_source(bad_zero, s2, b2, s2["all_regions"], tol2)

    # Reject acoustic pressure on radiation face
    cfg_rad = _base_2d_coupled_cfg(
        acoustic_boundaries={
            "top": "radiation",
            "bottom": "rigid",
            "left": "rigid",
            "right": "rigid",
        }
    )
    s_rad = structure_from_config(cfg_rad)
    l_rad = compute_mesh_layout(cfg_rad, s_rad)
    b_rad = resolve_structured_boundaries(cfg_rad, s_rad, l_rad)
    bad_drive = {**cfg_rad, "source_kind": "acoustic_pressure", "source_boundary": "top"}
    with pytest.raises(ValueError, match="pressure_release or radiation"):
        resolve_structured_source(bad_drive, s_rad, b_rad, s_rad["all_regions"], tol2)

    # Reject unknown source_region
    with pytest.raises(ValueError, match="Unknown source_region"):
        resolve_structured_source(
            {**cfg2, "source_region": "does_not_exist"}, s2, b2, s2["all_regions"], tol2
        )

    # 3D normal & inward_normal orientations + acoustic_volume piston rejection
    cfg3 = _base_3d_coupled_cfg(
        excitation={
            "source_boundary": "left",
            "source_x": 0.0,
            "source_orientation": "inward_normal",
        }
    )
    s3 = structure_from_config(cfg3)
    l3 = compute_mesh_layout(cfg3, s3)
    b3 = resolve_structured_boundaries(cfg3, s3, l3)
    tol3 = mesh_vertical_tolerance(cfg3, s3)
    src3 = resolve_structured_source(cfg3, s3, b3, s3["all_regions"], tol3)
    assert src3.direction == (1.0, 0.0, 0.0)
    assert src3.eligible_region_names == ("plate",)
    assert np.isclose(src3.load_y, 0.001)

    with pytest.raises(ValueError, match="does not apply to source_kind='acoustic_volume'"):
        resolve_structured_source(
            {
                **cfg3,
                "source_kind": "acoustic_volume",
                "source_region": "water",
                "spatial_profile": "piston",
                "piston_radius": 0.002,
            },
            s3,
            b3,
            s3["all_regions"],
            tol3,
        )


def test_sensor_spec_tie_breaking_and_multi_layer_3d() -> None:
    # Lower-index tie-breaking on exact internal element boundaries
    coords = np.array([0.0, 0.005, 0.010, 0.015, 0.020], dtype=np.float64)
    ex, xi = locate_axis_cells_1d(coords, h=0.005, n_cells=4)
    np.testing.assert_array_equal(ex, [0, 0, 1, 2, 3])
    np.testing.assert_allclose(xi, [0.0, 1.0, 1.0, 1.0, 1.0], rtol=0.0, atol=1e-14)

    # Multi-layer 3D custom sensor points across two distinct solid layers
    cfg3 = _base_3d_coupled_cfg(
        structure={
            "mode": "N_layers",
            "layers": [
                {
                    "name": "steel",
                    "thickness": 0.002,
                    "material_model": "isotropic",
                    "rho": 7850.0,
                    "E": 200e9,
                    "nu": 0.30,
                },
                {
                    "name": "al",
                    "thickness": 0.002,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70e9,
                    "nu": 0.33,
                },
            ],
        },
        sensors={
            "points": [
                [0.008, 0.001, 0.006],
                [0.010, 0.003, 0.006],
            ],
            "observable": "displacement",
        },
        postprocess={"run_postprocess": False},
    )
    s3 = structure_from_config(cfg3)
    l3 = compute_mesh_layout(cfg3, s3)
    tol3 = mesh_vertical_tolerance(cfg3, s3)
    sspec = resolve_structured_sensors(
        cfg3,
        s3,
        s3["all_regions"],
        tol3,
        dim=3,
        field_layout=True,
        load_y=0.0,
        plate_width=float(l3.plate_width),
        layout=l3,
    )
    assert isinstance(sspec, SensorSpec)
    assert sspec.region_names == ("steel", "al")
    np.testing.assert_allclose(sspec.densities, [7850.0, 2700.0])

    # Out-of-domain sensor_y rejected cleanly (both first-sensor & subsequent-sensor paths)
    bad_first = {**cfg3, "sensor_points": [[0.008, 0.050, 0.006]]}
    with pytest.raises(ValueError, match="No region at sensor_y"):
        resolve_structured_sensors(
            bad_first,
            s3,
            s3["all_regions"],
            tol3,
            dim=3,
            field_layout=True,
            load_y=0.0,
            plate_width=float(l3.plate_width),
            layout=l3,
        )

    bad_second = {
        **cfg3,
        "sensor_points": [[0.008, 0.001, 0.006], [0.010, 0.050, 0.006]],
    }
    with pytest.raises(ValueError, match="does not lie inside any compatible"):
        resolve_structured_sensors(
            bad_second,
            s3,
            s3["all_regions"],
            tol3,
            dim=3,
            field_layout=True,
            load_y=0.0,
            plate_width=float(l3.plate_width),
            layout=l3,
        )


def test_structured_2d_3d_and_mpi_agree_via_spec_layer() -> None:
    cfg2 = _base_2d_coupled_cfg()
    m2 = build_matrix_free_model(cfg2)
    assert np.isclose(m2.load_y, 0.0)
    assert m2.observable == "displacement"
    assert m2.load_u2 is not None

    cfg3 = _base_3d_coupled_cfg()
    m3 = build_matrix_free_model_3d(cfg3)
    assert m3.sensor_regions == ("plate", "plate", "plate")

    # 2x2 LocalMPIComm must agree identically on global DOF count, load_y, observable & sensors
    comms = LocalMPIComm.create_group(4)
    summary = structure_from_config(cfg3)
    layout = compute_mesh_layout(cfg3, summary)
    bundles: list[Any] = [None] * 4

    def _worker(rank: int) -> None:
        decomp = CartesianDecomp3D.build(
            rank,
            4,
            int(layout.nx),
            int(layout.nz),
            int(cfg3["degree"]),
            mpi_grid=(2, 2),
        )
        bundles[rank] = build_local_submodel_3d(cfg3, decomp, comms[rank], summary)

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert all(b is not None for b in bundles)
    b0 = bundles[0]
    assert b0.n_solid_dofs_global == m3.n_solid_dofs
    assert b0.n_fluid_dofs_global == m3.n_fluid_dofs
    assert b0.ndofs_global == m3.ndofs_global
    assert np.isclose(b0.model.load_y, m3.load_y)
    assert b0.model.observable == m3.observable

    # Every global sensor belongs to exactly one MPI rank and matches sensor_regions
    owned_ids = np.concatenate([b.local_sensor_ids for b in bundles])
    np.testing.assert_array_equal(np.sort(owned_ids), np.arange(len(m3.sensor_x)))
    for b in bundles:
        assert len(b.model.sensor_regions) == len(b.local_sensor_ids)
        for loc_i, glob_i in enumerate(b.local_sensor_ids):
            assert b.model.sensor_regions[loc_i] == m3.sensor_regions[int(glob_i)]


def _make_coupled_hex8_mesh() -> UnstructuredMesh:
    """Two stacked unit-mm Hex8 cells: bottom solid (tag=1, y in [0,1]mm) + top fluid (tag=2, y in [1,2]mm)."""
    h = 1.0e-3
    # Nodes indexed: (iy in 0..2, iz in 0..1, ix in 0..1) -> 12 nodes
    nodes = np.array(
        [
            [0.0, 0.0, 0.0],  # 0
            [h, 0.0, 0.0],  # 1
            [h, h, 0.0],  # 2
            [0.0, h, 0.0],  # 3
            [0.0, 0.0, h],  # 4
            [h, 0.0, h],  # 5
            [h, h, h],  # 6
            [0.0, h, h],  # 7
            [h, 2 * h, 0.0],  # 8
            [0.0, 2 * h, 0.0],  # 9
            [h, 2 * h, h],  # 10
            [0.0, 2 * h, h],  # 11
        ],
        dtype=np.float64,
    )
    # Gmsh Hex8 vertex order: (-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)
    cells = np.array(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],  # solid cell (y in [0, h])
            [3, 2, 8, 9, 7, 6, 10, 11],  # fluid cell (y in [h, 2h])
        ],
        dtype=np.int64,
    )
    cell_tags = np.array([1, 2], dtype=np.int32)
    facets = np.array(
        [
            [0, 1, 5, 4],  # bottom (solid only, tag 10)
            [9, 8, 10, 11],  # top (fluid only, tag 11)
            [0, 3, 7, 4],  # left solid (tag 12)
            [3, 9, 11, 7],  # left fluid (tag 12)
        ],
        dtype=np.int64,
    )
    facet_tags = np.array([10, 11, 12, 12], dtype=np.int32)
    pgs = {
        "solid": (3, 1),
        "fluid": (3, 2),
        "bottom": (2, 10),
        "top": (2, 11),
        "left": (2, 12),
    }
    pgs_by_dim = {(d, n): t for n, (d, t) in pgs.items()}
    quality = MeshQualityReport(
        cell_type="hex8",
        degree=1,
        n_nodes=len(nodes),
        n_cells=len(cells),
        n_facets=len(facets),
        h_min=h,
        h_max=h,
        min_jacobian=(0.5 * h) ** 3,
        bbox=(0.0, h, 0.0, 2.0 * h, 0.0, h),
        physical_groups=pgs,
        dim=3,
    )
    return UnstructuredMesh(
        nodes=nodes,
        cell_type="hex8",
        degree=1,
        cells=cells,
        cell_tags=cell_tags,
        facets=facets,
        facet_tags=facet_tags,
        physical_groups=pgs,
        quality=quality,
        physical_groups_by_dim=pgs_by_dim,
        dim=3,
        facet_type="quad4",
    )


def _coupled_hex8_cfg(
    *,
    solid_boundaries: dict[str, str] | None = None,
    acoustic_boundaries: dict[str, str] | None = None,
    excitation_extra: dict[str, Any] | None = None,
    sensors_extra: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], Any]:
    exc: dict[str, Any] = {
        "source_type": "ricker",
        "f_center": 1.0e6,
        "source_kind": "traction",
        "source_boundary": "bottom",
        "spatial_profile": "uniform",
        "traction_max": 1.0e5,
        "source_center": [0.5e-3, 0.0, 0.5e-3],
    }
    if excitation_extra:
        exc.update(excitation_extra)
    sens: dict[str, Any] = {
        "points": [[0.5e-3, 0.5e-3, 0.5e-3]],
        "observable": "displacement",
    }
    if sensors_extra:
        sens.update(sensors_extra)
    raw: dict[str, Any] = {
        "geometry": {"dimension": 3},
        "mesh": {
            "source": "msh",
            "file": "synthetic.msh",
            "element_type": "hex",
            "degree": 1,
            "lumping": "gll",
        },
        "structure": {
            "mode": "custom_mesh",
            "regions": [
                {
                    "name": "solid",
                    "physical_tag": 1,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70e9,
                    "nu": 0.33,
                },
                {
                    "name": "fluid",
                    "physical_tag": 2,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c_fluid": 1480.0,
                },
            ],
        },
        "solid_boundaries": solid_boundaries or {},
        "acoustic_boundaries": acoustic_boundaries or {},
        "absorbing_boundaries": {"type": "none"},
        "excitation": exc,
        "sensors": sens,
        "solver": {"type": "explicit", "engine": "matrix_free", "CFL": 0.45, "duration": 2.0e-7},
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False},
    }
    cfg = parse_and_resolve_config(custom_cfg=raw)
    summary = structure_from_config(cfg)
    spec = parse_irregular_spec(cfg, summary["all_regions"])
    return cfg, summary, spec


def test_unstructured_regions_and_sensors_spec() -> None:
    mesh = _make_coupled_hex8_mesh()
    _, _, spec = _coupled_hex8_cfg()
    binding = resolve_unstructured_regions(spec, mesh)
    assert isinstance(binding, UnstructuredRegionBinding)
    assert list(binding.solid_cells) == [0]
    assert list(binding.fluid_cells) == [1]

    sens = resolve_unstructured_sensors(spec, mesh, binding)
    assert sens.observable == "displacement"
    assert not sens.on_fluid
    assert list(sens.candidate_cells) == [0]

    # Phase-mismatched sensors.region rejected directly by resolve_unstructured_sensors
    bad_spec = replace(spec, sensors=replace(spec.sensors, observable="pressure", region="solid"))
    with pytest.raises(ValueError, match="no matching fluid cells"):
        resolve_unstructured_sensors(bad_spec, mesh, binding)

    # locate_points_in_mesh_cells: KDTree hit, lazy bbox fallback hit, and outside rejection
    centroids = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float64)
    fallback_called = False

    def _try_fn(idx: int, pt: np.ndarray) -> str | None:
        if idx == 2 and np.allclose(pt, [0.1, 0.0, 0.0]):
            return "hit_via_fallback"
        if idx == 0 and np.allclose(pt, [0.0, 0.0, 0.0]):
            return "hit_via_tree"
        return None

    def _bbox_fn(_pt: np.ndarray) -> np.ndarray:
        nonlocal fallback_called
        fallback_called = True
        return np.array([2], dtype=np.int64)

    hits = locate_points_in_mesh_cells(
        centroids,
        np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], dtype=np.float64),
        _try_fn,
        _bbox_fn,
        k_try=1,
        dim=3,
        phase_label="solid",
    )
    assert hits == [(0, "hit_via_tree"), (2, "hit_via_fallback")]
    assert fallback_called is True

    with pytest.raises(ValueError, match="3D sensor 0 at"):
        locate_points_in_mesh_cells(
            centroids,
            np.array([[5.0, 5.0, 5.0]], dtype=np.float64),
            _try_fn,
            _bbox_fn,
            k_try=1,
            dim=3,
            phase_label="solid",
        )


@pytest.mark.parametrize(
    ("solid_bcs", "fluid_bcs", "match"),
    [
        # PARITY-01a: fluid BC on solid-only face
        ({}, {"bottom": "radiation"}, "adjacent to fluid cells"),
        # PARITY-01b: solid BC on fluid-only face
        ({"top": "fixed"}, {}, "adjacent to solid cells"),
        # PARITY-01c: unknown Physical Group name on 'free' or 'rigid' BC
        ({"nonexistent_bc": "free"}, {}, "Unknown Physical Group"),
        ({}, {"nonexistent_fluid_bc": "rigid"}, "Unknown Physical Group"),
    ],
)
def test_parity_01_ucsr_and_uhex3d_reject_invalid_boundaries_identically(
    solid_bcs: dict[str, str],
    fluid_bcs: dict[str, str],
    match: str,
) -> None:
    mesh = _make_coupled_hex8_mesh()
    cfg, summary, spec = _coupled_hex8_cfg(
        solid_boundaries=solid_bcs,
        acoustic_boundaries=fluid_bcs,
    )
    with pytest.raises(ValueError, match=match):
        build_unstructured_model_3d(cfg, summary, spec, mesh)
    with pytest.raises(ValueError, match=match):
        build_unstructured_hex_model_3d(cfg, summary, spec, mesh)


@pytest.mark.parametrize("mag", [1.0e200, 1.0e-200])
def test_3d_source_direction_extreme_magnitudes_use_hypot(mag: float) -> None:
    """3D traction direction normalization uses math.hypot so extreme finite vectors never overflow/underflow."""
    cfg = _base_3d_coupled_cfg(
        excitation={
            "source_kind": "traction",
            "source_type": "ricker",
            "f_center": 400.0e3,
            "traction_max": 1.0e6,
            "source_x": 0.008,
            "source_z": 0.005,
            "source_fx": mag,
            "source_fy": 0.0,
            "source_fz": 0.0,
            "source_boundary": "bottom",
        },
        postprocess={"run_postprocess": False},
    )
    summary = structure_from_config(cfg)
    layout = compute_mesh_layout(cfg, summary)
    tol = mesh_vertical_tolerance(cfg, summary)
    bspec = resolve_structured_boundaries(cfg, summary, layout)
    sspec = resolve_structured_source(cfg, summary, bspec, summary["all_regions"], tol)
    assert sspec.direction == pytest.approx((1.0, 0.0, 0.0), abs=1e-15)


def test_2d_sensors_duplicate_layer_names_and_boundary_normalization() -> None:
    """2D sensor resolution distinguishes duplicate-named layers by vertical bounds, not first name."""
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 2, "sensing_length": 0.02, "absorb_length": 0.005},
            "structure": {
                "mode": "N_layers",
                "layers": [
                    {
                        "name": "Steel",
                        "thickness": 0.001,
                        "material_model": "isotropic",
                        "rho": 7850.0,
                        "E": 200e9,
                        "nu": 0.30,
                    },
                    {
                        "name": "Steel",
                        "thickness": 0.002,
                        "material_model": "isotropic",
                        "rho": 7600.0,
                        "E": 190e9,
                        "nu": 0.30,
                    },
                ],
            },
            "mesh": {"nx": 8, "ny_per_region": [2, 4], "degree": 2},
            "excitation": {"f_center": 500e3, "source_x": 0.008, "excitation_width": 0.002},
            "sensors": {
                "n_sensors": 3,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
                "sensor_y": 0.003,
            },
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-6},
            "postprocess": {"run_postprocess": False},
        }
    )
    summary = structure_from_config(cfg)
    layout = compute_mesh_layout(cfg, summary)
    tol = mesh_vertical_tolerance(cfg, summary)
    # Pass shallow-copied region dicts so object identity does not match selected_reg
    copied_regions = [dict(r) for r in summary["all_regions"]]
    sspec = resolve_structured_sensors(
        cfg, summary, copied_regions, tol, dim=2, field_layout=False, load_y=0.003, layout=layout
    )
    np.testing.assert_array_equal(sspec.region_indices, [1, 1, 1])
    np.testing.assert_array_equal(sspec.y_element_local, [3, 3, 3])
    np.testing.assert_allclose(sspec.densities, [7600.0, 7600.0, 7600.0])

    # Boundary resolver normalizes explicit None / mixed-case entries cleanly
    bspec = resolve_structured_boundaries(
        {**cfg, "solid_boundaries": {"top": None, "bottom": " Free "}}, summary, layout
    )
    assert bspec.solid_boundaries["top"] == "free"
    assert bspec.solid_boundaries["bottom"] == "free"


def test_3d_acoustic_volume_requires_source_region_and_unstructured_rejects_invalid_obs() -> None:
    """3D acoustic_volume requires explicit source_region; unstructured sensors reject unsupported observables."""
    from wavesimfem.geometry_spec import (
        IrregularGeometrySpec,
        PhysicalRegionSpec,
        SensorLayoutSpec,
        SpongeSpec,
    )
    from wavesimfem.meshing import MeshQualityReport, UnstructuredMesh
    from wavesimfem.spec import resolve_unstructured_regions, resolve_unstructured_sensors

    cfg3 = _base_3d_coupled_cfg(
        structure={
            "mode": "N_layers",
            "layers": [
                {
                    "name": "water_bot",
                    "thickness": 0.002,
                    "material_model": "acoustic_fluid",
                    "rho": 1000.0,
                    "c_fluid": 1500.0,
                },
                {
                    "name": "water_top",
                    "thickness": 0.002,
                    "material_model": "acoustic_fluid",
                    "rho": 1000.0,
                    "c_fluid": 1500.0,
                },
            ],
        },
        excitation={
            "source_kind": "acoustic_volume",
            "source_boundary": "auto",
            "source_region": "water_bot",
            "source_amplitude": 1.0,
        },
        sensors={"observable": "pressure", "sensor_y": 0.001, "sensor_z": 0.006},
        postprocess={"run_postprocess": False},
    )
    s3 = structure_from_config(cfg3)
    l3 = compute_mesh_layout(cfg3, s3)
    b3 = resolve_structured_boundaries(cfg3, s3, l3)
    tol3 = mesh_vertical_tolerance(cfg3, s3)
    with pytest.raises(ValueError, match="acoustic_volume requires source_region"):
        resolve_structured_source(
            {**cfg3, "source_kind": "acoustic_volume", "source_region": None},
            s3,
            b3,
            s3["all_regions"],
            tol3,
        )

    mesh = UnstructuredMesh(
        nodes=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64),
        cell_type="tri3",
        degree=1,
        cells=np.array([[0, 1, 2]], dtype=np.int64),
        cell_tags=np.array([1], dtype=np.int32),
        facets=np.zeros((0, 2), dtype=np.int64),
        facet_tags=np.zeros((0,), dtype=np.int32),
        physical_groups={"plate": (2, 1)},
        quality=MeshQualityReport(
            cell_type="tri3",
            degree=1,
            n_nodes=3,
            n_cells=1,
            n_facets=0,
            h_min=1.0,
            h_max=1.414,
            min_jacobian=1.0,
            bbox=(0.0, 1.0, 0.0, 1.0),
            physical_groups={"plate": (2, 1)},
            dim=2,
        ),
        physical_groups_by_dim={(2, "plate"): 1},
        dim=2,
    )
    for bad_obs in ("darcy_velocity", "bogus_observable"):
        spec = IrregularGeometrySpec(
            mesh_source="parametric_defect",
            mesh_file=None,
            element_type="triangle",
            degree=1,
            lumping="row_sum",
            cad_units="M",
            unit_scale=1.0,
            mesh_size=1.0,
            defect_mesh_size=None,
            save_mesh=False,
            regions=(
                PhysicalRegionSpec(name="plate", material={"name": "plate", "is_acoustic": False}),
            ),
            solid_boundaries=(),
            fluid_boundaries=(),
            cracks=(),
            sponge=SpongeSpec(kind="none"),
            sensors=SensorLayoutSpec(
                coords=np.array([[0.25, 0.25]], dtype=np.float64),
                observable=bad_obs,
            ),
            parametric={},
            dim=2,
        )
        binding = resolve_unstructured_regions(spec, mesh)
        with pytest.raises(ValueError, match="Unsupported unstructured sensor_observable"):
            resolve_unstructured_sensors(spec, mesh, binding)
