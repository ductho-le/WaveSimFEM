"""Unit tests for the shared wavesimfem.spec resolution layer."""

from __future__ import annotations

import threading
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.materials import compute_mesh_layout, mesh_vertical_tolerance, structure_from_config
from wavesimfem.matrix_free.model import build_matrix_free_model
from wavesimfem.matrix_free.model_3d import build_matrix_free_model_3d
from wavesimfem.matrix_free.mpi_3d import CartesianDecomp3D, LocalMPIComm, build_local_submodel_3d
from wavesimfem.spec import (
    BoundarySpec,
    SensorSpec,
    SourceSpec,
    eval_axis_sponge_1d,
    eval_vertical_sponge_1d,
    locate_axis_cells_1d,
    resolve_structured_boundaries,
    resolve_structured_sensors,
    resolve_structured_source,
)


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
