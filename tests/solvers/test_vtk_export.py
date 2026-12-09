"""Dedicated tests for native pure-NumPy binary VTK XML (.vtr/.pvd) export."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from wavesimfem import parse_and_resolve_config, run_simulation
from wavesimfem.device import is_cupy_available
from wavesimfem.matrix_free import build_matrix_free_model
from wavesimfem.vtk_export import StructuredVTKWriter, read_vtr_file


def _trilayer_cfg(out_dir: Path, *, degree: int = 2, write_vtk: bool = True) -> dict:
    return {
        "solver": {
            "type": "explicit",
            "device": "cpu",
            "CFL": 0.7,
            "duration": 2.0e-6,
            "steps_per_period": 20,
        },
        "geometry": {"sensing_length": 0.010, "absorb_length": 0.002},
        "structure": {
            "mode": "plate_in_halfspaces",
            "bottom_halfspace": {
                "name": "water_bot",
                "thickness": 0.0015,
                "absorb_depth": 0.0005,
                "material_model": "fluid",
                "fluid_formulation": "acoustic",
                "rho": 1000.0,
                "c": 1480.0,
            },
            "layers": [
                {
                    "name": "al_plate",
                    "thickness": 0.001,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70e9,
                    "nu": 0.33,
                }
            ],
            "top_halfspace": {
                "name": "water_top",
                "thickness": 0.0015,
                "absorb_depth": 0.0005,
                "material_model": "fluid",
                "fluid_formulation": "acoustic",
                "rho": 1000.0,
                "c": 1480.0,
            },
        },
        "acoustic_boundaries": {
            "top": "radiation",
            "bottom": "radiation",
            "left": "rigid",
            "right": "radiation",
        },
        "excitation": {
            "source_kind": "traction",
            "source_boundary": "interface",
            "source_y": 0.001,
            "source_region": "al_plate",
            "f_center": 5e5,
            "source_x": 0.005,
            "source_fx": 0.3,
            "source_fy": 0.9,
        },
        "mesh": {"nx": 10, "ny_per_region": [2, 2, 2], "degree": degree, "max_frequency": 1e6},
        "sensors": {
            "observable": "pressure",
            "sensor_y": -0.0005,
            "n_sensors": 4,
            "sensor_offset": 0.001,
            "sensor_pitch": 0.001,
        },
        "postprocess": {"run_postprocess": False},
        "output": {
            "output_dir": str(out_dir),
            "write_vtk": write_vtk,
            "target_snapshots": 4,
            "quick_plot": False,
        },
    }


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_vtk_writer_round_trip_bit_exact_multislab(tmp_path, dtype):
    cfg = parse_and_resolve_config(custom_cfg=_trilayer_cfg(tmp_path, degree=2))
    model = build_matrix_free_model(cfg)
    rng = np.random.default_rng(7)
    u1 = rng.standard_normal((model.Ny_s, model.Nx)).astype(dtype)
    u2 = rng.standard_normal((model.Ny_s, model.Nx)).astype(dtype)
    v1 = rng.standard_normal((model.Ny_s, model.Nx)).astype(dtype)
    v2 = rng.standard_normal((model.Ny_s, model.Nx)).astype(dtype)
    p = rng.standard_normal((model.Ny_f, model.Nx)).astype(dtype)

    with StructuredVTKWriter(tmp_path, model, dtype=dtype) as writer:
        writer.write_step(0, 0.0, u1=u1, u2=u2, v1=v1, v2=v2, p=p)
        writer.write_step(5, 1.25e-6, u1=2 * u1, u2=-u2, p=3 * p)

    # Multi-slab fluid stack emits 2 fluid parts per timestep (water_bot & water_top)
    pvd_p = ET.parse(tmp_path / "fluid_pressure.pvd").getroot()
    datasets_p = list(pvd_p.iter("DataSet"))
    assert len(datasets_p) == 4  # 2 steps x 2 disjoint fluid slabs
    assert {ds.attrib["part"] for ds in datasets_p} == {"0", "1"}

    # Verify bit-exact round-trip of slab 0 & slab 1 pressure and coordinates
    slab0, slab1 = model.fluid_slabs[0], model.fluid_slabs[1]
    s0_file = tmp_path / datasets_p[0].attrib["file"]
    s1_file = tmp_path / datasets_p[1].attrib["file"]
    d0 = read_vtr_file(s0_file)
    d1 = read_vtr_file(s1_file)
    np.testing.assert_array_equal(
        d0["point_data"]["pressure"],
        p[slab0.node_row_start : slab0.node_row_end + 1, :].ravel(),
    )
    np.testing.assert_array_equal(
        d1["point_data"]["pressure"],
        p[slab1.node_row_start : slab1.node_row_end + 1, :].ravel(),
    )

    # Solid displacement + velocity round-trip
    pvd_s = ET.parse(tmp_path / "solid_wavefield.pvd").getroot()
    datasets_s = list(pvd_s.iter("DataSet"))
    assert len(datasets_s) == 2
    ds0 = read_vtr_file(tmp_path / datasets_s[0].attrib["file"])
    disp = ds0["point_data"]["displacement"]
    vel = ds0["point_data"]["velocity"]
    assert disp.shape == (model.Ny_s * model.Nx, 3)
    np.testing.assert_array_equal(disp[:, 0], u1.ravel())
    np.testing.assert_array_equal(disp[:, 1], u2.ravel())
    np.testing.assert_array_equal(disp[:, 2], 0.0)
    np.testing.assert_array_equal(vel[:, 0], v1.ravel())
    np.testing.assert_array_equal(vel[:, 1], v2.ravel())


def test_vtk_cross_engine_parity_matrix_free_cpu_csr_and_cuda(tmp_path):
    cfg_csr = _trilayer_cfg(tmp_path / "csr", degree=2)
    cfg_csr["solver"]["engine"] = "csr"
    run_simulation(cfg=cfg_csr)

    cfg_mf = _trilayer_cfg(tmp_path / "mf_cpu", degree=2)
    cfg_mf["solver"]["engine"] = "matrix_free"
    run_simulation(cfg=cfg_mf)

    def _load_final_frames(out_dir: Path) -> tuple[np.ndarray, np.ndarray]:
        vtr_s = sorted((out_dir / "vtk_snapshots").glob("solid_*.vtr"))
        vtr_p = sorted((out_dir / "vtk_snapshots").glob("fluid_*.vtr"))
        assert len(vtr_s) >= 2 and len(vtr_p) >= 2
        return (
            read_vtr_file(vtr_s[-1])["point_data"]["displacement"],
            read_vtr_file(vtr_p[-1])["point_data"]["pressure"],
        )

    u_csr, p_csr = _load_final_frames(tmp_path / "csr")
    u_cpu, p_cpu = _load_final_frames(tmp_path / "mf_cpu")
    assert np.max(np.abs(u_csr)) > 0.0 and np.max(np.abs(p_csr)) > 0.0
    np.testing.assert_allclose(u_cpu, u_csr, rtol=1e-6, atol=1e-6 * np.max(np.abs(u_csr)))
    np.testing.assert_allclose(p_cpu, p_csr, rtol=1e-6, atol=1e-6 * np.max(np.abs(p_csr)))

    if is_cupy_available():
        for integ in ("rk4", "central_diff"):
            out_gpu = tmp_path / f"mf_cuda_{integ}"
            cfg_gpu = _trilayer_cfg(out_gpu, degree=2)
            cfg_gpu["solver"].update(
                device="cuda", engine="matrix_free", integrator=integ, cuda_graphs=True
            )
            run_simulation(cfg=cfg_gpu)
            u_gpu, p_gpu = _load_final_frames(out_gpu)
            assert np.isfinite(u_gpu).all() and np.max(np.abs(u_gpu)) > 0.0
            assert np.isfinite(p_gpu).all() and np.max(np.abs(p_gpu)) > 0.0
            if integ == "rk4":
                np.testing.assert_allclose(
                    u_gpu, u_csr, rtol=1e-6, atol=1e-6 * np.max(np.abs(u_csr))
                )
                np.testing.assert_allclose(
                    p_gpu, p_csr, rtol=1e-6, atol=1e-6 * np.max(np.abs(p_csr))
                )


def test_write_vtx_alias_triggers_vtk_output_with_warning(tmp_path):
    cfg = _trilayer_cfg(tmp_path / "alias", degree=1, write_vtk=False)
    del cfg["output"]["write_vtk"]
    cfg["output"]["write_vtx"] = True
    with pytest.warns(DeprecationWarning, match="write_vtx"):
        run_simulation(cfg=cfg)
    assert (tmp_path / "alias" / "solid_wavefield.pvd").is_file()
    assert (tmp_path / "alias" / "fluid_pressure.pvd").is_file()


def test_vtk_zlib_base64_empty_array_roundtrip():
    from wavesimfem.vtk_export import _decode_zlib_base64, _encode_zlib_base64

    empty = np.empty(0, dtype="<f4")
    encoded = _encode_zlib_base64(empty)
    decoded = _decode_zlib_base64(encoded, 0, np.dtype("<f4"))
    assert decoded.dtype == np.dtype("<f4")
    assert decoded.size == 0
