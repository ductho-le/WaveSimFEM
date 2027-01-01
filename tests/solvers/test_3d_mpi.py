"""Tests for the Multi-GPU CUDA-aware MPI 3D Cartesian slab/pencil engine (v1.5.0)."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from wavesimfem.cli import build_parser
from wavesimfem.config import parse_and_resolve_config
from wavesimfem.constitutive_3d import matrix_to_voigt21, rotate_voigt_3d, rotation_matrix_y
from wavesimfem.device import select_device
from wavesimfem.matrix_free import build_matrix_free_model_3d, solve_matrix_free
from wavesimfem.matrix_free.mpi_3d import (
    CartesianDecomp3D,
    LocalMPIComm,
    run_local_mpi_3d,
)
from wavesimfem.vtk_export import StructuredVTKWriter, read_vtr_file

_HAS_GPU = select_device("auto").is_gpu


def _coupled_3d_cfg(
    *,
    nx: int = 6,
    nz: int = 6,
    degree: int = 2,
    integrator: str = "rk4",
    observable: str = "displacement",
    periodic_x: bool = False,
    periodic_z: bool = False,
    spatial_profile: str = "gaussian",
    visco: bool = True,
    sponge: bool = True,
    radiation: bool = True,
    solid_dirichlet: bool = False,
    duration: float = 1.6e-7,
) -> dict[str, Any]:
    """Build a rich 3D coupled solid-fluid configuration exercising seams and corner edges."""
    L_sens = 6.0e-3
    W_sens = 6.0e-3
    L_abs = 0.0 if (periodic_x or not sponge) else 1.5e-3
    W_abs = 0.0 if (periodic_z or not sponge) else 1.5e-3
    L_tot = L_sens + 2.0 * L_abs
    W_tot = W_sens + 2.0 * W_abs

    # Genuine 21-component rotated orthotropic (monoclinic/anisotropic) stiffness + viscosity
    c_ortho = np.zeros((6, 6), dtype=np.float64)
    c_ortho[0, 0] = 140.0e9
    c_ortho[1, 1] = 14.0e9
    c_ortho[2, 2] = 14.0e9
    c_ortho[0, 1] = c_ortho[1, 0] = 5.5e9
    c_ortho[0, 2] = c_ortho[2, 0] = 5.5e9
    c_ortho[1, 2] = c_ortho[2, 1] = 6.0e9
    c_ortho[3, 3] = 4.0e9
    c_ortho[4, 4] = 6.5e9
    c_ortho[5, 5] = 6.5e9
    c_rot = rotate_voigt_3d(c_ortho, rotation_matrix_y(25.0))

    solid_layer: dict[str, Any] = {
        "name": "AnisoPlate",
        "thickness": 1.0e-3,
        "material_model": "viscoelastic" if visco else "anisotropic",
        "rho": 1600.0,
        "C": matrix_to_voigt21(c_rot).tolist(),
    }
    if visco:
        eta = 1.2e-9 if integrator == "rkl2_split" else 2.0e-10
        solid_layer["Cv"] = matrix_to_voigt21(eta * c_rot).tolist()

    fluid_layer: dict[str, Any] = {
        "name": "Water",
        "thickness": 1.2e-3,
        "material_model": "fluid",
        "fluid_formulation": "acoustic",
        "rho": 1000.0,
        "c": 1480.0,
    }

    sbcs = {
        "top": "free",
        "bottom": "fixed" if solid_dirichlet else "free",
        "left": "periodic" if periodic_x else ("roller_x" if solid_dirichlet else "free"),
        "right": "periodic" if periodic_x else "free",
        "back": "periodic" if periodic_z else ("roller_z" if solid_dirichlet else "free"),
        "front": "periodic" if periodic_z else "free",
    }
    abcs = {
        "top": "radiation" if radiation else "rigid",
        "bottom": "rigid",
        "left": "periodic" if periodic_x else ("radiation" if radiation else "rigid"),
        "right": "periodic" if periodic_x else ("radiation" if radiation else "rigid"),
        "back": "periodic" if periodic_z else ("radiation" if radiation else "rigid"),
        "front": "periodic" if periodic_z else ("radiation" if radiation else "rigid"),
    }

    # Place sensors across all 4 quadrants + directly on seam coordinates!
    sy = 0.0016 if observable in ("pressure", "particle_velocity") else 0.0005
    sensor_pts = [
        [0.20 * L_tot, sy, 0.25 * W_tot],
        [0.50 * L_tot, sy, 0.25 * W_tot],  # on x-seam!
        [0.80 * L_tot, sy, 0.25 * W_tot],
        [0.20 * L_tot, sy, 0.50 * W_tot],  # on z-seam!
        [0.50 * L_tot, sy, 0.50 * W_tot],  # on 4-way corner edge!
        [0.80 * L_tot, sy, 0.75 * W_tot],
    ]

    exc: dict[str, Any] = {
        "source_kind": "traction",
        "source_boundary": "bottom" if not solid_dirichlet else "interface",
        "source_type": "ricker",
        "f_center": 1.0e6,
        "traction_max": 1.0e6,
        "excitation_width": 0.9e-3 if (periodic_x or periodic_z) else 1.5e-3,
        "source_x": 0.45 * L_tot,
        "source_z": 0.48 * W_tot,
        "source_fx": 0.3,
        "source_fy": 0.9,
        "source_fz": 0.2,
        "spatial_profile": spatial_profile,
    }
    if solid_dirichlet:
        exc["source_y"] = 1.0e-3
    if spatial_profile == "piston":
        exc["piston_radius"] = 1.1e-3

    return {
        "solver": {
            "type": "explicit",
            "CFL": 0.45,
            "integrator": integrator,
            "step_bound": "certified",
            "device": "cpu",
            "precision": "double",
            "duration": duration,
            "record_energy": True,
        },
        "geometry": {
            "dimension": 3,
            "sensing_length": L_sens,
            "absorb_length": L_abs,
            "sensing_width": W_sens,
            "absorb_width": W_abs,
        },
        "structure": {
            "mode": "N_layers",
            "layers": [solid_layer, fluid_layer],
        },
        "solid_boundaries": sbcs,
        "acoustic_boundaries": abcs,
        "excitation": exc,
        "mesh": {
            "nx": nx,
            "ny_per_region": [2, 2],
            "nz": nz,
            "degree": degree,
            "quadrature": "gll",
        },
        "sensors": {
            "observable": observable,
            "region": "Water" if observable in ("pressure", "particle_velocity") else "AnisoPlate",
            "sensor_y": sy,
            "points": sensor_pts,
            "sample_rate": "50 MHz",
        },
        "postprocess": {"run_postprocess": False},
        "output": {"write_vtk": False, "quick_plot": False},
    }


def _extract_history_arrays(res: Any) -> list[np.ndarray]:
    if hasattr(res, "histories"):
        return [np.asarray(res.histories[k]) for k in sorted(res.histories)]
    return [
        np.asarray(res.sensor_data_x),
        np.asarray(res.sensor_data_y),
        np.asarray(res.sensor_data_z),
    ]


def _assert_parity(ref: Any, mpi_res: Any, tol: float = 1e-12) -> None:
    assert mpi_res.n_steps == ref.n_steps
    assert np.isclose(mpi_res.dt, ref.dt, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(mpi_res.times, ref.times, rtol=1e-14, atol=1e-18)

    ref_h = _extract_history_arrays(ref)
    mpi_h = _extract_history_arrays(mpi_res)
    assert len(ref_h) == len(mpi_h)
    max_sig = max(float(np.max(np.abs(a))) for a in ref_h)
    assert max_sig > 0.0, "Signal must be non-trivial"
    for r_arr, m_arr in zip(ref_h, mpi_h, strict=True):
        err = float(np.max(np.abs(m_arr - r_arr)))
        assert err <= tol * max(max_sig, 1.0), (
            f"Sensor parity error {err:.3e} > {tol:.3e}*{max_sig:.3e}"
        )

    if (
        getattr(ref, "fluid_energy", None) is not None
        and getattr(mpi_res, "fluid_energy", None) is not None
    ):
        ref_e = np.asarray(ref.fluid_energy)
        mpi_e = np.asarray(mpi_res.fluid_energy)
        e_scale = max(float(np.max(np.abs(ref_e))), 1e-30)
        e_err = float(np.max(np.abs(mpi_e - ref_e)))
        assert e_err <= tol * e_scale, (
            f"Global fluid energy parity error {e_err:.3e} vs scale {e_scale:.3e}"
        )


def test_cartesian_decomp_3d_and_cli_config() -> None:
    # Unbalanced 5x5 grid across 2x2 ranks -> slabs (3, 2) x (3, 2)
    decomps = [
        CartesianDecomp3D.build(r, 4, 5, 5, 3, periodic_x=False, periodic_z=False, mpi_grid=(2, 2))
        for r in range(4)
    ]
    assert [(d.ex0, d.ex1, d.ez0, d.ez1) for d in decomps] == [
        (0, 3, 0, 3),
        (3, 5, 0, 3),
        (0, 3, 3, 5),
        (3, 5, 3, 5),
    ]
    assert decomps[0].nbr_xm == -1 and decomps[0].nbr_xp == 1 and decomps[0].nbr_zp == 2
    assert decomps[3].nbr_xm == 2 and decomps[3].nbr_xp == -1 and decomps[3].nbr_zm == 1

    # Periodic 2x2 ring -> opposite neighbors wrap onto the same peer
    # (distinct MPI tags prevent collision)
    d_per = CartesianDecomp3D.build(
        0, 4, 4, 4, 2, periodic_x=True, periodic_z=True, mpi_grid="auto"
    )
    assert (d_per.px, d_per.pz) == (2, 2)
    assert d_per.nbr_xm == 1 and d_per.nbr_xp == 1
    assert d_per.nbr_zm == 2 and d_per.nbr_zp == 2

    # CLI parser & config schema validation
    parser = build_parser()
    ns = parser.parse_args(["-c", "dummy.yaml", "--mpi", "--mpi-grid", "2x2"])
    assert ns.mpi is True
    assert ns.mpi_grid == "2x2"

    cfg = _coupled_3d_cfg()
    cfg["solver"]["mpi_grid"] = "2x2"
    cfg["solver"]["cuda_aware_mpi"] = "auto"
    resolved = parse_and_resolve_config(custom_cfg=cfg)
    assert resolved["mpi_grid"] == [2, 2]
    assert resolved["cuda_aware_mpi"] == "auto"

    bad = _coupled_3d_cfg()
    bad["solver"]["mpi_grid"] = [0, 2]
    with pytest.raises(ValueError, match="mpi_grid"):
        parse_and_resolve_config(custom_cfg=bad)


@pytest.mark.parametrize(
    ("mpi_grid", "nx", "nz", "degree", "observable", "solid_dirichlet"),
    [
        ((2, 1), 6, 4, 2, "displacement", False),
        ((1, 2), 4, 6, 2, "pressure", True),
        ((2, 2), 5, 5, 3, "particle_velocity", False),  # unbalanced 5x5 + Q3 + 4-way corner edges!
    ],
)
def test_3d_mpi_parity_cpu_2x1_1x2_2x2(
    mpi_grid: tuple[int, int],
    nx: int,
    nz: int,
    degree: int,
    observable: str,
    solid_dirichlet: bool,
) -> None:
    cfg = _coupled_3d_cfg(
        nx=nx,
        nz=nz,
        degree=degree,
        observable=observable,
        solid_dirichlet=solid_dirichlet,
        duration=1.2e-7,
    )
    resolved = parse_and_resolve_config(custom_cfg=cfg)
    ref_model = build_matrix_free_model_3d(resolved)
    ref = solve_matrix_free(ref_model, device="cpu", quiet=True)
    mpi_res = run_local_mpi_3d(resolved, mpi_grid=mpi_grid, device="cpu", quiet=True)
    assert mpi_res.runtime["mpi_ranks"] == mpi_grid[0] * mpi_grid[1]
    assert mpi_res.runtime["mpi_grid"] == list(mpi_grid)
    _assert_parity(ref, mpi_res, tol=1e-12)


def test_3d_mpi_periodic_ring_2x2_and_piston() -> None:
    cfg = _coupled_3d_cfg(
        nx=4,
        nz=4,
        degree=2,
        observable="pressure",
        periodic_x=True,
        periodic_z=True,
        spatial_profile="piston",
        sponge=False,
        radiation=False,
        duration=1.4e-7,
    )
    resolved = parse_and_resolve_config(custom_cfg=cfg)
    ref = solve_matrix_free(build_matrix_free_model_3d(resolved), device="cpu", quiet=True)
    mpi_res = run_local_mpi_3d(resolved, mpi_grid=(2, 2), device="cpu", quiet=True)
    _assert_parity(ref, mpi_res, tol=1e-12)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
def test_3d_mpi_rkl2_split_parity_2x2(device: str) -> None:
    if device.startswith("cuda") and not _HAS_GPU:
        pytest.skip("CUDA GPU not available")
    cfg = _coupled_3d_cfg(
        nx=4,
        nz=4,
        degree=2,
        integrator="rkl2_split",
        observable="displacement",
        visco=True,
        sponge=True,
        radiation=True,
        duration=1.2e-7,
    )
    cfg["solver"]["device"] = device
    resolved = parse_and_resolve_config(custom_cfg=cfg)
    ref = solve_matrix_free(build_matrix_free_model_3d(resolved), device="cpu", quiet=True)
    mpi_res = run_local_mpi_3d(resolved, mpi_grid=(2, 2), device=device, quiet=True)
    assert mpi_res.runtime["integrator"] == "RKL2-split"
    _assert_parity(ref, mpi_res, tol=1e-11)


@pytest.mark.gpu
def test_3d_mpi_gpu_parity_2x2_q3_coupled() -> None:
    if not _HAS_GPU:
        pytest.skip("CUDA GPU not available")
    cfg = _coupled_3d_cfg(
        nx=5,
        nz=4,
        degree=3,
        integrator="rk4",
        observable="particle_velocity",
        periodic_x=False,
        periodic_z=True,
        visco=True,
        sponge=True,
        radiation=True,
        solid_dirichlet=True,
        duration=1.0e-7,
    )
    cfg["solver"]["device"] = "cuda:0"
    resolved = parse_and_resolve_config(custom_cfg=cfg)
    ref_cpu = solve_matrix_free(build_matrix_free_model_3d(resolved), device="cpu", quiet=True)
    ref_gpu = solve_matrix_free(build_matrix_free_model_3d(resolved), device="cuda:0", quiet=True)
    mpi_gpu = run_local_mpi_3d(resolved, mpi_grid=(2, 2), device="cuda:0", quiet=True)
    assert mpi_gpu.runtime["engine"] == "matrix_free_mpi_cuda_3d"
    _assert_parity(ref_cpu, mpi_gpu, tol=1e-11)
    _assert_parity(ref_gpu, mpi_gpu, tol=1e-12)


def test_3d_mpi_pvtr_vtr_roundtrip(tmp_path: Path) -> None:
    cfg = _coupled_3d_cfg(
        nx=4,
        nz=4,
        degree=2,
        observable="pressure",
        sponge=False,
        radiation=False,
        visco=False,
        duration=0.8e-7,
    )
    cfg["output"]["write_vtk"] = True
    cfg["output"]["vtk_mode"] = "volume"
    cfg["output"]["target_snapshots"] = 2

    ref_dir = tmp_path / "single"
    mpi_dir = tmp_path / "mpi_2x2"
    cfg_ref = {**cfg, "output": {**cfg["output"], "output_dir": str(ref_dir)}}
    cfg_mpi = {**cfg, "output": {**cfg["output"], "output_dir": str(mpi_dir)}}

    resolved_ref = parse_and_resolve_config(custom_cfg=cfg_ref)
    ref_model = build_matrix_free_model_3d(resolved_ref)
    with StructuredVTKWriter(ref_dir, ref_model, vtk_mode="volume") as w_ref:
        solve_matrix_free(ref_model, device="cpu", quiet=True, vtk_writer=w_ref)

    resolved_mpi = parse_and_resolve_config(custom_cfg=cfg_mpi)
    run_local_mpi_3d(resolved_mpi, mpi_grid=(2, 2), device="cpu", quiet=True)

    # Check PVD and PVTR masters exist and reference 4 rank pieces with exact tiling extents
    assert (mpi_dir / "solid_wavefield.pvd").is_file()
    assert (mpi_dir / "fluid_pressure.pvd").is_file()
    pvtr_files = sorted((mpi_dir / "vtk_snapshots").glob("fluid_step*_slab0.pvtr"))
    assert len(pvtr_files) >= 2
    last_pvtr = pvtr_files[-1]
    root = ET.fromstring(last_pvtr.read_text(encoding="utf-8"))
    grid = root.find("PRectilinearGrid")
    assert grid is not None
    whole_ext = [int(v) for v in grid.attrib["WholeExtent"].split()]
    pieces = grid.findall("Piece")
    assert len(pieces) == 4

    # Read reference single-rank final fluid VTR
    ref_vtrs = sorted((ref_dir / "vtk_snapshots").glob("fluid_step*_slab0.vtr"))
    ref_data = read_vtr_file(ref_vtrs[-1])
    nx_tot = whole_ext[1] - whole_ext[0] + 1
    ny_tot = whole_ext[3] - whole_ext[2] + 1
    nz_tot = whole_ext[5] - whole_ext[4] + 1
    assert ref_data["extent"] == whole_ext
    ref_p = ref_data["point_data"]["pressure"].reshape(nz_tot, ny_tot, nx_tot)

    # Reconstruct full 3D fluid field from the 4 MPI piece .vtr files and verify exact match!
    recon = np.full((nz_tot, ny_tot, nx_tot), np.nan, dtype=np.float32)
    for pc in pieces:
        ext = [int(v) for v in pc.attrib["Extent"].split()]
        src = last_pvtr.parent / pc.attrib["Source"]
        assert src.is_file()
        d = read_vtr_file(src)
        assert d["extent"] == ext
        ix0, ix1, iy0, iy1, iz0, iz1 = ext
        p_piece = d["point_data"]["pressure"].reshape(iz1 - iz0 + 1, iy1 - iy0 + 1, ix1 - ix0 + 1)
        # Seam overlaps must match identically across neighbor ranks
        sub = recon[iz0 : iz1 + 1, iy0 : iy1 + 1, ix0 : ix1 + 1]
        already = ~np.isnan(sub)
        if np.any(already):
            np.testing.assert_allclose(sub[already], p_piece[already], rtol=1e-6, atol=1e-7)
        recon[iz0 : iz1 + 1, iy0 : iy1 + 1, ix0 : ix1 + 1] = p_piece

    assert not np.isnan(recon).any()
    max_p = float(np.max(np.abs(ref_p)))
    assert max_p > 0.0
    np.testing.assert_allclose(recon, ref_p, rtol=1e-5, atol=1e-6 * max_p)


def test_local_mpi_comm_collectives_with_none() -> None:
    """Ensure LocalMPIComm collectives handle None payloads without deadlocking."""
    import threading

    comms = LocalMPIComm.create_group(3)
    out: list[Any] = [None] * 3

    def _run(r: int) -> None:
        g = comms[r].gather(None if r == 1 else r, root=0)
        b = comms[r].bcast(None if r == 0 else 99, root=0)
        out[r] = (g, b)

    ts = [threading.Thread(target=_run, args=(r,)) for r in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=5.0)
        assert not t.is_alive()
    assert out[0] == ([0, None, 2], None)
    assert out[1] == (None, None)
    assert out[2] == (None, None)


# ---------------------------------------------------------------------------
# Phase 2 Regression Tests (MPI 3D, Config, CLI, Routing & Imports)
# ---------------------------------------------------------------------------
def test_fresh_process_imports_have_no_circular_import() -> None:
    """[P0-01] Standalone imports of sparse_ops/unstructured_ops/vtk_export must succeed."""
    import os
    import subprocess
    import sys

    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    for stmt in (
        "import wavesimfem.sparse_ops",
        "import wavesimfem.unstructured_ops",
        "import wavesimfem.unstructured_ops_3d",
        "import wavesimfem.vtk_export",
        (
            "from wavesimfem import SparseWaveOperators, StructuredVTKWriter, "
            "node_coordinates, read_vtr_file"
        ),
    ):
        proc = subprocess.run(
            [sys.executable, "-c", stmt],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert proc.returncode == 0, f"{stmt} failed:\n{proc.stderr}"


def test_3d_mpi_multilayer_sensors_auto_observable_and_out_of_region() -> None:
    """[P0-24] Multi-layer solid & fluid particle_velocity sensors + auto observable + rejection."""
    # 1. Two solid layers with sensors in both layers
    cfg_2s = _coupled_3d_cfg(
        nx=4, nz=4, degree=2, observable="displacement", visco=False, sponge=False, radiation=False
    )
    solid_top = {
        "name": "SteelTop",
        "thickness": 1.0e-3,
        "material_model": "isotropic",
        "rho": 7850.0,
        "E": 210.0e9,
        "nu": 0.29,
    }
    cfg_2s["structure"]["layers"][1] = solid_top
    cfg_2s["sensors"].pop("region", None)
    cfg_2s["sensors"].pop("sensor_y", None)
    cfg_2s["sensors"]["points"] = [
        [2.0e-3, 0.5e-3, 2.0e-3],
        [4.0e-3, 1.5e-3, 4.0e-3],
    ]
    cfg_2s["solver"]["duration"] = 0.8e-7
    r_2s = parse_and_resolve_config(custom_cfg=cfg_2s)
    ref_2s = solve_matrix_free(build_matrix_free_model_3d(r_2s), device="cpu", quiet=True)
    mpi_2s = run_local_mpi_3d(r_2s, mpi_grid=(2, 2), device="cpu", quiet=True)
    _assert_parity(ref_2s, mpi_2s, tol=1e-12)

    # 2. Two fluid layers (Oil + AnisoPlate + Water) with particle_velocity in both fluids
    oil = {
        "name": "Oil",
        "thickness": 1.0e-3,
        "material_model": "fluid",
        "fluid_formulation": "acoustic",
        "rho": 850.0,
        "c": 1350.0,
    }
    cfg_2f = _coupled_3d_cfg(
        nx=4,
        nz=4,
        degree=2,
        observable="particle_velocity",
        visco=False,
        sponge=False,
        radiation=False,
    )
    cfg_2f["structure"]["layers"] = [
        oil,
        cfg_2f["structure"]["layers"][0],
        cfg_2f["structure"]["layers"][1],
    ]
    cfg_2f["mesh"]["ny_per_region"] = [2, 2, 2]
    cfg_2f["excitation"]["source_boundary"] = "interface"
    cfg_2f["excitation"]["source_y"] = 1.0e-3
    cfg_2f["sensors"].pop("region", None)
    cfg_2f["sensors"].pop("sensor_y", None)
    cfg_2f["sensors"]["points"] = [
        [2.0e-3, 0.5e-3, 2.0e-3],  # Oil (rho=850)
        [4.0e-3, 2.6e-3, 4.0e-3],  # Water (rho=1000)
    ]
    cfg_2f["solver"]["duration"] = 0.8e-7
    r_2f = parse_and_resolve_config(custom_cfg=cfg_2f)
    ref_2f = solve_matrix_free(build_matrix_free_model_3d(r_2f), device="cpu", quiet=True)
    mpi_2f = run_local_mpi_3d(r_2f, mpi_grid=(2, 2), device="cpu", quiet=True)
    _assert_parity(ref_2f, mpi_2f, tol=1e-12)
    # Global solid/pressure DOF provenance [P1-32]
    assert mpi_2f.runtime["solid_dofs"] == ref_2f.runtime["solid_dofs"]
    assert mpi_2f.runtime["pressure_dofs"] == ref_2f.runtime["pressure_dofs"]

    # 3. observable='auto' with solid sensor_points and omitted sensor_y
    cfg_auto = _coupled_3d_cfg(
        nx=4, nz=4, degree=2, observable="auto", visco=False, sponge=False, radiation=False
    )
    cfg_auto["sensors"].pop("region", None)
    cfg_auto["sensors"].pop("sensor_y", None)
    cfg_auto["sensors"]["points"] = [[2.0e-3, 0.5e-3, 2.0e-3], [4.0e-3, 0.5e-3, 4.0e-3]]
    cfg_auto["solver"]["duration"] = 0.6e-7
    r_auto = parse_and_resolve_config(custom_cfg=cfg_auto)
    ref_auto = solve_matrix_free(build_matrix_free_model_3d(r_auto), device="cpu", quiet=True)
    mpi_auto = run_local_mpi_3d(r_auto, mpi_grid=(2, 1), device="cpu", quiet=True)
    assert (
        set(mpi_auto.histories)
        == set(ref_auto.histories)
        == {
            "sensor_data_x",
            "sensor_data_y",
            "sensor_data_z",
        }
    )
    _assert_parity(ref_auto, mpi_auto, tol=1e-12)

    # 4. Out-of-region sensor raises ValueError collectively in build_local_submodel_3d
    from wavesimfem.matrix_free.mpi_3d import build_local_submodel_3d

    r_bad = dict(r_auto)
    r_bad["sensor_observable"] = "displacement"
    r_bad["sensor_points"] = [[2.0e-3, 0.5e-3, 2.0e-3], [4.0e-3, 1.8e-3, 4.0e-3]]
    comm0 = LocalMPIComm.create_group(1)[0]
    decomp0 = CartesianDecomp3D.build(0, 1, 4, 4, 2)
    with pytest.raises(ValueError, match="compatible"):
        build_local_submodel_3d(r_bad, decomp0, comm0)


@pytest.mark.parametrize(
    ("source_kind", "source_boundary", "spatial_profile"),
    [
        ("acoustic_volume", "auto", "gaussian"),
        ("acoustic_volume", "auto", "uniform"),
        ("acoustic_volume", "auto", "line_z"),
        ("traction", "left", "line_z"),
        ("traction", "left", "piston"),
        ("traction", "back", "piston"),
        ("acoustic_normal_acceleration", "left", "gaussian"),
        ("acoustic_normal_acceleration", "left", "piston"),
        ("acoustic_pressure", "top", "piston"),
        ("acoustic_pressure", "left", "gaussian"),
        ("acoustic_pressure", "back", "piston"),
    ],
)
def test_3d_mpi_source_profiles_parity(
    source_kind: str, source_boundary: str, spatial_profile: str
) -> None:
    """[P0-25] & [P0-09] All 3D source kinds/profiles match single-rank reference under MPI."""
    cfg = _coupled_3d_cfg(
        nx=4,
        nz=4,
        degree=2,
        observable="pressure" if source_kind.startswith("acoustic") else "displacement",
        visco=False,
        sponge=False,
        radiation=False,
        duration=0.8e-7,
    )
    exc = cfg["excitation"]
    exc["source_kind"] = source_kind
    exc["source_boundary"] = source_boundary
    exc["spatial_profile"] = spatial_profile
    if source_boundary == "left":
        exc["source_x"] = 0.0
    elif source_boundary == "back":
        exc["source_z"] = 0.0
    if spatial_profile == "piston":
        exc["piston_radius"] = 0.4e-3
    if source_kind != "traction":
        exc.pop("traction_max", None)
        exc["source_amplitude"] = 1.0e5
        if source_kind == "acoustic_volume":
            exc["source_region"] = "Water"
            # Omit source_y so default must pick Water midpoint (not domain midpoint!)
            exc.pop("source_y", None)
            # Make solid thicker so domain midpoint falls INSIDE solid!
            cfg["structure"]["layers"][0]["thickness"] = 3.0e-3
            cfg["sensors"]["sensor_y"] = 3.6e-3
            cfg["sensors"]["points"] = [[2.0e-3, 3.6e-3, 2.0e-3], [4.0e-3, 3.6e-3, 4.0e-3]]
    resolved = parse_and_resolve_config(custom_cfg=cfg)
    ref = solve_matrix_free(build_matrix_free_model_3d(resolved), device="cpu", quiet=True)
    mpi_res = run_local_mpi_3d(resolved, mpi_grid=(2, 2), device="cpu", quiet=True)
    _assert_parity(ref, mpi_res, tol=1e-12)


def test_3d_mpi_meta_skips_build_problem_and_publish_error_broadcasts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[P0-26] & [P1-34] run_simulation(mpi=True) never calls build_problem and never deadlocks."""
    import threading

    import wavesimfem.matrix_free.mpi_3d as mpi_mod
    import wavesimfem.solvers as solvers_mod

    cfg = _coupled_3d_cfg(
        nx=4, nz=4, degree=2, observable="pressure", visco=False, sponge=False, radiation=False
    )
    cfg["solver"]["duration"] = 0.5e-7
    cfg["output"]["output_dir"] = str(tmp_path / "mpi_pub")

    def _forbid_build_problem(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("build_problem must NOT be called during MPI rank-0 publishing")

    monkeypatch.setattr(solvers_mod, "build_problem", _forbid_build_problem)

    comms = LocalMPIComm.create_group(2)
    tls = threading.local()
    monkeypatch.setattr(mpi_mod, "_wrap_comm", lambda _c, **_kw: tls.comm)

    out_files: list[str | None] = [None, None]
    errs: list[BaseException | None] = [None, None]

    def _run_ok(r: int) -> None:
        tls.comm = comms[r]
        try:
            f, _ = solvers_mod.run_simulation(cfg=cfg, mpi=True)
            out_files[r] = f
        except BaseException as exc:
            errs[r] = exc

    ts = [threading.Thread(target=_run_ok, args=(r,)) for r in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=15.0)
        assert not t.is_alive()
    assert errs == [None, None]
    assert out_files[0] is not None and Path(out_files[0]).is_file()

    # Now verify rank-0 publish exception unblocks rank 1 cleanly instead of deadlocking
    def _boom_publish(*_a: Any, **_kw: Any) -> Any:
        raise OSError("simulated disk full")

    monkeypatch.setattr(solvers_mod, "publish_simulation_result", _boom_publish)
    comms2 = LocalMPIComm.create_group(2)
    errs2: list[BaseException | None] = [None, None]

    def _run_fail(r: int) -> None:
        tls.comm = comms2[r]
        try:
            solvers_mod.run_simulation(cfg=cfg, mpi=True)
        except BaseException as exc:
            errs2[r] = exc

    ts2 = [threading.Thread(target=_run_fail, args=(r,)) for r in range(2)]
    for t in ts2:
        t.start()
    for t in ts2:
        t.join(timeout=15.0)
        assert not t.is_alive(), "Rank deadlocked when rank 0 failed during publishing"
    assert isinstance(errs2[0], OSError)
    assert isinstance(errs2[1], RuntimeError)


def test_3d_mpi_ucx_tls_local_rank_zero_dof_subcycling_and_vtk_warn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """[P1-09], [P1-10], [P1-33], [P1-35], [P2-15] MPI guards, UCX parsing, 0-DOF, and warnings."""
    from wavesimfem.matrix_free.mpi_3d import (
        ParallelStructuredVTKWriter,
        _detect_local_rank,
        _resolve_cuda_aware,
        build_local_submodel_3d,
        solve_matrix_free_mpi_3d,
    )

    # [P1-33] UCX_TLS token parsing with ^cuda exclusions + UCX_MODULE_DIR ucx-cuda detection
    monkeypatch.delenv("MPICH_GPU_SUPPORT_ENABLED", raising=False)
    monkeypatch.delenv("OMPI_MCA_opal_cuda_support", raising=False)
    monkeypatch.delenv("OMPI_MCA_OPAL_CUDA_SUPPORT", raising=False)
    monkeypatch.setenv("UCX_MODULE_DIR", "/cvmfs/soft/ucx-cuda/1.14.1/ucx")
    monkeypatch.setenv("UCX_TLS", "rc,sm,^cuda")
    assert _resolve_cuda_aware("auto") is False
    monkeypatch.setenv("UCX_TLS", "all,^cuda_copy,^cuda_ipc")
    assert _resolve_cuda_aware("auto") is False
    monkeypatch.setenv("UCX_TLS", "rc,sm,cuda_copy,cuda_ipc")
    assert _resolve_cuda_aware("auto") is True
    monkeypatch.delenv("UCX_TLS", raising=False)
    assert _resolve_cuda_aware("auto") is True
    monkeypatch.delenv("UCX_MODULE_DIR", raising=False)
    import sys

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "mpi4py", object())
        mp.setattr("ctypes.CDLL", lambda _name: (_ for _ in ()).throw(TypeError("win32")))
        assert _resolve_cuda_aware("auto") is False

    # [P2-15] _detect_local_rank prefers node-local env vars
    comm0 = LocalMPIComm.create_group(1)[0]
    monkeypatch.setenv("SLURM_LOCALID", "3")
    assert _detect_local_rank(comm0) == 3
    monkeypatch.delenv("SLURM_LOCALID", raising=False)
    monkeypatch.setenv("OMPI_COMM_WORLD_LOCAL_RANK", "2")
    assert _detect_local_rank(comm0) == 2
    monkeypatch.delenv("OMPI_COMM_WORLD_LOCAL_RANK", raising=False)

    # [P1-09] String mpi_grid='1x1' works directly in solve_matrix_free_mpi_3d
    cfg_ok = _coupled_3d_cfg(
        nx=2, nz=2, degree=1, observable="pressure", visco=False, sponge=False, radiation=False
    )
    cfg_ok["solver"]["duration"] = 0.4e-7
    res_str = solve_matrix_free_mpi_3d(cfg_ok, comm=comm0, mpi_grid="1x1", device="cpu", quiet=True)
    assert res_str.runtime["mpi_grid"] == [1, 1]

    # [P1-10] subcycling != 'off' rejected in solve_matrix_free_mpi_3d
    cfg_sub = _coupled_3d_cfg(nx=2, nz=2, degree=1, visco=False, sponge=False, radiation=False)
    cfg_sub["solver"]["subcycling"] = "auto"
    with pytest.raises(ValueError, match="subcycling"):
        solve_matrix_free_mpi_3d(cfg_sub, comm=comm0, mpi_grid="1x1", device="cpu", quiet=True)

    # [P1-10] ParallelStructuredVTKWriter warns on explicit vtk_mode='slices'
    cfg_sl = _coupled_3d_cfg(nx=2, nz=2, degree=1, visco=False, sponge=False, radiation=False)
    cfg_sl["output"]["vtk_mode"] = "slices"
    r_sl = parse_and_resolve_config(custom_cfg=cfg_sl)
    bundle_sl = build_local_submodel_3d(r_sl, CartesianDecomp3D.build(0, 1, 2, 2, 1), comm0)
    monkeypatch.setattr(logging.getLogger("wavesimfem"), "propagate", True)
    with caplog.at_level("WARNING", logger="wavesimfem"):
        ParallelStructuredVTKWriter(tmp_path / "vtk_warn", bundle_sl, comm0)
    assert any("vtk_mode='slices'" in rec.message for rec in caplog.records)

    # [P1-35] 0-DOF fluid box raises ValueError (not ZeroDivisionError)
    cfg_0dof = {
        "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-7, "device": "cpu"},
        "geometry": {
            "dimension": 3,
            "sensing_length": 4e-3,
            "absorb_length": 0.0,
            "sensing_width": 4e-3,
            "absorb_width": 0.0,
        },
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "Water",
                "thickness": 2e-3,
                "material_model": "fluid",
                "rho": 1000.0,
                "c": 1500.0,
            },
        },
        "acoustic_boundaries": {
            s: "pressure_release" for s in ("top", "bottom", "left", "right", "back", "front")
        },
        "excitation": {
            "source_kind": "acoustic_volume",
            "source_region": "Water",
            "source_amplitude": 1.0,
            "f_center": 5e5,
            "excitation_width": 1e-3,
        },
        "mesh": {"nx": 2, "ny_per_region": [1], "nz": 2, "degree": 1, "quadrature": "gll"},
        "sensors": {"observable": "pressure", "points": [[2e-3, 1e-3, 2e-3]]},
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False},
    }
    with pytest.raises(ValueError, match="no active unknowns"):
        solve_matrix_free_mpi_3d(cfg_0dof, comm=comm0, mpi_grid="1x1", device="cpu", quiet=True)


def test_config_cli_and_solver_routing_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """[P0-06], [P0-07], [P0-17], [P0-18], [P1-05], [P1-07], [P1-09], [P1-10], [P1-11], [P2-01]."""
    from wavesimfem.cli import main as cli_main
    from wavesimfem.config import load_config, normalize_mpi_grid
    from wavesimfem.matrix_free.model_3d import StructuredWaveModel3D
    from wavesimfem.solvers import build_problem, solve_explicit_csr

    repo_root = Path(__file__).resolve().parents[2]

    # [P0-07] build_problem normalizes sectioned 3D configs
    raw_11 = load_config(repo_root / "configs" / "11_plate_3d_aluminum_lamb_sh.yaml")
    raw_11["mesh"]["nx"] = 4
    raw_11["mesh"]["nz"] = 4
    raw_11["mesh"]["degree"] = 1
    m3 = build_problem(raw_11)
    assert isinstance(m3, StructuredWaveModel3D)

    # [P0-18] solve_explicit_csr formats varying-y 3D sensors without TypeError when quiet=False
    cfg_csr = _coupled_3d_cfg(
        nx=2, nz=2, degree=1, observable="displacement", visco=False, sponge=False, radiation=False
    )
    cfg_csr["solver"].update(engine="csr", step_bound="gershgorin", duration=0.4e-7)
    cfg_csr["sensors"].pop("sensor_y", None)
    cfg_csr["sensors"]["points"] = [[1e-3, 0.2e-3, 1e-3], [2e-3, 0.8e-3, 2e-3]]
    r_csr = parse_and_resolve_config(custom_cfg=cfg_csr)
    res_csr = solve_explicit_csr(build_problem(r_csr), device="cpu", quiet=False)
    assert res_csr.n_steps >= 1

    # [P0-17] solve_explicit / solve_matrix_free engine-vs-model guards
    from types import SimpleNamespace

    from wavesimfem.solvers import solve_explicit

    dummy_uwave = SimpleNamespace(
        is_unstructured=True,
        cfg={
            "solver_type": "explicit",
            "mesh_source": "parametric_defect",
            "dimension": 3,
            "degree": 2,
            "element_type": "hex",
            "engine": "auto",
            "integrator": "rk4",
            "step_bound": "gershgorin",
            "subcycling": "off",
            "device": "cpu",
            "precision": "double",
        },
    )
    with pytest.raises(ValueError, match="UnstructuredWaveModel"):
        solve_matrix_free(dummy_uwave, device="cpu", quiet=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="UnstructuredWaveModel"):
        solve_explicit(dummy_uwave, device="cpu", engine="matrix_free", quiet=True)  # type: ignore[arg-type]

    dummy_uhex = SimpleNamespace(
        is_unstructured=True,
        s_color_cells=[],
        cfg=dummy_uwave.cfg,
    )
    with pytest.raises(ValueError, match="UnstructuredHexModel3D"):
        solve_explicit(dummy_uhex, device="cpu", engine="csr", quiet=True)  # type: ignore[arg-type]

    # [P0-06] Inactive-phase periodic rejected on pure solid & pure fluid;
    # valid periodic is idempotent
    raw_per = load_config(repo_root / "configs" / "11_plate_3d_aluminum_lamb_sh.yaml")
    raw_per["mesh"]["nx"] = 11
    raw_per["acoustic_boundaries"] = {"left": "periodic"}
    with pytest.raises(ValueError, match="periodic"):
        parse_and_resolve_config(custom_cfg=raw_per)

    raw_per_ok = load_config(repo_root / "configs" / "11_plate_3d_aluminum_lamb_sh.yaml")
    raw_per_ok["geometry"]["absorb_width"] = 0.0
    raw_per_ok["solid_boundaries"] = {"back": "periodic", "front": "periodic"}
    raw_per_ok["excitation"]["spatial_profile"] = "line_z"
    once_per = parse_and_resolve_config(custom_cfg=raw_per_ok)
    assert (
        parse_and_resolve_config(custom_cfg=dict(once_per))["solid_boundaries"]["back"]
        == "periodic"
    )

    # [P0-09] Optional explicit source_y accepted on 3D lateral face inside [y_min, y_max]
    cfg_lat = _coupled_3d_cfg(
        nx=2, nz=2, degree=1, observable="displacement", visco=False, sponge=False, radiation=False
    )
    cfg_lat["excitation"].update(
        source_boundary="left",
        source_x=0.0,
        source_y=0.5e-3,
        spatial_profile="piston",
        piston_radius=0.3e-3,
    )
    assert parse_and_resolve_config(custom_cfg=cfg_lat)["source_y"] == pytest.approx(0.5e-3)

    # [P1-05] Custom 3D sensors: water_bottom grid accepted, solid pressure point rejected,
    # single sensor + right boundary accepted, 2D grid + run_postprocess rejected
    raw_13 = load_config(repo_root / "configs" / "13_immersed_plate_3d_water.yaml")
    raw_13["sensors"] = {
        "observable": "pressure",
        "region": "water_bottom",
        "layout": {
            "type": "grid",
            "origin": [0.02, -0.005, 0.02],
            "axis1": [0.01, 0.0, 0.0],
            "axis2": [0.0, 0.0, 0.01],
            "n1": 2,
            "n2": 2,
        },
    }
    assert parse_and_resolve_config(custom_cfg=raw_13)["n_sensors"] == 4

    raw_13_bad = load_config(repo_root / "configs" / "13_immersed_plate_3d_water.yaml")
    raw_13_bad["sensors"] = {
        "observable": "pressure",
        "region": "water_top",
        "points": [[0.03, 0.001, 0.027]],
    }
    with pytest.raises(ValueError, match="sensor_region"):
        parse_and_resolve_config(custom_cfg=raw_13_bad)

    raw_12_pp = load_config(repo_root / "configs" / "12_plate_3d_cfrp_anisotropic.yaml")
    raw_12_pp["postprocess"] = {"run_postprocess": True}
    with pytest.raises(ValueError, match="uniform strictly increasing"):
        parse_and_resolve_config(custom_cfg=raw_12_pp)

    cfg_1pt = _coupled_3d_cfg(nx=2, nz=2, degree=1, visco=False, sponge=False, radiation=False)
    cfg_1pt["excitation"]["source_boundary"] = "right"
    cfg_1pt["excitation"]["source_x"] = 6.0e-3
    cfg_1pt["sensors"]["points"] = [[3.0e-3, 0.5e-3, 3.0e-3]]
    assert parse_and_resolve_config(custom_cfg=cfg_1pt)["n_sensors"] == 1

    # [P1-07] acoustic_volume source_y outside source_region rejected
    raw_13_sy = load_config(repo_root / "configs" / "13_immersed_plate_3d_water.yaml")
    raw_13_sy["excitation"]["source_y"] = -0.006
    with pytest.raises(ValueError, match="source_y"):
        parse_and_resolve_config(custom_cfg=raw_13_sy)

    # [P1-09] normalize_mpi_grid rejects non-integer floats, bools, NaN, Inf with ValueError
    for bad_grid in ([2.5, 2], [True, 2], [float("nan"), 2], [float("inf"), 2]):
        with pytest.raises(ValueError, match="mpi_grid"):
            normalize_mpi_grid(bad_grid)

    # [P1-10] CLI --mpi --dry-run rejects 2D and subcycling before dry-run returns
    with pytest.raises(SystemExit) as exc2d:
        cli_main(
            ["-c", str(repo_root / "configs" / "01_plate_aluminum_lamb.yaml"), "--mpi", "--dry-run"]
        )
    assert exc2d.value.code == 2
    with pytest.raises(SystemExit) as excsub:
        cli_main(
            [
                "-c",
                str(repo_root / "configs" / "11_plate_3d_aluminum_lamb_sh.yaml"),
                "--mpi",
                "--subcycling",
                "auto",
                "--dry-run",
            ]
        )
    assert excsub.value.code == 2

    # [P1-11] Strict schema: 2D rejects mpi_grid/vtk_mode='volume', explicit rejects implicit_tol,
    # unstructured rejects layered keys, vtk_slices rejects None/empty/out-of-bounds
    raw_01 = load_config(repo_root / "configs" / "01_plate_aluminum_lamb.yaml")
    for mut in (
        lambda c: c["solver"].update(mpi_grid=[2, 2]),
        lambda c: c["solver"].update(cuda_aware_mpi=True),
        lambda c: c["output"].update(vtk_mode="volume"),
        lambda c: c["solver"].update(implicit_tol=1e-3),
    ):
        c_copy = load_config(repo_root / "configs" / "01_plate_aluminum_lamb.yaml")
        mut(c_copy)
        with pytest.raises(ValueError):
            parse_and_resolve_config(custom_cfg=c_copy)
    assert parse_and_resolve_config(custom_cfg=raw_01)["dimension"] == 2

    for mut_u in (
        lambda c: c["mesh"].update(nz=4),
        lambda c: c["output"].update(vtk_mode="slices"),
        lambda c: c["solver"].update(mpi_grid=[2, 2]),
        lambda c: c["excitation"].update(source_z=123.0),
        lambda c: c["sensors"].update(sensor_z=123.0),
    ):
        c14 = load_config(repo_root / "configs" / "14_sphere_3d_faran_scattering.yaml")
        mut_u(c14)
        with pytest.raises(ValueError):
            parse_and_resolve_config(custom_cfg=c14)

    for bad_slices in ({"x": None}, {"x": []}, {"x": [999.0]}):
        c11 = load_config(repo_root / "configs" / "11_plate_3d_aluminum_lamb_sh.yaml")
        c11["output"]["vtk_slices"] = bad_slices
        with pytest.raises(ValueError):
            parse_and_resolve_config(custom_cfg=c11)

    # [P2-01] roller_z on 45-deg CFRP emits symmetry warning
    c12 = load_config(repo_root / "configs" / "12_plate_3d_cfrp_anisotropic.yaml")
    c12["solid_boundaries"] = {"back": "roller_z"}
    caplog.clear()
    monkeypatch.setattr(logging.getLogger("wavesimfem"), "propagate", True)
    with caplog.at_level("WARNING", logger="wavesimfem"):
        parse_and_resolve_config(custom_cfg=c12)
    assert any("z-mirror symmetry" in rec.message for rec in caplog.records)


@pytest.mark.ci
def test_3d_mpi_gatherv_and_disk_history_store(tmp_path: Path) -> None:
    """Buffer-based Gatherv, rank-0-only history allocation, and disk-backed HistoryStore parity."""
    import threading

    from wavesimfem.matrix_free.mpi_3d import solve_matrix_free_mpi_3d
    from wavesimfem.storage import HistoryStore

    # 1. Direct LocalMPIComm.Gatherv test with unequal counts including an empty rank
    comms = LocalMPIComm.create_group(3)
    send_parts = [
        np.array([1.0, 2.0, 3.0], dtype=np.float64),
        np.empty(0, dtype=np.float64),
        np.array([4.0, 5.0], dtype=np.float64),
    ]
    counts = np.array([3, 0, 2], dtype=np.int64)
    displs = np.array([0, 3, 3], dtype=np.int64)
    recv_root = np.zeros(5, dtype=np.float64)

    def _run_gv(r: int) -> None:
        comms[r].Gatherv(send_parts[r], (recv_root, (counts, displs)) if r == 0 else None, root=0)

    threads = [threading.Thread(target=_run_gv, args=(r,)) for r in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert np.array_equal(recv_root, np.array([1.0, 2.0, 3.0, 4.0, 5.0]))

    # 2. Disk-backed HistoryStore on rank 0 via run_local_mpi_3d matches single-rank < 1e-12
    cfg = _coupled_3d_cfg(
        nx=4, nz=4, degree=2, observable="displacement", visco=False, sponge=False, radiation=False
    )
    resolved = parse_and_resolve_config(custom_cfg=cfg)
    ref = solve_matrix_free(build_matrix_free_model_3d(resolved), device="cpu", quiet=True)
    from dataclasses import replace

    with HistoryStore("disk", directory=tmp_path) as store:
        mpi_res = run_local_mpi_3d(
            resolved, mpi_grid=(2, 2), device="cpu", history_store=store, quiet=True
        )
        for key in ("sensor_data_x", "sensor_data_y", "sensor_data_z"):
            assert isinstance(mpi_res.histories[key], np.memmap)
        # Copy out before exiting store so closed memmaps are never repr'd in tracebacks
        mpi_snapshot = replace(
            mpi_res,
            histories={k: np.array(v, copy=True) for k, v in mpi_res.histories.items()},
        )
        del mpi_res
    _assert_parity(ref, mpi_snapshot, tol=1e-12)

    # 3. Non-root ranks do not allocate global sensor histories
    comms2 = LocalMPIComm.create_group(2)
    rank_res: list[Any] = [None, None]

    def _run_solve(r: int) -> None:
        rank_res[r] = solve_matrix_free_mpi_3d(
            resolved, comm=comms2[r], mpi_grid=(2, 1), device="cpu", quiet=True
        )

    ts2 = [threading.Thread(target=_run_solve, args=(r,)) for r in range(2)]
    for t in ts2:
        t.start()
    for t in ts2:
        t.join()
    assert (
        rank_res[0].histories["sensor_data_y"].shape[1] == ref.histories["sensor_data_y"].shape[1]
    )
    assert rank_res[1].histories["sensor_data_y"].shape[1] == 0
    _assert_parity(ref, rank_res[0], tol=1e-12)


# ---------------------------------------------------------------------------
# WS5B Part 2 Tests: Error Hierarchy, Finiteness Guard, Overflow & Fallbacks
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_3d_mpi_stability_bound_error() -> None:
    """Requesting dt > dt_limit in 3D MPI raises StabilityBoundError."""
    from wavesimfem.errors import StabilityBoundError, WaveSimFEMError
    from wavesimfem.matrix_free.mpi_3d import solve_matrix_free_mpi_3d

    cfg = _coupled_3d_cfg(
        nx=2, nz=2, degree=1, observable="pressure", visco=False, sponge=False, radiation=False
    )
    cfg["solver"]["dt"] = 1.0
    comm0 = LocalMPIComm.create_group(1)[0]
    with pytest.raises(StabilityBoundError, match="stability limit") as exc_info:
        solve_matrix_free_mpi_3d(cfg, comm=comm0, mpi_grid=(1, 1), device="cpu", quiet=True)
    assert isinstance(exc_info.value, WaveSimFEMError)
    assert isinstance(exc_info.value, ValueError)


@pytest.mark.ci
def test_3d_mpi_midrun_finiteness_guard_stops_early_without_deadlock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-run and final-step MPI finiteness guards abort all ranks with NonFiniteStateError."""
    import threading

    from wavesimfem.errors import NonFiniteStateError, WaveSimFEMError
    from wavesimfem.matrix_free._mpi.executor import MPIMatrixFreeExecutor3D
    from wavesimfem.matrix_free.mpi_3d import build_local_submodel_3d, solve_matrix_free_mpi_3d

    cfg = _coupled_3d_cfg(
        nx=4, nz=2, degree=1, observable="displacement", visco=False, sponge=False, radiation=False
    )
    resolved = parse_and_resolve_config(custom_cfg=cfg)

    orig_solid_op = MPIMatrixFreeExecutor3D._apply_solid_nondiag_halo
    calls_per_rank = [0, 0]

    def _inject_nan_rank1(
        self: MPIMatrixFreeExecutor3D, *args: Any, **kwargs: Any
    ) -> tuple[Any, Any, Any]:
        r = self.decomp.rank
        calls_per_rank[r] += 1
        r1, r2, r3 = orig_solid_op(self, *args, **kwargs)
        # Inject NaN ONLY on rank 1 during step 2 (RK4 call #5); rank 0 stays finite
        if r == 1 and calls_per_rank[r] == 5:
            r1 = r1.copy()
            r1[0, 0, 0] = np.nan
        return r1, r2, r3

    monkeypatch.setattr(MPIMatrixFreeExecutor3D, "_apply_solid_nondiag_halo", _inject_nan_rank1)

    comms = LocalMPIComm.create_group(2)
    errs: list[BaseException | None] = [None, None]

    def _run_rank(r: int) -> None:
        try:
            decomp = CartesianDecomp3D.build(r, 2, 4, 2, 1, mpi_grid=(2, 1))
            bundle = build_local_submodel_3d(resolved, decomp, comms[r])
            ex = MPIMatrixFreeExecutor3D(bundle, comms[r], precision="double")
            ex.run(1e-9, n_steps=40, stride=4, integrator="rk4", report_every=5)
        except NonFiniteStateError as exc:
            errs[r] = exc
        except BaseException as exc:
            errs[r] = exc
            comms[r]._abort(exc)

    threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive(), "MPI finiteness guard deadlocked when rank 1 diverged"

    for r in range(2):
        assert isinstance(errs[r], NonFiniteStateError)
        assert isinstance(errs[r], WaveSimFEMError)
        assert isinstance(errs[r], FloatingPointError)
        assert "step 5/40" in str(errs[r])
    # Stopped at step 5 (5 steps * 4 RK4 stages = 20 calls), NOT all 40 steps (160 calls)
    assert calls_per_rank == [20, 20]

    # Final-step check when n_steps is not a multiple of report_every
    monkeypatch.undo()
    calls_final = [0]

    def _inject_nan_final(
        self: MPIMatrixFreeExecutor3D, *args: Any, **kwargs: Any
    ) -> tuple[Any, Any, Any]:
        calls_final[0] += 1
        r1, r2, r3 = orig_solid_op(self, *args, **kwargs)
        if calls_final[0] == 12:  # step 3 of 3
            r1 = r1.copy()
            r1[0, 0, 0] = np.inf
        return r1, r2, r3

    monkeypatch.setattr(MPIMatrixFreeExecutor3D, "_apply_solid_nondiag_halo", _inject_nan_final)
    comm1 = LocalMPIComm.create_group(1)[0]
    bundle1 = build_local_submodel_3d(resolved, CartesianDecomp3D.build(0, 1, 4, 2, 1), comm1)
    ex1 = MPIMatrixFreeExecutor3D(bundle1, comm1, precision="double")
    with pytest.raises(NonFiniteStateError, match="step 3/3"):
        ex1.run(1e-9, n_steps=3, stride=1, integrator="rk4", report_every=10)

    # Post-run finiteness guard in solve_matrix_free_mpi_3d also raises NonFiniteStateError
    monkeypatch.undo()

    def _nan_run(self: MPIMatrixFreeExecutor3D, *args: Any, **kwargs: Any) -> Any:
        return (
            np.array([0.0, 1e-9]),
            [np.full((2, 6), np.nan)] * 3,
            np.zeros((2, 2)),
            0.0,
        )

    monkeypatch.setattr(MPIMatrixFreeExecutor3D, "run", _nan_run)
    with pytest.raises(NonFiniteStateError, match="Non-finite histories"):
        solve_matrix_free_mpi_3d(resolved, comm=comm1, mpi_grid=(1, 1), device="cpu", quiet=True)


@pytest.mark.ci
def test_3d_mpi_error_hierarchy_comm_decomp_and_missing_mpi4py(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MPIError, _LocalMPIAbortedError, and _MissingDependencyError wiring."""
    import sys

    from wavesimfem.errors import BackendUnavailableError, MPIError, WaveSimFEMError
    from wavesimfem.errors import _MissingDependencyError as MissingDepErr
    from wavesimfem.matrix_free._mpi.comm import (
        _LocalMPIAbortedError,
        _MPI4PyWrapper,
        _wrap_comm,
    )

    assert issubclass(_LocalMPIAbortedError, MPIError)
    assert issubclass(_LocalMPIAbortedError, RuntimeError)
    assert issubclass(_LocalMPIAbortedError, WaveSimFEMError)

    comms = LocalMPIComm.create_group(2)
    comms[0]._abort(RuntimeError("rank 0 fault"))
    with pytest.raises(_LocalMPIAbortedError, match="aborted by peer rank") as abort_exc:
        comms[1].Barrier()
    assert isinstance(abort_exc.value, MPIError)

    with pytest.raises(MPIError, match="size must be >= 1"):
        LocalMPIComm.create_group(0)

    comm1 = LocalMPIComm.create_group(1)[0]
    with pytest.raises(MPIError, match="receive buffer"):
        comm1.Gatherv(np.ones(2, dtype=np.float64), None, root=0)

    with pytest.raises(MPIError, match="does not match communicator size"):
        CartesianDecomp3D.build(0, 4, 4, 4, 2, mpi_grid=(2, 1))
    with pytest.raises(MPIError, match="exceeds mesh element counts"):
        CartesianDecomp3D.build(0, 4, 2, 2, 2, mpi_grid=(4, 1))
    with pytest.raises(MPIError, match="Cannot factor"):
        CartesianDecomp3D.build(0, 5, 4, 4, 2, mpi_grid="auto")
    with pytest.raises(MPIError, match="out of range"):
        CartesianDecomp3D.build(2, 2, 4, 4, 2)

    monkeypatch.setitem(sys.modules, "mpi4py", None)
    with pytest.raises(MissingDepErr, match=r"pip install 'wavesimfem\[mpi\]'") as dep_exc:
        _wrap_comm(None)
    assert isinstance(dep_exc.value, BackendUnavailableError)
    assert isinstance(dep_exc.value, ImportError)
    assert isinstance(dep_exc.value, WaveSimFEMError)

    with pytest.raises(MissingDepErr, match=r"pip install 'wavesimfem\[mpi\]'"):
        _MPI4PyWrapper(object())


@pytest.mark.ci
def test_3d_mpi_decomp_grid_index_overflow_guard() -> None:
    """check_grid_index_bounds rejects overflowing domain/subdomain sizes before allocation."""
    from wavesimfem.errors import ConfigError
    from wavesimfem.matrix_free.mpi_3d import build_local_submodel_3d

    # Global horizontal grid overflow in CartesianDecomp3D.build
    with pytest.raises(ConfigError, match="int32"):
        CartesianDecomp3D.build(0, 1, 100_000, 100_000, 2)

    # Local 3D subdomain overflow in build_local_submodel_3d before allocating arrays
    cfg = _coupled_3d_cfg(
        nx=2, nz=2, degree=2, observable="pressure", visco=False, sponge=False, radiation=False
    )
    resolved = parse_and_resolve_config(custom_cfg=cfg)
    resolved["nx"] = 1_000
    resolved["nz"] = 1_000
    resolved["ny_per_region"] = [500, 500]
    decomp_huge = CartesianDecomp3D.build(0, 1, 1_000, 1_000, 2)
    comm0 = LocalMPIComm.create_group(1)[0]
    with pytest.raises(ConfigError, match="int32"):
        build_local_submodel_3d(resolved, decomp_huge, comm0)


@pytest.mark.ci
def test_3d_mpi_runtime_fallbacks_presence_and_cuda_aware_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """result.runtime['fallbacks'] is always present and records CUDA-aware staging fallback."""
    import contextlib
    import sys
    import types

    import wavesimfem.matrix_free.mpi_3d as mpi_mod
    from wavesimfem.device import CPU_DEVICE, DeviceInfo
    from wavesimfem.matrix_free._mpi.comm import _probe_cuda_aware_mpi
    from wavesimfem.matrix_free._mpi.executor import MPIMatrixFreeExecutor3D
    from wavesimfem.matrix_free.mpi_3d import solve_matrix_free_mpi_3d

    # 1. Normal CPU solve always exposes runtime["fallbacks"] as an empty list
    cfg = _coupled_3d_cfg(
        nx=2, nz=2, degree=1, observable="pressure", visco=False, sponge=False, radiation=False
    )
    cfg["solver"]["duration"] = 0.4e-7
    comm0 = LocalMPIComm.create_group(1)[0]
    res_cpu = solve_matrix_free_mpi_3d(cfg, comm=comm0, mpi_grid=(1, 1), device="cpu", quiet=True)
    assert "fallbacks" in res_cpu.runtime
    assert res_cpu.runtime["fallbacks"] == []

    # 2. Failed CUDA-aware probe records host-staging fallback reason in fallbacks & result.runtime
    fake_cp = types.ModuleType("cupy")
    fake_stream = types.SimpleNamespace(synchronize=lambda: None)
    fake_cp.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        Device=lambda _dev_id: contextlib.nullcontext(),
        get_current_stream=lambda: fake_stream,
    )
    fake_cp.ones = np.ones  # type: ignore[attr-defined]
    fake_cp.zeros = np.zeros  # type: ignore[attr-defined]
    fake_cp.asnumpy = np.asarray  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cupy", fake_cp)

    class _CudaProbeFailComm(LocalMPIComm):
        cuda_aware = True

        def Irecv(self, buf: Any, source: int, tag: int = 0) -> Any:
            if tag == 999:
                raise RuntimeError("UCX device pointer unsupported")
            return super().Irecv(buf, source=source, tag=tag)

    base0 = LocalMPIComm.create_group(1)[0]
    fail_comm = _CudaProbeFailComm(0, 1, base0._fabric)
    fb_direct: list[str] = []
    assert _probe_cuda_aware_mpi(fail_comm, 0, fallbacks=fb_direct) is False
    assert len(fb_direct) == 1
    assert "UCX device pointer unsupported" in fb_direct[0]
    assert "host-staged" in fb_direct[0]

    # Route executor to CPU while simulating a GPU DeviceInfo so probe fallback runs end-to-end
    class _CPUShimExecutor(MPIMatrixFreeExecutor3D):
        def __init__(self, bundle: Any, comm: Any, **kwargs: Any) -> None:
            kwargs["device"] = CPU_DEVICE
            super().__init__(bundle, comm, **kwargs)

    monkeypatch.setattr(mpi_mod, "MPIMatrixFreeExecutor3D", _CPUShimExecutor)
    fake_gpu = DeviceInfo(backend="cupy", device="cuda:0", name="SimulatedGPU")
    res_fb = solve_matrix_free_mpi_3d(
        cfg, comm=fail_comm, mpi_grid=(1, 1), cuda_aware="auto", device=fake_gpu, quiet=True
    )
    assert res_fb.runtime["cuda_aware_mpi"] is False
    assert isinstance(res_fb.runtime["fallbacks"], list)
    assert len(res_fb.runtime["fallbacks"]) == 1
    assert "host-staged" in res_fb.runtime["fallbacks"][0]


def test_mpi_rejects_engine_csr_and_implicit_solver_type() -> None:
    """MPI entry points reject engine='csr' and solver.type='implicit' (FAULT-F003)."""
    from wavesimfem.errors import ConfigError
    from wavesimfem.matrix_free.mpi_3d import solve_matrix_free_mpi_3d
    from wavesimfem.solvers import run_simulation

    cfg_csr = _coupled_3d_cfg(
        nx=2, nz=2, degree=1, observable="pressure", visco=False, sponge=False, radiation=False
    )
    cfg_csr["solver"]["engine"] = "csr"
    cfg_csr["solver"]["step_bound"] = "gershgorin"
    cfg_csr["solver"]["duration"] = 0.4e-7
    comm0 = LocalMPIComm.create_group(1)[0]
    with pytest.raises(ConfigError, match="engine='matrix_free'"):
        solve_matrix_free_mpi_3d(cfg_csr, comm=comm0, mpi_grid=(1, 1), device="cpu", quiet=True)
    with pytest.raises(ValueError, match="engine='matrix_free'"):
        run_simulation(cfg=cfg_csr, mpi=True)

    cfg_imp = _coupled_3d_cfg(
        nx=2, nz=2, degree=1, observable="pressure", visco=False, sponge=False, radiation=False
    )
    cfg_imp["solver"] = {"type": "implicit", "dt": 1.0e-8, "duration": 0.4e-7, "device": "cpu"}
    with pytest.raises(ConfigError, match="explicit"):
        solve_matrix_free_mpi_3d(cfg_imp, comm=comm0, mpi_grid=(1, 1), device="cpu", quiet=True)


def test_wrap_comm_honors_explicit_cuda_aware_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """_wrap_comm honors an explicit cuda_aware override on an existing _MPI4PyWrapper (MPI-F003)."""
    import sys
    import types

    from wavesimfem.matrix_free._mpi.comm import _MPI4PyWrapper, _wrap_comm

    fake_mpi = types.SimpleNamespace(SUM=1, MIN=2, MAX=3, Request=types.SimpleNamespace())
    fake_pkg = types.ModuleType("mpi4py")
    fake_pkg.MPI = fake_mpi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mpi4py", fake_pkg)

    raw_comm = types.SimpleNamespace(Get_rank=lambda: 0, Get_size=lambda: 2)
    wrapped_on = _MPI4PyWrapper(raw_comm, cuda_aware=True)
    assert wrapped_on.cuda_aware is True
    # Explicit override cuda_aware=False must take effect
    overridden = _wrap_comm(wrapped_on, cuda_aware=False)
    assert isinstance(overridden, _MPI4PyWrapper)
    assert overridden.cuda_aware is False
    # Passing "auto" keeps existing wrapper untouched
    kept = _wrap_comm(wrapped_on, cuda_aware="auto")
    assert kept is wrapped_on


def test_parallel_vtk_rejects_nonfinite_and_preserves_prior_pvd_on_error(tmp_path: Path) -> None:
    """ParallelStructuredVTKWriter checks finiteness before writing and preserves .pvd on error (IO-F003/FAULT-F002)."""
    from wavesimfem.errors import NonFiniteStateError
    from wavesimfem.materials import structure_from_config
    from wavesimfem.matrix_free.mpi_3d import (
        CartesianDecomp3D,
        ParallelStructuredVTKWriter,
        build_local_submodel_3d,
    )

    cfg = parse_and_resolve_config(
        custom_cfg=_coupled_3d_cfg(
            nx=2, nz=2, degree=1, observable="pressure", visco=False, sponge=False, radiation=False
        )
    )
    comm0 = LocalMPIComm.create_group(1)[0]
    decomp = CartesianDecomp3D.build(0, 1, 2, 2, 1, mpi_grid=(1, 1))
    bundle = build_local_submodel_3d(cfg, decomp, comm0, structure_from_config(cfg))
    m = bundle.model

    p_ok = np.ones((m.Ny_f, m.Nz, m.Nx), dtype=np.float64)
    p_nan = p_ok.copy()
    p_nan[0, 0, 0] = np.nan

    out_dir = tmp_path / "pvtk_fault"
    with (
        pytest.raises(NonFiniteStateError, match="Non-finite wavefield"),
        ParallelStructuredVTKWriter(out_dir, bundle, comm0) as writer,
    ):
        writer.write_step(0, 0.0, p=p_ok)
        pvd_good = (out_dir / "fluid_pressure.pvd").read_text(encoding="utf-8")
        assert "fluid_step0000000" in pvd_good
        writer.write_step(1, 1e-8, p=p_nan)

    # Prior valid .pvd is intact and no corrupt step-1 .vtr/.pvtr was written
    assert (out_dir / "fluid_pressure.pvd").read_text(encoding="utf-8") == pvd_good
    assert not list((out_dir / "vtk_snapshots").glob("fluid_step0000001*"))


def test_parallel_vtk_and_mpi_solver_abort_on_unexpected_real_mpi_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unexpected rank-local OSError in real multi-rank _MPI4PyWrapper invokes comm.Abort(1) (MPI-F001)."""
    import sys
    import types

    from wavesimfem.materials import structure_from_config
    from wavesimfem.matrix_free._mpi.comm import _MPI4PyWrapper
    from wavesimfem.matrix_free.mpi_3d import (
        CartesianDecomp3D,
        ParallelStructuredVTKWriter,
        build_local_submodel_3d,
    )

    abort_codes: list[int] = []

    class _MockRealComm:
        def Get_rank(self) -> int:
            return 0

        def Get_size(self) -> int:
            return 2

        def Barrier(self) -> None:
            pass

        def allreduce(self, val: Any, op: Any = None) -> Any:
            return val

        def gather(self, val: Any, root: int = 0) -> list[Any]:
            return [val, val]

        def Isend(self, _buf: Any, dest: int = 0, tag: int = 0) -> Any:
            return None

        def Irecv(self, _buf: Any, source: int = 0, tag: int = 0) -> Any:
            return None

        def Abort(self, code: int = 1) -> None:
            abort_codes.append(int(code))

    fake_mpi = types.SimpleNamespace(
        SUM=1, MIN=2, MAX=3, Request=types.SimpleNamespace(Waitall=lambda _r: None)
    )
    fake_pkg = types.ModuleType("mpi4py")
    fake_pkg.MPI = fake_mpi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mpi4py", fake_pkg)

    wcomm = _MPI4PyWrapper(_MockRealComm(), cuda_aware=False)
    cfg = parse_and_resolve_config(
        custom_cfg=_coupled_3d_cfg(
            nx=2, nz=2, degree=1, observable="pressure", visco=False, sponge=False, radiation=False
        )
    )
    decomp = CartesianDecomp3D.build(0, 2, 2, 2, 1, mpi_grid=(2, 1))
    bundle = build_local_submodel_3d(cfg, decomp, wcomm, structure_from_config(cfg))
    m = bundle.model
    p_ok = np.ones((m.Ny_f, m.Nz, m.Nx), dtype=np.float64)

    writer = ParallelStructuredVTKWriter(tmp_path / "pvtk_abort", bundle, wcomm)

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("simulated disk full")

    monkeypatch.setattr("wavesimfem.vtk_export._write_vtr_file", _boom)
    with pytest.raises(OSError, match="simulated disk full"):
        writer.write_step(0, 0.0, p=p_ok)
    assert abort_codes == [1]


@pytest.mark.ci
def test_packed_halo_exchange_matches_single_field_on_2x2_corners() -> None:
    """Packed multi-field 2-pass halo exchange matches per-field exchange on 4-way corner edges."""
    import threading

    from wavesimfem.matrix_free._mpi.halo import (
        _halo_exchange_add_host,
        _halo_exchange_add_host_many,
    )

    rng = np.random.default_rng(12345)
    decomps = [CartesianDecomp3D.build(r, 4, 4, 4, 2, mpi_grid=(2, 2)) for r in range(4)]
    orig = [
        (
            rng.standard_normal((5, d.Nz_loc, d.Nx_loc)),
            rng.standard_normal((5, d.Nz_loc, d.Nx_loc)),
            rng.standard_normal((5, d.Nz_loc, d.Nx_loc)),
            rng.standard_normal((3, d.Nz_loc, d.Nx_loc)),
        )
        for d in decomps
    ]
    ref_arrs = [tuple(a.copy() for a in tup) for tup in orig]
    packed_arrs = [tuple(a.copy() for a in tup) for tup in orig]

    comms_ref = LocalMPIComm.create_group(4)
    comms_pack = LocalMPIComm.create_group(4)

    def _run_ref(r: int) -> None:
        for a in ref_arrs[r]:
            _halo_exchange_add_host(a, decomps[r], comms_ref[r])

    def _run_pack(r: int) -> None:
        _halo_exchange_add_host_many(packed_arrs[r], decomps[r], comms_pack[r])

    for fn in (_run_ref, _run_pack):
        ts = [threading.Thread(target=fn, args=(r,)) for r in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=10.0)
            assert not t.is_alive()

    for r in range(4):
        for a_ref, a_pack in zip(ref_arrs[r], packed_arrs[r], strict=True):
            np.testing.assert_array_equal(a_pack, a_ref)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_3d_mpi_rkl2_beta_sponge_4x1_interior_ranks_no_deadlock(device: str) -> None:
    """4x1 RKL2-split with beta_sp > 0 and no visco must sync interior ranks without deadlock."""
    if device.startswith("cuda") and not _HAS_GPU:
        pytest.skip("CuPy CUDA GPU not available")
    cfg = _coupled_3d_cfg(
        nx=8,
        nz=4,
        degree=2,
        observable="pressure",
        visco=False,
        sponge=True,
        radiation=True,
        integrator="rkl2_split",
    )
    # Thin x-only sponge on outer ranks (0 and 3) so interior ranks 1 and 2 have zero local sponge.
    cfg["geometry"]["sensing_length"] = 8.0e-3
    cfg["geometry"]["absorb_length"] = 1.0e-3
    cfg["geometry"]["sensing_width"] = 6.0e-3
    cfg["geometry"]["absorb_width"] = 0.0
    cfg["absorbing_boundaries"] = {"alpha": 2.0e5, "beta": 2.0e-8}
    cfg["sensors"]["points"] = [
        [1.5e-3, 1.6e-3, 3.0e-3],
        [2.5e-3, 1.6e-3, 3.0e-3],
        [5.0e-3, 1.6e-3, 3.0e-3],
        [8.5e-3, 1.6e-3, 3.0e-3],
    ]
    cfg["solver"]["duration"] = 1.6e-7

    resolved = parse_and_resolve_config(custom_cfg=cfg)
    ref = solve_matrix_free(build_matrix_free_model_3d(resolved), device=device, quiet=True)
    mpi_res = run_local_mpi_3d(resolved, mpi_grid=(4, 1), device=device, quiet=True)
    _assert_parity(ref, mpi_res, tol=1e-12)


@pytest.mark.ci
def test_local_mpi_comm_collective_buffer_isolation() -> None:
    """LocalMPIComm Gatherv, allreduce_sum, gather, and bcast isolate mutable NumPy buffers."""
    import threading

    comms = LocalMPIComm.create_group(2)
    bcast_out: list[np.ndarray | None] = [None, None]
    sum_out: list[np.ndarray | None] = [None, None]
    gatherv_recv = np.zeros(4, dtype=np.float64)
    gather_out: list[Any] = [None]

    def _worker(r: int) -> None:
        c = comms[r]
        # Gatherv: non-root mutates its contiguous send buffer immediately on return
        sbuf = np.array([10.0 * r + 1.0, 10.0 * r + 2.0], dtype=np.float64)
        c.Gatherv(sbuf, (gatherv_recv, [2, 2], [0, 2]) if r == 0 else None, root=0)
        sbuf[:] = -999.0

        # allreduce_sum: both ranks mutate input right after collective returns
        abuf = np.array([r + 1.0, 2.0 * (r + 1.0)], dtype=np.float64)
        sum_out[r] = c.allreduce_sum(abuf)
        abuf[:] = -888.0

        # gather: non-root mutates input right after collective returns
        gbuf = np.array([float(r + 5)], dtype=np.float64)
        res_g = c.gather(gbuf, root=0)
        gbuf[:] = -777.0
        if r == 0:
            gather_out[0] = res_g

        # bcast: each rank gets an independent copy so mutating it cannot corrupt peer
        src = np.array([3.0, 4.0], dtype=np.float64) if r == 0 else None
        got = c.bcast(src, root=0)
        if r == 1:
            got[:] = -123.0
        bcast_out[r] = got

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()

    np.testing.assert_array_equal(gatherv_recv, np.array([1.0, 2.0, 11.0, 12.0]))
    for r in range(2):
        assert sum_out[r] is not None
        np.testing.assert_array_equal(sum_out[r], np.array([3.0, 6.0]))
    assert gather_out[0] is not None
    np.testing.assert_array_equal(gather_out[0][1], np.array([6.0]))
    assert bcast_out[0] is not None and bcast_out[1] is not None
    np.testing.assert_array_equal(bcast_out[0], np.array([3.0, 4.0]))

    # Non-contiguous root recvbuf must raise MPIError instead of silently writing to a copy
    from wavesimfem.errors import MPIError

    c1 = LocalMPIComm.create_group(1)[0]
    strided = np.zeros(8, dtype=np.float64)[::2]
    with pytest.raises(MPIError, match="C-contiguous"):
        c1.Gatherv(np.ones(4, dtype=np.float64), strided, root=0)
    with pytest.raises(MPIError, match="C-contiguous"):
        c1.Gatherv(np.ones(4, dtype=np.float64), (strided, [4], [0]), root=0)
    with pytest.raises(MPIError, match="exceeds recvbuf length"):
        c1.Gatherv(np.ones(4, dtype=np.float64), (np.zeros(4), [4], [1]), root=0)


@pytest.mark.ci
def test_resolve_cuda_aware_validation_and_ucx_list_negation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_resolve_cuda_aware rejects bogus strings and honors UCX list-level '^' negation."""
    from wavesimfem.errors import ConfigError
    from wavesimfem.matrix_free.mpi_3d import _resolve_cuda_aware, solve_matrix_free_mpi_3d

    for key in (
        "UCX_TLS",
        "MPICH_GPU_SUPPORT_ENABLED",
        "OMPI_MCA_opal_cuda_support",
        "OMPI_MCA_OPAL_CUDA_SUPPORT",
        "UCX_MODULE_DIR",
    ):
        monkeypatch.delenv(key, raising=False)

    with pytest.raises(ConfigError, match="cuda_aware_mpi"):
        _resolve_cuda_aware("bogus_mode")

    # UCX leading '^' negates the entire list, so ^ud,cuda_copy excludes cuda_copy
    monkeypatch.setenv("MPICH_GPU_SUPPORT_ENABLED", "1")
    monkeypatch.setenv("UCX_TLS", "^ud,cuda_copy")
    assert _resolve_cuda_aware("auto") is False

    # ^ud excludes only ud, so fallback env vars still govern auto-detection
    monkeypatch.setenv("UCX_TLS", "^ud")
    assert _resolve_cuda_aware("auto") is True
    monkeypatch.delenv("MPICH_GPU_SUPPORT_ENABLED", raising=False)
    assert _resolve_cuda_aware("auto") is False

    cfg = parse_and_resolve_config(custom_cfg=_coupled_3d_cfg(nx=4, nz=4, degree=2, duration=4e-8))
    comm = LocalMPIComm.create_group(1)[0]
    with pytest.raises(ConfigError, match="cuda_aware_mpi"):
        solve_matrix_free_mpi_3d(cfg, comm=comm, mpi_grid=(1, 1), cuda_aware="invalid", quiet=True)


@pytest.mark.ci
def test_solve_matrix_free_mpi_3d_aborts_on_device_selection_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank-local select_device failure under real multi-rank MPI calls comm.Abort(1)."""
    import sys
    import types

    from wavesimfem.errors import BackendUnavailableError
    from wavesimfem.matrix_free.mpi_3d import _MPI4PyWrapper, solve_matrix_free_mpi_3d

    abort_codes: list[int] = []

    class _FakeRawComm:
        def Get_rank(self) -> int:
            return 1

        def Get_size(self) -> int:
            return 2

        def Abort(self, code: int = 1) -> None:
            abort_codes.append(int(code))

    fake_mpi = types.SimpleNamespace(
        COMM_WORLD=_FakeRawComm(),
        SUM=1,
        MIN=2,
        MAX=3,
        Request=types.SimpleNamespace(Waitall=lambda _r: None),
    )
    fake_pkg = types.ModuleType("mpi4py")
    fake_pkg.MPI = fake_mpi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mpi4py", fake_pkg)

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise BackendUnavailableError("simulated rank-1 CUDA init failure")

    monkeypatch.setattr("wavesimfem.matrix_free.mpi_3d.select_device", _boom)

    cfg = parse_and_resolve_config(custom_cfg=_coupled_3d_cfg(nx=4, nz=4, degree=2, duration=4e-8))
    wcomm = _MPI4PyWrapper(_FakeRawComm(), cuda_aware=False)
    with pytest.raises(BackendUnavailableError, match="simulated rank-1 CUDA init failure"):
        solve_matrix_free_mpi_3d(cfg, comm=wcomm, mpi_grid=(2, 1), device="cuda:0", quiet=True)
    assert abort_codes == [1]


@pytest.mark.ci
def test_mpi_executor_rkl2_validates_stages_and_stride() -> None:
    """MPIMatrixFreeExecutor3D.run rejects invalid RKL2 stage counts and stride <= 0."""
    from wavesimfem.materials import structure_from_config
    from wavesimfem.matrix_free.mpi_3d import MPIMatrixFreeExecutor3D, build_local_submodel_3d

    cfg = parse_and_resolve_config(
        custom_cfg=_coupled_3d_cfg(nx=4, nz=4, degree=1, integrator="rkl2_split", duration=4e-8)
    )
    summary = structure_from_config(cfg)
    comm = LocalMPIComm.create_group(1)[0]
    decomp = CartesianDecomp3D.build(0, 1, 4, 4, 1, mpi_grid=(1, 1))
    bundle = build_local_submodel_3d(cfg, decomp, comm, summary)
    ex = MPIMatrixFreeExecutor3D(bundle, comm)

    with pytest.raises(ValueError, match="s_solid"):
        ex.run(1e-9, 2, 1, integrator="rkl2_split", s_solid=4, s_fluid=3)
    with pytest.raises(ValueError, match="s_fluid"):
        ex.run(1e-9, 2, 1, integrator="rkl2_split", s_solid=3, s_fluid=2)
    with pytest.raises(ValueError, match="stride"):
        ex.run(1e-9, 2, 0, integrator="rk4")

    from wavesimfem.errors import ConfigError

    with pytest.raises(ConfigError, match="poroelastic"):
        build_local_submodel_3d(cfg, decomp, comm, {**summary, "has_poroelastic": True})


@pytest.mark.ci
def test_parallel_vtk_writer_dtype_validation_and_mkdir_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ParallelStructuredVTKWriter validates dtype eagerly and aborts real MPI on mkdir failure."""
    import sys
    import types

    from wavesimfem.materials import structure_from_config
    from wavesimfem.matrix_free.mpi_3d import (
        ParallelStructuredVTKWriter,
        _MPI4PyWrapper,
        build_local_submodel_3d,
    )

    cfg = parse_and_resolve_config(custom_cfg=_coupled_3d_cfg(nx=4, nz=4, degree=1, duration=4e-8))
    summary = structure_from_config(cfg)
    comm1 = LocalMPIComm.create_group(1)[0]
    decomp1 = CartesianDecomp3D.build(0, 1, 4, 4, 1, mpi_grid=(1, 1))
    bundle1 = build_local_submodel_3d(cfg, decomp1, comm1, summary)

    with pytest.raises(ValueError, match="VTK field dtype"):
        ParallelStructuredVTKWriter(tmp_path / "bad_dt", bundle1, comm1, dtype="float16")
    ok_writer = ParallelStructuredVTKWriter(tmp_path / "ok_dt", bundle1, comm1, dtype="single")
    assert ok_writer.field_dtype == np.dtype("<f4")
    m1 = bundle1.model
    with ok_writer as w:
        w.write_step(
            0,
            0.0,
            u1=np.zeros((m1.Ny_s, m1.Nz, m1.Nx), dtype=np.float64),
            u2=np.zeros((m1.Ny_s, m1.Nz, m1.Nx), dtype=np.float64),
            u3=np.zeros((m1.Ny_s, m1.Nz, m1.Nx), dtype=np.float64),
            v1=np.zeros((m1.Ny_s, m1.Nz, m1.Nx), dtype=np.float64),
            v2=np.zeros((m1.Ny_s, m1.Nz, m1.Nx), dtype=np.float64),
            v3=np.zeros((m1.Ny_s, m1.Nz, m1.Nx), dtype=np.float64),
            p=np.zeros((m1.Ny_f, m1.Nz, m1.Nx), dtype=np.float64),
        )
    assert (tmp_path / "ok_dt" / "solid_wavefield.pvd").is_file()
    assert (tmp_path / "ok_dt" / "fluid_pressure.pvd").is_file()

    abort_codes: list[int] = []

    class _FakeRawComm:
        def Get_rank(self) -> int:
            return 0

        def Get_size(self) -> int:
            return 2

        def Barrier(self) -> None:
            pass

        def Abort(self, code: int = 1) -> None:
            abort_codes.append(int(code))

    fake_mpi = types.SimpleNamespace(
        COMM_WORLD=_FakeRawComm(),
        SUM=1,
        MIN=2,
        MAX=3,
        Request=types.SimpleNamespace(Waitall=lambda _r: None),
    )
    fake_pkg = types.ModuleType("mpi4py")
    fake_pkg.MPI = fake_mpi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mpi4py", fake_pkg)
    wcomm = _MPI4PyWrapper(_FakeRawComm(), cuda_aware=False)

    def _bad_mkdir(self: Path, *_args: Any, **_kwargs: Any) -> None:
        raise OSError("simulated read-only filesystem")

    monkeypatch.setattr(Path, "mkdir", _bad_mkdir)
    with pytest.raises(OSError, match="simulated read-only filesystem"):
        ParallelStructuredVTKWriter(tmp_path / "ro_dir", bundle1, wcomm)
    assert abort_codes == [1]


@pytest.mark.ci
def test_detect_local_rank_supports_raw_mpi4py_comm(monkeypatch: pytest.MonkeyPatch) -> None:
    """_detect_local_rank uses COMM_TYPE_SHARED on both wrapped and raw mpi4py comms."""
    import sys
    import types

    from wavesimfem.matrix_free.mpi_3d import _detect_local_rank

    for env_var in (
        "SLURM_LOCALID",
        "OMPI_COMM_WORLD_LOCAL_RANK",
        "PMI_LOCAL_RANK",
        "MV2_COMM_WORLD_LOCAL_RANK",
    ):
        monkeypatch.delenv(env_var, raising=False)

    freed: list[bool] = []

    class _SharedComm:
        def Get_rank(self) -> int:
            return 3

        def Free(self) -> None:
            freed.append(True)

    class _RawComm:
        def Get_rank(self) -> int:
            return 7

        def Split_type(self, split_type: int) -> _SharedComm:
            assert split_type == 42
            return _SharedComm()

    fake_pkg = types.ModuleType("mpi4py")
    fake_pkg.MPI = types.SimpleNamespace(COMM_TYPE_SHARED=42)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mpi4py", fake_pkg)

    assert _detect_local_rank(_RawComm()) == 3
    assert freed == [True]


@pytest.mark.ci
def test_local_mpi_comm_nan_reduction_and_root_validation() -> None:
    """LocalMPIComm allreduce_min/max propagate NaN regardless of rank; invalid root raises MPIError."""
    import math
    import threading

    from wavesimfem.errors import MPIError

    # Test NaN on rank 1 (Python min/max([1.0, nan]) wrongly returns 1.0) and on rank 0
    for nan_rank in (0, 1):
        comms = LocalMPIComm.create_group(2)
        mins: list[float] = [0.0, 0.0]
        maxs: list[float] = [0.0, 0.0]

        def _w(
            r: int,
            nr: int = nan_rank,
            cs: list[LocalMPIComm] = comms,
            mn: list[float] = mins,
            mx: list[float] = maxs,
        ) -> None:
            val = float("nan") if r == nr else 2.5
            mn[r] = cs[r].allreduce_min(val)
            mx[r] = cs[r].allreduce_max(val)

        ts = [threading.Thread(target=_w, args=(r,)) for r in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=5.0)
            assert not t.is_alive()
        assert all(math.isnan(v) for v in mins)
        assert all(math.isnan(v) for v in maxs)

    comm1 = LocalMPIComm.create_group(1)[0]
    for bad_root in (-1, 1, True):
        with pytest.raises(MPIError, match="root"):
            comm1.gather(1, root=bad_root)
        with pytest.raises(MPIError, match="root"):
            comm1.bcast(1, root=bad_root)
        with pytest.raises(MPIError, match="root"):
            comm1.Gatherv(np.ones(1), np.empty(1), root=bad_root)


@pytest.mark.ci
def test_resolve_cuda_aware_ucx_allowlist_and_mpi_dt_vtk_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """UCX allow-lists without cuda/all disable CUDA-aware; MPI dt/executor/VTK guards reject bad inputs."""
    from wavesimfem.device import CPU_DEVICE
    from wavesimfem.errors import ConfigError, MPIError, NonFiniteStateError
    from wavesimfem.materials import structure_from_config
    from wavesimfem.matrix_free.mpi_3d import (
        MPIMatrixFreeExecutor3D,
        ParallelStructuredVTKWriter,
        _resolve_cuda_aware,
        build_local_submodel_3d,
        solve_matrix_free_mpi_3d,
    )

    monkeypatch.delenv("MPICH_GPU_SUPPORT_ENABLED", raising=False)
    monkeypatch.delenv("OMPI_MCA_opal_cuda_support", raising=False)
    monkeypatch.delenv("OMPI_MCA_OPAL_CUDA_SUPPORT", raising=False)
    monkeypatch.setenv("UCX_MODULE_DIR", "/opt/ucx-cuda/lib")
    monkeypatch.setenv("UCX_TLS", "rc,sm")
    assert _resolve_cuda_aware("auto") is False
    monkeypatch.setenv("UCX_TLS", "all")
    assert _resolve_cuda_aware("auto") is True

    cfg = parse_and_resolve_config(custom_cfg=_coupled_3d_cfg(nx=4, nz=4, degree=1, duration=4e-8))
    summary = structure_from_config(cfg)
    comm1 = LocalMPIComm.create_group(1)[0]
    decomp1 = CartesianDecomp3D.build(0, 1, 4, 4, 1, mpi_grid=(1, 1))
    bundle1 = build_local_submodel_3d(cfg, decomp1, comm1, summary)

    # solve_matrix_free_mpi_3d rejects dt=0.0, negative dt, and NaN dt instead of falling back/bypassing
    for bad_dt in (0.0, -1e-9, float("nan")):
        bad_cfg = dict(cfg, dt=bad_dt)
        with pytest.raises(ConfigError, match="Requested dt"):
            solve_matrix_free_mpi_3d(bad_cfg, comm=comm1, mpi_grid=(1, 1), device="cpu", quiet=True)

    # run_local_mpi_3d rejects bool mpi_grid
    with pytest.raises(MPIError, match="mpi_grid"):
        run_local_mpi_3d(cfg, mpi_grid=(True, 1), device="cpu", quiet=True)  # type: ignore[arg-type]

    # MPIMatrixFreeExecutor3D.run rejects invalid dt and bool n_steps/stride
    ex = MPIMatrixFreeExecutor3D(bundle1, comm1, device=CPU_DEVICE, precision="double")
    for bad_dt in (0.0, -1e-9, float("nan"), True):
        with pytest.raises(ValueError, match="dt must be"):
            ex.run(bad_dt, 1, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_steps"):
        ex.run(1e-9, True, 1)
    with pytest.raises(ValueError, match="stride"):
        ex.run(1e-9, 1, True)

    # ParallelStructuredVTKWriter validates compression_level and rejects FP32 cast overflow
    for bad_lvl in (-2, 10, True):
        with pytest.raises(ValueError, match="compression_level"):
            ParallelStructuredVTKWriter(
                tmp_path / "bad_lvl", bundle1, comm1, compression_level=bad_lvl
            )
    writer = ParallelStructuredVTKWriter(tmp_path / "ovf", bundle1, comm1, dtype="float32")
    m1 = bundle1.model
    big = np.full((m1.Ny_f, m1.Nz, m1.Nx), 1.0e39, dtype=np.float64)
    with pytest.raises(NonFiniteStateError, match="overflows"):
        writer.write_step(0, 0.0, p=big)


@pytest.mark.gpu
def test_run_local_mpi_3d_fresh_process_cuda_first_init() -> None:
    """run_local_mpi_3d(..., device='cuda:0') succeeds in a fresh process without CuPy import race."""
    if not _HAS_GPU:
        pytest.skip("CUDA GPU not available")
    import json
    import subprocess
    import sys

    cfg = _coupled_3d_cfg(
        nx=4, nz=4, degree=1, observable="pressure", visco=False, sponge=False, radiation=False
    )
    cfg["solver"]["duration"] = 4e-8
    cfg_json = json.dumps(cfg)
    script = (
        "import json, numpy as np\n"
        "from wavesimfem.matrix_free.mpi_3d import run_local_mpi_3d\n"
        f"cfg = json.loads({cfg_json!r})\n"
        "res = run_local_mpi_3d(cfg, mpi_grid=(2, 1), device='cuda:0', quiet=True)\n"
        "assert res.runtime['engine'] == 'matrix_free_mpi_cuda_3d'\n"
        "assert np.isfinite(res.histories['sensor_data_pressure']).all()\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60, check=False
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
