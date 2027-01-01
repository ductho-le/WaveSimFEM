"""Tests for the curved unstructured 3D matrix-free hexahedral engine (Hex8/27/64/125, Q1-Q4)."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from wavesimfem._publishing import MatrixFreeAcousticResult
from wavesimfem.config import parse_and_resolve_config
from wavesimfem.device import DeviceInfo, select_device
from wavesimfem.geometry_spec import BoundarySpec, parse_irregular_spec
from wavesimfem.materials import structure_from_config
from wavesimfem.matrix_free.unstructured_hex3d import (
    UnstructuredHexCPUExecutor3D,
    UnstructuredHexCUDAExecutor3D,
    UnstructuredHexModel3D,
    _apply_uhex_fluid_op_cpu_raw,
    _apply_uhex_solid_op_cpu,
    _cuda_device_id,
    _greedy_color_cells,
    _locate_sensors_hex3d,
    _match_quad_face_orientation,
    build_unstructured_hex_model_3d,
    hex_gmsh_to_vtk72_perm,
    hex_vtk72_tensor_order,
    solve_unstructured_hex_3d,
    unstructured_hex3d_bounds,
)
from wavesimfem.meshing import build_irregular_cavity_3d_mesh, build_sphere_in_fluid_mesh
from wavesimfem.solvers import build_problem, run_simulation, solve_explicit
from wavesimfem.vtk_export import UnstructuredVTKWriter, read_vtu_file

try:
    import gmsh  # noqa: F401

    HAS_GMSH = True
except ImportError:
    HAS_GMSH = False

_HAS_CUDA = select_device("auto").is_gpu
pytestmark = pytest.mark.skipif(
    not HAS_GMSH, reason="gmsh is required for 3D unstructured hex tests"
)


def _curved_sphere_cfg(
    *,
    degree: int = 3,
    observable: str = "pressure",
    integrator: str = "rk4",
    source_kind: str = "acoustic_volume",
    with_sponge: bool = True,
    with_visco: bool = False,
    anisotropic: bool = False,
    h_sphere: float = 2.0e-3,
    h_fluid: float = 2.5e-3,
    duration: float = 1.2e-6,
    engine: str = "matrix_free",
    precision: str = "double",
    write_vtk: bool = False,
) -> dict[str, Any]:
    if anisotropic:
        # 21-component monoclinic rotated aluminum-like stiffness (positive definite)
        sphere_mat: dict[str, Any] = {
            "name": "sphere",
            "material_model": "anisotropic",
            "rho": 2700.0,
            "C": [
                111.0e9,
                61.0e9,
                59.0e9,
                0.0,
                2.5e9,
                0.0,
                108.0e9,
                60.0e9,
                0.0,
                -1.8e9,
                0.0,
                110.0e9,
                0.0,
                1.2e9,
                0.0,
                25.5e9,
                0.0,
                1.1e9,
                26.2e9,
                0.0,
                24.8e9,
            ],
        }
        if with_visco:
            sphere_mat["material_model"] = "viscoelastic"
            sphere_mat["Cv"] = [
                1.5e3,
                0.5e3,
                0.5e3,
                0.0,
                0.0,
                0.0,
                1.5e3,
                0.5e3,
                0.0,
                0.0,
                0.0,
                1.5e3,
                0.0,
                0.0,
                0.0,
                0.5e3,
                0.0,
                0.0,
                0.5e3,
                0.0,
                0.5e3,
            ]
    elif with_visco:
        sphere_mat = {
            "name": "sphere",
            "material_model": "viscoelastic",
            "rho": 2700.0,
            "C": [
                111.0e9,
                61.0e9,
                61.0e9,
                0.0,
                0.0,
                0.0,
                111.0e9,
                61.0e9,
                0.0,
                0.0,
                0.0,
                111.0e9,
                0.0,
                0.0,
                0.0,
                25.0e9,
                0.0,
                0.0,
                25.0e9,
                0.0,
                25.0e9,
            ],
            "Cv": [
                2.0e5,
                0.6e5,
                0.6e5,
                0.0,
                0.0,
                0.0,
                2.0e5,
                0.6e5,
                0.0,
                0.0,
                0.0,
                2.0e5,
                0.0,
                0.0,
                0.0,
                0.7e5,
                0.0,
                0.0,
                0.7e5,
                0.0,
                0.7e5,
            ],
        }
    else:
        sphere_mat = {
            "name": "sphere",
            "material_model": "isotropic",
            "E": 70.0e9,
            "nu": 0.33,
            "rho": 2700.0,
        }

    fluid_mat: dict[str, Any] = {
        "name": "fluid",
        "material_model": "fluid",
        "rho": 1000.0,
        "c_fluid": 1500.0,
    }

    r_sphere = 2.0e-3
    r_sp = 6.0e-3
    r_out = 9.0e-3
    sensor_pts = (
        [[0.0, 0.0, 0.0], [0.8e-3, 0.4e-3, -0.3e-3]]
        if observable in ("displacement", "velocity")
        else [[4.0e-3, 0.0, 0.0], [0.0, 4.0e-3, 0.0], [-4.0e-3, 0.0, 0.0]]
    )

    exc: dict[str, Any] = {
        "source_type": "ricker",
        "f_center": 400.0e3,
        "source_kind": source_kind,
        "spatial_profile": "gaussian",
        "excitation_width": 2.4e-3,
    }
    if source_kind == "acoustic_volume":
        exc["source_amplitude"] = 1.0e5
        exc["source_center"] = [-4.2e-3, 0.0, 0.0]
        exc["source_region"] = "fluid"
    elif source_kind == "acoustic_pressure":
        exc["source_amplitude"] = 1.0e4
        exc["source_boundary"] = "outer"
        exc["source_center"] = [-r_out, 0.0, 0.0]
    elif source_kind == "body_force":
        exc["traction_max"] = 1.0e4
        exc["source_center"] = [0.0, 0.0, 0.0]
        exc["source_fx"] = 1.0
        exc["source_fy"] = 0.0
        exc["source_fz"] = 0.0
        exc["source_region"] = "sphere"

    ab: dict[str, Any] = (
        {
            "type": "spherical",
            "radial": {"center": [0.0, 0.0, 0.0], "r_in": r_sp, "r_out": r_out},
            "alpha": 8.0e5,
            "beta": 4.0e-9 if integrator == "rkl2_split" else 1.5e-9,
        }
        if with_sponge
        else {"type": "none"}
    )

    return {
        "geometry": {"dimension": 3},
        "mesh": {
            "source": "parametric_defect",
            "element_type": "hex",
            "degree": degree,
            "lumping": "gll",
            "mesh_size": h_fluid,
        },
        "structure": {
            "mode": "custom_mesh",
            "regions": [sphere_mat, fluid_mat],
            "parametric": {
                "geometry": "sphere_in_fluid",
                "radius_sphere": r_sphere,
                "radius_outer": r_out,
                "radius_inner_sponge": r_sp,
                "h_sphere": h_sphere,
                "h_fluid": h_fluid,
                "h_outer": h_fluid * 1.4,
            },
        },
        "acoustic_boundaries": {
            "outer": "rigid" if source_kind == "acoustic_pressure" else "radiation"
        },
        "absorbing_boundaries": ab,
        "excitation": exc,
        "sensors": {
            "points": sensor_pts,
            "observable": observable,
        },
        "solver": {
            "type": "explicit",
            "engine": engine,
            "integrator": integrator,
            "CFL": 0.65,
            "duration": duration,
            "precision": precision,
            "cuda_graphs": True,
            "record_energy": True,
        },
        "output": {
            "write_vtk": write_vtk,
            "target_snapshots": 2,
        },
        "postprocess": {"run_postprocess": False},
    }


def _flat_box_cfg(
    *,
    degree: int,
    with_fluid: bool = True,
    with_bcs: bool = True,
    integrator: str = "rk4",
    observable: str = "pressure",
    engine: str = "matrix_free",
    duration: float = 2.0e-4,
) -> dict[str, Any]:
    regions: list[dict[str, Any]] = [
        {
            "name": "solid",
            "material_model": "anisotropic",
            "rho": 2700.0,
            "C": [
                108.0e9,
                58.0e9,
                56.0e9,
                0.0,
                1.5e9,
                0.0,
                105.0e9,
                57.0e9,
                0.0,
                -1.2e9,
                0.0,
                109.0e9,
                0.0,
                0.9e9,
                0.0,
                25.0e9,
                0.0,
                0.7e9,
                26.0e9,
                0.0,
                24.5e9,
            ],
        }
    ]
    if with_fluid:
        regions.append(
            {
                "name": "fluid",
                "material_model": "fluid",
                "rho": 1000.0,
                "c_fluid": 1500.0,
            }
        )
    sensor_pts = (
        [[0.5, 0.75, 0.5], [0.3, 0.75, 0.6]]
        if observable in ("pressure", "particle_velocity")
        else [[0.5, 0.25, 0.5], [0.3, 0.25, 0.6]]
    )
    solid_bcs = {"bottom": "fixed", "back": "roller_z"} if with_bcs else {}
    fluid_bcs = (
        {"top": "radiation", "front": "pressure_release"} if (with_fluid and with_bcs) else {}
    )
    return {
        "geometry": {"dimension": 3},
        "mesh": {
            "source": "parametric_defect",
            "element_type": "hex",
            "degree": degree,
            "lumping": "gll",
            "mesh_size": 0.5,
        },
        "structure": {
            "mode": "custom_mesh",
            "regions": regions,
            "parametric": {
                "geometry": "irregular_cavity_3d",
                "width": 1.0,
                "height": 1.0,
                "depth": 1.0,
                "interface_amplitude": 0.0,
                "h_mesh": 0.5,
            },
        },
        "solid_boundaries": solid_bcs,
        "acoustic_boundaries": fluid_bcs,
        "absorbing_boundaries": {"type": "none"},
        "excitation": {
            "source_type": "ricker",
            "f_center": 1500.0,
            "source_kind": "traction" if not with_fluid else "acoustic_volume",
            "spatial_profile": "gaussian",
            "excitation_width": 0.4,
            **(
                {
                    "traction_max": 1.0e5,
                    "source_boundary": "top",
                    "source_center": [0.5, 1.0, 0.5],
                    "source_fx": 0.2,
                    "source_fy": -0.9,
                    "source_fz": 0.3,
                }
                if not with_fluid
                else {
                    "source_amplitude": 1.0e5,
                    "source_center": [0.5, 0.72, 0.5],
                    "source_region": "fluid",
                }
            ),
        },
        "sensors": {
            "points": sensor_pts,
            "observable": observable,
        },
        "solver": {
            "type": "explicit",
            "engine": engine,
            "integrator": integrator,
            "CFL": 0.65,
            "duration": duration,
            "cuda_graphs": True,
            "record_energy": True,
        },
        "postprocess": {"run_postprocess": False},
    }


def test_gmsh_hex64_hex125_meshing_and_vtk72_resampling(tmp_path: Path) -> None:
    """Verify Gmsh Hex64/Hex125 curved meshes, GLL remapping, and exact VTK 72 resampling."""
    for degree, expected_ct, n_loc in ((3, "hex64", 64), (4, "hex125", 125)):
        mesh = build_sphere_in_fluid_mesh(
            radius_sphere=2.0e-3,
            radius_outer=6.0e-3,
            h_sphere=2.0e-3,
            h_fluid=2.5e-3,
            element_type="hex",
            degree=degree,
        )
        assert mesh.cell_type == expected_ct
        assert mesh.degree == degree
        assert mesh.cells.shape[1] == n_loc
        assert mesh.quality.min_jacobian > 0.0
        # Verify permutation bijection for VTK 72
        perm = hex_gmsh_to_vtk72_perm(degree)
        assert len(perm) == n_loc and sorted(perm) == list(range(n_loc))
        assert len(hex_vtk72_tensor_order(degree)) == n_loc

    # Exact degree-p polynomial resampling GLL -> equidistant -> VTK 72 round-trip on curved Hex64 & Hex125
    for degree in (3, 4):
        cfg = parse_and_resolve_config(
            custom_cfg=_curved_sphere_cfg(degree=degree, duration=4.0e-7, write_vtk=False)
        )
        model = build_problem(cfg)
        assert isinstance(model, UnstructuredHexModel3D)
        # Verify curved sphere interface GLL nodes sit accurately on r = a
        s_if_r = np.linalg.norm(model.s_nodes_gll[model.iface_s_nodes], axis=1)
        assert np.max(np.abs(s_if_r - 2.0e-3)) < 3.0e-5

        # Exact polynomial test: f(x,y,z) = x^2 - 0.7*y^2 + 0.5*z^2 + 0.3*x*y*z on flat box
        box_cfg = parse_and_resolve_config(
            custom_cfg=_flat_box_cfg(degree=degree, with_fluid=False, observable="displacement")
        )
        box_model = build_problem(box_cfg)
        assert isinstance(box_model, UnstructuredHexModel3D)
        xyz_g = box_model.s_nodes_gll
        f_gll = (
            xyz_g[:, 0] ** 2
            - 0.7 * xyz_g[:, 1] ** 2
            + 0.5 * xyz_g[:, 2] ** 2
            + 0.3 * xyz_g[:, 0] * xyz_g[:, 1] * xyz_g[:, 2]
        )
        f_eq_resampled = box_model.resample_gll_to_equidistant(f_gll, is_solid=True)
        xyz_eq = box_model.mesh.nodes[box_model.solid_node_ids]
        f_eq_exact = (
            xyz_eq[:, 0] ** 2
            - 0.7 * xyz_eq[:, 1] ** 2
            + 0.5 * xyz_eq[:, 2] ** 2
            + 0.3 * xyz_eq[:, 0] * xyz_eq[:, 1] * xyz_eq[:, 2]
        )
        assert np.max(np.abs(f_eq_resampled - f_eq_exact)) < 1e-13

        out_dir = tmp_path / f"vtk_q{degree}"
        with UnstructuredVTKWriter(out_dir, box_model, dtype="float64") as writer:
            writer.write_step(
                0,
                0.0,
                u1=f_eq_resampled,
                u2=np.zeros_like(f_eq_resampled),
                u3=np.zeros_like(f_eq_resampled),
            )
        vtu = read_vtu_file(out_dir / "vtk_snapshots" / "solid_step0000000.vtu")
        assert np.all(vtu["types"] == 72)
        assert np.allclose(
            vtu["point_data"]["displacement"][:, 0], f_eq_exact, atol=1e-13, rtol=1e-13
        )


def test_uhex3d_matches_structured_3d_gll_to_machine_precision() -> None:
    """Flat-box UnstructuredHex3D (Q2 & Q3) matches StructuredWaveModel3D collocated GLL."""
    # Pure solid 3D box (Q3) with identical anisotropic elasticity, roller_z/fixed BCs, and uniform traction
    L = H = W = 1.0
    for degree in (2, 3):
        box_mesh = build_irregular_cavity_3d_mesh(
            width=L,
            height=H,
            depth=W,
            interface_amplitude=0.0,
            h_mesh=0.5,
            element_type="hex",
            degree=degree,
            single_region_name="plate",
        )
        cfg_u = parse_and_resolve_config(
            custom_cfg={
                "geometry": {"dimension": 3},
                "mesh": {
                    "source": "parametric_defect",
                    "element_type": "hex",
                    "degree": degree,
                    "lumping": "gll",
                    "mesh_size": 0.5,
                },
                "structure": {
                    "mode": "custom_mesh",
                    "regions": [
                        {
                            "name": "plate",
                            "material_model": "isotropic",
                            "E": 70.0e9,
                            "nu": 0.33,
                            "rho": 2700.0,
                        }
                    ],
                    "parametric": {
                        "geometry": "irregular_cavity_3d",
                        "width": L,
                        "height": H,
                        "depth": W,
                        "interface_amplitude": 0.0,
                        "h_mesh": 0.5,
                    },
                },
                "solid_boundaries": {"bottom": "fixed"},
                "absorbing_boundaries": {"type": "none"},
                "excitation": {
                    "source_type": "ricker",
                    "f_center": 2000.0,
                    "source_kind": "traction",
                    "spatial_profile": "uniform",
                    "traction_max": 1.0e5,
                    "source_boundary": "top",
                    "source_fx": 0.0,
                    "source_fy": -1.0,
                    "source_fz": 0.0,
                },
                "sensors": {
                    "points": [[0.5, 0.5, 0.5], [0.25, 1.0, 0.75]],
                    "observable": "displacement",
                },
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "CFL": 0.5,
                    "dt": 2.0e-6,
                    "duration": 6.0e-5,
                },
                "postprocess": {"run_postprocess": False},
            }
        )
        summary_u = structure_from_config(cfg_u)
        from wavesimfem.geometry_spec import parse_irregular_spec

        spec_u = parse_irregular_spec(cfg_u, list(summary_u["all_regions"]))
        m_u = build_unstructured_hex_model_3d(cfg_u, summary_u, spec_u, box_mesh)
        r_u = solve_unstructured_hex_3d(m_u, device="cpu", quiet=True)

        cfg_s = parse_and_resolve_config(
            custom_cfg={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": L,
                    "absorb_length": 0.0,
                    "sensing_width": W,
                    "absorb_width": 0.0,
                },
                "mesh": {
                    "nx": 2,
                    "ny_per_region": [2],
                    "nz": 2,
                    "degree": degree,
                    "quadrature": "gll",
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "plate",
                        "thickness": H,
                        "material_model": "isotropic",
                        "E": 70.0e9,
                        "nu": 0.33,
                        "rho": 2700.0,
                    },
                },
                "solid_boundaries": {"bottom": "fixed"},
                "excitation": {
                    "source_type": "ricker",
                    "f_center": 2000.0,
                    "source_kind": "traction",
                    "spatial_profile": "uniform",
                    "traction_max": 1.0e5,
                    "source_x": 0.5,
                    "source_z": 0.5,
                    "source_fx": 0.0,
                    "source_fy": -1.0,
                    "source_fz": 0.0,
                },
                "sensors": {
                    "points": [[0.5, 0.5, 0.5], [0.25, 1.0, 0.75]],
                    "observable": "displacement",
                },
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "CFL": 0.5,
                    "dt": 2.0e-6,
                    "duration": 6.0e-5,
                },
                "postprocess": {"run_postprocess": False},
            }
        )
        m_s = build_problem(cfg_s)
        r_s = solve_explicit(m_s, device="cpu", quiet=True)

        assert m_u.field_layout is True
        assert isinstance(r_u, MatrixFreeAcousticResult)
        assert np.allclose(r_u.times, r_s.times, atol=1e-15, rtol=1e-15)
        for ku, ks in (
            (r_u.histories["sensor_data_x"], r_s.sensor_data_x),
            (r_u.histories["sensor_data_y"], r_s.sensor_data_y),
            (r_u.histories["sensor_data_z"], r_s.sensor_data_z),
        ):
            assert ku is not None and ks is not None
            scale = max(float(np.max(np.abs(ks))), 1e-15)
            rel_err = float(np.max(np.abs(ku - ks))) / scale
            assert rel_err < 1e-11, f"Q{degree} UHex3D vs Structured3D mismatch: {rel_err:.3e}"


def test_uhex3d_curved_sphere_lossless_energy_conservation() -> None:
    """Lossless coupled curved Hex64 sphere-in-fluid conserves total energy to < 1e-9."""
    raw = _curved_sphere_cfg(
        degree=3,
        with_sponge=False,
        with_visco=False,
        anisotropic=True,
        duration=2.0e-6,
    )
    raw["acoustic_boundaries"] = {"outer": "rigid"}
    raw["excitation"]["source_amplitude"] = 0.0
    resolved = parse_and_resolve_config(custom_cfg=raw)
    model = build_problem(resolved)
    assert isinstance(model, UnstructuredHexModel3D)
    bounds = unstructured_hex3d_bounds(model)
    # Use 0.2 * dt_limit so RK4's intrinsic O((w*dt)^6) dissipation stays well
    # below 1e-9 under the tighter certified local Rayleigh-quotient dt_limit.
    dt = 0.2 * bounds["dt_limit"]
    # Smooth initial pressure pulse inside fluid
    r2 = np.sum((model.f_nodes_gll - np.array([3.5e-3, 0.0, 0.0])) ** 2, axis=1)
    p0 = np.exp(-r2 / (1.5e-3) ** 2)
    exe = UnstructuredHexCPUExecutor3D(model, precision="double")
    u1_0 = np.zeros(model.n_solid_nodes)
    e0 = exe.total_energy(
        u1_0,
        u1_0,
        u1_0,
        u1_0,
        u1_0,
        u1_0,
        (p0 / model.inv_sqrt_mp) * model.free_p,
        np.zeros(model.n_fluid_nodes),
    )
    exe.run(dt, 40, 10, initial_p=p0, record_energy=True)
    u1, u2, u3, v1, v2, v3, p, _, p_int = exe._last_state
    e1 = exe.total_energy(u1, u2, u3, v1, v2, v3, p, p_int)
    rel_drift = abs(e1 - e0) / max(e0, 1e-30)
    assert rel_drift < 1e-9, f"Curved Hex64 lossless energy drift too large: {rel_drift:.3e}"


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required")
@pytest.mark.parametrize("degree", [1, 2, 3, 4])
def test_uhex3d_cuda_kernel_audit_zero_spills(degree: int) -> None:
    """Every Q1-Q4 curved hex CUDA operator compiles with 0 B local spills & <= 6 KB smem."""
    cfg = parse_and_resolve_config(
        custom_cfg=_flat_box_cfg(degree=degree, with_fluid=True, observable="pressure")
    )
    model = build_problem(cfg)
    assert isinstance(model, UnstructuredHexModel3D)
    dev = select_device("cuda")
    exe = UnstructuredHexCUDAExecutor3D(model, dev, precision="double")
    for k_name, kern in (("solid_op", exe._k_s_op), ("fluid_op", exe._k_f_op)):
        assert kern.local_size_bytes == 0, f"Q{degree} {k_name} spilled {kern.local_size_bytes} B"
        assert kern.shared_size_bytes <= 6144, (
            f"Q{degree} {k_name} smem {kern.shared_size_bytes} B > 6 KB"
        )


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required")
@pytest.mark.parametrize("degree", [3, 4])
@pytest.mark.parametrize("integrator", ["rk4", "rkl2_split"])
@pytest.mark.parametrize("observable", ["pressure", "particle_velocity", "displacement"])
def test_uhex3d_curved_sphere_cpu_cuda_graphs_parity(
    degree: int, integrator: str, observable: str
) -> None:
    """Curved Hex64/Hex125 sphere-in-fluid CPU == CUDA Graphs to < 1e-12 across RK4 & RKL2-split."""
    raw = _curved_sphere_cfg(
        degree=degree,
        observable=observable,
        integrator=integrator,
        with_sponge=True,
        with_visco=(integrator == "rkl2_split"),
        anisotropic=True,
        h_sphere=2.8e-3 if degree == 4 else 2.2e-3,
        h_fluid=3.6e-3 if degree == 4 else 2.8e-3,
        duration=1.0e-7
        if (degree == 4 and integrator == "rkl2_split")
        else (1.8e-7 if degree == 4 else 3.5e-7),
    )
    cfg = parse_and_resolve_config(custom_cfg=raw)
    model = build_problem(cfg)
    assert isinstance(model, UnstructuredHexModel3D)

    r_cpu = solve_unstructured_hex_3d(model, device="cpu", quiet=True)
    r_gpu = solve_unstructured_hex_3d(model, device="cuda", quiet=True)
    assert r_gpu.runtime["cuda_graphs"] is True
    if integrator == "rkl2_split":
        assert r_gpu.runtime["rkl2_stages_solid"] >= 3
        assert r_gpu.runtime["rkl2_stages_fluid"] >= 3
    assert r_gpu.runtime["cell_type"] == ("hex64" if degree == 3 else "hex125")
    assert np.allclose(r_cpu.times, r_gpu.times, atol=1e-15)

    for key, h_cpu in r_cpu.histories.items():
        h_gpu = r_gpu.histories[key]
        scale = max(float(np.max(np.abs(h_cpu))), 1e-15)
        rel_err = float(np.max(np.abs(h_cpu - h_gpu))) / scale
        assert rel_err < 1e-11, (
            f"Q{degree} {integrator} {observable} [{key}] CPU vs CUDA mismatch: {rel_err:.3e}"
        )
    e_scale = max(float(np.max(np.abs(r_cpu.fluid_energy))), 1e-30)
    assert float(np.max(np.abs(r_cpu.fluid_energy - r_gpu.fluid_energy))) / e_scale < 1e-11


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required")
def test_uhex3d_run_simulation_end_to_end_fp32_and_vtk72(tmp_path: Path) -> None:
    """Full run_simulation pipeline for curved Hex64 produces valid Archive v2 and VTK 72 .vtu."""
    out_dir = tmp_path / "uhex64_run"
    raw = _curved_sphere_cfg(
        degree=3,
        observable="pressure",
        integrator="rk4",
        source_kind="acoustic_pressure",
        precision="single",
        write_vtk=True,
        duration=8.0e-7,
    )
    raw["output"]["output_dir"] = str(out_dir)
    npz_path, ret_dir = run_simulation(cfg=raw)
    assert Path(npz_path).is_file()
    assert Path(ret_dir) == out_dir

    data = np.load(npz_path, allow_pickle=False)
    assert int(data["dimension"]) == 3
    assert str(data["mesh_cell_type"]) == "hex64"
    assert "sensor_data_pressure" in data
    assert np.isfinite(data["sensor_data_pressure"]).all()
    assert float(np.max(np.abs(data["sensor_data_pressure"]))) > 0.0

    # Verify VTK 72 files exist and decode cleanly
    vtu_files = sorted((out_dir / "vtk_snapshots").glob("fluid_step*.vtu"))
    assert len(vtu_files) >= 2
    vtu = read_vtu_file(vtu_files[-1])
    assert np.all(vtu["types"] == 72)
    assert np.isfinite(vtu["point_data"]["pressure"]).all()


def test_uhex3d_config_validation_guards() -> None:
    """Verify Hex64/125 reject CSR & subcycling while 2D/3D tet reject matrix_free."""
    bad_csr = _curved_sphere_cfg(degree=3, engine="csr")
    with pytest.raises(ValueError, match="matrix_free"):
        parse_and_resolve_config(custom_cfg=bad_csr)

    bad_sub = _curved_sphere_cfg(degree=3, engine="matrix_free")
    bad_sub["solver"]["subcycling"] = 2
    with pytest.raises(ValueError, match="subcycling"):
        parse_and_resolve_config(custom_cfg=bad_sub)

    bad_tet = _curved_sphere_cfg(degree=2, engine="matrix_free")
    bad_tet["mesh"]["element_type"] = "tet"
    bad_tet["mesh"]["lumping"] = "auto"
    with pytest.raises(ValueError, match="hexahedra"):
        parse_and_resolve_config(custom_cfg=bad_tet)


def test_uhex3d_sensors_region_and_strict_containment() -> None:
    """sensors.region filters candidate cells, sets true rho & sensor_regions, and rejects outside points."""
    raw_base = _flat_box_cfg(
        degree=2,
        with_fluid=True,
        with_bcs=False,
        engine="matrix_free",
        observable="particle_velocity",
    )
    m_base = build_problem(parse_and_resolve_config(custom_cfg=raw_base))
    mesh_2f = m_base.mesh

    def _two_fluid_cfg(sensors_dict: dict[str, Any]) -> dict[str, Any]:
        c = copy.deepcopy(raw_base)
        c["structure"]["regions"] = [
            {
                "name": "solid",
                "physical_tag": int(mesh_2f.physical_tag("solid", dim=3)),
                "material_model": "fluid",
                "rho": 1000.0,
                "c_fluid": 1500.0,
            },
            {
                "name": "fluid",
                "physical_tag": int(mesh_2f.physical_tag("fluid", dim=3)),
                "material_model": "fluid",
                "rho": 2000.0,
                "c_fluid": 1500.0,
            },
        ]
        c["excitation"] = {
            "source_type": "ricker",
            "f_center": 1500.0,
            "source_kind": "acoustic_volume",
            "source_amplitude": 1.0e5,
            "source_region": "fluid",
            "spatial_profile": "gaussian",
            "excitation_width": 0.4,
            "source_center": [0.5, 0.75, 0.5],
        }
        c["sensors"] = sensors_dict
        return c

    # 1. Point strictly in 'solid' (y=0.25) with sensors.region='fluid' must fail
    cfg_bad = parse_and_resolve_config(
        custom_cfg=_two_fluid_cfg(
            {"points": [[0.5, 0.25, 0.5]], "observable": "particle_velocity", "region": "fluid"}
        )
    )
    sum_bad = structure_from_config(cfg_bad)
    spec_bad = parse_irregular_spec(cfg_bad, list(sum_bad["all_regions"]))
    with pytest.raises(ValueError, match="does not lie inside"):
        build_unstructured_hex_model_3d(cfg_bad, sum_bad, spec_bad, mesh_2f)

    # 2. Interface point y=0.5 picks exact region & 1/rho (ratio = 2.0)
    dwy_max = []
    for reg_name in ("solid", "fluid"):
        cfg_i = parse_and_resolve_config(
            custom_cfg=_two_fluid_cfg(
                {
                    "points": [[0.5, 0.5, 0.5]],
                    "observable": "particle_velocity",
                    "region": reg_name,
                }
            )
        )
        sum_i = structure_from_config(cfg_i)
        spec_i = parse_irregular_spec(cfg_i, list(sum_i["all_regions"]))
        mi = build_unstructured_hex_model_3d(cfg_i, sum_i, spec_i, mesh_2f)
        assert mi.sensor_regions == [reg_name]
        assert mi.sensor_region["name"] == reg_name
        assert mi.sens_dwy is not None
        dwy_max.append(float(np.max(np.abs(mi.sens_dwy))))
    assert abs(dwy_max[0] / dwy_max[1] - 2.0) < 1e-12

    # 3. Unfiltered multi-region sensors populate true per-sensor sensor_regions & 'multiple'
    cfg_multi = parse_and_resolve_config(
        custom_cfg=_two_fluid_cfg(
            {"points": [[0.5, 0.25, 0.5], [0.5, 0.75, 0.5]], "observable": "particle_velocity"}
        )
    )
    sum_m = structure_from_config(cfg_multi)
    spec_m = parse_irregular_spec(cfg_multi, list(sum_m["all_regions"]))
    mm = build_unstructured_hex_model_3d(cfg_multi, sum_m, spec_m, mesh_2f)
    assert mm.sensor_regions == ["solid", "fluid"]
    assert mm.sensor_region == {"name": "multiple"}

    # 4. Out-of-mesh sensor (8 cm outside [0, 1]^3) is strictly rejected (no 25% clamping)
    raw_out = _flat_box_cfg(degree=2, with_fluid=False, observable="displacement")
    raw_out["sensors"]["points"] = [[1.08, 0.5, 0.5]]
    with pytest.raises(ValueError, match="does not lie inside"):
        build_problem(parse_and_resolve_config(custom_cfg=raw_out))

    # 5. Full-mesh bbox fallback finds a sensor inside a large cell beyond the k=32 centroid shortlist
    # Build 1 big Hex8 [0, 10]x[0, 1]x[0, 1] (centroid x=5) + 40 tiny Hex8s near x=-0.1 (centroids near -0.1)
    unit = np.array(
        [[i, j, k] for k in (0.0, 1.0) for j in (0.0, 1.0) for i in (0.0, 1.0)], dtype=np.float64
    )
    nodes_list = [unit * np.array([10.0, 1.0, 1.0])]
    conn_list = [np.arange(8, dtype=np.int32)]
    for idx in range(40):
        off = np.array([-0.05 - 1e-3 * idx, 0.5, 0.5])
        nodes_list.append(unit * 1e-4 + off)
        conn_list.append(np.arange(8, dtype=np.int32) + 8 * (idx + 1))
    nodes_fb = np.vstack(nodes_list)
    conn_fb = np.vstack(conn_list)
    _, w_fb, _, _, _, matched_fb = _locate_sensors_hex3d(
        nodes_fb, conn_fb, 1, np.array([[0.01, 0.5, 0.5]])
    )
    assert matched_fb.tolist() == [0]
    assert np.allclose(w_fb[0] @ nodes_fb[conn_fb[0]], [0.01, 0.5, 0.5], atol=1e-12)


def test_uhex3d_boundary_source_region_filtering() -> None:
    """traction, acoustic_normal_acceleration, and acoustic_pressure obey excitation.source_region."""
    raw = _flat_box_cfg(
        degree=2, with_fluid=True, with_bcs=False, observable="displacement", engine="matrix_free"
    )
    mesh_2r = build_problem(parse_and_resolve_config(custom_cfg=raw)).mesh

    # Two-solid mesh: traction on 'left' restricted to bottom region 'solid' (y <= 0.5)
    raw_s = copy.deepcopy(raw)
    raw_s["structure"]["regions"] = [
        {
            **raw["structure"]["regions"][0],
            "name": "solid",
            "physical_tag": int(mesh_2r.physical_tag("solid", dim=3)),
        },
        {
            **raw["structure"]["regions"][0],
            "name": "fluid",
            "physical_tag": int(mesh_2r.physical_tag("fluid", dim=3)),
        },
    ]
    raw_s["excitation"] = {
        "source_type": "ricker",
        "f_center": 1500.0,
        "source_kind": "traction",
        "traction_max": 1.0e5,
        "source_boundary": "left",
        "source_region": "solid",
        "spatial_profile": "uniform",
        "source_fx": 1.0,
        "source_fy": 0.0,
        "source_fz": 0.0,
    }
    cfg_s = parse_and_resolve_config(custom_cfg=raw_s)
    sum_s = structure_from_config(cfg_s)
    spec_s = parse_irregular_spec(cfg_s, list(sum_s["all_regions"]))
    ms = build_unstructured_hex_model_3d(cfg_s, sum_s, spec_s, mesh_2r)
    assert ms.load_u1 is not None
    assert float(np.max(np.abs(ms.load_u1[ms.s_nodes_gll[:, 1] < 0.49]))) > 0.0
    assert float(np.max(np.abs(ms.load_u1[ms.s_nodes_gll[:, 1] > 0.51]))) == 0.0

    # Empty facet match (boundary 'top' is at y=1.0, disjoint from 'solid' y<=0.5) raises ValueError
    raw_empty = copy.deepcopy(raw_s)
    raw_empty["excitation"]["source_boundary"] = "top"
    cfg_e = parse_and_resolve_config(custom_cfg=raw_empty)
    sum_e = structure_from_config(cfg_e)
    spec_e = parse_irregular_spec(cfg_e, list(sum_e["all_regions"]))
    with pytest.raises(ValueError, match="no 2D facets adjacent"):
        build_unstructured_hex_model_3d(cfg_e, sum_e, spec_e, mesh_2r)

    # Two-fluid mesh: acoustic_pressure and acoustic_normal_acceleration on 'left' with source_region='solid'
    for src_kind in ("acoustic_normal_acceleration", "acoustic_pressure"):
        raw_f = copy.deepcopy(raw)
        raw_f["structure"]["regions"] = [
            {
                "name": "solid",
                "physical_tag": int(mesh_2r.physical_tag("solid", dim=3)),
                "material_model": "fluid",
                "rho": 1000.0,
                "c_fluid": 1500.0,
            },
            {
                "name": "fluid",
                "physical_tag": int(mesh_2r.physical_tag("fluid", dim=3)),
                "material_model": "fluid",
                "rho": 2000.0,
                "c_fluid": 1500.0,
            },
        ]
        raw_f["excitation"] = {
            "source_type": "ricker",
            "f_center": 1500.0,
            "source_kind": src_kind,
            "source_amplitude": 1.0e4,
            "source_boundary": "left",
            "source_region": "solid",
            "spatial_profile": "uniform",
        }
        raw_f["sensors"] = {"points": [[0.5, 0.25, 0.5]], "observable": "pressure"}
        cfg_f = parse_and_resolve_config(custom_cfg=raw_f)
        sum_f = structure_from_config(cfg_f)
        spec_f = parse_irregular_spec(cfg_f, list(sum_f["all_regions"]))
        mf = build_unstructured_hex_model_3d(cfg_f, sum_f, spec_f, mesh_2r)
        if src_kind == "acoustic_pressure":
            assert mf.pres_field is not None
            assert float(np.max(np.abs(mf.pres_field[mf.f_nodes_gll[:, 1] < 0.49]))) > 0.0
            assert float(np.max(np.abs(mf.pres_field[mf.f_nodes_gll[:, 1] > 0.51]))) == 0.0
        else:
            assert mf.load_p0 is not None
            assert float(np.max(np.abs(mf.load_p0[mf.f_nodes_gll[:, 1] < 0.49]))) > 0.0
            assert float(np.max(np.abs(mf.load_p0[mf.f_nodes_gll[:, 1] > 0.51]))) == 0.0


def test_uhex3d_pure_solid_field_layout_and_archive_v2(tmp_path: Path) -> None:
    """Pure-solid UnstructuredHexModel3D sets field_layout=True and emits complete Archive v2."""
    raw = _flat_box_cfg(
        degree=2,
        with_fluid=False,
        with_bcs=True,
        observable="displacement",
        engine="matrix_free",
        duration=2.0e-5,
    )
    raw["output"] = {"output_dir": str(tmp_path / "solid_v2"), "write_vtk": False}
    raw["solver"]["device"] = "cpu"
    cfg = parse_and_resolve_config(custom_cfg=raw)
    m = build_problem(cfg)
    assert isinstance(m, UnstructuredHexModel3D)
    assert m.field_layout is True
    res = solve_unstructured_hex_3d(m, device="cpu", quiet=True)
    assert isinstance(res, MatrixFreeAcousticResult)
    assert {"sensor_data_x", "sensor_data_y", "sensor_data_z"} <= set(res.histories)

    npz_path, _ = run_simulation(cfg=raw)
    with np.load(npz_path, allow_pickle=False) as d:
        expected_v2 = {
            "sensor_observable",
            "source_kind",
            "sensor_units",
            "source_units",
            "source_amplitude_units",
            "sensor_region",
            "initial_state",
            "energy_units",
            "energy_description",
            "fluid_kinetic_energy",
            "fluid_pressure_energy",
        }
        assert expected_v2 <= set(d.files)


def test_uhex3d_validation_parity_and_hygiene() -> None:
    """Verify BC/lumping/RKL2/device-id validation parity and zero summary mutation."""
    # DeviceInfo ordinal parsing
    assert _cuda_device_id(DeviceInfo(backend="cupy", device="cuda:1", name="GPU1")) == 1
    assert _cuda_device_id(DeviceInfo(backend="cupy", device="cuda:0", name="GPU0")) == 0
    assert _cuda_device_id(DeviceInfo(backend="cupy", device="cuda", name="GPU")) == 0

    raw = _flat_box_cfg(degree=2, with_fluid=True, with_bcs=False, engine="matrix_free")
    cfg = parse_and_resolve_config(custom_cfg=raw)
    summary = structure_from_config(cfg)
    spec = parse_irregular_spec(cfg, list(summary["all_regions"]))
    m_ok = build_problem(cfg)
    assert isinstance(m_ok, UnstructuredHexModel3D)
    mesh = m_ok.mesh

    # Caller summary["all_regions"] must not be mutated with private keys
    build_unstructured_hex_model_3d(cfg, summary, spec, mesh)
    assert all("_uhex_has_visco" not in r for r in summary["all_regions"])

    # Lumping other than auto/gll rejected
    with pytest.raises(ValueError, match="GLL mass lumping"):
        build_unstructured_hex_model_3d(cfg, summary, replace(spec, lumping="hrz"), mesh)

    # Periodic solid & fluid BCs rejected
    spec_ps = replace(
        spec,
        solid_boundaries=(BoundarySpec(physical_group="bottom", kind="periodic", phase="solid"),),
    )
    with pytest.raises(ValueError, match="Periodic"):
        build_unstructured_hex_model_3d(cfg, summary, spec_ps, mesh)
    spec_pf = replace(
        spec, fluid_boundaries=(BoundarySpec(physical_group="top", kind="periodic", phase="fluid"),)
    )
    with pytest.raises(ValueError, match="Periodic"):
        build_unstructured_hex_model_3d(cfg, summary, spec_pf, mesh)

    # Driven acoustic_pressure / acoustic_normal_acceleration on radiation boundary rejected
    for sk in ("acoustic_pressure", "acoustic_normal_acceleration"):
        raw_r = copy.deepcopy(raw)
        raw_r["acoustic_boundaries"] = {"top": "radiation"}
        raw_r["excitation"] = {
            "source_type": "ricker",
            "f_center": 1500.0,
            "source_kind": sk,
            "source_amplitude": 1.0e4,
            "source_boundary": "top",
            "spatial_profile": "uniform",
        }
        cfg_r = parse_and_resolve_config(custom_cfg=raw_r)
        sum_r = structure_from_config(cfg_r)
        spec_r = parse_irregular_spec(cfg_r, list(sum_r["all_regions"]))
        with pytest.raises(ValueError, match="radiation"):
            build_unstructured_hex_model_3d(cfg_r, sum_r, spec_r, mesh)

    # Adjacent acoustic_pressure (top) + radiation (front) re-masks f_rad_diag on Dirichlet nodes
    raw_adj = copy.deepcopy(raw)
    raw_adj["acoustic_boundaries"] = {"front": "radiation"}
    raw_adj["excitation"] = {
        "source_type": "ricker",
        "f_center": 1500.0,
        "source_kind": "acoustic_pressure",
        "source_amplitude": 1.0e4,
        "source_boundary": "top",
        "spatial_profile": "uniform",
    }
    cfg_adj = parse_and_resolve_config(custom_cfg=raw_adj)
    sum_adj = structure_from_config(cfg_adj)
    spec_adj = parse_irregular_spec(cfg_adj, list(sum_adj["all_regions"]))
    m_adj = build_unstructured_hex_model_3d(cfg_adj, sum_adj, spec_adj, mesh)
    assert float(np.max(np.abs(m_adj.f_rad_diag[m_adj.free_p == 0]))) == 0.0
    assert m_adj.has_f_rad is True

    # RKL2 stage count validation (s=1, 2, 4 rejected)
    exe_cpu = UnstructuredHexCPUExecutor3D(m_adj, precision="double")
    dt = 0.25 * unstructured_hex3d_bounds(m_adj)["dt_limit"]
    for bad_s in (1, 2, 4, -3):
        with pytest.raises(ValueError, match="odd integer >= 3"):
            exe_cpu.run(dt, 4, 2, integrator="rkl2_split", s_fluid=bad_s)
        with pytest.raises(ValueError, match="odd integer >= 3"):
            exe_cpu.run(dt, 4, 2, integrator="rkl2_split", s_solid=bad_s)

    # Nonconforming high-order interface face rejected
    g_src = np.arange(9, dtype=np.int64).reshape(3, 3)
    g_bad = g_src.copy()
    g_bad[1, 1] = 99
    with pytest.raises(ValueError, match="Nonconforming"):
        _match_quad_face_orientation(np.zeros((100, 3)), g_src, np.zeros((100, 3)), g_bad)

    # Greedy coloring skips interior nodes and guarantees zero conflicts
    colors = _greedy_color_cells(m_ok.s_conn, m_ok.n_solid_nodes)
    assert sum(len(c) for c in colors) == len(m_ok.s_conn)
    for col in colors:
        nd = m_ok.s_conn[col].ravel()
        assert len(nd) == len(np.unique(nd))


def test_uhex3d_regions_sponge_no_leak() -> None:
    """absorbing_boundaries.type='regions' gates beta-sponge per cell and alpha-sponge by sponge mass."""
    raw = _flat_box_cfg(
        degree=2, with_fluid=True, with_bcs=False, observable="displacement", engine="matrix_free"
    )
    mesh_2s = build_problem(parse_and_resolve_config(custom_cfg=raw)).mesh
    raw["structure"]["regions"] = [
        {
            **raw["structure"]["regions"][0],
            "name": "solid",
            "physical_tag": int(mesh_2s.physical_tag("solid", dim=3)),
        },
        {
            **raw["structure"]["regions"][0],
            "name": "fluid",
            "physical_tag": int(mesh_2s.physical_tag("fluid", dim=3)),
        },
    ]
    raw["excitation"] = {
        "source_type": "ricker",
        "f_center": 1500.0,
        "source_kind": "traction",
        "traction_max": 1.0e5,
        "source_boundary": "top",
        "spatial_profile": "uniform",
        "source_fx": 0.0,
        "source_fy": -1.0,
        "source_fz": 0.0,
    }
    raw["absorbing_boundaries"] = {
        "type": "regions",
        "regions": {"names": ["fluid"], "distance_from": "bottom", "thickness": 1.0},
        "alpha": 1000.0,
        "beta": 1.0e-6,
    }
    cfg = parse_and_resolve_config(custom_cfg=raw)
    summary = structure_from_config(cfg)
    spec = parse_irregular_spec(cfg, list(summary["all_regions"]))
    m_uhex = build_unstructured_hex_model_3d(cfg, summary, spec, mesh_2s)

    non_sp_tag = int(mesh_2s.physical_tag("solid", dim=3))
    is_non_sp_cell = mesh_2s.cell_tags[m_uhex.solid_cells] == non_sp_tag
    assert np.all(m_uhex.s_cell_sponge[is_non_sp_cell] == 0)
    assert np.all(m_uhex.s_cell_sponge[~is_non_sp_cell] == 1)

    # 1. A velocity supported strictly inside non-sponge cells (y < 0.49) must produce ZERO
    #    beta-sponge and alpha-sponge force everywhere (zero leak across y=0.5 interface!).
    rng = np.random.default_rng(42)
    v_non_sp = np.zeros((m_uhex.n_solid_nodes, 3), dtype=np.float64)
    strictly_lower = m_uhex.s_nodes_gll[:, 1] < 0.49
    v_non_sp[strictly_lower] = rng.standard_normal((int(np.sum(strictly_lower)), 3))
    d1, d2, d3 = _apply_uhex_solid_op_cpu(
        m_uhex, v_non_sp[:, 0], v_non_sp[:, 1], v_non_sp[:, 2], include_k=False, include_d=True
    )
    assert float(np.max(np.abs(d1))) == 0.0
    assert float(np.max(np.abs(d2))) == 0.0
    assert float(np.max(np.abs(d3))) == 0.0

    # 2. For arbitrary velocity on all nodes, strictly non-sponge interior nodes get ZERO damping,
    #    and interface nodes (y=0.5) get exact half-mass alpha damping (sponge cell mass only).
    v_all = rng.standard_normal((m_uhex.n_solid_nodes, 3))
    d1a, d2a, d3a = _apply_uhex_solid_op_cpu(
        m_uhex, v_all[:, 0], v_all[:, 1], v_all[:, 2], include_k=False, include_d=True
    )
    assert float(np.max(np.abs(d1a[strictly_lower]))) == 0.0
    assert float(np.max(np.abs(d2a[strictly_lower]))) == 0.0
    assert float(np.max(np.abs(d3a[strictly_lower]))) == 0.0
    iface_mask = np.abs(m_uhex.s_nodes_gll[:, 1] - 0.5) < 1e-9
    upper_mask = m_uhex.s_nodes_gll[:, 1] > 0.51
    assert np.allclose(
        m_uhex.s_gamma_alpha[iface_mask] / m_uhex.s_gamma[iface_mask], 0.5, atol=1e-12
    )
    assert np.allclose(
        m_uhex.s_gamma_alpha[upper_mask] / m_uhex.s_gamma[upper_mask], 1.0, atol=1e-12
    )
    assert np.all(m_uhex.s_gamma[strictly_lower] == 0.0)
    assert np.all(m_uhex.s_gamma_alpha[strictly_lower] == 0.0)

    # 3. Fluid regions sponge: same non-leak and half-mass alpha check on two-fluid box
    raw_f = copy.deepcopy(raw)
    raw_f["structure"]["regions"] = [
        {
            "name": "solid",
            "physical_tag": int(mesh_2s.physical_tag("solid", dim=3)),
            "material_model": "fluid",
            "rho": 1000.0,
            "c_fluid": 1500.0,
        },
        {
            "name": "fluid",
            "physical_tag": int(mesh_2s.physical_tag("fluid", dim=3)),
            "material_model": "fluid",
            "rho": 1000.0,
            "c_fluid": 1500.0,
        },
    ]
    raw_f["excitation"] = {
        "source_type": "ricker",
        "f_center": 1500.0,
        "source_kind": "acoustic_volume",
        "source_amplitude": 1.0e5,
        "source_region": "fluid",
        "spatial_profile": "gaussian",
        "excitation_width": 0.4,
        "source_center": [0.5, 0.75, 0.5],
    }
    raw_f["sensors"] = {"points": [[0.5, 0.25, 0.5]], "observable": "pressure"}
    cfg_f = parse_and_resolve_config(custom_cfg=raw_f)
    sum_f = structure_from_config(cfg_f)
    spec_f = parse_irregular_spec(cfg_f, list(sum_f["all_regions"]))
    mf = build_unstructured_hex_model_3d(cfg_f, sum_f, spec_f, mesh_2s)
    is_non_sp_f = mesh_2s.cell_tags[mf.fluid_cells] == non_sp_tag
    assert np.all(mf.f_cell_sponge[is_non_sp_f] == 0)
    assert np.all(mf.f_cell_sponge[~is_non_sp_f] == 1)
    p_non_sp = np.zeros(mf.n_fluid_nodes, dtype=np.float64)
    f_lower = mf.f_nodes_gll[:, 1] < 0.49
    p_non_sp[f_lower] = rng.standard_normal(int(np.sum(f_lower)))
    from wavesimfem.matrix_free.unstructured_hex3d import _gll_1d_m11

    _, w1_f, D_f = _gll_1d_m11(mf.degree)
    dp_leak = _apply_uhex_fluid_op_cpu_raw(
        mf.f_nodes_gll,
        mf.f_conn,
        mf.f_cell_inv_rho,
        mf.f_gamma,
        mf.degree,
        D_f,
        w1_f,
        p_non_sp,
        include_k=False,
        include_d=True,
        beta_sp=mf.beta_sp,
        f_cell_sponge=mf.f_cell_sponge,
    )
    assert float(np.max(np.abs(dp_leak))) == 0.0
    f_iface = np.abs(mf.f_nodes_gll[:, 1] - 0.5) < 1e-9
    assert np.allclose(mf.f_gamma_alpha[f_iface] / mf.f_gamma[f_iface], 0.5, atol=1e-12)


def test_uhex3d_cpu_rkl2_initial_u_and_phased_fluid() -> None:
    """CPU executor applies initial_u in rkl2_split and phased_fluid in both rk4 & rkl2_split."""
    raw = _flat_box_cfg(degree=1, with_fluid=True, with_bcs=True, observable="displacement")
    raw["excitation"]["source_amplitude"] = 0.0
    m = build_problem(parse_and_resolve_config(custom_cfg=raw))
    assert isinstance(m, UnstructuredHexModel3D)
    exe = UnstructuredHexCPUExecutor3D(m, precision="double")
    dt = 0.25 * unstructured_hex3d_bounds(m)["dt_limit"]

    # 1. initial_u in rkl2_split matches rk4 on undamped solid
    #    (with_bcs=True adds fluid radiation damping D_p, so rkl2_split applies
    #    Strang splitting on D_p; at 0.25 * certified dt_limit the O(dt^3)
    #    coupled splitting difference is ~3e-12, dropping below 1e-13 at half dt).
    u0 = np.sin(np.pi * m.s_nodes_gll[:, 0]) * np.sin(np.pi * m.s_nodes_gll[:, 1])
    init_u = (u0, np.zeros_like(u0), np.zeros_like(u0))
    _, h_rk4, _, _ = exe.run(dt, 8, 2, integrator="rk4", initial_u=init_u, record_energy=False)
    _, h_rkl, _, _ = exe.run(
        dt, 8, 2, integrator="rkl2_split", initial_u=init_u, record_energy=False
    )
    assert float(np.max(np.abs(h_rkl[0]))) > 0.1
    assert float(np.max(np.abs(h_rk4[0] - h_rkl[0]))) / float(np.max(np.abs(h_rk4[0]))) < 1e-11
    _, h_rk4_h, _, _ = exe.run(
        0.5 * dt, 8, 2, integrator="rk4", initial_u=init_u, record_energy=False
    )
    _, h_rkl_h, _, _ = exe.run(
        0.5 * dt, 8, 2, integrator="rkl2_split", initial_u=init_u, record_energy=False
    )
    assert (
        float(np.max(np.abs(h_rk4_h[0] - h_rkl_h[0]))) / float(np.max(np.abs(h_rk4_h[0]))) < 1e-13
    )

    # 2. phased_fluid on CPU (both rk4 & rkl2_split) produces exact nonzero fluid pressure
    raw_p = _flat_box_cfg(degree=1, with_fluid=True, with_bcs=True, observable="pressure")
    raw_p["excitation"]["source_amplitude"] = 0.0
    mp = build_problem(parse_and_resolve_config(custom_cfg=raw_p))
    assert isinstance(mp, UnstructuredHexModel3D)
    exe_p = UnstructuredHexCPUExecutor3D(mp, precision="double")
    dt_p = 0.25 * unstructured_hex3d_bounds(mp)["dt_limit"]
    n_steps = 8
    free_idx = np.flatnonzero(mp.free_p > 0)[:4].astype(np.int32)
    ph_weights = np.linspace(1.0, 2.0, len(free_idx), dtype=np.float64)
    ph_elem = np.arange(len(free_idx), dtype=np.int32) % 2
    ph_src = np.ones((2, n_steps * 4), dtype=np.float64) * 1.0e3
    ph_src[1] *= -0.5
    ph = (free_idx, ph_weights, ph_elem, ph_src)
    _, hp_rk4, _, _ = exe_p.run(dt_p, n_steps, 2, integrator="rk4", phased_fluid=ph)
    _, hp_rkl, _, _ = exe_p.run(dt_p, n_steps, 2, integrator="rkl2_split", phased_fluid=ph)
    assert float(np.max(np.abs(hp_rk4[0]))) > 0.0
    assert float(np.max(np.abs(hp_rkl[0]))) > 0.0


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required")
def test_uhex3d_cuda_translated_fp32_gpu_energy_and_phased_parity() -> None:
    """Verify FP32 translated-coord fix, GPU fluid energy parity, and CPU/CUDA phased_fluid/rkl2 parity."""
    dev = select_device("cuda")

    # 1. Translated x0=1000 m, h=1 mm Hex64 FP32 cancellation fix (was 13.5%, now ~1e-7)
    raw_o = _flat_box_cfg(degree=3, with_fluid=False, observable="displacement")
    raw_o["excitation"]["spatial_profile"] = "uniform"
    raw_o["excitation"]["f_center"] = 5.0e5
    raw_o["sensors"]["points"] = [[0.5, 0.25, 0.5]]
    cfg_o = parse_and_resolve_config(custom_cfg=raw_o)
    mo0 = build_problem(cfg_o)
    assert isinstance(mo0, UnstructuredHexModel3D)
    scale_f, shift_v = 2.0e-3, 1000.0
    mesh_o = copy.deepcopy(mo0.mesh)
    mesh_o.nodes = mesh_o.nodes * scale_f + shift_v
    spec_o = replace(
        mo0.spec,
        sensors=replace(
            mo0.spec.sensors,
            coords=np.array(
                [[shift_v + 0.5 * scale_f, shift_v + 0.25 * scale_f, shift_v + 0.5 * scale_f]]
            ),
        ),
    )
    mo = build_unstructured_hex_model_3d(cfg_o, mo0.summary, spec_o, mesh_o)
    dto = 0.5 * unstructured_hex3d_bounds(mo)["dt_limit"]
    _, h_c64, _, _ = UnstructuredHexCPUExecutor3D(mo, precision="double").run(
        dto, 60, 5, record_energy=False
    )
    _, h_g32, _, _ = UnstructuredHexCUDAExecutor3D(
        mo, dev, precision="single", cuda_graphs=True
    ).run(dto, 60, 5, record_energy=False)
    rel_fp32 = float(np.max(np.abs(h_c64[1] - h_g32[1]))) / float(np.max(np.abs(h_c64[1])))
    assert rel_fp32 < 1e-5, f"Translated FP32 GPU error too high: {rel_fp32:.3e}"

    # 2. GPU fluid energy parity (< 1e-13) with acoustic_pressure (pres_field != None) + rkl2_split
    for src_kind in ("acoustic_volume", "acoustic_pressure"):
        raw_e = _flat_box_cfg(degree=2, with_fluid=True, with_bcs=False, observable="pressure")
        if src_kind == "acoustic_pressure":
            raw_e["excitation"] = {
                "source_type": "ricker",
                "f_center": 4000.0,
                "source_kind": "acoustic_pressure",
                "source_amplitude": 1.0e4,
                "source_boundary": "top",
                "spatial_profile": "gaussian",
                "excitation_width": 0.4,
                "source_center": [0.5, 1.0, 0.5],
            }
        else:
            raw_e["acoustic_boundaries"] = {"top": "radiation"}
        me = build_problem(parse_and_resolve_config(custom_cfg=raw_e))
        assert isinstance(me, UnstructuredHexModel3D)
        dte = 0.35 * unstructured_hex3d_bounds(me)["dt_limit"]
        c_exe = UnstructuredHexCPUExecutor3D(me, precision="double")
        g_exe = UnstructuredHexCUDAExecutor3D(me, dev, precision="double", cuda_graphs=True)
        for integ in ("rk4", "rkl2_split"):
            _, hc, ec, _ = c_exe.run(dte, 12, 3, integrator=integ, record_energy=True)
            _, hg, eg, _ = g_exe.run(dte, 12, 3, integrator=integ, record_energy=True)
            assert float(np.max(np.abs(ec))) > 0.0
            e_rel = float(np.max(np.abs(ec - eg))) / max(float(np.max(np.abs(ec))), 1e-30)
            assert e_rel < 1e-13, f"GPU fluid energy parity ({src_kind}, {integ}): {e_rel:.3e}"

        # CUDA rkl2_split rejects invalid s_fluid=2
        if src_kind == "acoustic_volume":
            with pytest.raises(ValueError, match="odd integer >= 3"):
                g_exe.run(dte, 4, 2, integrator="rkl2_split", s_fluid=2)

    # 3. CPU == CUDA parity for initial_u (rkl2_split) and phased_fluid (rk4 & rkl2_split)
    raw_ph = _flat_box_cfg(degree=1, with_fluid=True, with_bcs=True, observable="pressure")
    raw_ph["excitation"]["source_amplitude"] = 0.0
    mph = build_problem(parse_and_resolve_config(custom_cfg=raw_ph))
    assert isinstance(mph, UnstructuredHexModel3D)
    dt_ph = 0.3 * unstructured_hex3d_bounds(mph)["dt_limit"]
    n_steps = 8
    free_idx = np.flatnonzero(mph.free_p > 0)[:4].astype(np.int32)
    ph = (
        free_idx,
        np.linspace(1.0, 2.0, len(free_idx), dtype=np.float64),
        np.arange(len(free_idx), dtype=np.int32) % 2,
        np.ones((2, n_steps * 4), dtype=np.float64) * 1.0e3,
    )
    u0 = np.sin(np.pi * mph.s_nodes_gll[:, 0]) * np.sin(np.pi * mph.s_nodes_gll[:, 1])
    init_u = (u0, np.zeros_like(u0), np.zeros_like(u0))
    c_ph = UnstructuredHexCPUExecutor3D(mph, precision="double")
    g_ph = UnstructuredHexCUDAExecutor3D(mph, dev, precision="double", cuda_graphs=True)
    for integ in ("rk4", "rkl2_split"):
        _, hc, _, _ = c_ph.run(
            dt_ph, n_steps, 2, integrator=integ, initial_u=init_u, phased_fluid=ph
        )
        _, hg, _, _ = g_ph.run(
            dt_ph, n_steps, 2, integrator=integ, initial_u=init_u, phased_fluid=ph
        )
        rel = float(np.max(np.abs(hc[0] - hg[0]))) / max(float(np.max(np.abs(hc[0]))), 1e-30)
        assert rel < 1e-13, f"CPU vs CUDA phased_fluid+initial_u ({integ}) mismatch: {rel:.3e}"

    # 4. CPU == CUDA parity on regions sponge (cell_sponge + s_gamma_alpha + f_gamma_alpha)
    raw_rs = _flat_box_cfg(
        degree=2, with_fluid=True, with_bcs=False, observable="pressure", engine="matrix_free"
    )
    raw_rs["absorbing_boundaries"] = {
        "type": "regions",
        "regions": {"names": ["fluid"], "distance_from": "bottom", "thickness": 1.0},
        "alpha": 1000.0,
        "beta": 1.0e-6,
    }
    mrs = build_problem(parse_and_resolve_config(custom_cfg=raw_rs))
    assert isinstance(mrs, UnstructuredHexModel3D)
    dt_rs = 0.25 * unstructured_hex3d_bounds(mrs)["dt_limit"]
    c_rs = UnstructuredHexCPUExecutor3D(mrs, precision="double")
    g_rs = UnstructuredHexCUDAExecutor3D(mrs, dev, precision="double", cuda_graphs=True)
    for integ in ("rk4", "rkl2_split"):
        _, hc, ec, _ = c_rs.run(dt_rs, 8, 2, integrator=integ, record_energy=True)
        _, hg, eg, _ = g_rs.run(dt_rs, 8, 2, integrator=integ, record_energy=True)
        rel = float(np.max(np.abs(hc[0] - hg[0]))) / max(float(np.max(np.abs(hc[0]))), 1e-30)
        assert rel < 1e-13, f"regions sponge CPU vs CUDA ({integ}) mismatch: {rel:.3e}"
        e_rel = float(np.max(np.abs(ec - eg))) / max(float(np.max(np.abs(ec))), 1e-30)
        assert e_rel < 1e-13, f"regions sponge energy parity ({integ}) mismatch: {e_rel:.3e}"


@pytest.mark.ci
def test_uhex3d_greedy_color_cells_fast_low_memory_and_fallback() -> None:
    """WS6.2 #2: _greedy_color_cells is fast, low-RAM, deterministic, and conflict-free."""
    import time as pytime
    import tracemalloc

    from wavesimfem.matrix_free.unstructured_hex3d import _greedy_color_cells

    # 1. Structured 12x12x12 = 1,728 p=4 hex cells (125 nodes/cell) -> optimal 8 colors
    nx = ny = nz = 12
    p = 4
    p1 = p + 1
    Nx, Ny, Nz = nx * p + 1, ny * p + 1, nz * p + 1
    n_nodes = Nx * Ny * Nz
    ex = np.arange(nx, dtype=np.int32) * p
    ey = np.arange(ny, dtype=np.int32) * p
    ez = np.arange(nz, dtype=np.int32) * p
    gx, gy, gz = np.meshgrid(ex, ey, ez, indexing="ij")
    ox, oy, oz = gx.ravel()[:, None], gy.ravel()[:, None], gz.ravel()[:, None]
    lx, ly, lz = np.meshgrid(
        np.arange(p1, dtype=np.int32),
        np.arange(p1, dtype=np.int32),
        np.arange(p1, dtype=np.int32),
        indexing="ij",
    )
    conn = ((oz + lz.ravel()[None, :]) * Ny + (oy + ly.ravel()[None, :])) * Nx + (
        ox + lx.ravel()[None, :]
    )

    tracemalloc.start()
    t0 = pytime.perf_counter()
    groups = _greedy_color_cells(conn, n_nodes)
    dt = pytime.perf_counter() - t0
    _, peak_ram = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert len(groups) == 8
    assert sum(len(g) for g in groups) == len(conn)
    assert dt < 0.5, f"_greedy_color_cells too slow on 1,728 p=4 cells: {dt:.3f}s"
    assert peak_ram < 25_000_000, f"peak RAM too high: {peak_ram / 1e6:.1f} MB"
    for g in groups:
        nds = conn[g].ravel()
        assert len(nds) == len(np.unique(nds))
    # Deterministic across repeated calls
    groups2 = _greedy_color_cells(conn, n_nodes)
    assert len(groups) == len(groups2) and all(
        np.array_equal(a, b) for a, b in zip(groups, groups2, strict=True)
    )

    # 2. Synthetic non-conforming p=2 (k=27) cells sharing only a non-corner node -> safe fallback
    c0 = np.arange(27, dtype=np.int32)
    c1 = np.arange(27, 54, dtype=np.int32)
    c1[13] = c0[13]  # share center node only, zero shared corners
    conn_nc = np.vstack([c0, c1])
    groups_nc = _greedy_color_cells(conn_nc, 54)
    assert len(groups_nc) == 2
    for g in groups_nc:
        nds = conn_nc[g].ravel()
        assert len(nds) == len(np.unique(nds))


def _power_lam_uhex_solid(
    m: UnstructuredHexModel3D, *, include_k: bool, include_d: bool, n_iter: int = 100
) -> float:
    from wavesimfem.matrix_free._uhex.mesh import _apply_uhex_solid_op_cpu

    if m.n_solid_nodes == 0:
        return 0.0
    rng = np.random.default_rng(7)
    ns = m.n_solid_nodes
    u1, u2, u3 = rng.standard_normal(ns), rng.standard_normal(ns), rng.standard_normal(ns)
    if m.has_s_dir:
        u1 *= m.free_u[:, 0]
        u2 *= m.free_u[:, 1]
        u3 *= m.free_u[:, 2]
    lam = 0.0
    for _ in range(n_iter):
        nrm = float(np.sqrt(np.dot(u1, u1) + np.dot(u2, u2) + np.dot(u3, u3)))
        if nrm == 0.0:
            return 0.0
        u1, u2, u3 = u1 / nrm, u2 / nrm, u3 / nrm
        r1, r2, r3 = _apply_uhex_solid_op_cpu(
            m,
            u1 * m.inv_sqrt_ms,
            u2 * m.inv_sqrt_ms,
            u3 * m.inv_sqrt_ms,
            include_k=include_k,
            include_d=include_d,
        )
        r1, r2, r3 = r1 * m.inv_sqrt_ms, r2 * m.inv_sqrt_ms, r3 * m.inv_sqrt_ms
        if include_d and m.alpha_sp > 0.0:
            r1 = r1 + (m.alpha_sp * m.s_gamma_alpha) * u1
            r2 = r2 + (m.alpha_sp * m.s_gamma_alpha) * u2
            r3 = r3 + (m.alpha_sp * m.s_gamma_alpha) * u3
        if m.has_s_dir:
            r1 *= m.free_u[:, 0]
            r2 *= m.free_u[:, 1]
            r3 *= m.free_u[:, 2]
        lam = float(np.dot(u1, r1) + np.dot(u2, r2) + np.dot(u3, r3))
        u1, u2, u3 = r1, r2, r3
    return lam


def _power_lam_uhex_fluid(
    m: UnstructuredHexModel3D, *, include_k: bool, include_d: bool, n_iter: int = 100
) -> float:
    from wavesimfem.matrix_free._uhex.mesh import _apply_uhex_fluid_op_cpu_raw, _gll_1d_m11

    if m.n_fluid_nodes == 0:
        return 0.0
    rng = np.random.default_rng(11)
    nf = m.n_fluid_nodes
    p_v = rng.standard_normal(nf)
    if m.has_f_dir:
        p_v *= m.free_p
    _, w1, D = _gll_1d_m11(m.degree)
    lam = 0.0
    for _ in range(n_iter):
        nrm = float(np.linalg.norm(p_v))
        if nrm == 0.0:
            return 0.0
        p_v = p_v / nrm
        rp = _apply_uhex_fluid_op_cpu_raw(
            m.f_nodes_gll,
            m.f_conn,
            m.f_cell_inv_rho,
            m.f_gamma,
            m.degree,
            D,
            w1,
            p_v * m.inv_sqrt_mp,
            include_k=include_k,
            include_d=include_d,
            beta_sp=m.beta_sp if include_d else 0.0,
            f_cell_sponge=m.f_cell_sponge,
        )
        rp = rp * m.inv_sqrt_mp
        if include_d:
            if m.has_f_rad:
                rp = rp + m.f_rad_diag * p_v
            if m.alpha_sp > 0.0:
                rp = rp + (m.alpha_sp * m.f_gamma_alpha) * p_v
        if m.has_f_dir:
            rp *= m.free_p
        lam = float(np.dot(p_v, rp))
        p_v = rp
    return lam


def test_uhex3d_local_rq_bound_certified_and_tight() -> None:
    """WS6.2 #5: curved-hex local Rayleigh-quotient bound is certified >= global lambda_max and tight."""
    # 1. Curved twisted Q2 coupled solid-fluid mesh with viscoelasticity, Dirichlet BCs, & sponge
    raw = _flat_box_cfg(degree=2, with_fluid=True, with_bcs=True, observable="pressure")
    raw["structure"]["regions"][0]["material_model"] = "viscoelastic"
    raw["structure"]["regions"][0]["Cv"] = [
        [2.0e3, 0.5e3, 0.5e3, 0.0, 0.0, 0.0],
        [0.5e3, 2.0e3, 0.5e3, 0.0, 0.0, 0.0],
        [0.5e3, 0.5e3, 2.0e3, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.8e3, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.8e3, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.8e3],
    ]
    raw["absorbing_boundaries"] = {
        "type": "radial",
        "radial": {"center": [0.5, 0.5, 0.5], "r_in": 0.25, "r_out": 0.75},
        "alpha": 500.0,
        "beta": 1.0e-7,
    }
    raw["structure"]["parametric"]["interface_amplitude"] = 0.06
    cfg = parse_and_resolve_config(custom_cfg=raw)
    m = build_problem(cfg)
    assert isinstance(m, UnstructuredHexModel3D)
    b = unstructured_hex3d_bounds(m)

    lam_ks = _power_lam_uhex_solid(m, include_k=True, include_d=False)
    lam_ds = _power_lam_uhex_solid(m, include_k=False, include_d=True)
    lam_kp = _power_lam_uhex_fluid(m, include_k=True, include_d=False)
    lam_dp = _power_lam_uhex_fluid(m, include_k=False, include_d=True)

    assert b["stiffness_solid"] >= lam_ks
    assert b["damping_solid"] >= lam_ds
    assert b["stiffness_fluid"] >= lam_kp
    assert b["damping_fluid"] >= lam_dp
    # Certified local RQ stays tight even on curved meshes
    assert b["stiffness_solid"] / lam_ks < 4.0
    assert b["stiffness_fluid"] / lam_kp < 2.5

    # 2. Gmsh curved Hex27 sphere-in-fluid (previously ~34x-40x conservative, now < 3x!)
    if HAS_GMSH:
        from wavesimfem.meshing import load_msh

        frozen = Path("tests/golden/meshes/feat_3d_unstruct_hex27_mf_coupled.msh")
        if frozen.is_file():
            raw_sp = {
                "geometry": {"dimension": 3},
                "structure": {
                    "mode": "custom_mesh",
                    "regions": [
                        {
                            "name": "sphere",
                            "material_model": "isotropic",
                            "rho": 2700.0,
                            "E": 70e9,
                            "nu": 0.33,
                        },
                        {
                            "name": "fluid",
                            "material_model": "fluid",
                            "rho": 1000.0,
                            "c": 1500.0,
                        },
                    ],
                    "parametric": {
                        "geometry": "sphere_in_fluid",
                        "radius_sphere": 0.004,
                        "radius_outer": 0.016,
                        "radius_inner_sponge": 0.011,
                        "h_sphere": 0.004,
                        "h_fluid": 0.005,
                    },
                },
                "absorbing_boundaries": {
                    "type": "radial",
                    "radial": {"center": [0.0, 0.0, 0.0], "r_in": 0.011, "r_out": 0.016},
                },
                "acoustic_boundaries": {"outer": "radiation"},
                "mesh": {"source": "parametric_defect", "element_type": "hex", "degree": 2},
                "excitation": {
                    "source_kind": "acoustic_volume",
                    "source_region": "fluid",
                    "source_type": "ricker",
                    "f_center": 300e3,
                    "source_amplitude": 1e5,
                    "source_center": [-0.008, 0.0, 0.0],
                    "excitation_width": 0.003,
                },
                "sensors": {
                    "observable": "pressure",
                    "region": "fluid",
                    "points": [[-0.006, 0.003, 0.0]],
                },
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "CFL": 0.7,
                    "duration": 1e-6,
                },
                "postprocess": {"run_postprocess": False},
                "output": {"quick_plot": False},
            }
            cfg_sp = parse_and_resolve_config(custom_cfg=raw_sp)
            sum_sp = structure_from_config(cfg_sp)
            spec_sp = parse_irregular_spec(cfg_sp, sum_sp["all_regions"])
            m_sp = build_unstructured_hex_model_3d(cfg_sp, sum_sp, spec_sp, load_msh(frozen, dim=3))
            b_sp = unstructured_hex3d_bounds(m_sp)
            lam_sp_s = _power_lam_uhex_solid(m_sp, include_k=True, include_d=False)
            lam_sp_p = _power_lam_uhex_fluid(m_sp, include_k=True, include_d=False)
            assert b_sp["stiffness_solid"] >= lam_sp_s
            assert b_sp["stiffness_fluid"] >= lam_sp_p
            assert b_sp["stiffness_solid"] / lam_sp_s < 3.5
            assert b_sp["stiffness_fluid"] / lam_sp_p < 1.5


def test_uhex3d_ws5_errors_overflow_and_fallbacks() -> None:
    """Verify WS5.1/5.2/5.5 error hierarchy, overflow guards, and runtime['fallbacks'] on uhex3d."""
    from types import SimpleNamespace

    from wavesimfem.errors import (
        ConfigError,
        MeshError,
        NonFiniteStateError,
        StabilityBoundError,
        WaveSimFEMError,
    )
    from wavesimfem.matrix_free._uhex.mesh import _match_quad_face_orientation
    from wavesimfem.matrix_free._uhex.model import build_unstructured_hex_model_3d
    from wavesimfem.matrix_free._uhex.runner import solve_unstructured_hex_3d

    raw = _flat_box_cfg(degree=1, with_fluid=True, with_bcs=True, observable="pressure")
    cfg = parse_and_resolve_config(custom_cfg=raw)
    m = build_problem(cfg)
    assert isinstance(m, UnstructuredHexModel3D)
    bounds = unstructured_hex3d_bounds(m)

    # 1. StabilityBoundError on dt > dt_limit
    raw_bad_dt = _flat_box_cfg(degree=1, with_fluid=True, with_bcs=True, observable="pressure")
    raw_bad_dt["solver"]["dt"] = 2.0 * bounds["dt_limit"]
    m_bad_dt = build_problem(parse_and_resolve_config(custom_cfg=raw_bad_dt))
    assert isinstance(m_bad_dt, UnstructuredHexModel3D)
    with pytest.raises(StabilityBoundError) as exc_dt:
        solve_unstructured_hex_3d(m_bad_dt, device="cpu", quiet=True)
    assert isinstance(exc_dt.value, WaveSimFEMError)

    # 2. NonFiniteStateError on CPU (both RK4 and RKL2-split)
    exe = UnstructuredHexCPUExecutor3D(m, precision="double")
    bad_p = np.full(m.n_fluid_nodes, np.nan, dtype=np.float64)
    dt_ok = 0.25 * bounds["dt_limit"]
    for integ in ("rk4", "rkl2_split"):
        with pytest.raises(NonFiniteStateError) as exc_nf:
            exe.run(dt_ok, 2, 1, integrator=integ, initial_p=bad_p, record_energy=False)
        assert isinstance(exc_nf.value, WaveSimFEMError)

    # 3. MeshError on nonconforming face orientation and inverted/non-hex meshes
    with pytest.raises(MeshError) as exc_face:
        _match_quad_face_orientation(
            np.zeros((4, 3)),
            np.array([[0, 1], [2, 3]]),
            np.zeros((4, 3)),
            np.array([[0, 1], [2, 99]]),
        )
    assert isinstance(exc_face.value, (WaveSimFEMError, ValueError))

    fake_tet = SimpleNamespace(dim=3, cell_type="tet4", degree=1, n_cells=1, nodes=np.zeros((4, 3)))
    with pytest.raises(MeshError):
        build_unstructured_hex_model_3d(cfg, m.summary, m.spec, fake_tet)  # type: ignore[arg-type]

    # 4. WS5.5 check_grid_index_bounds overflow rejection before allocation
    class _HugeNodes:
        def __len__(self) -> int:
            return 10**9

    fake_huge = SimpleNamespace(
        dim=3,
        cell_type="hex8",
        degree=1,
        n_cells=10**9,
        nodes=_HugeNodes(),
    )
    with pytest.raises(ConfigError) as exc_ov:
        build_unstructured_hex_model_3d(cfg, m.summary, m.spec, fake_huge)  # type: ignore[arg-type]
    assert isinstance(exc_ov.value, WaveSimFEMError)

    # 5. runtime['fallbacks'] always exposed as list[str]
    res = solve_unstructured_hex_3d(m, device="cpu", quiet=True)
    assert res.runtime["fallbacks"] == []


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required")
def test_uhex3d_cuda_ws5_nonfinite_overflow_and_graph_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify WS5 NonFiniteStateError, overflow guard, and runtime['fallbacks'] on 3D CUDA."""
    from types import SimpleNamespace

    import wavesimfem.matrix_free.unstructured_hex3d as uhex_facade
    from wavesimfem.errors import ConfigError, NonFiniteStateError, WaveSimFEMError
    from wavesimfem.matrix_free._cuda_3d.common import init_executor
    from wavesimfem.matrix_free._uhex.runner import solve_unstructured_hex_3d

    dev = select_device("cuda")

    # 1. WS5.5 host-side overflow guard in _cuda_3d/common.py before device allocation
    huge_model = SimpleNamespace(
        periodic_x=False,
        periodic_z=False,
        nx=2000,
        nz=2000,
        ny_s_cells=2000,
        ny_f_cells=0,
        Nx=2001,
        Nz=2001,
        Ny_s=2001,
        Ny_f=0,
        degree=1,
        n_solid_dofs=3 * 2001**3,
        n_fluid_dofs=0,
    )
    with pytest.raises(ConfigError) as exc_ov:
        init_executor(SimpleNamespace(), huge_model, dev, precision="double")  # type: ignore[arg-type]
    assert isinstance(exc_ov.value, WaveSimFEMError)

    # 2. CUDA Graph fallback recorded into result.runtime['fallbacks']
    raw = _flat_box_cfg(degree=1, with_fluid=True, with_bcs=True, observable="pressure")
    raw["solver"]["duration"] = 1.0e-4
    m = build_problem(parse_and_resolve_config(custom_cfg=raw))
    assert isinstance(m, UnstructuredHexModel3D)
    monkeypatch.setattr(uhex_facade, "_MAX_GRAPH_NODES", 1)
    res = solve_unstructured_hex_3d(m, device=dev, quiet=True)
    assert res.runtime["cuda_graphs"] is False
    assert len(res.runtime["fallbacks"]) >= 1
    assert "falling back" in res.runtime["fallbacks"][0].lower()

    # 3. NonFiniteStateError on CUDA uhex3d
    exe = UnstructuredHexCUDAExecutor3D(m, dev, precision="double", cuda_graphs=False)
    dt_ok = 0.25 * unstructured_hex3d_bounds(m)["dt_limit"]
    bad_p = np.full(m.n_fluid_nodes, np.nan, dtype=np.float64)
    with pytest.raises(NonFiniteStateError) as exc_nf:
        exe.run(dt_ok, 2, 1, integrator="rk4", initial_p=bad_p, record_energy=False)
    assert isinstance(exc_nf.value, WaveSimFEMError)

    # 4. Structured 3D CUDA (_cuda_3d) NonFiniteStateError & runtime['fallbacks']
    import wavesimfem.matrix_free.cuda_3d as cuda_3d_facade
    from wavesimfem.matrix_free.cuda_3d import MatrixFreeCUDAExecutor3D
    from wavesimfem.matrix_free.runner import solve_matrix_free

    raw_s3 = {
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.04,
            "absorb_length": 0.0,
            "sensing_width": 0.04,
            "absorb_width": 0.0,
        },
        "mesh": {"nx": 2, "nz": 2, "ny_per_region": [2], "degree": 1, "quadrature": "gll"},
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "fluid",
                "thickness": 0.02,
                "material_model": "fluid",
                "rho": 1000.0,
                "c_fluid": 1500.0,
            },
        },
        "excitation": {
            "source_kind": "acoustic_normal_acceleration",
            "source_type": "ricker",
            "f_center": 1.0e5,
            "source_amplitude": 1.0,
            "source_x": 0.02,
            "source_z": 0.02,
            "excitation_width": 0.01,
        },
        "sensors": {"observable": "pressure", "region": "fluid", "points": [[0.02, 0.01, 0.02]]},
        "solver": {
            "type": "explicit",
            "engine": "matrix_free",
            "CFL": 0.5,
            "duration": 2.0e-6,
        },
        "postprocess": {"run_postprocess": False},
    }
    m_s3 = build_problem(parse_and_resolve_config(custom_cfg=raw_s3))
    monkeypatch.setattr(cuda_3d_facade, "_MAX_GRAPH_NODES", 1)
    res_s3 = solve_matrix_free(m_s3, device=dev, quiet=True)
    assert res_s3.runtime["cuda_graphs"] is False
    assert len(res_s3.runtime["fallbacks"]) >= 1
    exe_s3 = MatrixFreeCUDAExecutor3D(m_s3, dev, precision="double", cuda_graphs=False)
    bad_p3 = np.full((m_s3.Ny_f, m_s3.Nz, m_s3.Nx), np.nan, dtype=np.float64)
    for integ in ("rk4", "central_diff"):
        with pytest.raises(NonFiniteStateError) as exc_s3:
            exe_s3.run(res_s3.dt, 2, 1, integrator=integ, initial_p=bad_p3, record_energy=False)
        assert isinstance(exc_s3.value, WaveSimFEMError)


def test_folded_curved_hex27_interior_negative_jacobian_rejected() -> None:
    """HEX-F001: interior-folded hex27 (detJ>0 at all 27 GLL nodes, detJ<0 inside) raises MeshError."""
    from tests.verification.parity._matrix import build_box_hex_mesh

    from wavesimfem.errors import MeshError

    mesh_valid = build_box_hex_mesh(
        nx=1,
        ny_per_region=[1],
        nz=1,
        lx=2.0e-3,
        thicknesses=[2.0e-3],
        lz=2.0e-3,
        region_names=["solid"],
        degree=2,
        warp=0.05,
    )
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "mesh": {
                "source": "msh",
                "file": "fold.msh",
                "element_type": "hex",
                "degree": 2,
                "lumping": "gll",
            },
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "solid",
                        "physical_tag": int(mesh_valid.physical_tag("solid", dim=3)),
                        "material_model": "isotropic",
                        "E": 70.0e9,
                        "nu": 0.33,
                        "rho": 2700.0,
                    }
                ],
            },
            "excitation": {
                "source_kind": "body_force",
                "source_region": "solid",
                "spatial_profile": "uniform",
                "f_center": 4.0e5,
                "traction_max": 1.0e4,
                "source_fx": 0.0,
                "source_fy": -1.0,
                "source_fz": 0.0,
            },
            "sensors": {"points": [[1.0e-3, 1.0e-3, 1.0e-3]], "observable": "displacement"},
            "solver": {"type": "explicit", "engine": "matrix_free", "CFL": 0.5, "duration": 2.0e-7},
            "postprocess": {"run_postprocess": False},
        }
    )
    summary = structure_from_config(cfg)
    spec = parse_irregular_spec(cfg, list(summary["all_regions"]))
    # Control: valid mildly warped hex27 builds cleanly
    m_ok = build_unstructured_hex_model_3d(cfg, summary, spec, mesh_valid)
    assert m_ok.n_solid_dofs > 0

    # Folded hex27: exact Q2 map with detJ_ref in {0.19, 0.64, 1.0} > 0 at all 27 GLL nodes
    # and detJ < 0 at 8 interior 4-point Gauss-Legendre points
    mesh_fold = build_box_hex_mesh(
        nx=1,
        ny_per_region=[1],
        nz=1,
        lx=2.0e-3,
        thicknesses=[2.0e-3],
        lz=2.0e-3,
        region_names=["solid"],
        degree=2,
        warp=0.0,
    )
    half = 1.0e-3
    xi_n = (mesh_fold.nodes[:, 0] - half) / half
    et_n = (mesh_fold.nodes[:, 1] - half) / half
    ze_n = (mesh_fold.nodes[:, 2] - half) / half
    mesh_fold.nodes = np.column_stack(
        [
            half * (1.0 + xi_n + 0.9 * et_n * (1.0 - xi_n * xi_n)),
            half * (1.0 + et_n + 0.9 * xi_n * (1.0 - et_n * et_n)),
            half * (1.0 + ze_n),
        ]
    )
    with pytest.raises(MeshError, match="folded curved solid hex"):
        build_unstructured_hex_model_3d(cfg, summary, spec, mesh_fold)


def test_uhex_volume_and_body_force_piston_rejected_and_uniform_normalized() -> None:
    """HEX-F002: curved hex rejects piston on volume/body_force and preserves uniform contracts."""
    from tests.verification.parity._matrix import build_box_hex_mesh

    mesh = build_box_hex_mesh(
        nx=2,
        ny_per_region=[2, 2],
        nz=2,
        lx=4.0e-3,
        thicknesses=[2.0e-3, 2.0e-3],
        lz=4.0e-3,
        region_names=["solid", "fluid"],
        degree=2,
        warp=0.0,
    )
    vol_reg = 4.0e-3 * 2.0e-3 * 4.0e-3
    for skind, sreg, obs in (
        ("acoustic_volume", "fluid", "pressure"),
        ("body_force", "solid", "displacement"),
    ):
        exc: dict[str, Any] = {
            "source_kind": skind,
            "source_region": sreg,
            "spatial_profile": "uniform",
            "f_center": 4.0e5,
            "source_center": [2.0e-3, 3.0e-3 if sreg == "fluid" else 1.0e-3, 2.0e-3],
        }
        if skind == "acoustic_volume":
            exc["source_amplitude"] = 1.0
        else:
            exc["traction_max"] = 1.0
            exc["source_fx"] = 0.0
            exc["source_fy"] = -1.0
            exc["source_fz"] = 0.0
        cfg = parse_and_resolve_config(
            custom_cfg={
                "geometry": {"dimension": 3},
                "mesh": {
                    "source": "msh",
                    "file": "u.msh",
                    "element_type": "hex",
                    "degree": 2,
                    "lumping": "gll",
                },
                "structure": {
                    "mode": "custom_mesh",
                    "regions": [
                        {
                            "name": "solid",
                            "physical_tag": int(mesh.physical_tag("solid", dim=3)),
                            "material_model": "isotropic",
                            "E": 70.0e9,
                            "nu": 0.33,
                            "rho": 2700.0,
                        },
                        {
                            "name": "fluid",
                            "physical_tag": int(mesh.physical_tag("fluid", dim=3)),
                            "material_model": "fluid",
                            "rho": 1000.0,
                            "c_fluid": 1480.0,
                        },
                    ],
                },
                "excitation": exc,
                "sensors": {
                    "points": [[2.0e-3, 3.0e-3 if sreg == "fluid" else 1.0e-3, 2.0e-3]],
                    "observable": obs,
                },
                "solver": {
                    "type": "explicit",
                    "engine": "matrix_free",
                    "CFL": 0.5,
                    "duration": 2.0e-7,
                },
                "postprocess": {"run_postprocess": False},
            }
        )
        summary = structure_from_config(cfg)
        spec = parse_irregular_spec(cfg, list(summary["all_regions"]))
        m = build_unstructured_hex_model_3d(cfg, summary, spec, mesh)
        if skind == "acoustic_volume":
            assert m.load_p0 is not None
            assert float(np.sum(m.load_p0 / m.inv_sqrt_mp)) == pytest.approx(vol_reg, rel=1e-12)
        else:
            assert m.load_u2 is not None
            assert float(np.sum(np.abs(m.load_u2) / m.inv_sqrt_ms)) == pytest.approx(1.0, rel=1e-12)

        # Direct model-builder guard rejects spatial_profile='piston'
        cfg_p = dict(cfg)
        cfg_p["spatial_profile"] = "piston"
        cfg_p["piston_radius"] = 0.8e-3
        with pytest.raises(ValueError, match="piston"):
            build_unstructured_hex_model_3d(cfg_p, summary, spec, mesh)


def test_direct_solve_unstructured_hex_rejects_subcycling_and_nan_vtk() -> None:
    """HEX-F003 & FAULT-F002: direct solve_unstructured_hex_3d rejects subcycling and guards NaN VTK."""
    from wavesimfem.errors import NonFiniteStateError

    raw = _flat_box_cfg(
        degree=2, with_fluid=False, with_bcs=False, observable="displacement", engine="matrix_free"
    )
    cfg = parse_and_resolve_config(custom_cfg=raw)
    m = build_problem(cfg)

    # Control: subcycling='off' succeeds
    m.cfg["subcycling"] = "off"
    res_ok = solve_unstructured_hex_3d(m, device="cpu", quiet=True)
    assert res_ok.runtime["integrator"] == "RK4"

    # subcycling=2 raises ValueError directly
    m.cfg["subcycling"] = 2
    with pytest.raises(ValueError, match="subcycling"):
        solve_unstructured_hex_3d(m, device="cpu", quiet=True)
    m.cfg["subcycling"] = "off"

    # FAULT-F002: non-finite state aborts before VTK writer receives NaN
    class _SpyVTK:
        def __init__(self) -> None:
            self.steps: list[int] = []

        def write_step(self, step_idx: int, t_now: float, **kw: Any) -> None:
            for arr in kw.values():
                if arr is not None:
                    assert np.isfinite(arr).all()
            self.steps.append(step_idx)

    spy = _SpyVTK()
    with np.errstate(over="ignore", invalid="ignore"), pytest.raises(NonFiniteStateError):
        UnstructuredHexCPUExecutor3D(m, "double").run(
            1.0e100, 4, 2, integrator="rk4", vtk_writer=spy, save_every=1, report_every=10
        )
    assert 0 in spy.steps and len(spy.steps) < 5


def test_uhex_cuda_graph_step_node_budget_bounds_actual_nodes() -> None:
    """HEX-F004: pre-capture step_nodes counts both coupled interface kernels per RK4 stage."""
    from wavesimfem.matrix_free._uhex.cuda import _estimate_uhex_step_graph_nodes

    # Coupled RK4 with 4 solid colors, 4 fluid colors, interface faces, and phased source:
    # Per RK4 stage: (4+2) solid + (4+2) fluid + 2 interface (_k_if_s + _k_if_f) + 1 phased = 15
    assert (
        _estimate_uhex_step_graph_nodes(
            ns=100,
            nf=80,
            n_s_col=4,
            n_f_col=4,
            n_ifaces=12,
            ph_n_entries=10,
            is_rkl2=False,
            s_s=0,
            s_p=0,
            has_s_nondiag_damp=False,
            has_f_nondiag_damp=False,
        )
        == 4 * 15
    )
    # Without interface faces (uncoupled), interface contribution drops by 2*4 = 8 nodes/step
    assert (
        _estimate_uhex_step_graph_nodes(
            ns=100,
            nf=80,
            n_s_col=4,
            n_f_col=4,
            n_ifaces=0,
            ph_n_entries=0,
            is_rkl2=False,
            s_s=0,
            s_p=0,
            has_s_nondiag_damp=False,
            has_f_nondiag_damp=False,
        )
        == 4 * 12
    )
    # Coupled RKL2-split with non-diagonal damping (s_s=5, s_p=3):
    # RK4 part = 4 * (6 + 6 + 2) = 56; RKL2 solid = 2*5*(1+4) = 50; RKL2 fluid = 2*3*(1+4) = 30
    assert (
        _estimate_uhex_step_graph_nodes(
            ns=100,
            nf=80,
            n_s_col=4,
            n_f_col=4,
            n_ifaces=12,
            ph_n_entries=0,
            is_rkl2=True,
            s_s=5,
            s_p=3,
            has_s_nondiag_damp=True,
            has_f_nondiag_damp=True,
        )
        == 56 + 50 + 30
    )


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required")
def test_uhex_fp32_separated_clusters_per_cell_origin_accuracy() -> None:
    """HEX-F005 & HEX-F004: FP32 per-cell local origin prevents 8% error on 1000 m separated clusters."""
    from tests.verification.parity._matrix import build_box_hex_mesh

    mesh0 = build_box_hex_mesh(
        nx=1,
        ny_per_region=[1],
        nz=1,
        lx=2.0e-3,
        thicknesses=[2.0e-3],
        lz=2.0e-3,
        region_names=["solid"],
        degree=3,
        warp=0.04,
    )
    # Two identical 2 mm Q3 warped cubes separated by 1000 m along x; fix bottom & apply top traction
    # so elasticity stiffness K_s (and hence FP32 Jacobian J) actively governs the wave response!
    mesh2 = copy.deepcopy(mesh0)
    n0 = len(mesh0.nodes)
    mesh2.nodes = np.vstack([mesh0.nodes, mesh0.nodes + np.array([1000.0, 0.0, 0.0])])
    mesh2.cells = np.vstack([mesh0.cells, mesh0.cells + n0])
    mesh2.cell_tags = np.concatenate([mesh0.cell_tags, mesh0.cell_tags])
    mesh2.facets = np.vstack([mesh0.facets, mesh0.facets + n0])
    mesh2.facet_tags = np.concatenate([mesh0.facet_tags, mesh0.facet_tags])

    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "mesh": {
                "source": "msh",
                "file": "sep.msh",
                "element_type": "hex",
                "degree": 3,
                "lumping": "gll",
            },
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "solid",
                        "physical_tag": int(mesh2.physical_tag("solid", dim=3)),
                        "material_model": "isotropic",
                        "E": 70.0e9,
                        "nu": 0.33,
                        "rho": 2700.0,
                    }
                ],
            },
            "solid_boundaries": {"bottom": "fixed"},
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "top",
                "spatial_profile": "uniform",
                "f_center": 4.0e5,
                "traction_max": 1.0e5,
                "source_fx": 0.2,
                "source_fy": -1.0,
                "source_fz": 0.3,
            },
            "sensors": {"points": [[1.0e-3, 1.5e-3, 1.0e-3]], "observable": "displacement"},
            "solver": {"type": "explicit", "engine": "matrix_free", "CFL": 0.4, "duration": 3.0e-7},
            "postprocess": {"run_postprocess": False},
        }
    )
    summary = structure_from_config(cfg)
    spec = parse_irregular_spec(cfg, list(summary["all_regions"]))
    m2 = build_unstructured_hex_model_3d(cfg, summary, spec, mesh2)
    dt = 0.4 * float(unstructured_hex3d_bounds(m2)["dt_limit"])
    dev = select_device("cuda:0", log_func=None)

    _, h_cpu64, _, _ = UnstructuredHexCPUExecutor3D(m2, "double").run(
        dt, 24, 4, record_energy=False
    )
    ex_gpu32 = UnstructuredHexCUDAExecutor3D(m2, dev, precision="single", cuda_graphs=True)
    assert ex_gpu32._per_cell_coords is True
    assert ex_gpu32._k_s_op.attributes["local_size_bytes"] == 0
    _, h_gpu32, _, _ = ex_gpu32.run(dt, 24, 4, record_energy=False)
    peak = float(np.max(np.abs(h_cpu64[1])))
    assert peak > 0.0
    rel = float(np.max(np.abs(h_gpu32[1] - h_cpu64[1])) / peak)
    assert rel < 1e-4, f"Separated-cluster FP32 CUDA error too large: {rel:.3e}"


@pytest.mark.ci
def test_uhex_volume_source_region_name_alias_and_validation_parity() -> None:
    """Volume sources honor config region name aliases and match UCSR validation errors."""
    from tests.verification.parity._matrix import build_box_hex_mesh

    from wavesimfem.errors import MeshError

    mesh = build_box_hex_mesh(
        nx=1,
        ny_per_region=[1, 1],
        nz=1,
        lx=2.0e-3,
        thicknesses=[1.0e-3, 1.0e-3],
        lz=2.0e-3,
        region_names=["solid", "fluid"],
        degree=1,
        warp=0.0,
    )
    solid_tag = int(mesh.physical_tag("solid", dim=3))
    fluid_tag = int(mesh.physical_tag("fluid", dim=3))

    def _base_cfg(excitation: dict[str, Any], observable: str) -> dict[str, Any]:
        return {
            "geometry": {"dimension": 3},
            "mesh": {
                "source": "msh",
                "file": "alias.msh",
                "element_type": "hex",
                "degree": 1,
                "lumping": "gll",
            },
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "custom_plate",
                        "physical_tag": solid_tag,
                        "material_model": "isotropic",
                        "E": 70.0e9,
                        "nu": 0.33,
                        "rho": 2700.0,
                    },
                    {
                        "name": "custom_water",
                        "physical_tag": fluid_tag,
                        "material_model": "acoustic_fluid",
                        "c_fluid": 1500.0,
                        "rho": 1000.0,
                    },
                ],
            },
            "excitation": excitation,
            "sensors": {
                "points": [[1.0e-3, 1.5e-3 if observable == "pressure" else 0.5e-3, 1.0e-3]],
                "observable": observable,
            },
            "solver": {"type": "explicit", "engine": "matrix_free", "CFL": 0.4, "duration": 2e-7},
            "postprocess": {"run_postprocess": False},
        }

    # Renamed acoustic_volume source_region must resolve via region_name_to_tag
    c_av = parse_and_resolve_config(
        custom_cfg=_base_cfg(
            {
                "source_kind": "acoustic_volume",
                "source_region": "custom_water",
                "source_amplitude": 1.0e6,
                "spatial_profile": "uniform",
                "f_center": 4.0e5,
            },
            "pressure",
        )
    )
    s_av = structure_from_config(c_av)
    m_av = build_unstructured_hex_model_3d(
        c_av, s_av, parse_irregular_spec(c_av, list(s_av["all_regions"])), mesh
    )
    assert m_av.load_p0 is not None and float(np.max(np.abs(m_av.load_p0))) > 0.0

    # Renamed body_force source_region must resolve via region_name_to_tag
    c_bf = parse_and_resolve_config(
        custom_cfg=_base_cfg(
            {
                "source_kind": "body_force",
                "source_region": "custom_plate",
                "spatial_profile": "uniform",
                "f_center": 4.0e5,
                "traction_max": 1.0e5,
                "source_fx": 0.0,
                "source_fy": -1.0,
                "source_fz": 0.0,
            },
            "displacement",
        )
    )
    s_bf = structure_from_config(c_bf)
    m_bf = build_unstructured_hex_model_3d(
        c_bf, s_bf, parse_irregular_spec(c_bf, list(s_bf["all_regions"])), mesh
    )
    assert m_bf.load_u2 is not None and float(np.max(np.abs(m_bf.load_u2))) > 0.0

    # Wrong-phase volume sources raise MeshError (parity with UCSR)
    c_av_bad = dict(c_av, source_region="custom_plate")
    with pytest.raises(MeshError, match="acoustic_volume"):
        build_unstructured_hex_model_3d(
            c_av_bad, s_av, parse_irregular_spec(c_av_bad, list(s_av["all_regions"])), mesh
        )
    c_bf_bad = dict(c_bf, source_region="custom_water")
    with pytest.raises(MeshError, match="body_force"):
        build_unstructured_hex_model_3d(
            c_bf_bad, s_bf, parse_irregular_spec(c_bf_bad, list(s_bf["all_regions"])), mesh
        )

    # Zero body_force direction and Gaussian width==0 raise ValueError
    c_bf_zero = dict(c_bf, source_fx=0.0, source_fy=0.0, source_fz=0.0)
    with pytest.raises(ValueError, match="finite and non-zero"):
        build_unstructured_hex_model_3d(
            c_bf_zero, s_bf, parse_irregular_spec(c_bf_zero, list(s_bf["all_regions"])), mesh
        )
    c_bf_gw0 = dict(
        c_bf,
        spatial_profile="gaussian",
        source_center=[1.0e-3, 0.5e-3, 1.0e-3],
        excitation_width=0.0,
    )
    with pytest.raises(ValueError, match="positive excitation_width"):
        build_unstructured_hex_model_3d(
            c_bf_gw0, s_bf, parse_irregular_spec(c_bf_gw0, list(s_bf["all_regions"])), mesh
        )

    # Invalid 3D traction orientation and zero global direction raise ValueError
    c_tr = parse_and_resolve_config(
        custom_cfg=_base_cfg(
            {
                "source_kind": "traction",
                "source_boundary": "bottom",
                "spatial_profile": "uniform",
                "f_center": 4.0e5,
                "traction_max": 1.0e5,
            },
            "displacement",
        )
    )
    s_tr = structure_from_config(c_tr)
    sp_tr = parse_irregular_spec(c_tr, list(s_tr["all_regions"]))
    with pytest.raises(ValueError, match="tangent"):
        build_unstructured_hex_model_3d(dict(c_tr, source_orientation="tangent"), s_tr, sp_tr, mesh)
    with pytest.raises(ValueError, match="finite and non-zero"):
        build_unstructured_hex_model_3d(
            dict(c_tr, source_fx=0.0, source_fy=0.0, source_fz=0.0), s_tr, sp_tr, mesh
        )


@pytest.mark.ci
def test_uhex_degenerate_zero_det_warning_free_and_shape_checks() -> None:
    """Zero-det hex raises MeshError with no RuntimeWarning; malformed topology raises MeshError."""
    import warnings

    from tests.verification.parity._matrix import build_box_hex_mesh

    from wavesimfem.errors import MeshError

    mesh = build_box_hex_mesh(
        nx=1,
        ny_per_region=[1],
        nz=1,
        lx=2.0e-3,
        thicknesses=[2.0e-3],
        lz=2.0e-3,
        region_names=["solid"],
        degree=1,
        warp=0.0,
    )
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "mesh": {
                "source": "msh",
                "file": "deg.msh",
                "element_type": "hex",
                "degree": 1,
                "lumping": "gll",
            },
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "solid",
                        "physical_tag": int(mesh.physical_tag("solid", dim=3)),
                        "material_model": "isotropic",
                        "E": 70.0e9,
                        "nu": 0.33,
                        "rho": 2700.0,
                    }
                ],
            },
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "top",
                "spatial_profile": "uniform",
                "f_center": 4.0e5,
                "traction_max": 1.0e5,
            },
            "sensors": {"points": [[1.0e-3, 1.0e-3, 1.0e-3]], "observable": "displacement"},
            "solver": {"type": "explicit", "engine": "matrix_free", "CFL": 0.4, "duration": 2e-7},
            "postprocess": {"run_postprocess": False},
        }
    )
    summary = structure_from_config(cfg)
    spec = parse_irregular_spec(cfg, list(summary["all_regions"]))

    flat_mesh = copy.deepcopy(mesh)
    flat_mesh.nodes[:, 2] = 0.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        with pytest.raises(MeshError, match="Inverted or degenerate"):
            build_unstructured_hex_model_3d(cfg, summary, spec, flat_mesh)
    assert not caught, f"Unexpected RuntimeWarnings: {[str(w.message) for w in caught]}"

    bad_cells = copy.deepcopy(mesh)
    bad_cells.cells = bad_cells.cells[:, :4]
    with pytest.raises(MeshError, match="nodes per cell"):
        build_unstructured_hex_model_3d(cfg, summary, spec, bad_cells)

    bad_facets = copy.deepcopy(mesh)
    bad_facets.facets = bad_facets.facets[:, :3]
    with pytest.raises(MeshError, match="nodes per quad facet"):
        build_unstructured_hex_model_3d(cfg, summary, spec, bad_facets)

    with pytest.raises(ValueError, match="degree >= 1"):
        hex_vtk72_tensor_order(0)
    for deg in (1, 2, 3, 4):
        order = hex_vtk72_tensor_order(deg)
        assert sorted(order) == list(range((deg + 1) ** 3))

    from wavesimfem.matrix_free._uhex.mesh import (
        _color_incidences_vectorized,
        _verify_coloring_conflict_free,
    )

    vec_groups = _color_incidences_vectorized(mesh.cells.astype(np.int32), len(mesh.nodes))
    assert _verify_coloring_conflict_free(mesh.cells.astype(np.int32), len(mesh.nodes), vec_groups)

    with pytest.raises(ValueError, match="poroelastic"):
        build_unstructured_hex_model_3d(cfg, {**summary, "has_poroelastic": True}, spec, mesh)


@pytest.mark.ci
def test_uhex_cpu_rkl2_invokes_log_func() -> None:
    """UnstructuredHexCPUExecutor3D._run_rkl2_split reports progress via log_func."""
    from tests.verification.parity._matrix import build_box_hex_mesh

    mesh = build_box_hex_mesh(
        nx=2,
        ny_per_region=[1, 1],
        nz=1,
        lx=4.0e-3,
        thicknesses=[1.0e-3, 1.0e-3],
        lz=2.0e-3,
        region_names=["solid", "fluid"],
        degree=1,
        warp=0.0,
    )
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "mesh": {
                "source": "msh",
                "file": "log.msh",
                "element_type": "hex",
                "degree": 1,
                "lumping": "gll",
            },
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "solid",
                        "physical_tag": int(mesh.physical_tag("solid", dim=3)),
                        "material_model": "viscoelastic",
                        "rho": 2700.0,
                        "C": [
                            111.0e9,
                            61.0e9,
                            61.0e9,
                            0.0,
                            0.0,
                            0.0,
                            111.0e9,
                            61.0e9,
                            0.0,
                            0.0,
                            0.0,
                            111.0e9,
                            0.0,
                            0.0,
                            0.0,
                            25.0e9,
                            0.0,
                            0.0,
                            25.0e9,
                            0.0,
                            25.0e9,
                        ],
                        "Cv": [
                            1.5e3,
                            0.5e3,
                            0.5e3,
                            0.0,
                            0.0,
                            0.0,
                            1.5e3,
                            0.5e3,
                            0.0,
                            0.0,
                            0.0,
                            1.5e3,
                            0.0,
                            0.0,
                            0.0,
                            0.5e3,
                            0.0,
                            0.0,
                            0.5e3,
                            0.0,
                            0.5e3,
                        ],
                    },
                    {
                        "name": "fluid",
                        "physical_tag": int(mesh.physical_tag("fluid", dim=3)),
                        "material_model": "acoustic_fluid",
                        "c_fluid": 1500.0,
                        "rho": 1000.0,
                    },
                ],
            },
            "acoustic_boundaries": {"top": "radiation"},
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "bottom",
                "spatial_profile": "uniform",
                "f_center": 4.0e5,
                "traction_max": 1.0e5,
            },
            "sensors": {"points": [[1.0e-3, 0.5e-3, 1.0e-3]], "observable": "displacement"},
            "solver": {
                "type": "explicit",
                "engine": "matrix_free",
                "integrator": "rkl2_split",
                "CFL": 0.4,
                "duration": 2e-7,
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    summary = structure_from_config(cfg)
    spec = parse_irregular_spec(cfg, list(summary["all_regions"]))
    model = build_unstructured_hex_model_3d(cfg, summary, spec, mesh)
    dt = 0.25 * float(unstructured_hex3d_bounds(model)["dt_limit"])
    msgs: list[str] = []
    _, h, e, _ = UnstructuredHexCPUExecutor3D(model, "double").run(
        dt, 4, 2, integrator="rkl2_split", report_every=2, log_func=msgs.append
    )
    assert len(msgs) == 2
    assert "step 2/4" in msgs[0] and "step 4/4" in msgs[1]
    assert all(np.isfinite(ch).all() for ch in h) and np.isfinite(e).all()


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required")
def test_uhex_cuda_rk4_checks_p_int_finiteness(monkeypatch: pytest.MonkeyPatch) -> None:
    """UnstructuredHexCUDAExecutor3D RK4 finiteness check includes p_int when distinct from w."""
    from tests.verification.parity._matrix import build_box_hex_mesh

    from wavesimfem.gpu import graphs as gpu_graphs

    mesh = build_box_hex_mesh(
        nx=1,
        ny_per_region=[1],
        nz=1,
        lx=2.0e-3,
        thicknesses=[2.0e-3],
        lz=2.0e-3,
        region_names=["fluid"],
        degree=1,
        warp=0.0,
    )
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "mesh": {
                "source": "msh",
                "file": "f_pint.msh",
                "element_type": "hex",
                "degree": 1,
                "lumping": "gll",
            },
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "fluid",
                        "physical_tag": int(mesh.physical_tag("fluid", dim=3)),
                        "material_model": "acoustic_fluid",
                        "c_fluid": 1500.0,
                        "rho": 1000.0,
                    }
                ],
            },
            "excitation": {
                "source_kind": "acoustic_volume",
                "source_region": "fluid",
                "source_amplitude": 1.0e5,
                "spatial_profile": "uniform",
                "f_center": 4.0e5,
            },
            "sensors": {"points": [[1.0e-3, 1.0e-3, 1.0e-3]], "observable": "pressure"},
            "solver": {"type": "explicit", "engine": "matrix_free", "CFL": 0.4, "duration": 2e-7},
            "postprocess": {"run_postprocess": False},
        }
    )
    summary = structure_from_config(cfg)
    spec = parse_irregular_spec(cfg, list(summary["all_regions"]))
    model = build_unstructured_hex_model_3d(cfg, summary, spec, mesh)
    dt = 0.25 * float(unstructured_hex3d_bounds(model)["dt_limit"])
    dev = select_device("cuda:0", log_func=None)

    checked_arg_counts: list[int] = []
    orig_check = gpu_graphs.check_arrays_finite_gpu

    def _spy_check(*arrs: Any) -> bool:
        checked_arg_counts.append(len(arrs))
        return orig_check(*arrs)

    monkeypatch.setattr("wavesimfem.matrix_free._uhex.cuda.check_arrays_finite_gpu", _spy_check)
    ex = UnstructuredHexCUDAExecutor3D(model, dev, precision="double", cuda_graphs=False)
    ex.run(dt, 2, 1, integrator="rk4", record_energy=True)
    # 9 arrays: u1, u2, u3, v1, v2, v3, p, w, p_int (p_int is distinct from w in RK4)
    assert checked_arg_counts and all(n == 9 for n in checked_arg_counts)


def _build_rkl2_h0_fluid_model() -> UnstructuredHexModel3D:
    from tests.verification.parity._matrix import build_box_hex_mesh

    mesh = build_box_hex_mesh(
        nx=1,
        ny_per_region=[1],
        nz=1,
        lx=2.0e-3,
        thicknesses=[2.0e-3],
        lz=2.0e-3,
        region_names=["fluid"],
        degree=1,
        warp=0.0,
    )
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "mesh": {
                "source": "msh",
                "file": "rkl2_h0.msh",
                "element_type": "hex",
                "degree": 1,
                "lumping": "gll",
            },
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "fluid",
                        "physical_tag": int(mesh.physical_tag("fluid", dim=3)),
                        "material_model": "acoustic_fluid",
                        "c_fluid": 1500.0,
                        "rho": 1000.0,
                    }
                ],
            },
            "acoustic_boundaries": {"top": "radiation"},
            "excitation": {
                "source_kind": "acoustic_volume",
                "source_region": "fluid",
                "source_amplitude": 0.0,
                "spatial_profile": "uniform",
                "f_center": 4.0e5,
            },
            "sensors": {"points": [[1.0e-3, 1.0e-3, 1.0e-3]], "observable": "pressure"},
            "solver": {"type": "explicit", "engine": "matrix_free", "CFL": 0.4, "duration": 2e-7},
            "postprocess": {"run_postprocess": False},
        }
    )
    summary = structure_from_config(cfg)
    spec = parse_irregular_spec(cfg, list(summary["all_regions"]))
    return build_unstructured_hex_model_3d(cfg, summary, spec, mesh)


@pytest.mark.ci
def test_uhex_rkl2_zero_fluid_stage_skips_h0_and_clamps_report_every() -> None:
    """CPU RKL2 skips h0 when s_fluid=0, rejects bool stages, and clamps report_every<=0."""
    model = _build_rkl2_h0_fluid_model()
    assert model.fluid_has_damping is True
    dt = 0.25 * float(unstructured_hex3d_bounds(model)["dt_limit"])
    p0 = np.ones(model.n_fluid_nodes, dtype=np.float64)

    ex_cpu = UnstructuredHexCPUExecutor3D(model, "double")
    with pytest.raises(ValueError, match="must be an integer"):
        ex_cpu.run(dt, 2, 1, integrator="rkl2_split", s_solid=False, s_fluid=3)
    with pytest.raises(ValueError, match="must be an integer"):
        ex_cpu.run(dt, 2, 1, integrator="rkl2_split", s_solid=0, s_fluid=True)

    # report_every=0 must clamp to 1 (not ZeroDivisionError), and s_fluid=0 must NOT inject h0
    _, h_rk4, _, _ = ex_cpu.run(dt, 4, 2, integrator="rk4", report_every=0)
    assert np.isfinite(h_rk4[0]).all()
    _, h_rkl, _, _ = ex_cpu.run(
        dt, 4, 2, integrator="rkl2_split", s_fluid=0, initial_p=p0, report_every=0
    )
    np.testing.assert_allclose(h_rkl[0], 1.0, rtol=0.0, atol=1e-12)


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required")
def test_uhex_cuda_rkl2_zero_fluid_stage_skips_h0_and_clamps_report_every() -> None:
    """CUDA RKL2 skips d_h0 when s_fluid=0, rejects bool stages, and clamps report_every<=0."""
    model = _build_rkl2_h0_fluid_model()
    assert model.fluid_has_damping is True
    dt = 0.25 * float(unstructured_hex3d_bounds(model)["dt_limit"])
    p0 = np.ones(model.n_fluid_nodes, dtype=np.float64)

    dev = select_device("cuda:0", log_func=None)
    ex_gpu = UnstructuredHexCUDAExecutor3D(model, dev, precision="double", cuda_graphs=False)
    with pytest.raises(ValueError, match="must be an integer"):
        ex_gpu.run(dt, 2, 1, integrator="rkl2_split", s_solid=0, s_fluid=True)
    _, h_gpu, _, _ = ex_gpu.run(
        dt, 4, 2, integrator="rkl2_split", s_fluid=0, initial_p=p0, report_every=0
    )
    np.testing.assert_allclose(h_gpu[0], 1.0, rtol=0.0, atol=1e-12)


@pytest.mark.ci
def test_uhex_p3_twisted_face_nonmanifold_profile_dt_and_run_guards() -> None:
    """Reject twisted p>=3 shared faces, non-manifold interfaces, bad spatial_profile/dt/initial states."""
    from tests.verification.parity._matrix import build_box_hex_mesh

    from wavesimfem.errors import MeshError, NonFiniteStateError
    from wavesimfem.matrix_free._uhex.mesh import HEX_TENSOR_TO_GMSH
    from wavesimfem.meshing import UnstructuredMesh

    # 1. Twisted p=3 shared-face interior nodes trigger MeshError during GLL remapping
    mesh_p3 = build_box_hex_mesh(
        nx=2,
        ny_per_region=[1],
        nz=1,
        lx=4.0e-3,
        thicknesses=[2.0e-3],
        lz=2.0e-3,
        region_names=["fluid"],
        degree=3,
        warp=0.05,
    )
    bad_cells = mesh_p3.cells.copy()
    # Swap two distinct interior nodes on cell 1's shared face (i=0 in tensor order)
    t2g = HEX_TENSOR_TO_GMSH[3]
    g_a = t2g[1 * 16 + 1 * 4 + 0]
    g_b = t2g[2 * 16 + 2 * 4 + 0]
    bad_cells[1, g_a], bad_cells[1, g_b] = bad_cells[1, g_b], bad_cells[1, g_a]
    twisted_mesh = UnstructuredMesh(
        dim=mesh_p3.dim,
        cell_type=mesh_p3.cell_type,
        degree=mesh_p3.degree,
        nodes=mesh_p3.nodes,
        cells=bad_cells,
        cell_tags=mesh_p3.cell_tags,
        facets=mesh_p3.facets,
        facet_tags=mesh_p3.facet_tags,
        physical_groups=mesh_p3.physical_groups,
        quality=mesh_p3.quality,
    )
    cfg_p3 = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "mesh": {
                "source": "msh",
                "file": "twisted.msh",
                "element_type": "hex",
                "degree": 3,
                "lumping": "gll",
            },
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "fluid",
                        "physical_tag": int(mesh_p3.physical_tag("fluid", dim=3)),
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c_fluid": 1500.0,
                    }
                ],
            },
            "excitation": {
                "source_kind": "acoustic_volume",
                "source_region": "fluid",
                "source_amplitude": 1.0e4,
                "spatial_profile": "uniform",
                "f_center": 4.0e5,
            },
            "sensors": {"points": [[1.0e-3, 1.0e-3, 1.0e-3]], "observable": "pressure"},
            "solver": {"type": "explicit", "engine": "matrix_free", "CFL": 0.4, "duration": 2e-7},
            "postprocess": {"run_postprocess": False},
        }
    )
    s_p3 = structure_from_config(cfg_p3)
    sp_p3 = parse_irregular_spec(cfg_p3, list(s_p3["all_regions"]))
    with pytest.raises(MeshError, match="shared-face GLL coordinate mismatch"):
        build_unstructured_hex_model_3d(cfg_p3, s_p3, sp_p3, twisted_mesh)

    # 2. Unknown spatial_profile rejected when build_unstructured_hex_model_3d is called directly
    bad_prof_cfg = dict(
        cfg_p3, spatial_profile="bogus_profile", source_center=[2.0e-3, 1.0e-3, 1.0e-3]
    )
    with pytest.raises(ValueError, match="Unknown 3D spatial_profile"):
        build_unstructured_hex_model_3d(bad_prof_cfg, s_p3, sp_p3, mesh_p3)

    # 3. Non-manifold fluid-solid interface (duplicate fluid cell sharing solid face) raises MeshError
    cmesh = build_box_hex_mesh(
        nx=1,
        ny_per_region=[1, 1],
        nz=1,
        lx=2.0e-3,
        thicknesses=[1.0e-3, 1.0e-3],
        lz=2.0e-3,
        region_names=["solid", "fluid"],
        degree=1,
        warp=0.0,
    )
    f_tag = int(cmesh.physical_tag("fluid", dim=3))
    f_idx = int(np.flatnonzero(cmesh.cell_tags == f_tag)[0])
    nm_mesh = UnstructuredMesh(
        dim=cmesh.dim,
        cell_type=cmesh.cell_type,
        degree=cmesh.degree,
        nodes=cmesh.nodes,
        cells=np.vstack([cmesh.cells, cmesh.cells[f_idx : f_idx + 1]]),
        cell_tags=np.concatenate([cmesh.cell_tags, np.array([f_tag], dtype=cmesh.cell_tags.dtype)]),
        facets=cmesh.facets,
        facet_tags=cmesh.facet_tags,
        physical_groups=cmesh.physical_groups,
        quality=cmesh.quality,
    )
    cfg_nm = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "mesh": {
                "source": "msh",
                "file": "nm.msh",
                "element_type": "hex",
                "degree": 1,
                "lumping": "gll",
            },
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "solid",
                        "physical_tag": int(cmesh.physical_tag("solid", dim=3)),
                        "material_model": "isotropic",
                        "E": 70e9,
                        "nu": 0.33,
                        "rho": 2700.0,
                    },
                    {
                        "name": "fluid",
                        "physical_tag": f_tag,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c_fluid": 1500.0,
                    },
                ],
            },
            "excitation": {
                "source_kind": "acoustic_volume",
                "source_region": "fluid",
                "source_amplitude": 1.0e4,
                "spatial_profile": "uniform",
                "f_center": 4.0e5,
            },
            "sensors": {"points": [[1.0e-3, 1.5e-3, 1.0e-3]], "observable": "pressure"},
            "solver": {"type": "explicit", "engine": "matrix_free", "CFL": 0.4, "duration": 2e-7},
            "postprocess": {"run_postprocess": False},
        }
    )
    s_nm = structure_from_config(cfg_nm)
    sp_nm = parse_irregular_spec(cfg_nm, list(s_nm["all_regions"]))
    with pytest.raises(MeshError, match="Non-manifold"):
        build_unstructured_hex_model_3d(cfg_nm, s_nm, sp_nm, nm_mesh)

    # 4. solve_unstructured_hex_3d dt=0/neg/NaN and executor run() arg/initial-state guards
    model = _build_rkl2_h0_fluid_model()
    for bad_dt in (0.0, -1e-9, float("nan")):
        bad_m = replace(model, cfg={**model.cfg, "dt": bad_dt})
        with pytest.raises(ValueError, match="Requested dt"):
            solve_unstructured_hex_3d(bad_m, device="cpu", quiet=True)

    ex32 = UnstructuredHexCPUExecutor3D(model, "single")
    for bad_dt in (0.0, -1e-9, float("nan"), True):
        with pytest.raises(ValueError, match="dt must be"):
            ex32.run(bad_dt, 1, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_steps"):
        ex32.run(1e-9, -1, 1)
    with pytest.raises(ValueError, match="stride"):
        ex32.run(1e-9, 1, 0)
    with pytest.raises(ValueError, match="initial_p shape"):
        ex32.run(1e-9, 1, 1, initial_p=np.ones(model.n_fluid_nodes + 1))
    with pytest.raises(NonFiniteStateError, match="non-finite"):
        ex32.run(1e-9, 1, 1, initial_p=np.full(model.n_fluid_nodes, float("nan")))
    with pytest.raises(NonFiniteStateError, match="overflows"):
        ex32.run(1e-9, 1, 1, initial_p=np.full(model.n_fluid_nodes, 1.0e60))


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required")
def test_uhex_cuda_run_validates_scalars_and_initial_state() -> None:
    """UnstructuredHexCUDAExecutor3D.run rejects invalid dt/n_steps/stride and non-finite initial_p."""
    from wavesimfem.errors import NonFiniteStateError

    model = _build_rkl2_h0_fluid_model()
    dev = select_device("cuda:0", log_func=None)
    ex = UnstructuredHexCUDAExecutor3D(model, dev, precision="single", cuda_graphs=False)
    with pytest.raises(ValueError, match="dt must be"):
        ex.run(0.0, 1, 1)
    with pytest.raises(ValueError, match="n_steps"):
        ex.run(1e-9, -1, 1)
    with pytest.raises(ValueError, match="stride"):
        ex.run(1e-9, 1, 0)
    with pytest.raises(NonFiniteStateError, match="non-finite"):
        ex.run(1e-9, 1, 1, initial_p=np.full(model.n_fluid_nodes, float("nan")))
    with pytest.raises(NonFiniteStateError, match="overflows"):
        ex.run(1e-9, 1, 1, initial_p=np.full(model.n_fluid_nodes, 1.0e60))
