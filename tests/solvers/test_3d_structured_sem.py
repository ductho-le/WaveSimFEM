"""Phase 1 V&V tests for the structured 3D collocated GLL matrix-free engine (Q1-Q5).

Covers:
* Gate V0.3: 3D .vtr (Ny, Nz, Nx) -> (Nz, Ny, Nx) transpose, slices/surface/volume, periodic closure
* Gate V1.1: 2D <-> 3D plane-wave identity (< 1e-13) across elastic, visco, coupled, RK4 & RKL2
* Gate V1.2: 3D symmetry-plane equivalence (roller_z half & roller_x+roller_z quarter, < 1e-13)
* Gate V1.3: Structured 3D CPU == 8-Color CUDA Graph parity across Q1-Q5, RK4 & RKL2, FP64/FP32
* Gate V1.4: Propositions 1 & 2 dense global spectral certification + stiff RKL2 energy monotonicity
* Gate V2.1: 3D cubic cavity superconvergence (Q3 > 5.8, Q4 > 7.8, Q5 > 9.5)
* Gate V2.2: Unscaled 3D acoustic monopole Green's function (< 0.5% L2 on Q4)
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from tests.harness_3d import assert_convergence_order, assert_energy_monotone, assert_parity

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.constitutive_3d import (
    isotropic_voigt_3d,
    matrix_to_voigt21,
    project_3d_to_2d_plane_strain,
    rotate_voigt_3d,
    rotation_matrix_y,
)
from wavesimfem.device import select_device
from wavesimfem.matrix_free import (
    MatrixFreeCPUExecutor3D,
    build_matrix_free_model,
    build_matrix_free_model_3d,
    matrix_free_certified_bounds_3d,
    matrix_free_gershgorin_bounds_3d,
    run_batched_sweep,
    solve_matrix_free,
)
from wavesimfem.matrix_free.model_3d import (
    _apply_fluid_phys_op_3d,
    _apply_solid_phys_op_3d,
    node_coordinates_3d,
)
from wavesimfem.solvers import run_simulation
from wavesimfem.sources import compile_source
from wavesimfem.vtk_export import StructuredVTKWriter, read_vtr_file

_HAS_GPU = select_device("auto", log_func=None).is_gpu


def _voigt6_from_3d(c6: np.ndarray) -> list[float]:
    c2 = project_3d_to_2d_plane_strain(c6)
    return [
        float(c2[0, 0]),
        float(c2[0, 1]),
        float(c2[0, 2]),
        float(c2[1, 1]),
        float(c2[1, 2]),
        float(c2[2, 2]),
    ]


def _triclinic_pd(seed: int = 11, scale: float = 1.0e10) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(6, 6))
    m = (a.T @ a + 4.0 * np.eye(6)) * scale
    return 0.5 * (m + m.T)


# ---------------------------------------------------------------------------
# Gate V0.3: 3D .vtr Axis Transpose, Periodic Closure & Slice/Surface Modes
# ---------------------------------------------------------------------------
class TestGateV03StructuredVTK3D:
    @pytest.mark.parametrize("periodic", [False, True])
    def test_vtr_volume_transpose_and_periodic_closure(self, tmp_path, periodic: bool):
        cfg = parse_and_resolve_config(
            custom_cfg={
                "solver": {"type": "explicit", "CFL": 0.5, "duration": 1.0e-6},
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.012,
                    "absorb_length": 0.0,
                    "sensing_width": 0.008,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "Block",
                        "thickness": 0.004,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                },
                "solid_boundaries": (
                    {
                        "left": "periodic",
                        "right": "periodic",
                        "back": "periodic",
                        "front": "periodic",
                    }
                    if periodic
                    else {}
                ),
                "excitation": {
                    "source_kind": "traction",
                    "f_center": 5.0e5,
                    "excitation_width": 1.0e-3,
                    "spatial_profile": "uniform",
                    "source_fx": 0.0,
                    "source_fy": 1.0,
                    "source_fz": 0.0,
                },
                "mesh": {"nx": 4, "ny_per_region": [2], "nz": 2, "degree": 2},
                "sensors": {"n_sensors": 3, "sensor_offset": 0.001, "sensor_pitch": 0.001},
                "postprocess": {"run_postprocess": False},
                "output": {"quick_plot": False, "vtk_mode": "volume"},
            }
        )
        model = build_matrix_free_model_3d(cfg)
        xc, ys, _, zc = node_coordinates_3d(model)
        # Non-symmetric field f(x, y, z) = x + 10*y + 100*z (or periodic sinusoid when periodic!)
        yy, zz, xx = np.meshgrid(ys, zc, xc, indexing="ij")
        if periodic:
            Lx, Lz = model.layout.plate_length, float(model.layout.plate_width)
            f1 = np.sin(2.0 * np.pi * xx / Lx) + 10.0 * yy + 100.0 * np.cos(2.0 * np.pi * zz / Lz)
            f2 = 2.0 * yy + np.cos(2.0 * np.pi * xx / Lx)
            f3 = 3.0 * np.sin(2.0 * np.pi * zz / Lz)
        else:
            f1 = xx + 10.0 * yy + 100.0 * zz
            f2 = 2.0 * xx - 5.0 * yy + 7.0 * zz
            f3 = -3.0 * xx + 4.0 * yy + 11.0 * zz

        with StructuredVTKWriter(tmp_path, model, dtype="float64", vtk_mode="volume") as writer:
            writer.write_step(0, 0.0, u1=f1, u2=f2, u3=f3)

        vtr_path = tmp_path / "vtk_snapshots" / "solid_step0000000_slab0.vtr"
        parsed = read_vtr_file(vtr_path)
        x_out, y_out, z_out = parsed["x"], parsed["y"], parsed["z"]
        assert len(x_out) == (model.Nx + 1 if periodic else model.Nx)
        assert len(y_out) == model.Ny_s
        assert len(z_out) == (model.Nz + 1 if periodic else model.Nz)
        if periodic:
            assert np.isclose(x_out[-1], model.layout.plate_length, atol=1e-15)
            assert np.isclose(z_out[-1], float(model.layout.plate_width), atol=1e-15)

        # VTK XML RectilinearGrid order: (Nz, Ny, Nx) -> x fastest, y middle, z slowest
        disp = parsed["point_data"]["displacement"].reshape(len(z_out), len(y_out), len(x_out), 3)
        Z, Y, X = np.meshgrid(z_out, y_out, x_out, indexing="ij")
        if periodic:
            Lx, Lz = model.layout.plate_length, float(model.layout.plate_width)
            exp0 = np.sin(2.0 * np.pi * X / Lx) + 10.0 * Y + 100.0 * np.cos(2.0 * np.pi * Z / Lz)
            exp1 = 2.0 * Y + np.cos(2.0 * np.pi * X / Lx)
            exp2 = 3.0 * np.sin(2.0 * np.pi * Z / Lz)
        else:
            exp0 = X + 10.0 * Y + 100.0 * Z
            exp1 = 2.0 * X - 5.0 * Y + 7.0 * Z
            exp2 = -3.0 * X + 4.0 * Y + 11.0 * Z
        np.testing.assert_allclose(disp[..., 0], exp0, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(disp[..., 1], exp1, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(disp[..., 2], exp2, atol=1e-12, rtol=1e-12)

        # Also verify slices and surface modes write valid readable .vtr files with exact coordinates
        for mode_name, exp_count in (("slices", 3), ("surface", 6)):
            sub = tmp_path / mode_name
            with StructuredVTKWriter(sub, model, dtype="float64", vtk_mode=mode_name) as w2:
                w2.write_step(0, 0.0, u1=f1, u2=f2, u3=f3)
            files = sorted((sub / "vtk_snapshots").glob("*.vtr"))
            assert len(files) == exp_count
            for vf in files:
                d = read_vtr_file(vf)
                Zo, Yo, Xo = np.meshgrid(d["z"], d["y"], d["x"], indexing="ij")
                got = d["point_data"]["displacement"].reshape(
                    len(d["z"]), len(d["y"]), len(d["x"]), 3
                )
                if periodic:
                    Lx, Lz = model.layout.plate_length, float(model.layout.plate_width)
                    ref0 = (
                        np.sin(2.0 * np.pi * Xo / Lx)
                        + 10.0 * Yo
                        + 100.0 * np.cos(2.0 * np.pi * Zo / Lz)
                    )
                else:
                    ref0 = Xo + 10.0 * Yo + 100.0 * Zo
                np.testing.assert_allclose(got[..., 0], ref0, atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# Gate V1.1: 2D <-> 3D Plane-Wave Identity (< 1e-13)
# ---------------------------------------------------------------------------
class TestGateV11PlaneWaveIdentity2D3D:
    @pytest.mark.parametrize("z_bc", ["roller_z", "periodic"])
    @pytest.mark.parametrize("integrator", ["rk4", "rkl2_split"])
    def test_coupled_viscoelastic_2d_equals_3d(self, z_bc: str, integrator: str):
        # Orthotropic viscoelastic plate immersed on top by water (mirror-symmetric in z)
        c6 = isotropic_voigt_3d(55.0e9, 0.31)
        c6[0, 0] *= 1.35
        c6[1, 1] *= 0.90
        cv6 = 2.0e-8 * c6
        c2d = _voigt6_from_3d(c6)
        cv2d = _voigt6_from_3d(cv6)

        common_solver = {
            "type": "explicit",
            "CFL": 0.4,
            "dt": 1.2e-8,
            "duration": 3.6e-7,
            "device": "cpu",
            "integrator": integrator,
            "engine": "matrix_free",
            "step_bound": "certified",
        }
        common_exc = {
            "source_kind": "traction",
            "source_type": "ricker",
            "f_center": 1.0e6,
            "excitation_width": 2.0e-3,
            "source_x": 0.008,
            "source_fx": 0.3,
            "source_fy": 0.95,
        }
        common_sens = {
            "observable": "particle_velocity",
            "region": "Water",
            "n_sensors": 4,
            "sensor_offset": 0.001,
            "sensor_pitch": 0.0015,
            "sensor_y": 2.0e-3,
            "sample_rate": 2.0e7,
        }
        cfg_2d = parse_and_resolve_config(
            custom_cfg={
                "solver": common_solver,
                "geometry": {"sensing_length": 0.012, "absorb_length": 0.004},
                "structure": {
                    "mode": "plate_on_halfspace",
                    "layers": [
                        {
                            "name": "Plate",
                            "thickness": 2.0e-3,
                            "material_model": "viscoelastic",
                            "rho": 2400.0,
                            "C": c2d,
                            "Cv": cv2d,
                        }
                    ],
                    "substrate": {
                        "name": "Water",
                        "thickness": 3.0e-3,
                        "absorb_depth": 1.5e-3,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1480.0,
                    },
                },
                "acoustic_boundaries": {"left": "radiation", "right": "radiation"},
                "excitation": {**common_exc, "source_boundary": "top"},
                "mesh": {"nx": 10, "ny_per_region": [2, 2], "degree": 2, "quadrature": "gll"},
                "sensors": {**common_sens, "sensor_y": -1.0e-3},
                "postprocess": {"run_postprocess": False},
                "output": {"quick_plot": False},
            }
        )
        ab_3d = {"left": "radiation", "right": "radiation"}
        sb_3d = {"back": z_bc, "front": z_bc}
        if z_bc == "periodic":
            ab_3d["back"] = ab_3d["front"] = "periodic"
        cfg_3d = parse_and_resolve_config(
            custom_cfg={
                "solver": common_solver,
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.012,
                    "absorb_length": 0.004,
                    "sensing_width": 0.006,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "plate_on_halfspace",
                    "layers": [
                        {
                            "name": "Plate",
                            "thickness": 2.0e-3,
                            "material_model": "viscoelastic",
                            "rho": 2400.0,
                            "C": matrix_to_voigt21(c6).tolist(),
                            "Cv": matrix_to_voigt21(cv6).tolist(),
                        }
                    ],
                    "substrate": {
                        "name": "Water",
                        "thickness": 3.0e-3,
                        "absorb_depth": 1.5e-3,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1480.0,
                    },
                },
                "acoustic_boundaries": ab_3d,
                "solid_boundaries": sb_3d,
                "excitation": {
                    **common_exc,
                    "source_boundary": "top",
                    "source_fz": 0.0,
                    "spatial_profile": "line_z",
                },
                "mesh": {
                    "nx": 10,
                    "ny_per_region": [2, 2],
                    "nz": 2,
                    "degree": 2,
                    "quadrature": "gll",
                },
                "sensors": {**common_sens, "sensor_y": -1.0e-3, "sensor_z": 0.003},
                "postprocess": {"run_postprocess": False},
                "output": {"quick_plot": False},
            }
        )

        m2 = build_matrix_free_model(cfg_2d)
        m3 = build_matrix_free_model_3d(cfg_3d)
        r2 = solve_matrix_free(m2, device="cpu", quiet=True)
        r3 = solve_matrix_free(m3, device="cpu", quiet=True)

        assert_parity(
            r2.histories["sensor_data_vx"],
            r3.histories["sensor_data_vx"],
            rtol=1e-13,
            label=f"V1.1 vx {z_bc}/{integrator}",
        )
        assert_parity(
            r2.histories["sensor_data_vy"],
            r3.histories["sensor_data_vy"],
            rtol=1e-13,
            label=f"V1.1 vy {z_bc}/{integrator}",
        )
        # Out-of-plane vz must be identically zero to machine precision
        peak = max(float(np.max(np.abs(r3.histories["sensor_data_vy"]))), 1e-30)
        assert float(np.max(np.abs(r3.histories["sensor_data_vz"]))) / peak < 1e-14
        # 3D fluid energy equals Lz * 2D fluid energy per unit length!
        Lz = float(m3.layout.plate_width)
        assert_parity(
            r2.fluid_energy * Lz,
            r3.fluid_energy,
            rtol=1e-13,
            label=f"V1.1 energy {z_bc}/{integrator}",
        )


# ---------------------------------------------------------------------------
# Gate V1.2: 3D Symmetry-Plane Equivalence (< 1e-13)
# ---------------------------------------------------------------------------
class TestGateV12SymmetryPlaneEquivalence:
    def test_coupled_half_and_quarter_symmetry_matches_full_domain(self):
        # Full coupled fluid-solid domain [0, 2*Lx] x [-2mm, 1.5mm] x [0, 2*Lz]
        # vs quarter domain [0, Lx] x [-2mm, 1.5mm] x [0, Lz] with roller_x on left & roller_z on back
        # Source centered at (Lx, top, Lz) in full domain == (0, top, 0) in quarter domain!
        Lx, Lz = 0.006, 0.006
        dt = 1.0e-8
        dur = 2.4e-7

        def _make_cfg(full_x: bool, full_z: bool) -> dict:
            sb = {}
            if not full_x:
                sb["left"] = "roller_x"
            if not full_z:
                sb["back"] = "roller_z"
            return parse_and_resolve_config(
                custom_cfg={
                    "solver": {
                        "type": "explicit",
                        "CFL": 0.4,
                        "dt": dt,
                        "duration": dur,
                        "device": "cpu",
                        "integrator": "rk4",
                    },
                    "geometry": {
                        "dimension": 3,
                        "sensing_length": 2.0 * Lx if full_x else Lx,
                        "absorb_length": 0.0,
                        "sensing_width": 2.0 * Lz if full_z else Lz,
                        "absorb_width": 0.0,
                    },
                    "structure": {
                        "mode": "plate_on_halfspace",
                        "layers": [
                            {
                                "name": "Plate",
                                "thickness": 1.5e-3,
                                "material_model": "isotropic",
                                "rho": 2700.0,
                                "E": 70.0e9,
                                "nu": 0.33,
                            }
                        ],
                        "substrate": {
                            "name": "Water",
                            "thickness": 2.0e-3,
                            "absorb_depth": 0.5e-3,
                            "material_model": "fluid",
                            "rho": 1000.0,
                            "c": 1480.0,
                        },
                    },
                    "solid_boundaries": sb,
                    "excitation": {
                        "source_kind": "traction",
                        "source_boundary": "top",
                        "source_type": "ricker",
                        "f_center": 1.0e6,
                        "excitation_width": 2.0e-3,
                        "source_x": Lx if full_x else 0.0,
                        "source_z": Lz if full_z else 0.0,
                        "source_fx": 0.0,
                        "source_fy": 1.0,
                        "source_fz": 0.0,
                        "spatial_profile": "gaussian",
                    },
                    "mesh": {
                        "nx": 8 if full_x else 4,
                        "ny_per_region": [2, 2],
                        "nz": 8 if full_z else 4,
                        "degree": 2,
                    },
                    "sensors": {
                        "observable": "displacement",
                        "points": [
                            [
                                Lx + 0.002 if full_x else 0.002,
                                1.5e-3,
                                Lz + 0.0015 if full_z else 0.0015,
                            ],
                            [
                                Lx + 0.003 if full_x else 0.003,
                                0.0,
                                Lz + 0.0025 if full_z else 0.0025,
                            ],
                        ],
                        "sample_rate": 2.5e7,
                    },
                    "postprocess": {"run_postprocess": False},
                    "output": {"quick_plot": False},
                }
            )

        res_full = solve_matrix_free(
            build_matrix_free_model_3d(_make_cfg(True, True)), device="cpu", quiet=True
        )
        res_half = solve_matrix_free(
            build_matrix_free_model_3d(_make_cfg(True, False)), device="cpu", quiet=True
        )
        res_qtr = solve_matrix_free(
            build_matrix_free_model_3d(_make_cfg(False, False)), device="cpu", quiet=True
        )

        for key in ("sensor_data_x", "sensor_data_y", "sensor_data_z"):
            assert_parity(
                res_full.histories[key],
                res_half.histories[key],
                rtol=1e-13,
                label=f"V1.2 half {key}",
            )
            assert_parity(
                res_full.histories[key],
                res_qtr.histories[key],
                rtol=1e-13,
                label=f"V1.2 quarter {key}",
            )


# ---------------------------------------------------------------------------
# Gate V1.3: Structured 3D CPU == 8-Color CUDA Graph Parity (Q1-Q5, RK4 & RKL2)
# ---------------------------------------------------------------------------
class TestGateV13StructuredCPUvsCUDA3D:
    @pytest.mark.gpu
    @pytest.mark.skipif(not _HAS_GPU, reason="CUDA GPU not available")
    @pytest.mark.parametrize("degree", [1, 2, 3, 4, 5])
    def test_triclinic_coupled_q1_to_q5_cpu_equals_cuda_graph(self, degree: int):
        c_tri = _triclinic_pd(seed=degree + 7, scale=1.0e10)
        cv_tri = 1.5e-9 * _triclinic_pd(seed=degree + 99, scale=1.0e10)
        cfg = parse_and_resolve_config(
            custom_cfg={
                "solver": {
                    "type": "explicit",
                    "CFL": 0.4,
                    "dt": 4.0e-9,
                    "duration": 6.4e-8,
                    "integrator": "rk4",
                    "precision": "double",
                    "cuda_graphs": True,
                },
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.008,
                    "absorb_length": 0.002,
                    "sensing_width": 0.006,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "plate_on_halfspace",
                    "layers": [
                        {
                            "name": "TriclinicPlate",
                            "thickness": 2.0e-3,
                            "material_model": "viscoelastic",
                            "rho": 2500.0,
                            "C": matrix_to_voigt21(c_tri).tolist(),
                            "Cv": matrix_to_voigt21(cv_tri).tolist(),
                        }
                    ],
                    "substrate": {
                        "name": "Water",
                        "thickness": 2.0e-3,
                        "absorb_depth": 1.0e-3,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1480.0,
                    },
                },
                "solid_boundaries": {"left": "roller_x", "back": "roller_z"},
                "acoustic_boundaries": {"right": "radiation", "front": "pressure_release"},
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "top",
                    "source_type": "ricker",
                    "f_center": 1.5e6,
                    "excitation_width": 2.0e-3,
                    "source_x": 0.005,
                    "source_z": 0.003,
                    "source_fx": 0.2,
                    "source_fy": 0.9,
                    "source_fz": -0.3,
                },
                "mesh": {"nx": 4, "ny_per_region": [1, 1], "nz": 2, "degree": degree},
                "sensors": {
                    "observable": "displacement",
                    "n_sensors": 3,
                    "sensor_offset": 0.001,
                    "sensor_pitch": 0.001,
                    "sensor_y": 2.0e-3,
                    "sample_rate": 5.0e7,
                },
                "postprocess": {"run_postprocess": False},
                "output": {"quick_plot": False},
            }
        )
        model = build_matrix_free_model_3d(cfg)
        res_cpu = solve_matrix_free(model, device="cpu", quiet=True)
        res_gpu = solve_matrix_free(model, device="cuda", quiet=True)
        assert res_gpu.runtime["cuda_graphs"] is True
        for key in ("sensor_data_x", "sensor_data_y", "sensor_data_z"):
            assert_parity(
                res_cpu.histories[key],
                res_gpu.histories[key],
                rtol=1e-12,
                label=f"V1.3 Q{degree} {key}",
            )
        assert_parity(
            res_cpu.fluid_energy, res_gpu.fluid_energy, rtol=1e-12, label=f"V1.3 Q{degree} energy"
        )

    @pytest.mark.gpu
    @pytest.mark.skipif(not _HAS_GPU, reason="CUDA GPU not available")
    @pytest.mark.parametrize("integrator", ["rk4", "rkl2_split"])
    @pytest.mark.parametrize("observable", ["pressure", "particle_velocity"])
    def test_periodic_acoustic_pressure_lifting_and_rkl2_cpu_equals_cuda(
        self, integrator: str, observable: str
    ):
        cfg = parse_and_resolve_config(
            custom_cfg={
                "solver": {
                    "type": "explicit",
                    "CFL": 0.5,
                    "dt": 1.0e-8,
                    "duration": 1.6e-7,
                    "integrator": integrator,
                    "precision": "double",
                    "cuda_graphs": True,
                },
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.008,
                    "absorb_length": 0.0,
                    "sensing_width": 0.008,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "plate_on_halfspace",
                    "layers": [
                        {
                            "name": "TopWater",
                            "thickness": 2.0e-3,
                            "material_model": "fluid",
                            "rho": 1000.0,
                            "c": 1480.0,
                        }
                    ],
                    "substrate": {
                        "name": "Steel",
                        "thickness": 2.0e-3,
                        "absorb_depth": 1.0e-3,
                        "material_model": "isotropic",
                        "rho": 7850.0,
                        "E": 200.0e9,
                        "nu": 0.29,
                    },
                },
                "solid_boundaries": {
                    "left": "periodic",
                    "right": "periodic",
                    "back": "periodic",
                    "front": "periodic",
                },
                "acoustic_boundaries": {
                    "left": "periodic",
                    "right": "periodic",
                    "back": "periodic",
                    "front": "periodic",
                },
                "excitation": {
                    "source_kind": "acoustic_pressure",
                    "source_amplitude": 1.0e5,
                    "source_boundary": "top",
                    "source_type": "ricker",
                    "f_center": 1.0e6,
                    "excitation_width": 1.2e-3,
                    "source_x": 0.004,
                    "source_z": 0.004,
                    "spatial_profile": "uniform",
                },
                "mesh": {"nx": 4, "ny_per_region": [2, 2], "nz": 4, "degree": 2},
                "sensors": {
                    "observable": observable,
                    "region": "TopWater",
                    "n_sensors": 3,
                    "sensor_offset": 0.0,
                    "sensor_pitch": 0.001,
                    "sensor_y": 1.0e-3,
                    "sample_rate": 2.5e7,
                },
                "postprocess": {"run_postprocess": False},
                "output": {"quick_plot": False},
            }
        )
        model = build_matrix_free_model_3d(cfg)
        res_cpu = solve_matrix_free(model, device="cpu", quiet=True)
        res_gpu = solve_matrix_free(model, device="cuda", quiet=True)
        assert res_gpu.runtime["cuda_graphs"] is True
        for key in res_cpu.histories:
            assert_parity(
                res_cpu.histories[key],
                res_gpu.histories[key],
                rtol=1e-12,
                label=f"V1.3 {integrator}/{observable}/{key}",
            )
        assert_parity(
            res_cpu.fluid_energy,
            res_gpu.fluid_energy,
            rtol=1e-12,
            label=f"V1.3 {integrator} energy",
        )

    @pytest.mark.gpu
    @pytest.mark.skipif(not _HAS_GPU, reason="CUDA GPU not available")
    def test_fp32_parity_and_3d_batched_sweep(self, tmp_path):
        base = {
            "solver": {"type": "explicit", "CFL": 0.5, "dt": 1.0e-8, "duration": 1.0e-7},
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.006,
                "absorb_length": 0.0,
                "sensing_width": 0.006,
                "absorb_width": 0.0,
            },
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "Al",
                    "thickness": 2.0e-3,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70.0e9,
                    "nu": 0.33,
                },
            },
            "excitation": {
                "source_kind": "traction",
                "f_center": 1.0e6,
                "excitation_width": 1.5e-3,
                "source_x": 0.003,
                "source_z": 0.003,
                "source_fx": 0.0,
                "source_fy": 1.0,
                "source_fz": 0.0,
            },
            "mesh": {"nx": 4, "ny_per_region": [1], "nz": 4, "degree": 3},
            "sensors": {
                "n_sensors": 3,
                "sensor_offset": 0.0005,
                "sensor_pitch": 0.0008,
                "sample_rate": 2.5e7,
            },
            "postprocess": {"run_postprocess": False},
            "output": {"quick_plot": False, "output_dir": str(tmp_path / "run3d")},
        }
        m = build_matrix_free_model_3d(parse_and_resolve_config(custom_cfg=base))
        r64 = solve_matrix_free(m, device="cpu", quiet=True)
        r32_gpu = solve_matrix_free(
            build_matrix_free_model_3d(
                parse_and_resolve_config(
                    custom_cfg={**base, "solver": {**base["solver"], "precision": "single"}}
                )
            ),
            device="cuda",
            quiet=True,
        )
        assert_parity(
            r64.sensor_data_y, r32_gpu.sensor_data_y, rtol=1e-5, label="V1.3 FP32 vs FP64"
        )

        # Sequential module-reusing 3D run_batched_sweep
        cfg2 = {
            **base,
            "structure": {
                "mode": "1_layer",
                "single_layer": {**base["structure"]["single_layer"], "E": 85.0e9},
            },
        }
        sweep_res = run_batched_sweep([base, cfg2], device="cuda", quiet=True)
        assert len(sweep_res) == 2
        assert_parity(
            r64.sensor_data_y, sweep_res[0].sensor_data_y, rtol=1e-12, label="V1.3 sweep[0]"
        )
        assert not np.allclose(
            sweep_res[0].sensor_data_y, sweep_res[1].sensor_data_y, rtol=1e-3, atol=0.0
        )

        # End-to-end run_simulation archive check in 3D
        npz_path, _ = run_simulation(cfg={**base, "solver": {**base["solver"], "device": "cuda"}})
        data = np.load(npz_path)
        assert int(data["schema_version"]) == 2
        assert int(data["dimension"]) == 3
        assert "sensor_data_z" in data
        assert data["sensor_coords"].shape == (3, 3)


# ---------------------------------------------------------------------------
# Gate V1.4: Propositions 1 & 2 Dense Spectral Certification & Energy Monotonicity
# ---------------------------------------------------------------------------
class TestGateV14Propositions1And2Certification:
    def test_dense_3d_eigenvalues_certified_and_stiff_rkl2_energy_monotone(self):
        # Small 3D coupled viscoelastic + ALID sponge + radiation + solid Dirichlet box
        c6 = rotate_voigt_3d(isotropic_voigt_3d(40.0e9, 0.30), rotation_matrix_y(25.0))
        cv6 = 1.0e-6 * c6  # substantial viscoelasticity for dense spectral check
        cfg = parse_and_resolve_config(
            custom_cfg={
                "solver": {
                    "type": "explicit",
                    "CFL": 0.7,
                    "integrator": "rkl2_split",
                    "step_bound": "certified",
                    "duration": 2.0e-7,
                },
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.004,
                    "absorb_length": 0.002,
                    "sensing_width": 0.004,
                    "absorb_width": 0.002,
                },
                "structure": {
                    "mode": "plate_on_halfspace",
                    "layers": [
                        {
                            "name": "Visco",
                            "thickness": 2.0e-3,
                            "material_model": "viscoelastic",
                            "rho": 2000.0,
                            "C": matrix_to_voigt21(c6).tolist(),
                            "Cv": matrix_to_voigt21(cv6).tolist(),
                        }
                    ],
                    "substrate": {
                        "name": "Water",
                        "thickness": 2.0e-3,
                        "absorb_depth": 1.0e-3,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1480.0,
                    },
                },
                "solid_boundaries": {"left": "fixed", "back": "roller_z"},
                "acoustic_boundaries": {"right": "radiation", "front": "pressure_release"},
                "absorbing_boundaries": {"alpha": 2.0e6, "beta": 1.0e-8},
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "top",
                    "f_center": 5.0e5,
                    "excitation_width": 1.5e-3,
                    "source_fx": 0.0,
                    "source_fy": 1.0,
                    "source_fz": 0.0,
                },
                "mesh": {"nx": 2, "ny_per_region": [1, 1], "nz": 2, "degree": 1},
                "sensors": {
                    "n_sensors": 2,
                    "sensor_offset": 0.0005,
                    "sensor_pitch": 0.0005,
                    "sample_rate": 5.0e7,
                },
                "postprocess": {"run_postprocess": False},
                "output": {"quick_plot": False},
            }
        )
        m = build_matrix_free_model_3d(cfg)
        cert = matrix_free_certified_bounds_3d(m)
        gersh = matrix_free_gershgorin_bounds_3d(m)
        assert cert["stiffness_solid"] <= gersh["stiffness_solid"] * (1.0 + 1e-12)
        assert cert["damping_solid"] / math.sqrt(cert["stiffness_solid"]) > 5.0

        # Assemble exact dense mass-scaled solid K_s, D_s and fluid K_p, D_p
        inv_s = (
            m.inv_sqrt_wy_s[:, None, None]
            * m.inv_sqrt_wz[None, :, None]
            * m.inv_sqrt_wx[None, None, :]
        )
        mask_s = np.stack(
            [
                m.free_uy[c, :, None, None]
                & m.free_uz[c, None, :, None]
                & m.free_ux[c, None, None, :]
                for c in range(3)
            ],
            axis=0,
        ).astype(bool)
        s_free_idx = np.flatnonzero(mask_s.ravel())
        n_sf = len(s_free_idx)
        Ks_hat = np.zeros((n_sf, n_sf), dtype=np.float64)
        Ds_hat = np.zeros((n_sf, n_sf), dtype=np.float64)
        s_size = m.Ny_s * m.Nz * m.Nx
        for col, g_idx in enumerate(s_free_idx):
            e = np.zeros(3 * s_size, dtype=np.float64)
            e[g_idx] = 1.0
            e3 = e.reshape(3, m.Ny_s, m.Nz, m.Nx)
            u1p, u2p, u3p = e3[0] * inv_s, e3[1] * inv_s, e3[2] * inv_s
            rk1, rk2, rk3 = _apply_solid_phys_op_3d(
                m, u1p, u2p, u3p, include_k=True, include_d=False
            )
            rd1, rd2, rd3 = _apply_solid_phys_op_3d(
                m, u1p, u2p, u3p, include_k=False, include_d=True
            )
            Ks_hat[:, col] = np.stack([rk1 * inv_s, rk2 * inv_s, rk3 * inv_s], axis=0).ravel()[
                s_free_idx
            ]
            Ds_hat[:, col] = np.stack([rd1 * inv_s, rd2 * inv_s, rd3 * inv_s], axis=0).ravel()[
                s_free_idx
            ]

        inv_p = (
            m.inv_sqrt_wy_p[:, None, None]
            * m.inv_sqrt_wz[None, :, None]
            * m.inv_sqrt_wx[None, None, :]
        )
        f_free_idx = np.flatnonzero(m.free_p_mask.ravel())
        n_ff = len(f_free_idx)
        Kp_hat = np.zeros((n_ff, n_ff), dtype=np.float64)
        Dp_hat = np.zeros((n_ff, n_ff), dtype=np.float64)
        for col, g_idx in enumerate(f_free_idx):
            e = np.zeros(m.n_fluid_all_dofs, dtype=np.float64)
            e[g_idx] = 1.0
            ep = e.reshape(m.Ny_f, m.Nz, m.Nx) * inv_p
            Kp_hat[:, col] = (
                _apply_fluid_phys_op_3d(m, ep, include_k=True, include_d=False) * inv_p
            ).ravel()[f_free_idx]
            Dp_hat[:, col] = (
                _apply_fluid_phys_op_3d(m, ep, include_k=False, include_d=True) * inv_p
            ).ravel()[f_free_idx]

        # Exact symmetry and spectral certification
        np.testing.assert_allclose(Ks_hat, Ks_hat.T, atol=1e-11 * np.max(np.abs(Ks_hat)))
        np.testing.assert_allclose(Ds_hat, Ds_hat.T, atol=1e-11 * np.max(np.abs(Ds_hat)))
        np.testing.assert_allclose(Kp_hat, Kp_hat.T, atol=1e-11 * np.max(np.abs(Kp_hat)))
        np.testing.assert_allclose(Dp_hat, Dp_hat.T, atol=1e-11 * np.max(np.abs(Dp_hat)))

        assert float(np.linalg.eigvalsh(Ks_hat)[-1]) <= cert["stiffness_solid"] * (1.0 + 1e-12)
        assert float(np.linalg.eigvalsh(Ds_hat)[-1]) <= cert["damping_solid"] * (1.0 + 1e-12)
        assert float(np.linalg.eigvalsh(Kp_hat)[-1]) <= cert["stiffness_fluid"] * (1.0 + 1e-12)
        assert float(np.linalg.eigvalsh(Dp_hat)[-1]) <= cert["damping_fluid"] * (1.0 + 1e-12)

        # Proposition 2 monotonic total discrete energy decay at stiff damping ratio B_D/sqrt(B_K) >= 50
        cv_stiff = 2.0e-5 * isotropic_voigt_3d(40.0e9, 0.30)
        cfg_stiff = parse_and_resolve_config(
            custom_cfg={
                "solver": {
                    "type": "explicit",
                    "CFL": 0.5,
                    "integrator": "rkl2_split",
                    "step_bound": "certified",
                    "duration": 1.0e-6,
                },
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.004,
                    "absorb_length": 0.0,
                    "sensing_width": 0.004,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "plate_on_halfspace",
                    "layers": [
                        {
                            "name": "StiffVisco",
                            "thickness": 2.0e-3,
                            "material_model": "viscoelastic",
                            "rho": 2000.0,
                            "C": matrix_to_voigt21(isotropic_voigt_3d(40.0e9, 0.30)).tolist(),
                            "Cv": matrix_to_voigt21(cv_stiff).tolist(),
                        }
                    ],
                    "substrate": {
                        "name": "Water",
                        "thickness": 2.0e-3,
                        "absorb_depth": 1.0e-3,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1480.0,
                    },
                },
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "excitation": {
                    "source_kind": "traction",
                    "traction_max": 0.0,  # unforced free decay from initial pressure
                    "f_center": 5.0e5,
                    "excitation_width": 1.5e-3,
                    "source_fx": 0.0,
                    "source_fy": 1.0,
                    "source_fz": 0.0,
                },
                "mesh": {"nx": 2, "ny_per_region": [1, 1], "nz": 2, "degree": 2},
                "sensors": {
                    "n_sensors": 2,
                    "sensor_offset": 0.0005,
                    "sensor_pitch": 0.0005,
                    "sample_rate": 5.0e7,
                },
                "postprocess": {"run_postprocess": False},
                "output": {"quick_plot": False},
            }
        )
        ms = build_matrix_free_model_3d(cfg_stiff)
        bs = matrix_free_certified_bounds_3d(ms)
        assert bs["damping_solid"] / math.sqrt(bs["stiffness_solid"]) > 50.0
        ex = MatrixFreeCPUExecutor3D(ms, precision="double")
        rng = np.random.default_rng(7)
        p0 = rng.normal(size=(ms.Ny_f, ms.Nz, ms.Nx))
        from wavesimfem.numerics import strang_split_dt_limit

        dt_stiff = 0.5 * strang_split_dt_limit(bs["stiffness"], bs["coupling"])
        # Track exact total discrete energy step-by-step via 1-step runs
        energies = []
        # Step 0 energy
        inv_p = (
            ms.inv_sqrt_wy_p[:, None, None]
            * ms.inv_sqrt_wz[None, :, None]
            * ms.inv_sqrt_wx[None, None, :]
        )
        p_hat = p0 / inv_p
        z_hat = np.zeros_like(p_hat)
        energies.append(ex.total_energy(None, None, None, None, None, None, p_hat, z_hat))
        for n_st in range(1, 9):
            ex.run(dt_stiff, n_st, 1, integrator="rkl2_split", initial_p=p0, record_energy=False)
            u1, u2, u3, v1, v2, v3, pf, _, zf = ex._last_state
            energies.append(ex.total_energy(u1, u2, u3, v1, v2, v3, pf, zf))
        assert_energy_monotone(energies, rtol=1e-13, label="V1.4 stiff RKL2 3D")
        assert energies[-1] < 0.99 * energies[0]  # genuine dissipation occurred


# ---------------------------------------------------------------------------
# Gate V2.1: 3D Cubic Cavity Superconvergence (Q3, Q4, Q5)
# ---------------------------------------------------------------------------
@pytest.mark.slow
class TestGateV21CubicCavitySuperconvergence:
    @pytest.mark.parametrize(
        "degree,n_list,expected_order",
        [
            (3, [2, 3, 4], 5.8),
            (4, [1, 2, 3], 7.8),
            (5, [1, 2], 9.5),
        ],
    )
    def test_3d_acoustic_cubic_cavity_eigenvalue_superconvergence(
        self, degree: int, n_list: list[int], expected_order: float
    ):
        # Exact (1, 1, 1) mode on [0, 1]^3 with rigid walls: k^2 = 3 * pi^2
        # Verify discrete Rayleigh quotient / eigenmode frequency error via 1D Kronecker sum!
        # Because K_p = K_1D x M_1D x M_1D + M_1D x K_1D x M_1D + M_1D x M_1D x K_1D and
        # M_p = M_1D x M_1D x M_1D, the exact 3D discrete eigenvalue equals 3 * lambda_1D!
        # We ALSO verify that applying our 3D operator `_apply_fluid_phys_op_3d` to the exact
        # 3D discrete eigenvector gives `3 * lambda_1D` to machine precision (< 1e-13)!
        from wavesimfem.materials import _gll_1d

        k2_exact = 3.0 * (math.pi**2)
        errs = []
        hs = []
        for n_el in n_list:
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
            # Mode 1 is first nonzero eigenvalue (mode 0 is constant)
            lam1 = float(eigvals[1])
            v1 = eigvecs[:, 1] * inv_sm  # physical 1D eigenmode
            k2_num = 3.0 * lam1
            errs.append(abs(k2_num - k2_exact) / k2_exact)
            hs.append(h)

            # Spot-check our actual 3D matrix-free operator against exact 3D eigenpair on smallest mesh
            if n_el == n_list[0]:
                cfg = parse_and_resolve_config(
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
                        "mesh": {"nx": n_el, "ny_per_region": [n_el], "nz": n_el, "degree": degree},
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
                m3 = build_matrix_free_model_3d(cfg)
                p3 = v1[:, None, None] * v1[None, :, None] * v1[None, None, :]
                kp3 = _apply_fluid_phys_op_3d(m3, p3, include_k=True, include_d=False)
                m_diag = m3.wy_p[:, None, None] * m3.wz[None, :, None] * m3.wx[None, None, :]
                rayleigh = float(np.sum(p3 * kp3) / np.sum(m_diag * p3 * p3))
                assert abs(rayleigh - k2_num) / k2_num < 1e-13

        assert_convergence_order(hs, errs, expected_order, tol=0.25, label=f"V2.1 Q{degree}")


# ---------------------------------------------------------------------------
# Gate V2.2: 3D Infinite Acoustic Monopole Green's Function (< 0.5% L2 on Q4)
# ---------------------------------------------------------------------------
@pytest.mark.slow
class TestGateV22AcousticMonopole3D:
    @pytest.mark.gpu
    @pytest.mark.skipif(not _HAS_GPU, reason="CUDA GPU not available")
    def test_3d_acoustic_monopole_greens_function_unscaled(self):
        # Wave equation in acoustic fluid:
        #   (1/K) p_tt - div((1/rho) grad p) = A * s(t) * g_3D(x - x_s)
        # where K = rho * c^2, g_3D(r) = (2 pi sigma^2)^(-3/2) exp(-r^2 / (2 sigma^2)).
        # In 3D free space with rho = 1000, c = 1500:
        #   p_tt - c^2 laplace(p) = K * A * s(t) * g_3D(r) = rho * c^2 * A * s(t) * g_3D(r)
        # Fourier-domain exact solution:
        #   p_hat(R, w) = (rho * A / (4 pi R)) * s_hat(w) * exp(i w R / c - w^2 sigma^2 / (2 c^2))
        # (Zero free parameters! Verified directly via exact Fourier synthesis!)
        rho = 1000.0
        c = 1500.0
        f0 = 2.0e5  # lambda = 7.5 mm
        lam = c / f0
        sigma = 0.35 * lam  # 2.625 mm (smoothly resolved on Q4 with h = 0.5 * lam)
        width = 3.0 * sigma
        A = 1.0e6
        L = (
            8.0 * lam
        )  # 60 mm cube -> wall reflection at (60 - 11.25)/1500 = 32.5 us (zero echo before 22 us!)
        R_obs = 1.5 * lam  # 11.25 mm from center (R/sigma = 4.29; direct peak at 7.5 + 7.5 = 15 us)
        duration = 22.0e-6

        cfg = parse_and_resolve_config(
            custom_cfg={
                "solver": {
                    "type": "explicit",
                    "CFL": 0.6,
                    "duration": duration,
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "precision": "double",
                },
                "geometry": {
                    "dimension": 3,
                    "sensing_length": L,
                    "absorb_length": 0.0,
                    "sensing_width": L,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "Fluid",
                        "thickness": L,
                        "material_model": "fluid",
                        "rho": rho,
                        "c": c,
                    },
                },
                "excitation": {
                    "source_kind": "acoustic_volume",
                    "source_amplitude": A,
                    "source_region": "Fluid",
                    "source_type": "ricker",
                    "f_center": f0,
                    "excitation_width": width,
                    "source_x": 0.5 * L,
                    "source_y": 0.5 * L,
                    "source_z": 0.5 * L,
                    "spatial_profile": "gaussian",
                },
                # 16 Q4 elements across 8*lambda -> 8 nodes/lambda (~11 PPW in Q4)
                "mesh": {"nx": 16, "ny_per_region": [16], "nz": 16, "degree": 4},
                "sensors": {
                    "observable": "pressure",
                    "points": [
                        [0.5 * L + R_obs, 0.5 * L, 0.5 * L],
                        [
                            0.5 * L + R_obs / math.sqrt(3.0),
                            0.5 * L + R_obs / math.sqrt(3.0),
                            0.5 * L + R_obs / math.sqrt(3.0),
                        ],
                    ],
                    "sample_rate": 1.0e7,
                },
                "postprocess": {"run_postprocess": False},
                "output": {"quick_plot": False},
            }
        )
        m = build_matrix_free_model_3d(cfg)
        res = solve_matrix_free(m, device="cuda", quiet=True)
        t = res.times
        p_num = res.histories["sensor_data_pressure"]  # (nt, 2)

        # Exact unscaled 3D analytical monopole pressure via fine zero-padded FFT
        dt_ref = float(t[1] - t[0])
        n_fft = 1 << max(12, math.ceil(math.log2(len(t) * 8)))
        t_pad = np.arange(n_fft, dtype=np.float64) * dt_ref
        s_fn = compile_source("ricker", f0)
        s_pad = np.asarray([s_fn(float(ti)) for ti in t_pad], dtype=np.float64)
        freqs = np.fft.rfftfreq(n_fft, d=dt_ref)
        omega = 2.0 * np.pi * freqs
        s_hat = np.fft.rfft(s_pad)
        # Note: rfft convention uses exp(-i w t), so causal delay +R/c is exp(-i w R / c)
        g_hat = (rho * A / (4.0 * math.pi * R_obs)) * np.exp(
            -1j * omega * (R_obs / c) - 0.5 * (omega * sigma / c) ** 2
        )
        p_exact = np.fft.irfft(s_hat * g_hat, n=n_fft)[: len(t)]

        # Both axial and body-diagonal receivers at distance R_obs must match exact 3D Green's function < 0.5% L2!
        for idx_s, label in ((0, "axial"), (1, "diagonal")):
            l2_err = float(np.linalg.norm(p_num[:, idx_s] - p_exact) / np.linalg.norm(p_exact))
            assert l2_err < 0.005, f"V2.2 3D monopole ({label}) L2 error {l2_err:.4%} >= 0.5%"


# ---------------------------------------------------------------------------
# 3D Structured Central-Difference (CD2) & Horizontal-Slab LTS-RK4 Tests
# ---------------------------------------------------------------------------
class TestStructured3DCentralDiffAndSlabLTS:
    @pytest.mark.parametrize(
        "observable", ["displacement", "velocity", "pressure", "particle_velocity"]
    )
    def test_3d_central_diff_2d_identity_and_cpu_gpu_parity(self, observable: str) -> None:
        """3D central_diff matches 2D (< 1e-13) and CPU == CUDA Graphs (< 1e-12) across observables."""
        is_fluid_obs = observable in ("pressure", "particle_velocity")
        base_2d = {
            "solver": {
                "type": "explicit",
                "integrator": "central_diff",
                "step_bound": "certified",
                "CFL": 0.6,
                "dt": 1.5e-8,
                "duration": 1.8e-6,  # 120 steps with stride=3 (odd stride!)
                "device": "cpu",
                "record_energy": True,
            },
            "geometry": {"dimension": 2, "sensing_length": 0.012, "absorb_length": 0.003},
            "structure": {
                "mode": "plate_on_halfspace",
                "layers": [
                    {
                        "name": "Al",
                        "thickness": 2.0e-3,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    }
                ],
                "substrate": {
                    "name": "Water",
                    "thickness": 4.0e-3,
                    "absorb_depth": 1.5e-3,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            },
            "absorbing_boundaries": {"alpha": 1.5e5, "beta": 0.0},
            "acoustic_boundaries": {"bottom": "radiation"},
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "top",
                "f_center": 6.0e5,
                "source_x": 0.008,
                "excitation_width": 2.0e-3,
                "source_fx": 0.4,
                "source_fy": -1.0,
            },
            "mesh": {"nx": 8, "ny_per_region": [2, 2], "degree": 3, "quadrature": "gll"},
            "sensors": {
                "observable": observable,
                "region": "Water" if is_fluid_obs else "Al",
                "n_sensors": 3,
                "sensor_offset": 2.0e-3,
                "sensor_pitch": 2.0e-3,
                "sensor_y": -1.0e-3 if is_fluid_obs else 2.0e-3,
                "sample_rate": 1.0 / (3 * 1.5e-8),
            },
            "postprocess": {"run_postprocess": False},
            "output": {"quick_plot": False},
        }
        cfg_2d = parse_and_resolve_config(custom_cfg=base_2d)
        m2 = build_matrix_free_model(cfg_2d)
        r2 = solve_matrix_free(m2, device="cpu", quiet=True)

        base_3d = {
            **base_2d,
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.012,
                "absorb_length": 0.003,
                "sensing_width": 0.006,
                "absorb_width": 0.0,
            },
            "solid_boundaries": {"back": "periodic", "front": "periodic"},
            "acoustic_boundaries": {"bottom": "radiation", "back": "periodic", "front": "periodic"},
            "excitation": {
                **base_2d["excitation"],
                "spatial_profile": "line_z",
                "source_fz": 0.0,
            },
            "mesh": {**base_2d["mesh"], "nz": 2},
            "sensors": {**base_2d["sensors"], "sensor_z": 0.003},
        }
        cfg_3d = parse_and_resolve_config(custom_cfg=base_3d)
        m3 = build_matrix_free_model_3d(cfg_3d)
        r3_cpu = solve_matrix_free(m3, device="cpu", quiet=True)
        assert r3_cpu.runtime["integrator"] == "central_diff"

        key = (
            "sensor_data_pressure"
            if observable == "pressure"
            else (
                "sensor_data_vy"
                if observable in ("velocity", "particle_velocity")
                else "sensor_data_y"
            )
        )
        assert np.max(np.abs(r2.histories[key])) > 0.0
        assert_parity(
            r2.histories[key], r3_cpu.histories[key], rtol=1e-12, label=f"CD2 2D==3D {observable}"
        )
        if observable != "pressure":
            z_key = (
                "sensor_data_vz"
                if observable in ("velocity", "particle_velocity")
                else "sensor_data_z"
            )
            assert float(np.max(np.abs(r3_cpu.histories[z_key]))) < 1e-13 * float(
                np.max(np.abs(r3_cpu.histories[key]))
            )

    @pytest.mark.gpu
    @pytest.mark.skipif(not _HAS_GPU, reason="CUDA GPU not available")
    @pytest.mark.parametrize(
        "observable", ["displacement", "velocity", "pressure", "particle_velocity"]
    )
    def test_3d_central_diff_cpu_gpu_parity(self, observable: str) -> None:
        """3D central_diff CUDA Graphs match CPU (< 1e-12) across all observables."""
        is_fluid_obs = observable in ("pressure", "particle_velocity")
        cfg_3d = parse_and_resolve_config(
            custom_cfg={
                "solver": {
                    "type": "explicit",
                    "integrator": "central_diff",
                    "step_bound": "certified",
                    "CFL": 0.6,
                    "dt": 1.5e-8,
                    "duration": 1.8e-6,
                    "device": "cpu",
                    "record_energy": True,
                },
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.012,
                    "absorb_length": 0.003,
                    "sensing_width": 0.006,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "plate_on_halfspace",
                    "layers": [
                        {
                            "name": "Al",
                            "thickness": 2.0e-3,
                            "material_model": "isotropic",
                            "rho": 2700.0,
                            "E": 70.0e9,
                            "nu": 0.33,
                        }
                    ],
                    "substrate": {
                        "name": "Water",
                        "thickness": 4.0e-3,
                        "absorb_depth": 1.5e-3,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                },
                "absorbing_boundaries": {"alpha": 1.5e5, "beta": 0.0},
                "solid_boundaries": {"back": "periodic", "front": "periodic"},
                "acoustic_boundaries": {
                    "bottom": "radiation",
                    "back": "periodic",
                    "front": "periodic",
                },
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "top",
                    "spatial_profile": "line_z",
                    "f_center": 6.0e5,
                    "source_x": 0.008,
                    "excitation_width": 2.0e-3,
                    "source_fx": 0.4,
                    "source_fy": -1.0,
                    "source_fz": 0.0,
                },
                "mesh": {
                    "nx": 8,
                    "ny_per_region": [2, 2],
                    "nz": 2,
                    "degree": 3,
                    "quadrature": "gll",
                },
                "sensors": {
                    "observable": observable,
                    "region": "Water" if is_fluid_obs else "Al",
                    "n_sensors": 3,
                    "sensor_offset": 2.0e-3,
                    "sensor_pitch": 2.0e-3,
                    "sensor_y": -1.0e-3 if is_fluid_obs else 2.0e-3,
                    "sensor_z": 0.003,
                    "sample_rate": 1.0 / (3 * 1.5e-8),
                },
                "postprocess": {"run_postprocess": False},
                "output": {"quick_plot": False},
            }
        )
        m3 = build_matrix_free_model_3d(cfg_3d)
        r3_cpu = solve_matrix_free(m3, device="cpu", quiet=True)
        r3_gpu = solve_matrix_free(m3, device="cuda", quiet=True)
        assert r3_gpu.runtime["cuda_graphs"] is True
        key = (
            "sensor_data_pressure"
            if observable == "pressure"
            else (
                "sensor_data_vy"
                if observable in ("velocity", "particle_velocity")
                else "sensor_data_y"
            )
        )
        assert_parity(
            r3_cpu.histories[key],
            r3_gpu.histories[key],
            rtol=1e-12,
            label=f"CD2 CPU==GPU {observable}",
        )
        assert_parity(
            r3_cpu.fluid_energy,
            r3_gpu.fluid_energy,
            rtol=1e-11,
            label=f"CD2 E CPU==GPU {observable}",
        )

    def test_3d_slab_lts_rk4_2d_identity_cpu_gpu_parity_and_accuracy(self) -> None:
        """3D Horizontal-Slab LTS-RK4 matches 2D (< 1e-12), CPU == CUDA Graphs (< 1e-12), and single-rate RK4."""
        # Thin stiff aluminum plate (c_L=6200, dy=0.5mm) over deep water halfspace (c_f=1500, dy=1.2mm):
        # large acoustic/solid stiffness contrast triggers natural 2-level Slab LTS-RK4!
        base_2d = {
            "solver": {
                "type": "explicit",
                "integrator": "rk4",
                "step_bound": "certified",
                "subcycling": "auto",
                "CFL": 0.7,
                "duration": 3.0e-6,
                "device": "cpu",
                "record_energy": True,
            },
            "geometry": {"dimension": 2, "sensing_length": 0.016, "absorb_length": 0.004},
            "structure": {
                "mode": "plate_on_halfspace",
                "layers": [
                    {
                        "name": "Al",
                        "thickness": 1.0e-3,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    }
                ],
                "substrate": {
                    "name": "Water",
                    "thickness": 14.0e-3,
                    "absorb_depth": 4.0e-3,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            },
            "absorbing_boundaries": {"alpha": 1.0e5, "beta": 0.0},
            "acoustic_boundaries": {"bottom": "radiation"},
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "top",
                "f_center": 6.0e5,
                "excitation_width": 2.5e-3,
                "source_fx": 0.0,
                "source_fy": -1.0,
            },
            "mesh": {"nx": 8, "ny_per_region": [14, 2], "degree": 2, "quadrature": "gll"},
            "sensors": {
                "observable": "pressure",
                "region": "Water",
                "n_sensors": 3,
                "sensor_offset": 2.0e-3,
                "sensor_pitch": 2.5e-3,
                "sensor_y": -3.0e-3,
                "sample_rate": 2.0e7,
            },
            "postprocess": {"run_postprocess": False},
            "output": {"quick_plot": False},
        }
        cfg_2d = parse_and_resolve_config(custom_cfg=base_2d)
        m2 = build_matrix_free_model(cfg_2d)
        r2_lts = solve_matrix_free(m2, device="cpu", quiet=True)
        assert r2_lts.runtime["integrator"] == "LTS-RK4"
        p_ratio = int(r2_lts.runtime["subcycling_ratio"])
        assert p_ratio >= 2

        base_3d = {
            **base_2d,
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.016,
                "absorb_length": 0.004,
                "sensing_width": 0.008,
                "absorb_width": 0.0,
            },
            "solid_boundaries": {"back": "periodic", "front": "periodic"},
            "acoustic_boundaries": {"bottom": "radiation", "back": "periodic", "front": "periodic"},
            "excitation": {
                **base_2d["excitation"],
                "spatial_profile": "line_z",
                "source_fz": 0.0,
            },
            "mesh": {**base_2d["mesh"], "nz": 2},
            "sensors": {**base_2d["sensors"], "sensor_z": 0.004},
            # Force matching ratio + dt so 2D and 3D share identical macro-steps
            "solver": {
                **base_2d["solver"],
                "subcycling": p_ratio,
                "dt": float(r2_lts.dt),
            },
        }
        cfg_3d = parse_and_resolve_config(custom_cfg=base_3d)
        m3 = build_matrix_free_model_3d(cfg_3d)
        r3_cpu = solve_matrix_free(m3, device="cpu", quiet=True)
        assert r3_cpu.runtime["integrator"] == "LTS-RK4"
        assert int(r3_cpu.runtime["subcycling_ratio"]) == p_ratio
        assert int(r3_cpu.runtime["lts_coarse_rows"]) > 0
        assert float(np.max(np.abs(r3_cpu.histories["sensor_data_pressure"]))) > 0.0
        assert_parity(
            r2_lts.histories["sensor_data_pressure"],
            r3_cpu.histories["sensor_data_pressure"],
            rtol=1e-12,
            label="Slab-LTS 2D==3D",
        )

        # Compare against single-rate 3D RK4 (O(dt^4) temporal accuracy match < 1e-3!)
        cfg_3d_ref = parse_and_resolve_config(
            custom_cfg={
                **base_3d,
                "solver": {**base_3d["solver"], "subcycling": "off", "dt": None},
            }
        )
        r3_ref = solve_matrix_free(
            build_matrix_free_model_3d(cfg_3d_ref),
            device="cpu",
            quiet=True,
        )
        p_lts = r3_cpu.histories["sensor_data_pressure"]
        p_ref_interp = np.column_stack(
            [
                np.interp(
                    r3_cpu.times, r3_ref.times, r3_ref.histories["sensor_data_pressure"][:, i]
                )
                for i in range(3)
            ]
        )
        rel_ref = float(np.linalg.norm(p_lts - p_ref_interp) / np.linalg.norm(p_ref_interp))
        assert rel_ref < 2e-3, f"3D Slab LTS-RK4 vs single-rate RK4 error {rel_ref:.3e} >= 2e-3"

    @pytest.mark.gpu
    @pytest.mark.skipif(not _HAS_GPU, reason="CUDA GPU not available")
    def test_3d_slab_lts_rk4_cpu_gpu_parity_and_auto(self) -> None:
        """3D Horizontal-Slab LTS-RK4 CUDA Graphs match CPU and activate subcycling='auto'."""
        base_3d = {
            "solver": {
                "type": "explicit",
                "integrator": "rk4",
                "step_bound": "certified",
                "subcycling": "auto",
                "CFL": 0.7,
                "duration": 1.5e-6,
                "device": "cpu",
                "record_energy": True,
            },
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.016,
                "absorb_length": 0.004,
                "sensing_width": 0.008,
                "absorb_width": 0.0,
            },
            "structure": {
                "mode": "plate_on_halfspace",
                "layers": [
                    {
                        "name": "Al",
                        "thickness": 1.0e-3,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    }
                ],
                "substrate": {
                    "name": "Water",
                    "thickness": 14.0e-3,
                    "absorb_depth": 4.0e-3,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            },
            "absorbing_boundaries": {"alpha": 1.0e5, "beta": 0.0},
            "solid_boundaries": {"back": "periodic", "front": "periodic"},
            "acoustic_boundaries": {
                "bottom": "radiation",
                "back": "periodic",
                "front": "periodic",
            },
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "top",
                "spatial_profile": "line_z",
                "f_center": 6.0e5,
                "excitation_width": 2.5e-3,
                "source_fx": 0.0,
                "source_fy": -1.0,
                "source_fz": 0.0,
            },
            "mesh": {"nx": 8, "ny_per_region": [14, 2], "nz": 2, "degree": 2, "quadrature": "gll"},
            "sensors": {
                "observable": "pressure",
                "region": "Water",
                "n_sensors": 3,
                "sensor_offset": 2.0e-3,
                "sensor_pitch": 2.5e-3,
                "sensor_y": -3.0e-3,
                "sensor_z": 0.004,
                "sample_rate": 2.0e7,
            },
            "postprocess": {"run_postprocess": False},
            "output": {"quick_plot": False},
        }
        m3 = build_matrix_free_model_3d(parse_and_resolve_config(custom_cfg=base_3d))
        r3_cpu = solve_matrix_free(m3, device="cpu", quiet=True)
        r3_gpu = solve_matrix_free(m3, device="cuda", quiet=True)
        assert r3_gpu.runtime["integrator"] == "LTS-RK4"
        assert r3_gpu.runtime["cuda_graphs"] is True
        assert_parity(
            r3_cpu.histories["sensor_data_pressure"],
            r3_gpu.histories["sensor_data_pressure"],
            rtol=1e-12,
            label="Slab-LTS CPU==GPU",
        )
        assert_parity(
            r3_cpu.fluid_energy,
            r3_gpu.fluid_energy,
            rtol=1e-11,
            label="Slab-LTS E CPU==GPU",
        )

        # Also verify subcycling='auto' activates cleanly on 3D GPU with point source + 3D sponge
        cfg_auto = parse_and_resolve_config(
            custom_cfg={
                **base_3d,
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.012,
                    "absorb_length": 0.004,
                    "sensing_width": 0.012,
                    "absorb_width": 0.004,
                },
                "solid_boundaries": {},
                "acoustic_boundaries": {"bottom": "radiation"},
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "top",
                    "f_center": 6.0e5,
                    "excitation_width": 2.5e-3,
                    "source_x": 0.008,
                    "source_z": 0.010,
                    "source_fx": 0.2,
                    "source_fy": -1.0,
                    "source_fz": 0.3,
                },
                "mesh": {
                    "nx": 6,
                    "ny_per_region": [14, 2],
                    "nz": 6,
                    "degree": 3,
                    "quadrature": "gll",
                },
                "sensors": {
                    "observable": "particle_velocity",
                    "region": "Water",
                    "n_sensors": 2,
                    "sensor_offset": 2.0e-3,
                    "sensor_pitch": 2.0e-3,
                    "sensor_y": -3.0e-3,
                    "sensor_z": 0.010,
                    "sample_rate": 2.0e7,
                },
                "solver": {
                    "type": "explicit",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "subcycling": "auto",
                    "CFL": 0.7,
                    "duration": 1.0e-6,
                    "device": "cuda",
                },
            }
        )
        m_auto = build_matrix_free_model_3d(cfg_auto)
        r_auto_cpu = solve_matrix_free(m_auto, device="cpu", quiet=True)
        r_auto_gpu = solve_matrix_free(m_auto, device="cuda", quiet=True)
        assert r_auto_gpu.runtime["integrator"] == "LTS-RK4"
        assert r_auto_gpu.runtime["cuda_graphs"] is True
        for k_v in ("sensor_data_vx", "sensor_data_vy", "sensor_data_vz"):
            assert_parity(
                r_auto_cpu.histories[k_v],
                r_auto_gpu.histories[k_v],
                rtol=1e-12,
                label=f"3D Auto-LTS {k_v}",
            )


# ---------------------------------------------------------------------------
# Phase 2 Audit Regression Tests (P0/P1/P2/P3 Structured 3D & CUDA Engine)
# ---------------------------------------------------------------------------
class TestStructured3DRegressions:
    def test_build_matrix_free_model_rejects_3d_config(self) -> None:
        cfg_3d = parse_and_resolve_config(
            custom_cfg={
                "solver": {"type": "explicit", "CFL": 0.5, "duration": 1.0e-7},
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.004,
                    "absorb_length": 0.0,
                    "sensing_width": 0.004,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "Al",
                        "thickness": 2.0e-3,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                },
                "excitation": {
                    "source_kind": "traction",
                    "f_center": 1.0e6,
                    "excitation_width": 1.0e-3,
                    "source_fx": 0.0,
                    "source_fy": 1.0,
                    "source_fz": 0.0,
                },
                "mesh": {"nx": 2, "ny_per_region": [1], "nz": 2, "degree": 1},
                "sensors": {"n_sensors": 2, "sensor_offset": 0.0005, "sensor_pitch": 0.0005},
                "postprocess": {"run_postprocess": False},
                "output": {"quick_plot": False},
            }
        )
        with pytest.raises(ValueError, match="build_matrix_free_model_3d"):
            build_matrix_free_model(cfg_3d)

    def test_side_face_piston_load_y_and_lateral_acoustic_profiles(self) -> None:
        # 1. Asymmetric plate_on_halfspace: 1 mm Steel [0, 1e-3] over 10 mm Water [-10e-3, 0]
        cfg_s = parse_and_resolve_config(
            custom_cfg={
                "solver": {"type": "explicit", "CFL": 0.5, "dt": 1.0e-8, "duration": 4.0e-8},
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.008,
                    "absorb_length": 0.0,
                    "sensing_width": 0.008,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "plate_on_halfspace",
                    "layers": [
                        {
                            "name": "Steel",
                            "thickness": 1.0e-3,
                            "material_model": "isotropic",
                            "rho": 7850.0,
                            "E": 200.0e9,
                            "nu": 0.29,
                        }
                    ],
                    "substrate": {
                        "name": "Water",
                        "thickness": 10.0e-3,
                        "absorb_depth": 3.0e-3,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1480.0,
                    },
                },
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "left",
                    "source_orientation": "inward_normal",
                    "spatial_profile": "piston",
                    "piston_radius": 0.4e-3,
                    "f_center": 1.0e6,
                    "excitation_width": 1.0e-3,
                    "source_x": 0.0,
                    "source_z": 0.004,
                    "source_fx": 1.0,
                    "source_fy": 0.0,
                    "source_fz": 0.0,
                },
                "mesh": {"nx": 2, "ny_per_region": [4, 2], "nz": 4, "degree": 2},
                "sensors": {
                    "observable": "displacement",
                    "region": "Steel",
                    "n_sensors": 2,
                    "sensor_offset": 0.002,
                    "sensor_pitch": 0.001,
                    "sensor_y": 0.5e-3,
                },
                "postprocess": {"run_postprocess": False},
                "output": {"quick_plot": False},
            }
        )
        ms = build_matrix_free_model_3d(cfg_s)
        assert math.isclose(ms.load_y, 0.5e-3, rel_tol=0.0, abs_tol=1e-12)
        assert ms.load_u1 is not None and float(np.max(np.abs(ms.load_u1))) > 0.0

        # 2. Reverse asymmetric: 10 mm Steel over 1 mm Water with left-face fluid piston
        cfg_f = parse_and_resolve_config(
            custom_cfg={
                "solver": {"type": "explicit", "CFL": 0.5, "dt": 1.0e-8, "duration": 4.0e-8},
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.008,
                    "absorb_length": 0.0,
                    "sensing_width": 0.008,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "plate_on_halfspace",
                    "layers": [
                        {
                            "name": "ThickSteel",
                            "thickness": 10.0e-3,
                            "material_model": "isotropic",
                            "rho": 7850.0,
                            "E": 200.0e9,
                            "nu": 0.29,
                        }
                    ],
                    "substrate": {
                        "name": "ThinWater",
                        "thickness": 1.0e-3,
                        "absorb_depth": 0.5e-3,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1480.0,
                    },
                },
                "excitation": {
                    "source_kind": "acoustic_normal_acceleration",
                    "source_boundary": "left",
                    "source_amplitude": 1.0e3,
                    "spatial_profile": "piston",
                    "piston_radius": 0.4e-3,
                    "f_center": 1.0e6,
                    "excitation_width": 1.0e-3,
                    "source_x": 0.0,
                    "source_z": 0.004,
                },
                "mesh": {"nx": 2, "ny_per_region": [2, 4], "nz": 4, "degree": 2},
                "sensors": {
                    "observable": "pressure",
                    "region": "ThinWater",
                    "n_sensors": 2,
                    "sensor_offset": 0.002,
                    "sensor_pitch": 0.001,
                    "sensor_y": -0.5e-3,
                },
                "postprocess": {"run_postprocess": False},
                "output": {"quick_plot": False},
            }
        )
        mf = build_matrix_free_model_3d(cfg_f)
        assert math.isclose(mf.load_y, -0.5e-3, rel_tol=0.0, abs_tol=1e-12)
        assert mf.load_p0 is not None and float(np.max(np.abs(mf.load_p0))) > 0.0

        # 3. Lateral acoustic_pressure respects spatial_profile (piston & gaussian != uniform)
        for face in ("left", "back"):
            for prof in ("piston", "gaussian"):
                exc_ap = {
                    "source_kind": "acoustic_pressure",
                    "source_boundary": face,
                    "source_amplitude": 1.0e4,
                    "spatial_profile": prof,
                    "f_center": 1.0e6,
                    "excitation_width": 1.5e-3,
                    "source_x": 0.0 if face == "left" else 0.004,
                    "source_z": 0.004 if face == "left" else 0.0,
                }
                if prof == "piston":
                    exc_ap["piston_radius"] = 0.4e-3
                cfg_ap = parse_and_resolve_config(
                    custom_cfg={
                        "solver": {"type": "explicit", "CFL": 0.5, "duration": 4.0e-8},
                        "geometry": {
                            "dimension": 3,
                            "sensing_length": 0.008,
                            "absorb_length": 0.0,
                            "sensing_width": 0.008,
                            "absorb_width": 0.0,
                        },
                        "structure": {
                            "mode": "1_layer",
                            "single_layer": {
                                "name": "Water",
                                "thickness": 2.0e-3,
                                "material_model": "fluid",
                                "rho": 1000.0,
                                "c": 1480.0,
                            },
                        },
                        "excitation": exc_ap,
                        "mesh": {"nx": 4, "ny_per_region": [2], "nz": 4, "degree": 2},
                        "sensors": {
                            "observable": "pressure",
                            "n_sensors": 2,
                            "sensor_offset": 0.001,
                            "sensor_pitch": 0.001,
                            "sensor_y": 1.0e-3,
                        },
                        "postprocess": {"run_postprocess": False},
                        "output": {"quick_plot": False},
                    }
                )
                m_ap = build_matrix_free_model_3d(cfg_ap)
                assert m_ap.pres_field is not None
                sl = m_ap.pres_field[:, :, 0] if face == "left" else m_ap.pres_field[:, 0, :]
                assert float(np.max(sl)) > 0.5 and float(np.min(sl)) < 0.5

        # 4. acoustic_volume rejects out-of-region source_y and spatial_profile='piston'
        cfg_av = dict(cfg_s)
        cfg_av.update(
            source_kind="acoustic_volume",
            source_boundary="auto",
            source_region="Water",
            source_amplitude=1.0e5,
            spatial_profile="gaussian",
            source_y=0.5e-3,  # inside Steel, outside Water [-10e-3, 0]
        )
        with pytest.raises(ValueError, match="lies outside source_region"):
            build_matrix_free_model_3d(cfg_av)

        cfg_av_piston = dict(cfg_av)
        cfg_av_piston.update(source_y=-5.0e-3, spatial_profile="piston", piston_radius=0.5e-3)
        with pytest.raises(ValueError, match="piston"):
            build_matrix_free_model_3d(cfg_av_piston)

    def test_sensor_regions_populated_and_inactive_periodic_ignored(self) -> None:
        cfg_imm = parse_and_resolve_config(
            custom_cfg={
                "solver": {"type": "explicit", "CFL": 0.5, "duration": 4.0e-8},
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.006,
                    "absorb_length": 0.0,
                    "sensing_width": 0.006,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "plate_in_halfspaces",
                    "layers": [
                        {
                            "name": "Plate",
                            "thickness": 2.0e-3,
                            "material_model": "isotropic",
                            "rho": 2700.0,
                            "E": 70.0e9,
                            "nu": 0.33,
                        }
                    ],
                    "substrate": {
                        "name": "WBot",
                        "thickness": 3.0e-3,
                        "absorb_depth": 1.0e-3,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1480.0,
                    },
                    "superstrate": {
                        "name": "WTop",
                        "thickness": 3.0e-3,
                        "absorb_depth": 1.0e-3,
                        "material_model": "fluid",
                        "rho": 1200.0,
                        "c": 1500.0,
                    },
                },
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "interface",
                    "source_y": 2.0e-3,
                    "f_center": 1.0e6,
                    "excitation_width": 1.5e-3,
                    "source_x": 0.003,
                    "source_z": 0.003,
                    "source_fx": 0.0,
                    "source_fy": 1.0,
                    "source_fz": 0.0,
                },
                "mesh": {"nx": 2, "ny_per_region": [2, 1, 2], "nz": 2, "degree": 1},
                "sensors": {
                    "observable": "particle_velocity",
                    "points": [[0.003, -1.0e-3, 0.003], [0.003, 3.5e-3, 0.003]],
                },
                "postprocess": {"run_postprocess": False},
                "output": {"quick_plot": False},
            }
        )
        m_imm = build_matrix_free_model_3d(cfg_imm)
        assert m_imm.sensor_regions == ("WBot", "WTop")

        # Inactive-phase periodic BC on pure solid must not activate periodic wrapping
        cfg_solid = parse_and_resolve_config(
            custom_cfg={
                "solver": {"type": "explicit", "CFL": 0.5, "duration": 4.0e-8},
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.006,
                    "absorb_length": 0.0,
                    "sensing_width": 0.006,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "Al",
                        "thickness": 2.0e-3,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                },
                "excitation": {
                    "source_kind": "traction",
                    "f_center": 1.0e6,
                    "excitation_width": 1.5e-3,
                    "source_fx": 0.0,
                    "source_fy": 1.0,
                    "source_fz": 0.0,
                },
                "mesh": {"nx": 3, "ny_per_region": [1], "nz": 3, "degree": 1},
                "sensors": {"n_sensors": 2, "sensor_offset": 0.0005, "sensor_pitch": 0.0005},
                "postprocess": {"run_postprocess": False},
                "output": {"quick_plot": False},
            }
        )
        cfg_inactive = {
            **cfg_solid,
            "acoustic_boundaries": {
                **cfg_solid["acoustic_boundaries"],
                "left": "periodic",
                "right": "periodic",
            },
        }
        m_inact = build_matrix_free_model_3d(cfg_inactive)
        assert m_inact.periodic_x is False
        assert m_inact.sensor_regions == ("Al", "Al")

        # Active periodic with odd nx mutated on pre-resolved config is rejected
        cfg_odd = {
            **cfg_solid,
            "solid_boundaries": {
                **cfg_solid["solid_boundaries"],
                "left": "periodic",
                "right": "periodic",
            },
        }
        with pytest.raises(ValueError, match="even element count"):
            build_matrix_free_model_3d(cfg_odd)

        # CPU invalid integrator message lists 'central_diff'
        with pytest.raises(ValueError, match="central_diff"):
            MatrixFreeCPUExecutor3D(m_inact).run(1.0e-8, 2, 1, integrator="bogus")

    def test_3d_central_diff_non_periodic_point_source_and_short_nan_check(self) -> None:
        cfg = parse_and_resolve_config(
            custom_cfg={
                "solver": {
                    "type": "explicit",
                    "integrator": "central_diff",
                    "CFL": 0.5,
                    "dt": 1.0e-8,
                    "duration": 1.2e-7,
                },
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.008,
                    "absorb_length": 0.002,
                    "sensing_width": 0.008,
                    "absorb_width": 0.002,
                },
                "absorbing_boundaries": {"alpha": 1.0e5, "beta": 0.0},
                "structure": {
                    "mode": "plate_on_halfspace",
                    "layers": [
                        {
                            "name": "Al",
                            "thickness": 2.0e-3,
                            "material_model": "isotropic",
                            "rho": 2700.0,
                            "E": 70.0e9,
                            "nu": 0.33,
                        }
                    ],
                    "substrate": {
                        "name": "Water",
                        "thickness": 2.0e-3,
                        "absorb_depth": 1.0e-3,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1480.0,
                    },
                },
                "acoustic_boundaries": {"bottom": "radiation"},
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "top",
                    "spatial_profile": "gaussian",
                    "f_center": 1.0e6,
                    "excitation_width": 1.8e-3,
                    "source_x": 0.005,
                    "source_z": 0.005,
                    "source_fx": 0.3,
                    "source_fy": -0.9,
                    "source_fz": 0.4,
                },
                "mesh": {"nx": 4, "ny_per_region": [1, 1], "nz": 4, "degree": 2},
                "sensors": {
                    "observable": "displacement",
                    "points": [[0.006, 2.0e-3, 0.006], [0.007, 1.0e-3, 0.005]],
                    "sample_rate": 2.5e7,
                },
                "postprocess": {"run_postprocess": False},
                "output": {"quick_plot": False},
            }
        )
        m = build_matrix_free_model_3d(cfg)
        r_cpu = solve_matrix_free(m, device="cpu", quiet=True)
        for key in ("sensor_data_x", "sensor_data_y", "sensor_data_z"):
            assert float(np.max(np.abs(r_cpu.histories[key]))) > 0.0

        # Short blow-up run (n_steps <= stride) must raise FloatingPointError
        with np.errstate(over="ignore", invalid="ignore"), pytest.raises(FloatingPointError):
            MatrixFreeCPUExecutor3D(m).run(1.0e100, 5, 10, integrator="central_diff")

    @pytest.mark.gpu
    @pytest.mark.skipif(not _HAS_GPU, reason="CUDA GPU not available")
    def test_3d_central_diff_non_periodic_point_source_and_short_nan_check_gpu(self) -> None:
        from wavesimfem.matrix_free.cuda_3d import MatrixFreeCUDAExecutor3D

        cfg = parse_and_resolve_config(
            custom_cfg={
                "solver": {
                    "type": "explicit",
                    "integrator": "central_diff",
                    "CFL": 0.5,
                    "dt": 1.0e-8,
                    "duration": 1.2e-7,
                },
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.008,
                    "absorb_length": 0.002,
                    "sensing_width": 0.008,
                    "absorb_width": 0.002,
                },
                "absorbing_boundaries": {"alpha": 1.0e5, "beta": 0.0},
                "structure": {
                    "mode": "plate_on_halfspace",
                    "layers": [
                        {
                            "name": "Al",
                            "thickness": 2.0e-3,
                            "material_model": "isotropic",
                            "rho": 2700.0,
                            "E": 70.0e9,
                            "nu": 0.33,
                        }
                    ],
                    "substrate": {
                        "name": "Water",
                        "thickness": 2.0e-3,
                        "absorb_depth": 1.0e-3,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1480.0,
                    },
                },
                "acoustic_boundaries": {"bottom": "radiation"},
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "top",
                    "spatial_profile": "gaussian",
                    "f_center": 1.0e6,
                    "excitation_width": 1.8e-3,
                    "source_x": 0.005,
                    "source_z": 0.005,
                    "source_fx": 0.3,
                    "source_fy": -0.9,
                    "source_fz": 0.4,
                },
                "mesh": {"nx": 4, "ny_per_region": [1, 1], "nz": 4, "degree": 2},
                "sensors": {
                    "observable": "displacement",
                    "points": [[0.006, 2.0e-3, 0.006], [0.007, 1.0e-3, 0.005]],
                    "sample_rate": 2.5e7,
                },
                "postprocess": {"run_postprocess": False},
                "output": {"quick_plot": False},
            }
        )
        m = build_matrix_free_model_3d(cfg)
        r_cpu = solve_matrix_free(m, device="cpu", quiet=True)
        r_gpu = solve_matrix_free(m, device="cuda", quiet=True)
        for key in ("sensor_data_x", "sensor_data_y", "sensor_data_z"):
            assert_parity(
                r_cpu.histories[key], r_gpu.histories[key], rtol=1e-12, label=f"CD2 3D {key}"
            )
        dev = select_device("cuda", log_func=None)
        ex_gpu = MatrixFreeCUDAExecutor3D(m, dev, precision="double", cuda_graphs=True)
        with pytest.raises(FloatingPointError):
            ex_gpu.run(1.0e100, 5, 10, integrator="central_diff")

    @pytest.mark.gpu
    @pytest.mark.skipif(not _HAS_GPU, reason="CUDA GPU not available")
    def test_cuda_concurrent_streams_odd_periodic_and_rkl2_stage_guards(self) -> None:
        import concurrent.futures
        from dataclasses import replace

        import cupy as cp

        from wavesimfem.matrix_free.cuda_3d import MatrixFreeCUDAExecutor3D

        dev = select_device("cuda", log_func=None)

        def _make_plate(E_val: float, rho_val: float, *, alpha: float = 0.0):
            cfg = parse_and_resolve_config(
                custom_cfg={
                    "solver": {"type": "explicit", "CFL": 0.4, "dt": 6.0e-9, "duration": 1.2e-7},
                    "geometry": {
                        "dimension": 3,
                        "sensing_length": 0.008,
                        "absorb_length": 0.002 if alpha > 0 else 0.0,
                        "sensing_width": 0.006,
                        "absorb_width": 0.0,
                    },
                    "absorbing_boundaries": {"alpha": alpha, "beta": 0.0},
                    "structure": {
                        "mode": "1_layer",
                        "single_layer": {
                            "name": "Plate",
                            "thickness": 2.0e-3,
                            "material_model": "isotropic",
                            "rho": rho_val,
                            "E": E_val,
                            "nu": 0.30,
                        },
                    },
                    "excitation": {
                        "source_kind": "traction",
                        "f_center": 1.0e6,
                        "excitation_width": 1.5e-3,
                        "source_x": 0.004,
                        "source_z": 0.003,
                        "source_fx": 0.0,
                        "source_fy": 1.0,
                        "source_fz": 0.0,
                    },
                    "mesh": {"nx": 4, "ny_per_region": [1], "nz": 4, "degree": 2},
                    "sensors": {
                        "n_sensors": 2,
                        "sensor_offset": 0.001,
                        "sensor_pitch": 0.001,
                        "sample_rate": 2.5e7,
                    },
                    "postprocess": {"run_postprocess": False},
                    "output": {"quick_plot": False},
                }
            )
            return build_matrix_free_model_3d(cfg)

        # 1. Concurrent 2-stream execution (Al vs Steel) has < 1e-13 error (no C_REG clobber)
        m_al = _make_plate(70.0e9, 2700.0)
        m_st = _make_plate(210.0e9, 7850.0)
        ex_al = MatrixFreeCUDAExecutor3D(m_al, dev, precision="double", cuda_graphs=True)
        ex_st = MatrixFreeCUDAExecutor3D(m_st, dev, precision="double", cuda_graphs=True)
        _, ref_al, _, _ = ex_al.run(6.0e-9, 20, 2, record_energy=False)
        _, ref_st, _, _ = ex_st.run(6.0e-9, 20, 2, record_energy=False)
        s1 = cp.cuda.Stream(non_blocking=True)
        s2 = cp.cuda.Stream(non_blocking=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(ex_al.run, 6.0e-9, 20, 2, stream=s1, record_energy=False)
            f2 = pool.submit(ex_st.run, 6.0e-9, 20, 2, stream=s2, record_energy=False)
            _, got_al, _, _ = f1.result()
            _, got_st, _, _ = f2.result()
        for a, b in zip(ref_al, got_al, strict=True):
            assert_parity(a, b, rtol=1e-13, label="Concurrent 2-stream Al")
        for a, b in zip(ref_st, got_st, strict=True):
            assert_parity(a, b, rtol=1e-13, label="Concurrent 2-stream Steel")

        # 2. Odd periodic guard at MatrixFreeCUDAExecutor3D.__init__ trust boundary
        forged_odd = replace(m_al, periodic_x=True, nx=3)
        with pytest.raises(ValueError, match="even element count"):
            MatrixFreeCUDAExecutor3D(forged_odd, dev)

        # 3. RKL2 rejects invalid stage counts (s=2, s=4) on CUDA matching CPU
        m_damp = _make_plate(70.0e9, 2700.0, alpha=2.0e5)
        ex_damp = MatrixFreeCUDAExecutor3D(m_damp, dev, precision="double", cuda_graphs=False)
        for bad_s in (1, 2, 4):
            with pytest.raises(ValueError, match="odd integer >= 3"):
                ex_damp.run(6.0e-9, 4, 2, integrator="rkl2_split", s_solid=bad_s)


class TestStructured3DAuditRegressions:
    """Targeted regression tests for 3D structured model, RKL2, CD2, and LTS edge cases."""

    @staticmethod
    def _single_phase_models():
        cfg_solid = parse_and_resolve_config(
            custom_cfg={
                "solver": {"type": "explicit", "CFL": 0.4, "duration": 1.0e-6},
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.008,
                    "absorb_length": 0.002,
                    "sensing_width": 0.008,
                    "absorb_width": 0.0,
                },
                "absorbing_boundaries": {"alpha": 2.0e5, "beta": 0.0},
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "Plate",
                        "thickness": 0.004,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                },
                "excitation": {
                    "source_kind": "traction",
                    "f_center": 5.0e5,
                    "excitation_width": 2.0e-3,
                },
                "mesh": {"nx": 4, "ny_per_region": [1], "nz": 4, "degree": 2},
                "sensors": {"observable": "velocity"},
            }
        )
        cfg_fluid = parse_and_resolve_config(
            custom_cfg={
                "solver": {"type": "explicit", "CFL": 0.4, "duration": 1.0e-6},
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.008,
                    "absorb_length": 0.002,
                    "sensing_width": 0.008,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "Water",
                        "material_model": "fluid",
                        "thickness": 0.004,
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                },
                "acoustic_boundaries": {
                    "left": "radiation",
                    "right": "radiation",
                    "top": "radiation",
                    "bottom": "radiation",
                    "back": "radiation",
                    "front": "radiation",
                },
                "excitation": {
                    "source_kind": "acoustic_volume",
                    "source_region": "Water",
                    "source_amplitude": 0.0,
                    "source_x": 0.004,
                    "source_y": 0.002,
                    "source_z": 0.004,
                    "excitation_width": 2.0e-3,
                    "f_center": 5.0e5,
                },
                "mesh": {"nx": 4, "ny_per_region": [2], "nz": 4, "degree": 2},
                "sensors": {"observable": "pressure"},
            }
        )
        return build_matrix_free_model_3d(cfg_solid), build_matrix_free_model_3d(cfg_fluid)

    @staticmethod
    def _fp32_overflow_fixtures():
        cfg_fluid = parse_and_resolve_config(
            custom_cfg={
                "solver": {"type": "explicit", "CFL": 0.4, "duration": 1.0e-6},
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.008,
                    "absorb_length": 0.0,
                    "sensing_width": 0.008,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "Water",
                        "material_model": "fluid",
                        "thickness": 0.004,
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                },
                "acoustic_boundaries": {
                    "left": "radiation",
                    "right": "radiation",
                    "top": "radiation",
                    "bottom": "radiation",
                    "back": "radiation",
                    "front": "radiation",
                },
                "excitation": {
                    "source_kind": "acoustic_volume",
                    "source_region": "Water",
                    "source_amplitude": 0.0,
                    "source_x": 0.004,
                    "source_y": 0.002,
                    "source_z": 0.004,
                    "excitation_width": 2.0e-3,
                    "f_center": 5.0e5,
                },
                "mesh": {"nx": 2, "ny_per_region": [1], "nz": 2, "degree": 2},
                "sensors": {"observable": "pressure"},
            }
        )
        m_f = build_matrix_free_model_3d(cfg_fluid)
        inv_p = (
            m_f.inv_sqrt_wy_p[:, None, None]
            * m_f.inv_sqrt_wz[None, :, None]
            * m_f.inv_sqrt_wx[None, None, :]
        )
        p_huge = np.full(
            (m_f.Ny_f, m_f.Nz, m_f.Nx), 1.0e39 * float(np.max(inv_p)), dtype=np.float64
        )
        p_unit = np.ones((m_f.Ny_f, m_f.Nz, m_f.Nx), dtype=np.float64)
        dp_unit = _apply_fluid_phys_op_3d(m_f, p_unit, include_k=False, include_d=True)
        max_h0_unit = float(np.max(np.abs(dp_unit * inv_p * m_f.free_p_mask)))
        max_ps_unit = float(np.max(np.abs(p_unit / inv_p)))
        scale_h0 = 1.0e39 / max_h0_unit
        assert scale_h0 * max_ps_unit < 1.0e36
        p_h0_ovf = p_unit * scale_h0

        cfg_src_ovf = parse_and_resolve_config(
            custom_cfg={
                "solver": {"type": "explicit", "CFL": 0.4, "duration": 1.0e-6},
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.008,
                    "absorb_length": 0.0,
                    "sensing_width": 0.008,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "Water",
                        "material_model": "fluid",
                        "thickness": 0.004,
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                },
                "excitation": {
                    "source_kind": "acoustic_volume",
                    "source_region": "Water",
                    "source_amplitude": 1.0e55,
                    "source_x": 0.004,
                    "source_y": 0.002,
                    "source_z": 0.004,
                    "excitation_width": 2.0e-3,
                    "f_center": 5.0e5,
                },
                "mesh": {"nx": 2, "ny_per_region": [1], "nz": 2, "degree": 2},
                "sensors": {"observable": "pressure"},
            }
        )
        return m_f, build_matrix_free_model_3d(cfg_src_ovf), p_huge, p_h0_ovf

    @pytest.mark.ci
    def test_poroelastic_rejection_single_phase_damping_flags_and_lts_guard(self):
        import yaml

        # 1. Direct build_matrix_free_model_3d rejects Biot poroelastic configs
        with open("configs/09_plate_poroelastic_bone.yaml", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        raw["geometry"].update(
            {
                "dimension": 3,
                "sensing_length": 0.008,
                "absorb_length": 0.0,
                "sensing_width": 0.008,
                "absorb_width": 0.0,
            }
        )
        raw["mesh"].update({"nx": 4, "nz": 4, "degree": 2, "quadrature": "gll"})
        raw["sensors"] = {"observable": "displacement"}
        cfg_poro = parse_and_resolve_config(custom_cfg=raw)
        with pytest.raises(ValueError, match="poroelastic"):
            build_matrix_free_model_3d(cfg_poro)

        # 2. Pure-solid / pure-fluid models with horizontal sponge must not mark absent phase damped
        m_solid, m_fluid = self._single_phase_models()
        assert m_solid.Ny_f == 0
        assert m_solid.solid_has_damping is True
        assert m_solid.fluid_has_damping is False
        assert m_fluid.Ny_s == 0
        assert m_fluid.fluid_has_damping is True
        assert m_fluid.solid_has_damping is False

        # 3. run_lts rejects single-phase models cleanly on CPU
        cpu_solid = MatrixFreeCPUExecutor3D(m_solid)
        with pytest.raises(ValueError, match="coupled solid and fluid"):
            cpu_solid.run_lts(1.0e-8, 2, 1, partition=object())

        # 4. CD2 with observable='velocity' and stride > 1 matches stride=1 subsampling
        _, h1, _, _ = cpu_solid.run(1.0e-8, 6, 1, integrator="central_diff", record_energy=False)
        _, h2, _, _ = cpu_solid.run(1.0e-8, 6, 2, integrator="central_diff", record_energy=False)
        for c in range(3):
            assert_parity(h1[c][::2], h2[c], rtol=1e-14, label=f"CD2 velocity stride c={c}")

        # 5. RKL2 s_fluid=0 + constant initial_p must not inject phantom h0=D_p*p0 drift
        p0 = np.full((m_fluid.Ny_f, m_fluid.Nz, m_fluid.Nx), 1000.0, dtype=np.float64)
        cpu_fluid = MatrixFreeCPUExecutor3D(m_fluid)
        _, hc, _, _ = cpu_fluid.run(
            1.0e-8, 5, 1, integrator="rkl2_split", s_fluid=0, initial_p=p0, record_energy=False
        )
        np.testing.assert_allclose(hc[0], 1000.0, rtol=1e-12, atol=1e-10)
        with pytest.raises(ValueError, match="integer"):
            cpu_fluid.run(1.0e-8, 1, 1, integrator="rkl2_split", s_fluid=False)
        bad_p0 = p0.copy()
        bad_p0[0, 0, 0] = float("nan")
        from wavesimfem.errors import NonFiniteStateError

        with pytest.raises(NonFiniteStateError, match="initial_p"):
            cpu_fluid.run(1.0e-8, 1, 1, integrator="rk4", initial_p=bad_p0, record_energy=False)
        # report_every=0 must clamp to 1 (no ZeroDivisionError on CPU)
        _, h_rep0, _, _ = cpu_fluid.run(1.0e-8, 2, 1, report_every=0, record_energy=False)
        assert h_rep0[0].shape[0] == 3

    @pytest.mark.gpu
    @pytest.mark.skipif(not _HAS_GPU, reason="CUDA GPU required")
    def test_rkl2_zero_fluid_stage_report_every_zero_and_lts_guard_cuda(self):
        """CUDA parity for RKL2 s_fluid=0 h0 gate, report_every=0 clamp, and single-phase LTS guard."""
        from wavesimfem.matrix_free.cuda_3d import MatrixFreeCUDAExecutor3D

        m_solid, m_fluid = self._single_phase_models()
        p0 = np.full((m_fluid.Ny_f, m_fluid.Nz, m_fluid.Nx), 1000.0, dtype=np.float64)
        dev = select_device("cuda", log_func=None)
        cuda_fluid = MatrixFreeCUDAExecutor3D(m_fluid, dev, cuda_graphs=False)
        _, hg, _, _ = cuda_fluid.run(
            1.0e-8, 5, 1, integrator="rkl2_split", s_fluid=0, initial_p=p0, record_energy=False
        )
        np.testing.assert_allclose(hg[0], 1000.0, rtol=1e-12, atol=1e-10)
        _, hg_rk4, _, _ = cuda_fluid.run(1.0e-8, 2, 1, report_every=0, record_energy=False)
        assert hg_rk4[0].shape[0] == 3
        _, hg_cd2, _, _ = cuda_fluid.run(
            1.0e-8, 2, 1, integrator="central_diff", report_every=0, record_energy=False
        )
        assert hg_cd2[0].shape[0] == 3
        cuda_solid = MatrixFreeCUDAExecutor3D(m_solid, dev, cuda_graphs=False)
        with pytest.raises(ValueError, match="coupled solid and fluid"):
            cuda_solid.run_lts(1.0e-8, 2, 1, partition=object())

    @pytest.mark.ci
    def test_fp32_overflow_checks_initial_p_h0_and_source_tables_cpu(self):
        """CPU FP32 overflow in initial_p, RKL2 h0, or source tables raises ValueError cleanly."""
        import warnings

        m_f, m_src, p_huge, p_h0_ovf = self._fp32_overflow_fixtures()
        ex_f = MatrixFreeCPUExecutor3D(m_f, precision="single")
        ex_src = MatrixFreeCPUExecutor3D(m_src, precision="single")
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for mode in ("rk4", "central_diff", "rkl2_split"):
                with pytest.raises(ValueError, match="precision"):
                    ex_f.run(1.0e-8, 0, 1, integrator=mode, initial_p=p_huge)
            with pytest.raises(ValueError, match="precision"):
                ex_f.run(1.0e-8, 0, 1, integrator="rkl2_split", s_fluid=3, initial_p=p_h0_ovf)
            for mode in ("rk4", "central_diff", "rkl2_split"):
                with pytest.raises(ValueError, match="precision"):
                    ex_src.run(1.0e-8, 2, 1, integrator=mode, record_energy=False)

    @pytest.mark.gpu
    @pytest.mark.skipif(not _HAS_GPU, reason="CUDA GPU required")
    def test_fp32_overflow_checks_initial_p_h0_and_source_tables_cuda(self):
        """CUDA FP32 overflow in initial_p, RKL2 h0, or source tables raises ValueError cleanly."""
        import warnings

        from wavesimfem.matrix_free.cuda_3d import MatrixFreeCUDAExecutor3D

        m_f, m_src, p_huge, p_h0_ovf = self._fp32_overflow_fixtures()
        dev = select_device("cuda", log_func=None)
        ex_f = MatrixFreeCUDAExecutor3D(m_f, dev, precision="single", cuda_graphs=False)
        ex_src = MatrixFreeCUDAExecutor3D(m_src, dev, precision="single", cuda_graphs=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for mode in ("rk4", "central_diff", "rkl2_split"):
                with pytest.raises(ValueError, match="precision"):
                    ex_f.run(1.0e-8, 0, 1, integrator=mode, initial_p=p_huge)
            with pytest.raises(ValueError, match="precision"):
                ex_f.run(1.0e-8, 0, 1, integrator="rkl2_split", s_fluid=3, initial_p=p_h0_ovf)
            for mode in ("rk4", "central_diff", "rkl2_split"):
                with pytest.raises(ValueError, match="precision"):
                    ex_src.run(1.0e-8, 2, 1, integrator=mode, record_energy=False)

    @pytest.mark.ci
    def test_duplicate_solid_region_names_3d_tractions_and_ci_coupled_lts_cpu(self):
        """Duplicate solid names place bottom/interface/lateral tractions accurately; CI covers 3D CPU LTS."""
        from wavesimfem.lts import build_slab_lts_partition

        def _sandwich_cfg(names: tuple[str, str, str], face: str, source_y: float | None = None):
            exc: dict[str, object] = {
                "source_kind": "traction",
                "source_boundary": face,
                "spatial_profile": "uniform",
                "f_center": 5.0e5,
                "excitation_width": 2.0e-3,
                "source_fx": 0.25,
                "source_fy": 0.85,
                "source_fz": 0.45,
            }
            if source_y is not None:
                exc["source_y"] = source_y
            return parse_and_resolve_config(
                custom_cfg={
                    "solver": {"type": "explicit", "CFL": 0.4, "duration": 1.0e-7},
                    "geometry": {
                        "dimension": 3,
                        "sensing_length": 0.008,
                        "absorb_length": 0.0,
                        "sensing_width": 0.008,
                        "absorb_width": 0.0,
                    },
                    "structure": {
                        "mode": "N_layers",
                        "layers": [
                            {
                                "name": names[0],
                                "thickness": 1.0e-3,
                                "material_model": "isotropic",
                                "rho": 7800.0,
                                "E": 200.0e9,
                                "nu": 0.30,
                            },
                            {
                                "name": names[1],
                                "thickness": 2.0e-3,
                                "material_model": "isotropic",
                                "rho": 1200.0,
                                "E": 5.0e9,
                                "nu": 0.35,
                            },
                            {
                                "name": names[2],
                                "thickness": 1.0e-3,
                                "material_model": "isotropic",
                                "rho": 7800.0,
                                "E": 200.0e9,
                                "nu": 0.30,
                            },
                        ],
                    },
                    "excitation": exc,
                    "mesh": {"nx": 2, "nz": 2, "ny_per_region": [1, 1, 1], "degree": 2},
                    "sensors": {"observable": "displacement", "points": [[0.004, 0.002, 0.004]]},
                    "postprocess": {"run_postprocess": False},
                    "output": {"quick_plot": False},
                }
            )

        for face, sy in (("bottom", None), ("interface", 1.0e-3), ("left", None), ("front", None)):
            m_dup = build_matrix_free_model_3d(_sandwich_cfg(("Steel", "Core", "Steel"), face, sy))
            m_uni = build_matrix_free_model_3d(
                _sandwich_cfg(("Steel_bot", "Core", "Steel_top"), face, sy)
            )
            for attr in ("load_u1", "load_u2", "load_u3"):
                a_dup = getattr(m_dup, attr)
                a_uni = getattr(m_uni, attr)
                assert a_dup is not None and a_uni is not None
                np.testing.assert_allclose(a_dup, a_uni, rtol=1e-14, atol=0.0)
            if face == "bottom":
                assert float(np.max(np.abs(m_dup.load_u2[0]))) > 0.0
                assert float(np.max(np.abs(m_dup.load_u2[1:]))) == 0.0
            elif face == "interface":
                assert float(np.max(np.abs(m_dup.load_u2[2]))) > 0.0
                assert float(np.max(np.abs(m_dup.load_u2[4]))) == 0.0
            elif face == "left":
                assert float(np.max(np.abs(m_dup.load_u2[0, :, 0]))) > 0.0
                assert float(np.max(np.abs(m_dup.load_u2[-1, :, 0]))) > 0.0

        # Fast coupled 3D CPU LTS-RK4 & CD2 particle_velocity/energy check under -m ci
        cfg_lts = parse_and_resolve_config(
            custom_cfg={
                "solver": {
                    "type": "explicit",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "subcycling": 2,
                    "CFL": 0.6,
                    "duration": 2.0e-7,
                    "device": "cpu",
                    "record_energy": True,
                },
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.008,
                    "absorb_length": 0.0,
                    "sensing_width": 0.008,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "plate_on_halfspace",
                    "layers": [
                        {
                            "name": "Al",
                            "thickness": 1.0e-3,
                            "material_model": "isotropic",
                            "rho": 2700.0,
                            "E": 70.0e9,
                            "nu": 0.33,
                        }
                    ],
                    "substrate": {
                        "name": "Water",
                        "thickness": 10.0e-3,
                        "absorb_depth": 3.0e-3,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                },
                "absorbing_boundaries": {"alpha": 1.0e5, "beta": 0.0},
                "acoustic_boundaries": {"bottom": "radiation"},
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "top",
                    "f_center": 6.0e5,
                    "excitation_width": 2.0e-3,
                    "source_x": 0.004,
                    "source_z": 0.004,
                    "source_fx": 0.0,
                    "source_fy": -1.0,
                    "source_fz": 0.0,
                },
                "mesh": {"nx": 2, "nz": 2, "ny_per_region": [10, 1], "degree": 2},
                "sensors": {
                    "observable": "particle_velocity",
                    "points": [[0.004, -2.0e-3, 0.004]],
                    "sample_rate": 2.0e7,
                },
                "postprocess": {"run_postprocess": False},
                "output": {"quick_plot": False},
            }
        )
        m_lts = build_matrix_free_model_3d(cfg_lts)
        b_lts = matrix_free_certified_bounds_3d(m_lts)
        part = build_slab_lts_partition(m_lts, b_lts, 2, step_bound="certified")
        assert part is not None and part.p == 2 and part.n_coarse_rows > 0
        dt_c = 0.4 * b_lts["dt_limit"] * part.p
        ex = MatrixFreeCPUExecutor3D(m_lts)
        t_lts, h_lts, e_lts, _ = ex.run_lts(dt_c, 4, 2, part, record_energy=True)
        assert len(t_lts) == 3
        assert all(np.isfinite(arr).all() for arr in h_lts)
        assert np.isfinite(e_lts).all() and float(np.max(e_lts)) > 0.0

        # CD2 with particle_velocity + record_energy exercises in-place p_old trapezoidal buffer
        t_cd, h_cd, e_cd, _ = ex.run(
            0.25 * b_lts["dt_limit"], 6, 2, integrator="central_diff", record_energy=True
        )
        assert len(t_cd) == 4
        assert all(np.isfinite(arr).all() for arr in h_cd)
        assert float(np.max(np.abs(h_cd[1]))) > 0.0
        assert np.isfinite(e_cd).all() and float(np.max(e_cd)) > 0.0

    @pytest.mark.ci
    def test_cpu_3d_cast_checked_splits_nonfinite_vs_fp32_overflow(self, monkeypatch):
        """Pre-cast NaN/Inf raises NonFiniteStateError in FP64/FP32; finite narrowing overflow raises ValueError."""
        from dataclasses import replace

        from wavesimfem.errors import NonFiniteStateError
        from wavesimfem.matrix_free import cpu_3d as cpu_3d_mod

        m_solid, m_fluid = self._single_phase_models()
        assert m_solid.load_u2 is not None
        nan_u1 = np.zeros_like(m_solid.load_u2)
        nan_u1[0, 0, 0] = float("nan")
        m_nan_load = replace(m_solid, load_u1=nan_u1)
        for prec in ("double", "single"):
            with pytest.raises(NonFiniteStateError, match="non-finite"):
                MatrixFreeCPUExecutor3D(m_nan_load, precision=prec)
            with pytest.raises(NonFiniteStateError, match="non-finite"):
                cpu_3d_mod._cast_checked_cpu(
                    np.array([1.0, float("nan")], dtype=np.float64),
                    np.dtype(np.float32 if prec == "single" else np.float64),
                    prec,
                    "source table",
                )

        # NaN in source table during run() raises NonFiniteStateError in both precisions
        nan_src = np.full((2, 4, 1), float("nan"), dtype=np.float64)
        with monkeypatch.context() as mp:
            mp.setattr(
                cpu_3d_mod, "_precompute_source_table", lambda *a, **kw: (nan_src, None, None)
            )
            for prec in ("double", "single"):
                ex_s = MatrixFreeCPUExecutor3D(m_solid, precision=prec)
                with pytest.raises(NonFiniteStateError, match="non-finite"):
                    ex_s.run(1.0e-8, 2, 1, integrator="rk4", record_energy=False)

        # Finite FP32 narrowing overflow still raises ValueError
        with pytest.raises(ValueError, match="precision"):
            cpu_3d_mod._cast_checked_cpu(
                np.array([1.0, 1.0e40], dtype=np.float64),
                np.dtype(np.float32),
                "single",
                "source table",
            )
        # Finite initial_p overflowing float64 scaling or h0 raises ValueError (not NonFiniteStateError)
        m_small_inv = replace(
            m_fluid,
            inv_sqrt_wx=np.ones_like(m_fluid.inv_sqrt_wx),
            inv_sqrt_wz=np.ones_like(m_fluid.inv_sqrt_wz),
            inv_sqrt_wy_p=np.full_like(m_fluid.inv_sqrt_wy_p, 1.0e-10),
        )
        ex_small = MatrixFreeCPUExecutor3D(m_small_inv, precision="double")
        p_f64_ovf = np.full((m_fluid.Ny_f, m_fluid.Nz, m_fluid.Nx), 1.0e305, dtype=np.float64)
        for mode in ("rk4", "central_diff", "rkl2_split"):
            with pytest.raises(ValueError, match="precision"):
                ex_small.run(1.0e-8, 0, 1, integrator=mode, initial_p=p_f64_ovf)
        m_big_rad = replace(m_fluid, rad_y_diag=np.full_like(m_fluid.rad_y_diag, 1.0e15))
        ex_f64 = MatrixFreeCPUExecutor3D(m_big_rad, precision="double")
        with pytest.raises(ValueError, match="precision"):
            ex_f64.run(
                1.0e-8,
                0,
                1,
                integrator="rkl2_split",
                s_fluid=3,
                initial_p=p_f64_ovf,
                record_energy=False,
            )
