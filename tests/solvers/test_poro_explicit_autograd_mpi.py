"""Targeted regression tests for poroelastic explicit, autograd, and 3D MPI solvers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from wavesimfem import (
    DifferentiableWaveSolver,
    build_problem,
    run_local_mpi_3d,
    solve_explicit,
    solve_matrix_free,
)
from wavesimfem._poro.explicit import _SparsePoroBackend, _StructuredMFBackend
from wavesimfem.errors import StabilityBoundError


def _has_cuda() -> bool:
    try:
        from wavesimfem.device import ensure_cuda_dll_directories

        ensure_cuda_dll_directories()
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def _has_gmsh() -> bool:
    try:
        import gmsh  # noqa: F401

        return True
    except Exception:
        return False


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


HAS_CUDA = _has_cuda()
HAS_GMSH = _has_gmsh()
HAS_TORCH = _has_torch()


def _assert_fd_grad(fn: Any, x0: Any, eps: float = 1e-6, tol: float = 1e-5) -> None:
    import torch

    x = x0.clone().detach().requires_grad_(True)
    loss = fn(x)
    loss.backward()
    assert x.grad is not None
    g_ad = x.grad.detach().cpu().numpy().ravel()
    assert np.all(np.isfinite(g_ad))
    g_fd = np.zeros_like(g_ad)
    for idx in range(g_ad.size):
        xp = x0.clone().detach()
        xm = x0.clone().detach()
        xp.view(-1)[idx] += eps
        xm.view(-1)[idx] -= eps
        with torch.no_grad():
            g_fd[idx] = (float(fn(xp).item()) - float(fn(xm).item())) / (2.0 * eps)
    denom = max(float(np.linalg.norm(g_fd)), 1e-30)
    assert float(np.linalg.norm(g_ad - g_fd)) / denom < tol


def _simple_poro(name: str = "po", thickness: float | None = 0.006, **extra: Any) -> dict[str, Any]:
    reg: dict[str, Any] = {
        "name": name,
        "material_model": "poroelastic",
        "Kb": 5.0e9,
        "Ns": 3.0e9,
        "K_grain": 30.0e9,
        "rho_s": 2000.0,
        "phi": 0.40,
        "alpha": 1.5,
        "k0": 1.0e-10,
        "Kf": 2.2e9,
        "rho_f": 1000.0,
        "eta": 1.0e-3,
        "jkd_poles": 0,
    }
    if thickness is not None:
        reg["thickness"] = thickness
    reg.update(extra)
    return reg


@pytest.mark.ci
def test_poro_mpi_3d_stiffness_sponge_px3_no_deadlock_and_precision_validation() -> None:
    """px=3 with x-only stiffness sponge must sync damping flag across ranks (no deadlock)."""
    cfg: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.4, "dt": 5.0e-8, "device": "cpu", "duration": 2e-7},
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.02,
            "absorb_length": 0.01,
            "sensing_width": 0.02,
            "absorb_width": 0.0,
        },
        "absorbing_boundaries": {"beta": 1.0e-7},
        "mesh": {"nx": 6, "nz": 2, "ny_per_region": [2], "degree": 2},
        "structure": {"mode": "1_layer", "single_layer": _simple_poro()},
        "excitation": {
            "f_center": 100e3,
            "source_fy": 1.0,
            "source_x": 0.01,
            "source_z": 0.01,
            "excitation_width": 0.004,
        },
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.002,
            "sensor_pitch": 0.004,
            "sensor_y": 0.003,
            "sensor_z": 0.01,
            "sample_rate": 2e7,
        },
        "postprocess": {"run_postprocess": False},
    }
    m = build_problem(cfg)
    ref = solve_matrix_free(m, device="cpu", quiet=True)
    mpi_res = run_local_mpi_3d(cfg, mpi_grid=(3, 1), device="cpu", quiet=True)
    assert mpi_res.runtime["damping_bound"] > 0.0
    assert ref.runtime["steps"] == ref.runtime["n_steps"] and ref.runtime["fallbacks"] == []
    assert mpi_res.runtime["steps"] == mpi_res.runtime["n_steps"] and isinstance(
        mpi_res.runtime["fallbacks"], list
    )
    p_ref = ref.histories["sensor_data_pressure"]
    p_mpi = mpi_res.histories["sensor_data_pressure"]
    assert float(np.linalg.norm(p_mpi - p_ref) / np.linalg.norm(p_ref)) < 1e-13

    # Precision typo validation in explicit poro solver
    m_bad = build_problem(cfg)
    m_bad.cfg["precision"] = "fp32"
    with pytest.raises(ValueError, match="precision"):
        solve_explicit(m_bad, device="cpu", quiet=True)


@pytest.mark.ci
def test_poro_mpi_3d_post_halo_seam_forcing_parity() -> None:
    """Discontinuous piston source abutting an MPI seam matches serial parity to <1e-13."""
    cfg: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.4, "dt": 5.0e-8, "device": "cpu", "duration": 2e-7},
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.02,
            "absorb_length": 0.0,
            "sensing_width": 0.02,
            "absorb_width": 0.0,
        },
        "mesh": {"nx": 4, "nz": 2, "ny_per_region": [2], "degree": 2},
        "structure": {"mode": "1_layer", "single_layer": _simple_poro()},
        "excitation": {
            "f_center": 100e3,
            "source_fy": 1.0,
            "spatial_profile": "piston",
            "piston_radius": 0.005,
            "source_x": 0.005,  # touches x=0.01 seam from rank 0 only
            "source_z": 0.01,
        },
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.003,
            "sensor_pitch": 0.004,
            "sensor_y": 0.003,
            "sensor_z": 0.01,
            "sample_rate": 2e7,
        },
        "postprocess": {"run_postprocess": False},
    }
    p_ref = solve_matrix_free(build_problem(cfg), device="cpu", quiet=True).histories[
        "sensor_data_pressure"
    ]
    p_mpi = run_local_mpi_3d(cfg, mpi_grid=(2, 1), device="cpu", quiet=True).histories[
        "sensor_data_pressure"
    ]
    assert float(np.linalg.norm(p_mpi - p_ref) / max(float(np.linalg.norm(p_ref)), 1e-30)) < 1e-13


@pytest.mark.ci
def test_poro_explicit_gamma_d_zero_free_damping_guard() -> None:
    """Zero free-DOF damping exits gamma_D power iteration cleanly with gamma_D == 0."""
    cfg: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.4, "device": "cpu", "duration": 2e-7},
        "geometry": {"dimension": 2, "sensing_length": 0.01, "absorb_length": 0.0},
        "mesh": {"nx": 2, "ny_per_region": [1], "degree": 1},
        "structure": {
            "mode": "1_layer",
            "single_layer": _simple_poro(Cv=[10.0, 0.0, 0.0, 10.0, 0.0, 5.0]),
        },
        "excitation": {"f_center": 100e3, "source_fy": 1.0, "source_x": 0.005},
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.001,
            "sensor_pitch": 0.002,
            "sensor_y": 0.003,
        },
        "postprocess": {"run_postprocess": False},
    }
    m = build_problem(cfg)
    assert m.mf_data is not None
    # Zero all solid free DOFs so M_hat * v * v == 0 -> vn == 0.0 must short-circuit cleanly
    m.mf_data.free_s_grid[:] = 0.0
    m.free_s_mask[:] = 0.0
    bk_mf = _StructuredMFBackend(m, np, is_gpu=False, dtype=np.float64)
    _, gd_mf = bk_mf.compute_stability_bounds()
    assert gd_mf == 0.0

    ops = m.ensure_sparse_operators()
    bk_csr = _SparsePoroBackend(m, ops, np, is_gpu=False, dtype=np.float64)
    _, gd_csr = bk_csr.compute_stability_bounds()
    assert gd_csr == 0.0


@pytest.mark.ci
@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_poro_autograd_2d_aniso_so2_parity_and_grad() -> None:
    """2D anisotropic _kb_from_C_t and _alpha_B_voigt_t match physics.py SO(2) formulas."""
    import torch

    aniso_2d = {
        "name": "aniso",
        "material_model": "poroelastic",
        "thickness": 0.008,
        "C": [22e9, 6e9, 0.0, 14e9, 0.0, 5e9],
        "anisotropic_biot_willis": True,
        "K_grain": 36e9,
        "rho_s": 1900.0,
        "phi": 0.4,
        "alpha": 1.5,
        "k0": 2e-10,
        "Kf": 2.25e9,
        "rho_f": 1000.0,
        "eta": 1e-3,
        "jkd_poles": 2,
    }
    cfg: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.4, "dt": 5e-8, "device": "cpu", "duration": 5e-7},
        "geometry": {"dimension": 2, "sensing_length": 0.02, "absorb_length": 0.0},
        "mesh": {"nx": 6, "ny_per_region": [2], "degree": 2},
        "structure": {"mode": "1_layer", "single_layer": aniso_2d},
        "excitation": {
            "f_center": 100e3,
            "source_fx": 0.3,
            "source_fy": 1.0,
            "source_x": 0.01,
            "excitation_width": 0.004,
        },
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.005,
            "sensor_pitch": 0.005,
            "sensor_y": 0.004,
            "sample_rate": 2e7,
        },
        "postprocess": {"run_postprocess": False},
    }
    m = build_problem(cfg)
    ag = DifferentiableWaveSolver(m, device="cpu", n_steps=10, sample_every=1, checkpoint_every=5)
    cfg_ref = {
        **cfg,
        "solver": {**cfg["solver"], "dt": ag.dt, "duration": ag.n_steps * ag.dt},
        "sensors": {**cfg["sensors"], "sample_rate": 1.0 / ag.dt},
    }
    ref = solve_matrix_free(build_problem(cfg_ref), device="cpu", quiet=True).histories[
        "sensor_data_pressure"
    ]
    with torch.no_grad():
        y_def = ag.forward().numpy()
        y_vs = ag.forward(voigt_scale=torch.ones((1, 6), dtype=torch.float64)).numpy()
    assert float(np.linalg.norm(y_def - ref) / np.linalg.norm(ref)) < 1e-13
    assert float(np.linalg.norm(y_vs - ref) / np.linalg.norm(ref)) < 1e-13

    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(ag.forward(voigt_scale=x) ** 2),
        torch.tensor([[1.04, 0.96, 1.0, 1.03, 1.0, 0.97]], dtype=torch.float64),
        eps=1e-6,
    )


@pytest.mark.ci
@pytest.mark.skipif(not (HAS_TORCH and HAS_GMSH), reason="PyTorch and Gmsh required")
def test_poro_autograd_unstructured_graded_voigt_scale_and_two_region_gas_jca() -> None:
    """Unstructured graded non-uniform voigt_scale and 2-region gas JCA thermal matching."""
    import torch

    # 1. Unstructured graded bone with non-uniform voigt_scale (exact linear Kb(x) basis)
    cfg_ug: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.35, "dt": 3e-8, "device": "cpu", "duration": 3e-7},
        "structure": {
            "mode": "custom_mesh",
            "regions": [
                {
                    "name": "cylinder",
                    "material_model": "poroelastic",
                    "graded": {
                        "coord_bot": -0.005,
                        "coord_top": 0.005,
                        "top": {
                            "phi": 0.06,
                            "alpha": 1.10,
                            "k0": 1.0e-17,
                            "rho_s": 1960.0,
                            "rho_f": 930.0,
                            "eta": 2.0e-3,
                            "Kf": 2.0e9,
                            "K_grain": 36.0e9,
                            "Kb": 14.0e9,
                            "Ns": 5.5e9,
                        },
                        "bottom": {
                            "phi": 0.83,
                            "alpha": 1.05,
                            "k0": 2.0e-9,
                            "rho_s": 1960.0,
                            "rho_f": 930.0,
                            "eta": 2.0e-3,
                            "Kf": 2.0e9,
                            "K_grain": 36.0e9,
                            "Kb": 3.3e9,
                            "Ns": 2.6e9,
                        },
                        "transition": "smooth",
                        "log_moduli": True,
                        "log_permeability": True,
                    },
                },
                {"name": "fluid", "material_model": "fluid", "rho": 1000.0, "c": 1500.0},
            ],
            "parametric": {
                "geometry": "cylinder_in_fluid",
                "radius_cylinder": 0.005,
                "radius_outer": 0.012,
                "h_cylinder": 0.0032,
                "h_fluid": 0.0042,
            },
        },
        "mesh": {
            "source": "parametric_defect",
            "element_type": "triangle",
            "degree": 2,
            "lumping": "cjt",
        },
        "excitation": {
            "source_kind": "pore_volume",
            "source_amplitude": 1e3,
            "source_center": [0.0, 0.0],
            "excitation_width": 0.006,
            "f_center": 250e3,
        },
        "sensors": {"observable": "pressure", "points": [[0.0, 0.0], [0.007, 0.0]]},
        "postprocess": {"run_postprocess": False},
    }
    mug = build_problem(cfg_ug)
    ag_ug = DifferentiableWaveSolver(
        mug, device="cpu", n_steps=8, sample_every=1, checkpoint_every=4
    )
    with torch.no_grad():
        y_st = ag_ug.forward(stiffness_scale=torch.ones((1,), dtype=torch.float64)).numpy()
        y_vs = ag_ug.forward(voigt_scale=torch.ones((1, 6), dtype=torch.float64)).numpy()
    assert float(np.linalg.norm(y_vs - y_st) / np.linalg.norm(y_st)) < 1e-13
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(ag_ug.forward(voigt_scale=x) ** 2),
        torch.tensor([[1.08, 0.92, 1.0, 1.05, 1.0, 0.95]], dtype=torch.float64),
        eps=1e-6,
    )

    # 2. Two-region unstructured gas JCA with max_frequency > 3 * f_center
    foam1 = {
        "name": "cylinder",
        "material_model": "poroelastic",
        "Kb": 1.5e5,
        "Ns": 0.8e5,
        "K_grain": 3e6,
        "rho_s": 800.0,
        "phi": 0.95,
        "alpha": 1.1,
        "Rf": 8000.0,
        "Lv": 1.2e-4,
        "Lt": 2.0e-4,
        "rho_f": 1.21,
        "eta": 1.84e-5,
        "gamma": 1.4,
        "P0": 1.01325e5,
        "Pr": 0.71,
        "jkd_poles": 2,
        "jkd_thermal_poles": 3,
    }
    foam2 = {**foam1, "name": "fluid", "Lt": 4.5e-4, "phi": 0.90, "Rf": 12000.0}
    cfg_th: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.4, "dt": 5e-7, "device": "cpu", "duration": 5e-6},
        "structure": {
            "mode": "custom_mesh",
            "regions": [foam1, foam2],
            "parametric": {
                "geometry": "cylinder_in_fluid",
                "radius_cylinder": 0.01,
                "radius_outer": 0.025,
                "h_cylinder": 0.006,
                "h_fluid": 0.008,
            },
        },
        "mesh": {
            "source": "parametric_defect",
            "element_type": "triangle",
            "degree": 2,
            "lumping": "cjt",
            "max_frequency": 40e3,
        },
        "excitation": {
            "source_kind": "pore_volume",
            "source_region": "cylinder",
            "source_amplitude": 1e2,
            "source_center": [0.0, 0.0],
            "excitation_width": 0.01,
            "f_center": 5e3,
        },
        "sensors": {
            "observable": "pressure",
            "points": [[0.0, 0.0], [0.015, 0.0]],
            "sample_rate": 2e6,
        },
        "postprocess": {"run_postprocess": False},
    }
    mth = build_problem(cfg_th)
    agth = DifferentiableWaveSolver(
        mth, device="cpu", n_steps=10, sample_every=1, checkpoint_every=5
    )
    assert agth._poro.n_th_groups == 2
    for reg in mth.summary["all_regions"]:
        gi = agth._poro._match_thermal_group(
            float(reg["inv_omega_t"]),
            int(reg["jkd_thermal_poles"]),
            float(reg.get("gamma") or 1.4),
            reg.get("jkd_f_band"),
            quantize=False,
        )
        assert gi >= 0
    cfg_th_ref = {
        **cfg_th,
        "solver": {**cfg_th["solver"], "dt": agth.dt, "duration": agth.n_steps * agth.dt},
        "sensors": {**cfg_th["sensors"], "sample_rate": 1.0 / agth.dt},
    }
    ref_th = solve_matrix_free(build_problem(cfg_th_ref), device="cpu", quiet=True).histories[
        "sensor_data_pressure"
    ]
    with torch.no_grad():
        yth = agth.forward().numpy()
    assert float(np.linalg.norm(yth - ref_th) / np.linalg.norm(ref_th)) < 1e-13
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(agth._poro.forward(porosity_scale=x) ** 2),
        torch.tensor([0.96, 1.03], dtype=torch.float64),
        eps=1e-6,
    )


@pytest.mark.ci
@pytest.mark.skipif(not (HAS_TORCH and HAS_GMSH), reason="PyTorch and Gmsh required")
def test_poro_autograd_unstructured_radiation_bc_phase_dispatch_and_noise_floor() -> None:
    """Shared outer group in acoustic_boundaries & pore_boundaries matches model.py without double-counting."""
    import torch

    cfg_rad: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.4, "dt": 4e-8, "device": "cpu", "duration": 4e-7},
        "structure": {
            "mode": "custom_mesh",
            "regions": [
                _simple_poro("cylinder", thickness=None),
                {"name": "fluid", "material_model": "fluid", "rho": 1000.0, "c": 1500.0},
            ],
            "parametric": {
                "geometry": "cylinder_in_fluid",
                "radius_cylinder": 0.005,
                "radius_outer": 0.012,
                "h_cylinder": 0.0032,
                "h_fluid": 0.0042,
            },
        },
        "acoustic_boundaries": {"outer": "radiation"},
        "pore_boundaries": {"outer": "radiation"},
        "mesh": {
            "source": "parametric_defect",
            "element_type": "triangle",
            "degree": 2,
            "lumping": "cjt",
        },
        "excitation": {
            "source_kind": "pore_volume",
            "source_amplitude": 1e3,
            "source_center": [0.0, 0.0],
            "excitation_width": 0.006,
            "f_center": 250e3,
        },
        "sensors": {"observable": "pressure", "points": [[0.0, 0.0], [0.008, 0.0]]},
        "postprocess": {"run_postprocess": False},
    }
    m = build_problem(cfg_rad)
    ag = DifferentiableWaveSolver(m, device="cpu", n_steps=10, sample_every=1, checkpoint_every=5)
    assert ag._poro._u_has_rad is True
    cfg_ref = {
        **cfg_rad,
        "solver": {**cfg_rad["solver"], "dt": ag.dt, "duration": ag.n_steps * ag.dt},
        "sensors": {**cfg_rad["sensors"], "sample_rate": 1.0 / ag.dt},
    }
    ref = solve_matrix_free(build_problem(cfg_ref), device="cpu", quiet=True).histories[
        "sensor_data_pressure"
    ]
    with torch.no_grad():
        y = ag.forward().numpy()
    assert float(np.linalg.norm(y - ref) / np.linalg.norm(ref)) < 1e-13
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(ag.forward(fluid_bulk_scale=x) ** 2),
        torch.tensor([1.02, 0.97], dtype=torch.float64),
        eps=1e-6,
    )

    # Sponge-only model without radiation BCs must not trip _s_has_rad from FP subtraction noise
    cfg_sp: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.4, "device": "cpu", "duration": 2e-7},
        "geometry": {"dimension": 2, "sensing_length": 0.01, "absorb_length": 0.004},
        "absorbing_boundaries": {"alpha": 1.0e5},
        "mesh": {"nx": 4, "ny_per_region": [2], "degree": 2},
        "structure": {"mode": "1_layer", "single_layer": _simple_poro()},
        "excitation": {"f_center": 100e3, "source_fy": 1.0, "source_x": 0.005},
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.001,
            "sensor_pitch": 0.002,
            "sensor_y": 0.003,
        },
        "postprocess": {"run_postprocess": False},
    }
    ag_sp = DifferentiableWaveSolver(build_problem(cfg_sp), device="cpu", n_steps=4, sample_every=2)
    assert ag_sp._poro._s_has_rad is False


@pytest.mark.ci
@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_poro_autograd_validate_trial_positivity_auxetic_and_cholesky() -> None:
    """_validate_poro_trial rejects non-positive rho_hat / 1/M, bounds auxetic lame_scale, and checks precision."""
    import torch

    from wavesimfem._poro.autograd import _cholesky_solve_from_L_t, _cholesky_spd_t

    # High-porosity bone where small tortuosity_scale drives rho_hat <= 0 and small grain_bulk_scale drives Kb >= K_grain
    cfg_po: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.4, "device": "cpu", "duration": 2e-7},
        "geometry": {"dimension": 2, "sensing_length": 0.01, "absorb_length": 0.0},
        "mesh": {"nx": 3, "ny_per_region": [1], "degree": 1},
        "structure": {
            "mode": "1_layer",
            "single_layer": _simple_poro(phi=0.80, alpha=1.05, Kb=2.5e9, Ns=1.2e9, K_grain=15e9),
        },
        "excitation": {"f_center": 100e3, "source_fy": 1.0, "source_x": 0.005},
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.001,
            "sensor_pitch": 0.002,
            "sensor_y": 0.003,
        },
        "postprocess": {"run_postprocess": False},
    }
    m = build_problem(cfg_po)
    with pytest.raises(ValueError, match="precision"):
        DifferentiableWaveSolver(m, device="cpu", precision="fp32", n_steps=4, sample_every=2)

    ag = DifferentiableWaveSolver(m, device="cpu", n_steps=4, sample_every=2)
    with pytest.raises(StabilityBoundError, match="rho_hat"):
        ag._poro.forward(tortuosity_scale=torch.tensor([0.5], dtype=torch.float64))
    with pytest.raises(StabilityBoundError, match="grain bulk modulus"):
        ag._poro.forward(grain_bulk_scale=torch.tensor([0.15], dtype=torch.float64))

    # Auxetic frame (nu = -0.3 -> lam_0 < 0): lame_scale=[5.0, 1.0] reduces bulk modulus to negative -> rejected
    cfg_aux: dict[str, Any] = {
        **cfg_po,
        "structure": {
            "mode": "1_layer",
            "single_layer": _simple_poro(Kb=1.0e9, Ns=3.0e9, K_grain=30.0e9, phi=0.30),
        },
    }
    ag_aux = DifferentiableWaveSolver(
        build_problem(cfg_aux), device="cpu", n_steps=4, sample_every=2
    )
    assert float(ag_aux._poro._sreg_lam0_np[0]) < 0.0
    with pytest.raises(StabilityBoundError, match="Non-positive-definite Lame"):
        ag_aux.forward(lame_scale=torch.tensor([[3.0, 1.0]], dtype=torch.float64))

    # Pure-PyTorch cuBLAS-free Cholesky accuracy & gradient check (both unbatched and batched)
    A0 = torch.tensor([[5.0, -1.2, 0.3], [-1.2, 4.5, -0.8], [0.3, -0.8, 3.8]], dtype=torch.float64)
    b0 = torch.tensor([1.5, -2.0, 0.7], dtype=torch.float64)
    sol = _cholesky_solve_from_L_t(_cholesky_spd_t(A0), b0)
    ref_sol = np.linalg.solve(A0.numpy(), b0.numpy())
    assert float(np.linalg.norm(sol.numpy() - ref_sol)) < 1e-14
    A_batch = torch.stack([A0, 1.3 * A0 + 0.2 * torch.eye(3, dtype=torch.float64)], dim=0)
    b_batch = torch.stack([b0, -0.5 * b0], dim=0)
    sol_b = _cholesky_solve_from_L_t(_cholesky_spd_t(A_batch), b_batch)
    ref_b = np.linalg.solve(A_batch.numpy(), b_batch.numpy()[..., None])[..., 0]
    assert float(np.linalg.norm(sol_b.numpy() - ref_b)) < 1e-14
    _assert_fd_grad(
        lambda b: 0.5 * torch.sum(_cholesky_solve_from_L_t(_cholesky_spd_t(A_batch), b) ** 2),
        b_batch,
        eps=1e-6,
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not (HAS_CUDA and HAS_TORCH and HAS_GMSH), reason="CUDA, PyTorch, and Gmsh required"
)
def test_poro_autograd_unstructured_spmm_and_cholesky_cuda_after_cupy() -> None:
    """Unstructured SpMV & Cholesky backward on CUDA stay cuBLAS-free even after CuPy initializes CUDA."""
    import cupy as cp

    # Trigger CuPy CUDA initialization BEFORE PyTorch autograd backward (reproduces Windows DLL conflict)
    _ = float(cp.sum(cp.ones((4, 4), dtype=cp.float64)))

    import torch

    from wavesimfem._poro.autograd import _cholesky_solve_from_L_t, _cholesky_spd_t

    A0 = torch.tensor(
        [[5.0, -1.2, 0.3], [-1.2, 4.5, -0.8], [0.3, -0.8, 3.8]], dtype=torch.float64, device="cuda"
    )
    b0 = torch.tensor([1.5, -2.0, 0.7], dtype=torch.float64, device="cuda")
    _assert_fd_grad(
        lambda b: 0.5 * torch.sum(_cholesky_solve_from_L_t(_cholesky_spd_t(A0), b) ** 2),
        b0,
        eps=1e-6,
    )
    with pytest.raises(torch.linalg.LinAlgError):
        _cholesky_spd_t(torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float64, device="cuda"))

    cfg_u: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2.0e-6},
        "structure": {
            "mode": "custom_mesh",
            "regions": [
                _simple_poro(
                    "cylinder",
                    thickness=None,
                    alpha=[1.2, 2.0],
                    k0=[4.0e-10, 1.0e-10],
                    pore_angle_deg=25.0,
                    anisotropic_biot_willis=True,
                    jkd_poles=2,
                ),
                {"name": "fluid", "material_model": "fluid", "rho": 1000.0, "c": 1500.0},
            ],
            "parametric": {
                "geometry": "cylinder_in_fluid",
                "radius_cylinder": 0.005,
                "radius_outer": 0.012,
                "h_cylinder": 0.0032,
                "h_fluid": 0.0042,
            },
        },
        "pore_interfaces": {"cylinder/fluid": {"mode": "imperfect", "kappa_s": 5.0e-9}},
        "mesh": {
            "source": "parametric_defect",
            "element_type": "triangle",
            "degree": 2,
            "lumping": "cjt",
        },
        "excitation": {
            "source_kind": "pore_volume",
            "source_amplitude": 1e3,
            "source_center": [0.0, 0.0],
            "excitation_width": 0.006,
            "f_center": 250e3,
        },
        "sensors": {"observable": "pressure", "points": [[0.0, 0.0], [0.007, 0.0]]},
        "postprocess": {"run_postprocess": False},
    }
    sug = DifferentiableWaveSolver(
        build_problem(cfg_u), device="cuda", n_steps=10, sample_every=2, checkpoint_every=5
    )
    tdt, tdev = sug._poro.t_dtype, sug._poro.t_device
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(sug.forward(voigt_scale=x) ** 2),
        torch.tensor([[1.03, 0.97, 1.0, 1.05, 1.0, 0.96]], dtype=tdt, device=tdev),
        eps=1e-5,
    )


@pytest.mark.ci
@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_poro_autograd_graded_validate_trial_and_uncoalesced_spmm() -> None:
    """Graded trial validation checks interior & endpoints; _spmm_vec coalesces raw COO tensors."""
    import torch

    from wavesimfem._poro.autograd import _spmm_vec

    # 1. Graded stiffness where midpoint is SPD but bottom is indefinite under voigt_scale/lame_scale
    cfg_stiff: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.4, "device": "cpu", "duration": 2e-7},
        "geometry": {"dimension": 2, "sensing_length": 0.01, "absorb_length": 0.0},
        "mesh": {"nx": 2, "ny_per_region": [2], "degree": 1},
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "g_stiff",
                "material_model": "poroelastic",
                "thickness": 0.006,
                "graded": {
                    "top": _simple_poro(thickness=None, Kb=6.0e9, Ns=5.0e9, K_grain=36.0e9),
                    "bottom": _simple_poro(thickness=None, Kb=10.0e9, Ns=1.0e9, K_grain=36.0e9),
                    "transition": "linear",
                    "log_moduli": False,
                },
            },
        },
        "excitation": {"f_center": 100e3, "source_fy": 1.0, "source_x": 0.005},
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.001,
            "sensor_pitch": 0.002,
            "sensor_y": 0.003,
        },
        "postprocess": {"run_postprocess": False},
    }
    ag_st = DifferentiableWaveSolver(
        build_problem(cfg_stiff), device="cpu", n_steps=4, sample_every=2
    )
    with pytest.raises(StabilityBoundError, match="Non-positive-definite Voigt"):
        ag_st.forward(
            voigt_scale=torch.tensor([[1.0, 1.25, 1.0, 1.0, 1.0, 1.0]], dtype=torch.float64)
        )
    with pytest.raises(StabilityBoundError, match="Non-positive-definite Lame"):
        ag_st.forward(lame_scale=torch.tensor([[-0.3, 1.0]], dtype=torch.float64))

    # 2. Graded Biot storage where endpoints s=0,1 have inv_M > 0 but interior s=0.5 has inv_M <= 0
    cfg_invm: dict[str, Any] = {
        **cfg_stiff,
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "g_invm",
                "material_model": "poroelastic",
                "thickness": 0.006,
                "graded": {
                    "top": _simple_poro(
                        thickness=None, phi=0.25, Kb=27.0e9, Ns=5.0e9, K_grain=48.0e9, Kf=256.0e9
                    ),
                    "bottom": _simple_poro(
                        thickness=None, phi=0.75, Kb=2.5e9, Ns=1.0e9, K_grain=16.0e9, Kf=256.0e9
                    ),
                    "transition": "linear",
                    "log_moduli": False,
                },
            },
        },
    }
    ag_im = DifferentiableWaveSolver(
        build_problem(cfg_invm), device="cpu", n_steps=4, sample_every=2
    )
    with pytest.raises(StabilityBoundError, match="non-positive Biot storage"):
        ag_im.forward(stiffness_scale=torch.tensor([1.4], dtype=torch.float64))

    # 3. Uncoalesced raw sparse COO tensor with duplicate entries and requires_grad=True
    idx = torch.tensor([[0, 0, 1], [1, 1, 0]], dtype=torch.int64)
    vals0 = torch.tensor([2.0, 3.0, 1.5], dtype=torch.float64)
    vec0 = torch.tensor([4.0, -2.0], dtype=torch.float64)
    raw = torch.sparse_coo_tensor(idx, vals0, (2, 2))
    assert not raw.is_coalesced()
    y = _spmm_vec(raw, vec0)
    expected = torch.tensor([5.0 * (-2.0), 1.5 * 4.0], dtype=torch.float64)
    assert float(torch.linalg.norm(y - expected)) < 1e-14
    _assert_fd_grad(
        lambda v: 0.5 * torch.sum(_spmm_vec(torch.sparse_coo_tensor(idx, v, (2, 2)), vec0) ** 2),
        vals0,
        eps=1e-6,
    )
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(_spmm_vec(torch.sparse_coo_tensor(idx, vals0, (2, 2)), x) ** 2),
        vec0,
        eps=1e-6,
    )


@pytest.mark.ci
@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_poro_autograd_cholesky_fail_loud_thermal_nan_and_spmm_pre_coalesced() -> None:
    """Cholesky fails loudly on non-SPD/singular/non-finite inputs; thermal NaN returns -1; pre-coalesced SpMV matches FD."""
    import scipy.sparse as sp
    import torch

    from wavesimfem._poro.autograd import (
        _cholesky_solve_from_L_t,
        _cholesky_spd_t,
        _LinearCombSparseOp,
        _spmm_vec,
    )

    bad_mats = [
        -2.0 * torch.eye(2, dtype=torch.float64),
        torch.tensor([[1.0, 2.0], [2.0, 1.0]], dtype=torch.float64),
        torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float64),
        torch.tensor([[1.0, 1.0 - 1e-16], [1.0 - 1e-16, 1.0 - 2e-16]], dtype=torch.float64),
        torch.zeros((2, 2), dtype=torch.float64),
        torch.tensor([[1.0, float("nan")], [float("nan"), 1.0]], dtype=torch.float64),
        torch.tensor([[float("inf"), 0.0], [0.0, 1.0]], dtype=torch.float64),
        torch.stack(
            [
                torch.tensor([[3.0, 0.5], [0.5, 2.0]], dtype=torch.float64),
                torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float64),
            ],
            dim=0,
        ),
    ]
    for mat in bad_mats:
        with pytest.raises(torch.linalg.LinAlgError):
            _cholesky_spd_t(mat)

    # Empty m == 0 batch edge case
    A_empty = torch.empty((2, 0, 0), dtype=torch.float64)
    b_empty = torch.empty((2, 0), dtype=torch.float64)
    L_empty = _cholesky_spd_t(A_empty)
    x_empty = _cholesky_solve_from_L_t(L_empty, b_empty)
    assert L_empty.shape == (2, 0, 0)
    assert x_empty.shape == (2, 0)

    # Non-finite inv_omega_t in _match_thermal_group returns -1 cleanly
    cfg_m: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.4, "device": "cpu", "duration": 2e-7},
        "geometry": {"dimension": 2, "sensing_length": 0.01, "absorb_length": 0.0},
        "mesh": {"nx": 2, "ny_per_region": [1], "degree": 1},
        "structure": {"mode": "1_layer", "single_layer": _simple_poro()},
        "excitation": {"f_center": 100e3, "source_fy": 1.0, "source_x": 0.005},
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.001,
            "sensor_pitch": 0.002,
            "sensor_y": 0.003,
        },
        "postprocess": {"run_postprocess": False},
    }
    ag_m = DifferentiableWaveSolver(build_problem(cfg_m), device="cpu", n_steps=4, sample_every=2)
    for bad_inv_wt in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0):
        assert ag_m._poro._match_thermal_group(bad_inv_wt, 2, 1.4, None, quantize=True) == -1

    # Pre-coalesced _LinearCombSparseOp / _CombinedSparseCOO forward + backward AD vs FD
    A1 = sp.csr_matrix(np.array([[2.0, -1.0, 0.0], [0.5, 3.0, -0.5], [0.0, 1.0, 4.0]]))
    A2 = sp.csr_matrix(np.array([[0.0, 1.5, -2.0], [1.0, 0.0, 0.5], [-1.0, 0.0, 2.0]]))
    lin_op = _LinearCombSparseOp([A1, A2], (3, 3), torch.device("cpu"), torch.float64)
    w0 = torch.tensor([1.3, -0.7], dtype=torch.float64)
    x0 = torch.tensor([0.5, -1.2, 2.1], dtype=torch.float64)
    comb = lin_op.combine([w0[0], w0[1]])
    y_comb = _spmm_vec(comb, x0)
    ref_dense = torch.as_tensor(1.3 * A1.toarray() - 0.7 * A2.toarray(), dtype=torch.float64) @ x0
    assert float(torch.linalg.norm(y_comb - ref_dense)) < 1e-14
    _assert_fd_grad(
        lambda w: 0.5 * torch.sum(_spmm_vec(lin_op.combine([w[0], w[1]]), x0) ** 2), w0, eps=1e-6
    )
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(_spmm_vec(lin_op.combine([w0[0], w0[1]]), x) ** 2), x0, eps=1e-6
    )


@pytest.mark.ci
def test_poro_explicit_fp32_cn_cancellation_validation_overflow_and_bounds() -> None:
    """FP32 CN poles avoid cancellation, bad engine/CFL/dt raise ValueError, and FP32 overflow fails loudly."""
    import warnings
    from types import SimpleNamespace

    from wavesimfem._poro.explicit import _jkd_cn_coeffs, _ThermalPoroState

    # 1. FP32 cancellation-free JKD & gas-JCA thermal CN coefficients at small half_dt * theta = 5e-8
    w_tab64 = np.array([[0.0], [1.25]], dtype=np.float64)
    th_tab64 = np.array([[0.0], [1.0]], dtype=np.float64)
    idx = np.array([1], dtype=np.int32)
    half_dt = 5.0e-8
    w_ck, z_a, z_b = _jkd_cn_coeffs(w_tab64, th_tab64, idx, half_dt, np, np.float32)
    ht_ref = half_dt * 1.0
    b_ref = ht_ref / (1.0 + ht_ref)
    a_ref = (1.0 - ht_ref) / (1.0 + ht_ref)
    assert z_b.dtype == np.float32 and float(z_b[0, 0]) > 0.0
    assert abs(float(z_b[0, 0]) - b_ref) / b_ref < 1e-6
    assert abs(float(z_a[0, 0]) - a_ref) / a_ref < 1e-6
    assert abs(float(w_ck[0, 0]) - 1.25 / (1.0 + ht_ref)) / 1.25 < 1e-6

    th_grp = SimpleNamespace(
        weights=np.array([0.4], dtype=np.float64),
        poles=np.array([1.0], dtype=np.float64),
    )
    th_st = _ThermalPoroState(
        (th_grp,), np.array([[2.0, 3.0]], dtype=np.float32), 2.0 * half_dt, np, np.float32
    )
    assert th_st.active and th_st.D_th_diag is not None
    _, _, a_k_th, b_k_th, _ = th_st._groups[0]
    assert abs(float(a_k_th[0]) - a_ref) / a_ref < 1e-6
    assert abs(float(b_k_th[0]) - b_ref) / b_ref < 1e-6
    assert float(th_st.D_th_diag[0]) > 0.0
    d_ref = 2.0 * (0.4 * 1.0 / (1.0 + ht_ref))
    assert abs(float(th_st.D_th_diag[0]) - d_ref) / d_ref < 1e-6

    # 2. Invalid engine, CFL, and dt validation in solve_explicit & run_local_mpi_3d
    cfg_val: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.4, "device": "cpu", "duration": 2e-7},
        "geometry": {"dimension": 2, "sensing_length": 0.01, "absorb_length": 0.0},
        "mesh": {"nx": 2, "ny_per_region": [1], "degree": 1},
        "structure": {"mode": "1_layer", "single_layer": _simple_poro()},
        "excitation": {"f_center": 100e3, "source_fy": 1.0, "source_x": 0.005},
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.001,
            "sensor_pitch": 0.002,
            "sensor_y": 0.003,
        },
        "postprocess": {"run_postprocess": False},
    }
    m_base = build_problem(cfg_val)
    with pytest.raises(ValueError, match="engine"):
        solve_explicit(m_base, device="cpu", engine="bogus", quiet=True)
    for bad_cfl in (0.0, -0.5, float("nan"), True):
        m_c = build_problem(cfg_val)
        m_c.cfg["CFL"] = bad_cfl
        with pytest.raises(ValueError, match="CFL"):
            solve_explicit(m_c, device="cpu", quiet=True)
    for bad_dt in (0.0, -1e-8, float("nan"), True):
        m_d = build_problem(cfg_val)
        m_d.cfg["dt"] = bad_dt
        with pytest.raises(ValueError, match="dt"):
            solve_explicit(m_d, device="cpu", quiet=True)

    # 3. FP32 stability bounds match FP64 exactly (computed from un-truncated float64 backend)
    bk64 = _StructuredMFBackend(m_base, np, is_gpu=False, dtype=np.float64)
    bk32 = _StructuredMFBackend(m_base, np, is_gpu=False, dtype=np.float32)
    assert bk32.compute_stability_bounds() == bk64.compute_stability_bounds()

    # 4. FP32 overflow (b = eta/k0 = 1e39 > float32 max) raises ValueError cleanly with zero warnings
    cfg_ovf: dict[str, Any] = {
        **cfg_val,
        "solver": {**cfg_val["solver"], "precision": "single"},
        "structure": {"mode": "1_layer", "single_layer": _simple_poro(k0=1.0e-42)},
    }
    m_ovf = build_problem(cfg_ovf)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        with pytest.raises(ValueError, match="FP32"):
            solve_explicit(m_ovf, device="cpu", engine="matrix_free", quiet=True)
        with pytest.raises(ValueError, match="FP32"):
            solve_explicit(m_ovf, device="cpu", engine="csr", quiet=True)
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []

    # 5. 3D MPI validation for bad CFL/dt and FP32 overflow
    cfg_mpi3d: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.4, "device": "cpu", "duration": 2e-7},
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.01,
            "absorb_length": 0.0,
            "sensing_width": 0.01,
            "absorb_width": 0.0,
        },
        "mesh": {"nx": 2, "nz": 2, "ny_per_region": [1], "degree": 1},
        "structure": {"mode": "1_layer", "single_layer": _simple_poro()},
        "excitation": {"f_center": 100e3, "source_fy": 1.0, "source_x": 0.005, "source_z": 0.005},
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.001,
            "sensor_pitch": 0.002,
            "sensor_y": 0.003,
            "sensor_z": 0.005,
        },
        "postprocess": {"run_postprocess": False},
    }
    with pytest.raises(ValueError, match="CFL"):
        run_local_mpi_3d(
            {**cfg_mpi3d, "solver": {**cfg_mpi3d["solver"], "CFL": 0.0}},
            mpi_grid=(2, 1),
            device="cpu",
            quiet=True,
        )
    with pytest.raises(ValueError, match="dt"):
        run_local_mpi_3d(
            {**cfg_mpi3d, "solver": {**cfg_mpi3d["solver"], "dt": float("nan")}},
            mpi_grid=(2, 1),
            device="cpu",
            quiet=True,
        )
    with warnings.catch_warnings(record=True) as caught_mpi:
        warnings.simplefilter("always", RuntimeWarning)
        with pytest.raises(ValueError, match="FP32"):
            run_local_mpi_3d(
                {
                    **cfg_mpi3d,
                    "solver": {**cfg_mpi3d["solver"], "precision": "single"},
                    "structure": {"mode": "1_layer", "single_layer": _simple_poro(k0=1.0e-42)},
                },
                mpi_grid=(2, 1),
                device="cpu",
                quiet=True,
            )
    assert [w for w in caught_mpi if issubclass(w.category, RuntimeWarning)] == []


@pytest.mark.ci
def test_poro_explicit_vtk_finiteness_guard_high_jkd_fp32_and_spd_checks() -> None:
    """VTK export rejects non-finite states; high-theta JKD works in FP32; SPD/imp/F_u guards fail loudly."""
    from types import SimpleNamespace

    from wavesimfem._poro.explicit import (
        _build_imp_2x2_coeffs,
        _invert_spd_batch,
        solve_poro_explicit,
    )
    from wavesimfem.errors import NonFiniteStateError

    cfg_base: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.4, "dt": 4e-8, "device": "cpu", "duration": 2.4e-7},
        "geometry": {"dimension": 2, "sensing_length": 0.012, "absorb_length": 0.0},
        "mesh": {"nx": 3, "ny_per_region": [2], "degree": 1},
        "structure": {"mode": "1_layer", "single_layer": _simple_poro(jkd_poles=1)},
        "excitation": {"f_center": 100e3, "source_fy": 1.0, "source_x": 0.006},
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.002,
            "sensor_pitch": 0.002,
            "sensor_y": 0.003,
        },
        "postprocess": {"run_postprocess": False},
    }

    # 1. VTK finiteness guard on both matrix_free and csr backends (no non-finite snapshots written)
    class _SpyVTKWriter:
        def __init__(self) -> None:
            self.non_finite_written = False
            self.steps: list[int] = []

        def write_step(self, step: int, t_val: float, **fields: Any) -> None:
            self.steps.append(step)
            for arr in fields.values():
                if arr is not None and not np.all(np.isfinite(arr)):
                    self.non_finite_written = True

    for eng in ("matrix_free", "csr"):
        m_nan = build_problem(cfg_base)
        assert m_nan.F_u_vec is not None
        m_nan.F_u_vec = m_nan.F_u_vec.copy()
        m_nan.F_u_vec[m_nan.F_u_vec != 0.0] = 1.0e308
        spy = _SpyVTKWriter()
        with pytest.raises(NonFiniteStateError, match="VTK"):
            solve_poro_explicit(m_nan, device="cpu", engine=eng, quiet=True, vtk_writer=spy)
        assert not spy.non_finite_written
        assert 0 in spy.steps and len(spy.steps) < 6

    # 2. Valid FP32 model whose raw JKD pole frequency exceeds float32 max (3.4e38) succeeds cleanly
    m_hi = build_problem({**cfg_base, "solver": {**cfg_base["solver"], "precision": "single"}})
    m_hi.jkd_groups = [
        SimpleNamespace(
            weights=np.array([0.5], dtype=np.float64),
            poles=np.array([1.0e40], dtype=np.float64),
        )
    ]
    for eng in ("matrix_free", "csr"):
        res_hi = solve_poro_explicit(m_hi, device="cpu", engine=eng, quiet=True)
        assert np.all(np.isfinite(res_hi.histories["sensor_data_pressure"]))

    # 3. _invert_spd_batch fails loudly on non-SPD / singular / non-finite / FP32-overflowing free blocks
    for dim_i in (2, 3):
        free_one = np.ones((1, dim_i), dtype=np.float64)
        free_zero = np.zeros((1, dim_i), dtype=np.float64)
        singular = np.ones((1, dim_i, dim_i), dtype=np.float64)
        # Fully constrained node returns exact zeros cleanly
        z_out = _invert_spd_batch(singular, free_zero, np)
        assert np.all(z_out == 0.0)
        with pytest.raises(ValueError, match=r"singular|positive"):
            _invert_spd_batch(singular, free_one, np)
        neg_mat = -np.eye(dim_i, dtype=np.float64)[None, :, :]
        with pytest.raises(ValueError, match="non-positive"):
            _invert_spd_batch(neg_mat, free_one, np)
        nan_mat = np.eye(dim_i, dtype=np.float64)[None, :, :]
        nan_mat[0, 0, 0] = float("nan")
        with pytest.raises(ValueError, match="non-finite"):
            _invert_spd_batch(nan_mat, free_one, np)
        tiny_f32 = (1.0e-42 * np.eye(dim_i, dtype=np.float64)[None, :, :]).astype(np.float32)
        with pytest.raises(ValueError, match=r"FP32|non-positive"):
            _invert_spd_batch(tiny_f32, free_one.astype(np.float32), np)

    # 4. _build_imp_2x2_coeffs and FP32 F_u overflow fail loudly
    one = np.array([1.0], dtype=np.float64)
    with pytest.raises(ValueError, match="FP32"):
        _build_imp_2x2_coeffs(
            one, one, np.zeros(1), np.zeros(1), np.array([1.0e45]), one, one, 1.0, np, np.float32
        )
    m_fu_ovf = build_problem({**cfg_base, "solver": {**cfg_base["solver"], "precision": "single"}})
    assert m_fu_ovf.F_u_vec is not None
    m_fu_ovf.F_u_vec = m_fu_ovf.F_u_vec.copy()
    m_fu_ovf.F_u_vec[m_fu_ovf.F_u_vec != 0.0] = 1.0e40
    for eng in ("matrix_free", "csr"):
        with pytest.raises(ValueError, match="FP32"):
            solve_poro_explicit(m_fu_ovf, device="cpu", engine=eng, quiet=True)


@pytest.mark.ci
def test_poro_mpi_3d_fp32_aniso_p_and_post_halo_error_sync() -> None:
    """3D MPI anisotropic-pore FP32 runs cleanly on valid models and syncs FP32 errors without deadlock."""
    cfg_3d: dict[str, Any] = {
        "solver": {
            "type": "explicit",
            "precision": "single",
            "CFL": 0.4,
            "dt": 4e-8,
            "device": "cpu",
            "duration": 2e-7,
        },
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.012,
            "absorb_length": 0.0,
            "sensing_width": 0.012,
            "absorb_width": 0.0,
        },
        "mesh": {"nx": 2, "nz": 2, "ny_per_region": [1], "degree": 1},
        "structure": {
            "mode": "1_layer",
            "single_layer": _simple_poro(
                alpha=[1.5, 2.0, 1.8],
                k0=[2e-10, 1e-10, 3e-10],
                pore_angle_deg=20.0,
                jkd_poles=1,
            ),
        },
        "excitation": {"f_center": 100e3, "source_fy": 1.0, "source_x": 0.006, "source_z": 0.006},
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.002,
            "sensor_pitch": 0.004,
            "sensor_y": 0.003,
            "sensor_z": 0.006,
        },
        "postprocess": {"run_postprocess": False},
    }
    res_ok = run_local_mpi_3d(cfg_3d, mpi_grid=(2, 1), device="cpu", quiet=True)
    assert np.all(np.isfinite(res_ok.histories["sensor_data_pressure"]))

    # Post-halo FP32 overflow in imperfect membrane kappa_s synchronizes cleanly across ranks (no deadlock)
    fl = {"name": "fl", "material_model": "fluid", "thickness": 0.006, "rho": 1000.0, "c": 1480.0}
    cfg_imp = {
        **cfg_3d,
        "mesh": {"nx": 2, "nz": 2, "ny_per_region": [1, 1], "degree": 1},
        "structure": {"mode": "multilayer", "layers": [fl, _simple_poro()]},
        "pore_interfaces": {"fl/po": {"mode": "imperfect", "kappa_s": 1.0e52}},
    }
    with pytest.raises(ValueError, match="FP32"):
        run_local_mpi_3d(cfg_imp, mpi_grid=(2, 1), device="cpu", quiet=True)


@pytest.mark.ci
@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_poro_autograd_duplicate_region_names_validation_waveform_and_fused_sponge() -> None:
    """Duplicate layered region names map positionally; init/waveform validate inputs; fused sponge matches MF & FD."""
    import torch

    from wavesimfem._poro.autograd import PoroDifferentiableDelegate

    po_bot = _simple_poro("bone", thickness=0.004, phi=0.40)
    st_mid = {
        "name": "steel",
        "material_model": "isotropic",
        "thickness": 0.004,
        "rho": 7800.0,
        "E": 200e9,
        "nu": 0.3,
    }
    po_top = _simple_poro("bone", thickness=0.004, phi=0.35)

    def _cfg_dup(
        kb0: float = 5e9, ns0: float = 3e9, phi0: float = 0.40, phi2: float = 0.35
    ) -> dict[str, Any]:
        return {
            "solver": {
                "type": "explicit",
                "CFL": 0.4,
                "dt": 2e-8,
                "device": "cpu",
                "duration": 2e-7,
            },
            "geometry": {"dimension": 2, "sensing_length": 0.012, "absorb_length": 0.0},
            "mesh": {"nx": 3, "ny_per_region": [1, 1, 1], "degree": 1},
            "structure": {
                "mode": "multilayer",
                "layers": [
                    {**po_bot, "Kb": kb0, "Ns": ns0, "phi": phi0},
                    st_mid,
                    {**po_top, "phi": phi2},
                ],
            },
            "excitation": {"f_center": 100e3, "source_fy": 1.0, "source_x": 0.006},
            "sensors": {
                "observable": "particle_velocity",
                "n_sensors": 2,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.004,
                "sensor_y": 0.002,  # lies in BOTTOM 'bone' (fi=0, NOT top 'bone' fi=1!)
                "sample_rate": 1.0 / (2 * 2e-8),
            },
            "postprocess": {"run_postprocess": False},
        }

    m0 = build_problem(_cfg_dup())
    ag = DifferentiableWaveSolver(m0, device="cpu", n_steps=10, dt=2e-8, sample_every=2)
    assert ag._poro._s_row_sreg.tolist() == [0, 1, 2]
    assert ag._poro._p_row_freg.tolist() == [0, 1]
    assert ag._poro._sreg_to_freg == [0, -1, 1]
    assert ag._poro._freg_to_sreg == [0, 2]
    assert ag._poro._sensor_freg_t is not None
    assert ag._poro._sensor_freg_t.tolist() == [0, 0]

    # Non-identity scaling of bottom 'bone' (sr=0, fi=0) only must match rebuilt model to <1e-13
    m1 = build_problem(_cfg_dup(kb0=5e9 * 1.2, ns0=3e9 * 1.2, phi0=0.40 * 0.85, phi2=0.35 * 1.10))
    r1 = solve_matrix_free(m1, device="cpu", quiet=True)
    h_keys = [k for k in r1.histories if k.startswith("sensor_data_")]
    ref1 = np.stack([r1.histories[k] for k in h_keys], axis=-1)
    st_sc = torch.tensor([1.2, 1.0, 1.0], dtype=torch.float64)
    phi_sc = torch.tensor([0.85, 1.10], dtype=torch.float64)
    with torch.no_grad():
        out1 = ag.forward(stiffness_scale=st_sc, porosity_scale=phi_sc).cpu().numpy()
    assert float(np.linalg.norm(out1 - ref1) / max(float(np.linalg.norm(ref1)), 1e-30)) < 1e-13
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(ag.forward(porosity_scale=x) ** 2),
        torch.tensor([0.92, 1.05], dtype=torch.float64),
        eps=1e-6,
    )

    # 2D source_waveform must raise ValueError instead of silently flattening
    with pytest.raises(ValueError, match="1D"):
        ag.forward(source_waveform=torch.ones((4, 4), dtype=torch.float64))

    # Validation in DifferentiableWaveSolver / PoroDifferentiableDelegate.__init__
    with pytest.raises(ValueError, match="parameterization"):
        DifferentiableWaveSolver(m0, device="cpu", n_steps=4, parameterization="bogus")
    for kw in (
        {"dt": float("nan")},
        {"dt": -1e-8},
        {"dt": True},
        {"cfl": 0.0},
        {"cfl": True},
        {"n_steps": True},
        {"n_steps": 2.5},
        {"sample_every": 0},
        {"checkpoint_every": True},
        {"max_stiffness_scale": 0.0},
    ):
        with pytest.raises(ValueError):
            PoroDifferentiableDelegate(m0, device="cpu", **kw)
    m_bad_cfl = build_problem(_cfg_dup())
    m_bad_cfl.cfg["dt"] = None
    m_bad_cfl.cfg["CFL"] = 0.0
    with pytest.raises(ValueError, match="cfl"):
        PoroDifferentiableDelegate(m_bad_cfl, device="cpu", n_steps=4)

    # Zero spectral radius raises StabilityBoundError instead of ZeroDivisionError
    m_zero = build_problem(_cfg_dup())
    assert m_zero.mf_data is not None
    m_zero.mf_data.free_s_grid = np.zeros_like(m_zero.mf_data.free_s_grid)
    m_zero.mf_data.free_p_grid = np.zeros_like(m_zero.mf_data.free_p_grid)
    with pytest.raises(StabilityBoundError, match="zero spectral radius"):
        PoroDifferentiableDelegate(m_zero, device="cpu", n_steps=4)

    # Fused stiffness-sponge contraction in _solid_internal_t matches MF parity & FD gradient
    cfg_sp: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.4, "dt": 4e-8, "device": "cpu", "duration": 2.4e-7},
        "geometry": {"dimension": 2, "sensing_length": 0.012, "absorb_length": 0.006},
        "absorbing_boundaries": {"alpha": 2.0e4, "beta": 1.0e-7},
        "mesh": {"nx": 4, "ny_per_region": [2], "degree": 1},
        "structure": {"mode": "1_layer", "single_layer": _simple_poro()},
        "excitation": {"f_center": 100e3, "source_fy": 1.0, "source_x": 0.006},
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.002,
            "sensor_pitch": 0.003,
            "sensor_y": 0.003,
            "sample_rate": 1.0 / (2 * 4e-8),
        },
        "postprocess": {"run_postprocess": False},
    }
    m_sp = build_problem(cfg_sp)
    r_sp = solve_matrix_free(m_sp, device="cpu", quiet=True)
    ag_sp = DifferentiableWaveSolver(
        m_sp,
        device="cpu",
        n_steps=r_sp.runtime["n_steps"],
        dt=r_sp.runtime["dt"],
        sample_every=r_sp.runtime["sample_stride"],
    )
    ref_sp = r_sp.histories["sensor_data_pressure"]
    with torch.no_grad():
        y_sp = ag_sp.forward().cpu().numpy()
    assert float(np.linalg.norm(y_sp - ref_sp) / max(float(np.linalg.norm(ref_sp)), 1e-30)) < 1e-13
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(ag_sp.forward(stiffness_scale=x) ** 2),
        torch.tensor([1.08], dtype=torch.float64),
        eps=1e-6,
    )
