"""Phase 4 3D differentiable wave solver (DifferentiableWaveSolver) V&V gates.

Covers V&V Gate V1.6:
  - Exact 3D structured region-basis partition of unity (scalar, isotropic, 21-Voigt)
  - Central-FD gradcheck < 1e-6 on CPU and CUDA GPU (zero-copy DLPack) across:
      * 3D structured coupled Q1/Q2 (scalar, isotropic Lame, 21-Voigt, viscoelastic,
        sponge, radiation, 3-component displacement & particle_velocity, source_waveform)
      * 3D unstructured coupled Tet15 (scalar & isotropic Lame, pressure & 3-comp pvel)
  - Validation guards (subcycling, implicit, rkl2_split, parameterization mismatch, out_of_box)
  - Toy 3D L-BFGS inverse recovery of solid stiffness + density to < 1%
"""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np
import pytest

from wavesimfem.autograd import DifferentiableWaveSolver, StabilityBoundError
from wavesimfem.config import parse_and_resolve_config
from wavesimfem.constitutive_3d import (
    bunge_zxz_rotation_matrix,
    isotropic_voigt_3d,
    rotate_voigt_3d,
)
from wavesimfem.device import CPU_DEVICE, select_device
from wavesimfem.solvers import build_problem
from wavesimfem.sparse_ops import (
    assemble_region_basis,
    assemble_sparse_operators,
    coupled_lanczos_bounds_from_sparse,
)

torch = pytest.importorskip("torch")

HAS_CUDA = select_device("auto", log_func=None).is_gpu and torch.cuda.is_available()
HAS_GMSH = importlib.util.find_spec("gmsh") is not None
_DEVICE_PARAMS = ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)] if HAS_CUDA else ["cpu"]


def _coupled_3d_cfg(
    *,
    degree: int = 1,
    observable: str = "displacement",
    anisotropic: bool = False,
    visco: bool = True,
    sponge: bool = True,
    nx: int = 4,
    ny_s: int = 2,
    ny_f: int = 2,
    nz: int = 4,
) -> dict[str, Any]:
    C_base = isotropic_voigt_3d(6.0e9, 0.33)
    if anisotropic:
        C_ortho = C_base.copy()
        C_ortho[0, 0] *= 1.35
        C_ortho[1, 1] *= 0.90
        C_ortho[2, 2] *= 1.15
        C_ortho[3, 3] *= 0.85
        C_ortho[4, 4] *= 1.10
        C_mat = rotate_voigt_3d(C_ortho, bunge_zxz_rotation_matrix(25.0, 18.0, 12.0))
        solid_layer: dict[str, Any] = {
            "name": "plate",
            "thickness": 0.003,
            "rho": 1400.0,
            "material_model": "viscoelastic" if visco else "anisotropic",
            "C": C_mat.tolist(),
        }
    else:
        solid_layer = {
            "name": "plate",
            "thickness": 0.003,
            "rho": 1400.0,
            "material_model": "viscoelastic" if visco else "isotropic",
        }
        if visco:
            solid_layer["C"] = C_base.tolist()
        else:
            solid_layer["E"] = 6.0e9
            solid_layer["nu"] = 0.33
    if visco:
        solid_layer["Cv"] = isotropic_voigt_3d(150.0, 0.30).tolist()

    raw: dict[str, Any] = {
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.010,
            "absorb_length": 0.003 if sponge else 0.0,
            "sensing_width": 0.010,
            "absorb_width": 0.003 if sponge else 0.0,
        },
        "structure": {
            "mode": "N_layers",
            "layers": [
                solid_layer,
                {
                    "name": "water",
                    "thickness": 0.004,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c_fluid": 1500.0,
                },
            ],
        },
        "solid_boundaries": {"left": "roller_x", "back": "roller_z"},
        "acoustic_boundaries": {"top": "radiation", "right": "radiation", "front": "radiation"},
        "mesh": {"degree": degree, "nx": nx, "nz": nz, "ny_per_region": [ny_s, ny_f]},
        "excitation": {
            "source_kind": "traction",
            "source_type": "ricker",
            "f_center": 450.0e3,
            "traction_max": 1.0e5,
            "source_x": 0.006,
            "source_z": 0.006,
            "excitation_width": 0.0025,
            "source_fx": 0.4,
            "source_fy": 1.0,
            "source_fz": 0.5,
            "source_boundary": "bottom",
        },
        "sensors": {
            "n_sensors": 3,
            "observable": observable,
            "region": "plate" if observable in ("displacement", "velocity") else "water",
            "sensor_y": 0.0015 if observable in ("displacement", "velocity") else 0.005,
            "sensor_offset": 0.001,
            "sensor_pitch": 0.0015,
            "sensor_z": 0.007,
        },
        "absorbing_boundaries": (
            {"alpha": 2.0e4, "beta": 5.0e-9} if sponge else {"alpha": 0.0, "beta": 0.0}
        ),
        "solver": {
            "type": "explicit",
            "integrator": "rk4",
            "CFL": 0.6,
            "duration": 1.0e-6,
        },
        "postprocess": {"run_postprocess": False},
    }
    return parse_and_resolve_config(custom_cfg=raw)


def _tet15_coupled_3d_cfg(*, observable: str = "pressure") -> dict[str, Any]:
    raw: dict[str, Any] = {
        "geometry": {"dimension": 3},
        "mesh": {
            "source": "parametric_defect",
            "element_type": "tet",
            "degree": 2,
            "lumping": "cjt",
            "mesh_size": 0.0045,
        },
        "structure": {
            "mode": "custom_mesh",
            "parametric": {
                "geometry": "irregular_cavity_3d",
                "width": 0.010,
                "height": 0.008,
                "depth": 0.008,
                "interface_amplitude": 0.0005,
            },
            "regions": [
                {
                    "name": "solid",
                    "material_model": "isotropic",
                    "rho": 1400.0,
                    "E": 6.0e9,
                    "nu": 0.33,
                },
                {
                    "name": "fluid",
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c_fluid": 1500.0,
                },
            ],
        },
        "acoustic_boundaries": {"top": "radiation"},
        "excitation": {
            "source_kind": "acoustic_volume",
            "source_type": "ricker",
            "f_center": 400.0e3,
            "source_amplitude": 1.0e8,
            "source_center": [0.005, 0.0046, 0.004],
            "excitation_width": 0.0025,
            "source_region": "fluid",
        },
        "sensors": {
            "observable": observable,
            "points": [[0.003, 0.0050, 0.003], [0.007, 0.0052, 0.005]],
        },
        "absorbing_boundaries": {"type": "none", "alpha": 0.0, "beta": 0.0},
        "solver": {
            "type": "explicit",
            "integrator": "rk4",
            "CFL": 0.5,
            "duration": 1.0e-6,
        },
        "postprocess": {"run_postprocess": False},
    }
    return parse_and_resolve_config(custom_cfg=raw)


def _check_central_fd(
    fn: Any,
    params: dict[str, torch.Tensor],
    *,
    eps_rel: float = 1e-5,
    rtol: float = 1e-6,
    label: str = "",
) -> None:
    """Verify autograd gradients against central finite differences (< rtol)."""
    # Compute autograd gradients
    t_vars = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
    loss = fn(**t_vars)
    loss.backward()
    grads_ad = {k: t_vars[k].grad.detach().cpu().numpy().copy() for k in params}

    # Compare every entry against central finite differences
    with torch.no_grad():
        for name, base_t in params.items():
            base_np = base_t.detach().cpu().numpy()
            g_ad = grads_ad[name]
            g_fd = np.zeros_like(g_ad)
            flat_base = base_np.ravel()
            flat_fd = g_fd.ravel()
            for idx in range(flat_base.size):
                h = eps_rel * max(abs(float(flat_base[idx])), 1.0)
                p_plus = flat_base.copy()
                p_minus = flat_base.copy()
                p_plus[idx] += h
                p_minus[idx] -= h
                kw_p = {k: v.detach().clone() for k, v in params.items()}
                kw_m = {k: v.detach().clone() for k, v in params.items()}
                kw_p[name] = torch.as_tensor(
                    p_plus.reshape(base_np.shape), dtype=base_t.dtype, device=base_t.device
                )
                kw_m[name] = torch.as_tensor(
                    p_minus.reshape(base_np.shape), dtype=base_t.dtype, device=base_t.device
                )
                lp = float(fn(**kw_p).item())
                lm = float(fn(**kw_m).item())
                flat_fd[idx] = (lp - lm) / (2.0 * h)

            denom = max(float(np.linalg.norm(g_fd)), float(np.linalg.norm(g_ad)), 1e-30)
            rel = float(np.linalg.norm(g_ad - g_fd) / denom)
            assert rel < rtol, (
                f"[{label}:{name}] Central-FD grad mismatch {rel:.3e} >= {rtol:.3e}\n"
                f"  AD={g_ad}\n  FD={g_fd}"
            )


# ---------------------------------------------------------------------------
# Gate V1.6 (Unit): Exact 3D Structured Region-Basis Reconstruction
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("parameterization", ["scalar", "isotropic", "voigt"])
def test_v16_3d_structured_region_basis_partition_of_unity(parameterization: str) -> None:
    """Per-region 3D structured CSR basis sums identically to assembled global operators."""
    aniso = parameterization == "voigt"
    cfg = _coupled_3d_cfg(degree=2, anisotropic=aniso, visco=True, sponge=True, nx=3, nz=3)
    model = build_problem(cfg)
    basis = assemble_region_basis(model, parameterization=parameterization)
    ops = basis.ops

    assert len(basis.solid_regions) == 1
    assert len(basis.fluid_regions) == 1
    sr = basis.solid_regions[0]
    fr = basis.fluid_regions[0]

    assert np.max(np.abs(sr.M_L - ops.M_s_lump)) < 1e-13 * np.max(ops.M_s_lump)
    assert np.max(np.abs(fr.M_L - ops.M_p_lump)) < 1e-13 * np.max(ops.M_p_lump)
    assert abs(sr.K - ops.K_s).max() < 1e-12 * abs(ops.K_s).max()
    assert abs(fr.K - ops.K_p).max() < 1e-12 * abs(ops.K_p).max()

    Ds_sum = sr.D_visc + sr.D_msponge + sr.D_ksponge
    Dp_sum = fr.D_msponge + fr.D_ksponge + fr.D_rad
    assert abs(Ds_sum - ops.D_s).max() < 1e-12 * max(abs(ops.D_s).max(), 1.0)
    assert abs(Dp_sum - ops.D_p).max() < 1e-12 * max(abs(ops.D_p).max(), 1.0)

    if parameterization == "scalar":
        assert len(sr.K_voigt_unit) == 0
        assert sr.D_ksponge_voigt_unit is None
    elif parameterization == "isotropic":
        assert len(sr.K_voigt_unit) == 2
        lam0, mu0 = float(sr.D_base[1]), float(sr.D_base[15])
        K_rec = lam0 * sr.K_voigt_unit[0] + mu0 * sr.K_voigt_unit[1]
        assert abs(K_rec - sr.K).max() < 1e-12 * abs(sr.K).max()
        assert sr.D_ksponge_voigt_unit is not None
        Dk_rec = lam0 * sr.D_ksponge_voigt_unit[0] + mu0 * sr.D_ksponge_voigt_unit[1]
        assert abs(Dk_rec - sr.D_ksponge).max() < 1e-12 * max(abs(sr.D_ksponge).max(), 1.0)
    else:
        assert len(sr.K_voigt_unit) == 21
        K_rec = sum(
            (float(sr.D_base[c]) * sr.K_voigt_unit[c] for c in range(21)),
            sr.K * 0.0,
        )
        assert abs(K_rec - sr.K).max() < 1e-12 * abs(sr.K).max()


# ---------------------------------------------------------------------------
# Gate V1.6: 3D Structured Scalar & Isotropic Gradcheck (CPU & CUDA GPU)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("observable", ["displacement", "pressure", "particle_velocity"])
@pytest.mark.parametrize("device_str", _DEVICE_PARAMS)
def test_v16_3d_structured_coupled_scalar_gradcheck(observable: str, device_str: str) -> None:
    """3D Q2 coupled viscoelastic+sponge+radiation scalar adjoint == central FD < 1e-6."""
    cfg = _coupled_3d_cfg(degree=2, observable=observable, visco=True, sponge=True, nx=3, nz=3)
    model = build_problem(cfg)
    dev = CPU_DEVICE if device_str == "cpu" else select_device("cuda:0", log_func=None)
    solver = DifferentiableWaveSolver(
        model,
        device=dev,
        parameterization="scalar",
        n_steps=24,
        sample_every=2,
        checkpoint_every=6,
    )
    t_dev = torch.device("cuda:0" if device_str != "cpu" else "cpu")

    # Deterministic random probe weights for scalar objective J = sum(w * y) + 0.5 * sum(y^2)
    rng = np.random.default_rng(17)
    probe = torch.as_tensor(
        rng.standard_normal(solver._out_shape), dtype=torch.float64, device=t_dev
    )

    # Check output tensor shape includes all 3 components for vector observables
    if observable == "pressure":
        assert solver._out_shape == (solver.n_samples, 3)
    else:
        assert solver._out_shape == (solver.n_samples, 3, 3)

    src_base = torch.as_tensor(
        solver._default_src_table[:, 0, 0] + 1e4 * rng.standard_normal(solver.n_steps),
        dtype=torch.float64,
        device=t_dev,
    )

    def _loss(**kw: torch.Tensor) -> torch.Tensor:
        y = solver(**kw)
        return torch.sum(probe * y) + 0.5 * torch.sum(y * y)

    params = {
        "stiffness_scale": torch.tensor([1.08], dtype=torch.float64, device=t_dev),
        "density_scale": torch.tensor([0.93], dtype=torch.float64, device=t_dev),
        "damping_scale": torch.tensor([1.15], dtype=torch.float64, device=t_dev),
        "fluid_bulk_scale": torch.tensor([1.06], dtype=torch.float64, device=t_dev),
        "fluid_density_scale": torch.tensor([0.95], dtype=torch.float64, device=t_dev),
        "source_waveform": src_base,
    }
    _check_central_fd(_loss, params, rtol=1e-6, label=f"3d_scalar_{observable}_{device_str}")


@pytest.mark.parametrize("device_str", _DEVICE_PARAMS)
def test_v16_3d_structured_isotropic_lame_gradcheck(device_str: str) -> None:
    """3D coupled isotropic (lambda, mu) 2-basis adjoint == central FD < 1e-6 (CPU & GPU)."""
    cfg = _coupled_3d_cfg(degree=1, observable="particle_velocity", visco=False, sponge=True)
    model = build_problem(cfg)
    dev = CPU_DEVICE if device_str == "cpu" else select_device("cuda:0", log_func=None)
    solver = DifferentiableWaveSolver(
        model,
        device=dev,
        parameterization="isotropic",
        n_steps=14,
        sample_every=2,
        checkpoint_every=5,
    )
    assert len(solver.basis.solid_regions[0].K_voigt_unit) == 2
    t_dev = torch.device("cuda:0" if device_str != "cpu" else "cpu")
    rng = np.random.default_rng(29)
    probe = torch.as_tensor(
        rng.standard_normal(solver._out_shape), dtype=torch.float64, device=t_dev
    )

    def _loss_scale(**kw: torch.Tensor) -> torch.Tensor:
        y = solver(**kw)
        return torch.sum(probe * y)

    _check_central_fd(
        _loss_scale,
        {
            "lame_scale": torch.tensor([[1.07, 0.94]], dtype=torch.float64, device=t_dev),
            "fluid_density_scale": torch.tensor([1.05], dtype=torch.float64, device=t_dev),
        },
        rtol=1e-6,
        label=f"3d_lame_scale_{device_str}",
    )

    lame0 = solver._lame_base.copy()
    _check_central_fd(
        _loss_scale,
        {
            "lame_params": torch.as_tensor(
                lame0 * np.array([[0.96, 1.05]]), dtype=torch.float64, device=t_dev
            ),
        },
        rtol=1e-6,
        label=f"3d_lame_params_{device_str}",
    )


# ---------------------------------------------------------------------------
# Gate V1.6: Full 21-Component 3D Anisotropic Voigt Gradcheck (CPU & GPU)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device_str", _DEVICE_PARAMS)
def test_v16_3d_structured_21voigt_gradcheck(device_str: str) -> None:
    """Full 21-entry rotated 3D Voigt adjoint == central FD < 1e-6 on CPU & CUDA GPU."""
    cfg = _coupled_3d_cfg(
        degree=1,
        observable="displacement",
        anisotropic=True,
        visco=True,
        sponge=True,
        nx=3,
        ny_s=2,
        ny_f=1,
        nz=3,
    )
    model = build_problem(cfg)
    dev = CPU_DEVICE if device_str == "cpu" else select_device("cuda:0", log_func=None)
    solver = DifferentiableWaveSolver(
        model,
        device=dev,
        parameterization="voigt",
        n_steps=10,
        sample_every=2,
        checkpoint_every=4,
    )
    assert solver._n_voigt == 21
    t_dev = torch.device("cuda:0" if device_str != "cpu" else "cpu")
    rng = np.random.default_rng(43)
    probe = torch.as_tensor(
        rng.standard_normal(solver._out_shape), dtype=torch.float64, device=t_dev
    )

    def _loss(**kw: torch.Tensor) -> torch.Tensor:
        y = solver(**kw)
        return torch.sum(probe * y)

    vs = np.ones((1, 21), dtype=np.float64) + 0.04 * rng.standard_normal((1, 21))
    _check_central_fd(
        _loss,
        {"voigt_scale": torch.as_tensor(vs, dtype=torch.float64, device=t_dev)},
        rtol=1e-6,
        label=f"3d_voigt21_scale_{device_str}",
    )

    vc = solver._basis_base.copy() * (1.0 + 0.03 * rng.standard_normal((1, 21)))
    _check_central_fd(
        _loss,
        {"voigt_C": torch.as_tensor(vc, dtype=torch.float64, device=t_dev)},
        rtol=1e-6,
        label=f"3d_voigt21_C_{device_str}",
    )


# ---------------------------------------------------------------------------
# Gate V1.6: 3D Unstructured Curved Tet15 Coupled Adjoint (CPU & CUDA GPU)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not HAS_GMSH, reason="gmsh required")
@pytest.mark.parametrize("observable", ["pressure", "particle_velocity"])
@pytest.mark.parametrize("device_str", _DEVICE_PARAMS)
def test_v16_3d_unstructured_tet15_coupled_gradcheck(observable: str, device_str: str) -> None:
    """Curved 3D Tet15 coupled adjoint == central FD < 1e-6 on p and 3-comp particle_velocity."""
    cfg = _tet15_coupled_3d_cfg(observable=observable)
    model = build_problem(cfg)
    assert model.mesh.cell_type == "tet15"
    dev = CPU_DEVICE if device_str == "cpu" else select_device("cuda:0", log_func=None)
    solver = DifferentiableWaveSolver(
        model,
        device=dev,
        parameterization="isotropic",
        n_steps=24,
        sample_every=2,
        checkpoint_every=6,
    )
    t_dev = torch.device("cuda:0" if device_str != "cpu" else "cpu")
    rng = np.random.default_rng(71)
    probe = torch.as_tensor(
        rng.standard_normal(solver._out_shape), dtype=torch.float64, device=t_dev
    )

    src_wave = torch.as_tensor(
        1.0e8 * np.sin(np.linspace(0.3, 2.5, solver.n_steps)),
        dtype=torch.float64,
        device=t_dev,
    )

    def _loss(**kw: torch.Tensor) -> torch.Tensor:
        y = solver(**kw, source_waveform=src_wave)
        return torch.sum(probe * y)

    _check_central_fd(
        _loss,
        {
            "lame_scale": torch.tensor([[1.05, 0.96]], dtype=torch.float64, device=t_dev),
            "density_scale": torch.tensor([0.94], dtype=torch.float64, device=t_dev),
            "fluid_bulk_scale": torch.tensor([1.07], dtype=torch.float64, device=t_dev),
            "fluid_density_scale": torch.tensor([0.95], dtype=torch.float64, device=t_dev),
        },
        rtol=1e-6,
        label=f"3d_tet15_{observable}_{device_str}",
    )


# ---------------------------------------------------------------------------
# Gate V1.6: Validation & Out-of-Box Safety Guards
# ---------------------------------------------------------------------------
def test_v16_3d_autograd_validation_guards() -> None:
    """Reject unsupported integrators/subcycling/parameterizations and guard out-of-box trials."""
    # 1. Reject rkl2_split
    cfg_rkl2 = _coupled_3d_cfg(degree=1, sponge=False)
    cfg_rkl2["integrator"] = "rkl2_split"
    with pytest.raises(ValueError, match="rk4"):
        DifferentiableWaveSolver(build_problem(cfg_rkl2), device=CPU_DEVICE)

    # 2. Reject subcycling != 'off' (no Gmsh required)
    cfg_lts = _coupled_3d_cfg(degree=1, sponge=False)
    cfg_lts["subcycling"] = 2
    with pytest.raises(ValueError, match="subcycling"):
        DifferentiableWaveSolver(build_problem(cfg_lts), device=CPU_DEVICE)

    # 2b. Reject non-trivial mpi_grid, checkpoint_every < 1, and UnstructuredHexModel3D
    cfg_mpi = _coupled_3d_cfg(degree=1, sponge=False)
    cfg_mpi["mpi_grid"] = [2, 2]
    with pytest.raises(ValueError, match="MPI"):
        DifferentiableWaveSolver(build_problem(cfg_mpi), device=CPU_DEVICE)

    m_ok = build_problem(_coupled_3d_cfg(degree=1, sponge=False))
    with pytest.raises(ValueError, match="checkpoint_every"):
        DifferentiableWaveSolver(m_ok, device=CPU_DEVICE, n_steps=6, checkpoint_every=0)
    with pytest.raises(ValueError, match="checkpoint_every"):
        DifferentiableWaveSolver(m_ok, device=CPU_DEVICE, n_steps=6, checkpoint_every=-3)

    class _FakeUnstructuredHexModel3D:
        cfg = m_ok.cfg
        dim = 3
        s_color_cells = ()

    with pytest.raises(ValueError, match="engine='csr'"):
        DifferentiableWaveSolver(_FakeUnstructuredHexModel3D(), device=CPU_DEVICE)

    # 3. Reject anisotropic solid under parameterization='isotropic'
    cfg_aniso = _coupled_3d_cfg(degree=1, anisotropic=True, sponge=False)
    with pytest.raises(ValueError, match="anisotropic"):
        DifferentiableWaveSolver(
            build_problem(cfg_aniso), device=CPU_DEVICE, parameterization="isotropic"
        )

    # 4. Reject lame_scale / voigt_scale under default scalar parameterization + out_of_box nan
    cfg_ok = _coupled_3d_cfg(degree=1, sponge=False)
    solver = DifferentiableWaveSolver(
        build_problem(cfg_ok),
        device=CPU_DEVICE,
        parameterization="scalar",
        n_steps=6,
        out_of_box_mode="nan",
    )
    with pytest.raises(ValueError, match="isotropic"):
        solver(lame_scale=torch.ones((1, 2), dtype=torch.float64))
    with pytest.raises(ValueError, match="voigt"):
        solver(voigt_scale=torch.ones((1, 21), dtype=torch.float64))

    bad_sc = torch.tensor([-0.5], dtype=torch.float64, requires_grad=True)
    y_bad = solver(stiffness_scale=bad_sc)
    assert torch.isnan(y_bad).all()
    y_bad.sum().backward()
    assert bad_sc.grad is not None and torch.isnan(bad_sc.grad).all()


# ---------------------------------------------------------------------------
# Gate V1.6: Toy 3D L-BFGS Inverse Recovery (< 1% Modulus & Density Error)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device_str", _DEVICE_PARAMS)
def test_v16_3d_lbfgs_recovers_stiffness_and_density(device_str: str) -> None:
    """Toy 3D FWI with L-BFGS recovers perturbed stiffness_scale and density_scale < 1%."""
    cfg = _coupled_3d_cfg(
        degree=1,
        observable="displacement",
        visco=False,
        sponge=False,
        nx=4,
        ny_s=2,
        ny_f=1,
        nz=4,
    )
    model = build_problem(cfg)
    is_gpu = device_str.startswith("cuda")
    dev = select_device(device_str, log_func=None) if is_gpu else CPU_DEVICE
    t_dev = torch.device(device_str if is_gpu else "cpu")
    solver = DifferentiableWaveSolver(
        model,
        device=dev,
        parameterization="scalar",
        max_stiffness_scale=1.8,
        min_density_scale=0.6,
        n_steps=30,
        sample_every=2,
        checkpoint_every=6,
        out_of_box_mode="nan",
    )

    true_stiff = torch.tensor([1.22], dtype=torch.float64, device=t_dev)
    true_dens = torch.tensor([0.86], dtype=torch.float64, device=t_dev)
    with torch.no_grad():
        target = solver(stiffness_scale=true_stiff, density_scale=true_dens).detach()
    norm2 = float(torch.sum(target * target).item())
    assert norm2 > 0.0

    # Optimize in unconstrained log-space so parameters remain strictly positive
    log_p = torch.zeros(2, dtype=torch.float64, device=t_dev, requires_grad=True)
    opt = torch.optim.LBFGS([log_p], lr=1.0, max_iter=20, line_search_fn="strong_wolfe")

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        sc = torch.exp(log_p[0:1])
        dn = torch.exp(log_p[1:2])
        pred = solver(stiffness_scale=sc, density_scale=dn)
        loss = torch.sum((pred - target) ** 2) / norm2
        loss.backward()
        return loss

    opt.step(_closure)
    est_stiff = float(torch.exp(log_p[0]).item())
    est_dens = float(torch.exp(log_p[1]).item())
    assert abs(est_stiff - 1.22) / 1.22 < 0.01, f"Recovered stiffness {est_stiff:.4f} vs 1.22"
    assert abs(est_dens - 0.86) / 0.86 < 0.01, f"Recovered density {est_dens:.4f} vs 0.86"


# ---------------------------------------------------------------------------
# Phase 2 Regression Tests (P0-21, P0-22, P1-15, P1-31)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("backend", ["csr", "matrix_free"])
def test_multi_fluid_3d_particle_velocity_forward_and_adjoint(backend: str) -> None:
    """Multi-fluid 3D particle_velocity scales each sensor by its own fluid region's 1/rho."""

    def _immersed_cfg(rho_bot: float, c_bot: float, rho_top: float, c_top: float) -> dict[str, Any]:
        return parse_and_resolve_config(
            custom_cfg={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": 0.010,
                    "absorb_length": 0.0,
                    "sensing_width": 0.010,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "N_layers",
                    "layers": [
                        {
                            "name": "water_bot",
                            "thickness": 0.004,
                            "material_model": "fluid",
                            "rho": rho_bot,
                            "c_fluid": c_bot,
                        },
                        {
                            "name": "plate",
                            "thickness": 0.002,
                            "material_model": "isotropic",
                            "rho": 2700.0,
                            "E": 20.0e9,
                            "nu": 0.33,
                        },
                        {
                            "name": "water_top",
                            "thickness": 0.004,
                            "material_model": "fluid",
                            "rho": rho_top,
                            "c_fluid": c_top,
                        },
                    ],
                },
                "mesh": {"degree": 1, "nx": 3, "nz": 3, "ny_per_region": [2, 1, 2]},
                "excitation": {
                    "source_kind": "traction",
                    "source_type": "ricker",
                    "f_center": 400.0e3,
                    "traction_max": 1.0e5,
                    "source_x": 0.0,
                    "source_z": 0.005,
                    "excitation_width": 0.003,
                    "source_fx": 0.2,
                    "source_fy": 1.0,
                    "source_fz": 0.3,
                    "source_boundary": "left",
                },
                "sensors": {
                    "observable": "particle_velocity",
                    "points": [[0.005, 0.002, 0.005], [0.005, 0.008, 0.005]],
                },
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "solver": {"type": "explicit", "integrator": "rk4", "CFL": 0.5, "duration": 1.0e-6},
                "postprocess": {"run_postprocess": False},
            }
        )

    m_base = build_problem(_immersed_cfg(1000.0, 1500.0, 850.0, 1400.0))
    m_scaled = build_problem(
        _immersed_cfg(1000.0 * 1.2, 1500.0 / np.sqrt(1.2), 850.0 * 0.8, 1400.0 / np.sqrt(0.8))
    )

    s_base = DifferentiableWaveSolver(
        m_base, device=CPU_DEVICE, backend=backend, n_steps=10, sample_every=2
    )
    s_scaled = DifferentiableWaveSolver(
        m_scaled, device=CPU_DEVICE, backend=backend, dt=s_base.dt, n_steps=10, sample_every=2
    )

    f_rho_sc = torch.tensor([1.2, 0.8], dtype=torch.float64)
    with torch.no_grad():
        y_ad = s_base(fluid_density_scale=f_rho_sc).numpy()
        y_true = s_scaled().numpy()

    for s_idx in (0, 1):
        denom = max(float(np.linalg.norm(y_true[:, s_idx, :])), 1e-30)
        rel = float(np.linalg.norm(y_ad[:, s_idx, :] - y_true[:, s_idx, :]) / denom)
        assert rel < 1e-12, f"[{backend}] sensor {s_idx} forward mismatch: {rel:.3e}"

    # Loss depending ONLY on sensor 1 (in water_top) must match central FD to < 1e-6
    rng = np.random.default_rng(19)
    w_s1 = torch.tensor(rng.standard_normal(y_ad[:, 1, :].shape), dtype=torch.float64)

    def _loss_s1(**kw: torch.Tensor) -> torch.Tensor:
        return torch.sum(s_base(**kw)[:, 1, :] * w_s1)

    _check_central_fd(
        _loss_s1,
        {"fluid_density_scale": f_rho_sc},
        rtol=1e-6,
        label=f"multi_fluid_pvel_s1_{backend}",
    )


@pytest.mark.parametrize("backend", ["csr", "matrix_free"])
def test_out_of_box_mode_inf_lbfgs_strong_wolfe_and_stability_bound_error(backend: str) -> None:
    """out_of_box_mode='inf' backtracks cleanly under LBFGS(strong_wolfe); 'raise' raises StabilityBoundError."""
    cfg = _coupled_3d_cfg(degree=1, visco=False, sponge=False, nx=2, ny_s=1, ny_f=1, nz=2)
    model = build_problem(cfg)

    # StabilityBoundError is a ValueError subclass raised on OOB and non-finite source_waveform
    s_raise = DifferentiableWaveSolver(
        model,
        device=CPU_DEVICE,
        backend=backend,
        max_stiffness_scale=1.5,
        n_steps=6,
        sample_every=2,
        out_of_box_mode="raise",
    )
    assert issubclass(StabilityBoundError, ValueError)
    with pytest.raises(StabilityBoundError):
        s_raise(stiffness_scale=torch.tensor([50.0], dtype=torch.float64))
    with pytest.raises(StabilityBoundError, match="source_waveform"):
        s_raise(source_waveform=torch.full((6,), float("nan"), dtype=torch.float64))

    # LBFGS(strong_wolfe) hitting OOB aggressively (lr=50.0) stays strictly feasible with mode='inf'
    s_inf = DifferentiableWaveSolver(
        model,
        device=CPU_DEVICE,
        backend=backend,
        max_stiffness_scale=1.5,
        n_steps=8,
        sample_every=2,
        out_of_box_mode="inf",
    )
    with torch.no_grad():
        target = s_inf(stiffness_scale=torch.tensor([1.25], dtype=torch.float64))
    norm2 = float(torch.sum(target * target).item())

    def _run_lbfgs(guard_bwd: bool) -> tuple[int, float]:
        p = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([p], lr=50.0, max_iter=15, line_search_fn="strong_wolfe")
        oob_hits = [0]

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            pred = s_inf(stiffness_scale=p)
            if not torch.isfinite(pred).all():
                oob_hits[0] += 1
            loss = torch.sum((pred - target) ** 2) / norm2
            if not guard_bwd or torch.isfinite(loss):
                loss.backward()
            return loss

        opt.step(_closure)
        return oob_hits[0], float(p.item())

    for guard_bwd in (False, True):
        hits, val = _run_lbfgs(guard_bwd)
        assert hits >= 1
        assert np.isfinite(val) and 0.5 < val <= 1.55, (
            f"[{backend}/guard={guard_bwd}] LBFGS diverged to {val}"
        )


def test_coupled_lanczos_bounds_no_stale_cache_on_inplace_mutation() -> None:
    """In-place CSR data mutation immediately updates coupled_lanczos_bounds_from_sparse dt_limit."""
    cfg = _coupled_3d_cfg(degree=1, visco=False, sponge=False, nx=2, ny_s=1, ny_f=1, nz=2)
    ops = assemble_sparse_operators(build_problem(cfg))
    b1 = coupled_lanczos_bounds_from_sparse(ops)
    ops.K_s.data *= 100.0
    b2 = coupled_lanczos_bounds_from_sparse(ops)
    assert b2["stiffness_solid"] == pytest.approx(100.0 * b1["stiffness_solid"], rel=1e-10)
    assert b2["dt_limit"] < 0.2 * b1["dt_limit"]
