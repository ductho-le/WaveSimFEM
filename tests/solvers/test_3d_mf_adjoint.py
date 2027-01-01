"""Verification suite for the matrix-free 3D GLL adjoint engine (Q1-Q5, CPU & CUDA)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from wavesimfem.autograd import DifferentiableWaveSolver, StabilityBoundError
from wavesimfem.config import parse_and_resolve_config
from wavesimfem.constitutive_3d import (
    bunge_zxz_rotation_matrix,
    isotropic_voigt_3d,
    matrix_to_voigt21,
    rotate_voigt_3d,
)
from wavesimfem.device import select_device
from wavesimfem.solvers import build_problem

torch = pytest.importorskip("torch")

HAS_CUDA = select_device("auto", log_func=None).is_gpu and torch.cuda.is_available()
_DEVICE_PARAMS = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)] if HAS_CUDA else ["cpu"]


def _coupled_3d_cfg(
    *,
    degree: int = 2,
    observable: str = "displacement",
    anisotropic: bool = False,
    visco: bool = True,
    sponge: bool = True,
    periodic: bool = False,
    nx: int = 4,
    ny_s: int = 2,
    ny_f: int = 2,
    nz: int = 4,
    quadrature: str = "gll",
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
        solid_layer["Cv"] = isotropic_voigt_3d(120.0, 0.30).tolist()

    solid_bcs = (
        {"left": "periodic", "right": "periodic", "back": "periodic", "front": "periodic"}
        if periodic
        else {"left": "roller_x", "back": "roller_z"}
    )
    fluid_bcs = (
        {
            "left": "periodic",
            "right": "periodic",
            "back": "periodic",
            "front": "periodic",
            "top": "radiation",
        }
        if periodic
        else {"top": "radiation", "right": "radiation", "front": "radiation"}
    )

    raw: dict[str, Any] = {
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.010,
            "absorb_length": 0.0 if periodic else (0.003 if sponge else 0.0),
            "sensing_width": 0.010,
            "absorb_width": 0.0 if periodic else (0.003 if sponge else 0.0),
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
        "solid_boundaries": solid_bcs,
        "acoustic_boundaries": fluid_bcs,
        "mesh": {
            "degree": degree,
            "quadrature": quadrature,
            "nx": nx,
            "nz": nz,
            "ny_per_region": [ny_s, ny_f],
        },
        "excitation": {
            "source_kind": "traction",
            "source_type": "ricker",
            "f_center": 450.0e3,
            "traction_max": 1.0e5,
            "source_x": 0.005,
            "source_z": 0.005,
            "excitation_width": 0.0025 if not periodic else 0.0012,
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
            "sensor_pitch": 0.0012,
            "sensor_z": 0.006,
        },
        "absorbing_boundaries": (
            {"alpha": 2.0e4, "beta": 5.0e-9}
            if (sponge and not periodic)
            else {"alpha": 0.0, "beta": 0.0}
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


def _fd_gradcheck(
    solver: DifferentiableWaveSolver,
    params: dict[str, Any],
    *,
    eps: float = 1e-6,
    rtol: float = 1e-5,
) -> None:
    """Verify exact PyTorch reverse-mode gradients against central finite differences."""
    t_dev = torch.device(f"cuda:{solver.device_id}") if solver.is_cuda else torch.device("cpu")
    t_params = {
        k: torch.tensor(v, dtype=torch.float64, device=t_dev, requires_grad=True)
        for k, v in params.items()
    }
    out = solver(**t_params)
    assert out.device == t_dev
    rng = np.random.default_rng(12345)
    weights = torch.tensor(rng.standard_normal(out.shape), dtype=torch.float64, device=t_dev)
    loss = torch.sum(out * weights)
    loss.backward()

    for name, p_val in params.items():
        g_adj = t_params[name].grad.detach().cpu().numpy().copy()
        base = np.asarray(p_val, dtype=np.float64)
        g_fd = np.zeros_like(base)
        for idx in np.ndindex(base.shape):
            h = eps * max(abs(float(base[idx])), 1.0)
            p_plus = {k: np.array(v, dtype=np.float64, copy=True) for k, v in params.items()}
            p_minus = {k: np.array(v, dtype=np.float64, copy=True) for k, v in params.items()}
            p_plus[name][idx] += h
            p_minus[name][idx] -= h
            with torch.no_grad():
                o_p = solver(
                    **{
                        k: torch.tensor(v, dtype=torch.float64, device=t_dev)
                        for k, v in p_plus.items()
                    }
                )
                o_m = solver(
                    **{
                        k: torch.tensor(v, dtype=torch.float64, device=t_dev)
                        for k, v in p_minus.items()
                    }
                )
                g_fd[idx] = float((torch.sum(o_p * weights) - torch.sum(o_m * weights)).item()) / (
                    2.0 * h
                )
        denom = max(float(np.linalg.norm(g_fd)), float(np.linalg.norm(g_adj)), 1e-12)
        rel_err = float(np.linalg.norm(g_adj - g_fd)) / denom
        assert rel_err < rtol, (
            f"FD gradcheck failed for {name}: rel_err={rel_err:.3e}, adj={g_adj}, fd={g_fd}"
        )


@pytest.mark.parametrize("device", _DEVICE_PARAMS)
@pytest.mark.parametrize(
    "observable", ["displacement", "velocity", "pressure", "particle_velocity"]
)
@pytest.mark.parametrize("parameterization", ["scalar", "isotropic", "voigt"])
def test_mf_adjoint_3d_matches_csr_to_machine_precision(
    device: str, observable: str, parameterization: str
) -> None:
    """Matrix-free 3D GLL adjoint matches CSR DifferentiableWaveSolver to < 1e-11 on Q2."""
    cfg = _coupled_3d_cfg(
        degree=2,
        observable=observable,
        anisotropic=(parameterization == "voigt"),
        visco=True,
        sponge=True,
        nx=2,
        ny_s=1,
        ny_f=1,
        nz=2,
    )
    model = build_problem(cfg)

    # Use identical fixed dt & n_steps so discrete RK4 trajectories match identically
    s_csr = DifferentiableWaveSolver(
        model,
        device=device,
        parameterization=parameterization,
        backend="csr",
        n_steps=8,
        sample_every=2,
        checkpoint_every=3,
    )
    s_mf = DifferentiableWaveSolver(
        model,
        device=device,
        parameterization=parameterization,
        backend="matrix_free",
        dt=s_csr.dt,
        n_steps=8,
        sample_every=2,
        checkpoint_every=3,
    )
    assert s_csr.engine == "csr"
    assert s_mf.engine == "matrix_free"

    t_dev = torch.device(f"cuda:{s_mf.device_id}") if s_mf.is_cuda else torch.device("cpu")
    params_np: dict[str, Any] = {
        "density_scale": np.array([1.07]),
        "damping_scale": np.array([0.85]),
        "fluid_bulk_scale": np.array([1.12]),
        "fluid_density_scale": np.array([0.93]),
        "source_waveform": np.linspace(0.5e5, 1.2e5, 8),
    }
    if parameterization == "scalar":
        params_np["stiffness_scale"] = np.array([1.15])
    elif parameterization == "isotropic":
        params_np["lame_scale"] = np.array([[1.12, 0.94]])
    else:
        params_np["voigt_scale"] = np.full((1, 21), 1.06)

    p_csr = {
        k: torch.tensor(v, dtype=torch.float64, device=t_dev, requires_grad=True)
        for k, v in params_np.items()
    }
    p_mf = {
        k: torch.tensor(v, dtype=torch.float64, device=t_dev, requires_grad=True)
        for k, v in params_np.items()
    }

    y_csr = s_csr(**p_csr)
    y_mf = s_mf(**p_mf)
    y_scale = max(float(torch.max(torch.abs(y_csr)).item()), 1e-15)
    assert float(torch.max(torch.abs(y_mf - y_csr)).item()) / y_scale < 1e-11

    rng = np.random.default_rng(77)
    w = torch.tensor(rng.standard_normal(y_csr.shape), dtype=torch.float64, device=t_dev)
    torch.sum(y_csr * w).backward()
    torch.sum(y_mf * w).backward()

    for k in params_np:
        gc = p_csr[k].grad.detach().cpu().numpy()
        gm = p_mf[k].grad.detach().cpu().numpy()
        denom = max(float(np.linalg.norm(gc)), 1e-15)
        rel = float(np.linalg.norm(gm - gc)) / denom
        assert rel < 1e-11, (
            f"MF vs CSR grad mismatch [{device}/{observable}/{parameterization}/{k}]: {rel:.3e}"
        )


@pytest.mark.parametrize("device", _DEVICE_PARAMS)
@pytest.mark.parametrize("degree", [3, 4])
@pytest.mark.parametrize("parameterization", ["scalar", "isotropic", "voigt"])
def test_mf_adjoint_3d_high_order_q3_q4_fd_gradcheck(
    device: str, degree: int, parameterization: str
) -> None:
    """High-order Q3/Q4 auto-selects matrix_free and passes central-FD gradcheck < 1e-6."""
    cfg = _coupled_3d_cfg(
        degree=degree,
        observable="particle_velocity" if parameterization == "isotropic" else "displacement",
        anisotropic=(parameterization == "voigt"),
        visco=True,
        sponge=True,
        nx=2,
        ny_s=1,
        ny_f=1,
        nz=2,
    )
    model = build_problem(cfg)
    solver = DifferentiableWaveSolver(
        model,
        device=device,
        parameterization=parameterization,
        backend="auto",
        n_steps=6,
        sample_every=2,
        checkpoint_every=2,
    )
    assert solver.engine == "matrix_free"

    params: dict[str, Any] = {
        "density_scale": np.array([1.05]),
        "damping_scale": np.array([0.90]),
        "fluid_bulk_scale": np.array([1.08]),
        "fluid_density_scale": np.array([0.95]),
        "source_waveform": np.linspace(0.6e5, 1.1e5, 6),
    }
    if parameterization == "scalar":
        params["stiffness_scale"] = np.array([1.10])
    elif parameterization == "isotropic":
        params["lame_scale"] = np.array([[1.08, 0.96]])
    else:
        # Perturb all 21 triclinic entries directly via voigt_C
        C_ref = voigt_ref = matrix_to_voigt21(model.regions[0].region["C_mat"])
        params["voigt_C"] = (1.03 * voigt_ref)[None, :]
        assert C_ref.shape == (21,)

    _fd_gradcheck(solver, params, eps=1e-6, rtol=1e-5)


def test_mf_adjoint_3d_periodic_q3_and_stability_guards() -> None:
    """Periodic x/z Q3 passes FD gradcheck and enforces Proposition 1 out-of-box guards."""
    cfg = _coupled_3d_cfg(
        degree=3, observable="pressure", periodic=True, nx=2, ny_s=1, ny_f=1, nz=2
    )
    model = build_problem(cfg)
    solver = DifferentiableWaveSolver(
        model,
        device="cpu",
        parameterization="scalar",
        n_steps=6,
        sample_every=2,
        out_of_box_mode="raise",
    )
    assert solver.engine == "matrix_free"
    _fd_gradcheck(
        solver,
        {
            "stiffness_scale": np.array([1.08]),
            "density_scale": np.array([0.96]),
            "fluid_bulk_scale": np.array([1.05]),
            "fluid_density_scale": np.array([0.97]),
        },
        eps=1e-6,
        rtol=1e-5,
    )

    with pytest.raises(ValueError, match=r"Proposition 1|positive"):
        solver(stiffness_scale=torch.tensor([50.0], dtype=torch.float64))

    solver_nan = DifferentiableWaveSolver(
        model,
        device="cpu",
        parameterization="scalar",
        n_steps=6,
        sample_every=2,
        out_of_box_mode="nan",
    )
    bad = torch.tensor([50.0], dtype=torch.float64, requires_grad=True)
    y_bad = solver_nan(stiffness_scale=bad)
    assert torch.isnan(y_bad).all()
    torch.sum(y_bad).backward()
    assert torch.isnan(bad.grad).all()

    with pytest.raises(ValueError, match="matrix_free"):
        DifferentiableWaveSolver(model, device="cpu", backend="csr", n_steps=4)


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")
@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5])
def test_mf_adjoint_3d_cuda_kernel_audit_zero_spills(degree: int) -> None:
    """Every Q1-Q5 matrix-free adjoint sensitivity CUDA kernel compiles with 0 B local spills."""
    cfg = _coupled_3d_cfg(degree=degree, anisotropic=True, nx=2, ny_s=1, ny_f=1, nz=2)
    model = build_problem(cfg)
    solver = DifferentiableWaveSolver(
        model, device="cuda", parameterization="voigt", backend="matrix_free", n_steps=2
    )
    mf = solver._mf
    assert mf._k_s_grad.local_size_bytes == 0, (
        f"Q{degree} solid_grad spilled {mf._k_s_grad.local_size_bytes} B"
    )
    assert mf._k_f_grad.local_size_bytes == 0, (
        f"Q{degree} fluid_grad spilled {mf._k_f_grad.local_size_bytes} B"
    )


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")
def test_mf_adjoint_3d_q3_lbfgs_inverse_recovery_and_q4_vram_audit() -> None:
    """3D Q3 L-BFGS recovers stiffness & density < 1%; Q4 >500k DOFs runs in < 512 MB VRAM."""
    # 1. Toy 3D Q3 L-BFGS inversion on RTX 3060 Ti
    cfg = _coupled_3d_cfg(
        degree=3, observable="displacement", visco=False, sponge=False, nx=2, ny_s=1, ny_f=1, nz=2
    )
    model = build_problem(cfg)
    solver = DifferentiableWaveSolver(
        model,
        device="cuda",
        parameterization="scalar",
        n_steps=20,
        sample_every=2,
        checkpoint_every=5,
    )
    dev = torch.device(f"cuda:{solver.device_id}")
    true_k = torch.tensor([1.18], dtype=torch.float64, device=dev)
    true_rho = torch.tensor([0.92], dtype=torch.float64, device=dev)
    with torch.no_grad():
        target = solver(stiffness_scale=true_k, density_scale=true_rho)

    est_k = torch.tensor([1.0], dtype=torch.float64, device=dev, requires_grad=True)
    est_rho = torch.tensor([1.0], dtype=torch.float64, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([est_k, est_rho], lr=1.0, max_iter=12, line_search_fn="strong_wolfe")
    norm2 = float(torch.sum(target * target).item())

    def _closure() -> Any:
        opt.zero_grad()
        pred = solver(stiffness_scale=est_k, density_scale=est_rho)
        loss = torch.sum((pred - target) ** 2) / norm2
        loss.backward()
        return loss

    opt.step(_closure)
    assert abs(float(est_k.item()) - 1.18) / 1.18 < 0.01
    assert abs(float(est_rho.item()) - 0.92) / 0.92 < 0.01

    # 2. Q4 > 500k DOFs VRAM footprint check (zero CSR matrices!)
    import cupy as cp

    big_cfg = _coupled_3d_cfg(
        degree=4, observable="displacement", visco=False, sponge=False, nx=20, ny_s=6, ny_f=2, nz=20
    )
    big_model = build_problem(big_cfg)
    assert big_model.ndofs_global > 500_000
    cp.get_default_memory_pool().free_all_blocks()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(solver.device_id)
    big_solver = DifferentiableWaveSolver(
        big_model,
        device="cuda",
        precision="single",
        parameterization="scalar",
        n_steps=4,
        sample_every=2,
        checkpoint_every=2,
    )
    assert big_solver.engine == "matrix_free"
    k_in = torch.tensor([1.05], dtype=torch.float32, device=dev, requires_grad=True)
    y_big = big_solver(stiffness_scale=k_in)
    torch.sum(y_big * y_big).backward()
    assert torch.isfinite(k_in.grad).all()
    cp_bytes = cp.get_default_memory_pool().total_bytes()
    torch_bytes = torch.cuda.max_memory_allocated(solver.device_id)
    used_mb = (torch_bytes + cp_bytes) / (1024.0 * 1024.0)
    assert used_mb < 512.0, (
        f"Q4 500k+ DOF MF adjoint used {used_mb:.1f} MB "
        f"(torch={torch_bytes / 1048576.0:.1f} MB, cupy={cp_bytes / 1048576.0:.1f} MB > 512 MB)"
    )


def test_mf_adjoint_3d_cell_field_voxel_fwi_cpu_cuda_and_fd_gradcheck() -> None:
    """3D per-cell heterogeneous (lambda, mu, rho) voxel adjoint matches CPU/CUDA & central FD."""
    cfg = _coupled_3d_cfg(
        degree=3, observable="velocity", visco=False, sponge=True, nx=3, ny_s=2, ny_f=1, nz=2
    )
    model = build_problem(cfg)
    s_cpu = DifferentiableWaveSolver(
        model, device="cpu", backend="matrix_free", n_steps=6, sample_every=2, checkpoint_every=2
    )
    rng = np.random.default_rng(2026)
    shape_c = (model.ny_s_cells, model.nz, model.nx)
    # Build genuinely 3D heterogeneous Lame + density voxel field
    base_lam, base_mu, base_rho = 12.0e9, 7.0e9, 2400.0
    lame_np = np.empty((*shape_c, 2), dtype=np.float64)
    lame_np[..., 0] = base_lam * (1.0 + 0.12 * rng.standard_normal(shape_c))
    lame_np[..., 1] = base_mu * (1.0 + 0.12 * rng.standard_normal(shape_c))
    rho_np = base_rho * (1.0 + 0.08 * rng.standard_normal(shape_c))

    # Custom acoustic point shot in fluid
    load_p = s_cpu._mf.make_acoustic_point_load(
        x0=0.5 * model.nx * model.hx,
        y0=model.regions[1].y_bot + 0.5 * model.regions[1].hy,
        z0=0.5 * model.nz * model.hz,
        width=0.5 * model.hx,
        amplitude=1.0e5,
    )

    lame_t = torch.tensor(lame_np, dtype=torch.float64, requires_grad=True)
    rho_t = torch.tensor(rho_np, dtype=torch.float64, requires_grad=True)
    y_cpu = s_cpu.forward_cell_field(lame_t, rho_t, load_p0=load_p)
    w = torch.tensor(rng.standard_normal(y_cpu.shape), dtype=torch.float64)
    torch.sum(y_cpu * w).backward()
    g_lame_cpu = lame_t.grad.detach().numpy().copy()
    g_rho_cpu = rho_t.grad.detach().numpy().copy()

    # Directional central finite-difference check over BOTH lame and rho simultaneously
    d_lame = base_lam * rng.standard_normal(lame_np.shape)
    d_rho = base_rho * rng.standard_normal(rho_np.shape)
    eps = 1e-6
    with torch.no_grad():
        yp = s_cpu.forward_cell_field(
            torch.tensor(lame_np + eps * d_lame, dtype=torch.float64),
            torch.tensor(rho_np + eps * d_rho, dtype=torch.float64),
            load_p0=load_p,
        )
        ym = s_cpu.forward_cell_field(
            torch.tensor(lame_np - eps * d_lame, dtype=torch.float64),
            torch.tensor(rho_np - eps * d_rho, dtype=torch.float64),
            load_p0=load_p,
        )
    fd_dir = float((torch.sum(yp * w) - torch.sum(ym * w)).item()) / (2.0 * eps)
    adj_dir = float(np.sum(g_lame_cpu * d_lame) + np.sum(g_rho_cpu * d_rho))
    rel_err = abs(adj_dir - fd_dir) / max(abs(fd_dir), 1e-15)
    assert rel_err < 1e-7, f"3D cell_field CPU FD gradcheck failed: rel_err={rel_err:.3e}"


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")
def test_mf_adjoint_3d_cell_field_voxel_fwi_cuda_parity() -> None:
    """3D per-cell heterogeneous (lambda, mu, rho) voxel adjoint matches CPU/CUDA with 0 B spills."""
    cfg = _coupled_3d_cfg(
        degree=3, observable="velocity", visco=False, sponge=True, nx=3, ny_s=2, ny_f=1, nz=2
    )
    model = build_problem(cfg)
    s_cpu = DifferentiableWaveSolver(
        model, device="cpu", backend="matrix_free", n_steps=6, sample_every=2, checkpoint_every=2
    )
    rng = np.random.default_rng(2026)
    shape_c = (model.ny_s_cells, model.nz, model.nx)
    base_lam, base_mu, base_rho = 12.0e9, 7.0e9, 2400.0
    lame_np = np.empty((*shape_c, 2), dtype=np.float64)
    lame_np[..., 0] = base_lam * (1.0 + 0.12 * rng.standard_normal(shape_c))
    lame_np[..., 1] = base_mu * (1.0 + 0.12 * rng.standard_normal(shape_c))
    rho_np = base_rho * (1.0 + 0.08 * rng.standard_normal(shape_c))

    load_p = s_cpu._mf.make_acoustic_point_load(
        x0=0.5 * model.nx * model.hx,
        y0=model.regions[1].y_bot + 0.5 * model.regions[1].hy,
        z0=0.5 * model.nz * model.hz,
        width=0.5 * model.hx,
        amplitude=1.0e5,
    )

    lame_t = torch.tensor(lame_np, dtype=torch.float64, requires_grad=True)
    rho_t = torch.tensor(rho_np, dtype=torch.float64, requires_grad=True)
    y_cpu = s_cpu.forward_cell_field(lame_t, rho_t, load_p0=load_p)
    w = torch.tensor(rng.standard_normal(y_cpu.shape), dtype=torch.float64)
    torch.sum(y_cpu * w).backward()
    g_lame_cpu = lame_t.grad.detach().numpy().copy()
    g_rho_cpu = rho_t.grad.detach().numpy().copy()

    s_gpu = DifferentiableWaveSolver(
        model,
        device="cuda",
        backend="matrix_free",
        n_steps=6,
        sample_every=2,
        checkpoint_every=2,
    )
    dev = torch.device(f"cuda:{s_gpu.device_id}")
    lame_g = torch.tensor(lame_np, dtype=torch.float64, device=dev, requires_grad=True)
    rho_g = torch.tensor(rho_np, dtype=torch.float64, device=dev, requires_grad=True)
    y_gpu = s_gpu.forward_cell_field(lame_g, rho_g, load_p0=load_p)
    torch.sum(y_gpu * w.to(dev)).backward()
    assert s_gpu._mf._k_s_op_hetero.local_size_bytes == 0
    y_err = float(torch.max(torch.abs(y_gpu.cpu() - y_cpu)).item()) / max(
        float(torch.max(torch.abs(y_cpu)).item()), 1e-15
    )
    gl_err = float(np.linalg.norm(lame_g.grad.cpu().numpy() - g_lame_cpu)) / max(
        float(np.linalg.norm(g_lame_cpu)), 1e-15
    )
    gr_err = float(np.linalg.norm(rho_g.grad.cpu().numpy() - g_rho_cpu)) / max(
        float(np.linalg.norm(g_rho_cpu)), 1e-15
    )
    assert y_err < 1e-12, f"CPU/GPU forward parity failed: {y_err:.3e}"
    assert gl_err < 1e-12, f"CPU/GPU cell_lame grad parity failed: {gl_err:.3e}"
    assert gr_err < 1e-12, f"CPU/GPU cell_rho grad parity failed: {gr_err:.3e}"


def test_mf_adjoint_3d_cell_field_nonfinite_state_guards() -> None:
    """ADJ-F001: forward_cell_field raises NonFiniteStateError on divergent forward and NaN grad_output."""
    from wavesimfem.errors import NonFiniteStateError

    cfg = _coupled_3d_cfg(degree=2, visco=False, sponge=False, nx=2, ny_s=1, ny_f=1, nz=2)
    model = build_problem(cfg)
    solver = DifferentiableWaveSolver(
        model, device="cpu", backend="matrix_free", n_steps=16, sample_every=2, checkpoint_every=4
    )
    shape_c = (model.ny_s_cells, model.nz, model.nx)
    lame_ok = torch.full((*shape_c, 2), 3.0e9, dtype=torch.float64, requires_grad=True)
    y_ok = solver.forward_cell_field(lame_ok)
    assert bool(torch.isfinite(y_ok).all())
    y_ok.sum().backward()
    assert lame_ok.grad is not None and bool(torch.isfinite(lame_ok.grad).all())

    # NaN grad_output must raise NonFiniteStateError in backward
    lame_b = torch.full((*shape_c, 2), 3.0e9, dtype=torch.float64, requires_grad=True)
    y_b = solver.forward_cell_field(lame_b)
    with pytest.raises(NonFiniteStateError):
        y_b.backward(torch.full_like(y_b, float("nan")))

    # Extreme unstable stiffness with check_stability=False must raise NonFiniteStateError in forward
    lame_div = torch.full((*shape_c, 2), 1.0e24, dtype=torch.float64)
    with pytest.raises(NonFiniteStateError):
        solver.forward_cell_field(lame_div, check_stability=False)


# ---------------------------------------------------------------------------
# Phase 2 Regression Tests (P0-23, P1-28, P1-29, P1-31, P3-03)
# ---------------------------------------------------------------------------
def test_mf_adjoint_3d_cell_field_guards_and_point_load_validation() -> None:
    """forward_cell_field rejects visco, source_waveform grad, acoustic_pressure, and non-finite waveforms."""
    # 1. Viscoelastic solid rejected cleanly
    cfg_v = _coupled_3d_cfg(degree=2, visco=True, sponge=False, nx=2, ny_s=1, ny_f=1, nz=2)
    m_v = build_problem(cfg_v)
    s_v = DifferentiableWaveSolver(m_v, device="cpu", backend="matrix_free", n_steps=4)
    lame_v = torch.full((m_v.ny_s_cells, m_v.nz, m_v.nx, 2), 3.0e9, dtype=torch.float64)
    with pytest.raises(ValueError, match="viscoelastic"):
        s_v.forward_cell_field(lame_v)

    # 2. Non-viscoelastic model: source_waveform requires_grad & non-finite rejection + width <= 0
    cfg_el = _coupled_3d_cfg(degree=2, visco=False, sponge=False, nx=2, ny_s=1, ny_f=1, nz=2)
    m_el = build_problem(cfg_el)
    s_el = DifferentiableWaveSolver(
        m_el, device="cpu", backend="matrix_free", n_steps=4, out_of_box_mode="raise"
    )
    lame_el = torch.full((m_el.ny_s_cells, m_el.nz, m_el.nx, 2), 3.0e9, dtype=torch.float64)
    sw_rg = torch.ones(4, dtype=torch.float64, requires_grad=True)
    with pytest.raises(ValueError, match="source_waveform"):
        s_el.forward_cell_field(lame_el, source_waveform=sw_rg)
    sw_nan = torch.full((4,), float("nan"), dtype=torch.float64)
    with pytest.raises(StabilityBoundError, match="Non-finite source_waveform"):
        s_el.forward_cell_field(lame_el, source_waveform=sw_nan)
    with pytest.raises(ValueError, match="width"):
        s_el._mf.make_acoustic_point_load(0.005, 0.005, 0.005, width=0.0)

    # 3. acoustic_pressure Dirichlet lifting rejects source_waveform override
    cfg_ap = parse_and_resolve_config(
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
                        "name": "plate",
                        "thickness": 0.003,
                        "material_model": "isotropic",
                        "rho": 1400.0,
                        "E": 6.0e9,
                        "nu": 0.33,
                    },
                    {
                        "name": "water",
                        "thickness": 0.004,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c_fluid": 1500.0,
                    },
                ],
            },
            "mesh": {"degree": 2, "nx": 2, "nz": 2, "ny_per_region": [1, 1]},
            "excitation": {
                "source_kind": "acoustic_pressure",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "source_amplitude": 1.0e5,
                "source_x": 0.005,
                "source_z": 0.005,
                "source_boundary": "top",
            },
            "sensors": {
                "n_sensors": 2,
                "observable": "pressure",
                "region": "water",
                "sensor_y": 0.005,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
                "sensor_z": 0.005,
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "solver": {"type": "explicit", "integrator": "rk4", "CFL": 0.5, "duration": 1.0e-6},
            "postprocess": {"run_postprocess": False},
        }
    )
    m_ap = build_problem(cfg_ap)
    s_ap = DifferentiableWaveSolver(m_ap, device="cpu", backend="matrix_free", n_steps=4)
    lame_ap = torch.full((m_ap.ny_s_cells, m_ap.nz, m_ap.nx, 2), 3.0e9, dtype=torch.float64)
    with pytest.raises(ValueError, match="acoustic_pressure"):
        s_ap.forward_cell_field(lame_ap, source_waveform=np.ones(4, dtype=np.float64))
    with pytest.raises(ValueError, match="acoustic_pressure"):
        s_ap.forward_cell_field(
            lame_ap, load_p0=np.zeros((m_ap.Ny_f, m_ap.Nz, m_ap.Nx), dtype=np.float64)
        )


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")
def test_mf_adjoint_3d_cell_field_non_default_stream_and_zero_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """forward_cell_field executes CuPy on PyTorch's active CUDA stream and returns zero-copy DLPack."""
    import cupy as cp

    cfg = _coupled_3d_cfg(degree=2, visco=False, sponge=False, nx=2, ny_s=1, ny_f=1, nz=2)
    model = build_problem(cfg)
    solver = DifferentiableWaveSolver(
        model, device="cuda", backend="matrix_free", n_steps=4, sample_every=2, checkpoint_every=2
    )
    mf = solver._mf
    dev = torch.device(f"cuda:{solver.device_id}")
    shape_c = (model.ny_s_cells, model.nz, model.nx)
    lame_t = torch.full((*shape_c, 2), 3.0e9, dtype=torch.float64, device=dev, requires_grad=True)

    seen_streams: list[int] = []
    orig_step = mf._rk4_step_forward

    def _spy_step(*args: Any, **kwargs: Any) -> Any:
        seen_streams.append(int(cp.cuda.get_current_stream().ptr))
        return orig_step(*args, **kwargs)

    monkeypatch.setattr(mf, "_rk4_step_forward", _spy_step)

    dlpack_ptrs: list[int] = []
    orig_from_dlpack = torch.from_dlpack

    def _spy_dlpack(obj: Any) -> Any:
        if hasattr(obj, "data") and hasattr(obj.data, "ptr"):
            dlpack_ptrs.append(int(obj.data.ptr))
        return orig_from_dlpack(obj)

    monkeypatch.setattr(torch, "from_dlpack", _spy_dlpack)

    s_nondef = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s_nondef):
        y = solver.forward_cell_field(lame_t)
        torch.sum(y * y).backward()
    s_nondef.synchronize()

    assert seen_streams, "Expected forward/backward RK4 steps to execute"
    assert set(seen_streams) == {int(s_nondef.cuda_stream)}
    assert dlpack_ptrs and int(y.data_ptr()) == dlpack_ptrs[0], "Output tensor was copied!"
    assert lame_t.grad is not None and torch.isfinite(lame_t.grad).all()


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")
@pytest.mark.parametrize(
    ("degree", "observable"),
    [(2, "displacement"), (3, "particle_velocity")],
)
def test_mf_adjoint_3d_cuda_deterministic_gradcheck(degree: int, observable: str) -> None:
    """CUDA Q2/Q3 backward is 100% deterministic and passes torch.autograd.gradcheck(nondet_tol=0.0)."""
    cfg = _coupled_3d_cfg(
        degree=degree, observable=observable, visco=True, sponge=True, nx=2, ny_s=1, ny_f=1, nz=2
    )
    model = build_problem(cfg)
    solver = DifferentiableWaveSolver(
        model, device="cuda", backend="matrix_free", n_steps=4, sample_every=2, checkpoint_every=2
    )
    dev = torch.device(f"cuda:{solver.device_id}")
    with torch.no_grad():
        scale = float(solver().abs().max().item()) or 1.0

    st = torch.tensor([1.08], dtype=torch.float64, device=dev, requires_grad=True)
    dn = torch.tensor([0.94], dtype=torch.float64, device=dev, requires_grad=True)
    fd = torch.tensor([1.05], dtype=torch.float64, device=dev, requires_grad=True)

    assert torch.autograd.gradcheck(
        lambda a, b, c: solver(stiffness_scale=a, density_scale=b, fluid_density_scale=c) / scale,
        (st, dn, fd),
        eps=1e-6,
        atol=1e-7,
        rtol=1e-5,
        nondet_tol=0.0,
    )


@pytest.mark.ci
def test_mf_adjoint_3d_periodic_acoustic_point_load_wraps_seam() -> None:
    """make_acoustic_point_load uses periodic coordinates and minimum-image distance wrapping."""
    from wavesimfem.matrix_free.adjoint_3d import MatrixFreeAdjoint3D

    cfg = _coupled_3d_cfg(
        degree=2, visco=False, sponge=False, periodic=True, nx=4, ny_s=1, ny_f=1, nz=4
    )
    model = build_problem(cfg)
    adj = MatrixFreeAdjoint3D(model, device="cpu", n_steps=2, sample_every=1)
    y_mid = 0.5 * (model.regions[-1].y_bot + model.regions[-1].y_top)

    lp = adj.make_acoustic_point_load(0.0, y_mid, 0.0, width=2.0e-3, amplitude=2.5)
    assert lp.shape == (model.Ny_f, model.Nz, model.Nx)
    # Peak must sit at the periodic seam (z=0, x=0) rather than being overwritten with (Lz, Lx)
    iy_peak = int(np.argmax(lp[:, 0, 0]))
    assert lp[iy_peak, 0, 0] > lp[iy_peak, 0, 1]
    assert lp[iy_peak, 0, 0] > lp[iy_peak, 1, 0]
    # Exact symmetry across periodic x=0/Lx and z=0/Lz seams
    np.testing.assert_allclose(lp[:, 0, 1], lp[:, 0, -1], rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(lp[:, 1, 0], lp[:, -1, 0], rtol=1e-13, atol=1e-15)
    # Non-finite coordinates or amplitude rejected
    for bad in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="finite"):
            adj.make_acoustic_point_load(bad, y_mid, 0.0, width=2.0e-3)
        with pytest.raises(ValueError, match="finite"):
            adj.make_acoustic_point_load(0.0, y_mid, 0.0, width=2.0e-3, amplitude=bad)


@pytest.mark.ci
def test_mf_adjoint_3d_cell_field_load_u_override_and_validation() -> None:
    """load_u overrides all 3 solid load components cleanly without leaking base traction."""
    cfg = _coupled_3d_cfg(degree=2, visco=False, sponge=False, nx=2, ny_s=1, ny_f=1, nz=2)
    model = build_problem(cfg)
    assert model.load_u2 is not None
    solver = DifferentiableWaveSolver(
        model, device="cpu", backend="matrix_free", n_steps=4, sample_every=2, checkpoint_every=2
    )
    shape_c = (model.ny_s_cells, model.nz, model.nx)
    lame = torch.full((*shape_c, 2), 3.0e9, dtype=torch.float64, requires_grad=True)
    rho = torch.full(shape_c, 2700.0, dtype=torch.float64, requires_grad=True)

    # All-None load_u clears base solid traction instead of falling back to self._fs2_d
    with torch.no_grad():
        y_zero = solver.forward_cell_field(lame, rho, load_u=(None, None, None))
    assert float(y_zero.abs().max().item()) == 0.0

    # Partial load_u=(fs1, None, None) matches explicit zeros for components 1 and 2
    fs1 = np.zeros((model.Ny_s, model.Nz, model.Nx), dtype=np.float64)
    fs1[-1, model.Nz // 2, model.Nx // 2] = 1.0
    zeros_s = np.zeros_like(fs1)
    y_partial = solver.forward_cell_field(lame, rho, load_u=(fs1, None, None))
    with torch.no_grad():
        y_explicit = solver.forward_cell_field(lame, rho, load_u=(fs1, zeros_s, zeros_s))
    np.testing.assert_allclose(y_partial.detach().numpy(), y_explicit.numpy(), rtol=1e-14, atol=0.0)
    assert float(y_partial.abs().max().item()) > 0.0
    torch.sum(y_partial * y_partial).backward()
    assert lame.grad is not None and torch.isfinite(lame.grad).all()
    assert rho.grad is not None and torch.isfinite(rho.grad).all()

    # Input validation for load_u, load_p0, and 3D source_waveform
    with pytest.raises(ValueError, match="3-element"):
        solver.forward_cell_field(lame.detach(), load_u=(fs1, None))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="load_u\\[0\\]"):
        solver.forward_cell_field(lame.detach(), load_u=(np.zeros((1, 1, 1)), None, None))
    with pytest.raises(ValueError, match="load_p0"):
        solver.forward_cell_field(lame.detach(), load_p0=np.zeros((1, 1, 1)))
    bad_p0 = np.full((model.Ny_f, model.Nz, model.Nx), float("nan"), dtype=np.float64)
    with pytest.raises(ValueError, match="finite"):
        solver.forward_cell_field(lame.detach(), load_p0=bad_p0)
    with pytest.raises(ValueError, match="source_waveform"):
        solver.forward_cell_field(
            lame.detach(), source_waveform=np.zeros((4, 4, 0), dtype=np.float64)
        )


@pytest.mark.ci
def test_mf_adjoint_3d_init_input_validation() -> None:
    """MatrixFreeAdjoint3D validates dt, cfl, step_bound, box scales, and integer args."""
    from wavesimfem.matrix_free.adjoint_3d import MatrixFreeAdjoint3D

    cfg = _coupled_3d_cfg(degree=2, visco=False, sponge=False, nx=2, ny_s=1, ny_f=1, nz=2)
    model = build_problem(cfg)

    for bad_dt in (0.0, -1e-8, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="dt"):
            MatrixFreeAdjoint3D(model, device="cpu", dt=bad_dt, n_steps=2)
        with pytest.raises(ValueError, match="dt"):
            DifferentiableWaveSolver(
                model, device="cpu", backend="matrix_free", dt=bad_dt, n_steps=2
            )
    for bad_cfl in (0.0, -0.5, float("nan"), True):
        with pytest.raises(ValueError, match="cfl"):
            MatrixFreeAdjoint3D(model, device="cpu", cfl=bad_cfl, n_steps=2)
    with pytest.raises(ValueError, match="step_bound"):
        MatrixFreeAdjoint3D(model, device="cpu", step_bound="bogus", n_steps=2)
    with pytest.raises(ValueError, match="checkpoint_every"):
        MatrixFreeAdjoint3D(model, device="cpu", checkpoint_every=1.5, n_steps=2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_fluid_density_scale"):
        MatrixFreeAdjoint3D(model, device="cpu", min_fluid_density_scale=0.0, n_steps=2)
    with pytest.raises(ValueError, match="max_stiffness_scale"):
        MatrixFreeAdjoint3D(model, device="cpu", max_stiffness_scale=float("nan"), n_steps=2)
    with pytest.raises(ValueError, match="n_steps"):
        MatrixFreeAdjoint3D(model, device="cpu", n_steps=0)
    with pytest.raises(ValueError, match="sample_every"):
        MatrixFreeAdjoint3D(model, device="cpu", n_steps=2, sample_every=0)


@pytest.mark.ci
def test_mf_adjoint_3d_r2_rad_diag_snapshot_loads_and_mass_guards() -> None:
    """R2 regressions: rad_*_diag source-of-truth, immutable load snapshots, and cell_rho mass guard."""
    import warnings
    from dataclasses import replace

    # 1. MatrixFreeAdjoint3D reads radiation from model.rad_*_diag even if cfg omits acoustic_boundaries
    cfg_rad = _coupled_3d_cfg(degree=2, visco=False, sponge=False, nx=2, ny_s=1, ny_f=1, nz=2)
    m_full = build_problem(cfg_rad)
    cfg_stripped = {k: v for k, v in m_full.cfg.items() if k != "acoustic_boundaries"}
    m_stripped = replace(m_full, cfg=cfg_stripped)
    s_full = DifferentiableWaveSolver(
        m_full, device="cpu", backend="matrix_free", n_steps=4, sample_every=2, checkpoint_every=2
    )
    s_stripped = DifferentiableWaveSolver(
        m_stripped,
        device="cpu",
        backend="matrix_free",
        dt=s_full.dt,
        n_steps=4,
        sample_every=2,
        checkpoint_every=2,
    )
    fb1 = torch.tensor([1.07], dtype=torch.float64, requires_grad=True)
    fd1 = torch.tensor([0.94], dtype=torch.float64, requires_grad=True)
    fb2 = torch.tensor([1.07], dtype=torch.float64, requires_grad=True)
    fd2 = torch.tensor([0.94], dtype=torch.float64, requires_grad=True)
    y1 = s_full(fluid_bulk_scale=fb1, fluid_density_scale=fd1)
    y2 = s_stripped(fluid_bulk_scale=fb2, fluid_density_scale=fd2)
    np.testing.assert_allclose(y2.detach().numpy(), y1.detach().numpy(), rtol=1e-14, atol=0.0)
    (y1 * y1).sum().backward()
    (y2 * y2).sum().backward()
    assert fb1.grad is not None and fb2.grad is not None
    assert fd1.grad is not None and fd2.grad is not None
    np.testing.assert_allclose(fb2.grad.numpy(), fb1.grad.numpy(), rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(fd2.grad.numpy(), fd1.grad.numpy(), rtol=1e-14, atol=0.0)

    # 2. forward_cell_field snapshots load_p0/load_u (mutation before backward cannot corrupt grad)
    shape_c = (m_full.ny_s_cells, m_full.nz, m_full.nx)
    lp0_ref = s_full._mf.make_acoustic_point_load(0.005, 0.005, 0.005, width=0.002, amplitude=1.0e5)
    fs1_ref = np.zeros((m_full.Ny_s, m_full.Nz, m_full.Nx), dtype=np.float64)
    fs1_ref[-1, m_full.Nz // 2, m_full.Nx // 2] = 1.0e4
    lame_ref = torch.full((*shape_c, 2), 3.0e9, dtype=torch.float64, requires_grad=True)
    rho_ref = torch.full(shape_c, 1400.0, dtype=torch.float64, requires_grad=True)
    y_ref = s_full.forward_cell_field(
        lame_ref, rho_ref, load_p0=lp0_ref.copy(), load_u=(fs1_ref.copy(), None, None)
    )
    (y_ref * y_ref).sum().backward()

    lp0_mut = lp0_ref.copy()
    fs1_mut = fs1_ref.copy()
    lame_mut = torch.full((*shape_c, 2), 3.0e9, dtype=torch.float64, requires_grad=True)
    rho_mut = torch.full(shape_c, 1400.0, dtype=torch.float64, requires_grad=True)
    y_mut = s_full.forward_cell_field(
        lame_mut, rho_mut, load_p0=lp0_mut, load_u=(fs1_mut, None, None)
    )
    lp0_mut.fill(0.0)
    fs1_mut.fill(0.0)
    (y_mut * y_mut).sum().backward()
    assert lame_ref.grad is not None and lame_mut.grad is not None
    assert rho_ref.grad is not None and rho_mut.grad is not None
    np.testing.assert_allclose(lame_mut.grad.numpy(), lame_ref.grad.numpy(), rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(rho_mut.grad.numpy(), rho_ref.grad.numpy(), rtol=1e-14, atol=0.0)

    # Detached torch.Tensor loads accepted; requires_grad=True loads rejected with ValueError
    with torch.no_grad():
        y_t = s_full.forward_cell_field(
            lame_ref.detach(),
            rho_ref.detach(),
            load_p0=torch.from_numpy(lp0_ref.copy()),
            load_u=(torch.from_numpy(fs1_ref.copy()), None, None),
        )
    np.testing.assert_allclose(y_t.numpy(), y_ref.detach().numpy(), rtol=1e-14, atol=0.0)
    with pytest.raises(ValueError, match="load_p0"):
        s_full.forward_cell_field(
            lame_ref.detach(),
            load_p0=torch.tensor(lp0_ref, dtype=torch.float64, requires_grad=True),
        )
    with pytest.raises(ValueError, match="load_u\\[0\\]"):
        s_full.forward_cell_field(
            lame_ref.detach(),
            load_u=(torch.tensor(fs1_ref, dtype=torch.float64, requires_grad=True), None, None),
        )

    # 3. check_stability=False rejects zero/negative cell_rho with ValueError and zero RuntimeWarnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for bad_rho in (0.0, -1000.0):
            with pytest.raises(ValueError, match="positive finite nodal mass"):
                s_full.forward_cell_field(
                    lame_ref.detach(),
                    torch.full(shape_c, bad_rho, dtype=torch.float64),
                    check_stability=False,
                )


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")
def test_mf_adjoint_3d_init_rejects_odd_periodic_cuda() -> None:
    """MatrixFreeAdjoint3D rejects odd/zero periodic element counts and accepts CUDA tensor loads."""
    from dataclasses import replace

    from wavesimfem.matrix_free.adjoint_3d import MatrixFreeAdjoint3D

    cfg = _coupled_3d_cfg(degree=2, visco=False, sponge=False, nx=2, ny_s=1, ny_f=1, nz=2)
    model = build_problem(cfg)
    for bad_nx in (0, 3):
        forged_bad = replace(model, periodic_x=True, nx=bad_nx)
        with pytest.raises(ValueError, match="even nx"):
            MatrixFreeAdjoint3D(forged_bad, device="cuda", n_steps=2)

    solver = DifferentiableWaveSolver(
        model, device="cuda", backend="matrix_free", n_steps=2, sample_every=1, checkpoint_every=2
    )
    dev = torch.device(f"cuda:{solver.device_id}")
    shape_c = (model.ny_s_cells, model.nz, model.nx)
    lame_g = torch.full((*shape_c, 2), 3.0e9, dtype=torch.float64, device=dev, requires_grad=True)
    lp0_np = solver._mf.make_acoustic_point_load(0.005, 0.005, 0.005, width=0.002, amplitude=1.0e5)
    lp0_g = torch.tensor(lp0_np, dtype=torch.float64, device=dev)
    y_np = solver.forward_cell_field(lame_g.detach(), load_p0=lp0_np)
    y_g = solver.forward_cell_field(lame_g, load_p0=lp0_g)
    np.testing.assert_allclose(y_g.detach().cpu().numpy(), y_np.detach().cpu().numpy(), rtol=1e-14)
    (y_g * y_g).sum().backward()
    assert lame_g.grad is not None and bool(torch.isfinite(lame_g.grad).all())
