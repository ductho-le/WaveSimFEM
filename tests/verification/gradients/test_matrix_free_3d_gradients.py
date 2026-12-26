"""Gate G3 FD-gradient and CUDA determinism matrix for 3D matrix-free GLL (Q1-Q5)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from tests.verification.gradients._helpers import (
    DEVICE_PARAMS,
    HAS_CUDA,
    VOIGT21_NAMES,
    VOIGT21_ZERO_IN_ISO_INDICES,
    assert_central_fd_gradients,
    assert_cuda_gradcheck_deterministic,
    build_3d_multiregion_model,
    make_waveform,
)

from wavesimfem.autograd import DifferentiableWaveSolver

torch = pytest.importorskip("torch")


def _mf_degree_device_params(*, slow_cpu_from: int = 4) -> list[Any]:
    """Build (degree, device) params marking high-order CPU runs @pytest.mark.slow and CUDA @pytest.mark.gpu."""
    out: list[Any] = []
    for deg in (1, 2, 3, 4, 5):
        cpu_marks = [pytest.mark.slow] if deg >= slow_cpu_from else []
        out.append(pytest.param(deg, "cpu", marks=cpu_marks, id=f"Q{deg}-cpu"))
        if HAS_CUDA:
            out.append(pytest.param(deg, "cuda", marks=[pytest.mark.gpu], id=f"Q{deg}-cuda"))
    return out


# ---------------------------------------------------------------------------
# Fast CI Gate: Matrix-Free 3D Q2 Multi-Region & Q3 Isotropic Lame (CPU)
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_ci_matrix_free_3d_q2_multiregion_and_q3_lame_fd() -> None:
    """Fast CI gate: MF 3D Q2 multi-region (all scales + waveform) & Q3 isotropic Lame <= 1e-7."""
    m_q2 = build_3d_multiregion_model(
        observable="particle_velocity",
        degree=2,
        anisotropic=True,
        visco=True,
        sponge=True,
        two_regions_each=True,
    )
    s_q2 = DifferentiableWaveSolver(
        m_q2,
        device="cpu",
        backend="matrix_free",
        parameterization="scalar",
        precision="double",
        n_steps=4,
        sample_every=2,
        checkpoint_every=2,
    )
    assert s_q2.engine == "matrix_free"
    assert s_q2.n_solid_regions == 2 and s_q2.n_fluid_regions == 2
    wf_2d = make_waveform(s_q2.n_steps, amplitude=1.0e5, two_d=True, seed=301)
    assert_central_fd_gradients(
        s_q2,
        {
            "stiffness_scale": np.array([1.06, 0.94]),
            "density_scale": np.array([0.93, 1.07]),
            "damping_scale": np.array([1.14, 0.86]),
            "fluid_bulk_scale": np.array([1.07, 0.93]),
            "fluid_density_scale": np.array([0.94, 1.06]),
            "source_waveform": wf_2d,
        },
        check_per_entry=True,
        rtol=1e-7,
        label="ci_mf_3d_q2_mr_pvel",
    )

    m_q3 = build_3d_multiregion_model(
        observable="displacement",
        degree=3,
        anisotropic=False,
        visco=True,
        sponge=True,
        two_regions_each=False,
    )
    s_q3 = DifferentiableWaveSolver(
        m_q3,
        device="cpu",
        backend="matrix_free",
        parameterization="isotropic",
        precision="double",
        n_steps=6,
        sample_every=2,
        checkpoint_every=2,
    )
    wf_1d = make_waveform(s_q3.n_steps, amplitude=1.0e5, two_d=False, seed=302)
    assert_central_fd_gradients(
        s_q3,
        {
            "lame_scale": np.array([[1.06, 0.94]]),
            "density_scale": np.array([0.95]),
            "damping_scale": np.array([1.12]),
            "fluid_bulk_scale": np.array([1.07]),
            "fluid_density_scale": np.array([0.94]),
            "source_waveform": wf_1d,
        },
        check_per_entry=True,
        rtol=1e-7,
        label="ci_mf_3d_q3_lame",
    )


# ---------------------------------------------------------------------------
# Matrix-Free 3D GLL Q1-Q5: Scalar + Material Scales + Waveforms (CPU & CUDA)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("degree", "device"), _mf_degree_device_params(slow_cpu_from=4))
def test_mf_3d_q1_to_q5_scalar_all_scales_and_waveform_fd(degree: int, device: str) -> None:
    """Matrix-free 3D GLL Q1-Q5 verifies stiffness, density, damping (visco+sponge), fluid, waveform <= 1e-7."""
    # Multi-region (2 solids + 2 fluids) on Q1-Q3; compact 2-layer on Q4-Q5
    use_mr = degree <= 3
    obs = ("displacement", "velocity", "pressure", "particle_velocity")[(degree - 1) % 4]
    model = build_3d_multiregion_model(
        observable=obs,
        degree=degree,
        anisotropic=True,
        visco=True,
        sponge=True,
        nx=2,
        nz=2,
        two_regions_each=use_mr,
    )
    n_steps = 6 if degree >= 3 else 4
    solver = DifferentiableWaveSolver(
        model,
        device=device,
        backend="matrix_free",
        parameterization="scalar",
        precision="double",
        n_steps=n_steps,
        sample_every=2,
        checkpoint_every=2,
    )
    assert solver.engine == "matrix_free"
    ns_r, nf_r = solver.n_solid_regions, solver.n_fluid_regions
    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=(degree % 2 == 1), seed=310 + degree)
    assert_central_fd_gradients(
        solver,
        {
            "stiffness_scale": np.linspace(1.06, 0.94, ns_r),
            "density_scale": np.linspace(0.93, 1.07, ns_r),
            "damping_scale": np.linspace(1.14, 0.86, ns_r),
            "fluid_bulk_scale": np.linspace(1.07, 0.93, nf_r),
            "fluid_density_scale": np.linspace(0.94, 1.06, nf_r),
            "source_waveform": wf,
        },
        check_per_entry=True,
        rtol=1e-7,
        label=f"mf_3d_q{degree}_{obs}_{device}",
    )


@pytest.mark.parametrize("device", DEVICE_PARAMS)
@pytest.mark.parametrize(
    "observable", ["displacement", "velocity", "pressure", "particle_velocity"]
)
def test_mf_3d_multiregion_multisensor_all_observables_fd(device: str, observable: str) -> None:
    """MF 3D Q2 4-layer (2 solids + 2 fluids) with sensors spanning regions across all 4 observables."""
    model = build_3d_multiregion_model(
        observable=observable,
        degree=2,
        anisotropic=True,
        visco=True,
        sponge=True,
        two_regions_each=True,
    )
    solver = DifferentiableWaveSolver(
        model,
        device=device,
        backend="matrix_free",
        parameterization="scalar",
        precision="double",
        n_steps=6,
        sample_every=2,
        checkpoint_every=2,
    )
    assert solver.n_solid_regions == 2 and solver.n_fluid_regions == 2
    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=False, seed=321)
    assert_central_fd_gradients(
        solver,
        {
            "stiffness_scale": np.array([1.05, 0.95]),
            "density_scale": np.array([0.94, 1.06]),
            "damping_scale": np.array([1.12, 0.88]),
            "fluid_bulk_scale": np.array([1.06, 0.94]),
            "fluid_density_scale": np.array([0.95, 1.05]),
            "source_waveform": wf,
        },
        check_per_entry=True,
        rtol=1e-7,
        label=f"mf_3d_q2_mr_{observable}_{device}",
    )


# ---------------------------------------------------------------------------
# Matrix-Free 3D GLL Q1-Q5: Isotropic Lame (lame_scale & lame_params)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("degree", "device"), _mf_degree_device_params(slow_cpu_from=4))
def test_mf_3d_q1_to_q5_isotropic_lame_fd(degree: int, device: str) -> None:
    """Matrix-free 3D GLL Q1-Q5 verifies isotropic lame_scale and lame_params <= 1e-7."""
    use_mr = degree <= 2
    model = build_3d_multiregion_model(
        observable="particle_velocity" if degree % 2 == 0 else "displacement",
        degree=degree,
        anisotropic=False,
        visco=True,
        sponge=True,
        nx=2,
        nz=2,
        two_regions_each=use_mr,
    )
    solver = DifferentiableWaveSolver(
        model,
        device=device,
        backend="matrix_free",
        parameterization="isotropic",
        precision="double",
        n_steps=4,
        sample_every=2,
        checkpoint_every=2,
    )
    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=False, seed=330 + degree)
    ns_r = solver.n_solid_regions
    ls = np.array([[1.06, 0.94], [0.95, 1.07]][:ns_r], dtype=np.float64)
    assert_central_fd_gradients(
        solver,
        {"lame_scale": ls},
        fixed_kwargs={"source_waveform": wf},
        check_per_entry=True,
        rtol=1e-7,
        label=f"mf_3d_q{degree}_lame_scale_{device}",
    )
    lp = solver._basis_base * np.array([[0.96, 1.05], [1.04, 0.94]][:ns_r], dtype=np.float64)
    assert_central_fd_gradients(
        solver,
        {"lame_params": lp},
        fixed_kwargs={"source_waveform": wf},
        check_per_entry=True,
        param_scales={"lame_params": float(np.max(np.abs(lp)))},
        rtol=1e-7,
        label=f"mf_3d_q{degree}_lame_params_{device}",
    )


# ---------------------------------------------------------------------------
# Matrix-Free 3D GLL Q1-Q5: Full 21-Component Voigt (Triclinic & Iso Off-Diags)
# ---------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize(("degree", "device"), _mf_degree_device_params(slow_cpu_from=1))
def test_mf_3d_q1_to_q5_voigt21_triclinic_all_components_fd(degree: int, device: str) -> None:
    """Matrix-free 3D GLL Q1-Q5 verifies ALL 21 Voigt entries (voigt_C & voigt_scale) <= 1e-7."""
    model = build_3d_multiregion_model(
        observable="displacement",
        degree=degree,
        anisotropic=True,
        visco=True,
        sponge=True,
        nx=2,
        nz=2,
        two_regions_each=False,
    )
    solver = DifferentiableWaveSolver(
        model,
        device=device,
        backend="matrix_free",
        parameterization="voigt",
        precision="double",
        n_steps=4,
        sample_every=2,
        checkpoint_every=2,
    )
    assert solver.engine == "matrix_free" and solver._n_voigt == 21
    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=False, seed=340 + degree)
    rng = np.random.default_rng(350 + degree)

    vc = solver._basis_base * (1.0 + 0.03 * rng.standard_normal((1, 21)))
    assert_central_fd_gradients(
        solver,
        {"voigt_C": vc},
        fixed_kwargs={"source_waveform": wf},
        check_per_entry=True,
        param_scales={"voigt_C": float(np.max(np.abs(vc)))},
        entry_names={"voigt_C": VOIGT21_NAMES},
        rtol=1e-7,
        label=f"mf_3d_q{degree}_voigt21_C_{device}",
    )

    if degree in (1, 3, 5):
        vs = 1.0 + 0.04 * rng.standard_normal((1, 21))
        assert_central_fd_gradients(
            solver,
            {"voigt_scale": vs},
            fixed_kwargs={"source_waveform": wf},
            check_per_entry=True,
            entry_names={"voigt_scale": VOIGT21_NAMES},
            rtol=1e-7,
            label=f"mf_3d_q{degree}_voigt21_scale_{device}",
        )


def _mf_iso_voigt_params() -> list[Any]:
    out: list[Any] = [pytest.param(d, "cpu", id=f"Q{d}-cpu") for d in (1, 2, 3)]
    if HAS_CUDA:
        out.extend(
            pytest.param(d, "cuda", marks=[pytest.mark.gpu], id=f"Q{d}-cuda")
            for d in (1, 2, 3, 4, 5)
        )
    return out


@pytest.mark.slow
@pytest.mark.parametrize(("degree", "device"), _mf_iso_voigt_params())
def test_mf_3d_q1_to_q5_voigt21_zero_in_isotropic_offdiagonals_fd(degree: int, device: str) -> None:
    """Direct voigt_C at isotropic baseline verifies all 21 entries (incl. 12 zero off-diagonals)."""
    model = build_3d_multiregion_model(
        observable="displacement",
        degree=degree,
        anisotropic=False,
        visco=True,
        sponge=True,
        nx=2,
        nz=2,
        two_regions_each=False,
    )
    solver = DifferentiableWaveSolver(
        model,
        device=device,
        backend="matrix_free",
        parameterization="voigt",
        precision="double",
        n_steps=4,
        sample_every=2,
        checkpoint_every=2,
    )
    vc_iso = solver._basis_base.copy()
    for idx in VOIGT21_ZERO_IN_ISO_INDICES:
        assert vc_iso[0, idx] == 0.0

    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=False, seed=360 + degree)
    assert_central_fd_gradients(
        solver,
        {"voigt_C": vc_iso},
        fixed_kwargs={"source_waveform": wf},
        check_per_entry=True,
        param_scales={"voigt_C": float(np.max(np.abs(vc_iso)))},
        entry_names={"voigt_C": VOIGT21_NAMES},
        rtol=1e-7,
        label=f"mf_3d_q{degree}_voigt21_iso_offdiag_{device}",
    )


# ---------------------------------------------------------------------------
# Matrix-Free 3D Per-Cell Heterogeneous Voxel-Field (forward_cell_field)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICE_PARAMS)
def test_mf_3d_forward_cell_field_fd(device: str) -> None:
    """Per-cell heterogeneous (lambda, mu, rho) voxel adjoint matches FP64 central FD <= 1e-7."""
    model = build_3d_multiregion_model(
        observable="velocity",
        degree=2,
        anisotropic=False,
        visco=False,
        sponge=True,
        nx=2,
        nz=2,
        two_regions_each=False,
    )
    solver = DifferentiableWaveSolver(
        model,
        device=device,
        backend="matrix_free",
        precision="double",
        n_steps=4,
        sample_every=2,
        checkpoint_every=2,
    )
    t_dev = torch.device(f"cuda:{solver.device_id}") if solver.is_cuda else torch.device("cpu")
    rng = np.random.default_rng(371)
    shape_c = (model.ny_s_cells, model.nz, model.nx)
    lame_np = np.empty((*shape_c, 2), dtype=np.float64)
    lame_np[..., 0] = 5.0e9 * (1.0 + 0.10 * rng.standard_normal(shape_c))
    lame_np[..., 1] = 3.0e9 * (1.0 + 0.10 * rng.standard_normal(shape_c))
    rho_np = 1500.0 * (1.0 + 0.08 * rng.standard_normal(shape_c))
    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=False, seed=372)

    with torch.no_grad():
        y_ref = solver.forward_cell_field(
            torch.as_tensor(lame_np, dtype=torch.float64, device=t_dev),
            torch.as_tensor(rho_np, dtype=torch.float64, device=t_dev),
            source_waveform=wf,
        )
    y_scale = float(torch.max(torch.abs(y_ref)).item())
    assert y_scale > 0.0
    w = torch.as_tensor(rng.standard_normal(tuple(y_ref.shape)), dtype=torch.float64, device=t_dev)

    lame_t = torch.tensor(lame_np, dtype=torch.float64, device=t_dev, requires_grad=True)
    rho_t = torch.tensor(rho_np, dtype=torch.float64, device=t_dev, requires_grad=True)
    y = solver.forward_cell_field(lame_t, rho_t, source_waveform=wf) / y_scale
    (torch.sum(w * y) + 0.5 * torch.sum(y * y)).backward()
    g_lame = lame_t.grad.detach().cpu().numpy().copy()
    g_rho = rho_t.grad.detach().cpu().numpy().copy()

    def _eval_yn(la: np.ndarray, rh: np.ndarray) -> Any:
        with torch.no_grad():
            return (
                solver.forward_cell_field(
                    torch.as_tensor(la, dtype=torch.float64, device=t_dev),
                    torch.as_tensor(rh, dtype=torch.float64, device=t_dev),
                    source_waveform=wf,
                )
                / y_scale
            )

    # Full per-entry 4-point O(h^4) central FD over all 8 Lame entries and 4 density entries
    eps_rel = 2.0e-4
    for name, arr, g_ad in (("cell_lame", lame_np, g_lame), ("cell_rho", rho_np, g_rho)):
        g_fd = np.zeros_like(arr)
        c_scale = float(np.max(np.abs(arr)))
        for idx in np.ndindex(arr.shape):
            h = eps_rel * max(abs(float(arr[idx])), c_scale)

            def _cell_diff(
                step: float,
                _name: str = name,
                _arr: np.ndarray = arr,
                _idx: tuple[int, ...] = idx,
            ) -> float:
                ap = _arr.copy()
                am = _arr.copy()
                ap[_idx] += step
                am[_idx] -= step
                if _name == "cell_lame":
                    yn_p = _eval_yn(ap, rho_np)
                    yn_m = _eval_yn(am, rho_np)
                else:
                    yn_p = _eval_yn(lame_np, ap)
                    yn_m = _eval_yn(lame_np, am)
                return float(torch.sum((w + 0.5 * (yn_p + yn_m)) * (yn_p - yn_m)).item())

            d1 = _cell_diff(h)
            d2 = _cell_diff(2.0 * h)
            g_fd[idx] = (8.0 * d1 - d2) / (12.0 * h)
        for idx in np.ndindex(arr.shape):
            a_i, f_i = float(g_ad[idx]), float(g_fd[idx])
            assert abs(a_i) > 0.0 and abs(f_i) > 0.0
            rel = abs(a_i - f_i) / max(abs(f_i), abs(a_i), 1e-30)
            assert rel <= 1e-7, f"[{device}:{name}{idx}] rel_err={rel:.3e} > 1e-7"


# ---------------------------------------------------------------------------
# CUDA Determinism (nondet_tol=0.0) Across ALL Matrix-Free 3D Orders Q1-Q5
# ---------------------------------------------------------------------------
@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")
@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5])
def test_mf_3d_q1_to_q5_cuda_deterministic_gradcheck(degree: int) -> None:
    """Matrix-free 3D GLL Q1-Q5 CUDA backward passes torch.autograd.gradcheck(nondet_tol=0.0)."""
    obs = ("displacement", "particle_velocity", "pressure", "velocity", "particle_velocity")[
        degree - 1
    ]
    param_mode = ("scalar", "isotropic", "voigt", "isotropic", "scalar")[degree - 1]
    is_aniso = param_mode == "voigt"
    model = build_3d_multiregion_model(
        observable=obs,
        degree=degree,
        anisotropic=is_aniso,
        visco=True,
        sponge=True,
        nx=2,
        nz=2,
        two_regions_each=(degree <= 2),
    )
    solver = DifferentiableWaveSolver(
        model,
        device="cuda",
        backend="matrix_free",
        parameterization=param_mode,
        precision="double",
        n_steps=4,
        sample_every=2,
        checkpoint_every=2,
    )
    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=False, seed=380 + degree)
    ns_r, nf_r = solver.n_solid_regions, solver.n_fluid_regions
    if param_mode == "scalar":
        specs = [
            ("stiffness_scale", np.linspace(1.06, 0.94, ns_r), 1.0),
            ("density_scale", np.linspace(0.94, 1.06, ns_r), 1.0),
            ("damping_scale", np.linspace(1.12, 0.88, ns_r), 1.0),
            ("fluid_bulk_scale", np.linspace(1.07, 0.93, nf_r), 1.0),
            ("fluid_density_scale", np.linspace(0.95, 1.05, nf_r), 1.0),
            ("source_waveform", wf, 1.0e5),
        ]
        fixed = None
    elif param_mode == "isotropic":
        specs = [
            ("lame_scale", np.array([[1.05, 0.95], [0.96, 1.04]][:ns_r]), 1.0),
            ("density_scale", np.linspace(0.94, 1.06, ns_r), 1.0),
            ("damping_scale", np.linspace(1.10, 0.90, ns_r), 1.0),
            ("fluid_bulk_scale", np.linspace(1.06, 0.94, nf_r), 1.0),
            ("fluid_density_scale", np.linspace(0.95, 1.05, nf_r), 1.0),
        ]
        fixed = {"source_waveform": wf}
    else:
        c_scale = float(np.max(np.abs(solver._basis_base)))
        specs = [
            ("voigt_C", solver._basis_base.copy(), c_scale),
            ("damping_scale", np.array([1.10]), 1.0),
        ]
        fixed = {"source_waveform": wf}

    assert_cuda_gradcheck_deterministic(
        solver,
        specs,
        fixed_kwargs=fixed,
        label=f"mf_3d_q{degree}_cuda_det_{param_mode}_{obs}",
    )
