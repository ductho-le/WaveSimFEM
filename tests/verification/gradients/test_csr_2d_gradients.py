"""Gate G3 FD-gradient and CUDA determinism matrix for 2D structured CSR."""

from __future__ import annotations

import numpy as np
import pytest
from tests.verification.gradients._helpers import (
    DEVICE_PARAMS,
    HAS_CUDA,
    VOIGT6_NAMES,
    VOIGT6_ZERO_IN_ISO_INDICES,
    assert_central_fd_gradients,
    assert_cuda_gradcheck_deterministic,
    build_2d_multiregion_model,
    make_waveform,
)

from wavesimfem.autograd import DifferentiableWaveSolver


@pytest.mark.ci
def test_ci_2d_csr_coupled_all_parameters_fd() -> None:
    """Fast CI gate: 2D multi-region CSR verifies all material scales and waveforms <= 1e-7."""
    model = build_2d_multiregion_model(
        observable="particle_velocity", degree=1, anisotropic=True, visco=True, sponge=True
    )
    solver = DifferentiableWaveSolver(
        model, device="cpu", precision="double", n_steps=6, sample_every=2, checkpoint_every=2
    )
    assert solver.engine == "csr"
    assert solver.n_solid_regions == 2 and solver.n_fluid_regions == 2

    wf_2d = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=True, seed=11)
    assert_central_fd_gradients(
        solver,
        {
            "stiffness_scale": np.array([1.06, 0.94]),
            "density_scale": np.array([0.93, 1.07]),
            "damping_scale": np.array([1.12, 0.88]),
            "fluid_bulk_scale": np.array([1.08, 0.92]),
            "fluid_density_scale": np.array([0.95, 1.05]),
            "source_waveform": wf_2d,
        },
        check_per_entry=True,
        rtol=1e-7,
        label="ci_2d_csr_all_scales_wf2d",
    )

    wf_1d = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=False, seed=13)
    assert_central_fd_gradients(
        solver,
        {"source_waveform": wf_1d},
        check_per_entry=True,
        rtol=1e-7,
        label="ci_2d_csr_wf1d",
    )


@pytest.mark.parametrize("device", DEVICE_PARAMS)
@pytest.mark.parametrize(
    "observable", ["displacement", "velocity", "pressure", "particle_velocity"]
)
@pytest.mark.parametrize("degree", [1, 2])
def test_2d_csr_multiregion_all_observables_fd(device: str, observable: str, degree: int) -> None:
    """2D structured CSR (Q1/Q2, 2 solids + 2 fluids, visco + sponge + rad) across all observables."""
    model = build_2d_multiregion_model(
        observable=observable, degree=degree, anisotropic=True, visco=True, sponge=True
    )
    n_steps = 10 if degree == 2 else 6
    solver = DifferentiableWaveSolver(
        model,
        device=device,
        precision="double",
        n_steps=n_steps,
        sample_every=2,
        checkpoint_every=2,
    )
    assert solver.engine == "csr"
    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=(degree == 1), seed=21 + degree)
    params = {
        "stiffness_scale": np.array([1.05, 0.96]),
        "density_scale": np.array([0.94, 1.06]),
        "damping_scale": np.array([1.14, 0.86]),
        "fluid_bulk_scale": np.array([1.07, 0.93]),
        "fluid_density_scale": np.array([0.92, 1.08]),
        "source_waveform": wf,
    }
    # For 2D Q2 pressure on CUDA, the distant bottom-fluid entry fluid_density_scale[0]
    # has |dL/dp| ~ 1.2e-6 against O(1) loss, so 4-point FP64 central FD hits an
    # unavoidable cancellation noise floor of ~1.4e-7 (even though AD_cuda matches
    # AD_cpu to ~1.7e-16, i.e. 1 ULP). Keep Gate G3 <= 5e-7 on that weak entry and
    # assert direct CPU-vs-CUDA AD parity <= 1e-12 across every parameter entry.
    weak_fd_floor = device == "cuda" and observable == "pressure" and degree == 2
    assert_central_fd_gradients(
        solver,
        params,
        check_per_entry=True,
        rtol=5e-7 if weak_fd_floor else 1e-7,
        label=f"2d_csr_q{degree}_{observable}_{device}",
    )
    if weak_fd_floor:
        import torch

        solver_cpu = DifferentiableWaveSolver(
            model,
            device="cpu",
            precision="double",
            n_steps=n_steps,
            sample_every=2,
            checkpoint_every=2,
        )
        grads_by_dev: dict[str, dict[str, np.ndarray]] = {}
        for tag, slv, t_dev in (
            ("cpu", solver_cpu, torch.device("cpu")),
            ("cuda", solver, torch.device(f"cuda:{solver.device_id}")),
        ):
            t_vars = {
                k: torch.tensor(v, dtype=torch.float64, device=t_dev, requires_grad=True)
                for k, v in params.items()
            }
            y_out = slv(**t_vars)
            loss_val = 0.5 * torch.sum(y_out * y_out)
            loss_val.backward()
            dev_grads: dict[str, np.ndarray] = {}
            for k in params:
                grad_t = t_vars[k].grad
                assert grad_t is not None
                dev_grads[k] = grad_t.detach().cpu().numpy().copy()
            grads_by_dev[tag] = dev_grads
        for k in params:
            g_c = grads_by_dev["cpu"][k]
            g_g = grads_by_dev["cuda"][k]
            denom = np.maximum(np.abs(g_c), 1e-30)
            max_rel = float(np.max(np.abs(g_g - g_c) / denom))
            assert max_rel <= 1e-12, f"[2d_csr_q2_pressure cpu-vs-cuda:{k}] max_rel={max_rel:.3e}"


@pytest.mark.parametrize("device", DEVICE_PARAMS)
def test_2d_csr_voigt6_all_components_rotated_fd(device: str) -> None:
    """All 6 2D Voigt components (incl. monoclinic C16, C26) match FD <= 1e-7 per entry."""
    model = build_2d_multiregion_model(
        observable="displacement", degree=1, anisotropic=True, visco=True, sponge=True
    )
    solver = DifferentiableWaveSolver(
        model, device=device, precision="double", n_steps=6, sample_every=2, checkpoint_every=2
    )
    assert solver._n_voigt == 6
    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=False, seed=31)
    rng = np.random.default_rng(32)

    # 1. Direct physical voigt_C across both solid layers (2 x 6 = 12 components)
    vc = solver._basis_base * (1.0 + 0.04 * rng.standard_normal((2, 6)))
    entry_names = [f"r{r}.{nm}" for r in range(2) for nm in VOIGT6_NAMES]
    assert_central_fd_gradients(
        solver,
        {"voigt_C": vc},
        fixed_kwargs={"source_waveform": wf},
        check_per_entry=True,
        param_scales={"voigt_C": float(np.max(np.abs(vc)))},
        entry_names={"voigt_C": entry_names},
        rtol=1e-7,
        label=f"2d_csr_voigt6_C_{device}",
    )

    # 2. Multiplicative voigt_scale across both solid layers
    vs = 1.0 + 0.05 * rng.standard_normal((2, 6))
    assert_central_fd_gradients(
        solver,
        {"voigt_scale": vs},
        fixed_kwargs={"source_waveform": wf},
        check_per_entry=True,
        entry_names={"voigt_scale": entry_names},
        rtol=1e-7,
        label=f"2d_csr_voigt6_scale_{device}",
    )


@pytest.mark.parametrize("device", DEVICE_PARAMS)
def test_2d_csr_voigt6_zero_in_isotropic_offdiagonals_fd(device: str) -> None:
    """Direct voigt_C perturbation at isotropic baseline verifies zero-in-isotropic C16, C26 <= 1e-7."""
    model = build_2d_multiregion_model(
        observable="displacement", degree=1, anisotropic=False, visco=True, sponge=True
    )
    solver = DifferentiableWaveSolver(
        model, device=device, precision="double", n_steps=6, sample_every=2, checkpoint_every=2
    )
    vc_iso = solver._basis_base.copy()
    for idx in VOIGT6_ZERO_IN_ISO_INDICES:
        assert np.all(vc_iso[:, idx] == 0.0), (
            f"Expected zero-in-isotropic entry {VOIGT6_NAMES[idx]}"
        )

    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=False, seed=41)
    entry_names = [f"r{r}.{nm}" for r in range(2) for nm in VOIGT6_NAMES]
    assert_central_fd_gradients(
        solver,
        {"voigt_C": vc_iso},
        fixed_kwargs={"source_waveform": wf},
        check_per_entry=True,
        param_scales={"voigt_C": float(np.max(np.abs(vc_iso)))},
        entry_names={"voigt_C": entry_names},
        rtol=1e-7,
        label=f"2d_csr_voigt6_iso_offdiag_{device}",
    )


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")
@pytest.mark.parametrize(
    "observable", ["displacement", "velocity", "pressure", "particle_velocity"]
)
def test_2d_csr_cuda_deterministic_gradcheck(observable: str) -> None:
    """2D CSR CUDA backward passes torch.autograd.gradcheck(nondet_tol=0.0) across observables."""
    model = build_2d_multiregion_model(
        observable=observable, degree=2, anisotropic=True, visco=True, sponge=True
    )
    solver = DifferentiableWaveSolver(
        model, device="cuda", precision="double", n_steps=4, sample_every=2, checkpoint_every=2
    )
    wf_2d = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=True, seed=51)
    assert_cuda_gradcheck_deterministic(
        solver,
        [
            ("stiffness_scale", np.array([1.05, 0.95]), 1.0),
            ("density_scale", np.array([0.94, 1.06]), 1.0),
            ("damping_scale", np.array([1.10, 0.90]), 1.0),
            ("fluid_bulk_scale", np.array([1.07, 0.93]), 1.0),
            ("fluid_density_scale", np.array([0.96, 1.04]), 1.0),
            ("source_waveform", wf_2d, 1.0e5),
        ],
        label=f"2d_csr_cuda_det_{observable}",
    )

    if observable == "displacement":
        c_scale = float(np.max(np.abs(solver._basis_base)))
        assert_cuda_gradcheck_deterministic(
            solver,
            [("voigt_C", solver._basis_base.copy(), c_scale)],
            fixed_kwargs={"source_waveform": wf_2d},
            label="2d_csr_cuda_det_voigt6",
        )
