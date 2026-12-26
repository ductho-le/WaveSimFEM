"""Gate G3 FD-gradient and CUDA determinism matrix for 3D structured CSR (Q1/Q2)."""

from __future__ import annotations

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


@pytest.mark.ci
def test_ci_3d_csr_structured_multiregion_fd() -> None:
    """Fast CI gate: 3D structured CSR multi-region + multi-sensor across regions <= 1e-7."""
    model = build_3d_multiregion_model(
        observable="particle_velocity",
        degree=1,
        anisotropic=True,
        visco=True,
        sponge=True,
        two_regions_each=True,
    )
    solver = DifferentiableWaveSolver(
        model,
        device="cpu",
        backend="csr",
        parameterization="scalar",
        precision="double",
        n_steps=6,
        sample_every=2,
        checkpoint_every=2,
    )
    assert solver.engine == "csr"
    assert solver.n_solid_regions == 2 and solver.n_fluid_regions == 2

    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=True, seed=101)
    assert_central_fd_gradients(
        solver,
        {
            "stiffness_scale": np.array([1.06, 0.94]),
            "density_scale": np.array([0.93, 1.07]),
            "damping_scale": np.array([1.15, 0.85]),
            "fluid_bulk_scale": np.array([1.08, 0.92]),
            "fluid_density_scale": np.array([0.94, 1.06]),
            "source_waveform": wf,
        },
        check_per_entry=True,
        rtol=1e-7,
        label="ci_3d_csr_mr_pvel",
    )


@pytest.mark.parametrize("device", DEVICE_PARAMS)
@pytest.mark.parametrize(
    "observable", ["displacement", "velocity", "pressure", "particle_velocity"]
)
@pytest.mark.parametrize("degree", [1, 2])
def test_3d_csr_structured_multiregion_observables_fd(
    device: str, observable: str, degree: int
) -> None:
    """3D structured CSR Q1/Q2 multi-region (2 solids + 2 fluids) across all 4 observables."""
    model = build_3d_multiregion_model(
        observable=observable,
        degree=degree,
        anisotropic=True,
        visco=True,
        sponge=True,
        two_regions_each=True,
    )
    n_steps = 8 if degree == 2 else 6
    solver = DifferentiableWaveSolver(
        model,
        device=device,
        backend="csr",
        parameterization="scalar",
        precision="double",
        n_steps=n_steps,
        sample_every=2,
        checkpoint_every=2,
    )
    assert solver.engine == "csr"
    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=(degree == 1), seed=111 + degree)
    assert_central_fd_gradients(
        solver,
        {
            "stiffness_scale": np.array([1.05, 0.96]),
            "density_scale": np.array([0.94, 1.05]),
            "damping_scale": np.array([1.12, 0.88]),
            "fluid_bulk_scale": np.array([1.06, 0.94]),
            "fluid_density_scale": np.array([0.93, 1.07]),
            "source_waveform": wf,
        },
        check_per_entry=True,
        rtol=1e-7,
        label=f"3d_csr_q{degree}_{observable}_{device}",
    )


@pytest.mark.parametrize("device", DEVICE_PARAMS)
@pytest.mark.parametrize("observable", ["displacement", "particle_velocity"])
def test_3d_csr_structured_isotropic_lame_fd(device: str, observable: str) -> None:
    """3D structured CSR parameterization='isotropic' verifies lame_scale and lame_params <= 1e-7."""
    model = build_3d_multiregion_model(
        observable=observable,
        degree=1,
        anisotropic=False,
        visco=True,
        sponge=True,
        two_regions_each=True,
    )
    solver = DifferentiableWaveSolver(
        model,
        device=device,
        backend="csr",
        parameterization="isotropic",
        precision="double",
        n_steps=6,
        sample_every=2,
        checkpoint_every=2,
    )
    assert solver.engine == "csr"
    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=False, seed=121)

    lame_sc = np.array([[1.06, 0.94], [0.95, 1.07]], dtype=np.float64)
    assert_central_fd_gradients(
        solver,
        {
            "lame_scale": lame_sc,
            "density_scale": np.array([0.94, 1.05]),
            "damping_scale": np.array([1.10, 0.90]),
            "fluid_bulk_scale": np.array([1.07, 0.93]),
            "fluid_density_scale": np.array([0.95, 1.05]),
        },
        fixed_kwargs={"source_waveform": wf},
        check_per_entry=True,
        entry_names={"lame_scale": ("r0.lam", "r0.mu", "r1.lam", "r1.mu")},
        rtol=1e-7,
        label=f"3d_csr_lame_scale_{observable}_{device}",
    )

    lame_p = solver._lame_base * np.array([[0.96, 1.05], [1.04, 0.93]], dtype=np.float64)
    assert_central_fd_gradients(
        solver,
        {"lame_params": lame_p},
        fixed_kwargs={"source_waveform": wf},
        check_per_entry=True,
        param_scales={"lame_params": float(np.max(np.abs(lame_p)))},
        entry_names={"lame_params": ("r0.lam", "r0.mu", "r1.lam", "r1.mu")},
        rtol=1e-7,
        label=f"3d_csr_lame_params_{observable}_{device}",
    )


@pytest.mark.slow
@pytest.mark.parametrize("device", DEVICE_PARAMS)
def test_3d_csr_structured_voigt21_triclinic_fd(device: str) -> None:
    """All 21 3D Voigt components (triclinic voigt_C & voigt_scale) match FD <= 1e-7 per entry."""
    model = build_3d_multiregion_model(
        observable="displacement",
        degree=1,
        anisotropic=True,
        visco=True,
        sponge=True,
        two_regions_each=False,
    )
    solver = DifferentiableWaveSolver(
        model,
        device=device,
        backend="csr",
        parameterization="voigt",
        precision="double",
        n_steps=6,
        sample_every=2,
        checkpoint_every=2,
    )
    assert solver.engine == "csr" and solver._n_voigt == 21
    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=False, seed=131)
    rng = np.random.default_rng(132)

    vc = solver._basis_base * (1.0 + 0.03 * rng.standard_normal((1, 21)))
    assert_central_fd_gradients(
        solver,
        {"voigt_C": vc},
        fixed_kwargs={"source_waveform": wf},
        check_per_entry=True,
        param_scales={"voigt_C": float(np.max(np.abs(vc)))},
        entry_names={"voigt_C": VOIGT21_NAMES},
        rtol=1e-7,
        label=f"3d_csr_voigt21_C_{device}",
    )

    vs = 1.0 + 0.04 * rng.standard_normal((1, 21))
    assert_central_fd_gradients(
        solver,
        {"voigt_scale": vs},
        fixed_kwargs={"source_waveform": wf},
        check_per_entry=True,
        entry_names={"voigt_scale": VOIGT21_NAMES},
        rtol=1e-7,
        label=f"3d_csr_voigt21_scale_{device}",
    )


@pytest.mark.slow
@pytest.mark.parametrize("device", DEVICE_PARAMS)
def test_3d_csr_structured_voigt21_zero_in_isotropic_offdiagonals_fd(device: str) -> None:
    """Direct voigt_C at isotropic baseline verifies ALL 21 entries (incl. 12 zero off-diagonals)."""
    model = build_3d_multiregion_model(
        observable="displacement",
        degree=1,
        anisotropic=False,
        visco=True,
        sponge=True,
        two_regions_each=False,
    )
    solver = DifferentiableWaveSolver(
        model,
        device=device,
        backend="csr",
        parameterization="voigt",
        precision="double",
        n_steps=6,
        sample_every=2,
        checkpoint_every=2,
    )
    vc_iso = solver._basis_base.copy()
    for idx in VOIGT21_ZERO_IN_ISO_INDICES:
        assert vc_iso[0, idx] == 0.0, f"Expected zero-in-isotropic entry {VOIGT21_NAMES[idx]}"

    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=False, seed=141)
    assert_central_fd_gradients(
        solver,
        {"voigt_C": vc_iso},
        fixed_kwargs={"source_waveform": wf},
        check_per_entry=True,
        param_scales={"voigt_C": float(np.max(np.abs(vc_iso)))},
        entry_names={"voigt_C": VOIGT21_NAMES},
        rtol=1e-7,
        label=f"3d_csr_voigt21_iso_offdiag_{device}",
    )


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")
@pytest.mark.parametrize(
    ("parameterization", "observable"),
    [
        ("scalar", "displacement"),
        ("scalar", "particle_velocity"),
        ("isotropic", "pressure"),
        ("voigt", "velocity"),
    ],
)
def test_3d_csr_structured_cuda_deterministic_gradcheck(
    parameterization: str, observable: str
) -> None:
    """3D structured CSR CUDA backward passes torch.autograd.gradcheck(nondet_tol=0.0)."""
    is_aniso = parameterization == "voigt"
    model = build_3d_multiregion_model(
        observable=observable,
        degree=1,
        anisotropic=is_aniso,
        visco=True,
        sponge=True,
        two_regions_each=(parameterization != "voigt"),
    )
    solver = DifferentiableWaveSolver(
        model,
        device="cuda",
        backend="csr",
        parameterization=parameterization,
        precision="double",
        n_steps=4,
        sample_every=2,
        checkpoint_every=2,
    )
    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=False, seed=151)
    if parameterization == "scalar":
        specs = [
            ("stiffness_scale", np.array([1.05, 0.95]), 1.0),
            ("density_scale", np.array([0.94, 1.06]), 1.0),
            ("damping_scale", np.array([1.10, 0.90]), 1.0),
            ("fluid_bulk_scale", np.array([1.07, 0.93]), 1.0),
            ("fluid_density_scale", np.array([0.96, 1.04]), 1.0),
            ("source_waveform", wf, 1.0e5),
        ]
        fixed = None
    elif parameterization == "isotropic":
        specs = [
            ("lame_scale", np.array([[1.05, 0.95], [0.96, 1.04]]), 1.0),
            ("fluid_bulk_scale", np.array([1.06, 0.94]), 1.0),
            ("fluid_density_scale", np.array([0.95, 1.05]), 1.0),
        ]
        fixed = {"source_waveform": wf}
    else:
        c_scale = float(np.max(np.abs(solver._basis_base)))
        specs = [("voigt_C", solver._basis_base.copy(), c_scale)]
        fixed = {"source_waveform": wf}

    assert_cuda_gradcheck_deterministic(
        solver,
        specs,
        fixed_kwargs=fixed,
        label=f"3d_csr_cuda_det_{parameterization}_{observable}",
    )
