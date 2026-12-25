"""Gate G3 FD-gradient and CUDA determinism matrix for unstructured 2D & 3D CSR backends.

Covers:
  - Unstructured 2D CSR: curved Tri7, curved Quad9, and 4-region warped Quad9
  - Unstructured 3D Tet CSR: Tet4 and curved Tet15 (CJT)
  - Unstructured 3D Hex CSR: warped Hex8 (multi-region & coupled) and curved Hex27
"""

from __future__ import annotations

import numpy as np
import pytest
from tests.gradients._helpers import (
    DEVICE_PARAMS,
    HAS_CUDA,
    HAS_GMSH,
    VOIGT6_NAMES,
    VOIGT6_ZERO_IN_ISO_INDICES,
    VOIGT21_NAMES,
    VOIGT21_ZERO_IN_ISO_INDICES,
    assert_central_fd_gradients,
    assert_cuda_gradcheck_deterministic,
    build_2d_unstructured_model,
    build_2d_warped_quad9_multiregion_model,
    build_3d_hex_csr_model,
    build_3d_tet_model,
    make_waveform,
)

from wavesimfem.autograd import DifferentiableWaveSolver


# ---------------------------------------------------------------------------
# Fast CI Gate: Pure-NumPy Warped Unstructured 3D Hex8 CSR (Zero Gmsh Cost)
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_ci_unstructured_3d_hex8_csr_multiregion_fd() -> None:
    """Fast CI gate: warped 4-region 3D Hex8 CSR verifies all material scales & waveform <= 1e-7."""
    model = build_3d_hex_csr_model(
        degree=1,
        observable="particle_velocity",
        anisotropic=True,
        visco=True,
        sponge=True,
        multiregion=True,
    )
    assert model.mesh.cell_type == "hex8"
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

    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=True, seed=201)
    assert_central_fd_gradients(
        solver,
        {
            "stiffness_scale": np.array([1.06, 0.94]),
            "density_scale": np.array([0.93, 1.07]),
            "damping_scale": np.array([1.14, 0.86]),
            "fluid_bulk_scale": np.array([1.07, 0.93]),
            "fluid_density_scale": np.array([0.94, 1.06]),
            "source_waveform": wf,
        },
        check_per_entry=True,
        rtol=1e-7,
        label="ci_unstruct_hex8_mr_pvel",
    )


# ---------------------------------------------------------------------------
# Unstructured 2D CSR: Curved Tri7 & Quad9 (CPU & CUDA)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not HAS_GMSH, reason="gmsh required")
@pytest.mark.parametrize("element_type", ["triangle", "quad"])
@pytest.mark.parametrize("device", DEVICE_PARAMS)
@pytest.mark.parametrize("observable", ["displacement", "particle_velocity"])
def test_unstructured_2d_tri7_quad9_all_scales_fd(
    element_type: str, device: str, observable: str
) -> None:
    """Curved 2D Tri7 / Quad9 CSR verifies all scale families + source_waveform <= 1e-7."""
    model = build_2d_unstructured_model(
        element_type=element_type,
        observable=observable,
        anisotropic=True,
        visco=True,
        sponge=True,
    )
    expected_ct = "tri7" if element_type == "triangle" else "quad9"
    assert model.mesh.cell_type == expected_ct

    solver = DifferentiableWaveSolver(
        model, device=device, precision="double", n_steps=6, sample_every=2, checkpoint_every=2
    )
    assert solver.engine == "csr"
    wf = make_waveform(
        solver.n_steps, amplitude=1.0e5, two_d=(observable == "displacement"), seed=211
    )
    assert_central_fd_gradients(
        solver,
        {
            "stiffness_scale": np.array([1.06]),
            "density_scale": np.array([0.94]),
            "damping_scale": np.array([1.15]),
            "fluid_bulk_scale": np.array([1.08]),
            "fluid_density_scale": np.array([0.93]),
            "source_waveform": wf,
        },
        check_per_entry=True,
        rtol=1e-7,
        label=f"unstruct_2d_{expected_ct}_{observable}_{device}",
    )


@pytest.mark.skipif(not HAS_GMSH, reason="gmsh required")
@pytest.mark.parametrize("element_type", ["triangle", "quad"])
@pytest.mark.parametrize("device", DEVICE_PARAMS)
def test_unstructured_2d_tri7_quad9_voigt6_and_iso_offdiagonals_fd(
    element_type: str, device: str
) -> None:
    """Curved 2D Tri7 / Quad9 verifies all 6 Voigt components (monoclinic + zero-in-iso C16/C26)."""
    # 1. Rotated monoclinic baseline: all 6 Voigt entries non-zero
    m_aniso = build_2d_unstructured_model(
        element_type=element_type,
        observable="displacement",
        anisotropic=True,
        visco=True,
        sponge=True,
    )
    s_aniso = DifferentiableWaveSolver(
        m_aniso, device=device, precision="double", n_steps=6, sample_every=2, checkpoint_every=2
    )
    wf = make_waveform(s_aniso.n_steps, amplitude=1.0e5, two_d=False, seed=221)
    rng = np.random.default_rng(222)
    vc = s_aniso._basis_base * (1.0 + 0.04 * rng.standard_normal((1, 6)))
    assert_central_fd_gradients(
        s_aniso,
        {"voigt_C": vc},
        fixed_kwargs={"source_waveform": wf},
        check_per_entry=True,
        param_scales={"voigt_C": float(np.max(np.abs(vc)))},
        entry_names={"voigt_C": VOIGT6_NAMES},
        rtol=1e-7,
        label=f"unstruct_2d_{element_type}_voigt6_C_{device}",
    )

    # 2. Isotropic baseline: direct perturbation of zero-in-isotropic off-diagonals C16, C26
    m_iso = build_2d_unstructured_model(
        element_type=element_type,
        observable="displacement",
        anisotropic=False,
        visco=True,
        sponge=True,
    )
    s_iso = DifferentiableWaveSolver(
        m_iso, device=device, precision="double", n_steps=6, sample_every=2, checkpoint_every=2
    )
    vc_iso = s_iso._basis_base.copy()
    for idx in VOIGT6_ZERO_IN_ISO_INDICES:
        assert vc_iso[0, idx] == 0.0
    assert_central_fd_gradients(
        s_iso,
        {"voigt_C": vc_iso},
        fixed_kwargs={"source_waveform": wf},
        check_per_entry=True,
        param_scales={"voigt_C": float(np.max(np.abs(vc_iso)))},
        entry_names={"voigt_C": VOIGT6_NAMES},
        rtol=1e-7,
        label=f"unstruct_2d_{element_type}_voigt6_iso_offdiag_{device}",
    )


@pytest.mark.parametrize("device", DEVICE_PARAMS)
@pytest.mark.parametrize("observable", ["velocity", "pressure", "particle_velocity"])
def test_unstructured_2d_warped_quad9_multiregion_multisensor_fd(
    device: str, observable: str
) -> None:
    """Warped 4-region Quad9 with sensors spanning BOTH solid or BOTH fluid regions <= 1e-7."""
    model = build_2d_warped_quad9_multiregion_model(observable=observable)
    solver = DifferentiableWaveSolver(
        model, device=device, precision="double", n_steps=6, sample_every=2, checkpoint_every=2
    )
    assert solver.n_solid_regions == 2 and solver.n_fluid_regions == 2
    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=False, seed=231)
    assert_central_fd_gradients(
        solver,
        {
            "stiffness_scale": np.array([1.05, 0.95]),
            "density_scale": np.array([0.94, 1.06]),
            "damping_scale": np.array([1.12, 0.88]),
            "fluid_bulk_scale": np.array([1.07, 0.93]),
            "fluid_density_scale": np.array([0.95, 1.05]),
            "source_waveform": wf,
        },
        check_per_entry=True,
        rtol=1e-7,
        label=f"unstruct_2d_quad9_mr_{observable}_{device}",
    )


# ---------------------------------------------------------------------------
# Unstructured 3D Tet CSR: Tet4 & Curved Tet15 (CPU & CUDA)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not HAS_GMSH, reason="gmsh required")
@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("device", DEVICE_PARAMS)
@pytest.mark.parametrize("observable", ["displacement", "particle_velocity"])
def test_unstructured_3d_tet4_tet15_scalar_fd(degree: int, device: str, observable: str) -> None:
    """3D Tet4 & curved Tet15 CSR verify scalar stiffness, density, damping, fluid, waveform <= 1e-7."""
    model = build_3d_tet_model(
        degree=degree, observable=observable, anisotropic=True, visco=True, sponge=True
    )
    expected_ct = "tet4" if degree == 1 else "tet15"
    assert model.mesh.cell_type == expected_ct

    n_steps = 8 if (degree == 2 and observable == "displacement") else 6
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
    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=(degree == 1), seed=241 + degree)
    assert_central_fd_gradients(
        solver,
        {
            "stiffness_scale": np.array([1.05]),
            "density_scale": np.array([0.94]),
            "damping_scale": np.array([1.14]),
            "fluid_bulk_scale": np.array([1.07]),
            "fluid_density_scale": np.array([0.93]),
            "source_waveform": wf,
        },
        check_per_entry=True,
        rtol=1e-7,
        label=f"unstruct_3d_{expected_ct}_scalar_{observable}_{device}",
    )


@pytest.mark.skipif(not HAS_GMSH, reason="gmsh required")
@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("device", DEVICE_PARAMS)
def test_unstructured_3d_tet4_tet15_isotropic_lame_fd(degree: int, device: str) -> None:
    """3D Tet4 & curved Tet15 CSR verify isotropic lame_scale and lame_params <= 1e-7."""
    model = build_3d_tet_model(
        degree=degree, observable="pressure", anisotropic=False, visco=True, sponge=True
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
    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=False, seed=251)
    assert_central_fd_gradients(
        solver,
        {"lame_scale": np.array([[1.06, 0.94]])},
        fixed_kwargs={"source_waveform": wf},
        check_per_entry=True,
        entry_names={"lame_scale": ("lam", "mu")},
        rtol=1e-7,
        label=f"unstruct_3d_tet_p{degree}_lame_scale_{device}",
    )
    lame_p = solver._lame_base * np.array([[0.95, 1.05]], dtype=np.float64)
    assert_central_fd_gradients(
        solver,
        {"lame_params": lame_p},
        fixed_kwargs={"source_waveform": wf},
        check_per_entry=True,
        param_scales={"lame_params": float(np.max(np.abs(lame_p)))},
        entry_names={"lame_params": ("lam", "mu")},
        rtol=1e-7,
        label=f"unstruct_3d_tet_p{degree}_lame_params_{device}",
    )


@pytest.mark.slow
@pytest.mark.skipif(not HAS_GMSH, reason="gmsh required")
@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("device", DEVICE_PARAMS)
def test_unstructured_3d_tet_voigt21_all_components_fd(degree: int, device: str) -> None:
    """3D Tet4 & Tet15 CSR verify all 21 Voigt components (triclinic + zero-in-iso off-diagonals)."""
    m_aniso = build_3d_tet_model(
        degree=degree, observable="displacement", anisotropic=True, visco=True, sponge=True
    )
    s_aniso = DifferentiableWaveSolver(
        m_aniso,
        device=device,
        backend="csr",
        parameterization="voigt",
        precision="double",
        n_steps=6,
        sample_every=2,
        checkpoint_every=2,
    )
    wf = make_waveform(s_aniso.n_steps, amplitude=1.0e5, two_d=False, seed=261)
    rng = np.random.default_rng(262)
    vc = s_aniso._basis_base * (1.0 + 0.03 * rng.standard_normal((1, 21)))
    assert_central_fd_gradients(
        s_aniso,
        {"voigt_C": vc},
        fixed_kwargs={"source_waveform": wf},
        check_per_entry=True,
        param_scales={"voigt_C": float(np.max(np.abs(vc)))},
        entry_names={"voigt_C": VOIGT21_NAMES},
        rtol=1e-7,
        label=f"unstruct_3d_tet_p{degree}_voigt21_C_{device}",
    )

    # Zero-in-isotropic off-diagonals check on Tet4 (both CPU & CUDA)
    if degree == 1:
        m_iso = build_3d_tet_model(
            degree=1, observable="displacement", anisotropic=False, visco=True, sponge=True
        )
        s_iso = DifferentiableWaveSolver(
            m_iso,
            device=device,
            backend="csr",
            parameterization="voigt",
            precision="double",
            n_steps=6,
            sample_every=2,
            checkpoint_every=2,
        )
        vc_iso = s_iso._basis_base.copy()
        for idx in VOIGT21_ZERO_IN_ISO_INDICES:
            assert vc_iso[0, idx] == 0.0
        assert_central_fd_gradients(
            s_iso,
            {"voigt_C": vc_iso},
            fixed_kwargs={"source_waveform": wf},
            check_per_entry=True,
            param_scales={"voigt_C": float(np.max(np.abs(vc_iso)))},
            entry_names={"voigt_C": VOIGT21_NAMES},
            rtol=1e-7,
            label=f"unstruct_3d_tet4_voigt21_iso_offdiag_{device}",
        )


# ---------------------------------------------------------------------------
# Unstructured 3D Hex CSR: Warped Hex8 & Curved Hex27 (CPU & CUDA)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("device", DEVICE_PARAMS)
@pytest.mark.parametrize(
    "observable", ["displacement", "velocity", "pressure", "particle_velocity"]
)
def test_unstructured_3d_hex8_hex27_csr_scalar_fd(
    degree: int, device: str, observable: str
) -> None:
    """Warped 3D Hex8 (4-region) & Hex27 (coupled) CSR verify all scalar/fluid/waveform <= 1e-7."""
    mr = degree == 1
    model = build_3d_hex_csr_model(
        degree=degree,
        observable=observable,
        anisotropic=True,
        visco=True,
        sponge=True,
        multiregion=mr,
    )
    expected_ct = "hex8" if degree == 1 else "hex27"
    assert model.mesh.cell_type == expected_ct

    n_steps = 8 if (degree == 2 and observable == "displacement") else 6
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
    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=(degree == 1), seed=271 + degree)
    ns_r, nf_r = solver.n_solid_regions, solver.n_fluid_regions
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
        label=f"unstruct_3d_{expected_ct}_scalar_{observable}_{device}",
    )


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("device", DEVICE_PARAMS)
def test_unstructured_3d_hex8_hex27_csr_isotropic_lame_fd(degree: int, device: str) -> None:
    """Warped 3D Hex8 & Hex27 CSR verify isotropic lame_scale and lame_params <= 1e-7."""
    model = build_3d_hex_csr_model(
        degree=degree,
        observable="particle_velocity",
        anisotropic=False,
        visco=True,
        sponge=True,
        multiregion=(degree == 1),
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
    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=False, seed=281)
    ns_r = solver.n_solid_regions
    ls = np.array([[1.06, 0.94], [0.95, 1.07]][:ns_r], dtype=np.float64)
    assert_central_fd_gradients(
        solver,
        {"lame_scale": ls},
        fixed_kwargs={"source_waveform": wf},
        check_per_entry=True,
        rtol=1e-7,
        label=f"unstruct_3d_hex_p{degree}_lame_scale_{device}",
    )
    lp = solver._lame_base * np.array([[0.96, 1.05], [1.04, 0.94]][:ns_r], dtype=np.float64)
    assert_central_fd_gradients(
        solver,
        {"lame_params": lp},
        fixed_kwargs={"source_waveform": wf},
        check_per_entry=True,
        param_scales={"lame_params": float(np.max(np.abs(lp)))},
        rtol=1e-7,
        label=f"unstruct_3d_hex_p{degree}_lame_params_{device}",
    )


@pytest.mark.slow
@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("device", DEVICE_PARAMS)
def test_unstructured_3d_hex8_hex27_csr_voigt21_all_components_fd(degree: int, device: str) -> None:
    """Warped 3D Hex8 & Hex27 CSR verify all 21 Voigt entries (triclinic + zero-in-iso)."""
    m_aniso = build_3d_hex_csr_model(
        degree=degree,
        observable="displacement",
        anisotropic=True,
        visco=True,
        sponge=True,
        multiregion=False,
    )
    s_aniso = DifferentiableWaveSolver(
        m_aniso,
        device=device,
        backend="csr",
        parameterization="voigt",
        precision="double",
        n_steps=6,
        sample_every=2,
        checkpoint_every=2,
    )
    wf = make_waveform(s_aniso.n_steps, amplitude=1.0e5, two_d=False, seed=291)
    rng = np.random.default_rng(292)
    vc = s_aniso._basis_base * (1.0 + 0.03 * rng.standard_normal((1, 21)))
    assert_central_fd_gradients(
        s_aniso,
        {"voigt_C": vc},
        fixed_kwargs={"source_waveform": wf},
        check_per_entry=True,
        param_scales={"voigt_C": float(np.max(np.abs(vc)))},
        entry_names={"voigt_C": VOIGT21_NAMES},
        rtol=1e-7,
        label=f"unstruct_3d_hex_p{degree}_voigt21_C_{device}",
    )

    if degree == 1:
        m_iso = build_3d_hex_csr_model(
            degree=1,
            observable="displacement",
            anisotropic=False,
            visco=True,
            sponge=True,
            multiregion=False,
        )
        s_iso = DifferentiableWaveSolver(
            m_iso,
            device=device,
            backend="csr",
            parameterization="voigt",
            precision="double",
            n_steps=6,
            sample_every=2,
            checkpoint_every=2,
        )
        vc_iso = s_iso._basis_base.copy()
        for idx in VOIGT21_ZERO_IN_ISO_INDICES:
            assert vc_iso[0, idx] == 0.0
        assert_central_fd_gradients(
            s_iso,
            {"voigt_C": vc_iso},
            fixed_kwargs={"source_waveform": wf},
            check_per_entry=True,
            param_scales={"voigt_C": float(np.max(np.abs(vc_iso)))},
            entry_names={"voigt_C": VOIGT21_NAMES},
            rtol=1e-7,
            label=f"unstruct_3d_hex8_voigt21_iso_offdiag_{device}",
        )


# ---------------------------------------------------------------------------
# CUDA Determinism (nondet_tol=0.0) Across ALL Unstructured CSR Backends
# ---------------------------------------------------------------------------
@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")
@pytest.mark.parametrize(
    "kind",
    [
        pytest.param("tri7", marks=pytest.mark.skipif(not HAS_GMSH, reason="gmsh required")),
        pytest.param("quad9", marks=pytest.mark.skipif(not HAS_GMSH, reason="gmsh required")),
        "quad9_mr",
        pytest.param("tet4", marks=pytest.mark.skipif(not HAS_GMSH, reason="gmsh required")),
        pytest.param(
            "tet15",
            marks=[
                pytest.mark.skipif(not HAS_GMSH, reason="gmsh required"),
                pytest.mark.xfail(
                    strict=True,
                    reason=(
                        "WS4-24: _CupyBackend.spmv calls non-deterministic cuSPARSE "
                        "CUSPARSE_CSRMV_ALG1 on wide-row Tet15 CSR (solvers_gpu.py:80-81)"
                    ),
                ),
            ],
        ),
        "hex8",
        "hex27",
    ],
)
def test_unstructured_csr_cuda_deterministic_gradcheck(kind: str) -> None:
    """Every unstructured 2D/3D CSR backend passes torch.autograd.gradcheck(nondet_tol=0.0) on CUDA."""
    if kind == "tri7":
        model = build_2d_unstructured_model(
            element_type="triangle", observable="particle_velocity", anisotropic=True, visco=True
        )
        param_mode = "auto"
    elif kind == "quad9":
        model = build_2d_unstructured_model(
            element_type="quad", observable="displacement", anisotropic=True, visco=True
        )
        param_mode = "auto"
    elif kind == "quad9_mr":
        model = build_2d_warped_quad9_multiregion_model(observable="particle_velocity")
        param_mode = "auto"
    elif kind == "tet4":
        model = build_3d_tet_model(degree=1, observable="particle_velocity", anisotropic=False)
        param_mode = "isotropic"
    elif kind == "tet15":
        model = build_3d_tet_model(degree=2, observable="pressure", anisotropic=True)
        param_mode = "scalar"
    elif kind == "hex8":
        model = build_3d_hex_csr_model(
            degree=1, observable="particle_velocity", anisotropic=False, multiregion=True
        )
        param_mode = "isotropic"
    else:
        model = build_3d_hex_csr_model(
            degree=2, observable="displacement", anisotropic=True, multiregion=False
        )
        param_mode = "scalar"

    solver = DifferentiableWaveSolver(
        model,
        device="cuda",
        backend="csr",
        parameterization=param_mode,
        precision="double",
        n_steps=4,
        sample_every=2,
        checkpoint_every=2,
    )
    wf = make_waveform(solver.n_steps, amplitude=1.0e5, two_d=False, seed=299)
    ns_r, nf_r = solver.n_solid_regions, solver.n_fluid_regions
    specs: list[tuple[str, np.ndarray, float]] = [
        ("density_scale", np.linspace(0.94, 1.06, ns_r), 1.0),
        ("damping_scale", np.linspace(1.10, 0.90, ns_r), 1.0),
        ("fluid_bulk_scale", np.linspace(1.07, 0.93, nf_r), 1.0),
        ("fluid_density_scale", np.linspace(0.95, 1.05, nf_r), 1.0),
        ("source_waveform", wf, 1.0e5),
    ]
    if param_mode == "isotropic":
        specs.insert(0, ("lame_scale", np.array([[1.05, 0.95], [0.96, 1.04]][:ns_r]), 1.0))
    else:
        specs.insert(0, ("stiffness_scale", np.linspace(1.05, 0.95, ns_r), 1.0))

    assert_cuda_gradcheck_deterministic(
        solver,
        specs,
        label=f"unstruct_csr_cuda_det_{kind}",
    )
