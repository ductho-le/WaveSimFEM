"""Stage 3 verification gate for checkpointed zero-copy PyTorch discrete adjoint."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from wavesimfem import DifferentiableWaveSolver, parse_and_resolve_config  # noqa: E402
from wavesimfem.device import detect_available_devices  # noqa: E402
from wavesimfem.solvers import build_problem, solve_explicit_csr  # noqa: E402

HAS_CUDA = bool(torch.cuda.is_available() and any(d.is_gpu for d in detect_available_devices()))
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)] if HAS_CUDA else ["cpu"]


def _coupled_multilayer_model(
    *,
    observable: str = "pressure",
    nx: int = 8,
    ny_water: int = 4,
    ny_s0: int = 2,
    ny_s1: int = 2,
    degree: int = 1,
    alpha: float = 2.0e5,
    beta: float = 5.0e-10,
):
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"sensing_length": 0.016, "absorb_length": 0.004},
            "structure": {
                "mode": "plate_on_halfspace",
                "layers": [
                    {
                        "name": "ply0",
                        "thickness": 1.0e-3,
                        "material_model": "viscoelastic",
                        "rho": 1600.0,
                        "C": [31.7e9, 13.4e9, 1.2e9, 20.2e9, -0.8e9, 6.38e9],
                        "Cv": [80.0, 25.0, 4.0, 60.0, -2.0, 18.0],
                    },
                    {
                        "name": "ply1",
                        "thickness": 1.0e-3,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                ],
                "substrate": {
                    "name": "water",
                    "thickness": 4.0e-3,
                    "absorb_depth": 1.5e-3,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1480.0,
                },
            },
            "mesh": {"nx": nx, "ny_per_region": [ny_water, ny_s0, ny_s1], "degree": degree},
            "acoustic_boundaries": {
                "top": "rigid",
                "bottom": "radiation",
                "left": "radiation",
                "right": "rigid",
            },
            "absorbing_boundaries": {"alpha": alpha, "beta": beta},
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "source_x": 0.012,
            },
            "sensors": {
                "observable": observable,
                "region": "water" if observable in ("pressure", "particle_velocity") else "ply1",
                "sensor_y": -1.5e-3 if observable in ("pressure", "particle_velocity") else 2.0e-3,
                "n_sensors": 2,
                "sensor_offset": 0.001,
                "sensor_pitch": 0.002,
                "sample_rate": "50 MHz",
            },
            "solver": {"type": "explicit", "CFL": 0.6, "duration": 2.0e-6, "engine": "csr"},
            "postprocess": {"run_postprocess": False},
        }
    )
    return build_problem(cfg)


@pytest.mark.parametrize("device", DEVICES)
def test_forward_parity_with_csr_solver(device: str) -> None:
    """Physical-coordinate forward pass matches solve_explicit_csr to machine precision."""
    model = _coupled_multilayer_model(observable="pressure", nx=10, ny_water=5, degree=2)
    solver = DifferentiableWaveSolver(
        model,
        device=device,
        precision="double",
        n_steps=16,
        sample_every=4,
    )
    ref = solve_explicit_csr(
        build_problem({**model.cfg, "dt": solver.dt, "duration": solver.dt * solver.n_steps}),
        device=device,
        quiet=True,
    )
    with torch.no_grad():
        y = solver()
    if device == "cuda":
        assert y.is_cuda
    # Match at exact sample steps (stride=4 vs ref stride)
    ref_p = ref.histories["sensor_data_pressure"]
    # Interpolate or compare at exact shared timestamps
    idx_ref = [round(t / (ref.dt * ref.runtime["sample_stride"])) for t in solver.times]
    p_ref_aligned = ref_p[idx_ref]
    p_ad = y.cpu().numpy()
    rel = float(np.linalg.norm(p_ad - p_ref_aligned) / np.linalg.norm(p_ref_aligned))
    assert rel < 1e-13, f"Forward parity mismatch on {device}: {rel:.3e}"


@pytest.mark.parametrize("device", DEVICES)
def test_gradcheck_coupled_all_parameters_and_decimation(device: str) -> None:
    """torch.autograd.gradcheck passes rtol=1e-9, atol=1e-11 on coupled multi-layer model."""
    model = _coupled_multilayer_model(observable="pressure", nx=6, ny_water=4, degree=1)
    solver = DifferentiableWaveSolver(
        model,
        device=device,
        precision="double",
        n_steps=12,
        sample_every=4,
        checkpoint_every=3,
    )
    t_dev = torch.device(f"cuda:{solver.device_id}" if device == "cuda" else "cpu")

    # 1. stiffness_scale, density_scale (shared inter-layer nodes + mass sponge!),
    #    damping_scale, fluid_bulk_scale, fluid_density_scale, source_waveform (n_steps, 4)
    stiff = torch.tensor([1.05, 0.95], dtype=torch.float64, device=t_dev, requires_grad=True)
    dens = torch.tensor([0.92, 1.08], dtype=torch.float64, device=t_dev, requires_grad=True)
    damp = torch.tensor([1.15, 0.85], dtype=torch.float64, device=t_dev, requires_grad=True)
    fbulk = torch.tensor([1.10], dtype=torch.float64, device=t_dev, requires_grad=True)
    fdens = torch.tensor([0.93], dtype=torch.float64, device=t_dev, requires_grad=True)
    rng = np.random.default_rng(42)
    src = torch.tensor(
        rng.normal(0.0, 1.0, size=(solver.n_steps, 4)) * 1e5,
        dtype=torch.float64,
        device=t_dev,
        requires_grad=True,
    )

    def _fn_scales(st, de, da, fb, fd, sw):
        return solver(
            stiffness_scale=st,
            density_scale=de,
            damping_scale=da,
            fluid_bulk_scale=fb,
            fluid_density_scale=fd,
            source_waveform=sw,
        )

    assert torch.autograd.gradcheck(
        _fn_scales,
        (stiff, dens, damp, fbulk, fdens, src),
        eps=1e-6,
        rtol=1e-9,
        atol=1e-11,
        fast_mode=False,
    )

    # 2. Per-component Voigt scaling (including monoclinic C16, C26 + beta stiffness sponge)
    #    plus 1D source_waveform (n_steps,)
    voigt_sc = torch.ones((2, 6), dtype=torch.float64, device=t_dev, requires_grad=True)
    src_1d = torch.tensor(
        rng.normal(0.0, 1.0, size=(solver.n_steps,)) * 1e5,
        dtype=torch.float64,
        device=t_dev,
        requires_grad=True,
    )

    def _fn_voigt(vs, sw1):
        return solver(voigt_scale=vs, source_waveform=sw1)

    assert torch.autograd.gradcheck(
        _fn_voigt,
        (voigt_sc, src_1d),
        eps=1e-6,
        rtol=1e-9,
        atol=1e-11,
        fast_mode=False,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_gradcheck_particle_velocity_and_solid_velocity(device: str) -> None:
    """Exact gradcheck for particle_velocity (p_int impulse adjoint + sensor 1/rho_f) and velocity."""
    t_dev_str = device
    for obs in ("particle_velocity", "velocity"):
        model = _coupled_multilayer_model(observable=obs, nx=6, ny_water=4, degree=1)
        solver = DifferentiableWaveSolver(
            model,
            device=t_dev_str,
            precision="double",
            n_steps=12,
            sample_every=4,
            checkpoint_every=4,
        )
        t_dev = torch.device(f"cuda:{solver.device_id}" if device == "cuda" else "cpu")
        stiff = torch.tensor([1.03, 0.97], dtype=torch.float64, device=t_dev, requires_grad=True)
        dens = torch.tensor([0.96, 1.04], dtype=torch.float64, device=t_dev, requires_grad=True)
        fbulk = torch.tensor([1.07], dtype=torch.float64, device=t_dev, requires_grad=True)
        fdens = torch.tensor([0.94], dtype=torch.float64, device=t_dev, requires_grad=True)

        def _fn(st, de, fb, fd, _solver=solver):
            return _solver(
                stiffness_scale=st,
                density_scale=de,
                fluid_bulk_scale=fb,
                fluid_density_scale=fd,
            )

        assert torch.autograd.gradcheck(
            _fn,
            (stiff, dens, fbulk, fdens),
            eps=1e-6,
            rtol=1e-9,
            atol=1e-11,
            fast_mode=False,
        )


@pytest.mark.parametrize("device", DEVICES)
def test_gradcheck_unstructured_tri7_coupled(device: str) -> None:
    """Exact gradcheck on curved unstructured Tri7 fluid-solid cylinder model."""
    pytest.importorskip("gmsh")
    cfg = parse_and_resolve_config(
        custom_cfg={
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "solid",
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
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
                    "geometry": "cylinder_in_fluid",
                    "radius_cylinder": 4.0e-3,
                    "radius_outer": 9.0e-3,
                    "h_mesh": 3.5e-3,
                    "h_cylinder": 2.5e-3,
                },
            },
            "mesh": {
                "source": "parametric_defect",
                "element_type": "triangle",
                "degree": 2,
                "lumping": "cjt",
            },
            "acoustic_boundaries": {"outer": "radiation"},
            "absorbing_boundaries": {
                "type": "radial",
                "radial": {"center": [0.0, 0.0], "r_in": 6.5e-3, "r_out": 9.0e-3},
                "alpha": 1.0e5,
                "beta": 0.0,
            },
            "excitation": {
                "source_kind": "acoustic_volume",
                "source_region": "fluid",
                "source_center": [-5.5e-3, 0.0],
                "f_center": 300.0e3,
                "source_amplitude": 1.0,
            },
            "sensors": {"observable": "pressure", "points": [[5.5e-3, 0.0]]},
            "solver": {"type": "explicit", "CFL": 0.7, "duration": 2.0e-6},
            "postprocess": {"run_postprocess": False},
        }
    )
    model = build_problem(cfg)
    solver = DifferentiableWaveSolver(
        model,
        device=device,
        precision="double",
        n_steps=8,
        sample_every=2,
        checkpoint_every=3,
    )
    t_dev = torch.device(f"cuda:{solver.device_id}" if device == "cuda" else "cpu")
    stiff = torch.tensor([1.06], dtype=torch.float64, device=t_dev, requires_grad=True)
    dens = torch.tensor([0.95], dtype=torch.float64, device=t_dev, requires_grad=True)
    fbulk = torch.tensor([1.08], dtype=torch.float64, device=t_dev, requires_grad=True)

    assert torch.autograd.gradcheck(
        lambda s, d, fb: solver(stiffness_scale=s, density_scale=d, fluid_bulk_scale=fb),
        (stiff, dens, fbulk),
        eps=1e-6,
        rtol=1e-9,
        atol=1e-11,
        fast_mode=False,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_lbfgs_cfrp_anisotropic_tensor_recovery_and_stability_guard(device: str) -> None:
    """30-iteration PyTorch L-BFGS recovers orthotropic CFRP moduli to <0.1% from noisy A-scans."""
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"sensing_length": 0.025, "absorb_length": 0.005},
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "cfrp",
                    "thickness": 2.0e-3,
                    "material_model": "anisotropic",
                    "rho": 1580.0,
                    "C": [135.0e9, 6.5e9, 0.0, 12.0e9, 0.0, 5.5e9],
                },
            },
            "mesh": {"nx": 24, "ny_per_region": [2], "degree": 2},
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "source_x": 0.010,
                "source_fx": 0.5,
                "source_fy": 1.0,
            },
            "sensors": {
                "observable": "displacement",
                "n_sensors": 4,
                "sensor_offset": 0.004,
                "sensor_pitch": 0.003,
                "sample_rate": "40 MHz",
            },
            "solver": {"type": "explicit", "CFL": 0.7, "duration": 4.5e-6, "engine": "csr"},
            "postprocess": {"run_postprocess": False},
        }
    )
    model = build_problem(cfg)
    dev = device
    solver = DifferentiableWaveSolver(
        model,
        device=dev,
        precision="double",
        max_stiffness_scale=1.6,
        min_density_scale=0.8,
        out_of_box_mode="nan",
    )
    t_dev = torch.device(f"cuda:{solver.device_id}" if device == "cuda" else "cpu")

    # Ground-truth hidden CFRP moduli: perturb (C11, C22, C66) by (+14%, -12%, +16%)
    true_3 = torch.tensor([1.14, 0.88, 1.16], dtype=torch.float64, device=t_dev)

    def _expand_voigt(p3: torch.Tensor) -> torch.Tensor:
        one = torch.ones((), dtype=torch.float64, device=t_dev)
        zero = torch.zeros((), dtype=torch.float64, device=t_dev)
        return torch.stack([p3[0], one, zero, p3[1], zero, p3[2]]).unsqueeze(0)

    with torch.no_grad():
        y_clean = solver(voigt_scale=_expand_voigt(true_3))
        rng = np.random.default_rng(7)
        noise_scale = 1e-4 * float(torch.linalg.norm(y_clean)) / math.sqrt(y_clean.numel())
        y_obs = y_clean + torch.tensor(
            rng.normal(0.0, noise_scale, size=tuple(y_clean.shape)),
            dtype=torch.float64,
            device=t_dev,
        )
        y_scale = float(torch.mean(y_obs * y_obs))

    # Start from unperturbed nominal [1.0, 1.0, 1.0]
    params = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64, device=t_dev, requires_grad=True)
    opt = torch.optim.LBFGS(
        [params],
        lr=1.0,
        max_iter=30,
        tolerance_grad=1e-12,
        tolerance_change=1e-14,
        line_search_fn="strong_wolfe",
    )

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        pred = solver(voigt_scale=_expand_voigt(params))
        loss = torch.mean((pred - y_obs) ** 2) / y_scale
        if torch.isfinite(loss):
            loss.backward()
        return loss

    opt.step(_closure)
    rel_err = torch.max(torch.abs(params.detach() - true_3) / true_3).item()
    assert rel_err < 1e-3, f"Expected <0.1% CFRP modulus recovery error, got {100.0 * rel_err:.4f}%"

    # Proposition 1 out-of-box guard test: both 'nan' and 'raise' modes
    extreme_stiff = torch.tensor([25.0], dtype=torch.float64, device=t_dev)
    out_nan = solver(stiffness_scale=extreme_stiff)
    assert bool(torch.isnan(out_nan).all())

    solver_raise = DifferentiableWaveSolver(
        model,
        device=dev,
        precision="double",
        max_stiffness_scale=1.6,
        n_steps=4,
        sample_every=2,
        out_of_box_mode="raise",
    )
    with pytest.raises(ValueError, match="Proposition 1 stability"):
        solver_raise(stiffness_scale=extreme_stiff)
    with pytest.raises(ValueError, match="positive"):
        solver_raise(density_scale=torch.tensor([-0.1], dtype=torch.float64, device=t_dev))


@pytest.mark.parametrize("device", DEVICES)
def test_autograd_pure_phases_dirichlet_bcs_voigt_c_fp32_and_aliasing(device: str) -> None:
    """Verify pure solid voigt_C, pure fluid pressure_release, Tri7 Dirichlet BCs, FP32, and aliasing."""
    dev = device
    t_dev = torch.device("cuda:0" if device == "cuda" else "cpu")

    # 1. Pure solid + physical voigt_C + non-divisible tail steps (n=11, stride=3)
    cfg_s = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"sensing_length": 0.015, "absorb_length": 0.005},
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "al",
                    "thickness": 1.5e-3,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70.0e9,
                    "nu": 0.33,
                },
            },
            "mesh": {"nx": 8, "ny_per_region": [2], "degree": 1},
            "absorbing_boundaries": {"alpha": 1.0e5, "beta": 2.0e-10},
            "excitation": {"source_kind": "traction", "f_center": 400.0e3, "source_x": 0.012},
            "sensors": {
                "observable": "displacement",
                "n_sensors": 2,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
            },
            "solver": {"type": "explicit", "CFL": 0.6, "duration": 2.0e-6},
            "postprocess": {"run_postprocess": False},
        }
    )
    ss = DifferentiableWaveSolver(
        build_problem(cfg_s),
        device=dev,
        precision="double",
        n_steps=11,
        sample_every=3,
        checkpoint_every=4,
    )
    d0 = torch.tensor(
        ss.basis.solid_regions[0].D_base[None, :] / 1.0e10,
        dtype=torch.float64,
        device=t_dev,
        requires_grad=True,
    )
    assert torch.autograd.gradcheck(
        lambda vc: ss(voigt_C=vc * 1.0e10), (d0,), eps=1e-6, rtol=1e-9, atol=1e-11, fast_mode=False
    )

    # 2. Pure fluid + pressure_release + radiation + particle_velocity
    cfg_f = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"sensing_length": 0.015, "absorb_length": 0.005},
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "water",
                    "thickness": 5.0e-3,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            },
            "mesh": {"nx": 8, "ny_per_region": [4], "degree": 1},
            "acoustic_boundaries": {
                "top": "pressure_release",
                "bottom": "radiation",
                "left": "rigid",
                "right": "rigid",
            },
            "absorbing_boundaries": {"alpha": 1.0e5, "beta": 2.0e-10},
            "excitation": {
                "source_kind": "acoustic_normal_acceleration",
                "source_boundary": "left",
                "source_amplitude": 1.0e3,
                "f_center": 300.0e3,
            },
            "sensors": {
                "observable": "particle_velocity",
                "region": "water",
                "sensor_y": 2.5e-3,
                "n_sensors": 2,
                "sensor_offset": 0.004,
                "sensor_pitch": 0.002,
            },
            "solver": {"type": "explicit", "CFL": 0.6, "duration": 2.0e-6},
            "postprocess": {"run_postprocess": False},
        }
    )
    sf = DifferentiableWaveSolver(
        build_problem(cfg_f),
        device=dev,
        precision="double",
        n_steps=10,
        sample_every=3,
        checkpoint_every=3,
    )
    fb = torch.tensor([1.05], dtype=torch.float64, device=t_dev, requires_grad=True)
    fd = torch.tensor([0.96], dtype=torch.float64, device=t_dev, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda b, d: sf(fluid_bulk_scale=b, fluid_density_scale=d),
        (fb, fd),
        eps=1e-6,
        rtol=1e-9,
        atol=1e-11,
        fast_mode=False,
    )

    # 3. FP32 device/dtype preservation + consecutive forwards before backward (no aliasing)
    s32 = DifferentiableWaveSolver(
        build_problem(cfg_s), device=dev, precision="single", n_steps=8, sample_every=2
    )
    st32 = torch.tensor([1.05], dtype=torch.float32, device="cpu", requires_grad=True)
    y32 = s32(stiffness_scale=st32)
    assert y32.dtype == torch.float32
    (y32**2).sum().backward()
    assert (
        st32.grad is not None
        and st32.grad.dtype == torch.float32
        and st32.grad.device.type == "cpu"
    )

    st1 = torch.tensor([0.95], dtype=torch.float64, device=t_dev, requires_grad=True)
    st2 = torch.tensor([1.15], dtype=torch.float64, device=t_dev, requires_grad=True)
    y1 = ss(stiffness_scale=st1)
    _ = ss(stiffness_scale=st2)
    (y1**2).sum().backward()
    g1_after_y2 = st1.grad.item()
    st1_solo = torch.tensor([0.95], dtype=torch.float64, device=t_dev, requires_grad=True)
    (ss(stiffness_scale=st1_solo) ** 2).sum().backward()
    assert abs(g1_after_y2 - st1_solo.grad.item()) <= 1e-13 * max(1.0, abs(st1_solo.grad.item()))


@pytest.mark.parametrize("device", DEVICES)
def test_autograd_review_regressions_acoustic_pressure_multiregion_tags_and_ckpt(
    device: str,
) -> None:
    """Guard acoustic_pressure + source_waveform, multi-region particle_velocity, tag order, and O(sqrt(N)) ckpt."""
    from wavesimfem.geometry_spec import (
        BoundarySpec,
        IrregularGeometrySpec,
        PhysicalRegionSpec,
        SensorLayoutSpec,
        SpongeSpec,
    )
    from wavesimfem.meshing import MeshQualityReport, UnstructuredMesh
    from wavesimfem.unstructured_ops import build_unstructured_model

    dev = device
    t_dev = torch.device("cuda:0" if device == "cuda" else "cpu")

    # 1. source_waveform must raise with Dirichlet-lifted acoustic_pressure source
    cfg_ap = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"sensing_length": 0.015, "absorb_length": 0.005},
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "water",
                    "thickness": 5.0e-3,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            },
            "mesh": {"nx": 8, "ny_per_region": [4], "degree": 1},
            "excitation": {
                "source_kind": "acoustic_pressure",
                "source_boundary": "left",
                "source_amplitude": 1.0e4,
                "f_center": 300.0e3,
            },
            "sensors": {
                "observable": "pressure",
                "region": "water",
                "sensor_y": 2.5e-3,
                "n_sensors": 2,
                "sensor_offset": 0.004,
                "sensor_pitch": 0.002,
            },
            "solver": {"type": "explicit", "CFL": 0.6, "duration": 2.0e-6},
            "postprocess": {"run_postprocess": False},
        }
    )
    s_ap = DifferentiableWaveSolver(
        build_problem(cfg_ap), device=dev, precision="double", n_steps=6
    )
    with pytest.raises(ValueError, match="source_waveform"):
        s_ap(source_waveform=torch.ones((6, 4), dtype=torch.float64, device=t_dev))

    # 2. Optimal O(sqrt(N)) checkpoint_every without hard cap at 32
    s_long = DifferentiableWaveSolver(
        build_problem(cfg_ap),
        device="cpu",
        precision="double",
        dt=s_ap.dt,
        n_steps=30_000,
        sample_every=1000,
    )
    assert s_long.checkpoint_every == round(math.sqrt(30_000 / 6.0))
    assert s_long.checkpoint_every > 32

    # 3. Unstructured two-fluid-region mesh with non-monotonic tags (20 then 5) and
    # particle_velocity sensors spanning BOTH regions.
    nx, ny = 6, 3
    xs = np.linspace(0.0, 0.012, nx + 1)
    ys = np.linspace(0.0, 0.006, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    cells: list[list[int]] = []
    tags: list[int] = []
    for j in range(ny):
        for i in range(nx):
            n00 = j * (nx + 1) + i
            n10 = n00 + 1
            n11 = n10 + (nx + 1)
            n01 = n00 + (nx + 1)
            cells.append([n00, n10, n11, n01])
            tags.append(20 if i < nx // 2 else 5)
    left_facets = [[j * (nx + 1), (j + 1) * (nx + 1)] for j in range(ny)]
    right_facets = [[j * (nx + 1) + nx, (j + 1) * (nx + 1) + nx] for j in range(ny)]
    facets = np.asarray(left_facets + right_facets, dtype=np.int64)
    facet_tags = np.asarray([101] * ny + [102] * ny, dtype=np.int32)
    pg = {
        "water_left": (2, 20),
        "oil_right": (2, 5),
        "left": (1, 101),
        "right": (1, 102),
    }
    h = 0.002
    mesh = UnstructuredMesh(
        nodes=nodes,
        cell_type="quad4",
        degree=1,
        cells=np.asarray(cells, dtype=np.int64),
        cell_tags=np.asarray(tags, dtype=np.int32),
        facets=facets,
        facet_tags=facet_tags,
        physical_groups=pg,
        quality=MeshQualityReport(
            cell_type="quad4",
            degree=1,
            n_nodes=len(nodes),
            n_cells=len(cells),
            n_facets=len(facets),
            h_min=h,
            h_max=h,
            min_jacobian=h * h / 4.0,
            bbox=(0.0, 0.012, 0.0, 0.006),
            physical_groups=pg,
        ),
    )

    def _make_model(rho0: float, k0: float, rho1: float, k1: float):
        mat0 = {"is_acoustic": True, "rho": rho0, "K": k0, "c_fluid": math.sqrt(k0 / rho0)}
        mat1 = {"is_acoustic": True, "rho": rho1, "K": k1, "c_fluid": math.sqrt(k1 / rho1)}
        spec = IrregularGeometrySpec(
            mesh_source="msh",
            mesh_file=None,
            element_type="quad",
            degree=1,
            lumping="gll",
            cad_units="M",
            unit_scale=1.0,
            mesh_size=h,
            defect_mesh_size=None,
            save_mesh=False,
            regions=(
                PhysicalRegionSpec(name="water_left", material=mat0, physical_tag=20),
                PhysicalRegionSpec(name="oil_right", material=mat1, physical_tag=5),
            ),
            solid_boundaries=(),
            fluid_boundaries=(
                BoundarySpec(physical_group="right", kind="radiation", phase="fluid"),
            ),
            cracks=(),
            sponge=SpongeSpec(kind="none"),
            sensors=SensorLayoutSpec(
                coords=np.array([[0.003, 0.003], [0.009, 0.003]], dtype=np.float64),
                observable="particle_velocity",
                region=None,
            ),
        )
        cfg_u = {
            "f_center": 250.0e3,
            "duration": 2.0e-6,
            "CFL": 0.6,
            "source_kind": "acoustic_normal_acceleration",
            "source_boundary": "left",
            "source_type": "ricker",
            "source_amplitude": 1.0e3,
            "source_cycles": 3.0,
            "source_delay": 1.0e-6,
            "source_width": 0.0,
            "absorb_alpha": 0.0,
            "absorb_beta": 0.0,
            "sample_rate": None,
            "run_postprocess": False,
            "device": "cpu",
        }
        return build_unstructured_model(cfg_u, {}, spec, mesh)

    rho0, k0 = 1000.0, 1000.0 * 1500.0**2
    rho1, k1 = 850.0, 850.0 * 1300.0**2
    model_u = _make_model(rho0, k0, rho1, k1)
    solver_u = DifferentiableWaveSolver(
        model_u, device=dev, precision="double", n_steps=10, sample_every=2, checkpoint_every=4
    )
    # Tag ordering must match spec.regions ("water_left" tag 20 BEFORE "oil_right" tag 5)
    assert [fr.name for fr in solver_u.basis.fluid_regions] == ["water_left", "oil_right"]
    assert solver_u.basis.sensor_fluid_region_idx is None
    assert solver_u.basis.sensor_fluid_region_indices == (0, 1)

    # Exact forward parity against explicitly rebuilt scaled two-fluid model
    fb_sc = np.array([1.12, 0.91], dtype=np.float64)
    fd_sc = np.array([1.18, 0.84], dtype=np.float64)
    model_ref = _make_model(rho0 * fd_sc[0], k0 * fb_sc[0], rho1 * fd_sc[1], k1 * fb_sc[1])
    solver_ref = DifferentiableWaveSolver(
        model_ref, device="cpu", precision="double", dt=solver_u.dt, n_steps=10, sample_every=2
    )
    with torch.no_grad():
        y_scaled = (
            solver_u(
                fluid_bulk_scale=torch.tensor(fb_sc, dtype=torch.float64, device=t_dev),
                fluid_density_scale=torch.tensor(fd_sc, dtype=torch.float64, device=t_dev),
            )
            .cpu()
            .numpy()
        )
        y_ref = solver_ref().cpu().numpy()
    np.testing.assert_allclose(y_scaled, y_ref, rtol=1e-12, atol=1e-13)

    # Exact gradcheck across both fluid regions' bulk modulus & density (including per-sensor 1/rho_r)
    fb_t = torch.tensor(fb_sc, dtype=torch.float64, device=t_dev, requires_grad=True)
    fd_t = torch.tensor(fd_sc, dtype=torch.float64, device=t_dev, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda b, d: solver_u(fluid_bulk_scale=b, fluid_density_scale=d),
        (fb_t, fd_t),
        eps=1e-6,
        rtol=1e-9,
        atol=1e-11,
        fast_mode=False,
    )


def test_wrap_torch_cuda_stream_compat() -> None:
    """Stream wrapper falls back to ExternalStream when PyTorch lacks __cuda_stream__ (<=2.9)."""
    import types

    from wavesimfem.autograd import _wrap_torch_cuda_stream

    calls: list[tuple[str, Any]] = []

    class _FakeStream:
        @staticmethod
        def from_external(obj: Any) -> tuple[str, Any]:
            calls.append(("from_external", obj))
            return ("from_external", obj)

    class _FakeExternalStream:
        def __init__(self, ptr: int, device_id: int = -1) -> None:
            calls.append(("ExternalStream", (ptr, device_id)))
            self.ptr = ptr
            self.device_id = device_id

    fake_cp = types.SimpleNamespace(
        cuda=types.SimpleNamespace(Stream=_FakeStream, ExternalStream=_FakeExternalStream)
    )

    # PyTorch <= 2.9 stream (no __cuda_stream__, integer cuda_stream handle only)
    legacy_stream = types.SimpleNamespace(cuda_stream=0x1234)
    wrapped_legacy = _wrap_torch_cuda_stream(fake_cp, legacy_stream, device_id=2)
    assert isinstance(wrapped_legacy, _FakeExternalStream)
    assert (wrapped_legacy.ptr, wrapped_legacy.device_id) == (0x1234, 2)

    # PyTorch 2.10+ stream implementing __cuda_stream__
    proto_stream = types.SimpleNamespace(cuda_stream=0x5678, __cuda_stream__=lambda: (0, 0x5678))
    wrapped_proto = _wrap_torch_cuda_stream(fake_cp, proto_stream, device_id=0)
    assert wrapped_proto == ("from_external", proto_stream)


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU not available")
def test_wrap_torch_cuda_stream_compat_cuda() -> None:
    """Live CUDA check forcing the ExternalStream fallback path on real CuPy + PyTorch."""
    import types

    import cupy as cp

    from wavesimfem.autograd import _wrap_torch_cuda_stream

    real_t = torch.cuda.current_stream(0)
    legacy_proxy = types.SimpleNamespace(cuda_stream=int(real_t.cuda_stream))
    cp_ext = _wrap_torch_cuda_stream(cp, legacy_proxy, device_id=0)
    with cp_ext:
        t_out = torch.from_dlpack(cp.arange(4, dtype=cp.float64))
        assert float(cp.from_dlpack(t_out.detach()).sum().item()) == 6.0


def test_csr_adjoint_stability_bound_error_and_nonfinite_guards() -> None:
    """ADJ-F001 & ADJ-F002: CSR adjoint raises StabilityBoundError on dt>dt_limit and NonFiniteStateError."""
    from wavesimfem.autograd import StabilityBoundError
    from wavesimfem.errors import NonFiniteStateError

    model = _coupled_multilayer_model(observable="pressure", nx=6, ny_water=4, degree=1)
    solver = DifferentiableWaveSolver(
        model, device="cpu", precision="double", n_steps=8, sample_every=2, checkpoint_every=4
    )
    dt_lim = float(solver.box_bounds["dt_limit"])

    # ADJ-F002: exceeding dt_limit_box raises StabilityBoundError (both with and without n_steps)
    with pytest.raises(StabilityBoundError, match="Proposition 1 stability"):
        DifferentiableWaveSolver(model, device="cpu", dt=dt_lim * 2.0)
    with pytest.raises(StabilityBoundError, match="Proposition 1 stability"):
        DifferentiableWaveSolver(model, device="cpu", dt=dt_lim * 2.0, n_steps=4)

    # ADJ-F001: valid control succeeds, while NaN grad_output raises NonFiniteStateError in backward
    st_ok = torch.tensor([1.0, 1.0], dtype=torch.float64, requires_grad=True)
    y_ok = solver(stiffness_scale=st_ok)
    assert bool(torch.isfinite(y_ok).all())
    y_ok.sum().backward()
    assert st_ok.grad is not None and bool(torch.isfinite(st_ok.grad).all())

    st_bad = torch.tensor([1.0, 1.0], dtype=torch.float64, requires_grad=True)
    y_bad = solver(stiffness_scale=st_bad)
    g_nan = torch.full_like(y_bad, float("nan"))
    with pytest.raises(NonFiniteStateError):
        y_bad.backward(g_nan)

    # ADJ-F001: overflow inside CSR forward (finite in-box params, huge finite waveform)
    # must raise NonFiniteStateError
    huge_wf = torch.full((solver.n_steps, 4), 1.0e305, dtype=torch.float64)
    with pytest.raises(NonFiniteStateError):
        solver(
            stiffness_scale=torch.tensor([1.0, 1.0], dtype=torch.float64),
            source_waveform=huge_wf,
        )


def test_autograd_dt_cfl_validation_and_union_csr_duplicates() -> None:
    """Reject non-positive/NaN/bool dt, cfl, step counts; tolerate missing cfg CFL when dt given; sum duplicate CSR entries."""
    import copy

    import scipy.sparse as sp

    from wavesimfem._autograd.helpers import _UnionCSRBuilder

    model = _coupled_multilayer_model(observable="pressure", nx=6, ny_water=4, degree=1)
    for bad_kw in (
        {"dt": -1e-9, "n_steps": 4},
        {"dt": 0.0, "n_steps": 4},
        {"dt": float("nan"), "n_steps": 4},
        {"dt": True, "n_steps": 4},
        {"cfl": -0.5, "n_steps": 4},
        {"cfl": 0.0, "n_steps": 4},
        {"cfl": float("nan"), "n_steps": 4},
        {"cfl": True, "n_steps": 4},
        {"dt": 1e-9, "n_steps": True},
        {"dt": 1e-9, "n_steps": 4, "sample_every": False},
        {"dt": 1e-9, "n_steps": 4, "checkpoint_every": 1.5},
    ):
        with pytest.raises(ValueError):
            DifferentiableWaveSolver(model, device="cpu", **bad_kw)

    # Explicit dt + n_steps works even if model.cfg["CFL"] is None
    model_no_cfl = copy.copy(model)
    model_no_cfl.cfg = {**model.cfg, "CFL": None}
    s_ok = DifferentiableWaveSolver(model_no_cfl, device="cpu", dt=1e-9, n_steps=2)
    assert s_ok.dt == pytest.approx(1e-9)

    # _UnionCSRBuilder must sum uncanonical duplicate entries in a basis CSR matrix
    dup = sp.csr_matrix(
        (
            np.array([2.0, 3.0, 5.0], dtype=np.float64),
            np.array([0, 0, 1], dtype=np.int32),
            np.array([0, 3, 3], dtype=np.int32),
        ),
        shape=(2, 2),
    )
    builder = _UnionCSRBuilder((2, 2), [dup])
    combined = builder.combine_host([1.0]).toarray()
    assert combined[0, 0] == pytest.approx(5.0)
    assert combined[0, 1] == pytest.approx(5.0)


def test_autograd_poro_arg_validation_and_zero_z_pres_grad() -> None:
    """Poroelastic delegate enforces dt/cfl/n_steps/sample_every; 3D pvel z-slot is zero-filled."""
    import scipy.sparse as sp

    # 1. Real tiny 2D poroelastic model rejects bad dt/cfl/n_steps/sample_every before delegating
    poro_cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"sensing_length": 0.012, "absorb_length": 0.004},
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "poro",
                    "thickness": 0.004,
                    "material_model": "poroelastic",
                    "phi": 0.35,
                    "alpha": 1.5,
                    "k0": 1e-10,
                    "rho_s": 2500.0,
                    "rho_f": 1000.0,
                    "eta": 1e-3,
                    "Kf": 2.2e9,
                    "K_grain": 36.0e9,
                    "Kb": 8.0e9,
                    "Ns": 5.0e9,
                },
            },
            "mesh": {"nx": 6, "ny_per_region": [2], "degree": 1},
            "excitation": {"f_center": 200e3, "source_x": 0.006, "excitation_width": 0.003},
            "sensors": {
                "observable": "pressure",
                "n_sensors": 2,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
                "sensor_y": 0.002,
            },
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-6},
            "postprocess": {"run_postprocess": False},
        }
    )
    poro_model = build_problem(poro_cfg)
    assert getattr(poro_model, "is_poroelastic", False) is True
    for bad_kw in (
        {"dt": -1e-9, "n_steps": 4},
        {"dt": float("nan"), "n_steps": 4},
        {"cfl": float("nan"), "n_steps": 4},
        {"cfl": True, "n_steps": 4},
        {"n_steps": 2.5},
        {"sample_every": True},
    ):
        with pytest.raises(ValueError):
            DifferentiableWaveSolver(poro_model, device="cpu", **bad_kw)

    # 2. 3D particle_velocity with sens_pres_grad_z=None must zero-fill z slots (not np.empty garbage)
    from types import SimpleNamespace

    dummy = object.__new__(DifferentiableWaveSolver)
    dummy.observable = "particle_velocity"
    dummy.n_sensors = 3
    dummy.dim = 3
    dummy.np_ = 4
    dummy.n_samples = 2
    zmat = sp.csr_matrix((3, 4), dtype=np.float64)
    dummy.ops = SimpleNamespace(
        S_pvel_x=zmat,
        S_pvel_y=zmat,
        S_pvel_z=zmat,
        sens_pres_grad_x=np.array([1.0, 2.0, 3.0]),
        sens_pres_grad_y=np.array([4.0, 5.0, 6.0]),
        sens_pres_grad_z=None,
    )
    dummy._build_sensor_host()
    assert dummy._s_pres_h is not None
    np.testing.assert_array_equal(dummy._s_pres_h[2::3], np.zeros(3, dtype=np.float64))
    np.testing.assert_array_equal(dummy._s_pres_h[0::3], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(dummy._s_pres_h[1::3], [4.0, 5.0, 6.0])


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CuPy/PyTorch CUDA GPU unavailable")
def test_autograd_cuda_non_default_stream_after_upload() -> None:
    """Non-default CUDA stream immediately after H2D upload produces finite forward and gradients."""
    m_gpu = _coupled_multilayer_model(observable="pressure", nx=6, ny_water=4, degree=1)
    s_gpu = DifferentiableWaveSolver(m_gpu, device="cuda", n_steps=4, sample_every=2)
    st = torch.tensor([1.0, 1.0], dtype=torch.float64, device="cuda", requires_grad=True)
    alt_stream = torch.cuda.Stream()
    with torch.cuda.stream(alt_stream):
        y_alt = s_gpu(stiffness_scale=st)
        y_alt.sum().backward()
    alt_stream.synchronize()
    assert bool(torch.isfinite(y_alt).all())
    assert st.grad is not None and bool(torch.isfinite(st.grad).all())
