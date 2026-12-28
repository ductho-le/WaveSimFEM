"""Acoustic source conservation, GLL lumping, lifting, and spatial convergence checks."""

from __future__ import annotations

from math import erf

import numpy as np
import pytest

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.device import CPU_DEVICE
from wavesimfem.implicit import ImplicitNewmarkStepper
from wavesimfem.matrix_free import (
    MatrixFreeCPUExecutor,
    build_matrix_free_model,
    matrix_free_gershgorin_bounds,
)
from wavesimfem.solvers import solve_explicit_csr
from wavesimfem.sources import acoustic_waveform
from wavesimfem.sparse_ops import assemble_sparse_operators


def _source_config():
    return {
        "solver_type": "explicit",
        "device": "cpu",
        "CFL": 0.5,
        "duration": 6e-6,
        "sensing_length": 0.01,
        "absorb_length": 0.0,
        "absorb_alpha": 0.0,
        "absorb_beta": 0.0,
        "f_center": 1e5,
        "source_type": "tone_burst",
        "n_cycles": 2,
        "source_x": 0.004,
        "excitation_width": 0.006,
        "source_kind": "acoustic_volume",
        "source_amplitude": 1.5e6,
        "source_region": "water",
        "sensor_y": 0.0005,
        "sensor_offset": 0.001,
        "sensor_pitch": 0.001,
        "n_sensors": 3,
        "nx": 16,
        "ny_per_region": [2, 2],
        "degree": 1,
        "structure_mode": "N_layers",
        "layers": [
            {"name": "water", "thickness": 0.001, "rho": 1000.0, "c": 1500.0},
            {"name": "oil", "thickness": 0.001, "rho": 800.0, "c": 1200.0},
        ],
        "run_postprocess": False,
        "write_vtk": False,
    }


@pytest.mark.parametrize("method", ["explicit", "implicit"])
def test_volume_source_satisfies_closed_cavity_integrated_pressure_balance(method):
    """Integral(p/K)'' = Integral(q) across two fluids with unequal K and rho.

    The oracle integrates the specified Gaussian in space using erf and the
    two-cycle tone burst in time using its three sine harmonics.
    """
    cfg = parse_and_resolve_config(custom_cfg=_source_config())
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)
    end, steps = float(cfg["duration"]), 240
    dt = end / steps

    # exp(-(x-c)^2 / (2 sigma^2)) = exp(-((x-c)/width)^2) with width = sqrt(2) sigma.
    width, center = np.sqrt(2.0) * cfg["excitation_width"] / 3.0, cfg["source_x"]
    spatial_integral = (
        0.001 * width * np.sqrt(np.pi) / 2 * (erf((0.01 - center) / width) - erf(-center / width))
    )
    omega = 2 * np.pi * cfg["f_center"]
    envelope_omega = omega / 2
    frequencies = np.array([omega, omega + envelope_omega, omega - envelope_omega])
    coefficients = np.array([0.5, -0.25, -0.25])
    first_integral = float(np.sum(coefficients * (1 - np.cos(frequencies * end)) / frequencies))
    second_integral = float(
        np.sum(coefficients * (end / frequencies - np.sin(frequencies * end) / frequencies**2))
    )

    if method == "implicit":
        stepper = ImplicitNewmarkStepper(ops, dt)
        for i in range(steps):
            stepper.step(i * dt)
        p_end, pdot_end = stepper.p, stepper.pdot

        def mass_apply(x):
            return ops.M_p @ x

        tolerance = 8e-5
    else:
        ex = MatrixFreeCPUExecutor(model, precision="double")
        ex.run(dt, steps, 1, record_energy=False)
        sqrt_mp = np.sqrt(ops.M_p_lump)
        p_end = ex._last_P.ravel()[ops.free_p_idx] / sqrt_mp
        pdot_end = ex._last_W.ravel()[ops.free_p_idx] / sqrt_mp

        def mass_apply(x):
            return ops.M_p_lump * x

        tolerance = 2e-8

    for state, temporal_integral in ((p_end, second_integral), (pdot_end, first_integral)):
        expected = cfg["source_amplitude"] * spatial_integral * temporal_integral
        assert float(np.sum(mass_apply(state))) == pytest.approx(expected, rel=tolerance, abs=0.0)


@pytest.mark.parametrize(
    "source_kind,boundary_kind,message",
    [
        ("acoustic_pressure", "pressure_release", "driven pressure face"),
        ("acoustic_pressure", "radiation", "driven pressure face"),
        ("acoustic_normal_acceleration", "radiation", "normal-acceleration face"),
        ("acoustic_normal_acceleration", "pressure_release", "normal-acceleration face"),
    ],
)
def test_acoustic_boundary_drive_rejects_incompatible_boundary_condition(
    source_kind, boundary_kind, message
):
    raw = _source_config()
    raw.update(
        source_kind=source_kind,
        source_region="oil",
        source_boundary="top",
        acoustic_boundaries={"top": boundary_kind},
    )
    with pytest.raises(ValueError, match=message):
        parse_and_resolve_config(custom_cfg=raw)


def test_driven_pressure_rejects_incompatible_release_data_at_shared_corner():
    raw = _source_config()
    raw.update(
        source_kind="acoustic_pressure",
        source_region="oil",
        source_boundary="top",
        acoustic_boundaries={"left": "pressure_release"},
    )
    with pytest.raises(ValueError, match="Driven pressure intersects a pressure-release boundary"):
        parse_and_resolve_config(custom_cfg=raw)


def test_pre_elimination_gll_mass_lumping_and_lifting_at_dirichlet_faces():
    """Explicit GLL lumping precedes Dirichlet elimination and omits Mp_fD lifting."""
    raw = {
        "solver": {"type": "explicit", "device": "cpu", "CFL": 0.5, "duration": 2e-4},
        "geometry": {"sensing_length": 1.0, "absorb_length": 0.0},
        "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "unit_fluid",
                "thickness": 1.0,
                "rho": 1.0,
                "c": 1.0,
                "material_model": "fluid",
            },
        },
        "excitation": {
            "source_kind": "acoustic_pressure",
            "source_boundary": "left",
            "source_region": "unit_fluid",
            "source_amplitude": 1.0,
            "source_type": "tone_burst",
            "n_cycles": 2,
            "f_center": 100.0,
        },
        "mesh": {"nx": 1, "ny_per_region": [1], "degree": 2, "max_frequency": 200.0},
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.2,
            "sensor_pitch": 0.3,
        },
        "postprocess": {"run_postprocess": False},
    }
    cfg = parse_and_resolve_config(custom_cfg=raw)
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)

    # On [0,1]^2 with Q2 and x=0 eliminated, horizontal GLL weights at x=0.5 and x=1.0
    # are 2/3 and 1/6 (not post-elimination row sums 3/5 and 1/5).
    xx, yy = np.meshgrid(ops.x_coords, ops.y_fluid)
    x_free = xx.ravel()[ops.free_p_idx]
    y_free = yy.ravel()[ops.free_p_idx]
    wx = np.where(np.isclose(x_free, 0.5), 2.0 / 3.0, 1.0 / 6.0)
    wy = np.where(np.isclose(y_free, 0.5), 2.0 / 3.0, 1.0 / 6.0)
    np.testing.assert_allclose(ops.M_p_lump, wx * wy, rtol=1e-14)

    # Consistent forcing retains Mp_fD * p_D; lumped explicit forcing matches matrix_free identically.
    assert ops.F_p_ddp_vec is not None and np.max(np.abs(ops.F_p_ddp_vec)) > 0.0
    res_csr = solve_explicit_csr(model, device=CPU_DEVICE)
    ex_mf = MatrixFreeCPUExecutor(model, precision="double")
    _, h_mf, _, _ = ex_mf.run(
        res_csr.dt, res_csr.n_steps, res_csr.sample_stride, record_energy=False
    )
    np.testing.assert_allclose(
        h_mf[0],
        res_csr.histories["sensor_data_pressure"],
        rtol=1e-12,
        atol=1e-14,
    )


def _eval_1d_lagrange_and_deriv(degree: int, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 1D Lagrange basis N(xi) and dN/dxi on [0, 1]."""
    if degree == 1:
        N = np.vstack([1.0 - xi, xi])
        dN = np.vstack([-np.ones_like(xi), np.ones_like(xi)])
        return N, dN
    N = np.vstack([(1.0 - xi) * (1.0 - 2.0 * xi), 4.0 * xi * (1.0 - xi), xi * (2.0 * xi - 1.0)])
    dN = np.vstack([4.0 * xi - 3.0, 4.0 - 8.0 * xi, 4.0 * xi - 1.0])
    return N, dN


@pytest.mark.slow
def test_explicit_prescribed_pressure_and_release_spatial_convergence():
    """Explicit RK4 with nonzero prescribed pressure and pressure-release converges in L2/H1."""
    length, height, rho, speed, amplitude = 1.0, 0.1, 1000.0, 1500.0, 1000.0
    t_end = 1.35 * length / speed

    def exact_pressure_and_grad(x: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
        val = np.zeros_like(x, dtype=float)
        grad_x = np.zeros_like(x, dtype=float)
        max_m = int(np.ceil(speed * t_end / (2.0 * length)) + 1)
        for m in range(max_m):
            tau_plus = t_end - (2.0 * m * length + x) / speed
            tau_minus = t_end - (2.0 * (m + 1) * length - x) / speed
            for idx, (tp, tm) in enumerate(zip(tau_plus, tau_minus, strict=True)):
                gp, dgp, _ = acoustic_waveform(float(tp), cfg)
                gm, dgm, _ = acoustic_waveform(float(tm), cfg)
                val[idx] += amplitude * (gp - gm)
                # d/dx[g(t - x/c)] = -g'/c; d/dx[-g(t - (L-x)/c)] = -g'/c
                grad_x[idx] += amplitude * (-(dgp + dgm) / speed)
        return val, grad_x

    # 8-point Gauss-Legendre rule on [0, 1] for exact L2/H1 quadrature
    gl_xi, gl_w = np.polynomial.legendre.leggauss(8)
    xi_q = 0.5 * (gl_xi + 1.0)
    w_q = 0.5 * gl_w

    for degree, min_l2_order, min_h1_order in ((1, 1.9, 0.95), (2, 2.8, 1.9)):
        l2_errors, h1_errors = [], []
        N_q, dN_q = _eval_1d_lagrange_and_deriv(degree, xi_q)
        for nx in (8, 16, 32):
            raw = {
                "solver": {"type": "explicit", "device": "cpu", "CFL": 0.25, "duration": t_end},
                "geometry": {"sensing_length": length, "absorb_length": 0.0},
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "water",
                        "thickness": height,
                        "rho": rho,
                        "c": speed,
                        "material_model": "fluid",
                    },
                },
                "acoustic_boundaries": {"right": "pressure_release"},
                "excitation": {
                    "source_kind": "acoustic_pressure",
                    "source_boundary": "left",
                    "source_region": "water",
                    "source_amplitude": amplitude,
                    "source_type": "tone_burst",
                    "n_cycles": 3,
                    "f_center": 600.0,
                },
                "mesh": {
                    "nx": nx,
                    "ny_per_region": [1],
                    "degree": degree,
                    "max_frequency": 1200.0,
                },
                "sensors": {
                    "observable": "pressure",
                    "n_sensors": 3,
                    "sensor_offset": 0.2,
                    "sensor_pitch": 0.2,
                },
                "postprocess": {"run_postprocess": False},
            }
            cfg = parse_and_resolve_config(custom_cfg=raw)
            model = build_matrix_free_model(cfg)
            ops = assemble_sparse_operators(model)
            bounds = matrix_free_gershgorin_bounds(model)
            steps = max(200, int(np.ceil(t_end / (0.15 * bounds["dt_limit"]))))
            dt = t_end / steps

            ex = MatrixFreeCPUExecutor(model, precision="double")
            ex.run(dt, steps, steps, record_energy=False)

            # Reconstruct full physical nodal pressure field (including prescribed left boundary)
            g_end = float(amplitude * acoustic_waveform(t_end, cfg)[0])
            p_full = np.zeros(model.Ny_f * model.Nx, dtype=np.float64)
            p_full[ops.free_p_idx] = ex._last_P.ravel()[ops.free_p_idx] / np.sqrt(ops.M_p_lump)
            if ops.pres_vec is not None:
                p_full += g_end * ops.pres_vec
            # Solution is y-independent; average over rows (all rows match to machine precision)
            p_1d = p_full.reshape(model.Ny_f, model.Nx)[0]

            dx = length / nx
            num_l2 = den_l2 = num_h1 = den_h1 = 0.0
            for e in range(nx):
                p_loc = p_1d[e * degree : e * degree + degree + 1]
                x_phys = (e + xi_q) * dx
                p_num = p_loc @ N_q
                dp_num = (p_loc @ dN_q) / dx
                p_ex, dp_ex = exact_pressure_and_grad(x_phys, cfg)
                w_phys = w_q * dx
                num_l2 += float(np.sum(w_phys * (p_num - p_ex) ** 2))
                den_l2 += float(np.sum(w_phys * p_ex**2))
                num_h1 += float(np.sum(w_phys * (dp_num - dp_ex) ** 2))
                den_h1 += float(np.sum(w_phys * dp_ex**2))
            l2_errors.append(float(np.sqrt(num_l2 / den_l2)))
            h1_errors.append(float(np.sqrt(num_h1 / den_h1)))

            if degree == 2 and nx == 16:
                nm_steps = 600
                nm_dt = t_end / nm_steps
                newmark = ImplicitNewmarkStepper(ops, nm_dt)
                for i in range(nm_steps):
                    newmark.step(i * nm_dt)
                xx, _ = np.meshgrid(ops.x_coords, ops.y_fluid)
                p_nodal, _ = exact_pressure_and_grad(xx.ravel()[ops.free_p_idx], cfg)
                rel_nm = float(np.linalg.norm(newmark.p - p_nodal) / np.linalg.norm(p_nodal))
                assert rel_nm < 6e-4

        assert l2_errors[0] > l2_errors[1] > l2_errors[2], l2_errors
        assert h1_errors[0] > h1_errors[1] > h1_errors[2], h1_errors
        assert np.log2(l2_errors[-2] / l2_errors[-1]) > min_l2_order, l2_errors
        assert np.log2(h1_errors[-2] / h1_errors[-1]) > min_h1_order, h1_errors


def test_contract4_volume_and_body_force_unit_consistency():
    """[MAT-F001] 3D structured uniform acoustic_volume uses volumetric density s^-2 and rejects piston."""
    from wavesimfem.config import source_amplitude_units
    from wavesimfem.matrix_free.model_3d import build_matrix_free_model_3d

    vol = 0.02 * 0.02 * 0.02
    base_3d = {
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.02,
            "absorb_length": 0.0,
            "sensing_width": 0.02,
            "absorb_width": 0.0,
        },
        "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "water",
                "thickness": 0.02,
                "rho": 1000.0,
                "c": 1500.0,
                "material_model": "fluid",
            },
        },
        "mesh": {"degree": 1, "nx": 4, "nz": 4, "ny_per_region": [4]},
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.002,
            "sensor_pitch": 0.004,
            "sensor_y": 0.01,
            "sensor_z": 0.01,
        },
        "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-6, "device": "cpu"},
        "postprocess": {"run_postprocess": False},
    }

    # Uniform 3D acoustic_volume -> volumetric density s^-2, integrated load == Vol
    cfg_unif = parse_and_resolve_config(
        custom_cfg={
            **base_3d,
            "excitation": {
                "source_kind": "acoustic_volume",
                "spatial_profile": "uniform",
                "source_type": "ricker",
                "f_center": 1e5,
                "source_amplitude": 1.0,
                "source_region": "water",
                "source_x": 0.01,
                "source_y": 0.01,
                "source_z": 0.01,
            },
        }
    )
    m_unif = build_matrix_free_model_3d(cfg_unif)
    assert m_unif.load_p0 is not None
    # load_p0 is stored scaled by inv_sqrt_M_p; multiply back by sqrt(M_p) to recover integrated F_p
    m_p = (
        (1.0 / m_unif.inv_sqrt_wy_p[:, None, None]) ** 2
        * (1.0 / m_unif.inv_sqrt_wz[None, :, None]) ** 2
        * (1.0 / m_unif.inv_sqrt_wx[None, None, :]) ** 2
    )
    f_unif_sum = float(np.sum(m_unif.load_p0 * np.sqrt(m_p)))
    assert f_unif_sum == pytest.approx(vol, rel=1e-12)
    assert source_amplitude_units(cfg_unif) == "s^-2"

    # Gaussian 3D acoustic_volume -> normalized monopole m^3/s^2, integrated load ~ 1.0
    cfg_gauss = parse_and_resolve_config(
        custom_cfg={
            **base_3d,
            "excitation": {
                "source_kind": "acoustic_volume",
                "spatial_profile": "gaussian",
                "source_type": "ricker",
                "f_center": 1e5,
                "source_amplitude": 1.0,
                "source_region": "water",
                "source_x": 0.01,
                "source_y": 0.01,
                "source_z": 0.01,
                "excitation_width": 0.006,
            },
        }
    )
    assert source_amplitude_units(cfg_gauss) == "m^3/s^2"

    # Piston profile rejected for acoustic_volume
    with pytest.raises(ValueError, match="piston"):
        parse_and_resolve_config(
            custom_cfg={
                **base_3d,
                "excitation": {
                    "source_kind": "acoustic_volume",
                    "spatial_profile": "piston",
                    "source_type": "ricker",
                    "f_center": 1e5,
                    "source_amplitude": 1.0,
                    "source_region": "water",
                    "source_x": 0.01,
                    "source_y": 0.01,
                    "source_z": 0.01,
                    "piston_radius": 0.004,
                },
            }
        )
