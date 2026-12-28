"""Comprehensive verification and parity suite for Biot poroelasticity in WaveSimFEM.

Covers:
  - Biot-Gassmann / Biot-JKD bulk speeds & zero-cancellation algebra
  - Passive positive-pole JKD diffusive memory variable accuracy & energy dissipation
  - Exact undrained elastic limit (k0 = 1e-18 m^2) vs native WaveSimFEM elastic solver
  - 3D plane-wave simultaneous Biot fast (P1) and slow (P2) wave time-of-flight oracle
  - Deresiewicz-Skalak interface limits: sealed <- imperfect(kappa_s) -> open
  - 2D and 3D layered stacks: isotropic (Kb, Ns)/(E, nu), anisotropic + Bond rotation,
    Kelvin-Voigt viscoelastic frame (Cv), functionally graded cortical-to-cancellous bone,
    and 4-layer Water / Cortical Elastic / Cancellous Poroelastic / Marrow Fluid stack
  - 2D and 3D unstructured Gmsh meshes: Tri7-CJT curved poroelastic cylinder in water,
    Quad9, Tet4, Tet15-CJT, Hex8, with open/sealed/imperfect interfaces
  - Matrix-free CPU vs Sparse CSR CPU parity (< 1e-13)
  - CPU vs CUDA GPU parity (< 1e-13) on 2D layered, 3D layered, and 2D/3D unstructured
  - Explicit leapfrog-CN vs Implicit Newmark-gamma parity across 2D/3D layered & unstructured
  - All observables (displacement, velocity, pressure, darcy_velocity, particle_velocity)
  - All source kinds (traction, body_force, pore_flux, pore_pressure, acoustic_*)
  - ParaView VTK (.vtr/.vtu/.pvd) export & readback and end-to-end run_simulation
  - Strict config schema validation & rejection tests
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from wavesimfem import (
    DifferentiableWaveSolver,
    build_problem,
    parse_and_resolve_config,
    preflight_estimate,
    run_local_mpi_3d,
    run_simulation,
    solve_explicit,
    solve_explicit_csr,
    solve_implicit,
    solve_matrix_free,
)
from wavesimfem._poro.physics import (
    compute_biot_bulk_speeds,
    eval_graded_poro_at_s,
    fit_jca_thermal_poles,
    fit_jkd_poles,
    normalize_poroelastic_region,
)
from wavesimfem.vtk_export import read_vtr_file, read_vtu_file


def _has_cuda() -> bool:
    try:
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


def _qf20_region(
    name: str = "qf20", thickness: float | None = 0.01, **extra: Any
) -> dict[str, Any]:
    reg: dict[str, Any] = {
        "name": name,
        "material_model": "poroelastic",
        "phi": 0.402,
        "alpha": 1.89,
        "k0": 16.8e-12,
        "m_pore": 1.75,
        "johnson_convention": "zhang",
        "rho_s": 2760.0,
        "rho_f": 1000.0,
        "eta": 1.0e-3,
        "Kf": 2.22e9,
        "K_grain": 36.6e9,
        "Kb": 9.47e9,
        "Ns": 7.63e9,
    }
    if thickness is not None:
        reg["thickness"] = thickness
    reg.update(extra)
    return reg


def _graded_bone_region(name: str = "graded_bone", thickness: float = 0.006) -> dict[str, Any]:
    return {
        "name": name,
        "material_model": "poroelastic",
        "thickness": thickness,
        "graded": {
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
    }


# ---------------------------------------------------------------------------
# 1. Physics Core: Biot Bulk Speeds, JKD Poles, Graded Profiles, Validation
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_biot_bulk_speeds_and_jkd_pole_passivity() -> None:
    reg = normalize_poroelastic_region(_qf20_region(), "qf20", y_bot=0.0, h=0.01, dim=2)
    freqs = np.array([50e3, 200e3, 500e3, 1.0e6])
    bs = compute_biot_bulk_speeds(freqs, reg)

    # Physical ordering: c_fast > c_shear > c_slow > 0 and passive attenuation >= 0
    assert np.all(bs.c_fast > bs.c_shear)
    assert np.all(bs.c_shear > bs.c_slow)
    assert np.all(bs.c_slow > 0.0)
    assert np.all(bs.att_fast >= 0.0)
    assert np.all(bs.att_slow > bs.att_fast)
    # Zhang (2024) QF-20 high-frequency reference speeds: c_fast ~ 3400, c_shear ~ 2036, c_slow ~ 1016
    assert 3300.0 < bs.c_fast[-1] < 3500.0
    assert 1980.0 < bs.c_shear[-1] < 2080.0
    assert 900.0 < bs.c_slow[-1] < 1050.0

    # JKD diffusive pole fit: strictly positive weights/poles & tight relative fit
    omega_v = 1.0 / reg["inv_omega_v"]
    fit = fit_jkd_poles(omega_v, 20e3, 1.0e6, n_poles=6)
    assert len(fit.poles) >= 2
    assert np.all(fit.weights > 0.0)
    assert np.all(fit.poles > omega_v)
    assert fit.max_rel_error < 1.5e-2

    # Check direct frequency-domain match of fitted sum
    w = 2.0 * np.pi * freqs
    s = -1j * w
    exact = np.sqrt(1.0 + s / omega_v)
    approx = 1.0 + np.sum(
        fit.weights[None, :] * s[:, None] / (s[:, None] + fit.poles[None, :]), axis=1
    )
    assert np.max(np.abs(approx - exact) / np.abs(exact)) < 1.5e-2


@pytest.mark.ci
def test_graded_poroelastic_profile_and_config_validation() -> None:
    reg = normalize_poroelastic_region(
        _graded_bone_region(), "graded_bone", y_bot=0.0, h=0.006, dim=2
    )
    ev_top = eval_graded_poro_at_s(reg, 0.0)
    ev_mid = eval_graded_poro_at_s(reg, 0.5)
    ev_bot = eval_graded_poro_at_s(reg, 1.0)
    assert ev_top["phi"] < ev_mid["phi"] < ev_bot["phi"]
    assert ev_top["Rf"] > ev_mid["Rf"] > ev_bot["Rf"]
    assert ev_top["Kb"] > ev_mid["Kb"] > ev_bot["Kb"]

    # Reject ambiguous rho on poroelastic region
    with pytest.raises(ValueError, match="rho_s"):
        normalize_poroelastic_region(
            {**_qf20_region(), "rho": 2000.0}, "bad", y_bot=0.0, h=0.01, dim=2
        )

    # Reject pore_boundaries on non-poroelastic config
    with pytest.raises(ValueError, match="poroelastic"):
        parse_and_resolve_config(
            custom_cfg={
                "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1e-6},
                "geometry": {"sensing_length": 0.02, "absorb_length": 0.005},
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "al",
                        "thickness": 0.002,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                    },
                },
                "pore_boundaries": {"top": "open"},
                "mesh": {"nx": 8, "ny_per_region": [2]},
                "excitation": {"f_center": 200e3},
                "postprocess": {"run_postprocess": False},
            }
        )


# ---------------------------------------------------------------------------
# 2. Physics Oracles: Undrained Limit, Biot P1+P2 Speeds, Deresiewicz-Skalak
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_poroelastic_undrained_limit_matches_native_elastic() -> None:
    """Ultra-low permeability k0=1e-18 m^2 reproduces native undrained elastic WaveSimFEM."""
    phi, alpha, rho_s, rho_f, Kf, Kg, Kb, Ns = 0.25, 1.2, 2200.0, 1000.0, 2.2e9, 36e9, 10e9, 5e9
    alpha_B = 1.0 - Kb / Kg
    M = Kg / (1.0 - phi - Kb / Kg + phi * Kg / Kf)
    Ku = Kb + alpha_B * alpha_B * M
    Eu = 9.0 * Ku * Ns / (3.0 * Ku + Ns)
    nu_u = (3.0 * Ku - 2.0 * Ns) / (2.0 * (3.0 * Ku + Ns))
    rho_u = (1.0 - phi) * rho_s + phi * rho_f

    common = {
        "geometry": {"dimension": 2, "sensing_length": 0.04, "absorb_length": 0.01},
        "mesh": {"nx": 40, "ny_per_region": [6], "degree": 2},
        "excitation": {
            "f_center": 200e3,
            "source_fy": 1.0,
            "source_x": 0.015,
            "excitation_width": 0.003,
        },
        "sensors": {
            "observable": "displacement",
            "n_sensors": 5,
            "sensor_offset": 0.008,
            "sensor_pitch": 0.005,
            "sample_rate": 10e6,
        },
        "postprocess": {"run_postprocess": False},
    }
    cfg_p = {
        **common,
        "solver": {"type": "explicit", "CFL": 0.5, "dt": 1.0e-8, "device": "cpu", "duration": 6e-6},
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "undrained_poro",
                "material_model": "poroelastic",
                "thickness": 0.006,
                "phi": phi,
                "alpha": alpha,
                "k0": 1e-18,
                "eta": 1e-3,
                "rho_s": rho_s,
                "rho_f": rho_f,
                "Kf": Kf,
                "K_grain": Kg,
                "Kb": Kb,
                "Ns": Ns,
            },
        },
    }
    cfg_e = {
        **common,
        "solver": {
            "type": "explicit",
            "CFL": 0.5,
            "dt": 1.0e-8,
            "device": "cpu",
            "duration": 6e-6,
            "integrator": "central_diff",
        },
        "mesh": {"nx": 40, "ny_per_region": [6], "degree": 2, "quadrature": "gll"},
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "undrained_el",
                "material_model": "isotropic",
                "thickness": 0.006,
                "rho": rho_u,
                "E": Eu,
                "nu": nu_u,
            },
        },
    }
    rp = solve_explicit(build_problem(cfg_p), quiet=True)
    re = solve_explicit(build_problem(cfg_e), quiet=True)
    up = rp.histories["sensor_data_y"]
    ue = re.sensor_data_y
    rel_err = float(np.linalg.norm(up - ue) / np.linalg.norm(ue))
    assert rel_err < 5e-3


@pytest.mark.ci
def test_biot_fast_p1_and_slow_p2_wave_speeds() -> None:
    """3D periodic plane-wave waveguide reproduces BOTH Biot fast P1 and slow P2 bulk speeds."""
    cfg = {
        "solver": {
            "type": "explicit",
            "CFL": 0.7,
            "device": "cpu",
            "duration": 42e-6,
        },
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.07,
            "absorb_length": 0.015,
            "sensing_width": 0.002,
            "absorb_width": 0.0,
        },
        "structure": {
            "mode": "1_layer",
            "single_layer": _qf20_region(
                "qf20_inv", thickness=0.002, eta=0.0, k0=None, m_pore=None
            ),
        },
        "solid_boundaries": {
            "top": "roller_y",
            "bottom": "roller_y",
            "back": "periodic",
            "front": "periodic",
        },
        "pore_boundaries": {
            "top": "sealed",
            "bottom": "sealed",
            "back": "periodic",
            "front": "periodic",
        },
        "mesh": {"nx": 120, "ny_per_region": [1], "nz": 2, "degree": 2},
        "excitation": {
            "source_kind": "pore_flux",
            "source_amplitude": 1e-3,
            "source_boundary": "left",
            "spatial_profile": "uniform",
            "f_center": 300e3,
        },
        "sensors": {
            "observable": "pressure",
            "sensor_y": 0.001,
            "n_sensors": 2,
            "sensor_offset": 0.018,
            "sensor_pitch": 0.014,
            "sample_rate": 25e6,
        },
        "postprocess": {"run_postprocess": False},
    }
    model = build_problem(cfg)
    res = solve_explicit(model, quiet=True)
    t = res.times
    p = res.histories["sensor_data_pressure"]
    bs = compute_biot_bulk_speeds(300e3, model.summary["all_regions"][0])
    c1_th, c2_th = float(bs.c_fast[0]), float(bs.c_slow[0])
    x0, x1 = float(model.sensor_x[0]), float(model.sensor_x[1])
    dx = x1 - x0

    def _peak_t(tr: np.ndarray, lo: float, hi: float) -> float:
        m = (t >= lo) & (t <= hi)
        return float(t[m][int(np.argmax(np.abs(tr[m])))])

    c1_meas = dx / (
        _peak_t(p[:, 1], x1 / c1_th, x1 / c1_th + 7e-6)
        - _peak_t(p[:, 0], x0 / c1_th, x0 / c1_th + 7e-6)
    )
    c2_meas = dx / (
        _peak_t(p[:, 1], x1 / c2_th, x1 / c2_th + 7e-6)
        - _peak_t(p[:, 0], x0 / c2_th, x0 / c2_th + 7e-6)
    )
    assert abs(c1_meas - c1_th) / c1_th < 0.015
    assert abs(c2_meas - c2_th) / c2_th < 0.015


@pytest.mark.ci
def test_deresiewicz_skalak_imperfect_interface_limits() -> None:
    """Imperfect membrane kappa_s smoothly connects sealed (kappa_s->0) to open (kappa_s->inf)."""
    qf = _qf20_region("qf20", thickness=0.008, static_tortuosity=True)

    def _run(pi: Any) -> np.ndarray:
        cfg = {
            "solver": {
                "type": "explicit",
                "CFL": 0.5,
                "dt": 2e-8,
                "device": "cpu",
                "duration": 6e-6,
            },
            "geometry": {"dimension": 2, "sensing_length": 0.03, "absorb_length": 0.005},
            "structure": {
                "mode": "N_layers",
                "layers": [
                    qf,
                    {
                        "name": "water",
                        "material_model": "fluid",
                        "thickness": 0.005,
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                ],
            },
            "pore_interfaces": {"qf20/water": pi},
            "mesh": {"nx": 10, "ny_per_region": [3, 2], "degree": 2},
            "excitation": {"f_center": 200e3, "source_boundary": "bottom", "source_fy": 1.0},
            "sensors": {
                "observable": "pressure",
                "region": "water",
                "sensor_y": 0.010,
                "n_sensors": 3,
                "sensor_offset": 0.004,
                "sensor_pitch": 0.004,
                "sample_rate": 10e6,
            },
            "postprocess": {"run_postprocess": False},
        }
        return solve_explicit(build_problem(cfg), quiet=True).histories["sensor_data_pressure"]

    p_sealed = _run("sealed")
    p_open = _run("open")
    p_lo = _run({"mode": "imperfect", "kappa_s": 1e-16})
    p_mid = _run({"mode": "imperfect", "kappa_s": 1e-7})
    p_hi = _run({"mode": "imperfect", "kappa_s": 1e3})

    assert float(np.linalg.norm(p_sealed - p_open) / np.linalg.norm(p_open)) > 0.1
    assert float(np.linalg.norm(p_lo - p_sealed) / np.linalg.norm(p_sealed)) < 1e-8
    assert float(np.linalg.norm(p_hi - p_open) / np.linalg.norm(p_open)) < 1e-6
    assert float(np.linalg.norm(p_mid - p_sealed) / np.linalg.norm(p_sealed)) > 0.01
    assert float(np.linalg.norm(p_mid - p_open) / np.linalg.norm(p_open)) > 0.05


# ---------------------------------------------------------------------------
# 3. Cross-Backend & Cross-Integrator Parity (MF vs CSR, CPU vs CUDA, Exp vs Imp)
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_2d_layered_mf_csr_implicit_and_jkd_visco_parity() -> None:
    """2D QF-20 + Water (imperfect kappa_s + JKD + Kelvin-Voigt Cv): MF == CSR == Implicit."""
    Cv_2d = [40.0, 10.0, 0.0, 40.0, 0.0, 15.0]
    base = {
        "geometry": {"dimension": 2, "sensing_length": 0.03, "absorb_length": 0.005},
        "structure": {
            "mode": "N_layers",
            "layers": [
                _qf20_region("qf20", thickness=0.01, Cv=Cv_2d),
                {
                    "name": "water",
                    "material_model": "fluid",
                    "thickness": 0.005,
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            ],
        },
        "pore_boundaries": {"bottom": "open"},
        "pore_interfaces": {"qf20/water": {"mode": "imperfect", "kappa_s": 5e-7}},
        "mesh": {"nx": 10, "ny_per_region": [3, 2], "degree": 2},
        "excitation": {"f_center": 200e3, "source_boundary": "bottom", "source_fy": 1.0},
        "sensors": {
            "observable": "pressure",
            "region": "qf20",
            "sensor_y": 0.005,
            "n_sensors": 4,
            "sensor_offset": 0.004,
            "sensor_pitch": 0.004,
            "sample_rate": 20e6,
        },
        "postprocess": {"run_postprocess": False},
    }
    dt_val = 2.0e-8
    m_ex = build_problem(
        {
            **base,
            "solver": {
                "type": "explicit",
                "CFL": 0.5,
                "dt": dt_val,
                "device": "cpu",
                "duration": 5e-6,
            },
        }
    )
    m_im = build_problem(
        {**base, "solver": {"type": "implicit", "dt": dt_val, "device": "cpu", "duration": 5e-6}}
    )

    r_mf = solve_matrix_free(m_ex, device="cpu", quiet=True)
    r_csr = solve_explicit_csr(m_ex, device="cpu", quiet=True)
    r_imp = solve_implicit(m_im, quiet=True)

    p_mf = r_mf.histories["sensor_data_pressure"]
    p_csr = r_csr.histories["sensor_data_pressure"]
    p_imp = r_imp.histories["sensor_data_pressure"]

    assert np.max(np.abs(p_mf)) > 1e-2
    assert float(np.linalg.norm(p_mf - p_csr) / np.linalg.norm(p_mf)) < 1e-13
    assert float(np.linalg.norm(p_mf - p_imp) / np.linalg.norm(p_mf)) < 2e-3

    # Verify JKD active poles produce measurable difference vs static tortuosity (jkd_poles=0)
    m_no_jkd = build_problem(
        {
            **base,
            "structure": {
                "mode": "N_layers",
                "layers": [
                    _qf20_region("qf20", thickness=0.01, Cv=Cv_2d, jkd_poles=0),
                    {
                        "name": "water",
                        "material_model": "fluid",
                        "thickness": 0.005,
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                ],
            },
            "solver": {
                "type": "explicit",
                "CFL": 0.5,
                "dt": dt_val,
                "device": "cpu",
                "duration": 5e-6,
            },
        }
    )
    p_no_jkd = solve_matrix_free(m_no_jkd, device="cpu", quiet=True).histories[
        "sensor_data_pressure"
    ]
    assert float(np.linalg.norm(p_mf - p_no_jkd) / np.linalg.norm(p_mf)) > 1e-3


@pytest.mark.ci
def test_3d_layered_graded_and_anisotropic_bond_parity() -> None:
    """3D graded cortical-cancellous bone + 3D anisotropic Bond-rotated poroelastic stack."""
    # 3D graded bone: MF CPU vs CSR CPU vs Implicit Newmark
    cfg_3d = {
        "solver": {"type": "explicit", "CFL": 0.5, "dt": 2.5e-8, "device": "cpu", "duration": 3e-6},
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.02,
            "absorb_length": 0.0,
            "sensing_width": 0.01,
            "absorb_width": 0.0,
        },
        "structure": {"mode": "1_layer", "single_layer": _graded_bone_region()},
        "pore_boundaries": {"top": "sealed", "bottom": "open"},
        "mesh": {"nx": 4, "ny_per_region": [3], "nz": 2, "degree": 2},
        "excitation": {"f_center": 200e3},
        "sensors": {
            "observable": "darcy_velocity",
            "sensor_y": 0.001,
            "n_sensors": 3,
            "sensor_offset": 0.004,
            "sensor_pitch": 0.004,
            "sample_rate": 20e6,
        },
        "postprocess": {"run_postprocess": False},
    }
    m3 = build_problem(cfg_3d)
    r_mf = solve_matrix_free(m3, device="cpu", quiet=True)
    r_csr = solve_explicit_csr(m3, device="cpu", quiet=True)
    m3_im = build_problem(
        {**cfg_3d, "solver": {"type": "implicit", "dt": 2.5e-8, "device": "cpu", "duration": 3e-6}}
    )
    r_im = solve_implicit(m3_im, quiet=True)

    q_mf = r_mf.histories["sensor_data_qy"]
    q_csr = r_csr.histories["sensor_data_qy"]
    q_im = r_im.histories["sensor_data_qy"]
    assert np.max(np.abs(q_mf)) > 0.0
    assert float(np.linalg.norm(q_mf - q_csr) / np.linalg.norm(q_mf)) < 1e-13
    assert float(np.linalg.norm(q_mf - q_im) / np.linalg.norm(q_mf)) < 5e-2

    # 3D anisotropic poroelastic plate with 30-deg Bond ply rotation
    C_ortho_21 = [
        28e9,
        9.5e9,
        9.5e9,
        0.0,
        0.0,
        0.0,
        18e9,
        7.0e9,
        0.0,
        0.0,
        0.0,
        18e9,
        0.0,
        0.0,
        0.0,
        5.5e9,
        0.0,
        0.0,
        5.5e9,
        0.0,
        5.5e9,
    ]
    cfg_aniso = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2e-6},
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.02,
            "absorb_length": 0.0,
            "sensing_width": 0.01,
            "absorb_width": 0.0,
        },
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "aniso_bone",
                "material_model": "poroelastic",
                "thickness": 0.004,
                "phi": 0.15,
                "alpha": 1.1,
                "Rf": 50000.0,
                "eta": 1e-3,
                "rho_s": 1900.0,
                "rho_f": 930.0,
                "Kf": 2.2e9,
                "K_grain": 36e9,
                "C": C_ortho_21,
                "ply_angle_deg": 30.0,
            },
        },
        "mesh": {"nx": 4, "ny_per_region": [2], "nz": 2, "degree": 1},
        "excitation": {"f_center": 200e3},
        "sensors": {
            "observable": "velocity",
            "n_sensors": 2,
            "sensor_offset": 0.004,
            "sensor_pitch": 0.004,
        },
        "postprocess": {"run_postprocess": False},
    }
    res_aniso = solve_explicit(build_problem(cfg_aniso), quiet=True)
    assert np.all(np.isfinite(res_aniso.histories["sensor_data_vz"]))
    assert float(np.max(np.abs(res_aniso.histories["sensor_data_vy"]))) > 0.0


@pytest.mark.ci
def test_4layer_multiphysics_bone_stack_and_all_observables() -> None:
    """4-layer Water / Cortical Elastic / Cancellous Poroelastic / Marrow Fluid stack."""
    stack = [
        {"name": "marrow", "material_model": "fluid", "thickness": 0.003, "rho": 930.0, "K": 2.0e9},
        {
            "name": "cancellous",
            "material_model": "poroelastic",
            "thickness": 0.004,
            "phi": 0.83,
            "alpha": 1.05,
            "Rf": 10000.0,
            "Lv": 10e-6,
            "eta": 1e-3,
            "rho_s": 1960.0,
            "rho_f": 1000.0,
            "Kf": 2.28e9,
            "Kb": 3.3e9,
            "Ns": 2.6e9,
        },
        {
            "name": "cortical",
            "material_model": "isotropic",
            "thickness": 0.002,
            "rho": 1850.0,
            "E": 15e9,
            "nu": 0.30,
        },
        {
            "name": "water",
            "material_model": "fluid",
            "thickness": 0.003,
            "rho": 1000.0,
            "c": 1500.0,
        },
    ]
    for obs, reg_name, sy in (
        ("displacement", "cortical", 0.008),
        ("pressure", "cancellous", 0.005),
        ("darcy_velocity", "cancellous", 0.005),
        ("particle_velocity", "water", 0.0105),
        ("particle_velocity", "cancellous", 0.005),
    ):
        cfg = {
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2e-6},
            "geometry": {"dimension": 2, "sensing_length": 0.02, "absorb_length": 0.005},
            "structure": {"mode": "N_layers", "layers": stack},
            "pore_interfaces": {"marrow/cancellous": "open"},
            "mesh": {"nx": 8, "ny_per_region": [1, 2, 1, 1], "degree": 2},
            "excitation": {
                "source_kind": "acoustic_pressure",
                "source_amplitude": 1e5,
                "source_boundary": "top",
                "f_center": 200e3,
            },
            "sensors": {
                "observable": obs,
                "region": reg_name,
                "sensor_y": sy,
                "n_sensors": 3,
                "sensor_offset": 0.003,
                "sensor_pitch": 0.003,
            },
            "postprocess": {"run_postprocess": False},
        }
        res = solve_explicit(build_problem(cfg), quiet=True)
        assert all(np.all(np.isfinite(arr)) for arr in res.histories.values())


# ---------------------------------------------------------------------------
# 4. Unstructured 2D & 3D Gmsh Meshes (Tri7-CJT, Tet4, Hex8) + VTK Export
# ---------------------------------------------------------------------------
@pytest.mark.ci
@pytest.mark.skipif(not HAS_GMSH, reason="Gmsh not installed")
def test_unstructured_2d_and_3d_poroelastic_explicit_implicit_and_vtk(tmp_path: Path) -> None:
    """2D Tri7-CJT poro cylinder in water + 3D Tet4 poro plate: explicit, implicit, and VTK."""
    # 2D curved Tri7 poroelastic cylinder in water
    base_2d = {
        "structure": {
            "mode": "custom_mesh",
            "regions": [
                _qf20_region("cylinder", thickness=None),
                {"name": "fluid", "material_model": "fluid", "rho": 1000.0, "c": 1500.0},
            ],
            "parametric": {
                "geometry": "cylinder_in_fluid",
                "radius_cylinder": 0.005,
                "radius_outer": 0.014,
                "h_cylinder": 0.0028,
                "h_fluid": 0.0038,
            },
        },
        "pore_interfaces": "open",
        "mesh": {
            "source": "parametric_defect",
            "element_type": "triangle",
            "degree": 2,
            "lumping": "cjt",
        },
        "excitation": {
            "source_kind": "acoustic_pressure",
            "source_amplitude": 1e5,
            "source_physical_group": "outer",
            "f_center": 200e3,
        },
        "sensors": {
            "observable": "pressure",
            "points": [[0.0, 0.0], [0.008, 0.0]],
            "sample_rate": 20e6,
        },
        "postprocess": {"run_postprocess": False},
    }
    vtu_dir = tmp_path / "unstruct_2d_vtk"
    m2_ex = build_problem(
        {
            **base_2d,
            "solver": {
                "type": "explicit",
                "CFL": 0.5,
                "dt": 2e-8,
                "device": "cpu",
                "duration": 4e-6,
            },
            "output": {
                "output_dir": str(vtu_dir),
                "write_vtk": True,
                "target_snapshots": 2,
                "quick_plot": False,
            },
        }
    )
    m2_im = build_problem(
        {**base_2d, "solver": {"type": "implicit", "dt": 2e-8, "device": "cpu", "duration": 4e-6}}
    )
    r2_ex = solve_explicit(m2_ex, quiet=True)
    r2_im = solve_implicit(m2_im, quiet=True)
    h_ex = r2_ex.histories["sensor_data_pressure"]
    h_im = r2_im.histories["sensor_data_pressure"]
    assert float(np.linalg.norm(h_ex - h_im) / max(np.linalg.norm(h_ex), 1e-30)) < 2e-2
    assert (vtu_dir / "solid_wavefield.pvd").is_file()
    assert (vtu_dir / "fluid_pressure.pvd").is_file()
    vtu_files = sorted((vtu_dir / "vtk_snapshots").glob("fluid_*.vtu"))
    assert len(vtu_files) >= 2
    parsed_vtu = read_vtu_file(vtu_files[-1])
    assert "pressure" in parsed_vtu["point_data"]
    assert np.all(np.isfinite(parsed_vtu["point_data"]["pressure"]))

    # 3D unstructured Tet4 poroelastic plate (explicit vs implicit)
    base_3d = {
        "geometry": {"dimension": 3},
        "structure": {
            "mode": "custom_mesh",
            "regions": [_qf20_region("plate", thickness=None, static_tortuosity=True)],
            "parametric": {
                "geometry": "plate_with_defect_3d",
                "length": 0.010,
                "thickness": 0.004,
                "width": 0.006,
                "h_mesh": 0.003,
            },
        },
        "pore_boundaries": {"top": "open", "bottom": "open"},
        "mesh": {"source": "parametric_defect", "element_type": "tet", "degree": 1},
        "excitation": {
            "source_kind": "traction",
            "source_physical_group": "top",
            "source_center": [0.005, 0.004, 0.003],
            "excitation_width": 0.003,
            "f_center": 200e3,
        },
        "sensors": {
            "observable": "displacement",
            "points": [[0.005, 0.002, 0.003]],
            "sample_rate": 20e6,
        },
        "postprocess": {"run_postprocess": False},
    }
    r3_ex = solve_explicit(
        build_problem(
            {
                **base_3d,
                "solver": {
                    "type": "explicit",
                    "CFL": 0.5,
                    "dt": 2.5e-8,
                    "device": "cpu",
                    "duration": 3e-6,
                },
            }
        ),
        quiet=True,
    )
    r3_im = solve_implicit(
        build_problem(
            {
                **base_3d,
                "solver": {"type": "implicit", "dt": 2.5e-8, "device": "cpu", "duration": 3e-6},
            }
        ),
        quiet=True,
    )
    u3_ex = r3_ex.histories["sensor_data_y"]
    u3_im = r3_im.histories["sensor_data_y"]
    assert np.max(np.abs(u3_ex)) > 0.0
    assert float(np.linalg.norm(u3_ex - u3_im) / max(np.linalg.norm(u3_ex), 1e-30)) < 2e-2


# ---------------------------------------------------------------------------
# 5. CUDA GPU Parity (2D Layered, 3D Layered Graded, 2D Unstructured)
# ---------------------------------------------------------------------------
@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU / CuPy not available")
def test_poroelastic_cuda_cpu_exact_parity() -> None:
    """CUDA matches CPU to machine precision across 2D layered, 3D graded, and 2D unstructured."""
    # 2D layered with JKD + water + imperfect interface
    c2 = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 3e-6},
        "geometry": {"dimension": 2, "sensing_length": 0.03, "absorb_length": 0.005},
        "structure": {
            "mode": "N_layers",
            "layers": [
                _qf20_region("qf20", thickness=0.01),
                {
                    "name": "water",
                    "material_model": "fluid",
                    "thickness": 0.005,
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            ],
        },
        "pore_boundaries": {"bottom": "open"},
        "pore_interfaces": {"qf20/water": {"mode": "imperfect", "kappa_s": 1e-6}},
        "mesh": {"nx": 12, "ny_per_region": [3, 2], "degree": 2},
        "excitation": {"f_center": 200e3, "source_boundary": "bottom", "source_fy": 1.0},
        "sensors": {
            "observable": "pressure",
            "region": "qf20",
            "sensor_y": 0.005,
            "n_sensors": 4,
            "sensor_offset": 0.004,
            "sensor_pitch": 0.004,
        },
        "postprocess": {"run_postprocess": False},
    }
    m2 = build_problem(c2)
    p_cpu = solve_matrix_free(m2, device="cpu", quiet=True).histories["sensor_data_pressure"]
    p_gpu = solve_matrix_free(m2, device="cuda", quiet=True).histories["sensor_data_pressure"]
    assert float(np.linalg.norm(p_cpu - p_gpu) / np.linalg.norm(p_cpu)) < 1e-13

    # 3D graded cortical-to-cancellous bone
    c3 = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2e-6},
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.02,
            "absorb_length": 0.0,
            "sensing_width": 0.01,
            "absorb_width": 0.0,
        },
        "structure": {"mode": "1_layer", "single_layer": _graded_bone_region()},
        "pore_boundaries": {"top": "sealed", "bottom": "open"},
        "mesh": {"nx": 4, "ny_per_region": [3], "nz": 2, "degree": 2},
        "excitation": {"f_center": 200e3},
        "sensors": {
            "observable": "displacement",
            "sensor_y": 0.003,
            "n_sensors": 3,
            "sensor_offset": 0.004,
            "sensor_pitch": 0.004,
        },
        "postprocess": {"run_postprocess": False},
    }
    m3 = build_problem(c3)
    u_cpu = solve_matrix_free(m3, device="cpu", quiet=True).histories["sensor_data_y"]
    u_gpu = solve_matrix_free(m3, device="cuda", quiet=True).histories["sensor_data_y"]
    assert float(np.linalg.norm(u_cpu - u_gpu) / np.linalg.norm(u_cpu)) < 1e-13

    if HAS_GMSH:
        cu = {
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2e-6},
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    _qf20_region("cylinder", thickness=None),
                    {"name": "fluid", "material_model": "fluid", "rho": 1000.0, "c": 1500.0},
                ],
                "parametric": {
                    "geometry": "cylinder_in_fluid",
                    "radius_cylinder": 0.005,
                    "radius_outer": 0.014,
                    "h_cylinder": 0.003,
                    "h_fluid": 0.004,
                },
            },
            "pore_interfaces": "open",
            "mesh": {
                "source": "parametric_defect",
                "element_type": "triangle",
                "degree": 2,
                "lumping": "cjt",
            },
            "excitation": {
                "source_kind": "acoustic_pressure",
                "source_amplitude": 1e5,
                "source_physical_group": "outer",
                "f_center": 200e3,
            },
            "sensors": {"observable": "pressure", "points": [[0.0, 0.0], [0.008, 0.0]]},
            "postprocess": {"run_postprocess": False},
        }
        mu = build_problem(cu)
        pu_c = solve_explicit(mu, device="cpu", quiet=True).histories["sensor_data_pressure"]
        pu_g = solve_explicit(mu, device="cuda", quiet=True).histories["sensor_data_pressure"]
        assert float(np.linalg.norm(pu_c - pu_g) / max(np.linalg.norm(pu_c), 1e-30)) < 1e-13


# ---------------------------------------------------------------------------
# 6. End-to-End run_simulation + Structured VTK (.vtr/.pvd) + Preflight
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_poroelastic_run_simulation_archive_and_structured_vtk(tmp_path: Path) -> None:
    """Full run_simulation pipeline writes sensor_data.npz, config, and valid .vtr/.pvd files."""
    out_dir = tmp_path / "poro_run"
    cfg = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 3e-6},
        "geometry": {"dimension": 2, "sensing_length": 0.02, "absorb_length": 0.005},
        "structure": {"mode": "1_layer", "single_layer": _qf20_region("qf20", thickness=0.008)},
        "pore_boundaries": {"top": "open", "bottom": "open"},
        "mesh": {"nx": 10, "ny_per_region": [2], "degree": 2},
        "excitation": {"f_center": 200e3},
        "sensors": {
            "observable": "pressure",
            "sensor_y": 0.004,
            "n_sensors": 3,
            "sensor_offset": 0.004,
            "sensor_pitch": 0.004,
        },
        "postprocess": {"run_postprocess": False},
        "output": {
            "output_dir": str(out_dir),
            "write_vtk": True,
            "target_snapshots": 2,
            "quick_plot": False,
        },
    }
    pf = preflight_estimate(parse_and_resolve_config(custom_cfg=cfg), rank=1)
    assert pf["dt_stability_status"] == "advisory_uncoupled_requires_assembled_check"

    npz_path, saved_dir = run_simulation(cfg=cfg)
    assert Path(saved_dir) == out_dir
    assert Path(npz_path).is_file()
    with np.load(npz_path, allow_pickle=True) as data:
        assert "sensor_data_pressure" in data
        assert np.all(np.isfinite(data["sensor_data_pressure"]))
        assert float(np.max(np.abs(data["sensor_data_pressure"]))) > 0.0

    assert (out_dir / "solid_wavefield.pvd").is_file()
    assert (out_dir / "fluid_pressure.pvd").is_file()
    vtr_files = sorted((out_dir / "vtk_snapshots").glob("fluid_*.vtr"))
    assert len(vtr_files) >= 2
    parsed = read_vtr_file(vtr_files[-1])
    assert "pressure" in parsed["point_data"]
    assert np.all(np.isfinite(parsed["point_data"]["pressure"]))


# ---------------------------------------------------------------------------
# 7. Volumetric Pore Injection (pore_volume) + Boundary-Averaged Darcy Recovery
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_pore_volume_2d_3d_structured_and_unstructured() -> None:
    """Interior pore_volume injection works in 2D/3D structured & unstructured with exact parity."""
    # 2D structured: MF vs CSR (< 1e-13), explicit vs implicit (< 2e-2), and inter-element vertex Darcy
    base_2d = {
        "geometry": {"dimension": 2, "sensing_length": 0.016, "absorb_length": 0.004},
        "structure": {"mode": "1_layer", "single_layer": _qf20_region("qf20", thickness=0.01)},
        "pore_boundaries": {"top": "open", "bottom": "open"},
        "mesh": {"nx": 12, "ny_per_region": [4], "degree": 2},
        "excitation": {
            "source_kind": "pore_volume",
            "source_amplitude": 1e3,
            "source_x": 0.012,
            "source_y": 0.005,
            "excitation_width": 0.006,
            "f_center": 250e3,
        },
        "sensors": {
            "observable": "pressure",
            "sensor_y": 0.005,
            "n_sensors": 3,
            "sensor_offset": -0.002,
            "sensor_pitch": 0.002,
            "sample_rate": 25e6,
        },
        "postprocess": {"run_postprocess": False},
    }
    m2_ex = build_problem(
        {
            **base_2d,
            "solver": {
                "type": "explicit",
                "CFL": 0.5,
                "dt": 2e-8,
                "device": "cpu",
                "duration": 2e-6,
            },
        }
    )
    m2_im = build_problem(
        {**base_2d, "solver": {"type": "implicit", "dt": 2e-8, "device": "cpu", "duration": 2e-6}}
    )
    p_mf = solve_matrix_free(m2_ex, device="cpu", quiet=True).histories["sensor_data_pressure"]
    p_csr = solve_explicit_csr(m2_ex, device="cpu", quiet=True).histories["sensor_data_pressure"]
    p_im = solve_implicit(m2_im, quiet=True).histories["sensor_data_pressure"]
    assert float(np.max(np.abs(p_mf))) > 0.0
    assert float(np.linalg.norm(p_mf - p_csr) / np.linalg.norm(p_mf)) < 1e-13
    assert float(np.linalg.norm(p_mf - p_im) / np.linalg.norm(p_mf)) < 2e-2

    # Inter-element vertex Darcy velocity symmetry check (x=0.010, 0.012, 0.014; y=0.005 are exact vertices)
    cfg_q = {
        **base_2d,
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2e-6},
        "sensors": {
            "observable": "darcy_velocity",
            "sensor_y": 0.005,
            "n_sensors": 3,
            "sensor_offset": -0.002,
            "sensor_pitch": 0.002,
        },
    }
    rq = solve_explicit(build_problem(cfg_q), quiet=True)
    qx = rq.histories["sensor_data_qx"]
    assert float(np.max(np.abs(qx[:, 0]))) > 0.0
    # At exact symmetric center vertex (sensor 1), averaged q_x must cancel to machine precision!
    assert float(np.max(np.abs(qx[:, 1])) / np.max(np.abs(qx[:, 0]))) < 1e-12
    # Left (0) and right (2) symmetric vertices must have equal and opposite q_x
    assert float(np.linalg.norm(qx[:, 0] + qx[:, 2]) / np.linalg.norm(qx[:, 0])) < 1e-12

    # 3D structured pore_volume: explicit vs implicit
    base_3d = {
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.012,
            "absorb_length": 0.0,
            "sensing_width": 0.012,
            "absorb_width": 0.0,
        },
        "structure": {
            "mode": "1_layer",
            "single_layer": _qf20_region("qf20", thickness=0.006, static_tortuosity=True),
        },
        "pore_boundaries": {"top": "open", "bottom": "open"},
        "mesh": {"nx": 3, "ny_per_region": [2], "nz": 3, "degree": 2},
        "excitation": {
            "source_kind": "pore_volume",
            "source_amplitude": 1e3,
            "source_x": 0.006,
            "source_y": 0.003,
            "source_z": 0.006,
            "excitation_width": 0.006,
            "f_center": 250e3,
        },
        "sensors": {
            "observable": "pressure",
            "points": [[0.006, 0.003, 0.006], [0.008, 0.003, 0.006]],
            "sample_rate": 25e6,
        },
        "postprocess": {"run_postprocess": False},
    }
    p3_ex = solve_explicit(
        build_problem(
            {
                **base_3d,
                "solver": {
                    "type": "explicit",
                    "CFL": 0.5,
                    "dt": 2.5e-8,
                    "device": "cpu",
                    "duration": 1.5e-6,
                },
            }
        ),
        quiet=True,
    ).histories["sensor_data_pressure"]
    p3_im = solve_implicit(
        build_problem(
            {
                **base_3d,
                "solver": {"type": "implicit", "dt": 2.5e-8, "device": "cpu", "duration": 1.5e-6},
            }
        ),
        quiet=True,
    ).histories["sensor_data_pressure"]
    assert float(np.max(np.abs(p3_ex))) > 0.0
    assert float(np.linalg.norm(p3_ex - p3_im) / np.linalg.norm(p3_ex)) < 2e-2

    if HAS_GMSH:
        # 2D unstructured Tri7 pore_volume inside curved poroelastic cylinder in water
        base_u = {
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    _qf20_region("cylinder", thickness=None, static_tortuosity=True),
                    {"name": "fluid", "material_model": "fluid", "rho": 1000.0, "c": 1500.0},
                ],
                "parametric": {
                    "geometry": "cylinder_in_fluid",
                    "radius_cylinder": 0.005,
                    "radius_outer": 0.012,
                    "h_cylinder": 0.003,
                    "h_fluid": 0.004,
                },
            },
            "pore_interfaces": {"cylinder/fluid": {"mode": "imperfect", "kappa_s": 5e-9}},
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
                "excitation_width": 0.005,
                "f_center": 250e3,
            },
            "sensors": {
                "observable": "pressure",
                "points": [[0.0, 0.0], [0.007, 0.0]],
                "sample_rate": 25e6,
            },
            "postprocess": {"run_postprocess": False},
        }
        pu_ex = solve_explicit(
            build_problem(
                {
                    **base_u,
                    "solver": {
                        "type": "explicit",
                        "CFL": 0.5,
                        "dt": 2e-8,
                        "device": "cpu",
                        "duration": 2e-6,
                    },
                }
            ),
            quiet=True,
        ).histories["sensor_data_pressure"]
        pu_im = solve_implicit(
            build_problem(
                {
                    **base_u,
                    "solver": {"type": "implicit", "dt": 2e-8, "device": "cpu", "duration": 2e-6},
                }
            ),
            quiet=True,
        ).histories["sensor_data_pressure"]
        assert float(np.max(np.abs(pu_ex))) > 0.0
        assert float(np.linalg.norm(pu_ex - pu_im) / np.linalg.norm(pu_ex)) < 2e-2


# ---------------------------------------------------------------------------
# 8. 3D Cartesian MPI Domain Decomposition (CPU Parity on Periodic + Seam)
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_poroelastic_3d_mpi_cpu_parity() -> None:
    """3D Cartesian (Px, Pz) MPI matches 1-rank to < 1e-13 across pressure, u, and seam Darcy q."""
    base_cfg: dict[str, Any] = {
        "solver": {
            "type": "explicit",
            "CFL": 0.5,
            "dt": 2.5e-8,
            "device": "cpu",
            "duration": 1.2e-6,
        },
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.016,
            "absorb_length": 0.0,
            "sensing_width": 0.016,
            "absorb_width": 0.0,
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
        "pore_boundaries": {
            "left": "periodic",
            "right": "periodic",
            "back": "periodic",
            "front": "periodic",
        },
        "structure": {
            "mode": "N_layers",
            "layers": [
                _qf20_region("qf20", thickness=0.005),
                {
                    "name": "water",
                    "material_model": "fluid",
                    "thickness": 0.003,
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            ],
        },
        "pore_interfaces": {"qf20/water": {"mode": "imperfect", "kappa_s": 5e-9}},
        "mesh": {"nx": 4, "ny_per_region": [2, 1], "nz": 4, "degree": 2},
        "excitation": {
            "source_kind": "pore_volume",
            "source_amplitude": 1e3,
            "source_x": 0.008,
            "source_y": 0.0025,
            "source_z": 0.008,
            "excitation_width": 0.008,
            "f_center": 250e3,
        },
        "postprocess": {"run_postprocess": False},
    }
    for obs, keys in (
        ("pressure", ("sensor_data_pressure",)),
        ("displacement", ("sensor_data_x", "sensor_data_y", "sensor_data_z")),
        ("darcy_velocity", ("sensor_data_qx", "sensor_data_qy", "sensor_data_qz")),
    ):
        cfg = {
            **base_cfg,
            "sensors": {
                "observable": obs,
                "region": "qf20",
                # Includes exact MPI seam point (0.008, 0.0025, 0.008)!
                "points": [[0.004, 0.0025, 0.008], [0.008, 0.0025, 0.008], [0.012, 0.0025, 0.004]],
            },
        }
        ref_h = solve_matrix_free(build_problem(cfg), device="cpu", quiet=True).histories
        ref = np.stack([ref_h[k] for k in keys], axis=-1)
        assert float(np.max(np.abs(ref))) > 0.0
        for grid in ((2, 1), (1, 2), (2, 2)):
            mpi_h = run_local_mpi_3d(cfg, mpi_grid=grid, device="cpu", quiet=True).histories
            arr = np.stack([mpi_h[k] for k in keys], axis=-1)
            rel = float(np.linalg.norm(arr - ref) / np.linalg.norm(ref))
            assert rel < 1e-13, f"3D MPI {grid} {obs} mismatch: rel={rel}"


# ---------------------------------------------------------------------------
# 9. PyTorch Checkpointed DifferentiableWaveSolver (CPU Forward & FD Gradients)
# ---------------------------------------------------------------------------
def _assert_fd_grad(fn: Any, x0: Any, eps: float = 1e-6, tol: float = 1e-5) -> None:
    import torch

    x = x0.clone().detach().requires_grad_(True)
    loss = fn(x)
    loss.backward()
    g_auto = x.grad.detach().cpu().numpy().ravel()
    g_fd = np.zeros_like(g_auto)
    x_np = x0.detach().cpu().numpy().copy()
    for i in range(x_np.size):
        xp = x_np.copy()
        xm = x_np.copy()
        h = eps * max(abs(float(x_np.ravel()[i])), 1.0)
        xp.ravel()[i] += h
        xm.ravel()[i] -= h
        with torch.no_grad():
            lp = float(fn(torch.as_tensor(xp, dtype=x0.dtype, device=x0.device)).item())
            lm = float(fn(torch.as_tensor(xm, dtype=x0.dtype, device=x0.device)).item())
        g_fd[i] = (lp - lm) / (2.0 * h)
    nrm = float(np.linalg.norm(g_fd))
    assert nrm > 0.0
    assert float(np.linalg.norm(g_auto - g_fd) / nrm) < tol


@pytest.mark.ci
@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_poroelastic_autograd_cpu_parity_and_fd_gradients() -> None:
    """Checkpointed PyTorch poroelastic adjoint matches forward (<1e-13) and central FD (<1e-5)."""
    import torch

    # 2D structured: poro (JKD + Cv) + water + imperfect kappa_s
    cfg_2d: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2e-6},
        "geometry": {"dimension": 2, "sensing_length": 0.014, "absorb_length": 0.003},
        "mesh": {"nx": 6, "ny_per_region": [2, 2], "degree": 2},
        "structure": {
            "mode": "N_layers",
            "layers": [
                _qf20_region(
                    "poro", thickness=0.005, jkd_poles=2, Cv=[40.0, 15.0, 0.0, 40.0, 0.0, 12.0]
                ),
                {
                    "name": "water",
                    "material_model": "fluid",
                    "thickness": 0.003,
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            ],
        },
        "pore_interfaces": {"poro/water": {"mode": "imperfect", "kappa_s": 5e-9}},
        "excitation": {
            "source_kind": "traction",
            "traction_max": 1e5,
            "source_boundary": "bottom",
            "source_x": 0.01,
            "excitation_width": 0.006,
            "source_fy": 1.0,
            "f_center": 250e3,
        },
        "sensors": {
            "observable": "darcy_velocity",
            "region": "poro",
            "sensor_y": 0.0025,
            "n_sensors": 2,
            "sensor_offset": 0.002,
            "sensor_pitch": 0.004,
        },
        "postprocess": {"run_postprocess": False},
    }
    m2 = build_problem(cfg_2d)
    s2 = DifferentiableWaveSolver(m2, device="cpu", n_steps=24, sample_every=2, checkpoint_every=6)
    with torch.no_grad():
        y_t = s2.forward().cpu().numpy()
    cfg_ref = {
        **cfg_2d,
        "solver": {
            "type": "explicit",
            "CFL": 0.5,
            "dt": s2.dt,
            "duration": s2.n_steps * s2.dt,
            "device": "cpu",
        },
        "sensors": {**cfg_2d["sensors"], "sample_rate": 1.0 / (s2.sample_every * s2.dt)},
    }
    r_ref = solve_explicit(build_problem(cfg_ref), quiet=True)
    y_ref = np.stack(
        [r_ref.histories["sensor_data_qx"], r_ref.histories["sensor_data_qy"]], axis=-1
    )
    assert float(np.linalg.norm(y_t - y_ref) / np.linalg.norm(y_ref)) < 1e-13

    tdt, tdev = s2._poro.t_dtype, s2._poro.t_device
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(s2.forward(stiffness_scale=x) ** 2),
        torch.tensor([1.04], dtype=tdt, device=tdev),
    )
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(s2.forward(density_scale=x) ** 2),
        torch.tensor([0.97], dtype=tdt, device=tdev),
    )
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(s2.forward(damping_scale=x) ** 2),
        torch.tensor([1.08], dtype=tdt, device=tdev),
    )
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(s2.forward(fluid_bulk_scale=x) ** 2),
        torch.tensor([1.02, 0.98], dtype=tdt, device=tdev),
    )
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(s2.forward(fluid_density_scale=x) ** 2),
        torch.tensor([0.96, 1.03], dtype=tdt, device=tdev),
    )
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(s2._poro.forward(porosity_scale=x) ** 2),
        torch.tensor([1.02, 1.0], dtype=tdt, device=tdev),
    )
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(s2._poro.forward(tortuosity_scale=x) ** 2),
        torch.tensor([1.03, 1.0], dtype=tdt, device=tdev),
    )
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(s2._poro.forward(grain_bulk_scale=x) ** 2),
        torch.tensor([0.96, 1.0], dtype=tdt, device=tdev),
    )

    # 3D graded bone + water + pore_volume
    cfg_3g: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1.5e-6},
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.01,
            "absorb_length": 0.0,
            "sensing_width": 0.01,
            "absorb_width": 0.0,
        },
        "mesh": {"nx": 2, "nz": 2, "ny_per_region": [2, 1], "degree": 2},
        "structure": {
            "mode": "N_layers",
            "layers": [
                _graded_bone_region("graded_bone", thickness=0.005),
                {
                    "name": "water",
                    "material_model": "fluid",
                    "thickness": 0.003,
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            ],
        },
        "pore_interfaces": {"graded_bone/water": {"mode": "imperfect", "kappa_s": 2e-9}},
        "excitation": {
            "source_kind": "pore_volume",
            "source_amplitude": 1e3,
            "source_x": 0.005,
            "source_y": 0.0025,
            "source_z": 0.005,
            "excitation_width": 0.006,
            "f_center": 250e3,
        },
        "sensors": {
            "observable": "pressure",
            "region": "graded_bone",
            "points": [[0.005, 0.0025, 0.005]],
        },
        "postprocess": {"run_postprocess": False},
    }
    m3 = build_problem(cfg_3g)
    s3 = DifferentiableWaveSolver(m3, device="cpu", n_steps=14, sample_every=2, checkpoint_every=5)
    with torch.no_grad():
        y3_t = s3.forward().cpu().numpy()
    cfg_3ref = {
        **cfg_3g,
        "solver": {
            "type": "explicit",
            "CFL": 0.5,
            "dt": s3.dt,
            "duration": s3.n_steps * s3.dt,
            "device": "cpu",
        },
        "sensors": {**cfg_3g["sensors"], "sample_rate": 1.0 / (s3.sample_every * s3.dt)},
    }
    y3_ref = solve_explicit(build_problem(cfg_3ref), quiet=True).histories["sensor_data_pressure"]
    assert float(np.linalg.norm(y3_t - y3_ref) / np.linalg.norm(y3_ref)) < 1e-13
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(s3._poro.forward(porosity_scale=x) ** 2),
        torch.tensor([1.02, 1.0], dtype=tdt, device=tdev),
    )

    if HAS_GMSH:
        cfg_u: dict[str, Any] = {
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2e-6},
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    _qf20_region("cylinder", thickness=None, jkd_poles=2),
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
            "pore_interfaces": {"cylinder/fluid": {"mode": "imperfect", "kappa_s": 5e-9}},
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
        mu = build_problem(cfg_u)
        su = DifferentiableWaveSolver(
            mu, device="cpu", n_steps=16, sample_every=2, checkpoint_every=5
        )
        with torch.no_grad():
            yu_t = su.forward().cpu().numpy()
        cfg_uref = {
            **cfg_u,
            "solver": {
                "type": "explicit",
                "CFL": 0.5,
                "dt": su.dt,
                "duration": su.n_steps * su.dt,
                "device": "cpu",
            },
            "sensors": {**cfg_u["sensors"], "sample_rate": 1.0 / (su.sample_every * su.dt)},
        }
        yu_ref = solve_explicit(build_problem(cfg_uref), quiet=True).histories[
            "sensor_data_pressure"
        ]
        assert float(np.linalg.norm(yu_t - yu_ref) / np.linalg.norm(yu_ref)) < 1e-13
        _assert_fd_grad(
            lambda x: 0.5 * torch.sum(su.forward(fluid_bulk_scale=x) ** 2),
            torch.tensor([1.03, 1.03], dtype=tdt, device=tdev),
        )


# ---------------------------------------------------------------------------
# 10. Exhaustive Porosity / Material Convention / Unstructured Element Sweep
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_poroelastic_exhaustive_material_and_element_sweep() -> None:
    """Sweep phi, k0, K_grain=None, JKD conventions, grading profiles, and unstructured elements."""
    # Physics sweeps: phi (0.05..0.88), k0 (1e-17..1e-8), K_grain=None vs finite, JKD conventions
    for phi_val in (0.05, 0.40, 0.88):
        reg = normalize_poroelastic_region(_qf20_region(phi=phi_val), "p", y_bot=0.0, h=0.01, dim=2)
        bs = compute_biot_bulk_speeds(np.array([250e3]), reg)
        assert np.isfinite(bs.c_fast[0]) and bs.c_fast[0] > bs.c_shear[0] > bs.c_slow[0] > 0.0

    for k0_val in (1e-17, 1e-12, 1e-8):
        reg = normalize_poroelastic_region(_qf20_region(k0=k0_val), "p", y_bot=0.0, h=0.01, dim=2)
        bs = compute_biot_bulk_speeds(np.array([200e3]), reg)
        assert np.isfinite(bs.c_fast[0]) and bs.att_fast[0] >= 0.0 and bs.att_slow[0] >= 0.0

    # Incompressible grains (K_grain=None) => alpha_B == 1.0 and M == Kf / phi
    reg_incomp = normalize_poroelastic_region(
        _qf20_region(K_grain=None), "p", y_bot=0.0, h=0.01, dim=2
    )
    assert abs(reg_incomp["alpha_B"] - 1.0) < 1e-14
    assert abs(reg_incomp["M"] - reg_incomp["Kf"] / reg_incomp["phi"]) / reg_incomp["M"] < 1e-14

    # All 3 JKD conventions ('jkd', 'zhang', 'direct' with explicit Lv)
    for conv_kw in (
        {"johnson_convention": "jkd", "m_pore": 1.0},
        {"johnson_convention": "zhang", "m_pore": 1.75},
        {"johnson_convention": "direct", "Lv": 2.5e-5, "m_pore": None},
    ):
        r_conv = normalize_poroelastic_region(
            _qf20_region(**conv_kw), "p", y_bot=0.0, h=0.01, dim=2
        )
        assert r_conv["inv_omega_v"] > 0.0

    # All 3 graded transitions ('smooth', 'sharp', 'linear') end-to-end solve
    for trans in ("smooth", "sharp", "linear"):
        g_reg = _graded_bone_region()
        g_reg["graded"]["transition"] = trans
        ev_top = eval_graded_poro_at_s(
            normalize_poroelastic_region(g_reg, "g", y_bot=0.0, h=0.006, dim=2), 0.0
        )
        ev_bot = eval_graded_poro_at_s(
            normalize_poroelastic_region(g_reg, "g", y_bot=0.0, h=0.006, dim=2), 1.0
        )
        assert ev_bot["phi"] > ev_top["phi"]
        cfg_g = {
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1.5e-6},
            "geometry": {"dimension": 2, "sensing_length": 0.015, "absorb_length": 0.003},
            "structure": {"mode": "1_layer", "single_layer": g_reg},
            "mesh": {"nx": 6, "ny_per_region": [3], "degree": 2},
            "excitation": {"f_center": 250e3},
            "sensors": {
                "observable": "pressure",
                "sensor_y": 0.003,
                "n_sensors": 2,
                "sensor_offset": 0.003,
                "sensor_pitch": 0.004,
            },
            "postprocess": {"run_postprocess": False},
        }
        rg = solve_explicit(build_problem(cfg_g), quiet=True)
        assert np.all(np.isfinite(rg.histories["sensor_data_pressure"]))
        assert float(np.max(np.abs(rg.histories["sensor_data_pressure"]))) > 0.0

    # Unstructured element family sweep: Tri3, Quad4, Quad9 (2D) and Tet15-CJT, Hex8, Hex27 (3D)
    if HAS_GMSH:
        for el_type, deg, lump in (
            ("triangle", 1, "auto"),
            ("quad", 1, "auto"),
            ("quad", 2, "auto"),
        ):
            cfg_2u = {
                "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1.5e-6},
                "structure": {
                    "mode": "custom_mesh",
                    "regions": [_qf20_region("plate", thickness=None, static_tortuosity=True)],
                    "parametric": {
                        "geometry": "plate_with_defect",
                        "length": 0.012,
                        "thickness": 0.005,
                        "h_mesh": 0.0025,
                    },
                },
                "pore_boundaries": {"top": "open", "bottom": "open"},
                "mesh": {
                    "source": "parametric_defect",
                    "element_type": el_type,
                    "degree": deg,
                    "lumping": lump,
                },
                "excitation": {
                    "source_kind": "pore_volume",
                    "source_amplitude": 1e3,
                    "source_center": [0.006, 0.0025],
                    "excitation_width": 0.005,
                    "f_center": 250e3,
                },
                "sensors": {"observable": "pressure", "points": [[0.006, 0.0025]]},
                "postprocess": {"run_postprocess": False},
            }
            r2u = solve_explicit(build_problem(cfg_2u), quiet=True)
            p_arr = r2u.histories["sensor_data_pressure"]
            assert np.all(np.isfinite(p_arr)) and float(np.max(np.abs(p_arr))) > 0.0

        for el_type, deg, lump in (("tet", 2, "cjt"), ("hex", 1, "auto"), ("hex", 2, "auto")):
            cfg_3u = {
                "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1.2e-6},
                "geometry": {"dimension": 3},
                "structure": {
                    "mode": "custom_mesh",
                    "regions": [_qf20_region("plate", thickness=None, static_tortuosity=True)],
                    "parametric": {
                        "geometry": "plate_with_defect_3d",
                        "length": 0.010,
                        "thickness": 0.006,
                        "width": 0.006,
                        "h_mesh": 0.003,
                    },
                },
                "pore_boundaries": {"top": "open", "bottom": "open"},
                "mesh": {
                    "source": "parametric_defect",
                    "element_type": el_type,
                    "degree": deg,
                    "lumping": lump,
                },
                "excitation": {
                    "source_kind": "pore_volume",
                    "source_amplitude": 1e3,
                    "source_center": [0.005, 0.003, 0.003],
                    "excitation_width": 0.005,
                    "f_center": 250e3,
                },
                "sensors": {"observable": "pressure", "points": [[0.005, 0.003, 0.003]]},
                "postprocess": {"run_postprocess": False},
            }
            r3u = solve_explicit(build_problem(cfg_3u), quiet=True)
            p3_arr = r3u.histories["sensor_data_pressure"]
            assert np.all(np.isfinite(p3_arr)) and float(np.max(np.abs(p3_arr))) > 0.0


# ---------------------------------------------------------------------------
# 11. CUDA GPU Parity for 3D MPI, 3D Curved Unstructured, and PyTorch Autograd
# ---------------------------------------------------------------------------
@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU / CuPy not available")
def test_poroelastic_mpi_unstructured3d_and_autograd_cuda() -> None:
    """CUDA parity (<1e-13) for 3D MPI (2x2), 3D curved sphere_in_fluid, and PyTorch autograd FD."""
    # 1. 3D MPI (2, 2) on CUDA vs 1-rank CPU (pressure + seam darcy_velocity)
    cfg_mpi: dict[str, Any] = {
        "solver": {
            "type": "explicit",
            "CFL": 0.5,
            "dt": 2.5e-8,
            "device": "cpu",
            "duration": 1.0e-6,
        },
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.016,
            "absorb_length": 0.0,
            "sensing_width": 0.016,
            "absorb_width": 0.0,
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
        "pore_boundaries": {
            "left": "periodic",
            "right": "periodic",
            "back": "periodic",
            "front": "periodic",
        },
        "structure": {
            "mode": "N_layers",
            "layers": [
                _qf20_region("qf20", thickness=0.005),
                {
                    "name": "water",
                    "material_model": "fluid",
                    "thickness": 0.003,
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            ],
        },
        "pore_interfaces": {"qf20/water": {"mode": "imperfect", "kappa_s": 5e-9}},
        "mesh": {"nx": 4, "ny_per_region": [2, 1], "nz": 4, "degree": 2},
        "excitation": {
            "source_kind": "pore_volume",
            "source_amplitude": 1e3,
            "source_x": 0.008,
            "source_y": 0.0025,
            "source_z": 0.008,
            "excitation_width": 0.008,
            "f_center": 250e3,
        },
        "sensors": {
            "observable": "darcy_velocity",
            "region": "qf20",
            "points": [[0.004, 0.0025, 0.008], [0.008, 0.0025, 0.008]],
        },
        "postprocess": {"run_postprocess": False},
    }
    ref_q = solve_matrix_free(build_problem(cfg_mpi), device="cpu", quiet=True).histories[
        "sensor_data_qx"
    ]
    gpu_mpi_q = run_local_mpi_3d(cfg_mpi, mpi_grid=(2, 2), device="cuda", quiet=True).histories[
        "sensor_data_qx"
    ]
    assert float(np.linalg.norm(gpu_mpi_q - ref_q) / np.linalg.norm(ref_q)) < 1e-13

    # 2. 3D curved unstructured sphere_in_fluid with imperfect kappa_s on CUDA vs CPU
    if HAS_GMSH:
        cfg_sph = {
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1.2e-6},
            "geometry": {"dimension": 3},
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    _qf20_region("sphere", thickness=None, static_tortuosity=True),
                    {"name": "fluid", "material_model": "fluid", "rho": 1000.0, "c": 1500.0},
                ],
                "parametric": {
                    "geometry": "sphere_in_fluid",
                    "radius_sphere": 0.004,
                    "radius_outer": 0.010,
                    "h_sphere": 0.003,
                    "h_fluid": 0.004,
                },
            },
            "pore_interfaces": {"sphere/fluid": {"mode": "imperfect", "kappa_s": 1e-8}},
            "mesh": {"source": "parametric_defect", "element_type": "tet", "degree": 1},
            "excitation": {
                "source_kind": "pore_volume",
                "source_amplitude": 1e3,
                "source_center": [0.0, 0.0, 0.0],
                "excitation_width": 0.005,
                "f_center": 250e3,
            },
            "sensors": {"observable": "pressure", "points": [[0.0, 0.0, 0.0], [0.006, 0.0, 0.0]]},
            "postprocess": {"run_postprocess": False},
        }
        ms = build_problem(cfg_sph)
        ps_c = solve_explicit(ms, device="cpu", quiet=True).histories["sensor_data_pressure"]
        ps_g = solve_explicit(ms, device="cuda", quiet=True).histories["sensor_data_pressure"]
        assert float(np.max(np.abs(ps_c))) > 0.0
        assert float(np.linalg.norm(ps_c - ps_g) / np.linalg.norm(ps_c)) < 1e-13

    # 3. PyTorch DifferentiableWaveSolver on CUDA (3D graded bone + water + FD check)
    if HAS_TORCH:
        import torch

        cfg_3g: dict[str, Any] = {
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cuda", "duration": 1.5e-6},
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.01,
                "absorb_length": 0.0,
                "sensing_width": 0.01,
                "absorb_width": 0.0,
            },
            "mesh": {"nx": 2, "nz": 2, "ny_per_region": [2, 1], "degree": 2},
            "structure": {
                "mode": "N_layers",
                "layers": [
                    _graded_bone_region("graded_bone", thickness=0.005),
                    {
                        "name": "water",
                        "material_model": "fluid",
                        "thickness": 0.003,
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                ],
            },
            "pore_interfaces": {"graded_bone/water": {"mode": "imperfect", "kappa_s": 2e-9}},
            "excitation": {
                "source_kind": "pore_volume",
                "source_amplitude": 1e3,
                "source_x": 0.005,
                "source_y": 0.0025,
                "source_z": 0.005,
                "excitation_width": 0.006,
                "f_center": 250e3,
            },
            "sensors": {
                "observable": "pressure",
                "region": "graded_bone",
                "points": [[0.005, 0.0025, 0.005]],
            },
            "postprocess": {"run_postprocess": False},
        }
        m3 = build_problem(cfg_3g)
        s3 = DifferentiableWaveSolver(
            m3, device="cuda", n_steps=16, sample_every=2, checkpoint_every=5
        )
        with torch.no_grad():
            y_g = s3.forward().cpu().numpy()
        cfg_3ref = {
            **cfg_3g,
            "solver": {
                "type": "explicit",
                "CFL": 0.5,
                "dt": s3.dt,
                "duration": s3.n_steps * s3.dt,
                "device": "cuda",
            },
            "sensors": {**cfg_3g["sensors"], "sample_rate": 1.0 / (s3.sample_every * s3.dt)},
        }
        y_ref = solve_explicit(build_problem(cfg_3ref), quiet=True).histories[
            "sensor_data_pressure"
        ]
        assert float(np.linalg.norm(y_g - y_ref) / np.linalg.norm(y_ref)) < 1e-13
        tdt, tdev = s3._poro.t_dtype, s3._poro.t_device
        _assert_fd_grad(
            lambda x: 0.5 * torch.sum(s3.forward(stiffness_scale=x) ** 2),
            torch.tensor([1.03], dtype=tdt, device=tdev),
        )
        _assert_fd_grad(
            lambda x: 0.5 * torch.sum(s3._poro.forward(porosity_scale=x) ** 2),
            torch.tensor([1.02, 1.0], dtype=tdt, device=tdev),
        )


# ---------------------------------------------------------------------------
# 12. Gas-Saturated JCA Thermal Relaxation, Anisotropic Pores & Full Autograd
# ---------------------------------------------------------------------------
def _melamine_jca_region(
    name: str = "melamine", thickness: float | None = 0.02, **extra: Any
) -> dict[str, Any]:
    reg: dict[str, Any] = {
        "name": name,
        "material_model": "poroelastic",
        "Kb": 8.0e4,
        "Ns": 4.0e4,
        "rho_s": 800.0,
        "phi": 0.96,
        "alpha": 1.05,
        "Rf": 10000.0,
        "Lv": 1.0e-4,
        "Lt": 2.0e-4,
        "rho_f": 1.21,
        "eta": 1.84e-5,
        "gamma": 1.4,
        "P0": 1.01325e5,
        "Pr": 0.71,
        "jkd_poles": 4,
        "jkd_thermal_poles": 4,
    }
    if thickness is not None:
        reg["thickness"] = thickness
    reg.update(extra)
    return reg


@pytest.mark.ci
def test_poroelastic_jca_gas_thermal_relaxation() -> None:
    """Gas-saturated JCA thermal pole fit, bulk speeds, MF/CSR/implicit/unstructured parity."""
    reg = normalize_poroelastic_region(_melamine_jca_region(), "melamine", y_bot=0.0, h=0.02, dim=2)
    assert reg["is_gas_jca"] is True
    assert abs(reg["Kf"] - 1.4 * 1.01325e5) / reg["Kf"] < 1e-14
    assert reg["inv_omega_t"] > 0.0 and reg["c_th"] > 0.0

    # Passive thermal pole fit matches exact Champoux-Allard H_th(s) to < 1% with DC anchor
    omega_t = 1.0 / reg["inv_omega_t"]
    tfit = fit_jca_thermal_poles(omega_t, 50.0, 100e3, n_poles=6, gamma=1.4)
    assert np.all(tfit.weights > 0.0) and np.all(tfit.poles > 0.0)
    assert abs(float(np.sum(tfit.weights)) - 1.0) < 1e-3
    assert tfit.max_rel_error < 1e-2

    # Thermal softening slows low-frequency air-borne wave vs adiabatic-only
    freqs = np.array([20.0, 500.0, 5000.0, 50000.0])
    bs_th = compute_biot_bulk_speeds(freqs, reg)
    reg_ad = normalize_poroelastic_region(
        _melamine_jca_region(
            Kf=1.4 * 1.01325e5, gamma=None, P0=None, Pr=None, Lt=None, jkd_thermal_poles=None
        ),
        "mel_ad",
        y_bot=0.0,
        h=0.02,
        dim=2,
    )
    bs_ad = compute_biot_bulk_speeds(freqs, reg_ad)
    # Thermal relaxation softens low-f slow wave (isothermal) and converges to adiabatic at high-f
    assert bs_th.c_slow[0] < 0.95 * bs_ad.c_slow[0]
    assert abs(bs_th.c_slow[-1] - bs_ad.c_slow[-1]) / bs_ad.c_slow[-1] < 0.03
    assert np.all(bs_th.att_slow >= 0.0) and np.all(np.isfinite(bs_th.c_fast))

    # Strict validation checks for invalid gas/JCA inputs
    with pytest.raises(ValueError, match="Kf"):
        normalize_poroelastic_region(
            {
                k: v
                for k, v in _melamine_jca_region().items()
                if k not in ("P0", "gamma", "Pr", "Lt")
            },
            "bad",
            y_bot=0.0,
            h=0.02,
            dim=2,
        )
    with pytest.raises(ValueError, match="gamma"):
        normalize_poroelastic_region(
            _melamine_jca_region(gamma=0.9), "bad", y_bot=0.0, h=0.02, dim=2
        )
    with pytest.raises(ValueError, match="Pr"):
        normalize_poroelastic_region(_melamine_jca_region(Pr=0.0), "bad", y_bot=0.0, h=0.02, dim=2)
    with pytest.raises(ValueError, match="jkd_thermal_poles"):
        normalize_poroelastic_region(
            _melamine_jca_region(jkd_thermal_poles=20), "bad", y_bot=0.0, h=0.02, dim=2
        )

    # 2D structured JCA: MF vs CSR (<1e-13), explicit vs implicit, thermal-on vs adiabatic-only
    cfg_2d: dict[str, Any] = {
        "solver": {
            "type": "explicit",
            "CFL": 0.5,
            "dt": 4.0e-6,
            "device": "cpu",
            "duration": 1.6e-4,
        },
        "geometry": {"dimension": 2, "sensing_length": 0.04, "absorb_length": 0.005},
        "mesh": {"nx": 8, "ny_per_region": [4], "degree": 2},
        "structure": {"mode": "1_layer", "single_layer": _melamine_jca_region()},
        "pore_boundaries": {"top": "open", "bottom": "sealed"},
        "excitation": {
            "source_kind": "pore_volume",
            "source_amplitude": 1e3,
            "source_x": 0.02,
            "source_y": 0.01,
            "excitation_width": 0.012,
            "f_center": 4000.0,
        },
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.005,
            "sensor_pitch": 0.008,
            "sensor_y": 0.01,
            "sample_rate": 250e3,
        },
        "postprocess": {"run_postprocess": False},
    }
    m_th = build_problem(cfg_2d)
    p_mf = solve_matrix_free(m_th, device="cpu", quiet=True).histories["sensor_data_pressure"]
    p_csr = solve_explicit_csr(m_th, device="cpu", quiet=True).histories["sensor_data_pressure"]
    p_im = solve_implicit(m_th, quiet=True).histories["sensor_data_pressure"]
    assert float(np.linalg.norm(p_mf - p_csr) / np.linalg.norm(p_mf)) < 1e-13
    assert float(np.linalg.norm(p_mf - p_im) / np.linalg.norm(p_mf)) < 1.5e-2

    # Turning off thermal poles (adiabatic only) yields a clear physical shift
    cfg_ad = {
        **cfg_2d,
        "structure": {"mode": "1_layer", "single_layer": _melamine_jca_region(jkd_thermal_poles=0)},
    }
    p_ad = solve_matrix_free(build_problem(cfg_ad), device="cpu", quiet=True).histories[
        "sensor_data_pressure"
    ]
    assert float(np.linalg.norm(p_mf - p_ad) / np.linalg.norm(p_mf)) > 1e-2

    # Unstructured Tri7 JCA thermal parity (explicit vs implicit)
    if HAS_GMSH:
        cfg_u: dict[str, Any] = {
            "solver": {
                "type": "explicit",
                "CFL": 0.5,
                "dt": 1.0e-6,
                "device": "cpu",
                "duration": 6e-5,
            },
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    _melamine_jca_region("plate", thickness=None, jkd_poles=3, jkd_thermal_poles=3)
                ],
                "parametric": {
                    "geometry": "plate_with_defect",
                    "length": 0.03,
                    "thickness": 0.015,
                    "h_mesh": 0.006,
                },
            },
            "pore_boundaries": {"top": "open", "bottom": "sealed"},
            "mesh": {
                "source": "parametric_defect",
                "element_type": "triangle",
                "degree": 2,
                "lumping": "cjt",
            },
            "excitation": {
                "source_kind": "pore_volume",
                "source_amplitude": 1e3,
                "source_center": [0.015, 0.0075],
                "excitation_width": 0.010,
                "f_center": 4000.0,
            },
            "sensors": {
                "observable": "pressure",
                "points": [[0.015, 0.0075], [0.022, 0.0075]],
                "sample_rate": 400e3,
            },
            "postprocess": {"run_postprocess": False},
        }
        mu = build_problem(cfg_u)
        pu_ex = solve_explicit(mu, device="cpu", quiet=True).histories["sensor_data_pressure"]
        pu_im = solve_implicit(mu, quiet=True).histories["sensor_data_pressure"]
        assert float(np.linalg.norm(pu_ex - pu_im) / np.linalg.norm(pu_ex)) < 2e-2


@pytest.mark.ci
def test_poroelastic_anisotropic_pores_and_biot_willis() -> None:
    """Directional Christoffel-Biot, rotated anisotropic pores, Cheng Biot-Willis, 2D/3D/MPI/unstructured."""
    # 1. Exact agreement between general Christoffel-Biot eigenproblem and isotropic quadratic
    reg_iso = normalize_poroelastic_region(_qf20_region(), "iso", y_bot=0.0, h=0.01, dim=2)
    freqs = np.array([50e3, 250e3, 1.0e6])
    bs_iso = compute_biot_bulk_speeds(freqs, reg_iso)
    bs_dir = compute_biot_bulk_speeds(freqs, reg_iso, direction=(0.6, 0.8))
    assert float(np.max(np.abs(bs_dir.c_fast - bs_iso.c_fast) / bs_iso.c_fast)) < 1e-13
    assert float(np.max(np.abs(bs_dir.c_slow - bs_iso.c_slow) / bs_iso.c_slow)) < 1e-13
    assert float(np.max(np.abs(bs_dir.c_shear - bs_iso.c_shear) / bs_iso.c_shear)) < 1e-13

    # 2. Rotated anisotropic pores + Cheng (1997) tensor Biot-Willis
    aniso_2d = {
        "name": "aniso_2d",
        "material_model": "poroelastic",
        "thickness": 0.02,
        "C": [22.0e9, 6.0e9, 0.0, 14.0e9, 0.0, 5.0e9],
        "K_grain": 32.0e9,
        "rho_s": 1950.0,
        "phi": 0.65,
        "alpha": [1.15, 2.3],
        "k0": [5.0e-10, 8.0e-11],
        "pore_angle_deg": 30.0,
        "anisotropic_biot_willis": True,
        "Kf": 2.25e9,
        "rho_f": 1000.0,
        "eta": 1.0e-3,
        "jkd_poles": 4,
    }
    r_rot = normalize_poroelastic_region(aniso_2d, "aniso_2d", y_bot=0.0, h=0.02, dim=2)
    assert r_rot["has_anisotropic_pores"] is True and r_rot["has_aniso_alpha_B"] is True
    ab_v = r_rot["alpha_B_voigt"]
    assert abs(ab_v[0] - ab_v[1]) > 0.05  # distinct principal Biot-Willis components

    # Rotational invariance: pore_angle_deg=30 along 30 deg == pore_angle_deg=0 along 0 deg
    r_unrot = normalize_poroelastic_region(
        {**aniso_2d, "C": [18e9, 6e9, 0.0, 18e9, 0.0, 6e9], "pore_angle_deg": 0.0},
        "u",
        y_bot=0.0,
        h=0.02,
        dim=2,
    )
    r_rot_iso = normalize_poroelastic_region(
        {**aniso_2d, "C": [18e9, 6e9, 0.0, 18e9, 0.0, 6e9], "pore_angle_deg": 30.0},
        "r",
        y_bot=0.0,
        h=0.02,
        dim=2,
    )
    bs_0 = compute_biot_bulk_speeds(freqs, r_unrot, direction=(1.0, 0.0))
    bs_30 = compute_biot_bulk_speeds(
        freqs, r_rot_iso, direction=(np.cos(np.deg2rad(30.0)), np.sin(np.deg2rad(30.0)))
    )
    bs_120 = compute_biot_bulk_speeds(
        freqs, r_rot_iso, direction=(np.cos(np.deg2rad(120.0)), np.sin(np.deg2rad(120.0)))
    )
    assert float(np.max(np.abs(bs_30.c_slow - bs_0.c_slow) / bs_0.c_slow)) < 1e-13
    assert np.all(
        bs_30.c_slow > bs_120.c_slow
    )  # lower tortuosity + higher permeability along 30 deg

    # Validation rejections for bad anisotropic pore specs & K_grain=None incompressible-grain fallback
    with pytest.raises(ValueError, match="length"):
        normalize_poroelastic_region(
            {**aniso_2d, "alpha": [1.1, 1.5, 2.0]}, "bad", y_bot=0.0, h=0.02, dim=2
        )
    with pytest.raises(ValueError, match="positive"):
        normalize_poroelastic_region(
            {**aniso_2d, "k0": [5e-10, 0.0]}, "bad", y_bot=0.0, h=0.02, dim=2
        )
    r_incomp = normalize_poroelastic_region(
        {**aniso_2d, "K_grain": None}, "incomp", y_bot=0.0, h=0.02, dim=2
    )
    assert r_incomp["has_aniso_alpha_B"] is False and np.allclose(
        r_incomp["alpha_B_voigt"], [1.0, 1.0, 0.0]
    )

    # 3. 2D rotated anisotropic pores + aniso Biot-Willis: MF vs CSR & explicit vs implicit
    cfg_2d: dict[str, Any] = {
        "solver": {
            "type": "explicit",
            "CFL": 0.5,
            "dt": 2.5e-8,
            "device": "cpu",
            "duration": 6.0e-6,
        },
        "geometry": {"dimension": 2, "sensing_length": 0.04, "absorb_length": 0.005},
        "mesh": {"nx": 8, "ny_per_region": [4], "degree": 2},
        "structure": {"mode": "1_layer", "single_layer": aniso_2d},
        "pore_boundaries": {"top": "open", "bottom": "sealed"},
        "excitation": {
            "f_center": 200e3,
            "source_fx": 0.6,
            "source_fy": 0.8,
            "source_x": 0.02,
            "excitation_width": 0.008,
        },
        "sensors": {
            "observable": "displacement",
            "n_sensors": 2,
            "sensor_offset": 0.005,
            "sensor_pitch": 0.008,
            "sensor_y": 0.01,
            "sample_rate": 10e6,
        },
        "postprocess": {"run_postprocess": False},
    }
    m2 = build_problem(cfg_2d)
    u_mf = solve_matrix_free(m2, device="cpu", quiet=True).histories["sensor_data_x"]
    u_csr = solve_explicit_csr(m2, device="cpu", quiet=True).histories["sensor_data_x"]
    u_im = solve_implicit(m2, quiet=True).histories["sensor_data_x"]
    assert float(np.linalg.norm(u_mf - u_csr) / np.linalg.norm(u_mf)) < 1e-13
    assert float(np.linalg.norm(u_mf - u_im) / np.linalg.norm(u_mf)) < 2e-2

    # 4. 3D Bond-rotated aniso frame + aniso pores + aniso Biot-Willis + JCA thermal + 3D MPI (2x2)
    aniso_3d = {
        "name": "foam3d",
        "material_model": "poroelastic",
        "thickness": 0.02,
        "C": [
            3.0e5,
            0.8e5,
            0.8e5,
            0.0,
            0.0,
            0.0,
            2.0e5,
            0.7e5,
            0.0,
            0.0,
            0.0,
            2.2e5,
            0.0,
            0.0,
            0.0,
            0.6e5,
            0.0,
            0.0,
            0.7e5,
            0.0,
            0.8e5,
        ],
        "ply_angle_deg": 35.0,
        "anisotropic_biot_willis": True,
        "K_grain": 3.0e6,
        "rho_s": 800.0,
        "phi": 0.95,
        "alpha": [1.05, 1.4, 1.8],
        "Rf": [4000.0, 9000.0, 12000.0],
        "Lv": [1.5e-4, 1.0e-4, 8.0e-5],
        "Lt": 2.0e-4,
        "rho_f": 1.21,
        "eta": 1.84e-5,
        "gamma": 1.4,
        "P0": 1.01325e5,
        "Pr": 0.71,
        "jkd_poles": 3,
        "jkd_thermal_poles": 3,
    }
    cfg_3d: dict[str, Any] = {
        "solver": {
            "type": "explicit",
            "CFL": 0.5,
            "dt": 5.0e-7,
            "device": "cpu",
            "duration": 1.0e-5,
        },
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.03,
            "absorb_length": 0.0,
            "sensing_width": 0.03,
            "absorb_width": 0.0,
        },
        "solid_boundaries": {
            "left": "periodic",
            "right": "periodic",
            "back": "periodic",
            "front": "periodic",
        },
        "pore_boundaries": {
            "left": "periodic",
            "right": "periodic",
            "back": "periodic",
            "front": "periodic",
            "top": "open",
            "bottom": "sealed",
        },
        "mesh": {"nx": 4, "nz": 4, "ny_per_region": [2], "degree": 2},
        "structure": {"mode": "1_layer", "single_layer": aniso_3d},
        "excitation": {
            "f_center": 15e3,
            "source_fx": 0.5,
            "source_fy": 0.7,
            "source_fz": 0.5,
            "source_x": 0.015,
            "source_z": 0.015,
            "excitation_width": 0.005,
        },
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.004,
            "sensor_pitch": 0.006,
            "sensor_y": 0.01,
            "sensor_z": 0.015,
            "sample_rate": 2e6,
        },
        "postprocess": {"run_postprocess": False},
    }
    m3 = build_problem(cfg_3d)
    p3_mf = solve_matrix_free(m3, device="cpu", quiet=True).histories["sensor_data_pressure"]
    p3_csr = solve_explicit_csr(m3, device="cpu", quiet=True).histories["sensor_data_pressure"]
    p3_mpi = run_local_mpi_3d(cfg_3d, mpi_grid=(2, 2), device="cpu", quiet=True).histories[
        "sensor_data_pressure"
    ]
    p3_im = solve_implicit(m3, quiet=True).histories["sensor_data_pressure"]
    assert float(np.linalg.norm(p3_mf - p3_csr) / np.linalg.norm(p3_mf)) < 1e-13
    assert float(np.linalg.norm(p3_mf - p3_mpi) / np.linalg.norm(p3_mf)) < 1e-13
    assert float(np.linalg.norm(p3_mf - p3_im) / np.linalg.norm(p3_mf)) < 2e-2


@pytest.mark.ci
@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_poroelastic_autograd_lame_voigt_jca_aniso_unstructured() -> None:
    """Full Lame/Voigt, JCA thermal, anisotropic pores/BW, and per-region unstructured autograd FD."""
    import torch

    # 1. 2D structured JCA gas-saturated melamine + elastic backing: Lame, Voigt, JCA FD
    cfg_jca: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1.0e-5},
        "geometry": {"dimension": 2, "sensing_length": 0.04, "absorb_length": 0.005},
        "mesh": {"nx": 6, "ny_per_region": [3, 2], "degree": 2},
        "structure": {
            "mode": "N_layers",
            "layers": [
                _melamine_jca_region("foam", thickness=0.02),
                {
                    "name": "backing",
                    "material_model": "isotropic",
                    "thickness": 0.01,
                    "E": 2.0e6,
                    "nu": 0.30,
                    "rho": 1200.0,
                },
            ],
        },
        "pore_boundaries": {"top": "open", "bottom": "sealed"},
        "excitation": {
            "f_center": 15e3,
            "source_fx": 0.5,
            "source_fy": 1.0,
            "source_x": 0.02,
            "excitation_width": 0.010,
        },
        "sensors": {
            "observable": "pressure",
            "region": "foam",
            "n_sensors": 2,
            "sensor_offset": 0.005,
            "sensor_pitch": 0.008,
            "sensor_y": 0.01,
        },
        "postprocess": {"run_postprocess": False},
    }
    sj = DifferentiableWaveSolver(
        build_problem(cfg_jca), device="cpu", n_steps=30, sample_every=2, checkpoint_every=10
    )
    tdt, tdev = sj._poro.t_dtype, sj._poro.t_device
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(sj.forward(lame_scale=x) ** 2),
        torch.tensor([[1.05, 0.95], [0.97, 1.04]], dtype=tdt, device=tdev),
        eps=1e-5,
    )
    lam0, mu0 = sj._poro._sreg_lam0, sj._poro._sreg_mu0
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(sj.forward(lame_params=x) ** 2),
        torch.stack([lam0 * 1.02, mu0 * 0.98], dim=-1),
        eps=1e-5,
    )
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(sj.forward(fluid_bulk_scale=x) ** 2),
        torch.tensor([1.05], dtype=tdt, device=tdev),
        eps=1e-5,
    )
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(sj._poro.forward(porosity_scale=x) ** 2),
        torch.tensor([0.97], dtype=tdt, device=tdev),
        eps=1e-5,
    )

    # 2. 2D structured anisotropic pores + aniso Biot-Willis: Voigt/porosity/grain/tortuosity FD & lame rejection
    cfg_an: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1.0e-5},
        "geometry": {"dimension": 2, "sensing_length": 0.04, "absorb_length": 0.005},
        "mesh": {"nx": 6, "ny_per_region": [4], "degree": 2},
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "bone_aniso",
                "material_model": "poroelastic",
                "thickness": 0.02,
                "C": [22.0e9, 6.0e9, 0.0, 14.0e9, 0.0, 5.0e9],
                "K_grain": 32.0e9,
                "rho_s": 1950.0,
                "phi": 0.65,
                "alpha": [1.15, 2.3],
                "k0": [5.0e-10, 8.0e-11],
                "pore_angle_deg": 30.0,
                "anisotropic_biot_willis": True,
                "Kf": 2.25e9,
                "rho_f": 1000.0,
                "eta": 1.0e-3,
                "jkd_poles": 4,
            },
        },
        "pore_boundaries": {"top": "open", "bottom": "sealed"},
        "excitation": {
            "f_center": 25e3,
            "source_fx": 0.6,
            "source_fy": 0.8,
            "source_x": 0.02,
            "excitation_width": 0.008,
        },
        "sensors": {
            "observable": "displacement",
            "n_sensors": 2,
            "sensor_offset": 0.005,
            "sensor_pitch": 0.008,
            "sensor_y": 0.01,
        },
        "postprocess": {"run_postprocess": False},
    }
    sa = DifferentiableWaveSolver(
        build_problem(cfg_an), device="cpu", n_steps=20, sample_every=2, checkpoint_every=5
    )
    with pytest.raises(ValueError, match="anisotropic"):
        sa.forward(lame_scale=torch.ones((1, 2), dtype=tdt, device=tdev))
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(sa.forward(voigt_scale=x) ** 2),
        torch.tensor([[1.04, 0.96, 1.0, 1.02, 1.0, 0.98]], dtype=tdt, device=tdev),
        eps=1e-5,
    )
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(sa._poro.forward(grain_bulk_scale=x) ** 2),
        torch.tensor([1.05], dtype=tdt, device=tdev),
        eps=1e-5,
    )
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(sa._poro.forward(tortuosity_scale=x) ** 2),
        torch.tensor([1.07], dtype=tdt, device=tdev),
        eps=1e-5,
    )

    # 3. 2D unstructured Tri7 coupled water + rotated aniso poro + aniso BW + imperfect membrane
    if HAS_GMSH:
        cfg_u: dict[str, Any] = {
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2.0e-6},
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "cylinder",
                        "material_model": "poroelastic",
                        "Kb": 4.0e9,
                        "Ns": 2.0e9,
                        "K_grain": 30.0e9,
                        "rho_s": 2100.0,
                        "phi": 0.55,
                        "alpha": [1.2, 2.0],
                        "k0": [4.0e-10, 1.0e-10],
                        "pore_angle_deg": 25.0,
                        "anisotropic_biot_willis": True,
                        "Kf": 2.25e9,
                        "rho_f": 1000.0,
                        "eta": 1.0e-3,
                        "jkd_poles": 3,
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
        su = DifferentiableWaveSolver(
            build_problem(cfg_u), device="cpu", n_steps=16, sample_every=2, checkpoint_every=5
        )
        with torch.no_grad():
            yu = su.forward().cpu().numpy()
        cfg_uref = {
            **cfg_u,
            "solver": {
                "type": "explicit",
                "CFL": 0.5,
                "dt": su.dt,
                "duration": su.n_steps * su.dt,
                "device": "cpu",
            },
            "sensors": {**cfg_u["sensors"], "sample_rate": 1.0 / (su.sample_every * su.dt)},
        }
        yu_ref = solve_explicit(build_problem(cfg_uref), quiet=True).histories[
            "sensor_data_pressure"
        ]
        assert float(np.linalg.norm(yu - yu_ref) / np.linalg.norm(yu_ref)) < 1e-13
        _assert_fd_grad(
            lambda x: 0.5 * torch.sum(su.forward(lame_scale=x) ** 2),
            torch.tensor([[1.06, 0.94]], dtype=tdt, device=tdev),
            eps=1e-5,
        )
        _assert_fd_grad(
            lambda x: 0.5 * torch.sum(su.forward(voigt_scale=x) ** 2),
            torch.tensor([[1.03, 0.97, 1.0, 1.05, 1.0, 0.96]], dtype=tdt, device=tdev),
            eps=1e-5,
        )
        _assert_fd_grad(
            lambda x: 0.5 * torch.sum(su.forward(fluid_bulk_scale=x) ** 2),
            torch.tensor([1.04, 0.95], dtype=tdt, device=tdev),
            eps=1e-5,
        )
        _assert_fd_grad(
            lambda x: 0.5 * torch.sum(su._poro.forward(porosity_scale=x) ** 2),
            torch.tensor([0.94, 1.0], dtype=tdt, device=tdev),
            eps=1e-5,
        )
        _assert_fd_grad(
            lambda x: 0.5 * torch.sum(su._poro.forward(tortuosity_scale=x) ** 2),
            torch.tensor([1.08, 1.0], dtype=tdt, device=tdev),
            eps=1e-5,
        )
        _assert_fd_grad(
            lambda x: 0.5 * torch.sum(su._poro.forward(grain_bulk_scale=x) ** 2),
            torch.tensor([1.06, 1.0], dtype=tdt, device=tdev),
            eps=1e-5,
        )


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU / CuPy not available")
def test_poroelastic_jca_aniso_and_unstructured_autograd_cuda() -> None:
    """CUDA parity (<1e-13) for 3D Bond+JCA+aniso pores+MPI(2x2) and unstructured/3D PyTorch autograd."""
    aniso_3d = {
        "name": "foam3d",
        "material_model": "poroelastic",
        "thickness": 0.02,
        "C": [
            3.0e5,
            0.8e5,
            0.8e5,
            0.0,
            0.0,
            0.0,
            2.0e5,
            0.7e5,
            0.0,
            0.0,
            0.0,
            2.2e5,
            0.0,
            0.0,
            0.0,
            0.6e5,
            0.0,
            0.0,
            0.7e5,
            0.0,
            0.8e5,
        ],
        "ply_angle_deg": 35.0,
        "anisotropic_biot_willis": True,
        "K_grain": 3.0e6,
        "rho_s": 800.0,
        "phi": 0.95,
        "alpha": [1.05, 1.4, 1.8],
        "Rf": [4000.0, 9000.0, 12000.0],
        "Lv": [1.5e-4, 1.0e-4, 8.0e-5],
        "Lt": 2.0e-4,
        "rho_f": 1.21,
        "eta": 1.84e-5,
        "gamma": 1.4,
        "P0": 1.01325e5,
        "Pr": 0.71,
        "jkd_poles": 3,
        "jkd_thermal_poles": 3,
    }
    cfg_3d: dict[str, Any] = {
        "solver": {
            "type": "explicit",
            "CFL": 0.5,
            "dt": 5.0e-7,
            "device": "cpu",
            "duration": 1.0e-5,
        },
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.03,
            "absorb_length": 0.0,
            "sensing_width": 0.03,
            "absorb_width": 0.0,
        },
        "solid_boundaries": {
            "left": "periodic",
            "right": "periodic",
            "back": "periodic",
            "front": "periodic",
        },
        "pore_boundaries": {
            "left": "periodic",
            "right": "periodic",
            "back": "periodic",
            "front": "periodic",
            "top": "open",
            "bottom": "sealed",
        },
        "mesh": {"nx": 4, "nz": 4, "ny_per_region": [2], "degree": 2},
        "structure": {"mode": "1_layer", "single_layer": aniso_3d},
        "excitation": {
            "f_center": 15e3,
            "source_fx": 0.5,
            "source_fy": 0.7,
            "source_fz": 0.5,
            "source_x": 0.015,
            "source_z": 0.015,
            "excitation_width": 0.005,
        },
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.004,
            "sensor_pitch": 0.006,
            "sensor_y": 0.01,
            "sensor_z": 0.015,
            "sample_rate": 2e6,
        },
        "postprocess": {"run_postprocess": False},
    }
    m3 = build_problem(cfg_3d)
    p3_cpu = solve_matrix_free(m3, device="cpu", quiet=True).histories["sensor_data_pressure"]
    p3_gpu = solve_matrix_free(m3, device="cuda", quiet=True).histories["sensor_data_pressure"]
    p3_mpi_gpu = run_local_mpi_3d(cfg_3d, mpi_grid=(2, 2), device="cuda", quiet=True).histories[
        "sensor_data_pressure"
    ]
    assert float(np.linalg.norm(p3_gpu - p3_cpu) / np.linalg.norm(p3_cpu)) < 1e-13
    assert float(np.linalg.norm(p3_mpi_gpu - p3_cpu) / np.linalg.norm(p3_cpu)) < 1e-13

    if HAS_TORCH:
        import torch

        s3g = DifferentiableWaveSolver(
            m3, device="cuda", n_steps=12, sample_every=2, checkpoint_every=4
        )
        with torch.no_grad():
            y3_g = s3g.forward().cpu().numpy()
        cfg_3ref = {
            **cfg_3d,
            "solver": {
                "type": "explicit",
                "CFL": 0.5,
                "dt": s3g.dt,
                "duration": s3g.n_steps * s3g.dt,
                "device": "cpu",
            },
            "sensors": {**cfg_3d["sensors"], "sample_rate": 1.0 / (s3g.sample_every * s3g.dt)},
        }
        y3_ref = solve_explicit(build_problem(cfg_3ref), quiet=True).histories[
            "sensor_data_pressure"
        ]
        assert float(np.linalg.norm(y3_g - y3_ref) / np.linalg.norm(y3_ref)) < 1e-13
        tdt, tdev = s3g._poro.t_dtype, s3g._poro.t_device
        _assert_fd_grad(
            lambda x: 0.5 * torch.sum(s3g.forward(fluid_bulk_scale=x) ** 2),
            torch.tensor([1.04], dtype=tdt, device=tdev),
            eps=1e-5,
        )
        _assert_fd_grad(
            lambda x: 0.5 * torch.sum(s3g._poro.forward(porosity_scale=x) ** 2),
            torch.tensor([0.96], dtype=tdt, device=tdev),
            eps=1e-5,
        )

        if HAS_GMSH:
            cfg_u: dict[str, Any] = {
                "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2.0e-6},
                "structure": {
                    "mode": "custom_mesh",
                    "regions": [
                        {
                            "name": "cylinder",
                            "material_model": "poroelastic",
                            "Kb": 4.0e9,
                            "Ns": 2.0e9,
                            "K_grain": 30.0e9,
                            "rho_s": 2100.0,
                            "phi": 0.55,
                            "alpha": [1.2, 2.0],
                            "k0": [4.0e-10, 1.0e-10],
                            "pore_angle_deg": 25.0,
                            "anisotropic_biot_willis": True,
                            "Kf": 2.25e9,
                            "rho_f": 1000.0,
                            "eta": 1.0e-3,
                            "jkd_poles": 3,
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
                build_problem(cfg_u), device="cuda", n_steps=16, sample_every=2, checkpoint_every=5
            )
            tdt_u, tdev_u = sug._poro.t_dtype, sug._poro.t_device
            _assert_fd_grad(
                lambda x: 0.5 * torch.sum(sug.forward(voigt_scale=x) ** 2),
                torch.tensor([[1.03, 0.97, 1.0, 1.05, 1.0, 0.96]], dtype=tdt_u, device=tdev_u),
                eps=1e-5,
            )
            _assert_fd_grad(
                lambda x: 0.5 * torch.sum(sug._poro.forward(porosity_scale=x) ** 2),
                torch.tensor([0.94, 1.0], dtype=tdt_u, device=tdev_u),
                eps=1e-5,
            )
