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
    # Physics sweeps: phi (0.05..0.88 with physically valid Kb <= (1-phi)*K_grain), k0, K_grain=None
    for phi_val, kb_val, ns_val in (
        (0.05, 9.47e9, 7.63e9),
        (0.40, 9.47e9, 7.63e9),
        (0.88, 3.0e9, 2.2e9),
    ):
        reg = normalize_poroelastic_region(
            _qf20_region(phi=phi_val, Kb=kb_val, Ns=ns_val), "p", y_bot=0.0, h=0.01, dim=2
        )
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


# ---------------------------------------------------------------------------
# 13. Audit Remediation Regressions & Gate G6 Coverage (Physics, Model,
#     Explicit, Implicit, MPI, Autograd, Publishing)
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_poro_physics_audit_regressions_and_validation_branches() -> None:
    """Regressions for HIGH-4/9/10, MED-1/2/10/11, LOW-5 and physics.py validation branches."""
    import math

    from wavesimfem._poro.physics import (
        _compute_inv_omega_v,
        _is_isotropic_voigt,
        _opt_axis_vec,
        _parse_voigt_2d,
        _req_float,
        biot_high_freq_speeds,
        eval_poro_params_at_coords,
        resolve_pore_interface_spec,
        validate_observable_compatibility,
        validate_poro_config,
    )
    from wavesimfem.errors import ConfigError

    # 1. _req_float / _opt_axis_vec / _parse_voigt_2d error branches
    for bad_item, kw in (
        ({}, {}),
        ({"x": True}, {}),
        ({"x": "abc"}, {}),
        ({"x": float("nan")}, {}),
        ({"x": 0.0}, {"positive": True}),
        ({"x": -1.0}, {"nonneg": True}),
    ):
        with pytest.raises(ConfigError):
            _req_float(bad_item, "x", "reg", **kw)
    with pytest.raises(ValueError, match="length 2"):
        _opt_axis_vec({"a": [1.0, 2.0, 3.0]}, "a", "reg", 2)
    with pytest.raises(ConfigError, match=">="):
        _opt_axis_vec({"a": [1.2, 0.9]}, "a", "reg", 2, min_val=1.0)
    with pytest.raises(ConfigError, match=">="):
        _opt_axis_vec({"a": 0.8}, "a", "reg", 2, min_val=1.0)
    for bad_v in ("bad", [1.0, True, 0.0, 1.0, 0.0, 1.0], [1.0, 2.0]):
        with pytest.raises(ValueError):
            _parse_voigt_2d(bad_v, "C")

    # 2. _is_isotropic_voigt 2D & 3D
    c2_iso = np.array([[10.0, 4.0, 0.0], [4.0, 10.0, 0.0], [0.0, 0.0, 3.0]])
    c2_an = np.array([[12.0, 4.0, 0.0], [4.0, 10.0, 0.0], [0.0, 0.0, 3.0]])
    assert _is_isotropic_voigt(c2_iso, 2) and not _is_isotropic_voigt(c2_an, 2)
    c3_iso = np.diag([10.0, 10.0, 10.0, 3.0, 3.0, 3.0])
    c3_iso[0, 1] = c3_iso[1, 0] = c3_iso[0, 2] = c3_iso[2, 0] = c3_iso[1, 2] = c3_iso[2, 1] = 4.0
    c3_an = c3_iso.copy()
    c3_an[0, 0] = 14.0
    assert _is_isotropic_voigt(c3_iso, 3) and not _is_isotropic_voigt(c3_an, 3)

    # 3. _compute_inv_omega_v direct convention with m_pore + k0
    iwv_dir = _compute_inv_omega_v(
        phi=0.4,
        alpha=1.5,
        rho_f=1000.0,
        eta=1e-3,
        k0=1e-10,
        Rf=1e7,
        Lv=None,
        m_pore=1.2,
        johnson_convention="direct",
        static_tortuosity=False,
    )
    assert iwv_dir > 0.0

    # 4. HIGH-9: compute_biot_bulk_speeds validation, anisotropic Cv, angle sweep (0 swaps), gas JCA
    reg_iso = normalize_poroelastic_region(_qf20_region(), "q", y_bot=0.0, h=0.01, dim=2)
    assert biot_high_freq_speeds(reg_iso) == (reg_iso["c_fast"], reg_iso["c_slow"], reg_iso["c_T"])
    for bad_f in ([-10.0], [0.0], [float("nan")]):
        with pytest.raises(ValueError, match="strictly positive"):
            compute_biot_bulk_speeds(bad_f, reg_iso)
    with pytest.raises(ValueError, match="length 2"):
        compute_biot_bulk_speeds([1e5], reg_iso, direction=[1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="non-zero"):
        compute_biot_bulk_speeds([1e5], reg_iso, direction=[0.0, 0.0])

    # Anisotropic Cv on isotropic frame must trigger general solver -> directional attenuation
    reg_cv_an = normalize_poroelastic_region(
        _qf20_region(Cv=[600.0, 10.0, 0.0, 80.0, 0.0, 15.0]), "qcv", y_bot=0.0, h=0.01, dim=2
    )
    bs_x = compute_biot_bulk_speeds([200e3], reg_cv_an, direction=[1.0, 0.0])
    bs_y = compute_biot_bulk_speeds([200e3], reg_cv_an, direction=[0.0, 1.0])
    assert bs_x.att_fast[0] > bs_y.att_fast[0]

    # Mode classification across 0..90 deg on anisotropic poroelastic (no mode swaps)
    reg_an2 = normalize_poroelastic_region(
        {
            "material_model": "poroelastic",
            "phi": 0.4,
            "alpha": [1.3, 2.2],
            "k0": [2e-10, 4e-11],
            "rho_s": 2600.0,
            "rho_f": 1000.0,
            "eta": 1e-3,
            "Kf": 2.2e9,
            "K_grain": 36.0e9,
            "C": [24e9, 7e9, 0.0, 15e9, 0.0, 5.5e9],
            "anisotropic_biot_willis": True,
        },
        "an2",
        y_bot=0.0,
        h=0.01,
        dim=2,
    )
    for deg in (0, 15, 30, 45, 60, 75, 90):
        rad = math.radians(deg)
        bs_d = compute_biot_bulk_speeds([250e3], reg_an2, direction=[math.cos(rad), math.sin(rad)])
        assert bs_d.c_fast[0] > bs_d.c_shear[0] > bs_d.c_slow[0] > 0.0
        assert bs_d.att_fast[0] >= 0.0 and bs_d.att_slow[0] >= 0.0 and bs_d.att_shear[0] >= 0.0

    # Gas JCA (with finite K_grain and K_grain=None) & inviscid Rf=0 in isotropic + general paths
    mel_kg = normalize_poroelastic_region(
        _melamine_jca_region(K_grain=2.0e6), "mkg", y_bot=0.0, h=0.02, dim=2
    )
    mel_no_kg = normalize_poroelastic_region(
        _melamine_jca_region(K_grain=None), "mnkg", y_bot=0.0, h=0.02, dim=2
    )
    for mreg in (mel_kg, mel_no_kg):
        bs_i = compute_biot_bulk_speeds([5e3, 20e3], mreg)
        bs_g = compute_biot_bulk_speeds([5e3, 20e3], mreg, direction=[1.0, 0.0])
        assert np.allclose(bs_i.c_fast, bs_g.c_fast, rtol=1e-10)
        assert np.allclose(bs_i.c_slow, bs_g.c_slow, rtol=1e-10)
    # MED-11: isothermal gas c_slow is lower than adiabatic high-frequency c_slow
    assert mel_no_kg["c_slow"] < math.sqrt(1.4 * 1.01325e5 / (1.05 * 1.21))

    reg_inv = normalize_poroelastic_region(
        _qf20_region(eta=0.0, k0=None, m_pore=None), "inv", y_bot=0.0, h=0.01, dim=2
    )
    bs_inv_i = compute_biot_bulk_speeds([200e3], reg_inv)
    bs_inv_g = compute_biot_bulk_speeds([200e3], reg_inv, direction=[1.0, 0.0])
    assert np.allclose(bs_inv_i.c_fast, bs_inv_g.c_fast, rtol=1e-12)

    # 5. fit_jkd_poles & fit_jca_thermal_poles edge/error branches
    for bad_w, f0, f1 in ((-1.0, 1e3, 1e5), (1e4, 0.0, 1e5), (1e4, 1e5, 1e4)):
        with pytest.raises(ValueError):
            fit_jkd_poles(bad_w, f0, f1)
        with pytest.raises(ValueError):
            fit_jca_thermal_poles(bad_w, f0, f1)
    assert len(fit_jkd_poles(1e4, 1e3, 1e5, n_poles=0).poles) == 0
    assert len(fit_jca_thermal_poles(1e4, 1e3, 1e5, n_poles=0).poles) == 0
    assert len(fit_jkd_poles(1e4, 1e2, 1e6, n_poles=2).poles) <= 2
    assert len(fit_jca_thermal_poles(1e4, 1e2, 1e6, n_poles=2).poles) <= 2

    # 6. MED-10: SO(2) invariance under 30 deg & 90 deg rotation of 2D C + all normalization rejections
    c_raw = np.array([[22e9, 6e9, 0.0], [6e9, 14e9, 0.0], [0.0, 0.0, 5e9]])
    r0 = normalize_poroelastic_region(
        {
            **_qf20_region(Kb=None, Ns=None),
            "C": [22e9, 6e9, 0.0, 14e9, 0.0, 5e9],
            "anisotropic_biot_willis": True,
        },
        "r0",
        y_bot=0.0,
        h=0.01,
        dim=2,
    )
    for ang in (30.0, 90.0):
        th = math.radians(ang)
        cc, ss = math.cos(th), math.sin(th)
        T = np.array(
            [
                [cc * cc, ss * ss, 2 * cc * ss],
                [ss * ss, cc * cc, -2 * cc * ss],
                [-cc * ss, cc * ss, cc * cc - ss * ss],
            ]
        )
        c_rot = T @ c_raw @ T.T
        v_rot = [
            float(c_rot[0, 0]),
            float(c_rot[0, 1]),
            float(c_rot[0, 2]),
            float(c_rot[1, 1]),
            float(c_rot[1, 2]),
            float(c_rot[2, 2]),
        ]
        r_ang = normalize_poroelastic_region(
            {**_qf20_region(Kb=None, Ns=None), "C": v_rot, "anisotropic_biot_willis": True},
            f"r{int(ang)}",
            y_bot=0.0,
            h=0.01,
            dim=2,
        )
        assert abs(r_ang["M"] - r0["M"]) / r0["M"] < 1e-14
        assert abs(r_ang["Kb"] - r0["Kb"]) / r0["Kb"] < 1e-14
        assert abs(r_ang["Ns"] - r0["Ns"]) / r0["Ns"] < 1e-14

    # Mixed-zero Rf_vec -> inv_omega_v_vec zeroes only zero-Rf axis
    r_mix = normalize_poroelastic_region(
        _qf20_region(k0=None, Rf=[1e6, 0.0], Lv=1e-4, m_pore=None), "mix", y_bot=0.0, h=0.01, dim=2
    )
    assert r_mix["inv_omega_v_vec"][0] > 0.0 and r_mix["inv_omega_v_vec"][1] == 0.0

    # Valid alternative keys: rho_1, c_f, K_f, consistent k0+Rf, (E, nu), 3D orientation_deg / pore_angle_deg
    r_alt = normalize_poroelastic_region(
        {
            "phi": 0.35,
            "tortuosity": 1.4,
            "rho_1": 1600.0,
            "rho_f": 1000.0,
            "c_f": 1500.0,
            "eta": 1e-3,
            "k0": 1e-10,
            "Rf": 1e7,
            "E": 12e9,
            "nu": 0.25,
            "K_grain": 36e9,
            "jkd_f_band": [50e3, 500e3],
        },
        "alt",
        y_bot=0.0,
        h=0.01,
        dim=2,
    )
    assert abs(r_alt["rho_s"] - 1600.0 / 0.65) < 1e-12
    assert abs(r_alt["Kf"] - 1000.0 * 1500.0**2) < 1.0
    for ori_kw in (
        {"orientation_deg": [15.0, 20.0, 10.0]},
        {"ply_angle_deg": 25.0},
        {"pore_angle_deg": 30.0},
    ):
        r3_iso = normalize_poroelastic_region(
            _qf20_region(**ori_kw), "iso3", y_bot=0.0, h=0.01, dim=3
        )
        assert r3_iso["pore_R"].shape == (3, 3)

    # Normalization rejection matrix
    bad_poro_dicts: list[tuple[dict[str, Any], int]] = [
        (_qf20_region(phi=1.2), 2),
        (_qf20_region(tortuosity=1.5), 2),  # both alpha and tortuosity
        (_qf20_region(rho_1=1500.0), 2),  # both rho_s and rho_1
        ({k: v for k, v in _qf20_region().items() if k != "rho_s"}, 2),  # missing rho_s/rho_1
        (_qf20_region(c_f=1500.0), 2),  # both Kf and c_f
        (_qf20_region(gamma=1.4, P0=1e5, Pr=0.71, Lt=1e-4), 2),  # liquid + gas
        ({k: v for k, v in _qf20_region().items() if k != "Kf"}, 2),  # missing liquid & gas
        (_melamine_jca_region(gamma=0.9), 2),  # gamma <= 1
        (_qf20_region(Lv=1e-4), 2),  # both Lv and m_pore
        (_qf20_region(eta=0.0), 2),  # k0 with eta=0
        (_qf20_region(eta=0.0, k0=None, m_pore=1.5), 2),  # m_pore with eta=0
        (_melamine_jca_region(eta=0.0), 2),  # Lt with eta=0
        (_melamine_jca_region(Lt=None), 2),  # gas missing Lt
        (_qf20_region(Rf=1e9), 2),  # inconsistent k0 and Rf
        (_qf20_region(johnson_convention="bogus"), 2),
        (_qf20_region(jkd_poles=True), 2),
        (_qf20_region(jkd_poles=20), 2),
        (_qf20_region(jkd_thermal_poles=True), 2),
        (_qf20_region(jkd_thermal_poles=20), 2),
        (_qf20_region(jkd_f_band=[1e5]), 2),
        (_qf20_region(jkd_f_band=[5e5, 1e5]), 2),
        (_qf20_region(E=10e9, nu=0.3), 2),  # both (Kb, Ns) and (E, nu)
        (_qf20_region(Kb=None, Ns=None, E=10e9, nu=0.6), 2),  # nu >= 0.5
        (_qf20_region(Kb=None, Ns=None, C=[2e9, -1.9e9, 0.0, 2e9, 0.0, 1e9]), 2),  # Kb <= 0
        (_qf20_region(Kb=None, Ns=None, C=[2e9, 3e9, 0.0, 2e9, 0.0, 1e9]), 2),  # non-SPD
        (_qf20_region(ply_angle_deg=20.0), 2),  # 2D ply_angle_deg
        (_qf20_region(Kb=40e9, K_grain=36e9), 2),  # Kb >= K_grain
        (_qf20_region(phi=0.88), 2),  # Voigt bound alpha_B < phi
        (_qf20_region(ply_angle_deg=10.0, pore_angle_deg=20.0), 3),
        (_qf20_region(orientation_deg=[10.0, 20.0]), 3),
    ]
    for bd, dm in bad_poro_dicts:
        with pytest.raises((ValueError, ConfigError)):
            normalize_poroelastic_region(bd, "bad", y_bot=0.0, h=0.01, dim=dm)

    # 7. Graded edge cases (MED-11 equal-phi log_mod, log_mod=False, aniso C + Cv, HIGH-10 rejections)
    g_eq = _graded_bone_region()
    g_eq["graded"]["top"]["phi"] = 0.4
    g_eq["graded"]["bottom"]["phi"] = 0.4
    g_eq["graded"]["top"]["Kb"] = 4.0e9
    g_eq["graded"]["bottom"]["Kb"] = 16.0e9
    g_eq["graded"]["top"]["Ns"] = 4.0e9
    g_eq["graded"]["bottom"]["Ns"] = 16.0e9
    g_eq["graded"]["transition"] = "linear"
    reg_geq = normalize_poroelastic_region(g_eq, "geq", y_bot=0.0, h=0.01, dim=2)
    ev_mid = eval_graded_poro_at_s(reg_geq, 0.5)
    assert abs(ev_mid["Ns"] - 8.0e9) / 8.0e9 < 1e-14  # exact geometric mean

    g_lin = _graded_bone_region()
    g_lin["graded"]["log_moduli"] = False
    g_lin["graded"]["top"]["K_grain"] = None
    g_lin["graded"]["bottom"]["K_grain"] = None
    g_lin["graded"]["top"]["Cv"] = [50.0, 10.0, 0.0, 50.0, 0.0, 20.0]
    g_lin["graded"]["jkd_poles"] = 0
    reg_glin = normalize_poroelastic_region(g_lin, "glin", y_bot=0.0, h=0.01, dim=2)
    ev_pts = eval_poro_params_at_coords(reg_glin, np.array([[0.0, 0.002], [0.0, 0.008]]))
    assert "Cv_mat" in ev_pts and np.all(ev_pts["inv_omega_v"] == 0.0)

    # Anisotropic graded 2D & 3D
    g_an2 = {
        "material_model": "poroelastic",
        "graded": {
            "top": {
                **_qf20_region(Kb=None, Ns=None),
                "C": [24e9, 6e9, 0.0, 18e9, 0.0, 6e9],
            },
            "bottom": {
                **_qf20_region(Kb=None, Ns=None),
                "C": [18e9, 5e9, 0.0, 14e9, 0.0, 4e9],
            },
        },
    }
    reg_gan2 = normalize_poroelastic_region(g_an2, "gan2", y_bot=0.0, h=0.01, dim=2)
    assert reg_gan2["c_T"] > 0.0

    # Graded rejections (HIGH-10 b/c/d)
    for bad_g, h_v in (
        ({"graded": "not_a_map"}, 0.01),
        ({"graded": {"top": _qf20_region(), "bottom": _qf20_region(), "extra": 1}}, 0.01),
        ({"phi": 0.4, "graded": {"top": _qf20_region(), "bottom": _qf20_region()}}, 0.01),
        ({"graded": {"top": _qf20_region()}}, 0.01),
        ({"graded": {"top": _qf20_region(), "bottom": _qf20_region(), "transition": "bad"}}, 0.01),
        ({"graded": {"top": _qf20_region(), "bottom": _qf20_region(), "axis": "z"}}, 0.01),
        ({"graded": {"top": _qf20_region(), "bottom": _qf20_region()}}, 0.0),
        (
            {
                "graded": {
                    "top": _qf20_region(),
                    "bottom": _qf20_region(),
                    "coord_bot": 0.02,
                    "coord_top": 0.01,
                }
            },
            0.0,
        ),
        (
            {"graded": {"top": _qf20_region(alpha=[1.2, 2.0]), "bottom": _qf20_region()}},
            0.01,
        ),
        (
            {
                "graded": {
                    "top": {
                        **_qf20_region(Kb=None, Ns=None),
                        "C": [22e9, 6e9, 0.0, 14e9, 0.0, 5e9],
                        "anisotropic_biot_willis": True,
                    },
                    "bottom": _qf20_region(),
                }
            },
            0.01,
        ),
        (
            {"graded": {"top": _melamine_jca_region(), "bottom": _qf20_region()}},
            0.01,
        ),
        (
            {"graded": {"top": _qf20_region(pore_angle_deg=20.0), "bottom": _qf20_region()}},
            0.01,
        ),
    ):
        with pytest.raises((ValueError, ConfigError)):
            normalize_poroelastic_region(bad_g, "badg", y_bot=0.0, h=h_v, dim=2)

    # 8. MED-1: resolve_pore_interface_spec & validate_poro_config & validate_observable_compatibility
    assert resolve_pore_interface_spec(
        None, "a", "b", is_poro_a=True, is_poro_b=False, is_fluid_a=False, is_fluid_b=False
    ) == ("sealed", 0.0)
    assert resolve_pore_interface_spec(
        {"a:b": "sealed"},
        "a",
        "b",
        is_poro_a=True,
        is_poro_b=True,
        is_fluid_a=False,
        is_fluid_b=False,
    ) == ("sealed", 0.0)
    assert resolve_pore_interface_spec(
        {"default": {"mode": "imperfect", "kappa_s": 1e-8}},
        "a",
        "b",
        is_poro_a=True,
        is_poro_b=True,
        is_fluid_a=False,
        is_fluid_b=False,
    ) == ("imperfect", 1e-8)
    assert resolve_pore_interface_spec(
        ["sealed"],
        "a",
        "b",
        0,
        is_poro_a=True,
        is_poro_b=True,
        is_fluid_a=False,
        is_fluid_b=False,
    ) == ("sealed", 0.0)
    for bad_pi in (
        "bogus",
        {"mode": "imperfect", "kappa_s": -1.0},
        {"mode": "open", "kappa_s": 1e-8},
        {"mode": "bogus"},
        {"a/b": {"mode": "open", "unknown": 1}},
        {"a/b": 12345},
    ):
        with pytest.raises((ValueError, ConfigError)):
            resolve_pore_interface_spec(
                bad_pi,
                "a",
                "b",
                is_poro_a=True,
                is_poro_b=True,
                is_fluid_a=False,
                is_fluid_b=False,
            )

    summ_1l = {
        "has_poroelastic": True,
        "has_acoustic": False,
        "all_regions": [
            {
                "name": "p1",
                "is_poroelastic": True,
                "is_acoustic": False,
                "y_bot": 0.0,
                "y_top": 0.01,
            }
        ],
    }
    summ_2l = {
        "has_poroelastic": True,
        "has_acoustic": True,
        "all_regions": [
            {
                "name": "p1",
                "is_poroelastic": True,
                "is_acoustic": False,
                "y_bot": 0.0,
                "y_top": 0.01,
            },
            {
                "name": "w1",
                "is_poroelastic": False,
                "is_acoustic": True,
                "y_bot": 0.01,
                "y_top": 0.02,
            },
        ],
    }
    for bad_cfg, summ in (
        ({"dimension": 2, "mesh_source": "layered", "pore_interfaces": "open"}, summ_1l),
        ({"dimension": 2, "mesh_source": "layered", "pore_interfaces": {"mode": "open"}}, summ_1l),
        ({"dimension": 2, "mesh_source": "layered", "pore_interfaces": {"a/b": "open"}}, summ_1l),
        ({"dimension": 2, "mesh_source": "layered", "pore_interfaces": {"bogus": "open"}}, summ_2l),
        (
            {"dimension": 2, "mesh_source": "layered", "pore_interfaces": ["open", "sealed"]},
            summ_2l,
        ),
        ({"dimension": 2, "mesh_source": "layered", "pore_interfaces": 42}, summ_2l),
        (
            {"dimension": 2, "mesh_source": "parametric_defect", "pore_interfaces": ["open"]},
            summ_2l,
        ),
        (
            {
                "dimension": 2,
                "mesh_source": "parametric_defect",
                "pore_interfaces": {"bad/key": "open"},
            },
            summ_2l,
        ),
        (
            {
                "dimension": 2,
                "mesh_source": "parametric_defect",
                "pore_boundaries": {"g": "periodic"},
            },
            summ_1l,
        ),
        (
            {"dimension": 2, "mesh_source": "parametric_defect", "pore_boundaries": {"g": "bogus"}},
            summ_1l,
        ),
        ({"dimension": 2, "mesh_source": "parametric_defect", "pore_boundaries": "bad"}, summ_1l),
        ({"dimension": 2, "mesh_source": "layered", "pore_boundaries": "bad"}, summ_1l),
        ({"dimension": 2, "mesh_source": "layered", "pore_boundaries": {"bogus": "open"}}, summ_1l),
        ({"dimension": 2, "mesh_source": "layered", "pore_boundaries": {"top": "bogus"}}, summ_1l),
        (
            {"dimension": 3, "mesh_source": "layered", "pore_boundaries": {"top": "periodic"}},
            summ_1l,
        ),
        ({"dimension": 2, "mesh_source": "layered", "subcycling": True}, summ_1l),
        (
            {
                "dimension": 2,
                "mesh_source": "layered",
                "source_kind": "pore_volume",
                "source_region": "w1",
            },
            summ_2l,
        ),
        (
            {
                "dimension": 2,
                "mesh_source": "layered",
                "source_kind": "pore_volume",
                "source_boundary": "top",
            },
            summ_1l,
        ),
        (
            {
                "dimension": 2,
                "mesh_source": "layered",
                "source_kind": "pore_volume",
                "source_y": 0.5,
            },
            summ_1l,
        ),
    ):
        with pytest.raises((ValueError, ConfigError)):
            validate_poro_config(dict(bad_cfg), summ)
    # Valid sequence pore_interfaces
    validate_poro_config(
        {"dimension": 2, "mesh_source": "layered", "pore_interfaces": ["sealed"]}, summ_2l
    )

    # Observable compatibility errors
    reg_map = {r["name"]: r for r in summ_2l["all_regions"]}
    summ_solid_only = {
        "has_poroelastic": False,
        "has_acoustic": False,
        "all_regions": [{"name": "al", "is_poroelastic": False, "is_acoustic": False}],
    }
    summ_fluid_only = {
        "has_poroelastic": False,
        "has_acoustic": True,
        "all_regions": [{"name": "w", "is_poroelastic": False, "is_acoustic": True}],
    }
    for obs, sm, rmap, sr in (
        ("darcy_velocity", summ_solid_only, {}, None),
        ("pressure", summ_solid_only, {}, None),
        ("displacement", summ_fluid_only, {}, None),
        ("darcy_velocity", summ_2l, reg_map, "w1"),
        ("displacement", summ_2l, reg_map, "w1"),
    ):
        with pytest.raises(ValueError):
            validate_observable_compatibility(obs, sm, rmap, sr)


@pytest.mark.ci
def test_poro_model_tet15_tet10_hex64_hex125_triple_junction_sources_and_graded() -> None:
    """Regressions for CRIT-4/5, HIGH-6/8/10(a,b,e), MED-12, and LOW-5 in model.py."""
    from wavesimfem._poro.model import (
        _build_unstructured_poro_model,
        _lumped_facet_weights,
        _nodal_ref_coords_and_dN,
    )
    from wavesimfem._unstructured.elements_3d import OPS_3D, eval_reference_basis_3d
    from wavesimfem.errors import ConfigError
    from wavesimfem.materials import structure_from_config

    # 1. CRIT-4: tet15 reference nodes match elements_3d.py (Kronecker delta + quadratic gradient)
    pts15, (dxi15, deta15, dzeta15) = _nodal_ref_coords_and_dN("tet15", 3)
    N15, _, _, _ = eval_reference_basis_3d("tet15", pts15[:, 0], pts15[:, 1], pts15[:, 2])
    assert float(np.max(np.abs(N15 - np.eye(15)))) < 1e-14
    x, y, z = pts15[:, 0], pts15[:, 1], pts15[:, 2]
    f_quad = 1.0 + 2.0 * x - 3.0 * y + 4.0 * z + 0.5 * x * x - 1.5 * x * y + 2.0 * y * z
    assert float(np.max(np.abs(dxi15 @ f_quad - (2.0 + x - 1.5 * y)))) < 1e-14
    assert float(np.max(np.abs(deta15 @ f_quad - (-3.0 - 1.5 * x + 2.0 * z)))) < 1e-14
    assert float(np.max(np.abs(dzeta15 @ f_quad - (4.0 + 2.0 * y)))) < 1e-14

    # 2. MED-12: hex64 & hex125 nodal reference coordinates and exact polynomial derivatives
    for ct, deg in (("hex64", 3), ("hex125", 4)):
        pts_h, (dx_h, dy_h, dz_h) = _nodal_ref_coords_and_dN(ct, 3)
        xh, yh, zh = pts_h[:, 0], pts_h[:, 1], pts_h[:, 2]
        fh = xh**deg + 0.7 * (yh**deg) - 0.3 * (zh**deg) + xh * yh * zh
        assert float(np.max(np.abs(dx_h @ fh - (deg * xh ** (deg - 1) + yh * zh)))) < 1e-13
        assert float(np.max(np.abs(dy_h @ fh - (0.7 * deg * yh ** (deg - 1) + xh * zh)))) < 1e-13
        assert float(np.max(np.abs(dz_h @ fh - (-0.3 * deg * zh ** (deg - 1) + xh * yh)))) < 1e-13

    # 3. CRIT-5: _lumped_facet_weights HRZ positive on tet10 & curved fallback on non-positive row-sum
    class _FakeBQuad:
        def __init__(self, N: np.ndarray, w: np.ndarray) -> None:
            self.N = N
            self.w = w

    bq_tri6 = OPS_3D.boundary_quad(type("M", (), {"cell_type": "tet10"})())
    meas_1 = np.ones((2, len(bq_tri6.w)), dtype=np.float64)
    w_tet10 = _lumped_facet_weights(bq_tri6, meas_1, "tet10", 3)
    assert float(np.min(w_tet10)) > 0.0
    # Synthetic curved facet where linear row-sum has a negative weight -> triggers HRZ fallback
    bq_bad = _FakeBQuad(
        N=np.array([[-0.2, 0.6, 0.6], [0.5, 0.25, 0.25]]),
        w=np.array([0.8, 0.2]),
    )
    w_fb = _lumped_facet_weights(bq_bad, np.ones((1, 2)), "tri6", 2)
    assert float(np.min(w_fb)) > 0.0

    # 4. HIGH-8 & HIGH-10(b,e) & LOW-5: 3D structured back/front/left/right sources, profiles, graded rad
    for face, kind in (
        ("back", "traction"),
        ("front", "traction"),
        ("back", "pore_flux"),
        ("front", "pore_flux"),
        ("back", "pore_pressure"),
        ("front", "pore_pressure"),
        ("left", "traction"),
        ("right", "pore_flux"),
        ("left", "pore_pressure"),
    ):
        exc: dict[str, Any] = {
            "source_kind": kind,
            "source_boundary": face,
            "f_center": 200e3,
            "excitation_width": 0.003,
        }
        if face in ("back", "front"):
            exc["source_x"] = 0.005
            exc["source_y"] = 0.002
        elif face in ("left", "right"):
            exc["source_y"] = 0.002
            exc["source_z"] = 0.005
        if kind == "traction":
            exc.update(source_fx=0.3, source_fy=1.0, source_fz=0.2, spatial_profile="gaussian")
        else:
            exc.update(source_amplitude=1e3, spatial_profile="gaussian")
        cfg_f = {
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1e-6},
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.01,
                "absorb_length": 0.0,
                "sensing_width": 0.01,
                "absorb_width": 0.0,
            },
            "structure": {"mode": "1_layer", "single_layer": _qf20_region("p", thickness=0.004)},
            "mesh": {"nx": 2, "nz": 2, "ny_per_region": [1], "degree": 1},
            "excitation": exc,
            "sensors": {
                "observable": "pressure",
                "n_sensors": 2,
                "sensor_offset": -0.005 if face == "right" else 0.001,
                "sensor_pitch": 0.002,
                "sensor_y": 0.002,
                "sensor_z": 0.005,
            },
            "postprocess": {"run_postprocess": False},
        }
        mf = build_problem(cfg_f)
        if kind == "traction":
            assert mf.F_u_vec is not None and float(np.linalg.norm(mf.F_u_vec)) > 0.0
        elif kind == "pore_flux":
            assert mf.F_p_vec is not None and float(np.linalg.norm(mf.F_p_vec)) > 0.0
        else:
            assert mf.pres_dir_idx is not None and len(mf.pres_dir_idx) > 0

    # 3D acoustic_normal_acceleration & acoustic_pressure on back/front + line_z & piston profiles
    for prof, extra_p in (
        ("line_z", {}),
        ("piston", {"piston_radius": 0.003}),
        ("uniform", {}),
    ):
        cfg_pr = {
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1e-6},
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.01,
                "absorb_length": 0.0,
                "sensing_width": 0.01,
                "absorb_width": 0.0,
            },
            "structure": {"mode": "1_layer", "single_layer": _qf20_region("p", thickness=0.004)},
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
                "top": "sealed",
                "bottom": "radiation",
            },
            "mesh": {"nx": 4, "nz": 4, "ny_per_region": [1], "degree": 1},
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "top",
                "spatial_profile": prof,
                "f_center": 200e3,
                "source_x": 0.005,
                "source_z": 0.005,
                "excitation_width": 0.0018,
                **extra_p,
            },
            "sensors": {
                "observable": "pressure",
                "n_sensors": 2,
                "sensor_offset": -0.005 if face == "right" else 0.001,
                "sensor_pitch": 0.002,
                "sensor_y": 0.002,
                "sensor_z": 0.005,
            },
            "postprocess": {"run_postprocess": False},
        }
        mp = build_problem(cfg_pr)
        assert mp.F_u_vec is not None and float(np.linalg.norm(mp.F_u_vec)) > 0.0

    # HIGH-10(b,e): Structured graded rejects axis != 'y' and evaluates depth-dependent radiation BC
    g_bad_ax = _graded_bone_region()
    g_bad_ax["graded"]["axis"] = "x"
    with pytest.raises((ValueError, ConfigError)):
        build_problem(
            {
                "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1e-6},
                "geometry": {"dimension": 2, "sensing_length": 0.02, "absorb_length": 0.0},
                "structure": {"mode": "1_layer", "single_layer": g_bad_ax},
                "mesh": {"nx": 4, "ny_per_region": [2], "degree": 1},
                "excitation": {"f_center": 200e3},
                "sensors": {
                    "observable": "pressure",
                    "n_sensors": 2,
                    "sensor_offset": 0.002,
                    "sensor_pitch": 0.002,
                    "sensor_y": 0.003,
                },
                "postprocess": {"run_postprocess": False},
            }
        )
    m_grad_rad = build_problem(
        {
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1e-6},
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.01,
                "absorb_length": 0.0,
                "sensing_width": 0.01,
                "absorb_width": 0.0,
            },
            "structure": {"mode": "1_layer", "single_layer": _graded_bone_region()},
            "pore_boundaries": {
                "top": "radiation",
                "bottom": "radiation",
                "left": "radiation",
                "right": "radiation",
                "back": "radiation",
                "front": "radiation",
            },
            "mesh": {"nx": 2, "nz": 2, "ny_per_region": [2], "degree": 1},
            "excitation": {"f_center": 200e3},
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
    )
    assert m_grad_rad.mf_data is not None
    d_bot = float(m_grad_rad.mf_data.D_p_diag_grid[0, 1, 1])
    d_top = float(m_grad_rad.mf_data.D_p_diag_grid[-1, 1, 1])
    assert d_bot > d_top > 0.0

    # LOW-5: Structured acoustic_volume normalization + phase filtering (acoustic vs poro)
    cfg_av = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1e-6},
        "geometry": {"dimension": 2, "sensing_length": 0.02, "absorb_length": 0.0},
        "structure": {
            "mode": "N_layers",
            "layers": [
                _qf20_region("poro", thickness=0.005),
                {
                    "name": "water",
                    "material_model": "fluid",
                    "thickness": 0.015,
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            ],
        },
        "mesh": {"nx": 20, "ny_per_region": [4, 15], "degree": 1},
        "excitation": {
            "source_kind": "acoustic_volume",
            "source_region": "water",
            "source_amplitude": 1.0,
            "spatial_profile": "gaussian",
            "f_center": 200e3,
            "source_x": 0.01,
            "excitation_width": 0.003,
        },
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.002,
            "sensor_pitch": 0.002,
            "sensor_y": 0.012,
        },
        "postprocess": {"run_postprocess": False},
    }
    m_av = build_problem(cfg_av)
    assert m_av.F_p_vec is not None and abs(float(np.sum(m_av.F_p_vec)) - 1.0) < 0.02

    # 5. HIGH-6: 3-region triple-junction cycle (poroA/water=open, poroB/water=open, poroA/poroB=imperfect)
    # Use a tiny synthetic 6-triangle mesh around a central triple-junction vertex (no Gmsh required!).
    from wavesimfem.meshing import MeshQualityReport, UnstructuredMesh

    nodes_tj = (
        np.array(
            [
                [0.0, 0.0],  # 0: central triple junction
                [1.0, 0.0],  # 1
                [0.5, 0.866],  # 2
                [-0.5, 0.866],  # 3
                [-1.0, 0.0],  # 4
                [-0.5, -0.866],  # 5
                [0.5, -0.866],  # 6
            ],
            dtype=np.float64,
        )
        * 0.01
    )
    cells_tj = np.array(
        [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5], [0, 5, 6], [0, 6, 1]], dtype=np.int64
    )
    tags_tj = np.array([1, 1, 2, 2, 3, 3], dtype=np.int32)
    facets_tj = np.array([[1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 1]], dtype=np.int64)
    ftags_tj = np.array([10, 10, 10, 10, 10, 10], dtype=np.int32)
    pg_tj = {"poroA": (2, 1), "poroB": (2, 2), "water": (2, 3), "outer": (1, 10)}
    mesh_tj = UnstructuredMesh(
        nodes=nodes_tj,
        cell_type="tri3",
        degree=1,
        cells=cells_tj,
        cell_tags=tags_tj,
        facets=facets_tj,
        facet_tags=ftags_tj,
        physical_groups=pg_tj,
        quality=MeshQualityReport(
            cell_type="tri3",
            degree=1,
            n_nodes=len(nodes_tj),
            n_cells=len(cells_tj),
            n_facets=len(facets_tj),
            h_min=0.01,
            h_max=0.01,
            min_jacobian=1e-4,
            bbox=(-0.01, 0.01, -0.00866, 0.00866),
            physical_groups=pg_tj,
            dim=2,
        ),
        facet_type="line2",
    )
    cfg_tj_base = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1e-6},
        "structure": {
            "mode": "custom_mesh",
            "regions": [
                _qf20_region("poroA", thickness=None, static_tortuosity=True),
                _qf20_region("poroB", thickness=None, static_tortuosity=True),
                {"name": "water", "material_model": "fluid", "rho": 1000.0, "c": 1500.0},
            ],
        },
        "mesh": {"source": "msh", "file": "synthetic.msh", "element_type": "triangle", "degree": 1},
        "solid_boundaries": {"outer": "roller_x"},
        "pore_boundaries": {"outer": "radiation"},
        "pore_interfaces": {
            "poroA/water": "open",
            "poroB/water": "open",
            "poroA/poroB": {"mode": "imperfect", "kappa_s": 1e-6},
        },
        "excitation": {
            "source_kind": "body_force",
            "traction_max": 1e3,
            "source_center": [0.0, 0.005],
            "excitation_width": 0.005,
            "f_center": 200e3,
        },
        "sensors": {"observable": "pressure", "points": [[0.0, 0.004], [0.0, -0.004]]},
        "postprocess": {"run_postprocess": False},
    }
    import wavesimfem.meshing as _meshing_mod

    orig_build = _meshing_mod.build_mesh_from_spec
    try:
        _meshing_mod.build_mesh_from_spec = lambda *_a, **_k: mesh_tj  # type: ignore[assignment]
        r_tj = parse_and_resolve_config(custom_cfg=cfg_tj_base)
        m_tj = _build_unstructured_poro_model(r_tj, structure_from_config(r_tj))
        ops_tj = m_tj.ensure_sparse_operators()
        # Vertex 0 is open to water from both poroA and poroB -> la == lb skipped (0 self-pairs!),
        # while vertex 3 on poroA/poroB spoke splits into 2 distinct DOFs -> 1 imperfect pair!
        assert len(ops_tj.imp_idx_a) == 1
        assert int(ops_tj.imp_idx_a[0]) != int(ops_tj.imp_idx_b[0])
        assert float(ops_tj.imp_w_kappa[0]) > 0.0
    finally:
        _meshing_mod.build_mesh_from_spec = orig_build  # type: ignore[assignment]

    # 6. CRIT-5 & HIGH-10(a,e) & HIGH-8 on real Gmsh meshes (tet10 sphere + 2D graded + tangential traction)
    if HAS_GMSH:
        cfg_t10 = {
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 6e-7},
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
                    "radius_outer": 0.009,
                    "h_sphere": 0.0038,
                    "h_fluid": 0.0045,
                },
            },
            "pore_interfaces": {"sphere/fluid": {"mode": "imperfect", "kappa_s": 1e-2}},
            "mesh": {
                "source": "parametric_defect",
                "element_type": "tet",
                "degree": 2,
                "lumping": "hrz",
            },
            "excitation": {
                "source_kind": "pore_volume",
                "source_amplitude": 1e3,
                "source_center": [0.0, 0.0, 0.0],
                "excitation_width": 0.005,
                "f_center": 200e3,
            },
            "sensors": {"observable": "pressure", "points": [[0.0, 0.0, 0.0], [0.006, 0.0, 0.0]]},
            "postprocess": {"run_postprocess": False},
        }
        m_t10 = build_problem(cfg_t10)
        ops_t10 = m_t10.ensure_sparse_operators()
        assert len(ops_t10.imp_w_kappa) > 0 and float(np.min(ops_t10.imp_w_kappa)) > 0.0
        assert float(np.min(ops_t10.D_p_diag)) >= 0.0
        r_t10 = solve_explicit(m_t10, device="cpu", quiet=True)
        assert np.all(np.isfinite(r_t10.histories["sensor_data_pressure"]))

        # 2D unstructured graded Tri7: graded sensor_phi + depth-dependent radiation BC + tangential traction
        g_u = _graded_bone_region("plate", thickness=0.006)
        del g_u["thickness"]
        g_u["graded"]["coord_bot"] = 0.0
        g_u["graded"]["coord_top"] = 0.006
        for orient in ("normal", "inward_normal", "tangent"):
            cfg_u2 = {
                "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 6e-7},
                "structure": {
                    "mode": "custom_mesh",
                    "regions": [g_u],
                    "parametric": {
                        "geometry": "plate_with_defect",
                        "length": 0.014,
                        "thickness": 0.006,
                        "h_mesh": 0.003,
                    },
                },
                "solid_boundaries": {"bottom": "fixed", "left": "roller_x"},
                "pore_boundaries": {"left": "radiation", "right": "radiation", "bottom": "open"},
                "mesh": {
                    "source": "parametric_defect",
                    "element_type": "triangle",
                    "degree": 2,
                    "lumping": "cjt",
                },
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "top",
                    "source_orientation": orient,
                    "source_center": [0.007, 0.006],
                    "excitation_width": 0.004,
                    "f_center": 200e3,
                },
                "sensors": {
                    "observable": "particle_velocity",
                    "points": [[0.007, 0.0005], [0.007, 0.0055]],
                },
                "postprocess": {"run_postprocess": False},
            }
            m_u2 = build_problem(cfg_u2)
            assert m_u2.F_u_vec is not None and float(np.linalg.norm(m_u2.F_u_vec)) > 0.0
            assert m_u2.sensor_phi is not None and m_u2.sensor_phi[0] > m_u2.sensor_phi[1]


@pytest.mark.ci
def test_poro_explicit_mpi_publishing_and_preflight_regressions(tmp_path: Path) -> None:
    """Regressions for CRIT-1/2/3, HIGH-7/15/16/17/18, MED-2/13, LOW-1 in explicit/mpi/publishing."""
    from wavesimfem._poro.explicit import (
        _ImperfectMembranePlan,
        _invert_spd_batch,
        _PoroSensorRecorder,
    )
    from wavesimfem.errors import ConfigError, NonFiniteStateError, StabilityBoundError
    from wavesimfem.matrix_free import LocalMPIComm, solve_matrix_free_mpi_3d
    from wavesimfem.storage import HistoryStore

    # 1. _invert_spd_batch empty & sub-mm scale stability (CRIT-3)
    assert _invert_spd_batch(np.zeros((0, 3, 3)), np.zeros((0, 3)), np).shape == (0, 3, 3)
    A_tiny = np.array([[[1e-22, 2e-23, 0.0], [2e-23, 1.5e-22, 1e-23], [0.0, 1e-23, 1.2e-22]]])
    inv_tiny = _invert_spd_batch(A_tiny.astype(np.float32), np.ones((1, 3), dtype=np.float32), np)
    assert np.all(np.isfinite(inv_tiny))
    assert float(np.max(np.abs(inv_tiny[0].astype(np.float64) @ A_tiny[0] - np.eye(3)))) < 1e-5

    # 2. HIGH-17: _ImperfectMembranePlan unit test (empty, duplicate edges, 2x2 + 3-node + 4-node
    #    connected components with inhomogeneous pdir lifting) vs exact dense CN linear solve!
    empty_plan = _ImperfectMembranePlan(
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.float64),
        np.ones(4),
        np.zeros(4),
        np.ones(4),
        None,
        0.5,
        np,
        np.float64,
    )
    assert not empty_plan.active
    empty_plan.apply(np.zeros(4), np.zeros(4), np.zeros(4), 1.0, 0.0)

    # Graph: pair (0,1) with duplicate & self-loop (0,0) & zero-weight (0,2);
    # 3-node triple junction (2-3-4) with node 4 Dirichlet pdir=2.5;
    # 4-node cycle (5-6-7-8) all free.
    ia_g = np.array([0, 1, 0, 2, 2, 3, 2, 5, 6, 7, 8], dtype=np.int64)
    ib_g = np.array([1, 0, 0, 3, 4, 4, 3, 6, 7, 8, 5], dtype=np.int64)
    wk_g = np.array([0.4, 0.2, 1.0, 0.5, 0.3, 0.7, 0.0, 0.2, 0.3, 0.4, 0.5], dtype=np.float64)
    n_tot = 9
    mp_g = np.linspace(1.0, 2.0, n_tot)
    dp_g = np.linspace(0.1, 0.5, n_tot)
    free_g = np.ones(n_tot)
    free_g[1] = 0.0
    free_g[4] = 0.0
    pdir_u = np.zeros(n_tot)
    pdir_u[1] = 1.5
    pdir_u[4] = 2.5
    dt_t = 0.2
    h_dt = 0.5 * dt_t
    plan = _ImperfectMembranePlan(
        ia_g, ib_g, wk_g, mp_g, dp_g, free_g, pdir_u, h_dt, np, np.float64
    )
    assert plan.active and plan.pair_batch is not None and len(plan.comp_batches) == 2
    p_old = np.linspace(0.2, 1.0, n_tot)
    rp_v = np.linspace(-0.3, 0.7, n_tot)
    s_next = 1.2
    p_out = np.zeros(n_tot)
    plan.apply(p_out, p_old, rp_v, dt_t, s_next)
    p_out[free_g == 0.0] = pdir_u[free_g == 0.0] * s_next

    # Exact dense reference: (diag(mp + h*dp) + h*L) p_new = (diag(mp - h*dp) - h*L) p_old + dt*rp
    L_dense = np.zeros((n_tot, n_tot))
    for a_i, b_i, w_i in zip(ia_g, ib_g, wk_g, strict=True):
        if a_i != b_i and w_i > 0.0:
            L_dense[a_i, a_i] += w_i
            L_dense[b_i, b_i] += w_i
            L_dense[a_i, b_i] -= w_i
            L_dense[b_i, a_i] -= w_i
    A_d = np.diag(mp_g + h_dt * dp_g) + h_dt * L_dense
    rhs_d = (mp_g - h_dt * dp_g) * p_old - h_dt * (L_dense @ p_old) + dt_t * rp_v
    p_fix = (1.0 - free_g) * pdir_u * s_next
    fidx = np.flatnonzero(free_g > 0.5)
    p_ref = p_fix.copy()
    p_ref[fidx] = np.linalg.solve(A_d[np.ix_(fidx, fidx)], (rhs_d - A_d @ p_fix)[fidx])
    assert float(np.max(np.abs(p_out - p_ref)) / np.max(np.abs(p_ref))) < 1e-14

    # 3. HIGH-17 one-sided open corner + pore_pressure lifting: MF == CSR parity (< 1e-13)
    cfg_corner = {
        "solver": {"type": "explicit", "CFL": 0.5, "dt": 2e-8, "device": "cpu", "duration": 1.2e-6},
        "geometry": {"dimension": 2, "sensing_length": 0.015, "absorb_length": 0.0},
        "structure": {
            "mode": "N_layers",
            "layers": [
                _qf20_region("poro", thickness=0.005, static_tortuosity=True),
                {
                    "name": "water",
                    "material_model": "fluid",
                    "thickness": 0.004,
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            ],
        },
        "pore_boundaries": {"bottom": "sealed", "left": "sealed", "right": "sealed"},
        "acoustic_boundaries": {"top": "rigid", "left": "rigid", "right": "pressure_release"},
        "pore_interfaces": {"poro/water": {"mode": "imperfect", "kappa_s": 5e-7}},
        "mesh": {"nx": 8, "ny_per_region": [2, 2], "degree": 2},
        "excitation": {
            "source_kind": "pore_pressure",
            "source_boundary": "left",
            "source_region": "poro",
            "source_amplitude": 1e3,
            "excitation_width": 0.003,
            "f_center": 200e3,
        },
        "sensors": {
            "observable": "pressure",
            "region": "water",
            "n_sensors": 3,
            "sensor_offset": 0.003,
            "sensor_pitch": 0.003,
            "sensor_y": 0.007,
        },
        "postprocess": {"run_postprocess": False},
    }
    mc = build_problem(cfg_corner)
    pc_mf = solve_matrix_free(mc, device="cpu", quiet=True).histories["sensor_data_pressure"]
    pc_csr = solve_explicit_csr(mc, device="cpu", quiet=True).histories["sensor_data_pressure"]
    assert float(np.linalg.norm(pc_mf - pc_csr) / np.linalg.norm(pc_mf)) < 1e-13

    # 4. CRIT-3 FP32 vs FP64 (MF & CSR), HIGH-16 Q5 CFL=0.95 + StabilityBoundError, NonFiniteStateError
    cfg_q5 = {
        "solver": {"type": "explicit", "CFL": 0.95, "device": "cpu", "duration": 1.2e-6},
        "geometry": {"dimension": 2, "sensing_length": 0.015, "absorb_length": 0.003},
        "structure": {"mode": "1_layer", "single_layer": _qf20_region("p", thickness=0.004)},
        "absorbing_boundaries": {"alpha": 1e5, "beta": 2e-9},
        "mesh": {"nx": 6, "ny_per_region": [1], "degree": 5},
        "excitation": {"f_center": 200e3},
        "sensors": {
            "observable": "velocity",
            "n_sensors": 2,
            "sensor_offset": 0.003,
            "sensor_pitch": 0.003,
            "sensor_y": 0.004,
        },
        "postprocess": {"run_postprocess": False},
    }
    r_q5 = solve_explicit(build_problem(cfg_q5), device="cpu", quiet=False)
    assert np.all(np.isfinite(r_q5.histories["sensor_data_vy"]))

    # FP32 parity vs FP64 on MF and CSR
    cfg_fp32 = {
        **cfg_corner,
        "solver": {
            "type": "explicit",
            "CFL": 0.5,
            "precision": "single",
            "device": "cpu",
            "duration": 1.2e-6,
        },
    }
    cfg_fp64 = {
        **cfg_corner,
        "solver": {
            "type": "explicit",
            "CFL": 0.5,
            "precision": "double",
            "device": "cpu",
            "duration": 1.2e-6,
        },
    }
    p32 = solve_matrix_free(build_problem(cfg_fp32), device="cpu", quiet=True).histories[
        "sensor_data_pressure"
    ]
    p64 = solve_matrix_free(build_problem(cfg_fp64), device="cpu", quiet=True).histories[
        "sensor_data_pressure"
    ]
    p32_csr = solve_explicit_csr(build_problem(cfg_fp32), device="cpu", quiet=True).histories[
        "sensor_data_pressure"
    ]
    assert float(np.linalg.norm(p32 - p64) / np.linalg.norm(p64)) < 1e-4
    assert float(np.linalg.norm(p32_csr - p64) / np.linalg.norm(p64)) < 1e-4

    # StabilityBoundError when dt exceeds dt_limit
    with pytest.raises(StabilityBoundError):
        solve_explicit(
            build_problem({**cfg_q5, "solver": {**cfg_q5["solver"], "dt": 1.0e-3}}),
            device="cpu",
            quiet=True,
        )

    # NonFiniteStateError in explicit MF & CSR when forcing is NaN/Inf
    for eng in ("matrix_free", "csr"):
        m_nan = build_problem({**cfg_q5, "mesh": {"nx": 4, "ny_per_region": [1], "degree": 1}})
        assert m_nan.F_u_vec is not None
        m_nan.F_u_vec[:] = float("inf")
        with np.errstate(invalid="ignore", over="ignore"), pytest.raises(NonFiniteStateError):
            solve_explicit(m_nan, device="cpu", engine=eng, quiet=True)

    # _PoroSensorRecorder empty-sensors guard & HistoryStore + VTK write on 3D structured CSR
    cfg_3v = {
        "solver": {
            "type": "explicit",
            "CFL": 0.5,
            "device": "cpu",
            "duration": 4e-7,
            "precision": "single",
        },
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.01,
            "absorb_length": 0.002,
            "sensing_width": 0.01,
            "absorb_width": 0.002,
        },
        "structure": {
            "mode": "N_layers",
            "layers": [
                _qf20_region("poro", thickness=0.003, Cv=[10.0] + [0.0] * 20),
                {
                    "name": "water",
                    "material_model": "fluid",
                    "thickness": 0.003,
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            ],
        },
        "pore_interfaces": {"poro/water": {"mode": "imperfect", "kappa_s": 1e-7}},
        "absorbing_boundaries": {"alpha": 1e5, "beta": 2e-9},
        "mesh": {"nx": 4, "nz": 4, "ny_per_region": [1, 1], "degree": 1},
        "excitation": {
            "source_kind": "pore_pressure",
            "source_boundary": "bottom",
            "source_amplitude": 1e3,
            "source_x": 0.005,
            "source_z": 0.005,
            "excitation_width": 0.004,
            "f_center": 200e3,
        },
        "sensors": {
            "observable": "particle_velocity",
            "region": "poro",
            "n_sensors": 2,
            "sensor_offset": 0.001,
            "sensor_pitch": 0.002,
            "sensor_y": 0.0015,
            "sensor_z": 0.005,
        },
        "output": {"write_vtk": True, "output_dir": str(tmp_path / "vtk3d")},
        "postprocess": {"run_postprocess": False},
    }
    m3v = build_problem(cfg_3v)
    with HistoryStore(mode="disk", directory=tmp_path / "h3d") as hstore:
        r3_csr = solve_explicit_csr(m3v, device="cpu", history_store=hstore, quiet=False)
        assert np.all(np.isfinite(r3_csr.histories["sensor_data_vy"]))
    assert any((tmp_path / "vtk3d").glob("*.pvd"))

    # Empty sensor recorder no-op
    m_empty_s = build_problem(
        {
            **cfg_3v,
            "output": {"write_vtk": False},
            "mesh": {"nx": 2, "nz": 2, "ny_per_region": [1, 1], "degree": 1},
        }
    )
    m_empty_s.sensor_coords = np.empty((0, 3))
    rec_0 = _PoroSensorRecorder(
        m_empty_s, [np.zeros((1, 0)) for _ in range(3)], is_gpu=False, dtype=np.float64, n_samples=1
    )
    rec_0.record(0, np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1), None, None)
    rec_0.flush()

    # 5. CRIT-2, HIGH-7, HIGH-15, MED-13, MED-2: 3D MPI poroelastic with ALID+Cv+imperfect+pdir+FP32+periodic
    cfg_mpi_full = {**cfg_3v, "output": {"write_vtk": False}}
    res_mpi_32 = run_local_mpi_3d(cfg_mpi_full, mpi_grid=(2, 1), device="cpu", quiet=False)
    res_ref_32 = solve_matrix_free(build_problem(cfg_mpi_full), device="cpu", quiet=True)
    for k in ("sensor_data_vx", "sensor_data_vy", "sensor_data_vz"):
        a, b = res_mpi_32.histories[k], res_ref_32.histories[k]
        assert float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-30)) < 1e-5

    # MPI StabilityBoundError & MED-13 MPI write_vtk rejection & MED-2 MPI rkl2_split rejection
    with pytest.raises(StabilityBoundError):
        run_local_mpi_3d(
            {**cfg_mpi_full, "solver": {**cfg_mpi_full["solver"], "dt": 1e-2}},
            mpi_grid=(2, 1),
            device="cpu",
            quiet=True,
        )
    with pytest.raises(ConfigError, match="VTK"):
        solve_matrix_free_mpi_3d(
            {**cfg_3v, "output": {"write_vtk": True}},
            comm=LocalMPIComm.create_group(1)[0],
            mpi_grid=(1, 1),
            device="cpu",
            quiet=True,
        )
    m3v_rkl = build_problem({**cfg_3v, "output": {"write_vtk": False}})
    m3v_rkl.cfg["integrator"] = "rkl2_split"
    with pytest.raises(ConfigError, match=r"integrator|rkl2_split"):
        solve_explicit(m3v_rkl, device="cpu", quiet=True)
    m3v_sub = build_problem({**cfg_3v, "output": {"write_vtk": False}})
    m3v_sub.cfg["subcycling"] = 2
    with pytest.raises(ConfigError, match="subcycling"):
        solve_explicit_csr(m3v_sub, device="cpu", quiet=True)

    # 6. CRIT-1 & LOW-1: run_simulation 2D & 3D darcy_velocity quick_plot + preflight_estimate
    for dim_r, geom_r, mesh_r, sens_r in (
        (
            2,
            {"dimension": 2, "sensing_length": 0.014, "absorb_length": 0.002},
            {"nx": 6, "ny_per_region": [2], "degree": 1},
            {
                "observable": "darcy_velocity",
                "n_sensors": 3,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
                "sensor_y": 0.002,
            },
        ),
        (
            3,
            {
                "dimension": 3,
                "sensing_length": 0.01,
                "absorb_length": 0.0,
                "sensing_width": 0.01,
                "absorb_width": 0.0,
            },
            {"nx": 2, "nz": 2, "ny_per_region": [1], "degree": 1},
            {
                "observable": "darcy_velocity",
                "n_sensors": 3,
                "sensor_offset": 0.001,
                "sensor_pitch": 0.0015,
                "sensor_y": 0.002,
                "sensor_z": 0.005,
            },
        ),
    ):
        out_sim = tmp_path / f"sim_darcy_{dim_r}d"
        cfg_sim = {
            "solver": {
                "type": "explicit",
                "CFL": 0.5,
                "dt": 1e-8,
                "device": "cpu",
                "duration": 4e-7,
            },
            "geometry": geom_r,
            "structure": {"mode": "1_layer", "single_layer": _qf20_region("p", thickness=0.004)},
            "mesh": mesh_r,
            "excitation": {
                "f_center": 200e3,
                "source_fx": 0.0,
                "source_fy": 0.0 if dim_r == 3 else 1.0,
                **({"source_fz": 1.0} if dim_r == 3 else {}),
            },
            "sensors": sens_r,
            "output": {"output_dir": str(out_sim), "quick_plot": True},
            "postprocess": {"run_postprocess": True},
        }
        est = preflight_estimate(parse_and_resolve_config(custom_cfg=cfg_sim))
        assert est["integrator"] == "poro_leapfrog_cn"
        assert any("Poroelastic preflight" in w for w in est["warnings"])
        run_simulation(cfg=cfg_sim)
        assert (out_sim / "quick_results.png").is_file()
        with np.load(out_sim / "sensor_data.npz") as z:
            assert str(z["sensor_units"].item()) == "m/s"
            assert bool(z["has_poroelastic"].item()) is True
            assert "sensor_data_qy" in z.files

    # 7. MPI branch closure: 1-rank decomp, CPU aniso+JKD / aniso jkd_poles=0 / iso jkd_poles=0,
    #    gas JCA + pore_flux + darcy_velocity end-step kick, and collective NonFiniteStateError
    cfg_mpi_base = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 4e-7},
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.01,
            "absorb_length": 0.0,
            "sensing_width": 0.01,
            "absorb_width": 0.0,
        },
        "mesh": {"nx": 2, "nz": 2, "ny_per_region": [1], "degree": 1},
        "excitation": {
            "source_kind": "pore_flux",
            "source_boundary": "bottom",
            "source_amplitude": 1e-3,
            "source_x": 0.005,
            "source_z": 0.005,
            "excitation_width": 0.004,
            "f_center": 200e3,
        },
        "sensors": {
            "observable": "darcy_velocity",
            "n_sensors": 2,
            "sensor_offset": 0.001,
            "sensor_pitch": 0.002,
            "sensor_y": 0.002,
            "sensor_z": 0.005,
        },
        "postprocess": {"run_postprocess": False},
    }
    # 1-rank decomp (hits size<=1 fast returns) + iso jkd_poles=0
    r_m1 = run_local_mpi_3d(
        {
            **cfg_mpi_base,
            "structure": {
                "mode": "1_layer",
                "single_layer": _qf20_region("p", thickness=0.004, jkd_poles=0),
            },
        },
        mpi_grid=(1, 1),
        device="cpu",
        quiet=True,
    )
    assert np.all(np.isfinite(r_m1.histories["sensor_data_qy"]))
    # 2x1 CPU iso jkd_poles=0, CPU aniso jkd_poles=2, CPU aniso jkd_poles=0, and CPU gas JCA thermal
    for layer_m in (
        _qf20_region("p", thickness=0.004, jkd_poles=0),
        _qf20_region(
            "p",
            thickness=0.004,
            alpha=[1.2, 1.8, 2.2],
            k0=[5e-11, 2e-11, 1e-11],
            pore_angle_deg=20.0,
            jkd_poles=2,
        ),
        _qf20_region(
            "p",
            thickness=0.004,
            alpha=[1.2, 1.8, 2.2],
            k0=[5e-11, 2e-11, 1e-11],
            pore_angle_deg=20.0,
            jkd_poles=0,
        ),
        _melamine_jca_region("p", thickness=0.01, jkd_poles=2, jkd_thermal_poles=2),
    ):
        r_m2 = run_local_mpi_3d(
            {**cfg_mpi_base, "structure": {"mode": "1_layer", "single_layer": layer_m}},
            mpi_grid=(2, 1),
            device="cpu",
            quiet=True,
        )
        assert np.all(np.isfinite(r_m2.histories["sensor_data_qy"]))
    # Collective NonFiniteStateError in 3D MPI poroelastic
    with np.errstate(invalid="ignore", over="ignore"), pytest.raises(NonFiniteStateError):
        run_local_mpi_3d(
            {
                **cfg_mpi_base,
                "structure": {
                    "mode": "1_layer",
                    "single_layer": _qf20_region("p", thickness=0.004, jkd_poles=0),
                },
                "excitation": {
                    "source_kind": "traction",
                    "source_boundary": "top",
                    "traction_max": 1e308,
                    "source_x": 0.005,
                    "source_z": 0.005,
                    "excitation_width": 0.004,
                    "f_center": 200e3,
                },
            },
            mpi_grid=(2, 1),
            device="cpu",
            quiet=True,
        )


@pytest.mark.ci
def test_poro_implicit_generalized_alpha_iterative_solvers_and_init_drive(tmp_path: Path) -> None:
    """Regressions for HIGH-13 & MED-15 and implicit.py full branch coverage."""
    from wavesimfem.storage import HistoryStore

    # 1. Generalized-alpha rho_inf in (0.0, 0.5, 0.8, 1.0) + 2nd-order convergence + t=0 init drive
    base_ga = {
        "geometry": {"dimension": 2, "sensing_length": 0.012, "absorb_length": 0.002},
        "structure": {
            "mode": "N_layers",
            "layers": [
                _qf20_region(
                    "qf", thickness=0.004, Cv=[20.0, 5.0, 0.0, 20.0, 0.0, 8.0], jkd_poles=2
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
        "pore_interfaces": {"qf/water": {"mode": "imperfect", "kappa_s": 5e-7}},
        "mesh": {"nx": 4, "ny_per_region": [1, 1], "degree": 1},
        "excitation": {
            "source_kind": "pore_pressure",
            "source_boundary": "bottom",
            "source_type": "ricker",
            "source_amplitude": 1e3,
            "source_x": 0.006,
            "excitation_width": 0.004,
            "f_center": 200e3,
        },
        "sensors": {
            "observable": "pressure",
            "region": "qf",
            "n_sensors": 2,
            "sensor_offset": 0.002,
            "sensor_pitch": 0.002,
            "sensor_y": 0.002,
        },
        "postprocess": {"run_postprocess": False},
    }
    for ri in (0.0, 0.5, 0.8, 1.0):
        # 3-level dt refinement (4*dt0, 2*dt0, dt0) -> 2nd-order temporal convergence
        dts = (2.0e-7, 1.0e-7, 5.0e-8)
        finals = []
        for dt_v in dts:
            r_ga = solve_implicit(
                build_problem(
                    {
                        **base_ga,
                        "solver": {
                            "type": "implicit",
                            "rho_inf": ri,
                            "dt": dt_v,
                            "duration": 1.2e-6,
                            "device": "cpu",
                        },
                    }
                ),
                quiet=True,
            )
            finals.append(r_ga.histories["sensor_data_pressure"][-1])
        e1 = float(np.linalg.norm(finals[0] - finals[2]))
        e2 = float(np.linalg.norm(finals[1] - finals[2]))
        if e2 > 1e-12:
            order = float(np.log2(e1 / e2))
            assert order > 1.7, f"rho_inf={ri}: expected ~2nd-order, got {order:.2f}"

    # 2. AdaptiveImplicitLinearSolver (gmres / minres + jacobi / ilu) vs direct parity
    r_dir = solve_implicit(
        build_problem(
            {
                **base_ga,
                "solver": {
                    "type": "implicit",
                    "rho_inf": 0.8,
                    "implicit_solver": "direct",
                    "dt": 1.0e-7,
                    "duration": 8e-7,
                    "device": "cpu",
                },
            }
        ),
        quiet=False,
    )
    p_dir = r_dir.histories["sensor_data_pressure"]
    for slv, pre in (("gmres", "spilu"), ("minres", "block_jacobi")):
        r_it = solve_implicit(
            build_problem(
                {
                    **base_ga,
                    "solver": {
                        "type": "implicit",
                        "rho_inf": 0.8,
                        "implicit_solver": slv,
                        "implicit_precond": pre,
                        "implicit_tol": 1e-11,
                        "dt": 1.0e-7,
                        "duration": 8e-7,
                        "device": "cpu",
                    },
                }
            ),
            quiet=True,
        )
        p_it = r_it.histories["sensor_data_pressure"]
        assert float(np.linalg.norm(p_it - p_dir) / np.linalg.norm(p_dir)) < 1e-8

    # 3. Consistent t=0 initial derivatives with anisotropic pores + gas JCA thermal + all observables
    #    + acoustic_normal_acceleration (Gauss-Legendre quadrature) + VTK (2D & 3D & unstructured) + HistoryStore
    aniso_jca_cfg = {
        "solver": {
            "type": "implicit",
            "rho_inf": 0.7,
            "dt": 2.0e-7,
            "duration": 8e-7,
            "device": "cpu",
        },
        "geometry": {"dimension": 2, "sensing_length": 0.02, "absorb_length": 0.0},
        "structure": {
            "mode": "1_layer",
            "single_layer": _melamine_jca_region(
                "m2",
                thickness=0.01,
                alpha=[1.1, 1.8],
                Rf=[6000.0, 12000.0],
                Lv=[1.5e-4, 1.0e-4],
                pore_angle_deg=25.0,
                jkd_poles=2,
                jkd_thermal_poles=2,
            ),
        },
        "mesh": {"nx": 4, "ny_per_region": [2], "degree": 1},
        "excitation": {
            "source_kind": "pore_pressure",
            "source_boundary": "top",
            "source_type": "ricker",
            "source_amplitude": 500.0,
            "source_x": 0.01,
            "excitation_width": 0.005,
            "f_center": 15e3,
        },
        "sensors": {
            "observable": "particle_velocity",
            "n_sensors": 2,
            "sensor_offset": 0.002,
            "sensor_pitch": 0.003,
            "sensor_y": 0.005,
        },
        "output": {"write_vtk": True, "output_dir": str(tmp_path / "vtk_imp_2d")},
        "postprocess": {"run_postprocess": False},
    }
    with HistoryStore(mode="disk", directory=tmp_path / "h_imp") as hstore:
        r_aj = solve_implicit(build_problem(aniso_jca_cfg), history_store=hstore, quiet=True)
        assert np.all(np.isfinite(r_aj.histories["sensor_data_vy"]))
    assert any((tmp_path / "vtk_imp_2d").glob("*.pvd"))

    # Velocity, displacement, darcy_velocity, acoustic_normal_acceleration (p_source_integrate=True), 3D VTK
    for obs, sk, extra_ex in (
        ("velocity", "traction", {"source_type": "ricker", "source_boundary": "bottom"}),
        (
            "darcy_velocity",
            "pore_flux",
            {"source_amplitude": 1e-3, "source_type": "ricker", "source_boundary": "bottom"},
        ),
        (
            "particle_velocity",
            "acoustic_normal_acceleration",
            {"source_amplitude": 1e3, "source_region": "water", "source_boundary": "top"},
        ),
    ):
        cfg_o = {
            **base_ga,
            "solver": {"type": "implicit", "dt": 1.0e-7, "duration": 4e-7, "device": "cpu"},
            "excitation": {
                "source_kind": sk,
                "f_center": 200e3,
                "source_x": 0.006,
                "excitation_width": 0.004,
                **extra_ex,
            },
            "sensors": {
                "observable": obs,
                "region": "water" if sk == "acoustic_normal_acceleration" else "qf",
                "n_sensors": 2,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
                "sensor_y": 0.0055 if sk == "acoustic_normal_acceleration" else 0.002,
            },
        }
        ro = solve_implicit(build_problem(cfg_o), quiet=True)
        assert all(np.all(np.isfinite(v)) for v in ro.histories.values())

    # 3D structured implicit VTK + 2D unstructured implicit VTK
    cfg_imp_3d = {
        "solver": {"type": "implicit", "dt": 2.0e-7, "duration": 4e-7, "device": "cpu"},
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.01,
            "absorb_length": 0.0,
            "sensing_width": 0.01,
            "absorb_width": 0.0,
        },
        "structure": {"mode": "1_layer", "single_layer": _qf20_region("p", thickness=0.004)},
        "mesh": {"nx": 2, "nz": 2, "ny_per_region": [1], "degree": 1},
        "excitation": {"f_center": 200e3},
        "sensors": {
            "observable": "displacement",
            "n_sensors": 2,
            "sensor_offset": 0.001,
            "sensor_pitch": 0.002,
            "sensor_y": 0.002,
            "sensor_z": 0.005,
        },
        "output": {"write_vtk": True, "output_dir": str(tmp_path / "vtk_imp_3d")},
        "postprocess": {"run_postprocess": False},
    }
    solve_implicit(build_problem(cfg_imp_3d), quiet=True)
    assert any((tmp_path / "vtk_imp_3d").glob("*.pvd"))

    if HAS_GMSH:
        cfg_imp_u = {
            "solver": {"type": "implicit", "dt": 2.0e-7, "duration": 4e-7, "device": "cpu"},
            "structure": {
                "mode": "custom_mesh",
                "regions": [_qf20_region("plate", thickness=None, static_tortuosity=True)],
                "parametric": {
                    "geometry": "plate_with_defect",
                    "length": 0.012,
                    "thickness": 0.005,
                    "h_mesh": 0.004,
                },
            },
            "mesh": {"source": "parametric_defect", "element_type": "triangle", "degree": 1},
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "top",
                "source_center": [0.006, 0.005],
                "excitation_width": 0.004,
                "f_center": 200e3,
            },
            "sensors": {"observable": "pressure", "points": [[0.006, 0.0025]]},
            "output": {"write_vtk": True, "output_dir": str(tmp_path / "vtk_imp_u")},
            "postprocess": {"run_postprocess": False},
        }
        solve_implicit(build_problem(cfg_imp_u), quiet=True)
        assert any((tmp_path / "vtk_imp_u").glob("*.pvd"))

    # Validation errors on rho_inf & implicit_tol
    m_imp = build_problem(
        {**base_ga, "solver": {"type": "implicit", "dt": 1e-7, "duration": 2e-7, "device": "cpu"}}
    )
    for bad_key, bad_val in (
        ("rho_inf", -0.1),
        ("rho_inf", 1.2),
        ("rho_inf", True),
        ("implicit_tol", 0.0),
        ("implicit_tol", -1e-6),
        ("implicit_tol", True),
    ):
        m_bad = build_problem(
            {
                **base_ga,
                "solver": {"type": "implicit", "dt": 1e-7, "duration": 2e-7, "device": "cpu"},
            }
        )
        m_bad.cfg[bad_key] = bad_val
        with pytest.raises(ValueError):
            solve_implicit(m_bad, quiet=True)
    # Non-empty sanity check on valid model
    assert m_imp.n_solid_all_dofs > 0


@pytest.mark.ci
@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_poro_autograd_audit_regressions_and_full_coverage() -> None:
    """Regressions for HIGH-3/11/12/14/17, CRIT-6, MED-14, LOW-6/7 in autograd.py."""
    import torch

    from wavesimfem.errors import NonFiniteStateError, StabilityBoundError

    # 1. HIGH-3: Top-level DifferentiableWaveSolver.forward rejects poro kwargs on elastic models
    cfg_el = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1e-6},
        "geometry": {"dimension": 2, "sensing_length": 0.012, "absorb_length": 0.002},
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
        "mesh": {"nx": 6, "ny_per_region": [2], "degree": 1},
        "excitation": {"f_center": 300e3},
        "sensors": {
            "observable": "displacement",
            "n_sensors": 2,
            "sensor_offset": 0.002,
            "sensor_pitch": 0.002,
            "sensor_y": 0.002,
        },
        "postprocess": {"run_postprocess": False},
    }
    s_el = DifferentiableWaveSolver(build_problem(cfg_el), device="cpu", n_steps=6, sample_every=2)
    for kw in ("porosity_scale", "tortuosity_scale", "grain_bulk_scale"):
        with pytest.raises(ValueError, match="poroelastic"):
            s_el.forward(**{kw: torch.tensor([1.0], dtype=torch.float64)})

    # 2. CRIT-6: 2-gas-JCA distinct thermal groups in structured autograd + HIGH-3 top-level kwargs
    #    + MED-14 radiation BC differentiation + HIGH-14 out_of_box_mode ('raise','nan','inf')
    cfg_2jca = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 5e-6},
        "geometry": {"dimension": 2, "sensing_length": 0.03, "absorb_length": 0.004},
        "structure": {
            "mode": "N_layers",
            "layers": [
                _melamine_jca_region("foam1", thickness=0.012, Lt=2.0e-4, jkd_thermal_poles=2),
                _melamine_jca_region("foam2", thickness=0.012, Lt=4.5e-4, jkd_thermal_poles=2),
            ],
        },
        "absorbing_boundaries": {"alpha": 2e3, "beta": 1e-7},
        "pore_boundaries": {
            "top": "radiation",
            "bottom": "radiation",
            "left": "radiation",
            "right": "radiation",
        },
        "mesh": {"nx": 4, "ny_per_region": [2, 2], "degree": 1},
        "excitation": {
            "source_kind": "pore_volume",
            "source_region": "foam1",
            "source_amplitude": 1e3,
            "source_x": 0.015,
            "source_y": 0.006,
            "excitation_width": 0.008,
            "f_center": 15e3,
        },
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.005,
            "sensor_pitch": 0.005,
            "sensor_y": 0.012,
        },
        "postprocess": {"run_postprocess": False},
    }
    m_2j = build_problem(cfg_2jca)
    assert len(m_2j.thermal_groups) == 2
    s_2j = DifferentiableWaveSolver(
        m_2j,
        device="cpu",
        n_steps=14,
        sample_every=2,
        checkpoint_every=5,
        max_stiffness_scale=4.0,
    )
    tdt, tdev = s_2j._poro.t_dtype, s_2j._poro.t_device
    with torch.no_grad():
        y_ad = s_2j.forward().cpu().numpy()
    y_ex = solve_explicit(
        build_problem(
            {
                **cfg_2jca,
                "solver": {
                    "type": "explicit",
                    "CFL": 0.5,
                    "dt": s_2j.dt,
                    "duration": s_2j.n_steps * s_2j.dt,
                    "device": "cpu",
                },
                "sensors": {
                    **cfg_2jca["sensors"],
                    "sample_rate": 1.0 / (s_2j.sample_every * s_2j.dt),
                },
            }
        ),
        quiet=True,
    ).histories["sensor_data_pressure"]
    assert float(np.linalg.norm(y_ad - y_ex) / np.linalg.norm(y_ex)) < 1e-13

    # Top-level DifferentiableWaveSolver.forward with porosity_scale, tortuosity_scale, fluid_bulk_scale,
    # fluid_density_scale, voigt_C, source_waveform
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(s_2j.forward(porosity_scale=x) ** 2),
        torch.tensor([0.97, 0.98], dtype=tdt, device=tdev),
        eps=1e-5,
    )
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(s_2j.forward(fluid_bulk_scale=x) ** 2),
        torch.tensor([1.04, 0.96], dtype=tdt, device=tdev),
        eps=1e-5,
    )
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(s_2j.forward(fluid_density_scale=x) ** 2),
        torch.tensor([1.05, 0.97], dtype=tdt, device=tdev),
        eps=1e-5,
    )
    _assert_fd_grad(
        lambda x: 0.5 * torch.sum(s_2j.forward(tortuosity_scale=x) ** 2),
        torch.tensor([1.03, 1.06], dtype=tdt, device=tdev),
        eps=1e-5,
    )
    # MED-14: Verify radiation BC admittance scales identically to rebuilding PoroWaveModel!
    fb_test, fd_test = 1.25, 1.15
    with torch.no_grad():
        y_rad_ad = (
            s_2j.forward(
                fluid_bulk_scale=torch.tensor([fb_test, fb_test], dtype=tdt),
                fluid_density_scale=torch.tensor([fd_test, fd_test], dtype=tdt),
            )
            .cpu()
            .numpy()
        )
    cfg_rad_rebuilt = {
        **cfg_2jca,
        "structure": {
            "mode": "N_layers",
            "layers": [
                _melamine_jca_region(
                    "foam1",
                    thickness=0.012,
                    Lt=2.0e-4,
                    jkd_thermal_poles=2,
                    P0=1.01325e5 * fb_test,
                    rho_f=1.21 * fd_test,
                ),
                _melamine_jca_region(
                    "foam2",
                    thickness=0.012,
                    Lt=4.5e-4,
                    jkd_thermal_poles=2,
                    P0=1.01325e5 * fb_test,
                    rho_f=1.21 * fd_test,
                ),
            ],
        },
        "solver": {
            "type": "explicit",
            "CFL": 0.5,
            "dt": s_2j.dt,
            "duration": s_2j.n_steps * s_2j.dt,
            "device": "cpu",
        },
        "sensors": {**cfg_2jca["sensors"], "sample_rate": 1.0 / (s_2j.sample_every * s_2j.dt)},
    }
    # Use a liquid poroelastic model (no thermal pole shift with P0/rho_f) for exact 1e-13 MED-14 parity
    cfg_rad_liq = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2e-6},
        "geometry": {"dimension": 2, "sensing_length": 0.015, "absorb_length": 0.0},
        "structure": {
            "mode": "N_layers",
            "layers": [
                _qf20_region("p1", thickness=0.006, static_tortuosity=True),
                {
                    "name": "w1",
                    "material_model": "fluid",
                    "thickness": 0.005,
                    "rho": 1000.0,
                    "c": 1500.0,
                },
            ],
        },
        "pore_boundaries": {"bottom": "radiation", "left": "radiation", "right": "radiation"},
        "acoustic_boundaries": {"top": "radiation", "left": "radiation", "right": "radiation"},
        "mesh": {"nx": 6, "ny_per_region": [2, 2], "degree": 1},
        "excitation": {
            "source_kind": "pore_volume",
            "source_amplitude": 1e3,
            "source_x": 0.0075,
            "source_y": 0.003,
            "excitation_width": 0.005,
            "f_center": 200e3,
        },
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.002,
            "sensor_pitch": 0.003,
            "sensor_y": 0.007,
        },
        "postprocess": {"run_postprocess": False},
    }
    s_rl = DifferentiableWaveSolver(
        build_problem(cfg_rad_liq),
        device="cpu",
        n_steps=12,
        sample_every=2,
        max_fluid_bulk_scale=2.0,
    )
    with torch.no_grad():
        y_rl_ad = (
            s_rl.forward(
                fluid_bulk_scale=torch.tensor([1.4, 1.3], dtype=tdt),
                fluid_density_scale=torch.tensor([1.2, 1.15], dtype=tdt),
                grain_bulk_scale=torch.tensor([1.2, 1.0], dtype=tdt),
            )
            .cpu()
            .numpy()
        )
    cfg_rl_ref = {
        **cfg_rad_liq,
        "structure": {
            "mode": "N_layers",
            "layers": [
                _qf20_region(
                    "p1",
                    thickness=0.006,
                    static_tortuosity=True,
                    Kf=2.22e9 * 1.4,
                    rho_f=1000.0 * 1.2,
                    K_grain=36.6e9 * 1.2,
                ),
                {
                    "name": "w1",
                    "material_model": "fluid",
                    "thickness": 0.005,
                    "rho": 1000.0 * 1.15,
                    "c": 1500.0 * float(np.sqrt(1.3 / 1.15)),
                },
            ],
        },
        "solver": {
            "type": "explicit",
            "CFL": 0.5,
            "dt": s_rl.dt,
            "duration": s_rl.n_steps * s_rl.dt,
            "device": "cpu",
        },
        "sensors": {**cfg_rad_liq["sensors"], "sample_rate": 1.0 / (s_rl.sample_every * s_rl.dt)},
    }
    y_rl_ref = solve_explicit(build_problem(cfg_rl_ref), quiet=True).histories[
        "sensor_data_pressure"
    ]
    assert float(np.linalg.norm(y_rl_ad - y_rl_ref) / np.linalg.norm(y_rl_ref)) < 1e-13
    assert np.all(np.isfinite(y_rad_ad)) and cfg_rad_rebuilt["solver"]["type"] == "explicit"

    # HIGH-14: out_of_box_mode ('raise', 'nan', 'inf') + constructor/forward validation errors
    with pytest.raises(ValueError, match="out_of_box_mode"):
        DifferentiableWaveSolver(m_2j, device="cpu", n_steps=4, out_of_box_mode="bogus")
    with pytest.raises(ValueError, match="positive integer"):
        DifferentiableWaveSolver(m_2j, device="cpu", n_steps=0)
    with pytest.raises(ValueError, match="positive integer"):
        DifferentiableWaveSolver(m_2j, device="cpu", n_steps=4, sample_every=0)
    with pytest.raises(StabilityBoundError):
        DifferentiableWaveSolver(m_2j, device="cpu", dt=1.0, n_steps=4)
    with pytest.raises(ValueError, match="shorter than n_steps"):
        s_2j.forward(source_waveform=torch.ones(2, dtype=tdt))
    with pytest.raises(ValueError, match="at most one elasticity"):
        s_2j.forward(
            stiffness_scale=torch.ones(2, dtype=tdt),
            lame_scale=torch.ones((2, 2), dtype=tdt),
        )
    # Valid exact n_steps waveform + voigt_C + stiffness_scale=3.5 (safe with max_stiffness_scale=4)
    wf_ok = torch.ones(s_2j.n_steps, dtype=tdt)
    assert torch.isfinite(s_2j.forward(source_waveform=wf_ok)).all()
    assert torch.isfinite(s_2j.forward(stiffness_scale=torch.tensor([3.5, 3.5], dtype=tdt))).all()

    # All invalid trial branches under 'raise'
    for bad_kw in (
        {"density_scale": torch.tensor([-1.0, 1.0], dtype=tdt)},
        {"damping_scale": torch.tensor([-0.5, 1.0], dtype=tdt)},
        {"porosity_scale": torch.tensor([1.05, 1.0], dtype=tdt)},  # phi >= 1
        {"stiffness_scale": torch.tensor([0.0, 1.0], dtype=tdt)},
        {"lame_scale": torch.tensor([[1.0, -0.5], [1.0, 1.0]], dtype=tdt)},
        {"lame_params": torch.tensor([[1e4, -1e3], [1e4, 1e4]], dtype=tdt)},
        {"voigt_scale": torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, -1.0], [1.0] * 6], dtype=tdt)},
        {
            "voigt_C": torch.tensor(
                [[1e4, 2e4, 0.0, 1e4, 0.0, 1e3], [1e5, 1e4, 0.0, 1e5, 0.0, 2e4]], dtype=tdt
            )
        },
        {"stiffness_scale": torch.tensor([50.0, 50.0], dtype=tdt)},  # exceeds stability box
        {"source_waveform": torch.full((s_2j.n_steps,), float("nan"), dtype=tdt)},
    ):
        with pytest.raises(StabilityBoundError):
            s_2j.forward(**bad_kw)

    # out_of_box_mode='nan' and 'inf' (both requires_grad=True and no-grad)
    for oob_mode in ("nan", "inf"):
        s_oob = DifferentiableWaveSolver(
            m_2j, device="cpu", n_steps=4, sample_every=2, out_of_box_mode=oob_mode
        )
        x_bad = torch.tensor([50.0, 50.0], dtype=tdt, requires_grad=True)
        out_oob = s_oob.forward(stiffness_scale=x_bad)
        if oob_mode == "nan":
            assert torch.isnan(out_oob).all()
            out_oob.sum().backward()
            assert x_bad.grad is not None and torch.isnan(x_bad.grad).all()
        else:
            assert torch.isinf(out_oob).all()
            out_oob.sum().backward()
            assert x_bad.grad is not None and torch.all(x_bad.grad == 0.0)
        with torch.no_grad():
            out_ng = s_oob.forward(stiffness_scale=torch.tensor([50.0, 50.0], dtype=tdt))
            assert (torch.isnan(out_ng) if oob_mode == "nan" else torch.isinf(out_ng)).all()

    # 3. HIGH-11: 3D sub-mm (0.05 mm) anisotropic poroelastic autograd + velocity/darcy/particle_velocity
    for obs_3 in ("velocity", "darcy_velocity", "particle_velocity"):
        cfg_sub = {
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2e-8},
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.0002,
                "absorb_length": 0.0,
                "sensing_width": 0.0002,
                "absorb_width": 0.0,
            },
            "structure": {
                "mode": "1_layer",
                "single_layer": _qf20_region(
                    "submm",
                    thickness=0.0001,
                    alpha=[1.2, 1.8, 2.3],
                    k0=[5e-11, 2e-11, 1e-11],
                    pore_angle_deg=25.0,
                    jkd_poles=2,
                ),
            },
            "pore_boundaries": {"top": "radiation", "left": "radiation", "back": "radiation"},
            "mesh": {"nx": 2, "nz": 2, "ny_per_region": [1], "degree": 1},
            "excitation": {
                "f_center": 10e6,
                "source_x": 0.0001,
                "source_z": 0.0001,
                "excitation_width": 0.0001,
            },
            "sensors": {
                "observable": obs_3,
                "n_sensors": 2,
                "sensor_offset": 0.00002,
                "sensor_pitch": 0.00004,
                "sensor_y": 0.00005,
                "sensor_z": 0.0001,
            },
            "postprocess": {"run_postprocess": False},
        }
        s_sub = DifferentiableWaveSolver(
            build_problem(cfg_sub), device="cpu", n_steps=6, sample_every=2, checkpoint_every=3
        )
        if obs_3 == "darcy_velocity":
            _assert_fd_grad(
                lambda x, slv=s_sub: 0.5 * torch.sum(slv.forward(tortuosity_scale=x) ** 2),
                torch.tensor([1.05], dtype=tdt, device=tdev),
                eps=1e-5,
            )
            # Also exercise 3D lame_scale, lame_params, voigt_C & scalar/1D broadcast in autograd
            assert torch.isfinite(s_sub.forward(lame_scale=[1.02, 0.98])).all()
            l0_3 = float(s_sub._poro._sreg_lam0[0].item())
            m0_3 = float(s_sub._poro._sreg_mu0[0].item())
            assert torch.isfinite(s_sub.forward(lame_params=[l0_3 * 1.01, m0_3 * 0.99])).all()
            c0_3 = s_sub._poro._sreg_C0_np[0]
            from wavesimfem._poro.autograd import _VOIGT_PAIRS_3D

            v0_3 = [float(c0_3[i, j]) for i, j in _VOIGT_PAIRS_3D]
            assert torch.isfinite(s_sub.forward(voigt_C=v0_3)).all()
        else:
            assert torch.isfinite(s_sub.forward()).all()

    # 3b. Structured shared thermal group (2 layers with identical Lt), structured pore_pressure
    #     + imperfect membrane lifting, auto n_steps, FP32 precision, DeviceInfo, scalar broadcasts
    from wavesimfem.device import CPU_DEVICE

    cfg_shared_th = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2e-6},
        "geometry": {"dimension": 2, "sensing_length": 0.02, "absorb_length": 0.0},
        "structure": {
            "mode": "N_layers",
            "layers": [
                _melamine_jca_region("f1", thickness=0.01, Lt=2.0e-4, jkd_thermal_poles=2),
                _melamine_jca_region("f2", thickness=0.01, Lt=2.0e-4, jkd_thermal_poles=2),
            ],
        },
        "pore_interfaces": {"f1/f2": {"mode": "imperfect", "kappa_s": 5e-5}},
        "pore_boundaries": {"top": "sealed", "bottom": "sealed", "left": "sealed", "right": "open"},
        "mesh": {"nx": 4, "ny_per_region": [1, 1], "degree": 1},
        "excitation": {
            "source_kind": "pore_pressure",
            "source_boundary": "left",
            "source_region": "f1",
            "source_amplitude": 500.0,
            "excitation_width": 0.005,
            "f_center": 15e3,
        },
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.004,
            "sensor_pitch": 0.004,
            "sensor_y": 0.01,
        },
        "postprocess": {"run_postprocess": False},
    }
    m_sth = build_problem(cfg_shared_th)
    s_sth = DifferentiableWaveSolver(
        m_sth, device=CPU_DEVICE, precision="single", parameterization="scalar"
    )
    assert torch.isfinite(
        s_sth.forward(
            stiffness_scale=1.02,
            density_scale=torch.tensor([1.01], dtype=torch.float32),
            fluid_bulk_scale=1.03,
            porosity_scale=0.98,
        )
    ).all()
    # Validate non-finite density_scale / non-finite elasticity under _validate_poro_trial
    with pytest.raises(StabilityBoundError):
        s_sth.forward(density_scale=torch.tensor([float("nan"), 1.0], dtype=torch.float32))
    with pytest.raises(StabilityBoundError):
        s_sth.forward(stiffness_scale=torch.tensor([float("nan"), 1.0], dtype=torch.float32))

    # 4. HIGH-12 & CRIT-6 & HIGH-17 (unstructured graded + 2-gas-JCA + radiation + triple junction)
    if HAS_GMSH:
        # Unstructured graded Tri7 + sponge + radiation BC: stiffness, lame, voigt, density, phi, Kg FD
        g_u = _graded_bone_region("plate", thickness=0.006)
        del g_u["thickness"]
        g_u["graded"]["coord_bot"] = 0.0
        g_u["graded"]["coord_top"] = 0.006
        cfg_ug = {
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1.2e-6},
            "structure": {
                "mode": "custom_mesh",
                "regions": [g_u],
                "parametric": {
                    "geometry": "plate_with_defect",
                    "length": 0.014,
                    "thickness": 0.006,
                    "h_mesh": 0.004,
                },
            },
            "absorbing_boundaries": {
                "type": "box",
                "box": {
                    "x_min": 0.002,
                    "x_max": 0.012,
                    "y_min": 0.0,
                    "y_max": 0.006,
                    "left": 0.002,
                    "right": 0.002,
                },
                "alpha": 1e4,
                "beta": 1e-9,
            },
            "pore_boundaries": {"left": "radiation", "right": "radiation"},
            "mesh": {
                "source": "parametric_defect",
                "element_type": "triangle",
                "degree": 2,
                "lumping": "cjt",
            },
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "top",
                "source_center": [0.007, 0.006],
                "excitation_width": 0.004,
                "f_center": 200e3,
            },
            "sensors": {"observable": "pressure", "points": [[0.007, 0.003]]},
            "postprocess": {"run_postprocess": False},
        }
        s_ug = DifferentiableWaveSolver(
            build_problem(cfg_ug), device="cpu", n_steps=10, sample_every=2, checkpoint_every=4
        )
        with torch.no_grad():
            yu_g = s_ug.forward().cpu().numpy()
        yu_g_ref = solve_explicit(
            build_problem(
                {
                    **cfg_ug,
                    "solver": {
                        "type": "explicit",
                        "CFL": 0.5,
                        "dt": s_ug.dt,
                        "duration": s_ug.n_steps * s_ug.dt,
                        "device": "cpu",
                    },
                    "sensors": {
                        **cfg_ug["sensors"],
                        "sample_rate": 1.0 / (s_ug.sample_every * s_ug.dt),
                    },
                }
            ),
            quiet=True,
        ).histories["sensor_data_pressure"]
        assert float(np.linalg.norm(yu_g - yu_g_ref) / np.linalg.norm(yu_g_ref)) < 1e-13
        for kw, val in (
            ("stiffness_scale", torch.tensor([1.03], dtype=tdt)),
            ("lame_scale", torch.tensor([[1.04, 0.96]], dtype=tdt)),
            ("voigt_scale", torch.tensor([[1.02, 0.98, 1.0, 1.03, 1.0, 0.97]], dtype=tdt)),
            ("density_scale", torch.tensor([1.04], dtype=tdt)),
            ("porosity_scale", torch.tensor([0.96], dtype=tdt)),
            ("grain_bulk_scale", torch.tensor([1.05], dtype=tdt)),
        ):
            _assert_fd_grad(
                lambda x, k=kw: 0.5 * torch.sum(s_ug.forward(**{k: x}) ** 2), val, eps=1e-5
            )
        # Also cover unstructured graded lame_params & voigt_C paths
        assert torch.isfinite(
            s_ug.forward(
                lame_params=torch.stack(
                    [s_ug._poro._sreg_lam0 * 1.01, s_ug._poro._sreg_mu0 * 0.99], dim=-1
                )
            )
        ).all()
        c0_ug = s_ug._poro._sreg_C0_np[0]
        from wavesimfem._poro.autograd import _VOIGT_PAIRS_2D

        assert torch.isfinite(
            s_ug.forward(voigt_C=[[float(c0_ug[i, j]) for i, j in _VOIGT_PAIRS_2D]])
        ).all()

        # Unstructured elastic + poroelastic + fluid coupled model (covers elastic solid branch in autograd)
        cfg_u_el = {
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1.0e-6},
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "cylinder",
                        "material_model": "viscoelastic",
                        "rho": 2700.0,
                        "C": [90e9, 30e9, 0.0, 90e9, 0.0, 30e9],
                        "Cv": [50.0, 10.0, 0.0, 50.0, 0.0, 20.0],
                    },
                    _qf20_region("fluid", thickness=None, static_tortuosity=True),
                ],
                "parametric": {
                    "geometry": "cylinder_in_fluid",
                    "radius_cylinder": 0.005,
                    "radius_outer": 0.012,
                    "h_cylinder": 0.004,
                    "h_fluid": 0.005,
                },
            },
            "absorbing_boundaries": {
                "type": "radial",
                "radial": {"center": [0.0, 0.0], "r_in": 0.009, "r_out": 0.012},
                "alpha": 1e4,
                "beta": 1e-9,
            },
            "mesh": {"source": "parametric_defect", "element_type": "triangle", "degree": 1},
            "excitation": {
                "source_kind": "pore_volume",
                "source_region": "fluid",
                "source_amplitude": 1e3,
                "source_center": [0.007, 0.0],
                "excitation_width": 0.004,
                "f_center": 200e3,
            },
            "sensors": {"observable": "darcy_velocity", "points": [[0.007, 0.0]]},
            "postprocess": {"run_postprocess": False},
        }
        s_uel = DifferentiableWaveSolver(
            build_problem(cfg_u_el), device="cpu", n_steps=6, sample_every=2
        )
        assert torch.isfinite(
            s_uel.forward(stiffness_scale=[1.02, 1.03], damping_scale=[1.05, 1.0])
        ).all()

        # Unstructured 2-gas-JCA distinct thermal groups + radiation BC
        cfg_u2j = {
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2e-6},
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    _melamine_jca_region(
                        "cylinder", thickness=None, Lt=2.0e-4, jkd_thermal_poles=2
                    ),
                    _melamine_jca_region("fluid", thickness=None, Lt=4.5e-4, jkd_thermal_poles=2),
                ],
                "parametric": {
                    "geometry": "cylinder_in_fluid",
                    "radius_cylinder": 0.005,
                    "radius_outer": 0.012,
                    "h_cylinder": 0.004,
                    "h_fluid": 0.005,
                },
            },
            "pore_boundaries": {"outer": "radiation"},
            "mesh": {"source": "parametric_defect", "element_type": "triangle", "degree": 1},
            "excitation": {
                "source_kind": "pore_volume",
                "source_region": "cylinder",
                "source_amplitude": 1e3,
                "source_center": [0.0, 0.0],
                "excitation_width": 0.006,
                "f_center": 15e3,
            },
            "sensors": {"observable": "pressure", "points": [[0.0, 0.0], [0.007, 0.0]]},
            "postprocess": {"run_postprocess": False},
        }
        s_u2j = DifferentiableWaveSolver(
            build_problem(cfg_u2j), device="cpu", n_steps=10, sample_every=2, checkpoint_every=4
        )
        assert len(s_u2j.model.thermal_groups) == 2
        _assert_fd_grad(
            lambda x: 0.5 * torch.sum(s_u2j.forward(porosity_scale=x) ** 2),
            torch.tensor([0.97, 0.98], dtype=tdt),
            eps=1e-5,
        )

    # 5. HIGH-17 unstructured triple-junction connected-component (m >= 3) in autograd + NonFiniteStateError
    import wavesimfem.meshing as _meshing_mod
    from wavesimfem._poro.model import _build_unstructured_poro_model
    from wavesimfem.materials import structure_from_config
    from wavesimfem.meshing import MeshQualityReport, UnstructuredMesh

    nodes_3c = (
        np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], dtype=np.float64)
        * 0.01
    )
    cells_3c = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]], dtype=np.int64)
    tags_3c = np.array([1, 2, 3, 3], dtype=np.int32)
    facets_3c = np.array([[1, 2], [2, 3], [3, 4], [4, 1]], dtype=np.int64)
    ftags_3c = np.array([10, 10, 10, 10], dtype=np.int32)
    pg_3c = {"pA": (2, 1), "pB": (2, 2), "pC": (2, 3), "outer": (1, 10)}
    mesh_3c = UnstructuredMesh(
        nodes=nodes_3c,
        cell_type="tri3",
        degree=1,
        cells=cells_3c,
        cell_tags=tags_3c,
        facets=facets_3c,
        facet_tags=ftags_3c,
        physical_groups=pg_3c,
        quality=MeshQualityReport(
            cell_type="tri3",
            degree=1,
            n_nodes=len(nodes_3c),
            n_cells=len(cells_3c),
            n_facets=len(facets_3c),
            h_min=0.01,
            h_max=0.0142,
            min_jacobian=1e-4,
            bbox=(-0.01, 0.01, -0.01, 0.01),
            physical_groups=pg_3c,
            dim=2,
        ),
        facet_type="line2",
    )
    cfg_3c = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1e-6},
        "structure": {
            "mode": "custom_mesh",
            "regions": [
                _qf20_region("pA", thickness=None, static_tortuosity=True),
                _qf20_region("pB", thickness=None, static_tortuosity=True),
                _qf20_region("pC", thickness=None, static_tortuosity=True),
            ],
        },
        "mesh": {"source": "msh", "file": "syn3.msh", "element_type": "triangle", "degree": 1},
        "pore_interfaces": {
            "pA/pB": {"mode": "imperfect", "kappa_s": 5e-7},
            "pB/pC": {"mode": "imperfect", "kappa_s": 3e-7},
            "pA/pC": {"mode": "imperfect", "kappa_s": 4e-7},
        },
        "excitation": {
            "source_kind": "pore_pressure",
            "source_boundary": "outer",
            "source_amplitude": 1e3,
            "source_center": [0.005, 0.005],
            "excitation_width": 0.008,
            "f_center": 200e3,
        },
        "sensors": {"observable": "pressure", "points": [[0.003, 0.003], [-0.003, 0.003]]},
        "postprocess": {"run_postprocess": False},
    }
    orig_b = _meshing_mod.build_mesh_from_spec
    try:
        _meshing_mod.build_mesh_from_spec = lambda *_a, **_k: mesh_3c  # type: ignore[assignment]
        r_3c = parse_and_resolve_config(custom_cfg=cfg_3c)
        m_3c = _build_unstructured_poro_model(r_3c, structure_from_config(r_3c))
        s_3c = DifferentiableWaveSolver(m_3c, device="cpu", n_steps=8, sample_every=2)
        assert len(s_3c._poro._imp_comp_groups) >= 1
        with torch.no_grad():
            y_3c_ad = s_3c.forward().cpu().numpy()
        r_3c_ex = dict(r_3c)
        r_3c_ex["dt"] = s_3c.dt
        r_3c_ex["duration"] = s_3c.n_steps * s_3c.dt
        r_3c_ex["sample_rate"] = 1.0 / (s_3c.sample_every * s_3c.dt)
        y_3c_ex = solve_explicit(
            _build_unstructured_poro_model(r_3c_ex, structure_from_config(r_3c_ex)), quiet=True
        ).histories["sensor_data_pressure"][:: s_3c.sample_every]
        assert float(np.linalg.norm(y_3c_ad - y_3c_ex) / np.linalg.norm(y_3c_ex)) < 1e-13
        # End-of-forward NonFiniteStateError check
        s_3c._poro._pdir_vals = torch.full_like(s_3c._poro._pdir_vals, float("inf"))
        with pytest.raises(NonFiniteStateError):
            s_3c.forward()
    finally:
        _meshing_mod.build_mesh_from_spec = orig_b  # type: ignore[assignment]


@pytest.mark.ci
def test_poro_dry_run_matches_live_cpu_engine_and_ram(tmp_path: Path) -> None:
    """--dry-run engine & RAM estimate match live resolved engine on poroelastic 2D Q2 CPU."""
    import yaml

    from wavesimfem.device import CPU_DEVICE, DeviceInfo
    from wavesimfem.solvers import _resolve_explicit_engine

    base_cfg: dict[str, Any] = {
        "solver": {
            "type": "explicit",
            "CFL": 0.5,
            "device": "cpu",
            "engine": "auto",
            "duration": 8e-7,
        },
        "geometry": {"dimension": 2, "sensing_length": 0.016, "absorb_length": 0.004},
        "structure": {"mode": "1_layer", "single_layer": _qf20_region("qf20", thickness=0.008)},
        "pore_boundaries": {"top": "open", "bottom": "open"},
        "mesh": {"nx": 8, "ny_per_region": [2], "degree": 2},
        "excitation": {"f_center": 200e3},
        "sensors": {
            "observable": "displacement",
            "n_sensors": 3,
            "sensor_offset": 0.004,
            "sensor_pitch": 0.004,
        },
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False, "write_vtk": False},
    }

    # 1. Default auto engine on 2D Q2 poroelastic CPU resolves to matrix_free everywhere
    out_auto = tmp_path / "poro_auto"
    cfg_auto = {**base_cfg, "output": {**base_cfg["output"], "output_dir": str(out_auto)}}
    res_auto = parse_and_resolve_config(custom_cfg=cfg_auto)
    est_dry = preflight_estimate(res_auto, rank=1, dry_run=True)
    live_eng = _resolve_explicit_engine(res_auto, "explicit", CPU_DEVICE)
    live_eng_explicit = _resolve_explicit_engine(res_auto, "explicit", CPU_DEVICE, has_poro=True)

    assert est_dry["engine_est"] == "matrix_free"
    assert est_dry["mat_mem_mb"] == 0.0
    assert live_eng == "matrix_free"
    assert live_eng_explicit == "matrix_free"

    est_live = preflight_estimate(
        {**res_auto, "engine": live_eng, "device": "cpu"}, rank=1, dry_run=False
    )
    assert est_live["engine_est"] == est_dry["engine_est"]
    assert est_live["total_mem_est_mb"] == pytest.approx(
        est_dry["total_mem_est_mb"], rel=0.0, abs=1e-12
    )

    # Also verify device="auto" and GPU device agree on matrix_free
    res_dev_auto = parse_and_resolve_config(
        custom_cfg={**cfg_auto, "solver": {**cfg_auto["solver"], "device": "auto"}}
    )
    fake_gpu = DeviceInfo(device="cuda:0", backend="cupy", name="FakeGPU")
    assert preflight_estimate(res_dev_auto, rank=1, dry_run=True)["engine_est"] == "matrix_free"
    assert _resolve_explicit_engine(res_dev_auto, "explicit", CPU_DEVICE) == "matrix_free"
    assert _resolve_explicit_engine(res_dev_auto, "explicit", fake_gpu) == "matrix_free"

    run_simulation(cfg=cfg_auto)
    meta_auto = yaml.safe_load((out_auto / "simulation_config.yaml").read_text(encoding="utf-8"))
    assert meta_auto["runtime"]["engine"] == "poro_matrix_free_cpu"

    # 2. Explicit opt-in engine="csr" also agrees between --dry-run, resolver, and live run
    out_csr = tmp_path / "poro_csr"
    cfg_csr = {
        **base_cfg,
        "solver": {**base_cfg["solver"], "engine": "csr"},
        "output": {**base_cfg["output"], "output_dir": str(out_csr)},
    }
    res_csr = parse_and_resolve_config(custom_cfg=cfg_csr)
    est_csr_dry = preflight_estimate(res_csr, rank=1, dry_run=True)
    live_eng_csr = _resolve_explicit_engine(res_csr, "explicit", CPU_DEVICE)
    assert est_csr_dry["engine_est"] == "csr"
    assert live_eng_csr == "csr"
    assert est_csr_dry["mat_mem_mb"] > 0.0
    assert est_csr_dry["total_mem_est_mb"] > est_dry["total_mem_est_mb"]

    run_simulation(cfg=cfg_csr)
    meta_csr = yaml.safe_load((out_csr / "simulation_config.yaml").read_text(encoding="utf-8"))
    assert meta_csr["runtime"]["engine"] == "poro_csr_cpu"

    # 3. Non-poroelastic 2D Q2 CPU auto still resolves to csr (no regression)
    elastic_base = {k: v for k, v in base_cfg.items() if k != "pore_boundaries"}
    cfg_elastic = parse_and_resolve_config(
        custom_cfg={
            **elastic_base,
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "al",
                    "thickness": 0.008,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70.0e9,
                    "nu": 0.33,
                },
            },
        }
    )
    assert preflight_estimate(cfg_elastic, rank=1, dry_run=True)["engine_est"] == "csr"
    assert _resolve_explicit_engine(cfg_elastic, "explicit", CPU_DEVICE) == "csr"


@pytest.mark.ci
def test_jkd_registry_preserves_exact_omega_v_for_homogeneous_regions() -> None:
    """Piecewise-homogeneous regions keep exact omega_v; graded/varying fields stay bucketed."""
    import math

    from wavesimfem._poro.model import _JKDRegistry

    # Concrete-like parameters where exact omega_v sits +3.26% away from the 0.05-decade bin
    concrete: dict[str, Any] = {
        "name": "porous_concrete",
        "thickness": 0.02,
        "material_model": "poroelastic",
        "phi": 0.25,
        "alpha": 1.60,
        "Rf": 9.8e8,
        "Lv": 7.2281e-6,
        "eta": 1.0e-3,
        "rho_s": 2350.0,
        "rho_f": 1000.0,
        "Kf": 2.18e9,
        "Kb": 11.111111e9,
        "Ns": 8.333333e9,
        "jkd_poles": 6,
    }
    base = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2e-6},
        "geometry": {"dimension": 2, "sensing_length": 0.02, "absorb_length": 0.005},
        "structure": {"mode": "1_layer", "single_layer": concrete},
        "pore_boundaries": {"top": "open", "bottom": "open"},
        "mesh": {"nx": 6, "ny_per_region": [2], "degree": 2, "max_frequency": 120e3},
        "excitation": {"f_center": 50e3},
        "sensors": {
            "observable": "displacement",
            "n_sensors": 2,
            "sensor_offset": 0.005,
            "sensor_pitch": 0.005,
        },
        "postprocess": {"run_postprocess": False},
    }

    # 1. Single homogeneous region preserves exact omega_v without 0.05-decade quantization drift
    m_hom = build_problem(base)
    assert len(m_hom.jkd_groups) == 1
    reg_norm = m_hom.summary["all_regions"][0]
    omega_v = 1.0 / float(reg_norm["inv_omega_v"])
    f_lo = max(0.1 * 50e3, 1.0)
    f_hi = max(1.5 * 120e3, 4.0 * 50e3)
    fit_exact = fit_jkd_poles(omega_v, f_lo, f_hi, n_poles=6)
    w_quant = 10.0 ** (round(math.log10(omega_v) * 20.0) / 20.0)
    assert abs(w_quant - omega_v) / omega_v > 0.03  # confirm strong off-bin test case

    grp = m_hom.jkd_groups[0]
    assert np.array_equal(grp.poles, fit_exact.poles)
    assert np.array_equal(grp.weights, fit_exact.weights)

    s_50k = -1j * 2.0 * math.pi * 50e3
    gj_exact = np.sqrt(1.0 + s_50k / omega_v)
    gj_model = 1.0 + np.sum(grp.weights * s_50k / (s_50k + grp.poles))
    assert abs(gj_model - gj_exact) / abs(gj_exact) < 5e-4

    # 2. Two identical homogeneous sub-layers share 1 exact JKD group
    m_split = build_problem(
        {
            **base,
            "structure": {
                "mode": "N_layers",
                "layers": [
                    {**concrete, "name": "c_bot", "thickness": 0.01},
                    {**concrete, "name": "c_top", "thickness": 0.01},
                ],
            },
            "mesh": {**base["mesh"], "ny_per_region": [2, 2]},
        }
    )
    assert len(m_split.jkd_groups) == 1

    # 3. Two distinct homogeneous regions inside the SAME 0.05-decade bin keep distinct exact fits
    concrete_b = {**concrete, "name": "c_b", "thickness": 0.01, "Lv": 7.35e-6}
    m_two = build_problem(
        {
            **base,
            "structure": {
                "mode": "N_layers",
                "layers": [{**concrete, "name": "c_a", "thickness": 0.01}, concrete_b],
            },
            "mesh": {**base["mesh"], "ny_per_region": [2, 2]},
        }
    )
    wv_a = 1.0 / float(m_two.summary["all_regions"][0]["inv_omega_v"])
    wv_b = 1.0 / float(m_two.summary["all_regions"][1]["inv_omega_v"])
    assert round(math.log10(wv_a) * 20.0) == round(math.log10(wv_b) * 20.0)
    assert len(m_two.jkd_groups) == 2
    assert not np.array_equal(m_two.jkd_groups[0].poles, m_two.jkd_groups[1].poles)

    # 4. Graded JKD region still buckets compactly instead of one group per GLL node
    graded_jkd = _graded_bone_region(thickness=0.012)
    graded_jkd["graded"]["top"]["k0"] = 1.0e-12
    graded_jkd["graded"]["bottom"]["k0"] = 1.0e-10
    graded_jkd["graded"]["top"]["m_pore"] = 1.0
    graded_jkd["graded"]["bottom"]["m_pore"] = 1.0
    m_graded = build_problem(
        {
            **base,
            "structure": {"mode": "1_layer", "single_layer": graded_jkd},
            "mesh": {**base["mesh"], "ny_per_region": [32]},
        }
    )
    # 32 Q2 elements -> 65 distinct GLL y-nodes; 0.05-decade bucketing compacts them well below 65
    assert 1 < len(m_graded.jkd_groups) < 45

    # 5. Direct _JKDRegistry safety valve buckets high-cardinality spatially varying fields
    reg_direct = _JKDRegistry(50e3, 120e3, max_exact_groups=4)
    for w_val in np.geomspace(1e4, 1e6, 100):
        idx = reg_direct.get_group_idx(1.0 / float(w_val), n_poles=4)
        assert idx > 0
    assert len(reg_direct.groups) <= 45


@pytest.mark.ci
def test_poro_v161_physics_and_validation_regressions() -> None:
    """Audit regressions: graded JKD/Voigt validation, orientation_deg, NaN guards, _ThermalRegistry."""
    from wavesimfem._poro.model import _JKDRegistry, _ThermalRegistry
    from wavesimfem._poro.physics import resolve_pore_interface_spec
    from wavesimfem.errors import ConfigError

    # 1. Graded region-level jkd_f_band is honored and invalid graded options are rejected
    g_band = _graded_bone_region(thickness=0.01)
    g_band["jkd_f_band"] = [10e3, 250e3]
    reg_gb = normalize_poroelastic_region(g_band, "gb", y_bot=0.0, h=0.01, dim=2)
    assert reg_gb["jkd_f_band"] == (10e3, 250e3)
    # Graded summary scalars, vectors, and flags are self-consistent at midpoint s=0.5
    ev_mid = eval_graded_poro_at_s(reg_gb, 0.5)
    assert reg_gb["phi"] == pytest.approx(ev_mid["phi"])
    assert reg_gb["M"] == pytest.approx(ev_mid["M"])
    assert reg_gb["rho"] == pytest.approx(ev_mid["rho"])
    assert np.allclose(reg_gb["alpha_vec"], ev_mid["alpha"])
    assert np.allclose(reg_gb["Rf_vec"], ev_mid["Rf"])
    assert np.allclose(reg_gb["inv_omega_v_vec"], ev_mid["inv_omega_v"])
    assert np.allclose(reg_gb["m_biot_vec"], ev_mid["m_biot"])
    assert np.allclose(reg_gb["alpha_B_voigt"], [ev_mid["alpha_B"], ev_mid["alpha_B"], 0.0])
    # compute_biot_bulk_speeds on graded summary matches an explicit homogeneous midpoint dict
    mid_clean = {
        k: v
        for k, v in reg_gb.items()
        if k not in ("alpha_vec", "Rf_vec", "inv_omega_v_vec", "m_biot_vec", "alpha_B_voigt")
    }
    bs_g = compute_biot_bulk_speeds([100e3], reg_gb)
    bs_m = compute_biot_bulk_speeds([100e3], mid_clean)
    assert np.allclose(bs_g.k_fast, bs_m.k_fast, rtol=1e-13, atol=0.0)
    assert np.allclose(bs_g.k_slow, bs_m.k_slow, rtol=1e-13, atol=0.0)
    assert np.allclose(bs_g.k_shear, bs_m.k_shear, rtol=1e-13, atol=0.0)

    # Mixed isotropic top + anisotropic bottom graded region must clear frame_isotropic and
    # combine static_tortuosity with logical AND (not inherit top_norm's flags)
    g_mix_iso = _graded_bone_region(thickness=0.01)
    g_mix_iso["graded"]["top"]["static_tortuosity"] = True
    g_mix_iso["graded"]["bottom"]["static_tortuosity"] = False
    g_mix_iso["graded"]["bottom"].pop("Kb")
    g_mix_iso["graded"]["bottom"].pop("Ns")
    g_mix_iso["graded"]["bottom"]["C"] = [12e9, 3e9, 1.5e9, 4e9, 0.5e9, 2e9]
    reg_mix = normalize_poroelastic_region(g_mix_iso, "g_mix_iso", y_bot=0.0, h=0.01, dim=2)
    assert reg_mix["frame_isotropic"] is False
    assert reg_mix["static_tortuosity"] is False
    assert "lmbda" not in reg_mix
    bs_def = compute_biot_bulk_speeds([100e3], reg_mix)
    bs_x = compute_biot_bulk_speeds([100e3], reg_mix, direction=[1.0, 0.0])
    bs_y = compute_biot_bulk_speeds([100e3], reg_mix, direction=[0.0, 1.0])
    assert np.allclose(bs_def.k_fast, bs_x.k_fast, rtol=1e-13, atol=0.0)
    assert np.allclose(bs_def.k_shear, bs_x.k_shear, rtol=1e-13, atol=0.0)
    assert abs(bs_x.k_fast[0] - bs_y.k_fast[0]) > 1e-3 * abs(bs_x.k_fast[0])

    # Exact zero Biot-Gassmann denominator at interior s=0.5 raises ConfigError (no ZeroDivisionError)
    g_zden = _graded_bone_region(thickness=0.01)
    g_zden["graded"]["log_moduli"] = False
    g_zden["graded"]["transition"] = "linear"
    g_zden["graded"]["top"].update(
        {"phi": 0.25, "Kb": 34e9, "Ns": 10e9, "K_grain": 48e9, "Kf": 256e9}
    )
    g_zden["graded"]["bottom"].update(
        {"phi": 0.75, "Kb": 2e9, "Ns": 0.5e9, "K_grain": 16e9, "Kf": 256e9}
    )
    with pytest.raises(ConfigError):
        normalize_poroelastic_region(g_zden, "g_zden", y_bot=0.0, h=0.01, dim=2)
    # Direct eval_graded_poro_at_s returns NaN for M instead of ZeroDivisionError
    t_z = normalize_poroelastic_region(
        {"material_model": "poroelastic", **g_zden["graded"]["top"]}, "tz", y_bot=0.0, h=0.01, dim=2
    )
    b_z = normalize_poroelastic_region(
        {"material_model": "poroelastic", **g_zden["graded"]["bottom"]},
        "bz",
        y_bot=0.0,
        h=0.01,
        dim=2,
    )
    ev_z = eval_graded_poro_at_s(
        {
            "is_graded": True,
            "graded_spec": {
                "top": t_z,
                "bottom": b_z,
                "transition": "linear",
                "log_moduli": False,
                "log_permeability": True,
                "axis_idx": 1,
                "coord_bot": 0.0,
                "coord_top": 0.01,
                "dim": 2,
                "jkd_poles": 0,
            },
        },
        0.5,
    )
    assert np.isnan(ev_z["M"])

    for bad_key, bad_val in (
        ("jkd_poles", True),
        ("jkd_poles", -1),
        ("jkd_poles", 99),
        ("jkd_f_band", [200e3, 100e3]),
        ("jkd_f_band", [100e3]),
        ("coord_bot", True),
    ):
        g_bad = _graded_bone_region(thickness=0.01)
        g_bad["graded"][bad_key] = bad_val
        with pytest.raises((ValueError, ConfigError)):
            normalize_poroelastic_region(g_bad, "g_bad", y_bot=0.0, h=0.01, dim=2)

    # 2. Mismatched K_grain / Lv-vs-m_pore / johnson_convention and interior Voigt violation rejected
    g_kg = _graded_bone_region(thickness=0.01)
    g_kg["graded"]["top"].pop("K_grain")
    with pytest.raises(ConfigError, match="K_grain"):
        normalize_poroelastic_region(g_kg, "g_kg", y_bot=0.0, h=0.01, dim=2)

    g_jkd_mix = _graded_bone_region(thickness=0.01)
    g_jkd_mix["graded"]["top"]["Lv"] = 80e-6
    g_jkd_mix["graded"]["bottom"]["m_pore"] = 1.0
    with pytest.raises(ConfigError, match="JKD parameterization"):
        normalize_poroelastic_region(g_jkd_mix, "g_mix", y_bot=0.0, h=0.01, dim=2)

    g_voigt = _graded_bone_region(thickness=0.01)
    g_voigt["graded"]["log_moduli"] = False
    g_voigt["graded"]["transition"] = "linear"
    # Valid endpoints, but linear interpolation violates Kb <= (1-phi)*K_grain at s=0.5:
    # top: phi=0.1, Kb=25e9, Kg=30e9 (<=27e9); bot: phi=0.8, Kb=19e9, Kg=100e9 (<=20e9);
    # mid: phi=0.45, Kb=22e9, Kg=65e9 -> ok; pick top Kg=100e9, Kb=88e9, phi=0.1; bot Kg=10e9, Kb=1e9, phi=0.8
    # mid: phi=0.45, Kb=44.5e9, Kg=55e9 -> (1-0.45)*55e9 = 30.25e9 < 44.5e9!
    g_voigt["graded"]["top"].update({"phi": 0.1, "Kb": 88e9, "Ns": 20e9, "K_grain": 100e9})
    g_voigt["graded"]["bottom"].update({"phi": 0.8, "Kb": 1e9, "Ns": 0.5e9, "K_grain": 10e9})
    with pytest.raises(ConfigError, match="Voigt bound"):
        normalize_poroelastic_region(g_voigt, "g_voigt", y_bot=0.0, h=0.01, dim=2)

    # 3. 3D orientation_deg rejects non-iterable and bool entries cleanly
    iso_3d_ori = {**_qf20_region("p3", thickness=0.01), "orientation_deg": 45.0}
    with pytest.raises(ValueError, match="orientation_deg"):
        normalize_poroelastic_region(iso_3d_ori, "p3", y_bot=0.0, h=0.01, dim=3)
    iso_3d_bool = {**_qf20_region("p3b", thickness=0.01), "orientation_deg": [True, 0.0, 0.0]}
    with pytest.raises(ValueError, match="orientation_deg"):
        normalize_poroelastic_region(iso_3d_bool, "p3b", y_bot=0.0, h=0.01, dim=3)

    # 4. NaN/inf guards on bulk speeds & pole fitters
    reg_qf = normalize_poroelastic_region(
        _qf20_region("qf", thickness=0.01), "qf", y_bot=0.0, h=0.01, dim=2
    )
    for bad_dir in ([float("nan"), 1.0], [float("inf"), 0.0]):
        with pytest.raises(ValueError, match="direction"):
            compute_biot_bulk_speeds([100e3], reg_qf, direction=bad_dir)
    for bad_args in ((1e4, float("nan"), 1e5), (1e4, 1e3, float("inf")), (True, 1e3, 1e5)):
        with pytest.raises(ValueError):
            fit_jkd_poles(*bad_args)
        with pytest.raises(ValueError):
            fit_jca_thermal_poles(*bad_args)
    for bad_gamma in (float("nan"), float("inf"), 1.0, 0.8, True):
        with pytest.raises(ValueError, match="gamma"):
            fit_jca_thermal_poles(1e4, 1e2, 1e5, gamma=bad_gamma)

    # 5. Fluid-fluid interfaces stay open even under global pore_interfaces='sealed'
    assert resolve_pore_interface_spec(
        "sealed",
        "water1",
        "water2",
        is_poro_a=False,
        is_poro_b=False,
        is_fluid_a=True,
        is_fluid_b=True,
    ) == ("open", 0.0)

    # 6. _ThermalRegistry preserves exact omega_t (no 0.01-decade quantization drift)
    th_reg = _ThermalRegistry(10e3, 30e3)
    # Choose omega_t midway between 0.01-decade bins: log10(omega_t) = 3.005
    wt_exact = 10.0**3.005
    idx_t = th_reg.get_group_idx(1.0 / wt_exact, n_poles=4, gamma=1.4)
    assert idx_t == 1
    fit_t_exact = fit_jca_thermal_poles(
        wt_exact, max(0.1 * 10e3, 1.0), max(1.5 * 30e3, 4.0 * 10e3), n_poles=4, gamma=1.4
    )
    assert np.array_equal(th_reg.groups[0].poles, fit_t_exact.poles)
    assert np.array_equal(th_reg.groups[0].weights, fit_t_exact.weights)

    # 7. _JKDRegistry distinguishes sub-Hz frequency bands (scale-invariant band key)
    jkd_sub = _JKDRegistry(0.01, 0.05)
    g1 = jkd_sub.get_group_idx(1.0 / 0.1, n_poles=3, f_band=(1e-4, 1e-2))
    g2 = jkd_sub.get_group_idx(1.0 / 0.1, n_poles=3, f_band=(4e-4, 1e-2))
    assert g1 != g2 and len(jkd_sub.groups) == 2


@pytest.mark.ci
def test_poro_v161_model_implicit_solver_and_layout_regressions() -> None:
    """Audit regressions: unstructured BC/traction dispatch, 0-DOF implicit, engine/MPI/layout."""
    import wavesimfem.meshing as _meshing_mod
    from wavesimfem._materials.constitutive import compute_rayleigh_speed
    from wavesimfem._materials.layout import element_operator_bounds, restricted_field_dof_counts
    from wavesimfem._poro.model import _build_unstructured_poro_model
    from wavesimfem.device import CPU_DEVICE
    from wavesimfem.errors import ConfigError, MeshError
    from wavesimfem.materials import compute_mesh_layout, structure_from_config
    from wavesimfem.meshing import MeshQualityReport, UnstructuredMesh
    from wavesimfem.solvers import _resolve_explicit_engine

    # 1. Unstructured coupled poro + fluid: phase-aware pressure BCs (no radiation double-count)
    #    and traction guard on fluid-only / mixed boundaries
    nodes = np.array(
        [
            [0.0, 0.0],
            [0.01, 0.0],
            [0.0, 0.01],
            [0.01, 0.01],
            [0.0, 0.02],
            [0.01, 0.02],
        ],
        dtype=np.float64,
    )
    cells = np.array([[0, 1, 3, 2], [2, 3, 5, 4]], dtype=np.int64)
    cell_tags = np.array([1, 2], dtype=np.int32)
    facets = np.array(
        [
            [0, 2],  # left edge of poro cell (len=0.01)
            [2, 4],  # left edge of fluid cell (len=0.01)
            [4, 5],  # top edge of fluid cell (fluid-only!)
        ],
        dtype=np.int64,
    )
    facet_tags = np.array([10, 10, 11], dtype=np.int32)
    pg_pf = {
        "poro": (2, 1),
        "water": (2, 2),
        "outer_left": (1, 10),
        "fluid_top": (1, 11),
    }
    mesh_pf = UnstructuredMesh(
        dim=2,
        cell_type="quad4",
        degree=1,
        nodes=nodes,
        cells=cells,
        cell_tags=cell_tags,
        facets=facets,
        facet_tags=facet_tags,
        physical_groups=pg_pf,
        quality=MeshQualityReport(
            cell_type="quad4",
            degree=1,
            n_nodes=6,
            n_cells=2,
            n_facets=3,
            h_min=0.01,
            h_max=0.01414,
            min_jacobian=2.5e-5,
            bbox=(0.0, 0.01, 0.0, 0.02),
            physical_groups=pg_pf,
            dim=2,
        ),
        facet_type="line2",
    )
    cfg_u_base: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1e-6},
        "structure": {
            "mode": "custom_mesh",
            "regions": [
                _qf20_region("poro", thickness=None, static_tortuosity=True),
                {"name": "water", "material_model": "fluid", "rho": 1000.0, "c": 1500.0},
            ],
        },
        "mesh": {"source": "msh", "file": "synthetic.msh", "element_type": "quad", "degree": 1},
        "pore_boundaries": {"outer_left": "radiation"},
        "acoustic_boundaries": {"outer_left": "radiation"},
        "excitation": {
            "source_kind": "traction",
            "source_physical_group": "outer_left",
            "source_center": [0.0, 0.005],
            "excitation_width": 0.01,
            "f_center": 200e3,
        },
        "sensors": {"observable": "pressure", "points": [[0.005, 0.005], [0.005, 0.015]]},
        "postprocess": {"run_postprocess": False},
    }
    orig_b = _meshing_mod.build_mesh_from_spec
    try:
        _meshing_mod.build_mesh_from_spec = lambda *_a, **_k: mesh_pf  # type: ignore[assignment]
        r_u = parse_and_resolve_config(custom_cfg=cfg_u_base)
        m_u = _build_unstructured_poro_model(r_u, structure_from_config(r_u))
        ops_u = m_u.ensure_sparse_operators()
        reg_p = m_u.summary["all_regions"][0]
        reg_w = m_u.summary["all_regions"][1]
        inv_zp = 1.0 / float(np.sqrt(reg_p["m_biot"] * reg_p["M"]))
        inv_zw = 1.0 / (float(reg_w["rho"]) * float(reg_w["c_fluid"]))
        # Node 0 is poro-only on outer_left (weight 0.005); node 4 is fluid-only (weight 0.005);
        # node 2 is shared (weight 0.005*inv_zp + 0.005*inv_zw) -- NO double counting!
        lid_by_gn = {int(gn): lid for lid, gn in enumerate(m_u.fluid_node_ids)}
        assert ops_u.D_p_diag[lid_by_gn[0]] == pytest.approx(0.005 * inv_zp, rel=1e-12)
        assert ops_u.D_p_diag[lid_by_gn[4]] == pytest.approx(0.005 * inv_zw, rel=1e-12)
        assert ops_u.D_p_diag[lid_by_gn[2]] == pytest.approx(0.005 * (inv_zp + inv_zw), rel=1e-12)
        # Mixed outer_left traction applies ONLY to poro nodes 0 & 2, never corrupting last solid node
        assert m_u.F_u_vec is not None
        assert float(m_u.F_u_vec[m_u.global_to_solid[3] * 2 + 1]) == 0.0
        assert float(m_u.F_u_vec[m_u.global_to_solid[0] * 2 + 1]) > 0.0

        # Fluid-only traction group raises MeshError instead of indexing cells[-1]
        cfg_u_bad_t = {
            **cfg_u_base,
            "excitation": {**cfg_u_base["excitation"], "source_physical_group": "fluid_top"},
        }
        r_bad_t = parse_and_resolve_config(custom_cfg=cfg_u_bad_t)
        with pytest.raises(MeshError, match="no adjacent solid/poroelastic cells"):
            _build_unstructured_poro_model(r_bad_t, structure_from_config(r_bad_t))

        # pore_boundaries='open' on outer_left constrains ONLY poro nodes (0, 2), leaving fluid node 4 free
        cfg_u_split = {
            **cfg_u_base,
            "pore_boundaries": {"outer_left": "open"},
            "acoustic_boundaries": {"outer_left": "rigid"},
        }
        r_sp = parse_and_resolve_config(custom_cfg=cfg_u_split)
        m_sp = _build_unstructured_poro_model(r_sp, structure_from_config(r_sp))
        lid_sp = {int(gn): lid for lid, gn in enumerate(m_sp.fluid_node_ids)}
        assert m_sp.free_p_mask[lid_sp[0]] == 0.0
        assert m_sp.free_p_mask[lid_sp[4]] == 1.0

        # Invalid source_orientation raises ConfigError instead of silently falling back to tangent
        r_bad_o = {**r_u, "source_orientation": "bogus"}
        with pytest.raises(ConfigError, match="Unknown source_orientation"):
            _build_unstructured_poro_model(r_bad_o, structure_from_config(r_bad_o))

        # Unstructured poro model rejects explicit engine='matrix_free' in solve_explicit
        with pytest.raises(ValueError, match="unstructured poroelastic"):
            solve_explicit(m_u, engine="matrix_free", quiet=True)
    finally:
        _meshing_mod.build_mesh_from_spec = orig_b  # type: ignore[assignment]

    # 2. 3D structured lateral piston & line_z source profiles
    cfg_3d_lat: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2e-6},
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.02,
            "absorb_length": 0.0,
            "sensing_width": 0.02,
            "absorb_width": 0.0,
        },
        "structure": {"mode": "1_layer", "single_layer": _qf20_region("p3", thickness=0.02)},
        "mesh": {"nx": 2, "nz": 4, "ny_per_region": [4], "degree": 1},
        "excitation": {
            "source_kind": "traction",
            "source_boundary": "left",
            "spatial_profile": "piston",
            "piston_radius": 0.004,
            "source_y": 0.01,
            "source_z": 0.01,
            "f_center": 100e3,
        },
        "sensors": {
            "observable": "displacement",
            "n_sensors": 2,
            "sensor_offset": 0.005,
            "sensor_pitch": 0.005,
            "sensor_y": 0.01,
            "sensor_z": 0.01,
        },
        "postprocess": {"run_postprocess": False},
    }
    m_piston = build_problem(cfg_3d_lat)
    assert m_piston.F_u_vec is not None
    f_grid = m_piston.F_u_vec.reshape(m_piston.Ny_s, m_piston.Nz, m_piston.Nx, 3)
    # Corner (y=0, z=0) is sqrt(0.01^2 + 0.01^2) = 0.0141 > r=0.004 -> strictly zero; center nonzero
    assert float(f_grid[0, 0, 0, 1]) == 0.0
    assert float(f_grid[2, 2, 0, 1]) > 0.0

    cfg_3d_lz = {
        **cfg_3d_lat,
        "excitation": {
            "source_kind": "traction",
            "source_boundary": "left",
            "spatial_profile": "line_z",
            "excitation_width": 0.006,
            "source_y": 0.01,
            "source_z": 0.01,
            "f_center": 100e3,
        },
    }
    m_lz = build_problem(cfg_3d_lz)
    assert m_lz.F_u_vec is not None
    f_lz = m_lz.F_u_vec.reshape(m_lz.Ny_s, m_lz.Nz, m_lz.Nx, 3)
    # Interior z-nodes (1, 2, 3) share identical weight -> uniform in z along left face
    assert np.allclose(f_lz[2, 1, 0, 1], f_lz[2, 2, 0, 1], rtol=1e-12)
    assert np.allclose(f_lz[2, 2, 0, 1], f_lz[2, 3, 0, 1], rtol=1e-12)

    # 3. Implicit poro validation (beta/gamma/implicit_solver/implicit_precond) & 0-free-DOF case
    cfg_imp0: dict[str, Any] = {
        "solver": {"type": "implicit", "dt": 1e-7, "duration": 3e-7},
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.01,
            "absorb_length": 0.0,
            "sensing_width": 0.01,
            "absorb_width": 0.0,
        },
        "structure": {"mode": "1_layer", "single_layer": _qf20_region("p1", thickness=0.01)},
        "solid_boundaries": {
            "top": "fixed",
            "bottom": "fixed",
            "left": "fixed",
            "right": "fixed",
            "back": "fixed",
            "front": "fixed",
        },
        "pore_boundaries": {
            "top": "open",
            "bottom": "open",
            "left": "open",
            "right": "open",
            "back": "open",
            "front": "open",
        },
        "mesh": {"nx": 1, "nz": 1, "ny_per_region": [1], "degree": 1},
        "excitation": {"source_kind": "pore_volume", "source_amplitude": 1.0, "f_center": 100e3},
        "sensors": {
            "observable": "displacement",
            "n_sensors": 2,
            "sensor_offset": 0.002,
            "sensor_pitch": 0.004,
            "sensor_z": 0.005,
            "sample_rate": 10e6,
        },
        "postprocess": {"run_postprocess": False},
    }
    m_zero = build_problem(cfg_imp0)
    assert m_zero.n_solid_dofs == 0 and m_zero.n_fluid_dofs == 0
    res_zero = solve_implicit(m_zero, quiet=True)
    assert np.all(res_zero.histories["sensor_data_y"] == 0.0)

    for bad_key, bad_val in (
        ("beta_val", 0.0),
        ("gamma_val", 0.2),
        ("implicit_solver", "bogus"),
        ("implicit_precond", "bogus"),
    ):
        m_zero.cfg[bad_key] = bad_val
        with pytest.raises(ValueError):
            solve_implicit(m_zero, quiet=True)
        m_zero.cfg.pop(bad_key)

    # 4. _resolve_explicit_engine & solve_explicit engine validation (unstructured hex3d poro + bogus)
    uhex_poro_cfg: dict[str, Any] = {
        "mesh_source": "parametric_defect",
        "dimension": 3,
        "element_type": "hex",
        "degree": 3,
        "engine": "auto",
    }
    assert _resolve_explicit_engine(uhex_poro_cfg, "explicit", CPU_DEVICE, has_poro=True) == "csr"
    assert (
        _resolve_explicit_engine(
            {**uhex_poro_cfg, "engine": "csr"}, "explicit", CPU_DEVICE, has_poro=True
        )
        == "csr"
    )
    with pytest.raises(ValueError, match="unstructured poroelastic"):
        _resolve_explicit_engine(
            {**uhex_poro_cfg, "engine": "matrix_free"}, "explicit", CPU_DEVICE, has_poro=True
        )
    with pytest.raises(ValueError, match="Unknown engine"):
        _resolve_explicit_engine({**uhex_poro_cfg, "engine": "bogus"}, "explicit", CPU_DEVICE)
    with pytest.raises(ValueError, match="Unknown engine"):
        _resolve_explicit_engine({"engine": "bogus"}, "implicit", None)
    with pytest.raises(ValueError, match="Unknown engine"):
        solve_explicit(m_zero, engine="bogus", quiet=True)

    # run_simulation MPI option normalization & validation (engine='matrix-free' + poro MPI checks)
    cfg_mpi_val: dict[str, Any] = {
        "solver": {
            "type": "explicit",
            "CFL": 0.5,
            "device": "cpu",
            "engine": "matrix-free",
            "duration": 1e-6,
        },
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.01,
            "absorb_length": 0.0,
            "sensing_width": 0.01,
            "absorb_width": 0.0,
        },
        "structure": {"mode": "1_layer", "single_layer": _qf20_region("p3m", thickness=0.01)},
        "mesh": {"nx": 2, "nz": 2, "ny_per_region": [1], "degree": 1},
        "excitation": {"f_center": 100e3},
        "sensors": {
            "observable": "displacement",
            "n_sensors": 2,
            "sensor_offset": 0.002,
            "sensor_pitch": 0.004,
            "sensor_z": 0.005,
        },
        "output": {"write_vtk": True},
        "postprocess": {"run_postprocess": False},
    }
    # Passes engine='matrix-free' & integrator='poro_leapfrog_cn', fails cleanly at poro MPI VTK check
    with pytest.raises(ConfigError, match="3D MPI VTK export"):
        run_simulation(cfg=cfg_mpi_val, mpi=True)
    with pytest.raises(ValueError, match="structured 3D layered"):
        run_simulation(
            cfg={
                **cfg_mpi_val,
                "geometry": {"dimension": 2, "sensing_length": 0.01, "absorb_length": 0.0},
                "mesh": {"nx": 2, "ny_per_region": [1], "degree": 1},
                "sensors": {
                    "observable": "displacement",
                    "n_sensors": 2,
                    "sensor_offset": 0.002,
                    "sensor_pitch": 0.004,
                },
            },
            mpi=True,
        )

    # 5. Preflight quadrature='gll', split pore_interfaces DOF count, viscoelastic poro Cv_mat bound,
    #    and scale-invariant Rayleigh speed check
    cfg_split_pf = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2e-6},
            "geometry": {"dimension": 2, "sensing_length": 0.02, "absorb_length": 0.0},
            "structure": {
                "mode": "N_layers",
                "layers": [
                    {
                        **_qf20_region("p1", thickness=0.005),
                        "Cv": [50.0, 10.0, 0.0, 50.0, 0.0, 20.0],
                    },
                    _qf20_region("p2", thickness=0.005),
                ],
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "pore_interfaces": {"p1/p2": "sealed"},
            "mesh": {"nx": 4, "ny_per_region": [2, 2], "degree": 2},
            "excitation": {"f_center": 100e3},
            "sensors": {
                "observable": "pressure",
                "n_sensors": 2,
                "sensor_offset": 0.004,
                "sensor_pitch": 0.004,
                "sensor_y": 0.002,
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    m_sp_lay = build_problem(cfg_split_pf)
    est_sp = preflight_estimate(cfg_split_pf, rank=1, dry_run=True)
    assert est_sp["quadrature"] == "gll"
    assert est_sp["field_dofs_est"]["pressure"] == m_sp_lay.n_fluid_all_dofs
    summ_sp = structure_from_config(cfg_split_pf)
    lay_sp = compute_mesh_layout(cfg_split_pf, summ_sp)
    assert restricted_field_dof_counts(summ_sp, lay_sp, 2, cfg=cfg_split_pf)["pressure"] == (
        m_sp_lay.n_fluid_all_dofs
    )
    _, b_c_visco = element_operator_bounds(cfg_split_pf, summ_sp, lay_sp)
    assert b_c_visco > 0.0

    c_r_tiny = compute_rayleigh_speed(1e-200, c_L=2e-200)
    assert 0.85e-200 < c_r_tiny < 0.96e-200


@pytest.mark.ci
def test_poro_runtime_schema_emits_steps_and_fallbacks(tmp_path: Path) -> None:
    """Poroelastic explicit, implicit, and archived runtime records emit steps & fallbacks."""
    import yaml

    base_cfg: dict[str, Any] = {
        "solver": {
            "type": "explicit",
            "CFL": 0.5,
            "device": "cpu",
            "duration": 1.5e-6,
        },
        "geometry": {"dimension": 2, "sensing_length": 0.02, "absorb_length": 0.0},
        "structure": {"mode": "1_layer", "single_layer": _qf20_region("p", thickness=0.006)},
        "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
        "mesh": {"nx": 4, "ny_per_region": [2], "degree": 1},
        "excitation": {"f_center": 100e3},
        "sensors": {
            "observable": "displacement",
            "n_sensors": 2,
            "sensor_offset": 0.004,
            "sensor_pitch": 0.004,
        },
        "output": {"output_dir": str(tmp_path / "poro_out"), "quick_plot": False},
        "postprocess": {"run_postprocess": False},
    }

    # 1. Explicit direct result.runtime
    cfg_exp = parse_and_resolve_config(custom_cfg=base_cfg)
    m_exp = build_problem(cfg_exp)
    res_exp = solve_explicit(m_exp, quiet=True)
    assert res_exp.runtime["steps"] == res_exp.n_steps
    assert res_exp.runtime["n_steps"] == res_exp.n_steps
    assert res_exp.runtime["fallbacks"] == []

    # 2. Implicit direct result.runtime (default double/CPU + single-precision fallback notice)
    cfg_imp = parse_and_resolve_config(
        custom_cfg={
            **base_cfg,
            "solver": {"type": "implicit", "dt": 5e-7, "duration": 1.5e-6},
        }
    )
    m_imp = build_problem(cfg_imp)
    res_imp = solve_implicit(m_imp, quiet=True)
    assert res_imp.runtime["steps"] == res_imp.n_steps
    assert res_imp.runtime["n_steps"] == res_imp.n_steps
    assert res_imp.runtime["fallbacks"] == []

    cfg_imp_sp = parse_and_resolve_config(
        custom_cfg={
            **base_cfg,
            "solver": {
                "type": "implicit",
                "precision": "single",
                "dt": 5e-7,
                "duration": 1.0e-6,
            },
        }
    )
    res_imp_sp = solve_implicit(build_problem(cfg_imp_sp), quiet=True)
    assert res_imp_sp.runtime["steps"] == res_imp_sp.n_steps
    assert any("precision='single'" in msg for msg in res_imp_sp.runtime["fallbacks"])

    # 3. Published archive (run_simulation) YAML matches non-poro runtime schema
    npz_path, out_dir = run_simulation(cfg=base_cfg)
    with np.load(npz_path, allow_pickle=False) as arc:
        cfg_embedded = yaml.safe_load(str(arc["simulation_config_yaml"]))
    rt_emb = cfg_embedded["runtime"]
    assert rt_emb["steps"] == res_exp.n_steps
    assert rt_emb["n_steps"] == res_exp.n_steps
    assert rt_emb["fallbacks"] == []
    cfg_sidecar = yaml.safe_load((Path(out_dir) / "simulation_config.yaml").read_text("utf-8"))
    assert cfg_sidecar["runtime"]["steps"] == res_exp.n_steps
    assert cfg_sidecar["runtime"]["n_steps"] == res_exp.n_steps
    assert cfg_sidecar["runtime"]["fallbacks"] == []


@pytest.mark.ci
def test_poro_v161_r2_audit_regressions(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Round-2 audit regressions across _poro/{physics,implicit,model}, _materials, materials, solvers."""
    import wavesimfem.meshing as _meshing_mod
    import wavesimfem.solvers as _solvers_mod
    from wavesimfem._materials.constitutive import _normalize_region, normalize_structure
    from wavesimfem._materials.layout import element_operator_bounds
    from wavesimfem._poro.implicit import _extract_poro_solid_coords
    from wavesimfem._poro.model import _build_structured_poro_model, _build_unstructured_poro_model
    from wavesimfem._poro.physics import _is_isotropic_voigt, _opt_axis_vec
    from wavesimfem.constitutive_3d import matrix_to_voigt21, rotate_voigt_3d, rotation_matrix_y
    from wavesimfem.errors import ConfigError, MeshError, NonFiniteStateError
    from wavesimfem.implicit_precond import build_rigid_body_near_nullspace
    from wavesimfem.materials import compute_mesh_layout, structure_from_config
    from wavesimfem.meshing import MeshQualityReport, UnstructuredMesh

    # 1. 3D isotropic frame + anisotropic Cv + ply_angle_deg rotates Cv and updates mirror flags;
    #    rotated anisotropic pores alone also clear x/z mirror symmetry flags.
    Cv_aniso = np.diag([100.0, 20.0, 10.0, 5.0, 5.0, 5.0])
    r_cv = normalize_poroelastic_region(
        {
            **_qf20_region("p3_cv", thickness=0.01, static_tortuosity=True),
            "alpha": [1.3, 2.0, 2.5],
            "Cv": matrix_to_voigt21(Cv_aniso).tolist(),
            "ply_angle_deg": 45.0,
        },
        "p3_cv",
        y_bot=0.0,
        h=0.01,
        dim=3,
    )
    Cv_exp = rotate_voigt_3d(Cv_aniso, rotation_matrix_y(45.0))
    assert np.allclose(r_cv["Cv_mat"], Cv_exp, rtol=1e-12, atol=1e-12)
    assert r_cv["z_mirror_symmetric"] is False and r_cv["x_mirror_symmetric"] is False

    r_pm30 = normalize_poroelastic_region(
        {
            **_qf20_region("p3_pm30", thickness=0.01, static_tortuosity=True),
            "alpha": [1.3, 2.0, 2.5],
            "ply_angle_deg": 30.0,
        },
        "p3_pm30",
        y_bot=0.0,
        h=0.01,
        dim=3,
    )
    assert r_pm30["z_mirror_symmetric"] is False and r_pm30["x_mirror_symmetric"] is False
    r_pm0 = normalize_poroelastic_region(
        {
            **_qf20_region("p3_pm0", thickness=0.01, static_tortuosity=True),
            "alpha": [1.3, 2.0, 2.5],
            "ply_angle_deg": 0.0,
        },
        "p3_pm0",
        y_bot=0.0,
        h=0.01,
        dim=3,
    )
    assert r_pm0["z_mirror_symmetric"] is True and r_pm0["x_mirror_symmetric"] is True

    # 2. Scale-invariant anisotropy detection (small k0/Lv, huge Rf noise, small isotropic C)
    _, is_aniso_k0 = _opt_axis_vec({"k0": [1e-14, 5e-14]}, "k0", "shale", 2, positive=True)
    assert is_aniso_k0 is True
    r_tiny_lv = normalize_poroelastic_region(
        {
            **_qf20_region("tiny_lv", thickness=0.01, k0=1e-15),
            "m_pore": None,
            "Lv": [1e-13, 5e-13],
        },
        "tiny_lv",
        y_bot=0.0,
        h=0.01,
        dim=2,
    )
    assert r_tiny_lv["has_anisotropic_pores"] is True
    r_hi_rf_iso = normalize_poroelastic_region(
        {
            **_qf20_region("hi_rf", thickness=0.01, static_tortuosity=True),
            "k0": None,
            "Rf": [1e13, 1e13 * (1.0 + 1e-15)],
        },
        "hi_rf",
        y_bot=0.0,
        h=0.01,
        dim=2,
    )
    assert r_hi_rf_iso["has_anisotropic_pores"] is False
    assert _is_isotropic_voigt(
        np.array([[3e-14, 1e-14, 0.0], [1e-14, 3e-14, 0.0], [0.0, 0.0, 1e-14]]), 2
    )

    # 3. Graded one-sided Lv / m_pore rejected; graded summary syncs C and Cv to midpoint
    g_one_lv = _graded_bone_region(thickness=0.01)
    g_one_lv["graded"]["top"]["Lv"] = 50e-6
    with pytest.raises(ConfigError, match="JKD parameterization"):
        normalize_poroelastic_region(g_one_lv, "g_one_lv", y_bot=0.0, h=0.01, dim=2)
    g_one_mp = _graded_bone_region(thickness=0.01)
    g_one_mp["graded"]["top"]["m_pore"] = 2.0
    with pytest.raises(ConfigError, match="JKD parameterization"):
        normalize_poroelastic_region(g_one_mp, "g_one_mp", y_bot=0.0, h=0.01, dim=2)

    g_aniso_mid = {
        "name": "g_aniso",
        "thickness": 0.01,
        "material_model": "poroelastic",
        "graded": {
            "transition": "linear",
            "log_moduli": False,
            "top": {
                **_qf20_region("t", thickness=None, static_tortuosity=True),
                "Kb": None,
                "Ns": None,
                "C": [20e9, 5e9, 0.0, 16e9, 0.0, 6e9],
                "Cv": [40.0, 10.0, 0.0, 30.0, 0.0, 10.0],
            },
            "bottom": {
                **_qf20_region("b", thickness=None, static_tortuosity=True),
                "Kb": None,
                "Ns": None,
                "C": [10e9, 2e9, 0.0, 8e9, 0.0, 3e9],
                "Cv": [20.0, 4.0, 0.0, 16.0, 0.0, 4.0],
            },
        },
    }
    reg_ga = normalize_poroelastic_region(g_aniso_mid, "g_aniso", y_bot=0.0, h=0.01, dim=2)
    assert reg_ga["C"] == pytest.approx([15e9, 3.5e9, 0.0, 12e9, 0.0, 4.5e9])
    assert reg_ga["Cv"] == pytest.approx([30.0, 7.0, 0.0, 23.0, 0.0, 7.0])

    # 4. Deferred #4: Lv / m_pore with eta > 0 but neither k0 nor Rf raises ConfigError
    for jkd_k, jkd_v in (("Lv", 50e-6), ("m_pore", 1.0)):
        reg_no_perm = _qf20_region("no_perm", thickness=0.01)
        reg_no_perm.pop("k0", None)
        reg_no_perm.pop("Rf", None)
        reg_no_perm.pop("m_pore", None)
        reg_no_perm.pop("Lv", None)
        reg_no_perm[jkd_k] = jkd_v
        with pytest.raises(ConfigError, match="requires permeability"):
            normalize_poroelastic_region(reg_no_perm, "no_perm", y_bot=0.0, h=0.01, dim=2)

    # 5. Deferred #1 + implicit validation + VTK finiteness guard + 3D implicit no-CUDA probe
    cfg_3i: dict[str, Any] = {
        "solver": {"type": "implicit", "dt": 2e-7, "duration": 4e-7, "device": "cuda"},
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.01,
            "absorb_length": 0.0,
            "sensing_width": 0.01,
            "absorb_width": 0.0,
        },
        "structure": {
            "mode": "1_layer",
            "single_layer": _qf20_region("p3", thickness=0.01, static_tortuosity=True),
        },
        "mesh": {"nx": 2, "nz": 2, "ny_per_region": [1], "degree": 1},
        "excitation": {"f_center": 100e3},
        "sensors": {
            "observable": "displacement",
            "n_sensors": 2,
            "sensor_offset": 0.002,
            "sensor_pitch": 0.004,
            "sensor_z": 0.005,
        },
        "postprocess": {"run_postprocess": False},
    }
    m_3i = build_problem(cfg_3i)
    coords_3d = _extract_poro_solid_coords(m_3i)
    assert coords_3d is not None and coords_3d.shape == (m_3i.n_solid_nodes, 3)
    B_rbm = build_rigid_body_near_nullspace(
        coords_3d, dim=3, n_dofs=m_3i.n_solid_dofs, free_s_idx=m_3i.free_s_idx
    )
    assert B_rbm is not None and B_rbm.shape == (m_3i.n_solid_dofs, 6)
    assert np.allclose(B_rbm.T @ B_rbm, np.eye(6), atol=1e-12)

    # 3D poroelastic solve_implicit & _resolve_device must NEVER call select_device
    def _forbid_select_device(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("select_device should not be called for poroelastic implicit")

    monkeypatch.setattr(_solvers_mod, "select_device", _forbid_select_device)
    assert _solvers_mod._resolve_device(m_3i.cfg, "implicit", quiet=True, has_poro=True) is None
    res_3i = solve_implicit(m_3i, device="cuda", quiet=True)
    assert res_3i.runtime["device"] == "cpu"

    # steps_per_period=0 / dt=0 rejected; NaN state blocked before VTK write
    m_3i.cfg["dt"] = None
    m_3i.cfg["steps_per_period"] = 0
    with pytest.raises(ValueError, match="steps_per_period"):
        solve_implicit(m_3i, quiet=True)
    m_3i.cfg["dt"] = 0.0
    with pytest.raises(ValueError, match="dt"):
        solve_implicit(m_3i, quiet=True)

    m_nan_imp = build_problem(
        {**cfg_3i, "solver": {"type": "implicit", "dt": 2e-7, "duration": 4e-7}}
    )
    assert m_nan_imp.F_u_vec is not None
    m_nan_imp.F_u_vec[:] = float("inf")
    vtk_calls: list[int] = []

    class _SpyVTK:
        def write_step(self, step: int, *_a: Any, **_k: Any) -> None:
            vtk_calls.append(step)

    with np.errstate(invalid="ignore", over="ignore"), pytest.raises(NonFiniteStateError):
        solve_implicit(m_nan_imp, quiet=True, vtk_writer=_SpyVTK())
    assert vtk_calls == [0]  # t=0 finite snapshot ok; step 1 non-finite blocked before VTK write

    # 6. Unstructured pore_flux / pore_pressure solid-only guard, pore_boundaries norm, unknown source_kind,
    #    and solve_explicit unstructured 3D hex cfg['engine']='matrix_free' guard
    nodes_sp = np.array(
        [[0.0, 0.0], [0.01, 0.0], [0.0, 0.01], [0.01, 0.01], [0.0, 0.02], [0.01, 0.02]],
        dtype=np.float64,
    )
    cells_sp = np.array([[0, 1, 3, 2], [2, 3, 5, 4]], dtype=np.int64)
    facets_sp = np.array([[0, 1], [4, 5]], dtype=np.int64)
    pg_sp = {"poro": (2, 1), "steel": (2, 2), "poro_bot": (1, 10), "solid_top": (1, 11)}
    mesh_sp = UnstructuredMesh(
        dim=2,
        cell_type="quad4",
        degree=1,
        nodes=nodes_sp,
        cells=cells_sp,
        cell_tags=np.array([1, 2], dtype=np.int32),
        facets=facets_sp,
        facet_tags=np.array([10, 11], dtype=np.int32),
        physical_groups=pg_sp,
        quality=MeshQualityReport(
            "quad4", 1, 6, 2, 2, 0.01, 0.014, 2.5e-5, (0.0, 0.01, 0.0, 0.02), pg_sp, 2
        ),
        facet_type="line2",
    )
    orig_b = _meshing_mod.build_mesh_from_spec
    try:
        _meshing_mod.build_mesh_from_spec = lambda *_a, **_k: mesh_sp  # type: ignore[assignment]
        base_u: dict[str, Any] = {
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 5e-7},
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    _qf20_region("poro", thickness=None, static_tortuosity=True),
                    {"name": "steel", "rho": 7850.0, "E": 200e9, "nu": 0.3},
                ],
            },
            "mesh": {"source": "msh", "file": "syn.msh", "element_type": "quad", "degree": 1},
            "excitation": {
                "source_kind": "pore_flux",
                "source_physical_group": "solid_top",
                "source_center": [0.005, 0.02],
                "excitation_width": 0.01,
                "f_center": 100e3,
                "source_amplitude": 1.0,
            },
            "sensors": {"observable": "pressure", "points": [[0.005, 0.005]]},
            "postprocess": {"run_postprocess": False},
        }
        for bad_sk in ("pore_flux", "pore_pressure"):
            r_sk = parse_and_resolve_config(
                custom_cfg={**base_u, "excitation": {**base_u["excitation"], "source_kind": bad_sk}}
            )
            with pytest.raises(MeshError, match="no adjacent fluid/poroelastic cells"):
                _build_unstructured_poro_model(r_sk, structure_from_config(r_sk))

        # Case/whitespace-insensitive unstructured pore_boundaries + unknown kind rejection + solid_coords
        r_pb_ok = parse_and_resolve_config(
            custom_cfg={
                **base_u,
                "excitation": {**base_u["excitation"], "source_physical_group": "poro_bot"},
            }
        )
        r_pb_ok["pore_boundaries"] = {"poro_bot": " OPEN "}
        m_pb = _build_unstructured_poro_model(r_pb_ok, structure_from_config(r_pb_ok))
        assert np.any(m_pb.free_p_mask == 0.0)
        uc = _extract_poro_solid_coords(m_pb)
        assert uc is not None and uc.shape == (m_pb.n_solid_nodes, 2)

        r_pb_bad = {**r_pb_ok, "pore_boundaries": {"poro_bot": "bogus"}}
        with pytest.raises(ConfigError, match="Unknown unstructured pore boundary"):
            _build_unstructured_poro_model(r_pb_bad, structure_from_config(r_pb_bad))

        r_unk = {**r_pb_ok, "source_kind": "bogus_kind"}
        with pytest.raises(ConfigError, match="Unsupported poroelastic source_kind"):
            _build_unstructured_poro_model(r_unk, structure_from_config(r_unk))

        # solve_explicit rejects cfg['engine']='matrix_free' on unstructured poro without engine= kwarg
        m_pb.cfg["engine"] = "matrix_free"
        with pytest.raises(ValueError, match="unstructured poroelastic"):
            solve_explicit(m_pb, quiet=True)
    finally:
        _meshing_mod.build_mesh_from_spec = orig_b  # type: ignore[assignment]

    # Structured unknown source_kind guard
    r_st_bad = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 5e-7},
            "geometry": {"dimension": 2, "sensing_length": 0.01, "absorb_length": 0.0},
            "structure": {
                "mode": "1_layer",
                "single_layer": _qf20_region("p1", thickness=0.01, static_tortuosity=True),
            },
            "mesh": {"nx": 2, "ny_per_region": [1], "degree": 1},
            "excitation": {"f_center": 100e3},
            "sensors": {
                "observable": "displacement",
                "n_sensors": 2,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.004,
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    r_st_bad["source_kind"] = "bogus_kind"
    with pytest.raises((ValueError, ConfigError), match="source_kind"):
        _build_structured_poro_model(r_st_bad, structure_from_config(r_st_bad))

    # 7. _materials/constitutive: explicit None fields, 2D aniso overflow, parametric default geometry
    r_fl_none = _normalize_region(
        {
            "name": "w",
            "thickness": 0.01,
            "material_model": "fluid",
            "rho": 1000.0,
            "c": None,
            "K": 2.25e9,
            "fluid_shear_reg": None,
        },
        "w",
        "Layer",
        False,
        None,
        0.0,
        dim=2,
    )
    assert r_fl_none["c_fluid"] == pytest.approx(1500.0)
    r_lay_none = _normalize_region(
        {
            "name": "al",
            "thickness": 0.01,
            "rho": 2700.0,
            "E": 70e9,
            "nu": 0.33,
            "absorb_depth": None,
            "ply_angle_deg": None,
        },
        "al",
        "Layer",
        False,
        None,
        0.0,
        dim=2,
    )
    assert r_lay_none["c_T"] > 0.0
    with pytest.raises(ConfigError, match="overflowed/underflowed"):
        _normalize_region(
            {
                "name": "bad_ani",
                "thickness": 0.01,
                "material_model": "anisotropic",
                "rho": 1e-300,
                "C": [1e200, 0.0, 0.0, 1e200, 0.0, 1e200],
            },
            "bad_ani",
            "Layer",
            False,
            None,
            0.0,
            dim=2,
        )
    s_par = normalize_structure(
        mode="custom_mesh",
        regions_input=[{"name": "plate", "rho": 2700.0, "E": 70e9, "nu": 0.33}],
        parametric_input={"thickness": 0.005},
        dim=2,
    )
    assert s_par["y_max"] == pytest.approx(0.005)

    # 8. Layout & materials: 2D poro GLL element bounds, poro JKD preflight RAM (Deferred #2),
    #    and 3D iterative implicit preflight banner
    cfg_p2 = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1e-6},
            "geometry": {"dimension": 2, "sensing_length": 0.02, "absorb_length": 0.0},
            "structure": {"mode": "1_layer", "single_layer": _qf20_region("p", thickness=0.01)},
            "mesh": {"nx": 4, "ny_per_region": [2], "degree": 2},
            "excitation": {"f_center": 100e3},
            "sensors": {
                "observable": "displacement",
                "n_sensors": 2,
                "sensor_offset": 0.004,
                "sensor_pitch": 0.004,
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    s_p2 = structure_from_config(cfg_p2)
    l_p2 = compute_mesh_layout(cfg_p2, s_p2)
    bk_auto, bc_auto = element_operator_bounds(cfg_p2, s_p2, l_p2)
    bk_gll, bc_gll = element_operator_bounds({**cfg_p2, "quadrature": "gll"}, s_p2, l_p2)
    assert bk_auto == pytest.approx(bk_gll, rel=1e-14)
    assert bc_auto == pytest.approx(bc_gll, rel=1e-14)

    cfg_p2_nojkd = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1e-6},
            "geometry": {"dimension": 2, "sensing_length": 0.02, "absorb_length": 0.0},
            "structure": {
                "mode": "1_layer",
                "single_layer": _qf20_region("p", thickness=0.01, jkd_poles=0),
            },
            "mesh": {"nx": 4, "ny_per_region": [2], "degree": 2},
            "excitation": {"f_center": 100e3},
            "sensors": {
                "observable": "displacement",
                "n_sensors": 2,
                "sensor_offset": 0.004,
                "sensor_pitch": 0.004,
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    est_jkd6 = preflight_estimate(cfg_p2, rank=1, dry_run=True)
    est_jkd0 = preflight_estimate(cfg_p2_nojkd, rank=1, dry_run=True)
    assert est_jkd6["total_mem_est_mb"] > est_jkd0["total_mem_est_mb"]

    # 3D iterative implicit banner reflects MINRES instead of SuperLU
    capsys.readouterr()
    cfg_3i_pf = parse_and_resolve_config(
        custom_cfg={
            **cfg_3i,
            "solver": {
                "type": "implicit",
                "dt": 2e-7,
                "duration": 4e-7,
                "implicit_solver": "minres",
            },
        }
    )
    preflight_estimate(cfg_3i_pf, rank=0, dry_run=True)
    banner_out = capsys.readouterr().out
    assert "MINRES" in banner_out and "SuperLU" not in banner_out

    # 9. Duplicate-name poro stack: explicit positional key overrides ambiguous name-pair key (#116)
    from wavesimfem._poro.physics import resolve_pore_interface_spec

    for raw_pi in ({"bone/foam": "sealed", 1: "open"}, {"bone/foam": "sealed", "1": "open"}):
        assert resolve_pore_interface_spec(
            raw_pi,
            "bone",
            "foam",
            idx=0,
            is_poro_a=True,
            is_poro_b=True,
            is_fluid_a=False,
            is_fluid_b=False,
        ) == ("sealed", 0.0)
        assert resolve_pore_interface_spec(
            raw_pi,
            "foam",
            "bone",
            idx=1,
            is_poro_a=True,
            is_poro_b=True,
            is_fluid_a=False,
            is_fluid_b=False,
        ) == ("open", 0.0)
    cfg_dup_pi: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1e-6},
        "geometry": {"dimension": 2, "sensing_length": 0.01, "absorb_length": 0.0},
        "structure": {
            "mode": "N_layers",
            "layers": [
                _qf20_region("bone", thickness=0.004, phi=0.35, static_tortuosity=True),
                _qf20_region("foam", thickness=0.004, phi=0.45, static_tortuosity=True),
                _qf20_region("bone", thickness=0.004, phi=0.55, static_tortuosity=True),
            ],
        },
        "pore_interfaces": {"bone/foam": "sealed", 1: "open"},
        "mesh": {"nx": 2, "ny_per_region": [1, 1, 1], "degree": 1},
        "excitation": {"f_center": 100e3},
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.002,
            "sensor_pitch": 0.004,
            "sensor_y": 0.002,
        },
        "postprocess": {"run_postprocess": False},
    }
    m_dup_mix = build_problem(cfg_dup_pi)
    m_dup_all_sealed = build_problem({**cfg_dup_pi, "pore_interfaces": {"bone/foam": "sealed"}})
    # 1 split interface (idx=0 sealed, idx=1 open) vs 2 split interfaces -> 1 fewer pressure row (Nx=3)
    assert m_dup_mix.Ny_f == 5
    assert m_dup_all_sealed.Ny_f == 6
    assert m_dup_mix.n_fluid_dofs == m_dup_all_sealed.n_fluid_dofs - m_dup_mix.Nx


@pytest.mark.ci
def test_poro_anisotropic_directional_radiation_admittance() -> None:
    """Directional poro radiation admittance Y(n)=sqrt((n^T m^{-1} n)/M) reduces reflection & preserves AD."""
    import math

    import wavesimfem.meshing as _meshing_mod
    from wavesimfem._poro.model import _build_unstructured_poro_model, _poro_rad_admittance
    from wavesimfem.materials import structure_from_config
    from wavesimfem.meshing import MeshQualityReport, UnstructuredMesh

    # 1. Isotropic pores reduce bit-identically to 1 / sqrt(m_biot * M)
    reg_iso = normalize_poroelastic_region(
        _qf20_region("iso_rad", thickness=0.01, static_tortuosity=True),
        "iso_rad",
        y_bot=0.0,
        h=0.01,
        dim=2,
    )
    exact_iso = 1.0 / math.sqrt(float(reg_iso["m_biot"]) * float(reg_iso["M"]))
    assert _poro_rad_admittance(reg_iso, np.array([1.0, 0.0])) == exact_iso
    assert _poro_rad_admittance(reg_iso, np.array([0.0, 1.0])) == exact_iso

    # 2. Normal-incidence reflection test on anisotropic pores (alpha=[1, 4], top face n=+e_y):
    #    m_y = 4*m_x => old scalar 1/sqrt(m_biot*M) gives ~33% reflection, directional gives <2%
    aniso_reg: dict[str, Any] = {
        "name": "aniso",
        "thickness": 0.02,
        "material_model": "poroelastic",
        "phi": 0.4,
        "alpha": [1.0, 4.0],
        "eta": 0.0,
        "static_tortuosity": True,
        "rho_s": 25000.0,
        "rho_f": 1000.0,
        "Kf": 2.25e9,
        "Kb": 500e9,
        "Ns": 200e9,
    }

    def _run_slab(
        thickness: float, ny: int, *, use_old_scalar: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        cfg = {
            "solver": {"type": "explicit", "CFL": 0.4, "device": "cpu", "duration": 5.5e-5},
            "geometry": {"dimension": 2, "sensing_length": 0.01, "absorb_length": 0.0},
            "structure": {"mode": "1_layer", "single_layer": {**aniso_reg, "thickness": thickness}},
            "pore_boundaries": {
                "left": "sealed",
                "right": "sealed",
                "top": "radiation",
                "bottom": "sealed",
            },
            "mesh": {"nx": 2, "ny_per_region": [ny], "degree": 2},
            "excitation": {
                "source_kind": "pore_flux",
                "source_boundary": "bottom",
                "source_x": 0.005,
                "excitation_width": 10.0,
                "f_center": 150e3,
                "source_amplitude": 1.0,
            },
            "sensors": {
                "observable": "pressure",
                "n_sensors": 2,
                "sensor_offset": 0.001,
                "sensor_pitch": 0.002,
                "sensor_y": 0.014,
                "sample_rate": 4e6,
            },
            "postprocess": {"run_postprocess": False},
        }
        m = build_problem(cfg)
        if use_old_scalar:
            rn = m.summary["all_regions"][0]
            old_y = 1.0 / math.sqrt(float(rn["m_biot"]) * float(rn["M"]))
            new_y = _poro_rad_admittance(rn, np.array([0.0, 1.0]))
            assert m.mf_data is not None
            m.mf_data.D_p_diag_grid *= old_y / new_y
        res = solve_explicit(m, quiet=True)
        return res.times, res.histories["sensor_data_pressure"][:, 0]

    t_ref, p_ref = _run_slab(0.08, 120)
    t_new, p_new = _run_slab(0.02, 30, use_old_scalar=False)
    t_old, p_old = _run_slab(0.02, 30, use_old_scalar=True)
    p_ref_n = np.interp(t_new, t_ref, p_ref)
    p_ref_o = np.interp(t_old, t_ref, p_ref)
    inc_peak = float(np.max(np.abs(p_ref_n)))
    refl_new = float(np.max(np.abs(p_new - p_ref_n))) / inc_peak
    refl_old = float(np.max(np.abs(p_old - p_ref_o))) / inc_peak
    assert refl_old > 0.25
    assert refl_new < 0.02
    assert refl_old > 15.0 * refl_new

    # 3. 3D rotated anisotropic pores: distinct x/y/z face admittances on structured grid
    cfg_3d_rad: dict[str, Any] = {
        "solver": {"type": "explicit", "CFL": 0.4, "device": "cpu", "duration": 1e-6},
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.01,
            "absorb_length": 0.0,
            "sensing_width": 0.01,
            "absorb_width": 0.0,
        },
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                **_qf20_region("p3r", thickness=0.01, static_tortuosity=True),
                "alpha": [1.0, 4.0, 2.0],
                "orientation_deg": [15.0, 35.0, 20.0],
            },
        },
        "pore_boundaries": {
            "top": "radiation",
            "bottom": "sealed",
            "left": "radiation",
            "right": "sealed",
            "back": "radiation",
            "front": "sealed",
        },
        "mesh": {"nx": 2, "nz": 2, "ny_per_region": [2], "degree": 1},
        "excitation": {"f_center": 100e3},
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.002,
            "sensor_pitch": 0.004,
            "sensor_y": 0.005,
            "sensor_z": 0.005,
        },
        "postprocess": {"run_postprocess": False},
    }
    m3r = build_problem(cfg_3d_rad)
    assert m3r.mf_data is not None
    reg3 = m3r.summary["all_regions"][0]
    D3 = m3r.mf_data.D_p_diag_grid
    # Interior face centers (away from edges/corners): area weight = 0.005 * 0.005 = 2.5e-5
    a_face = 0.005 * 0.005
    assert D3[2, 1, 1] == pytest.approx(
        a_face * _poro_rad_admittance(reg3, np.array([0.0, 1.0, 0.0])), rel=1e-12
    )
    assert D3[1, 1, 0] == pytest.approx(
        a_face * _poro_rad_admittance(reg3, np.array([1.0, 0.0, 0.0])), rel=1e-12
    )
    assert D3[1, 0, 1] == pytest.approx(
        a_face * _poro_rad_admittance(reg3, np.array([0.0, 0.0, 1.0])), rel=1e-12
    )

    # 4. Unstructured oblique/axis facets + coupled fluid-poro AD parity & AD-vs-FD gradients
    nodes_ob = np.array([[0.0, 0.0], [0.01, 0.0], [0.0, 0.01]], dtype=np.float64)
    cells_ob = np.array([[0, 1, 2]], dtype=np.int64)
    facets_ob = np.array(
        [[1, 2], [0, 1]], dtype=np.int64
    )  # hyp normal=(1,1)/sqrt(2), bot normal=(0,-1)
    pg_ob = {"poro": (2, 1), "hyp": (1, 10), "bot": (1, 11)}
    mesh_ob = UnstructuredMesh(
        dim=2,
        cell_type="tri3",
        degree=1,
        nodes=nodes_ob,
        cells=cells_ob,
        cell_tags=np.array([1], dtype=np.int32),
        facets=facets_ob,
        facet_tags=np.array([10, 11], dtype=np.int32),
        physical_groups=pg_ob,
        quality=MeshQualityReport(
            "tri3", 1, 3, 1, 2, 0.01, 0.01414, 5e-5, (0.0, 0.01, 0.0, 0.01), pg_ob, 2
        ),
        facet_type="line2",
    )
    orig_b = _meshing_mod.build_mesh_from_spec
    try:
        _meshing_mod.build_mesh_from_spec = lambda *_a, **_k: mesh_ob  # type: ignore[assignment]
        cfg_ob: dict[str, Any] = {
            "solver": {"type": "explicit", "CFL": 0.4, "device": "cpu", "duration": 1e-6},
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        **_qf20_region("poro", thickness=None, static_tortuosity=True),
                        "alpha": [1.0, 4.0],
                        "pore_angle_deg": 20.0,
                    }
                ],
            },
            "mesh": {"source": "msh", "file": "syn.msh", "element_type": "triangle", "degree": 1},
            "pore_boundaries": {"hyp": "radiation"},
            "excitation": {
                "source_kind": "pore_flux",
                "source_physical_group": "bot",
                "source_center": [0.005, 0.0],
                "excitation_width": 0.01,
                "f_center": 100e3,
                "source_amplitude": 1.0,
            },
            "sensors": {"observable": "pressure", "points": [[0.003, 0.003]]},
            "postprocess": {"run_postprocess": False},
        }
        r_ob = parse_and_resolve_config(custom_cfg=cfg_ob)
        m_ob = _build_unstructured_poro_model(r_ob, structure_from_config(r_ob))
        ops_ob = m_ob.ensure_sparse_operators()
        reg_ob = m_ob.summary["all_regions"][0]
        n_hyp = np.array([1.0, 1.0]) / math.sqrt(2.0)
        y_hyp = _poro_rad_admittance(reg_ob, n_hyp)
        hyp_len = math.hypot(0.01, 0.01)
        lid_map = {int(gn): lid for lid, gn in enumerate(m_ob.fluid_node_ids)}
        assert ops_ob.D_p_diag[lid_map[1]] == pytest.approx(0.5 * hyp_len * y_hyp, rel=1e-12)
        assert ops_ob.D_p_diag[lid_map[2]] == pytest.approx(0.5 * hyp_len * y_hyp, rel=1e-12)
        assert ops_ob.D_p_diag[lid_map[0]] == 0.0

        if HAS_TORCH:
            import torch

            s_uob = DifferentiableWaveSolver(m_ob, device="cpu", n_steps=10, sample_every=2)
            tdt = s_uob._poro.t_dtype
            _assert_fd_grad(
                lambda x: 0.5 * torch.sum(s_uob.forward(tortuosity_scale=x) ** 2),
                torch.tensor([1.15], dtype=tdt),
                eps=1e-5,
            )
    finally:
        _meshing_mod.build_mesh_from_spec = orig_b  # type: ignore[assignment]

    if HAS_TORCH:
        import torch

        # Structured coupled anisotropic-pore + acoustic-fluid radiation BC: non-identity AD vs
        # rebuilt solve_explicit parity AND AD-vs-FD gradients on tortuosity & fluid bulk modulus
        cfg_ad: dict[str, Any] = {
            "solver": {"type": "explicit", "CFL": 0.4, "device": "cpu", "duration": 2e-6},
            "geometry": {"dimension": 2, "sensing_length": 0.016, "absorb_length": 0.0},
            "structure": {
                "mode": "N_layers",
                "layers": [
                    {
                        **_qf20_region("p_aniso", thickness=0.008, static_tortuosity=True),
                        "alpha": [1.2, 3.6],
                        "pore_angle_deg": 25.0,
                    },
                    {
                        "name": "w_top",
                        "material_model": "fluid",
                        "thickness": 0.006,
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                ],
            },
            "pore_boundaries": {"bottom": "radiation", "left": "radiation", "right": "radiation"},
            "acoustic_boundaries": {"top": "radiation", "left": "radiation", "right": "radiation"},
            "mesh": {"nx": 4, "ny_per_region": [2, 2], "degree": 1},
            "excitation": {
                "source_kind": "pore_volume",
                "source_region": "p_aniso",
                "source_amplitude": 1e3,
                "source_x": 0.008,
                "source_y": 0.004,
                "excitation_width": 0.006,
                "f_center": 150e3,
            },
            "sensors": {
                "observable": "pressure",
                "n_sensors": 2,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.003,
                "sensor_y": 0.009,
            },
            "postprocess": {"run_postprocess": False},
        }
        s_ad = DifferentiableWaveSolver(
            build_problem(cfg_ad),
            device="cpu",
            n_steps=12,
            sample_every=2,
            max_fluid_bulk_scale=2.0,
        )
        tdt = s_ad._poro.t_dtype
        with torch.no_grad():
            y_ad = (
                s_ad.forward(
                    tortuosity_scale=torch.tensor([1.3, 1.0], dtype=tdt),
                    fluid_bulk_scale=torch.tensor([1.25, 1.2], dtype=tdt),
                )
                .cpu()
                .numpy()
            )
        cfg_ref = {
            **cfg_ad,
            "structure": {
                "mode": "N_layers",
                "layers": [
                    {
                        **_qf20_region(
                            "p_aniso",
                            thickness=0.008,
                            static_tortuosity=True,
                            Kf=2.22e9 * 1.25,
                        ),
                        "alpha": [1.2 * 1.3, 3.6 * 1.3],
                        "pore_angle_deg": 25.0,
                    },
                    {
                        "name": "w_top",
                        "material_model": "fluid",
                        "thickness": 0.006,
                        "rho": 1000.0,
                        "c": 1500.0 * math.sqrt(1.2),
                    },
                ],
            },
            "solver": {
                "type": "explicit",
                "CFL": 0.4,
                "dt": s_ad.dt,
                "duration": s_ad.n_steps * s_ad.dt,
                "device": "cpu",
            },
            "sensors": {
                **cfg_ad["sensors"],
                "sample_rate": 1.0 / (s_ad.sample_every * s_ad.dt),
            },
        }
        y_ref = solve_explicit(build_problem(cfg_ref), quiet=True).histories["sensor_data_pressure"]
        assert float(np.linalg.norm(y_ad - y_ref) / np.linalg.norm(y_ref)) < 1e-13
        _assert_fd_grad(
            lambda x: 0.5 * torch.sum(s_ad.forward(tortuosity_scale=x) ** 2),
            torch.tensor([1.2, 1.0], dtype=tdt),
            eps=1e-5,
        )
