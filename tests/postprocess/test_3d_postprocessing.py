"""Phase 5 3D analytical dispersion, SH modes, 3D-FFT slowness, and spreading-compensated attenuation.

Covers V&V Gates:
  - V2.3: 3D isotropic plate pure SH0 speed (< 0.1%), zero cross-component leakage
          (< 1e-13), 3x3 polarization coherency, exact SH/Lamb reference dispersion,
          and 3D archive characterisation + quick overview plotting.
  - V2.4: 3D anisotropic CFRP 2D planar array slowness_spectrum_3d vs. 3x3 Christoffel
          (< 1% error across azimuths).
  - V2.7: 3D spreading-compensated viscoelastic attenuation (< 2% error after 1/R
          spreading compensation).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from wavesimfem.characterisation import measure_packets, validate_options, write_characterisation
from wavesimfem.config import parse_and_resolve_config
from wavesimfem.constitutive_3d import (
    christoffel_speeds_3d,
    isotropic_voigt_3d,
    rotate_voigt_3d,
    rotation_matrix_y,
)
from wavesimfem.device import select_device
from wavesimfem.lamb import (
    sh_dispersion_curves,
    sh_group_velocity,
    sh_phase_velocity,
    sh_wavenumber,
)
from wavesimfem.matrix_free.model_3d import build_matrix_free_model_3d
from wavesimfem.matrix_free.runner import solve_matrix_free
from wavesimfem.solvers import run_simulation
from wavesimfem.structure_analysis import reference_dispersion, structure_profile
from wavesimfem.wave_spectra import (
    phase_velocity_spectrum,
    polarization_spectrum_3d,
    slowness_spectrum_3d,
)


# ---------------------------------------------------------------------------
# Gate V2.3: Exact SH Modes, 3D Pure SH0 Speed (< 0.1%) & Zero Leakage (< 1e-13)
# ---------------------------------------------------------------------------
def test_v23_sh_dispersion_analytical_identities() -> None:
    """Verify exact SH_n cutoff, c_p * c_g == c_T^2, and non-dispersive SH0 == c_T."""
    H = 2.0e-3
    c_T = 3120.0
    freqs = np.linspace(0.2e6, 2.5e6, 24)

    # SH0 is non-dispersive with c_p == c_g == c_T
    cp0 = sh_phase_velocity(freqs, H, c_T, mode=0)
    cg0 = sh_group_velocity(freqs, H, c_T, mode=0)
    assert np.allclose(cp0, c_T, rtol=1e-14)
    assert np.allclose(cg0, c_T, rtol=1e-14)

    # SH1 cutoff f_c1 = c_T / (2 H) = 780 kHz: NaN below, c_p * c_g == c_T^2 above
    f_c1 = c_T / (2.0 * H)
    assert np.isnan(sh_wavenumber(0.9 * f_c1, H, c_T, mode=1))
    f_above = np.array([1.05 * f_c1, 1.5 * f_c1, 2.5 * f_c1])
    cp1 = sh_phase_velocity(f_above, H, c_T, mode=1)
    cg1 = sh_group_velocity(f_above, H, c_T, mode=1)
    assert np.allclose(cp1 * cg1, c_T * c_T, rtol=1e-13)

    curves = sh_dispersion_curves(freqs, H, c_T, max_mode=2)
    labels = [c["label"] for c in curves]
    assert labels == ["SH0", "SH1", "SH2"]


def test_v23_3d_plate_pure_sh0_speed_zero_leakage_and_3d_reports(tmp_path: Path) -> None:
    """3D aluminum plate pure SH0: speed < 0.1%, cross-component leakage < 1e-13, 3D reports OK."""
    rho = 2700.0
    E = 70.0e9
    nu = 0.33
    c_T = math.sqrt(E / (2.0 * (1.0 + nu) * rho))  # ~3121.56 m/s
    H = 1.0e-3
    f0 = 350.0e3  # well below SH1 cutoff (1.56 MHz) -> pure SH0 mode!

    out_dir = tmp_path / "sh0_3d"
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.100,
                "absorb_length": 0.030,
                "sensing_width": 0.008,
                "absorb_width": 0.0,
            },
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "aluminum",
                    "thickness": H,
                    "material_model": "isotropic",
                    "rho": rho,
                    "E": E,
                    "nu": nu,
                },
            },
            "solid_boundaries": {"back": "periodic", "front": "periodic"},
            "mesh": {"degree": 4, "quadrature": "gll", "nx": 64, "nz": 2, "ny_per_region": [2]},
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": f0,
                "traction_max": 1.0e6,
                "spatial_profile": "line_z",
                "source_x": 0.040,
                "excitation_width": 4.0e-3,
                "source_fx": 0.0,
                "source_fy": 0.0,
                "source_fz": 1.0,
                "source_boundary": "top",
            },
            "sensors": {
                "observable": "displacement",
                "n_sensors": 15,
                "sensor_offset": 0.020,
                "sensor_pitch": 3.0e-3,
                "sensor_y": H,
                "sensor_z": 0.004,
            },
            "absorbing_boundaries": {"alpha": None, "beta": None},
            "solver": {
                "type": "explicit",
                "integrator": "rk4",
                "step_bound": "certified",
                "CFL": 0.7,
                "duration": 42.0e-6,
                "device": "cpu",
            },
            "output": {"output_dir": str(out_dir), "write_vtk": False, "quick_plot": True},
            "postprocess": {"run_postprocess": False},
        }
    )

    archive_path, _ = run_simulation(cfg=cfg)
    with np.load(archive_path) as data:
        assert int(data["dimension"]) == 3
        ux, uy, uz = data["sensor_data_x"], data["sensor_data_y"], data["sensor_data_z"]
        times = data["times"]
        sx = data["sensor_x"]

        # 1. Zero cross-component leakage (exact SH / P-SV decoupling in isotropic 3D plate!)
        peak_z = float(np.max(np.abs(uz)))
        assert peak_z > 0.0
        leakage = max(float(np.max(np.abs(ux))), float(np.max(np.abs(uy)))) / peak_z
        assert leakage < 1e-13, f"Pure SH0 cross-component leakage {leakage:.3e} >= 1e-13"

        # 2. Pure SH0 group speed < 0.1% via measure_packets(component="z")
        report, _ = measure_packets(
            times,
            sx,
            ux,
            uy,
            options={"component": "z"},
            uz=uz,
            as_record=True,
        )
        assert report["summary"]["fit_status"] == "accepted"
        c_meas = abs(float(report["summary"]["velocity"]["signed_m_per_s"]))
        rel_err = abs(c_meas - c_T) / c_T
        assert rel_err < 1e-3, (
            f"SH0 speed {c_meas:.2f} m/s vs exact {c_T:.2f} m/s ({100 * rel_err:.3f}%)"
        )

        # 3. 3x3 spectral polarization coherency confirms pure SH (sh_fraction == 1.0)
        pol3 = polarization_spectrum_3d(times, ux, uy, uz, frequency_band=(150e3, 600e3))
        assert float(np.nanmedian(pol3["sh_fraction"])) > 0.999999
        assert float(np.nanmedian(pol3["psv_fraction"])) < 1e-12
        assert float(np.nanmedian(pol3["rectilinearity"])) > 0.999

        # 4. 3D structure_profile + reference_dispersion include SH0 and Lamb A0/S0
        prof = structure_profile(data)
        assert prof["dimension"] == 3
        assert prof["lamb_applicable"] is True
        refs = reference_dispersion(prof, np.array([300e3, 500e3, 1800e3]))
        ref_labels = {r["label"] for r in refs}
        assert {"A0", "S0", "SH0", "SH1"}.issubset(ref_labels)

        # 5. Phase velocity spectrum on particle velocity v_z (symmetric Ricker spectrum at f0)
        vz = np.gradient(uz, times, axis=0)
        spec = phase_velocity_spectrum(
            times,
            sx,
            vz,
            np.linspace(2600.0, 3600.0, 201),
            frequency_band=(200e3, 550e3),
        )
        valid_cp = spec["ridge_velocity"][spec["ridge_valid"]]
        assert len(valid_cp) >= 3
        assert abs(float(np.median(valid_cp)) - c_T) / c_T < 0.005

    # 6. write_characterisation with component="z" succeeds end-to-end on 3D archive
    char_rep = write_characterisation(
        archive_path,
        out_dir,
        options={"enabled": True, "component": "z"},
        formats=("png",),
    )
    assert char_rep["summary"]["fit_status"] == "accepted"
    assert (out_dir / "characterisation" / "metrics.json").is_file()


# ---------------------------------------------------------------------------
# Gate V2.4 (Fast Unit + Slow 3D CFRP): 3D-FFT Slowness vs. 3x3 Christoffel
# ---------------------------------------------------------------------------
def test_v24_slowness_spectrum_3d_synthetic_exact_recovery() -> None:
    """Verify slowness_spectrum_3d recovers exact (sx, sz) azimuth & phase speed on 2D array."""
    nt = 256
    dt = 1.0e-7
    times = np.arange(nt, dtype=np.float64) * dt
    f0 = 500.0e3
    c_true = 4200.0
    az_true = math.radians(32.0)
    sx_true = math.cos(az_true) / c_true
    sz_true = math.sin(az_true) / c_true

    xs = np.linspace(0.0, 0.030, 11)
    zs = np.linspace(0.0, 0.030, 11)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    coords = np.column_stack([gx.ravel(), np.zeros(gx.size), gz.ravel()])

    # Broadband Gaussian-modulated wave packet propagating at (sx_true, sz_true)
    tau = times[:, None] - (sx_true * coords[None, :, 0] + sz_true * coords[None, :, 2]) - 8.0e-6
    sig = np.exp(-0.5 * (tau / 2.0e-6) ** 2) * np.cos(2.0 * math.pi * f0 * tau)

    s_grid = np.linspace(-4.0e-4, 4.0e-4, 161)
    res = slowness_spectrum_3d(times, coords, sig, s_grid, s_grid, frequency_band=(350e3, 650e3))
    mc = res["mean_coherence"]
    ix, iz = np.unravel_index(int(np.argmax(mc)), mc.shape)
    sx_est, sz_est = float(s_grid[ix]), float(s_grid[iz])
    c_est = 1.0 / math.hypot(sx_est, sz_est)
    az_est = math.atan2(sz_est, sx_est)
    assert abs(c_est - c_true) / c_true < 0.01
    assert abs(az_est - az_true) < math.radians(1.5)


@pytest.mark.slow
def test_v24_3d_anisotropic_cfrp_slowness_vs_christoffel() -> None:
    """3D rotated orthotropic CFRP 2D planar array slowness_spectrum_3d == 3x3 Christoffel < 1%."""
    # Transversely isotropic CFRP rotated by ply_angle = 30 deg in (x, z)
    rho = 1600.0
    C_0 = np.array(
        [
            [143.8e9, 6.2e9, 6.2e9, 0.0, 0.0, 0.0],
            [6.2e9, 13.3e9, 6.5e9, 0.0, 0.0, 0.0],
            [6.2e9, 6.5e9, 13.3e9, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 3.4e9, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 5.7e9, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 5.7e9],
        ],
        dtype=np.float64,
    )
    ply_deg = 30.0
    C_rot = rotate_voigt_3d(C_0, rotation_matrix_y(ply_deg))

    # Measure quasi-longitudinal qP speed along two distinct azimuths via periodic 3D plane waves
    # using a 2D planar (x, z) array and slowness_spectrum_3d!
    for az_deg in (0.0, 90.0):
        n_dir = np.array([1.0, 0.0, 0.0]) if az_deg == 0.0 else np.array([0.0, 0.0, 1.0])
        speeds_rot, _ = christoffel_speeds_3d(C_rot, rho, n_dir)
        c_qp_exact = float(speeds_rot[0])

        # Rotate C_rot so propagation direction aligns with x, keeping full 3D anisotropy!
        C_sim = C_rot if az_deg == 0.0 else rotate_voigt_3d(C_rot, rotation_matrix_y(-90.0))
        # Verify invariance: Christoffel along +x of C_sim == exact along n_dir of C_rot
        speeds_chk, pols_chk = christoffel_speeds_3d(C_sim, rho, [1.0, 0.0, 0.0])
        c_chk = float(speeds_chk[0])
        assert abs(c_chk - c_qp_exact) / c_qp_exact < 1e-13
        # Excite along the exact Christoffel qP eigenvector (px, 0, pz) to isolate pure qP
        px, pz = float(pols_chk[0, 0]), float(pols_chk[2, 0])

        # 3D bulk plane wave (roller_y on top/bottom + periodic_z -> exact 3D bulk qP propagation!)
        L_sense = 0.140
        L_abs = 0.040
        cfg = parse_and_resolve_config(
            custom_cfg={
                "geometry": {
                    "dimension": 3,
                    "sensing_length": L_sense,
                    "absorb_length": L_abs,
                    "sensing_width": 0.016,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "cfrp_bulk",
                        "thickness": 0.004,
                        "material_model": "anisotropic",
                        "rho": rho,
                        "C": C_sim.tolist(),
                    },
                },
                "solid_boundaries": {
                    "bottom": "roller_y",
                    "top": "roller_y",
                    "back": "periodic",
                    "front": "periodic",
                },
                "mesh": {"degree": 4, "quadrature": "gll", "nx": 64, "nz": 2, "ny_per_region": [1]},
                "excitation": {
                    "source_kind": "traction",
                    "source_type": "ricker",
                    "f_center": 500.0e3,
                    "traction_max": 1.0e6,
                    "spatial_profile": "line_z",
                    "source_x": 0.055,
                    "excitation_width": 4.0e-3,
                    "source_fx": px,
                    "source_fy": 0.0,
                    "source_fz": pz,
                    "source_boundary": "top",
                },
                "sensors": {
                    "observable": "velocity",
                    "layout": {
                        "type": "grid",
                        "origin": [0.072, 0.002, 0.002],
                        "axis1": [0.098, 0.0, 0.0],
                        "axis2": [0.0, 0.0, 0.012],
                        "n1": 21,
                        "n2": 3,
                    },
                },
                "absorbing_boundaries": {"alpha": None, "beta": None},
                "solver": {
                    "type": "explicit",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "CFL": 0.7,
                    "duration": 38.0e-6,
                    "device": "cpu",
                },
                "postprocess": {"run_postprocess": False},
            }
        )
        model = build_matrix_free_model_3d(cfg)
        dev = select_device("cpu", log_func=None)
        res = solve_matrix_free(model, device=dev, quiet=True)
        ux = px * res.histories["sensor_data_vx"] + pz * res.histories["sensor_data_vz"]

        # Map rotated coordinates back to lab (x, z) so slowness_spectrum_3d recovers azimuth too
        coords_lab = model.sensor_coords.copy()
        if az_deg == 90.0:
            coords_lab = np.column_stack(
                [model.sensor_coords[:, 2], model.sensor_coords[:, 1], model.sensor_coords[:, 0]]
            )

        s_ref = 1.0 / c_qp_exact
        if az_deg == 0.0:
            sx_g = np.linspace(0.85 * s_ref, 1.15 * s_ref, 241)
            sz_g = np.linspace(-0.15 * s_ref, 0.15 * s_ref, 21)
        else:
            sx_g = np.linspace(-0.15 * s_ref, 0.15 * s_ref, 21)
            sz_g = np.linspace(0.85 * s_ref, 1.15 * s_ref, 241)

        spec3 = slowness_spectrum_3d(
            res.times, coords_lab, ux, sx_g, sz_g, frequency_band=(300e3, 700e3)
        )
        mc = spec3["mean_coherence"]
        ix, iz = np.unravel_index(int(np.argmax(mc)), mc.shape)
        c_meas = 1.0 / math.hypot(float(sx_g[ix]), float(sz_g[iz]))
        rel = abs(c_meas - c_qp_exact) / c_qp_exact
        assert rel < 0.01, (
            f"3D CFRP az={az_deg} deg: measured qP {c_meas:.1f} m/s vs "
            f"3x3 Christoffel {c_qp_exact:.1f} m/s ({100 * rel:.2f}% >= 1%)"
        )


# ---------------------------------------------------------------------------
# Gate V2.7: 3D Spreading-Compensated Viscoelastic Attenuation (< 2%)
# ---------------------------------------------------------------------------
def test_v27_3d_spreading_compensation_validation_and_synthetic() -> None:
    """Verify spreading_model validation and exact 1/r, 1/sqrt(r) compensation (< 0.2%)."""
    opts = validate_options(
        {"enabled": True, "component": "z", "spreading_model": "3d_body"}, dim=3
    )
    assert opts is not None and opts["spreading_model"] == "3d_body"
    with pytest.raises(ValueError, match="spreading_model"):
        validate_options({"spreading_model": "invalid"})

    # Exact synthetic 3D spherical (1/r) and guided (1/sqrt(r)) attenuated packets
    nt = 512
    dt = 5.0e-8
    times = np.arange(nt, dtype=np.float64) * dt
    c = 3000.0
    f0 = 400.0e3
    alpha_true = 18.0  # Np/m
    x_src = 0.010
    xs = x_src + np.linspace(0.015, 0.045, 7)
    r = xs - x_src

    for sp_model, p_exp in (("3d_body", 1.0), ("3d_guided", 0.5), ("2d_body", 0.5)):
        tau = times[:, None] - r[None, :] / c - 4.0e-6
        env = np.exp(-0.5 * (tau / 1.5e-6) ** 2)
        amp = np.exp(-alpha_true * r) / (r**p_exp)
        uz = env * np.cos(2.0 * math.pi * f0 * tau) * amp[None, :]
        zeros = np.zeros_like(uz)
        rep, _ = measure_packets(
            times,
            xs,
            zeros,
            zeros,
            options={"component": "z", "spreading_model": sp_model},
            uz=uz,
            source_position=x_src,
            as_record=True,
        )
        assert rep["summary"]["fit_status"] == "accepted"
        att = rep["summary"]["apparent_attenuation"]
        assert att is not None and att["spreading_model"] == sp_model
        rel = abs(att["np_per_m"] - alpha_true) / alpha_true
        assert rel < 0.002, (
            f"{sp_model} recovered {att['np_per_m']:.3f} vs {alpha_true} ({100 * rel:.2f}%)"
        )


@pytest.mark.gpu
@pytest.mark.slow
def test_v27_3d_viscoelastic_sh0_cylindrical_spreading_attenuation() -> None:
    """3D point-excited viscoelastic SH0 plate recovers intrinsic Kelvin-Voigt alpha < 2% after r^(1/2)."""
    rho = 2700.0
    E = 70.0e9
    nu = 0.33
    mu = E / (2.0 * (1.0 + nu))
    c_T = math.sqrt(mu / rho)
    # Narrowband 10-cycle tone burst at f0 = 350 kHz so Kelvin-Voigt alpha(w) ~ w^2 is sharply defined
    f0 = 350.0e3
    w0 = 2.0 * math.pi * f0
    # Choose Kelvin-Voigt shear viscosity eta_v giving alpha_true ~ 15.0 Np/m (weak damping: w*eta/mu ~ 0.042 << 1)
    alpha_target = 15.0
    eta_v = 2.0 * rho * (c_T**3) * alpha_target / (w0 * w0)
    # Exact complex wavenumber for Kelvin-Voigt shear: k = w / sqrt((mu - i w eta_v) / rho)
    k_exact = w0 / np.sqrt((mu - 1j * w0 * eta_v) / rho)
    alpha_exact = float(abs(np.imag(k_exact)))

    C_el = isotropic_voigt_3d(E, nu)
    Cv_visc = isotropic_voigt_3d(eta_v * 2.0 * (1.0 + nu), nu)  # shear entries == eta_v

    # 3D thin viscoelastic plate with point-Gaussian z-traction -> exact 2D cylindrical
    # guided SH0 spreading (1/sqrt(r)) along the z = src_z symmetry line!
    H = 1.5e-3
    L_sense = 0.115
    W_sense = 0.110
    L_abs = 0.028
    src_x = L_abs + 0.020
    src_z = L_abs + 0.5 * W_sense

    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": L_sense,
                "absorb_length": L_abs,
                "sensing_width": W_sense,
                "absorb_width": L_abs,
            },
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "visco_al",
                    "thickness": H,
                    "material_model": "viscoelastic",
                    "rho": rho,
                    "C": C_el.tolist(),
                    "Cv": Cv_visc.tolist(),
                },
            },
            "mesh": {"degree": 4, "quadrature": "gll", "nx": 44, "nz": 40, "ny_per_region": [1]},
            "excitation": {
                "source_kind": "traction",
                "source_type": "tone_burst",
                "n_cycles": 10,
                "f_center": f0,
                "traction_max": 1.0e6,
                "source_x": src_x,
                "source_z": src_z,
                "excitation_width": 2.5e-3,
                "source_fx": 0.0,
                "source_fy": 0.0,
                "source_fz": 1.0,
                "source_boundary": "top",
            },
            "sensors": {
                "observable": "velocity",
                "n_sensors": 7,
                "sensor_offset": 0.040,
                "sensor_pitch": 5.0e-3,
                "sensor_y": H,
                "sensor_z": src_z,
            },
            "absorbing_boundaries": {"alpha": None, "beta": None},
            "solver": {
                "type": "explicit",
                "integrator": "rkl2_split",
                "step_bound": "certified",
                "CFL": 0.7,
                "duration": 62.0e-6,
                "device": "cuda",
            },
            "postprocess": {"run_postprocess": False},
        }
    )

    model = build_matrix_free_model_3d(cfg)
    dev = select_device("cuda", log_func=None)
    res = solve_matrix_free(model, device=dev, quiet=True)
    ux = res.histories["sensor_data_vx"]
    uy = res.histories["sensor_data_vy"]
    uz = res.histories["sensor_data_vz"]

    rep_uncomp, _ = measure_packets(
        res.times,
        model.sensor_x,
        ux,
        uy,
        options={"component": "z", "spreading_model": "none"},
        uz=uz,
        as_record=True,
    )
    rep_comp, _ = measure_packets(
        res.times,
        model.sensor_x,
        ux,
        uy,
        options={"component": "z", "spreading_model": "3d_guided"},
        uz=uz,
        source_position=src_x,
        as_record=True,
    )
    assert rep_comp["summary"]["fit_status"] == "accepted"
    alpha_uncomp = float(rep_uncomp["summary"]["apparent_attenuation"]["np_per_m"])
    alpha_comp = float(rep_comp["summary"]["apparent_attenuation"]["np_per_m"])
    # Uncompensated apparent attenuation is inflated by 1/(2r) geometric spreading (> 12 Np/m)
    assert alpha_uncomp > alpha_exact * 1.5
    # Compensated attenuation recovers exact Kelvin-Voigt intrinsic alpha to < 2%!
    rel_err = abs(alpha_comp - alpha_exact) / alpha_exact
    assert rel_err < 0.02, (
        f"3D spreading-compensated attenuation {alpha_comp:.3f} Np/m vs exact "
        f"{alpha_exact:.3f} Np/m (err {100 * rel_err:.2f}% >= 2%, uncomp={alpha_uncomp:.3f})"
    )


# ---------------------------------------------------------------------------
# Phase 2 Regression Tests for 3D Postprocessing, Reports, Spectra & Lamb
# ---------------------------------------------------------------------------
def _synthetic_3d_plate_archive(
    path: Path,
    *,
    ux: np.ndarray,
    uy: np.ndarray,
    uz: np.ndarray,
    cfg: dict,
    c_mat: np.ndarray | None = None,
    c_l: float = 6198.0,
    c_t: float = 3122.0,
    rho: float = 2700.0,
    sensor_y: float | np.ndarray = 2.0e-3,
    f_center: float = 500.0e3,
    source_x: float = 0.010,
) -> Path:
    import yaml

    nt, nx = uy.shape
    times = np.arange(nt, dtype=np.float64) * 5.0e-8
    sx = source_x + np.linspace(0.015, 0.045, nx)
    payload: dict = {
        "dimension": np.int64(3),
        "schema_version": np.int64(2),
        "times": times,
        "sensor_x": sx,
        "sensor_y": sensor_y,
        "source_x": float(source_x),
        "f_center": float(f_center),
        "c_L": float(c_l),
        "c_T": float(c_t),
        "rho": float(rho),
        "sensor_observable": "displacement",
        "sensor_units": "m",
        "sensor_data_x": ux,
        "sensor_data_y": uy,
        "sensor_data_z": uz,
        "simulation_config_yaml": yaml.safe_dump(cfg, sort_keys=False),
    }
    if c_mat is not None:
        payload["C_ij"] = c_mat
    np.savez(path, **payload)
    return path


def test_p0_04_anisotropic_3d_christoffel_unpack_and_qsv_selection(tmp_path: Path) -> None:
    """[P0-04] structure_profile, write_structure_report, plot_full_analysis work on 3D anisotropic."""
    from wavesimfem.analysis import plot_full_analysis
    from wavesimfem.wave_reports import write_structure_report

    # Orthotropic solid with C55 > C66 along x so qS1 is z-polarized (qSH) and qS2 is y-polarized (qSV)
    rho = 2000.0
    c_mat = np.diag([100e9, 40e9, 40e9, 10e9, 40e9, 15e9])
    nt, nx = 256, 9
    t = np.arange(nt, dtype=np.float64) * 5.0e-8
    xs = 0.010 + np.linspace(0.015, 0.045, nx)
    tau = t[:, None] - (xs[None, :] - 0.010) / 3000.0 - 3.0e-6
    sig = np.exp(-0.5 * (tau / 1.0e-6) ** 2) * np.cos(2.0 * math.pi * 400e3 * tau)

    cfg = {
        "dimension": 3,
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "ortho_plate",
                "thickness": 2.0e-3,
                "material_model": "anisotropic",
                "rho": rho,
                "C": c_mat.tolist(),
            },
        },
    }
    arch = _synthetic_3d_plate_archive(
        tmp_path / "aniso_3d.npz",
        ux=0.2 * sig,
        uy=sig,
        uz=0.1 * sig,
        cfg=cfg,
        c_mat=c_mat,
        c_l=math.sqrt(100e9 / rho),
        c_t=math.sqrt(15e9 / rho),
        rho=rho,
    )
    with np.load(arch) as data:
        prof = structure_profile(data)
    reg = prof["regions"][0]
    assert reg["axial_qP_m_s"] == pytest.approx(math.sqrt(100e9 / rho), rel=1e-12)
    assert reg["axial_qSV_m_s"] == pytest.approx(math.sqrt(15e9 / rho), rel=1e-12)
    assert reg["axial_qSH_m_s"] == pytest.approx(math.sqrt(40e9 / rho), rel=1e-12)
    assert reg["axial_qS1_m_s"] == pytest.approx(math.sqrt(40e9 / rho), rel=1e-12)
    assert reg["axial_qS2_m_s"] == pytest.approx(math.sqrt(15e9 / rho), rel=1e-12)

    rep = write_structure_report(arch, tmp_path / "rep", formats=("png",))
    assert rep["profile"]["family"] == "anisotropic_plate"
    out_fig = plot_full_analysis(str(arch), str(tmp_path / "full"), formats=("png",))
    assert Path(out_fig).is_file()

    # Also verify no-YAML fallback path using 6x6 C_ij directly
    no_yaml = tmp_path / "aniso_no_yaml.npz"
    with np.load(arch) as data:
        d = {k: data[k] for k in data.files if k != "simulation_config_yaml"}
    np.savez(no_yaml, **d)
    out_fig2 = plot_full_analysis(str(no_yaml), str(tmp_path / "full2"), formats=("png",))
    assert Path(out_fig2).is_file()


def test_p0_27_and_p1_36_characterisation_z_and_spreading_plot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[P0-27, P1-36] component='z' plots uz & spreading-compensated decay dots align with line."""
    from wavesimfem import characterisation_plots

    nt, nx = 512, 7
    times = np.arange(nt, dtype=np.float64) * 5.0e-8
    x_src = 0.010
    xs = x_src + np.linspace(0.015, 0.045, nx)
    r = xs - x_src
    tau = times[:, None] - r[None, :] / 3000.0 - 4.0e-6
    amp = np.exp(-15.0 * r) / r
    uz = np.exp(-0.5 * (tau / 1.5e-6) ** 2) * np.cos(2.0 * math.pi * 400e3 * tau) * amp[None, :]
    zeros = np.zeros_like(uz)

    cfg = {
        "dimension": 3,
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "al",
                "thickness": 2e-3,
                "material_model": "isotropic",
                "rho": 2700.0,
                "E": 70e9,
                "nu": 0.33,
            },
        },
    }
    arch = _synthetic_3d_plate_archive(
        tmp_path / "sh_spread.npz",
        ux=zeros,
        uy=zeros,
        uz=uz,
        cfg=cfg,
        source_x=x_src,
        f_center=400e3,
    )

    captured_figs: list = []
    real_save = characterisation_plots._save

    def _capture(fig, base, formats, dpi):
        captured_figs.append((Path(base).name, fig))
        return real_save(fig, base, formats, dpi)

    monkeypatch.setattr(characterisation_plots, "_save", _capture)
    rep = write_characterisation(
        arch,
        tmp_path / "out",
        options={"enabled": True, "component": "z", "spreading_model": "3d_body"},
        formats=("png",),
    )
    # [P0-27] STFT used real uz signal, not zero-signal fallback nperseg=64
    assert rep["figure_parameters"]["stft_samples"] != 64
    # [P1-36] Pulse evolution panel (b) dots and fitted regression line must match (< 0.1 dB)
    pulse_fig = dict(captured_figs)["pulse_evolution"]
    decay_ax = pulse_fig.axes[1]
    assert "Compensated" in decay_ax.get_ylabel()
    dots_y = np.asarray(decay_ax.lines[0].get_ydata(), dtype=float)
    line_y = np.asarray(decay_ax.lines[-1].get_ydata(), dtype=float)
    assert float(np.max(np.abs(dots_y - line_y))) < 0.1


def test_p1_06_p1_37_pure_sh_reports_and_sh_cutoff_cmax(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[P1-06, P1-37] Pure SH 3D archives select z; higher SH cutoffs do not blow up cmax."""
    from wavesimfem import wave_reports
    from wavesimfem.analysis import plot_full_analysis

    nt, nx = 512, 11
    times = np.arange(nt, dtype=np.float64) * 5.0e-8
    x_src = 0.010
    xs = x_src + np.linspace(0.015, 0.065, nx)
    c_t = 3121.56
    tau = times[:, None] - (xs[None, :] - x_src) / c_t - 4.0e-6
    uz = np.exp(-0.5 * (tau / 1.5e-6) ** 2) * np.cos(2.0 * math.pi * 500e3 * tau)
    noise = 1.0e-25 * np.ones_like(uz)
    cfg = {
        "dimension": 3,
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "Aluminum",
                "thickness": 2.0e-3,
                "material_model": "isotropic",
                "rho": 2700.0,
                "E": 70.0e9,
                "nu": 0.33,
            },
        },
    }
    # f_max = 1.5 MHz crosses SH1 cutoff (780 kHz) and SH2 cutoff (1.56 MHz)
    arch = _synthetic_3d_plate_archive(
        tmp_path / "pure_sh_plate.npz",
        ux=noise,
        uy=noise,
        uz=uz,
        cfg=cfg,
        f_center=500e3,
        source_x=x_src,
    )
    captured_figs: list = []
    real_save = wave_reports._save

    def _capture(fig, base, formats, dpi):
        captured_figs.append((Path(base).name, fig))
        return real_save(fig, base, formats, dpi)

    monkeypatch.setattr(wave_reports, "_save", _capture)
    rep = wave_reports.write_structure_report(arch, tmp_path / "wr", formats=("png",), f_max=1.5e6)
    assert rep["summary"]["selected_component"] == "z"
    with np.load(tmp_path / "wr" / "wave_physics" / "spectral_arrays.npz") as sa:
        cmax = float(np.max(sa["phase_velocities_m_s"]))
    assert cmax < 1.25 * 6198.0, f"SH cutoff inflated cmax to {cmax:.1f} m/s"
    # Check SH reference curves are plotted with solid lines
    disp_fig = dict(captured_figs)["dispersion_and_modes"]
    cp_ax = disp_fig.axes[2]
    sh_lines = [ln for ln in cp_ax.lines if "SH" in ln.get_label()]
    assert sh_lines and all(ln.get_linestyle() == "-" for ln in sh_lines)

    # plot_full_analysis also selects u_3 cleanly
    full_path = plot_full_analysis(str(arch), str(tmp_path / "fa"), formats=("png",))
    assert Path(full_path).is_file()


def test_p1_08_p2_02_nonfree_plate_and_multiheight_sensors(tmp_path: Path) -> None:
    """[P1-08, P2-02] Non-free 3D plates are not Lamb-applicable; 1D sensor_y preserves regions."""
    from wavesimfem.lamb import lamb_eligibility_error, write_lamb_report

    cfg_fixed = {
        "dimension": 3,
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "Aluminum",
                "thickness": 2.0e-3,
                "material_model": "isotropic",
                "rho": 2700.0,
                "E": 70.0e9,
                "nu": 0.33,
            },
        },
        "solid_boundaries": {"bottom": "fixed"},
    }
    flat_fixed = {
        "dimension": 3,
        "structure_mode": "1_layer",
        "single_layer": cfg_fixed["structure"]["single_layer"],
        "solid_boundaries": {"top": "free", "bottom": "fixed"},
    }
    assert lamb_eligibility_error(flat_fixed) is not None

    nt, nx = 64, 9
    z = np.zeros((nt, nx))
    arch = _synthetic_3d_plate_archive(
        tmp_path / "fixed_plate.npz",
        ux=z,
        uy=z,
        uz=z,
        cfg=cfg_fixed,
        sensor_y=np.linspace(0.0, 2.0e-3, nx),
    )
    with np.load(arch) as data:
        prof = structure_profile(data)
    assert prof["family"] != "free_isotropic_plate"
    assert prof["lamb_applicable"] is False
    assert prof["sensor_regions"] == ["Aluminum"]
    with pytest.raises(ValueError, match="free"):
        write_lamb_report(arch, tmp_path / "lamb_out", formats=("png",))


def test_p1_38_p1_39_p2_18_spectra_and_sh_edge_cases() -> None:
    """[P1-38, P1-39, P2-18] Polarization rectilinearity/noise, slowness guards, SH exact cutoff."""
    # [P1-38] Circular Rayleigh wave -> rectilinearity == 0.5, degree_of_polarization == 1.0
    nt = 512
    dt = 1.0e-8  # fs = 100 MHz
    times = np.arange(nt, dtype=np.float64) * dt
    f0 = 10.0 / (nt * dt)
    ux = np.tile(np.cos(2.0 * math.pi * f0 * times)[:, None], (1, 4))
    uy = np.tile(np.sin(2.0 * math.pi * f0 * times)[:, None], (1, 4))
    uz = np.zeros_like(ux)
    pol_circ = polarization_spectrum_3d(times, ux, uy, uz, frequency_band=(0.5 * f0, 1.5 * f0))
    pk = int(np.argmax(pol_circ["relative_power_db"]))
    assert pol_circ["rectilinearity"][pk] == pytest.approx(0.5, abs=0.05)
    assert pol_circ["degree_of_polarization"][pk] == pytest.approx(1.0, abs=1e-3)

    # Weak ultrasonic noise floor (tr < 1e-30) preserves sh_fraction + psv_fraction == 1.0
    # Use exact Welch-segment bin so the Hann-windowed tone does not leak into noise bins.
    nseg = nt // 3
    f_bin = 4.0 / (nseg * dt)
    rng = np.random.default_rng(123)
    noise_u = rng.normal(scale=1.0e-13, size=(nt, 4))
    noise_v = rng.normal(scale=1.0e-13, size=(nt, 4))
    noise_w = rng.normal(scale=1.0e-13, size=(nt, 4))
    tone = np.cos(2.0 * math.pi * f_bin * times)[:, None]
    pol_weak = polarization_spectrum_3d(
        times,
        tone + noise_u,
        noise_v,
        noise_w,
        frequency_band=(2.0 * f_bin, 0.4 * (1.0 / dt)),
    )
    traces = np.real(np.trace(pol_weak["coherency_matrix"], axis1=1, axis2=2))
    assert float(np.median(traces)) < 1.0e-30
    finite_mask = np.isfinite(pol_weak["sh_fraction"])
    assert np.any(finite_mask)
    np.testing.assert_allclose(
        pol_weak["sh_fraction"][finite_mask] + pol_weak["psv_fraction"][finite_mask],
        1.0,
        atol=1e-12,
    )
    assert float(np.nanmedian(pol_weak["rectilinearity"])) < 0.8

    # [P1-39, POST-F002] Zero-aperture (point or 1D line) coords rejected; 2D planar zero signal gives NaN peaks; np.int64 accepted
    s_grid = np.linspace(-4e-4, 4e-4, 11)
    same_coords = np.zeros((4, 3))
    with pytest.raises(ValueError, match="aperture"):
        slowness_spectrum_3d(times, same_coords, ux, s_grid, s_grid)
    line_coords = np.column_stack([np.linspace(0.0, 0.03, 4), np.zeros(4), np.zeros(4)])
    with pytest.raises(ValueError, match="aperture"):
        slowness_spectrum_3d(times, line_coords, ux, s_grid, s_grid)
    planar_coords = np.array(
        [[0.0, 0.0, 0.0], [0.03, 0.0, 0.0], [0.0, 0.0, 0.03], [0.03, 0.0, 0.03]]
    )
    zero_res = slowness_spectrum_3d(
        times,
        planar_coords,
        np.zeros_like(ux),
        s_grid,
        s_grid,
        max_frequencies=np.int64(8),
    )
    assert np.all(np.isnan(zero_res["peak_sx"]))
    assert np.all(np.isnan(zero_res["peak_sz"]))
    assert np.all(np.isnan(zero_res["peak_speed"]))
    assert np.all(np.isnan(zero_res["peak_azimuth_rad"]))

    # [P2-18] Exact SH cutoff never returns NaN; bool frequency/source_position rejected; np.int64 max_mode
    for n_mode in (1, 2, 3, 5):
        for h_val in (1.3e-3, 2.0e-3, 3.7e-3):
            for ct_val in (2917.3, 3121.56, 3240.1):
                f_cut = n_mode * ct_val / (2.0 * h_val)
                assert sh_wavenumber(f_cut, h_val, ct_val, mode=n_mode) == 0.0
                assert sh_group_velocity(f_cut, h_val, ct_val, mode=n_mode) == 0.0
    with pytest.raises(ValueError):
        sh_wavenumber(True, 2e-3, 3120.0)  # type: ignore[arg-type]
    curves_np = sh_dispersion_curves(np.array([1.0e6, 2.0e6]), 2e-3, 3120.0, max_mode=np.int64(2))
    assert len(curves_np) >= 2
    with pytest.raises(ValueError, match="source_position"):
        measure_packets(
            times,
            np.linspace(0.01, 0.04, 4),
            np.zeros_like(ux),
            np.zeros_like(ux),
            source_position=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="source_position"):
        measure_packets(
            times,
            np.linspace(0.01, 0.04, 4),
            np.zeros_like(ux),
            np.zeros_like(ux),
            options={"spreading_model": "3d_body"},
        )


def test_characterisation_z_particle_motion_includes_uz_and_rejects_noise_zoom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[POST-F001] component='z' particle_motion plots uz plane and never magnifies 1e-24 noise."""
    from wavesimfem import characterisation_plots

    nt, nx = 512, 7
    times = np.arange(nt, dtype=np.float64) * 5.0e-8
    x_src = 0.010
    xs = x_src + np.linspace(0.015, 0.045, nx)
    tau = times[:, None] - (xs[None, :] - x_src) / 3120.0 - 4.0e-6
    uz = 1.0e-9 * np.exp(-0.5 * (tau / 1.5e-6) ** 2) * np.cos(2.0 * math.pi * 400e3 * tau)
    rng = np.random.default_rng(7)
    ux_noise = rng.normal(scale=1.0e-24, size=uz.shape)
    uy_noise = rng.normal(scale=1.0e-24, size=uz.shape)
    cfg = {
        "dimension": 3,
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "al",
                "thickness": 2e-3,
                "material_model": "isotropic",
                "rho": 2700.0,
                "E": 70e9,
                "nu": 0.33,
            },
        },
    }
    arch = _synthetic_3d_plate_archive(
        tmp_path / "sh0_noise.npz",
        ux=ux_noise,
        uy=uy_noise,
        uz=uz,
        cfg=cfg,
        source_x=x_src,
        f_center=400e3,
    )
    pm_figs: list = []
    real_save = characterisation_plots._save

    def _capture(fig, base, formats, dpi):
        if Path(base).name == "particle_motion":
            pm_figs.append(fig)
        return real_save(fig, base, formats, dpi)

    monkeypatch.setattr(characterisation_plots, "_save", _capture)
    rep = write_characterisation(
        arch,
        tmp_path / "out",
        options={"enabled": True, "component": "z"},
        formats=("png",),
    )
    assert pm_figs
    ax0 = pm_figs[0].axes[0]
    assert "$u_z$" in ax0.get_ylabel()
    assert ax0.get_ylim()[1] > 500.0  # ~1080 pm driven by 1 nm uz, never 1e-12 pm noise zoom
    assert "$u_z$" in rep["figure_notes"]["particle_motion"]


def test_slowness_spectrum_3d_1d_array_does_not_fabricate_transverse_slowness() -> None:
    """[POST-F002] slowness_spectrum_3d rejects 1D arrays along x or z instead of fabricating peaks."""
    nt = 128
    dt = 1.0e-7
    times = np.arange(nt, dtype=np.float64) * dt
    s_grid = np.linspace(-4.0e-4, 4.0e-4, 21)
    xs = np.linspace(0.0, 0.030, 8)
    tau = times[:, None] - xs[None, :] / 4000.0 - 4.0e-6
    sig = np.exp(-0.5 * (tau / 1.5e-6) ** 2) * np.cos(2.0 * math.pi * 400e3 * tau)

    coords_x_only = np.column_stack([xs, np.zeros(8), np.zeros(8)])
    coords_z_only = np.column_stack([np.zeros(8), np.zeros(8), xs])
    for coords in (coords_x_only, coords_z_only):
        with pytest.raises(ValueError, match="aperture"):
            slowness_spectrum_3d(times, coords, sig, s_grid, s_grid)
