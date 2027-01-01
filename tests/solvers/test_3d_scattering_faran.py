"""Phase 5 3D Faran elastic/rigid sphere scattering V&V gates.

Covers V&V Gates:
  - V0.4: 3D Faran elastic & rigid sphere modal stability, unitarity < 1e-14 across
          ka in [1e-4, 50], n = 0..35, rigid limit < 1e-7, form function & 3D
          baseline subtraction.
  - V2.5 (@pytest.mark.slow): Zero-free-parameter 3D Faran elastic aluminium sphere
          in water transient waveform match < 1.5% L2 across theta in [0, pi] on
          curved Tet15 (CJT) and curved O-grid Hex27 (GLL).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.device import select_device
from wavesimfem.scattering import (
    _spherical_bessel_correction,
    faran_sphere_form_function,
    faran_sphere_modal_coefficients,
    faran_transient_sphere_monopole_pressure,
    rigid_sphere_modal_coefficients,
    subtract_baseline,
)
from wavesimfem.solvers import build_problem, solve_explicit_csr

try:
    import gmsh  # noqa: F401

    HAS_GMSH = True
except ImportError:
    HAS_GMSH = False

_HAS_CUDA = select_device("auto", log_func=None).is_gpu

# Standard aluminium sphere in water properties
_RHO_S = 2700.0
_E_S = 70.0e9
_NU_S = 0.33
_MU_S = _E_S / (2.0 * (1.0 + _NU_S))
_LAM_S = _E_S * _NU_S / ((1.0 + _NU_S) * (1.0 - 2.0 * _NU_S))
_C_L = math.sqrt((_LAM_S + 2.0 * _MU_S) / _RHO_S)
_C_T = math.sqrt(_MU_S / _RHO_S)
_RHO_F = 1000.0
_C_F = 1500.0


# ---------------------------------------------------------------------------
# Gate V0.4: 3D Faran Sphere Unitarity, Small-ka Stability & Rigid Limit
# ---------------------------------------------------------------------------
def test_v04_faran_sphere_unitarity_and_small_ka_stability() -> None:
    """Lossless unitarity |1 + 2 R_n| == 1 (< 1e-14) over ka in [1e-4, 50], n = 0..35."""
    a = 0.005
    ka = np.geomspace(1e-4, 50.0, 200)
    omega = ka * (_C_F / a)

    R_el = faran_sphere_modal_coefficients(
        omega,
        radius=a,
        rho_s=_RHO_S,
        c_L=_C_L,
        c_T=_C_T,
        rho_f=_RHO_F,
        c_f=_C_F,
        n_max=35,
    )
    assert R_el.shape == (36, 200)
    assert np.isfinite(R_el).all()
    unitarity_err = float(np.max(np.abs(np.abs(1.0 + 2.0 * R_el) - 1.0)))
    assert unitarity_err < 1e-14, f"Elastic sphere unitarity error {unitarity_err:.3e} >= 1e-14"

    # Zero-frequency limit must vanish cleanly
    R_zero = faran_sphere_modal_coefficients(
        np.array([0.0]),
        radius=a,
        rho_s=_RHO_S,
        c_L=_C_L,
        c_T=_C_T,
        rho_f=_RHO_F,
        c_f=_C_F,
        n_max=10,
    )
    assert np.all(R_zero == 0.0)

    # Rigid sphere unitarity
    R_rig = rigid_sphere_modal_coefficients(omega / _C_F, radius=a, n_max=35)
    assert np.isfinite(R_rig).all()
    rig_err = float(np.max(np.abs(np.abs(1.0 + 2.0 * R_rig) - 1.0)))
    assert rig_err < 1e-14, f"Rigid sphere unitarity error {rig_err:.3e} >= 1e-14"


def test_v04_faran_sphere_rigid_limit_form_function_and_3d_baseline() -> None:
    """Elastic sphere -> rigid limit (< 1e-7), form function optics, and 3D subtract_baseline."""
    a = 0.005
    ka = np.array([0.1, 0.5, 1.5, 3.0, 6.0, 10.0])
    omega = ka * (_C_F / a)
    R_rig = rigid_sphere_modal_coefficients(omega / _C_F, radius=a, n_max=20)
    R_stiff = faran_sphere_modal_coefficients(
        omega,
        radius=a,
        rho_s=_RHO_S * 1e9,
        c_L=_C_L * 1e4,
        c_T=_C_T * 1e4,
        rho_f=_RHO_F,
        c_f=_C_F,
        n_max=20,
    )
    diff = float(np.max(np.abs(R_stiff - R_rig)))
    assert diff < 1e-7, f"Elastic -> rigid sphere mismatch {diff:.3e} >= 1e-7"

    # High-ka rigid sphere specular backscattering |f_inf(theta=pi)| -> 1
    f_high = np.array([40.0 * _C_F / (2.0 * math.pi * a)])
    f_inf = faran_sphere_form_function(
        f_high,
        np.array([0.0, 0.5 * math.pi, math.pi]),
        radius=a,
        rho_s=_RHO_S,
        c_L=_C_L,
        c_T=_C_T,
        rho_f=_RHO_F,
        c_f=_C_F,
        rigid=True,
    )
    assert f_inf.shape == (1, 3) and np.isfinite(f_inf).all()
    assert abs(abs(f_inf[0, 2]) - 1.0) < 0.05

    # Exact 3D free-space incident monopole check: p_inc(r, t) scales as 1 / R
    times = np.linspace(0.0, 20.0e-6, 401)
    coords = np.array([[0.010, 0.0, 0.0], [0.020, 0.0, 0.0]], dtype=np.float64)
    p_inc, p_scat = faran_transient_sphere_monopole_pressure(
        times,
        coords,
        source_center=(0.0, 0.0, 0.0),
        excitation_width=3.0e-3,
        source_amplitude=1.0,
        source_type="ricker",
        f_center=250.0e3,
        sphere_center=(-0.030, 0.0, 0.0),
        radius=0.005,
        rho_s=_RHO_S,
        c_L=_C_L,
        c_T=_C_T,
        rho_f=_RHO_F,
        c_f=_C_F,
    )
    assert p_inc.shape == (401, 2) and p_scat.shape == (401, 2)
    assert np.isfinite(p_inc).all() and np.isfinite(p_scat).all()
    # Peak incident pressure at R=20mm must be 0.5x peak at R=10mm (exact 1/R spherical spreading!)
    ratio = float(np.max(np.abs(p_inc[:, 1])) / np.max(np.abs(p_inc[:, 0])))
    assert abs(ratio - 0.5) < 1e-3, f"3D monopole 1/R peak ratio {ratio:.6f} != 0.5"

    # 3D subtract_baseline accepts (N, 3) sensor_coords
    arch_tot = {"times": times, "sensor_coords": coords, "sensor_data_pressure": p_inc + p_scat}
    arch_base = {"times": times, "sensor_coords": coords, "sensor_data_pressure": p_inc}
    sub = subtract_baseline(arch_tot, arch_base)
    assert np.max(np.abs(sub["scattered"] - p_scat)) < 1e-13 * np.max(np.abs(p_inc + p_scat))


def test_p1_40_negative_real_frequency_conjugate_symmetry_no_warnings() -> None:
    """[P1-40] Negative real frequencies obey R(-w) = conj(R(w)) with zero warnings."""
    import warnings

    a = 0.005
    ka_pos = np.array([0.2, 1.5, 5.0])
    w_pos = ka_pos * (_C_F / a)
    w_two_sided = np.concatenate([w_pos, -w_pos])
    kf_two_sided = w_two_sided / _C_F

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r_rig = rigid_sphere_modal_coefficients(kf_two_sided, radius=a, n_max=15)
        r_el = faran_sphere_modal_coefficients(
            w_two_sided,
            radius=a,
            rho_s=_RHO_S,
            c_L=_C_L,
            c_T=_C_T,
            rho_f=_RHO_F,
            c_f=_C_F,
            n_max=15,
        )
        # Mixed real-negative + complex array must also match cleanly
        w_mixed = np.array([-w_pos[1], w_pos[1] + 1.0j, -w_pos[1] + 1.0j])
        r_mix_el = faran_sphere_modal_coefficients(
            w_mixed,
            radius=a,
            rho_s=_RHO_S,
            c_L=_C_L,
            c_T=_C_T,
            rho_f=_RHO_F,
            c_f=_C_F,
            n_max=10,
        )
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    np.testing.assert_allclose(r_rig[:, 3:], np.conj(r_rig[:, :3]), atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(r_el[:, 3:], np.conj(r_el[:, :3]), atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(r_mix_el[:, 0], np.conj(r_el[:11, 1]), atol=1e-14, rtol=1e-14)
    # Continuity with upper half-plane limit R(-w + i*eps) -> conj(R(+w))
    eps = 1.0e-6 * w_pos[1]
    r_uhp = faran_sphere_modal_coefficients(
        np.array([-w_pos[1] + 1j * eps]),
        radius=a,
        rho_s=_RHO_S,
        c_L=_C_L,
        c_T=_C_T,
        rho_f=_RHO_F,
        c_f=_C_F,
        n_max=10,
    )
    np.testing.assert_allclose(r_uhp[:, 0], r_el[:11, 4], atol=1e-4, rtol=1e-4)


def test_p1_41_p2_17_near_surface_convergence_and_bessel_correction() -> None:
    """[P1-41, P2-17] Near-surface transient accuracy & high-ka / complex-Im Bessel correction."""
    # [P2-17] Underflowed high-ka continued fraction & large Im(x) jve scaling
    d_sic = _spherical_bessel_correction(400, np.array([50.0 + 0.0j]))[0]
    assert abs(d_sic.real - 3.125459575373975) < 1e-12
    d_cplx = _spherical_bessel_correction(5, np.array([5.0 + 800.0j]))[0]
    assert np.isfinite(d_cplx) and abs(d_cplx - (-794.0 + 5.0j)) < 0.1

    # Exponentially scaled Hankel log-derivatives stay accurate at large |Im(x)|
    # and fall back cleanly to -n / -(n+1) at tiny |x| without warnings.
    from wavesimfem.scattering import _safe_hankel1_logderiv, _safe_spherical_h1_logderiv

    z_large_im = np.array([10.0 + 500.0j, 10.0 - 500.0j], dtype=np.complex128)
    z_tiny = np.array([1e-100 + 0.0j], dtype=np.complex128)
    with np.errstate(invalid="raise", divide="raise", over="raise"):
        g2d = _safe_hankel1_logderiv(3, z_large_im)
        g3d = _safe_spherical_h1_logderiv(3, z_large_im)
        g2d_tiny = _safe_hankel1_logderiv(3, z_tiny)
        g3d_tiny = _safe_spherical_h1_logderiv(3, z_tiny)
    np.testing.assert_allclose(g2d, [-500.508729 + 9.999826j, 499.508764 + 9.999824j], atol=1e-4)
    np.testing.assert_allclose(g3d, [-501.011971 + 9.999761j, 499.012019 + 9.999759j], atol=1e-4)
    assert g2d_tiny[0] == -3.0 + 0.0j
    assert g3d_tiny[0] == -4.0 + 0.0j

    # [P1-41] Near-surface source (R_s = 1.15 a) & surface receivers (r_rec = a)
    a = 5.0e-3
    times = np.linspace(0.0, 25.0e-6, 251)
    coords = np.array([[a, 0.0, 0.0], [0.0, a, 0.0], [-a, 0.0, 0.0]], dtype=np.float64)
    kw = dict(
        source_center=(-1.15 * a, 0.0, 0.0),
        excitation_width=1.5e-3,
        source_amplitude=1.0,
        source_type="ricker",
        f_center=80.0e3,
        sphere_center=(0.0, 0.0, 0.0),
        radius=a,
        rho_s=_RHO_S,
        c_L=_C_L,
        c_T=_C_T,
        rho_f=_RHO_F,
        c_f=_C_F,
    )
    for rigid in (True, False):
        _, scat_def = faran_transient_sphere_monopole_pressure(times, coords, rigid=rigid, **kw)
        _, scat_ref = faran_transient_sphere_monopole_pressure(
            times, coords, rigid=rigid, n_max=220, **kw
        )
        assert np.isfinite(scat_def).all() and np.isfinite(scat_ref).all()
        rel = float(np.linalg.norm(scat_def - scat_ref) / np.linalg.norm(scat_ref))
        assert rel < 1e-6, f"Near-surface default truncation err ({rigid=}): {rel:.3e}"


def test_faran_3d_sphere_errstate_exact_bessel_zeros_and_empty_coords(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """3D sphere modals are warning-free under strict errstate and pole-free at exact j_n zeros."""
    import wavesimfem.scattering as scat_mod

    a = 0.005
    ka = np.r_[0.0, np.geomspace(1e-18, 200.0, 91)]
    omega = ka * (_C_F / a)
    with np.errstate(invalid="raise", divide="raise", over="raise"):
        r_rig = rigid_sphere_modal_coefficients(omega / _C_F, radius=a, n_max=60)
        r_el = faran_sphere_modal_coefficients(
            omega,
            radius=a,
            rho_s=_RHO_S,
            c_L=_C_L,
            c_T=_C_T,
            rho_f=_RHO_F,
            c_f=_C_F,
            n_max=60,
        )
        r_cplx = faran_sphere_modal_coefficients(
            omega + 1.0e3j,
            radius=a,
            rho_s=_RHO_S,
            c_L=_C_L,
            c_T=_C_T,
            rho_f=_RHO_F,
            c_f=_C_F,
            n_max=40,
        )
    assert np.isfinite(r_rig).all() and np.isfinite(r_el).all() and np.isfinite(r_cplx).all()
    np.testing.assert_allclose(np.abs(1.0 + 2.0 * r_rig), 1.0, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.abs(1.0 + 2.0 * r_el), 1.0, rtol=1e-13, atol=1e-13)

    # Exact float64 complex zeros of j_2 and j_13: pole preserved & R_n smooth across root
    for n_mode, z_zero in ((2, 5.7634591968945497), (13, 18.351261495947274)):
        assert np.isinf(_spherical_bessel_correction(n_mode, np.array([z_zero + 0j]))[0])
        w0 = z_zero * _C_T / a
        w_probe = np.array([w0 * (1.0 - 1e-7), w0, w0 * (1.0 + 1e-7)])
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            r_probe = faran_sphere_modal_coefficients(
                w_probe,
                radius=a,
                rho_s=_RHO_S,
                c_L=_C_L,
                c_T=_C_T,
                rho_f=_RHO_F,
                c_f=_C_F,
                n_max=n_mode + 1,
            )
        r_mid = 0.5 * (r_probe[n_mode, 0] + r_probe[n_mode, 2])
        assert abs(r_probe[n_mode, 1] - r_mid) / abs(r_mid) < 1e-9
        assert np.isclose(abs(1.0 + 2.0 * r_probe[n_mode, 1]), 1.0, atol=1e-13)

    # Large-z exact zero (where fixed-depth CF would diverge) stays continuous via pole-free pair
    z_hi = 38.883630955476926  # 10th zero of j_5
    w_hi = z_hi * _C_T / a
    w_hi_probe = np.array([w_hi * (1.0 - 1e-7), w_hi, w_hi * (1.0 + 1e-7)])
    real_jve = scat_mod.jve

    def _exact_zero_jve(v: float, z: np.ndarray) -> np.ndarray:
        out = real_jve(v, z)
        if v == 5.5:
            out = np.where(np.isclose(z, z_hi, rtol=1e-14, atol=0.0), 0.0 + 0.0j, out)
        return out

    monkeypatch.setattr(scat_mod, "jve", _exact_zero_jve)
    r_hi = faran_sphere_modal_coefficients(
        w_hi_probe,
        radius=a,
        rho_s=_RHO_S,
        c_L=_C_L,
        c_T=_C_T,
        rho_f=_RHO_F,
        c_f=_C_F,
        n_max=6,
    )
    r_hi_mid = 0.5 * (r_hi[5, 0] + r_hi[5, 2])
    assert abs(r_hi[5, 1] - r_hi_mid) / abs(r_hi_mid) < 1e-8
    assert np.isclose(abs(1.0 + 2.0 * r_hi[5, 1]), 1.0, atol=1e-13)

    # Empty sensor_coords raises a clear validation error
    with pytest.raises(ValueError, match="sensor_coords"):
        faran_transient_sphere_monopole_pressure(
            np.linspace(0.0, 10.0e-6, 32),
            np.empty((0, 3), dtype=np.float64),
            source_center=(-0.015, 0.0, 0.0),
            excitation_width=2.0e-3,
            source_amplitude=1.0,
            source_type="ricker",
            f_center=100.0e3,
            radius=a,
            rho_s=_RHO_S,
            c_L=_C_L,
            c_T=_C_T,
            rho_f=_RHO_F,
            c_f=_C_F,
        )


# ---------------------------------------------------------------------------
# Gate V2.5: Zero-Free-Parameter 3D Faran Elastic Sphere Transient Benchmark
# ---------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.skipif(not (HAS_GMSH and _HAS_CUDA), reason="gmsh and CUDA GPU are required")
@pytest.mark.parametrize(("elem_type", "lumping"), [("tet", "cjt"), ("hex", "gll")])
def test_v25_3d_faran_elastic_sphere_transient_zero_free_params(
    elem_type: str, lumping: str
) -> None:
    """Zero-free-parameter 3D Faran aluminium sphere in water: < 1.5% L2 across theta in [0, pi]."""
    a = 5.0e-3
    r_rec = 10.0e-3
    r_src = 16.0e-3  # 6 mm = 4*sigma from th=180 deg receiver (outside Gaussian source support)
    f0 = 120.0e3  # lambda_f = 12.5 mm -> ka = 2.51 (elastic Mie resonances strongly excited)
    width = 4.5e-3
    duration = 28.0e-6

    # Receivers spanning theta in [0, pi] (forward = +x, broadside = +y/+z, backscatter = -x)
    # Note: source is at (-r_src, 0, 0), so forward direction is +x (gamma = pi -> theta_scat = 0)
    angles = np.linspace(0.0, math.pi, 7)
    # Place receivers at angle theta measured from +x (forward) in (x, y) and tilted (x, z) planes
    sensor_pts = [[r_rec * math.cos(th), r_rec * math.sin(th), 0.0] for th in angles] + [
        [r_rec * math.cos(0.5 * math.pi), 0.0, r_rec * math.sin(0.5 * math.pi)],
    ]

    h_sph = 1.6e-3 if elem_type == "tet" else 1.8e-3
    h_fl = 1.65e-3 if elem_type == "tet" else 2.0e-3
    h_out = 3.0e-3 if elem_type == "tet" else 3.6e-3

    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "mesh": {
                "source": "parametric_defect",
                "element_type": elem_type,
                "degree": 2,
                "lumping": lumping,
                "mesh_size": h_fl,
            },
            "structure": {
                "mode": "custom_mesh",
                "parametric": {
                    "geometry": "sphere_in_fluid",
                    "radius_sphere": a,
                    "radius_outer": 42.0e-3,
                    "radius_inner_sponge": 24.0e-3,
                    "h_sphere": h_sph,
                    "h_fluid": h_fl,
                    "h_outer": h_out,
                },
                "regions": [
                    {
                        "name": "sphere",
                        "material_model": "isotropic",
                        "rho": _RHO_S,
                        "E": _E_S,
                        "nu": _NU_S,
                    },
                    {
                        "name": "fluid",
                        "material_model": "fluid",
                        "rho": _RHO_F,
                        "c_fluid": _C_F,
                    },
                ],
            },
            "acoustic_boundaries": {"outer": "radiation"},
            "absorbing_boundaries": {
                "type": "radial",
                "radial": {"center": [0.0, 0.0, 0.0], "r_in": 24.0e-3, "r_out": 42.0e-3},
            },
            "excitation": {
                "source_kind": "acoustic_volume",
                "source_type": "ricker",
                "f_center": f0,
                "source_amplitude": 1.0,
                "source_center": [-r_src, 0.0, 0.0],
                "excitation_width": width,
                "source_region": "fluid",
            },
            "sensors": {
                "observable": "pressure",
                "region": "fluid",
                "points": sensor_pts,
            },
            "solver": {
                "type": "explicit",
                "integrator": "rk4",
                "step_bound": "certified",
                "CFL": 0.75,
                "duration": duration,
                "device": "cuda:0",
            },
            "postprocess": {"run_postprocess": False},
        }
    )

    model = build_problem(cfg)
    dev = select_device("cuda:0", log_func=None)
    res = solve_explicit_csr(model, device=dev, quiet=True)
    p_sim = res.histories["sensor_data_pressure"]

    # Zero-free-parameter analytical Faran 3D sphere synthesis
    p_inc, p_scat = faran_transient_sphere_monopole_pressure(
        res.times,
        np.asarray(sensor_pts, dtype=np.float64),
        source_center=(-r_src, 0.0, 0.0),
        excitation_width=width,
        source_amplitude=1.0,
        source_type="ricker",
        f_center=f0,
        sphere_center=(0.0, 0.0, 0.0),
        radius=a,
        rho_s=_RHO_S,
        c_L=_C_L,
        c_T=_C_T,
        rho_f=_RHO_F,
        c_f=_C_F,
    )
    p_ref = p_inc + p_scat
    # Verify scattered field is genuinely substantial (> 10% of total!)
    assert float(np.linalg.norm(p_scat) / np.linalg.norm(p_ref)) > 0.10

    rel_l2 = float(np.linalg.norm(p_sim - p_ref) / np.linalg.norm(p_ref))
    assert rel_l2 < 0.015, (
        f"3D Faran elastic sphere ({elem_type}/{lumping}) unscaled L2 error "
        f"{100 * rel_l2:.3f}% >= 1.5%"
    )


def test_sphere_modal_coefficients_complex_frequency_scaled() -> None:
    from scipy.special import hankel1, jv

    a = 0.005
    x_vals = np.array([10.0 - 1000.0j, 10.0 - 400.0j, 10.0 + 50.0j, 10.0 + 340.0j], dtype=complex)
    kw = dict(radius=a, rho_s=_RHO_S, c_L=_C_L, c_T=_C_T, rho_f=_RHO_F, c_f=_C_F, n_max=5)
    with np.errstate(invalid="raise", divide="raise", over="raise"):
        r_rig = rigid_sphere_modal_coefficients(x_vals / a, radius=a, n_max=5)
        r_el = faran_sphere_modal_coefficients(x_vals * (_C_F / a), **kw)
    assert np.isfinite(r_rig).all() and np.isfinite(r_el).all()
    np.testing.assert_allclose(r_rig[:, :2], -0.5 + 0.0j, atol=1e-12)
    np.testing.assert_allclose(r_el[:, :2], -0.5 + 0.0j, atol=1e-12)
    # Exact check of spherical rigid R_n = -(n j_n - x j_{n+1}) / (n h_n^(1) - x h_{n+1}^(1)).
    for idx in (2, 3):
        z = x_vals[idx]
        exact = np.array(
            [
                -(n * jv(n + 0.5, z) - z * jv(n + 1.5, z))
                / (n * hankel1(n + 0.5, z) - z * hankel1(n + 1.5, z))
                for n in range(6)
            ]
        )
        np.testing.assert_allclose(r_rig[:, idx], exact, rtol=1e-12)
    x_ovf = np.array([10.0 + 400.0j], dtype=complex)
    with np.errstate(invalid="raise", divide="raise", over="raise"):
        with pytest.raises(OverflowError, match="overflows float64"):
            rigid_sphere_modal_coefficients(x_ovf / a, radius=a, n_max=2)
        with pytest.raises(OverflowError, match="overflows float64"):
            faran_sphere_modal_coefficients(x_ovf * (_C_F / a), **{**kw, "n_max": 2})
