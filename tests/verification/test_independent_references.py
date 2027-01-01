"""Independent-reference numerical verification across constitutive, scattering, implicit, and 3D solvers.

Every test compares WaveSimFEM's newly added v1.5.0 numerical and validation code
against an independent reference implemented directly in this module (Miller
backward recurrence, direct 3x3 Faran determinant, SciPy ``Rotation`` + brute-force
4th-order tensor contraction, dense linear/eigen solves, independent collocated-GLL
3D curved-hex assembly, central differences / strict ``gradcheck(nondet_tol=0.0)``,
and analytical plane-wave/polarization formulas).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.spatial.transform import Rotation
from scipy.special import eval_legendre, hankel1, legendre, spherical_jn

from wavesimfem.config import normalize_mpi_grid, parse_and_resolve_config
from wavesimfem.constitutive_3d import (
    bunge_zxz_rotation_matrix,
    christoffel_speeds_3d,
    mandel_speed_bounds_3d,
    parse_voigt_3d,
    rotate_voigt_3d,
    validate_tensor_3d,
)
from wavesimfem.geometry_spec import parse_irregular_spec
from wavesimfem.implicit_precond import (
    AdaptiveImplicitLinearSolver,
    build_nodal_block_jacobi_inv,
    preconditioned_cg,
    preconditioned_minres,
)
from wavesimfem.lamb import lamb_eligibility_error, sh_wavenumber
from wavesimfem.materials import structure_from_config
from wavesimfem.matrix_free.model_3d import build_matrix_free_model_3d
from wavesimfem.matrix_free.mpi_3d import _resolve_cuda_aware, run_local_mpi_3d
from wavesimfem.matrix_free.unstructured_hex3d import (
    UnstructuredHexCPUExecutor3D,
    UnstructuredHexCUDAExecutor3D,
    build_unstructured_hex_model_3d,
)
from wavesimfem.meshing import build_irregular_cavity_3d_mesh
from wavesimfem.scattering import (
    _spherical_bessel_correction,
    faran_sphere_modal_coefficients,
    faran_transient_sphere_monopole_pressure,
)
from wavesimfem.solvers import build_problem, solve_explicit
from wavesimfem.sparse_ops import assemble_sparse_operators
from wavesimfem.wave_spectra import polarization_spectrum_3d, slowness_spectrum_3d


# ---------------------------------------------------------------------------
# Helpers: independent references written from first principles
# ---------------------------------------------------------------------------
def _independent_miller_ratio(n: int, x: complex, extra: int = 80) -> complex:
    """Compute j_{n+1}(x) / j_n(x) independently via downward Miller recurrence."""
    if x == 0:
        return 0.0 + 0.0j
    n_start = max(n + extra, math.ceil(abs(x)) + extra)
    r = 0.0 + 0.0j
    for k in range(n_start, n, -1):
        # j_{k-1}(x) + j_{k+1}(x) = (2k+1)/x * j_k(x)  =>  j_k/j_{k-1} = 1 / ((2k+1)/x - r)
        r = 1.0 / ((2 * k + 1) / x - r)
    return r


def _independent_faran_3x3(
    n: int,
    ka: complex,
    k1a: complex,
    k2a: complex,
    rho_f: float,
    rho_s: float,
    *,
    rigid: bool = False,
) -> complex:
    """Direct 3x3 Faran (1951) modal reflection coefficient R_n using scipy.special."""

    def _jn_z(m: int, z: complex) -> complex:
        return complex(spherical_jn(m, z))

    def _jnp_z(m: int, z: complex) -> complex:
        return complex(spherical_jn(m, z, derivative=True))

    def _hn_z(m: int, z: complex) -> complex:
        return complex(np.sqrt(0.5 * math.pi / z) * hankel1(m + 0.5, z))

    def _hnp_z(m: int, z: complex) -> complex:
        # h_n'(z) = (n / z) h_n(z) - h_{n+1}(z)
        return (m / z) * _hn_z(m, z) - _hn_z(m + 1, z)

    jf = _jn_z(n, ka)
    xjp = ka * _jnp_z(n, ka)
    hf = _hn_z(n, ka)
    xhp = ka * _hnp_z(n, ka)

    if rigid:
        return -xjp / xhp

    d1 = k1a * _jn_z(n + 1, k1a) / _jn_z(n, k1a)
    d2 = k2a * _jn_z(n + 1, k2a) / _jn_z(n, k2a)
    u = 0.5 * k2a * k2a
    iota = (rho_f / rho_s) * u
    a11 = (n * n - n - u) + 2.0 * d1
    a12 = n * (n + 1) * (n - 1 - d2)
    a21 = (n - 1) - d1
    a22 = (n * n - 1 - u) + d2
    u1 = n - d1
    u2 = float(n * (n + 1))

    if n == 0:
        return -(xjp * a11 + jf * iota * u1) / (xhp * a11 + hf * iota * u1)

    m_mat = np.array(
        [
            [a11, a12, hf],
            [a21, a22, 0.0],
            [iota * u1, iota * u2, -xhp],
        ],
        dtype=np.complex128,
    )
    rhs = np.array([-jf, 0.0, xjp], dtype=np.complex128)
    return complex(np.linalg.solve(m_mat, rhs)[2])


def _voigt_to_tensor4(C: np.ndarray) -> np.ndarray:
    """Convert 6x6 IEEE-176 Voigt stiffness matrix to full 3x3x3x3 elasticity tensor."""
    pairs = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    T = np.zeros((3, 3, 3, 3), dtype=np.float64)
    for row_v, (i, j) in enumerate(pairs):
        for col_v, (k, m) in enumerate(pairs):
            val = float(C[row_v, col_v])
            for a, b in ((i, j), (j, i)):
                for c, d in ((k, m), (m, k)):
                    T[a, b, c, d] = val
    return T


def _tensor4_to_voigt(T: np.ndarray) -> np.ndarray:
    """Extract 6x6 IEEE-176 Voigt matrix from a 3x3x3x3 symmetric elasticity tensor."""
    pairs = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    C = np.zeros((6, 6), dtype=np.float64)
    for row_v, (i, j) in enumerate(pairs):
        for col_v, (k, m) in enumerate(pairs):
            C[row_v, col_v] = T[i, j, k, m]
    return C


def _independent_gll_1d(degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 1D Gauss-Lobatto-Legendre nodes, weights, and differentiation matrix on [-1, 1]."""
    p = int(degree)
    if p == 1:
        xi = np.array([-1.0, 1.0], dtype=np.float64)
    else:
        poly_d = np.polyder(legendre(p))
        interior = np.sort(np.roots(poly_d).real)
        xi = np.concatenate(([-1.0], interior, [1.0]))
    lp = eval_legendre(p, xi)
    w = 2.0 / (p * (p + 1) * lp * lp)
    # Lagrange differentiation matrix D[i, j] = l'_j(xi_i)
    n = p + 1
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                D[i, j] = lp[i] / (lp[j] * (xi[i] - xi[j]))
        D[i, i] = -np.sum(D[i, :])
    return xi, w, D


def _independent_assemble_gll_hex3d_fluid(
    nodes: np.ndarray,
    conn: np.ndarray,
    inv_K: np.ndarray,
    inv_rho: np.ndarray,
    degree: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Independently assemble dense collocated-GLL M_p (diagonal) and K_p for curved 3D hexes."""
    n_nodes = len(nodes)
    p1 = degree + 1
    _, w1, D1 = _independent_gll_1d(degree)
    w3 = (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).ravel()
    M_diag = np.zeros(n_nodes, dtype=np.float64)
    K_dense = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    nn = p1**3
    for e_i in range(len(conn)):
        c = conn[e_i]
        xyz = nodes[c].reshape(p1, p1, p1, 3)
        # Derivatives wrt (xi, eta, zeta) matching uhex3d (iz, iy, ix) = (k, j, i) ordering
        d_xi = np.einsum("ia,kjad->kjid", D1, xyz)
        d_eta = np.einsum("jb,kbad->kjad", D1, xyz).transpose(0, 1, 2, 3)
        d_zeta = np.einsum("kc,cjid->kjid", D1, xyz)
        J = np.stack([d_xi, d_eta, d_zeta], axis=-1).reshape(nn, 3, 3)
        detJ = np.linalg.det(J)
        assert np.all(detJ > 0.0)
        invJ = np.linalg.inv(J)  # invJ[q, ref, phys] = d(xi_ref)/d(x_phys)

        # Build physical gradient matrix G[q, phys, local_node]
        # Reference basis derivatives at collocated GLL nodes q=(k,j,i)
        eye = np.eye(p1)
        g_xi = np.einsum("kc,jb,ia->kjicba", eye, eye, D1).reshape(nn, nn)
        g_eta = np.einsum("kc,jb,ia->kjicba", eye, D1, eye).reshape(nn, nn)
        g_zeta = np.einsum("kc,jb,ia->kjicba", D1, eye, eye).reshape(nn, nn)
        G_ref = np.stack([g_xi, g_eta, g_zeta], axis=1)  # (nn_q, 3_ref, nn_node)
        G_phys = np.einsum("qrp,qrn->qpn", invJ, G_ref)  # (nn_q, 3_phys, nn_node)

        M_diag[c] += detJ * w3 * inv_K[e_i]
        wq = detJ * w3 * inv_rho[e_i]
        Ke = np.einsum("q,qpa,qpb->ab", wq, G_phys, G_phys)
        K_dense[np.ix_(c, c)] += Ke
    return M_diag, 0.5 * (K_dense + K_dense.T)


# ---------------------------------------------------------------------------
# 1. Scattering (scattering.py): Hankel-ratio & _spherical_bessel_correction
# ---------------------------------------------------------------------------
def test_spherical_bessel_correction_vs_independent_miller() -> None:
    """Verify _spherical_bessel_correction against independent Miller recurrence."""
    test_cases = [
        (0, 1.0e-8 + 0.0j),
        (5, 0.5 + 0.0j),
        (12, 10.0 + 0.0j),
        (60, 50.0 + 0.0j),
        (250, 200.0 + 0.0j),
        (40, 5.0 + 200.0j),
        (200, 120.0 + 80.0j),
        (2500, 200.0 + 0.0j),  # |jve| underflow branch -> continued fraction
    ]
    for n, x in test_cases:
        x_arr = np.array([x], dtype=np.complex128)
        got = complex(_spherical_bessel_correction(n, x_arr)[0])
        ref = x * _independent_miller_ratio(n, x, extra=100)
        rel = abs(got - ref) / max(abs(ref), 1.0)
        assert rel < 1.0e-12, f"n={n}, x={x}: got={got}, ref={ref}, rel={rel:.3e}"

    # Zero argument must return exact 0 without NaN/Inf
    for n0 in (0, 1, 10):
        z0 = _spherical_bessel_correction(n0, np.array([0.0 + 0.0j], dtype=np.complex128))
        assert z0[0] == 0.0


def test_faran_modal_coefficients_vs_independent_3x3_determinant() -> None:
    """Verify faran_sphere_modal_coefficients against direct 3x3 Faran determinant."""
    a = 0.005
    c_f, rho_f = 1480.0, 1000.0
    c_L, c_T, rho_s = 6320.0, 3130.0, 2700.0
    freqs = np.array([30e3, 120e3, 350e3], dtype=np.float64)
    omegas = 2.0 * math.pi * freqs
    n_max = 18
    c_el = faran_sphere_modal_coefficients(
        omegas, radius=a, rho_s=rho_s, c_L=c_L, c_T=c_T, rho_f=rho_f, c_f=c_f, n_max=n_max
    )
    for fi, w in enumerate(omegas):
        ka, k1a, k2a = w * a / c_f, w * a / c_L, w * a / c_T
        for n in range(n_max + 1):
            ref_e = _independent_faran_3x3(n, ka, k1a, k2a, rho_f, rho_s, rigid=False)
            assert abs(c_el[n, fi] - ref_e) < 1.0e-12
            # Lossless optical-theorem unitarity: |1 + 2 R_n| == 1
            assert abs(abs(1.0 + 2.0 * c_el[n, fi]) - 1.0) < 1.0e-12

    # Conjugate symmetry for negative real frequencies: R_n(-w) = conj(R_n(w))
    c_neg = faran_sphere_modal_coefficients(
        -omegas, radius=a, rho_s=rho_s, c_L=c_L, c_T=c_T, rho_f=rho_f, c_f=c_f, n_max=n_max
    )
    assert float(np.max(np.abs(c_neg - np.conj(c_el)))) < 1.0e-14


def test_faran_transient_hankel_ratio_vs_direct_sum() -> None:
    """Verify Hankel-ratio transient monopole pressure against direct scipy.special Hankel sum."""
    from wavesimfem.sources import acoustic_waveform_vec

    a = 0.005
    c_f, rho_f = 1480.0, 1000.0
    c_L, c_T, rho_s = 6320.0, 3130.0, 2700.0
    source_center = (0.0, 0.0, 0.012)  # R_s = 2.4a
    rx_pos = np.array([[0.0, 0.0, 0.006], [0.006, 0.0, 0.0], [0.0, 0.0, -0.008]])
    dt = 2.0e-7
    n_t = 128
    times = np.arange(n_t, dtype=np.float64) * dt
    f0 = 150e3
    width = 0.003
    amp = 1.0e5
    n_max = 28

    for rigid, damp_ratio in ((True, 200.0), (False, 200.0), (False, 1.0)):
        _, p_scat_got = faran_transient_sphere_monopole_pressure(
            times,
            rx_pos,
            source_center=source_center,
            excitation_width=width,
            source_amplitude=amp,
            source_type="ricker",
            f_center=f0,
            radius=a,
            rho_s=rho_s,
            c_L=c_L,
            c_T=c_T,
            rho_f=rho_f,
            c_f=c_f,
            rigid=rigid,
            n_max=n_max,
            t_pad_factor=4.0,
            damp_ratio=damp_ratio,
        )
        # Independent direct partial-wave Hankel sum (no Hankel-ratio rewrite)
        n_fft = 1 << math.ceil(math.log2(max(256, 4 * n_t)))
        T_fft = n_fft * dt
        eta = math.log(damp_ratio) / T_fft if damp_ratio > 1.0 else 0.0
        t_full = np.arange(n_fft, dtype=np.float64) * dt
        s_t, _, _ = acoustic_waveform_vec(
            t_full, {"source_type": "ricker", "f_center": f0, "n_cycles": None}
        )
        s_hat = dt * np.conj(np.fft.rfft(s_t * np.exp(-eta * t_full)))
        freqs = np.fft.rfftfreq(n_fft, d=dt)
        omega = 2.0 * math.pi * freqs + 1j * eta
        active = (freqs <= min(float(freqs[-1]), 6.0 * f0)) & (np.abs(omega) > 1e-12)
        w_act = omega[active]
        kf = w_act / c_f
        sigma = width / 3.0
        S_common = (rho_f * amp / (4.0 * math.pi)) * s_hat[active] * np.exp(-0.5 * kf**2 * sigma**2)
        src_v = np.asarray(source_center, dtype=np.float64)
        R_s = float(np.linalg.norm(src_v))
        r_rec = np.linalg.norm(rx_pos, axis=1)
        cos_g = np.clip((rx_pos @ src_v) / (r_rec * R_s), -1.0, 1.0)
        Rn = np.empty((n_max + 1, len(w_act)), dtype=np.complex128)
        for n in range(n_max + 1):
            for wi, wv in enumerate(w_act):
                Rn[n, wi] = _independent_faran_3x3(
                    n, wv * a / c_f, wv * a / c_L, wv * a / c_T, rho_f, rho_s, rigid=rigid
                )
        scat_act = np.zeros((len(w_act), len(rx_pos)), dtype=np.complex128)
        for n in range(n_max + 1):
            hs = np.sqrt(0.5 * math.pi / (kf * R_s)) * hankel1(n + 0.5, kf * R_s)
            hr = np.sqrt(0.5 * math.pi / np.outer(kf, r_rec)) * hankel1(
                n + 0.5, np.outer(kf, r_rec)
            )
            pl = eval_legendre(n, cos_g)
            term = ((2 * n + 1) * Rn[n] * hs)[:, None] * hr * pl[None, :]
            ok = np.all(np.isfinite(term), axis=1)
            scat_act[ok] += term[ok]
        p_hat = np.zeros((len(freqs), len(rx_pos)), dtype=np.complex128)
        p_hat[active] = (S_common * (1j * kf))[:, None] * scat_act
        p_scat_ref = (
            np.fft.irfft(np.conj(p_hat), n=n_fft, axis=0)[:n_t] / dt * np.exp(eta * times)[:, None]
        )
        rel = float(
            np.max(np.abs(p_scat_got - p_scat_ref)) / max(np.max(np.abs(p_scat_ref)), 1e-300)
        )
        assert rel < 1.0e-12, f"rigid={rigid}, damp_ratio={damp_ratio}: rel={rel:.3e}"


# ---------------------------------------------------------------------------
# 2. Constitutive 3D (constitutive_3d.py): Bunge ZXZ, 4th-order rotation, PD
# ---------------------------------------------------------------------------
def test_bunge_zxz_and_voigt_rotation_vs_scipy_and_4th_order_einsum() -> None:
    """Verify Bunge ZXZ matrix and Voigt rotation against SciPy Rotation and 4th-order einsum."""
    # General triclinic SPD 6x6 stiffness tensor (~100 GPa scale)
    rng = np.random.default_rng(123)
    M = rng.standard_normal((6, 6))
    C0 = (M.T @ M + 5.0 * np.eye(6)) * 1.0e10
    T0 = _voigt_to_tensor4(C0)
    rho = 1600.0
    cL0, cT0 = mandel_speed_bounds_3d(C0, rho)

    for angles in ([0, 0, 0], [30, 45, 60], [-17.5, 112.3, 241.0], [90, 90, 90], [15, 73, -44]):
        Q_got = bunge_zxz_rotation_matrix(*angles)
        # Independent SciPy intrinsic ZXZ = R_z(phi1) @ R_x(Phi) @ R_z(phi2)
        Q_ref = Rotation.from_euler("ZXZ", angles, degrees=True).as_matrix()
        assert np.max(np.abs(Q_got - Q_ref)) < 1.0e-14

        C_got = rotate_voigt_3d(C0, Q_got)
        # Independent brute-force 4th-order contraction C'_{ijkl} = Q_ip Q_jq Q_kr Q_ls C_pqrs
        T_rot = np.einsum("ip,jq,kr,ls,pqrs->ijkl", Q_ref, Q_ref, Q_ref, Q_ref, T0)
        C_ref = _tensor4_to_voigt(T_rot)
        rel = float(np.max(np.abs(C_got - C_ref)) / np.max(np.abs(C_ref)))
        assert rel < 1.0e-14

        # Mandel bounds must be strictly SO(3)-invariant
        cL1, cT1 = mandel_speed_bounds_3d(C_got, rho)
        assert abs(cL1 - cL0) / cL0 < 1.0e-14
        assert abs(cT1 - cT0) / cT0 < 1.0e-14

        # Christoffel speeds along rotated direction n' = Q @ n must match dense eigenproblem
        n_dir = np.array([0.3, -0.7, 0.648074069840786])
        n_dir /= np.linalg.norm(n_dir)
        n_rot = Q_ref @ n_dir
        speeds_got, _ = christoffel_speeds_3d(C_got, rho, n_rot)
        Gamma_ref = np.einsum("ijkl,j,l->ik", T_rot, n_rot, n_rot) / rho
        speeds_ref = np.sqrt(np.sort(np.linalg.eigvalsh(Gamma_ref))[::-1])
        assert np.max(np.abs(speeds_got - speeds_ref)) / np.max(speeds_ref) < 1.0e-13


def test_constitutive_3d_scale_invariant_symmetry_and_rank_deficient_pd() -> None:
    """Verify scale-invariant symmetry tolerance and rank-5 singular tensor rejection."""
    C_iso = np.diag([1.0e11, 1.0e11, 1.0e11, 3.0e10, 3.0e10, 3.0e10])
    # 1e-11 relative asymmetry (1 Pa on 100 GPa) must be rejected
    C_asym = C_iso.copy()
    C_asym[0, 1] += 2.0  # 2e-11 relative to 1e11 > 1e-12
    with pytest.raises(ValueError, match="symmetric"):
        parse_voigt_3d(C_asym)

    # Rank-5 singular positive-semidefinite matrix at 1e11 Pa scale must be rejected
    rng = np.random.default_rng(99)
    for _ in range(10):
        Q, _ = np.linalg.qr(rng.standard_normal((6, 6)))
        lam = np.array([0.0, 2.0e10, 3.0e10, 5.0e10, 8.0e10, 1.0e11])
        C_sing = Q @ np.diag(lam) @ Q.T
        C_sing = 0.5 * (C_sing + C_sing.T)
        with pytest.raises(ValueError, match="positive"):
            validate_tensor_3d(C_sing, positive=True)


# ---------------------------------------------------------------------------
# 3. Wave Spectra (wave_spectra.py): polarization & slowness
# ---------------------------------------------------------------------------
def test_polarization_spectrum_3d_analytical_states() -> None:
    """Verify rectilinearity vs degree_of_polarization on analytical wave states."""
    dt = 1.0e-7
    # 600 samples -> Welch nperseg = 200 -> f0 = 250 kHz is an exact integer bin (k = 5)
    t = np.arange(600, dtype=np.float64) * dt
    f0 = 250e3
    env = np.exp(-0.5 * ((t - 2.5e-5) / 5.0e-6) ** 2)
    z_col = np.zeros((len(t), 4))

    # 1. Pure linear SH along z -> rectilinearity == 1.0, DoP == 1.0, sh_fraction == 1.0
    uz_lin = np.tile((env * np.cos(2.0 * math.pi * f0 * t))[:, None], (1, 4))
    pol_lin = polarization_spectrum_3d(t, z_col, z_col, uz_lin, frequency_band=(200e3, 300e3))
    idx = int(np.argmin(np.abs(pol_lin["frequencies"] - f0)))
    assert abs(float(pol_lin["rectilinearity"][idx]) - 1.0) < 1.0e-12
    assert abs(float(pol_lin["degree_of_polarization"][idx]) - 1.0) < 1.0e-12
    assert abs(float(pol_lin["sh_fraction"][idx]) - 1.0) < 1.0e-12

    # 2. Pure circular Rayleigh in (x, y) -> rectilinearity == 0.5, DoP == 1.0, psv_fraction == 1.0
    ux_circ = np.tile(np.cos(2.0 * math.pi * f0 * t)[:, None], (1, 4))
    uy_circ = np.tile(np.sin(2.0 * math.pi * f0 * t)[:, None], (1, 4))
    pol_circ = polarization_spectrum_3d(t, ux_circ, uy_circ, z_col, frequency_band=(200e3, 300e3))
    idx_c = int(np.argmin(np.abs(pol_circ["frequencies"] - f0)))
    assert abs(float(pol_circ["rectilinearity"][idx_c]) - 0.5) < 1.0e-6
    assert abs(float(pol_circ["degree_of_polarization"][idx_c]) - 1.0) < 1.0e-6
    assert abs(float(pol_circ["psv_fraction"][idx_c]) - 1.0) < 1.0e-12

    # 3. Tiny amplitude (1e-20) must remain scale-invariant without 1e-30 clamp distortion
    pol_tiny = polarization_spectrum_3d(
        t, 1.0e-20 * ux_circ, 1.0e-20 * uy_circ, 1.0e-20 * uz_lin, frequency_band=(200e3, 300e3)
    )
    assert abs(float(pol_tiny["sh_fraction"][idx] + pol_tiny["psv_fraction"][idx]) - 1.0) < 1.0e-12

    # 4. Zero signal must return NaN (no silent 1e-30 fallback)
    pol_zero = polarization_spectrum_3d(t, z_col, z_col, z_col, frequency_band=(200e3, 300e3))
    assert np.all(np.isnan(pol_zero["rectilinearity"]))
    assert np.all(np.isnan(pol_zero["degree_of_polarization"]))


def test_slowness_spectrum_3d_oblique_plane_wave_and_degenerate_inputs() -> None:
    """Verify 3D slowness beamforming peak recovery, NaN silent peaks, and zero-aperture rejection."""
    xs = np.arange(9, dtype=np.float64) * 0.002
    zs = np.arange(9, dtype=np.float64) * 0.002
    XX, ZZ = np.meshgrid(xs, zs, indexing="ij")
    coords = np.column_stack([XX.ravel(), np.zeros(XX.size), ZZ.ravel()])
    sx_true, sz_true, f0, dt = 2.0e-4, -1.5e-4, 300e3, 1.0e-7
    t = np.arange(512, dtype=np.float64) * dt
    tau = t[:, None] - sx_true * coords[None, :, 0] - sz_true * coords[None, :, 2] - 2.0e-5
    sig = np.cos(2.0 * math.pi * f0 * tau) * np.exp(-0.5 * (tau / 4.0e-6) ** 2)
    sg = np.linspace(-4.0e-4, 4.0e-4, 81)

    res = slowness_spectrum_3d(t, coords, sig, sg, sg, frequency_band=(200e3, 400e3))
    idx_f = int(np.argmin(np.abs(res["frequencies"] - f0)))
    assert abs(float(res["peak_sx"][idx_f]) - sx_true) <= 1.0e-5
    assert abs(float(res["peak_sz"][idx_f]) - sz_true) <= 1.0e-5

    # Zero and constant signals must yield NaN peaks
    for bad_sig in (np.zeros_like(sig), np.full_like(sig, 3.14)):
        r_nan = slowness_spectrum_3d(t, coords, bad_sig, sg, sg, frequency_band=(200e3, 400e3))
        assert np.all(np.isnan(r_nan["peak_sx"]))
        assert np.all(np.isnan(r_nan["peak_sz"]))

    # Zero-aperture sensor array (identical points, zero x & z span) must raise ValueError
    coincident = np.zeros((5, 3), dtype=np.float64)
    with pytest.raises(ValueError, match=r"aperture|span|unique"):
        slowness_spectrum_3d(t, coincident, np.zeros((len(t), 5)), sg, sg)


# ---------------------------------------------------------------------------
# 4. Deterministic Matrix-Free 3D Adjoint (matrix_free/adjoint_3d.py, autograd.py)
# ---------------------------------------------------------------------------
def _two_fluid_one_solid_3d_cfg() -> dict[str, Any]:
    return parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.012,
                "absorb_length": 0.0,
                "sensing_width": 0.012,
                "absorb_width": 0.0,
            },
            "structure": {
                "mode": "N_layers",
                "layers": [
                    {
                        "name": "water_bot",
                        "thickness": 0.004,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1480.0,
                    },
                    {
                        "name": "plate",
                        "thickness": 0.004,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                    },
                    {
                        "name": "water_top",
                        "thickness": 0.004,
                        "material_model": "fluid",
                        "rho": 1200.0,
                        "c": 1600.0,
                    },
                ],
            },
            "mesh": {"nx": 2, "ny_per_region": [1, 1, 1], "nz": 2, "degree": 2},
            "excitation": {
                "source_type": "ricker",
                "f_center": 250e3,
                "source_kind": "acoustic_volume",
                "source_region": "water_bot",
                "source_x": 0.006,
                "source_y": 0.002,
                "source_z": 0.006,
                "source_amplitude": 1.0e5,
                "excitation_width": 0.004,
            },
            "sensors": {
                "points": [[0.006, 0.002, 0.006], [0.006, 0.010, 0.006]],
                "observable": "particle_velocity",
            },
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 2.0e-6},
            "postprocess": {"run_postprocess": False},
        }
    )


def _q3_solid_3d_cfg() -> dict[str, Any]:
    return parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.012,
                "absorb_length": 0.0,
                "sensing_width": 0.012,
                "absorb_width": 0.0,
            },
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "al",
                    "thickness": 0.004,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70e9,
                    "nu": 0.33,
                },
            },
            "mesh": {"nx": 2, "ny_per_region": [1], "nz": 2, "degree": 3},
            "excitation": {
                "source_type": "ricker",
                "f_center": 300e3,
                "source_kind": "traction",
                "source_boundary": "top",
                "source_x": 0.006,
                "source_z": 0.006,
                "excitation_width": 0.004,
                "source_fy": -1.0,
            },
            "sensors": {
                "n_sensors": 2,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.004,
                "sensor_y": 0.004,
                "observable": "displacement",
            },
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 2.0e-6},
            "postprocess": {"run_postprocess": False},
        }
    )


def test_adjoint_3d_deterministic_gradcheck_cpu() -> None:
    """Strict nondet_tol=0.0 gradcheck + StabilityBoundError + out_of_box_mode='inf' on CPU."""
    torch = pytest.importorskip("torch")
    from wavesimfem.autograd import DifferentiableWaveSolver, StabilityBoundError

    assert issubclass(StabilityBoundError, ValueError)

    m_mf = build_matrix_free_model_3d(_two_fluid_one_solid_3d_cfg())
    assert m_mf.sensor_regions == ("water_bot", "water_top")
    for backend in ("csr", "matrix_free"):
        sol = DifferentiableWaveSolver(
            m_mf,
            device="cpu",
            n_steps=5,
            sample_every=1,
            parameterization="isotropic",
            backend=backend,
        )
        fd = torch.tensor([1.12, 0.88], dtype=torch.float64, requires_grad=True)
        ls = torch.tensor([[1.05, 0.95]], dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda f_d, l_s, s=sol: s.forward(fluid_density_scale=f_d, lame_scale=l_s),
            (fd, ls),
            eps=1e-6,
            atol=1e-8,
            rtol=1e-6,
            nondet_tol=0.0,
        )

    # out_of_box_mode='inf' vs 'raise' (StabilityBoundError)
    m_q3 = build_matrix_free_model_3d(_q3_solid_3d_cfg())
    dws_raise = DifferentiableWaveSolver(
        m_q3,
        device="cpu",
        n_steps=4,
        sample_every=2,
        cfl=0.95,
        max_stiffness_scale=1.5,
        out_of_box_mode="raise",
        backend="matrix_free",
    )
    with pytest.raises(StabilityBoundError):
        dws_raise.forward(stiffness_scale=torch.tensor([10.0], dtype=torch.float64))

    dws_inf = DifferentiableWaveSolver(
        m_q3,
        device="cpu",
        n_steps=4,
        sample_every=2,
        cfl=0.95,
        max_stiffness_scale=1.5,
        out_of_box_mode="inf",
        backend="matrix_free",
    )
    s_oob = torch.tensor([10.0], dtype=torch.float64, requires_grad=True)
    y_inf = dws_inf.forward(stiffness_scale=s_oob)
    assert torch.all(torch.isposinf(y_inf))
    (g_oob,) = torch.autograd.grad(y_inf.sum(), (s_oob,))
    assert torch.all(g_oob == 0.0)


@pytest.mark.gpu
def test_adjoint_3d_deterministic_gradcheck_cuda() -> None:
    """Verify zero-atomic CUDA sensitivity reductions pass gradcheck(nondet_tol=0.0) and are bit-identical."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    from wavesimfem.autograd import DifferentiableWaveSolver

    # 1. Multi-fluid particle_velocity (Q2)
    m_mf = build_matrix_free_model_3d(_two_fluid_one_solid_3d_cfg())
    sol_mf = DifferentiableWaveSolver(
        m_mf,
        device="cuda",
        n_steps=5,
        sample_every=1,
        parameterization="isotropic",
        backend="matrix_free",
    )
    fd = torch.tensor([1.15, 0.85], dtype=torch.float64, requires_grad=True)
    ls = torch.tensor([[1.05, 0.95]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda f_d, l_s: sol_mf.forward(fluid_density_scale=f_d, lame_scale=l_s),
        (fd, ls),
        eps=1e-6,
        atol=1e-8,
        rtol=1e-6,
        nondet_tol=0.0,
    )
    g1 = torch.autograd.grad(
        sol_mf.forward(fluid_density_scale=fd, lame_scale=ls).pow(2).sum(), (fd, ls)
    )
    g2 = torch.autograd.grad(
        sol_mf.forward(fluid_density_scale=fd, lame_scale=ls).pow(2).sum(), (fd, ls)
    )
    assert all(torch.equal(a, b) for a, b in zip(g1, g2, strict=True))

    # 2. Q3 21-component Voigt on CUDA
    m_q3 = build_matrix_free_model_3d(_q3_solid_3d_cfg())
    sol_v21 = DifferentiableWaveSolver(
        m_q3,
        device="cuda",
        n_steps=4,
        sample_every=1,
        parameterization="voigt",
        backend="matrix_free",
    )
    vc = torch.tensor(sol_v21._basis_base.copy(), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda c21: sol_v21.forward(voigt_C=c21),
        (vc,),
        eps=1e5,
        atol=1e-7,
        rtol=1e-5,
        nondet_tol=0.0,
    )

    # 3. Per-cell voxel field (forward_cell_field) on CUDA
    sol_cf = DifferentiableWaveSolver(
        m_q3, device="cuda", n_steps=4, sample_every=1, backend="matrix_free"
    )
    reg = m_q3.regions[0].region
    sh = (m_q3.ny_s_cells, m_q3.nz, m_q3.nx)
    l_base = torch.zeros((*sh, 2), dtype=torch.float64)
    l_base[..., 0] = reg["lmbda"]
    l_base[..., 1] = reg["mu"]
    r_base = torch.full(sh, reg["rho"], dtype=torch.float64)
    sl = torch.ones_like(l_base, requires_grad=True)
    sr = torch.ones_like(r_base, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda s_l, s_r: sol_cf.forward_cell_field(s_l * l_base, s_r * r_base),
        (sl, sr),
        eps=1e-6,
        atol=1e-8,
        rtol=1e-6,
        nondet_tol=0.0,
    )
    gc1 = torch.autograd.grad(
        sol_cf.forward_cell_field(sl * l_base, sr * r_base).pow(2).sum(), (sl, sr)
    )
    gc2 = torch.autograd.grad(
        sol_cf.forward_cell_field(sl * l_base, sr * r_base).pow(2).sum(), (sl, sr)
    )
    assert all(torch.equal(a, b) for a, b in zip(gc1, gc2, strict=True))


# ---------------------------------------------------------------------------
# 5. Unstructured Hex 3D (matrix_free/unstructured_hex3d.py)
# ---------------------------------------------------------------------------
def test_uhex3d_fluid_energy_and_region_sponge_vs_independent_dense_gll() -> None:
    """Verify UHex3D fluid energy (with Dirichlet lifting) against independent dense GLL assembly,
    plus strict per-cell region sponge no-leak and out-of-mesh sensor rejection.
    """
    mesh = build_irregular_cavity_3d_mesh(
        width=0.02,
        height=0.02,
        depth=0.02,
        interface_amplitude=0.0,
        h_mesh=0.01,
        element_type="hex",
        degree=2,
        solid_name="bot",
        fluid_name="top_fl",
    )
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "bot",
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                    },
                    {"name": "top_fl", "material_model": "fluid", "rho": 1000.0, "c": 1480.0},
                ],
                "parametric": {
                    "geometry": "irregular_cavity_3d",
                    "width": 0.02,
                    "height": 0.02,
                    "depth": 0.02,
                    "interface_amplitude": 0.0,
                    "h_mesh": 0.01,
                },
            },
            "mesh": {"source": "parametric_defect", "element_type": "hex", "degree": 2},
            "excitation": {
                "source_type": "ricker",
                "f_center": 150e3,
                "source_kind": "acoustic_pressure",
                "source_physical_group": "top",
                "source_amplitude": 1.0e3,
                "source_center": [0.01, 0.02, 0.01],
                "excitation_width": 0.008,
            },
            "sensors": {"points": [[0.01, 0.015, 0.01]], "observable": "pressure"},
            "solver": {"type": "explicit", "engine": "matrix_free", "CFL": 0.5, "duration": 2.0e-6},
            "postprocess": {"run_postprocess": False},
        }
    )
    s_dict = structure_from_config(cfg)
    spec = parse_irregular_spec(cfg, list(s_dict["all_regions"]))
    m_uh = build_unstructured_hex_model_3d(cfg, s_dict, spec, mesh)

    # Independent collocated-GLL fluid M_p and K_p assembly
    M_diag, K_dense = _independent_assemble_gll_hex3d_fluid(
        m_uh.f_nodes_gll,
        m_uh.f_conn,
        m_uh.f_cell_inv_K,
        m_uh.f_cell_inv_rho,
        m_uh.degree,
    )
    assert np.max(np.abs(M_diag - m_uh.mass_p)) / np.max(M_diag) < 1.0e-14

    # Check exact fluid energy formula (including Dirichlet lifting g_k, I_k) against dense 0.5 p^T M p & 0.5 I^T K I
    ex_cpu = UnstructuredHexCPUExecutor3D(m_uh)
    rng = np.random.default_rng(17)
    p_hat = rng.standard_normal(m_uh.n_fluid_nodes) * m_uh.free_p
    p_int_hat = rng.standard_normal(m_uh.n_fluid_nodes) * m_uh.free_p
    gk, Ik = 2.5, -0.75
    ep_got, ek_got = ex_cpu.fluid_energy(p_hat, p_int_hat, gk, Ik)
    p_phys = p_hat * m_uh.inv_sqrt_mp + gk * m_uh.pres_field
    I_phys = p_int_hat * m_uh.inv_sqrt_mp + Ik * m_uh.pres_field
    ep_ref = 0.5 * float(np.dot(p_phys, M_diag * p_phys))
    ek_ref = 0.5 * float(I_phys @ (K_dense @ I_phys))
    assert abs(ep_got - ep_ref) / ep_ref < 1.0e-14
    assert abs(ek_got - ek_ref) / ek_ref < 1.0e-14

    # Out-of-mesh sensor must raise ValueError strictly (no clamping fallback)
    cfg_oob = dict(cfg)
    cfg_oob["sensor_points"] = [[0.5, 0.5, 0.5]]
    spec_oob = parse_irregular_spec(cfg_oob, list(s_dict["all_regions"]))
    with pytest.raises(ValueError, match=r"outside|does not lie inside|mesh"):
        build_unstructured_hex_model_3d(cfg_oob, s_dict, spec_oob, mesh)

    # Per-cell region sponge: core cells must have s_cell_sponge == 0, sp_zone == 1
    cfg_sp = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "bot",
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                    },
                    {
                        "name": "top_fl",
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                    },
                ],
                "parametric": {
                    "geometry": "irregular_cavity_3d",
                    "width": 0.02,
                    "height": 0.02,
                    "depth": 0.02,
                    "interface_amplitude": 0.0,
                    "h_mesh": 0.01,
                },
            },
            "absorbing_boundaries": {
                "type": "regions",
                "regions": {"names": ["top_fl"], "distance_from": "bottom", "thickness": 0.02},
                "alpha": 1.0e5,
                "beta": 1.0e-6,
            },
            "mesh": {"source": "parametric_defect", "element_type": "hex", "degree": 2},
            "excitation": {
                "source_type": "ricker",
                "f_center": 150e3,
                "source_kind": "traction",
                "source_physical_group": "bottom",
                "source_fy": 1.0,
                "source_center": [0.01, 0.0, 0.01],
                "excitation_width": 0.008,
            },
            "sensors": {
                "points": [[0.01, 0.005, 0.01]],
                "observable": "displacement",
                "region": "bot",
            },
            "solver": {"type": "explicit", "engine": "matrix_free", "CFL": 0.5, "duration": 2.0e-6},
            "postprocess": {"run_postprocess": False},
        }
    )
    s_sp = structure_from_config(cfg_sp)
    spec_sp = parse_irregular_spec(cfg_sp, list(s_sp["all_regions"]))
    m_sp = build_unstructured_hex_model_3d(cfg_sp, s_sp, spec_sp, mesh)
    assert int(np.sum(m_sp.s_cell_sponge == 0)) == len(m_sp.s_cell_sponge) // 2
    assert int(np.sum(m_sp.s_cell_sponge == 1)) == len(m_sp.s_cell_sponge) // 2
    # Pure interior node of undamped 'bot' region (y < 0.01) must have zero alpha-damping!
    interior_bot = m_sp.s_nodes_gll[:, 1] < 0.009
    assert np.all(m_sp.s_gamma_alpha[interior_bot] == 0.0)


@pytest.mark.gpu
def test_uhex3d_gpu_fluid_energy_and_fp32_translation() -> None:
    """Verify CUDA UHex3D fluid energy (RK4 & RKL2-split) and 1000 m FP32 translation parity."""
    from wavesimfem.device import DeviceUnavailableError, select_device

    try:
        dev = select_device("cuda")
    except DeviceUnavailableError:
        pytest.skip("CUDA device unavailable")

    mesh = build_irregular_cavity_3d_mesh(
        width=0.02,
        height=0.02,
        depth=0.02,
        interface_amplitude=0.0,
        h_mesh=0.01,
        element_type="hex",
        degree=2,
        solid_name="bot",
        fluid_name="top_fl",
    )
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "bot",
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                    },
                    {"name": "top_fl", "material_model": "fluid", "rho": 1000.0, "c": 1480.0},
                ],
                "parametric": {
                    "geometry": "irregular_cavity_3d",
                    "width": 0.02,
                    "height": 0.02,
                    "depth": 0.02,
                    "interface_amplitude": 0.0,
                    "h_mesh": 0.01,
                },
            },
            "mesh": {"source": "parametric_defect", "element_type": "hex", "degree": 2},
            "excitation": {
                "source_type": "ricker",
                "f_center": 150e3,
                "source_kind": "acoustic_pressure",
                "source_physical_group": "top",
                "source_amplitude": 1.0e3,
                "source_center": [0.01, 0.02, 0.01],
                "excitation_width": 0.008,
            },
            "sensors": {"points": [[0.01, 0.015, 0.01]], "observable": "pressure"},
            "solver": {"type": "explicit", "engine": "matrix_free", "CFL": 0.5, "duration": 2.0e-6},
            "postprocess": {"run_postprocess": False},
        }
    )
    s_dict = structure_from_config(cfg)
    spec = parse_irregular_spec(cfg, list(s_dict["all_regions"]))
    m_uh = build_unstructured_hex_model_3d(cfg, s_dict, spec, mesh)

    for integ in ("rk4", "rkl2_split"):
        ex_c = UnstructuredHexCPUExecutor3D(m_uh, precision="double")
        ex_g = UnstructuredHexCUDAExecutor3D(m_uh, dev, precision="double", cuda_graphs=True)
        _, hc, ec, _ = ex_c.run(2.0e-8, 20, 4, integrator=integ, record_energy=True)
        _, hg, eg, _ = ex_g.run(2.0e-8, 20, 4, integrator=integ, record_energy=True)
        assert np.max(np.abs(hc[0] - hg[0])) / max(np.max(np.abs(hc[0])), 1e-300) < 1.0e-14
        assert np.max(np.abs(ec[:, 0] - eg[:, 0])) / max(np.max(np.abs(ec[:, 0])), 1e-300) < 1.0e-14
        assert np.max(np.abs(ec[:, 1] - eg[:, 1])) / max(np.max(np.abs(ec[:, 1])), 1e-300) < 1.0e-14

    # 1000 m translated coordinates: FP32 Jacobian centering keeps relative error < 1e-6
    shift = np.array([1000.0, 2000.0, -1500.0])
    mesh_tr = dataclasses.replace(mesh, nodes=mesh.nodes + shift, source_description="translated")
    cfg_tr = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "bot",
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                    },
                    {"name": "top_fl", "material_model": "fluid", "rho": 1000.0, "c": 1480.0},
                ],
                "parametric": {
                    "geometry": "irregular_cavity_3d",
                    "width": 0.02,
                    "height": 0.02,
                    "depth": 0.02,
                    "interface_amplitude": 0.0,
                    "h_mesh": 0.01,
                },
            },
            "mesh": {"source": "parametric_defect", "element_type": "hex", "degree": 2},
            "excitation": {
                "source_type": "ricker",
                "f_center": 150e3,
                "source_kind": "traction",
                "source_physical_group": "bottom",
                "source_fy": 1.0,
                "source_center": [1000.01, 2000.0, -1499.99],
                "excitation_width": 0.008,
            },
            "sensors": {"points": [[1000.01, 2000.005, -1499.99]], "observable": "displacement"},
            "solver": {"type": "explicit", "engine": "matrix_free", "CFL": 0.5, "duration": 2.0e-6},
            "postprocess": {"run_postprocess": False},
        }
    )
    s_tr = structure_from_config(cfg_tr)
    spec_tr = parse_irregular_spec(cfg_tr, list(s_tr["all_regions"]))
    m_tr = build_unstructured_hex_model_3d(cfg_tr, s_tr, spec_tr, mesh_tr)
    _, h64, _, _ = UnstructuredHexCUDAExecutor3D(m_tr, dev, precision="double").run(2.0e-8, 20, 4)
    _, h32, _, _ = UnstructuredHexCUDAExecutor3D(m_tr, dev, precision="single").run(2.0e-8, 20, 4)
    rel_tr = max(
        float(np.max(np.abs(a - b.astype(np.float64)))) for a, b in zip(h64, h32, strict=True)
    ) / max(float(np.max(np.abs(h64[1]))), 1e-300)
    assert rel_tr < 1.0e-6


# ---------------------------------------------------------------------------
# 6. Implicit Preconditioners (implicit_precond.py)
# ---------------------------------------------------------------------------
def test_implicit_precond_block_jacobi_and_krylov_vs_dense() -> None:
    """Verify nodal block-Jacobi inversion (>1024 DOFs, partial rollers), PCG restart/NaN, and coupled solvers."""
    rng = np.random.default_rng(2026)
    n_nodes = 400  # 1200 full DOFs > 1024
    # Drop one DOF every 5th node (roller BC) and two DOFs every 7th node
    keep_mask = np.ones(3 * n_nodes, dtype=bool)
    keep_mask[0::15] = False
    keep_mask[1::21] = False
    keep_mask[2::21] = False
    free_s_idx = np.flatnonzero(keep_mask)
    ns = len(free_s_idx)

    # Build SPD block-diagonal matrix with random 3x3 SPD blocks per node
    blocks = []
    for n_i in range(n_nodes):
        B = rng.standard_normal((3, 3))
        S = B.T @ B + 2.0 * np.eye(3)
        sub = [c for c in range(3) if keep_mask[3 * n_i + c]]
        if sub:
            blocks.append(S[np.ix_(sub, sub)])
    A_blk = sp.block_diag(blocks, format="csr")
    M_inv = build_nodal_block_jacobi_inv(A_blk, dim=3, free_s_idx=free_s_idx)
    # Independent exact block-by-block dense inverse
    M_ref = sp.block_diag([np.linalg.inv(b) for b in blocks], format="csr")
    assert float(np.max(np.abs((M_inv - M_ref).toarray()))) < 1.0e-13

    # PCG NaN rejection & convergence flag
    b_nan = np.ones(ns)
    b_nan[3] = np.nan
    with pytest.raises(FloatingPointError):
        preconditioned_cg(lambda x: A_blk @ x, b_nan)
    with pytest.raises(FloatingPointError):
        preconditioned_minres(lambda x: A_blk @ x, b_nan)

    # PCG with maxiter=1 on non-diagonal SPD must report converged=False
    A_tri = sp.diags([-0.4, 1.0, -0.4], [-1, 0, 1], shape=(50, 50), format="csr")
    b_tri = rng.standard_normal(50)
    _, _, _, conv1 = preconditioned_cg(lambda x: A_tri @ x, b_tri, rtol=1e-12, maxiter=1)
    assert not conv1

    # Coupled MINRES & GMRES vs independent dense np.linalg.solve
    ns_c, np_c = 45, 30
    As = sp.diags([-0.2, 1.0, -0.2], [-1, 0, 1], shape=(ns_c, ns_c), format="csr")
    Ap = -sp.diags([-0.2, 1.0, -0.2], [-1, 0, 1], shape=(np_c, np_c), format="csr")
    C = sp.csr_matrix(rng.standard_normal((ns_c, np_c)) * 0.05)
    A_dense = np.block([[As.toarray(), C.toarray()], [C.T.toarray(), Ap.toarray()]])
    b_c = rng.standard_normal(ns_c + np_c)
    x_ref = np.linalg.solve(A_dense, b_c)
    for smode, pmode in (("minres", "schur"), ("gmres", "spilu")):
        solver = AdaptiveImplicitLinearSolver(
            As=As, Ap=Ap, C_eq=C, dim=1, solver_mode=smode, precond_mode=pmode, tol=1e-11
        )
        x_got = solver.solve(b_c)
        assert float(np.linalg.norm(x_got - x_ref) / np.linalg.norm(x_ref)) < 1.0e-10


# ---------------------------------------------------------------------------
# 7. Strict-Schema Rejections (config.py, geometry_spec.py, lamb.py)
# ---------------------------------------------------------------------------
def test_strict_schema_rejections_config_parametric_and_lamb() -> None:
    """Verify v1.5.0 strict schema rejections across config, parametric spec, mpi_grid, and lamb."""
    # 1. Unknown key inside structure.parametric rejected
    with pytest.raises(ValueError, match=r"Unknown.*parametric|unexpected"):
        parse_and_resolve_config(
            custom_cfg={
                "geometry": {"dimension": 3},
                "structure": {
                    "mode": "custom_mesh",
                    "regions": [
                        {
                            "name": "solid",
                            "material_model": "isotropic",
                            "rho": 2700.0,
                            "E": 70e9,
                            "nu": 0.33,
                        }
                    ],
                    "parametric": {
                        "geometry": "irregular_cavity_3d",
                        "width": 0.02,
                        "height": 0.02,
                        "depth": 0.02,
                        "h_mesh": 0.01,
                        "bogus_param": 42,
                    },
                },
                "mesh": {"source": "parametric_defect", "element_type": "hex", "degree": 1},
                "excitation": {
                    "source_type": "ricker",
                    "f_center": 100e3,
                    "source_kind": "traction",
                    "source_physical_group": "bottom",
                    "source_fy": 1.0,
                },
                "sensors": {"points": [[0.01, 0.01, 0.01]]},
                "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-6},
                "postprocess": {"run_postprocess": False},
            }
        )

    # 2. implicit_tol rejected on explicit config
    with pytest.raises(ValueError, match="implicit_tol"):
        parse_and_resolve_config(
            custom_cfg={
                "geometry": {"dimension": 2, "sensing_length": 0.02, "absorb_length": 0.01},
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
                "mesh": {"nx": 4, "ny_per_region": [2], "degree": 2},
                "excitation": {"source_type": "ricker", "f_center": 200e3},
                "solver": {
                    "type": "explicit",
                    "CFL": 0.5,
                    "duration": 1e-6,
                    "implicit_tol": 1e-8,
                },
                "postprocess": {"run_postprocess": False},
            }
        )

    # 3. Inactive-phase periodic BC rejected (pure solid with acoustic_boundaries periodic)
    with pytest.raises(ValueError, match="periodic"):
        parse_and_resolve_config(
            custom_cfg={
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
                        "name": "al",
                        "thickness": 0.002,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                    },
                },
                "mesh": {"nx": 2, "ny_per_region": [1], "nz": 2, "degree": 1},
                "acoustic_boundaries": {"left": "periodic", "right": "periodic"},
                "excitation": {"source_type": "ricker", "f_center": 200e3},
                "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-6},
                "postprocess": {"run_postprocess": False},
            }
        )

    # 4. normalize_mpi_grid rejects booleans, floats, strings, zero, negative
    for bad in ([True, 2], [2.5, 1], ["2x"], [0, 2], [-1, 2], [2, 2, 2]):
        with pytest.raises(ValueError):
            normalize_mpi_grid(bad)

    # 5. lamb_eligibility_error rejects clamped 3D plate; sh_wavenumber cutoff is NaN-free
    cfg_clamped = parse_and_resolve_config(
        custom_cfg={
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
                    "name": "al",
                    "thickness": 0.002,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70e9,
                    "nu": 0.33,
                },
            },
            "mesh": {"nx": 2, "ny_per_region": [1], "nz": 2, "degree": 1},
            "solid_boundaries": {"bottom": "fixed"},
            "excitation": {"source_type": "ricker", "f_center": 200e3},
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-6},
            "postprocess": {"run_postprocess": False},
        }
    )
    assert lamb_eligibility_error(cfg_clamped, structure_from_config(cfg_clamped)) is not None
    c_T, h = 3130.0, 0.002
    f_cut = np.array([n * c_T / (2.0 * h) for n in range(1, 6)])
    for n in range(1, 6):
        k_val = sh_wavenumber(f_cut[n - 1], h, c_T, mode=n)
        assert np.all(np.isfinite(k_val)) and abs(float(k_val)) < 1e-12


# ---------------------------------------------------------------------------
# 8. Per-Sensor Regions, Lateral Pistons, MPI 3D (model_3d, sparse_ops, mpi_3d)
# ---------------------------------------------------------------------------
def test_multilayer_sensors_lateral_piston_and_mpi_parity() -> None:
    """Verify lateral piston total load integral, multi-layer particle velocity, MPI 2x2 parity, and UCX."""
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.02,
                "absorb_length": 0.0,
                "sensing_width": 0.02,
                "absorb_width": 0.0,
            },
            "structure": {
                "mode": "N_layers",
                "layers": [
                    {
                        "name": "water_bot",
                        "thickness": 0.008,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1480.0,
                    },
                    {
                        "name": "steel",
                        "thickness": 0.004,
                        "material_model": "isotropic",
                        "rho": 7850.0,
                        "E": 200e9,
                        "nu": 0.3,
                    },
                    {
                        "name": "water_top",
                        "thickness": 0.008,
                        "material_model": "fluid",
                        "rho": 1400.0,
                        "c": 1700.0,
                    },
                ],
            },
            "mesh": {"nx": 4, "ny_per_region": [2, 2, 2], "nz": 4, "degree": 2},
            "excitation": {
                "source_type": "ricker",
                "f_center": 200e3,
                "source_kind": "traction",
                "source_boundary": "left",
                "source_fy": -1.0,
                "spatial_profile": "piston",
                "piston_radius": 0.001,
            },
            "sensors": {
                "points": [[0.005, 0.004, 0.01], [0.015, 0.016, 0.01]],
                "observable": "particle_velocity",
            },
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 2.0e-6},
            "postprocess": {"run_postprocess": False},
        }
    )
    m_mf = build_matrix_free_model_3d(cfg)
    assert m_mf.sensor_regions == ("water_bot", "water_top")
    # Independent check: particle-velocity operator must scale sensor 0 by -1/1000 and sensor 1 by -1/1400
    ratio_dwx = float(np.linalg.norm(m_mf.sens_dwx[0]) / np.linalg.norm(m_mf.sens_dwx[1]))
    assert abs(ratio_dwx - (1400.0 / 1000.0)) < 1.0e-12

    # Check load integral consistency between MatrixFree3D and SparseOps3D
    prob_csr = build_problem({**cfg, "engine": "csr"})
    ops_csr = assemble_sparse_operators(prob_csr)
    f_mf_sum = float(
        np.sum(
            m_mf.load_u2
            * m_mf.inv_sqrt_wy_s[:, None, None] ** -1
            * m_mf.inv_sqrt_wz[None, :, None] ** -1
            * m_mf.inv_sqrt_wx[None, None, :] ** -1
        )
    )
    f_csr_sum = float(np.sum(ops_csr.F_s_vec[1::3]))
    assert abs(f_mf_sum - f_csr_sum) / max(abs(f_csr_sum), 1e-300) < 1.0e-13

    # MPI 2x2 vs single-rank parity across both fluid layers
    r_single = solve_explicit(m_mf, device="cpu", quiet=True)
    r_mpi = run_local_mpi_3d(cfg, mpi_grid=(2, 2), device="cpu", quiet=True)
    for k in ("sensor_data_vx", "sensor_data_vy", "sensor_data_vz"):
        a = r_single.histories[k]
        b = r_mpi.histories[k]
        rel = float(np.max(np.abs(a - b)) / max(np.max(np.abs(a)), 1e-300))
        assert rel < 1.0e-14, f"MPI 2x2 parity {k}: rel={rel:.3e}"

    # UCX_TLS negation parsing in _resolve_cuda_aware
    import os
    from unittest.mock import patch

    with patch.dict(os.environ, {"UCX_TLS": "rc,^cuda_copy,^cuda_ipc"}, clear=False):
        assert _resolve_cuda_aware("auto") is False
    with patch.dict(os.environ, {"UCX_TLS": "rc,cuda_copy"}, clear=False):
        assert _resolve_cuda_aware("auto") is True
