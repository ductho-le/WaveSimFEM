"""Property tests for 3D constitutive tensors and IEEE-176 Bond rotations."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from wavesimfem.constitutive_3d import (
    bond_matrix,
    bunge_zxz_rotation_matrix,
    isotropic_voigt_3d,
    rotate_voigt_3d,
    rotation_matrix_y,
)

# Independent IEEE-176 Voigt index map (do NOT import VOIGT_3D_PAIRS from src)
_IND_VOIGT_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (1, 1),
    (2, 2),
    (1, 2),
    (0, 2),
    (0, 1),
)
_IND_MANDEL_W = np.array([1.0, 1.0, 1.0, np.sqrt(2.0), np.sqrt(2.0), np.sqrt(2.0)], dtype=float)


def _independent_voigt_to_c4(c6: np.ndarray) -> np.ndarray:
    """Independent reference expansion of 6x6 symmetric Voigt matrix to 4th-order tensor c_ijkl."""
    c4 = np.zeros((3, 3, 3, 3), dtype=np.float64)
    for a, (i, j) in enumerate(_IND_VOIGT_PAIRS):
        for b, (k, l_idx) in enumerate(_IND_VOIGT_PAIRS):
            val = float(c6[a, b])
            c4[i, j, k, l_idx] = val
            c4[j, i, k, l_idx] = val
            c4[i, j, l_idx, k] = val
            c4[j, i, l_idx, k] = val
    return c4


def _independent_rotate_c4_to_voigt(c6: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Independent brute-force 4th-order contraction c'_{ijkl} = R_ip R_jq R_kr R_ls c_pqrs."""
    c4 = _independent_voigt_to_c4(c6)
    c4_rot = np.einsum("ip,jq,kr,ls,pqrs->ijkl", R, R, R, R, c4, optimize=True)
    out = np.empty((6, 6), dtype=np.float64)
    for a, (i, j) in enumerate(_IND_VOIGT_PAIRS):
        for b, (k, l_idx) in enumerate(_IND_VOIGT_PAIRS):
            out[a, b] = c4_rot[i, j, k, l_idx]
    return out


@st.composite
def _spd_voigt6(draw: st.DrawFn) -> np.ndarray:
    """Generate a random well-conditioned symmetric positive-definite 6x6 stiffness matrix."""
    seed = draw(st.integers(min_value=0, max_value=2**31 - 1))
    log10_scale = draw(
        st.floats(min_value=8.0, max_value=12.0, allow_nan=False, allow_infinity=False)
    )
    floor = draw(st.floats(min_value=0.25, max_value=4.0, allow_nan=False, allow_infinity=False))
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((6, 6))
    mat = (a.T @ a + floor * np.eye(6)) * (10.0**log10_scale)
    return 0.5 * (mat + mat.T)


@st.composite
def _so3_matrix(draw: st.DrawFn) -> np.ndarray:
    """Generate a random proper orthogonal 3x3 rotation matrix R in SO(3)."""
    mode = draw(st.sampled_from(["bunge", "rot_y", "haar"]))
    if mode == "bunge":
        p1 = draw(st.floats(-360.0, 360.0, allow_nan=False, allow_infinity=False))
        phi = draw(st.floats(-360.0, 360.0, allow_nan=False, allow_infinity=False))
        p2 = draw(st.floats(-360.0, 360.0, allow_nan=False, allow_infinity=False))
        return bunge_zxz_rotation_matrix(p1, phi, p2)
    if mode == "rot_y":
        ang = draw(st.floats(-360.0, 360.0, allow_nan=False, allow_infinity=False))
        return rotation_matrix_y(ang)
    seed = draw(st.integers(min_value=0, max_value=2**31 - 1))
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q * np.sign(np.where(np.diag(r) >= 0.0, 1.0, -1.0))
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return q


@pytest.mark.ci
@settings(max_examples=60, derandomize=True, database=None, deadline=None)
@given(C=_spd_voigt6(), R=_so3_matrix())
def test_bond_rotation_preserves_spd_symmetry_and_matches_tensor4(
    C: np.ndarray, R: np.ndarray
) -> None:
    """Random SPD 6x6 stiffness stays symmetric SPD and matches brute-force 4th-order rotation."""
    c_rot = rotate_voigt_3d(C, R)
    c_ref = _independent_rotate_c4_to_voigt(C, R)

    scale = float(np.max(np.abs(C)))
    assert np.isfinite(c_rot).all()
    assert float(np.max(np.abs(c_rot - c_rot.T))) <= 1e-14 * scale

    eig_orig = np.linalg.eigvalsh(C)
    eig_rot = np.linalg.eigvalsh(c_rot)
    assert eig_orig[0] > 0.0
    assert eig_rot[0] > 0.0, f"Rotated stiffness lost positive-definiteness: min eig={eig_rot[0]}"

    # Compare against independent brute-force 4th-order tensor contraction
    np.testing.assert_allclose(c_rot, c_ref, rtol=1e-12, atol=1e-12 * scale)

    # Mandel-norm eigenvalues are exact rotational invariants of c_ijkl
    m_orig = (_IND_MANDEL_W[:, None] * C) * _IND_MANDEL_W[None, :]
    m_rot = (_IND_MANDEL_W[:, None] * c_rot) * _IND_MANDEL_W[None, :]
    np.testing.assert_allclose(
        np.linalg.eigvalsh(0.5 * (m_orig + m_orig.T)),
        np.linalg.eigvalsh(0.5 * (m_rot + m_rot.T)),
        rtol=1e-12,
        atol=1e-12 * scale,
    )

    # Exact inverse rotation recovers C
    c_back = rotate_voigt_3d(c_rot, R.T)
    np.testing.assert_allclose(c_back, C, rtol=1e-12, atol=1e-12 * scale)


@settings(max_examples=30, derandomize=True, database=None, deadline=None)
@given(C=_spd_voigt6(), R1=_so3_matrix(), R2=_so3_matrix())
def test_bond_matrix_group_homomorphism(C: np.ndarray, R1: np.ndarray, R2: np.ndarray) -> None:
    """Bond representation satisfies M(R2 @ R1) == M(R2) @ M(R1) and M(R^-1) == M(R)^-1."""
    m1 = bond_matrix(R1)
    m2 = bond_matrix(R2)
    m12 = bond_matrix(R2 @ R1)
    np.testing.assert_allclose(m12, m2 @ m1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(bond_matrix(R1.T) @ m1, np.eye(6), rtol=1e-12, atol=1e-12)

    scale = float(np.max(np.abs(C)))
    c_seq = rotate_voigt_3d(rotate_voigt_3d(C, R1), R2)
    c_comp = rotate_voigt_3d(C, R2 @ R1)
    np.testing.assert_allclose(c_seq, c_comp, rtol=1e-12, atol=1e-12 * scale)


@settings(max_examples=30, derandomize=True, database=None, deadline=None)
@given(
    E=st.floats(1e8, 5e11, allow_nan=False, allow_infinity=False),
    nu=st.floats(-0.4, 0.45, allow_nan=False, allow_infinity=False),
    R=_so3_matrix(),
)
def test_isotropic_stiffness_rotation_invariance(E: float, nu: float, R: np.ndarray) -> None:
    """Isotropic 3D stiffness tensor is invariant under every proper rotation R in SO(3)."""
    c_iso = isotropic_voigt_3d(E, nu)
    c_rot = rotate_voigt_3d(c_iso, R)
    np.testing.assert_allclose(c_rot, c_iso, rtol=1e-12, atol=1e-12 * float(np.max(np.abs(c_iso))))
