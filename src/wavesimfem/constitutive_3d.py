"""3D constitutive elasticity, IEEE-176 Voigt tensors, Bond rotation, and 3x3 Christoffel solver.

Conventions (IEEE-176 right-handed axes matching 2D WaveSimFEM)
---------------------------------------------------------------
* ``x``: longitudinal propagation axis ``[0, L_x]``
* ``y``: vertical stacking / thickness axis ``[y_min, y_max]``
* ``z``: transverse width axis ``[0, L_z]``

Engineering strain and Cauchy stress Voigt vectors use the 6-component ordering::

    eps = [eps_xx, eps_yy, eps_zz, gamma_yz, gamma_xz, gamma_xy]^T
    sig = [sig_xx, sig_yy, sig_zz, tau_yz,   tau_xz,   tau_xy  ]^T

Extracting indices ``(0, 1, 5)`` recovers the exact 2D plane-strain ordering
``[C11, C12, C16, C22, C26, C66]`` used throughout 2D WaveSimFEM.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

#: IEEE-176 Voigt index -> (i, j) symmetric Cartesian pair.
VOIGT_3D_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (1, 1),
    (2, 2),
    (1, 2),
    (0, 2),
    (0, 1),
)

#: Row-major upper-triangle indices (i, j) for 21-entry 3D Voigt input/storage.
VOIGT_3D_UPPER_INDICES: tuple[tuple[int, int], ...] = tuple(
    (i, j) for i in range(6) for j in range(i, 6)
)

#: 3D Voigt indices corresponding to the 2D (x, y) plane-strain subspace.
VOIGT_2D_IN_3D_INDICES: tuple[int, int, int] = (0, 1, 5)

#: Voigt entries that change sign under z -> -z reflection (C14, C15, C24, C25, C34, C35, C46, C56).
_Z_MIRROR_ODD_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 3),
    (0, 4),
    (1, 3),
    (1, 4),
    (2, 3),
    (2, 4),
    (3, 5),
    (4, 5),
)

#: Voigt entries that change sign under x -> -x reflection (C15, C16, C25, C26, C35, C36, C45, C46).
_X_MIRROR_ODD_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 4),
    (0, 5),
    (1, 4),
    (1, 5),
    (2, 4),
    (2, 5),
    (3, 4),
    (3, 5),
)

#: Voigt entries that change sign under y -> -y reflection (C14, C16, C24, C26, C34, C36, C45, C56).
_Y_MIRROR_ODD_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 3),
    (0, 5),
    (1, 3),
    (1, 5),
    (2, 3),
    (2, 5),
    (3, 4),
    (4, 5),
)

_MANDEL_SCALE = np.array([1.0, 1.0, 1.0, np.sqrt(2.0), np.sqrt(2.0), np.sqrt(2.0)], dtype=float)

__all__ = [
    "VOIGT_2D_IN_3D_INDICES",
    "VOIGT_3D_PAIRS",
    "VOIGT_3D_UPPER_INDICES",
    "bond_matrix",
    "bunge_zxz_rotation_matrix",
    "christoffel_matrix_3d",
    "christoffel_speed_bounds_3d",
    "christoffel_speeds_3d",
    "fibonacci_sphere_directions",
    "has_x_mirror_symmetry",
    "has_y_mirror_symmetry",
    "has_z_mirror_symmetry",
    "isotropic_voigt_3d",
    "lame_voigt_3d",
    "mandel_speed_bounds_3d",
    "matrix_to_voigt21",
    "parse_voigt_3d",
    "project_3d_to_2d_plane_strain",
    "rotate_voigt_3d",
    "rotation_matrix_y",
    "validate_tensor_3d",
    "voigt21_to_matrix",
    "voigt_to_tensor4",
]


def _validate_rho(rho: Any) -> float:
    if isinstance(rho, (bool, np.bool_)):
        raise ValueError(f"Density rho must be finite and positive, got {rho!r}")
    try:
        rho_val = float(rho)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Density rho must be finite and positive, got {rho!r}") from exc
    if not np.isfinite(rho_val) or rho_val <= 0.0:
        raise ValueError(f"Density rho must be finite and positive, got {rho!r}")
    return rho_val


def _validate_voigt_matrix_6x6(C_6x6: Any, name: str = "C") -> np.ndarray:
    """Validate direct ``(6, 6)`` Voigt inputs for shape, finiteness, and symmetry."""
    if isinstance(C_6x6, np.ndarray):
        if C_6x6.dtype == np.bool_ or (
            C_6x6.dtype == object and any(isinstance(v, (bool, np.bool_)) for v in C_6x6.flat)
        ):
            raise ValueError(f"{name} cannot contain booleans")
    else:
        raw_obj = np.asarray(C_6x6, dtype=object)
        if any(isinstance(v, (bool, np.bool_)) for v in raw_obj.flat):
            raise ValueError(f"{name} cannot contain booleans")
    try:
        mat = np.asarray(C_6x6, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected a finite (6, 6) Voigt tensor for {name}") from exc
    if mat.shape != (6, 6):
        raise ValueError(f"Expected a (6, 6) Voigt tensor, got shape {mat.shape}")
    if not np.isfinite(mat).all():
        raise ValueError(f"{name} must contain finite numbers")
    scale = float(np.max(np.abs(mat)))
    if float(np.max(np.abs(mat - mat.T))) > 1e-12 * scale:
        raise ValueError(f"{name} 6x6 Voigt matrix must be symmetric (|C - C^T| <= 1e-12*max|C|)")
    return 0.5 * (mat + mat.T)


def voigt21_to_matrix(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert 21 row-major upper-triangle Voigt entries into a symmetric ``(6, 6)`` matrix."""
    if isinstance(values, np.ndarray):
        if values.dtype == np.bool_ or (
            values.dtype == object and any(isinstance(v, (bool, np.bool_)) for v in values.flat)
        ):
            raise ValueError("Voigt entries cannot contain booleans")
    else:
        raw_obj = np.asarray(values, dtype=object)
        if any(isinstance(v, (bool, np.bool_)) for v in raw_obj.flat):
            raise ValueError("Voigt entries cannot contain booleans")
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Expected 21 finite numeric Voigt entries") from exc
    if arr.shape != (21,) or not np.isfinite(arr).all():
        raise ValueError(f"Expected 21 finite Voigt entries, got shape {arr.shape}")
    mat = np.empty((6, 6), dtype=np.float64)
    for k, (i, j) in enumerate(VOIGT_3D_UPPER_INDICES):
        val = float(arr[k])
        mat[i, j] = val
        mat[j, i] = val
    return mat


def matrix_to_voigt21(mat: np.ndarray) -> np.ndarray:
    """Extract the 21 row-major upper-triangle entries from a symmetric ``(6, 6)`` Voigt matrix."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape != (6, 6):
        raise ValueError(f"Expected a (6, 6) Voigt matrix, got shape {arr.shape}")
    return np.array([arr[i, j] for i, j in VOIGT_3D_UPPER_INDICES], dtype=np.float64)


def parse_voigt_3d(raw: Any, name: str = "C") -> np.ndarray:
    """Parse a 3D symmetric Voigt tensor from either 21 upper-triangle entries or a 6x6 matrix.

    Rejects booleans, non-finite values, wrong shapes, and asymmetric 6x6 inputs.
    """
    if raw is None or isinstance(raw, (str, bytes, Mapping)):
        raise ValueError(f"{name} must be a 21-entry upper-triangle list or a symmetric 6x6 matrix")
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.bool_ or (
            raw.dtype == object and any(isinstance(v, (bool, np.bool_)) for v in raw.flat)
        ):
            raise ValueError(f"{name} cannot contain booleans")
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name} must contain finite numbers in a 21-entry list or 6x6 matrix"
            ) from exc
    else:
        try:
            items = list(raw)
        except TypeError as exc:
            raise ValueError(
                f"{name} must be a 21-entry upper-triangle list or a symmetric 6x6 matrix"
            ) from exc
        if len(items) == 6 and all(
            not isinstance(row, (str, bytes, Mapping)) and hasattr(row, "__iter__") for row in items
        ):
            rows: list[list[float]] = []
            for row in items:
                row_vals: list[float] = []
                for entry in row:
                    if isinstance(entry, (bool, np.bool_)):
                        raise ValueError(f"{name} cannot contain booleans")
                    try:
                        row_vals.append(float(entry))
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"{name} must contain finite numbers in a 21-entry list or 6x6 matrix"
                        ) from exc
                if len(row_vals) != 6:
                    raise ValueError(f"{name} 6x6 matrix must have 6 entries per row")
                rows.append(row_vals)
            arr = np.asarray(rows, dtype=np.float64)
        else:
            vals: list[float] = []
            for entry in items:
                if isinstance(entry, (bool, np.bool_)):
                    raise ValueError(f"{name} cannot contain booleans")
                try:
                    vals.append(float(entry))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"{name} must contain finite numbers in a 21-entry list or 6x6 matrix"
                    ) from exc
            arr = np.asarray(vals, dtype=np.float64)

    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain finite numbers")
    if arr.shape == (21,):
        return voigt21_to_matrix(arr)
    if arr.shape == (6, 6):
        scale = float(np.max(np.abs(arr)))
        if float(np.max(np.abs(arr - arr.T))) > 1e-12 * scale:
            raise ValueError(
                f"{name} 6x6 Voigt matrix must be symmetric (|C - C^T| <= 1e-12*max|C|)"
            )
        return 0.5 * (arr + arr.T)
    raise ValueError(
        f"{name} must have 21 upper-triangle entries or shape (6, 6), got shape {arr.shape}"
    )


def validate_tensor_3d(raw: Any, name: str = "C", *, positive: bool = True) -> np.ndarray:
    """Validate a 3D symmetric Voigt tensor and verify PD (``positive=True``) or PSD."""
    mat = parse_voigt_3d(raw, name)
    eig = np.linalg.eigvalsh(mat)
    if positive:
        if eig[-1] <= 0.0 or eig[0] <= 1e-12 * eig[-1]:
            raise ValueError(f"{name} must be positive definite (min eigenvalue={eig[0]:.3e})")
    elif eig[-1] <= 0.0:
        if eig[0] < 0.0:
            raise ValueError(f"{name} must be positive semidefinite (min eigenvalue={eig[0]:.3e})")
    elif eig[0] < -1e-12 * abs(eig[-1]):
        raise ValueError(f"{name} must be positive semidefinite (min eigenvalue={eig[0]:.3e})")
    return mat


def lame_voigt_3d(lmbda: float, mu: float) -> np.ndarray:
    """Construct the symmetric ``(6, 6)`` isotropic 3D Voigt stiffness matrix from ``(lambda, mu)``."""
    lam = float(lmbda)
    m = float(mu)
    c11 = lam + 2.0 * m
    return np.array(
        [
            [c11, lam, lam, 0.0, 0.0, 0.0],
            [lam, c11, lam, 0.0, 0.0, 0.0],
            [lam, lam, c11, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, m, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, m, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, m],
        ],
        dtype=np.float64,
    )


def isotropic_voigt_3d(E: float, nu: float) -> np.ndarray:
    """Construct the symmetric ``(6, 6)`` isotropic 3D Voigt stiffness matrix from ``(E, nu)``."""
    if isinstance(E, (bool, np.bool_)) or isinstance(nu, (bool, np.bool_)):
        raise ValueError(
            f"Isotropic 3D elasticity requires numeric E > 0 and -1 < nu < 0.5, got E={E!r}, nu={nu!r}"
        )
    e_val = float(E)
    nu_val = float(nu)
    if not (np.isfinite(e_val) and e_val > 0.0 and np.isfinite(nu_val) and -1.0 < nu_val < 0.5):
        raise ValueError(
            f"Isotropic 3D elasticity requires E > 0 and -1 < nu < 0.5, got E={E}, nu={nu}"
        )
    mu = e_val / (2.0 * (1.0 + nu_val))
    lmbda = e_val * nu_val / ((1.0 + nu_val) * (1.0 - 2.0 * nu_val))
    c_mat = lame_voigt_3d(lmbda, mu)
    if not np.isfinite(c_mat).all():
        raise ValueError(f"Isotropic 3D elasticity parameters overflowed for E={E!r}, nu={nu!r}")
    return c_mat


def project_3d_to_2d_plane_strain(C_6x6: np.ndarray) -> np.ndarray:
    """Extract the 3x3 2D ``(x, y)`` plane-strain Voigt submatrix ``(0, 1, 5)``."""
    mat = np.asarray(C_6x6, dtype=np.float64)
    if mat.shape != (6, 6):
        raise ValueError(f"Expected a (6, 6) matrix, got shape {mat.shape}")
    return mat[np.ix_(VOIGT_2D_IN_3D_INDICES, VOIGT_2D_IN_3D_INDICES)].copy()


def rotation_matrix_y(angle_deg: float) -> np.ndarray:
    """Right-handed rotation matrix about the vertical ``+y`` axis by ``angle_deg`` degrees.

    Rotates laminate plies in the horizontal ``(x, z)`` plate plane:
    ``x' = x cos(theta) + z sin(theta)``, ``y' = y``, ``z' = -x sin(theta) + z cos(theta)``.
    """
    if isinstance(angle_deg, (bool, np.bool_)):
        raise ValueError(f"ply_angle_deg must be a finite angle in degrees, got {angle_deg!r}")
    try:
        ang = float(angle_deg)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"ply_angle_deg must be a finite angle in degrees, got {angle_deg!r}"
        ) from exc
    if not np.isfinite(ang):
        raise ValueError(f"ply_angle_deg must be a finite angle in degrees, got {angle_deg!r}")
    th = np.deg2rad(ang)
    c, s = float(np.cos(th)), float(np.sin(th))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def bunge_zxz_rotation_matrix(phi1_deg: float, Phi_deg: float, phi2_deg: float) -> np.ndarray:
    """Active crystal-to-lab Bunge ZXZ rotation ``R = R_z(phi1) @ R_x(Phi) @ R_z(phi2)``.

    Maps crystal-frame vectors into the lab frame as ``v_lab = R @ v_crystal`` using
    standard intrinsic Bunge Euler angles ``(phi1, Phi, phi2)`` in degrees, where
    ``R_x(Phi)`` is the right-handed active rotation about ``+x``. Compatible with
    :func:`bond_matrix` and :func:`rotate_voigt_3d` (``c'_{ijkl} = R_{ip} R_{jq} R_{kr} R_{ls} c_{pqrs}``).
    """
    angles: list[float] = []
    for label, val in (("phi1", phi1_deg), ("Phi", Phi_deg), ("phi2", phi2_deg)):
        if isinstance(val, (bool, np.bool_)):
            raise ValueError(f"orientation_deg {label} must be finite, got {val!r}")
        try:
            fval = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"orientation_deg {label} must be finite, got {val!r}") from exc
        if not np.isfinite(fval):
            raise ValueError(f"orientation_deg {label} must be finite, got {val!r}")
        angles.append(fval)
    a, b, g = np.deg2rad(angles)
    ca, sa = float(np.cos(a)), float(np.sin(a))
    cb, sb = float(np.cos(b)), float(np.sin(b))
    cg, sg = float(np.cos(g)), float(np.sin(g))
    rz1 = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cb, -sb], [0.0, sb, cb]], dtype=np.float64)
    rz2 = np.array([[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz1 @ rx @ rz2


def bond_matrix(R: np.ndarray) -> np.ndarray:
    """Exact IEEE-176 ``6x6`` Bond stress transformation matrix ``M(R)`` for ``R in SO(3)``.

    Transforms stiffness tensors as ``C' = M(R) @ C @ M(R).T``, matching exact
    4th-order tensor contraction ``c'_{ijkl} = R_{ip} R_{jq} R_{kr} R_{ls} c_{pqrs}``.
    """
    rot = np.asarray(R, dtype=np.float64)
    if rot.shape != (3, 3) or not np.isfinite(rot).all():
        raise ValueError(f"Rotation matrix R must have finite shape (3, 3), got {rot.shape}")
    if float(np.max(np.abs(rot.T @ rot - np.eye(3)))) > 1e-10 or float(np.linalg.det(rot)) <= 0.0:
        raise ValueError("Rotation matrix R must be proper orthogonal (R^T R = I, det(R) = +1)")
    M = np.empty((6, 6), dtype=np.float64)
    for a, (i, j) in enumerate(VOIGT_3D_PAIRS):
        for b, (p, q) in enumerate(VOIGT_3D_PAIRS):
            if p == q:
                M[a, b] = rot[i, p] * rot[j, p]
            else:
                M[a, b] = rot[i, p] * rot[j, q] + rot[i, q] * rot[j, p]
    return M


def rotate_voigt_3d(C_6x6: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotate a symmetric ``(6, 6)`` IEEE-176 Voigt stiffness/viscosity tensor by ``R in SO(3)``."""
    mat = _validate_voigt_matrix_6x6(C_6x6)
    M = bond_matrix(R)
    rotated = M @ mat @ M.T
    out: np.ndarray = 0.5 * (rotated + rotated.T)
    return out


def voigt_to_tensor4(C_6x6: np.ndarray) -> np.ndarray:
    """Expand a symmetric ``(6, 6)`` IEEE-176 Voigt matrix into the ``(3, 3, 3, 3)`` tensor ``c_ijkl``."""
    mat = _validate_voigt_matrix_6x6(C_6x6)
    c4 = np.zeros((3, 3, 3, 3), dtype=np.float64)
    for a, (i, j) in enumerate(VOIGT_3D_PAIRS):
        ij_pairs = ((i, j),) if i == j else ((i, j), (j, i))
        for b, (k, l_idx) in enumerate(VOIGT_3D_PAIRS):
            val = float(mat[a, b])
            kl_pairs = ((k, l_idx),) if k == l_idx else ((k, l_idx), (l_idx, k))
            for ii, jj in ij_pairs:
                for kk, ll in kl_pairs:
                    c4[ii, jj, kk, ll] = val
    return c4


def _has_mirror_symmetry(
    C_6x6: np.ndarray, odd_pairs: tuple[tuple[int, int], ...], *, rtol: float = 1e-12
) -> bool:
    mat = _validate_voigt_matrix_6x6(C_6x6)
    scale = float(np.max(np.abs(mat)))
    if scale == 0.0:
        return True
    tol = float(rtol) * scale
    return all(abs(float(mat[i, j])) <= tol and abs(float(mat[j, i])) <= tol for i, j in odd_pairs)


def has_z_mirror_symmetry(C_6x6: np.ndarray, *, rtol: float = 1e-12) -> bool:
    """Return ``True`` iff ``C_6x6`` is invariant under reflection ``z -> -z`` (required for ``roller_z`` symmetry)."""
    return _has_mirror_symmetry(C_6x6, _Z_MIRROR_ODD_PAIRS, rtol=rtol)


def has_x_mirror_symmetry(C_6x6: np.ndarray, *, rtol: float = 1e-12) -> bool:
    """Return ``True`` iff ``C_6x6`` is invariant under reflection ``x -> -x`` (required for ``roller_x`` symmetry)."""
    return _has_mirror_symmetry(C_6x6, _X_MIRROR_ODD_PAIRS, rtol=rtol)


def has_y_mirror_symmetry(C_6x6: np.ndarray, *, rtol: float = 1e-12) -> bool:
    """Return ``True`` iff ``C_6x6`` is invariant under reflection ``y -> -y`` (required for ``roller_y`` symmetry)."""
    return _has_mirror_symmetry(C_6x6, _Y_MIRROR_ODD_PAIRS, rtol=rtol)


def mandel_speed_bounds_3d(C_6x6: np.ndarray, rho: float) -> tuple[float, float]:
    """Guaranteed analytical 3D bulk-wave speed bounds ``(c_min, c_max)`` via Mandel/Kelvin representation."""
    rho_val = _validate_rho(rho)
    mat = _validate_voigt_matrix_6x6(C_6x6)
    c_mandel = (_MANDEL_SCALE[:, None] * mat) * _MANDEL_SCALE[None, :]
    eig = np.linalg.eigvalsh(0.5 * (c_mandel + c_mandel.T))
    if eig[-1] <= 0.0 or eig[0] <= 1e-12 * eig[-1]:
        raise ValueError("Stiffness tensor must be positive definite")
    return float(np.sqrt(eig[0] / (2.0 * rho_val))), float(np.sqrt(eig[-1] / rho_val))


def christoffel_matrix_3d(C_6x6: np.ndarray, direction: Sequence[float] | np.ndarray) -> np.ndarray:
    """Compute the symmetric ``3x3`` Christoffel acoustic tensor ``Gamma_ik(n) = c_ijkl n_j n_l``.

    Accepts either a single 3-vector ``(3,)`` (returning ``(3, 3)``) or a batch
    ``(N, 3)`` (returning ``(N, 3, 3)``). Directions are normalized to unit length.
    """
    try:
        n_arr = np.asarray(direction, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Propagation direction must contain finite numeric entries") from exc
    single = n_arr.ndim == 1
    if single:
        if n_arr.shape != (3,):
            raise ValueError(f"Propagation direction must have length 3, got shape {n_arr.shape}")
        n_batch = n_arr[None, :]
    elif n_arr.ndim == 2 and n_arr.shape[1] == 3 and n_arr.shape[0] > 0:
        n_batch = n_arr
    else:
        raise ValueError(f"Direction must have shape (3,) or (N, 3), got {n_arr.shape}")

    if not np.all(np.isfinite(n_batch)):
        raise ValueError("Propagation direction vectors must be finite and non-zero")
    norms = np.linalg.norm(n_batch, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 0.0):
        raise ValueError("Propagation direction vectors must be finite and non-zero")
    n_unit = n_batch / norms
    c4 = voigt_to_tensor4(C_6x6)
    gamma = np.einsum("ijkl,nj,nl->nik", c4, n_unit, n_unit)
    gamma = 0.5 * (gamma + np.swapaxes(gamma, -1, -2))
    out: np.ndarray = gamma[0] if single else gamma
    return out


def christoffel_speeds_3d(
    C_6x6: np.ndarray,
    rho: float,
    direction: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the 3x3 Christoffel eigenproblem for phase speeds ``(c_qP, c_qS1, c_qS2)`` and polarizations.

    ``qP`` is assigned by maximum polarization alignment ``|p . n|`` with the
    propagation unit vector ``n``; the remaining two quasi-shear modes are ordered
    ``c_qS1 >= c_qS2``. Columns of the returned polarization array are unit eigenvectors
    matching ``[c_qP, c_qS1, c_qS2]``.
    """
    rho_val = _validate_rho(rho)
    try:
        n_arr = np.asarray(direction, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Propagation direction must contain finite numeric entries") from exc
    single = n_arr.ndim == 1
    n_batch = n_arr[None, :] if single else n_arr
    if n_batch.ndim != 2 or n_batch.shape[1] != 3 or n_batch.shape[0] == 0:
        raise ValueError("Propagation direction must have non-zero shape (3,) or (N, 3)")
    if not np.all(np.isfinite(n_batch)):
        raise ValueError("Propagation direction vectors must be finite and non-zero")
    norms = np.linalg.norm(n_batch, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 0.0):
        raise ValueError("Propagation direction must have non-zero shape (3,) or (N, 3)")
    n_unit = n_batch / norms

    gamma = christoffel_matrix_3d(C_6x6, n_unit)
    vals, vecs = np.linalg.eigh(gamma / rho_val)
    if np.any(vals <= 0.0):
        raise ValueError("Christoffel tensor has non-positive eigenvalue; stiffness is not PD")
    raw_speeds = np.sqrt(vals)  # (N, 3), ascending

    n_dir = n_unit.shape[0]
    speeds = np.empty((n_dir, 3), dtype=np.float64)
    pols = np.empty((n_dir, 3, 3), dtype=np.float64)
    for idx in range(n_dir):
        v = vecs[idx]  # columns are eigenvectors
        c = raw_speeds[idx]
        align = np.abs(v.T @ n_unit[idx])
        qp = int(np.argmax(align))
        rem = [k for k in range(3) if k != qp]
        # Order quasi-shear modes descending: c_qS1 >= c_qS2
        if c[rem[0]] < c[rem[1]]:
            rem = [rem[1], rem[0]]
        order = [qp, rem[0], rem[1]]
        speeds[idx] = c[order]
        pols[idx] = v[:, order]
    if single:
        return speeds[0], pols[0]
    return speeds, pols


def fibonacci_sphere_directions(n_points: int = 256) -> np.ndarray:
    """Deterministic near-uniform unit directions on the upper hemisphere plus cardinal/diagonal axes.

    Exploits antipodal Christoffel symmetry ``Gamma(-n) = Gamma(n)`` by folding the
    Fibonacci lattice onto ``y >= 0``, doubling angular resolution per sample.
    """
    n = int(n_points)
    if n < 1:
        raise ValueError(f"n_points must be >= 1, got {n_points}")
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    idx = np.arange(n, dtype=np.float64)
    y = (idx + 0.5) / float(n)
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = golden_angle * idx
    fib = np.column_stack([r * np.cos(theta), y, r * np.sin(theta)])
    # Include cardinal axes, face diagonals, and body diagonals so orthotropic extrema are exact
    extra = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 0.0, -1.0],
            [0.0, 1.0, 1.0],
            [0.0, 1.0, -1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, -1.0],
            [1.0, -1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    extra /= np.linalg.norm(extra, axis=1, keepdims=True)
    return np.vstack([extra, fib])


def christoffel_speed_bounds_3d(
    C_6x6: np.ndarray, rho: float, *, n_directions: int = 256
) -> tuple[float, float]:
    """Sampled 3D phase-speed estimates ``(c_min, c_max)`` over the upper hemisphere via 3x3 Christoffel.

    Use :func:`mandel_speed_bounds_3d` for guaranteed analytical outer bounds.
    """
    rho_val = _validate_rho(rho)
    dirs = fibonacci_sphere_directions(n_directions)
    gamma = christoffel_matrix_3d(C_6x6, dirs)
    vals = np.linalg.eigvalsh(gamma / rho_val)
    if np.any(vals <= 0.0):
        raise ValueError("Christoffel tensor has non-positive eigenvalue; stiffness is not PD")
    return float(np.sqrt(np.min(vals))), float(np.sqrt(np.max(vals)))
