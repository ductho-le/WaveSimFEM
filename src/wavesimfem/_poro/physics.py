"""Biot-Gassmann / Biot-JKD poroelastic physics, diffusive memory poles, and graded profiles.

Implements cancellation-free Biot poroelasticity aligned with PoroSCM:
  - Isotropic (Kb, Ns) or (E, nu) and anisotropic (2D/3D Voigt + Bond rotation) drained frames
  - Optional Kelvin-Voigt viscoelastic frame damping (Cv)
  - Finite-grain Biot-Gassmann (K_grain) and rigid-grain (alpha_B = 1) limits
  - Constant Darcy viscous drag (b = eta/k0 = Rf) and high-frequency JKD/JCA dynamic
    tortuosity via strictly passive positive-pole diffusive memory variables
  - Continuous functionally graded depth profiles (smooth / sharp / linear, log moduli & k0)
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import nnls

from wavesimfem.constitutive_3d import (
    bunge_zxz_rotation_matrix,
    christoffel_speed_bounds_3d,
    has_x_mirror_symmetry,
    has_z_mirror_symmetry,
    isotropic_voigt_3d,
    lame_voigt_3d,
    mandel_speed_bounds_3d,
    matrix_to_voigt21,
    rotate_voigt_3d,
    rotation_matrix_y,
    validate_tensor_3d,
)
from wavesimfem.errors import ConfigError
from wavesimfem.numerics import validate_tensor

PORO_MODEL_FIELDS: frozenset[str] = frozenset(
    {
        "phi",
        "alpha",
        "tortuosity",
        "rho_s",
        "rho_1",
        "rho_f",
        "Kf",
        "K_f",
        "c_f",
        "gamma",
        "P0",
        "Pr",
        "Lt",
        "K_grain",
        "Kb",
        "Ns",
        "E",
        "nu",
        "C",
        "Cv",
        "ply_angle_deg",
        "orientation_deg",
        "pore_angle_deg",
        "anisotropic_biot_willis",
        "eta",
        "k0",
        "Rf",
        "Lv",
        "m_pore",
        "johnson_convention",
        "static_tortuosity",
        "jkd_poles",
        "jkd_thermal_poles",
        "jkd_f_band",
        "graded",
    }
)
PORO_REGION_KEYS: frozenset[str] = PORO_MODEL_FIELDS

_JOHNSON_CONVENTIONS = ("jkd", "zhang", "direct")
_GRADED_TRANSITIONS = ("smooth", "sharp", "linear")
_PORE_BC_KINDS_2D = ("sealed", "open", "radiation")
_PORE_BC_KINDS_3D = ("sealed", "open", "radiation", "periodic")
_PORE_INTERFACE_MODES = ("open", "sealed", "imperfect")


@dataclass(frozen=True)
class BiotBulkSpeeds:
    """Frequency-dependent Biot fast (P1), slow (P2), and shear (S) bulk wave properties."""

    frequencies: np.ndarray
    c_fast: np.ndarray
    c_slow: np.ndarray
    c_shear: np.ndarray
    k_fast: np.ndarray
    k_slow: np.ndarray
    k_shear: np.ndarray
    att_fast: np.ndarray
    att_slow: np.ndarray
    att_shear: np.ndarray


@dataclass(frozen=True)
class JKDPoleFit:
    """Strictly passive diffusive-memory pole approximation of sqrt(1 + s/omega_v) - 1.

    Approximates ``sqrt(1 + s / omega_v) ≈ 1 + sum_k a_k * s / (s + theta_k)``
    with ``a_k > 0`` and ``theta_k > 0`` so every memory variable satisfies
    ``d(zeta_k)/dt + theta_k * zeta_k = theta_k * q`` with strictly non-negative
    energy dissipation ``b * sum_k a_k * |q - zeta_k|^2 >= 0``.
    """

    weights: np.ndarray  # (L,) float64 > 0
    poles: np.ndarray  # (L,) float64 > 0 [rad/s]
    omega_v: float
    max_rel_error: float


@dataclass(frozen=True)
class JCAThermalPoleFit:
    """Strictly passive diffusive-memory pole fit for Champoux-Allard thermal relaxation.

    Approximates ``H_th(s) = 1 / (1 + 2*s / (omega_t' * sqrt(1 + s / omega_t')))``
    as ``sum_k w_k * theta_k / (s + theta_k)`` with ``w_k > 0`` and ``theta_k > 0``,
    giving ``s / K_f(s) = (1/(gamma*P0)) * [s + (gamma - 1) * sum_k w_k * theta_k * (1 - theta_k/(s + theta_k))]``.
    """

    weights: np.ndarray  # (L_t,) float64 > 0
    poles: np.ndarray  # (L_t,) float64 > 0 [rad/s]
    omega_t: float
    max_rel_error: float


def _vec_is_anisotropic(arr: np.ndarray) -> bool:
    """Return True if principal-axis vector ``arr`` varies beyond 1e-12 relative tolerance."""
    max_abs = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    return bool(max_abs > 0.0 and float(np.ptp(arr)) > 1e-12 * max_abs)


def _opt_axis_vec(
    item: Mapping[str, Any],
    key: str,
    name: str,
    dim: int,
    *,
    positive: bool = False,
    nonneg: bool = False,
    min_val: float | None = None,
) -> tuple[np.ndarray | None, bool]:
    """Parse an optional scalar or length-``dim`` principal-axis vector ``(vec, is_aniso)``."""
    raw = item.get(key)
    if raw is None:
        return None, False
    if isinstance(raw, (list, tuple, np.ndarray)):
        vals = list(raw)
        if len(vals) != dim:
            raise ValueError(
                f"Poroelastic region '{name}' field '{key}' vector must have length {dim}, got {len(vals)}"
            )
        arr = np.array(
            [_req_float({key: v}, key, name, positive=positive, nonneg=nonneg) for v in vals],
            dtype=np.float64,
        )
        if min_val is not None and np.any(arr < min_val):
            raise ConfigError(
                f"Poroelastic region '{name}' field '{key}' entries must be >= {min_val:g}, got {arr.tolist()}"
            )
        return arr, _vec_is_anisotropic(arr)
    val = _req_float(item, key, name, positive=positive, nonneg=nonneg)
    if min_val is not None and val < min_val:
        raise ConfigError(
            f"Poroelastic region '{name}' field '{key}' must be >= {min_val:g}, got {val:g}"
        )
    return np.full(dim, val, dtype=np.float64), False


def _rotation_matrix_2d(angle_deg: float) -> np.ndarray:
    rad = math.radians(float(angle_deg))
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _is_isotropic_voigt(mat: np.ndarray, dim: int) -> bool:
    """Return True if a 2D (3x3) or 3D (6x6) Voigt matrix is isotropic within 1e-11."""
    scale = float(np.max(np.abs(mat))) if mat.size > 0 else 0.0
    if scale == 0.0:
        return True
    tol = 1e-11 * scale
    if dim == 2:
        lam = float(mat[0, 1])
        mu = float(mat[2, 2])
        ref = np.array(
            [[lam + 2.0 * mu, lam, 0.0], [lam, lam + 2.0 * mu, 0.0], [0.0, 0.0, mu]],
            dtype=np.float64,
        )
        return bool(np.max(np.abs(mat - ref)) <= tol)
    lam = float(mat[0, 1])
    mu = float(mat[5, 5])
    ref = lame_voigt_3d(lam, mu)
    return bool(np.max(np.abs(mat - ref)) <= tol)


def _compute_alpha_B_voigt(
    C_mat: np.ndarray,
    K_grain: float | None,
    alpha_B_scalar: float,
    dim: int,
    anisotropic_biot_willis: bool,
) -> tuple[np.ndarray, bool]:
    """Return Biot-Willis Voigt vector ``(nv,)`` and flag ``has_aniso_alpha_B``."""
    eye_v = (
        np.array([1.0, 1.0, 0.0], dtype=np.float64)
        if dim == 2
        else np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    )
    if not anisotropic_biot_willis or K_grain is None:
        return alpha_B_scalar * eye_v, False
    if dim == 3:
        s_bulk = C_mat @ eye_v  # C_ijkk in Voigt stress ordering
        ab_v = eye_v - s_bulk / (3.0 * float(K_grain))
    else:
        # SO(2)-covariant 2D plane-strain completion: C_13 = C_23 = c13_bar, C_36 = 0
        # where c13_bar = (I_vol - I_dev) / 4 is an exact SO(2) invariant (== lambda for isotropic).
        # Then s_bulk = C_2d @ eye_v + c13_bar * eye_v transforms as a true 2nd-order tensor under
        # all in-plane rotations and satisfies trace(alpha_B) / 3 == 1 - Kb / K_grain.
        c11, c12 = float(C_mat[0, 0]), float(C_mat[0, 1])
        c22, c66 = float(C_mat[1, 1]), float(C_mat[2, 2])
        i_vol = c11 + c22 + 2.0 * c12
        i_dev = 0.5 * (c11 + c22 - 2.0 * c12) + 2.0 * c66
        c13_bar = 0.25 * (i_vol - i_dev)
        s_bulk = (C_mat @ eye_v) + c13_bar * eye_v
        ab_v = eye_v - s_bulk / (3.0 * float(K_grain))
    is_aniso = bool(np.max(np.abs(ab_v - alpha_B_scalar * eye_v)) > 1e-12)
    return ab_v, is_aniso


def _req_float(
    item: Mapping[str, Any],
    key: str,
    name: str,
    *,
    positive: bool = False,
    nonneg: bool = False,
) -> float:
    if key not in item or item[key] is None:
        raise ConfigError(f"Poroelastic region '{name}' is missing required field '{key}'")
    raw = item[key]
    if isinstance(raw, (bool, np.bool_)):
        raise ConfigError(
            f"Poroelastic region '{name}' field '{key}' must be a number, got {raw!r}"
        )
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        raise ConfigError(
            f"Poroelastic region '{name}' field '{key}' must be a number, got {raw!r}"
        ) from None
    if not math.isfinite(val):
        raise ConfigError(f"Poroelastic region '{name}' field '{key}' must be finite, got {val}")
    if positive and val <= 0.0:
        raise ConfigError(f"Poroelastic region '{name}' field '{key}' must be positive, got {val}")
    if nonneg and val < 0.0:
        raise ConfigError(
            f"Poroelastic region '{name}' field '{key}' must be non-negative, got {val}"
        )
    return val


def _opt_float(
    item: Mapping[str, Any],
    key: str,
    name: str,
    *,
    positive: bool = False,
    nonneg: bool = False,
) -> float | None:
    if item.get(key) is None:
        return None
    return _req_float(item, key, name, positive=positive, nonneg=nonneg)


def _parse_voigt_2d(raw: Any, label: str) -> list[float]:
    if isinstance(raw, (str, bytes, Mapping)):
        raise ValueError(f"{label} must be a list of six numbers [X11, X12, X16, X22, X26, X66]")
    try:
        vals = [float(x) for x in raw]
        if any(isinstance(x, (bool, np.bool_)) for x in raw) or not all(
            math.isfinite(v) for v in vals
        ):
            raise ValueError("non-finite or boolean")
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            f"{label} must be a list of six finite numbers [X11, X12, X16, X22, X26, X66]"
        ) from None
    if len(vals) != 6:
        raise ValueError(f"{label} must have 6 entries, got {len(vals)}")
    return vals


def _compute_inv_omega_v(
    *,
    phi: float,
    alpha: float,
    rho_f: float,
    eta: float,
    k0: float | None,
    Rf: float,
    Lv: float | None,
    m_pore: float | None,
    johnson_convention: str,
    static_tortuosity: bool,
) -> float:
    """Return ``1 / omega_v`` [s] inside Johnson's ``sqrt(1 + s / omega_v)``, or ``0.0``."""
    if static_tortuosity or eta <= 0.0 or Rf <= 0.0:
        return 0.0
    if k0 is not None and math.isfinite(k0) and k0 > 0.0 and m_pore is not None:
        wt = eta * phi / (rho_f * k0 * alpha)
        if johnson_convention == "jkd":
            c_m = 0.5 * m_pore
        elif johnson_convention == "zhang":
            c_m = 4.0 / m_pore
        else:
            c_m = m_pore
        return float(c_m / wt)
    if Lv is not None:
        return float((4.0 * alpha * alpha * eta * rho_f) / (Rf * Rf * Lv * Lv * phi * phi))
    return 0.0


def _biot_inviscid_bulk_speeds(
    *,
    P_dr: float,
    mu_dr: float,
    M: float,
    alpha_B: float,
    phi: float,
    alpha: float,
    rho_s: float,
    rho_f: float,
) -> tuple[float, float, float]:
    """Exact high-frequency (inviscid) Biot bulk speeds ``(c_fast, c_slow, c_shear)``."""
    rho_hat = (1.0 - phi) * rho_s + phi * rho_f * (1.0 - 1.0 / alpha)
    gamma_f = phi / alpha
    beta = gamma_f - alpha_B
    inv_m = phi / (alpha * rho_f)  # 1 / m = phi^2 / rho22_inf

    c_shear = math.sqrt(max(mu_dr, 1e-30) / rho_hat)
    # Slowness-squared u = 1/c^2 satisfies:
    #   (P_dr * inv_m) u^2 - (P_dr/M + rho_hat * inv_m + beta^2) u + (rho_hat / M) = 0
    A = P_dr * inv_m
    B = -(P_dr / M + rho_hat * inv_m + beta * beta)
    C = rho_hat / M
    disc = math.sqrt(max(B * B - 4.0 * A * C, 0.0))
    q_val = -0.5 * (B - disc)  # B < 0 so B - disc < 0 -> q_val > 0, cancellation-free
    u1 = C / q_val  # smaller slowness^2 -> fast P1
    u2 = q_val / A  # larger slowness^2 -> slow P2
    c_fast = 1.0 / math.sqrt(max(u1, 1e-30))
    c_slow = 1.0 / math.sqrt(max(u2, 1e-30))
    return float(c_fast), float(c_slow), float(c_shear)


def biot_high_freq_speeds(region: Mapping[str, Any]) -> tuple[float, float, float]:
    """Return high-frequency Biot bulk wave speeds ``(c_fast, c_slow, c_shear)`` for a region."""
    return (
        float(region["c_fast"]),
        float(region["c_slow"]),
        float(region["c_T"]),
    )


def compute_biot_bulk_speeds(
    frequencies: np.ndarray | list[float] | float,
    region: Mapping[str, Any],
    *,
    direction: tuple[float, ...] | list[float] | np.ndarray | None = None,
) -> BiotBulkSpeeds:
    """Compute exact frequency-dependent Biot P1, P2, and S bulk wave speeds & attenuations.

    Supports liquid-saturated Biot-JKD, gas-saturated Champoux-Allard thermal relaxation
    (``Kf=None``, ``gamma``, ``P0``, ``Pr``, ``Lt``), Kelvin-Voigt frame viscosity ``Cv``,
    anisotropic drained frames, anisotropic permeability/tortuosity tensors, and optional
    propagation unit ``direction`` (defaults to ``+x``). Uses ``exp(i*(k*x - omega*t))``
    so ``Im(k) >= 0`` for passive waves.
    """
    freqs = np.atleast_1d(np.asarray(frequencies, dtype=np.float64))
    if freqs.size > 0 and (np.any(~np.isfinite(freqs)) or np.any(freqs <= 0.0)):
        raise ValueError("frequencies must be finite and strictly positive")
    n = freqs.size
    k_f = np.empty(n, dtype=np.complex128)
    k_sl = np.empty(n, dtype=np.complex128)
    k_s = np.empty(n, dtype=np.complex128)

    phi = float(region["phi"])
    rho_s = float(region["rho_s"])
    rho_f = float(region["rho_f"])
    C_mat = np.asarray(region["C_mat"], dtype=np.float64)
    dim = 2 if C_mat.shape[0] == 3 else 3
    Cv_mat = region.get("Cv_mat")
    Cv_arr = np.asarray(Cv_mat, dtype=np.float64) if Cv_mat is not None else None

    alpha_vec = np.asarray(
        region.get("alpha_vec", np.full(dim, float(region["alpha"]))), dtype=np.float64
    )
    Rf_vec = np.asarray(region.get("Rf_vec", np.full(dim, float(region["Rf"]))), dtype=np.float64)
    iwv_vec = np.asarray(
        region.get("inv_omega_v_vec", np.full(dim, float(region["inv_omega_v"]))), dtype=np.float64
    )
    pore_R = np.asarray(region.get("pore_R", np.eye(dim)), dtype=np.float64)

    is_gas = bool(region.get("is_gas_jca", False))
    gamma_g = float(region.get("gamma") or 1.4)
    P0_g = float(region.get("P0") or 101325.0)
    inv_wt = float(region.get("inv_omega_t", 0.0))
    K_grain = region.get("K_grain")
    Kb_0 = float(region["Kb"])
    alpha_B_0 = float(region["alpha_B"])
    M_inf = float(region["M"])
    ab_voigt = np.asarray(
        region.get(
            "alpha_B_voigt",
            alpha_B_0
            * (np.array([1.0, 1.0, 0.0]) if dim == 2 else np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])),
        ),
        dtype=np.float64,
    )

    use_general = (
        direction is not None
        or bool(region.get("has_anisotropic_pores", False))
        or bool(region.get("has_aniso_alpha_B", False))
        or not bool(region.get("frame_isotropic", True))
        or (Cv_arr is not None and not _is_isotropic_voigt(Cv_arr, dim))
    )
    if direction is None:
        n_dir = np.zeros(dim, dtype=np.float64)
        n_dir[0] = 1.0
    else:
        n_dir = np.asarray(direction, dtype=np.float64).ravel()
        if n_dir.size != dim:
            raise ValueError(f"direction must have length {dim}, got {n_dir.size}")
        nrm_d = float(np.linalg.norm(n_dir))
        if not np.all(np.isfinite(n_dir)) or nrm_d <= 0.0:
            raise ValueError("direction must be finite and non-zero")
        n_dir = n_dir / nrm_d

    # Build directional strain projection matrix L(n): (nv, dim) such that eps(ik n u) = i k L(n) u
    if dim == 2:
        nx, ny = float(n_dir[0]), float(n_dir[1])
        L_dir = np.array([[nx, 0.0], [0.0, ny], [ny, nx]], dtype=np.float64)
    else:
        nx, ny, nz = float(n_dir[0]), float(n_dir[1]), float(n_dir[2])
        L_dir = np.array(
            [
                [nx, 0.0, 0.0],
                [0.0, ny, 0.0],
                [0.0, 0.0, nz],
                [0.0, nz, ny],
                [nz, 0.0, nx],
                [ny, nx, 0.0],
            ],
            dtype=np.float64,
        )

    c11_0 = float(C_mat[0, 0])
    c66_0 = float(C_mat[2, 2]) if dim == 2 else float(C_mat[5, 5])
    cv11 = float(Cv_arr[0, 0]) if Cv_arr is not None else 0.0
    cv66 = (float(Cv_arr[2, 2]) if dim == 2 else float(Cv_arr[5, 5])) if Cv_arr is not None else 0.0

    for i, f in enumerate(freqs):
        w = 2.0 * math.pi * float(f)
        s = -1j * w

        # Frequency-dependent fluid modulus Kf(w) -> Biot modulus M(w)
        if is_gas and inv_wt > 0.0:
            wt_p = 1.0 / inv_wt
            H_th = 1.0 / (1.0 + (2.0 * s) / (wt_p * np.sqrt(1.0 + s * inv_wt)))
            inv_Kf_w = (1.0 + (gamma_g - 1.0) * H_th) / (gamma_g * P0_g)
            if K_grain is not None:
                Kg = float(K_grain)
                inv_M_w = (1.0 - phi - Kb_0 / Kg) / Kg + phi * inv_Kf_w
            else:
                inv_M_w = phi * inv_Kf_w
            M_w = 1.0 / inv_M_w
        else:
            M_w = complex(M_inf)

        if not use_general:
            ainf = float(alpha_vec[0])
            Rf = float(Rf_vec[0])
            inv_wv = float(iwv_vec[0])
            if Rf <= 0.0:
                alpha_tilde = complex(ainf)
            else:
                GJ = np.sqrt(1.0 + s * inv_wv) if inv_wv > 0.0 else 1.0
                alpha_tilde = complex(ainf * (1.0 + (Rf * phi) / (s * rho_f * ainf) * GJ))

            rho22 = phi * alpha_tilde * rho_f
            gamma_f = phi / alpha_tilde
            rhohat = (1.0 - phi) * rho_s + phi * rho_f * (1.0 - 1.0 / alpha_tilde)
            beta = gamma_f - alpha_B_0
            cp2 = (phi * phi) / (rho22 * w * w)

            c11 = complex(c11_0) + s * cv11
            c66 = complex(c66_0) + s * cv66

            ks = np.sqrt(rhohat * (w * w) / c66)
            if ks.real < 0.0:
                ks = -ks
            A = c11 * cp2
            B = -(c11 / M_w + rhohat * (w * w) * cp2 + beta * beta)
            C_q = rhohat * (w * w) / M_w
            disc = np.sqrt(B * B - 4.0 * A * C_q)
            q_sign = 1.0 if (B.conjugate() * disc).real >= 0.0 else -1.0
            q_val = -0.5 * (B + q_sign * disc)
            s1 = q_val / A
            s2 = C_q / q_val if abs(q_val) > 0.0 else 0.0
            k1 = np.sqrt(s1)
            k2 = np.sqrt(s2)
            if k1.real < 0.0:
                k1 = -k1
            if k2.real < 0.0:
                k2 = -k2
            if k1.real <= k2.real:
                k_f[i], k_sl[i] = k1, k2
            else:
                k_f[i], k_sl[i] = k2, k1
            k_s[i] = ks
        else:
            # General (dim+1)x(dim+1) anisotropic Christoffel-Biot generalized eigenproblem:
            #   [k^2 Gamma_u - w^2 Rho_hat] u + (i k) beta_vec p = 0
            #   -(i k) beta_vec^T u + [1/M_w - k^2 (n^T m_tilde^{-1} n) / w^2] p = 0
            # Substitute k = k_val -> linear in s_k = k^2 via Schur/generalized eigenproblem:
            #   [Gamma_u       0  ] [u  ]     [w^2 Rho_hat  -beta_v ] [u  ]
            #   [-beta_v^T   a_p ] [p~ ]  * s_k = [0         -1/M_w ] [p~ ]
            # where p~ = p / (i k), a_p = -(n^T m_t^{-1} n)/w^2 =>
            #   k^2 [Gamma_u u + beta_v p~] = w^2 Rho_hat u
            #   k^2 [-beta_v^T u - (n^T m_t^{-1} n / w^2) p~] = -(1/M_w) p~
            m_t_diag = np.empty(dim, dtype=np.complex128)
            for a in range(dim):
                aa = float(alpha_vec[a])
                Ra = float(Rf_vec[a])
                iwa = float(iwv_vec[a])
                if Ra <= 0.0:
                    at_a = complex(aa)
                else:
                    GJa = np.sqrt(1.0 + s * iwa) if iwa > 0.0 else 1.0
                    at_a = complex(aa * (1.0 + (Ra * phi) / (s * rho_f * aa) * GJa))
                m_t_diag[a] = at_a * rho_f / phi
            inv_m_t = pore_R @ np.diag(1.0 / m_t_diag) @ pore_R.T  # (dim, dim)
            rho_bulk = (1.0 - phi) * rho_s + phi * rho_f
            Rho_hat = rho_bulk * np.eye(dim, dtype=np.complex128) - (rho_f * rho_f) * inv_m_t
            C_w = C_mat.astype(np.complex128) + (s * Cv_arr if Cv_arr is not None else 0.0)
            Gamma_u = L_dir.T @ C_w @ L_dir  # (dim, dim)
            # Effective coupling vector: (L^T alpha_B_voigt) - rho_f * (inv_m_t @ n_dir)
            beta_v = (L_dir.T @ ab_voigt).astype(np.complex128) - rho_f * (inv_m_t @ n_dir)
            n_invm_n = complex(n_dir @ inv_m_t @ n_dir)

            # Generalized eigenproblem A_ev @ [u; P] = k^2 * B_ev @ [u; P], with P = p / (i*k):
            #   w^2 Rho_hat u            = k^2 (Gamma_u u - beta_v P)
            #   beta_v^T u + (1/M_w) P   = k^2 ((n_invm_n / w^2) P)
            A_ev = np.zeros((dim + 1, dim + 1), dtype=np.complex128)
            B_ev = np.zeros((dim + 1, dim + 1), dtype=np.complex128)
            A_ev[:dim, :dim] = (w * w) * Rho_hat
            A_ev[dim, :dim] = beta_v
            A_ev[dim, dim] = 1.0 / M_w
            B_ev[:dim, :dim] = Gamma_u
            B_ev[:dim, dim] = -beta_v
            B_ev[dim, dim] = n_invm_n / (w * w)

            # Solve (B_ev^{-1} A_ev) x = k^2 x
            eigvals, eigvecs = np.linalg.eig(np.linalg.solve(B_ev, A_ev))
            k_roots = np.sqrt(eigvals)
            k_roots = np.where(
                (k_roots.real < 0.0) | ((k_roots.real == 0.0) & (k_roots.imag < 0.0)),
                -k_roots,
                k_roots,
            )
            # Classify longitudinal (qP1, qP2) vs quasi-shear (qS) using dimensionless
            # longitudinal polarization |n . u| / ||u|| and pore-pressure energy fraction
            # E_p / (E_p + E_u), avoiding unit mismatch between u [m] and P = p/(i*k) [Pa*m].
            u_modes = eigvecs[:dim, :]
            u_norms = np.maximum(np.linalg.norm(u_modes, axis=0), 1e-30)
            long_score = np.abs(n_dir @ u_modes) / u_norms
            p_amp = np.abs(k_roots * eigvecs[dim, :])
            e_p = (p_amp * p_amp) / max(abs(M_w), 1e-30)
            e_u = rho_bulk * (w * w) * (u_norms * u_norms)
            p_frac = e_p / np.maximum(e_p + e_u, 1e-300)
            qp_metric = np.maximum(long_score, p_frac) + 0.5 * p_frac
            order_qp = np.argsort(qp_metric)[::-1]
            p_idx = order_qp[:2]
            s_idx = order_qp[2:]
            kp_pair = k_roots[p_idx]
            if kp_pair[0].real <= kp_pair[1].real:
                k_f[i], k_sl[i] = kp_pair[0], kp_pair[1]
            else:
                k_f[i], k_sl[i] = kp_pair[1], kp_pair[0]
            # Slowest quasi-shear (largest Re(k)) for conservative shear speed
            ks_cands = k_roots[s_idx]
            k_s[i] = ks_cands[int(np.argmax(ks_cands.real))]

    w_arr = 2.0 * np.pi * freqs
    return BiotBulkSpeeds(
        frequencies=freqs,
        c_fast=w_arr / np.where(k_f.real > 0.0, k_f.real, np.nan),
        c_slow=w_arr / np.where(k_sl.real > 0.0, k_sl.real, np.nan),
        c_shear=w_arr / np.where(k_s.real > 0.0, k_s.real, np.nan),
        k_fast=k_f,
        k_slow=k_sl,
        k_shear=k_s,
        att_fast=k_f.imag,
        att_slow=k_sl.imag,
        att_shear=k_s.imag,
    )


def fit_jkd_poles(
    omega_v: float,
    f_min: float,
    f_max: float,
    n_poles: int = 6,
) -> JKDPoleFit:
    """Fit passive diffusive-memory poles to ``sqrt(1 + s/omega_v) - 1`` over ``[f_min, f_max]``.

    Solves a weighted non-negative least-squares (NNLS) problem on a candidate grid
    of strictly positive poles ``theta_k > omega_v``, then prunes/refits to at most
    ``n_poles`` active poles. Every weight is strictly positive, guaranteeing
    exact thermodynamic passivity in the time domain.
    """
    if isinstance(omega_v, (bool, np.bool_)) or not math.isfinite(omega_v) or omega_v <= 0.0:
        raise ValueError(f"omega_v must be positive and finite, got {omega_v!r}")
    if (
        isinstance(f_min, (bool, np.bool_))
        or isinstance(f_max, (bool, np.bool_))
        or not (math.isfinite(f_min) and math.isfinite(f_max))
        or f_min <= 0.0
        or f_max <= f_min
    ):
        raise ValueError(
            f"jkd_f_band must satisfy 0 < f_min < f_max (finite), got ({f_min}, {f_max})"
        )
    n_p = int(n_poles)
    if n_p < 1:
        return JKDPoleFit(
            weights=np.empty(0, dtype=np.float64),
            poles=np.empty(0, dtype=np.float64),
            omega_v=float(omega_v),
            max_rel_error=float("inf"),
        )

    w_min = 2.0 * math.pi * float(f_min)
    w_max = 2.0 * math.pi * float(f_max)
    w_grid = np.geomspace(w_min, w_max, 96)
    s_grid = -1j * w_grid
    target = np.sqrt(1.0 + s_grid / omega_v) - 1.0
    # Relative weighting so both low and high frequencies fit uniformly
    scale = 1.0 / np.maximum(np.abs(1.0 + target), 1.0)

    # Candidate poles span [1.02*omega_v, 15*max(omega_v, w_max)]
    p_lo = max(1.02 * omega_v, 0.2 * w_min)
    p_hi = max(15.0 * w_max, 25.0 * omega_v)
    n_cand = max(48, 8 * n_p)
    cand_poles = np.geomspace(p_lo, p_hi, n_cand)

    def _solve_nnls(poles: np.ndarray) -> tuple[np.ndarray, float]:
        basis = s_grid[:, None] / (s_grid[:, None] + poles[None, :])
        A_re = basis.real * scale[:, None]
        A_im = basis.imag * scale[:, None]
        b_re = target.real * scale
        b_im = target.imag * scale
        A = np.vstack([A_re, A_im])
        b = np.concatenate([b_re, b_im])
        w_sol, _ = nnls(A, b)
        approx = 1.0 + basis @ w_sol
        exact = 1.0 + target
        err = float(np.max(np.abs(approx - exact) / np.abs(exact)))
        return w_sol, err

    # Direct NNLS on n_p log-spaced poles + greedy refinement if candidate NNLS is tighter
    direct_poles = np.geomspace(p_lo, p_hi, n_p)
    w_dir, err_dir = _solve_nnls(direct_poles)

    w_cand, _ = _solve_nnls(cand_poles)
    nz = np.flatnonzero(w_cand > 1e-12 * max(float(np.max(w_cand)), 1.0))
    if 0 < len(nz) <= n_p:
        sel_poles = cand_poles[nz]
        w_sel, err_sel = _solve_nnls(sel_poles)
    elif len(nz) > n_p:
        # Keep the n_p poles with largest contribution across the band
        basis_nz = s_grid[:, None] / (s_grid[:, None] + cand_poles[nz][None, :])
        contrib = np.max(np.abs(basis_nz * w_cand[nz][None, :]), axis=0)
        top_idx = np.sort(nz[np.argsort(contrib)[-n_p:]])
        sel_poles = cand_poles[top_idx]
        w_sel, err_sel = _solve_nnls(sel_poles)
    else:
        sel_poles, w_sel, err_sel = direct_poles, w_dir, err_dir

    if err_sel <= err_dir:
        poles_out, weights_out, err_out = sel_poles, w_sel, err_sel
    else:
        poles_out, weights_out, err_out = direct_poles, w_dir, err_dir

    keep = weights_out > 0.0
    return JKDPoleFit(
        weights=np.ascontiguousarray(weights_out[keep], dtype=np.float64),
        poles=np.ascontiguousarray(poles_out[keep], dtype=np.float64),
        omega_v=float(omega_v),
        max_rel_error=float(err_out),
    )


def fit_jca_thermal_poles(
    omega_t: float,
    f_min: float,
    f_max: float,
    n_poles: int = 6,
    gamma: float = 1.4,
) -> JCAThermalPoleFit:
    """Fit passive diffusive-memory poles to Champoux-Allard thermal relaxation ``H_th(s)``.

    Approximates ``H_th(s) = 1 / (1 + 2*s / (omega_t * sqrt(1 + s/omega_t)))`` by
    ``sum_k w_k * theta_k / (s + theta_k)`` with strictly positive weights ``w_k > 0``
    and poles ``theta_k > 0`` (including a DC isothermal anchor ``H_th(0) = 1`` so the
    low-frequency isothermal limit stays exact and thermodynamically passive).
    """
    if isinstance(omega_t, (bool, np.bool_)) or not math.isfinite(omega_t) or omega_t <= 0.0:
        raise ValueError(f"omega_t must be positive and finite, got {omega_t!r}")
    if (
        isinstance(f_min, (bool, np.bool_))
        or isinstance(f_max, (bool, np.bool_))
        or not (math.isfinite(f_min) and math.isfinite(f_max))
        or f_min <= 0.0
        or f_max <= f_min
    ):
        raise ValueError(
            f"jkd_f_band must satisfy 0 < f_min < f_max (finite), got ({f_min}, {f_max})"
        )
    if isinstance(gamma, (bool, np.bool_)) or not math.isfinite(gamma) or float(gamma) <= 1.0:
        raise ValueError(f"gamma must be finite and > 1, got {gamma!r}")
    n_p = int(n_poles)
    if n_p < 1:
        return JCAThermalPoleFit(
            weights=np.empty(0, dtype=np.float64),
            poles=np.empty(0, dtype=np.float64),
            omega_t=float(omega_t),
            max_rel_error=float("inf"),
        )

    w_min = 2.0 * math.pi * float(f_min)
    w_max = 2.0 * math.pi * float(f_max)
    w_grid = np.geomspace(w_min, w_max, 96)
    s_grid = -1j * w_grid
    H_exact = 1.0 / (1.0 + (2.0 * s_grid) / (omega_t * np.sqrt(1.0 + s_grid / omega_t)))
    gm1 = max(float(gamma) - 1.0, 1e-6)
    inv_kf_rel = 1.0 + gm1 * H_exact

    # Include DC isothermal anchor s=0 => H(0)=1 with modest weight so sum(w) ~ 1
    s_all = np.concatenate([[0.0j], s_grid])
    H_all = np.concatenate([[1.0 + 0.0j], H_exact])
    wt_sc = np.ones_like(s_all, dtype=np.float64)
    wt_sc[0] = 0.5
    wt_sc[1:] = 1.0 / np.abs(inv_kf_rel)

    p_lo = min(0.4 * omega_t, 0.4 * w_min)
    p_hi = max(25.0 * omega_t, 25.0 * w_max)
    n_cand = max(64, 10 * n_p)
    cand_poles = np.geomspace(p_lo, p_hi, n_cand)

    def _solve_nnls(poles: np.ndarray) -> tuple[np.ndarray, float]:
        basis = poles[None, :] / (s_all[:, None] + poles[None, :])
        A = np.vstack([basis.real * wt_sc[:, None], basis.imag * wt_sc[:, None]])
        b = np.concatenate([H_all.real * wt_sc, H_all.imag * wt_sc])
        w_sol, _ = nnls(A, b)
        H_approx = basis[1:] @ w_sol
        err = float(np.max(np.abs((1.0 + gm1 * H_approx) - inv_kf_rel) / np.abs(inv_kf_rel)))
        return w_sol, err

    direct_poles = np.geomspace(p_lo, p_hi, n_p)
    w_dir, err_dir = _solve_nnls(direct_poles)

    w_cand, _ = _solve_nnls(cand_poles)
    nz = np.flatnonzero(w_cand > 1e-12 * max(float(np.max(w_cand)), 1.0))
    if 0 < len(nz) <= n_p:
        sel_poles = cand_poles[nz]
        w_sel, err_sel = _solve_nnls(sel_poles)
    elif len(nz) > n_p:
        basis_nz = cand_poles[nz][None, :] / (s_grid[:, None] + cand_poles[nz][None, :])
        contrib = np.max(np.abs(basis_nz * w_cand[nz][None, :]), axis=0)
        top_idx = np.sort(nz[np.argsort(contrib)[-n_p:]])
        sel_poles = cand_poles[top_idx]
        w_sel, err_sel = _solve_nnls(sel_poles)
    else:
        sel_poles, w_sel, err_sel = direct_poles, w_dir, err_dir

    if err_sel <= err_dir:
        poles_out, weights_out, err_out = sel_poles, w_sel, err_sel
    else:
        poles_out, weights_out, err_out = direct_poles, w_dir, err_dir

    keep = weights_out > 0.0
    return JCAThermalPoleFit(
        weights=np.ascontiguousarray(weights_out[keep], dtype=np.float64),
        poles=np.ascontiguousarray(poles_out[keep], dtype=np.float64),
        omega_t=float(omega_t),
        max_rel_error=float(err_out),
    )


def _parse_jkd_poles(raw_poles: Any, field: str, name: str) -> int | None:
    if raw_poles is None:
        return None
    if isinstance(raw_poles, (bool, np.bool_)) or not isinstance(raw_poles, (int, np.integer)):
        raise ValueError(f"Poroelastic region '{name}': {field} must be an integer >= 0")
    val = int(raw_poles)
    if val < 0 or val > 16:
        raise ValueError(f"Poroelastic region '{name}': {field} must be in [0, 16]")
    return val


def _parse_jkd_f_band(raw_band: Any, name: str) -> tuple[float, float] | None:
    if raw_band is None:
        return None
    if not isinstance(raw_band, (list, tuple)) or len(raw_band) != 2:
        raise ValueError(
            f"Poroelastic region '{name}': jkd_f_band must be a 2-element list [f_min, f_max]"
        )
    fb0 = _req_float({"f0": raw_band[0]}, "f0", name, positive=True)
    fb1 = _req_float({"f1": raw_band[1]}, "f1", name, positive=True)
    if fb1 <= fb0:
        raise ValueError(
            f"Poroelastic region '{name}': jkd_f_band must satisfy f_min < f_max, got {raw_band!r}"
        )
    return (fb0, fb1)


def _parse_orientation_deg_3d(raw_ori: Any, name: str) -> tuple[list[float], np.ndarray]:
    if isinstance(raw_ori, (str, bytes, Mapping)):
        raise ValueError(
            f"Poroelastic region '{name}': orientation_deg must be a 3-element list [phi1, Phi, phi2]"
        )
    try:
        ori_vals = list(raw_ori)
    except TypeError as exc:
        raise ValueError(
            f"Poroelastic region '{name}': orientation_deg must be a 3-element list [phi1, Phi, phi2]"
        ) from exc
    if len(ori_vals) != 3 or any(isinstance(v, (bool, np.bool_)) for v in ori_vals):
        raise ValueError(
            f"Poroelastic region '{name}': orientation_deg must have 3 finite angles [phi1, Phi, phi2]"
        )
    try:
        ori_floats = [float(v) for v in ori_vals]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConfigError(
            f"Poroelastic region '{name}': orientation_deg must have 3 finite angles [phi1, Phi, phi2]"
        ) from exc
    rot = bunge_zxz_rotation_matrix(*ori_floats)
    return ori_floats, rot


def _normalize_single_poro_dict(
    item: Mapping[str, Any],
    name: str,
    dim: int,
) -> dict[str, Any]:
    """Validate and precompute all Biot-Gassmann / Biot-JKD parameters for one homogeneous poro dict."""
    if item.get("rho") is not None:
        raise ValueError(
            f"Poroelastic region '{name}' uses 'rho_s' (solid grain density) and 'rho_f' "
            "(pore fluid density), not 'rho'"
        )
    phi = _req_float(item, "phi", name, positive=True)
    if not (0.0 < phi < 1.0):
        raise ConfigError(f"Poroelastic region '{name}' porosity phi must be in (0, 1), got {phi}")

    if item.get("alpha") is not None and item.get("tortuosity") is not None:
        raise ValueError(
            f"Poroelastic region '{name}': specify only one of 'alpha' and 'tortuosity'"
        )
    alpha_key = "alpha" if item.get("alpha") is not None else "tortuosity"
    alpha_vec_opt, alpha_aniso = _opt_axis_vec(item, alpha_key, name, dim, min_val=1.0)
    alpha_vec = np.ones(dim, dtype=np.float64) if alpha_vec_opt is None else alpha_vec_opt
    alpha = float(np.min(alpha_vec))

    has_rho_s = item.get("rho_s") is not None
    has_rho_1 = item.get("rho_1") is not None
    if has_rho_s and has_rho_1:
        raise ValueError(f"Poroelastic region '{name}': specify only one of 'rho_s' and 'rho_1'")
    if has_rho_s:
        rho_s = _req_float(item, "rho_s", name, positive=True)
    elif has_rho_1:
        rho_1 = _req_float(item, "rho_1", name, positive=True)
        rho_s = rho_1 / (1.0 - phi)
    else:
        raise ConfigError(
            f"Poroelastic region '{name}' requires solid grain density 'rho_s' "
            "(or bulk skeletal density 'rho_1')"
        )
    rho_f = _req_float(item, "rho_f", name, positive=True)

    # Pore fluid bulk modulus: liquid (Kf / K_f / c_f) OR gas-saturated JCA (gamma, P0, Pr, Lt)
    kf_keys = [k for k in ("Kf", "K_f", "c_f") if item.get(k) is not None]
    gas_keys = [k for k in ("gamma", "P0", "Pr", "Lt") if item.get(k) is not None]
    if len(kf_keys) > 1:
        raise ValueError(
            f"Poroelastic region '{name}': specify at most one of 'Kf' (or 'K_f') and 'c_f'"
        )
    if kf_keys and gas_keys:
        raise ValueError(
            f"Poroelastic region '{name}': cannot combine liquid bulk modulus {kf_keys} "
            f"with gas-saturated JCA thermal keys {gas_keys}"
        )

    is_gas_jca = False
    gamma_g: float | None = None
    P0_g: float | None = None
    Pr_g: float | None = None
    Lt_g: float | None = None
    if kf_keys:
        if kf_keys[0] == "c_f":
            c_f = _req_float(item, "c_f", name, positive=True)
            Kf = rho_f * c_f * c_f
        else:
            Kf = _req_float(item, kf_keys[0], name, positive=True)
    elif gas_keys:
        is_gas_jca = True
        gamma_g = _req_float(item, "gamma", name, positive=True)
        if gamma_g <= 1.0:
            raise ConfigError(
                f"Poroelastic region '{name}': gas heat capacity ratio gamma must be > 1, got {gamma_g}"
            )
        P0_g = _req_float(item, "P0", name, positive=True)
        Pr_g = _req_float(item, "Pr", name, positive=True)
        Lt_g = _opt_float(item, "Lt", name, positive=True)
        # Adiabatic (high-frequency) gas bulk modulus Kf_inf = gamma * P0
        Kf = gamma_g * P0_g
    else:
        raise ValueError(
            f"Poroelastic region '{name}': specify liquid pore fluid via 'Kf'/'K_f'/'c_f' "
            "or gas-saturated JCA via 'gamma', 'P0', 'Pr' (and 'Lt')"
        )

    K_grain = _opt_float(item, "K_grain", name, positive=True)

    # Viscous Darcy drag & optional JKD parameters (scalar or principal-axis vectors!)
    eta_missing = item.get("eta") is None
    eta = 0.0 if eta_missing else _req_float(item, "eta", name, nonneg=True)
    k0_vec, k0_aniso = _opt_axis_vec(item, "k0", name, dim, positive=True)
    Rf_vec_opt, Rf_aniso = _opt_axis_vec(item, "Rf", name, dim, nonneg=True)
    Lv_vec, Lv_aniso = _opt_axis_vec(item, "Lv", name, dim, positive=True)
    m_pore_vec, mp_aniso = _opt_axis_vec(item, "m_pore", name, dim, positive=True)
    static_tort = bool(item.get("static_tortuosity", False))

    if Lv_vec is not None and m_pore_vec is not None:
        raise ValueError(
            f"Poroelastic region '{name}': specify at most one of 'Lv' and 'm_pore', not both"
        )
    if k0_vec is not None and eta <= 0.0:
        raise ConfigError(
            f"Poroelastic region '{name}': specifying permeability 'k0' requires positive fluid "
            "viscosity 'eta' (omit 'k0' for inviscid eta=0)"
        )
    if (Lv_vec is not None or m_pore_vec is not None) and not static_tort:
        if eta <= 0.0:
            raise ConfigError(
                f"Poroelastic region '{name}': JKD viscous length/shape ('Lv'/'m_pore') requires "
                "positive fluid viscosity 'eta' (or set static_tortuosity=True)"
            )
        if k0_vec is None and Rf_vec_opt is None:
            raise ConfigError(
                f"Poroelastic region '{name}': JKD viscous length/shape ('Lv'/'m_pore') requires "
                "permeability 'k0' or flow resistivity 'Rf' (or set static_tortuosity=True)"
            )
    if is_gas_jca and not static_tort and Lt_g is not None and eta <= 0.0:
        raise ConfigError(
            f"Poroelastic region '{name}': gas-saturated JCA thermal relaxation ('Lt') requires "
            "positive fluid viscosity 'eta' (or set static_tortuosity=True)"
        )

    if k0_vec is not None and Rf_vec_opt is not None:
        if eta > 0.0 and not np.allclose(Rf_vec_opt, eta / k0_vec, rtol=1e-3, atol=1e-12):
            raise ValueError(
                f"Poroelastic region '{name}': inconsistent Rf={Rf_vec_opt.tolist()} "
                f"and eta/k0={(eta / k0_vec).tolist()}"
            )
        Rf_vec = (eta / k0_vec) if eta > 0.0 else Rf_vec_opt
    elif k0_vec is not None:
        Rf_vec = eta / k0_vec
    elif Rf_vec_opt is not None:
        Rf_vec = Rf_vec_opt
        k0_vec = (
            np.where(Rf_vec > 0.0, eta / np.where(Rf_vec > 0.0, Rf_vec, 1.0), np.inf)
            if (eta > 0.0 and np.any(Rf_vec > 0.0))
            else None
        )
    else:
        Rf_vec = np.zeros(dim, dtype=np.float64)
    if k0_vec is not None:
        finite_k0 = k0_vec[np.isfinite(k0_vec)]
        k0 = float(np.min(finite_k0)) if finite_k0.size > 0 else None
    else:
        k0 = None
    Rf = float(np.max(Rf_vec))

    Lv = float(np.min(Lv_vec)) if Lv_vec is not None else None
    m_pore = float(np.mean(m_pore_vec)) if m_pore_vec is not None else None
    jconv = str(item.get("johnson_convention", "jkd")).strip().lower()
    if jconv not in _JOHNSON_CONVENTIONS:
        raise ValueError(
            f"Poroelastic region '{name}': johnson_convention must be one of {_JOHNSON_CONVENTIONS}, got {jconv!r}"
        )
    if is_gas_jca and not static_tort and eta > 0.0 and Lt_g is None:
        raise ConfigError(
            f"Poroelastic region '{name}': gas-saturated JCA model requires thermal length 'Lt' "
            "(or set static_tortuosity=True / eta=0)"
        )

    jkd_poles = _parse_jkd_poles(item.get("jkd_poles"), "jkd_poles", name)
    jkd_thermal_poles = _parse_jkd_poles(item.get("jkd_thermal_poles"), "jkd_thermal_poles", name)
    jkd_f_band = _parse_jkd_f_band(item.get("jkd_f_band"), name)

    # Drained frame elasticity: (Kb, Ns) OR (E, nu) OR C
    has_kb_ns = item.get("Kb") is not None or item.get("Ns") is not None
    has_e_nu = item.get("E") is not None or item.get("nu") is not None
    has_c = item.get("C") is not None
    n_frame_specs = int(has_kb_ns) + int(has_e_nu) + int(has_c)
    if n_frame_specs != 1:
        raise ValueError(
            f"Poroelastic region '{name}': specify drained frame elasticity via exactly one of "
            "(Kb, Ns), (E, nu), or anisotropic C"
        )

    out: dict[str, Any] = {}
    if has_kb_ns:
        Kb = _req_float(item, "Kb", name, positive=True)
        Ns = _req_float(item, "Ns", name, positive=True)
        lam_b = Kb - (2.0 / 3.0) * Ns
        if lam_b + 2.0 * Ns <= 0.0:
            raise ConfigError(f"Poroelastic region '{name}': drained P-modulus must be positive")
        E_dr = 9.0 * Kb * Ns / (3.0 * Kb + Ns)
        nu_dr = (3.0 * Kb - 2.0 * Ns) / (2.0 * (3.0 * Kb + Ns))
        if dim == 3:
            C_mat = lame_voigt_3d(lam_b, Ns)
            validate_tensor_3d(C_mat, f"Poroelastic region '{name}' drained C", positive=True)
            out.update(z_mirror_symmetric=True, x_mirror_symmetric=True)
        else:
            C_mat = np.array(
                [[lam_b + 2.0 * Ns, lam_b, 0.0], [lam_b, lam_b + 2.0 * Ns, 0.0], [0.0, 0.0, Ns]],
                dtype=np.float64,
            )
        if not np.isfinite(C_mat).all():
            raise ConfigError(
                f"Poroelastic region '{name}': drained elastic moduli overflowed for Kb={Kb:g}, Ns={Ns:g}"
            )
        P_dr_max = lam_b + 2.0 * Ns
        mu_dr_min = Ns
        out.update(
            Kb=Kb,
            Ns=Ns,
            E=E_dr,
            nu=nu_dr,
            lmbda=lam_b,
            mu=Ns,
            C_mat=C_mat,
            frame_isotropic=True,
        )
    elif has_e_nu:
        E_dr = _req_float(item, "E", name, positive=True)
        nu_dr = _req_float(item, "nu", name)
        if not (-1.0 < nu_dr < 0.5):
            raise ConfigError(f"Poroelastic region '{name}': nu must lie in (-1, 0.5), got {nu_dr}")
        Ns = E_dr / (2.0 * (1.0 + nu_dr))
        lam_b = E_dr * nu_dr / ((1.0 + nu_dr) * (1.0 - 2.0 * nu_dr))
        Kb = E_dr / (3.0 * (1.0 - 2.0 * nu_dr))
        if dim == 3:
            C_mat = isotropic_voigt_3d(E_dr, nu_dr)
            validate_tensor_3d(C_mat, f"Poroelastic region '{name}' drained C", positive=True)
            out.update(z_mirror_symmetric=True, x_mirror_symmetric=True)
        else:
            C_mat = np.array(
                [[lam_b + 2.0 * Ns, lam_b, 0.0], [lam_b, lam_b + 2.0 * Ns, 0.0], [0.0, 0.0, Ns]],
                dtype=np.float64,
            )
        if not np.isfinite(C_mat).all():
            raise ConfigError(
                f"Poroelastic region '{name}': drained elastic moduli overflowed for E={E_dr:g}, nu={nu_dr:g}"
            )
        P_dr_max = lam_b + 2.0 * Ns
        mu_dr_min = Ns
        out.update(
            Kb=Kb,
            Ns=Ns,
            E=E_dr,
            nu=nu_dr,
            lmbda=lam_b,
            mu=Ns,
            C_mat=C_mat,
            frame_isotropic=True,
        )
    else:
        if dim == 3:
            C_mat = validate_tensor_3d(
                item["C"], f"Poroelastic region '{name}' drained C", positive=True
            )
            has_ply = item.get("ply_angle_deg") is not None
            has_ori = item.get("orientation_deg") is not None
            if has_ply and has_ori:
                raise ValueError(
                    f"Poroelastic region '{name}': specify at most one of 'ply_angle_deg' and 'orientation_deg'"
                )
            rot: np.ndarray | None = None
            if has_ply:
                rot = rotation_matrix_y(_req_float(item, "ply_angle_deg", name))
                out["ply_angle_deg"] = float(item["ply_angle_deg"])
            elif has_ori:
                ori_floats, rot = _parse_orientation_deg_3d(item["orientation_deg"], name)
                out["orientation_deg"] = ori_floats
            C_local = C_mat
            if rot is not None:
                out["C_local_mat"] = C_local
                out["orientation_R"] = rot
                C_mat = rotate_voigt_3d(C_local, rot)
            # Voigt isotropic bulk invariant (SO(3)-invariant)
            Kb = float(
                (
                    C_local[0, 0]
                    + C_local[1, 1]
                    + C_local[2, 2]
                    + 2.0 * (C_local[0, 1] + C_local[0, 2] + C_local[1, 2])
                )
                / 9.0
            )
            Ns = float(
                (
                    (C_local[0, 0] + C_local[1, 1] + C_local[2, 2])
                    - (C_local[0, 1] + C_local[0, 2] + C_local[1, 2])
                    + 3.0 * (C_local[3, 3] + C_local[4, 4] + C_local[5, 5])
                )
                / 15.0
            )
            c_m_min, c_m_max = mandel_speed_bounds_3d(C_local, 1.0)
            c_ch_min, c_ch_max = christoffel_speed_bounds_3d(C_local, 1.0)
            P_dr_max = float(c_ch_max * c_ch_max)
            P_dr_min = float(min(C_local[0, 0], C_local[1, 1], C_local[2, 2]))
            mu_dr_min = float(c_ch_min * c_ch_min)
            out.update(
                C=matrix_to_voigt21(C_mat).tolist(),
                C_mat=C_mat,
                Kb=Kb,
                Ns=Ns,
                frame_isotropic=False,
                z_mirror_symmetric=has_z_mirror_symmetry(C_mat),
                x_mirror_symmetric=has_x_mirror_symmetry(C_mat),
                _mandel_max_mod=float(c_m_max * c_m_max),
                _mandel_min_mod=float(c_m_min * c_m_min),
            )
        else:
            C_voigt = _parse_voigt_2d(item["C"], f"Poroelastic region '{name}' drained C")
            C_mat = validate_tensor(C_voigt, f"Poroelastic region '{name}' drained C")
            scale = np.diag([1.0, 1.0, math.sqrt(2.0)])
            eig = np.linalg.eigvalsh(scale @ C_mat @ scale)
            if eig[-1] <= 0.0 or eig[0] <= 1e-12 * eig[-1]:
                raise ValueError(
                    f"Poroelastic region '{name}' C must be positive definite (min_eig={eig[0]:.3e})"
                )
            # SO(2)-invariant 2D plane-strain bulk & shear invariants (exact for isotropic,
            # invariant under all in-plane rotations including 90 deg, and trace-consistent with
            # _compute_alpha_B_voigt).
            c11, c12, c22, c66 = (
                float(C_mat[0, 0]),
                float(C_mat[0, 1]),
                float(C_mat[1, 1]),
                float(C_mat[2, 2]),
            )
            i_vol = c11 + c22 + 2.0 * c12
            i_dev = 0.5 * (c11 + c22 - 2.0 * c12) + 2.0 * c66
            Ns = float(0.25 * i_dev)
            Kb = float(0.25 * i_vol - (1.0 / 12.0) * i_dev)
            if Kb <= 0.0:
                raise ConfigError(
                    f"Poroelastic region '{name}': 2D drained stiffness tensor implies non-positive "
                    f"3D bulk modulus Kb={Kb:g} (check C12/C66 compatibility)"
                )
            P_dr_max = float(eig[-1])
            P_dr_min = float(min(c11, c22))
            mu_dr_min = float(0.5 * eig[0])
            out.update(C=C_voigt, C_mat=C_mat, Kb=Kb, Ns=Ns, frame_isotropic=False)

    if dim == 2 and (
        item.get("ply_angle_deg") is not None or item.get("orientation_deg") is not None
    ):
        raise ValueError(
            f"Poroelastic region '{name}': 'ply_angle_deg'/'orientation_deg' are 3D-only; "
            "use 'pore_angle_deg' for 2D pore rotation or supply a pre-rotated 2D tensor C"
        )

    # Pore & 3D isotropic-frame orientation matrix (resolved before Cv so Cv rotates consistently)
    pore_R = np.eye(dim, dtype=np.float64)
    has_pore_ang = item.get("pore_angle_deg") is not None
    if dim == 3:
        if "orientation_R" in out:
            if has_pore_ang:
                raise ValueError(
                    f"Poroelastic region '{name}': specify either 'ply_angle_deg'/'orientation_deg' "
                    "or 'pore_angle_deg', not both"
                )
            pore_R = np.asarray(out["orientation_R"], dtype=np.float64)
        else:
            has_ply_iso = item.get("ply_angle_deg") is not None
            has_ori_iso = item.get("orientation_deg") is not None
            if sum((has_ply_iso, has_ori_iso, has_pore_ang)) > 1:
                raise ValueError(
                    f"Poroelastic region '{name}': specify at most one orientation angle field"
                )
            if has_ply_iso:
                pore_R = rotation_matrix_y(_req_float(item, "ply_angle_deg", name))
                out["ply_angle_deg"] = float(item["ply_angle_deg"])
                out["orientation_R"] = pore_R
            elif has_ori_iso:
                ori_floats, pore_R = _parse_orientation_deg_3d(item["orientation_deg"], name)
                out["orientation_deg"] = ori_floats
                out["orientation_R"] = pore_R
            elif has_pore_ang:
                pore_R = rotation_matrix_y(_req_float(item, "pore_angle_deg", name))
                out["pore_angle_deg"] = float(item["pore_angle_deg"])
    elif has_pore_ang:
        pore_R = _rotation_matrix_2d(_req_float(item, "pore_angle_deg", name))
        out["pore_angle_deg"] = float(item["pore_angle_deg"])

    # Optional Kelvin-Voigt viscoelastic frame damping Cv
    if item.get("Cv") is not None:
        if dim == 3:
            Cv_mat = validate_tensor_3d(
                item["Cv"], f"Poroelastic region '{name}' Cv", positive=False
            )
            rot_r = out.get("orientation_R")
            if rot_r is not None:
                out["Cv_local_mat"] = Cv_mat
                Cv_mat = rotate_voigt_3d(Cv_mat, rot_r)
            out["Cv"] = matrix_to_voigt21(Cv_mat).tolist()
            out["Cv_mat"] = Cv_mat
            out["z_mirror_symmetric"] = bool(
                out.get("z_mirror_symmetric", True) and has_z_mirror_symmetry(Cv_mat)
            )
            out["x_mirror_symmetric"] = bool(
                out.get("x_mirror_symmetric", True) and has_x_mirror_symmetry(Cv_mat)
            )
        else:
            Cv_voigt = _parse_voigt_2d(item["Cv"], f"Poroelastic region '{name}' Cv")
            Cv_mat = validate_tensor(Cv_voigt, f"Poroelastic region '{name}' Cv", positive=False)
            out["Cv"] = Cv_voigt
            out["Cv_mat"] = Cv_mat
        out["has_frame_visco"] = bool(np.any(Cv_mat != 0.0))
    else:
        out["Cv_mat"] = None
        out["has_frame_visco"] = False

    # Biot-Gassmann coupling (alpha_B, M) & optional anisotropic Biot-Willis tensor
    if K_grain is not None:
        if Kb >= K_grain:
            raise ConfigError(
                f"Poroelastic region '{name}': drained bulk modulus Kb={Kb:g} must be strictly "
                f"less than grain bulk modulus K_grain={K_grain:g}"
            )
        alpha_B = 1.0 - Kb / K_grain
        if alpha_B < phi - 1e-12:
            raise ConfigError(
                f"Poroelastic region '{name}': Biot-Willis coefficient alpha_B={alpha_B:g} "
                f"(1 - Kb/K_grain) is less than porosity phi={phi:g}, violating the Voigt bound "
                f"Kb <= (1 - phi) * K_grain ({(1.0 - phi) * K_grain:g})"
            )
        denom = 1.0 - phi - Kb / K_grain + phi * K_grain / Kf
        if denom <= 0.0 or not math.isfinite(denom):
            raise ConfigError(
                f"Poroelastic region '{name}': invalid Biot-Gassmann denominator {denom:g}"
            )
        M = K_grain / denom
    else:
        alpha_B = 1.0
        M = Kf / phi

    aniso_bw = bool(item.get("anisotropic_biot_willis", False))
    alpha_B_voigt, has_aniso_alpha_B = _compute_alpha_B_voigt(
        out["C_mat"], K_grain, alpha_B, dim, aniso_bw
    )

    rho_bulk = (1.0 - phi) * rho_s + phi * rho_f
    m_biot_vec = alpha_vec * rho_f / phi
    m_biot = float(np.min(m_biot_vec))
    rho_hat = (1.0 - phi) * rho_s + phi * rho_f * (1.0 - 1.0 / alpha)
    inv_wv_vec = np.array(
        [
            _compute_inv_omega_v(
                phi=phi,
                alpha=float(alpha_vec[a]),
                rho_f=rho_f,
                eta=eta,
                k0=float(k0_vec[a]) if k0_vec is not None else None,
                Rf=float(Rf_vec[a]),
                Lv=float(Lv_vec[a]) if Lv_vec is not None else None,
                m_pore=float(m_pore_vec[a]) if m_pore_vec is not None else None,
                johnson_convention=jconv,
                static_tortuosity=static_tort,
            )
            for a in range(dim)
        ],
        dtype=np.float64,
    )
    inv_wv = float(np.max(inv_wv_vec))
    if jkd_poles is None:
        jkd_poles = 6 if inv_wv > 0.0 else 0
    if jkd_poles == 0:
        inv_wv_vec[:] = 0.0
        inv_wv = 0.0

    # Gas-saturated Champoux-Allard thermal relaxation parameters
    if is_gas_jca and not static_tort and eta > 0.0 and Lt_g is not None and Pr_g is not None:
        inv_wt = (Lt_g * Lt_g * rho_f * Pr_g) / (16.0 * eta)
    else:
        inv_wt = 0.0
    if jkd_thermal_poles is None:
        jkd_thermal_poles = 6 if inv_wt > 0.0 else 0
    if jkd_thermal_poles == 0 or inv_wt <= 0.0:
        inv_wt = 0.0
        c_th = 0.0
    else:
        assert gamma_g is not None and P0_g is not None
        c_th = phi * (gamma_g - 1.0) / (gamma_g * P0_g)

    has_aniso_pores = bool(
        alpha_aniso
        or k0_aniso
        or Rf_aniso
        or Lv_aniso
        or mp_aniso
        or _vec_is_anisotropic(alpha_vec)
        or _vec_is_anisotropic(Rf_vec)
        or _vec_is_anisotropic(inv_wv_vec)
    )
    if dim == 3 and has_aniso_pores:
        for vec_p in (alpha_vec, Rf_vec, inv_wv_vec):
            scale_p = float(np.max(np.abs(vec_p)))
            if scale_p <= 0.0:
                continue
            T_p = pore_R @ np.diag(vec_p) @ pore_R.T
            tol_p = 1e-11 * scale_p
            if abs(float(T_p[0, 1])) > tol_p or abs(float(T_p[0, 2])) > tol_p:
                out["x_mirror_symmetric"] = False
            if abs(float(T_p[0, 2])) > tol_p or abs(float(T_p[1, 2])) > tol_p:
                out["z_mirror_symmetric"] = False

    P_dr_lo = P_dr_max if out.get("frame_isotropic", True) else P_dr_min
    c_fast, c_slow_fast, _ = _biot_inviscid_bulk_speeds(
        P_dr=P_dr_max,
        mu_dr=mu_dr_min,
        M=M,
        alpha_B=alpha_B,
        phi=phi,
        alpha=float(np.min(alpha_vec)),
        rho_s=rho_s,
        rho_f=rho_f,
    )
    # Slowest bulk speeds across principal pore axes (max alpha gives max rho_hat -> min c_shear
    # and max m_biot -> min c_slow) and isothermal gas limit when gas JCA is active.
    if is_gas_jca and gamma_g is not None and P0_g is not None:
        Kf_iso = P0_g
        if K_grain is not None:
            denom_iso = 1.0 - phi - Kb / K_grain + phi * K_grain / Kf_iso
            M_lo = K_grain / denom_iso if (denom_iso > 0.0 and math.isfinite(denom_iso)) else M
        else:
            M_lo = Kf_iso / phi
    else:
        M_lo = M
    _, c_slow, c_shear = _biot_inviscid_bulk_speeds(
        P_dr=P_dr_lo,
        mu_dr=mu_dr_min,
        M=M_lo,
        alpha_B=alpha_B,
        phi=phi,
        alpha=float(np.max(alpha_vec)),
        rho_s=rho_s,
        rho_f=rho_f,
    )
    if not all(
        math.isfinite(v) and v > 0.0 for v in (c_fast, c_slow, c_slow_fast, c_shear, M, m_biot)
    ):
        raise ConfigError(
            f"Poroelastic region '{name}': derived Biot moduli or bulk wave speeds overflowed/underflowed"
        )

    out.update(
        phi=phi,
        alpha=alpha,
        alpha_vec=alpha_vec,
        rho_s=rho_s,
        rho_f=rho_f,
        rho=rho_bulk,
        Kf=Kf,
        is_gas_jca=is_gas_jca,
        gamma=gamma_g,
        P0=P0_g,
        Pr=Pr_g,
        Lt=Lt_g,
        c_th=float(c_th),
        inv_omega_t=float(inv_wt),
        jkd_thermal_poles=int(jkd_thermal_poles),
        K_grain=K_grain,
        eta=eta,
        k0=k0,
        k0_vec=k0_vec,
        Rf=Rf,
        Rf_vec=Rf_vec,
        Lv=Lv,
        Lv_vec=Lv_vec,
        m_pore=m_pore,
        m_pore_vec=m_pore_vec,
        johnson_convention=jconv,
        static_tortuosity=static_tort,
        inv_omega_v=inv_wv,
        inv_omega_v_vec=inv_wv_vec,
        jkd_poles=int(jkd_poles),
        jkd_f_band=jkd_f_band,
        pore_R=pore_R,
        has_anisotropic_pores=has_aniso_pores,
        anisotropic_biot_willis=aniso_bw,
        alpha_B_voigt=alpha_B_voigt,
        has_aniso_alpha_B=has_aniso_alpha_B,
        alpha_B=float(alpha_B),
        M=float(M),
        m_biot=float(m_biot),
        m_biot_vec=m_biot_vec,
        rho_hat=float(rho_hat),
        c_fast=c_fast,
        c_slow=min(c_slow, c_slow_fast),
        c_L=c_fast,
        c_T=c_shear,
        c_physical_min=min(c_shear, c_slow, c_slow_fast),
    )
    return out


def _graded_weight(s: np.ndarray, transition: str) -> np.ndarray:
    """Evaluate PoroSCM-compatible transition weight ``w(s) in [0, 1]``."""
    s_c = np.clip(np.asarray(s, dtype=np.float64), 0.0, 1.0)
    if transition == "smooth":
        return np.asarray(0.5 * (1.0 + np.tanh(4.0 * (s_c - 0.5))), dtype=np.float64)
    if transition == "sharp":
        return np.asarray(0.5 * (1.0 + np.tanh(12.0 * (s_c - 0.5))), dtype=np.float64)
    if transition == "linear":
        return s_c
    raise ValueError(f"Unknown graded transition {transition!r}; choose from {_GRADED_TRANSITIONS}")


def eval_graded_poro_at_s(region: Mapping[str, Any], s: float) -> dict[str, Any]:
    """Evaluate a graded poroelastic region at normalized depth ``s in [0, 1]`` (0=top, 1=bot)."""
    g = region["graded_spec"]
    top = g["top"]
    bot = g["bottom"]
    w = float(_graded_weight(np.array([s], dtype=np.float64), g["transition"])[0])
    log_mod = bool(g["log_moduli"])
    log_perm = bool(g["log_permeability"])
    dim = int(g["dim"])

    phi_j = top["phi"] + (bot["phi"] - top["phi"]) * w
    bv_top = 1.0 - top["phi"]
    bv_bot = 1.0 - bot["phi"]

    if top["frame_isotropic"] and bot["frame_isotropic"]:
        if log_mod:
            if abs(bv_top - bv_bot) > 1e-12:
                bv_j = 1.0 - phi_j
                frac = float(np.clip((bv_j - bv_bot) / (bv_top - bv_bot), 0.0, 1.0))
            else:
                frac = 1.0 - w
            Ns_j = bot["Ns"] * ((top["Ns"] / bot["Ns"]) ** frac)
            Kb_j = bot["Kb"] * ((top["Kb"] / bot["Kb"]) ** frac)
        else:
            Ns_j = top["Ns"] + (bot["Ns"] - top["Ns"]) * w
            Kb_j = top["Kb"] + (bot["Kb"] - top["Kb"]) * w
        lam_j = Kb_j - (2.0 / 3.0) * Ns_j
        if dim == 3:
            C_mat = lame_voigt_3d(lam_j, Ns_j)
        else:
            C_mat = np.array(
                [
                    [lam_j + 2.0 * Ns_j, lam_j, 0.0],
                    [lam_j, lam_j + 2.0 * Ns_j, 0.0],
                    [0.0, 0.0, Ns_j],
                ],
                dtype=np.float64,
            )
    else:
        C_mat = (1.0 - w) * np.asarray(top["C_mat"], dtype=np.float64) + w * np.asarray(
            bot["C_mat"], dtype=np.float64
        )
        Kb_j = top["Kb"] + (bot["Kb"] - top["Kb"]) * w
        Ns_j = top["Ns"] + (bot["Ns"] - top["Ns"]) * w

    Cv_top = top.get("Cv_mat")
    Cv_bot = bot.get("Cv_mat")
    if Cv_top is not None or Cv_bot is not None:
        z = np.zeros_like(C_mat)
        Cv_mat: np.ndarray | None = (1.0 - w) * (
            np.asarray(Cv_top, dtype=np.float64) if Cv_top is not None else z
        ) + w * (np.asarray(Cv_bot, dtype=np.float64) if Cv_bot is not None else z)
    else:
        Cv_mat = None

    def _interp_opt(a: float | None, b: float | None, use_log: bool) -> float | None:
        if a is None or b is None:
            return None
        if use_log and a > 0.0 and b > 0.0:
            return float(math.exp(math.log(a) + (math.log(b) - math.log(a)) * w))
        return float(a + (b - a) * w)

    alpha_j = top["alpha"] + (bot["alpha"] - top["alpha"]) * w
    rho_s_j = top["rho_s"] + (bot["rho_s"] - top["rho_s"]) * w
    rho_f_j = top["rho_f"] + (bot["rho_f"] - top["rho_f"]) * w
    Kf_j = top["Kf"] + (bot["Kf"] - top["Kf"]) * w
    Kg_j = _interp_opt(top["K_grain"], bot["K_grain"], False)
    eta_j = top["eta"] + (bot["eta"] - top["eta"]) * w
    k0_j = _interp_opt(top["k0"], bot["k0"], log_perm)
    m_pore_j = _interp_opt(top["m_pore"], bot["m_pore"], False)
    Lv_j = _interp_opt(top["Lv"], bot["Lv"], log_perm)
    if k0_j is not None and eta_j > 0.0:
        Rf_j = eta_j / k0_j
    else:
        Rf_j = _interp_opt(top["Rf"], bot["Rf"], log_perm) or 0.0

    if Kg_j is not None:
        alpha_B_j = 1.0 - Kb_j / Kg_j
        denom_j = 1.0 - phi_j - Kb_j / Kg_j + phi_j * Kg_j / Kf_j
        M_j = Kg_j / denom_j if (denom_j > 0.0 and math.isfinite(denom_j)) else float("nan")
    else:
        alpha_B_j = 1.0
        M_j = Kf_j / phi_j

    rho_bulk_j = (1.0 - phi_j) * rho_s_j + phi_j * rho_f_j
    m_biot_j = alpha_j * rho_f_j / phi_j
    rho_hat_j = (1.0 - phi_j) * rho_s_j + phi_j * rho_f_j * (1.0 - 1.0 / alpha_j)
    inv_wv_j = _compute_inv_omega_v(
        phi=phi_j,
        alpha=alpha_j,
        rho_f=rho_f_j,
        eta=eta_j,
        k0=k0_j,
        Rf=Rf_j,
        Lv=Lv_j,
        m_pore=m_pore_j,
        johnson_convention=top["johnson_convention"],
        static_tortuosity=top["static_tortuosity"] and bot["static_tortuosity"],
    )
    if int(g["jkd_poles"]) == 0:
        inv_wv_j = 0.0

    return {
        "phi": phi_j,
        "alpha": alpha_j,
        "rho_s": rho_s_j,
        "rho_f": rho_f_j,
        "rho": rho_bulk_j,
        "Kf": Kf_j,
        "K_grain": Kg_j,
        "Kb": Kb_j,
        "Ns": Ns_j,
        "C_mat": C_mat,
        "Cv_mat": Cv_mat,
        "alpha_B": float(alpha_B_j),
        "M": float(M_j),
        "m_biot": float(m_biot_j),
        "rho_hat": float(rho_hat_j),
        "Rf": float(Rf_j),
        "eta": float(eta_j),
        "k0": k0_j,
        "Lv": Lv_j,
        "m_pore": m_pore_j,
        "inv_omega_v": float(inv_wv_j),
        "c_th": 0.0,
        "inv_omega_t": 0.0,
    }


def eval_poro_params_at_coords(
    region: Mapping[str, Any],
    coords: np.ndarray,
) -> dict[str, np.ndarray]:
    """Evaluate Biot parameters at ``coords`` of shape ``(..., dim)`` (homogeneous or graded).

    Returns arrays of shape ``coords.shape[:-1]`` for scalar parameters and
    ``(*coords.shape[:-1], nv, nv)`` for ``C_mat`` (and optional ``Cv_mat``).
    """
    lead = coords.shape[:-1]
    n_pts = int(np.prod(lead)) if lead else 1
    dim = coords.shape[-1]
    if not region.get("is_graded", False):
        C0 = np.asarray(region["C_mat"], dtype=np.float64)
        Cv0 = region.get("Cv_mat")
        m_vec = np.asarray(
            region.get("m_biot_vec", np.full(dim, float(region["m_biot"]))), dtype=np.float64
        )
        rf_vec = np.asarray(
            region.get("Rf_vec", np.full(dim, float(region["Rf"]))), dtype=np.float64
        )
        iwv_vec = np.asarray(
            region.get("inv_omega_v_vec", np.full(dim, float(region["inv_omega_v"]))),
            dtype=np.float64,
        )
        pore_R = np.asarray(region.get("pore_R", np.eye(dim)), dtype=np.float64)
        ab_v = np.asarray(
            region.get(
                "alpha_B_voigt",
                float(region["alpha_B"])
                * (
                    np.array([1.0, 1.0, 0.0])
                    if dim == 2
                    else np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
                ),
            ),
            dtype=np.float64,
        )
        out: dict[str, np.ndarray] = {
            "rho": np.full(lead, float(region["rho"]), dtype=np.float64),
            "rho_f": np.full(lead, float(region["rho_f"]), dtype=np.float64),
            "m_biot": np.full(lead, float(region["m_biot"]), dtype=np.float64),
            "m_biot_vec": np.broadcast_to(m_vec, (*lead, dim)).copy(),
            "rho_hat": np.full(lead, float(region["rho_hat"]), dtype=np.float64),
            "alpha_B": np.full(lead, float(region["alpha_B"]), dtype=np.float64),
            "alpha_B_voigt": np.broadcast_to(ab_v, (*lead, ab_v.shape[0])).copy(),
            "M": np.full(lead, float(region["M"]), dtype=np.float64),
            "Rf": np.full(lead, float(region["Rf"]), dtype=np.float64),
            "Rf_vec": np.broadcast_to(rf_vec, (*lead, dim)).copy(),
            "inv_omega_v": np.full(lead, float(region["inv_omega_v"]), dtype=np.float64),
            "inv_omega_v_vec": np.broadcast_to(iwv_vec, (*lead, dim)).copy(),
            "pore_R": np.broadcast_to(pore_R, (*lead, dim, dim)).copy(),
            "c_th": np.full(lead, float(region.get("c_th", 0.0)), dtype=np.float64),
            "inv_omega_t": np.full(lead, float(region.get("inv_omega_t", 0.0)), dtype=np.float64),
            "C_mat": np.broadcast_to(C0, (*lead, *C0.shape)).copy(),
        }
        if Cv0 is not None:
            Cv_a = np.asarray(Cv0, dtype=np.float64)
            out["Cv_mat"] = np.broadcast_to(Cv_a, (*lead, *Cv_a.shape)).copy()
        return out

    g = region["graded_spec"]
    axis = int(g["axis_idx"])
    c_bot = float(g["coord_bot"])
    c_top = float(g["coord_top"])
    span = max(c_top - c_bot, 1e-30)
    flat_coords = coords.reshape(n_pts, coords.shape[-1])
    # s = 0 at top (c_top), s = 1 at bottom (c_bot) matching PoroSCM
    s_vals = np.clip((c_top - flat_coords[:, axis]) / span, 0.0, 1.0)

    # Evaluate cleanly (vectorize unique values when many points share the same y!)
    u_s, inv_idx = np.unique(np.round(s_vals, 12), return_inverse=True)
    n_u = len(u_s)
    nv = np.asarray(region["C_mat"]).shape[0]
    rho_u = np.empty(n_u, dtype=np.float64)
    rho_f_u = np.empty(n_u, dtype=np.float64)
    m_u = np.empty(n_u, dtype=np.float64)
    rh_u = np.empty(n_u, dtype=np.float64)
    ab_u = np.empty(n_u, dtype=np.float64)
    M_u = np.empty(n_u, dtype=np.float64)
    Rf_u = np.empty(n_u, dtype=np.float64)
    iwv_u = np.empty(n_u, dtype=np.float64)
    C_u = np.empty((n_u, nv, nv), dtype=np.float64)
    has_cv = bool(region.get("has_frame_visco", False))
    Cv_u = np.zeros((n_u, nv, nv), dtype=np.float64) if has_cv else None

    for i, sv in enumerate(u_s):
        ev = eval_graded_poro_at_s(region, float(sv))
        rho_u[i] = ev["rho"]
        rho_f_u[i] = ev["rho_f"]
        m_u[i] = ev["m_biot"]
        rh_u[i] = ev["rho_hat"]
        ab_u[i] = ev["alpha_B"]
        M_u[i] = ev["M"]
        Rf_u[i] = ev["Rf"]
        iwv_u[i] = ev["inv_omega_v"]
        C_u[i] = ev["C_mat"]
        if Cv_u is not None and ev["Cv_mat"] is not None:
            Cv_u[i] = ev["Cv_mat"]

    eye_v = (
        np.array([1.0, 1.0, 0.0], dtype=np.float64)
        if dim == 2
        else np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    )
    m_arr = m_u[inv_idx].reshape(lead)
    rf_arr = Rf_u[inv_idx].reshape(lead)
    iwv_arr = iwv_u[inv_idx].reshape(lead)
    ab_arr = ab_u[inv_idx].reshape(lead)
    out_g: dict[str, np.ndarray] = {
        "rho": rho_u[inv_idx].reshape(lead),
        "rho_f": rho_f_u[inv_idx].reshape(lead),
        "m_biot": m_arr,
        "m_biot_vec": np.repeat(m_arr[..., None], dim, axis=-1),
        "rho_hat": rh_u[inv_idx].reshape(lead),
        "alpha_B": ab_arr,
        "alpha_B_voigt": ab_arr[..., None] * eye_v,
        "M": M_u[inv_idx].reshape(lead),
        "Rf": rf_arr,
        "Rf_vec": np.repeat(rf_arr[..., None], dim, axis=-1),
        "inv_omega_v": iwv_arr,
        "inv_omega_v_vec": np.repeat(iwv_arr[..., None], dim, axis=-1),
        "pore_R": np.broadcast_to(np.eye(dim, dtype=np.float64), (*lead, dim, dim)).copy(),
        "c_th": np.zeros(lead, dtype=np.float64),
        "inv_omega_t": np.zeros(lead, dtype=np.float64),
        "C_mat": C_u[inv_idx].reshape((*lead, nv, nv)),
    }
    if Cv_u is not None:
        out_g["Cv_mat"] = Cv_u[inv_idx].reshape((*lead, nv, nv))
    return out_g


def normalize_poroelastic_region(
    item: Mapping[str, Any],
    name: str,
    *,
    y_bot: float,
    h: float,
    dim: int,
) -> dict[str, Any]:
    """Validate and normalize a ``material_model: poroelastic`` region (homogeneous or graded)."""
    if item.get("rho") is not None:
        raise ValueError(
            f"Poroelastic region '{name}' uses 'rho_s' (solid grain density) and 'rho_f' "
            "(pore fluid density), not 'rho'"
        )
    if item.get("graded") is not None:
        g_raw = item["graded"]
        if not isinstance(g_raw, Mapping):
            raise ValueError(f"Poroelastic region '{name}': 'graded' must be a mapping")
        allowed_g = frozenset(
            {
                "top",
                "bottom",
                "transition",
                "log_moduli",
                "log_permeability",
                "axis",
                "coord_bot",
                "coord_top",
                "jkd_poles",
                "jkd_f_band",
            }
        )
        unknown_g = set(g_raw) - allowed_g
        if unknown_g:
            raise ValueError(
                f"Poroelastic region '{name}': unknown graded field(s) {sorted(unknown_g)}"
            )
        # Reject conflicting direct poro keys alongside 'graded'
        direct_conflicts = (set(item) & PORO_MODEL_FIELDS) - {
            "graded",
            "jkd_poles",
            "jkd_f_band",
        }
        if direct_conflicts:
            raise ValueError(
                f"Poroelastic region '{name}': specify properties inside graded.top/graded.bottom, "
                f"not at region level ({sorted(direct_conflicts)})"
            )
        if not isinstance(g_raw.get("top"), Mapping) or not isinstance(
            g_raw.get("bottom"), Mapping
        ):
            raise ValueError(
                f"Poroelastic region '{name}': 'graded' requires 'top' and 'bottom' material mappings"
            )
        transition = str(g_raw.get("transition", "smooth")).strip().lower()
        if transition not in _GRADED_TRANSITIONS:
            raise ValueError(
                f"Poroelastic region '{name}': graded.transition must be one of {_GRADED_TRANSITIONS}"
            )
        log_mod = bool(g_raw.get("log_moduli", True))
        log_perm = bool(g_raw.get("log_permeability", True))
        axis_str = str(g_raw.get("axis", "y")).strip().lower()
        axis_map = {"x": 0, "y": 1, "z": 2}
        if axis_str not in axis_map or axis_map[axis_str] >= dim:
            raise ValueError(
                f"Poroelastic region '{name}': graded.axis={axis_str!r} invalid for dim={dim}"
            )
        axis_idx = axis_map[axis_str]
        has_cbot = g_raw.get("coord_bot") is not None
        has_ctop = g_raw.get("coord_top") is not None
        if h <= 0.0 and not (has_cbot and has_ctop):
            raise ConfigError(
                f"Poroelastic region '{name}': graded material on an unstructured mesh requires "
                "explicit 'coord_bot' and 'coord_top' with coord_top > coord_bot"
            )
        c_bot = _req_float(g_raw, "coord_bot", f"{name}.graded") if has_cbot else float(y_bot)
        c_top = _req_float(g_raw, "coord_top", f"{name}.graded") if has_ctop else float(y_bot + h)
        if not (math.isfinite(c_bot) and math.isfinite(c_top)) or c_top <= c_bot:
            raise ConfigError(
                f"Poroelastic region '{name}': graded coord_top ({c_top}) must exceed coord_bot ({c_bot})"
            )

        top_norm = _normalize_single_poro_dict(g_raw["top"], f"{name}.graded.top", dim)
        bot_norm = _normalize_single_poro_dict(g_raw["bottom"], f"{name}.graded.bottom", dim)
        if (top_norm["K_grain"] is None) != (bot_norm["K_grain"] is None):
            raise ConfigError(
                f"Poroelastic region '{name}': graded.top and graded.bottom must either both "
                "specify 'K_grain' or both omit it"
            )
        if (top_norm["Lv"] is None) != (bot_norm["Lv"] is None) or (top_norm["m_pore"] is None) != (
            bot_norm["m_pore"] is None
        ):
            raise ConfigError(
                f"Poroelastic region '{name}': graded.top and graded.bottom must use the same "
                "JKD parameterization (both 'Lv', both 'm_pore', or neither)"
            )
        if (
            top_norm["m_pore"] is not None
            and bot_norm["m_pore"] is not None
            and top_norm["johnson_convention"] != bot_norm["johnson_convention"]
        ):
            raise ConfigError(
                f"Poroelastic region '{name}': graded.top and graded.bottom must use the same "
                "johnson_convention"
            )
        for end_lbl, end_d in (("top", top_norm), ("bottom", bot_norm)):
            if end_d.get("has_anisotropic_pores", False):
                raise ConfigError(
                    f"Poroelastic region '{name}.graded.{end_lbl}': anisotropic pore vectors "
                    "(alpha/k0/Rf/Lv/m_pore) are not supported inside graded poroelastic regions"
                )
            if end_d.get("anisotropic_biot_willis", False):
                raise ConfigError(
                    f"Poroelastic region '{name}.graded.{end_lbl}': anisotropic_biot_willis=True "
                    "is not supported inside graded poroelastic regions"
                )
            if end_d.get("is_gas_jca", False):
                raise ConfigError(
                    f"Poroelastic region '{name}.graded.{end_lbl}': gas-saturated JCA thermal "
                    "relaxation is not supported inside graded poroelastic regions"
                )
            if not np.allclose(end_d.get("pore_R", np.eye(dim)), np.eye(dim), atol=1e-12):
                raise ConfigError(
                    f"Poroelastic region '{name}.graded.{end_lbl}': rotated pore orientation "
                    "is not supported inside graded poroelastic regions"
                )

        poles_override = (
            _parse_jkd_poles(g_raw.get("jkd_poles"), "graded.jkd_poles", name)
            if g_raw.get("jkd_poles") is not None
            else _parse_jkd_poles(item.get("jkd_poles"), "jkd_poles", name)
        )
        jkd_poles = (
            poles_override
            if poles_override is not None
            else max(int(top_norm["jkd_poles"]), int(bot_norm["jkd_poles"]))
        )
        band_override = (
            _parse_jkd_f_band(g_raw.get("jkd_f_band"), f"{name}.graded")
            if g_raw.get("jkd_f_band") is not None
            else _parse_jkd_f_band(item.get("jkd_f_band"), name)
        )
        jkd_f_band = (
            band_override
            if band_override is not None
            else (top_norm["jkd_f_band"] or bot_norm["jkd_f_band"])
        )

        # Sample profile at 9 points across [0, 1] to obtain conservative wave-speed bounds
        tmp_reg = {
            "is_graded": True,
            "graded_spec": {
                "top": top_norm,
                "bottom": bot_norm,
                "transition": transition,
                "log_moduli": log_mod,
                "log_permeability": log_perm,
                "axis_idx": axis_idx,
                "coord_bot": c_bot,
                "coord_top": c_top,
                "dim": dim,
                "jkd_poles": jkd_poles,
            },
        }
        c_fast_max = max(top_norm["c_fast"], bot_norm["c_fast"])
        c_slow_min = min(top_norm["c_slow"], bot_norm["c_slow"])
        c_t_min = min(top_norm["c_T"], bot_norm["c_T"])
        c_t_max = max(top_norm["c_T"], bot_norm["c_T"])
        for s_sample in np.linspace(0.0, 1.0, 9):
            ev_s = eval_graded_poro_at_s(tmp_reg, float(s_sample))
            if ev_s["K_grain"] is not None and (
                ev_s["Kb"] >= ev_s["K_grain"] or ev_s["alpha_B"] < ev_s["phi"] - 1e-12
            ):
                raise ConfigError(
                    f"Poroelastic region '{name}': graded profile violates Biot-Gassmann "
                    f"Voigt bound at s={float(s_sample):g} (Kb={ev_s['Kb']:g}, "
                    f"K_grain={ev_s['K_grain']:g}, phi={ev_s['phi']:g})"
                )
            if not math.isfinite(ev_s["M"]) or ev_s["M"] <= 0.0:
                raise ConfigError(
                    f"Poroelastic region '{name}': graded profile produces non-positive Biot "
                    f"modulus M={ev_s['M']:g} at s={float(s_sample):g}"
                )
            C_s = np.asarray(ev_s["C_mat"], dtype=np.float64)
            if top_norm["frame_isotropic"] and bot_norm["frame_isotropic"]:
                p_dr_s = float(ev_s["Kb"] + (4.0 / 3.0) * ev_s["Ns"])
                p_dr_lo_s = p_dr_s
                mu_dr_s = float(ev_s["Ns"])
            elif dim == 3:
                c_ch_lo, c_ch_hi = christoffel_speed_bounds_3d(C_s, 1.0)
                p_dr_s = float(c_ch_hi * c_ch_hi)
                p_dr_lo_s = float(min(C_s[0, 0], C_s[1, 1], C_s[2, 2]))
                mu_dr_s = float(c_ch_lo * c_ch_lo)
            else:
                sc2 = np.diag([1.0, 1.0, math.sqrt(2.0)])
                e2 = np.linalg.eigvalsh(sc2 @ C_s @ sc2)
                p_dr_s = float(e2[-1])
                p_dr_lo_s = float(min(C_s[0, 0], C_s[1, 1]))
                mu_dr_s = float(0.5 * e2[0])
            cf_s, cs_hi_s, ct_s = _biot_inviscid_bulk_speeds(
                P_dr=p_dr_s,
                mu_dr=mu_dr_s,
                M=float(ev_s["M"]),
                alpha_B=float(ev_s["alpha_B"]),
                phi=float(ev_s["phi"]),
                alpha=float(ev_s["alpha"]),
                rho_s=float(ev_s["rho_s"]),
                rho_f=float(ev_s["rho_f"]),
            )
            _, cs_lo_s, _ = _biot_inviscid_bulk_speeds(
                P_dr=p_dr_lo_s,
                mu_dr=mu_dr_s,
                M=float(ev_s["M"]),
                alpha_B=float(ev_s["alpha_B"]),
                phi=float(ev_s["phi"]),
                alpha=float(ev_s["alpha"]),
                rho_s=float(ev_s["rho_s"]),
                rho_f=float(ev_s["rho_f"]),
            )
            c_fast_max = max(c_fast_max, cf_s)
            c_slow_min = min(c_slow_min, cs_hi_s, cs_lo_s)
            c_t_min = min(c_t_min, ct_s)
            c_t_max = max(c_t_max, ct_s)
        mid = eval_graded_poro_at_s(tmp_reg, 0.5)
        frame_iso = bool(top_norm["frame_isotropic"] and bot_norm["frame_isotropic"])
        static_tort = bool(top_norm["static_tortuosity"] and bot_norm["static_tortuosity"])
        eye_v = (
            np.array([1.0, 1.0, 0.0], dtype=np.float64)
            if dim == 2
            else np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        )
        out = dict(top_norm)
        for k_stale in (
            "C",
            "Cv",
            "C_local_mat",
            "Cv_local_mat",
            "_mandel_max_mod",
            "_mandel_min_mod",
        ):
            out.pop(k_stale, None)
        if frame_iso:
            lam_mid = float(mid["Kb"] - (2.0 / 3.0) * mid["Ns"])
            mu_mid = float(mid["Ns"])
            out.update(
                lmbda=lam_mid,
                mu=mu_mid,
                E=float(9.0 * mid["Kb"] * mu_mid / (3.0 * mid["Kb"] + mu_mid)),
                nu=float((3.0 * mid["Kb"] - 2.0 * mu_mid) / (2.0 * (3.0 * mid["Kb"] + mu_mid))),
            )
        else:
            for k_iso in ("E", "nu", "lmbda", "mu"):
                out.pop(k_iso, None)
            C_mid = np.asarray(mid["C_mat"], dtype=np.float64)
            out["C"] = (
                matrix_to_voigt21(C_mid).tolist()
                if dim == 3
                else [
                    float(C_mid[0, 0]),
                    float(C_mid[0, 1]),
                    float(C_mid[0, 2]),
                    float(C_mid[1, 1]),
                    float(C_mid[1, 2]),
                    float(C_mid[2, 2]),
                ]
            )
        if mid["Cv_mat"] is not None:
            Cv_mid = np.asarray(mid["Cv_mat"], dtype=np.float64)
            out["Cv"] = (
                matrix_to_voigt21(Cv_mid).tolist()
                if dim == 3
                else [
                    float(Cv_mid[0, 0]),
                    float(Cv_mid[0, 1]),
                    float(Cv_mid[0, 2]),
                    float(Cv_mid[1, 1]),
                    float(Cv_mid[1, 2]),
                    float(Cv_mid[2, 2]),
                ]
            )
        out.update(
            phi=float(mid["phi"]),
            alpha=float(mid["alpha"]),
            alpha_vec=np.full(dim, float(mid["alpha"]), dtype=np.float64),
            rho_s=float(mid["rho_s"]),
            rho_f=float(mid["rho_f"]),
            rho=float(mid["rho"]),
            Kf=float(mid["Kf"]),
            K_grain=mid["K_grain"],
            Kb=float(mid["Kb"]),
            Ns=float(mid["Ns"]),
            alpha_B=float(mid["alpha_B"]),
            alpha_B_voigt=float(mid["alpha_B"]) * eye_v,
            M=float(mid["M"]),
            m_biot=float(mid["m_biot"]),
            m_biot_vec=np.full(dim, float(mid["m_biot"]), dtype=np.float64),
            rho_hat=float(mid["rho_hat"]),
            eta=float(mid["eta"]),
            k0=mid["k0"],
            k0_vec=(
                np.full(dim, float(mid["k0"]), dtype=np.float64) if mid["k0"] is not None else None
            ),
            Lv=mid["Lv"],
            Lv_vec=(
                np.full(dim, float(mid["Lv"]), dtype=np.float64) if mid["Lv"] is not None else None
            ),
            m_pore=mid["m_pore"],
            m_pore_vec=(
                np.full(dim, float(mid["m_pore"]), dtype=np.float64)
                if mid["m_pore"] is not None
                else None
            ),
            Rf=float(mid["Rf"]),
            Rf_vec=np.full(dim, float(mid["Rf"]), dtype=np.float64),
            inv_omega_v=float(mid["inv_omega_v"]),
            inv_omega_v_vec=np.full(dim, float(mid["inv_omega_v"]), dtype=np.float64),
            C_mat=mid["C_mat"],
            Cv_mat=mid["Cv_mat"],
            frame_isotropic=frame_iso,
            static_tortuosity=static_tort,
            has_frame_visco=bool(top_norm["has_frame_visco"] or bot_norm["has_frame_visco"]),
            is_graded=True,
            graded_spec=tmp_reg["graded_spec"],
            is_poroelastic=True,
            jkd_poles=jkd_poles,
            jkd_f_band=jkd_f_band,
            c_fast=c_fast_max,
            c_slow=c_slow_min,
            c_L=c_fast_max,
            c_T=c_t_min,
            c_T_max_local=c_t_max,
            c_physical_min=min(c_t_min, c_slow_min),
            z_mirror_symmetric=bool(
                top_norm.get("z_mirror_symmetric", True)
                and bot_norm.get("z_mirror_symmetric", True)
            ),
            x_mirror_symmetric=bool(
                top_norm.get("x_mirror_symmetric", True)
                and bot_norm.get("x_mirror_symmetric", True)
            ),
        )
        return out

    out = _normalize_single_poro_dict(item, name, dim)
    out["is_graded"] = False
    out["is_poroelastic"] = True
    return out


def resolve_pore_interface_spec(
    raw_spec: Any,
    name_a: str,
    name_b: str,
    idx: int | None = None,
    *,
    is_poro_a: bool,
    is_poro_b: bool,
    is_fluid_a: bool,
    is_fluid_b: bool,
) -> tuple[str, float]:
    """Resolve Deresiewicz-Skalak pore interface mode ``('open'|'sealed'|'imperfect', kappa_s)``.

    Defaults:
      - poroelastic <-> elastic: ``('sealed', 0.0)`` (impervious solid face)
      - poroelastic <-> acoustic fluid: ``('open', inf)``
      - poroelastic <-> poroelastic: ``('open', inf)``
    """
    # Poroelastic <-> non-porous elastic is always physically sealed (no pores in elastic)
    if (is_poro_a and not is_poro_b and not is_fluid_b) or (
        is_poro_b and not is_poro_a and not is_fluid_a
    ):
        return "sealed", 0.0
    # Pure acoustic fluid <-> acoustic fluid has no porous membrane (always pressure-continuous)
    if is_fluid_a and is_fluid_b and not is_poro_a and not is_poro_b:
        return "open", 0.0

    default_mode = "open"
    if raw_spec is None:
        return default_mode, 0.0

    entry: Any = None
    if isinstance(raw_spec, str):
        entry = raw_spec
    elif isinstance(raw_spec, Mapping):
        if "mode" in raw_spec and set(raw_spec) <= {"mode", "kappa_s"}:
            entry = raw_spec
        else:
            candidates: list[Any] = []
            if idx is not None:
                candidates.extend([idx, str(idx)])
            candidates.extend(
                [
                    f"{name_a}/{name_b}",
                    f"{name_b}/{name_a}",
                    f"{name_a}:{name_b}",
                    f"{name_b}:{name_a}",
                    f"{name_a}-{name_b}",
                    f"{name_b}-{name_a}",
                ]
            )
            for key in candidates:
                if key in raw_spec:
                    entry = raw_spec[key]
                    break
            if entry is None and "default" in raw_spec:
                entry = raw_spec["default"]
    elif isinstance(raw_spec, (list, tuple)) and idx is not None and idx < len(raw_spec):
        entry = raw_spec[idx]

    if entry is None:
        return default_mode, 0.0

    if isinstance(entry, str):
        mode = entry.strip().lower()
        if mode not in ("open", "sealed"):
            raise ValueError(
                f"Pore interface '{name_a}/{name_b}': string mode must be 'open' or 'sealed' "
                f"(use {{mode: imperfect, kappa_s: ...}} for imperfect); got {entry!r}"
            )
        return mode, 0.0

    if isinstance(entry, Mapping):
        unknown = set(entry) - {"mode", "kappa_s"}
        if unknown:
            raise ValueError(
                f"Poroelastic interface '{name_a}/{name_b}': unknown key(s) {sorted(unknown)}"
            )
        mode = (
            str(entry.get("mode", "imperfect" if "kappa_s" in entry else default_mode))
            .strip()
            .lower()
        )
        if mode not in _PORE_INTERFACE_MODES:
            raise ValueError(
                f"Pore interface '{name_a}/{name_b}': mode must be one of {_PORE_INTERFACE_MODES}, got {mode!r}"
            )
        if mode == "imperfect":
            iface_lbl = f"{name_a}/{name_b}" if name_b else name_a
            ks = _req_float(entry, "kappa_s", f"interface {iface_lbl}", positive=True)
            return "imperfect", ks
        if entry.get("kappa_s") is not None:
            raise ValueError(
                f"Pore interface '{name_a}/{name_b}': kappa_s only applies when mode='imperfect'"
            )
        return mode, 0.0

    raise ValueError(f"Pore interface '{name_a}/{name_b}': invalid specification {entry!r}")


def validate_observable_compatibility(
    observable: str,
    summary: Mapping[str, Any],
    region_by_name: Mapping[str, Mapping[str, Any]],
    sensor_region: str | None,
) -> None:
    """Validate observable against active phases and optional ``sensor_region``."""
    has_solid = any(not r["is_acoustic"] for r in summary["all_regions"])
    has_acoustic = bool(summary["has_acoustic"])
    has_poro = bool(summary.get("has_poroelastic", False))
    if observable == "darcy_velocity" and not has_poro:
        raise ValueError("sensor_observable 'darcy_velocity' requires a poroelastic region")
    if observable in ("pressure", "particle_velocity") and not (has_acoustic or has_poro):
        raise ValueError(
            f"sensor_observable '{observable}' requires an acoustic fluid or poroelastic region"
        )
    if observable in ("displacement", "velocity") and not has_solid:
        raise ValueError(f"sensor_observable '{observable}' requires a solid region")
    if sensor_region is not None and observable != "auto":
        reg = region_by_name[str(sensor_region)]
        is_fl = bool(reg["is_acoustic"])
        is_po = bool(reg.get("is_poroelastic", False))
        if observable == "darcy_velocity" and not is_po:
            raise ValueError(
                f"sensor_observable 'darcy_velocity' requires a poroelastic sensor_region, got {sensor_region!r}"
            )
        if observable in ("pressure", "particle_velocity") and not (is_fl or is_po):
            raise ValueError(
                f"sensor_observable '{observable}' requires an acoustic or poroelastic sensor_region, got {sensor_region!r}"
            )
        if observable in ("displacement", "velocity") and is_fl:
            raise ValueError(
                f"sensor_observable '{observable}' requires a solid or poroelastic sensor_region, got {sensor_region!r}"
            )


def validate_poro_config(cfg: dict[str, Any], summary: Mapping[str, Any]) -> None:
    """Validate ``pore_boundaries`` and ``pore_interfaces`` for layered or unstructured models."""
    dim = int(cfg.get("dimension", 2))
    is_layered = str(cfg.get("mesh_source", "layered")).strip().lower() == "layered"
    has_poro = bool(summary.get("has_poroelastic", False))
    raw_pb = cfg.get("pore_boundaries")
    raw_pi = cfg.get("pore_interfaces")

    if not has_poro:
        if raw_pb is not None:
            raise ValueError("pore_boundaries requires at least one poroelastic region")
        if raw_pi is not None:
            raise ValueError("pore_interfaces requires at least one poroelastic region")
        return

    # MED-2: Reject unsupported explicit integrator / subcycling options on poroelastic models
    raw_integ = cfg.get("integrator")
    if raw_integ is not None:
        integ_str = str(raw_integ).strip().lower().replace("-", "_")
        if integ_str in ("rkl2_split", "central_diff"):
            raise ConfigError(
                f"Poroelastic solver uses the symplectic leapfrog-CN integrator and does not "
                f"support solver.integrator={raw_integ!r}; omit solver.integrator or use the default ('rk4')"
            )
    raw_sub = cfg.get("subcycling")
    if raw_sub is not None:
        if isinstance(raw_sub, (bool, np.bool_)):
            if raw_sub:
                raise ConfigError(
                    "solver.subcycling is not supported on poroelastic models; use 'off'"
                )
        elif isinstance(raw_sub, (int, np.integer)):
            if int(raw_sub) >= 2:
                raise ConfigError(
                    f"solver.subcycling={int(raw_sub)} is not supported on poroelastic models; use 'off'"
                )
        else:
            sub_str = str(raw_sub).strip().lower()
            if sub_str not in ("off", "none", "1", ""):
                raise ConfigError(
                    f"solver.subcycling={raw_sub!r} is not supported on poroelastic models; use 'off'"
                )

    if str(cfg.get("source_kind", "")).strip().lower() == "pore_volume":
        s_reg = cfg.get("source_region")
        poro_regs = [r for r in summary["all_regions"] if r.get("is_poroelastic", False)]
        if s_reg is not None:
            matched = [r for r in poro_regs if str(r["name"]) == str(s_reg)]
            if not matched:
                raise ValueError(
                    f"source_kind 'pore_volume' requires source_region naming a poroelastic region, got {s_reg!r}"
                )
            reg_t = matched[0]
        elif len(poro_regs) == 1:
            reg_t = poro_regs[0]
        else:
            raise ValueError(
                "source_kind 'pore_volume' with multiple poroelastic regions requires excitation.source_region"
            )
        if is_layered and str(cfg.get("source_boundary", "auto")).strip().lower() != "auto":
            raise ValueError(
                "source_kind 'pore_volume' is a body source; source_boundary does not apply"
            )
        if is_layered and cfg.get("source_y") is not None:
            sy_v = float(cfg["source_y"])
            if not (float(reg_t["y_bot"]) - 1e-9 <= sy_v <= float(reg_t["y_top"]) + 1e-9):
                raise ValueError(
                    f"excitation.source_y={sy_v:g} m lies outside pore_volume source_region "
                    f"'{reg_t['name']}' [{reg_t['y_bot']:g}, {reg_t['y_top']:g}] m"
                )

    valid_bcs = _PORE_BC_KINDS_3D if dim == 3 else _PORE_BC_KINDS_2D
    if is_layered:
        sides = (
            ("top", "bottom", "left", "right", "back", "front")
            if dim == 3
            else (
                "top",
                "bottom",
                "left",
                "right",
            )
        )
        pb_in = {} if raw_pb is None else raw_pb
        if not isinstance(pb_in, Mapping):
            raise ValueError(f"pore_boundaries must map {sides} to one of {valid_bcs}")
        unknown = set(pb_in) - set(sides)
        if unknown:
            raise ValueError(f"Unknown pore_boundaries side(s): {sorted(unknown)}")
        resolved_pb: dict[str, str] = {}
        for side in sides:
            val = str(pb_in.get(side) if pb_in.get(side) is not None else "sealed").strip().lower()
            if val not in valid_bcs:
                raise ValueError(f"pore_boundaries['{side}']={val!r} must be one of {valid_bcs}")
            if val == "periodic" and side in ("top", "bottom"):
                raise ValueError(f"pore_boundaries['{side}'] cannot be 'periodic'")
            resolved_pb[side] = val
        cfg["pore_boundaries"] = resolved_pb
    elif raw_pb is not None:
        if not isinstance(raw_pb, Mapping):
            raise ValueError(
                "pore_boundaries on unstructured meshes must map Physical Group -> BC kind"
            )
        resolved_u: dict[str, str] = {}
        for grp, raw_kind in raw_pb.items():
            val = str(raw_kind).strip().lower()
            if val == "periodic":
                raise ValueError(
                    f"pore_boundaries[{grp!r}]='periodic' is only supported on 3D structured "
                    "layered meshes, not unstructured meshes"
                )
            if val not in _PORE_BC_KINDS_2D:
                raise ValueError(
                    f"pore_boundaries[{grp!r}]={val!r} must be one of {_PORE_BC_KINDS_2D}"
                )
            resolved_u[str(grp)] = val
        cfg["pore_boundaries"] = resolved_u

    # Eagerly validate pore_interfaces entries (including 1-layer configs & unknown keys)
    if raw_pi is not None:
        regions = summary["all_regions"]
        n_ifaces = max(0, len(regions) - 1)
        if isinstance(raw_pi, str):
            resolve_pore_interface_spec(
                raw_pi, "A", "B", is_poro_a=True, is_poro_b=True, is_fluid_a=False, is_fluid_b=False
            )
            if is_layered and n_ifaces == 0:
                raise ValueError(
                    "pore_interfaces requires at least 2 layers/regions on layered meshes"
                )
        elif isinstance(raw_pi, Mapping):
            if "mode" in raw_pi or "kappa_s" in raw_pi:
                resolve_pore_interface_spec(
                    raw_pi,
                    "A",
                    "B",
                    is_poro_a=True,
                    is_poro_b=True,
                    is_fluid_a=False,
                    is_fluid_b=False,
                )
                if is_layered and n_ifaces == 0:
                    raise ValueError(
                        "pore_interfaces requires at least 2 layers/regions on layered meshes"
                    )
            else:
                if is_layered:
                    if n_ifaces == 0 and len(raw_pi) > 0:
                        raise ValueError(
                            "pore_interfaces requires at least 2 layers/regions on layered meshes"
                        )
                    valid_keys: set[Any] = {"default"}
                    for idx in range(n_ifaces):
                        na, nb = str(regions[idx]["name"]), str(regions[idx + 1]["name"])
                        valid_keys.update(
                            {
                                f"{na}/{nb}",
                                f"{nb}/{na}",
                                f"{na}:{nb}",
                                f"{nb}:{na}",
                                f"{na}-{nb}",
                                f"{nb}-{na}",
                                str(idx),
                                idx,
                            }
                        )
                    for k, v in raw_pi.items():
                        if k not in valid_keys:
                            raise ValueError(
                                f"Unknown pore_interfaces key {k!r}; valid adjacent interface keys "
                                f"are {sorted({str(x) for x in valid_keys})}"
                            )
                        resolve_pore_interface_spec(
                            v,
                            str(k),
                            "",
                            is_poro_a=True,
                            is_poro_b=True,
                            is_fluid_a=False,
                            is_fluid_b=False,
                        )
                    for idx in range(n_ifaces):
                        ra, rb = regions[idx], regions[idx + 1]
                        resolve_pore_interface_spec(
                            raw_pi,
                            str(ra["name"]),
                            str(rb["name"]),
                            idx,
                            is_poro_a=bool(ra.get("is_poroelastic")),
                            is_poro_b=bool(rb.get("is_poroelastic")),
                            is_fluid_a=bool(ra.get("is_acoustic")),
                            is_fluid_b=bool(rb.get("is_acoustic")),
                        )
                else:
                    reg_names = {str(r["name"]) for r in regions}
                    valid_u_keys = {"default"} | {
                        f"{a}{sep}{b}"
                        for a in reg_names
                        for b in reg_names
                        if a != b
                        for sep in ("/", ":", "-")
                    }
                    for k, v in raw_pi.items():
                        ks_str = str(k)
                        if ks_str not in valid_u_keys:
                            raise ValueError(
                                f"Unknown pore_interfaces pair {k!r}; region names are {sorted(reg_names)}"
                            )
                        resolve_pore_interface_spec(
                            v,
                            ks_str,
                            "",
                            is_poro_a=True,
                            is_poro_b=True,
                            is_fluid_a=False,
                            is_fluid_b=False,
                        )
        elif isinstance(raw_pi, (list, tuple)):
            if not is_layered:
                raise ValueError(
                    "Sequence pore_interfaces is only supported on layered meshes; use a mapping on unstructured meshes"
                )
            if len(raw_pi) != n_ifaces:
                raise ValueError(
                    f"Sequence pore_interfaces must have length {n_ifaces} (number of layer interfaces), "
                    f"got {len(raw_pi)}"
                )
            for idx, entry in enumerate(raw_pi):
                ra, rb = regions[idx], regions[idx + 1]
                resolve_pore_interface_spec(
                    entry,
                    str(ra["name"]),
                    str(rb["name"]),
                    is_poro_a=True,
                    is_poro_b=True,
                    is_fluid_a=False,
                    is_fluid_b=False,
                )
        else:
            raise ValueError(f"Invalid pore_interfaces specification: {raw_pi!r}")
