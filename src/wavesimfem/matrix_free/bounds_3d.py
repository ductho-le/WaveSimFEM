"""Certified 3D spectral stability bounds (Propositions 1 & 2) for StructuredWaveModel3D.

Provides:
* Exact local 3D element Rayleigh-quotient spectral bounds (1 cell per material
  region: ``Q1: 24x24`` through ``Q5: 648x648``) proving global upper bounds
  including Dirichlet elimination, 3D ALID sponges, viscoelasticity, and 6-face
  fluid radiation.
* Exact collocated diagonal 3D interface coupling norm ``g_Gamma``.
* Exact 3D Gershgorin distinct-class upper bounds.
"""

from __future__ import annotations

import numpy as np

from wavesimfem.constitutive_3d import lame_voigt_3d
from wavesimfem.materials import _gll_1d
from wavesimfem.matrix_free.model_3d import StructuredWaveModel3D
from wavesimfem.numerics import RK4_STABILITY_RADIUS, coupled_spectral_radius

__all__ = [
    "matrix_free_certified_bounds_3d",
    "matrix_free_gershgorin_bounds_3d",
]


def _collocated_gll_3d_elem_operators(
    hx: float, hy: float, hz: float, degree: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(m_ref, d_dx, d_dy, d_dz)`` for a collocated GLL 3D reference element.

    Because collocated GLL has ``N_i(x_q) = delta_{iq}``, quadrature index ``q``
    coincides with local node index ``(iy, iz, ix)`` of total count ``nn = (p+1)^3``.
    """
    p1 = int(degree) + 1
    _, gll_w, d1 = _gll_1d(int(degree))
    nn = p1**3
    m_ref = np.einsum("a,b,c->abc", gll_w, gll_w, gll_w).ravel()  # (nn,)
    eye1 = np.eye(p1, dtype=np.float64)
    # Index ordering: (iy, iz, ix) matching (Ny, Nz, Nx)
    d_dy = np.einsum("qi,bj,ck->qbcijk", d1, eye1, eye1).reshape(nn, nn) / hy
    d_dz = np.einsum("ai,qj,ck->aqcijk", eye1, d1, eye1).reshape(nn, nn) / hz
    d_dx = np.einsum("ai,bj,qk->abqijk", eye1, eye1, d1).reshape(nn, nn) / hx
    return m_ref, d_dx, d_dy, d_dz


def _elem_stiffness_matrix_solid_3d(
    m_ref: np.ndarray,
    d_dx: np.ndarray,
    d_dy: np.ndarray,
    d_dz: np.ndarray,
    vol: float,
    C_6x6: np.ndarray,
) -> np.ndarray:
    """Assemble exact collocated GLL ``(3*nn, 3*nn)`` solid element matrix via BLAS GEMM."""
    nn = len(m_ref)
    w = m_ref * vol
    # Strain matrix B of shape (nn, 6, 3*nn) with interleaved DOFs (u1, u2, u3)
    B = np.zeros((nn, 6, 3 * nn), dtype=np.float64)
    B[:, 0, 0::3] = d_dx
    B[:, 1, 1::3] = d_dy
    B[:, 2, 2::3] = d_dz
    B[:, 3, 1::3] = d_dz
    B[:, 3, 2::3] = d_dy
    B[:, 4, 0::3] = d_dz
    B[:, 4, 2::3] = d_dx
    B[:, 5, 0::3] = d_dy
    B[:, 5, 1::3] = d_dx
    # K_e = sum_q w_q B_q^T C B_q
    wb = np.einsum("ab,qbj->qaj", C_6x6, B) * w[:, None, None]
    ke = B.reshape(nn * 6, 3 * nn).T @ wb.reshape(nn * 6, 3 * nn)
    out: np.ndarray = 0.5 * (ke + ke.T)
    return out


def _elem_stiffness_matrix_fluid_3d(
    m_ref: np.ndarray,
    d_dx: np.ndarray,
    d_dy: np.ndarray,
    d_dz: np.ndarray,
    vol: float,
    inv_rho: float,
) -> np.ndarray:
    """Assemble exact collocated GLL ``(nn, nn)`` fluid element stiffness matrix."""
    w = m_ref * (vol * inv_rho)
    ke = d_dx.T @ (w[:, None] * d_dx) + d_dy.T @ (w[:, None] * d_dy) + d_dz.T @ (w[:, None] * d_dz)
    out: np.ndarray = 0.5 * (ke + ke.T)
    return out


def _coupling_norm_bound_3d(model: StructuredWaveModel3D) -> float:
    """Exact spectral norm ``||M_{s,L}^{-1/2} C M_{p,L}^{-1/2}||_2`` in collocated GLL 3D.

    Because the horizontal interface coupling is strictly diagonal in energy-scaled
    collocated GLL coordinates with entry ``c_hat = sign / sqrt(wy_s * wy_p)``,
    the exact 2-norm is the maximum ``|c_hat|`` over interfaces with at least one
    mutually unconstrained ``(u2, p)`` DOF pair.
    """
    if model.n_ifaces == 0 or model.n_solid_dofs == 0 or model.n_fluid_dofs == 0:
        return 0.0
    best = 0.0
    for _, s_row, f_row, _, c_hat in model.interfaces:
        if model.has_s_dir:
            if model.free_uy[1, s_row] == 0:
                continue
            free_s2_plane = (model.free_uz[1, :, None] & model.free_ux[1, None, :]) > 0
            active = bool(np.any(free_s2_plane & (model.free_p_mask[f_row] > 0)))
        else:
            active = bool(np.any(model.free_p_mask[f_row] > 0))
        if active:
            best = max(best, abs(float(c_hat)))
    return best


def _element_spectral_and_gershgorin_3d(
    model: StructuredWaveModel3D,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute both exact element-level Rayleigh bounds and element-level Gershgorin bounds.

    For row-sum / collocated GLL lumping, ``sum_j |sum_e A^e_ij| / sum_e m^e_i
    <= max_e sum_j |A^e_ij| / m^e_i`` (and for exact Rayleigh quotients,
    ``u^T A u / u^T M_L u <= max_e lambda_max(M_{e,L}^{-1/2} A_e M_{e,L}^{-1/2})``).
    Both inequalities remain strictly valid under arbitrary Dirichlet elimination
    and periodic seam wrapping (since periodic seams simply sum two adjacent cells).
    """
    deg = model.degree
    hx, hz = model.hx, model.hz
    has_gx = bool(np.any(model.col_has_gx))
    has_gz = bool(np.any(model.col_has_gz))

    # Peak pointwise sponge weight per region (exact upper bound on g_x + g_y + g_z <= 3)
    max_gx = float(np.max(model.gx_node)) if has_gx else 0.0
    max_gz = float(np.max(model.gz_node)) if has_gz else 0.0

    # Local Rayleigh bounds
    rk_s = rd_s = rk_p = rd_p = 0.0
    # Element-level Gershgorin bounds
    gk_s = gd_s = gk_p = gd_p = 0.0

    for rs in model.regions:
        if rs.is_fluid and model.n_fluid_dofs == 0:
            continue
        if not rs.is_fluid and model.n_solid_dofs == 0:
            continue
        reg = rs.region
        hy = rs.hy
        vol = hx * hy * hz
        m_ref, d_dx, d_dy, d_dz = _collocated_gll_3d_elem_operators(hx, hy, hz, deg)
        rows = slice(rs.cell_row_start, rs.cell_row_end)

        if rs.is_fluid:
            m_e = (vol / float(reg["K"])) * m_ref
            inv_sqrt_m = 1.0 / np.sqrt(m_e)
            ke = _elem_stiffness_matrix_fluid_3d(
                m_ref, d_dx, d_dy, d_dz, vol, 1.0 / float(reg["rho"])
            )
            # Rayleigh exact element max eigenvalue
            ke_hat = (inv_sqrt_m[:, None] * ke) * inv_sqrt_m[None, :]
            k_eig = float(np.linalg.eigvalsh(ke_hat)[-1])
            # Gershgorin element max row-sum / m_e
            k_gersh = float(np.max(np.sum(np.abs(ke), axis=1) / m_e))

            max_gy = (
                float(np.max(model.f_gy_node[rs.node_row_start : rs.node_row_end + 1]))
                if np.any(model.f_cell_has_gy[rows])
                else 0.0
            )
            g_max = max_gx + max_gz + max_gy
            d_eig = g_max * (model.alpha_sp + model.beta_sp * k_eig)
            d_gersh = g_max * (model.alpha_sp + model.beta_sp * k_gersh)

            # Exact diagonal 6-face radiation contribution (bounded pointwise by max diag in region)
            r_slice = slice(rs.node_row_start, rs.node_row_end + 1)
            rad_max = float(
                np.max(
                    model.rad_y_diag[r_slice]
                    + np.maximum(model.rad_left_diag[r_slice], model.rad_right_diag[r_slice])
                    + np.maximum(model.rad_back_diag[r_slice], model.rad_front_diag[r_slice])
                )
            )
            d_eig += rad_max
            d_gersh += rad_max

            rk_p, rd_p = max(rk_p, k_eig), max(rd_p, d_eig)
            gk_p, gd_p = max(gk_p, k_gersh), max(gd_p, d_gersh)
        else:
            rho = float(reg["rho"])
            m_e = np.repeat(rho * vol * m_ref, 3)
            inv_sqrt_m = 1.0 / np.sqrt(m_e)
            C_6x6 = (
                np.asarray(reg["C_mat"], dtype=np.float64)
                if "C_mat" in reg
                else lame_voigt_3d(float(reg["lmbda"]), float(reg["mu"]))
            )
            ke = _elem_stiffness_matrix_solid_3d(m_ref, d_dx, d_dy, d_dz, vol, C_6x6)
            ke_hat = (inv_sqrt_m[:, None] * ke) * inv_sqrt_m[None, :]
            k_eig = float(np.linalg.eigvalsh(ke_hat)[-1])
            k_gersh = float(np.max(np.sum(np.abs(ke), axis=1) / m_e))

            max_gy = (
                float(np.max(model.s_gy_node[rs.node_row_start : rs.node_row_end + 1]))
                if np.any(model.s_cell_has_gy[rows])
                else 0.0
            )
            g_max = max_gx + max_gz + max_gy
            d_eig = g_max * (model.alpha_sp + model.beta_sp * k_eig)
            d_gersh = g_max * (model.alpha_sp + model.beta_sp * k_gersh)

            if reg.get("Cv_mat") is not None:
                cv_6x6 = np.asarray(reg["Cv_mat"], dtype=np.float64)
                de = _elem_stiffness_matrix_solid_3d(m_ref, d_dx, d_dy, d_dz, vol, cv_6x6)
                de_hat = (inv_sqrt_m[:, None] * de) * inv_sqrt_m[None, :]
                d_eig += float(np.linalg.eigvalsh(de_hat)[-1])
                d_gersh += float(np.max(np.sum(np.abs(de), axis=1) / m_e))

            rk_s, rd_s = max(rk_s, k_eig), max(rd_s, d_eig)
            gk_s, gd_s = max(gk_s, k_gersh), max(gd_s, d_gersh)

    g_coupling = _coupling_norm_bound_3d(model)

    def _pack(bk_s: float, bd_s: float, bk_p: float, bd_p: float, g_c: float) -> dict[str, float]:
        k_max = max(bk_s, bk_p)
        d_max = max(bd_s, bd_p)
        radius = coupled_spectral_radius(k_max, d_max, g_c)
        dt_limit = float(RK4_STABILITY_RADIUS / radius) if radius > 0.0 else float("inf")
        return {
            "stiffness": float(k_max),
            "stiffness_solid": float(bk_s),
            "stiffness_fluid": float(bk_p),
            "damping": float(d_max),
            "damping_solid": float(bd_s),
            "damping_fluid": float(bd_p),
            "coupling": float(g_c),
            "radius": float(radius),
            "dt_limit": dt_limit,
        }

    # Add 1e-12 safety epsilon on Rayleigh eigvals for floating-point rounding certification
    eps = 1.0 + 1e-12
    gersh = _pack(gk_s, gd_s, gk_p, gd_p, g_coupling)
    cert = _pack(
        min(gk_s, rk_s * eps),
        min(gd_s, rd_s * eps),
        min(gk_p, rk_p * eps),
        min(gd_p, rd_p * eps),
        g_coupling,
    )
    cert["gershgorin_dt_limit"] = gersh["dt_limit"]
    return gersh, cert


def matrix_free_gershgorin_bounds_3d(model: StructuredWaveModel3D) -> dict[str, float]:
    """Certified 3D row-sum Gershgorin upper spectral bounds (Propositions 1 & 2)."""
    gersh, _ = _element_spectral_and_gershgorin_3d(model)
    return gersh


def matrix_free_certified_bounds_3d(model: StructuredWaveModel3D) -> dict[str, float]:
    """Tight certified 3D element-Rayleigh spectral bounds capped by Gershgorin."""
    _, cert = _element_spectral_and_gershgorin_3d(model)
    return cert
