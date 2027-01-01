"""Pure-SciPy symmetric implicit Newmark-beta time integrator for Biot poroelasticity.

Eliminates element-local Darcy velocity ``q`` and high-frequency JKD diffusive
memory variables ``zeta_k`` algebraically at each quadrature/nodal point into an
exact symmetric block matrix on the free ``(u, p)`` DOFs:

.. math::
    \\begin{bmatrix}
      D_s K_{\\text{eff},uu} D_s & -D_s B_{\\text{eff}} D_p \\\\
      -D_p B_{\\text{eff}}^T D_s & -\\frac{1}{a_1} D_p K_{\\text{eff},pp} D_p
    \\end{bmatrix}

Because ``m_eff = m + gamma * dt * b_eff``, the formulation is unconditionally
stable and cancellation-free across all permeability decades (from impermeable
undrained rock/cortical bone ``k0 = 1e-17 m^2`` to inviscid Biot ``b = 0``),
works identically in 2D and 3D on both layered and unstructured meshes, and
converges to the exact same semi-discrete PDE as :mod:`wavesimfem._poro.explicit`.
"""

from __future__ import annotations

import contextlib
import time as pytime
from collections.abc import Callable
from typing import Any

import numpy as np
import scipy.sparse as sp

from wavesimfem._poro.explicit import _invert_spd_batch
from wavesimfem._poro.model import PoroWaveModel
from wavesimfem._publishing import (
    MatrixFreeAcousticResult,
    MatrixFreeSolveResult,
    package_solve_result,
)
from wavesimfem.errors import NonFiniteStateError
from wavesimfem.implicit import _factor_or_iterative
from wavesimfem.implicit_precond import AdaptiveImplicitLinearSolver
from wavesimfem.materials import DEFAULT_STEPS_PER_PERIOD, implicit_time_step, sampled_time_grid
from wavesimfem.reporting import log
from wavesimfem.sources import compile_source
from wavesimfem.storage import HistoryStore, all_finite_history
from wavesimfem.units import fmt_time


def _build_implicit_source_tables(
    model: PoroWaveModel, dt: float, n_steps: int, *, alpha_f: float = 0.0
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, float, float]:
    """Precompute ``(s_u_star, s_p_star, s_pdir_int, s_u0, s_p0)`` for Newmark / Generalized-alpha.

    ``s_u_star[step]`` and ``s_p_star[step]`` are evaluated at the generalized midpoint
    ``t_* = (step + 1 - alpha_f) * dt`` for ``step = 0 .. n_steps - 1``, while ``s_pdir_int``
    is evaluated at integer steps ``t_n = n * dt`` (``0 .. n_steps``). ``s_u0`` and ``s_p0``
    are evaluated at ``t = 0`` for consistent initial derivative calculation.
    """
    cfg = model.cfg
    src_type = str(cfg.get("source_type", "ricker"))
    f_center = float(cfg["f_center"])
    n_cycles = cfg.get("n_cycles")
    theta_f = 1.0 - alpha_f
    t_int = np.arange(n_steps + 1, dtype=np.float64) * dt
    t_star = (np.arange(n_steps, dtype=np.float64) + theta_f) * dt

    s_u: np.ndarray | None = None
    s_p: np.ndarray | None = None
    s_pdir: np.ndarray | None = None
    s_u0 = 0.0
    s_p0 = 0.0

    if model.F_u_vec is not None and np.any(model.F_u_vec != 0.0):
        fn = compile_source(src_type, f_center, float(cfg.get("traction_max", 1.0e6)), n_cycles)
        s_u0 = float(fn(0.0))
        s_u = np.array([fn(float(tv)) for tv in t_star], dtype=np.float64)

    if model.F_p_vec is not None and np.any(model.F_p_vec != 0.0):
        fn = compile_source(src_type, f_center, float(cfg.get("source_amplitude", 1.0)), n_cycles)
        if model.p_source_integrate:
            # 2-point Gauss-Legendre quadrature per subinterval (O(dt^4) exact at t_star)
            g_off = 0.5 / np.sqrt(3.0)
            s_p = np.zeros(n_steps, dtype=np.float64)
            cum = 0.0
            for n in range(n_steps):
                t0_n = n * dt
                inc = (
                    0.5
                    * dt
                    * (float(fn(t0_n + (0.5 - g_off) * dt)) + float(fn(t0_n + (0.5 + g_off) * dt)))
                )
                if alpha_f == 0.0:
                    cum += inc
                    s_p[n] = cum
                else:
                    sub_dt = theta_f * dt
                    s_p[n] = cum + 0.5 * sub_dt * (
                        float(fn(t0_n + (0.5 - g_off) * sub_dt))
                        + float(fn(t0_n + (0.5 + g_off) * sub_dt))
                    )
                    cum += inc
            s_p0 = 0.0
        else:
            s_p0 = float(fn(0.0))
            s_p = np.array([fn(float(tv)) for tv in t_star], dtype=np.float64)

    if model.pres_dir_idx is not None and len(model.pres_dir_idx) > 0:
        fn = compile_source(src_type, f_center, float(cfg.get("source_amplitude", 1.0)), n_cycles)
        s_pdir = np.array([fn(float(tv)) for tv in t_int], dtype=np.float64)

    return s_u, s_p, s_pdir, s_u0, s_p0


def _build_s_map_matrices(
    n_q_pts: int, n_u_all: int, q_s_node: np.ndarray, dim: int
) -> tuple[sp.csr_matrix, ...]:
    """Build ``dim`` sparse matrices ``S_map[d]`` of shape ``(n_q_pts, n_u_all)`` for poro points."""
    poro_pts = np.flatnonzero(q_s_node >= 0).astype(np.int64)
    if len(poro_pts) == 0 or n_u_all == 0:
        empty = sp.csr_matrix((n_q_pts, n_u_all), dtype=np.float64)
        return tuple(empty.copy() for _ in range(dim))
    s_nodes = q_s_node[poro_pts]
    ones = np.ones(len(poro_pts), dtype=np.float64)
    return tuple(
        sp.csr_matrix(
            (ones, (poro_pts, s_nodes * dim + d)), shape=(n_q_pts, n_u_all), dtype=np.float64
        )
        for d in range(dim)
    )


def _record_implicit_sample(
    model: PoroWaveModel,
    idx: int,
    u: np.ndarray,
    v: np.ndarray,
    p: np.ndarray,
    q: np.ndarray,
    histories: list[np.ndarray],
) -> None:
    obs = model.observable
    dim = model.dim
    if obs == "displacement":
        assert model.S_u is not None
        vals = (model.S_u @ u).reshape(-1, dim)
        for d in range(dim):
            histories[d][idx, :] = vals[:, d]
    elif obs == "velocity":
        assert model.S_u is not None
        vals = (model.S_u @ v).reshape(-1, dim)
        for d in range(dim):
            histories[d][idx, :] = vals[:, d]
    elif obs == "pressure":
        assert model.S_p is not None
        histories[0][idx, :] = model.S_p @ p
    elif obs == "darcy_velocity":
        assert model.S_q_pts is not None
        for d in range(dim):
            histories[d][idx, :] = model.S_q_pts @ q[:, d]
    elif obs == "particle_velocity":
        assert model.S_q_pts is not None
        q_s = np.column_stack([model.S_q_pts @ q[:, d] for d in range(dim)])
        if model.sensor_is_poro is not None and np.any(model.sensor_is_poro):
            assert model.S_u is not None and model.sensor_phi is not None
            v_s = (model.S_u @ v).reshape(-1, dim)
            mask = model.sensor_is_poro[:, None]
            phi = model.sensor_phi[:, None]
            out = np.where(mask, v_s + q_s / phi, q_s)
            for d in range(dim):
                histories[d][idx, :] = out[:, d]
        else:
            for d in range(dim):
                histories[d][idx, :] = q_s[:, d]


def _extract_poro_solid_coords(model: PoroWaveModel) -> np.ndarray | None:
    """Return physical ``(n_solid_nodes, dim)`` coordinates for elasticity AMG near-nullspace."""
    dim = model.dim
    if model.n_solid_nodes <= 0:
        return None
    if model.is_unstructured:
        if model.mesh is not None and len(model.solid_node_ids) > 0:
            return np.asarray(model.mesh.nodes[model.solid_node_ids, :dim], dtype=np.float64)
        return None
    x_c = model.x_coords
    y_s = model.y_solid
    if x_c is None or y_s is None or len(x_c) == 0 or len(y_s) == 0:
        return None
    if dim == 3:
        z_c = model.z_coords
        if z_c is None or len(z_c) == 0:
            return None
        yy, zz, xx = np.meshgrid(y_s, z_c, x_c, indexing="ij")
        return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    if dim == 2:
        yy, xx = np.meshgrid(y_s, x_c, indexing="ij")
        return np.column_stack([xx.ravel(), yy.ravel()])
    return None


def _poro_state_finite(u: np.ndarray, v: np.ndarray, p: np.ndarray, q: np.ndarray) -> bool:
    return all(bool(np.isfinite(arr).all()) for arr in (u, v, p, q))


def _write_implicit_vtk(
    model: PoroWaveModel,
    vtk_writer: Any,
    step: int,
    t_val: float,
    u: np.ndarray,
    v: np.ndarray,
    p: np.ndarray,
) -> None:
    if not (
        bool(np.isfinite(u).all()) and bool(np.isfinite(v).all()) and bool(np.isfinite(p).all())
    ):
        raise NonFiniteStateError(
            f"Non-finite poroelastic implicit state before VTK snapshot at step {step}"
        )
    dim = model.dim
    if model.is_unstructured:
        u_n = u.reshape(-1, dim) if len(u) > 0 else None
        v_n = v.reshape(-1, dim) if len(v) > 0 else None
        vtk_writer.write_step(
            step,
            t_val,
            u1=u_n[:, 0] if u_n is not None else None,
            u2=u_n[:, 1] if u_n is not None else None,
            u3=u_n[:, 2] if (u_n is not None and dim == 3) else None,
            v1=v_n[:, 0] if v_n is not None else None,
            v2=v_n[:, 1] if v_n is not None else None,
            v3=v_n[:, 2] if (v_n is not None and dim == 3) else None,
            p=p if len(p) > 0 else None,
        )
        return
    mf = model.mf_data
    assert mf is not None
    if dim == 2:
        u_g = u.reshape(mf.Ny_s, mf.Nx, 2) if mf.Ny_s > 0 else None
        v_g = v.reshape(mf.Ny_s, mf.Nx, 2) if mf.Ny_s > 0 else None
        p_g = p.reshape(mf.Ny_f, mf.Nx) if mf.Ny_f > 0 else None
        vtk_writer.write_step(
            step,
            t_val,
            u1=u_g[..., 0] if u_g is not None else None,
            u2=u_g[..., 1] if u_g is not None else None,
            v1=v_g[..., 0] if v_g is not None else None,
            v2=v_g[..., 1] if v_g is not None else None,
            p=p_g,
        )
    else:
        u_g3 = u.reshape(mf.Ny_s, mf.Nz, mf.Nx, 3) if mf.Ny_s > 0 else None
        v_g3 = v.reshape(mf.Ny_s, mf.Nz, mf.Nx, 3) if mf.Ny_s > 0 else None
        p_g3 = p.reshape(mf.Ny_f, mf.Nz, mf.Nx) if mf.Ny_f > 0 else None
        vtk_writer.write_step(
            step,
            t_val,
            u1=u_g3[..., 0] if u_g3 is not None else None,
            u2=u_g3[..., 1] if u_g3 is not None else None,
            u3=u_g3[..., 2] if u_g3 is not None else None,
            v1=v_g3[..., 0] if v_g3 is not None else None,
            v2=v_g3[..., 1] if v_g3 is not None else None,
            v3=v_g3[..., 2] if v_g3 is not None else None,
            p=p_g3,
        )


def solve_poro_implicit(
    model: PoroWaveModel,
    *,
    history_store: HistoryStore | None = None,
    quiet: bool = False,
    vtk_writer: Any | None = None,
) -> MatrixFreeSolveResult | MatrixFreeAcousticResult:
    """Solve a 2D/3D layered or unstructured :class:`PoroWaveModel` via Newmark / Generalized-alpha."""
    cfg = model.cfg
    dim = model.dim
    raw_rho_inf = cfg.get("rho_inf")
    if raw_rho_inf is not None:
        if (
            isinstance(raw_rho_inf, (bool, np.bool_))
            or not np.isfinite(float(raw_rho_inf))
            or float(raw_rho_inf) < 0.0
            or float(raw_rho_inf) > 1.0
        ):
            raise ValueError(
                f"Generalized-alpha rho_inf must be finite in [0, 1], got {raw_rho_inf!r}"
            )
        ri = float(raw_rho_inf)
        rho_inf: float | None = ri
        alpha_m = (2.0 * ri - 1.0) / (ri + 1.0)
        alpha_f = ri / (ri + 1.0)
        gamma = 0.5 - alpha_m + alpha_f
        beta = 0.25 * (1.0 - alpha_m + alpha_f) ** 2
    else:
        raw_beta = cfg.get("beta_val", 0.25)
        raw_gamma = cfg.get("gamma_val", 0.5)
        if (
            isinstance(raw_beta, (bool, np.bool_))
            or isinstance(raw_gamma, (bool, np.bool_))
            or not np.isfinite(float(raw_beta))
            or not np.isfinite(float(raw_gamma))
            or float(raw_gamma) < 0.5
            or float(raw_beta) < 0.25 * (float(raw_gamma) + 0.5) ** 2 - 1e-12
        ):
            raise ValueError(
                "Implicit Newmark requires finite gamma >= 0.5 and beta >= 0.25 * (gamma + 0.5)^2 "
                f"(got beta={raw_beta!r}, gamma={raw_gamma!r})"
            )
        rho_inf = None
        alpha_m = 0.0
        alpha_f = 0.0
        beta = float(raw_beta)
        gamma = float(raw_gamma)

    theta_m = 1.0 - alpha_m
    theta_f = 1.0 - alpha_f

    raw_imp_solver = cfg.get("implicit_solver", "auto")
    raw_imp_precond = cfg.get("implicit_precond", "auto")
    imp_solver = str(raw_imp_solver).strip().lower().replace("-", "_")
    imp_precond = str(raw_imp_precond).strip().lower().replace("-", "_")
    if imp_precond == "ilu":
        imp_precond = "spilu"
    allowed_solvers = ("auto", "direct", "pcg", "minres", "gmres", "iterative")
    allowed_preconds = ("auto", "block_jacobi", "schur", "spilu", "amg")
    if imp_solver not in allowed_solvers:
        raise ValueError(
            f"implicit_solver must be one of {allowed_solvers}, got {raw_imp_solver!r}"
        )
    if imp_precond not in allowed_preconds:
        raise ValueError(
            f"implicit_precond must be one of {allowed_preconds}, got {raw_imp_precond!r}"
        )
    raw_imp_tol = cfg.get("implicit_tol", 1e-10)
    if (
        isinstance(raw_imp_tol, (bool, np.bool_))
        or not np.isfinite(float(raw_imp_tol))
        or float(raw_imp_tol) <= 0.0
    ):
        raise ValueError(f"implicit_tol must be finite and positive, got {raw_imp_tol!r}")
    imp_tol = float(raw_imp_tol)

    raw_dt = cfg.get("dt")
    if raw_dt is not None:
        if (
            isinstance(raw_dt, (bool, np.bool_))
            or not np.isfinite(float(raw_dt))
            or float(raw_dt) <= 0.0
        ):
            raise ValueError(f"Implicit time step dt must be finite and positive, got {raw_dt!r}")
        requested_dt = float(raw_dt)
    else:
        raw_spp = cfg.get("steps_per_period")
        if raw_spp is None:
            steps_per_period = float(DEFAULT_STEPS_PER_PERIOD)
        else:
            if (
                isinstance(raw_spp, (bool, np.bool_))
                or not np.isfinite(float(raw_spp))
                or float(raw_spp) <= 0.0
            ):
                raise ValueError(f"steps_per_period must be finite and positive, got {raw_spp!r}")
            steps_per_period = float(raw_spp)
        requested_dt = implicit_time_step(model.layout.mesh_frequency, steps_per_period)
    layout_any: Any = model.layout
    dt_val, n_steps, stride = sampled_time_grid(cfg, layout_any, requested_dt)

    t_setup = pytime.perf_counter()
    ops = model.ensure_sparse_operators()
    N_u = model.n_solid_all_dofs
    N_p = model.n_fluid_all_dofs
    free_s = model.free_s_idx
    free_p = model.free_p_idx
    ns_f = len(free_s)
    np_f = len(free_p)

    inv_beta_dt2 = 1.0 / (beta * dt_val * dt_val)
    a0 = theta_m * inv_beta_dt2
    a1 = theta_f * gamma / (beta * dt_val)
    gdt = gamma * dt_val
    inv_gdt = 1.0 / gdt
    # Effective generalized-alpha 1st-order step ratio: kappa = (theta_f / theta_m) * gamma * dt
    # Satisfies kappa * a0 == a1 identically, preserving exact saddle-point symmetry.
    kappa = (theta_f / theta_m) * gdt
    c1 = 1.0 / kappa
    c_bar_1st = theta_f * (1.0 - gamma) * dt_val - kappa * alpha_m

    n_q = len(ops.q_vol)
    max_poles = max((len(g.poles) for g in model.jkd_groups), default=0)
    aniso_p = (
        bool(model.has_anisotropic_pores)
        and ops.q_m_vec is not None
        and ops.q_b_vec is not None
        and ops.q_jkd_idx_vec is not None
        and ops.q_pore_R is not None
    )
    w_tab: np.ndarray | None
    th_tab: np.ndarray | None
    if max_poles > 0 and n_q > 0:
        n_grp = len(model.jkd_groups) + 1
        w_tab = np.zeros((n_grp, max_poles), dtype=np.float64)
        th_tab = np.zeros((n_grp, max_poles), dtype=np.float64)
        for gi, grp in enumerate(model.jkd_groups, start=1):
            L = len(grp.poles)
            w_tab[gi, :L] = grp.weights
            th_tab[gi, :L] = grp.poles
    else:
        w_tab = th_tab = None

    poro_pts = np.flatnonzero(ops.q_s_node >= 0)
    poro_s_nodes = ops.q_s_node[poro_pts]

    if aniso_p and n_q > 0:
        assert (
            ops.q_m_vec is not None
            and ops.q_b_vec is not None
            and ops.q_jkd_idx_vec is not None
            and ops.q_pore_R is not None
        )
        if max_poles > 0 and w_tab is not None and th_tab is not None:
            w_p = w_tab[ops.q_jkd_idx_vec]  # (n_q, dim, L)
            th_p = th_tab[ops.q_jkd_idx_vec]  # (n_q, dim, L)
            c_k = 1.0 / (1.0 + kappa * th_p)
            b_ac = ops.q_b_vec[:, :, None] * w_p * c_k
            b_eff_loc = ops.q_b_vec + np.sum(b_ac, axis=-1)
        else:
            b_eff_loc = ops.q_b_vec
            th_p = c_k = b_ac = None
        d_q_loc = b_eff_loc + ops.q_alpha_sp[:, None] * ops.q_m_vec
        w_eff_loc = 1.0 / (ops.q_m_vec + kappa * d_q_loc)  # (n_q, dim)
        W_eff_glob = np.einsum("nia,na,nja->nij", ops.q_pore_R, w_eff_loc, ops.q_pore_R)

        # Assemble exact symmetric block-diagonal M_hat_eff (n_s_nodes blocks of dim x dim)
        M_hat_blocks = np.zeros((model.n_solid_nodes, dim, dim), dtype=np.float64)
        if N_u > 0:
            m_u_node = ops.M_u_lump.reshape(model.n_solid_nodes, dim)[:, 0]
            for d_i in range(dim):
                M_hat_blocks[:, d_i, d_i] = m_u_node
            if len(poro_pts) > 0:
                sub_m = (ops.q_vol * (ops.q_rho_f * ops.q_rho_f))[
                    poro_pts, None, None
                ] * W_eff_glob[poro_pts]
                for i_d in range(dim):
                    for j_d in range(dim):
                        np.add.at(M_hat_blocks[:, i_d, j_d], poro_s_nodes, -sub_m[:, i_d, j_d])
        s_ids = np.arange(model.n_solid_nodes, dtype=np.int64)
        rr_m = np.repeat(s_ids[:, None] * dim + np.arange(dim)[None, :], dim, axis=1).ravel()
        cc_m = np.tile(s_ids[:, None] * dim + np.arange(dim)[None, :], (1, dim)).ravel()
        M_hat_mat_csr = sp.csr_matrix(
            (M_hat_blocks.ravel(), (rr_m, cc_m)), shape=(N_u, N_u), dtype=np.float64
        )
        D_u_tot = (ops.D_u_visc + sp.diags(ops.M_u_sp_diag, format="csr")).tocsr()
        K_eff_uu_full = (a0 * M_hat_mat_csr + a1 * D_u_tot + theta_f * ops.K_u).tocsr()
        M_hat_eff = None
        d_q = w_eff = None
    else:
        if max_poles > 0 and n_q > 0 and w_tab is not None and th_tab is not None:
            w_p = w_tab[ops.q_jkd_idx]  # (n_q, L)
            th_p = th_tab[ops.q_jkd_idx]  # (n_q, L)
            c_k = 1.0 / (1.0 + kappa * th_p)  # (n_q, L)
            b_ac = ops.q_b[:, None] * w_p * c_k  # (n_q, L)
            b_eff = ops.q_b + np.sum(b_ac, axis=-1)
        else:
            b_eff = ops.q_b
            th_p = c_k = b_ac = None

        d_q = b_eff + ops.q_alpha_sp * ops.q_m
        m_eff = ops.q_m + kappa * d_q
        w_eff = (1.0 / m_eff) if n_q > 0 else np.empty(0, dtype=np.float64)

        M_hat_eff = ops.M_u_lump.copy()
        if N_u > 0 and len(poro_pts) > 0:
            sub = (ops.q_vol * (ops.q_rho_f * ops.q_rho_f) * w_eff)[poro_pts]
            for d in range(dim):
                np.add.at(M_hat_eff, poro_s_nodes * dim + d, -sub)

        D_u_tot = (ops.D_u_visc + sp.diags(ops.M_u_sp_diag, format="csr")).tocsr()
        K_eff_uu_full = (
            sp.diags(a0 * M_hat_eff, format="csr") + a1 * D_u_tot + theta_f * ops.K_u
        ).tocsr()
        M_hat_mat_csr = None
        d_q_loc = w_eff_loc = W_eff_glob = None

    # Build S_map and effective coupling B_eff
    S_maps = _build_s_map_matrices(n_q, N_u, ops.q_s_node, dim)
    B_eff_full = ops.B_tot.copy().tocsr()
    if N_u > 0 and N_p > 0 and len(poro_pts) > 0:
        if aniso_p and W_eff_glob is not None:
            for i_d in range(dim):
                for j_d in range(dim):
                    wt_ij = ops.q_vol * ops.q_rho_f * W_eff_glob[:, i_d, j_d]
                    if np.any(wt_ij != 0.0):
                        B_eff_full = (
                            B_eff_full
                            + S_maps[i_d].T @ (sp.diags(wt_ij, format="csr") @ ops.G_p[j_d])
                        ).tocsr()
        elif w_eff is not None:
            wt_rf = sp.diags(ops.q_vol * ops.q_rho_f * w_eff, format="csr")
            for d in range(dim):
                B_eff_full = (B_eff_full + S_maps[d].T @ (wt_rf @ ops.G_p[d])).tocsr()

    # Gas-saturated JCA thermal relaxation implicit diagonal & pole state setup
    has_thermal = bool(model.thermal_groups) and ops.M_p_th_by_grp is not None
    D_th_imp = np.zeros(N_p, dtype=np.float64)
    th_groups_imp: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    if has_thermal and ops.M_p_th_by_grp is not None:
        for g_idx, th_grp in enumerate(model.thermal_groups):
            m_g = ops.M_p_th_by_grp[g_idx]
            w_g = th_grp.weights
            th_g = th_grp.poles
            c_th_k = 1.0 / (1.0 + kappa * th_g)
            wt_c = w_g * th_g * c_th_k
            D_th_imp += m_g * float(np.sum(wt_c))
            th_groups_imp.append((m_g, wt_c, c_th_k, th_g, w_g))

    # Imperfect membrane symmetric Laplacian L_kappa
    L_kappa = sp.csr_matrix((N_p, N_p), dtype=np.float64)
    if len(ops.imp_idx_a) > 0:
        ia, ib, wk = ops.imp_idx_a, ops.imp_idx_b, ops.imp_w_kappa
        rr = np.concatenate([ia, ib, ia, ib])
        cc = np.concatenate([ia, ib, ib, ia])
        vv = np.concatenate([wk, wk, -wk, -wk])
        L_kappa = sp.csr_matrix((vv, (rr, cc)), shape=(N_p, N_p), dtype=np.float64)

    K_eff_pp_full = (
        sp.diags(c1 * ops.M_p_lump + ops.D_p_diag + D_th_imp, format="csr") + L_kappa
    ).tocsr()
    if N_p > 0 and n_q > 0:
        if aniso_p and W_eff_glob is not None:
            for i_d in range(dim):
                for j_d in range(dim):
                    wt_ij = kappa * ops.q_vol * W_eff_glob[:, i_d, j_d]
                    if np.any(wt_ij != 0.0):
                        K_eff_pp_full = (
                            K_eff_pp_full
                            + ops.G_p[i_d].T @ (sp.diags(wt_ij, format="csr") @ ops.G_p[j_d])
                        ).tocsr()
        elif w_eff is not None:
            wt_p = sp.diags(kappa * ops.q_vol * w_eff, format="csr")
            for d in range(dim):
                K_eff_pp_full = (K_eff_pp_full + ops.G_p[d].T @ (wt_p @ ops.G_p[d])).tocsr()

    # Slice to free DOFs and assemble equilibrated symmetric coupled block system
    K_uu = K_eff_uu_full[free_s][:, free_s].tocsr() if ns_f > 0 else sp.csr_matrix((0, 0))
    K_pp = K_eff_pp_full[free_p][:, free_p].tocsr() if np_f > 0 else sp.csr_matrix((0, 0))
    B_ff = (
        B_eff_full[free_s][:, free_p].tocsr()
        if (ns_f > 0 and np_f > 0)
        else sp.csr_matrix((ns_f, np_f))
    )

    use_adaptive = (
        imp_solver in ("pcg", "minres", "gmres", "iterative")
        or imp_precond != "auto"
        or (dim == 3 and imp_solver != "direct")
    )
    solid_coords = _extract_poro_solid_coords(model) if (use_adaptive and ns_f > 0) else None
    adaptive_solver: AdaptiveImplicitLinearSolver | None = None
    solve_fn: Callable[[np.ndarray], np.ndarray]
    inv_a1 = 1.0 / a1
    if ns_f > 0 and np_f > 0:
        d_s = 1.0 / np.sqrt(np.maximum(np.abs(K_uu.diagonal()), 1e-30))
        d_p = 1.0 / np.sqrt(np.maximum(np.abs(inv_a1 * K_pp.diagonal()), 1e-30))
        Ds = sp.diags(d_s, format="csr")
        Dp = sp.diags(d_p, format="csr")
        As_eq = (Ds @ K_uu @ Ds).tocsr()
        C_eq = (-Ds @ B_ff @ Dp).tocsr()
        Ap_eq = (-inv_a1 * (Dp @ K_pp @ Dp)).tocsr()
        scale_vec = np.concatenate([d_s, d_p])
        if use_adaptive:
            adaptive_solver = AdaptiveImplicitLinearSolver(
                As=As_eq,
                Ap=Ap_eq,
                C_eq=C_eq,
                dim=dim,
                free_s_idx=free_s,
                solver_mode=imp_solver,
                precond_mode=imp_precond,
                tol=imp_tol,
                solid_coords=solid_coords,
                scale_s=d_s,
            )
            solve_fn = adaptive_solver.solve
            solver_desc = adaptive_solver.description
        else:
            A_sys = sp.bmat([[As_eq, C_eq], [C_eq.T, Ap_eq]], format="csc")
            solve_fn, solver_desc = _factor_or_iterative(A_sys, label_prefix="poroelastic")
    elif ns_f > 0:
        d_s = 1.0 / np.sqrt(np.maximum(np.abs(K_uu.diagonal()), 1e-30))
        Ds = sp.diags(d_s, format="csr")
        As_eq = (Ds @ K_uu @ Ds).tocsr()
        scale_vec = d_s
        if use_adaptive:
            adaptive_solver = AdaptiveImplicitLinearSolver(
                As=As_eq,
                Ap=None,
                C_eq=None,
                dim=dim,
                free_s_idx=free_s,
                solver_mode=imp_solver,
                precond_mode=imp_precond,
                tol=imp_tol,
                solid_coords=solid_coords,
                scale_s=d_s,
            )
            solve_fn = adaptive_solver.solve
            solver_desc = adaptive_solver.description
        else:
            solve_fn, solver_desc = _factor_or_iterative(As_eq.tocsc(), label_prefix="poroelastic")
    elif np_f > 0:
        d_p = 1.0 / np.sqrt(np.maximum(np.abs(K_pp.diagonal()), 1e-30))
        Dp = sp.diags(d_p, format="csr")
        Ap_eq = (Dp @ K_pp @ Dp).tocsr()
        scale_vec = d_p
        if use_adaptive:
            adaptive_solver = AdaptiveImplicitLinearSolver(
                As=None,
                Ap=Ap_eq,
                C_eq=None,
                dim=dim,
                free_s_idx=None,
                solver_mode=imp_solver,
                precond_mode=imp_precond,
                tol=imp_tol,
            )
            solve_fn = adaptive_solver.solve
            solver_desc = adaptive_solver.description
        else:
            solve_fn, solver_desc = _factor_or_iterative(Ap_eq.tocsc(), label_prefix="poroelastic")
    else:
        scale_vec = np.empty(0, dtype=np.float64)

        def _trivial_solve(_rhs: np.ndarray) -> np.ndarray:
            return np.empty(0, dtype=np.float64)

        solve_fn = _trivial_solve
        solver_desc = "trivial (0 free DOFs)"

    s_u, s_p, s_pdir, s_u0, s_p0 = _build_implicit_source_tables(
        model, dt_val, n_steps, alpha_f=alpha_f
    )
    setup_seconds = pytime.perf_counter() - t_setup

    scheme_label = f"Generalized-alpha (rho_inf={rho_inf:g})" if rho_inf is not None else "Newmark"
    if not quiet:
        log(
            f"  Poroelastic implicit {scheme_label} ({solver_desc}): "
            f"Δt={fmt_time(dt_val)} ({n_steps} steps), {len(model.jkd_groups)} JKD pole group(s)"
        )

    # Pre-slice Dirichlet lifting operators if Dirichlet pressure source is present
    has_pdir = model.pres_dir_idx is not None and len(model.pres_dir_idx) > 0 and s_pdir is not None
    if has_pdir:
        assert model.pres_dir_idx is not None and model.pres_dir_vals is not None
        p_dir_unit = np.zeros(N_p, dtype=np.float64)
        p_dir_unit[model.pres_dir_idx] = model.pres_dir_vals
        lift_u_unit = (B_eff_full[free_s, :] @ p_dir_unit) if ns_f > 0 else None
        lift_p_unit = (-K_eff_pp_full[free_p, :] @ p_dir_unit) if np_f > 0 else None
    else:
        lift_u_unit = lift_p_unit = None

    # Pre-transpose operators for fast per-step RHS assembly
    B_eff_T = B_eff_full.T.tocsr()
    B_tot_T = ops.B_tot.T.tocsr()
    G_p_T = tuple(g.T.tocsr() for g in ops.G_p)

    n_samples = n_steps // stride + 1
    n_sens = len(model.sensor_coords)
    n_comp = 1 if model.observable == "pressure" else dim
    if history_store is not None:
        histories = [
            history_store.zeros((n_samples, n_sens), dtype=np.float64) for _ in range(n_comp)
        ]
    else:
        histories = [np.zeros((n_samples, n_sens), dtype=np.float64) for _ in range(n_comp)]

    # State arrays on full nodal spaces
    u = np.zeros(N_u, dtype=np.float64)
    v = np.zeros(N_u, dtype=np.float64)
    a = np.zeros(N_u, dtype=np.float64)
    p = np.zeros(N_p, dtype=np.float64)
    dp = np.zeros(N_p, dtype=np.float64)
    q = np.zeros((n_q, dim), dtype=np.float64)
    dq = np.zeros((n_q, dim), dtype=np.float64)
    zeta = np.zeros((n_q, dim, max_poles), dtype=np.float64) if max_poles > 0 else None
    dzeta = np.zeros((n_q, dim, max_poles), dtype=np.float64) if max_poles > 0 else None
    xi_th = [np.zeros((len(th_g), N_p), dtype=np.float64) for _, _, _, th_g, _ in th_groups_imp]
    dxi_th = [np.zeros((len(th_g), N_p), dtype=np.float64) for _, _, _, th_g, _ in th_groups_imp]

    pdir_0 = float(s_pdir[0]) if (has_pdir and s_pdir is not None) else 0.0
    if (
        has_pdir
        and model.pres_dir_idx is not None
        and model.pres_dir_vals is not None
        and pdir_0 != 0.0
    ):
        p[model.pres_dir_idx] = model.pres_dir_vals * pdir_0

    # Compute consistent t=0 derivatives (a_0, dp_0, dq_0, dxi_0) when initial forcing is non-zero
    has_init_drive = (
        (s_u0 != 0.0 and model.F_u_vec is not None)
        or (s_p0 != 0.0 and model.F_p_vec is not None)
        or (pdir_0 != 0.0)
    )
    if has_init_drive:
        gp0 = (
            np.column_stack([ops.G_p[d] @ p for d in range(dim)])
            if (n_q > 0 and pdir_0 != 0.0)
            else None
        )
        if ns_f > 0:
            rhs_a0 = np.zeros(N_u, dtype=np.float64)
            if s_u0 != 0.0 and model.F_u_vec is not None:
                rhs_a0 += s_u0 * model.F_u_vec
            if pdir_0 != 0.0:
                rhs_a0 += ops.B_tot @ p
            if aniso_p and n_q > 0 and ops.q_m_vec is not None and ops.q_pore_R is not None:
                inv_m0_loc = 1.0 / ops.q_m_vec
                W0_glob = np.einsum("nia,na,nja->nij", ops.q_pore_R, inv_m0_loc, ops.q_pore_R)
                if gp0 is not None and len(poro_pts) > 0:
                    recoil = (ops.q_vol * ops.q_rho_f)[poro_pts, None] * np.einsum(
                        "nij,nj->ni", W0_glob[poro_pts], gp0[poro_pts]
                    )
                    for d in range(dim):
                        np.add.at(rhs_a0, poro_s_nodes * dim + d, recoil[:, d])
                M0_blocks = np.zeros((model.n_solid_nodes, dim, dim), dtype=np.float64)
                m_u_node = ops.M_u_lump.reshape(model.n_solid_nodes, dim)[:, 0]
                for d_i in range(dim):
                    M0_blocks[:, d_i, d_i] = m_u_node
                if len(poro_pts) > 0:
                    sub_m0 = (ops.q_vol * (ops.q_rho_f * ops.q_rho_f))[
                        poro_pts, None, None
                    ] * W0_glob[poro_pts]
                    for i_d in range(dim):
                        for j_d in range(dim):
                            np.add.at(M0_blocks[:, i_d, j_d], poro_s_nodes, -sub_m0[:, i_d, j_d])
                inv_M0 = _invert_spd_batch(
                    M0_blocks, model.free_s_mask.reshape(model.n_solid_nodes, dim), np
                )
                a = np.einsum(
                    "nij,nj->ni", inv_M0, rhs_a0.reshape(model.n_solid_nodes, dim)
                ).ravel()
            else:
                M_hat_0 = ops.M_u_lump.copy()
                if n_q > 0 and len(poro_pts) > 0:
                    inv_m0 = 1.0 / ops.q_m
                    if gp0 is not None:
                        w_rf_im0 = (ops.q_vol * ops.q_rho_f * inv_m0)[poro_pts]
                        for d in range(dim):
                            np.add.at(rhs_a0, poro_s_nodes * dim + d, w_rf_im0 * gp0[poro_pts, d])
                    sub0 = (ops.q_vol * (ops.q_rho_f * ops.q_rho_f) * inv_m0)[poro_pts]
                    for d in range(dim):
                        np.add.at(M_hat_0, poro_s_nodes * dim + d, -sub0)
                a[free_s] = rhs_a0[free_s] / np.where(M_hat_0[free_s] > 0.0, M_hat_0[free_s], 1.0)
        if n_q > 0:
            if aniso_p and ops.q_m_vec is not None and ops.q_pore_R is not None:
                rhs_q0 = np.zeros((n_q, dim), dtype=np.float64)
                if gp0 is not None:
                    rhs_q0 -= gp0
                if len(poro_pts) > 0 and ns_f > 0:
                    a_poro0 = a.reshape(model.n_solid_nodes, dim)[poro_s_nodes]
                    rhs_q0[poro_pts] -= ops.q_rho_f[poro_pts, None] * a_poro0
                rhs_q0_loc = np.einsum("nia,ni->na", ops.q_pore_R, rhs_q0)
                dq = np.einsum("nia,na->ni", ops.q_pore_R, rhs_q0_loc / ops.q_m_vec)
            else:
                inv_m0 = 1.0 / ops.q_m
                if gp0 is not None:
                    dq -= inv_m0[:, None] * gp0
                if len(poro_pts) > 0 and ns_f > 0:
                    for d in range(dim):
                        dq[poro_pts, d] -= (
                            ops.q_rho_f[poro_pts] * inv_m0[poro_pts] * a[poro_s_nodes * dim + d]
                        )
        if np_f > 0:
            rhs_dp0 = np.zeros(N_p, dtype=np.float64)
            if s_p0 != 0.0 and model.F_p_vec is not None:
                rhs_dp0 += s_p0 * model.F_p_vec
            if pdir_0 != 0.0:
                rhs_dp0 -= ops.D_p_diag * p + (L_kappa @ p)
                if has_thermal:
                    for m_g, _, _, th_g, w_g in th_groups_imp:
                        rhs_dp0 -= m_g * float(np.sum(w_g * th_g)) * p
            mp_f = ops.M_p_lump[free_p]
            dp[free_p] = rhs_dp0[free_p] / np.where(mp_f > 0.0, mp_f, 1.0)
        if has_thermal and pdir_0 != 0.0:
            for gi, (_, _, _, th_g, _) in enumerate(th_groups_imp):
                dxi_th[gi] = th_g[:, None] * p[None, :]

    _record_implicit_sample(model, 0, u, v, p, q, histories)
    target_snaps = int(cfg.get("target_snapshots", 200))
    want_vtk = bool(cfg.get("write_vtk", False) or cfg.get("write_vtx", False))
    with contextlib.ExitStack() as vstack:
        active_vtk = vtk_writer
        if active_vtk is None and want_vtk:
            from wavesimfem.vtk_export import StructuredVTKWriter, UnstructuredVTKWriter

            out_dir = cfg.get("output_dir") or "results_wavesim_implicit"
            writer_cls = UnstructuredVTKWriter if model.is_unstructured else StructuredVTKWriter
            active_vtk = vstack.enter_context(writer_cls(out_dir, model))
        snap_every = max(1, n_steps // max(1, target_snaps)) if active_vtk is not None else 0
        if active_vtk is not None:
            _write_implicit_vtk(model, active_vtk, 0, 0.0, u, v, p)

        c_u_a = (0.5 - beta) * dt_val * dt_val
        c_v_a = (1.0 - gamma) * dt_val
        w_rf_poro = (ops.q_vol * ops.q_rho_f)[poro_pts] if len(poro_pts) > 0 else None

        report_every = max(1, n_steps // 20)
        t0 = pytime.perf_counter()
        sample_idx = 1
        for step in range(n_steps):
            next_step = step + 1
            # 1. Predictors (Newmark & Generalized-alpha midpoint predictors)
            u_pred = u + dt_val * v + c_u_a * a
            v_pred = v + c_v_a * a
            a_hist = a0 * u_pred - alpha_m * a if alpha_m != 0.0 else a0 * u_pred
            v_hist = (
                a1 * u_pred - theta_f * v_pred - alpha_f * v
                if alpha_f != 0.0
                else (a1 * u_pred - v_pred)
            )
            p_pred = p + c_v_a * dp
            p_bar_pred = p + c_bar_1st * dp if rho_inf is not None else p_pred
            q_pred = q + c_v_a * dq
            q_bar_pred = q + c_bar_1st * dq if rho_inf is not None else q_pred
            if zeta is not None and dzeta is not None and b_ac is not None:
                zeta_pred = zeta + c_v_a * dzeta
                zeta_bar_pred = zeta + c_bar_1st * dzeta if rho_inf is not None else zeta_pred
                h_mem = (
                    np.sum(b_ac * zeta_bar_pred, axis=-1)
                    if aniso_p
                    else np.einsum("nl,ndl->nd", b_ac, zeta_bar_pred)
                )
            else:
                zeta_pred = None
                zeta_bar_pred = None
                h_mem = None

            # 2. Local history contributions (cancellation-free)
            q_hist0_loc: np.ndarray | None = None
            if n_q > 0:
                if (
                    aniso_p
                    and ops.q_pore_R is not None
                    and ops.q_m_vec is not None
                    and w_eff_loc is not None
                    and d_q_loc is not None
                ):
                    q_bpred_loc = np.einsum("nia,ni->na", ops.q_pore_R, q_bar_pred)
                    if h_mem is not None:
                        q_hist0_loc = w_eff_loc * (ops.q_m_vec * q_bpred_loc + kappa * h_mem)
                        dq_hist0_loc = w_eff_loc * (-d_q_loc * q_bpred_loc + h_mem)
                    else:
                        q_hist0_loc = w_eff_loc * (ops.q_m_vec * q_bpred_loc)
                        dq_hist0_loc = w_eff_loc * (-d_q_loc * q_bpred_loc)
                    q_hist0 = np.einsum("nia,na->ni", ops.q_pore_R, q_hist0_loc)
                    dq_hist0 = np.einsum("nia,na->ni", ops.q_pore_R, dq_hist0_loc)
                else:
                    assert w_eff is not None and d_q is not None
                    if h_mem is not None:
                        q_hist0 = w_eff[:, None] * (ops.q_m[:, None] * q_bar_pred + kappa * h_mem)
                        dq_hist0 = w_eff[:, None] * (-d_q[:, None] * q_bar_pred + h_mem)
                    else:
                        q_hist0 = w_eff[:, None] * (ops.q_m[:, None] * q_bar_pred)
                        dq_hist0 = w_eff[:, None] * (-d_q[:, None] * q_bar_pred)
            else:
                q_hist0 = dq_hist0 = np.empty((0, dim), dtype=np.float64)

            s_pdir_star = (
                theta_f * float(s_pdir[next_step]) + alpha_f * float(s_pdir[step])
                if (has_pdir and s_pdir is not None)
                else 0.0
            )

            # 3. Assemble RHS
            if ns_f > 0:
                if aniso_p and M_hat_mat_csr is not None:
                    Ru_full = (M_hat_mat_csr @ a_hist) + (D_u_tot @ v_hist)
                else:
                    assert M_hat_eff is not None
                    Ru_full = M_hat_eff * a_hist + (D_u_tot @ v_hist)
                if alpha_f != 0.0:
                    Ru_full -= alpha_f * (ops.K_u @ u)
                if model.F_u_vec is not None and s_u is not None:
                    su_n = float(s_u[step])
                    if su_n != 0.0:
                        Ru_full += su_n * model.F_u_vec
                if w_rf_poro is not None:
                    for d in range(dim):
                        np.add.at(
                            Ru_full, poro_s_nodes * dim + d, -w_rf_poro * dq_hist0[poro_pts, d]
                        )
                Ru = Ru_full[free_s]
                if has_pdir and lift_u_unit is not None and s_pdir_star != 0.0:
                    Ru = Ru + s_pdir_star * lift_u_unit
            else:
                Ru = np.empty(0, dtype=np.float64)

            xi_pred_list: list[np.ndarray] = []
            xi_bar_list: list[np.ndarray] = []
            if np_f > 0:
                Rp_full = c1 * ops.M_p_lump * p_bar_pred
                if N_u > 0:
                    ka_hist = kappa * a_hist
                    Rp_full += (B_eff_T @ ka_hist) + (B_tot_T @ (v_hist - ka_hist))
                for d in range(dim):
                    Rp_full += G_p_T[d] @ (ops.q_vol * q_hist0[:, d])
                if has_thermal:
                    for gi, (m_g, wt_c, _, _, _) in enumerate(th_groups_imp):
                        xi_pr = xi_th[gi] + c_v_a * dxi_th[gi]
                        xi_bpr = (
                            xi_th[gi] + c_bar_1st * dxi_th[gi] if rho_inf is not None else xi_pr
                        )
                        xi_pred_list.append(xi_pr)
                        xi_bar_list.append(xi_bpr)
                        Rp_full += m_g * np.sum(wt_c[:, None] * xi_bpr, axis=0)
                if model.F_p_vec is not None and s_p is not None:
                    sp_n = float(s_p[step])
                    if sp_n != 0.0:
                        Rp_full += sp_n * model.F_p_vec
                Rp = Rp_full[free_p]
                if has_pdir and lift_p_unit is not None and s_pdir_star != 0.0:
                    Rp = Rp + s_pdir_star * lift_p_unit
            else:
                Rp = np.empty(0, dtype=np.float64)

            # 4. Solve equilibrated symmetric system for (u_{n+1}, p_{n+1-alpha_f})
            if ns_f > 0 and np_f > 0:
                rhs = np.concatenate([Ru, -inv_a1 * Rp])
                sol = scale_vec * solve_fn(scale_vec * rhs)
                u_new = np.zeros(N_u, dtype=np.float64)
                u_new[free_s] = sol[:ns_f]
                p_star = np.zeros(N_p, dtype=np.float64)
                p_star[free_p] = sol[ns_f:]
            elif ns_f > 0:
                sol = scale_vec * solve_fn(scale_vec * Ru)
                u_new = np.zeros(N_u, dtype=np.float64)
                u_new[free_s] = sol
                p_star = np.zeros(N_p, dtype=np.float64)
            elif np_f > 0:
                sol = scale_vec * solve_fn(scale_vec * Rp)
                u_new = np.zeros(N_u, dtype=np.float64)
                p_star = np.zeros(N_p, dtype=np.float64)
                p_star[free_p] = sol
            else:
                u_new = np.zeros(N_u, dtype=np.float64)
                p_star = np.zeros(N_p, dtype=np.float64)

            if (
                has_pdir
                and model.pres_dir_idx is not None
                and model.pres_dir_vals is not None
                and s_pdir is not None
            ):
                p_star[model.pres_dir_idx] = model.pres_dir_vals * s_pdir_star

            # 5. Exact Newmark / Generalized-alpha state updates
            a_new = inv_beta_dt2 * (u_new - u_pred)
            a_star = theta_m * a_new + alpha_m * a if alpha_m != 0.0 else a_new
            v = v_pred + gdt * a_new
            a = a_new
            u = u_new

            p_new = (p_star - alpha_f * p) / theta_f if alpha_f != 0.0 else p_star
            if (
                has_pdir
                and model.pres_dir_idx is not None
                and model.pres_dir_vals is not None
                and s_pdir is not None
            ):
                p_new[model.pres_dir_idx] = model.pres_dir_vals * float(s_pdir[next_step])

            dp_new = np.zeros(N_p, dtype=np.float64)
            if np_f > 0:
                dp_new[free_p] = inv_gdt * (p_new[free_p] - p_pred[free_p])
            dp = dp_new
            p = p_new

            if has_thermal and xi_pred_list:
                for gi, (_, _, c_th_k, th_g, _) in enumerate(th_groups_imp):
                    xi_pr = xi_pred_list[gi]
                    xi_bpr = xi_bar_list[gi]
                    xi_star = c_th_k[:, None] * (xi_bpr + (kappa * th_g)[:, None] * p_star[None, :])
                    xi_new = (
                        (xi_star - alpha_f * xi_th[gi]) / theta_f if alpha_f != 0.0 else xi_star
                    )
                    dxi_th[gi] = inv_gdt * (xi_new - xi_pr)
                    xi_th[gi] = xi_new

            if n_q > 0:
                if (
                    aniso_p
                    and ops.q_pore_R is not None
                    and w_eff_loc is not None
                    and q_hist0_loc is not None
                ):
                    gp_all = np.column_stack([ops.G_p[d] @ p_star for d in range(dim)])
                    gp_loc = np.einsum("nia,ni->na", ops.q_pore_R, gp_all)
                    q_star_loc = q_hist0_loc - (kappa * w_eff_loc) * gp_loc
                    if len(poro_pts) > 0:
                        a_poro = a_star.reshape(model.n_solid_nodes, dim)[poro_s_nodes]
                        a_loc = np.einsum("nia,ni->na", ops.q_pore_R[poro_pts], a_poro)
                        q_star_loc[poro_pts] -= (
                            kappa * ops.q_rho_f[poro_pts, None] * w_eff_loc[poro_pts]
                        ) * a_loc
                    q_star = np.einsum("nia,na->ni", ops.q_pore_R, q_star_loc)
                    q_new = (q_star - alpha_f * q) / theta_f if alpha_f != 0.0 else q_star
                    dq = inv_gdt * (q_new - q_pred)
                    q = q_new
                    if (
                        zeta is not None
                        and zeta_pred is not None
                        and zeta_bar_pred is not None
                        and c_k is not None
                        and th_p is not None
                    ):
                        zeta_star = c_k * (zeta_bar_pred + (kappa * th_p) * q_star_loc[:, :, None])
                        zeta_new = (
                            (zeta_star - alpha_f * zeta) / theta_f if alpha_f != 0.0 else zeta_star
                        )
                        dzeta = inv_gdt * (zeta_new - zeta_pred)
                        zeta = zeta_new
                else:
                    assert w_eff is not None
                    q_star = q_hist0.copy()
                    for d in range(dim):
                        q_star[:, d] -= (kappa * w_eff) * (ops.G_p[d] @ p_star)
                        if len(poro_pts) > 0:
                            q_star[poro_pts, d] -= (
                                kappa * ops.q_rho_f[poro_pts] * w_eff[poro_pts]
                            ) * a_star[poro_s_nodes * dim + d]
                    q_new = (q_star - alpha_f * q) / theta_f if alpha_f != 0.0 else q_star
                    dq = inv_gdt * (q_new - q_pred)
                    q = q_new
                    if (
                        zeta is not None
                        and zeta_pred is not None
                        and zeta_bar_pred is not None
                        and c_k is not None
                        and th_p is not None
                    ):
                        zeta_star = c_k[:, None, :] * (
                            zeta_bar_pred + (kappa * th_p)[:, None, :] * q_star[:, :, None]
                        )
                        zeta_new = (
                            (zeta_star - alpha_f * zeta) / theta_f if alpha_f != 0.0 else zeta_star
                        )
                        dzeta = inv_gdt * (zeta_new - zeta_pred)
                        zeta = zeta_new

            need_vtk = (
                active_vtk is not None
                and snap_every > 0
                and (next_step % snap_every == 0 or next_step == n_steps)
            )
            if (
                next_step % report_every == 0 or next_step == n_steps or need_vtk
            ) and not _poro_state_finite(u, v, p, q):
                raise NonFiniteStateError(
                    f"Non-finite poroelastic implicit state at step {next_step}/{n_steps}"
                )
            if next_step % stride == 0:
                _record_implicit_sample(model, sample_idx, u, v, p, q, histories)
                sample_idx += 1
            if need_vtk:
                _write_implicit_vtk(model, active_vtk, next_step, next_step * dt_val, u, v, p)

        loop_seconds = pytime.perf_counter() - t0
    if not all(all_finite_history(h) for h in histories):
        raise NonFiniteStateError("Poroelastic implicit solver produced non-finite sensor history")
    final_solver_desc = adaptive_solver.description if adaptive_solver is not None else solver_desc
    fallbacks: list[str] = []
    if str(cfg.get("precision", "double")) != "double":
        fallbacks.append(
            "precision='single' is ignored by poroelastic implicit solver; running float64"
        )
    if str(cfg.get("device", "auto")) not in ("auto", "cpu"):
        fallbacks.append(
            f"device={cfg.get('device')!r} is ignored by poroelastic implicit solver; running SciPy CPU"
        )
    if adaptive_solver is not None:
        fallbacks.extend(adaptive_solver.fallbacks)
    times = np.arange(n_samples, dtype=np.float64) * (stride * dt_val)
    runtime = {
        "solver": "implicit",
        "engine": "poro_implicit_generalized_alpha"
        if rho_inf is not None
        else "poro_implicit_newmark",
        "integrator": "generalized_alpha" if rho_inf is not None else "newmark_gamma",
        "linear_solver": final_solver_desc,
        "device": "cpu",
        "precision": "double",
        "dt": dt_val,
        "beta": beta,
        "gamma": gamma,
        "rho_inf": rho_inf,
        "alpha_m": alpha_m,
        "alpha_f": alpha_f,
        "steps": n_steps,
        "n_steps": n_steps,
        "sample_stride": stride,
        "jkd_pole_groups": len(model.jkd_groups),
        "poroelastic": True,
        "fallbacks": fallbacks,
    }
    return package_solve_result(
        model,
        times=times,
        histories=histories,
        dt=dt_val,
        n_steps=n_steps,
        setup_seconds=setup_seconds,
        loop_seconds=loop_seconds,
        runtime=runtime,
    )
