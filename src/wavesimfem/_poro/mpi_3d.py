"""3D Cartesian (Px, Pz) MPI domain decomposition for Biot poroelasticity (CPU & CUDA).

Reuses WaveSimFEM's :class:`CartesianDecomp3D`, :class:`LocalMPIComm`, and exact
2-pass ``x``-then-``z`` additive seam halo exchanges. Element-local Darcy velocity
``q`` and JKD diffusive memory poles ``zeta_k`` remain strictly local to each rank;
only continuous solid residuals (3 components) and pressure residuals (1 component)
exchange shared seam faces, giving exact machine-precision parity with 1-rank runs.
"""

from __future__ import annotations

import math
import time as pytime
from types import SimpleNamespace
from typing import Any

import numpy as np

from wavesimfem._poro.explicit import (
    _build_source_tables,
    _invert_spd_batch,
    _null_context,
    _StructuredMFBackend,
    _ThermalPoroState,
)
from wavesimfem._poro.model import _build_structured_poro_model
from wavesimfem._publishing import (
    MatrixFreeAcousticResult,
    MatrixFreeSolveResult,
    package_solve_result,
)
from wavesimfem.device import DeviceInfo
from wavesimfem.errors import NonFiniteStateError, StabilityBoundError
from wavesimfem.materials import compute_mesh_layout, sampled_time_grid
from wavesimfem.matrix_free._mpi.decomp import CartesianDecomp3D
from wavesimfem.matrix_free._mpi.halo import (
    _halo_exchange_add_gpu,
    _halo_exchange_add_gpu_many,
    _halo_exchange_add_host,
    _halo_exchange_add_host_many,
)
from wavesimfem.reporting import log
from wavesimfem.storage import HistoryStore, all_finite_history
from wavesimfem.units import fmt_time


def _halo_add_1(
    arr: Any, decomp: CartesianDecomp3D, comm: Any, *, is_gpu: bool, cuda_aware: bool
) -> None:
    if decomp.size <= 1 or arr.size == 0:
        return
    if is_gpu:
        _halo_exchange_add_gpu(arr, decomp, comm, cuda_aware=cuda_aware)
    else:
        _halo_exchange_add_host(arr, decomp, comm)


def _halo_add_many(
    arrs: list[Any],
    decomp: CartesianDecomp3D,
    comm: Any,
    *,
    is_gpu: bool,
    cuda_aware: bool,
    scratch: dict[tuple[Any, ...], Any] | None = None,
) -> None:
    if decomp.size <= 1 or not arrs:
        return
    if is_gpu:
        _halo_exchange_add_gpu_many(arrs, decomp, comm, cuda_aware=cuda_aware, scratch=scratch)
    else:
        _halo_exchange_add_host_many(arrs, decomp, comm)


def _halo_add_vec3_flat(
    arr_flat: Any,
    ny: int,
    nz: int,
    nx: int,
    decomp: CartesianDecomp3D,
    comm: Any,
    *,
    is_gpu: bool,
    cuda_aware: bool,
    scratch: dict[tuple[Any, ...], Any] | None = None,
) -> None:
    """In-place 2-pass additive seam halo exchange on ``(ny*nz*nx, 3)`` array."""
    if decomp.size <= 1 or ny == 0:
        return
    view = arr_flat.reshape(ny, nz, nx, 3)
    comps = [view[..., 0].copy(), view[..., 1].copy(), view[..., 2].copy()]
    _halo_add_many(comps, decomp, comm, is_gpu=is_gpu, cuda_aware=cuda_aware, scratch=scratch)
    view[..., 0] = comps[0]
    view[..., 1] = comps[1]
    view[..., 2] = comps[2]


def _global_seeded_field_3d(
    ny: int,
    decomp: CartesianDecomp3D,
    n_comp: int,
    seed_offset: int,
) -> np.ndarray:
    """Deterministic globally consistent random initial vector identical on shared seams."""
    Nx_g = decomp.Nx_global
    Nz_g = decomp.Nz_global
    ix_loc = (decomp.ix0 + np.arange(decomp.Nx_loc, dtype=np.int64)) % Nx_g
    iz_loc = (decomp.iz0 + np.arange(decomp.Nz_loc, dtype=np.int64)) % Nz_g
    iy_loc = np.arange(ny, dtype=np.int64)
    # Deterministic hash in [-1, 1] per global node index -> seam-identical across ranks
    gid = (
        (iy_loc[:, None, None] * Nz_g + iz_loc[None, :, None]) * Nx_g + ix_loc[None, None, :]
    ).astype(np.uint64)
    if n_comp == 1:
        x = (gid + np.uint64(seed_offset)) * np.uint64(6364136223846793005) + np.uint64(
            1442695040888963407
        )
        x ^= x >> np.uint64(33)
        return ((x.astype(np.float64) / float(1 << 64)) * 2.0 - 1.0).ravel()
    out = np.empty((ny * decomp.Nz_loc * decomp.Nx_loc, n_comp), dtype=np.float64)
    for c in range(n_comp):
        x = (gid * np.uint64(n_comp) + np.uint64(c + seed_offset)) * np.uint64(
            6364136223846793005
        ) + np.uint64(1442695040888963407)
        x ^= x >> np.uint64(33)
        out[:, c] = ((x.astype(np.float64) / float(1 << 64)) * 2.0 - 1.0).ravel()
    return out


def solve_poro_mpi_3d(
    cfg_dict: dict[str, Any],
    summary: dict[str, Any],
    decomp: CartesianDecomp3D,
    wcomm: Any,
    *,
    dev: DeviceInfo,
    cuda_aware: bool,
    fallbacks: list[str],
    history_store: HistoryStore | None = None,
    quiet: bool = False,
) -> MatrixFreeSolveResult | MatrixFreeAcousticResult:
    """Solve a 3D layered Biot poroelastic model across ``P = Px * Pz`` MPI ranks."""
    t_setup = pytime.perf_counter()
    rank = wcomm.Get_rank()
    size = wcomm.Get_size()
    prec = str(cfg_dict.get("precision", "double")).strip().lower()
    is_gpu = bool(dev.is_gpu)
    if is_gpu:
        import cupy as cp

        xp: Any = cp
        dtype: Any = cp.float32 if prec == "single" else cp.float64
        dev_id = int(dev.device.split(":", 1)[1]) if ":" in dev.device else 0
    else:
        xp = np
        dtype = np.float32 if prec == "single" else np.float64
        dev_id = -1

    layout = compute_mesh_layout(cfg_dict, summary)
    model = _build_structured_poro_model(cfg_dict, summary, decomp=decomp)
    assert model.mf_data is not None
    mf = model.mf_data
    Ny_s, Ny_f = mf.Ny_s, mf.Ny_f
    Nz_l, Nx_l = mf.Nz, mf.Nx

    # Multiplicity weights (0.5 on shared seam faces, 0.25 on 4-way corner edges)
    mult_x = np.ones(Nx_l, dtype=np.float64)
    if decomp.nbr_xm >= 0:
        mult_x[0] = 0.5
    if decomp.nbr_xp >= 0:
        mult_x[-1] = 0.5
    mult_z = np.ones(Nz_l, dtype=np.float64)
    if decomp.nbr_zm >= 0:
        mult_z[0] = 0.5
    if decomp.nbr_zp >= 0:
        mult_z[-1] = 0.5
    w_mult_2d = mult_z[:, None] * mult_x[None, :]

    # Exact global active DOF counts via multiplicity-weighted Allreduce
    loc_s_dofs = float(np.sum(mf.free_s_grid * w_mult_2d[None, :, :, None])) if Ny_s > 0 else 0.0
    loc_p_dofs = float(np.sum(mf.free_p_grid * w_mult_2d[None, :, :])) if Ny_f > 0 else 0.0
    glob_dofs = np.asarray(
        wcomm.allreduce_sum(np.array([loc_s_dofs, loc_p_dofs], dtype=np.float64))
    )
    n_s_glob = round(float(glob_dofs[0]))
    n_p_glob = round(float(glob_dofs[1]))

    ctx = xp.cuda.Device(dev_id) if is_gpu else _null_context()
    with ctx:
        bk = _StructuredMFBackend(model, xp, is_gpu=is_gpu, dtype=dtype)
        halo_scratch: dict[tuple[Any, ...], Any] = {}
        w_mult_s = xp.asarray(
            np.broadcast_to(w_mult_2d[None, :, :], (Ny_s, Nz_l, Nx_l)).ravel(), dtype=dtype
        )
        w_mult_p = xp.asarray(
            np.broadcast_to(w_mult_2d[None, :, :], (Ny_f, Nz_l, Nx_l)).ravel(), dtype=dtype
        )

        # Halo-exchange additive global masses, damping, forcing, and global seam area weights
        if Ny_s > 0:
            m_u_g = bk.M_u_rho.reshape(Ny_s, Nz_l, Nx_l)
            m_sp_g = bk.M_u_sp.reshape(Ny_s, Nz_l, Nx_l)
            _halo_add_1(m_u_g, decomp, wcomm, is_gpu=is_gpu, cuda_aware=cuda_aware)
            _halo_add_1(m_sp_g, decomp, wcomm, is_gpu=is_gpu, cuda_aware=cuda_aware)
        if Ny_f > 0:
            _halo_add_1(bk.M_p_lump, decomp, wcomm, is_gpu=is_gpu, cuda_aware=cuda_aware)
            _halo_add_1(bk.D_p_diag, decomp, wcomm, is_gpu=is_gpu, cuda_aware=cuda_aware)
            if bk.M_p_th_by_grp is not None:
                for g_i in range(bk.M_p_th_by_grp.shape[0]):
                    _halo_add_1(
                        bk.M_p_th_by_grp[g_i].reshape(Ny_f, Nz_l, Nx_l),
                        decomp,
                        wcomm,
                        is_gpu=is_gpu,
                        cuda_aware=cuda_aware,
                    )

        w_area_glob = bk._w_area.reshape(1, Nz_l, Nx_l).copy()
        _halo_add_1(w_area_glob, decomp, wcomm, is_gpu=is_gpu, cuda_aware=cuda_aware)
        w_area_glob_flat = w_area_glob.ravel()

        F_u = (
            xp.asarray(model.F_u_vec.reshape(model.n_solid_nodes, 3), dtype=dtype)
            if model.F_u_vec is not None
            else None
        )
        if F_u is not None and Ny_s > 0:
            _halo_add_vec3_flat(
                F_u,
                Ny_s,
                Nz_l,
                Nx_l,
                decomp,
                wcomm,
                is_gpu=is_gpu,
                cuda_aware=cuda_aware,
                scratch=halo_scratch,
            )
            F_u = F_u * bk.free_s.reshape(model.n_solid_nodes, 3)

        F_p = xp.asarray(model.F_p_vec, dtype=dtype) if model.F_p_vec is not None else None
        if F_p is not None and Ny_f > 0:
            _halo_add_1(
                F_p.reshape(Ny_f, Nz_l, Nx_l), decomp, wcomm, is_gpu=is_gpu, cuda_aware=cuda_aware
            )
            F_p = F_p * bk.free_p.ravel()

        # Global MPI power-iteration spectral bounds (exact match to 1-rank)
        n_s = model.n_solid_nodes
        n_p = model.n_pressure_nodes
        free_s_2d = bk.free_s.reshape(n_s, 3)
        free_p_1d = bk.free_p.ravel()
        m_cell = bk._expand_p_y(bk._p_m)
        rf_cell = bk._expand_p_y(bk._p_rho_f)
        inv_m_cell = 1.0 / m_cell

        sub_inv_loc = xp.zeros(n_s, dtype=dtype)
        if n_s > 0 and n_p > 0 and len(bk._poro_pt_idx) > 0:
            sub_term = (bk._p_vol * (rf_cell * rf_cell) * inv_m_cell).ravel()[bk._poro_pt_idx]
            bk._scatter_add(sub_inv_loc, bk._poro_s_target, sub_term)
            _halo_add_1(
                sub_inv_loc.reshape(Ny_s, Nz_l, Nx_l),
                decomp,
                wcomm,
                is_gpu=is_gpu,
                cuda_aware=cuda_aware,
            )
        M_hat = bk.M_u_rho - sub_inv_loc
        inv_M_hat = xp.where(M_hat > 0.0, 1.0 / M_hat, 0.0)[:, None] * free_s_2d
        inv_M_p = xp.where(bk.M_p_lump.ravel() > 0.0, 1.0 / bk.M_p_lump.ravel(), 0.0) * free_p_1d

        u_e = (
            xp.asarray(_global_seeded_field_3d(Ny_s, decomp, 3, 17), dtype=dtype) * free_s_2d
            if n_s > 0
            else xp.zeros((0, 3), dtype=dtype)
        )
        p_e = (
            xp.asarray(_global_seeded_field_3d(Ny_f, decomp, 1, 91), dtype=dtype) * free_p_1d
            if n_p > 0
            else xp.zeros(0, dtype=dtype)
        )

        def _global_dot(u_a: Any, p_a: Any, u_b: Any, p_b: Any) -> float:
            loc_v = 0.0
            if n_s > 0:
                loc_v += float(xp.sum((w_mult_s * M_hat)[:, None] * u_a * u_b))
            if n_p > 0:
                loc_v += float(xp.sum(w_mult_p * bk.M_p_lump.ravel() * p_a * p_b))
            return float(wcomm.allreduce_sum(loc_v))

        nrm = math.sqrt(max(_global_dot(u_e, p_e, u_e, p_e), 1e-300))
        if nrm > 0.0:
            u_e, p_e = u_e / nrm, p_e / nrm

        lam_max = 0.0
        for _ in range(35):
            fu = -bk._solid_internal_and_biot(
                u_e, None, p_e, include_k=True, include_d=False, include_p=True
            )
            gp = bk._grad_scalar_p(p_e) if n_p > 0 else None
            if n_s > 0 and n_p > 0 and gp is not None and len(bk._poro_pt_idx) > 0:
                w_rf_invm = (bk._p_vol * rf_cell * inv_m_cell).ravel()[bk._poro_pt_idx]
                gp_poro = gp.reshape(-1, 3)[bk._poro_pt_idx]
                for d in range(3):
                    bk._scatter_add(fu[:, d], bk._poro_s_target, w_rf_invm * gp_poro[:, d])
            if n_s > 0:
                _halo_add_vec3_flat(
                    fu,
                    Ny_s,
                    Nz_l,
                    Nx_l,
                    decomp,
                    wcomm,
                    is_gpu=is_gpu,
                    cuda_aware=cuda_aware,
                    scratch=halo_scratch,
                )
            au = fu * inv_M_hat
            if n_p > 0 and gp is not None:
                aq = -gp * inv_m_cell[..., None]
                if n_s > 0 and len(bk._poro_pt_idx) > 0:
                    au_poro = au[bk._poro_s_target]
                    rf_invm_poro = xp.broadcast_to(
                        rf_cell * inv_m_cell, bk._cell_shape_p()
                    ).ravel()[bk._poro_pt_idx]
                    aq_flat = aq.reshape(-1, 3)
                    aq_flat[bk._poro_pt_idx] -= rf_invm_poro[:, None] * au_poro
                    aq = aq_flat.reshape(aq.shape)
                rp = -bk._biot_div_v_and_if(au) + bk._div_flux_p(bk._p_vol[..., None] * aq)
                _halo_add_1(
                    rp.reshape(Ny_f, Nz_l, Nx_l),
                    decomp,
                    wcomm,
                    is_gpu=is_gpu,
                    cuda_aware=cuda_aware,
                )
                ap = rp * inv_M_p
            else:
                ap = xp.zeros(0, dtype=dtype)
            lu, lp = -au, -ap
            rq = _global_dot(u_e, p_e, lu, lp)
            lam_max = max(lam_max, rq)
            nrm = math.sqrt(max(_global_dot(lu, lp, lu, lp), 1e-300))
            if nrm <= 1e-300:
                break
            u_e, p_e = lu / nrm, lp / nrm

        omega_max = math.sqrt(max(lam_max, 0.0)) * 1.02

        gamma_D = 0.0
        if n_s > 0 and (bk._s_Cv is not None or (bk.beta_sp > 0.0 and model.has_stiffness_sponge)):
            v_e = xp.asarray(_global_seeded_field_3d(Ny_s, decomp, 3, 211), dtype=dtype) * free_s_2d
            vn = math.sqrt(
                max(
                    _global_dot(v_e, xp.zeros(0, dtype=dtype), v_e, xp.zeros(0, dtype=dtype)),
                    1e-300,
                )
            )
            v_e = v_e / vn
            for _ in range(25):
                dv_e = bk._solid_internal_and_biot(
                    v_e, v_e, None, include_k=False, include_d=True, include_p=False
                )
                _halo_add_vec3_flat(
                    dv_e,
                    Ny_s,
                    Nz_l,
                    Nx_l,
                    decomp,
                    wcomm,
                    is_gpu=is_gpu,
                    cuda_aware=cuda_aware,
                    scratch=halo_scratch,
                )
                lv = dv_e * inv_M_hat
                rq_d = _global_dot(v_e, xp.zeros(0, dtype=dtype), lv, xp.zeros(0, dtype=dtype))
                gamma_D = max(gamma_D, rq_d)
                vn = math.sqrt(
                    max(
                        _global_dot(lv, xp.zeros(0, dtype=dtype), lv, xp.zeros(0, dtype=dtype)),
                        1e-300,
                    )
                )
                if vn <= 1e-300:
                    break
                v_e = lv / vn
            gamma_D *= 1.02

        if omega_max <= 0.0 and gamma_D <= 0.0:
            raise StabilityBoundError("MPI poroelastic operator has zero spectral radius")
        dt_limit = 4.0 / (math.sqrt(gamma_D * gamma_D + 4.0 * omega_max * omega_max) + gamma_D)
        cfl = float(cfg_dict.get("CFL") or 0.8)
        requested_dt = float(cfg_dict["dt"]) if cfg_dict.get("dt") is not None else cfl * dt_limit
        if requested_dt > dt_limit * (1.0 + 1e-12):
            raise StabilityBoundError(
                f"Requested dt={requested_dt:g} exceeds 3D MPI poroelastic stability limit {dt_limit:g}"
            )
        dt_val, n_steps, stride = sampled_time_grid(cfg_dict, layout, requested_dt)
        s_u, s_p, s_pdir = _build_source_tables(model, dt_val, n_steps)

        # Time-step-dependent Darcy, JKD, thermal JCA, and anisotropic pore CN coefficients
        dt_f = float(dt_val)
        half_dt = 0.5 * dt_f
        c_sh_p = bk._cell_shape_p()
        aniso_p = (
            bk.has_aniso_pores
            and bk._p_m_vec is not None
            and bk._p_b_vec is not None
            and bk._p_jkd_idx_vec is not None
            and bk._p_pore_R is not None
        )
        if aniso_p:
            assert (
                bk._p_m_vec is not None
                and bk._p_b_vec is not None
                and bk._p_jkd_idx_vec is not None
                and bk._p_pore_R is not None
            )
            m_loc_cell = bk._expand_p_y(bk._p_m_vec)
            b_loc_cell = bk._expand_p_y(bk._p_b_vec)
            if bk.max_poles > 0:
                w_p = bk._jkd_w_tab[bk._p_jkd_idx_vec]
                th_p = bk._jkd_th_tab[bk._p_jkd_idx_vec]
                c_k = 1.0 / (1.0 + half_dt * th_p)
                b_ac = bk._p_b_vec[:, :, :, None] * w_p * c_k
                b_eff_loc = bk._expand_p_y(bk._p_b_vec + xp.sum(b_ac, axis=-1))
                b_ac_exp = bk._expand_p_y(b_ac)
                zeta_a_exp = bk._expand_p_y(2.0 * c_k - 1.0)
                zeta_b_exp = bk._expand_p_y(1.0 - c_k)
                zeta = xp.zeros((*bk.q_shape, bk.max_poles), dtype=dtype)
            else:
                b_eff_loc = b_loc_cell
                zeta = b_ac_exp = zeta_a_exp = zeta_b_exp = None
            d_q_loc = b_eff_loc + (bk.alpha_sp * bk._p_gsp[..., None]) * m_loc_cell
            inv_m_eff_loc = 1.0 / (m_loc_cell + half_dt * d_q_loc)
            dt_inv_meff_loc = dt_f * inv_m_eff_loc
            rf_inv_meff_loc = rf_cell[..., None] * inv_m_eff_loc
            R_exp = bk._p_pore_R[:, None, None, None, None, None, :, :]

            sub_mat_loc = xp.zeros((n_s, 3, 3), dtype=dtype)
            if n_s > 0 and n_p > 0 and len(bk._poro_pt_idx) > 0:
                inv_m_glob = xp.sum(
                    (R_exp * inv_m_eff_loc[..., None, :])[..., :, None, :] * R_exp[..., None, :, :],
                    axis=-1,
                )
                sub_m = ((bk._p_vol * (rf_cell * rf_cell))[..., None, None] * inv_m_glob).reshape(
                    -1, 3, 3
                )[bk._poro_pt_idx]
                for i_d in range(3):
                    for j_d in range(3):
                        bk._scatter_add(
                            sub_mat_loc[:, i_d, j_d], bk._poro_s_target, sub_m[:, i_d, j_d]
                        )
                if decomp.size > 1:
                    s_comps = [
                        sub_mat_loc[:, i_d, j_d].reshape(Ny_s, Nz_l, Nx_l).copy()
                        for i_d in range(3)
                        for j_d in range(3)
                    ]
                    _halo_add_many(
                        s_comps,
                        decomp,
                        wcomm,
                        is_gpu=is_gpu,
                        cuda_aware=cuda_aware,
                        scratch=halo_scratch,
                    )
                    for idx_c, (i_d, j_d) in enumerate((i, j) for i in range(3) for j in range(3)):
                        sub_mat_loc[:, i_d, j_d] = s_comps[idx_c].ravel()
            eye3 = xp.eye(3, dtype=dtype)
            M_hat_mat = (bk.M_u_rho + half_dt * bk.M_u_sp)[:, None, None] * eye3[
                None, :, :
            ] - sub_mat_loc
            inv_M_hat_mat = _invert_spd_batch(M_hat_mat, free_s_2d, xp)
            R_poro = (
                xp.broadcast_to(R_exp, (*c_sh_p, 3, 3)).reshape(-1, 3, 3)[bk._poro_pt_idx]
                if (n_s > 0 and n_p > 0 and len(bk._poro_pt_idx) > 0)
                else None
            )
            rf_invm_loc_poro = (
                xp.broadcast_to(rf_inv_meff_loc, (*c_sh_p, 3)).reshape(-1, 3)[bk._poro_pt_idx]
                if (n_s > 0 and n_p > 0 and len(bk._poro_pt_idx) > 0)
                else None
            )
            d_q = dt_inv_meff = rf_inv_meff = inv_M_hat_eff = None
        else:
            b_cell = bk._expand_p_y(bk._p_b)
            if bk.max_poles > 0:
                w_p = bk._jkd_w_tab[bk._p_jkd_idx]
                th_p = bk._jkd_th_tab[bk._p_jkd_idx]
                c_k = 1.0 / (1.0 + half_dt * th_p)
                b_ac = bk._p_b[:, :, None] * w_p * c_k
                b_eff_cell = bk._expand_p_y(bk._p_b + xp.sum(b_ac, axis=-1))
                zeta_a_exp = (2.0 * c_k - 1.0)[:, None, None, :, None, None, None, :]
                zeta_b_exp = (1.0 - c_k)[:, None, None, :, None, None, None, :]
                b_ac_exp = b_ac[:, None, None, :, None, None, None, :]
                zeta = xp.zeros((*bk.q_shape, bk.max_poles), dtype=dtype)
            else:
                b_eff_cell = b_cell
                zeta = b_ac_exp = zeta_a_exp = zeta_b_exp = None

            d_q = b_eff_cell + (bk.alpha_sp * bk._p_gsp) * m_cell
            m_eff = m_cell + half_dt * d_q
            inv_m_eff = 1.0 / m_eff
            dt_inv_meff = dt_f * inv_m_eff
            rf_inv_meff = rf_cell * inv_m_eff

            sub_eff_loc = xp.zeros(n_s, dtype=dtype)
            if n_s > 0 and n_p > 0 and len(bk._poro_pt_idx) > 0:
                sub_eff = (bk._p_vol * (rf_cell * rf_cell) * inv_m_eff).ravel()[bk._poro_pt_idx]
                bk._scatter_add(sub_eff_loc, bk._poro_s_target, sub_eff)
                _halo_add_1(
                    sub_eff_loc.reshape(Ny_s, Nz_l, Nx_l),
                    decomp,
                    wcomm,
                    is_gpu=is_gpu,
                    cuda_aware=cuda_aware,
                )
            M_hat_eff = bk.M_u_rho + half_dt * bk.M_u_sp - sub_eff_loc
            inv_M_hat_eff = xp.where(M_hat_eff > 0.0, 1.0 / M_hat_eff, 0.0)[:, None] * free_s_2d
            d_q_loc = dt_inv_meff_loc = R_exp = inv_M_hat_mat = R_poro = rf_invm_loc_poro = None

        th_state = _ThermalPoroState(model.thermal_groups, bk.M_p_th_by_grp, dt_f, xp, dtype)
        mp_1d = bk.M_p_lump.ravel()
        dp_1d = (
            bk.D_p_diag.ravel() + th_state.D_th_diag
            if (th_state.active and th_state.D_th_diag is not None)
            else bk.D_p_diag.ravel()
        )
        p_den = mp_1d + half_dt * dp_1d
        p_decay = xp.where(p_den > 0.0, (mp_1d - half_dt * dp_1d) / p_den, 0.0) * free_p_1d
        p_scale = xp.where(p_den > 0.0, dt_f / p_den, 0.0) * free_p_1d

        imp_pairs = []
        if mf.imp_interfaces:
            n_plane = Nz_l * Nx_l
            for pa_r, pb_r, ks in mf.imp_interfaces:
                ia = xp.arange(n_plane, dtype=xp.int64) + pa_r * n_plane
                ib = xp.arange(n_plane, dtype=xp.int64) + pb_r * n_plane
                wk = ks * w_area_glob_flat
                aaa = mp_1d[ia] + half_dt * (dp_1d[ia] + wk)
                abb = mp_1d[ib] + half_dt * (dp_1d[ib] + wk)
                aab = -half_dt * wk
                imp_pairs.append((ia, ib, wk, aaa, abb, aab, 1.0 / (aaa * abb - aab * aab)))

        pdir_idx = (
            xp.asarray(model.pres_dir_idx, dtype=xp.int64)
            if model.pres_dir_idx is not None and len(model.pres_dir_idx) > 0
            else None
        )
        pdir_vals = (
            xp.asarray(model.pres_dir_vals, dtype=dtype)
            if pdir_idx is not None and model.pres_dir_vals is not None
            else None
        )
        w_rf_poro = (
            (bk._p_vol * rf_cell).ravel()[bk._poro_pt_idx]
            if (n_s > 0 and n_p > 0 and len(bk._poro_pt_idx) > 0)
            else None
        )
        rf_invm_poro = (
            xp.broadcast_to(rf_inv_meff, c_sh_p).ravel()[bk._poro_pt_idx]
            if (not aniso_p and n_s > 0 and n_p > 0 and len(bk._poro_pt_idx) > 0)
            else None
        )

        setup_seconds = pytime.perf_counter() - t_setup
        if rank == 0 and not quiet:
            log(
                f"  3D MPI Poroelastic ({decomp.px}x{decomp.pz} = {size} ranks, Q{mf.degree}, "
                f"{'CUDA-aware' if cuda_aware else 'staged'}): {n_s_glob:,} solid + {n_p_glob:,} pressure DOFs, "
                f"dt={fmt_time(dt_val)}, {n_steps} steps on {dev.summary()}"
            )

        n_samples = n_steps // stride + 1
        n_sens = len(model.sensor_coords)
        n_comp = 1 if model.observable == "pressure" else 3
        histories = [
            (
                history_store.zeros((n_samples, n_sens), dtype=np.float64)
                if (history_store is not None and rank == 0)
                else np.zeros((n_samples, n_sens), dtype=np.float64)
            )
            for _ in range(n_comp)
        ]

        u = xp.zeros((n_s, 3), dtype=dtype)
        v = xp.zeros((n_s, 3), dtype=dtype)
        p = xp.zeros(n_p, dtype=dtype)
        q = xp.zeros(bk.q_shape, dtype=dtype) if n_p > 0 else None

        def _kick_vq(
            step_idx: int,
            u_st: Any,
            v_st: Any,
            p_st: Any,
            q_st: Any | None,
            zeta_st: Any | None,
            update_zeta: bool,
        ) -> tuple[Any, Any | None, Any | None]:
            if n_s > 0:
                rhs_loc = -dt_f * bk._solid_internal_and_biot(
                    u_st, v_st, p_st, include_k=True, include_d=True, include_p=True
                )
            else:
                rhs_loc = None

            q_loc: Any = None
            dq_star_loc: Any = None
            if n_p > 0 and q_st is not None:
                gp = bk._grad_scalar_p(p_st)
                if (
                    aniso_p
                    and R_exp is not None
                    and dt_inv_meff_loc is not None
                    and d_q_loc is not None
                ):
                    gp_loc = xp.sum(R_exp * gp[..., :, None], axis=-2)
                    q_loc = xp.sum(R_exp * q_st[..., :, None], axis=-2)
                    if zeta_st is not None and b_ac_exp is not None:
                        h_mem_loc = xp.sum(b_ac_exp * zeta_st, axis=-1)
                        dq_star_loc = dt_inv_meff_loc * (-gp_loc - d_q_loc * q_loc + h_mem_loc)
                    else:
                        dq_star_loc = dt_inv_meff_loc * (-gp_loc - d_q_loc * q_loc)
                    dq_star = xp.sum(R_exp * dq_star_loc[..., None, :], axis=-1)
                else:
                    assert dt_inv_meff is not None and d_q is not None
                    if zeta_st is not None and b_ac_exp is not None:
                        h_mem = xp.sum(b_ac_exp * zeta_st, axis=-1)
                        dq_star = dt_inv_meff[..., None] * (-gp - d_q[..., None] * q_st + h_mem)
                    else:
                        dq_star = dt_inv_meff[..., None] * (-gp - d_q[..., None] * q_st)
                if rhs_loc is not None and w_rf_poro is not None:
                    dqs_poro = dq_star.reshape(-1, 3)[bk._poro_pt_idx]
                    for d in range(3):
                        bk._scatter_add(
                            rhs_loc[:, d], bk._poro_s_target, -w_rf_poro * dqs_poro[:, d]
                        )
            else:
                dq_star = None

            if n_s > 0 and rhs_loc is not None:
                _halo_add_vec3_flat(
                    rhs_loc,
                    Ny_s,
                    Nz_l,
                    Nx_l,
                    decomp,
                    wcomm,
                    is_gpu=is_gpu,
                    cuda_aware=cuda_aware,
                    scratch=halo_scratch,
                )
                # Add already-global sponge & external forcing AFTER seam exchange
                rhs_v = rhs_loc - (dt_f * bk.M_u_sp)[:, None] * v_st
                if F_u is not None and s_u is not None:
                    su_n = float(s_u[step_idx])
                    if su_n != 0.0:
                        rhs_v = rhs_v + (dt_f * su_n) * F_u
                if aniso_p and inv_M_hat_mat is not None:
                    dv = xp.sum(inv_M_hat_mat * rhs_v[:, None, :], axis=-1)
                else:
                    dv = rhs_v * inv_M_hat_eff
                v_next = v_st + dv
            else:
                dv = None
                v_next = v_st

            if n_p > 0 and q_st is not None and dq_star is not None:
                if aniso_p and R_exp is not None and dq_star_loc is not None and q_loc is not None:
                    dq_loc = dq_star_loc
                    if dv is not None and R_poro is not None and rf_invm_loc_poro is not None:
                        dv_poro = dv[bk._poro_s_target]
                        dv_loc = xp.sum(R_poro * dv_poro[:, :, None], axis=-2)
                        dq_lflat = dq_loc.reshape(-1, 3)
                        dq_lflat[bk._poro_pt_idx] -= rf_invm_loc_poro * dv_loc
                        dq_loc = dq_lflat.reshape(dq_loc.shape)
                    q_next_loc = q_loc + dq_loc
                    q_next = xp.sum(R_exp * q_next_loc[..., None, :], axis=-1)
                    if (
                        update_zeta
                        and zeta_st is not None
                        and zeta_a_exp is not None
                        and zeta_b_exp is not None
                    ):
                        zeta_next = (
                            zeta_a_exp * zeta_st + zeta_b_exp * (q_next_loc + q_loc)[..., None]
                        )
                    else:
                        zeta_next = zeta_st
                else:
                    dq = dq_star
                    if dv is not None and rf_invm_poro is not None:
                        dv_poro = dv[bk._poro_s_target]
                        dq_flat = dq.reshape(-1, 3)
                        dq_flat[bk._poro_pt_idx] -= rf_invm_poro[:, None] * dv_poro
                        dq = dq_flat.reshape(dq.shape)
                    q_next = q_st + dq
                    if (
                        update_zeta
                        and zeta_st is not None
                        and zeta_a_exp is not None
                        and zeta_b_exp is not None
                    ):
                        zeta_next = zeta_a_exp * zeta_st + zeta_b_exp * (q_next + q_st)[..., None]
                    else:
                        zeta_next = zeta_st
            else:
                q_next = q_st
                zeta_next = zeta_st
            return v_next, q_next, zeta_next

        if pdir_idx is not None and pdir_vals is not None and s_pdir is not None:
            p[pdir_idx] = pdir_vals * float(s_pdir[0])
        bk._record_sample(0, u, v, v, p, q, q, histories)

        t0 = pytime.perf_counter()
        sample_idx = 1
        for step in range(n_steps):
            v_prev, q_prev = v, q
            v, q, zeta = _kick_vq(step, u, v_prev, p, q_prev, zeta, update_zeta=True)
            if step > 0 and step % stride == 0:
                bk._record_sample(sample_idx, u, v_prev, v, p, q_prev, q, histories)
                sample_idx += 1
            if n_s > 0:
                u = u + dt_f * v
            if n_p > 0 and q is not None:
                rp = -bk._biot_div_v_and_if(v) + bk._div_flux_p(bk._p_vol[..., None] * q)
                _halo_add_1(
                    rp.reshape(Ny_f, Nz_l, Nx_l),
                    decomp,
                    wcomm,
                    is_gpu=is_gpu,
                    cuda_aware=cuda_aware,
                )
                if F_p is not None and s_p is not None:
                    sp_n = float(s_p[step])
                    if sp_n != 0.0:
                        rp = rp + sp_n * F_p
                if th_state.active:
                    rp = rp + th_state.memory_rhs()
                p_old = p
                p = p_decay * p_old + p_scale * rp
                if imp_pairs:
                    for ia, ib, wk, aaa, abb, aab, inv_det in imp_pairs:
                        pa0, pb0 = p_old[ia], p_old[ib]
                        diff0 = pa0 - pb0
                        ra = (
                            (mp_1d[ia] - half_dt * dp_1d[ia]) * pa0
                            + dt_f * rp[ia]
                            - half_dt * wk * diff0
                        )
                        rb = (
                            (mp_1d[ib] - half_dt * dp_1d[ib]) * pb0
                            + dt_f * rp[ib]
                            + half_dt * wk * diff0
                        )
                        p[ia] = ((abb * ra - aab * rb) * inv_det) * free_p_1d[ia]
                        p[ib] = ((aaa * rb - aab * ra) * inv_det) * free_p_1d[ib]
                if pdir_idx is not None and pdir_vals is not None and s_pdir is not None:
                    p[pdir_idx] = pdir_vals * float(s_pdir[step + 1])
                if th_state.active:
                    th_state.update(p_old, p)

        if n_steps > 0 and n_steps % stride == 0:
            if model.observable in ("velocity", "darcy_velocity", "particle_velocity"):
                v_prev, q_prev = v, q
                v_end, q_end, _ = _kick_vq(n_steps, u, v_prev, p, q_prev, zeta, update_zeta=False)
            else:
                v_prev = v_end = v
                q_prev = q_end = q
            bk._record_sample(sample_idx, u, v_prev, v_end, p, q_prev, q_end, histories)

        if is_gpu:
            import cupy as cp

            cp.cuda.Stream.null.synchronize()
        loop_seconds = pytime.perf_counter() - t0

    # Reduce global sensor histories across ranks (each sensor owned by 1 rank; seam q averaged)
    glob_histories = [
        np.asarray(wcomm.allreduce_sum(np.asarray(h, dtype=np.float64)), dtype=np.float64)
        for h in histories
    ]
    if not all(all_finite_history(h) for h in glob_histories):
        raise NonFiniteStateError("Non-finite histories in 3D MPI poroelastic simulation")

    times = np.arange(n_samples, dtype=np.float64) * (stride * dt_val)
    runtime: dict[str, Any] = {
        "solver": "explicit",
        "engine": f"poro_mpi_3d_{'cuda' if is_gpu else 'cpu'}",
        "integrator": "poro_leapfrog_cn",
        "device": dev.device,
        "precision": prec,
        "quadrature": "gll",
        "mpi_ranks": size,
        "mpi_grid": [decomp.px, decomp.pz],
        "cuda_aware_mpi": cuda_aware,
        "fallbacks": list(fallbacks),
        "omega_max": omega_max,
        "damping_bound": gamma_D,
        "dt": dt_val,
        "dt_limit": dt_limit,
        "n_steps": n_steps,
        "sample_stride": stride,
        "jkd_pole_groups": len(model.jkd_groups),
        "poroelastic": True,
    }
    model.n_solid_dofs = n_s_glob
    model.n_fluid_dofs = n_p_glob
    res = package_solve_result(
        model,
        times=times,
        histories=glob_histories,
        dt=dt_val,
        n_steps=n_steps,
        setup_seconds=setup_seconds,
        loop_seconds=loop_seconds,
        runtime=runtime,
    )
    if rank == 0:
        res_any: Any = res
        res_any._mpi_model_meta = SimpleNamespace(
            cfg=cfg_dict,
            summary=summary,
            layout=layout,
            dim=3,
            is_unstructured=False,
            field_layout=model.field_layout,
            observable=model.observable,
            sensor_region=model.sensor_region,
            sensor_x=model.sensor_x,
            sensor_y=model.sensor_y,
            sensor_z=model.sensor_z,
            sensor_coords=model.sensor_coords,
            sensor_grid_shape=getattr(model, "sensor_grid_shape", None),
            load_y=model.load_y,
            ndofs_global=n_s_glob + n_p_glob,
            n_solid_dofs=n_s_glob,
            n_fluid_dofs=n_p_glob,
        )
    return res
