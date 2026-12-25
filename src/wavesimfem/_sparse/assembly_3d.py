"""Vectorized 3D structured sparse operator assembly."""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp

from wavesimfem._sparse.operators import (
    SparseWaveOperators,
    _asm_1d_data,
    _build_1d_pattern,
    _build_kron_maps,
)
from wavesimfem.matrix_free.model import _ref_1d_basis


def _build_1d_pattern_periodic(
    n_nodes: int, bases: np.ndarray, p1: int, periodic: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build sorted 1D CSR pattern ``(indptr, indices, coo_to_slot)`` with optional wrap."""
    if not periodic:
        return _build_1d_pattern(n_nodes, bases, p1)
    n_c = len(bases)
    if n_c == 0 or n_nodes == 0:
        return (
            np.zeros(n_nodes + 1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
        )
    a = np.arange(p1, dtype=np.int32)
    nodes = (bases[:, None] + a[None, :]) % np.int32(n_nodes)
    r = np.broadcast_to(nodes[:, :, None], (n_c, p1, p1)).ravel()
    c = np.broadcast_to(nodes[:, None, :], (n_c, p1, p1)).ravel()
    pat = sp.coo_matrix(
        (np.ones(len(r), dtype=np.float64), (r, c)), shape=(n_nodes, n_nodes)
    ).tocsr()
    pat.sort_indices()
    row_idx = np.repeat(np.arange(n_nodes, dtype=np.int64), np.diff(pat.indptr))
    pat_keys = row_idx * np.int64(n_nodes) + pat.indices.astype(np.int64)
    coo_keys = r.astype(np.int64) * np.int64(n_nodes) + c.astype(np.int64)
    slots = np.searchsorted(pat_keys, coo_keys)
    return pat.indptr.astype(np.int32, copy=False), pat.indices.astype(np.int32, copy=False), slots


def _build_1d_gll_weighted(
    deg: int, h: float, node_vals: np.ndarray, bases: np.ndarray, periodic: bool, n_nodes: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return collocated GLL 1D weighted ``(m, k, g, gt)`` per cell of shape ``(n_c, p1, p1)``."""
    from wavesimfem.materials import _gll_1d

    _, gll_w, d1 = _gll_1d(deg)
    p1 = deg + 1
    a = np.arange(p1, dtype=np.int32)
    idx = (
        (bases[:, None] + a[None, :]) % np.int32(n_nodes)
        if periodic
        else (bases[:, None] + a[None, :])
    )
    w_eff = node_vals[idx] * gll_w[None, :]  # (n_c, p1)
    sm = np.zeros((len(bases), p1, p1), dtype=np.float64)
    diag_i = np.arange(p1)
    sm[:, diag_i, diag_i] = h * w_eff
    sk = (1.0 / h) * np.einsum("eq,qa,qb->eab", w_eff, d1, d1)
    sg = w_eff[:, :, None] * d1[None, :, :]
    return sm, sk, sg, np.swapaxes(sg, -1, -2)


# IEEE-176 Voigt map from (comp p, deriv a) in {0=x, 1=y, 2=z} -> Voigt index 0..5
_VOIGT_IDX_3D = ((0, 5, 4), (5, 1, 3), (4, 3, 2))


def _eval_solid_3x3_bsr_3d(
    ip_3d: np.ndarray,
    idx_3d: np.ndarray,
    iy_m: np.ndarray,
    iz_m: np.ndarray,
    ix_m: np.ndarray,
    n_nodes: int,
    *,
    c_mats_y: np.ndarray,  # (ny_c, 6, 6)
    sl_y: np.ndarray,
    nnz_y: int,
    hy_c: np.ndarray,
    my_ref: np.ndarray,  # (ny_c, p1, p1) or (1, p1, p1)
    ky_ref: np.ndarray,
    gy_ref: np.ndarray,
    gyt_ref: np.ndarray,
    mz_d: np.ndarray,
    kz_d: np.ndarray,
    gz_d: np.ndarray,
    gzt_d: np.ndarray,
    mx_d: np.ndarray,
    kx_d: np.ndarray,
    gx_d: np.ndarray,
    gxt_d: np.ndarray,
) -> sp.csr_matrix:
    """Assemble a full 21-Voigt 3D solid CSR matrix via exact separable 1D Kronecker products."""
    nnz_3d = len(idx_3d)
    if nnz_3d == 0 or n_nodes == 0:
        return sp.csr_matrix((3 * n_nodes, 3 * n_nodes), dtype=np.float64)

    nc = len(hy_c)
    blocks = np.zeros((nnz_3d, 3, 3), dtype=np.float64)

    # 9 derivative pairs (a, b) with a, b in {0=x, 1=y, 2=z}:
    # Test derivative a, trial derivative b -> (y_op, z_vec, x_vec)
    # y_op in ('m', 'k', 'g', 'gt') with scale (hy, 1/hy, 1, 1)
    pair_specs = (
        (0, 0, "m", mz_d[iz_m] * kx_d[ix_m]),
        (1, 1, "k", mz_d[iz_m] * mx_d[ix_m]),
        (2, 2, "m", kz_d[iz_m] * mx_d[ix_m]),
        (1, 2, "gt", gz_d[iz_m] * mx_d[ix_m]),
        (2, 1, "g", gzt_d[iz_m] * mx_d[ix_m]),
        (0, 2, "m", gz_d[iz_m] * gxt_d[ix_m]),
        (2, 0, "m", gzt_d[iz_m] * gx_d[ix_m]),
        (0, 1, "g", mz_d[iz_m] * gxt_d[ix_m]),
        (1, 0, "gt", mz_d[iz_m] * gx_d[ix_m]),
    )
    y_scaled = {
        "m": hy_c[:, None, None] * my_ref,
        "k": (1.0 / hy_c)[:, None, None] * ky_ref,
        "g": np.broadcast_to(gy_ref, (nc, gy_ref.shape[-2], gy_ref.shape[-1])),
        "gt": np.broadcast_to(gyt_ref, (nc, gyt_ref.shape[-2], gyt_ref.shape[-1])),
    }

    for a, b, y_kind, zx_e in pair_specs:
        y_base = y_scaled[y_kind]
        for p in range(3):
            vp = _VOIGT_IDX_3D[p][a]
            for q in range(3):
                vq = _VOIGT_IDX_3D[q][b]
                coeff = c_mats_y[:, vp, vq]
                if not np.any(coeff != 0.0):
                    continue
                y_d = _asm_1d_data(sl_y, nnz_y, coeff[:, None, None] * y_base, nc)
                blocks[:, p, q] += y_d[iy_m] * zx_e

    out = sp.bsr_matrix((blocks, idx_3d, ip_3d), shape=(3 * n_nodes, 3 * n_nodes)).tocsr()
    out.eliminate_zeros()
    return out


def _assemble_3d_solid_term(
    model: Any,
    cells: np.ndarray,
    c_mats: np.ndarray,  # (len(cells), 6, 6)
    *,
    y_mats: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    z_pat: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    x_pat: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> sp.csr_matrix:
    """Helper assembling one separable 3D solid Kronecker block on ``cells``."""
    n_nodes = model.Ny_s * model.Nz * model.Nx
    if len(cells) == 0 or n_nodes == 0:
        return sp.csr_matrix((3 * n_nodes, 3 * n_nodes), dtype=np.float64)
    p1 = model.degree + 1
    ip_y, idx_y, sl_y = _build_1d_pattern(model.Ny_s, model.s_cell_node_base[cells], p1)
    ip_z, idx_z, mz_d, kz_d, gz_d, gzt_d = z_pat
    ip_x, idx_x, mx_d, kx_d, gx_d, gxt_d = x_pat
    ip_zx, idx_zx, iz2, ix2 = _build_kron_maps(ip_z, idx_z, ip_x, idx_x, model.Nx)
    ip_3d, idx_3d, iy_m, izx_m = _build_kron_maps(ip_y, idx_y, ip_zx, idx_zx, model.Nz * model.Nx)
    return _eval_solid_3x3_bsr_3d(
        ip_3d,
        idx_3d,
        iy_m,
        iz2[izx_m],
        ix2[izx_m],
        n_nodes,
        c_mats_y=c_mats,
        sl_y=sl_y,
        nnz_y=len(idx_y),
        hy_c=model.s_cell_hy[cells],
        my_ref=y_mats[0],
        ky_ref=y_mats[1],
        gy_ref=y_mats[2],
        gyt_ref=y_mats[3],
        mz_d=mz_d,
        kz_d=kz_d,
        gz_d=gz_d,
        gzt_d=gzt_d,
        mx_d=mx_d,
        kx_d=kx_d,
        gx_d=gx_d,
        gxt_d=gxt_d,
    )


def _assemble_3d_fluid_term(
    model: Any,
    cells: np.ndarray,
    *,
    y_m_data: np.ndarray,
    y_k_data: np.ndarray,
    ip_y: np.ndarray,
    idx_y: np.ndarray,
    z_pat: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    x_pat: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> sp.csr_matrix:
    """Helper assembling one separable 3D fluid Kronecker stiffness/beta-sponge block."""
    n_all = model.n_fluid_all_dofs
    if len(cells) == 0 or n_all == 0:
        return sp.csr_matrix((n_all, n_all), dtype=np.float64)
    ip_z, idx_z, mz_d, kz_d = z_pat
    ip_x, idx_x, mx_d, kx_d = x_pat
    ip_zx, idx_zx, iz2, ix2 = _build_kron_maps(ip_z, idx_z, ip_x, idx_x, model.Nx)
    ip_3d, idx_3d, iy_m, izx_m = _build_kron_maps(ip_y, idx_y, ip_zx, idx_zx, model.Nz * model.Nx)
    iz_m = iz2[izx_m]
    ix_m = ix2[izx_m]
    vals = y_m_data[iy_m] * (mz_d[iz_m] * kx_d[ix_m] + kz_d[iz_m] * mx_d[ix_m]) + y_k_data[iy_m] * (
        mz_d[iz_m] * mx_d[ix_m]
    )
    out = sp.csr_matrix((vals, idx_3d, ip_3d), shape=(n_all, n_all))
    out.eliminate_zeros()
    return out


def assemble_sparse_operators_3d(model: Any) -> SparseWaveOperators:
    """Assemble exact 3D SciPy CSR wave operators from a :class:`StructuredWaveModel3D` (``degree <= 2``)."""
    from wavesimfem.constitutive_3d import voigt21_to_matrix
    from wavesimfem.matrix_free.model_3d import node_coordinates_3d

    deg = int(model.degree)
    if deg > 2:
        raise ValueError(
            f"3D structured CSR operator assembly is capped at degree <= 2 (got degree={deg}) "
            "due to O(p^9) 3D fill-in; use engine='matrix_free' for 3D Q3-Q5."
        )
    p1 = deg + 1
    nx, nz = model.nx, model.nz
    Nx, Nz = model.Nx, model.Nz
    hx, hz = model.hx, model.hz
    _, _, m1, k1, g1 = _ref_1d_basis(deg, model.quadrature)
    g1t = g1.T

    # Shared 1D x and z operators (periodic-aware)
    x_bases = np.arange(nx, dtype=np.int32) * np.int32(deg)
    z_bases = np.arange(nz, dtype=np.int32) * np.int32(deg)
    ip_x, idx_x, sl_x = _build_1d_pattern_periodic(Nx, x_bases, p1, model.periodic_x)
    ip_z, idx_z, sl_z = _build_1d_pattern_periodic(Nz, z_bases, p1, model.periodic_z)
    nnz_x, nnz_z = len(idx_x), len(idx_z)

    mx_d = _asm_1d_data(sl_x, nnz_x, hx * m1, nx)
    kx_d = _asm_1d_data(sl_x, nnz_x, (1.0 / hx) * k1, nx)
    gx_d = _asm_1d_data(sl_x, nnz_x, g1, nx)
    gxt_d = _asm_1d_data(sl_x, nnz_x, g1t, nx)

    mz_d = _asm_1d_data(sl_z, nnz_z, hz * m1, nz)
    kz_d = _asm_1d_data(sl_z, nnz_z, (1.0 / hz) * k1, nz)
    gz_d = _asm_1d_data(sl_z, nnz_z, g1, nz)
    gzt_d = _asm_1d_data(sl_z, nnz_z, g1t, nz)

    x_pat = (ip_x, idx_x, mx_d, kx_d, gx_d, gxt_d)
    z_pat = (ip_z, idx_z, mz_d, kz_d, gz_d, gzt_d)

    # Precompute weighted x- and z-sponge 1D patterns if needed
    alpha, beta = float(model.alpha_sp), float(model.beta_sp)
    gx_cols = np.flatnonzero(model.col_has_gx)
    gz_cols = np.flatnonzero(model.col_has_gz)
    x_sp_pat = z_sp_pat = None
    if beta != 0.0 and len(gx_cols) > 0:
        xb_g = gx_cols.astype(np.int32) * np.int32(deg)
        ip_xs, idx_xs, sl_xs = _build_1d_pattern_periodic(Nx, xb_g, p1, model.periodic_x)
        smx, skx, sgx, sgxt = _build_1d_gll_weighted(
            deg, hx, model.gx_node, xb_g, model.periodic_x, Nx
        )
        n_gx, nnz_xs = len(gx_cols), len(idx_xs)
        x_sp_pat = (
            ip_xs,
            idx_xs,
            _asm_1d_data(sl_xs, nnz_xs, smx, n_gx),
            _asm_1d_data(sl_xs, nnz_xs, skx, n_gx),
            _asm_1d_data(sl_xs, nnz_xs, sgx, n_gx),
            _asm_1d_data(sl_xs, nnz_xs, sgxt, n_gx),
        )
    if beta != 0.0 and len(gz_cols) > 0:
        zb_g = gz_cols.astype(np.int32) * np.int32(deg)
        ip_zs, idx_zs, sl_zs = _build_1d_pattern_periodic(Nz, zb_g, p1, model.periodic_z)
        smz, skz, sgz, sgzt = _build_1d_gll_weighted(
            deg, hz, model.gz_node, zb_g, model.periodic_z, Nz
        )
        n_gz, nnz_zs = len(gz_cols), len(idx_zs)
        z_sp_pat = (
            ip_zs,
            idx_zs,
            _asm_1d_data(sl_zs, nnz_zs, smz, n_gz),
            _asm_1d_data(sl_zs, nnz_zs, skz, n_gz),
            _asm_1d_data(sl_zs, nnz_zs, sgz, n_gz),
            _asm_1d_data(sl_zs, nnz_zs, sgzt, n_gz),
        )

    # --- Solid 3D operators (full -> restrict to free_s_idx) ---
    ns_all = model.n_solid_all_dofs
    fs = model.free_s_idx
    if ns_all > 0:
        ms_node = (
            model.wy_s[:, None, None] * model.wz[None, :, None] * model.wx[None, None, :]
        ).ravel()
        M_s_lump_full = np.repeat(ms_node, 3)
        if model.quadrature == "gll":
            M_s_full = sp.diags(M_s_lump_full, format="csr")
        else:
            ip_ys, idx_ys, sl_ys = _build_1d_pattern(model.Ny_s, model.s_cell_node_base, p1)
            my_rho = _asm_1d_data(
                sl_ys,
                len(idx_ys),
                (model.s_cell_rho * model.s_cell_hy)[:, None, None] * m1[None],
                model.ny_s_cells,
            )
            ip_zx, idx_zx, iz2, ix2 = _build_kron_maps(ip_z, idx_z, ip_x, idx_x, Nx)
            ip_3d, idx_3d, iy_m, izx_m = _build_kron_maps(ip_ys, idx_ys, ip_zx, idx_zx, Nz * Nx)
            m_sc = sp.csr_matrix(
                (my_rho[iy_m] * mz_d[iz2[izx_m]] * mx_d[ix2[izx_m]], idx_3d, ip_3d),
                shape=(ns_all // 3, ns_all // 3),
            )
            M_s_full = sp.kron(m_sc, sp.eye(3, format="csr"), format="csr")

        all_s_cells = np.arange(model.ny_s_cells, dtype=np.int64)
        c_mats_all = np.array([voigt21_to_matrix(v) for v in model.s_cell_D], dtype=np.float64)
        y_unit = (m1[None], k1[None], g1[None], g1t[None])
        K_s_full = _assemble_3d_solid_term(
            model, all_s_cells, c_mats_all, y_mats=y_unit, z_pat=z_pat, x_pat=x_pat
        )

        d_parts_s: list[sp.csr_matrix] = []
        if model.solid_has_damping:
            # 1. Exact diagonal alpha-sponge in collocated GLL
            if alpha != 0.0:
                g_tot = (
                    model.s_gy_node[:, None, None]
                    + model.gz_node[None, :, None]
                    + model.gx_node[None, None, :]
                ).ravel()
                if np.any(g_tot != 0.0):
                    d_parts_s.append(sp.diags(alpha * np.repeat(g_tot * ms_node, 3), format="csr"))
            # 2. Viscoelasticity
            v_cells = np.flatnonzero(model.s_cell_has_visco != 0)
            if len(v_cells) > 0:
                cv_mats = np.array(
                    [voigt21_to_matrix(v) for v in model.s_cell_Dv[v_cells]], dtype=np.float64
                )
                d_parts_s.append(
                    _assemble_3d_solid_term(
                        model, v_cells, cv_mats, y_mats=y_unit, z_pat=z_pat, x_pat=x_pat
                    )
                )
            # 3. Beta-sponge along y, z, x
            if beta != 0.0:
                gy_s_cells = np.flatnonzero(model.s_cell_has_gy != 0)
                if len(gy_s_cells) > 0:
                    smy, sky, sgy, sgyt = _build_1d_gll_weighted(
                        deg,
                        1.0,
                        model.s_gy_node,
                        model.s_cell_node_base[gy_s_cells],
                        False,
                        model.Ny_s,
                    )
                    d_parts_s.append(
                        _assemble_3d_solid_term(
                            model,
                            gy_s_cells,
                            beta * c_mats_all[gy_s_cells],
                            y_mats=(smy, sky, sgy, sgyt),
                            z_pat=z_pat,
                            x_pat=x_pat,
                        )
                    )
                if z_sp_pat is not None:
                    d_parts_s.append(
                        _assemble_3d_solid_term(
                            model,
                            all_s_cells,
                            beta * c_mats_all,
                            y_mats=y_unit,
                            z_pat=z_sp_pat,
                            x_pat=x_pat,
                        )
                    )
                if x_sp_pat is not None:
                    d_parts_s.append(
                        _assemble_3d_solid_term(
                            model,
                            all_s_cells,
                            beta * c_mats_all,
                            y_mats=y_unit,
                            z_pat=z_pat,
                            x_pat=x_sp_pat,
                        )
                    )
        D_s_full = (
            sp.csr_matrix((ns_all, ns_all), dtype=np.float64)
            if not d_parts_s
            else (d_parts_s[0] if len(d_parts_s) == 1 else sum(d_parts_s[1:], d_parts_s[0]).tocsr())
        )
        D_s_full.eliminate_zeros()

        if len(fs) == ns_all:
            M_s, K_s, D_s = M_s_full, K_s_full, D_s_full
            M_s_lump = M_s_lump_full
        else:
            M_s = M_s_full[fs][:, fs].tocsr()
            K_s = K_s_full[fs][:, fs].tocsr()
            D_s = D_s_full[fs][:, fs].tocsr()
            M_s_lump = M_s_lump_full[fs].copy()
    else:
        empty_s = sp.csr_matrix((0, 0), dtype=np.float64)
        M_s = K_s = D_s = empty_s
        M_s_lump = np.empty(0, dtype=np.float64)

    # --- Fluid 3D operators (full -> restrict to free_p_idx) ---
    nf_all = model.n_fluid_all_dofs
    free_p_idx = (
        np.flatnonzero(model.free_p_mask.ravel()).astype(np.int64)
        if model.Ny_f > 0
        else np.empty(0, dtype=np.int64)
    )
    if nf_all > 0:
        mp_node = (
            model.wy_p[:, None, None] * model.wz[None, :, None] * model.wx[None, None, :]
        ).ravel()
        M_p_lump = mp_node[free_p_idx].copy()
        all_f_cells = np.arange(model.ny_f_cells, dtype=np.int64)
        ip_yf, idx_yf, sl_yf = _build_1d_pattern(model.Ny_f, model.f_cell_node_base, p1)
        nnz_yf = len(idx_yf)
        if model.quadrature == "gll":
            M_p_full = sp.diags(mp_node, format="csr")
        else:
            my_invK = _asm_1d_data(
                sl_yf,
                nnz_yf,
                (model.f_cell_inv_K * model.f_cell_hy)[:, None, None] * m1[None],
                model.ny_f_cells,
            )
            ip_zx, idx_zx, iz2, ix2 = _build_kron_maps(ip_z, idx_z, ip_x, idx_x, Nx)
            ip_3d, idx_3d, iy_m, izx_m = _build_kron_maps(ip_yf, idx_yf, ip_zx, idx_zx, Nz * Nx)
            M_p_full = sp.csr_matrix(
                (my_invK[iy_m] * mz_d[iz2[izx_m]] * mx_d[ix2[izx_m]], idx_3d, ip_3d),
                shape=(nf_all, nf_all),
            )

        my_invR = _asm_1d_data(
            sl_yf,
            nnz_yf,
            (model.f_cell_inv_rho * model.f_cell_hy)[:, None, None] * m1[None],
            model.ny_f_cells,
        )
        ky_invR = _asm_1d_data(
            sl_yf,
            nnz_yf,
            (model.f_cell_inv_rho / model.f_cell_hy)[:, None, None] * k1[None],
            model.ny_f_cells,
        )
        K_p_full = _assemble_3d_fluid_term(
            model,
            all_f_cells,
            y_m_data=my_invR,
            y_k_data=ky_invR,
            ip_y=ip_yf,
            idx_y=idx_yf,
            z_pat=(ip_z, idx_z, mz_d, kz_d),
            x_pat=(ip_x, idx_x, mx_d, kx_d),
        )

        d_parts_f: list[sp.csr_matrix] = []
        if model.fluid_has_damping:
            # Diagonal alpha-sponge + exact collocated 6-face radiation rates
            diag_f = np.zeros((model.Ny_f, Nz, Nx), dtype=np.float64)
            if alpha != 0.0:
                diag_f += alpha * (
                    model.f_gy_node[:, None, None]
                    + model.gz_node[None, :, None]
                    + model.gx_node[None, None, :]
                )
            if model.has_f_rad:
                diag_f += model.rad_y_diag[:, None, None]
                if not model.periodic_x:
                    diag_f[:, :, 0] += model.rad_left_diag[:, None]
                    diag_f[:, :, Nx - 1] += model.rad_right_diag[:, None]
                if not model.periodic_z:
                    diag_f[:, 0, :] += model.rad_back_diag[:, None]
                    diag_f[:, Nz - 1, :] += model.rad_front_diag[:, None]
            diag_phys = diag_f.ravel() * mp_node
            if np.any(diag_phys != 0.0):
                d_parts_f.append(sp.diags(diag_phys, format="csr"))
            if beta != 0.0:
                gy_f_cells = np.flatnonzero(model.f_cell_has_gy != 0)
                if len(gy_f_cells) > 0:
                    ip_yg, idx_yg, sl_yg = _build_1d_pattern(
                        model.Ny_f, model.f_cell_node_base[gy_f_cells], p1
                    )
                    smy, sky, _, _ = _build_1d_gll_weighted(
                        deg,
                        1.0,
                        model.f_gy_node,
                        model.f_cell_node_base[gy_f_cells],
                        False,
                        model.Ny_f,
                    )
                    inv_r_g = model.f_cell_inv_rho[gy_f_cells]
                    hy_g = model.f_cell_hy[gy_f_cells]
                    d_parts_f.append(
                        _assemble_3d_fluid_term(
                            model,
                            gy_f_cells,
                            y_m_data=_asm_1d_data(
                                sl_yg,
                                len(idx_yg),
                                (beta * inv_r_g * hy_g)[:, None, None] * smy,
                                len(gy_f_cells),
                            ),
                            y_k_data=_asm_1d_data(
                                sl_yg,
                                len(idx_yg),
                                (beta * inv_r_g / hy_g)[:, None, None] * sky,
                                len(gy_f_cells),
                            ),
                            ip_y=ip_yg,
                            idx_y=idx_yg,
                            z_pat=(ip_z, idx_z, mz_d, kz_d),
                            x_pat=(ip_x, idx_x, mx_d, kx_d),
                        )
                    )
                if z_sp_pat is not None:
                    d_parts_f.append(
                        _assemble_3d_fluid_term(
                            model,
                            all_f_cells,
                            y_m_data=beta * my_invR,
                            y_k_data=beta * ky_invR,
                            ip_y=ip_yf,
                            idx_y=idx_yf,
                            z_pat=z_sp_pat[:4],
                            x_pat=(ip_x, idx_x, mx_d, kx_d),
                        )
                    )
                if x_sp_pat is not None:
                    d_parts_f.append(
                        _assemble_3d_fluid_term(
                            model,
                            all_f_cells,
                            y_m_data=beta * my_invR,
                            y_k_data=beta * ky_invR,
                            ip_y=ip_yf,
                            idx_y=idx_yf,
                            z_pat=(ip_z, idx_z, mz_d, kz_d),
                            x_pat=x_sp_pat[:4],
                        )
                    )
        D_p_full = (
            sp.csr_matrix((nf_all, nf_all), dtype=np.float64)
            if not d_parts_f
            else (d_parts_f[0] if len(d_parts_f) == 1 else sum(d_parts_f[1:], d_parts_f[0]).tocsr())
        )
        D_p_full.eliminate_zeros()

        if len(free_p_idx) == nf_all:
            M_p, K_p, D_p = M_p_full, K_p_full, D_p_full
        else:
            M_p = M_p_full[free_p_idx][:, free_p_idx].tocsr()
            K_p = K_p_full[free_p_idx][:, free_p_idx].tocsr()
            D_p = D_p_full[free_p_idx][:, free_p_idx].tocsr()
    else:
        empty_f = sp.csr_matrix((0, 0), dtype=np.float64)
        M_p = K_p = D_p = M_p_full = K_p_full = D_p_full = empty_f
        M_p_lump = np.empty(0, dtype=np.float64)

    # --- Horizontal fluid-solid coupling C_full (collocated GLL diagonal on u2) ---
    if ns_all > 0 and nf_all > 0 and model.n_ifaces > 0:
        plane_w = (model.wz[:, None] * model.wx[None, :]).ravel()
        plane_idx = np.arange(Nz * Nx, dtype=np.int64)
        rows_c, cols_c, vals_c = [], [], []
        for _, s_row, f_row, sign, _ in model.interfaces:
            s_dofs = 3 * (np.int64(s_row * Nz * Nx) + plane_idx) + 1
            f_dofs = np.int64(f_row * Nz * Nx) + plane_idx
            rows_c.append(s_dofs)
            cols_c.append(f_dofs)
            vals_c.append(float(sign) * plane_w)
        C_full = sp.coo_matrix(
            (np.concatenate(vals_c), (np.concatenate(rows_c), np.concatenate(cols_c))),
            shape=(ns_all, nf_all),
        ).tocsr()
        C_full.eliminate_zeros()
        C_s = C_full if len(fs) == ns_all else C_full[fs, :]
        C = (C_s if len(free_p_idx) == nf_all else C_s[:, free_p_idx]).tocsr()
        C.eliminate_zeros()
    else:
        C_full = sp.csr_matrix((ns_all, nf_all), dtype=np.float64)
        C = sp.csr_matrix((model.n_solid_dofs, model.n_fluid_dofs), dtype=np.float64)

    # --- Physical unit-amplitude forcing vectors ---
    F_s_vec = F_p0_vec = F_p_ddp_vec = F_p_dp_vec = None
    pres_vec = (
        np.ascontiguousarray(model.pres_field.ravel(), dtype=np.float64)
        if model.pres_field is not None
        else None
    )
    if ns_all > 0:
        if pres_vec is not None:
            fs_full = -(C_full @ pres_vec)
            fs_red = fs_full[fs] if len(fs) != ns_all else fs_full
            if np.max(np.abs(fs_red), initial=0.0) > 0.0:
                F_s_vec = np.asarray(fs_red, dtype=np.float64)
        elif model.load_u1 is not None or model.load_u2 is not None or model.load_u3 is not None:
            sqrt_ms = np.sqrt(
                model.wy_s[:, None, None] * model.wz[None, :, None] * model.wx[None, None, :]
            )
            fs_full = np.zeros(ns_all, dtype=np.float64)
            if model.load_u1 is not None:
                fs_full[0::3] = (model.load_u1 * sqrt_ms).ravel()
            if model.load_u2 is not None:
                fs_full[1::3] = (model.load_u2 * sqrt_ms).ravel()
            if model.load_u3 is not None:
                fs_full[2::3] = (model.load_u3 * sqrt_ms).ravel()
            fs_red = fs_full[fs] if len(fs) != ns_all else fs_full
            if np.max(np.abs(fs_red), initial=0.0) > 0.0:
                F_s_vec = fs_red

    if model.n_fluid_dofs > 0:
        if pres_vec is not None:
            fp0 = -(K_p_full @ pres_vec)[free_p_idx]
            fpm = (M_p_full @ pres_vec)[free_p_idx]
            fpd = (D_p_full @ pres_vec)[free_p_idx]
            if np.max(np.abs(fp0), initial=0.0) > 0.0:
                F_p0_vec = np.asarray(fp0, dtype=np.float64)
            if np.max(np.abs(fpm), initial=0.0) > 0.0:
                F_p_ddp_vec = np.asarray(fpm, dtype=np.float64)
            if np.max(np.abs(fpd), initial=0.0) > 0.0:
                F_p_dp_vec = np.asarray(fpd, dtype=np.float64)
        elif model.load_p0 is not None:
            sqrt_mp = np.sqrt(
                model.wy_p[:, None, None] * model.wz[None, :, None] * model.wx[None, None, :]
            )
            fp0 = (model.load_p0 * sqrt_mp).ravel()[free_p_idx]
            if np.max(np.abs(fp0), initial=0.0) > 0.0:
                F_p0_vec = np.asarray(fp0, dtype=np.float64)

    # --- 3D sensor evaluation operators ---
    n_sensors = len(model.sensor_x)
    obs = model.observable
    S_disp = S_vel = S_pres = S_pvel_x = S_pvel_y = S_pvel_z = None
    if obs in ("displacement", "velocity"):
        if n_sensors == 0:
            S_disp = sp.csr_matrix((0, model.n_solid_dofs), dtype=np.float64)
            S_vel = S_disp.copy()
        else:
            ay, az, ax = np.unravel_index(np.arange(p1**3, dtype=np.int32), (p1, p1, p1))
            yi = model.sens_ybase[:, None] + ay[None, :]
            zi = model.sens_zbase[:, None] + az[None, :]
            xi = model.sens_xbase[:, None] + ax[None, :]
            if model.periodic_z:
                zi = zi % np.int32(Nz)
            if model.periodic_x:
                xi = xi % np.int32(Nx)
            nodes = (yi * np.int32(Nz) + zi) * np.int32(Nx) + xi
            weights = (
                model.sens_wy[:, :, None, None]
                * model.sens_wz[:, None, :, None]
                * model.sens_wx[:, None, None, :]
            ).reshape(n_sensors, -1)
            k_idx = np.repeat(np.arange(n_sensors, dtype=np.int32), p1**3)
            n_flat = nodes.ravel()
            w_flat = weights.ravel()
            keep = np.abs(w_flat) > 1e-15
            k_k, n_k, w_k = k_idx[keep], n_flat[keep], w_flat[keep]
            rows = np.concatenate([3 * k_k, 3 * k_k + 1, 3 * k_k + 2])
            cols = np.concatenate([3 * n_k, 3 * n_k + 1, 3 * n_k + 2])
            vals = np.concatenate([w_k, w_k, w_k])
            S_full = sp.coo_matrix((vals, (rows, cols)), shape=(3 * n_sensors, ns_all)).tocsr()
            S_disp = (S_full if len(fs) == ns_all else S_full[:, fs]).tocsr()
            S_disp.eliminate_zeros()
            S_vel = S_disp.copy()
    else:
        if n_sensors == 0:
            empty_f_s = sp.csr_matrix((0, model.n_fluid_dofs), dtype=np.float64)
            S_pres = empty_f_s
            S_pvel_x = empty_f_s.copy()
            S_pvel_y = empty_f_s.copy()
            S_pvel_z = empty_f_s.copy()
        else:
            ay, az, ax = np.unravel_index(np.arange(p1**3, dtype=np.int32), (p1, p1, p1))
            yi = model.sens_ybase[:, None] + ay[None, :]
            zi = model.sens_zbase[:, None] + az[None, :]
            xi = model.sens_xbase[:, None] + ax[None, :]
            if model.periodic_z:
                zi = zi % np.int32(Nz)
            if model.periodic_x:
                xi = xi % np.int32(Nx)
            nodes = (yi * np.int32(Nz) + zi) * np.int32(Nx) + xi
            k_idx = np.repeat(np.arange(n_sensors, dtype=np.int32), p1**3)
            n_flat = nodes.ravel()

            def _build_f3(w_3d: np.ndarray) -> sp.csr_matrix:
                wf = w_3d.reshape(-1)
                keep = np.abs(wf) > 1e-15
                sf = sp.coo_matrix(
                    (wf[keep], (k_idx[keep], n_flat[keep])), shape=(n_sensors, nf_all)
                ).tocsr()
                out = sf[:, free_p_idx].tocsr()
                out.eliminate_zeros()
                return out

            S_pres = _build_f3(
                model.sens_wy[:, :, None, None]
                * model.sens_wz[:, None, :, None]
                * model.sens_wx[:, None, None, :]
            )
            if (
                model.sens_dwx is not None
                and model.sens_dwy is not None
                and model.sens_dwz is not None
            ):
                S_pvel_x = _build_f3(
                    model.sens_wy[:, :, None, None]
                    * model.sens_wz[:, None, :, None]
                    * model.sens_dwx[:, None, None, :]
                )
                S_pvel_y = _build_f3(
                    model.sens_dwy[:, :, None, None]
                    * model.sens_wz[:, None, :, None]
                    * model.sens_wx[:, None, None, :]
                )
                S_pvel_z = _build_f3(
                    model.sens_wy[:, :, None, None]
                    * model.sens_dwz[:, None, :, None]
                    * model.sens_wx[:, None, None, :]
                )

    x_coords, y_solid, y_fluid, z_coords = node_coordinates_3d(model)
    return SparseWaveOperators(
        model=model,
        M_s=M_s,
        M_s_lump=M_s_lump,
        K_s=K_s,
        D_s=D_s,
        M_p=M_p,
        M_p_lump=M_p_lump,
        K_p=K_p,
        D_p=D_p,
        M_p_full=M_p_full,
        K_p_full=K_p_full,
        D_p_full=D_p_full,
        free_p_idx=free_p_idx,
        C=C,
        C_full=C_full,
        F_s_vec=F_s_vec,
        F_p0_vec=F_p0_vec,
        F_p_ddp_vec=F_p_ddp_vec,
        F_p_dp_vec=F_p_dp_vec,
        pres_vec=pres_vec,
        S_disp=S_disp,
        S_vel=S_vel,
        S_pres=S_pres,
        S_pvel_x=S_pvel_x,
        S_pvel_y=S_pvel_y,
        S_pvel_z=S_pvel_z,
        sens_pres_val=model.sens_pres_val,
        sens_pres_grad_x=model.sens_pres_grad_x,
        sens_pres_grad_y=model.sens_pres_grad_y,
        sens_pres_grad_z=model.sens_pres_grad_z,
        x_coords=x_coords,
        y_solid=y_solid,
        y_fluid=y_fluid,
        z_coords=z_coords,
        dim=3,
    )
