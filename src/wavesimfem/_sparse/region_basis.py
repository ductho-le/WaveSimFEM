"""Per-region and per-Voigt operator basis decomposition for differentiable inversion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

from wavesimfem._sparse.assembly_2d import (
    _diag_kron_eye2,
    _eval_solid_2x2_bsr,
    assemble_sparse_operators,
)
from wavesimfem._sparse.assembly_3d import (
    _assemble_3d_fluid_term,
    _assemble_3d_solid_term,
    _build_1d_gll_weighted,
    _build_1d_pattern_periodic,
    assemble_sparse_operators_3d,
)
from wavesimfem._sparse.operators import (
    SparseWaveOperators,
    _asm_1d_data,
    _build_1d_pattern,
    _build_kron_maps,
)
from wavesimfem.matrix_free.model import StructuredWaveModel, _ref_1d_basis

# ---------------------------------------------------------------------------
# Per-Region & Per-Voigt Basis Decomposition for Differentiable Inversion
# ---------------------------------------------------------------------------
_VOIGT_UNIT_6 = np.eye(6, dtype=np.float64)


@dataclass(frozen=True)
class SolidRegionBasis:
    """Per-solid-region linear operator basis (shared global solid DOF space)."""

    name: str
    M_L: np.ndarray  # (n_solid_dofs,) lumped mass contribution at baseline rho
    K: sp.csr_matrix  # (ns, ns) stiffness at baseline D
    D_base: np.ndarray  # (6,) baseline Voigt [C11, C12, C16, C22, C26, C66]
    K_voigt_unit: tuple[sp.csr_matrix, ...]  # 6 unit-modulus (1 Pa) stiffness matrices
    D_visc: sp.csr_matrix  # (ns, ns) Kelvin-Voigt viscoelastic damping
    D_msponge: sp.csr_matrix  # (ns, ns) mass-proportional sponge damping (scales with rho)
    D_ksponge: sp.csr_matrix  # (ns, ns) stiffness-proportional sponge damping (scales with D)
    D_ksponge_voigt_unit: (
        tuple[sp.csr_matrix, ...] | None
    )  # 6 unit-modulus ksponge matrices or None


@dataclass(frozen=True)
class FluidRegionBasis:
    """Per-fluid-region linear operator basis (free global fluid DOF space)."""

    name: str
    M_L: np.ndarray  # (n_fluid_dofs,) lumped mass contribution (~ 1 / K_f)
    K: sp.csr_matrix  # (np_, np_) stiffness contribution (~ 1 / rho_f)
    D_msponge: sp.csr_matrix  # (np_, np_) mass-proportional sponge (~ 1 / K_f)
    D_ksponge: sp.csr_matrix  # (np_, np_) stiffness-proportional sponge (~ 1 / rho_f)
    D_rad: sp.csr_matrix  # (np_, np_) Sommerfeld radiation BC (~ 1 / sqrt(rho_f * K_f))


@dataclass(frozen=True)
class RegionOperatorBasis:
    """Complete per-region operator basis for exact discrete-adjoint differentiation."""

    ops: SparseWaveOperators
    solid_regions: tuple[SolidRegionBasis, ...]
    fluid_regions: tuple[FluidRegionBasis, ...]
    sensor_fluid_region_idx: int | None  # single fluid region index if uniform, else None
    sensor_fluid_region_indices: tuple[int, ...] | None = None  # per-sensor fluid region index


def _assemble_structured_solid_region_k(
    model: StructuredWaveModel,
    cells: np.ndarray,
    D_vals: np.ndarray,
    ip_x: np.ndarray,
    idx_x: np.ndarray,
    mx_d: np.ndarray,
    kx_d: np.ndarray,
    gx_d: np.ndarray,
    gxt_d: np.ndarray,
) -> sp.csr_matrix:
    """Assemble stiffness CSR on a subset of structured solid cell rows."""
    n_nodes = model.Ny_s * model.Nx
    if len(cells) == 0 or n_nodes == 0:
        return sp.csr_matrix((2 * n_nodes, 2 * n_nodes), dtype=np.float64)
    p1 = model.degree + 1
    _, _, m1, k1, g1 = _ref_1d_basis(model.degree, model.quadrature)
    g1t = g1.T
    yb = model.s_cell_node_base[cells]
    hy = model.s_cell_hy[cells]
    nc = len(cells)
    ip_y, idx_y, sl_y = _build_1d_pattern(model.Ny_s, yb, p1)
    nnz_y = len(idx_y)
    ip_2d, idx_2d, iy_m, ix_m = _build_kron_maps(ip_y, idx_y, ip_x, idx_x, model.Nx)

    has_16 = bool(np.any(D_vals[:, 2] != 0.0))
    has_26 = bool(np.any(D_vals[:, 4] != 0.0))
    return _eval_solid_2x2_bsr(
        ip_2d,
        idx_2d,
        iy_m,
        ix_m,
        n_nodes,
        mx_d=mx_d,
        kx_d=kx_d,
        gx_d=gx_d,
        gxt_d=gxt_d,
        my_d11=_asm_1d_data(sl_y, nnz_y, (D_vals[:, 0] * hy)[:, None, None] * m1[None], nc),
        my_d66=_asm_1d_data(sl_y, nnz_y, (D_vals[:, 5] * hy)[:, None, None] * m1[None], nc),
        ky_d66=_asm_1d_data(sl_y, nnz_y, (D_vals[:, 5] / hy)[:, None, None] * k1[None], nc),
        ky_d22=_asm_1d_data(sl_y, nnz_y, (D_vals[:, 3] / hy)[:, None, None] * k1[None], nc),
        gy_d12=_asm_1d_data(sl_y, nnz_y, D_vals[:, 1, None, None] * g1[None], nc),
        gyt_d12=_asm_1d_data(sl_y, nnz_y, D_vals[:, 1, None, None] * g1t[None], nc),
        gy_d66=_asm_1d_data(sl_y, nnz_y, D_vals[:, 5, None, None] * g1[None], nc),
        gyt_d66=_asm_1d_data(sl_y, nnz_y, D_vals[:, 5, None, None] * g1t[None], nc),
        my_d16=(
            _asm_1d_data(sl_y, nnz_y, (D_vals[:, 2] * hy)[:, None, None] * m1[None], nc)
            if has_16
            else None
        ),
        ky_d26=(
            _asm_1d_data(sl_y, nnz_y, (D_vals[:, 4] / hy)[:, None, None] * k1[None], nc)
            if has_26
            else None
        ),
        gy_d16=(
            _asm_1d_data(sl_y, nnz_y, D_vals[:, 2, None, None] * g1[None], nc) if has_16 else None
        ),
        gyt_d16=(
            _asm_1d_data(sl_y, nnz_y, D_vals[:, 2, None, None] * g1t[None], nc) if has_16 else None
        ),
        gy_d26=(
            _asm_1d_data(sl_y, nnz_y, D_vals[:, 4, None, None] * g1[None], nc) if has_26 else None
        ),
        gyt_d26=(
            _asm_1d_data(sl_y, nnz_y, D_vals[:, 4, None, None] * g1t[None], nc) if has_26 else None
        ),
    )


def _assemble_structured_solid_region_ksponge(
    model: StructuredWaveModel,
    cells: np.ndarray,
    D_vals: np.ndarray,
    ip_x: np.ndarray,
    idx_x: np.ndarray,
    mx_d: np.ndarray,
    kx_d: np.ndarray,
    gx_d: np.ndarray,
    gxt_d: np.ndarray,
    gx_cache: tuple[Any, ...] | None,
) -> sp.csr_matrix:
    """Assemble beta_sp stiffness-proportional sponge CSR on a solid cell subset."""
    n_nodes = model.Ny_s * model.Nx
    n_dofs = 2 * n_nodes
    beta = model.beta_sp
    if beta == 0.0 or len(cells) == 0 or n_nodes == 0:
        return sp.csr_matrix((n_dofs, n_dofs), dtype=np.float64)
    p1 = model.degree + 1
    _, _, m1, k1, g1 = _ref_1d_basis(model.degree, model.quadrature)
    g1t = g1.T
    parts: list[sp.csr_matrix] = []

    # Y-sponge part
    gy_sub = cells[model.s_cell_has_gy[cells] != 0]
    if len(gy_sub) > 0:
        loc_mask = model.s_cell_has_gy[cells] != 0
        D_g = beta * D_vals[loc_mask]
        hy_g = model.s_cell_hy[gy_sub]
        sm_y = model.s_sy_m[gy_sub]
        sk_y = model.s_sy_k[gy_sub]
        sg_y = model.s_sy_g[gy_sub]
        sgt_y = np.swapaxes(sg_y, -1, -2)
        nc_g = len(gy_sub)
        ip_y, idx_y, sl_y = _build_1d_pattern(model.Ny_s, model.s_cell_node_base[gy_sub], p1)
        nnz_y = len(idx_y)
        ip_2d, idx_2d, iy_m, ix_m = _build_kron_maps(ip_y, idx_y, ip_x, idx_x, model.Nx)
        has_16 = bool(np.any(D_g[:, 2] != 0.0))
        has_26 = bool(np.any(D_g[:, 4] != 0.0))
        parts.append(
            _eval_solid_2x2_bsr(
                ip_2d,
                idx_2d,
                iy_m,
                ix_m,
                n_nodes,
                mx_d=mx_d,
                kx_d=kx_d,
                gx_d=gx_d,
                gxt_d=gxt_d,
                my_d11=_asm_1d_data(sl_y, nnz_y, (D_g[:, 0] * hy_g)[:, None, None] * sm_y, nc_g),
                my_d66=_asm_1d_data(sl_y, nnz_y, (D_g[:, 5] * hy_g)[:, None, None] * sm_y, nc_g),
                ky_d66=_asm_1d_data(sl_y, nnz_y, (D_g[:, 5] / hy_g)[:, None, None] * sk_y, nc_g),
                ky_d22=_asm_1d_data(sl_y, nnz_y, (D_g[:, 3] / hy_g)[:, None, None] * sk_y, nc_g),
                gy_d12=_asm_1d_data(sl_y, nnz_y, D_g[:, 1, None, None] * sg_y, nc_g),
                gyt_d12=_asm_1d_data(sl_y, nnz_y, D_g[:, 1, None, None] * sgt_y, nc_g),
                gy_d66=_asm_1d_data(sl_y, nnz_y, D_g[:, 5, None, None] * sg_y, nc_g),
                gyt_d66=_asm_1d_data(sl_y, nnz_y, D_g[:, 5, None, None] * sgt_y, nc_g),
                my_d16=(
                    _asm_1d_data(sl_y, nnz_y, (D_g[:, 2] * hy_g)[:, None, None] * sm_y, nc_g)
                    if has_16
                    else None
                ),
                ky_d26=(
                    _asm_1d_data(sl_y, nnz_y, (D_g[:, 4] / hy_g)[:, None, None] * sk_y, nc_g)
                    if has_26
                    else None
                ),
                gy_d16=(
                    _asm_1d_data(sl_y, nnz_y, D_g[:, 2, None, None] * sg_y, nc_g)
                    if has_16
                    else None
                ),
                gyt_d16=(
                    _asm_1d_data(sl_y, nnz_y, D_g[:, 2, None, None] * sgt_y, nc_g)
                    if has_16
                    else None
                ),
                gy_d26=(
                    _asm_1d_data(sl_y, nnz_y, D_g[:, 4, None, None] * sg_y, nc_g)
                    if has_26
                    else None
                ),
                gyt_d26=(
                    _asm_1d_data(sl_y, nnz_y, D_g[:, 4, None, None] * sgt_y, nc_g)
                    if has_26
                    else None
                ),
            )
        )

    # X-sponge part
    if gx_cache is not None:
        ip_xs, idx_xs, smx_d, skx_d, sgx_d, sgxt_d = gx_cache
        hy = model.s_cell_hy[cells]
        nc = len(cells)
        D_b = beta * D_vals
        ip_y, idx_y, sl_y = _build_1d_pattern(model.Ny_s, model.s_cell_node_base[cells], p1)
        nnz_y = len(idx_y)
        ip_2ds, idx_2ds, iy_ms, ix_ms = _build_kron_maps(ip_y, idx_y, ip_xs, idx_xs, model.Nx)
        has_16 = bool(np.any(D_b[:, 2] != 0.0))
        has_26 = bool(np.any(D_b[:, 4] != 0.0))
        parts.append(
            _eval_solid_2x2_bsr(
                ip_2ds,
                idx_2ds,
                iy_ms,
                ix_ms,
                n_nodes,
                mx_d=smx_d,
                kx_d=skx_d,
                gx_d=sgx_d,
                gxt_d=sgxt_d,
                my_d11=_asm_1d_data(sl_y, nnz_y, (D_b[:, 0] * hy)[:, None, None] * m1[None], nc),
                my_d66=_asm_1d_data(sl_y, nnz_y, (D_b[:, 5] * hy)[:, None, None] * m1[None], nc),
                ky_d66=_asm_1d_data(sl_y, nnz_y, (D_b[:, 5] / hy)[:, None, None] * k1[None], nc),
                ky_d22=_asm_1d_data(sl_y, nnz_y, (D_b[:, 3] / hy)[:, None, None] * k1[None], nc),
                gy_d12=_asm_1d_data(sl_y, nnz_y, D_b[:, 1, None, None] * g1[None], nc),
                gyt_d12=_asm_1d_data(sl_y, nnz_y, D_b[:, 1, None, None] * g1t[None], nc),
                gy_d66=_asm_1d_data(sl_y, nnz_y, D_b[:, 5, None, None] * g1[None], nc),
                gyt_d66=_asm_1d_data(sl_y, nnz_y, D_b[:, 5, None, None] * g1t[None], nc),
                my_d16=(
                    _asm_1d_data(sl_y, nnz_y, (D_b[:, 2] * hy)[:, None, None] * m1[None], nc)
                    if has_16
                    else None
                ),
                ky_d26=(
                    _asm_1d_data(sl_y, nnz_y, (D_b[:, 4] / hy)[:, None, None] * k1[None], nc)
                    if has_26
                    else None
                ),
                gy_d16=(
                    _asm_1d_data(sl_y, nnz_y, D_b[:, 2, None, None] * g1[None], nc)
                    if has_16
                    else None
                ),
                gyt_d16=(
                    _asm_1d_data(sl_y, nnz_y, D_b[:, 2, None, None] * g1t[None], nc)
                    if has_16
                    else None
                ),
                gy_d26=(
                    _asm_1d_data(sl_y, nnz_y, D_b[:, 4, None, None] * g1[None], nc)
                    if has_26
                    else None
                ),
                gyt_d26=(
                    _asm_1d_data(sl_y, nnz_y, D_b[:, 4, None, None] * g1t[None], nc)
                    if has_26
                    else None
                ),
            )
        )

    if not parts:
        return sp.csr_matrix((n_dofs, n_dofs), dtype=np.float64)
    out = parts[0] if len(parts) == 1 else sum(parts[1:], parts[0]).tocsr()
    out.eliminate_zeros()
    return out


def assemble_region_basis_3d(
    model: Any,
    *,
    parameterization: str = "scalar",
) -> RegionOperatorBasis:
    """Assemble per-region & per-basis 3D structured CSR operators (``degree <= 2``).

    Parameters
    ----------
    model : StructuredWaveModel3D
        3D structured wave model with ``degree <= 2``.
    parameterization : {'scalar', 'isotropic', 'voigt'}
        Solid stiffness basis per region:
        - ``'scalar'``: 0 unit basis matrices (uses baseline ``K`` / ``D_ksponge`` only).
        - ``'isotropic'``: 2 unit Lamé basis matrices ``(lambda, mu)``.
        - ``'voigt'``: full 21 unit 3D Voigt basis matrices.
    """
    from wavesimfem.constitutive_3d import lame_voigt_3d, voigt21_to_matrix

    param = str(parameterization).strip().lower()
    if param not in ("scalar", "isotropic", "voigt"):
        raise ValueError(
            f"3D parameterization must be 'scalar', 'isotropic', or 'voigt', got {param!r}"
        )

    ops = assemble_sparse_operators_3d(model)
    deg = int(model.degree)
    p1 = deg + 1
    nx, nz = model.nx, model.nz
    Nx, Nz = model.Nx, model.Nz
    hx, hz = model.hx, model.hz
    _, gll, m1, k1, g1 = _ref_1d_basis(deg, model.quadrature)
    g1t = g1.T
    y_unit = (m1[None], k1[None], g1[None], g1t[None])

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

    if param == "voigt":
        basis_mats = tuple(voigt21_to_matrix(np.eye(21)[c]) for c in range(21))
    elif param == "isotropic":
        basis_mats = (lame_voigt_3d(1.0, 0.0), lame_voigt_3d(0.0, 1.0))
    else:
        basis_mats = ()
    n_basis = len(basis_mats)

    fs = model.free_s_idx
    fp = ops.free_p_idx
    ns_all = model.n_solid_all_dofs
    ns = model.n_solid_dofs
    nf_all = model.n_fluid_all_dofs
    np_ = model.n_fluid_dofs

    def _slice_s(mat: sp.csr_matrix) -> sp.csr_matrix:
        if mat.nnz == 0:
            return sp.csr_matrix((ns, ns), dtype=np.float64)
        out = mat[fs, :][:, fs].tocsr() if ns != ns_all else mat.tocsr()
        out.eliminate_zeros()
        return out

    def _slice_p(mat: sp.csr_matrix) -> sp.csr_matrix:
        if mat.nnz == 0:
            return sp.csr_matrix((np_, np_), dtype=np.float64)
        out = mat[fp, :][:, fp].tocsr() if np_ != nf_all else mat.tocsr()
        out.eliminate_zeros()
        return out

    def _solid_ksponge_3d(cells_r: np.ndarray, c_mats: np.ndarray) -> sp.csr_matrix:
        if beta == 0.0 or len(cells_r) == 0 or ns_all == 0:
            return sp.csr_matrix((ns, ns), dtype=np.float64)
        parts: list[sp.csr_matrix] = []
        gy_mask = model.s_cell_has_gy[cells_r] != 0
        gy_sub = cells_r[gy_mask]
        if len(gy_sub) > 0:
            smy, sky, sgy, sgyt = _build_1d_gll_weighted(
                deg,
                1.0,
                model.s_gy_node,
                model.s_cell_node_base[gy_sub],
                False,
                model.Ny_s,
            )
            parts.append(
                _assemble_3d_solid_term(
                    model,
                    gy_sub,
                    beta * c_mats[gy_mask],
                    y_mats=(smy, sky, sgy, sgyt),
                    z_pat=z_pat,
                    x_pat=x_pat,
                )
            )
        if z_sp_pat is not None:
            parts.append(
                _assemble_3d_solid_term(
                    model,
                    cells_r,
                    beta * c_mats,
                    y_mats=y_unit,
                    z_pat=z_sp_pat,
                    x_pat=x_pat,
                )
            )
        if x_sp_pat is not None:
            parts.append(
                _assemble_3d_solid_term(
                    model,
                    cells_r,
                    beta * c_mats,
                    y_mats=y_unit,
                    z_pat=z_pat,
                    x_pat=x_sp_pat,
                )
            )
        if not parts:
            return sp.csr_matrix((ns, ns), dtype=np.float64)
        tot = parts[0] if len(parts) == 1 else sum(parts[1:], parts[0]).tocsr()
        return _slice_s(tot)

    g_tot_s = (
        (
            model.s_gy_node[:, None, None]
            + model.gz_node[None, :, None]
            + model.gx_node[None, None, :]
        ).ravel()
        if (alpha != 0.0 and model.Ny_s > 0)
        else None
    )
    g_tot_f = (
        (
            model.f_gy_node[:, None, None]
            + model.gz_node[None, :, None]
            + model.gx_node[None, None, :]
        ).ravel()
        if (alpha != 0.0 and model.Ny_f > 0)
        else None
    )

    solid_regions: list[SolidRegionBasis] = []
    fluid_regions: list[FluidRegionBasis] = []
    reg_by_name = {r["name"]: r for r in model.summary["all_regions"]}

    for rs in model.regions:
        cells = np.arange(rs.cell_row_start, rs.cell_row_end, dtype=np.int64)
        if not rs.is_fluid:
            wy_r = np.zeros(model.Ny_s, dtype=np.float64)
            for ey in cells:
                yb_e = int(model.s_cell_node_base[ey])
                wy_r[yb_e : yb_e + p1] += model.s_cell_rho[ey] * model.s_cell_hy[ey] * gll
            ms_node_r = (
                wy_r[:, None, None] * model.wz[None, :, None] * model.wx[None, None, :]
            ).ravel()
            M_L_full = np.repeat(ms_node_r, 3)
            M_L_r = M_L_full[fs].copy() if ns != ns_all else M_L_full

            D_base = (
                model.s_cell_D[cells[0]].copy()
                if len(cells) > 0
                else np.zeros(21, dtype=np.float64)
            )
            c_mats_r = np.array(
                [voigt21_to_matrix(v) for v in model.s_cell_D[cells]], dtype=np.float64
            )
            K_r = _slice_s(
                _assemble_3d_solid_term(
                    model, cells, c_mats_r, y_mats=y_unit, z_pat=z_pat, x_pat=x_pat
                )
            )
            K_basis = tuple(
                _slice_s(
                    _assemble_3d_solid_term(
                        model,
                        cells,
                        np.broadcast_to(basis_mats[c], (len(cells), 6, 6)),
                        y_mats=y_unit,
                        z_pat=z_pat,
                        x_pat=x_pat,
                    )
                )
                for c in range(n_basis)
            )
            v_cells = cells[model.s_cell_has_visco[cells] != 0]
            if len(v_cells) > 0:
                cv_mats = np.array(
                    [voigt21_to_matrix(v) for v in model.s_cell_Dv[v_cells]], dtype=np.float64
                )
                D_visc_r = _slice_s(
                    _assemble_3d_solid_term(
                        model, v_cells, cv_mats, y_mats=y_unit, z_pat=z_pat, x_pat=x_pat
                    )
                )
            else:
                D_visc_r = sp.csr_matrix((ns, ns), dtype=np.float64)

            if g_tot_s is not None and np.any(g_tot_s != 0.0):
                d_ms_diag = alpha * np.repeat(g_tot_s * ms_node_r, 3)
                D_msponge_r = _slice_s(sp.diags(d_ms_diag, format="csr"))
            else:
                D_msponge_r = sp.csr_matrix((ns, ns), dtype=np.float64)

            D_ksponge_r = _solid_ksponge_3d(cells, c_mats_r)
            D_ksponge_basis = (
                tuple(
                    _solid_ksponge_3d(cells, np.broadcast_to(basis_mats[c], (len(cells), 6, 6)))
                    for c in range(n_basis)
                )
                if (D_ksponge_r.nnz > 0 and n_basis > 0)
                else None
            )
            solid_regions.append(
                SolidRegionBasis(
                    name=rs.name,
                    M_L=M_L_r,
                    K=K_r,
                    D_base=D_base,
                    K_voigt_unit=K_basis,
                    D_visc=D_visc_r,
                    D_msponge=D_msponge_r,
                    D_ksponge=D_ksponge_r,
                    D_ksponge_voigt_unit=D_ksponge_basis,
                )
            )
        else:
            wy_r = np.zeros(model.Ny_f, dtype=np.float64)
            wy_geom_r = np.zeros(model.Ny_f, dtype=np.float64)
            for ey in cells:
                yb_e = int(model.f_cell_node_base[ey])
                wy_r[yb_e : yb_e + p1] += model.f_cell_inv_K[ey] * model.f_cell_hy[ey] * gll
                wy_geom_r[yb_e : yb_e + p1] += model.f_cell_hy[ey] * gll
            mp_node_r = (
                wy_r[:, None, None] * model.wz[None, :, None] * model.wx[None, None, :]
            ).ravel()
            M_L_r = mp_node_r[fp].copy() if np_ != nf_all else mp_node_r

            ip_yr, idx_yr, sl_yr = _build_1d_pattern(model.Ny_f, model.f_cell_node_base[cells], p1)
            nnz_yr = len(idx_yr)
            my_r = _asm_1d_data(
                sl_yr,
                nnz_yr,
                (model.f_cell_inv_rho[cells] * model.f_cell_hy[cells])[:, None, None] * m1[None],
                len(cells),
            )
            ky_r = _asm_1d_data(
                sl_yr,
                nnz_yr,
                (model.f_cell_inv_rho[cells] / model.f_cell_hy[cells])[:, None, None] * k1[None],
                len(cells),
            )
            K_r = _slice_p(
                _assemble_3d_fluid_term(
                    model,
                    cells,
                    y_m_data=my_r,
                    y_k_data=ky_r,
                    ip_y=ip_yr,
                    idx_y=idx_yr,
                    z_pat=(ip_z, idx_z, mz_d, kz_d),
                    x_pat=(ip_x, idx_x, mx_d, kx_d),
                )
            )

            if g_tot_f is not None and np.any(g_tot_f != 0.0):
                D_msponge_r = _slice_p(sp.diags(alpha * g_tot_f * mp_node_r, format="csr"))
            else:
                D_msponge_r = sp.csr_matrix((np_, np_), dtype=np.float64)

            dks_parts: list[sp.csr_matrix] = []
            if beta != 0.0 and len(cells) > 0:
                gy_sub = cells[model.f_cell_has_gy[cells] != 0]
                if len(gy_sub) > 0:
                    ip_yg, idx_yg, sl_yg = _build_1d_pattern(
                        model.Ny_f, model.f_cell_node_base[gy_sub], p1
                    )
                    smy, sky, _, _ = _build_1d_gll_weighted(
                        deg,
                        1.0,
                        model.f_gy_node,
                        model.f_cell_node_base[gy_sub],
                        False,
                        model.Ny_f,
                    )
                    inv_r_g = model.f_cell_inv_rho[gy_sub]
                    hy_g = model.f_cell_hy[gy_sub]
                    dks_parts.append(
                        _assemble_3d_fluid_term(
                            model,
                            gy_sub,
                            y_m_data=_asm_1d_data(
                                sl_yg,
                                len(idx_yg),
                                (beta * inv_r_g * hy_g)[:, None, None] * smy,
                                len(gy_sub),
                            ),
                            y_k_data=_asm_1d_data(
                                sl_yg,
                                len(idx_yg),
                                (beta * inv_r_g / hy_g)[:, None, None] * sky,
                                len(gy_sub),
                            ),
                            ip_y=ip_yg,
                            idx_y=idx_yg,
                            z_pat=(ip_z, idx_z, mz_d, kz_d),
                            x_pat=(ip_x, idx_x, mx_d, kx_d),
                        )
                    )
                if z_sp_pat is not None:
                    dks_parts.append(
                        _assemble_3d_fluid_term(
                            model,
                            cells,
                            y_m_data=beta * my_r,
                            y_k_data=beta * ky_r,
                            ip_y=ip_yr,
                            idx_y=idx_yr,
                            z_pat=z_sp_pat[:4],
                            x_pat=(ip_x, idx_x, mx_d, kx_d),
                        )
                    )
                if x_sp_pat is not None:
                    dks_parts.append(
                        _assemble_3d_fluid_term(
                            model,
                            cells,
                            y_m_data=beta * my_r,
                            y_k_data=beta * ky_r,
                            ip_y=ip_yr,
                            idx_y=idx_yr,
                            z_pat=(ip_z, idx_z, mz_d, kz_d),
                            x_pat=x_sp_pat[:4],
                        )
                    )
            D_ksponge_r = (
                sp.csr_matrix((np_, np_), dtype=np.float64)
                if not dks_parts
                else _slice_p(
                    dks_parts[0]
                    if len(dks_parts) == 1
                    else sum(dks_parts[1:], dks_parts[0]).tocsr()
                )
            )

            # Exact collocated GLL 6-face radiation matrix for this fluid region
            if model.has_f_rad:
                reg = reg_by_name[rs.name]
                inv_zc = 1.0 / (float(reg["rho"]) * float(reg["c_fluid"]))
                rad_diag = np.zeros((model.Ny_f, Nz, Nx), dtype=np.float64)
                if not model.periodic_x:
                    left_mask = model.rad_left_diag != 0.0
                    if np.any(left_mask):
                        rad_diag[:, :, 0] += inv_zc * (
                            (wy_geom_r * left_mask)[:, None] * model.wz[None, :]
                        )
                    right_mask = model.rad_right_diag != 0.0
                    if np.any(right_mask):
                        rad_diag[:, :, Nx - 1] += inv_zc * (
                            (wy_geom_r * right_mask)[:, None] * model.wz[None, :]
                        )
                if not model.periodic_z:
                    back_mask = model.rad_back_diag != 0.0
                    if np.any(back_mask):
                        rad_diag[:, 0, :] += inv_zc * (
                            (wy_geom_r * back_mask)[:, None] * model.wx[None, :]
                        )
                    front_mask = model.rad_front_diag != 0.0
                    if np.any(front_mask):
                        rad_diag[:, Nz - 1, :] += inv_zc * (
                            (wy_geom_r * front_mask)[:, None] * model.wx[None, :]
                        )
                if rs.node_row_start == 0 and model.rad_y_diag[0] != 0.0:
                    rad_diag[0, :, :] += inv_zc * (model.wz[:, None] * model.wx[None, :])
                if rs.node_row_end == model.Ny_f - 1 and model.rad_y_diag[-1] != 0.0:
                    rad_diag[model.Ny_f - 1, :, :] += inv_zc * (
                        model.wz[:, None] * model.wx[None, :]
                    )
                rad_flat = rad_diag.ravel()
                D_rad_r = (
                    _slice_p(sp.diags(rad_flat, format="csr"))
                    if np.any(rad_flat != 0.0)
                    else sp.csr_matrix((np_, np_), dtype=np.float64)
                )
            else:
                D_rad_r = sp.csr_matrix((np_, np_), dtype=np.float64)

            fluid_regions.append(
                FluidRegionBasis(
                    name=rs.name,
                    M_L=M_L_r,
                    K=K_r,
                    D_msponge=D_msponge_r,
                    D_ksponge=D_ksponge_r,
                    D_rad=D_rad_r,
                )
            )

    sens_f_idx: int | None = None
    sens_f_indices: tuple[int, ...] | None = None
    if model.observable == "particle_velocity" and fluid_regions:
        name_to_fidx = {fr.name: i for i, fr in enumerate(fluid_regions)}
        n_sens = len(model.sensor_x)
        s_names = getattr(model, "sensor_regions", None)
        if s_names and len(s_names) == n_sens and all(name in name_to_fidx for name in s_names):
            sens_f_indices = tuple(name_to_fidx[name] for name in s_names)
        elif n_sens == 0:
            sens_f_indices = ()
        elif getattr(model, "sens_ybase", None) is not None and len(model.sens_ybase) == n_sens:
            f_slices = [rs for rs in model.regions if rs.is_fluid]
            mapped: list[int] = []
            for yb in model.sens_ybase:
                yb_i = int(yb)
                hit = next(
                    (
                        fi
                        for fi, rs in enumerate(f_slices)
                        if rs.node_row_start <= yb_i < rs.node_row_end
                    ),
                    -1,
                )
                if hit < 0:
                    break
                mapped.append(hit)
            if len(mapped) == n_sens:
                sens_f_indices = tuple(mapped)
        if sens_f_indices is None and model.sensor_region is not None:
            s_name = model.sensor_region.get("name")
            if s_name in name_to_fidx:
                sens_f_indices = (name_to_fidx[s_name],) * n_sens
        if sens_f_indices and len(set(sens_f_indices)) == 1:
            sens_f_idx = sens_f_indices[0]

    return RegionOperatorBasis(
        ops=ops,
        solid_regions=tuple(solid_regions),
        fluid_regions=tuple(fluid_regions),
        sensor_fluid_region_idx=sens_f_idx,
        sensor_fluid_region_indices=sens_f_indices,
    )


def assemble_region_basis(
    model: Any,
    *,
    parameterization: str = "auto",
) -> RegionOperatorBasis:
    """Assemble per-region & per-Voigt operator basis for 2D/3D structured or unstructured models."""
    dim = int(getattr(model, "dim", model.cfg.get("dimension", 2)))
    if dim == 3:
        param = "scalar" if str(parameterization).strip().lower() == "auto" else parameterization
        if getattr(model, "is_unstructured", False):
            from wavesimfem.unstructured_ops_3d import assemble_unstructured_region_basis_3d

            basis_3d: RegionOperatorBasis = assemble_unstructured_region_basis_3d(
                model, parameterization=param
            )
            return basis_3d
        return assemble_region_basis_3d(model, parameterization=param)

    param2 = str(parameterization).strip().lower()
    if param2 not in ("auto", "voigt"):
        raise ValueError(
            f"2D assemble_region_basis supports parameterization='auto' or 'voigt', got {parameterization!r}"
        )
    if getattr(model, "is_unstructured", False):
        from wavesimfem.unstructured_ops import assemble_unstructured_region_basis

        basis_2d: RegionOperatorBasis = assemble_unstructured_region_basis(model)
        return basis_2d

    assert isinstance(model, StructuredWaveModel)
    ops = assemble_sparse_operators(model)
    deg = model.degree
    p1 = deg + 1
    nx, Nx, hx = model.nx, model.Nx, model.hx
    _, gll, m1, k1, g1 = _ref_1d_basis(deg, model.quadrature)
    alpha, beta = model.alpha_sp, model.beta_sp

    x_bases = np.arange(nx, dtype=np.int32) * np.int32(deg)
    ip_x, idx_x, sl_x = _build_1d_pattern(Nx, x_bases, p1)
    nnz_x = len(idx_x)
    mx_d = _asm_1d_data(sl_x, nnz_x, hx * m1, nx)
    kx_d = _asm_1d_data(sl_x, nnz_x, (1.0 / hx) * k1, nx)
    gx_d = _asm_1d_data(sl_x, nnz_x, g1, nx)
    gxt_d = _asm_1d_data(sl_x, nnz_x, g1.T, nx)

    gx_cols = np.flatnonzero(model.col_has_gx)
    gx_cache: tuple[Any, ...] | None = None
    if len(gx_cols) > 0 and (alpha != 0.0 or beta != 0.0):
        x_gx = gx_cols.astype(np.int32) * np.int32(deg)
        ip_xs, idx_xs, sl_xs = _build_1d_pattern(Nx, x_gx, p1)
        nnz_xs = len(idx_xs)
        n_gx = len(gx_cols)
        gx_cache = (
            ip_xs,
            idx_xs,
            _asm_1d_data(sl_xs, nnz_xs, hx * model.sx_m[gx_cols], n_gx),
            _asm_1d_data(sl_xs, nnz_xs, (1.0 / hx) * model.sx_k[gx_cols], n_gx),
            _asm_1d_data(sl_xs, nnz_xs, model.sx_g[gx_cols], n_gx),
            _asm_1d_data(sl_xs, nnz_xs, np.swapaxes(model.sx_g[gx_cols], -1, -2), n_gx),
        )

    solid_regions: list[SolidRegionBasis] = []
    fluid_regions: list[FluidRegionBasis] = []
    a_tab = np.arange(p1, dtype=np.int32)
    ns_nodes = model.Ny_s * Nx
    ns_dofs = model.n_solid_dofs
    nf_all = model.n_fluid_all_dofs
    fp = ops.free_p_idx

    for rs in model.regions:
        cells = np.arange(rs.cell_row_start, rs.cell_row_end, dtype=np.int64)
        if not rs.is_fluid:
            # Lumped mass contribution of solid region r
            wy_r = np.zeros(model.Ny_s, dtype=np.float64)
            for ey in cells:
                yb_e = int(model.s_cell_node_base[ey])
                wy_r[yb_e : yb_e + p1] += model.s_cell_rho[ey] * model.s_cell_hy[ey] * gll
            M_L_r = np.repeat((wy_r[:, None] * model.wx[None, :]).ravel(), 2)

            D_cells = model.s_cell_D[cells]
            D_base = D_cells[0].copy() if len(cells) > 0 else np.zeros(6, dtype=np.float64)
            K_r = _assemble_structured_solid_region_k(
                model, cells, D_cells, ip_x, idx_x, mx_d, kx_d, gx_d, gxt_d
            )
            K_voigt = tuple(
                _assemble_structured_solid_region_k(
                    model,
                    cells,
                    np.broadcast_to(_VOIGT_UNIT_6[c], (len(cells), 6)),
                    ip_x,
                    idx_x,
                    mx_d,
                    kx_d,
                    gx_d,
                    gxt_d,
                )
                for c in range(6)
            )
            visco_cells = cells[model.s_cell_has_visco[cells] != 0]
            D_visc_r = (
                _assemble_structured_solid_region_k(
                    model,
                    visco_cells,
                    model.s_cell_Dv[visco_cells],
                    ip_x,
                    idx_x,
                    mx_d,
                    kx_d,
                    gx_d,
                    gxt_d,
                )
                if len(visco_cells) > 0
                else sp.csr_matrix((ns_dofs, ns_dofs), dtype=np.float64)
            )

            # Mass-proportional sponge damping (alpha_sp * rho)
            ms_parts: list[sp.csr_matrix] = []
            if alpha != 0.0 and len(cells) > 0:
                gy_sub = cells[model.s_cell_has_gy[cells] != 0]
                if len(gy_sub) > 0:
                    ip_yg, idx_yg, sl_yg = _build_1d_pattern(
                        model.Ny_s, model.s_cell_node_base[gy_sub], p1
                    )
                    my_g = _asm_1d_data(
                        sl_yg,
                        len(idx_yg),
                        (alpha * model.s_cell_rho[gy_sub] * model.s_cell_hy[gy_sub])[:, None, None]
                        * model.s_sy_m[gy_sub],
                        len(gy_sub),
                    )
                    ip_2dg, idx_2dg, iy_mg, ix_mg = _build_kron_maps(ip_yg, idx_yg, ip_x, idx_x, Nx)
                    d_gy = _diag_kron_eye2(my_g[iy_mg] * mx_d[ix_mg], idx_2dg, ip_2dg, ns_nodes)
                    d_gy.eliminate_zeros()
                    ms_parts.append(d_gy)
                if gx_cache is not None:
                    ip_xs, idx_xs, smx_d = gx_cache[0], gx_cache[1], gx_cache[2]
                    ip_y, idx_y, sl_y = _build_1d_pattern(
                        model.Ny_s, model.s_cell_node_base[cells], p1
                    )
                    my_r = _asm_1d_data(
                        sl_y,
                        len(idx_y),
                        (alpha * model.s_cell_rho[cells] * model.s_cell_hy[cells])[:, None, None]
                        * m1[None],
                        len(cells),
                    )
                    ip_2ds, idx_2ds, iy_ms, ix_ms = _build_kron_maps(ip_y, idx_y, ip_xs, idx_xs, Nx)
                    d_gx = _diag_kron_eye2(my_r[iy_ms] * smx_d[ix_ms], idx_2ds, ip_2ds, ns_nodes)
                    d_gx.eliminate_zeros()
                    ms_parts.append(d_gx)
            D_msponge_r = (
                sp.csr_matrix((ns_dofs, ns_dofs), dtype=np.float64)
                if not ms_parts
                else (ms_parts[0] if len(ms_parts) == 1 else sum(ms_parts[1:], ms_parts[0]).tocsr())
            )
            D_msponge_r.eliminate_zeros()

            D_ksponge_r = _assemble_structured_solid_region_ksponge(
                model, cells, D_cells, ip_x, idx_x, mx_d, kx_d, gx_d, gxt_d, gx_cache
            )
            D_ksponge_voigt = (
                tuple(
                    _assemble_structured_solid_region_ksponge(
                        model,
                        cells,
                        np.broadcast_to(_VOIGT_UNIT_6[c], (len(cells), 6)),
                        ip_x,
                        idx_x,
                        mx_d,
                        kx_d,
                        gx_d,
                        gxt_d,
                        gx_cache,
                    )
                    for c in range(6)
                )
                if D_ksponge_r.nnz > 0
                else None
            )

            solid_regions.append(
                SolidRegionBasis(
                    name=rs.name,
                    M_L=M_L_r,
                    K=K_r,
                    D_base=D_base,
                    K_voigt_unit=K_voigt,
                    D_visc=D_visc_r,
                    D_msponge=D_msponge_r,
                    D_ksponge=D_ksponge_r,
                    D_ksponge_voigt_unit=D_ksponge_voigt,
                )
            )
        else:
            # Fluid region basis
            wy_r = np.zeros(model.Ny_f, dtype=np.float64)
            for ey in cells:
                yb_e = int(model.f_cell_node_base[ey])
                wy_r[yb_e : yb_e + p1] += model.f_cell_inv_K[ey] * model.f_cell_hy[ey] * gll
            M_L_r = (wy_r[:, None] * model.wx[None, :]).ravel()[fp].copy()

            yb = model.f_cell_node_base[cells]
            hy = model.f_cell_hy[cells]
            inv_K = model.f_cell_inv_K[cells]
            inv_rho = model.f_cell_inv_rho[cells]
            nc = len(cells)

            def _restrict_free(mat_full: sp.csr_matrix) -> sp.csr_matrix:
                if model.n_fluid_dofs == nf_all:
                    mat_full.eliminate_zeros()
                    return mat_full
                out = mat_full[fp, :][:, fp].tocsr()
                out.eliminate_zeros()
                return out

            ip_y, idx_y, sl_y = _build_1d_pattern(model.Ny_f, yb, p1)
            nnz_y = len(idx_y)
            ip_2d, idx_2d, iy_m, ix_m = _build_kron_maps(ip_y, idx_y, ip_x, idx_x, Nx)
            my_invK = _asm_1d_data(sl_y, nnz_y, (inv_K * hy)[:, None, None] * m1[None], nc)
            my_invR = _asm_1d_data(sl_y, nnz_y, (inv_rho * hy)[:, None, None] * m1[None], nc)
            ky_invR = _asm_1d_data(sl_y, nnz_y, (inv_rho / hy)[:, None, None] * k1[None], nc)
            K_r_full = sp.csr_matrix(
                (my_invR[iy_m] * kx_d[ix_m] + ky_invR[iy_m] * mx_d[ix_m], idx_2d, ip_2d),
                shape=(nf_all, nf_all),
            )
            K_r = _restrict_free(K_r_full)

            # Mass-proportional & stiffness-proportional fluid sponges
            dms_parts: list[sp.csr_matrix] = []
            dks_parts: list[sp.csr_matrix] = []
            if gx_cache is not None and nc > 0:
                ip_xs, idx_xs, smx_d, skx_d = gx_cache[0], gx_cache[1], gx_cache[2], gx_cache[3]
                ip_2ds, idx_2ds, iy_ms, ix_ms = _build_kron_maps(ip_y, idx_y, ip_xs, idx_xs, Nx)
                if alpha != 0.0:
                    dms_parts.append(
                        sp.csr_matrix(
                            (
                                (alpha * my_invK)[iy_ms] * smx_d[ix_ms],
                                idx_2ds.copy(),
                                ip_2ds.copy(),
                            ),
                            shape=(nf_all, nf_all),
                        )
                    )
                if beta != 0.0:
                    dks_parts.append(
                        sp.csr_matrix(
                            (
                                (beta * my_invR)[iy_ms] * skx_d[ix_ms]
                                + (beta * ky_invR)[iy_ms] * smx_d[ix_ms],
                                idx_2ds.copy(),
                                ip_2ds.copy(),
                            ),
                            shape=(nf_all, nf_all),
                        )
                    )

            gy_mask = model.f_cell_has_gy[cells] != 0
            gy_sub = cells[gy_mask]
            if len(gy_sub) > 0 and (alpha != 0.0 or beta != 0.0):
                ip_yg, idx_yg, sl_yg = _build_1d_pattern(
                    model.Ny_f, model.f_cell_node_base[gy_sub], p1
                )
                nnz_yg = len(idx_yg)
                n_gy = len(gy_sub)
                hy_g = model.f_cell_hy[gy_sub]
                sm_y = model.f_sy_m[gy_sub]
                sk_y = model.f_sy_k[gy_sub]
                ip_2dg, idx_2dg, iy_mg, ix_mg = _build_kron_maps(ip_yg, idx_yg, ip_x, idx_x, Nx)
                if alpha != 0.0:
                    smy_k = _asm_1d_data(
                        sl_yg,
                        nnz_yg,
                        (alpha * model.f_cell_inv_K[gy_sub] * hy_g)[:, None, None] * sm_y,
                        n_gy,
                    )
                    dms_parts.append(
                        sp.csr_matrix(
                            (smy_k[iy_mg] * mx_d[ix_mg], idx_2dg.copy(), ip_2dg.copy()),
                            shape=(nf_all, nf_all),
                        )
                    )
                if beta != 0.0:
                    smy_r = _asm_1d_data(
                        sl_yg,
                        nnz_yg,
                        (beta * model.f_cell_inv_rho[gy_sub] * hy_g)[:, None, None] * sm_y,
                        n_gy,
                    )
                    sky_r = _asm_1d_data(
                        sl_yg,
                        nnz_yg,
                        (beta * model.f_cell_inv_rho[gy_sub] / hy_g)[:, None, None] * sk_y,
                        n_gy,
                    )
                    dks_parts.append(
                        sp.csr_matrix(
                            (
                                smy_r[iy_mg] * kx_d[ix_mg] + sky_r[iy_mg] * mx_d[ix_mg],
                                idx_2dg.copy(),
                                ip_2dg.copy(),
                            ),
                            shape=(nf_all, nf_all),
                        )
                    )

            D_msponge_r = (
                sp.csr_matrix((model.n_fluid_dofs, model.n_fluid_dofs), dtype=np.float64)
                if not dms_parts
                else _restrict_free(
                    dms_parts[0]
                    if len(dms_parts) == 1
                    else sum(dms_parts[1:], dms_parts[0]).tocsr()
                )
            )
            D_ksponge_r = (
                sp.csr_matrix((model.n_fluid_dofs, model.n_fluid_dofs), dtype=np.float64)
                if not dks_parts
                else _restrict_free(
                    dks_parts[0]
                    if len(dks_parts) == 1
                    else sum(dks_parts[1:], dks_parts[0]).tocsr()
                )
            )

            # Exterior radiation BCs belonging to this fluid region
            rad_r: list[np.ndarray] = []
            rad_c: list[np.ndarray] = []
            rad_v: list[np.ndarray] = []
            for col_idx, rad_arr in ((0, model.rad_left), (Nx - 1, model.rad_right)):
                act = cells[rad_arr[cells] != 0.0]
                if len(act) == 0:
                    continue
                nodes_1d = (model.f_cell_node_base[act, None] + a_tab[None, :]) * np.int32(
                    Nx
                ) + np.int32(col_idx)
                rad_r.append(np.broadcast_to(nodes_1d[:, :, None], (len(act), p1, p1)).ravel())
                rad_c.append(np.broadcast_to(nodes_1d[:, None, :], (len(act), p1, p1)).ravel())
                rad_v.append(
                    ((rad_arr[act] * model.f_cell_hy[act])[:, None, None] * m1[None, :, :]).ravel()
                )
            x_all = np.arange(nx, dtype=np.int32) * np.int32(deg)
            for gj in range(rs.node_row_start, rs.node_row_end + 1):
                imp = float(model.rad_horiz[gj])
                if imp == 0.0:
                    continue
                nodes_1d = np.int32(gj * Nx) + (x_all[:, None] + a_tab[None, :])
                rad_r.append(np.broadcast_to(nodes_1d[:, :, None], (nx, p1, p1)).ravel())
                rad_c.append(np.broadcast_to(nodes_1d[:, None, :], (nx, p1, p1)).ravel())
                rad_v.append(np.broadcast_to((imp * hx * m1)[None, :, :], (nx, p1, p1)).ravel())
            if rad_r:
                d_rad_full = sp.coo_matrix(
                    (np.concatenate(rad_v), (np.concatenate(rad_r), np.concatenate(rad_c))),
                    shape=(nf_all, nf_all),
                ).tocsr()
                D_rad_r = _restrict_free(d_rad_full)
            else:
                D_rad_r = sp.csr_matrix((model.n_fluid_dofs, model.n_fluid_dofs), dtype=np.float64)

            fluid_regions.append(
                FluidRegionBasis(
                    name=rs.name,
                    M_L=M_L_r,
                    K=K_r,
                    D_msponge=D_msponge_r,
                    D_ksponge=D_ksponge_r,
                    D_rad=D_rad_r,
                )
            )

    sens_f_idx: int | None = None
    sens_f_indices: tuple[int, ...] | None = None
    if model.observable == "particle_velocity" and fluid_regions:
        name_to_fidx = {fr.name: i for i, fr in enumerate(fluid_regions)}
        n_sens = len(model.sensor_x)
        s_names = getattr(model, "sensor_regions", None)
        if s_names and len(s_names) == n_sens and all(name in name_to_fidx for name in s_names):
            sens_f_indices = tuple(name_to_fidx[name] for name in s_names)
        elif n_sens == 0:
            sens_f_indices = ()
        elif getattr(model, "sens_ybase", None) is not None and len(model.sens_ybase) == n_sens:
            f_slices = [rs for rs in model.regions if rs.is_fluid]
            mapped: list[int] = []
            for yb in model.sens_ybase:
                yb_i = int(yb)
                hit = next(
                    (
                        fi
                        for fi, rs in enumerate(f_slices)
                        if rs.node_row_start <= yb_i < rs.node_row_end
                    ),
                    -1,
                )
                if hit < 0:
                    break
                mapped.append(hit)
            if len(mapped) == n_sens:
                sens_f_indices = tuple(mapped)
        if sens_f_indices is None and model.sensor_region is not None:
            s_name = model.sensor_region.get("name")
            if s_name in name_to_fidx:
                sens_f_indices = (name_to_fidx[s_name],) * n_sens
        if sens_f_indices and len(set(sens_f_indices)) == 1:
            sens_f_idx = sens_f_indices[0]

    return RegionOperatorBasis(
        ops=ops,
        solid_regions=tuple(solid_regions),
        fluid_regions=tuple(fluid_regions),
        sensor_fluid_region_idx=sens_f_idx,
        sensor_fluid_region_indices=sens_f_indices,
    )
