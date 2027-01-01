"""Certified Gershgorin and product-norm spectral bounds for sparse operators."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sp

from wavesimfem._sparse.operators import SparseWaveOperators
from wavesimfem.numerics import (
    RK4_STABILITY_RADIUS,
    coupled_spectral_radius,
    csr_row_abs_sums,
    operator_bound,
)


def coupled_bounds_from_sparse(ops: SparseWaveOperators) -> dict[str, float]:
    """Conservative Gershgorin spectral certificate directly from :class:`SparseWaveOperators`."""
    bk_s = operator_bound(ops.K_s, ops.M_s_lump) if ops.n_solid_dofs > 0 else 0.0
    bd_s = operator_bound(ops.D_s, ops.M_s_lump) if ops.n_solid_dofs > 0 else 0.0
    bk_p = operator_bound(ops.K_p, ops.M_p_lump) if ops.n_fluid_dofs > 0 else 0.0
    bd_p = operator_bound(ops.D_p, ops.M_p_lump) if ops.n_fluid_dofs > 0 else 0.0

    g_coupling = 0.0
    if ops.n_solid_dofs > 0 and ops.n_fluid_dofs > 0 and ops.C.nnz > 0:
        inv_s = 1.0 / np.sqrt(ops.M_s_lump)
        inv_p = 1.0 / np.sqrt(ops.M_p_lump)
        c_scaled = (sp.diags(inv_s) @ ops.C @ sp.diags(inv_p)).tocsr()
        norm_inf = float(np.max(csr_row_abs_sums(c_scaled.indptr, c_scaled.data), initial=0.0))
        c_csc = c_scaled.tocsc()
        norm_1 = float(np.max(csr_row_abs_sums(c_csc.indptr, c_csc.data), initial=0.0))
        g_coupling = float(math.sqrt(norm_1 * norm_inf))

    if not all(math.isfinite(v) for v in (bk_s, bd_s, bk_p, bd_p, g_coupling)):
        raise ValueError("Sparse operators contain non-finite entries")
    k_max = max(bk_s, bk_p)
    d_max = max(bd_s, bd_p)
    radius = coupled_spectral_radius(k_max, d_max, g_coupling)
    dt_limit = float(RK4_STABILITY_RADIUS / radius) if radius > 0.0 else float("inf")
    return {
        "stiffness": float(k_max),
        "stiffness_solid": float(bk_s),
        "stiffness_fluid": float(bk_p),
        "damping": float(d_max),
        "damping_solid": float(bd_s),
        "damping_fluid": float(bd_p),
        "coupling": float(g_coupling),
        "radius": float(radius),
        "dt_limit": dt_limit,
    }


def coupled_lanczos_bounds_from_sparse(
    ops: SparseWaveOperators,
    *,
    backend: Any | None = None,
    n_iters: int = 60,
    safety: float = 1.005,
) -> dict[str, float]:
    """Certified tight spectral bounds for sparse explicit RK4 operators.

    For symmetric normalized operators ``A = M_L^{-1/2} K M_L^{-1/2}``, uses the
    rigorous norm hierarchy ``||A||_2 <= sqrt(||A @ A||_inf) <= ||A||_inf``
    evaluated in row chunks to bound peak memory; for coupling ``C`` uses
    ``||C||_2 <= sqrt(||C^T C||_inf)`` (or ``C C^T``). Operators whose average
    product multiply density exceeds the sparse fill guard fall back cleanly to
    the cheaper symmetric/Gershgorin upper bound.
    """
    if (
        isinstance(n_iters, (bool, np.bool_))
        or not isinstance(n_iters, (int, np.integer))
        or n_iters < 1
    ):
        raise ValueError("n_iters must be a positive integer")
    if isinstance(safety, (bool, np.bool_)) or not math.isfinite(safety) or safety < 1.0:
        raise ValueError("safety must be finite and >= 1")
    del backend  # row-chunked CPU sparse norms are deterministic, O(N), and avoid GPU uploads
    gersh = coupled_bounds_from_sparse(ops)

    def _norm_mat(mat: sp.csr_matrix, inv_l: np.ndarray, inv_r: np.ndarray) -> sp.csr_matrix:
        if mat.shape[0] == 0 or mat.shape[1] == 0 or mat.nnz == 0:
            return sp.csr_matrix(mat.shape, dtype=np.float64)
        out = mat.copy()
        rows = np.repeat(np.arange(out.shape[0], dtype=np.intp), np.diff(out.indptr))
        out.data = out.data * (inv_l[rows] * inv_r[out.indices])
        out.eliminate_zeros()
        return out

    inv_s = 1.0 / np.sqrt(ops.M_s_lump) if ops.n_solid_dofs > 0 else np.empty(0, dtype=np.float64)
    inv_p = 1.0 / np.sqrt(ops.M_p_lump) if ops.n_fluid_dofs > 0 else np.empty(0, dtype=np.float64)

    def _product_certificate(left: sp.csr_matrix, right: sp.csr_matrix) -> float | None:
        # Guard against dense product blowup via per-row multiply density while keeping
        # arbitrarily large sparse 2D FEM meshes fast and O(chunk) in memory.
        n_rows = left.shape[0]
        if n_rows == 0 or left.nnz == 0 or right.nnz == 0:
            return 0.0
        col_counts = np.diff(left.tocsc().indptr).astype(np.float64)
        row_counts = np.diff(right.indptr).astype(np.float64)
        work = float(col_counts @ row_counts)
        if work / n_rows > 10_000.0:
            return None
        max_sum = 0.0
        chunk_rows = 4096
        for start in range(0, n_rows, chunk_rows):
            block = (left[start : start + chunk_rows] @ right).tocsr()
            if block.nnz:
                max_sum = max(max_sum, float(np.max(csr_row_abs_sums(block.indptr, block.data))))
        return max_sum

    elem_bounds = getattr(ops, "element_bounds", None)

    def _sym_norm(mat: sp.csr_matrix, inv_m: np.ndarray, cap: float, key: str) -> float:
        if mat.nnz == 0 or cap <= 0.0:
            return 0.0
        normalized = _norm_mat(mat, inv_m, inv_m)
        sym_inf = float(np.max(csr_row_abs_sums(normalized.indptr, normalized.data), initial=0.0))
        tight_cap = min(float(cap), sym_inf)
        if elem_bounds is not None and key in elem_bounds:
            # Certified local Rayleigh-quotient bound: sum_e K_e <= max_e(lam_e) sum_e M_{e,L}
            tight_cap = min(tight_cap, float(elem_bounds[key]) * (1.0 + 1e-12))
        certificate = _product_certificate(normalized, normalized)
        if certificate is None:
            return tight_cap
        return float(min(tight_cap, safety * math.sqrt(certificate)))

    bk_s = _sym_norm(ops.K_s, inv_s, gersh["stiffness_solid"], "stiffness_solid")
    bd_s = _sym_norm(ops.D_s, inv_s, gersh["damping_solid"], "damping_solid")
    bk_p = _sym_norm(ops.K_p, inv_p, gersh["stiffness_fluid"], "stiffness_fluid")
    bd_p = _sym_norm(ops.D_p, inv_p, gersh["damping_fluid"], "damping_fluid")

    g_coupling = 0.0
    if ops.n_solid_dofs > 0 and ops.n_fluid_dofs > 0 and ops.C.nnz > 0 and gersh["coupling"] > 0.0:
        c_norm = _norm_mat(ops.C, inv_s, inv_p)
        if ops.n_fluid_dofs <= ops.n_solid_dofs:
            certificate = _product_certificate(c_norm.T.tocsr(), c_norm)
        else:
            certificate = _product_certificate(c_norm, c_norm.T.tocsr())
        g_coupling = float(gersh["coupling"])
        if certificate is not None:
            g_coupling = float(min(g_coupling, safety * math.sqrt(max(0.0, certificate))))

    if not all(math.isfinite(v) for v in (bk_s, bd_s, bk_p, bd_p, g_coupling)):
        raise ValueError("Sparse operators contain non-finite entries")
    k_max = max(bk_s, bk_p)
    d_max = max(bd_s, bd_p)
    radius = min(gersh["radius"], coupled_spectral_radius(k_max, d_max, g_coupling))
    dt_limit = float(RK4_STABILITY_RADIUS / radius) if radius > 0.0 else float("inf")
    return {
        "stiffness": float(k_max),
        "stiffness_solid": float(bk_s),
        "stiffness_fluid": float(bk_p),
        "damping": float(d_max),
        "damping_solid": float(bd_s),
        "damping_fluid": float(bd_p),
        "coupling": float(g_coupling),
        "radius": float(radius),
        "dt_limit": dt_limit,
        "gershgorin_dt_limit": float(gersh["dt_limit"]),
    }
