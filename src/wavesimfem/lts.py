"""Certified-bound 2-level Local Time Stepping (LTS-RK4) partitioning and source tables.

# shortcut: 2-level coarse/fine LTS only; upgrade to multi-tier tree only if >30:1 multi-scale meshes arise
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp

from wavesimfem.numerics import (
    RK4_STABILITY_RADIUS,
    coupled_spectral_radius,
    csr_row_abs_sums,
)

if TYPE_CHECKING:
    from wavesimfem.matrix_free.model import StructuredWaveModel
    from wavesimfem.matrix_free.model_3d import StructuredWaveModel3D
    from wavesimfem.sparse_ops import SparseWaveOperators

__all__ = [
    "LTSPartition",
    "SlabCut",
    "SlabLTSPartition",
    "build_lts_partition",
    "build_slab_lts_partition",
    "precompute_lts_source_tables",
]

_AUTO_MIN_WORK_REDUCTION = 1.35
_AUTO_CANDIDATE_RATIOS = (2, 3, 4, 6, 8, 12, 16)


def _validate_subcycling(subcycling: str | int) -> str | int:
    """Validate LTS ``subcycling`` setting (``'off'``, ``'auto'``, or integer ``>= 2``)."""
    if isinstance(subcycling, str):
        norm = subcycling.strip().lower()
        if norm in ("off", "auto"):
            return norm
        raise ValueError(
            f"subcycling must be 'auto', 'off', or an integer >= 2, got {subcycling!r}"
        )
    if isinstance(subcycling, (bool, np.bool_)) or not isinstance(subcycling, (int, np.integer)):
        raise ValueError(
            f"subcycling must be 'auto', 'off', or an integer >= 2, got {subcycling!r}"
        )
    p_val = int(subcycling)
    if p_val < 2:
        raise ValueError(
            f"subcycling must be 'auto', 'off', or an integer >= 2, got {subcycling!r}"
        )
    return p_val


@dataclass(frozen=True)
class LTSPartition:
    """Certified 2-level CSR partition into contiguous ``[F_in | H | dC | C_in]`` blocks."""

    p: int
    omega_all: float
    omega_coarse: float
    dt_coarse_limit: float
    work_reduction: float

    # Solid permutation & contiguous block counts: F = F_in + H, C = dC + C_in, CH = H + C
    perm_s: np.ndarray  # (ns,) int64: new_idx -> orig_idx
    inv_perm_s: np.ndarray  # (ns,) int64: orig_idx -> new_idx
    n_s_fin: int
    n_s_h: int
    n_s_dc: int
    n_s_cin: int

    # Fluid permutation & contiguous block counts
    perm_p: np.ndarray  # (np_,) int64
    inv_perm_p: np.ndarray  # (np_,) int64
    n_p_fin: int
    n_p_h: int
    n_p_dc: int
    n_p_cin: int

    @property
    def n_s_f(self) -> int:
        return self.n_s_fin + self.n_s_h

    @property
    def n_s_c(self) -> int:
        return self.n_s_dc + self.n_s_cin

    @property
    def n_s_ch(self) -> int:
        return self.n_s_h + self.n_s_c

    @property
    def n_s_fdc(self) -> int:
        return self.n_s_f + self.n_s_dc

    @property
    def n_p_f(self) -> int:
        return self.n_p_fin + self.n_p_h

    @property
    def n_p_c(self) -> int:
        return self.n_p_dc + self.n_p_cin

    @property
    def n_p_ch(self) -> int:
        return self.n_p_h + self.n_p_c

    @property
    def n_p_fdc(self) -> int:
        return self.n_p_f + self.n_p_dc

    @property
    def n_total(self) -> int:
        return self.n_s_f + self.n_s_c + self.n_p_f + self.n_p_c

    @property
    def n_coarse(self) -> int:
        return self.n_s_c + self.n_p_c

    @property
    def n_fine(self) -> int:
        return self.n_s_f + self.n_p_f


@dataclass(frozen=True)
class SlabCut:
    """Horizontal coarse/fine split of one structured fluid slab."""

    slab_id: int
    coarse_is_bottom: bool
    coarse_lo: int  # inclusive
    coarse_hi: int  # exclusive
    fine_lo: int  # inclusive
    fine_hi: int  # exclusive
    collar_row: int  # single vertex row inside [coarse_lo, coarse_hi)
    deg: int

    def coarse_stage_range(self, stage_idx: int) -> tuple[int, int]:
        """Shrinking coarse+H node-row range ``[lo, hi)`` for RK4 stage ``0..3``."""
        pad = (3 - stage_idx) * self.deg
        if self.coarse_is_bottom:
            return self.coarse_lo, self.coarse_hi + pad
        return self.coarse_lo - pad, self.coarse_hi


@dataclass(frozen=True)
class SlabLTSPartition:
    """Certified 2-level horizontal-slab partition for the structured matrix-free engine."""

    p: int
    omega_all: float
    omega_coarse: float
    dt_coarse_limit: float
    work_reduction: float
    cuts: tuple[SlabCut, ...]  # slabs with a coarse region
    fine_fluid_ranges: tuple[tuple[int, int], ...]  # merged contiguous fine [lo, hi) row ranges
    n_coarse_rows: int
    n_fine_fluid_rows: int


def precompute_lts_source_tables(
    cfg: Mapping[str, Any],
    dt_c: float,
    n_coarse: int,
    p: int,
    field_layout: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Precompute coarse ``(n_coarse, 4, n_terms)`` and fine ``(n_coarse, p, 4, n_terms)`` source tables.

    For ``acoustic_pressure``, returns ``(pres_g_coarse, pres_I_coarse)`` evaluated
    on coarse step nodes ``0..n_coarse`` using the fine-step Simpson integral so
    Dirichlet pressure lifting stays synchronized with dual-rate ``p_int``.
    """
    from wavesimfem.matrix_free.model import _precompute_source_table

    dt_f = float(dt_c) / int(p)
    src_coarse, _, _ = _precompute_source_table(cfg, dt_c, n_coarse, field_layout, n_stages=4)
    src_fine_flat, pres_g_fine, pres_I_fine = _precompute_source_table(
        cfg, dt_f, n_coarse * p, field_layout, n_stages=4
    )
    n_terms = int(src_fine_flat.shape[2])
    src_fine = src_fine_flat.reshape(n_coarse, p, 4, n_terms)
    pres_g_c = pres_g_fine[::p].copy() if pres_g_fine is not None else None
    pres_I_c = pres_I_fine[::p].copy() if pres_I_fine is not None else None
    return src_coarse, src_fine, pres_g_c, pres_I_c


def _adjacency_pattern(mat_a: sp.csr_matrix, mat_b: sp.csr_matrix) -> sp.csr_matrix:
    """Symmetric binary CSR adjacency graph of ``|mat_a| + |mat_b|``."""
    n = mat_a.shape[0]
    if n == 0:
        return sp.csr_matrix((0, 0), dtype=np.int32)
    parts = []
    for m in (mat_a, mat_b):
        if m.nnz > 0:
            pat = sp.csr_matrix(
                (np.ones(m.nnz, dtype=np.int32), m.indices.copy(), m.indptr.copy()),
                shape=(n, n),
            )
            parts.append(pat)
    if not parts:
        return sp.csr_matrix((n, n), dtype=np.int32)
    adj = parts[0] if len(parts) == 1 else (parts[0] + parts[1]).tocsr()
    adj = (adj + adj.T).tocsr()
    adj.data[:] = 1
    adj.eliminate_zeros()
    return adj


def _expand_hops(adj: sp.csr_matrix, mask: np.ndarray, hops: int) -> np.ndarray:
    """Expand boolean DOF ``mask`` by ``hops`` CSR adjacency steps."""
    cur = mask.astype(bool, copy=True)
    if cur.size == 0 or adj.nnz == 0 or not np.any(cur):
        return cur
    for _ in range(hops):
        nxt = cur | ((adj @ cur.astype(np.int32)) > 0)
        if np.array_equal(nxt, cur):
            break
        cur = nxt
    return cur


def _norm_csr(mat: sp.csr_matrix, left: np.ndarray, right: np.ndarray) -> sp.csr_matrix:
    if mat.shape[0] == 0 or mat.shape[1] == 0 or mat.nnz == 0:
        return sp.csr_matrix(mat.shape, dtype=np.float64)
    out = mat.copy()
    rows = np.repeat(np.arange(out.shape[0], dtype=np.intp), np.diff(out.indptr))
    out.data = out.data * (left[rows] * right[out.indices])
    out.eliminate_zeros()
    return out


def _submatrix_sym_bound(
    mat_norm: sp.csr_matrix,
    mat_phys: sp.csr_matrix,
    mass: np.ndarray,
    rows_idx: np.ndarray,
    *,
    certified: bool,
    safety: float = 1.005,
) -> float:
    """Proposition 1 upper bound for symmetric operator restricted to ``rows_idx``."""
    if len(rows_idx) == 0 or mat_norm.nnz == 0:
        return 0.0
    sub_full_rows = mat_phys[rows_idx]
    gersh = (
        float(np.max(csr_row_abs_sums(sub_full_rows.indptr, sub_full_rows.data) / mass[rows_idx]))
        if sub_full_rows.nnz > 0
        else 0.0
    )
    sub_n_rows = mat_norm[rows_idx]
    sym_inf = (
        float(np.max(csr_row_abs_sums(sub_n_rows.indptr, sub_n_rows.data)))
        if sub_n_rows.nnz > 0
        else 0.0
    )
    cap = min(gersh, sym_inf)
    if not certified or cap <= 0.0:
        return cap
    sub_sq = sub_n_rows[:, rows_idx].tocsr()
    if sub_sq.nnz == 0:
        return 0.0
    # Guard against dense product blowup (same threshold as sparse_ops.py)
    n_r = sub_sq.shape[0]
    work = float(
        np.diff(sub_sq.tocsc().indptr).astype(np.float64)
        @ np.diff(sub_sq.indptr).astype(np.float64)
    )
    if work / max(n_r, 1) > 10_000.0:
        return cap
    max_sq = 0.0
    for start in range(0, n_r, 4096):
        blk = (sub_sq[start : start + 4096] @ sub_sq).tocsr()
        if blk.nnz:
            max_sq = max(max_sq, float(np.max(csr_row_abs_sums(blk.indptr, blk.data))))
    return float(min(cap, safety * math.sqrt(max(0.0, max_sq))))


def _coupling_sub_bound(c_norm: sp.csr_matrix, ch_s: np.ndarray, ch_p: np.ndarray) -> float:
    if len(ch_s) == 0 or len(ch_p) == 0 or c_norm.nnz == 0:
        return 0.0
    sub = c_norm[ch_s][:, ch_p].tocsr()
    if sub.nnz == 0:
        return 0.0
    n_inf = float(np.max(csr_row_abs_sums(sub.indptr, sub.data), initial=0.0))
    sub_csc = sub.tocsc()
    n_1 = float(np.max(csr_row_abs_sums(sub_csc.indptr, sub_csc.data), initial=0.0))
    return float(math.sqrt(n_1 * n_inf))


def build_lts_partition(
    ops: SparseWaveOperators,
    bounds: Mapping[str, float],
    subcycling: str | int,
    *,
    step_bound: str = "gershgorin",
) -> LTSPartition | None:
    """Build a certified 2-level CSR :class:`LTSPartition`, or ``None`` if single-rate wins."""
    subcycling = _validate_subcycling(subcycling)
    if subcycling == "off":
        return None
    ns, np_ = ops.n_solid_dofs, ops.n_fluid_dofs
    n_total = ns + np_
    if n_total == 0:
        return None

    omega_all = float(bounds["radius"])
    if not math.isfinite(omega_all) or omega_all <= 0.0:
        return None
    if ns > 0 and (not np.isfinite(ops.M_s_lump).all() or np.any(np.asarray(ops.M_s_lump) <= 0.0)):
        raise ValueError("M_s_lump must be finite and strictly positive")
    if np_ > 0 and (not np.isfinite(ops.M_p_lump).all() or np.any(np.asarray(ops.M_p_lump) <= 0.0)):
        raise ValueError("M_p_lump must be finite and strictly positive")

    inv_s = 1.0 / np.sqrt(ops.M_s_lump) if ns > 0 else np.empty(0, dtype=np.float64)
    inv_p = 1.0 / np.sqrt(ops.M_p_lump) if np_ > 0 else np.empty(0, dtype=np.float64)
    ks_n = _norm_csr(ops.K_s, inv_s, inv_s)
    ds_n = _norm_csr(ops.D_s, inv_s, inv_s)
    kp_n = _norm_csr(ops.K_p, inv_p, inv_p)
    dp_n = _norm_csr(ops.D_p, inv_p, inv_p)
    c_n = _norm_csr(ops.C, inv_s, inv_p)

    # Per-DOF local frequency estimate omega_i = sqrt(B_{K,i}) + B_{D,i}
    if ns > 0:
        bk_s_i = (
            np.minimum(
                csr_row_abs_sums(ops.K_s.indptr, ops.K_s.data) / ops.M_s_lump,
                csr_row_abs_sums(ks_n.indptr, ks_n.data),
            )
            if ops.K_s.nnz > 0
            else np.zeros(ns, dtype=np.float64)
        )
        bd_s_i = (
            np.minimum(
                csr_row_abs_sums(ops.D_s.indptr, ops.D_s.data) / ops.M_s_lump,
                csr_row_abs_sums(ds_n.indptr, ds_n.data),
            )
            if ops.D_s.nnz > 0
            else np.zeros(ns, dtype=np.float64)
        )
        omega_s = np.sqrt(np.maximum(0.0, bk_s_i)) + np.maximum(0.0, bd_s_i)
    else:
        omega_s = np.empty(0, dtype=np.float64)

    if np_ > 0:
        bk_p_i = (
            np.minimum(
                csr_row_abs_sums(ops.K_p.indptr, ops.K_p.data) / ops.M_p_lump,
                csr_row_abs_sums(kp_n.indptr, kp_n.data),
            )
            if ops.K_p.nnz > 0
            else np.zeros(np_, dtype=np.float64)
        )
        bd_p_i = (
            np.minimum(
                csr_row_abs_sums(ops.D_p.indptr, ops.D_p.data) / ops.M_p_lump,
                csr_row_abs_sums(dp_n.indptr, dp_n.data),
            )
            if ops.D_p.nnz > 0
            else np.zeros(np_, dtype=np.float64)
        )
        omega_p = np.sqrt(np.maximum(0.0, bk_p_i)) + np.maximum(0.0, bd_p_i)
    else:
        omega_p = np.empty(0, dtype=np.float64)

    omega_all_dofs = np.concatenate([omega_s, omega_p])
    omega_max = float(np.max(omega_all_dofs, initial=0.0))
    omega_min = float(np.min(omega_all_dofs, initial=0.0))
    if omega_max <= 0.0 or omega_max <= 1.05 * omega_min:
        return None

    adj_s = _adjacency_pattern(ops.K_s, ops.D_s)
    adj_p = _adjacency_pattern(ops.K_p, ops.D_p)
    c_pat = (
        sp.csr_matrix(
            (np.ones(ops.C.nnz, dtype=np.int32), ops.C.indices.copy(), ops.C.indptr.copy()),
            shape=(ns, np_),
        )
        if ops.C.nnz > 0
        else sp.csr_matrix((ns, np_), dtype=np.int32)
    )
    ct_pat = c_pat.T.tocsr()

    # Localized forcing support masks (ignore sub-1e-14 Gaussian tails or global uniform loads)
    def _localized_support(vec: np.ndarray | None, size: int) -> np.ndarray:
        if vec is None or size == 0:
            return np.zeros(size, dtype=bool)
        vmax = float(np.max(np.abs(vec), initial=0.0))
        if vmax == 0.0:
            return np.zeros(size, dtype=bool)
        supp = np.abs(vec) > 1e-14 * vmax
        return supp if int(np.sum(supp)) <= size // 2 else np.zeros(size, dtype=bool)

    src_s = _localized_support(ops.F_s_vec, ns)
    src_p = _localized_support(ops.F_p0_vec, np_) | _localized_support(ops.F_p_dp_vec, np_)
    certified = step_bound == "certified"

    def _evaluate_threshold(thresh: float, p_forced: int | None) -> LTSPartition | None:
        f0_s = omega_s > thresh
        f0_p = omega_p > thresh
        if not (np.any(f0_s) or np.any(f0_p)):
            return None

        # Close interfaces + source support + 4-hop slow buffer until no C edge touches F/H cut
        closed = False
        for _ in range(4):
            # Interface closure: pull touched C edges + 2 fluid hops into F0
            if c_pat.nnz > 0:
                if np.any(f0_s):
                    iface_p = (ct_pat @ f0_s.astype(np.int32)) > 0
                    if np.any(iface_p):
                        f0_p = f0_p | _expand_hops(adj_p, iface_p, 2)
                if np.any(f0_p):
                    iface_s = (c_pat @ f0_p.astype(np.int32)) > 0
                    if np.any(iface_s):
                        f0_s = f0_s | iface_s
                        iface_p2 = (ct_pat @ iface_s.astype(np.int32)) > 0
                        f0_p = f0_p | _expand_hops(adj_p, iface_p2, 2)

            # Source closure: pull localized source DOFs within 3 hops of F0 into F0
            if np.any(src_s) and np.any(f0_s):
                near_s = _expand_hops(adj_s, f0_s, 3)
                if np.any(near_s & src_s):
                    f0_s = f0_s | (near_s & src_s)
            if np.any(src_p) and np.any(f0_p):
                near_p = _expand_hops(adj_p, f0_p, 3)
                if np.any(near_p & src_p):
                    f0_p = f0_p | (near_p & src_p)

            hop1_s = _expand_hops(adj_s, f0_s, 1)
            hop4_s = _expand_hops(adj_s, f0_s, 4)
            hop1_p = _expand_hops(adj_p, f0_p, 1)
            hop4_p = _expand_hops(adj_p, f0_p, 4)

            # Check whether 4-hop buffer or C/F boundary crosses any C edge
            if c_pat.nnz > 0:
                cross_p = ((ct_pat @ hop4_s.astype(np.int32)) > 0) & (~f0_p)
                cross_s = ((c_pat @ hop4_p.astype(np.int32)) > 0) & (~f0_s)
                if np.any(cross_p) or np.any(cross_s):
                    if np.any(cross_s):
                        f0_s = f0_s | cross_s
                    if np.any(cross_p):
                        f0_p = f0_p | _expand_hops(adj_p, cross_p, 2)
                    continue
            closed = True
            break
        if not closed:
            return None

        c_s = ~hop4_s
        c_p = ~hop4_p
        if not (np.any(c_s) or np.any(c_p)):
            return None

        h_s = hop4_s & (~hop1_s)
        h_p = hop4_p & (~hop1_p)
        ch_s_idx = np.flatnonzero(h_s | c_s).astype(np.int64)
        ch_p_idx = np.flatnonzero(h_p | c_p).astype(np.int64)

        bk_sc = _submatrix_sym_bound(ks_n, ops.K_s, ops.M_s_lump, ch_s_idx, certified=certified)
        bd_sc = _submatrix_sym_bound(ds_n, ops.D_s, ops.M_s_lump, ch_s_idx, certified=certified)
        bk_pc = _submatrix_sym_bound(kp_n, ops.K_p, ops.M_p_lump, ch_p_idx, certified=certified)
        bd_pc = _submatrix_sym_bound(dp_n, ops.D_p, ops.M_p_lump, ch_p_idx, certified=certified)
        g_c = _coupling_sub_bound(c_n, ch_s_idx, ch_p_idx)
        omega_c = coupled_spectral_radius(max(bk_sc, bk_pc), max(bd_sc, bd_pc), g_c)
        omega_c = min(omega_c, omega_all)
        if omega_c <= 0.0:
            return None

        ratio_cert = omega_all / omega_c
        if p_forced is None:
            p_ceil = max(1, math.ceil(ratio_cert - 1e-12))
            if p_ceil < 2:
                return None
            p_floor = max(2, math.floor(ratio_cert + 1e-12))
            p_cands = (p_floor, p_ceil) if p_floor != p_ceil else (p_ceil,)
        else:
            p_cands = (int(p_forced),)

        dc_s = _expand_hops(adj_s, hop4_s, 1) & c_s
        dc_p = _expand_hops(adj_p, hop4_p, 1) & c_p
        cin_s = c_s & (~dc_s)
        cin_p = c_p & (~dc_p)

        fin_s_idx = np.flatnonzero(hop1_s).astype(np.int64)
        h_s_idx = np.flatnonzero(h_s).astype(np.int64)
        dc_s_idx = np.flatnonzero(dc_s).astype(np.int64)
        cin_s_idx = np.flatnonzero(cin_s).astype(np.int64)

        fin_p_idx = np.flatnonzero(hop1_p).astype(np.int64)
        h_p_idx = np.flatnonzero(h_p).astype(np.int64)
        dc_p_idx = np.flatnonzero(dc_p).astype(np.int64)
        cin_p_idx = np.flatnonzero(cin_p).astype(np.int64)

        perm_s = np.concatenate([fin_s_idx, h_s_idx, dc_s_idx, cin_s_idx])
        inv_perm_s = np.empty(ns, dtype=np.int64)
        inv_perm_s[perm_s] = np.arange(ns, dtype=np.int64)

        perm_p = np.concatenate([fin_p_idx, h_p_idx, dc_p_idx, cin_p_idx])
        inv_perm_p = np.empty(np_, dtype=np.int64)
        inv_perm_p[perm_p] = np.arange(np_, dtype=np.int64)

        n_coarse_eval = len(ch_s_idx) + len(ch_p_idx)
        n_sub_eval = (
            len(fin_s_idx)
            + len(h_s_idx)
            + len(dc_s_idx)
            + len(fin_p_idx)
            + len(h_p_idx)
            + len(dc_p_idx)
        )
        dt_fine_lim = RK4_STABILITY_RADIUS / omega_all
        p_use = p_cands[0]
        dt_c_lim = 0.0
        work_red = -1.0
        for p_try in p_cands:
            dt_try = min(RK4_STABILITY_RADIUS / omega_c, p_try * dt_fine_lim)
            wr_try = float(
                (dt_try / dt_fine_lim) * n_total / max(1, n_coarse_eval + p_try * n_sub_eval)
            )
            if wr_try > work_red:
                p_use = p_try
                dt_c_lim = dt_try
                work_red = wr_try

        return LTSPartition(
            p=p_use,
            omega_all=omega_all,
            omega_coarse=omega_c,
            dt_coarse_limit=dt_c_lim,
            work_reduction=work_red,
            perm_s=perm_s,
            inv_perm_s=inv_perm_s,
            n_s_fin=len(fin_s_idx),
            n_s_h=len(h_s_idx),
            n_s_dc=len(dc_s_idx),
            n_s_cin=len(cin_s_idx),
            perm_p=perm_p,
            inv_perm_p=inv_perm_p,
            n_p_fin=len(fin_p_idx),
            n_p_h=len(h_p_idx),
            n_p_dc=len(dc_p_idx),
            n_p_cin=len(cin_p_idx),
        )

    if subcycling == "auto":
        best: LTSPartition | None = None
        for cand_p in _AUTO_CANDIDATE_RATIOS:
            part = _evaluate_threshold(omega_max / cand_p, p_forced=None)
            if part is None:
                continue
            if best is None or part.work_reduction > best.work_reduction:
                best = part
        if best is None or best.work_reduction < _AUTO_MIN_WORK_REDUCTION:
            return None
        return best

    # Explicit integer ratio p_req >= 2
    p_req = int(subcycling)
    part = _evaluate_threshold(omega_max / p_req, p_forced=p_req)
    if part is not None:
        return part
    # If p_req exceeds omega_max / omega_min, try coarser thresholds down to the natural gap
    for r in range(p_req - 1, 1, -1):
        part = _evaluate_threshold(omega_max / r, p_forced=p_req)
        if part is not None:
            return part
    return _evaluate_threshold(0.5 * (omega_max + omega_min), p_forced=p_req)


def _fluid_cell_row_bounds(
    model: StructuredWaveModel | StructuredWaveModel3D,
    *,
    certified: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-fluid-cell-row ``(bk_cell, bd_cell)`` certified spectral upper bounds (2D & 3D)."""
    from wavesimfem.materials import _element_integrands
    from wavesimfem.matrix_free.model import _ref_1d_basis

    ny_c = model.ny_f_cells
    bk = np.zeros(ny_c, dtype=np.float64)
    bd = np.zeros(ny_c, dtype=np.float64)
    if ny_c == 0 or model.n_fluid_dofs == 0:
        return bk, bd

    is_3d = int(getattr(model, "dim", 2)) == 3
    deg = model.degree
    hx = model.hx
    _, gll, m1, k1, _ = _ref_1d_basis(deg, model.quadrature)
    col_has_gz = getattr(model, "col_has_gz", None)
    lateral = int(np.any(model.col_has_gx)) + (
        int(np.any(col_has_gz)) if (is_3d and col_has_gz is not None) else 0
    )

    # Reference 1D scaled stiffness eigenvalue & row-sum upper factors
    m1_abs = float(np.max(np.sum(np.abs(m1), axis=1) / gll))
    k1_abs = float(np.max(np.sum(np.abs(k1), axis=1) / gll))
    lam1d_gll = 0.0
    if is_3d:
        inv_sg = 1.0 / np.sqrt(gll)
        k1_s = (k1 * inv_sg[:, None]) * inv_sg[None, :]
        lam1d_gll = float(np.linalg.eigvalsh(0.5 * (k1_s + k1_s.T))[-1])

    for rs in model.regions:
        if not rs.is_fluid:
            continue
        reg = rs.region
        hy = rs.hy
        inv_K = 1.0 / float(reg["K"])
        inv_rho = 1.0 / float(reg["rho"])
        c_f = float(reg["c_fluid"])
        c0, c1 = rs.cell_row_start, rs.cell_row_end

        if is_3d:
            hz = float(model.hz)  # type: ignore[union-attr]
            inv_h2 = 1.0 / (hx * hx) + 1.0 / (hy * hy) + 1.0 / (hz * hz)
            if certified:
                k_loc = (c_f * c_f) * lam1d_gll * inv_h2 * (1.0 + 1e-12)
            else:
                k_loc = (c_f * c_f) * k1_abs * inv_h2
        elif certified:
            w, _, B_full = _element_integrands(hx, hy, deg, quadrature=model.quadrature)
            m = hx * hy * np.outer(gll, gll).ravel() * inv_K
            B = np.stack((B_full[:, 0, 0::2], B_full[:, 1, 1::2]), axis=1)
            scaled = B / np.sqrt(m)[None, None, :]
            stiff = np.einsum("q,qai,qaj->ij", w, scaled, scaled) * inv_rho
            k_loc = float(np.linalg.eigvalsh(stiff)[-1]) * (1.0 + 1e-12)
        else:
            # Conservative element-wise Gershgorin upper bound: (K/rho) * (m1_abs*k1_abs*(1/hx^2 + 1/hy^2))
            k_loc = (c_f * c_f) * m1_abs * k1_abs * (1.0 / (hx * hx) + 1.0 / (hy * hy))

        bk[c0:c1] = k_loc
        for ey in range(c0, c1):
            axes = lateral + int(bool(model.f_cell_has_gy[ey]))
            d_loc = axes * (model.alpha_sp + model.beta_sp * k_loc)
            ybase = int(model.f_cell_node_base[ey])
            if is_3d:
                sl = slice(ybase, ybase + deg + 1)
                rad_tot = (
                    model.rad_y_diag[sl]  # type: ignore[union-attr]
                    + model.rad_left_diag[sl]  # type: ignore[union-attr]
                    + model.rad_right_diag[sl]  # type: ignore[union-attr]
                    + model.rad_back_diag[sl]  # type: ignore[union-attr]
                    + model.rad_front_diag[sl]  # type: ignore[union-attr]
                )
                d_loc += float(np.max(rad_tot))
            else:
                side = bool(model.rad_left[ey] != 0.0 or model.rad_right[ey] != 0.0)  # type: ignore[union-attr]
                end = bool(np.any(model.rad_horiz[ybase : ybase + deg + 1] != 0.0))  # type: ignore[union-attr]
                d_loc += c_f * (side / hx + end / hy) / gll[0]
            bd[ey] = d_loc

    return bk, bd


def build_slab_lts_partition(
    model: StructuredWaveModel | StructuredWaveModel3D,
    bounds: Mapping[str, float],
    subcycling: str | int,
    *,
    step_bound: str = "gershgorin",
) -> SlabLTSPartition | None:
    """Build a certified horizontal-slab 2-level LTS partition for 2D or 3D coupled layered models."""
    subcycling = _validate_subcycling(subcycling)
    if subcycling == "off" or not model.field_layout or model.Ny_f == 0 or model.Ny_s == 0:
        return None
    omega_all = float(bounds["radius"])
    if not math.isfinite(omega_all) or omega_all <= 0.0:
        return None

    is_3d = int(getattr(model, "dim", 2)) == 3
    deg = model.degree
    certified = step_bound == "certified"
    bk_cell, bd_cell = _fluid_cell_row_bounds(model, certified=certified)
    omega_cell = np.sqrt(np.maximum(0.0, bk_cell)) + np.maximum(0.0, bd_cell)

    # Identify fluid interface rows and active fluid forcing rows
    iface_f_rows = {int(it[2]) for it in model.interfaces}
    f_src_rows = np.zeros(model.Ny_f, dtype=bool)
    for arr in (model.load_p0, model.load_dp, model.pres_field):
        if arr is not None:
            amax = float(np.max(np.abs(arr), initial=0.0))
            if amax > 0.0:
                reduce_axes = (1, 2) if arr.ndim == 3 else 1
                f_src_rows |= np.any(np.abs(arr) > 1e-14 * amax, axis=reduce_axes)

    n_total_rows = model.Ny_s + model.Ny_f
    min_fine_cells = 6  # 2 interface fluid cell layers + 4 slow buffer cell layers

    def _try_ratio(p_cand: int, p_forced: int | None) -> SlabLTSPartition | None:
        thresh = omega_all / p_cand
        cuts: list[SlabCut] = []
        fine_ranges: list[tuple[int, int]] = []
        coarse_bk = 0.0
        coarse_bd = 0.0
        n_coarse_rows = 0
        n_coarse_eval_rows = 0
        n_fine_fluid_rows = 0

        for slab in model.fluid_slabs:
            c0, c1 = slab.cell_row_start, slab.cell_row_end
            r0, r1 = slab.node_row_start, slab.node_row_end
            n_cells = c1 - c0
            top_iface = r1 in iface_f_rows
            bot_iface = r0 in iface_f_rows
            if (top_iface and bot_iface) or (not top_iface and not bot_iface):
                # Sandwiched fluid layer between two solids or decoupled fluid: keep all fine
                fine_ranges.append((r0, r1 + 1))
                n_fine_fluid_rows += r1 - r0 + 1
                continue
            if n_cells <= min_fine_cells + 1:
                fine_ranges.append((r0, r1 + 1))
                n_fine_fluid_rows += r1 - r0 + 1
                continue

            if top_iface:
                # Coarse at bottom [c0, c_cut), fine at top [c_cut, c1)
                c_f0 = c1 - 2  # 2 interface fluid cell layers in F_0
                stiff = np.flatnonzero(omega_cell[c0:c1] > thresh)
                if len(stiff) > 0:
                    c_f0 = min(c_f0, c0 + int(stiff[0]))
                # Source closure: pull localized forcing within 3 cells of F_0 into F_0
                for k in range(n_cells - 1, -1, -1):
                    if c0 + k >= c_f0 - 3 and np.any(
                        f_src_rows[r0 + deg * k : r0 + deg * (k + 1) + 1]
                    ):
                        c_f0 = min(c_f0, c0 + k)
                c_cut = c_f0 - 4  # 4 slow buffer cell layers
                if c_cut <= c0:
                    fine_ranges.append((r0, r1 + 1))
                    n_fine_fluid_rows += r1 - r0 + 1
                    continue
                r_cut = r0 + deg * (c_cut - c0)
                cut = SlabCut(
                    slab_id=slab.slab_id,
                    coarse_is_bottom=True,
                    coarse_lo=r0,
                    coarse_hi=r_cut + 1,
                    fine_lo=r_cut + 1,
                    fine_hi=r1 + 1,
                    collar_row=r_cut,
                    deg=deg,
                )
                # Cells evaluated by coarse+H stages (s=0 reaches c_cut + 3)
                c_eval_hi = min(c1, c_cut + 4)
                coarse_bk = max(coarse_bk, float(np.max(bk_cell[c0:c_eval_hi])))
                coarse_bd = max(coarse_bd, float(np.max(bd_cell[c0:c_eval_hi])))
            else:
                # Interface at bottom (r0): fine at bottom [c0, c_cut), coarse at top [c_cut, c1)
                c_f0 = c0 + 2  # 2 interface fluid cell layers in F_0 (exclusive upper bound)
                stiff = np.flatnonzero(omega_cell[c0:c1] > thresh)
                if len(stiff) > 0:
                    c_f0 = max(c_f0, c0 + int(stiff[-1]) + 1)
                for k in range(n_cells):
                    if c0 + k <= c_f0 + 2 and np.any(
                        f_src_rows[r0 + deg * k : r0 + deg * (k + 1) + 1]
                    ):
                        c_f0 = max(c_f0, c0 + k + 1)
                c_cut = c_f0 + 4  # 4 slow buffer cell layers
                if c_cut >= c1:
                    fine_ranges.append((r0, r1 + 1))
                    n_fine_fluid_rows += r1 - r0 + 1
                    continue
                r_cut = r0 + deg * (c_cut - c0)
                cut = SlabCut(
                    slab_id=slab.slab_id,
                    coarse_is_bottom=False,
                    coarse_lo=r_cut,
                    coarse_hi=r1 + 1,
                    fine_lo=r0,
                    fine_hi=r_cut,
                    collar_row=r_cut,
                    deg=deg,
                )
                c_eval_lo = max(c0, c_cut - 4)
                coarse_bk = max(coarse_bk, float(np.max(bk_cell[c_eval_lo:c1])))
                coarse_bd = max(coarse_bd, float(np.max(bd_cell[c_eval_lo:c1])))

            cuts.append(cut)
            fine_ranges.append((cut.fine_lo, cut.fine_hi))
            n_coarse_rows += cut.coarse_hi - cut.coarse_lo
            n_coarse_eval_rows += (cut.coarse_hi - cut.coarse_lo) + 2 * deg
            n_fine_fluid_rows += cut.fine_hi - cut.fine_lo

        if not cuts or n_coarse_rows == 0:
            return None

        # Merge adjacent fine fluid row ranges (e.g. plate_in_halfspaces joins into 1 launch!)
        fine_ranges.sort()
        merged_fine: list[tuple[int, int]] = []
        for lo, hi in fine_ranges:
            if merged_fine and merged_fine[-1][1] == lo:
                merged_fine[-1] = (merged_fine[-1][0], hi)
            else:
                merged_fine.append((lo, hi))

        omega_c = min(omega_all, coupled_spectral_radius(coarse_bk, coarse_bd, 0.0))
        if omega_c <= 0.0:
            return None
        ratio_cert = omega_all / omega_c
        if p_forced is None:
            p_ceil = max(1, math.ceil(ratio_cert - 1e-12))
            if p_ceil < 2:
                return None
            p_floor = max(2, math.floor(ratio_cert + 1e-12))
            p_cands = (p_floor, p_ceil) if p_floor != p_ceil else (p_ceil,)
        else:
            p_cands = (int(p_forced),)

        # Solid rows carry 2 (2D) or 3 (3D) displacement components + heavier stencil
        solid_w = 3 if is_3d else 2
        w_total = solid_w * model.Ny_s + model.Ny_f
        w_fine = solid_w * model.Ny_s + n_fine_fluid_rows + len(cuts)
        dt_fine_lim = RK4_STABILITY_RADIUS / omega_all
        p_use = p_cands[0]
        dt_c_lim = 0.0
        work_red = -1.0
        for p_try in p_cands:
            dt_try = min(RK4_STABILITY_RADIUS / omega_c, p_try * dt_fine_lim)
            wr_try = float(
                (dt_try / dt_fine_lim) * w_total / max(1, n_coarse_eval_rows + p_try * w_fine)
            )
            if wr_try > work_red:
                p_use = p_try
                dt_c_lim = dt_try
                work_red = wr_try
        if n_total_rows == 0:
            return None

        return SlabLTSPartition(
            p=p_use,
            omega_all=omega_all,
            omega_coarse=omega_c,
            dt_coarse_limit=dt_c_lim,
            work_reduction=work_red,
            cuts=tuple(cuts),
            fine_fluid_ranges=tuple(merged_fine),
            n_coarse_rows=n_coarse_rows,
            n_fine_fluid_rows=n_fine_fluid_rows,
        )

    if subcycling == "auto":
        best: SlabLTSPartition | None = None
        for cand_p in _AUTO_CANDIDATE_RATIOS:
            part = _try_ratio(cand_p, p_forced=None)
            if part is None:
                continue
            if best is None or part.work_reduction > best.work_reduction:
                best = part
        if best is None or best.work_reduction < _AUTO_MIN_WORK_REDUCTION:
            return None
        return best

    p_req = int(subcycling)
    for r in (p_req, *range(p_req - 1, 1, -1)):
        part = _try_ratio(r, p_forced=p_req)
        if part is not None:
            return part
    return _try_ratio(1, p_forced=p_req)
