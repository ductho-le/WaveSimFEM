"""Scalable adaptive 3D implicit linear solvers & preconditioners (CPU SciPy + CUDA CuPy).

Designed for consistent-mass / collocated-GLL 3D implicit Newmark-beta and
Generalized-alpha systems (``degree <= 2``) where direct 3D LU fill-in scales
as ``O(N^2)`` RAM:

* **Pure solid / fluid SPD:** Warm-started Preconditioned Conjugate Gradient
  (``PCG``) with exact nodal ``3x3`` Block-Jacobi (supporting partial roller /
  Dirichlet constraints via a compact block-diagonal CSR inverse) on CPU or
  CUDA GPU (CuPy).
* **Coupled fluid-solid symmetric indefinite saddle-point:**

  .. math::
      \\begin{bmatrix} A_s & C_{\\mathrm{eq}} \\\\ C_{\\mathrm{eq}}^T & A_p \\end{bmatrix},
      \\qquad A_p = -A_p^{\\mathrm{pos}} \\prec 0,

  solved with warm-started Paige-Saunders Preconditioned ``MINRES`` using the
  SPD block-diagonal preconditioner ``blkdiag(M_{BJ,s}^{-1}, diag(\\hat{S}_p)^{-1})``
  with SPD approximate Schur complement :math:`\\hat{S}_p = -A_p + C_{\\mathrm{eq}}^T C_{\\mathrm{eq}}`.
* **Adaptive coarse-dt escalation:** If step-1 Krylov iterations exceed
  ``ESCALATION_ITER_THRESHOLD`` (default ``80``), or when explicitly requested
  via ``implicit_precond='ilu'`` / ``'amg'``, automatically escalates to
  optional ``pyamg`` AMG (if installed) or zero-dependency Block-Triangular
  ``spilu(drop_tol=1e-2, fill_factor=5)`` GMRES — cutting coarse-``dt``
  iteration counts by ``> 20x`` in ``O(N)`` memory.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from wavesimfem.device import DeviceInfo
from wavesimfem.errors import ConvergenceError, NonFiniteStateError, _MissingDependencyError

__all__ = [
    "CPU_AUTO_NDOFS_THRESHOLD",
    "ESCALATION_ITER_THRESHOLD",
    "GPU_AUTO_NDOFS_THRESHOLD",
    "AdaptiveImplicitLinearSolver",
    "build_nodal_block_jacobi_inv",
    "build_rigid_body_near_nullspace",
    "preconditioned_cg",
    "preconditioned_minres",
]

GPU_AUTO_NDOFS_THRESHOLD = 30_000
CPU_AUTO_NDOFS_THRESHOLD = 50_000
ESCALATION_ITER_THRESHOLD = 80


# ---------------------------------------------------------------------------
# Exact Nodal 1x1 / 2x2 / 3x3 Block-Jacobi Inverse (Compact CSR)
# ---------------------------------------------------------------------------
def build_nodal_block_jacobi_inv(
    A_s: sp.csr_matrix,
    *,
    dim: int = 3,
    free_s_idx: np.ndarray | None = None,
) -> sp.csr_matrix:
    """Build the exact inverse of the nodal ``dim x dim`` diagonal blocks of ``A_s``.

    Handles arbitrary per-component Dirichlet elimination (``fixed``, ``roller_x/y/z``)
    by grouping free DOFs by ``node = full_dof // dim``, inverting all nodal blocks
    in a single vectorized ``np.linalg.inv`` call, and returning a compact symmetric
    SPD block-diagonal CSR matrix of shape ``(ns, ns)`` (``nnz <= dim * ns``).
    """
    ns = int(A_s.shape[0])
    if ns == 0:
        return sp.csr_matrix((0, 0), dtype=np.float64)
    if dim <= 1:
        diag = A_s.diagonal()
        return sp.diags(np.where(diag > 0.0, 1.0 / diag, 1.0), format="csr")

    if free_s_idx is None:
        if ns % dim != 0:
            diag = A_s.diagonal()
            return sp.diags(np.where(diag > 0.0, 1.0 / diag, 1.0), format="csr")
        node_of_dof = np.repeat(np.arange(ns // dim, dtype=np.int64), dim)
        comp_of_dof = np.tile(np.arange(dim, dtype=np.int64), ns // dim)
        n_nodes = ns // dim
    else:
        fs = np.asarray(free_s_idx, dtype=np.int64)
        raw_nodes = fs // dim
        comp_of_dof = fs % dim
        # Compact active node numbering (0 .. n_active_nodes - 1)
        _, node_of_dof = np.unique(raw_nodes, return_inverse=True)
        n_nodes = int(np.max(node_of_dof)) + 1

    # Extract same-node dim x dim blocks directly from CSR rows without A_s.tocoo()
    A_csr = A_s.tocsr(copy=False)
    indptr = A_csr.indptr
    indices = A_csr.indices
    data = A_csr.data
    node_i32 = node_of_dof.astype(np.int32, copy=False) if n_nodes < 2**31 else node_of_dof
    blocks = np.broadcast_to(np.eye(dim, dtype=np.float64), (n_nodes, dim, dim)).copy()
    chunk = 1024
    for r0 in range(0, ns, chunk):
        r1 = min(ns, r0 + chunk)
        p0 = int(indptr[r0])
        p1 = int(indptr[r1])
        if p0 == p1:
            continue
        counts = np.diff(indptr[r0 : r1 + 1])
        rows_c = np.repeat(np.arange(r0, r1, dtype=np.int32), counts)
        cols_c = indices[p0:p1]
        n_r = node_i32[rows_c]
        same = n_r == node_i32[cols_c]
        if not np.any(same):
            continue
        r_sn = rows_c[same]
        c_sn = cols_c[same]
        v_sn = data[p0:p1][same]
        nr_sn = n_r[same]
        ci_sn = comp_of_dof[r_sn]
        cj_sn = comp_of_dof[c_sn]
        blocks[nr_sn, ci_sn, cj_sn] = 0.0
        np.add.at(blocks, (nr_sn, ci_sn, cj_sn), v_sn)
    # Symmetrize numerically before inversion
    blocks = 0.5 * (blocks + blocks.swapaxes(1, 2))
    try:
        inv_blocks = np.linalg.inv(blocks)
    except np.linalg.LinAlgError:
        diag = A_s.diagonal()
        return sp.diags(np.where(diag > 0.0, 1.0 / diag, 1.0), format="csr")

    # Map (node, comp) -> free DOF index (-1 for eliminated slots)
    node_comp_to_dof = np.full((n_nodes, dim), -1, dtype=np.int64)
    node_comp_to_dof[node_of_dof, comp_of_dof] = np.arange(ns, dtype=np.int64)

    rows_l: list[np.ndarray] = []
    cols_l: list[np.ndarray] = []
    vals_l: list[np.ndarray] = []
    for ci in range(dim):
        di = node_comp_to_dof[:, ci]
        for cj in range(dim):
            dj = node_comp_to_dof[:, cj]
            valid = (di >= 0) & (dj >= 0)
            if np.any(valid):
                rows_l.append(di[valid])
                cols_l.append(dj[valid])
                vals_l.append(inv_blocks[valid, ci, cj])

    M_inv = sp.coo_matrix(
        (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(ns, ns),
    ).tocsr()
    M_inv.eliminate_zeros()
    return M_inv


def _is_nodal_block_aligned(
    ns: int,
    dim: int,
    free_s_idx: np.ndarray | None,
) -> bool:
    """Return ``True`` iff active solid DOFs form complete contiguous ``dim``-tuples per node."""
    if dim not in (2, 3) or ns <= 0 or ns % dim != 0:
        return False
    if free_s_idx is None:
        return True
    fs = np.asarray(free_s_idx, dtype=np.int64)
    if fs.ndim != 1 or fs.size != ns:
        return False
    nodes = (fs // dim).reshape(-1, dim)
    comps = (fs % dim).reshape(-1, dim)
    expected_comps = np.arange(dim, dtype=np.int64)
    return bool(np.all(nodes == nodes[:, :1]) and np.all(comps == expected_comps[None, :]))


def build_rigid_body_near_nullspace(
    coords: np.ndarray | None,
    *,
    dim: int = 3,
    n_dofs: int | None = None,
    free_s_idx: np.ndarray | None = None,
    scale_s: np.ndarray | None = None,
) -> np.ndarray | None:
    """Build orthonormal rigid-body near-nullspace vectors ``B`` for 2D/3D elasticity AMG.

    Constructs the exact 3 (2D) or 6 (3D) rigid-body modes (translations plus
    centroid-centered linearized rotations) restricted to active DOFs
    (``free_s_idx``) and transformed into equilibrated coordinates via
    ``1 / scale_s`` when ``As = diag(scale_s) @ K_eff @ diag(scale_s)``.
    When ``coords`` is omitted, falls back to the ``dim`` pure translation modes.
    Returns an orthonormal full-column-rank matrix of shape ``(n_active, k)``,
    or ``None`` if no non-trivial modes exist (e.g. ``dim < 2`` or ``n_active == 0``).
    """
    if dim not in (2, 3):
        return None

    if coords is not None:
        pts = np.asarray(coords, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != dim or pts.shape[0] == 0:
            raise ValueError(f"solid_coords must have shape (n_nodes, {dim}), got {pts.shape}")
        n_nodes = pts.shape[0]
        r = pts - np.mean(pts, axis=0, keepdims=True)
        char_len = float(np.max(np.linalg.norm(r, axis=1)))
        inv_len = 1.0 / char_len if char_len > 0.0 else 0.0
        n_rbm = 3 if dim == 2 else 6
        B_full = np.zeros((n_nodes * dim, n_rbm), dtype=np.float64)
        for c in range(dim):
            B_full[c::dim, c] = 1.0
        if dim == 2:
            # In-plane rotation around centroid: (-ry, +rx)
            B_full[0::2, 2] = -r[:, 1] * inv_len
            B_full[1::2, 2] = r[:, 0] * inv_len
        else:
            # Linearized rotations around x, y, z axes through centroid
            B_full[1::3, 3] = -r[:, 2] * inv_len
            B_full[2::3, 3] = r[:, 1] * inv_len
            B_full[0::3, 4] = r[:, 2] * inv_len
            B_full[2::3, 4] = -r[:, 0] * inv_len
            B_full[0::3, 5] = -r[:, 1] * inv_len
            B_full[1::3, 5] = r[:, 0] * inv_len
        if free_s_idx is not None:
            fs = np.asarray(free_s_idx, dtype=np.int64)
            B = B_full[fs]
        else:
            B = B_full
        if n_dofs is not None and B.shape[0] != int(n_dofs):
            raise ValueError(
                f"Active DOF count from solid_coords/free_s_idx ({B.shape[0]}) does not "
                f"match matrix size ({n_dofs})"
            )
    else:
        if n_dofs is None or int(n_dofs) <= 0:
            return None
        ns = int(n_dofs)
        B = np.zeros((ns, dim), dtype=np.float64)
        if free_s_idx is not None:
            fs = np.asarray(free_s_idx, dtype=np.int64)
            if fs.size != ns:
                return None
            comps = fs % dim
            for c in range(dim):
                B[comps == c, c] = 1.0
        elif ns % dim == 0:
            for c in range(dim):
                B[c::dim, c] = 1.0
        else:
            return None

    if B.shape[0] == 0:
        return None

    if scale_s is not None:
        sc = np.asarray(scale_s, dtype=np.float64)
        if sc.shape != (B.shape[0],) or not np.all(np.isfinite(sc)) or np.any(sc <= 0.0):
            raise ValueError("scale_s must be a positive finite 1D array matching active DOFs")
        B = B / sc[:, None]

    # Drop zero / linearly dependent columns and orthonormalize via reduced QR
    col_norms = np.linalg.norm(B, axis=0)
    max_norm = float(np.max(col_norms)) if col_norms.size else 0.0
    if max_norm <= 0.0:
        return None
    keep = col_norms > 1e-14 * max_norm
    B = B[:, keep]
    Q, R = np.linalg.qr(B, mode="reduced")
    r_diag = np.abs(np.diag(R))
    r_max = float(np.max(r_diag)) if r_diag.size else 0.0
    if r_max <= 0.0:
        return None
    rank_mask = r_diag > 1e-12 * r_max
    B_orth = np.ascontiguousarray(Q[:, rank_mask], dtype=np.float64)
    return B_orth if B_orth.shape[1] > 0 else None


def _prepare_solid_amg_operator(
    As: sp.csr_matrix,
    *,
    dim: int,
    free_s_idx: np.ndarray | None = None,
    solid_coords: np.ndarray | None = None,
    scale_s: np.ndarray | None = None,
) -> tuple[sp.spmatrix, np.ndarray | None, bool]:
    """Convert ``As`` to ``(dim, dim)`` BSR when nodal-block-aligned and build near-nullspace ``B``."""
    ns = int(As.shape[0])
    use_bsr = _is_nodal_block_aligned(ns, dim, free_s_idx)
    A_amg: sp.spmatrix = As
    if use_bsr:
        try:
            A_amg = As.tobsr(blocksize=(dim, dim))
        except ValueError:
            use_bsr = False
            A_amg = As
    B = build_rigid_body_near_nullspace(
        solid_coords,
        dim=dim,
        n_dofs=ns,
        free_s_idx=free_s_idx,
        scale_s=scale_s,
    )
    return A_amg, B, use_bsr


def _coupled_block_tols(
    b_s_norm: float,
    b_p_norm: float,
    x_s_norm: float,
    x_p_norm: float,
    rtol: float,
    *,
    mat_norm: float | None = None,
) -> tuple[float, float]:
    """Block-balanced tolerances scaled to each block's RHS/solution and clamped above float64 roundoff.

    When ``mat_norm`` is given, each block tolerance is additionally floored by the
    IEEE-754 float64 residual roundoff scale ``100 * eps * max(||b||, mat_norm * ||x||)``.
    """
    eps_floor = 100.0 * float(np.finfo(np.float64).eps)
    eff_rtol = max(float(rtol), eps_floor)
    tol_s = eff_rtol * max(b_s_norm, x_s_norm)
    tol_p = eff_rtol * max(b_p_norm, x_p_norm)
    if mat_norm is not None:
        b_tot = math.hypot(b_s_norm, b_p_norm)
        x_tot = math.hypot(x_s_norm, x_p_norm)
        res_floor = eps_floor * max(b_tot, max(float(mat_norm), 0.0) * x_tot)
        tol_s = max(tol_s, res_floor)
        tol_p = max(tol_p, res_floor)
    return tol_s, tol_p


# ---------------------------------------------------------------------------
# Backend-Agnostic (NumPy CPU / CuPy GPU) Preconditioned CG & MINRES
# ---------------------------------------------------------------------------
def preconditioned_cg(
    matvec: Callable[[Any], Any],
    b: Any,
    *,
    precond: Callable[[Any], Any] | None = None,
    x0: Any | None = None,
    rtol: float = 1e-10,
    maxiter: int = 1000,
    xp: Any = np,
) -> tuple[Any, int, float, bool]:
    """Warm-started Preconditioned Conjugate Gradient on NumPy or CuPy arrays.

    Verifies the true residual ``b - matvec(x)`` against recursive drift and
    restarts CG if needed. Returns ``(x, n_iters, rel_residual, converged)``.
    """
    b_norm = float(xp.linalg.norm(b))
    if not math.isfinite(b_norm):
        raise NonFiniteStateError("Implicit PCG received non-finite right-hand side")
    if b_norm == 0.0:
        return xp.zeros_like(b), 0, 0.0, True
    tol_abs = float(rtol) * b_norm

    if x0 is not None:
        x = x0.copy()
        r = b - matvec(x)
        r_norm = float(xp.linalg.norm(r))
        if not math.isfinite(r_norm) or r_norm > b_norm:
            x = xp.zeros_like(b)
            r = b.copy()
            r_norm = b_norm
    else:
        x = xp.zeros_like(b)
        r = b.copy()
        r_norm = b_norm

    if r_norm <= tol_abs:
        return x, 0, r_norm / b_norm, True

    z = precond(r) if precond is not None else r.copy()
    p = z.copy()
    rz = float(xp.dot(r, z))
    if not math.isfinite(rz) or rz <= 0.0:
        return x, 0, r_norm / b_norm, False

    for it in range(1, maxiter + 1):
        Ap = matvec(p)
        pAp = float(xp.dot(p, Ap))
        if pAp <= 0.0 or not math.isfinite(pAp):
            r_true = float(xp.linalg.norm(b - matvec(x)))
            rel = r_true / b_norm if math.isfinite(r_true) else float("nan")
            return x, it, rel, False
        alpha = rz / pAp
        if not math.isfinite(alpha):
            return x, it, float("nan"), False
        x += alpha * p
        r -= alpha * Ap
        r_norm = float(xp.linalg.norm(r))
        if not math.isfinite(r_norm):
            return x, it, float("nan"), False
        if r_norm <= tol_abs:
            r = b - matvec(x)
            r_norm = float(xp.linalg.norm(r))
            if not math.isfinite(r_norm):
                return x, it, float("nan"), False
            if r_norm <= tol_abs:
                return x, it, r_norm / b_norm, True
            z = precond(r) if precond is not None else r.copy()
            p = z.copy()
            rz = float(xp.dot(r, z))
            if not math.isfinite(rz) or rz <= 0.0:
                return x, it, r_norm / b_norm, False
            continue
        z = precond(r) if precond is not None else r
        rz_new = float(xp.dot(r, z))
        if not math.isfinite(rz_new) or rz_new <= 0.0 or abs(rz) <= 1e-300:
            r_true = float(xp.linalg.norm(b - matvec(x)))
            rel = r_true / b_norm if math.isfinite(r_true) else float("nan")
            return x, it, rel, bool(math.isfinite(r_true) and r_true <= tol_abs)
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new

    r_true = float(xp.linalg.norm(b - matvec(x)))
    rel = r_true / b_norm if math.isfinite(r_true) else float("nan")
    return x, maxiter, rel, bool(math.isfinite(r_true) and r_true <= tol_abs)


def preconditioned_minres(
    matvec: Callable[[Any], Any],
    b: Any,
    *,
    precond: Callable[[Any], Any] | None = None,
    x0: Any | None = None,
    rtol: float = 1e-10,
    maxiter: int = 1000,
    xp: Any = np,
    split_idx: int = 0,
    mat_norm: float = 1.0,
) -> tuple[Any, int, float, bool]:
    """Warm-started Paige-Saunders Preconditioned MINRES on NumPy or CuPy arrays.

    Requires symmetric ``matvec`` and symmetric positive-definite ``precond``.
    When ``split_idx > 0`` (coupled fluid-solid saddle-point system), enforces
    block-balanced residual convergence on both ``r[:split_idx]`` and
    ``r[split_idx:]`` clamped above float64 roundoff.
    Returns ``(x, n_iters, rel_residual, converged)``.
    """
    b_norm = float(xp.linalg.norm(b))
    if not math.isfinite(b_norm):
        raise NonFiniteStateError("Implicit MINRES received non-finite right-hand side")
    if b_norm == 0.0:
        return xp.zeros_like(b), 0, 0.0, True
    tol_abs = float(rtol) * b_norm
    b_s_norm = float(xp.linalg.norm(b[:split_idx])) if split_idx > 0 else 0.0
    b_p_norm = float(xp.linalg.norm(b[split_idx:])) if split_idx > 0 else 0.0

    def _is_converged(
        r_vec: Any, x_vec: Any, *, allow_roundoff_floor: bool = False
    ) -> tuple[bool, float, bool]:
        r_tot = float(xp.linalg.norm(r_vec))
        if not math.isfinite(r_tot) or r_tot > tol_abs:
            return False, r_tot, False
        if split_idx > 0:
            r_s = float(xp.linalg.norm(r_vec[:split_idx]))
            r_p = float(xp.linalg.norm(r_vec[split_idx:]))
            if not (math.isfinite(r_s) and math.isfinite(r_p)):
                return False, float("nan"), False
            x_s_n = float(xp.linalg.norm(x_vec[:split_idx]))
            x_p_n = float(xp.linalg.norm(x_vec[split_idx:]))
            tol_s, tol_p = _coupled_block_tols(b_s_norm, b_p_norm, x_s_n, x_p_n, float(rtol))
            if r_s <= tol_s and r_p <= tol_p:
                return True, r_tot, True
            tol_s_fl, tol_p_fl = _coupled_block_tols(
                b_s_norm, b_p_norm, x_s_n, x_p_n, float(rtol), mat_norm=mat_norm
            )
            floor_ok = bool(r_s <= tol_s_fl and r_p <= tol_p_fl)
            if allow_roundoff_floor and floor_ok:
                return True, r_tot, True
            return False, r_tot, floor_ok
        return True, r_tot, True

    if x0 is not None:
        x = x0.copy()
        r1 = b - matvec(x)
        r1_norm = float(xp.linalg.norm(r1))
        if not math.isfinite(r1_norm) or r1_norm > b_norm:
            x = xp.zeros_like(b)
            r1 = b.copy()
    else:
        x = xp.zeros_like(b)
        r1 = b.copy()

    done0, r1_norm, _ = _is_converged(r1, x)
    if done0:
        return x, 0, r1_norm / b_norm, True

    y = precond(r1) if precond is not None else r1.copy()
    beta1 = float(xp.dot(r1, y))
    if beta1 <= 0.0 or not math.isfinite(beta1):
        rel0 = r1_norm / b_norm if math.isfinite(r1_norm) else float("nan")
        return x, 0, rel0, False
    beta1 = math.sqrt(beta1)
    phi_to_euclid = r1_norm / max(beta1, 1e-300)

    r2 = r1.copy()
    oldb = 0.0
    beta = beta1
    dbar = 0.0
    epsln = 0.0
    phibar = beta1
    cs = -1.0
    sn = 0.0
    w = xp.zeros_like(b)
    w2 = xp.zeros_like(b)
    prev_floor_r: float | None = None
    floor_stall = 0

    for it in range(1, maxiter + 1):
        s = 1.0 / beta
        v = s * y
        y_next = matvec(v)
        if it > 1:
            y_next = y_next - (beta / oldb) * r1
        alfa = float(xp.dot(v, y_next))
        y_next = y_next - (alfa / beta) * r2

        r1 = r2
        r2 = y_next
        y = precond(r2) if precond is not None else r2.copy()

        oldb = beta
        beta_sq = float(xp.dot(r2, y))
        if not math.isfinite(beta_sq):
            r_true = b - matvec(x)
            _, true_r, _ = _is_converged(r_true, x)
            rel = true_r / b_norm if math.isfinite(true_r) else float("nan")
            return x, it, rel, False
        if beta_sq < 0.0:
            if abs(beta_sq) < 1e-14 * beta1 * beta1:
                beta_sq = 0.0
            else:
                r_true = b - matvec(x)
                _, true_r, _ = _is_converged(r_true, x)
                rel = true_r / b_norm if math.isfinite(true_r) else float("nan")
                return x, it, rel, False
        beta = math.sqrt(beta_sq)

        oldeps = epsln
        delta = cs * dbar + sn * alfa
        gbar = sn * dbar - cs * alfa
        epsln = sn * beta
        dbar = -cs * beta

        gamma = math.hypot(gbar, beta)
        if gamma <= 1e-300:
            r_true = b - matvec(x)
            done, true_r, _ = _is_converged(r_true, x, allow_roundoff_floor=True)
            rel = true_r / b_norm if math.isfinite(true_r) else float("nan")
            return x, it, rel, bool(done)
        cs = gbar / gamma
        sn = beta / gamma
        phi = cs * phibar
        phibar = sn * phibar

        w1 = w2
        w2 = w
        w = (v - oldeps * w1 - delta * w2) / gamma
        x = x + phi * w

        # Check true Euclidean (and block-balanced) residual when close, or every 10 iters
        if phibar * phi_to_euclid <= tol_abs * 5.0 or it % 10 == 0 or beta == 0.0:
            r_true = b - matvec(x)
            done, true_r, floor_ok = _is_converged(r_true, x, allow_roundoff_floor=(beta == 0.0))
            if not done and floor_ok:
                if prev_floor_r is not None and true_r >= 0.9 * prev_floor_r:
                    floor_stall += 1
                    if floor_stall >= 2:
                        done = True
                else:
                    floor_stall = 0
                prev_floor_r = true_r
            else:
                prev_floor_r = None
                floor_stall = 0
            if done or beta == 0.0:
                rel = true_r / b_norm if math.isfinite(true_r) else float("nan")
                return x, it, rel, bool(done)

    r_true = b - matvec(x)
    done, true_r, _ = _is_converged(r_true, x, allow_roundoff_floor=(floor_stall >= 1))
    rel = true_r / b_norm if math.isfinite(true_r) else float("nan")
    return x, maxiter, rel, bool(done)


# ---------------------------------------------------------------------------
# Adaptive Implicit Linear Solver Wrapper (Direct / PCG / MINRES / ILU / AMG)
# ---------------------------------------------------------------------------
def _try_import_pyamg() -> Any | None:
    try:
        import pyamg
    except ImportError:
        return None
    return pyamg


class AdaptiveImplicitLinearSolver:
    """Adaptive linear solver for 3D implicit Newmark / Generalized-alpha systems.

    Supports:
      * ``solver_mode = "direct"``: SuperLU ``splu`` (exact).
      * ``solver_mode = "iterative"`` or ``"auto"`` above threshold:
        - Pure solid / pure fluid SPD: warm-started ``PCG`` (CPU or CuPy GPU) with
          nodal ``3x3`` Block-Jacobi, auto-escalating on step 1 if ``iters > 80``
          to optional ``pyamg`` AMG or ``spilu`` GMRES.
        - Coupled fluid-solid saddle-point: warm-started Block-Schur ``MINRES``
          (CPU or CuPy GPU) with ``\\hat{S}_p = -A_p + C_{eq}^T C_{eq}``,
          auto-escalating on step 1 if ``iters > 80`` to optional ``pyamg`` AMG
          or Block-Triangular ``spilu(drop_tol=1e-2, fill_factor=5)`` GMRES.
    """

    def __init__(
        self,
        *,
        As: sp.csr_matrix | None,
        Ap: sp.csr_matrix | None,
        C_eq: sp.csr_matrix | None,
        dim: int = 3,
        free_s_idx: np.ndarray | None = None,
        solver_mode: str = "auto",
        precond_mode: str = "auto",
        tol: float = 1e-10,
        device: DeviceInfo | None = None,
        escalation_threshold: int = ESCALATION_ITER_THRESHOLD,
        solid_coords: np.ndarray | None = None,
        scale_s: np.ndarray | None = None,
    ) -> None:
        self.dim = int(dim)
        self.ns = int(As.shape[0]) if As is not None else 0
        self.np = int(Ap.shape[0]) if Ap is not None else 0
        self.ndofs = self.ns + self.np
        self.is_coupled = self.ns > 0 and self.np > 0
        self.tol = float(tol)
        self.escalation_threshold = int(escalation_threshold)

        self._As = As.tocsr() if As is not None else None
        self._Ap = Ap.tocsr() if Ap is not None else None
        self._C = C_eq.tocsr() if C_eq is not None else None
        self._CT = self._C.T.tocsr() if self._C is not None else None
        self._free_s_idx = free_s_idx
        self._solid_coords = solid_coords
        self._scale_s = scale_s

        req_solver = str(solver_mode).strip().lower().replace("-", "_")
        req_precond = str(precond_mode).strip().lower().replace("-", "_")
        if req_precond == "ilu":
            req_precond = "spilu"
        allowed_solvers = ("auto", "direct", "pcg", "minres", "gmres", "iterative")
        allowed_preconds = ("auto", "block_jacobi", "schur", "spilu", "amg")
        if req_solver not in allowed_solvers:
            raise ValueError(
                f"implicit_solver must be one of {allowed_solvers}, got {solver_mode!r}"
            )
        if req_precond not in allowed_preconds:
            raise ValueError(
                f"implicit_precond must be one of {allowed_preconds}, got {precond_mode!r}"
            )
        if req_solver == "pcg" and self.is_coupled:
            raise ValueError(
                "implicit_solver='pcg' requires an SPD single-field system; "
                "use 'minres', 'gmres', or 'auto' for coupled fluid-solid models."
            )

        if isinstance(device, str):
            from wavesimfem.device import select_device

            device = select_device(device)
        self.use_gpu = bool(device is not None and device.is_gpu)
        self.device_id = (
            int(device.device.split(":")[1])
            if (self.use_gpu and device is not None and ":" in device.device)
            else 0
        )
        self.device_label = device.device if (self.use_gpu and device is not None) else "cpu"

        # Determine direct vs iterative mode
        if req_solver == "direct":
            use_direct = True
        elif req_solver in ("pcg", "minres", "gmres", "iterative") or req_precond != "auto":
            use_direct = False
        else:
            if self.dim < 3:
                use_direct = True
            else:
                thresh = GPU_AUTO_NDOFS_THRESHOLD if self.use_gpu else CPU_AUTO_NDOFS_THRESHOLD
                use_direct = self.ndofs < thresh

        if not use_direct:
            if req_solver in ("pcg", "minres") and req_precond == "spilu":
                raise ValueError(
                    f"implicit_solver={req_solver!r} requires a symmetric SPD preconditioner and "
                    "cannot be paired with implicit_precond='spilu'; use 'gmres' or 'auto'."
                )
            if req_solver == "gmres" and req_precond in ("block_jacobi", "schur", "amg"):
                raise ValueError(
                    f"implicit_solver='gmres' is not paired with implicit_precond={req_precond!r}; "
                    "use implicit_precond='spilu'/'auto' with 'gmres', or 'pcg'/'minres' with "
                    f"{req_precond!r}."
                )
            if req_precond == "amg" and _try_import_pyamg() is None:
                raise _MissingDependencyError(
                    "implicit_precond='amg' requires the optional 'pyamg' package. "
                    "Install it with: pip install 'wavesimfem[amg]' (or use 'auto'/'spilu')."
                )

        self._x_prev_host: np.ndarray | None = None
        self._x_prev_dev: Any | None = None
        self._step_count = 0
        self._total_iters = 0
        self._escalated = False
        self._allow_escalation = False
        self._force_minres = req_solver == "minres"
        self._coupled_mat_norm = (
            max(
                float(spla.norm(self._As, np.inf)),
                float(spla.norm(self._Ap, np.inf)),
                float(spla.norm(self._C, np.inf)),
                1.0,
            )
            if self.is_coupled
            and self._As is not None
            and self._Ap is not None
            and self._C is not None
            else 1.0
        )
        self._mode = "direct"
        self.description = ""
        self.fallbacks: list[str] = []
        self._solve_impl: Callable[[np.ndarray], np.ndarray]

        if use_direct:
            self._setup_direct()
        elif req_solver == "gmres" or req_precond == "spilu":
            self._setup_ilu_gmres()
        elif req_precond == "amg":
            self._setup_amg()
        else:
            self._setup_block_jacobi(
                allow_escalation=(req_precond == "auto"),
                force_minres=self._force_minres,
            )

    @property
    def mean_iterations(self) -> float:
        return self._total_iters / max(1, self._step_count)

    @property
    def active_device(self) -> str:
        return "cpu" if self._mode in ("direct", "ilu_gmres", "amg") else self.device_label

    # -- Direct SuperLU ------------------------------------------------------
    def _build_monolithic_csc(self) -> sp.csc_matrix:
        if self.is_coupled:
            assert self._As is not None and self._Ap is not None and self._C is not None
            return sp.bmat([[self._As, self._C], [self._CT, self._Ap]], format="csc")
        if self.ns > 0:
            assert self._As is not None
            return self._As.tocsc()
        assert self._Ap is not None
        return self._Ap.tocsc()

    def _setup_direct(self) -> None:
        A_csc = self._build_monolithic_csc()
        label = "coupled" if self.is_coupled else ("solid" if self.ns > 0 else "fluid")
        try:
            lu = spla.splu(A_csc)
            self._mode = "direct"
            self.description = f"SuperLU ({label} direct, {self.ndofs} DOFs)"
            self._solve_impl = lambda b: np.asarray(lu.solve(b), dtype=np.float64)
            self._As = self._Ap = self._C = self._CT = None
        except MemoryError:
            self.fallbacks.append(
                f"Direct SuperLU OOM on {label} system ({self.ndofs} DOFs); "
                "falling back to GMRES + spilu."
            )
            self._setup_ilu_gmres()

    # -- SPD Schur complement S_hat = -A_p + C_eq^T C_eq ---------------------
    def _build_spd_schur(self) -> sp.csr_matrix:
        assert self._Ap is not None
        # A_p is negative definite (fluid_scale < 0); -A_p is SPD!
        Ap_pos = (-self._Ap).tocsr()
        if self._C is not None and self._C.nnz > 0:
            assert self._CT is not None
            # diag(A_s) == 1 because A_s is symmetrically diagonally equilibrated
            schur = (Ap_pos + (self._CT @ self._C)).tocsr()
        else:
            schur = Ap_pos
        schur.eliminate_zeros()
        return schur

    # -- Nodal 3x3 Block-Jacobi PCG / Block-Schur MINRES (CPU or CuPy GPU) ---
    def _setup_block_jacobi(self, *, allow_escalation: bool, force_minres: bool = False) -> None:
        self._allow_escalation = allow_escalation
        self._force_minres = force_minres
        M_bj_s = (
            build_nodal_block_jacobi_inv(self._As, dim=self.dim, free_s_idx=self._free_s_idx)
            if self._As is not None
            else None
        )
        inv_diag_p = None
        if self.is_coupled:
            S_hat = self._build_spd_schur()
            d_sp = S_hat.diagonal()
            inv_diag_p = np.where(d_sp > 0.0, 1.0 / d_sp, 1.0)
        elif self._Ap is not None:
            d_p = self._Ap.diagonal()
            inv_diag_p = np.where(d_p > 0.0, 1.0 / d_p, 1.0)

        if self.use_gpu:
            self._setup_gpu_krylov(M_bj_s, inv_diag_p)
        else:
            self._setup_cpu_krylov(M_bj_s, inv_diag_p)

    def _setup_cpu_krylov(
        self, M_bj_s: sp.csr_matrix | None, inv_diag_p: np.ndarray | None
    ) -> None:
        ns = self.ns
        if self.is_coupled:
            assert self._As is not None and self._Ap is not None
            assert self._C is not None and self._CT is not None
            assert M_bj_s is not None and inv_diag_p is not None
            As, Ap, C, CT = self._As, self._Ap, self._C, self._CT

            def _mv(x: np.ndarray) -> np.ndarray:
                xs, xp_ = x[:ns], x[ns:]
                out = np.empty_like(x)
                out[:ns] = As @ xs + C @ xp_
                out[ns:] = CT @ xs + Ap @ xp_
                return out

            def _pc(r: np.ndarray) -> np.ndarray:
                out = np.empty_like(r)
                out[:ns] = M_bj_s @ r[:ns]
                out[ns:] = inv_diag_p * r[ns:]
                return out

            self._mode = "cpu_minres"
            self.description = (
                f"MINRES + {self.dim}x{self.dim} Block-Jacobi / Schur "
                f"(CPU, {self.ndofs} DOFs, tol={self.tol:g})"
            )

            def _solve(b: np.ndarray) -> np.ndarray:
                sol, iters, rel, converged = preconditioned_minres(
                    _mv,
                    b,
                    precond=_pc,
                    x0=self._x_prev_host,
                    rtol=self.tol,
                    maxiter=500,
                    xp=np,
                    split_idx=ns,
                    mat_norm=self._coupled_mat_norm,
                )
                return self._post_krylov_check(b, sol, iters, rel, converged)

            self._solve_impl = _solve
        elif self.ns > 0:
            assert self._As is not None and M_bj_s is not None
            As = self._As
            krylov_fn = preconditioned_minres if self._force_minres else preconditioned_cg
            kname = "MINRES" if self._force_minres else "PCG"
            self._mode = "cpu_minres" if self._force_minres else "cpu_pcg"
            self.description = (
                f"{kname} + {self.dim}x{self.dim} Block-Jacobi "
                f"(CPU solid, {self.ndofs} DOFs, tol={self.tol:g})"
            )

            def _solve(b: np.ndarray) -> np.ndarray:
                sol, iters, rel, converged = krylov_fn(
                    lambda x: As @ x,
                    b,
                    precond=lambda r: M_bj_s @ r,
                    x0=self._x_prev_host,
                    rtol=self.tol,
                    maxiter=500,
                    xp=np,
                )
                return self._post_krylov_check(b, sol, iters, rel, converged)

            self._solve_impl = _solve
        else:
            assert self._Ap is not None and inv_diag_p is not None
            Ap = self._Ap
            krylov_fn = preconditioned_minres if self._force_minres else preconditioned_cg
            kname = "MINRES" if self._force_minres else "PCG"
            self._mode = "cpu_minres" if self._force_minres else "cpu_pcg"
            self.description = f"{kname} + Jacobi (CPU fluid, {self.ndofs} DOFs, tol={self.tol:g})"

            def _solve(b: np.ndarray) -> np.ndarray:
                sol, iters, rel, converged = krylov_fn(
                    lambda x: Ap @ x,
                    b,
                    precond=lambda r: inv_diag_p * r,
                    x0=self._x_prev_host,
                    rtol=self.tol,
                    maxiter=500,
                    xp=np,
                )
                return self._post_krylov_check(b, sol, iters, rel, converged)

            self._solve_impl = _solve

    def _setup_gpu_krylov(
        self, M_bj_s: sp.csr_matrix | None, inv_diag_p: np.ndarray | None
    ) -> None:
        from wavesimfem.device import ensure_cuda_dll_directories

        ensure_cuda_dll_directories()
        import cupy as cp
        import cupyx.scipy.sparse as cpsp

        ns = self.ns
        with cp.cuda.Device(self.device_id):
            As_d = cpsp.csr_matrix(self._As) if self._As is not None else None
            Ap_d = cpsp.csr_matrix(self._Ap) if self._Ap is not None else None
            C_d = cpsp.csr_matrix(self._C) if self._C is not None else None
            CT_d = cpsp.csr_matrix(self._CT) if self._CT is not None else None
            M_bj_d = cpsp.csr_matrix(M_bj_s) if M_bj_s is not None else None
            inv_dp_d = cp.asarray(inv_diag_p) if inv_diag_p is not None else None

        if self.is_coupled:
            assert As_d is not None and Ap_d is not None and C_d is not None and CT_d is not None
            assert M_bj_d is not None and inv_dp_d is not None

            def _mv(x: Any) -> Any:
                xs, xp_ = x[:ns], x[ns:]
                out = cp.empty_like(x)
                out[:ns] = As_d @ xs + C_d @ xp_
                out[ns:] = CT_d @ xs + Ap_d @ xp_
                return out

            def _pc(r: Any) -> Any:
                out = cp.empty_like(r)
                out[:ns] = M_bj_d @ r[:ns]
                out[ns:] = inv_dp_d * r[ns:]
                return out

            self._mode = "gpu_minres"
            self.description = (
                f"MINRES + {self.dim}x{self.dim} Block-Jacobi / Schur ({self.device_label}, "
                f"{self.ndofs} DOFs, tol={self.tol:g})"
            )

            def _solve(b_host: np.ndarray) -> np.ndarray:
                with cp.cuda.Device(self.device_id):
                    b_d = cp.asarray(b_host, dtype=cp.float64)
                    sol_d, iters, rel, converged = preconditioned_minres(
                        _mv,
                        b_d,
                        precond=_pc,
                        x0=self._x_prev_dev,
                        rtol=self.tol,
                        maxiter=500,
                        xp=cp,
                        split_idx=ns,
                        mat_norm=self._coupled_mat_norm,
                    )
                    if (
                        self._allow_escalation
                        and not self._escalated
                        and (
                            not converged
                            or not math.isfinite(rel)
                            or iters > self.escalation_threshold
                        )
                    ):
                        sol_h_prior = cp.asnumpy(sol_d) if converged else None
                        return self._escalate_and_resolve(
                            b_host,
                            prior_sol=sol_h_prior,
                            prior_iters=iters,
                            prior_rel=rel,
                            prior_converged=converged,
                            prior_x_dev=sol_d if converged else None,
                        )
                    self._x_prev_dev = sol_d
                    sol_h = cp.asnumpy(sol_d)
                return self._record_finish(b_host, sol_h, iters, rel, converged)

            self._solve_impl = _solve
        elif self.ns > 0:
            assert As_d is not None and M_bj_d is not None
            krylov_fn = preconditioned_minres if self._force_minres else preconditioned_cg
            kname = "MINRES" if self._force_minres else "PCG"
            self._mode = "gpu_minres" if self._force_minres else "gpu_pcg"
            self.description = (
                f"{kname} + {self.dim}x{self.dim} Block-Jacobi ({self.device_label} solid, "
                f"{self.ndofs} DOFs, tol={self.tol:g})"
            )

            def _solve(b_host: np.ndarray) -> np.ndarray:
                with cp.cuda.Device(self.device_id):
                    b_d = cp.asarray(b_host, dtype=cp.float64)
                    sol_d, iters, rel, converged = krylov_fn(
                        lambda x: As_d @ x,
                        b_d,
                        precond=lambda r: M_bj_d @ r,
                        x0=self._x_prev_dev,
                        rtol=self.tol,
                        maxiter=500,
                        xp=cp,
                    )
                    if (
                        self._allow_escalation
                        and not self._escalated
                        and (
                            not converged
                            or not math.isfinite(rel)
                            or iters > self.escalation_threshold
                        )
                    ):
                        sol_h_prior = cp.asnumpy(sol_d) if converged else None
                        return self._escalate_and_resolve(
                            b_host,
                            prior_sol=sol_h_prior,
                            prior_iters=iters,
                            prior_rel=rel,
                            prior_converged=converged,
                            prior_x_dev=sol_d if converged else None,
                        )
                    self._x_prev_dev = sol_d
                    sol_h = cp.asnumpy(sol_d)
                return self._record_finish(b_host, sol_h, iters, rel, converged)

            self._solve_impl = _solve
        else:
            assert Ap_d is not None and inv_dp_d is not None
            krylov_fn = preconditioned_minres if self._force_minres else preconditioned_cg
            kname = "MINRES" if self._force_minres else "PCG"
            self._mode = "gpu_minres" if self._force_minres else "gpu_pcg"
            self.description = (
                f"{kname} + Jacobi ({self.device_label} fluid, {self.ndofs} DOFs, tol={self.tol:g})"
            )

            def _solve(b_host: np.ndarray) -> np.ndarray:
                with cp.cuda.Device(self.device_id):
                    b_d = cp.asarray(b_host, dtype=cp.float64)
                    sol_d, iters, rel, converged = krylov_fn(
                        lambda x: Ap_d @ x,
                        b_d,
                        precond=lambda r: inv_dp_d * r,
                        x0=self._x_prev_dev,
                        rtol=self.tol,
                        maxiter=500,
                        xp=cp,
                    )
                    if (
                        self._allow_escalation
                        and not self._escalated
                        and (
                            not converged
                            or not math.isfinite(rel)
                            or iters > self.escalation_threshold
                        )
                    ):
                        sol_h_prior = cp.asnumpy(sol_d) if converged else None
                        return self._escalate_and_resolve(
                            b_host,
                            prior_sol=sol_h_prior,
                            prior_iters=iters,
                            prior_rel=rel,
                            prior_converged=converged,
                            prior_x_dev=sol_d if converged else None,
                        )
                    self._x_prev_dev = sol_d
                    sol_h = cp.asnumpy(sol_d)
                return self._record_finish(b_host, sol_h, iters, rel, converged)

            self._solve_impl = _solve

    def _post_krylov_check(
        self, b: np.ndarray, sol: np.ndarray, iters: int, rel: float, converged: bool
    ) -> np.ndarray:
        if (
            self._allow_escalation
            and not self._escalated
            and (not converged or not math.isfinite(rel) or iters > self.escalation_threshold)
        ):
            return self._escalate_and_resolve(
                b,
                prior_sol=sol if converged else None,
                prior_iters=iters,
                prior_rel=rel,
                prior_converged=converged,
            )
        self._x_prev_host = sol
        return self._record_finish(b, sol, iters, rel, converged)

    def _record_finish(
        self, b: np.ndarray, sol: np.ndarray, iters: int, rel: float, converged: bool
    ) -> np.ndarray:
        if not math.isfinite(rel) or not np.isfinite(sol).all():
            raise NonFiniteStateError(
                f"Non-finite implicit Krylov state ({self.description}, "
                f"iters={iters}, rel_res={rel:.2e})"
            )
        if not converged:
            raise ConvergenceError(
                f"Implicit Krylov solver ({self.description}) failed to converge "
                f"(iters={iters}, rel_res={rel:.2e})"
            )
        self._step_count += 1
        self._total_iters += int(iters)
        return np.asarray(sol, dtype=np.float64)

    def _escalate_and_resolve(
        self,
        b: np.ndarray,
        *,
        prior_sol: np.ndarray | None = None,
        prior_iters: int = 0,
        prior_rel: float = float("inf"),
        prior_converged: bool = False,
        prior_x_dev: Any | None = None,
    ) -> np.ndarray:
        """Auto-escalate on coarse dt (> 80 iters) to pyamg AMG or Block-Triangular spilu GMRES."""
        prev_mode = self._mode
        prev_desc = self.description
        prev_device = self.active_device
        prev_solve_impl = self._solve_impl
        prev_x_host = self._x_prev_host
        prev_step_count = self._step_count
        prev_total_iters = self._total_iters
        self._escalated = True
        self._x_prev_dev = None
        try:
            if _try_import_pyamg() is not None:
                self._setup_amg()
            else:
                self._setup_ilu_gmres(fallback_to_bj=not prior_converged)
            sol = self._solve_impl(b)
            if prev_device != "cpu" and self.active_device == "cpu":
                self.fallbacks.append(
                    f"Escalated from {prev_device} iterative Krylov to {self.description}."
                )
            return sol
        except (MemoryError, RuntimeError) as exc:
            if prior_converged and prior_sol is not None:
                reason = (
                    f"Implicit solver escalation failed ({exc}); keeping converged prior solver "
                    f"({prev_desc})."
                )
                self.fallbacks.append(reason)
                warnings.warn(
                    reason,
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._mode = prev_mode
                self.description = prev_desc
                self._solve_impl = prev_solve_impl
                self._x_prev_host = prior_sol if prior_x_dev is None else prev_x_host
                self._x_prev_dev = prior_x_dev
                self._step_count = prev_step_count
                self._total_iters = prev_total_iters
                self._allow_escalation = False
                self._escalated = False
                return self._record_finish(b, prior_sol, prior_iters, prior_rel, True)
            raise

    # -- Zero-Dependency Block-Triangular spilu GMRES ------------------------
    def _setup_ilu_gmres(self, *, fallback_to_bj: bool = True) -> None:
        ns = self.ns
        if self.is_coupled:
            assert self._As is not None and self._Ap is not None
            assert self._C is not None and self._CT is not None
            As, Ap, C, CT = self._As, self._Ap, self._C, self._CT
            S_hat = self._build_spd_schur()
            try:
                ilu_s = spla.spilu(As.tocsc(), drop_tol=1e-2, fill_factor=5.0)
                ilu_sp = spla.spilu(S_hat.tocsc(), drop_tol=1e-2, fill_factor=5.0)
            except (MemoryError, RuntimeError):
                if not fallback_to_bj:
                    raise
                reason = (
                    "Implicit spilu factorization failed on coupled system; "
                    "falling back to Block-Jacobi/Schur MINRES."
                )
                self.fallbacks.append(reason)
                warnings.warn(
                    reason,
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._setup_block_jacobi(allow_escalation=False, force_minres=True)
                return

            def _mv(x: np.ndarray) -> np.ndarray:
                xs, xp_ = x[:ns], x[ns:]
                out = np.empty_like(x)
                out[:ns] = As @ xs + C @ xp_
                out[ns:] = CT @ xs + Ap @ xp_
                return out

            def _pc_tri(r: np.ndarray) -> np.ndarray:
                ys = ilu_s.solve(r[:ns])
                # Lower block-triangular Schur solve: [[As, 0], [C^T, -S_hat]] [ys; yp] = [rs; rp]
                yp = -ilu_sp.solve(r[ns:] - CT @ ys)
                return np.concatenate([ys, yp])

            A_op = spla.LinearOperator((self.ndofs, self.ndofs), matvec=_mv, dtype=np.float64)
            M_op = spla.LinearOperator((self.ndofs, self.ndofs), matvec=_pc_tri, dtype=np.float64)
            self._mode = "ilu_gmres"
            self.description = (
                f"GMRES + Block-Triangular spilu (CPU coupled, {self.ndofs} DOFs, tol={self.tol:g})"
            )
        else:
            A_mat = self._As if self.ns > 0 else self._Ap
            assert A_mat is not None
            label = "solid" if self.ns > 0 else "fluid"
            try:
                ilu = spla.spilu(A_mat.tocsc(), drop_tol=1e-2, fill_factor=5.0)
            except (MemoryError, RuntimeError):
                if not fallback_to_bj:
                    raise
                reason = (
                    f"Implicit spilu factorization failed on {label} system; "
                    "falling back to Block-Jacobi."
                )
                self.fallbacks.append(reason)
                warnings.warn(
                    reason,
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._setup_block_jacobi(allow_escalation=False, force_minres=self._force_minres)
                return
            A_op = spla.LinearOperator(A_mat.shape, matvec=lambda x: A_mat @ x, dtype=np.float64)
            M_op = spla.LinearOperator(A_mat.shape, matvec=ilu.solve, dtype=np.float64)
            self._mode = "ilu_gmres"
            self.description = f"GMRES + spilu (CPU {label}, {self.ndofs} DOFs, tol={self.tol:g})"

        def _solve_gmres(b: np.ndarray) -> np.ndarray:
            b_norm = float(np.linalg.norm(b))
            if not math.isfinite(b_norm):
                raise NonFiniteStateError("Implicit GMRES received non-finite right-hand side")
            if b_norm == 0.0:
                self._x_prev_host = np.zeros_like(b)
                self._step_count += 1
                return self._x_prev_host
            iters = 0

            def _cb(_rk: Any) -> None:
                nonlocal iters
                iters += 1

            sol, info = spla.gmres(
                A_op,
                b,
                x0=self._x_prev_host,
                M=M_op,
                rtol=self.tol,
                atol=0.0,
                restart=50,
                maxiter=500,
                callback=_cb,
                callback_type="pr_norm",
            )
            if not np.isfinite(sol).all():
                raise NonFiniteStateError(
                    f"Implicit GMRES+spilu produced non-finite state (info={info}, iters={iters})"
                )
            if info != 0:
                raise ConvergenceError(
                    f"Implicit GMRES+spilu failed to converge (info={info}, iters={iters})"
                )
            if self.is_coupled:
                r = b - A_op.matvec(sol)
                b_s_n = float(np.linalg.norm(b[:ns]))
                b_p_n = float(np.linalg.norm(b[ns:]))
                x_s_n = float(np.linalg.norm(sol[:ns]))
                x_p_n = float(np.linalg.norm(sol[ns:]))
                tol_s, tol_p = _coupled_block_tols(
                    b_s_n,
                    b_p_n,
                    x_s_n,
                    x_p_n,
                    self.tol,
                    mat_norm=self._coupled_mat_norm,
                )
                r_s = float(np.linalg.norm(r[:ns]))
                r_p = float(np.linalg.norm(r[ns:]))
                if r_s > tol_s or r_p > tol_p:
                    eps_floor_rel = 100.0 * float(np.finfo(np.float64).eps)
                    x_tot = math.hypot(x_s_n, x_p_n)
                    floor_rel = eps_floor_rel * max(
                        1.0, self._coupled_mat_norm * x_tot / max(b_norm, 1e-300)
                    )
                    rtol_ref = max(0.5 * min(tol_s, tol_p) / b_norm, floor_rel)
                    sol, info = spla.gmres(
                        A_op,
                        b,
                        x0=sol,
                        M=M_op,
                        rtol=rtol_ref,
                        atol=0.0,
                        restart=50,
                        maxiter=500,
                        callback=_cb,
                        callback_type="pr_norm",
                    )
                    if not np.isfinite(sol).all():
                        raise NonFiniteStateError(
                            "Implicit GMRES+spilu coupled refinement produced non-finite state "
                            f"(info={info}, iters={iters})"
                        )
                    if info != 0:
                        raise ConvergenceError(
                            f"Implicit GMRES+spilu coupled refinement failed to converge "
                            f"(info={info}, iters={iters})"
                        )
            self._x_prev_host = np.asarray(sol, dtype=np.float64)
            self._step_count += 1
            self._total_iters += max(1, iters)
            return self._x_prev_host

        self._solve_impl = _solve_gmres

    # -- Optional pyamg AMG Preconditioner -----------------------------------
    def _setup_amg(self) -> None:
        pyamg = _try_import_pyamg()
        assert pyamg is not None
        ns = self.ns
        if self.is_coupled:
            assert self._As is not None and self._Ap is not None
            assert self._C is not None and self._CT is not None
            As, Ap, C, CT = self._As, self._Ap, self._C, self._CT
            S_hat = self._build_spd_schur()
            A_s_amg, B_s, use_bsr = _prepare_solid_amg_operator(
                As,
                dim=self.dim,
                free_s_idx=self._free_s_idx,
                solid_coords=self._solid_coords,
                scale_s=self._scale_s,
            )
            amg_kw = {"B": B_s} if B_s is not None else {}
            ml_s = pyamg.smoothed_aggregation_solver(A_s_amg, **amg_kw)
            ml_sp = pyamg.ruge_stuben_solver(S_hat)
            M_s = ml_s.aspreconditioner(cycle="V")
            M_sp = ml_sp.aspreconditioner(cycle="V")

            def _mv(x: np.ndarray) -> np.ndarray:
                xs, xp_ = x[:ns], x[ns:]
                out = np.empty_like(x)
                out[:ns] = As @ xs + C @ xp_
                out[ns:] = CT @ xs + Ap @ xp_
                return out

            def _pc(r: np.ndarray) -> np.ndarray:
                out = np.empty_like(r)
                out[:ns] = M_s @ r[:ns]
                out[ns:] = M_sp @ r[ns:]
                return out

            self._mode = "amg"
            bsr_tag = f" BSR-{self.dim}x{self.dim}" if use_bsr else ""
            self.description = (
                f"MINRES + Block-Schur{bsr_tag} AMG (CPU coupled, {self.ndofs} DOFs, "
                f"tol={self.tol:g})"
            )

            def _solve(b: np.ndarray) -> np.ndarray:
                sol, iters, rel, converged = preconditioned_minres(
                    _mv,
                    b,
                    precond=_pc,
                    x0=self._x_prev_host,
                    rtol=self.tol,
                    maxiter=500,
                    xp=np,
                    split_idx=ns,
                    mat_norm=self._coupled_mat_norm,
                )
                self._x_prev_host = sol
                return self._record_finish(b, sol, iters, rel, converged)

            self._solve_impl = _solve
        elif self.ns > 0:
            assert self._As is not None
            As = self._As
            A_s_amg, B_s, use_bsr = _prepare_solid_amg_operator(
                As,
                dim=self.dim,
                free_s_idx=self._free_s_idx,
                solid_coords=self._solid_coords,
                scale_s=self._scale_s,
            )
            amg_kw = {"B": B_s} if B_s is not None else {}
            ml = pyamg.smoothed_aggregation_solver(A_s_amg, **amg_kw)
            M_s = ml.aspreconditioner(cycle="V")
            krylov_fn = preconditioned_minres if self._force_minres else preconditioned_cg
            kname = "MINRES" if self._force_minres else "PCG"
            self._mode = "amg"
            bsr_tag = f" BSR-{self.dim}x{self.dim}" if use_bsr else ""
            self.description = (
                f"{kname} +{bsr_tag} AMG (CPU solid, {self.ndofs} DOFs, tol={self.tol:g})"
            )

            def _solve(b: np.ndarray) -> np.ndarray:
                sol, iters, rel, converged = krylov_fn(
                    lambda x: As @ x,
                    b,
                    precond=lambda r: M_s @ r,
                    x0=self._x_prev_host,
                    rtol=self.tol,
                    maxiter=500,
                    xp=np,
                )
                self._x_prev_host = sol
                return self._record_finish(b, sol, iters, rel, converged)

            self._solve_impl = _solve
        else:
            assert self._Ap is not None
            Ap = self._Ap
            ml = pyamg.ruge_stuben_solver(Ap)
            M_p = ml.aspreconditioner(cycle="V")
            krylov_fn = preconditioned_minres if self._force_minres else preconditioned_cg
            kname = "MINRES" if self._force_minres else "PCG"
            self._mode = "amg"
            self.description = f"{kname} + AMG (CPU fluid, {self.ndofs} DOFs, tol={self.tol:g})"

            def _solve(b: np.ndarray) -> np.ndarray:
                sol, iters, rel, converged = krylov_fn(
                    lambda x: Ap @ x,
                    b,
                    precond=lambda r: M_p @ r,
                    x0=self._x_prev_host,
                    rtol=self.tol,
                    maxiter=500,
                    xp=np,
                )
                self._x_prev_host = sol
                return self._record_finish(b, sol, iters, rel, converged)

            self._solve_impl = _solve

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        return self._solve_impl(rhs)

    __call__ = solve
