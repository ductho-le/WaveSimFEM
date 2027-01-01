"""Checkpointed PyTorch reverse-mode discrete adjoint for Biot poroelasticity (CPU & CUDA).

Supports 2D and 3D structured layered (matrix-free tensor-product GLL) and
unstructured (per-region sparse COO) :class:`PoroWaveModel` instances.
Uses ``torch.utils.checkpoint`` over segments of ``checkpoint_every`` leapfrog
steps for ``O(sqrt(N_steps))`` memory with exact discrete reverse-mode gradients
through:
  - Per-region ``stiffness_scale``, ``lame_scale``, ``lame_params``, ``voigt_scale``,
    ``voigt_C``, ``density_scale``, ``damping_scale``, ``fluid_bulk_scale``,
    ``fluid_density_scale``, ``source_waveform``
  - Per-region Biot-specific ``porosity_scale``, ``tortuosity_scale``, ``grain_bulk_scale``
  - Biot-Gassmann coupling (``alpha_B`` scalar or anisotropic tensor, ``M``, ``m_biot``, ``rho_bulk``)
  - Isotropic & rotated anisotropic permeability/tortuosity tensors
  - Passive JKD viscous & Champoux-Allard gas-saturated thermal relaxation poles
  - Kelvin-Voigt frame damping ``Cv``, ALID sponges, radiation BCs, and imperfect ``kappa_s``
"""

from __future__ import annotations

import contextlib
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp

from wavesimfem._autograd.helpers import StabilityBoundError, _import_torch
from wavesimfem._poro.explicit import _build_source_tables, _SparsePoroBackend, _StructuredMFBackend
from wavesimfem._poro.model import (
    PoroWaveModel,
    _lumped_facet_weights,
    _poro_aniso_facet_rad_weights,
    _poro_rad_admittance,
)
from wavesimfem._poro.physics import (
    eval_graded_poro_at_s,
    eval_poro_params_at_coords,
    fit_jca_thermal_poles,
)
from wavesimfem._unstructured.assembly import (
    build_sponge_evaluator,
    compute_element_lumped_mass,
    resolve_lumping,
)
from wavesimfem._unstructured.types import _DimOps
from wavesimfem.device import CPU_DEVICE, DeviceInfo, select_device
from wavesimfem.errors import NonFiniteStateError
from wavesimfem.materials import MeshLayout, sampled_time_grid
from wavesimfem.matrix_free.model import _normalize_precision
from wavesimfem.spec import resolve_structured_boundaries, resolve_unstructured_regions

# Upper-triangular Voigt index tables matching _voigt6_to_3x3 (2D) & voigt21_to_matrix (3D)
_VOIGT_PAIRS_2D: tuple[tuple[int, int], ...] = (
    (0, 0),
    (0, 1),
    (0, 2),
    (1, 1),
    (1, 2),
    (2, 2),
)
_VOIGT_PAIRS_3D: tuple[tuple[int, int], ...] = tuple((i, j) for i in range(6) for j in range(i, 6))
# Exact linear Voigt terms (voigt_k, vi, vj, coeff) for Kb(C) matching physics.py
_KB_VOIGT_TERMS_2D: tuple[tuple[int, int, int, float], ...] = (
    (0, 0, 0, 5.0 / 24.0),
    (1, 0, 1, 7.0 / 12.0),
    (3, 1, 1, 5.0 / 24.0),
    (5, 2, 2, -1.0 / 6.0),
)
_KB_VOIGT_TERMS_3D: tuple[tuple[int, int, int, float], ...] = (
    (0, 0, 0, 1.0 / 9.0),
    (1, 0, 1, 2.0 / 9.0),
    (2, 0, 2, 2.0 / 9.0),
    (6, 1, 1, 1.0 / 9.0),
    (7, 1, 2, 2.0 / 9.0),
    (11, 2, 2, 1.0 / 9.0),
)
_SPMM_VEC_FN: Any | None = None


def _csr_to_torch_coo(mat: sp.csr_matrix, device: Any, dtype: Any) -> Any:
    torch = _import_torch()
    coo = mat.tocoo()
    if coo.nnz == 0:
        idx = torch.zeros((2, 0), dtype=torch.int64, device=device)
        vals = torch.zeros((0,), dtype=dtype, device=device)
    else:
        idx = torch.as_tensor(
            np.vstack([coo.row, coo.col]).astype(np.int64, copy=False),
            dtype=torch.int64,
            device=device,
        )
        vals = torch.as_tensor(np.array(coo.data, copy=True), dtype=dtype, device=device)
    ctx = (
        torch.sparse.check_sparse_tensor_invariants(False)
        if hasattr(torch.sparse, "check_sparse_tensor_invariants")
        else contextlib.nullcontext()
    )
    with ctx:
        return torch.sparse_coo_tensor(
            idx, vals, size=coo.shape, dtype=dtype, device=device
        ).coalesce()


class _CombinedSparseCOO:
    """Lightweight differentiable sparse COO view with precomputed transpose map."""

    __slots__ = ("indices", "shape", "t_indices", "t_perm", "vals")

    def __init__(
        self,
        indices: Any,
        vals: Any,
        t_indices: Any,
        t_perm: Any,
        shape: tuple[int, int],
    ) -> None:
        self.indices = indices
        self.vals = vals
        self.t_indices = t_indices
        self.t_perm = t_perm
        self.shape = shape


def _get_spmm_vec_fn() -> Any:
    """Return cached cuBLAS-free O(nnz)-backward sparse SpMV autograd.Function."""
    global _SPMM_VEC_FN
    if _SPMM_VEC_FN is not None:
        return _SPMM_VEC_FN
    torch = _import_torch()

    if TYPE_CHECKING:

        class _SpMMBase:
            @staticmethod
            def apply(*args: Any, **kwargs: Any) -> Any: ...
    else:
        _SpMMBase = torch.autograd.Function

    class _SpMMVecFn(_SpMMBase):
        @staticmethod
        def forward(
            ctx: Any,
            indices: Any,
            vals: Any,
            t_indices: Any | None,
            t_perm: Any | None,
            n_rows: int,
            n_cols: int,
            pre_coalesced: bool,
            vec: Any,
        ) -> Any:
            inv_ctx = (
                torch.sparse.check_sparse_tensor_invariants(False)
                if hasattr(torch.sparse, "check_sparse_tensor_invariants")
                else contextlib.nullcontext()
            )
            with inv_ctx:
                if pre_coalesced:
                    mat = torch.sparse_coo_tensor(
                        indices,
                        vals,
                        size=(n_rows, n_cols),
                        dtype=vals.dtype,
                        device=vals.device,
                        is_coalesced=True,
                    )
                else:
                    mat = torch.sparse_coo_tensor(
                        indices, vals, size=(n_rows, n_cols), dtype=vals.dtype, device=vals.device
                    ).coalesce()
                out = torch.sparse.mm(mat, vec.unsqueeze(1)).squeeze(1)
            ctx.save_for_backward(indices, vals, t_indices, t_perm, vec)
            ctx.shape = (n_rows, n_cols)
            ctx.pre_coalesced = pre_coalesced
            return out

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, ...]:
            indices, vals, t_indices, t_perm, vec = ctx.saved_tensors
            n_rows, n_cols = ctx.shape
            g_vals = (grad_out[indices[0]] * vec[indices[1]]) if ctx.needs_input_grad[1] else None
            g_vec: Any | None = None
            if ctx.needs_input_grad[7]:
                inv_ctx = (
                    torch.sparse.check_sparse_tensor_invariants(False)
                    if hasattr(torch.sparse, "check_sparse_tensor_invariants")
                    else contextlib.nullcontext()
                )
                with inv_ctx:
                    if t_indices is not None and t_perm is not None:
                        if ctx.pre_coalesced:
                            mat_t = torch.sparse_coo_tensor(
                                t_indices,
                                vals[t_perm],
                                size=(n_cols, n_rows),
                                dtype=vals.dtype,
                                device=vals.device,
                                is_coalesced=True,
                            )
                        else:
                            mat_t = torch.sparse_coo_tensor(
                                t_indices,
                                vals[t_perm],
                                size=(n_cols, n_rows),
                                dtype=vals.dtype,
                                device=vals.device,
                            ).coalesce()
                    else:
                        idx_t = torch.stack([indices[1], indices[0]], dim=0)
                        mat_t = torch.sparse_coo_tensor(
                            idx_t,
                            vals,
                            size=(n_cols, n_rows),
                            dtype=vals.dtype,
                            device=vals.device,
                        ).coalesce()
                    g_vec = torch.sparse.mm(mat_t, grad_out.unsqueeze(1)).squeeze(1)
            return None, g_vals, None, None, None, None, None, g_vec

    _SPMM_VEC_FN = _SpMMVecFn
    return _SPMM_VEC_FN


def _spmm_vec(mat_t: Any, vec_t: Any) -> Any:
    torch = _import_torch()
    if isinstance(mat_t, _CombinedSparseCOO):
        n_rows, n_cols = mat_t.shape
        if n_rows == 0 or n_cols == 0 or mat_t.vals.numel() == 0:
            return torch.zeros((n_rows,), dtype=vec_t.dtype, device=vec_t.device)
        return _get_spmm_vec_fn().apply(
            mat_t.indices, mat_t.vals, mat_t.t_indices, mat_t.t_perm, n_rows, n_cols, True, vec_t
        )
    n_rows, n_cols = int(mat_t.shape[0]), int(mat_t.shape[1])
    if n_rows == 0 or n_cols == 0 or mat_t._nnz() == 0:
        return torch.zeros((n_rows,), dtype=vec_t.dtype, device=vec_t.device)
    if mat_t.requires_grad:
        mat_c = mat_t.coalesce()
        return _get_spmm_vec_fn().apply(
            mat_c.indices(), mat_c.values(), None, None, n_rows, n_cols, False, vec_t
        )
    return torch.sparse.mm(mat_t, vec_t.unsqueeze(1)).squeeze(1)


def _cholesky_spd_t(A: Any) -> Any:
    """Differentiable cuBLAS-free lower Cholesky factor ``L`` of small ``(..., m, m)`` SPD matrices.

    Reads only the lower triangle ``A[..., i, j]`` (``j <= i``), matching
    ``torch.linalg.cholesky(..., upper=False)``, and raises ``torch.linalg.LinAlgError``
    on non-finite, non-positive-definite, singular, or machine-near-singular inputs.
    """
    torch = _import_torch()
    m = int(A.shape[-1])
    if m == 0:
        return A.clone()
    eps = float(torch.finfo(A.dtype).eps)
    batch_sh = A.shape[:-2]
    z0 = torch.zeros(batch_sh, dtype=A.dtype, device=A.device)
    bad = ~torch.isfinite(A).all(dim=(-2, -1))
    rows: list[list[Any]] = []
    for i in range(m):
        row_i: list[Any] = []
        for j in range(i):
            s = A[..., i, j]
            for k in range(j):
                s = s - row_i[k] * rows[j][k]
            row_i.append(s / rows[j][j])
        a_ii = A[..., i, i]
        diag = a_ii
        for k in range(i):
            diag = diag - row_i[k] * row_i[k]
        bad_i = (
            (~torch.isfinite(a_ii))
            | (~torch.isfinite(diag))
            | (diag <= 0.0)
            | (diag <= eps * torch.clamp(a_ii.detach(), min=0.0))
        )
        bad = bad | bad_i
        safe_diag = torch.where(bad_i, torch.ones_like(diag), diag)
        row_i.append(torch.sqrt(safe_diag))
        for _ in range(i + 1, m):
            row_i.append(z0)
        rows.append(row_i)
    if bool(torch.any(bad)):
        raise torch.linalg.LinAlgError(
            "Cholesky factorization failed: matrix is non-finite or not positive definite"
        )
    return torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)


def _cholesky_solve_from_L_t(L: Any, b: Any) -> Any:
    """Differentiable cuBLAS-free solve (L L^T) x = b for small (..., m, m) lower-triangular L."""
    torch = _import_torch()
    m = int(L.shape[-1])
    if m == 0:
        return b.clone()
    y_list: list[Any] = []
    for i in range(m):
        s = b[..., i]
        for j in range(i):
            s = s - L[..., i, j] * y_list[j]
        y_list.append(s / L[..., i, i])
    x_list: list[Any] = [None] * m
    for i in range(m - 1, -1, -1):
        s = y_list[i]
        for j in range(i + 1, m):
            s = s - L[..., j, i] * x_list[j]
        x_list[i] = s / L[..., i, i]
    return torch.stack(x_list, dim=-1)


def _invert_spd_batch_t(A: Any, free_2d: Any) -> Any:
    """Differentiable scale-normalized 2x2 / 3x3 SPD inverse with Dirichlet projection."""
    torch = _import_torch()
    if A.shape[0] == 0:
        return torch.zeros_like(A)
    dim = A.shape[-1]
    eye = torch.eye(dim, dtype=A.dtype, device=A.device)
    F = free_2d
    tiny = float(torch.finfo(A.dtype).tiny)
    # Rescale each block by detached max free diagonal before projecting constrained DOFs to 1.0:
    # (s^-1) * (A / s)^-1 == A^-1 identically (exact gradients), keeping det(M) O(1) at all scales.
    diag_A = torch.diagonal(A, dim1=-2, dim2=-1)
    s_raw = torch.amax(diag_A * F, dim=-1).detach()
    has_free = s_raw > 0.0
    s = torch.where(has_free, torch.clamp(s_raw, min=tiny), torch.ones_like(s_raw))
    inv_s = torch.where(has_free, 1.0 / s, torch.zeros_like(s_raw))
    As = A * inv_s.unsqueeze(-1).unsqueeze(-1)
    M = As * (F.unsqueeze(-1) * F.unsqueeze(-2)) + (1.0 - F).unsqueeze(-1) * eye.unsqueeze(0)
    if dim == 2:
        a00, a01 = M[:, 0, 0], M[:, 0, 1]
        a10, a11 = M[:, 1, 0], M[:, 1, 1]
        det = a00 * a11 - a01 * a10
        inv_d = torch.where(det > 0.0, 1.0 / torch.clamp(det, min=tiny), torch.zeros_like(det))
        row0 = torch.stack([a11 * inv_d, -a01 * inv_d], dim=-1)
        row1 = torch.stack([-a10 * inv_d, a00 * inv_d], dim=-1)
        inv = torch.stack([row0, row1], dim=-2)
    else:
        a00, a01, a02 = M[:, 0, 0], M[:, 0, 1], M[:, 0, 2]
        a10, a11, a12 = M[:, 1, 0], M[:, 1, 1], M[:, 1, 2]
        a20, a21, a22 = M[:, 2, 0], M[:, 2, 1], M[:, 2, 2]
        c00 = a11 * a22 - a12 * a21
        c01 = -(a10 * a22 - a12 * a20)
        c02 = a10 * a21 - a11 * a20
        c10 = -(a01 * a22 - a02 * a21)
        c11 = a00 * a22 - a02 * a20
        c12 = -(a00 * a21 - a01 * a20)
        c20 = a01 * a12 - a02 * a11
        c21 = -(a00 * a12 - a02 * a10)
        c22 = a00 * a11 - a01 * a10
        det = a00 * c00 + a01 * c01 + a02 * c02
        inv_d = torch.where(det > 0.0, 1.0 / torch.clamp(det, min=tiny), torch.zeros_like(det))
        row0 = torch.stack([c00 * inv_d, c10 * inv_d, c20 * inv_d], dim=-1)
        row1 = torch.stack([c01 * inv_d, c11 * inv_d, c21 * inv_d], dim=-1)
        row2 = torch.stack([c02 * inv_d, c12 * inv_d, c22 * inv_d], dim=-1)
        inv = torch.stack([row0, row1, row2], dim=-2)
    return (inv * inv_s.unsqueeze(-1).unsqueeze(-1)) * (F.unsqueeze(-1) * F.unsqueeze(-2))


def _imp_2x2_coeffs_t(
    mp_a: Any,
    mp_b: Any,
    dp_a: Any,
    dp_b: Any,
    wk: Any,
    fa: Any,
    fb: Any,
    half_dt: float,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Differentiable cancellation-free, scale-normalized, Dirichlet-projected 2x2 CN coeffs."""
    torch = _import_torch()
    tiny = float(torch.finfo(mp_a.dtype).tiny)
    da0 = mp_a + half_dt * dp_a
    db0 = mp_b + half_dt * dp_b
    h = half_dt * wk
    aaa = da0 + h
    abb = db0 + h
    s = torch.clamp(torch.maximum(aaa, abb).detach(), min=tiny)
    t_da0 = da0 / s
    t_db0 = db0 / s
    t_h = h / s
    t_aaa = aaa / s
    t_abb = abb / s
    fafb = fa * fb
    t_det = t_da0 * t_db0 + t_h * (t_da0 + t_db0) + (1.0 - fafb) * (t_h * t_h)
    inv_sd = torch.where(
        t_det > 0.0, 1.0 / (torch.clamp(t_det, min=tiny) * s), torch.zeros_like(t_det)
    )
    caa = t_abb * inv_sd * fa
    cbb = t_aaa * inv_sd * fb
    cab = t_h * inv_sd * fafb
    c_pa0 = mp_a - half_dt * dp_a
    c_pb0 = mp_b - half_dt * dp_b
    return caa, cab, cbb, h, c_pa0, c_pb0


def _make_oob_sentinel(
    mode: str,
    out_shape: tuple[int, ...],
    dtype: Any,
    device: Any,
    tensors: list[Any],
) -> Any:
    """Return out-of-box sentinel tensor matching ``wavesimfem._autograd.runtime`` semantics."""
    torch = _import_torch()
    fill_val = float("inf") if mode == "inf" else float("nan")
    g_fill = 0.0 if mode == "inf" else float("nan")

    if TYPE_CHECKING:

        class _OobSentinelBase:
            @staticmethod
            def apply(*args: Any, **kwargs: Any) -> Any: ...
    else:
        _OobSentinelBase = torch.autograd.Function

    class _OobSentinelFn(_OobSentinelBase):
        @staticmethod
        def forward(ctx: Any, *args: Any) -> Any:
            ctx.arg_meta = [(a.shape, a.dtype, a.device) for a in args]
            return torch.full(out_shape, fill_val, dtype=dtype, device=device)

        @staticmethod
        def backward(ctx: Any, _grad_out: Any) -> tuple[Any, ...]:
            return tuple(
                torch.full(sh, g_fill, dtype=dt, device=dv) if need else None
                for (sh, dt, dv), need in zip(ctx.arg_meta, ctx.needs_input_grad, strict=True)
            )

    grad_inputs = [
        t for t in tensors if t is not None and isinstance(t, torch.Tensor) and t.requires_grad
    ]
    if not grad_inputs:
        return torch.full(out_shape, fill_val, dtype=dtype, device=device)
    return _OobSentinelFn.apply(*grad_inputs)


def _coo_list_to_csr(
    chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    shape: tuple[int, int],
) -> sp.csr_matrix:
    """Assemble a list of ``(vals, rows, cols)`` arrays into one CSR matrix in O(nnz)."""
    if not chunks:
        return sp.csr_matrix(shape, dtype=np.float64)
    vals = np.concatenate([v for v, _, _ in chunks])
    rows = np.concatenate([r for _, r, _ in chunks])
    cols = np.concatenate([c for _, _, c in chunks])
    return sp.coo_matrix((vals, (rows, cols)), shape=shape, dtype=np.float64).tocsr()


class _LinearCombSparseOp:
    """Fixed-sparsity union COO combiner for differentiable ``sum_b w_b * M_b`` in one SpMV."""

    def __init__(
        self,
        mats: list[sp.csr_matrix],
        shape: tuple[int, int],
        device: Any,
        dtype: Any,
    ) -> None:
        torch = _import_torch()
        self.shape = shape
        self.device = device
        self.dtype = dtype
        self.n_terms = len(mats)
        active = [(bi, m.tocoo()) for bi, m in enumerate(mats) if m.nnz > 0]
        if not active or shape[0] == 0 or shape[1] == 0:
            self.nnz = 0
            self._indices = torch.zeros((2, 0), dtype=torch.int64, device=device)
            self._t_indices = torch.zeros((2, 0), dtype=torch.int64, device=device)
            self._t_perm = torch.zeros((0,), dtype=torch.int64, device=device)
            self._pos_list: list[Any] = [None] * self.n_terms
            self._data_list: list[Any] = [None] * self.n_terms
            return
        all_r = np.concatenate([c.row.astype(np.int64, copy=False) for _, c in active])
        all_c = np.concatenate([c.col.astype(np.int64, copy=False) for _, c in active])
        ones = np.ones(len(all_r), dtype=np.float64)
        union_csr = sp.coo_matrix((ones, (all_r, all_c)), shape=shape).tocsr()
        union_csr.sort_indices()
        union_coo = union_csr.tocoo()
        self.nnz = int(union_coo.nnz)
        n_cols = int(shape[1])
        u_keys = union_coo.row.astype(np.int64) * n_cols + union_coo.col.astype(np.int64)
        self._indices = torch.as_tensor(
            np.vstack([union_coo.row, union_coo.col]).astype(np.int64, copy=False),
            dtype=torch.int64,
            device=device,
        )
        t_order = np.lexsort((union_coo.row, union_coo.col)).astype(np.int64, copy=False)
        self._t_indices = torch.as_tensor(
            np.vstack([union_coo.col[t_order], union_coo.row[t_order]]).astype(
                np.int64, copy=False
            ),
            dtype=torch.int64,
            device=device,
        )
        self._t_perm = torch.as_tensor(t_order, dtype=torch.int64, device=device)
        self._pos_list = [None] * self.n_terms
        self._data_list = [None] * self.n_terms
        for bi, coo in active:
            keys_b = coo.row.astype(np.int64) * n_cols + coo.col.astype(np.int64)
            pos_b = np.searchsorted(u_keys, keys_b)
            self._pos_list[bi] = torch.as_tensor(pos_b, dtype=torch.int64, device=device)
            self._data_list[bi] = torch.as_tensor(
                np.array(coo.data, copy=True), dtype=dtype, device=device
            )

    def combine(self, weights: list[Any]) -> _CombinedSparseCOO | None:
        if self.nnz == 0:
            return None
        torch = _import_torch()
        vals = torch.zeros((self.nnz,), dtype=self.dtype, device=self.device)
        for bi, w_t in enumerate(weights):
            pos_t = self._pos_list[bi]
            if pos_t is not None:
                vals = vals.index_add(0, pos_t, w_t * self._data_list[bi])
        return _CombinedSparseCOO(self._indices, vals, self._t_indices, self._t_perm, self.shape)


def _eval_poro_primitives_at_coords(
    reg: dict[str, Any],
    coords: np.ndarray,
    dim: int,
    *,
    region_bbox: tuple[float, float] | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate primitive Biot parameters at ``coords`` of shape ``(..., dim)`` (uniform or graded)."""
    lead = coords.shape[:-1]
    if not reg.get("is_graded", False):
        kg = reg.get("K_grain")
        inv_kg = (1.0 / float(kg)) if kg is not None else 0.0
        kb = float(reg["Kb"])
        ns_val = float(reg["Ns"])
        lam = kb - (2.0 / 3.0) * ns_val
        avec = np.asarray(reg.get("alpha_vec", np.full(dim, float(reg["alpha"]))), dtype=np.float64)
        return {
            "phi": np.full(lead, float(reg["phi"]), dtype=np.float64),
            "alpha": np.full(lead, float(reg["alpha"]), dtype=np.float64),
            "alpha_vec": np.broadcast_to(avec, (*lead, dim)).copy(),
            "rho_s": np.full(lead, float(reg["rho_s"]), dtype=np.float64),
            "rho_f": np.full(lead, float(reg["rho_f"]), dtype=np.float64),
            "Kf": np.full(lead, float(reg["Kf"]), dtype=np.float64),
            "inv_Kg": np.full(lead, inv_kg, dtype=np.float64),
            "Kb": np.full(lead, kb, dtype=np.float64),
            "lam": np.full(lead, lam, dtype=np.float64),
            "mu": np.full(lead, ns_val, dtype=np.float64),
            "c_th": np.full(lead, float(reg.get("c_th", 0.0)), dtype=np.float64),
            "inv_omega_t": np.full(lead, float(reg.get("inv_omega_t", 0.0)), dtype=np.float64),
        }

    g = reg["graded_spec"]
    axis = int(g["axis_idx"])
    c_bot = float(g["coord_bot"])
    c_top = float(g["coord_top"])
    if c_top <= c_bot and region_bbox is not None:
        c_bot, c_top = region_bbox
    span = max(c_top - c_bot, 1e-30)
    flat_c = coords.reshape(-1, coords.shape[-1])
    s_vals = np.clip((c_top - flat_c[:, axis]) / span, 0.0, 1.0)
    u_s, inv_idx = np.unique(np.round(s_vals, 12), return_inverse=True)
    n_u = len(u_s)
    phi_u = np.empty(n_u, dtype=np.float64)
    alpha_u = np.empty(n_u, dtype=np.float64)
    rhos_u = np.empty(n_u, dtype=np.float64)
    rhof_u = np.empty(n_u, dtype=np.float64)
    kf_u = np.empty(n_u, dtype=np.float64)
    inv_kg_u = np.empty(n_u, dtype=np.float64)
    kb_u = np.empty(n_u, dtype=np.float64)
    lam_u = np.empty(n_u, dtype=np.float64)
    mu_u = np.empty(n_u, dtype=np.float64)
    cth_u = np.empty(n_u, dtype=np.float64)
    iwt_u = np.empty(n_u, dtype=np.float64)
    for i, sv in enumerate(u_s):
        ev = eval_graded_poro_at_s(reg, float(sv))
        kg_v = ev.get("K_grain")
        phi_u[i] = float(ev["phi"])
        alpha_u[i] = float(ev["alpha"])
        rhos_u[i] = float(ev["rho_s"])
        rhof_u[i] = float(ev["rho_f"])
        kf_u[i] = float(ev["Kf"])
        inv_kg_u[i] = (1.0 / float(kg_v)) if kg_v is not None else 0.0
        kb_v = float(ev["Kb"])
        mu_v = float(ev["Ns"])
        kb_u[i] = kb_v
        mu_u[i] = mu_v
        lam_u[i] = kb_v - (2.0 / 3.0) * mu_v
        cth_u[i] = float(ev.get("c_th", 0.0))
        iwt_u[i] = float(ev.get("inv_omega_t", 0.0))

    alpha_arr = alpha_u[inv_idx].reshape(lead)
    return {
        "phi": phi_u[inv_idx].reshape(lead),
        "alpha": alpha_arr,
        "alpha_vec": np.repeat(alpha_arr[..., None], dim, axis=-1),
        "rho_s": rhos_u[inv_idx].reshape(lead),
        "rho_f": rhof_u[inv_idx].reshape(lead),
        "Kf": kf_u[inv_idx].reshape(lead),
        "inv_Kg": inv_kg_u[inv_idx].reshape(lead),
        "Kb": kb_u[inv_idx].reshape(lead),
        "lam": lam_u[inv_idx].reshape(lead),
        "mu": mu_u[inv_idx].reshape(lead),
        "c_th": cth_u[inv_idx].reshape(lead),
        "inv_omega_t": iwt_u[inv_idx].reshape(lead),
    }


def _lame_to_voigt_t(lam: Any, mu: Any, dim: int) -> Any:
    """Differentiably map ``(lam, mu)`` tensors of shape ``(...)`` -> Voigt matrix ``(..., nv, nv)``."""
    torch = _import_torch()
    z = torch.zeros_like(lam)
    p = lam + 2.0 * mu
    if dim == 2:
        r0 = torch.stack([p, lam, z], dim=-1)
        r1 = torch.stack([lam, p, z], dim=-1)
        r2 = torch.stack([z, z, mu], dim=-1)
        return torch.stack([r0, r1, r2], dim=-2)
    r0 = torch.stack([p, lam, lam, z, z, z], dim=-1)
    r1 = torch.stack([lam, p, lam, z, z, z], dim=-1)
    r2 = torch.stack([lam, lam, p, z, z, z], dim=-1)
    r3 = torch.stack([z, z, z, mu, z, z], dim=-1)
    r4 = torch.stack([z, z, z, z, mu, z], dim=-1)
    r5 = torch.stack([z, z, z, z, z, mu], dim=-1)
    return torch.stack([r0, r1, r2, r3, r4, r5], dim=-2)


def _voigt_vec_to_mat_t(v: Any, dim: int) -> Any:
    """Differentiably map upper-triangular Voigt vector ``(..., n_voigt)`` -> ``(..., nv, nv)``."""
    torch = _import_torch()
    nv = 3 if dim == 2 else 6
    pairs = _VOIGT_PAIRS_2D if dim == 2 else _VOIGT_PAIRS_3D
    grid: list[list[Any]] = [[None for _ in range(nv)] for _ in range(nv)]
    for k, (i, j) in enumerate(pairs):
        entry = v[..., k]
        grid[i][j] = entry
        grid[j][i] = entry
    return torch.stack([torch.stack(row, dim=-1) for row in grid], dim=-2)


def _mat_to_voigt_vec_t(C: Any, dim: int) -> Any:
    """Extract upper-triangular Voigt entries ``(..., n_voigt)`` from ``(..., nv, nv)``."""
    torch = _import_torch()
    pairs = _VOIGT_PAIRS_2D if dim == 2 else _VOIGT_PAIRS_3D
    return torch.stack([C[..., i, j] for i, j in pairs], dim=-1)


def _kb_from_C_t(C: Any, dim: int) -> Any:
    """Differentiable Voigt bulk modulus ``Kb`` matching PoroSCM & physics.py."""
    if dim == 3:
        return (
            C[..., 0, 0]
            + C[..., 1, 1]
            + C[..., 2, 2]
            + 2.0 * (C[..., 0, 1] + C[..., 0, 2] + C[..., 1, 2])
        ) / 9.0
    c11, c12, c22, c66 = C[..., 0, 0], C[..., 0, 1], C[..., 1, 1], C[..., 2, 2]
    i_vol = c11 + c22 + 2.0 * c12
    i_dev = 0.5 * (c11 + c22 - 2.0 * c12) + 2.0 * c66
    return 0.25 * i_vol - (1.0 / 12.0) * i_dev


def _alpha_B_voigt_t(C: Any, inv_Kg: Any, dim: int) -> Any:
    """Differentiable Cheng (1997) Biot-Willis Voigt vector ``(..., nv)``."""
    torch = _import_torch()
    eye_v = torch.as_tensor(
        [1.0, 1.0, 0.0] if dim == 2 else [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        dtype=C.dtype,
        device=C.device,
    )
    if dim == 3:
        s_bulk = torch.sum(C * eye_v, dim=-1)
    else:
        c11, c12, c16 = C[..., 0, 0], C[..., 0, 1], C[..., 0, 2]
        c22, c26, c66 = C[..., 1, 1], C[..., 1, 2], C[..., 2, 2]
        i_vol = c11 + c22 + 2.0 * c12
        i_dev = 0.5 * (c11 + c22 - 2.0 * c12) + 2.0 * c66
        c13_bar = 0.25 * (i_vol - i_dev)
        s_bulk = torch.stack([c11 + c12 + c13_bar, c12 + c22 + c13_bar, c16 + c26], dim=-1)
    return eye_v - s_bulk * (inv_Kg.unsqueeze(-1) / 3.0)


def _kb_from_C_np(C: np.ndarray, dim: int) -> float:
    """Scalar NumPy Voigt bulk modulus ``Kb`` matching ``_kb_from_C_t`` and ``physics.py``."""
    if dim == 3:
        return float((C[0, 0] + C[1, 1] + C[2, 2] + 2.0 * (C[0, 1] + C[0, 2] + C[1, 2])) / 9.0)
    c11, c12, c22, c66 = float(C[0, 0]), float(C[0, 1]), float(C[1, 1]), float(C[2, 2])
    i_vol = c11 + c22 + 2.0 * c12
    i_dev = 0.5 * (c11 + c22 - 2.0 * c12) + 2.0 * c66
    return float(0.25 * i_vol - (1.0 / 12.0) * i_dev)


class PoroDifferentiableDelegate:
    """Internal PyTorch differentiable Biot poroelastic delegate for ``DifferentiableWaveSolver``."""

    def __init__(
        self,
        model: PoroWaveModel,
        *,
        device: DeviceInfo | str | None = None,
        precision: str = "double",
        max_stiffness_scale: float = 2.0,
        min_density_scale: float = 0.5,
        max_damping_scale: float = 2.0,
        max_fluid_bulk_scale: float = 2.0,
        min_fluid_density_scale: float = 0.5,
        cfl: float | None = None,
        dt: float | None = None,
        n_steps: int | None = None,
        sample_every: int | None = None,
        checkpoint_every: int | None = None,
        out_of_box_mode: str = "raise",
        parameterization: str = "auto",
    ) -> None:
        torch = _import_torch()
        self.model = model
        self.cfg = model.cfg
        self.dim = int(model.dim)
        self.nv = 3 if self.dim == 2 else 6
        self.n_voigt = 6 if self.dim == 2 else 21
        self.precision = _normalize_precision(precision)
        if out_of_box_mode not in ("raise", "nan", "inf"):
            raise ValueError(
                f"out_of_box_mode must be 'raise', 'nan', or 'inf', got {out_of_box_mode!r}"
            )
        self.out_of_box_mode = out_of_box_mode
        req_param = str(parameterization).strip().lower()
        if req_param not in ("auto", "scalar", "isotropic", "voigt"):
            raise ValueError(
                f"parameterization must be 'auto', 'scalar', 'isotropic', or 'voigt', "
                f"got {parameterization!r}"
            )
        self.parameterization = "scalar" if req_param == "auto" else req_param
        for arg_name, arg_val in (
            ("max_stiffness_scale", max_stiffness_scale),
            ("min_density_scale", min_density_scale),
            ("max_damping_scale", max_damping_scale),
            ("max_fluid_bulk_scale", max_fluid_bulk_scale),
            ("min_fluid_density_scale", min_fluid_density_scale),
        ):
            if (
                isinstance(arg_val, (bool, np.bool_))
                or not math.isfinite(float(arg_val))
                or float(arg_val) <= 0.0
            ):
                raise ValueError(f"{arg_name} must be finite and positive, got {arg_val!r}")
        if dt is not None and (
            isinstance(dt, (bool, np.bool_)) or not math.isfinite(float(dt)) or float(dt) <= 0.0
        ):
            raise ValueError(f"dt must be finite and positive, got {dt!r}")
        if cfl is not None and (
            isinstance(cfl, (bool, np.bool_)) or not math.isfinite(float(cfl)) or float(cfl) <= 0.0
        ):
            raise ValueError(f"cfl must be finite and positive, got {cfl!r}")
        for int_name, int_val in (
            ("n_steps", n_steps),
            ("sample_every", sample_every),
            ("checkpoint_every", checkpoint_every),
        ):
            if int_val is not None and (
                isinstance(int_val, (bool, np.bool_))
                or not isinstance(int_val, (int, np.integer))
                or int(int_val) < 1
            ):
                raise ValueError(f"{int_name} must be a positive integer, got {int_val!r}")

        if isinstance(device, DeviceInfo):
            self.device_info = device
        else:
            req = self.cfg.get("device", "auto") if device is None else str(device)
            self.device_info = CPU_DEVICE if req == "cpu" else select_device(str(req))
        self.is_cuda = bool(self.device_info.is_gpu)
        self.device_id = (
            int(self.device_info.device.split(":", 1)[1])
            if (self.is_cuda and ":" in self.device_info.device)
            else (0 if self.is_cuda else -1)
        )
        self.t_device = (
            torch.device(f"cuda:{self.device_id}") if self.is_cuda else torch.device("cpu")
        )
        self.t_dtype = torch.float32 if self.precision == "single" else torch.float64

        self.is_structured = not model.is_unstructured
        self.engine = "poro_matrix_free_torch" if self.is_structured else "poro_sparse_torch"
        self.observable = str(model.observable)
        self.n_sensors = len(model.sensor_coords)
        self.need_p_int = False
        self._has_pres_field = bool(model.pres_dir_idx is not None and len(model.pres_dir_idx) > 0)

        all_regs = list(model.summary["all_regions"])
        self.solid_regions: list[dict[str, Any]] = []
        self.fluid_regions: list[dict[str, Any]] = []
        self._sreg_to_freg: list[int] = []
        self._freg_to_sreg: list[int] = []
        for reg in all_regs:
            is_ac = bool(reg.get("is_acoustic", False))
            is_po = bool(reg.get("is_poroelastic", False))
            sr_i = -1
            fr_i = -1
            if not is_ac:
                sr_i = len(self.solid_regions)
                self.solid_regions.append(reg)
                self._sreg_to_freg.append(-1)
            if is_ac or is_po:
                fr_i = len(self.fluid_regions)
                self.fluid_regions.append(reg)
                self._freg_to_sreg.append(-1)
            if is_po:
                self._sreg_to_freg[sr_i] = fr_i
                self._freg_to_sreg[fr_i] = sr_i
        self.n_solid_regions = len(self.solid_regions)
        self.n_fluid_regions = len(self.fluid_regions)
        self._solid_reg_idx = {str(r["name"]): i for i, r in enumerate(self.solid_regions)}
        self._fluid_reg_idx = {str(r["name"]): i for i, r in enumerate(self.fluid_regions)}

        # Baseline per-solid-region Voigt C0 & isotropic flag
        self._sreg_iso = [
            bool(r.get("frame_isotropic", True))
            if r.get("is_poroelastic", False)
            else (str(r.get("material_model", "isotropic")).lower() == "isotropic")
            for r in self.solid_regions
        ]
        s_C0_reg = np.zeros((max(self.n_solid_regions, 1), self.nv, self.nv), dtype=np.float64)
        s_lam0_reg = np.zeros(max(self.n_solid_regions, 1), dtype=np.float64)
        s_mu0_reg = np.zeros(max(self.n_solid_regions, 1), dtype=np.float64)
        for ri, reg in enumerate(self.solid_regions):
            if "C_mat" in reg:
                C_m = np.asarray(reg["C_mat"], dtype=np.float64)
            else:
                lm, mu = float(reg["lmbda"]), float(reg["mu"])
                if self.dim == 2:
                    C_m = np.array([[lm + 2 * mu, lm, 0.0], [lm, lm + 2 * mu, 0.0], [0.0, 0.0, mu]])
                else:
                    from wavesimfem.constitutive_3d import lame_voigt_3d

                    C_m = lame_voigt_3d(lm, mu)
            s_C0_reg[ri] = C_m
            if self._sreg_iso[ri]:
                if reg.get("is_poroelastic", False):
                    s_mu0_reg[ri] = float(reg["Ns"])
                    s_lam0_reg[ri] = float(reg["Kb"]) - (2.0 / 3.0) * s_mu0_reg[ri]
                else:
                    s_lam0_reg[ri] = float(reg.get("lmbda", C_m[0, 1]))
                    s_mu0_reg[ri] = float(reg.get("mu", reg.get("Ns", C_m[-1, -1])))
        self._sreg_C0 = torch.as_tensor(
            s_C0_reg[: self.n_solid_regions], dtype=self.t_dtype, device=self.t_device
        )
        self._sreg_C0_np = s_C0_reg[: self.n_solid_regions].copy()
        self._sreg_C0_inv_sqrt: list[np.ndarray] = []
        for ri in range(self.n_solid_regions):
            evals_c, evecs_c = np.linalg.eigh(0.5 * (self._sreg_C0_np[ri] + self._sreg_C0_np[ri].T))
            inv_sq = evecs_c @ np.diag(1.0 / np.sqrt(np.maximum(evals_c, 1e-30))) @ evecs_c.T
            self._sreg_C0_inv_sqrt.append(inv_sq)
        self._sreg_lam0 = torch.as_tensor(
            s_lam0_reg[: self.n_solid_regions], dtype=self.t_dtype, device=self.t_device
        )
        self._sreg_mu0 = torch.as_tensor(
            s_mu0_reg[: self.n_solid_regions], dtype=self.t_dtype, device=self.t_device
        )
        self._sreg_lam0_np = s_lam0_reg[: self.n_solid_regions].copy()
        self._sreg_mu0_np = s_mu0_reg[: self.n_solid_regions].copy()
        self._freg_is_po_host = [bool(r.get("is_poroelastic", False)) for r in self.fluid_regions]
        # Per-poro-region physical profile samples (9-point sweep across [0, 1] for graded,
        # matching physics.py:1857; single dict for uniform) for exact SPD, positivity
        # (rho_hat > 0, Kb < K_grain, 1/M > 0), and local generalized-eigenvalue CFL bounds.
        self._freg_po_endpoints: list[list[dict[str, Any]]] = []
        for r in self.fluid_regions:
            if not r.get("is_poroelastic", False):
                self._freg_po_endpoints.append([])
                continue
            eps_raw = (
                [eval_graded_poro_at_s(r, float(sv)) for sv in np.linspace(0.0, 1.0, 9)]
                if r.get("is_graded", False)
                else [r]
            )
            eps_list: list[dict[str, Any]] = []
            for ep in eps_raw:
                phi0 = float(ep["phi"])
                avec_ep = ep.get("alpha_vec")
                alpha_min0 = (
                    float(np.min(np.asarray(avec_ep, dtype=np.float64)))
                    if avec_ep is not None
                    else float(ep["alpha"])
                )
                rho_s0 = float(ep["rho_s"])
                rho_f0 = float(ep["rho_f"])
                Kf0 = float(ep["Kf"])
                kg_v = ep.get("K_grain")
                inv_Kg0 = (1.0 / float(kg_v)) if kg_v is not None else 0.0
                Kb0 = float(ep["Kb"])
                Ns0 = float(ep["Ns"])
                lam0 = Kb0 - (2.0 / 3.0) * Ns0
                C_ep = np.asarray(ep["C_mat"], dtype=np.float64)
                ev_ep, vec_ep = np.linalg.eigh(0.5 * (C_ep + C_ep.T))
                c0_inv_sq_ep = vec_ep @ np.diag(1.0 / np.sqrt(np.maximum(ev_ep, 1e-30))) @ vec_ep.T
                rho_hat0 = (1.0 - phi0) * rho_s0 + phi0 * rho_f0 * (1.0 - 1.0 / alpha_min0)
                inv_M0 = (1.0 - phi0 - Kb0 * inv_Kg0) * inv_Kg0 + phi0 / Kf0
                eps_list.append(
                    {
                        "phi0": phi0,
                        "alpha_min0": alpha_min0,
                        "rho_s0": rho_s0,
                        "rho_f0": rho_f0,
                        "Kf0": Kf0,
                        "inv_Kg0": inv_Kg0,
                        "Kb0": Kb0,
                        "lam0": lam0,
                        "mu0": Ns0,
                        "C0": C_ep,
                        "C0_inv_sqrt": c0_inv_sq_ep,
                        "rho_hat0": max(rho_hat0, 1e-30),
                        "inv_M0": max(inv_M0, 1e-30),
                    }
                )
            self._freg_po_endpoints.append(eps_list)
        self._freg_phi0_max_np = np.array(
            [
                max((ep["phi0"] for ep in self._freg_po_endpoints[fi]), default=0.0)
                for fi in range(self.n_fluid_regions)
            ],
            dtype=np.float64,
        )

        # Compute conservative box-safe explicit stability limit
        if self.is_structured:
            bk_cpu: Any = _StructuredMFBackend(model, np, is_gpu=False, dtype=np.float64)
        else:
            bk_cpu = _SparsePoroBackend(
                model, model.ensure_sparse_operators(), np, is_gpu=False, dtype=np.float64
            )
        omega_0, gamma_0 = bk_cpu.compute_stability_bounds()
        if omega_0 <= 0.0 and gamma_0 <= 0.0:
            raise StabilityBoundError("Poroelastic autograd operator has zero spectral radius")
        self._omega_0 = float(omega_0)
        self._gamma_0 = float(gamma_0)
        speed_boost = math.sqrt(
            max(max_stiffness_scale, max_fluid_bulk_scale, 1.0)
            / max(min(min_density_scale, min_fluid_density_scale, 1.0), 1e-12)
        )
        omega_box = omega_0 * speed_boost
        # Stiffness ALID sponge scales with stiffness_scale; bulk density scales with min(rho_s, rho_f)
        gamma_box = gamma_0 * (
            max(max_damping_scale, max_stiffness_scale, 1.0)
            / max(min(min_density_scale, min_fluid_density_scale, 1.0), 1e-12)
        )
        self.dt_limit = 4.0 / (
            math.sqrt(gamma_box * gamma_box + 4.0 * omega_box * omega_box) + gamma_box
        )
        self.box_bounds = {
            "max_stiffness_scale": max_stiffness_scale,
            "min_density_scale": min_density_scale,
            "max_damping_scale": max_damping_scale,
            "max_fluid_bulk_scale": max_fluid_bulk_scale,
            "min_fluid_density_scale": min_fluid_density_scale,
            "dt_limit": self.dt_limit,
        }

        raw_dt = dt if dt is not None else self.cfg.get("dt")
        if raw_dt is not None:
            if isinstance(raw_dt, (bool, np.bool_)):
                raise ValueError(f"dt must be finite and positive, got {raw_dt!r}")
            req_dt = float(raw_dt)
            if not math.isfinite(req_dt) or req_dt <= 0.0:
                raise ValueError(f"dt must be finite and positive, got {raw_dt!r}")
        else:
            raw_cfl = cfl if cfl is not None else self.cfg.get("CFL")
            if raw_cfl is None:
                cfl_val = 0.7
            else:
                if isinstance(raw_cfl, (bool, np.bool_)):
                    raise ValueError(f"cfl must be finite and positive, got {raw_cfl!r}")
                cfl_val = float(raw_cfl)
                if not math.isfinite(cfl_val) or cfl_val <= 0.0:
                    raise ValueError(f"cfl must be finite and positive, got {raw_cfl!r}")
            req_dt = cfl_val * self.dt_limit
        if req_dt > self.dt_limit * (1.0 + 1e-12):
            raise StabilityBoundError(
                f"Requested dt={req_dt:g} exceeds poroelastic autograd box limit {self.dt_limit:g}"
            )
        layout_any: Any = model.layout
        if n_steps is not None:
            self.dt = float(req_dt)
            self.n_steps = int(n_steps)
            self.sample_every = int(sample_every) if sample_every is not None else 1
        else:
            dt_g, ns_g, str_g = sampled_time_grid(self.cfg, layout_any, req_dt)
            self.dt = float(dt_g)
            self.n_steps = int(ns_g)
            self.sample_every = int(sample_every) if sample_every is not None else int(str_g)
        if self.n_steps < 1 or self.sample_every < 1:
            raise ValueError("n_steps and sample_every must be positive integers")
        self.n_samples = self.n_steps // self.sample_every + 1
        self.times = np.arange(self.n_samples, dtype=np.float64) * (self.sample_every * self.dt)
        self.checkpoint_every = (
            int(checkpoint_every)
            if checkpoint_every is not None
            else max(1, math.isqrt(max(self.n_steps, 1)))
        )
        self._out_shape = (
            (self.n_samples, self.n_sensors)
            if self.observable == "pressure"
            else (self.n_samples, self.n_sensors, self.dim)
        )

        # Default source tables
        s_u, s_p, s_pdir = _build_source_tables(model, self.dt, self.n_steps)
        self._s_u_base = s_u
        self._s_p_base = s_p
        self._s_pdir_base = s_pdir
        self._default_src_table = (
            s_u
            if s_u is not None
            else (
                s_p
                if s_p is not None
                else (s_pdir if s_pdir is not None else np.zeros(self.n_steps + 1))
            )
        )

        # Upload sensor sparse matrices to PyTorch device
        self._S_u_t = (
            _csr_to_torch_coo(model.S_u, self.t_device, self.t_dtype)
            if model.S_u is not None
            else None
        )
        self._S_p_t = (
            _csr_to_torch_coo(model.S_p, self.t_device, self.t_dtype)
            if model.S_p is not None
            else None
        )
        self._S_q_t = (
            _csr_to_torch_coo(model.S_q_pts, self.t_device, self.t_dtype)
            if model.S_q_pts is not None
            else None
        )
        self._sensor_is_poro_any = bool(
            model.sensor_is_poro is not None and np.any(model.sensor_is_poro)
        )
        self._sensor_is_poro_t = (
            torch.as_tensor(model.sensor_is_poro, dtype=torch.bool, device=self.t_device)
            if model.sensor_is_poro is not None
            else None
        )
        self._sensor_phi_base = (
            torch.as_tensor(model.sensor_phi, dtype=self.t_dtype, device=self.t_device)
            if model.sensor_phi is not None
            else None
        )
        if self._sensor_phi_base is not None and self._sensor_is_poro_t is not None:
            sens_freg_list: list[int] = []
            for s_i, rn in enumerate(model.sensor_regions):
                rn_s = str(rn)
                fi_match = self._fluid_reg_idx.get(rn_s, 0)
                if (
                    self.is_structured
                    and len(model.sensor_coords) > s_i
                    and self.n_fluid_regions > 0
                ):
                    y_s = float(model.sensor_coords[s_i][1])
                    best_fi = -1
                    best_dist = float("inf")
                    for fi_c, reg_c in enumerate(self.fluid_regions):
                        if str(reg_c["name"]) != rn_s:
                            continue
                        yb = float(reg_c.get("y_bot", 0.0))
                        yt = float(reg_c.get("y_top", yb + float(reg_c.get("thickness", 0.0))))
                        dist = 0.0 if (yb <= y_s <= yt) else min(abs(y_s - yb), abs(y_s - yt))
                        if dist < best_dist:
                            best_dist = dist
                            best_fi = fi_c
                    if best_fi >= 0:
                        fi_match = best_fi
                sens_freg_list.append(fi_match)
            self._sensor_freg_t: Any | None = torch.as_tensor(
                sens_freg_list, dtype=torch.int64, device=self.t_device
            )
        else:
            self._sensor_freg_t = None

        # Thermal relaxation pole tables (keep float64 on device for cancellation-free CN coeffs)
        self.n_th_groups = len(model.thermal_groups)
        self._th_weights_t64 = [
            torch.as_tensor(
                np.array(g.weights, copy=True), dtype=torch.float64, device=self.t_device
            )
            for g in model.thermal_groups
        ]
        self._th_poles_t64 = [
            torch.as_tensor(np.array(g.poles, copy=True), dtype=torch.float64, device=self.t_device)
            for g in model.thermal_groups
        ]

        # Per-fluid-region baseline Biot/acoustic scalars for differentiable radiation BC admittance
        f_is_po_0 = np.array(
            [bool(r.get("is_poroelastic", False)) for r in self.fluid_regions], dtype=bool
        )
        f_phi0_0 = np.array(
            [
                float(r["phi"]) if r.get("is_poroelastic", False) else 1.0
                for r in self.fluid_regions
            ],
            dtype=np.float64,
        )
        f_alpha0_0 = np.array(
            [
                float(r["alpha"]) if r.get("is_poroelastic", False) else 1.0
                for r in self.fluid_regions
            ],
            dtype=np.float64,
        )
        f_rhof0_0 = np.array(
            [
                float(r["rho_f"]) if r.get("is_poroelastic", False) else float(r["rho"])
                for r in self.fluid_regions
            ],
            dtype=np.float64,
        )
        f_Kf0_0 = np.array(
            [
                float(r["Kf"]) if r.get("is_poroelastic", False) else float(r["K"])
                for r in self.fluid_regions
            ],
            dtype=np.float64,
        )
        f_Kb0_0 = np.array(
            [float(r["Kb"]) if r.get("is_poroelastic", False) else 0.0 for r in self.fluid_regions],
            dtype=np.float64,
        )
        f_invKg0_0 = np.array(
            [
                (1.0 / float(r["K_grain"]))
                if (r.get("is_poroelastic", False) and r.get("K_grain") is not None)
                else 0.0
                for r in self.fluid_regions
            ],
            dtype=np.float64,
        )
        f_invM0_0 = np.array(
            [
                (1.0 / float(r["M"])) if r.get("is_poroelastic", False) else (1.0 / float(r["K"]))
                for r in self.fluid_regions
            ],
            dtype=np.float64,
        )
        f_m0_0 = np.array(
            [
                float(r["m_biot"]) if r.get("is_poroelastic", False) else float(r["rho"])
                for r in self.fluid_regions
            ],
            dtype=np.float64,
        )
        self._rad_f_is_po = torch.as_tensor(f_is_po_0, dtype=torch.bool, device=self.t_device)
        self._rad_f_phi0 = torch.as_tensor(f_phi0_0, dtype=self.t_dtype, device=self.t_device)
        self._rad_f_alpha0 = torch.as_tensor(f_alpha0_0, dtype=self.t_dtype, device=self.t_device)
        self._rad_f_rhof0 = torch.as_tensor(f_rhof0_0, dtype=self.t_dtype, device=self.t_device)
        self._rad_f_Kf0 = torch.as_tensor(f_Kf0_0, dtype=self.t_dtype, device=self.t_device)
        self._rad_f_Kb0 = torch.as_tensor(f_Kb0_0, dtype=self.t_dtype, device=self.t_device)
        self._rad_f_invKg0 = torch.as_tensor(f_invKg0_0, dtype=self.t_dtype, device=self.t_device)
        self._rad_f_invM0 = torch.as_tensor(f_invM0_0, dtype=self.t_dtype, device=self.t_device)
        self._rad_f_m0 = torch.as_tensor(f_m0_0, dtype=self.t_dtype, device=self.t_device)
        self._rad_freg_to_sreg_safe = torch.as_tensor(
            [max(i, 0) for i in self._freg_to_sreg], dtype=torch.int64, device=self.t_device
        )

        if self.is_structured:
            self._init_structured()
        else:
            self._init_unstructured()

    def _match_thermal_group(
        self,
        inv_omega_t: float,
        n_tpoles: int,
        gamma_r: float,
        f_band: Any,
        *,
        quantize: bool = False,
    ) -> int:
        """Return 0-based index into ``model.thermal_groups`` matching a thermal pole fit, else -1."""
        if (
            not math.isfinite(inv_omega_t)
            or inv_omega_t <= 0.0
            or n_tpoles <= 0
            or self.n_th_groups == 0
        ):
            return -1
        f_c = float(self.cfg["f_center"])
        raw_mf = self.cfg.get("max_frequency")
        max_f = float(raw_mf) if raw_mf is not None else 3.0 * f_c
        if f_band is not None:
            f_lo, f_hi = float(f_band[0]), float(f_band[1])
        else:
            f_lo = max(0.1 * f_c, 1.0)
            f_hi = max(1.5 * max_f, 4.0 * f_c)
        omega_t = 1.0 / inv_omega_t
        q_bin = round(math.log10(omega_t) * 100.0)
        w_rep = 10.0 ** (q_bin / 100.0)
        candidates = (w_rep, omega_t) if quantize else (omega_t, w_rep)
        for w_try in candidates:
            fit = fit_jca_thermal_poles(w_try, f_lo, f_hi, n_poles=n_tpoles, gamma=gamma_r)
            if len(fit.poles) == 0:
                continue
            for g_i, grp in enumerate(self.model.thermal_groups):
                if (
                    len(grp.poles) == len(fit.poles)
                    and np.allclose(grp.poles, fit.poles, rtol=1e-9, atol=1e-12)
                    and np.allclose(grp.weights, fit.weights, rtol=1e-9, atol=1e-12)
                ):
                    return g_i
        return -1

    def _rad_scale_by_freg(
        self,
        s_fbulk: Any,
        s_fdens: Any,
        s_phi: Any,
        s_alpha: Any,
        s_kgrain: Any,
        s_Kb_reg: Any | None,
    ) -> Any:
        """Differentiable per-fluid-region radiation admittance multiplier matching ``model.py``."""
        torch = _import_torch()
        if self.n_fluid_regions == 0:
            return torch.zeros((0,), dtype=self.t_dtype, device=self.t_device)
        tiny = float(torch.finfo(self.t_dtype).tiny)
        ac_scale = 1.0 / torch.sqrt(torch.clamp(s_fdens * s_fbulk, min=tiny))
        phi_r = self._rad_f_phi0 * s_phi
        kf_r = self._rad_f_Kf0 * s_fbulk
        inv_kg_r = self._rad_f_invKg0 / s_kgrain
        if s_Kb_reg is not None and self.n_solid_regions > 0:
            kb_r = torch.where(
                self._rad_f_is_po, s_Kb_reg[self._rad_freg_to_sreg_safe], self._rad_f_Kb0
            )
        else:
            kb_r = self._rad_f_Kb0
        inv_M_r = (1.0 - phi_r - kb_r * inv_kg_r) * inv_kg_r + phi_r / torch.clamp(kf_r, min=tiny)
        m_r = (
            (self._rad_f_alpha0 * s_alpha)
            * (self._rad_f_rhof0 * s_fdens)
            / torch.clamp(phi_r, min=tiny)
        )
        base_ratio = torch.clamp(
            self._rad_f_invM0 / torch.clamp(self._rad_f_m0, min=tiny), min=tiny
        )
        po_ratio = torch.clamp(inv_M_r / torch.clamp(m_r, min=tiny), min=tiny)
        po_scale = torch.sqrt(po_ratio / base_ratio)
        return torch.where(self._rad_f_is_po, po_scale, ac_scale)

    # ------------------------------------------------------------------
    # Structured initialization
    # ------------------------------------------------------------------
    def _init_structured(self) -> None:
        torch = _import_torch()
        assert self.model.mf_data is not None
        mf = self.model.mf_data
        dev, dt = self.t_device, self.t_dtype
        self.mf = mf
        self.p1 = mf.degree + 1
        self.n_s_rows = len(mf.s_row_node_base)
        self.n_p_rows = len(mf.p_row_node_base)
        self.D1 = torch.as_tensor(np.array(mf.gll_D1, copy=True), dtype=dt, device=dev)
        self.D1_T = self.D1.transpose(0, 1).contiguous()
        self.gw = torch.as_tensor(np.array(mf.gll_weights, copy=True), dtype=dt, device=dev)
        self.inv_hx = 1.0 / float(mf.hx)
        self.inv_hz = (1.0 / float(mf.hz)) if self.dim == 3 else 0.0

        ny_list = self.model.layout.ny_per_region
        hy_list = self.model.layout.h_y_per_region
        all_regs = list(self.model.summary["all_regions"])
        s_row_reg: list[int] = []
        p_row_reg: list[int] = []
        sr_cur = 0
        fr_cur = 0
        for reg, ny_r in zip(all_regs, ny_list, strict=True):
            if not reg.get("is_acoustic", False):
                s_row_reg.extend([sr_cur] * int(ny_r))
                sr_cur += 1
            if reg.get("is_acoustic", False) or reg.get("is_poroelastic", False):
                p_row_reg.extend([fr_cur] * int(ny_r))
                fr_cur += 1
        self._s_row_sreg = torch.as_tensor(s_row_reg, dtype=torch.int64, device=dev)
        self._p_row_freg = torch.as_tensor(p_row_reg, dtype=torch.int64, device=dev)
        s_row_freg = [self._sreg_to_freg[i] for i in s_row_reg]
        p_row_sreg = [self._freg_to_sreg[i] for i in p_row_reg]
        self._s_row_freg = torch.as_tensor(s_row_freg, dtype=torch.int64, device=dev)
        self._p_row_sreg = torch.as_tensor(p_row_sreg, dtype=torch.int64, device=dev)

        gll_nodes = mf.gll_nodes
        s_phi = np.zeros((self.n_s_rows, self.p1), dtype=np.float64)
        s_rho_s = np.zeros((self.n_s_rows, self.p1), dtype=np.float64)
        s_rho_f = np.zeros((self.n_s_rows, self.p1), dtype=np.float64)
        s_Kb = np.zeros((self.n_s_rows, self.p1), dtype=np.float64)
        s_lam = np.zeros((self.n_s_rows, self.p1), dtype=np.float64)
        s_mu = np.zeros((self.n_s_rows, self.p1), dtype=np.float64)
        s_inv_Kg = np.zeros((self.n_s_rows, self.p1), dtype=np.float64)
        s_is_po = np.zeros(self.n_s_rows, dtype=bool)
        s_aniso_bw = np.zeros(self.n_s_rows, dtype=bool)

        p_phi = np.ones((self.n_p_rows, self.p1), dtype=np.float64)
        p_alpha = np.ones((self.n_p_rows, self.p1), dtype=np.float64)
        p_alpha_vec = np.ones((self.n_p_rows, self.p1, self.dim), dtype=np.float64)
        p_Kf = np.zeros((self.n_p_rows, self.p1), dtype=np.float64)
        p_Kb = np.zeros((self.n_p_rows, self.p1), dtype=np.float64)
        p_inv_Kg = np.zeros((self.n_p_rows, self.p1), dtype=np.float64)
        p_rho_f0 = np.zeros((self.n_p_rows, self.p1), dtype=np.float64)
        p_aniso_bw = np.zeros(self.n_p_rows, dtype=bool)

        sc_r = 0
        pc_r = 0
        for reg, ny_r, hy_r in zip(all_regs, ny_list, hy_list, strict=True):
            is_fl = bool(reg.get("is_acoustic", False))
            is_po = bool(reg.get("is_poroelastic", False))
            if is_po:
                if reg.get("is_graded", False):
                    g_sp = reg["graded_spec"]
                    c_top = float(g_sp["coord_top"])
                    span = max(c_top - float(g_sp["coord_bot"]), 1e-30)
                    y_q = (
                        float(reg["y_bot"])
                        + np.arange(int(ny_r), dtype=np.float64)[:, None] * float(hy_r)
                        + float(hy_r) * gll_nodes[None, :]
                    )
                    for iy in range(int(ny_r)):
                        s_is_po[sc_r] = True
                        for a in range(self.p1):
                            s_val = float(np.clip((c_top - y_q[iy, a]) / span, 0.0, 1.0))
                            ev_pt = eval_graded_poro_at_s(reg, s_val)
                            kg = ev_pt.get("K_grain")
                            inv_kg = (1.0 / float(kg)) if kg is not None else 0.0
                            s_phi[sc_r, a] = float(ev_pt["phi"])
                            s_rho_s[sc_r, a] = float(ev_pt["rho_s"])
                            s_rho_f[sc_r, a] = float(ev_pt["rho_f"])
                            s_Kb[sc_r, a] = float(ev_pt["Kb"])
                            s_mu[sc_r, a] = float(ev_pt["Ns"])
                            s_lam[sc_r, a] = float(ev_pt["Kb"]) - (2.0 / 3.0) * float(ev_pt["Ns"])
                            s_inv_Kg[sc_r, a] = inv_kg
                            p_phi[pc_r, a] = float(ev_pt["phi"])
                            p_alpha[pc_r, a] = float(ev_pt["alpha"])
                            p_alpha_vec[pc_r, a] = float(ev_pt["alpha"])
                            p_Kf[pc_r, a] = float(ev_pt["Kf"])
                            p_Kb[pc_r, a] = float(ev_pt["Kb"])
                            p_inv_Kg[pc_r, a] = inv_kg
                            p_rho_f0[pc_r, a] = float(ev_pt["rho_f"])
                        sc_r += 1
                        pc_r += 1
                else:
                    kg = reg.get("K_grain")
                    inv_kg = (1.0 / float(kg)) if kg is not None else 0.0
                    abw = bool(reg.get("has_aniso_alpha_B", False))
                    avec = np.asarray(
                        reg.get("alpha_vec", np.full(self.dim, float(reg["alpha"]))),
                        dtype=np.float64,
                    )
                    for _ in range(int(ny_r)):
                        s_is_po[sc_r] = True
                        s_aniso_bw[sc_r] = abw
                        s_phi[sc_r] = float(reg["phi"])
                        s_rho_s[sc_r] = float(reg["rho_s"])
                        s_rho_f[sc_r] = float(reg["rho_f"])
                        s_Kb[sc_r] = float(reg["Kb"])
                        s_mu[sc_r] = float(reg["Ns"])
                        s_lam[sc_r] = float(reg["Kb"]) - (2.0 / 3.0) * float(reg["Ns"])
                        s_inv_Kg[sc_r] = inv_kg
                        p_aniso_bw[pc_r] = abw
                        p_phi[pc_r] = float(reg["phi"])
                        p_alpha[pc_r] = float(reg["alpha"])
                        p_alpha_vec[pc_r] = avec[None, :]
                        p_Kf[pc_r] = float(reg["Kf"])
                        p_Kb[pc_r] = float(reg["Kb"])
                        p_inv_Kg[pc_r] = inv_kg
                        p_rho_f0[pc_r] = float(reg["rho_f"])
                        sc_r += 1
                        pc_r += 1
            elif is_fl:
                for _ in range(int(ny_r)):
                    p_Kf[pc_r] = float(reg["K"])
                    p_rho_f0[pc_r] = float(reg["rho"])
                    pc_r += 1
            else:
                for _ in range(int(ny_r)):
                    s_rho_s[sc_r] = float(reg["rho"])
                    if "lmbda" in reg and "mu" in reg:
                        s_lam[sc_r] = float(reg["lmbda"])
                        s_mu[sc_r] = float(reg["mu"])
                    sc_r += 1

        self._normal_voigt_mask = torch.as_tensor(
            [1.0, 1.0, 0.0] if self.dim == 2 else [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            dtype=dt,
            device=dev,
        )
        self._s_phi0 = torch.as_tensor(s_phi, dtype=dt, device=dev)
        self._s_rho_s0 = torch.as_tensor(s_rho_s, dtype=dt, device=dev)
        self._s_rho_f0 = torch.as_tensor(s_rho_f, dtype=dt, device=dev)
        self._s_Kb0 = torch.as_tensor(s_Kb, dtype=dt, device=dev)
        self._s_lam0 = torch.as_tensor(s_lam, dtype=dt, device=dev)
        self._s_mu0 = torch.as_tensor(s_mu, dtype=dt, device=dev)
        self._s_inv_Kg0 = torch.as_tensor(s_inv_Kg, dtype=dt, device=dev)
        self._s_is_po = torch.as_tensor(s_is_po, dtype=torch.bool, device=dev)
        self._s_aniso_bw = torch.as_tensor(s_aniso_bw, dtype=torch.bool, device=dev)

        self._p_phi0 = torch.as_tensor(p_phi, dtype=dt, device=dev)
        self._p_alpha0 = torch.as_tensor(p_alpha, dtype=dt, device=dev)
        self._p_alpha_vec0 = torch.as_tensor(p_alpha_vec, dtype=dt, device=dev)
        self._p_Kf0 = torch.as_tensor(p_Kf, dtype=dt, device=dev)
        self._p_Kb0 = torch.as_tensor(p_Kb, dtype=dt, device=dev)
        self._p_inv_Kg0 = torch.as_tensor(p_inv_Kg, dtype=dt, device=dev)
        self._p_rho_f0 = torch.as_tensor(p_rho_f0, dtype=dt, device=dev)
        self._p_is_po = torch.as_tensor(mf.p_row_is_poro, dtype=torch.bool, device=dev)
        self._p_aniso_bw = torch.as_tensor(p_aniso_bw, dtype=torch.bool, device=dev)

        bk = _StructuredMFBackend(self.model, np, is_gpu=False, dtype=np.float64)
        self._s_inv_hy = torch.as_tensor(bk._s_inv_hy, dtype=dt, device=dev)
        self._p_inv_hy = torch.as_tensor(bk._p_inv_hy, dtype=dt, device=dev)
        self._s_vol = torch.as_tensor(bk._s_vol, dtype=dt, device=dev)
        self._p_vol = torch.as_tensor(bk._p_vol, dtype=dt, device=dev)
        self._s_gsp = torch.as_tensor(bk._s_gsp, dtype=dt, device=dev)
        self._p_gsp = torch.as_tensor(bk._p_gsp, dtype=dt, device=dev)
        self._s_C0 = torch.as_tensor(mf.s_row_C, dtype=dt, device=dev)
        self._s_Cv0 = (
            torch.as_tensor(mf.s_row_Cv, dtype=dt, device=dev) if mf.s_row_Cv is not None else None
        )
        self._p_b0 = torch.as_tensor(mf.p_row_b, dtype=dt, device=dev)
        self._p_inv_M0 = torch.as_tensor(mf.p_row_inv_M, dtype=dt, device=dev)
        self._p_m0 = torch.as_tensor(mf.p_row_m, dtype=dt, device=dev)
        self._p_rho_f_row0 = torch.as_tensor(mf.p_row_rho_f, dtype=dt, device=dev)
        self._s_rho_row0 = torch.as_tensor(mf.s_row_rho, dtype=dt, device=dev)
        self._s_alphaB_row0 = torch.as_tensor(mf.s_row_alpha_B, dtype=dt, device=dev)
        self._p_alphaB_row0 = torch.as_tensor(mf.p_row_alpha_B, dtype=dt, device=dev)

        self.has_aniso_pores = bool(
            self.model.has_anisotropic_pores
            and mf.p_row_m_vec is not None
            and mf.p_row_b_vec is not None
            and mf.p_row_jkd_idx_vec is not None
            and mf.p_row_pore_R is not None
        )
        self._p_m_vec0 = (
            torch.as_tensor(mf.p_row_m_vec, dtype=dt, device=dev)
            if self.has_aniso_pores and mf.p_row_m_vec is not None
            else None
        )
        self._p_b_vec0 = (
            torch.as_tensor(mf.p_row_b_vec, dtype=dt, device=dev)
            if self.has_aniso_pores and mf.p_row_b_vec is not None
            else None
        )
        self._p_jkd_idx_vec = (
            torch.as_tensor(mf.p_row_jkd_idx_vec, dtype=torch.int64, device=dev)
            if self.has_aniso_pores and mf.p_row_jkd_idx_vec is not None
            else None
        )
        self._p_pore_R = (
            torch.as_tensor(mf.p_row_pore_R, dtype=dt, device=dev)
            if self.has_aniso_pores and mf.p_row_pore_R is not None
            else None
        )
        self.has_aniso_ab = bool(self.model.has_aniso_alpha_B)
        # Map each p_row -> s_row for matching anisotropic C on poro rows
        p_to_s_row = np.full(self.n_p_rows, -1, dtype=np.int64)
        s_base_to_row = {int(mf.s_row_node_base[ir]): ir for ir in range(self.n_s_rows)}
        for ip in range(self.n_p_rows):
            sb = int(mf.p_row_s_node_base[ip])
            if sb >= 0 and sb in s_base_to_row:
                p_to_s_row[ip] = s_base_to_row[sb]
        self._p_to_s_row = torch.as_tensor(p_to_s_row, dtype=torch.int64, device=dev)

        self._s_flat_idx = torch.as_tensor(bk._s_flat_idx, dtype=torch.int64, device=dev)
        self._p_flat_idx = torch.as_tensor(bk._p_flat_idx, dtype=torch.int64, device=dev)
        self._ps_flat_idx = torch.as_tensor(bk._ps_flat_idx, dtype=torch.int64, device=dev)
        self._sp_flat_idx = torch.as_tensor(bk._sp_flat_idx, dtype=torch.int64, device=dev)
        self._poro_pt_idx = torch.as_tensor(bk._poro_pt_idx, dtype=torch.int64, device=dev)
        self._poro_s_target = torch.as_tensor(bk._poro_s_target, dtype=torch.int64, device=dev)

        # Thermal relaxation per-(group, fluid_region) lumped mass weights for differentiable scaling
        # Mask strictly by each region's matched thermal group (th_idx == g_i + 1) to prevent cross-group leakage.
        self._s_th_by_gf: list[list[tuple[int, Any]]] = [[] for _ in range(self.n_th_groups)]
        if self.n_th_groups > 0 and mf.M_p_th_by_grp is not None:
            freg_th_grp: dict[int, int] = {}
            for fi, reg in enumerate(self.fluid_regions):
                if reg.get("is_gas_jca", False):
                    g_match = self._match_thermal_group(
                        float(reg.get("inv_omega_t", 0.0)),
                        int(reg.get("jkd_thermal_poles", 0)),
                        float(reg.get("gamma") or 1.4),
                        reg.get("jkd_f_band"),
                        quantize=bool(reg.get("is_graded", False)),
                    )
                    if g_match >= 0:
                        freg_th_grp[fi] = g_match
            tiny_th = float(torch.finfo(dt).tiny)
            for g_i in range(self.n_th_groups):
                m_g_full = torch.as_tensor(mf.M_p_th_by_grp[g_i], dtype=dt, device=dev)
                grp_fregs = [fi for fi, gm in freg_th_grp.items() if gm == g_i]
                if not grp_fregs:
                    grp_fregs = [
                        fi for fi, r in enumerate(self.fluid_regions) if r.get("is_gas_jca", False)
                    ]
                if len(grp_fregs) == 1:
                    self._s_th_by_gf[g_i].append((grp_fregs[0], m_g_full))
                elif len(grp_fregs) > 1:
                    w_tot = torch.zeros_like(m_g_full)
                    per_r: list[tuple[int, Any]] = []
                    for fi in grp_fregs:
                        reg = self.fluid_regions[fi]
                        mask_r = (self._p_row_freg == fi).to(dt)[:, None]
                        cth_r = mask_r * float(reg.get("c_th", 0.0))
                        m_r = self._scatter_p_scalar(self._p_vol * self._expand_y(cth_r))
                        per_r.append((fi, m_r))
                        w_tot = w_tot + m_r
                    scale_fix = torch.where(
                        w_tot > 0.0,
                        m_g_full / torch.clamp(w_tot, min=tiny_th),
                        torch.zeros_like(m_g_full),
                    )
                    for fi, m_r in per_r:
                        self._s_th_by_gf[g_i].append((fi, m_r * scale_fix))

        self._free_s_2d = torch.as_tensor(
            mf.free_s_grid.reshape(self.model.n_solid_nodes, self.dim), dtype=dt, device=dev
        )
        self._free_p_1d = torch.as_tensor(mf.free_p_grid.ravel(), dtype=dt, device=dev)
        self._w_area_flat = torch.as_tensor(bk._w_area.ravel(), dtype=dt, device=dev)
        D_p_diag_s = mf.D_p_diag_grid.ravel()
        D_p_sp_base_s = bk._scatter_p_scalar(
            mf.alpha_sp * bk._p_gsp * bk._p_vol * bk._expand_p_y(mf.p_row_inv_M)
        )
        D_p_rad_tot_h = np.maximum(D_p_diag_s - D_p_sp_base_s, 0.0)
        D_p_rad_tot_h = np.where(D_p_rad_tot_h > 1e-12 * np.abs(D_p_diag_s), D_p_rad_tot_h, 0.0)
        # Partition radiation damping across fluid/poro regions for differentiable admittance scaling
        n_p_s = self.model.n_pressure_nodes
        self._s_has_rad = bool(np.any(D_p_rad_tot_h > 0.0))
        rad_by_freg_h = np.zeros((self.n_fluid_regions, n_p_s), dtype=np.float64)
        if self._s_has_rad and self.n_fluid_regions > 0:
            raw_rad = np.zeros((self.n_fluid_regions, n_p_s), dtype=np.float64)
            assert isinstance(self.model.layout, MeshLayout)
            bc_spec = resolve_structured_boundaries(self.cfg, self.model.summary, self.model.layout)
            pb = dict(self.cfg.get("pore_boundaries") or {})
            ab = dict(bc_spec.fluid_boundaries or {})
            p_grid_sh = (mf.Ny_f, mf.Nz, mf.Nx) if self.dim == 3 else (mf.Ny_f, mf.Nx)
            w_xz_h = np.asarray(bk._w_area, dtype=np.float64)
            wx_1d = np.zeros(mf.Nx, dtype=np.float64)
            for ix in range(mf.nx):
                for a in range(self.p1):
                    gid = (ix * mf.degree + a) % mf.Nx if mf.periodic_x else (ix * mf.degree + a)
                    wx_1d[gid] += float(mf.hx) * float(mf.gll_weights[a])
            wz_1d = np.zeros(mf.Nz, dtype=np.float64)
            if self.dim == 3:
                for iz in range(mf.nz):
                    for a in range(self.p1):
                        gid = (
                            (iz * mf.degree + a) % mf.Nz if mf.periodic_z else (iz * mf.degree + a)
                        )
                        wz_1d[gid] += float(mf.hz) * float(mf.gll_weights[a])

            def _fbc(reg_m: dict[str, Any], face: str) -> str:
                if reg_m.get("is_poroelastic", False):
                    val = str(pb.get(face, "sealed")).strip().lower()
                    return (
                        "pressure_release"
                        if val == "open"
                        else ("rigid" if val == "sealed" else val)
                    )
                return str(ab.get(face, "rigid")).strip().lower()

            # Reconstruct exact pressure row ranges per fluid/poro layer from p_row_node_base
            axis_normals = tuple(np.eye(self.dim, dtype=np.float64))
            row_cursor = 0
            fi_rad = 0
            for idx_reg, (reg, ny_r, hy_r) in enumerate(
                zip(all_regs, ny_list, hy_list, strict=True)
            ):
                if not (reg.get("is_acoustic", False) or reg.get("is_poroelastic", False)):
                    continue
                fi = fi_rad
                fi_rad += 1
                pr0 = int(mf.p_row_node_base[row_cursor])
                pr1 = int(mf.p_row_node_base[row_cursor + int(ny_r) - 1]) + mf.degree
                row_cursor += int(ny_r)
                n_y_reg = pr1 - pr0 + 1
                if (
                    reg.get("is_poroelastic", False)
                    and reg.get("is_graded", False)
                    and self.model.y_fluid is not None
                ):
                    c_lat = np.zeros((n_y_reg, self.dim), dtype=np.float64)
                    c_lat[:, 1] = self.model.y_fluid[pr0 : pr1 + 1]
                    ev_lat = eval_poro_params_at_coords(reg, c_lat)
                    inv_Z_y = np.asarray(
                        1.0 / np.sqrt(ev_lat["m_biot"] * ev_lat["M"]), dtype=np.float64
                    )
                    inv_Z_x = inv_Z_y
                    inv_Z_z = inv_Z_y
                else:
                    inv_Z_y = np.full(
                        n_y_reg, _poro_rad_admittance(reg, axis_normals[1]), dtype=np.float64
                    )
                    inv_Z_x = (
                        np.full(
                            n_y_reg, _poro_rad_admittance(reg, axis_normals[0]), dtype=np.float64
                        )
                        if reg.get("has_anisotropic_pores", False)
                        else inv_Z_y
                    )
                    inv_Z_z = (
                        np.full(
                            n_y_reg, _poro_rad_admittance(reg, axis_normals[2]), dtype=np.float64
                        )
                        if (self.dim == 3 and reg.get("has_anisotropic_pores", False))
                        else inv_Z_y
                    )
                rg = raw_rad[fi].reshape(p_grid_sh)
                if idx_reg == 0 and _fbc(reg, "bottom") == "radiation":
                    rg[pr0] += float(inv_Z_y[0]) * w_xz_h
                if idx_reg == len(all_regs) - 1 and _fbc(reg, "top") == "radiation":
                    rg[pr1] += float(inv_Z_y[-1]) * w_xz_h
                wy_reg = np.zeros(n_y_reg, dtype=np.float64)
                for iy in range(int(ny_r)):
                    for a in range(self.p1):
                        wy_reg[iy * mf.degree + a] += float(hy_r) * float(mf.gll_weights[a])
                lat_faces: tuple[tuple[str, Any, Any], ...] = (
                    ("left", 0, slice(None)),
                    ("right", -1, slice(None)),
                ) + (
                    (("back", slice(None), 0), ("front", slice(None), -1)) if self.dim == 3 else ()
                )
                for face, sl_x, sl_z in lat_faces:
                    if _fbc(reg, face) == "radiation":
                        if self.dim == 3:
                            if face in ("left", "right"):
                                rg[pr0 : pr1 + 1, :, sl_x] += (inv_Z_x * wy_reg)[:, None] * wz_1d[
                                    None, :
                                ]
                            else:
                                rg[pr0 : pr1 + 1, sl_z, :] += (inv_Z_z * wy_reg)[:, None] * wx_1d[
                                    None, :
                                ]
                        else:
                            rg[pr0 : pr1 + 1, sl_x] += inv_Z_x * wy_reg
            raw_sum = np.sum(raw_rad, axis=0)
            s_fix = np.where(
                raw_sum > 0.0, D_p_rad_tot_h / np.where(raw_sum > 0.0, raw_sum, 1.0), 0.0
            )
            rad_by_freg_h = raw_rad * s_fix[None, :]
            # Fallback if any nonzero node wasn't captured by face reconstruction
            rem = D_p_rad_tot_h - np.sum(rad_by_freg_h, axis=0)
            if np.any(rem > 0.0):
                rad_by_freg_h[0] += np.maximum(rem, 0.0)
        self._s_D_p_rad_by_freg = torch.as_tensor(rad_by_freg_h, dtype=dt, device=dev)
        self._D_p_rad_extra = torch.as_tensor(D_p_rad_tot_h, dtype=dt, device=dev)

        self.max_poles = bk.max_poles
        self._jkd_w_tab64 = torch.as_tensor(bk._jkd_w_tab64, dtype=torch.float64, device=dev)
        self._jkd_th_tab64 = torch.as_tensor(bk._jkd_th_tab64, dtype=torch.float64, device=dev)
        self._p_jkd_idx = torch.as_tensor(mf.p_row_jkd_idx, dtype=torch.int64, device=dev)

        self._F_u = (
            torch.as_tensor(
                self.model.F_u_vec.reshape(self.model.n_solid_nodes, self.dim), dtype=dt, device=dev
            )
            if self.model.F_u_vec is not None
            else None
        )
        self._F_p = (
            torch.as_tensor(self.model.F_p_vec, dtype=dt, device=dev)
            if self.model.F_p_vec is not None
            else None
        )
        self._pdir_idx = (
            torch.as_tensor(self.model.pres_dir_idx, dtype=torch.int64, device=dev)
            if self.model.pres_dir_idx is not None and len(self.model.pres_dir_idx) > 0
            else None
        )
        self._pdir_vals = (
            torch.as_tensor(self.model.pres_dir_vals, dtype=dt, device=dev)
            if self._pdir_idx is not None and self.model.pres_dir_vals is not None
            else None
        )
        if self._pdir_idx is not None and self._pdir_vals is not None:
            pdir_u = torch.zeros((self.model.n_pressure_nodes,), dtype=dt, device=dev)
            pdir_u[self._pdir_idx] = self._pdir_vals
            self._s_pdir_unit_t: Any | None = pdir_u
        else:
            self._s_pdir_unit_t = None
        self._cell_shape_s = bk._cell_shape_s()
        self._cell_shape_p = bk._cell_shape_p()
        self.q_shape = bk.q_shape

    # ------------------------------------------------------------------
    # Unstructured per-region initialization
    # ------------------------------------------------------------------
    def _init_unstructured(self) -> None:
        torch = _import_torch()
        dev, dt = self.t_device, self.t_dtype
        ops = self.model.ensure_sparse_operators()
        self._ops = ops
        dim = self.dim
        N_u = self.model.n_solid_all_dofs
        N_p = self.model.n_fluid_all_dofs

        self._G_p_t = tuple(_csr_to_torch_coo(g, dev, dt) for g in ops.G_p)
        self._G_p_T_t = tuple(_csr_to_torch_coo(g.T.tocsr(), dev, dt) for g in ops.G_p)
        self._free_s_u = torch.as_tensor(self.model.free_s_mask, dtype=dt, device=dev)
        self._free_p_u = torch.as_tensor(self.model.free_p_mask, dtype=dt, device=dev)
        self._q_vol = torch.as_tensor(ops.q_vol, dtype=dt, device=dev)
        self._q_rho_f0 = torch.as_tensor(ops.q_rho_f, dtype=dt, device=dev)
        self._q_m0 = torch.as_tensor(ops.q_m, dtype=dt, device=dev)
        self._q_b0 = torch.as_tensor(ops.q_b, dtype=dt, device=dev)
        self._q_alpha_sp = torch.as_tensor(ops.q_alpha_sp, dtype=dt, device=dev)
        self._q_jkd_idx = torch.as_tensor(ops.q_jkd_idx, dtype=torch.int64, device=dev)
        poro_mask = ops.q_s_node >= 0
        self._u_poro_pt = torch.as_tensor(np.flatnonzero(poro_mask), dtype=torch.int64, device=dev)
        self._u_poro_sn = torch.as_tensor(ops.q_s_node[poro_mask], dtype=torch.int64, device=dev)

        self.has_aniso_pores = bool(
            self.model.has_anisotropic_pores
            and ops.q_m_vec is not None
            and ops.q_b_vec is not None
            and ops.q_jkd_idx_vec is not None
            and ops.q_pore_R is not None
        )
        self._q_m_vec0 = (
            torch.as_tensor(ops.q_m_vec, dtype=dt, device=dev)
            if self.has_aniso_pores and ops.q_m_vec is not None
            else None
        )
        self._q_b_vec0 = (
            torch.as_tensor(ops.q_b_vec, dtype=dt, device=dev)
            if self.has_aniso_pores and ops.q_b_vec is not None
            else None
        )
        self._q_jkd_idx_vec = (
            torch.as_tensor(ops.q_jkd_idx_vec, dtype=torch.int64, device=dev)
            if self.has_aniso_pores and ops.q_jkd_idx_vec is not None
            else None
        )
        self._q_pore_R = (
            torch.as_tensor(ops.q_pore_R, dtype=dt, device=dev)
            if self.has_aniso_pores and ops.q_pore_R is not None
            else None
        )
        self.has_aniso_ab = bool(self.model.has_aniso_alpha_B)

        self.max_poles = max((len(g.poles) for g in self.model.jkd_groups), default=0)
        n_grp = len(self.model.jkd_groups) + 1
        w_tab = np.zeros((n_grp, self.max_poles), dtype=np.float64)
        th_tab = np.zeros((n_grp, self.max_poles), dtype=np.float64)
        for gi, grp in enumerate(self.model.jkd_groups, start=1):
            L = len(grp.poles)
            w_tab[gi, :L] = grp.weights
            th_tab[gi, :L] = grp.poles
        self._jkd_w_tab64 = torch.as_tensor(w_tab, dtype=torch.float64, device=dev)
        self._jkd_th_tab64 = torch.as_tensor(th_tab, dtype=torch.float64, device=dev)

        # Partition imperfect membrane pairs into disjoint 2x2 pairs and multi-pair components
        self._imp_pair_ia: Any | None = None
        self._imp_pair_ib: Any | None = None
        self._imp_pair_wk: Any | None = None
        self._imp_comp_groups: list[tuple[Any, Any]] = []
        if len(ops.imp_idx_a) > 0:
            edge_map: dict[tuple[int, int], float] = {}
            for a_raw, b_raw, w_raw in zip(
                ops.imp_idx_a, ops.imp_idx_b, ops.imp_w_kappa, strict=True
            ):
                a_i, b_i, w_f = int(a_raw), int(b_raw), float(w_raw)
                if a_i == b_i or w_f <= 0.0:
                    continue
                key = (a_i, b_i) if a_i < b_i else (b_i, a_i)
                edge_map[key] = edge_map.get(key, 0.0) + w_f
            adj_imp: dict[int, list[tuple[int, float]]] = {}
            for (a_i, b_i), w_f in edge_map.items():
                adj_imp.setdefault(a_i, []).append((b_i, w_f))
                adj_imp.setdefault(b_i, []).append((a_i, w_f))
            pair_a_l: list[int] = []
            pair_b_l: list[int] = []
            pair_w_l: list[float] = []
            vis_imp: set[int] = set()
            comps_sz: dict[int, list[list[int]]] = {}
            for nd_i in sorted(adj_imp):
                if nd_i in vis_imp:
                    continue
                comp: list[int] = []
                stk = [nd_i]
                vis_imp.add(nd_i)
                while stk:
                    cur = stk.pop()
                    comp.append(cur)
                    for nb, _ in adj_imp[cur]:
                        if nb not in vis_imp:
                            vis_imp.add(nb)
                            stk.append(nb)
                if len(comp) == 2:
                    u0, u1 = (comp[0], comp[1]) if comp[0] < comp[1] else (comp[1], comp[0])
                    pair_a_l.append(u0)
                    pair_b_l.append(u1)
                    pair_w_l.append(edge_map[(u0, u1)])
                elif len(comp) >= 3:
                    comp.sort()
                    comps_sz.setdefault(len(comp), []).append(comp)
            if pair_a_l:
                self._imp_pair_ia = torch.as_tensor(pair_a_l, dtype=torch.int64, device=dev)
                self._imp_pair_ib = torch.as_tensor(pair_b_l, dtype=torch.int64, device=dev)
                self._imp_pair_wk = torch.as_tensor(pair_w_l, dtype=dt, device=dev)
            for m_sz, clist in sorted(comps_sz.items()):
                n_c = len(clist)
                nodes_m = np.asarray(clist, dtype=np.int64)
                L_m = np.zeros((n_c, m_sz, m_sz), dtype=np.float64)
                for ci, nodes in enumerate(clist):
                    loc = {nid: idx for idx, nid in enumerate(nodes)}
                    for u_n in nodes:
                        lu = loc[u_n]
                        for v_n, w_f in adj_imp[u_n]:
                            if u_n < v_n:
                                lv = loc[v_n]
                                L_m[ci, lu, lu] += w_f
                                L_m[ci, lv, lv] += w_f
                                L_m[ci, lu, lv] -= w_f
                                L_m[ci, lv, lu] -= w_f
                self._imp_comp_groups.append(
                    (
                        torch.as_tensor(nodes_m, dtype=torch.int64, device=dev),
                        torch.as_tensor(L_m, dtype=dt, device=dev),
                    )
                )

        self._F_u = (
            torch.as_tensor(self.model.F_u_vec, dtype=dt, device=dev)
            if self.model.F_u_vec is not None
            else None
        )
        self._F_p = (
            torch.as_tensor(self.model.F_p_vec, dtype=dt, device=dev)
            if self.model.F_p_vec is not None
            else None
        )
        self._pdir_idx = (
            torch.as_tensor(self.model.pres_dir_idx, dtype=torch.int64, device=dev)
            if self.model.pres_dir_idx is not None and len(self.model.pres_dir_idx) > 0
            else None
        )
        self._pdir_vals = (
            torch.as_tensor(self.model.pres_dir_vals, dtype=dt, device=dev)
            if self._pdir_idx is not None and self.model.pres_dir_vals is not None
            else None
        )
        if self._pdir_idx is not None and self._pdir_vals is not None:
            pdir_u_t = torch.zeros((N_p,), dtype=dt, device=dev)
            pdir_u_t[self._pdir_idx] = self._pdir_vals
            self._u_pdir_unit_t: Any | None = pdir_u_t
        else:
            self._u_pdir_unit_t = None

        # Assemble exact per-region unstructured operator decomposition (supports uniform & graded)
        mesh = self.model.mesh
        spec = self.model.spec
        assert mesh is not None and spec is not None
        if dim == 2:
            from wavesimfem._unstructured.elements_2d import OPS_2D

            dim_ops: _DimOps = OPS_2D
        else:
            from wavesimfem._unstructured.elements_3d import OPS_3D

            dim_ops = OPS_3D
        binding = resolve_unstructured_regions(spec, mesh)
        cell_tag_to_reg = dict(binding.cell_tag_to_region)
        region_tags = {str(r["name"]): tag for tag, r in cell_tag_to_reg.items()}
        sponge_eval, sponge_region_tags = build_sponge_evaluator(
            spec.sponge, mesh, region_tags, dim=dim
        )
        alpha_sp = float(self.cfg.get("absorb_alpha", 0.0))
        beta_sp = float(self.cfg.get("absorb_beta", 0.0))
        lumping = resolve_lumping(mesh.cell_type, spec.lumping, dim=dim)
        vquad = dim_ops.volume_quad(mesh.cell_type, False)
        nquad = dim_ops.nodal_quad(mesh.cell_type, lumping)
        n_loc = mesh.cells.shape[1]

        tag_to_cells: dict[int, list[int]] = {}
        for ci, ct in enumerate(mesh.cell_tags):
            tag_to_cells.setdefault(int(ct), []).append(ci)
        p_cell_pos = {int(ci): pos for pos, ci in enumerate(self.model.fluid_cells)}
        p_cell_conn = self.model.fluid_cell_conn
        assert p_cell_conn is not None
        global_to_solid = self.model.global_to_solid

        # Precompute per-tag graded axis bounding boxes (defensive fallback if coord_top <= coord_bot)
        tag_bboxes: dict[int, tuple[float, float]] = {}
        for tag, reg in cell_tag_to_reg.items():
            if reg.get("is_graded", False):
                c_list = tag_to_cells.get(tag, [])
                if c_list:
                    ax_i = int(reg["graded_spec"]["axis_idx"])
                    pts_tag = mesh.nodes[mesh.cells[np.asarray(c_list, dtype=np.int64)]]
                    tag_bboxes[tag] = (
                        float(np.min(pts_tag[..., ax_i])),
                        float(np.max(pts_tag[..., ax_i])),
                    )

        K_sreg_list: list[sp.csr_matrix] = [
            sp.csr_matrix((N_u, N_u), dtype=np.float64) for _ in range(self.n_solid_regions)
        ]
        D_cv_sreg_list: list[sp.csr_matrix] = [
            sp.csr_matrix((N_u, N_u), dtype=np.float64) for _ in range(self.n_solid_regions)
        ]
        D_sp_sreg_list: list[sp.csr_matrix] = [
            sp.csr_matrix((N_u, N_u), dtype=np.float64) for _ in range(self.n_solid_regions)
        ]
        Q_unit_sreg_list: list[sp.csr_matrix] = [
            sp.csr_matrix((N_u, N_p), dtype=np.float64) for _ in range(self.n_solid_regions)
        ]
        Q_lamkg_sreg_list: list[sp.csr_matrix] = [
            sp.csr_matrix((N_u, N_p), dtype=np.float64) for _ in range(self.n_solid_regions)
        ]
        Q_23mukg_sreg_list: list[sp.csr_matrix] = [
            sp.csr_matrix((N_u, N_p), dtype=np.float64) for _ in range(self.n_solid_regions)
        ]
        Q_invkg_sreg_list: list[sp.csr_matrix] = [
            sp.csr_matrix((N_u, N_p), dtype=np.float64) for _ in range(self.n_solid_regions)
        ]
        qa_total_chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        # Exact affine nodal solid & pressure mass decomposition (machine-exact for uniform & graded!)
        M_u_rhos = np.zeros((self.n_solid_regions, N_u), dtype=np.float64)
        M_u_phirhos = np.zeros((self.n_solid_regions, N_u), dtype=np.float64)
        M_u_phirhof = np.zeros((self.n_solid_regions, N_u), dtype=np.float64)
        M_u_sp_rhos = np.zeros((self.n_solid_regions, N_u), dtype=np.float64)
        M_u_sp_phirhos = np.zeros((self.n_solid_regions, N_u), dtype=np.float64)
        M_u_sp_phirhof = np.zeros((self.n_solid_regions, N_u), dtype=np.float64)

        M_p_invKg0 = np.zeros((self.n_fluid_regions, N_p), dtype=np.float64)
        M_p_phi_invKg0 = np.zeros((self.n_fluid_regions, N_p), dtype=np.float64)
        M_p_lam_invKg2 = np.zeros((self.n_fluid_regions, N_p), dtype=np.float64)
        M_p_23mu_invKg2 = np.zeros((self.n_fluid_regions, N_p), dtype=np.float64)
        M_p_invKg2 = np.zeros((self.n_fluid_regions, N_p), dtype=np.float64)
        M_p_phi_invKf0 = np.zeros((self.n_fluid_regions, N_p), dtype=np.float64)

        M_p_sp_invKg0 = np.zeros((self.n_fluid_regions, N_p), dtype=np.float64)
        M_p_sp_phi_invKg0 = np.zeros((self.n_fluid_regions, N_p), dtype=np.float64)
        M_p_sp_lam_invKg2 = np.zeros((self.n_fluid_regions, N_p), dtype=np.float64)
        M_p_sp_23mu_invKg2 = np.zeros((self.n_fluid_regions, N_p), dtype=np.float64)
        M_p_sp_invKg2 = np.zeros((self.n_fluid_regions, N_p), dtype=np.float64)
        M_p_sp_phi_invKf0 = np.zeros((self.n_fluid_regions, N_p), dtype=np.float64)

        M_p_th_gf_raw = (
            np.zeros((self.n_th_groups, self.n_fluid_regions, N_p), dtype=np.float64)
            if self.n_th_groups > 0
            else None
        )

        n_q = len(ops.q_vol)
        q_freg = np.zeros(n_q, dtype=np.int64)
        q_sreg = np.full(n_q, -1, dtype=np.int64)
        q_is_po = np.zeros(n_q, dtype=bool)
        q_phi0 = np.ones(n_q, dtype=np.float64)
        q_alpha0 = np.ones(n_q, dtype=np.float64)
        q_alpha_vec0 = np.ones((n_q, dim), dtype=np.float64)
        q_Kf0 = np.ones(n_q, dtype=np.float64)
        q_Kb0 = np.zeros(n_q, dtype=np.float64)
        q_inv_Kg0 = np.zeros(n_q, dtype=np.float64)
        q_rho_f0_u = np.zeros(n_q, dtype=np.float64)

        # Save mesh geometry handles for optional lazy Voigt/Lame basis construction
        self._u_mesh_ctx = (
            mesh,
            dim_ops,
            cell_tag_to_reg,
            tag_to_cells,
            vquad,
            nquad,
            lumping,
            global_to_solid,
            sponge_eval,
            sponge_region_tags,
            alpha_sp,
            beta_sp,
            p_cell_pos,
            p_cell_conn,
            tag_bboxes,
        )
        self._u_voigt_k_comb: _LinearCombSparseOp | None = None
        self._u_voigt_d_comb: _LinearCombSparseOp | None = None
        self._u_vscale_k_comb: _LinearCombSparseOp | None = None
        self._u_vscale_d_comb: _LinearCombSparseOp | None = None
        self._u_lame_k_comb: _LinearCombSparseOp | None = None
        self._u_lame_d_comb: _LinearCombSparseOp | None = None
        self._u_B_voigt_comb: _LinearCombSparseOp | None = None
        self._u_BT_voigt_comb: _LinearCombSparseOp | None = None
        self._u_B_vscale_comb: _LinearCombSparseOp | None = None
        self._u_BT_vscale_comb: _LinearCombSparseOp | None = None
        self._u_Mp_vkb_invKg2: Any | None = None
        self._u_Mp_sp_vkb_invKg2: Any | None = None
        self._u_kb_voigt_idx: Any | None = None
        self._u_Dcv_sreg_csr = D_cv_sreg_list
        self._u_Cif_csr_ref: sp.csr_matrix = sp.csr_matrix((N_u, N_p), dtype=np.float64)
        self._u_Qunit_sreg_csr = Q_unit_sreg_list
        self._u_Qlamkg_sreg_csr = Q_lamkg_sreg_list
        self._u_Q23mukg_sreg_csr = Q_23mukg_sreg_list
        self._u_Qinvkg_sreg_csr = Q_invkg_sreg_list

        # Solid-active cells per region
        for tag, reg in sorted(cell_tag_to_reg.items()):
            if reg.get("is_acoustic", False):
                continue
            c_idx = np.asarray(tag_to_cells.get(tag, []), dtype=np.int64)
            if len(c_idx) == 0:
                continue
            rname = str(reg["name"])
            sr = self._solid_reg_idx[rname]
            is_po = bool(reg.get("is_poroelastic", False))
            is_gr = bool(reg.get("is_graded", False))
            in_sp = (not sponge_region_tags) or (tag in sponge_region_tags)
            chunk = max(1, dim_ops.solid_chunk_size(n_loc))
            k_ch: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            dcv_ch: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            dsp_ch: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            qu_ch: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            qlk_ch: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            qmk_ch: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            qik_ch: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for st in range(0, len(c_idx), chunk):
                sub = c_idx[st : st + chunk]
                E = len(sub)
                g_nodes = mesh.cells[sub]
                s_nodes = global_to_solid[g_nodes]
                coords_e = mesh.nodes[g_nodes]
                detJ, grads = dim_ops.eval_detJ_and_grads(coords_e, vquad)
                wdet = detJ * vquad.w[None, :]
                pts_q = np.einsum("qa,ead->eqd", vquad.N, coords_e)
                g_q = sponge_eval(pts_q) if in_sp else np.zeros((E, len(vquad.w)))
                B = dim_ops.build_strain_B(grads, E, len(vquad.w), n_loc)
                vol_nod = compute_element_lumped_mass(
                    lumping,
                    1.0,
                    None,
                    coords_e,
                    nod_quad=nquad,
                    ops=dim_ops,
                    N_m=vquad.N,
                    wdet_m=wdet,
                    cell_type=mesh.cell_type,
                    phase_label="solid",
                )
                g_nod = sponge_eval(coords_e) if in_sp else np.zeros((E, n_loc))
                nd = dim * n_loc
                s_dofs = (
                    s_nodes[:, :, None] * dim + np.arange(dim, dtype=np.int64)[None, None, :]
                ).reshape(E, nd)
                rr = np.repeat(s_dofs, nd, axis=1).ravel()
                cc = np.tile(s_dofs, (1, nd)).ravel()

                if is_po:
                    prim_n = _eval_poro_primitives_at_coords(
                        reg, coords_e, dim, region_bbox=tag_bboxes.get(tag)
                    )
                    rs_nod = vol_nod * prim_n["rho_s"]
                    prs_nod = vol_nod * prim_n["phi"] * prim_n["rho_s"]
                    prf_nod = vol_nod * prim_n["phi"] * prim_n["rho_f"]
                    np.add.at(
                        M_u_rhos[sr],
                        s_dofs.ravel(),
                        np.broadcast_to(rs_nod[:, :, None], (E, n_loc, dim)).ravel(),
                    )
                    np.add.at(
                        M_u_phirhos[sr],
                        s_dofs.ravel(),
                        np.broadcast_to(prs_nod[:, :, None], (E, n_loc, dim)).ravel(),
                    )
                    np.add.at(
                        M_u_phirhof[sr],
                        s_dofs.ravel(),
                        np.broadcast_to(prf_nod[:, :, None], (E, n_loc, dim)).ravel(),
                    )
                    if alpha_sp > 0.0 and in_sp:
                        ag = alpha_sp * g_nod
                        np.add.at(
                            M_u_sp_rhos[sr],
                            s_dofs.ravel(),
                            np.broadcast_to((ag * rs_nod)[:, :, None], (E, n_loc, dim)).ravel(),
                        )
                        np.add.at(
                            M_u_sp_phirhos[sr],
                            s_dofs.ravel(),
                            np.broadcast_to((ag * prs_nod)[:, :, None], (E, n_loc, dim)).ravel(),
                        )
                        np.add.at(
                            M_u_sp_phirhof[sr],
                            s_dofs.ravel(),
                            np.broadcast_to((ag * prf_nod)[:, :, None], (E, n_loc, dim)).ravel(),
                        )

                    ev_q = eval_poro_params_at_coords(reg, pts_q)
                    C_q = ev_q["C_mat"]
                    Ke = np.einsum("eq,eqia,eqij,eqjb->eab", wdet, B, C_q, B, optimize=True)
                    k_ch.append((Ke.ravel(), rr, cc))
                    if "Cv_mat" in ev_q and np.any(ev_q["Cv_mat"] != 0.0):
                        De_cv = np.einsum(
                            "eq,eqia,eqij,eqjb->eab", wdet, B, ev_q["Cv_mat"], B, optimize=True
                        )
                        dcv_ch.append((De_cv.ravel(), rr, cc))
                    if beta_sp > 0.0 and np.any(g_q > 0.0):
                        De_sp = np.einsum(
                            "eq,eqia,eqij,eqjb->eab", beta_sp * g_q * wdet, B, C_q, B, optimize=True
                        )
                        dsp_ch.append((De_sp.ravel(), rr, cc))
                    p_nodes = np.array(
                        [p_cell_conn[p_cell_pos[int(ci)]] for ci in sub], dtype=np.int64
                    )
                    qr = np.repeat(s_dofs, n_loc, axis=1).ravel()
                    qc = np.tile(p_nodes, (1, nd)).ravel()
                    div_u = np.zeros((E, len(vquad.w), nd), dtype=np.float64)
                    for d_i in range(dim):
                        div_u[:, :, d_i::dim] = grads[d_i]
                    Qu_e = np.einsum("eq,eqa,qb->eab", wdet, div_u, vquad.N, optimize=True)
                    qu_ch.append((Qu_e.ravel(), qr, qc))
                    if is_gr:
                        prim_q = _eval_poro_primitives_at_coords(
                            reg, pts_q, dim, region_bbox=tag_bboxes.get(tag)
                        )
                        ikg_q = prim_q["inv_Kg"]
                        if np.any(ikg_q != 0.0):
                            Qlk_e = np.einsum(
                                "eq,eqa,qb->eab",
                                wdet * prim_q["lam"] * ikg_q,
                                div_u,
                                vquad.N,
                                optimize=True,
                            )
                            Qmk_e = np.einsum(
                                "eq,eqa,qb->eab",
                                wdet * ((2.0 / 3.0) * prim_q["mu"] * ikg_q),
                                div_u,
                                vquad.N,
                                optimize=True,
                            )
                            Qik_e = np.einsum(
                                "eq,eqa,qb->eab", wdet * ikg_q, div_u, vquad.N, optimize=True
                            )
                            qlk_ch.append((Qlk_e.ravel(), qr, qc))
                            qmk_ch.append((Qmk_e.ravel(), qr, qc))
                            qik_ch.append((Qik_e.ravel(), qr, qc))
                    if reg.get("has_aniso_alpha_B", False):
                        b_ab = np.einsum("eqi,eqia->eqa", ev_q["alpha_B_voigt"], B)
                        Qa_e = np.einsum("eq,eqa,qb->eab", wdet, b_ab, vquad.N, optimize=True)
                    else:
                        Qa_e = np.einsum(
                            "eq,eqa,qb->eab", wdet * ev_q["alpha_B"], div_u, vquad.N, optimize=True
                        )
                    qa_total_chunks.append((Qa_e.ravel(), qr, qc))
                else:
                    rho_r = float(reg["rho"])
                    np.add.at(
                        M_u_rhos[sr],
                        s_dofs.ravel(),
                        np.broadcast_to((vol_nod * rho_r)[:, :, None], (E, n_loc, dim)).ravel(),
                    )
                    if alpha_sp > 0.0 and in_sp:
                        np.add.at(
                            M_u_sp_rhos[sr],
                            s_dofs.ravel(),
                            np.broadcast_to(
                                (alpha_sp * g_nod * vol_nod * rho_r)[:, :, None], (E, n_loc, dim)
                            ).ravel(),
                        )
                    C_r = self._sreg_C0_np[sr]
                    Ke = np.einsum("eq,eqia,ij,eqjb->eab", wdet, B, C_r, B, optimize=True)
                    k_ch.append((Ke.ravel(), rr, cc))
                    Cv_r = reg.get("Cv_mat")
                    if Cv_r is not None and np.any(Cv_r != 0.0):
                        De_cv = np.einsum("eq,eqia,ij,eqjb->eab", wdet, B, Cv_r, B, optimize=True)
                        dcv_ch.append((De_cv.ravel(), rr, cc))
                    if beta_sp > 0.0 and np.any(g_q > 0.0):
                        De_sp = np.einsum(
                            "eq,eqia,ij,eqjb->eab", beta_sp * g_q * wdet, B, C_r, B, optimize=True
                        )
                        dsp_ch.append((De_sp.ravel(), rr, cc))

            if k_ch:
                K_sreg_list[sr] = (K_sreg_list[sr] + _coo_list_to_csr(k_ch, (N_u, N_u))).tocsr()
            if dcv_ch:
                D_cv_sreg_list[sr] = (
                    D_cv_sreg_list[sr] + _coo_list_to_csr(dcv_ch, (N_u, N_u))
                ).tocsr()
            if dsp_ch:
                D_sp_sreg_list[sr] = (
                    D_sp_sreg_list[sr] + _coo_list_to_csr(dsp_ch, (N_u, N_u))
                ).tocsr()
            if qu_ch:
                Q_unit_sreg_list[sr] = (
                    Q_unit_sreg_list[sr] + _coo_list_to_csr(qu_ch, (N_u, N_p))
                ).tocsr()
            if qlk_ch:
                Q_lamkg_sreg_list[sr] = (
                    Q_lamkg_sreg_list[sr] + _coo_list_to_csr(qlk_ch, (N_u, N_p))
                ).tocsr()
            if qmk_ch:
                Q_23mukg_sreg_list[sr] = (
                    Q_23mukg_sreg_list[sr] + _coo_list_to_csr(qmk_ch, (N_u, N_p))
                ).tocsr()
            if qik_ch:
                Q_invkg_sreg_list[sr] = (
                    Q_invkg_sreg_list[sr] + _coo_list_to_csr(qik_ch, (N_u, N_p))
                ).tocsr()

        Q_alpha0_total = _coo_list_to_csr(qa_total_chunks, (N_u, N_p))
        # Geometric interface matrix C_if = Q_alpha0 - B_tot (exact!)
        C_if_csr = (Q_alpha0_total - ops.B_tot).tocsr()
        C_if_csr.eliminate_zeros()
        self._u_Cif_csr_ref = C_if_csr

        # Pressure-active cells per fluid/poro region
        for tag, reg in sorted(cell_tag_to_reg.items()):
            if not (reg.get("is_acoustic", False) or reg.get("is_poroelastic", False)):
                continue
            c_idx = np.asarray(tag_to_cells.get(tag, []), dtype=np.int64)
            if len(c_idx) == 0:
                continue
            rname = str(reg["name"])
            fr = self._fluid_reg_idx[rname]
            is_po = bool(reg.get("is_poroelastic", False))
            sr_m = self._solid_reg_idx[rname] if is_po else -1
            in_sp = (not sponge_region_tags) or (tag in sponge_region_tags)
            n_tpoles = int(reg.get("jkd_thermal_poles", 0)) if is_po else 0
            gamma_r = float(reg.get("gamma") or 1.4) if is_po else 1.4
            f_band = reg.get("jkd_f_band") if is_po else None
            g_match_reg = (
                self._match_thermal_group(
                    float(reg.get("inv_omega_t", 0.0)), n_tpoles, gamma_r, f_band, quantize=False
                )
                if (is_po and not reg.get("is_graded", False) and n_tpoles > 0)
                else -1
            )
            chunk = max(1, dim_ops.fluid_chunk_size(n_loc))
            for st in range(0, len(c_idx), chunk):
                sub = c_idx[st : st + chunk]
                E = len(sub)
                pos_arr = np.array([p_cell_pos[int(ci)] for ci in sub], dtype=np.int64)
                g_nodes = mesh.cells[sub]
                p_nodes = p_cell_conn[pos_arr]
                coords_e = mesh.nodes[g_nodes]
                detJ_v, _ = dim_ops.eval_detJ_and_grads(coords_e, vquad)
                wdet_v = detJ_v * vquad.w[None, :]
                vol_nod = compute_element_lumped_mass(
                    lumping,
                    1.0,
                    None,
                    coords_e,
                    nod_quad=nquad,
                    ops=dim_ops,
                    N_m=vquad.N,
                    wdet_m=wdet_v,
                    cell_type=mesh.cell_type,
                    phase_label="fluid",
                )
                g_nod = sponge_eval(coords_e) if in_sp else np.zeros((E, n_loc))
                pn_flat = p_nodes.ravel()

                pt_idx = (
                    pos_arr[:, None] * n_loc + np.arange(n_loc, dtype=np.int64)[None, :]
                ).ravel()
                q_freg[pt_idx] = fr
                q_sreg[pt_idx] = sr_m
                q_is_po[pt_idx] = is_po
                if is_po:
                    prim_n = _eval_poro_primitives_at_coords(
                        reg, coords_e, dim, region_bbox=tag_bboxes.get(tag)
                    )
                    phi_n = prim_n["phi"]
                    kf_n = prim_n["Kf"]
                    ikg_n = prim_n["inv_Kg"]
                    ikg2_n = ikg_n * ikg_n
                    lam_n = prim_n["lam"]
                    mu_n = prim_n["mu"]

                    v_ikg = vol_nod * ikg_n
                    v_p_ikg = vol_nod * phi_n * ikg_n
                    v_lam_ikg2 = vol_nod * lam_n * ikg2_n
                    v_23mu_ikg2 = vol_nod * ((2.0 / 3.0) * mu_n) * ikg2_n
                    v_ikg2 = vol_nod * ikg2_n
                    v_p_ikf = vol_nod * (phi_n / kf_n)

                    np.add.at(M_p_invKg0[fr], pn_flat, v_ikg.ravel())
                    np.add.at(M_p_phi_invKg0[fr], pn_flat, v_p_ikg.ravel())
                    np.add.at(M_p_lam_invKg2[fr], pn_flat, v_lam_ikg2.ravel())
                    np.add.at(M_p_23mu_invKg2[fr], pn_flat, v_23mu_ikg2.ravel())
                    np.add.at(M_p_invKg2[fr], pn_flat, v_ikg2.ravel())
                    np.add.at(M_p_phi_invKf0[fr], pn_flat, v_p_ikf.ravel())
                    if alpha_sp > 0.0 and in_sp:
                        ag = alpha_sp * g_nod
                        np.add.at(M_p_sp_invKg0[fr], pn_flat, (ag * v_ikg).ravel())
                        np.add.at(M_p_sp_phi_invKg0[fr], pn_flat, (ag * v_p_ikg).ravel())
                        np.add.at(M_p_sp_lam_invKg2[fr], pn_flat, (ag * v_lam_ikg2).ravel())
                        np.add.at(M_p_sp_23mu_invKg2[fr], pn_flat, (ag * v_23mu_ikg2).ravel())
                        np.add.at(M_p_sp_invKg2[fr], pn_flat, (ag * v_ikg2).ravel())
                        np.add.at(M_p_sp_phi_invKf0[fr], pn_flat, (ag * v_p_ikf).ravel())

                    if M_p_th_gf_raw is not None and n_tpoles > 0:
                        if g_match_reg >= 0:
                            np.add.at(
                                M_p_th_gf_raw[g_match_reg, fr],
                                pn_flat,
                                (vol_nod * prim_n["c_th"]).ravel(),
                            )
                        elif reg.get("is_graded", False):
                            cth_e = prim_n["c_th"]
                            iwt_e = prim_n["inv_omega_t"]
                            for e_i in range(E):
                                for a_i in range(n_loc):
                                    if cth_e[e_i, a_i] > 0.0 and iwt_e[e_i, a_i] > 0.0:
                                        gm_pt = self._match_thermal_group(
                                            float(iwt_e[e_i, a_i]),
                                            n_tpoles,
                                            gamma_r,
                                            f_band,
                                            quantize=True,
                                        )
                                        if gm_pt >= 0:
                                            M_p_th_gf_raw[gm_pt, fr, p_nodes[e_i, a_i]] += float(
                                                vol_nod[e_i, a_i] * cth_e[e_i, a_i]
                                            )

                    q_phi0[pt_idx] = phi_n.ravel()
                    q_alpha0[pt_idx] = prim_n["alpha"].ravel()
                    q_alpha_vec0[pt_idx] = prim_n["alpha_vec"].reshape(-1, dim)
                    q_Kf0[pt_idx] = kf_n.ravel()
                    q_Kb0[pt_idx] = prim_n["Kb"].ravel()
                    q_inv_Kg0[pt_idx] = ikg_n.ravel()
                    q_rho_f0_u[pt_idx] = prim_n["rho_f"].ravel()
                else:
                    inv_K0 = 1.0 / float(reg["K"])
                    np.add.at(M_p_phi_invKf0[fr], pn_flat, (vol_nod * inv_K0).ravel())
                    if alpha_sp > 0.0 and in_sp:
                        np.add.at(
                            M_p_sp_phi_invKf0[fr],
                            pn_flat,
                            (alpha_sp * g_nod * vol_nod * inv_K0).ravel(),
                        )
                    q_Kf0[pt_idx] = float(reg["K"])
                    q_rho_f0_u[pt_idx] = float(reg["rho"])

        # Per-region baseline solid/fluid scalar params & host-side branch flags (zero GPU sync!)
        s_is_po_r = np.array(
            [bool(r.get("is_poroelastic", False)) for r in self.solid_regions], dtype=bool
        )
        s_Kb0_r = np.array(
            [float(r["Kb"]) if r.get("is_poroelastic", False) else 0.0 for r in self.solid_regions],
            dtype=np.float64,
        )
        s_invKg0_r = np.array(
            [
                (1.0 / float(r["K_grain"]))
                if (r.get("is_poroelastic", False) and r.get("K_grain") is not None)
                else 0.0
                for r in self.solid_regions
            ],
            dtype=np.float64,
        )
        s_abw_r = np.array(
            [bool(r.get("has_aniso_alpha_B", False)) for r in self.solid_regions], dtype=bool
        )
        self._u_s_abw_host: list[bool] = [bool(x) for x in s_abw_r]
        self._u_s_is_graded_host: list[bool] = [
            bool(r.get("is_graded", False)) for r in self.solid_regions
        ]
        self._u_f_is_po_host: list[bool] = [
            bool(r.get("is_poroelastic", False)) for r in self.fluid_regions
        ]
        self._u_f_is_graded_host: list[bool] = [
            bool(r.get("is_graded", False)) for r in self.fluid_regions
        ]

        # Residual radiation BC damping on pressure nodes, partitioned per fluid/poro region
        D_p_sp_base = (
            np.sum(
                M_p_sp_invKg0
                - M_p_sp_phi_invKg0
                - M_p_sp_lam_invKg2
                - M_p_sp_23mu_invKg2
                + M_p_sp_phi_invKf0,
                axis=0,
            )
            if self.n_fluid_regions > 0
            else np.zeros(N_p, dtype=np.float64)
        )
        D_p_rad_tot_u = np.maximum(ops.D_p_diag - D_p_sp_base, 0.0)
        D_p_rad_tot_u = np.where(D_p_rad_tot_u > 1e-12 * np.abs(ops.D_p_diag), D_p_rad_tot_u, 0.0)
        self._u_has_rad = bool(np.any(D_p_rad_tot_u > 0.0))
        u_rad_by_freg_h = np.zeros((self.n_fluid_regions, N_p), dtype=np.float64)
        if self._u_has_rad and self.n_fluid_regions > 0:
            raw_rad_u = np.zeros((self.n_fluid_regions, N_p), dtype=np.float64)
            ab_map_u: dict[str, str] = {
                bnd.physical_group: bnd.kind for bnd in spec.fluid_boundaries
            }
            pb_map_u: dict[str, str] = {}
            for grp_n, pkind in (self.cfg.get("pore_boundaries") or {}).items():
                pb_map_u[str(grp_n)] = (
                    "pressure_release"
                    if pkind == "open"
                    else ("rigid" if pkind == "sealed" else pkind)
                )
            bquad = dim_ops.boundary_quad(mesh)
            pres_cells = self.model.fluid_cells
            for pg_name in dict.fromkeys([*ab_map_u.keys(), *pb_map_u.keys()]):
                ab_k = ab_map_u.get(pg_name, "rigid")
                pb_k = pb_map_u.get(pg_name, "rigid")
                if ab_k != "radiation" and pb_k != "radiation":
                    continue
                f_idx = mesh.facet_indices(pg_name)
                if len(f_idx) == 0:
                    continue
                f_nodes = mesh.facets[f_idx]
                adj_f = dim_ops.facet_adjacent_cells(mesh, f_nodes, pres_cells)
                meas = dim_ops.facet_measure(bquad, mesh.nodes[f_nodes])
                w_nod = _lumped_facet_weights(bquad, meas, mesh.cell_type, dim)
                for fi_f in range(len(f_nodes)):
                    ci_f = int(adj_f[fi_f])
                    if ci_f < 0:
                        continue
                    t_c = int(mesh.cell_tags[ci_f])
                    reg_c = cell_tag_to_reg[t_c]
                    bkind = pb_k if reg_c.get("is_poroelastic", False) else ab_k
                    if bkind != "radiation":
                        continue
                    fr_c = self._fluid_reg_idx[str(reg_c["name"])]
                    pos_c = p_cell_pos[ci_f]
                    g_to_p_c = dict(
                        zip(mesh.cells[ci_f].tolist(), p_cell_conn[pos_c].tolist(), strict=True)
                    )
                    if reg_c.get("is_poroelastic", False) and reg_c.get("is_graded", False):
                        ev_f = eval_poro_params_at_coords(reg_c, mesh.nodes[f_nodes[fi_f]])
                        inv_Z_f = 1.0 / np.sqrt(ev_f["m_biot"] * ev_f["M"])
                        for a_f, gn_f in enumerate(f_nodes[fi_f]):
                            lid_f = g_to_p_c.get(int(gn_f))
                            if lid_f is not None:
                                raw_rad_u[fr_c, lid_f] += float(inv_Z_f[a_f]) * float(
                                    w_nod[fi_f, a_f]
                                )
                    elif reg_c.get("is_poroelastic", False) and reg_c.get(
                        "has_anisotropic_pores", False
                    ):
                        cell_cent_1 = np.mean(mesh.nodes[mesh.cells[ci_f : ci_f + 1]], axis=1)
                        w_rad_fi = _poro_aniso_facet_rad_weights(
                            reg_c,
                            bquad,
                            mesh.nodes[f_nodes[fi_f : fi_f + 1]],
                            cell_cent_1,
                            dim_ops,
                            mesh.cell_type,
                            dim,
                        )
                        for a_f, gn_f in enumerate(f_nodes[fi_f]):
                            lid_f = g_to_p_c.get(int(gn_f))
                            if lid_f is not None:
                                raw_rad_u[fr_c, lid_f] += float(w_rad_fi[a_f])
                    else:
                        inv_Z = _poro_rad_admittance(reg_c)
                        for a_f, gn_f in enumerate(f_nodes[fi_f]):
                            lid_f = g_to_p_c.get(int(gn_f))
                            if lid_f is not None:
                                raw_rad_u[fr_c, lid_f] += inv_Z * float(w_nod[fi_f, a_f])
            rsum_u = np.sum(raw_rad_u, axis=0)
            sfix_u = np.where(
                rsum_u > 0.0, D_p_rad_tot_u / np.where(rsum_u > 0.0, rsum_u, 1.0), 0.0
            )
            u_rad_by_freg_h = raw_rad_u * sfix_u[None, :]
            rem_u = D_p_rad_tot_u - np.sum(u_rad_by_freg_h, axis=0)
            if np.any(rem_u > 0.0):
                u_rad_by_freg_h[0] += np.maximum(rem_u, 0.0)
        self._u_D_p_rad_by_freg = torch.as_tensor(u_rad_by_freg_h, dtype=dt, device=dev)
        self._u_D_p_rad_extra = torch.as_tensor(D_p_rad_tot_u, dtype=dt, device=dev)

        # Pre-built union sparse combiners for single-SpMV unstructured forward (K_u, D_u, B_tot, B_tot^T)
        self._u_K_stiff_comb = _LinearCombSparseOp(K_sreg_list, (N_u, N_u), dev, dt)
        self._u_D_stiff_comb = _LinearCombSparseOp(
            D_sp_sreg_list + D_cv_sreg_list, (N_u, N_u), dev, dt
        )
        # B_tot terms: [-C_if] + [Q_unit_sr, Q_lamkg_sr, Q_23mukg_sr, Q_invkg_sr for sr in solid_regions]
        b_terms: list[sp.csr_matrix] = [C_if_csr]
        for sr in range(self.n_solid_regions):
            b_terms.extend(
                [
                    Q_unit_sreg_list[sr],
                    Q_lamkg_sreg_list[sr],
                    Q_23mukg_sreg_list[sr],
                    Q_invkg_sreg_list[sr],
                ]
            )
        self._u_B_scalar_comb = _LinearCombSparseOp(b_terms, (N_u, N_p), dev, dt)
        self._u_BT_scalar_comb = _LinearCombSparseOp(
            [m.T.tocsr() for m in b_terms], (N_p, N_u), dev, dt
        )

        self._u_Dcv_has = [m.nnz > 0 for m in D_cv_sreg_list]
        self._u_Dsp_has = [m.nnz > 0 for m in D_sp_sreg_list]
        self._u_Qunit_has = [m.nnz > 0 for m in Q_unit_sreg_list]
        self._u_Cif_has = C_if_csr.nnz > 0

        self._u_Mu_rhos = torch.as_tensor(M_u_rhos, dtype=dt, device=dev)
        self._u_Mu_phirhos = torch.as_tensor(M_u_phirhos, dtype=dt, device=dev)
        self._u_Mu_phirhof = torch.as_tensor(M_u_phirhof, dtype=dt, device=dev)
        self._u_Mu_sp_rhos = torch.as_tensor(M_u_sp_rhos, dtype=dt, device=dev)
        self._u_Mu_sp_phirhos = torch.as_tensor(M_u_sp_phirhos, dtype=dt, device=dev)
        self._u_Mu_sp_phirhof = torch.as_tensor(M_u_sp_phirhof, dtype=dt, device=dev)

        self._u_Mp_invKg0 = torch.as_tensor(M_p_invKg0, dtype=dt, device=dev)
        self._u_Mp_phi_invKg0 = torch.as_tensor(M_p_phi_invKg0, dtype=dt, device=dev)
        self._u_Mp_lam_invKg2 = torch.as_tensor(M_p_lam_invKg2, dtype=dt, device=dev)
        self._u_Mp_23mu_invKg2 = torch.as_tensor(M_p_23mu_invKg2, dtype=dt, device=dev)
        self._u_Mp_invKg2 = torch.as_tensor(M_p_invKg2, dtype=dt, device=dev)
        self._u_Mp_phi_invKf0 = torch.as_tensor(M_p_phi_invKf0, dtype=dt, device=dev)

        self._u_Mp_sp_invKg0 = torch.as_tensor(M_p_sp_invKg0, dtype=dt, device=dev)
        self._u_Mp_sp_phi_invKg0 = torch.as_tensor(M_p_sp_phi_invKg0, dtype=dt, device=dev)
        self._u_Mp_sp_lam_invKg2 = torch.as_tensor(M_p_sp_lam_invKg2, dtype=dt, device=dev)
        self._u_Mp_sp_23mu_invKg2 = torch.as_tensor(M_p_sp_23mu_invKg2, dtype=dt, device=dev)
        self._u_Mp_sp_invKg2 = torch.as_tensor(M_p_sp_invKg2, dtype=dt, device=dev)
        self._u_Mp_sp_phi_invKf0 = torch.as_tensor(M_p_sp_phi_invKf0, dtype=dt, device=dev)

        self._u_s_is_po = torch.as_tensor(s_is_po_r, dtype=torch.bool, device=dev)
        self._u_s_Kb0 = torch.as_tensor(s_Kb0_r, dtype=dt, device=dev)
        self._u_s_invKg0 = torch.as_tensor(s_invKg0_r, dtype=dt, device=dev)
        self._u_sreg_to_freg_safe = torch.as_tensor(
            [max(i, 0) for i in self._sreg_to_freg], dtype=torch.int64, device=dev
        )
        self._u_freg_to_sreg_safe = torch.as_tensor(
            [max(i, 0) for i in self._freg_to_sreg], dtype=torch.int64, device=dev
        )

        self._u_q_freg = torch.as_tensor(q_freg, dtype=torch.int64, device=dev)
        self._u_q_sreg_safe = torch.as_tensor(np.maximum(q_sreg, 0), dtype=torch.int64, device=dev)
        self._u_q_is_po = torch.as_tensor(q_is_po, dtype=torch.bool, device=dev)
        self._u_q_phi0 = torch.as_tensor(q_phi0, dtype=dt, device=dev)
        self._u_q_alpha0 = torch.as_tensor(q_alpha0, dtype=dt, device=dev)
        self._u_q_alpha_vec0 = torch.as_tensor(q_alpha_vec0, dtype=dt, device=dev)
        self._u_q_rho_f0 = torch.as_tensor(q_rho_f0_u, dtype=dt, device=dev)

        # Unstructured thermal relaxation per-(group, fluid_region) mass weights (strictly masked by th_idx == g_i + 1)
        self._u_th_by_gf: list[list[tuple[int, Any]]] = [[] for _ in range(self.n_th_groups)]
        if self.n_th_groups > 0 and ops.M_p_th_by_grp is not None and M_p_th_gf_raw is not None:
            tiny_th = float(torch.finfo(dt).tiny)
            for g_i in range(self.n_th_groups):
                m_g_full = torch.as_tensor(ops.M_p_th_by_grp[g_i], dtype=dt, device=dev)
                active_fregs = [
                    fi
                    for fi in range(self.n_fluid_regions)
                    if bool(np.any(M_p_th_gf_raw[g_i, fi] > 0.0))
                ]
                if not active_fregs:
                    active_fregs = [
                        fi for fi, r in enumerate(self.fluid_regions) if r.get("is_gas_jca", False)
                    ]
                if len(active_fregs) == 1:
                    self._u_th_by_gf[g_i].append((active_fregs[0], m_g_full))
                elif len(active_fregs) > 1:
                    w_tot = torch.zeros_like(m_g_full)
                    per_r_u: list[tuple[int, Any]] = []
                    for fi in active_fregs:
                        m_r = torch.as_tensor(M_p_th_gf_raw[g_i, fi], dtype=dt, device=dev)
                        per_r_u.append((fi, m_r))
                        w_tot = w_tot + m_r
                    sf = torch.where(
                        w_tot > 0.0,
                        m_g_full / torch.clamp(w_tot, min=tiny_th),
                        torch.zeros_like(m_g_full),
                    )
                    for fi, m_r in per_r_u:
                        self._u_th_by_gf[g_i].append((fi, m_r * sf))

    def _ensure_unstructured_voigt_basis(self) -> None:
        """Lazily assemble pre-combined per-region Voigt/Lame sparse union operators (single COO concat)."""
        if self._u_voigt_k_comb is not None:
            return
        torch = _import_torch()
        (
            mesh,
            dim_ops,
            cell_tag_to_reg,
            tag_to_cells,
            vquad,
            nquad,
            lumping,
            global_to_solid,
            sponge_eval,
            sponge_region_tags,
            alpha_sp,
            beta_sp,
            p_cell_pos,
            p_cell_conn,
            tag_bboxes,
        ) = self._u_mesh_ctx
        dim = self.dim
        nv = self.nv
        n_v = self.n_voigt
        pairs = _VOIGT_PAIRS_2D if dim == 2 else _VOIGT_PAIRS_3D
        kb_terms = _KB_VOIGT_TERMS_2D if dim == 2 else _KB_VOIGT_TERMS_3D
        n_kb_t = len(kb_terms)
        N_u = self.model.n_solid_all_dofs
        N_p = self.model.n_fluid_all_dofs
        n_loc = mesh.cells.shape[1]
        dev, dt = self.t_device, self.t_dtype

        k_chunks: list[list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]]] = [
            [[] for _ in range(n_v)] for _ in range(self.n_solid_regions)
        ]
        dsp_chunks: list[list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]]] = [
            [[] for _ in range(n_v)] for _ in range(self.n_solid_regions)
        ]
        kvsc_chunks: list[list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]]] = [
            [[] for _ in range(n_v)] for _ in range(self.n_solid_regions)
        ]
        dvsc_chunks: list[list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]]] = [
            [[] for _ in range(n_v)] for _ in range(self.n_solid_regions)
        ]
        klame_chunks: list[list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]]] = [
            [[], []] for _ in range(self.n_solid_regions)
        ]
        dlame_chunks: list[list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]]] = [
            [[], []] for _ in range(self.n_solid_regions)
        ]
        qv_chunks: list[list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]]] = [
            [[] for _ in range(nv)] for _ in range(self.n_solid_regions)
        ]
        qvkb_chunks: list[list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]]] = [
            [[] for _ in range(n_kb_t)] for _ in range(self.n_solid_regions)
        ]

        E_basis = np.zeros((n_v, nv, nv), dtype=np.float64)
        for k, (i, j) in enumerate(pairs):
            E_basis[k, i, j] = 1.0
            E_basis[k, j, i] = 1.0
        # Unit isotropic Lame basis matrices E_lam and E_mu
        E_lam = np.zeros((nv, nv), dtype=np.float64)
        E_mu = np.zeros((nv, nv), dtype=np.float64)
        for i_d in range(dim):
            for j_d in range(dim):
                E_lam[i_d, j_d] = 1.0
            E_mu[i_d, i_d] = 2.0
        for s_d in range(dim, nv):
            E_mu[s_d, s_d] = 1.0

        any_graded = any(self._u_s_is_graded_host)
        Mp_vkb_invKg2 = (
            np.zeros((self.n_fluid_regions, n_kb_t, N_p), dtype=np.float64) if any_graded else None
        )
        Mp_sp_vkb_invKg2 = (
            np.zeros((self.n_fluid_regions, n_kb_t, N_p), dtype=np.float64) if any_graded else None
        )

        for tag, reg in sorted(cell_tag_to_reg.items()):
            if reg.get("is_acoustic", False):
                continue
            c_idx = np.asarray(tag_to_cells.get(tag, []), dtype=np.int64)
            if len(c_idx) == 0:
                continue
            sr = self._solid_reg_idx[str(reg["name"])]
            is_po = bool(reg.get("is_poroelastic", False))
            is_gr = bool(reg.get("is_graded", False))
            in_sp = (not sponge_region_tags) or (tag in sponge_region_tags)
            chunk = max(1, dim_ops.solid_chunk_size(n_loc))
            for st in range(0, len(c_idx), chunk):
                sub = c_idx[st : st + chunk]
                E = len(sub)
                g_nodes = mesh.cells[sub]
                s_nodes = global_to_solid[g_nodes]
                coords_e = mesh.nodes[g_nodes]
                detJ, grads = dim_ops.eval_detJ_and_grads(coords_e, vquad)
                wdet = detJ * vquad.w[None, :]
                pts_q = np.einsum("qa,ead->eqd", vquad.N, coords_e)
                g_q = sponge_eval(pts_q) if in_sp else np.zeros((E, len(vquad.w)))
                B = dim_ops.build_strain_B(grads, E, len(vquad.w), n_loc)
                nd = dim * n_loc
                s_dofs = (
                    s_nodes[:, :, None] * dim + np.arange(dim, dtype=np.int64)[None, None, :]
                ).reshape(E, nd)
                rr = np.repeat(s_dofs, nd, axis=1).ravel()
                cc = np.tile(s_dofs, (1, nd)).ravel()
                has_g = beta_sp > 0.0 and bool(np.any(g_q > 0.0))
                wdet_sp = beta_sp * g_q * wdet if has_g else None

                for k in range(n_v):
                    Ke = np.einsum("eq,eqia,ij,eqjb->eab", wdet, B, E_basis[k], B, optimize=True)
                    k_chunks[sr][k].append((Ke.ravel(), rr, cc))
                    if wdet_sp is not None:
                        De = np.einsum(
                            "eq,eqia,ij,eqjb->eab", wdet_sp, B, E_basis[k], B, optimize=True
                        )
                        dsp_chunks[sr][k].append((De.ravel(), rr, cc))

                if any_graded:
                    if is_gr:
                        ev_q = eval_poro_params_at_coords(reg, pts_q)
                        C_q = ev_q["C_mat"]
                        prim_q = _eval_poro_primitives_at_coords(
                            reg, pts_q, dim, region_bbox=tag_bboxes.get(tag)
                        )
                        lam_q = prim_q["lam"]
                        mu_q = prim_q["mu"]
                    else:
                        C_q = np.broadcast_to(self._sreg_C0_np[sr], (E, len(vquad.w), nv, nv))
                        lam_q = np.full((E, len(vquad.w)), self._sreg_lam0_np[sr], dtype=np.float64)
                        mu_q = np.full((E, len(vquad.w)), self._sreg_mu0_np[sr], dtype=np.float64)
                        prim_q = None
                    for k, (vi, vj) in enumerate(pairs):
                        ck_q = C_q[..., vi, vj]
                        if np.any(ck_q != 0.0):
                            Ke_s = np.einsum(
                                "eq,eqia,ij,eqjb->eab", wdet * ck_q, B, E_basis[k], B, optimize=True
                            )
                            kvsc_chunks[sr][k].append((Ke_s.ravel(), rr, cc))
                            if wdet_sp is not None:
                                De_s = np.einsum(
                                    "eq,eqia,ij,eqjb->eab",
                                    wdet_sp * ck_q,
                                    B,
                                    E_basis[k],
                                    B,
                                    optimize=True,
                                )
                                dvsc_chunks[sr][k].append((De_s.ravel(), rr, cc))
                    if self._sreg_iso[sr]:
                        Kl = np.einsum(
                            "eq,eqia,ij,eqjb->eab", wdet * lam_q, B, E_lam, B, optimize=True
                        )
                        Km = np.einsum(
                            "eq,eqia,ij,eqjb->eab", wdet * mu_q, B, E_mu, B, optimize=True
                        )
                        klame_chunks[sr][0].append((Kl.ravel(), rr, cc))
                        klame_chunks[sr][1].append((Km.ravel(), rr, cc))
                        if wdet_sp is not None:
                            Dl = np.einsum(
                                "eq,eqia,ij,eqjb->eab", wdet_sp * lam_q, B, E_lam, B, optimize=True
                            )
                            Dm = np.einsum(
                                "eq,eqia,ij,eqjb->eab", wdet_sp * mu_q, B, E_mu, B, optimize=True
                            )
                            dlame_chunks[sr][0].append((Dl.ravel(), rr, cc))
                            dlame_chunks[sr][1].append((Dm.ravel(), rr, cc))
                    if is_gr and is_po and prim_q is not None:
                        ikg_q = prim_q["inv_Kg"]
                        if np.any(ikg_q != 0.0):
                            p_nodes_g = np.array(
                                [p_cell_conn[p_cell_pos[int(ci)]] for ci in sub], dtype=np.int64
                            )
                            qr_g = np.repeat(s_dofs, n_loc, axis=1).ravel()
                            qc_g = np.tile(p_nodes_g, (1, nd)).ravel()
                            div_u_g = np.zeros((E, len(vquad.w), nd), dtype=np.float64)
                            for d_i in range(dim):
                                div_u_g[:, :, d_i::dim] = grads[d_i]
                            for t_i, (_, vi_k, vj_k, coeff_k) in enumerate(kb_terms):
                                ck_q_k = coeff_k * C_q[..., vi_k, vj_k] * ikg_q
                                if np.any(ck_q_k != 0.0):
                                    Qv_e = np.einsum(
                                        "eq,eqa,qb->eab",
                                        wdet * ck_q_k,
                                        div_u_g,
                                        vquad.N,
                                        optimize=True,
                                    )
                                    qvkb_chunks[sr][t_i].append((Qv_e.ravel(), qr_g, qc_g))

                if is_po and reg.get("has_aniso_alpha_B", False):
                    p_nodes = np.array(
                        [p_cell_conn[p_cell_pos[int(ci)]] for ci in sub], dtype=np.int64
                    )
                    qr = np.repeat(s_dofs, n_loc, axis=1).ravel()
                    qc = np.tile(p_nodes, (1, nd)).ravel()
                    for vi in range(nv):
                        Qe_i = np.einsum(
                            "eq,eqa,qb->eab", wdet, B[:, :, vi, :], vquad.N, optimize=True
                        )
                        qv_chunks[sr][vi].append((Qe_i.ravel(), qr, qc))

        if any_graded and Mp_vkb_invKg2 is not None and Mp_sp_vkb_invKg2 is not None:
            for tag, reg in sorted(cell_tag_to_reg.items()):
                if not (reg.get("is_poroelastic", False) and reg.get("is_graded", False)):
                    continue
                c_idx = np.asarray(tag_to_cells.get(tag, []), dtype=np.int64)
                if len(c_idx) == 0:
                    continue
                fr = self._fluid_reg_idx[str(reg["name"])]
                in_sp = (not sponge_region_tags) or (tag in sponge_region_tags)
                chunk = max(1, dim_ops.fluid_chunk_size(n_loc))
                for st in range(0, len(c_idx), chunk):
                    sub = c_idx[st : st + chunk]
                    pos_arr = np.array([p_cell_pos[int(ci)] for ci in sub], dtype=np.int64)
                    g_nodes = mesh.cells[sub]
                    p_nodes = p_cell_conn[pos_arr]
                    coords_e = mesh.nodes[g_nodes]
                    detJ_v, _ = dim_ops.eval_detJ_and_grads(coords_e, vquad)
                    wdet_v = detJ_v * vquad.w[None, :]
                    vol_nod = compute_element_lumped_mass(
                        lumping,
                        1.0,
                        None,
                        coords_e,
                        nod_quad=nquad,
                        ops=dim_ops,
                        N_m=vquad.N,
                        wdet_m=wdet_v,
                        cell_type=mesh.cell_type,
                        phase_label="fluid",
                    )
                    g_nod = sponge_eval(coords_e) if in_sp else np.zeros((len(sub), n_loc))
                    ev_n = eval_poro_params_at_coords(reg, coords_e)
                    prim_n = _eval_poro_primitives_at_coords(
                        reg, coords_e, dim, region_bbox=tag_bboxes.get(tag)
                    )
                    ikg2_n = prim_n["inv_Kg"] * prim_n["inv_Kg"]
                    C_n = ev_n["C_mat"]
                    pn_flat = p_nodes.ravel()
                    for t_i, (_, vi_k, vj_k, coeff_k) in enumerate(kb_terms):
                        v_kb = vol_nod * (coeff_k * C_n[..., vi_k, vj_k]) * ikg2_n
                        np.add.at(Mp_vkb_invKg2[fr, t_i], pn_flat, v_kb.ravel())
                        if alpha_sp > 0.0 and in_sp:
                            np.add.at(
                                Mp_sp_vkb_invKg2[fr, t_i],
                                pn_flat,
                                (alpha_sp * g_nod * v_kb).ravel(),
                            )

        k_mats = [
            _coo_list_to_csr(k_chunks[sr][k], (N_u, N_u))
            for sr in range(self.n_solid_regions)
            for k in range(n_v)
        ]
        dsp_mats = [
            _coo_list_to_csr(dsp_chunks[sr][k], (N_u, N_u))
            for sr in range(self.n_solid_regions)
            for k in range(n_v)
        ]
        self._u_voigt_k_comb = _LinearCombSparseOp(k_mats, (N_u, N_u), dev, dt)
        self._u_voigt_d_comb = _LinearCombSparseOp(
            dsp_mats + self._u_Dcv_sreg_csr, (N_u, N_u), dev, dt
        )

        if any_graded:
            kvsc_mats = [
                _coo_list_to_csr(kvsc_chunks[sr][k], (N_u, N_u))
                for sr in range(self.n_solid_regions)
                for k in range(n_v)
            ]
            dvsc_mats = [
                _coo_list_to_csr(dvsc_chunks[sr][k], (N_u, N_u))
                for sr in range(self.n_solid_regions)
                for k in range(n_v)
            ]
            klame_mats = [
                _coo_list_to_csr(klame_chunks[sr][c], (N_u, N_u))
                for sr in range(self.n_solid_regions)
                for c in range(2)
            ]
            dlame_mats = [
                _coo_list_to_csr(dlame_chunks[sr][c], (N_u, N_u))
                for sr in range(self.n_solid_regions)
                for c in range(2)
            ]
            self._u_vscale_k_comb = _LinearCombSparseOp(kvsc_mats, (N_u, N_u), dev, dt)
            self._u_vscale_d_comb = _LinearCombSparseOp(
                dvsc_mats + self._u_Dcv_sreg_csr, (N_u, N_u), dev, dt
            )
            self._u_lame_k_comb = _LinearCombSparseOp(klame_mats, (N_u, N_u), dev, dt)
            self._u_lame_d_comb = _LinearCombSparseOp(
                dlame_mats + self._u_Dcv_sreg_csr, (N_u, N_u), dev, dt
            )
            assert Mp_vkb_invKg2 is not None and Mp_sp_vkb_invKg2 is not None
            self._u_Mp_vkb_invKg2 = torch.as_tensor(Mp_vkb_invKg2, dtype=dt, device=dev)
            self._u_Mp_sp_vkb_invKg2 = torch.as_tensor(Mp_sp_vkb_invKg2, dtype=dt, device=dev)
            self._u_kb_voigt_idx = torch.as_tensor(
                [t[0] for t in kb_terms], dtype=torch.int64, device=dev
            )
            bvs_terms: list[sp.csr_matrix] = [self._u_Cif_csr_ref]
            for sr in range(self.n_solid_regions):
                if self._u_s_abw_host[sr]:
                    for vi in range(nv):
                        bvs_terms.append(_coo_list_to_csr(qv_chunks[sr][vi], (N_u, N_p)))
                elif self._u_s_is_graded_host[sr]:
                    bvs_terms.append(self._u_Qunit_sreg_csr[sr])
                    for t_i in range(n_kb_t):
                        bvs_terms.append(_coo_list_to_csr(qvkb_chunks[sr][t_i], (N_u, N_p)))
                else:
                    bvs_terms.append(self._u_Qunit_sreg_csr[sr])
            self._u_B_vscale_comb = _LinearCombSparseOp(bvs_terms, (N_u, N_p), dev, dt)
            self._u_BT_vscale_comb = _LinearCombSparseOp(
                [m.T.tocsr() for m in bvs_terms], (N_p, N_u), dev, dt
            )

        if self.has_aniso_ab:
            bv_terms: list[sp.csr_matrix] = [self._u_Cif_csr_ref]
            for sr in range(self.n_solid_regions):
                if self._u_s_abw_host[sr]:
                    for vi in range(nv):
                        bv_terms.append(_coo_list_to_csr(qv_chunks[sr][vi], (N_u, N_p)))
                else:
                    bv_terms.extend(
                        [
                            self._u_Qunit_sreg_csr[sr],
                            self._u_Qlamkg_sreg_csr[sr],
                            self._u_Q23mukg_sreg_csr[sr],
                            self._u_Qinvkg_sreg_csr[sr],
                        ]
                    )
            self._u_B_voigt_comb = _LinearCombSparseOp(bv_terms, (N_u, N_p), dev, dt)
            self._u_BT_voigt_comb = _LinearCombSparseOp(
                [m.T.tocsr() for m in bv_terms], (N_p, N_u), dev, dt
            )

    # ------------------------------------------------------------------
    # Structured tensor-product helpers in PyTorch (cuBLAS-free on CUDA)
    # ------------------------------------------------------------------
    def _d1_fwd(self, arr: Any, axis: int) -> Any:
        torch = _import_torch()
        if self.is_cuda:
            a = arr if axis == -1 else torch.movedim(arr, axis, -1)
            out = torch.sum(a.unsqueeze(-2) * self.D1, dim=-1)
            return out if axis == -1 else torch.movedim(out, -1, axis)
        out = torch.tensordot(arr, self.D1, dims=([axis], [1]))
        return out if axis == -1 else torch.movedim(out, -1, axis)

    def _d1_adj(self, arr: Any, axis: int) -> Any:
        torch = _import_torch()
        if self.is_cuda:
            a = arr if axis == -1 else torch.movedim(arr, axis, -1)
            out = torch.sum(a.unsqueeze(-2) * self.D1_T, dim=-1)
            return out if axis == -1 else torch.movedim(out, -1, axis)
        out = torch.tensordot(arr, self.D1, dims=([axis], [0]))
        return out if axis == -1 else torch.movedim(out, -1, axis)

    def _expand_y(self, arr_ry: Any) -> Any:
        tail = (slice(None),) * (arr_ry.ndim - 2)
        if self.dim == 2:
            return arr_ry[(slice(None), None, slice(None), None, *tail)]
        return arr_ry[(slice(None), None, None, slice(None), None, None, *tail)]

    def _scatter_s_scalar(self, vals: Any) -> Any:
        torch = _import_torch()
        out = torch.zeros((self.model.n_solid_nodes,), dtype=self.t_dtype, device=self.t_device)
        if self.model.n_solid_nodes > 0:
            out = out.index_add(0, self._s_flat_idx, vals.reshape(-1))
        return out

    def _scatter_s_vec(self, vec: Any) -> Any:
        torch = _import_torch()
        out = torch.zeros(
            (self.model.n_solid_nodes, self.dim), dtype=self.t_dtype, device=self.t_device
        )
        if self.model.n_solid_nodes > 0:
            out = out.index_add(0, self._s_flat_idx, vec.reshape(-1, self.dim))
        return out

    def _scatter_p_scalar(self, vals: Any) -> Any:
        torch = _import_torch()
        out = torch.zeros((self.model.n_pressure_nodes,), dtype=self.t_dtype, device=self.t_device)
        if self.model.n_pressure_nodes > 0:
            out = out.index_add(0, self._p_flat_idx, vals.reshape(-1))
        return out

    def _grad_p_t(self, p_flat: Any) -> Any:
        torch = _import_torch()
        p_cell = p_flat[self._p_flat_idx].reshape(self._cell_shape_p)
        if self.dim == 2:
            gx = self._d1_fwd(p_cell, -1) * self.inv_hx
            gy = self._d1_fwd(p_cell, -2) * self._p_inv_hy[:, None, None, None]
            return torch.stack([gx, gy], dim=-1)
        gx = self._d1_fwd(p_cell, -1) * self.inv_hx
        gy = self._d1_fwd(p_cell, -3) * self._p_inv_hy[:, None, None, None, None, None]
        gz = self._d1_fwd(p_cell, -2) * self.inv_hz
        return torch.stack([gx, gy, gz], dim=-1)

    def _div_flux_p_t(self, wq_cell: Any) -> Any:
        if self.dim == 2:
            rx = self._d1_adj(wq_cell[..., 0], -1) * self.inv_hx
            ry = self._d1_adj(wq_cell[..., 1], -2) * self._p_inv_hy[:, None, None, None]
            return self._scatter_p_scalar(rx + ry)
        rx = self._d1_adj(wq_cell[..., 0], -1) * self.inv_hx
        ry = self._d1_adj(wq_cell[..., 1], -3) * self._p_inv_hy[:, None, None, None, None, None]
        rz = self._d1_adj(wq_cell[..., 2], -2) * self.inv_hz
        return self._scatter_p_scalar(rx + ry + rz)

    def _strain_cell_t(self, vec: Any, flat_idx: Any, c_sh: tuple[int, ...], inv_hy: Any) -> Any:
        torch = _import_torch()
        uc = vec[flat_idx].reshape((*c_sh, self.dim))
        if self.dim == 2:
            ux, uy = uc[..., 0], uc[..., 1]
            ihy = inv_hy[:, None, None, None]
            return torch.stack(
                [
                    self._d1_fwd(ux, -1) * self.inv_hx,
                    self._d1_fwd(uy, -2) * ihy,
                    self._d1_fwd(ux, -2) * ihy + self._d1_fwd(uy, -1) * self.inv_hx,
                ],
                dim=-1,
            )
        ux, uy, uz = uc[..., 0], uc[..., 1], uc[..., 2]
        ihy = inv_hy[:, None, None, None, None, None]
        return torch.stack(
            [
                self._d1_fwd(ux, -1) * self.inv_hx,
                self._d1_fwd(uy, -3) * ihy,
                self._d1_fwd(uz, -2) * self.inv_hz,
                self._d1_fwd(uy, -2) * self.inv_hz + self._d1_fwd(uz, -3) * ihy,
                self._d1_fwd(ux, -2) * self.inv_hz + self._d1_fwd(uz, -1) * self.inv_hx,
                self._d1_fwd(ux, -3) * ihy + self._d1_fwd(uy, -1) * self.inv_hx,
            ],
            dim=-1,
        )

    def _solid_internal_t(
        self,
        u: Any,
        v: Any,
        p: Any,
        s_C: Any,
        s_Cv: Any | None,
        s_alpha_B: Any,
        s_alpha_B_voigt: Any | None,
    ) -> Any:
        torch = _import_torch()
        if self.n_s_rows == 0:
            return torch.zeros((0, self.dim), dtype=self.t_dtype, device=self.t_device)
        c_sh = self._cell_shape_s
        C_exp = self._expand_y(s_C)
        eps_u = self._strain_cell_t(u, self._s_flat_idx, c_sh, self._s_inv_hy)
        has_sp_stiff = self.mf.beta_sp > 0.0 and self.model.has_stiffness_sponge
        if s_Cv is not None or has_sp_stiff:
            eps_v = self._strain_cell_t(v, self._s_flat_idx, c_sh, self._s_inv_hy)
            eps_eff = (
                eps_u + (self.mf.beta_sp * self._s_gsp.unsqueeze(-1)) * eps_v
                if has_sp_stiff
                else eps_u
            )
            sig = torch.sum(C_exp * eps_eff.unsqueeze(-2), dim=-1)
            if s_Cv is not None:
                sig = sig + torch.sum(self._expand_y(s_Cv) * eps_v.unsqueeze(-2), dim=-1)
        else:
            sig = torch.sum(C_exp * eps_u.unsqueeze(-2), dim=-1)
        if self.n_p_rows > 0:
            p_on_s = p[self._sp_flat_idx].reshape(c_sh)
            if s_alpha_B_voigt is not None:
                sig = sig - self._expand_y(s_alpha_B_voigt) * p_on_s.unsqueeze(-1)
            else:
                ab_p = self._expand_y(s_alpha_B) * p_on_s
                sig = sig - ab_p.unsqueeze(-1) * self._normal_voigt_mask

        wsig = sig * self._s_vol.unsqueeze(-1)
        if self.dim == 2:
            ihy = self._s_inv_hy[:, None, None, None]
            fx = self._d1_adj(wsig[..., 0], -1) * self.inv_hx + self._d1_adj(wsig[..., 2], -2) * ihy
            fy = self._d1_adj(wsig[..., 2], -1) * self.inv_hx + self._d1_adj(wsig[..., 1], -2) * ihy
            res = self._scatter_s_vec(torch.stack([fx, fy], dim=-1))
        else:
            ihy = self._s_inv_hy[:, None, None, None, None, None]
            fx = (
                self._d1_adj(wsig[..., 0], -1) * self.inv_hx
                + self._d1_adj(wsig[..., 5], -3) * ihy
                + self._d1_adj(wsig[..., 4], -2) * self.inv_hz
            )
            fy = (
                self._d1_adj(wsig[..., 5], -1) * self.inv_hx
                + self._d1_adj(wsig[..., 1], -3) * ihy
                + self._d1_adj(wsig[..., 3], -2) * self.inv_hz
            )
            fz = (
                self._d1_adj(wsig[..., 4], -1) * self.inv_hx
                + self._d1_adj(wsig[..., 3], -3) * ihy
                + self._d1_adj(wsig[..., 2], -2) * self.inv_hz
            )
            res = self._scatter_s_vec(torch.stack([fx, fy, fz], dim=-1))

        if self.mf.sf_interfaces:
            n_plane = self.mf.Nz * self.mf.Nx
            p_rows = p.reshape(self.mf.Ny_f, n_plane)
            add_y = torch.zeros((self.mf.Ny_s, n_plane), dtype=self.t_dtype, device=self.t_device)
            for s_r, p_r, sign_y in self.mf.sf_interfaces:
                add_y[s_r] = add_y[s_r] + sign_y * self._w_area_flat * p_rows[p_r]
            delta = torch.zeros_like(res)
            delta[:, 1] = add_y.reshape(-1)
            res = res + delta
        return res

    def _biot_div_v_t(self, v: Any, p_alpha_B: Any, p_alpha_B_voigt: Any | None) -> Any:
        torch = _import_torch()
        if self.n_p_rows == 0:
            return torch.zeros((0,), dtype=self.t_dtype, device=self.t_device)
        out = torch.zeros((self.model.n_pressure_nodes,), dtype=self.t_dtype, device=self.t_device)
        if self.n_s_rows > 0:
            c_sh = self._cell_shape_p
            if p_alpha_B_voigt is not None:
                eps_v = self._strain_cell_t(v, self._ps_flat_idx, c_sh, self._p_inv_hy)
                ab_eps = torch.sum(self._expand_y(p_alpha_B_voigt) * eps_v, dim=-1)
                out = self._scatter_p_scalar(self._p_vol * ab_eps)
            else:
                vc = v[self._ps_flat_idx].reshape((*c_sh, self.dim))
                if self.dim == 2:
                    div_v = (
                        self._d1_fwd(vc[..., 0], -1) * self.inv_hx
                        + self._d1_fwd(vc[..., 1], -2) * self._p_inv_hy[:, None, None, None]
                    )
                else:
                    ihy = self._p_inv_hy[:, None, None, None, None, None]
                    div_v = (
                        self._d1_fwd(vc[..., 0], -1) * self.inv_hx
                        + self._d1_fwd(vc[..., 1], -3) * ihy
                        + self._d1_fwd(vc[..., 2], -2) * self.inv_hz
                    )
                out = self._scatter_p_scalar(self._p_vol * self._expand_y(p_alpha_B) * div_v)
        if self.mf.sf_interfaces and self.n_s_rows > 0:
            n_plane = self.mf.Nz * self.mf.Nx
            v_rows = v.reshape(self.mf.Ny_s, n_plane, self.dim)
            sub_p = torch.zeros((self.mf.Ny_f, n_plane), dtype=self.t_dtype, device=self.t_device)
            for s_r, p_r, sign_y in self.mf.sf_interfaces:
                sub_p[p_r] = sub_p[p_r] + sign_y * self._w_area_flat * v_rows[s_r, :, 1]
            out = out - sub_p.reshape(-1)
        return out

    def _sample_t(self, u: Any, v_avg: Any, p: Any, q_avg: Any, phi_sens: Any | None) -> Any:
        obs = self.observable
        dim = self.dim
        if obs == "displacement":
            assert self._S_u_t is not None
            return _spmm_vec(self._S_u_t, u.reshape(-1)).reshape(self.n_sensors, dim)
        if obs == "velocity":
            assert self._S_u_t is not None
            return _spmm_vec(self._S_u_t, v_avg.reshape(-1)).reshape(self.n_sensors, dim)
        if obs == "pressure":
            assert self._S_p_t is not None
            return _spmm_vec(self._S_p_t, p)
        torch = _import_torch()
        assert self._S_q_t is not None
        qf = q_avg.reshape(-1, dim)
        q_s = torch.stack([_spmm_vec(self._S_q_t, qf[:, d]) for d in range(dim)], dim=-1)
        if obs == "darcy_velocity":
            return q_s
        if self._sensor_is_poro_any and self._sensor_is_poro_t is not None:
            assert self._S_u_t is not None and phi_sens is not None
            v_s = _spmm_vec(self._S_u_t, v_avg.reshape(-1)).reshape(self.n_sensors, dim)
            return torch.where(
                self._sensor_is_poro_t.unsqueeze(-1), v_s + q_s / phi_sens.unsqueeze(-1), q_s
            )
        return q_s

    def _to_param_tensor(self, val: Any | None, n_reg: int, default_val: float = 1.0) -> Any:
        torch = _import_torch()
        if val is None:
            return torch.full((n_reg,), default_val, dtype=self.t_dtype, device=self.t_device)
        t = val if isinstance(val, torch.Tensor) else torch.as_tensor(val)
        t = t.to(device=self.t_device, dtype=self.t_dtype)
        if t.ndim == 0:
            return t.expand(n_reg)
        if t.numel() == 1 and n_reg > 1:
            return t.reshape(1).expand(n_reg)
        return t.reshape(n_reg)

    def _to_param_2d(self, val: Any, n_reg: int, width: int) -> Any:
        torch = _import_torch()
        t = val if isinstance(val, torch.Tensor) else torch.as_tensor(val)
        t = t.to(device=self.t_device, dtype=self.t_dtype)
        if t.ndim == 1 and t.numel() == width:
            return t.unsqueeze(0).expand(n_reg, width)
        return t.reshape(n_reg, width)

    def _resolve_elasticity_mode(
        self,
        stiffness_scale: Any | None,
        lame_scale: Any | None,
        lame_params: Any | None,
        voigt_scale: Any | None,
        voigt_C: Any | None,
    ) -> tuple[str, Any]:
        """Validate mutually exclusive elasticity inputs and return ``(mode, tensor)``."""
        provided = [
            (name, val)
            for name, val in (
                ("stiffness_scale", stiffness_scale),
                ("lame_scale", lame_scale),
                ("lame_params", lame_params),
                ("voigt_scale", voigt_scale),
                ("voigt_C", voigt_C),
            )
            if val is not None
        ]
        if len(provided) > 1:
            names = [n for n, _ in provided]
            raise ValueError(f"Specify at most one elasticity parameterization, got {names}")
        if not provided:
            return "stiffness_scale", self._to_param_tensor(None, self.n_solid_regions, 1.0)
        mode, val = provided[0]
        if mode == "stiffness_scale":
            return mode, self._to_param_tensor(val, self.n_solid_regions, 1.0)
        if mode in ("lame_scale", "lame_params"):
            if not all(self._sreg_iso):
                bad = [
                    str(r["name"])
                    for r, is_iso in zip(self.solid_regions, self._sreg_iso, strict=True)
                    if not is_iso
                ]
                raise ValueError(
                    f"{mode!r} requires isotropic solid/poroelastic frames; anisotropic region(s) "
                    f"{bad} must use 'stiffness_scale', 'voigt_scale', or 'voigt_C'."
                )
            return mode, self._to_param_2d(val, self.n_solid_regions, 2)
        return mode, self._to_param_2d(val, self.n_solid_regions, self.n_voigt)

    def _build_thermal_t(
        self,
        th_by_gf: list[list[tuple[int, Any]]],
        s_phi: Any,
        s_fbulk: Any,
        half_dt: float,
        n_p: int,
    ) -> tuple[Any, list[tuple[Any, Any, Any, Any]]]:
        """Build differentiable Crank-Nicolson thermal relaxation coefficients."""
        torch = _import_torch()
        D_th = torch.zeros((n_p,), dtype=self.t_dtype, device=self.t_device)
        groups_t: list[tuple[Any, Any, Any, Any]] = []
        for g_i in range(self.n_th_groups):
            m_g = torch.zeros((n_p,), dtype=self.t_dtype, device=self.t_device)
            for fi, m_base in th_by_gf[g_i]:
                # c_th = phi * (gamma - 1) / (gamma * P0) scales as s_phi / s_fbulk!
                m_g = m_g + (s_phi[fi] / s_fbulk[fi]) * m_base
            w_g64 = self._th_weights_t64[g_i]
            th_g64 = self._th_poles_t64[g_i]
            ht = float(half_dt) * th_g64
            c_k = 1.0 / (1.0 + ht)
            a_k = ((1.0 - ht) * c_k).to(dtype=self.t_dtype)
            b_k = (ht * c_k).to(dtype=self.t_dtype)
            wt_c = (w_g64 * th_g64 * c_k).to(dtype=self.t_dtype)
            D_th = D_th + m_g * torch.sum(wt_c)
            groups_t.append((m_g, wt_c, a_k, b_k))
        return D_th, groups_t

    def _validate_poro_trial(
        self,
        el_mode: str,
        el_val: Any,
        s_dens: Any,
        s_damp: Any,
        s_fbulk: Any,
        s_fdens: Any,
        s_phi: Any,
        s_alpha: Any,
        s_kgrain: Any,
        src_tensors: tuple[Any | None, ...],
    ) -> str | None:
        """Return error message if trial parameters violate positivity, SPD, or stability bounds."""
        import torch

        def _np(t: Any) -> np.ndarray:
            return np.asarray(t.detach().to(device="cpu", dtype=torch.float64).numpy())

        for st in src_tensors:
            if st is not None and not np.all(np.isfinite(_np(st))):
                return "Non-finite source_waveform"

        dens_np = _np(s_dens)
        damp_np = _np(s_damp)
        fbulk_np = _np(s_fbulk)
        fdens_np = _np(s_fdens)
        phi_np = _np(s_phi)
        alpha_np = _np(s_alpha)
        kg_np = _np(s_kgrain)

        for label, arr, strict_pos in (
            ("density_scale", dens_np, True),
            ("damping_scale", damp_np, False),
            ("fluid_bulk_scale", fbulk_np, True),
            ("fluid_density_scale", fdens_np, True),
            ("porosity_scale", phi_np, True),
            ("tortuosity_scale", alpha_np, True),
            ("grain_bulk_scale", kg_np, True),
        ):
            if arr.size > 0:
                if not np.all(np.isfinite(arr)):
                    return f"Non-finite {label}"
                if strict_pos and np.any(arr <= 0.0):
                    return f"{label} must be strictly positive"
                if not strict_pos and np.any(arr < 0.0):
                    return f"{label} must be non-negative"

        # Check physical porosity < 1 on poroelastic regions
        for fi, is_po in enumerate(self._freg_is_po_host):
            if is_po and float(self._freg_phi0_max_np[fi]) * float(phi_np[fi]) >= 1.0 - 1e-12:
                return f"Trial porosity in region {fi} must remain strictly < 1.0"

        el_np = _np(el_val)
        if el_np.size > 0 and not np.all(np.isfinite(el_np)):
            return f"Non-finite {el_mode}"

        eff_stiff_by_sr = [1.0] * self.n_solid_regions
        pairs = _VOIGT_PAIRS_2D if self.dim == 2 else _VOIGT_PAIRS_3D
        C_tr_by_sr: list[np.ndarray | None] = [None] * self.n_solid_regions
        for ri in range(self.n_solid_regions):
            if el_mode == "stiffness_scale":
                sc_r = float(el_np[ri])
                if sc_r <= 0.0:
                    return f"Non-positive stiffness_scale in solid region {ri}"
                eff_stiff_by_sr[ri] = sc_r
            elif el_mode in ("lame_scale", "lame_params"):
                lam_r = (
                    float(self._sreg_lam0_np[ri]) * float(el_np[ri, 0])
                    if el_mode == "lame_scale"
                    else float(el_np[ri, 0])
                )
                mu_r = (
                    float(self._sreg_mu0_np[ri]) * float(el_np[ri, 1])
                    if el_mode == "lame_scale"
                    else float(el_np[ri, 1])
                )
                if mu_r <= 0.0 or (3.0 * lam_r + 2.0 * mu_r) <= 0.0:
                    return f"Non-positive-definite Lame parameters in solid region {ri}"
                C_tr = np.zeros((self.nv, self.nv), dtype=np.float64)
                for i_d in range(self.dim):
                    for j_d in range(self.dim):
                        C_tr[i_d, j_d] = lam_r + (2.0 * mu_r if i_d == j_d else 0.0)
                for s_d in range(self.dim, self.nv):
                    C_tr[s_d, s_d] = mu_r
                C_tr_by_sr[ri] = C_tr
                inv_sq = self._sreg_C0_inv_sqrt[ri]
                gen_ev = np.linalg.eigvalsh(inv_sq @ C_tr @ inv_sq)
                eff_stiff_by_sr[ri] = max(float(gen_ev[-1]), 0.0)
            else:
                C_tr = np.zeros((self.nv, self.nv), dtype=np.float64)
                C0_r = self._sreg_C0_np[ri]
                for k_i, (vi, vj) in enumerate(pairs):
                    val_k = (
                        float(C0_r[vi, vj]) * float(el_np[ri, k_i])
                        if el_mode == "voigt_scale"
                        else float(el_np[ri, k_i])
                    )
                    C_tr[vi, vj] = val_k
                    C_tr[vj, vi] = val_k
                if float(np.linalg.eigvalsh(C_tr)[0]) <= 0.0:
                    return f"Non-positive-definite Voigt tensor in solid region {ri}"
                C_tr_by_sr[ri] = C_tr
                inv_sq = self._sreg_C0_inv_sqrt[ri]
                gen_ev = np.linalg.eigvalsh(inv_sq @ C_tr @ inv_sq)
                eff_stiff_by_sr[ri] = max(float(gen_ev[-1]), 0.0)

        omega_sq_boost = 1.0
        gamma_boost = 1.0
        # Pure elastic solid regions
        for ri in range(self.n_solid_regions):
            if self._sreg_to_freg[ri] < 0:
                s_dn = float(dens_np[ri])
                s_dp = float(damp_np[ri])
                eff_r = max(eff_stiff_by_sr[ri], 1.0)
                omega_sq_boost = max(omega_sq_boost, eff_r / max(s_dn, 1e-12))
                gamma_boost = max(gamma_boost, max(s_dp, eff_r, 1.0) / max(s_dn, 1e-12))

        # Pure acoustic & poroelastic fluid/coupled regions (exact positivity & local speed bounds)
        for fi, is_po in enumerate(self._freg_is_po_host):
            s_fb = float(fbulk_np[fi])
            s_fd = float(fdens_np[fi])
            if not is_po:
                omega_sq_boost = max(omega_sq_boost, max(s_fb, 1.0) / max(min(s_fd, 1.0), 1e-12))
                continue
            sr = self._freg_to_sreg[fi]
            s_dn = float(dens_np[sr])
            s_dp = float(damp_np[sr])
            s_ph = float(phi_np[fi])
            s_al = float(alpha_np[fi])
            s_kg = float(kg_np[fi])
            eff_r_base = max(eff_stiff_by_sr[sr], 1.0)
            for ep in self._freg_po_endpoints[fi]:
                phi_tr = ep["phi0"] * s_ph
                alpha_min_tr = ep["alpha_min0"] * s_al
                rho_hat_tr = (1.0 - phi_tr) * (ep["rho_s0"] * s_dn) + phi_tr * (
                    ep["rho_f0"] * s_fd
                ) * (1.0 - 1.0 / alpha_min_tr)
                if not math.isfinite(rho_hat_tr) or rho_hat_tr <= 0.0:
                    return (
                        f"Trial parameters yield non-positive effective mass rho_hat={rho_hat_tr:g} "
                        f"in poroelastic region {fi}"
                    )
                if el_mode == "stiffness_scale":
                    eff_ep = eff_r_base
                    kb_tr = ep["Kb0"] * float(el_np[sr])
                elif el_mode == "lame_scale":
                    lam_ep = ep["lam0"] * float(el_np[sr, 0])
                    mu_ep = ep["mu0"] * float(el_np[sr, 1])
                    if mu_ep <= 0.0 or (3.0 * lam_ep + 2.0 * mu_ep) <= 0.0:
                        return f"Non-positive-definite Lame parameters in solid region {sr}"
                    C_ep_tr = np.zeros((self.nv, self.nv), dtype=np.float64)
                    for i_d in range(self.dim):
                        for j_d in range(self.dim):
                            C_ep_tr[i_d, j_d] = lam_ep + (2.0 * mu_ep if i_d == j_d else 0.0)
                    for s_d in range(self.dim, self.nv):
                        C_ep_tr[s_d, s_d] = mu_ep
                    inv_sq_ep = ep["C0_inv_sqrt"]
                    eff_ep = max(
                        float(np.linalg.eigvalsh(inv_sq_ep @ C_ep_tr @ inv_sq_ep)[-1]), 1.0
                    )
                    kb_tr = lam_ep + (2.0 / 3.0) * mu_ep
                elif el_mode == "lame_params":
                    C_tr_s = C_tr_by_sr[sr]
                    assert C_tr_s is not None
                    inv_sq_ep = ep["C0_inv_sqrt"]
                    eff_ep = max(float(np.linalg.eigvalsh(inv_sq_ep @ C_tr_s @ inv_sq_ep)[-1]), 1.0)
                    kb_tr = float(el_np[sr, 0]) + (2.0 / 3.0) * float(el_np[sr, 1])
                elif el_mode == "voigt_scale":
                    C_ep_tr = np.zeros((self.nv, self.nv), dtype=np.float64)
                    C_ep0 = ep["C0"]
                    for k_i, (vi, vj) in enumerate(pairs):
                        val_k = float(C_ep0[vi, vj]) * float(el_np[sr, k_i])
                        C_ep_tr[vi, vj] = val_k
                        C_ep_tr[vj, vi] = val_k
                    if float(np.linalg.eigvalsh(C_ep_tr)[0]) <= 0.0:
                        return f"Non-positive-definite Voigt tensor in solid region {sr}"
                    inv_sq_ep = ep["C0_inv_sqrt"]
                    eff_ep = max(
                        float(np.linalg.eigvalsh(inv_sq_ep @ C_ep_tr @ inv_sq_ep)[-1]), 1.0
                    )
                    kb_tr = _kb_from_C_np(C_ep_tr, self.dim)
                else:
                    C_tr_s = C_tr_by_sr[sr]
                    assert C_tr_s is not None
                    inv_sq_ep = ep["C0_inv_sqrt"]
                    eff_ep = max(float(np.linalg.eigvalsh(inv_sq_ep @ C_tr_s @ inv_sq_ep)[-1]), 1.0)
                    kb_tr = _kb_from_C_np(C_tr_s, self.dim)

                inv_Kg_tr = ep["inv_Kg0"] / s_kg
                if inv_Kg_tr > 0.0 and kb_tr * inv_Kg_tr >= 1.0:
                    return (
                        f"Trial drained bulk modulus Kb={kb_tr:g} must remain strictly less than "
                        f"trial grain bulk modulus in poroelastic region {fi}"
                    )
                inv_M_tr = (1.0 - phi_tr - kb_tr * inv_Kg_tr) * inv_Kg_tr + phi_tr / (
                    ep["Kf0"] * s_fb
                )
                if not math.isfinite(inv_M_tr) or inv_M_tr <= 0.0:
                    return (
                        f"Trial parameters yield non-positive Biot storage compliance 1/M={inv_M_tr:g} "
                        f"in poroelastic region {fi}"
                    )

                eff_r = max(eff_r_base, eff_ep)
                rho_ratio = max(min(rho_hat_tr / ep["rho_hat0"], 1.0), 1e-12)
                m_ratio = max(min((s_al * s_fd) / s_ph, 1.0), 1e-12)
                M_boost = max(ep["inv_M0"] / inv_M_tr, 1.0)
                omega_sq_boost = max(omega_sq_boost, eff_r / rho_ratio, M_boost / m_ratio)
                gamma_boost = max(gamma_boost, max(s_dp, eff_r, 1.0) / rho_ratio)

        omega_trial = self._omega_0 * math.sqrt(omega_sq_boost)
        gamma_trial = self._gamma_0 * gamma_boost
        if omega_trial > 0.0 or gamma_trial > 0.0:
            dt_lim_trial = 4.0 / (
                math.sqrt(gamma_trial * gamma_trial + 4.0 * omega_trial * omega_trial) + gamma_trial
            )
            if self.dt > dt_lim_trial * (1.0 + 1e-12):
                return (
                    f"Trial parameters violate poroelastic explicit stability: "
                    f"fixed dt={self.dt:.4e} > trial dt_limit={dt_lim_trial:.4e}"
                )
        return None

    def forward(
        self,
        *,
        stiffness_scale: Any | None = None,
        lame_scale: Any | None = None,
        lame_params: Any | None = None,
        voigt_scale: Any | None = None,
        voigt_C: Any | None = None,
        density_scale: Any | None = None,
        damping_scale: Any | None = None,
        fluid_bulk_scale: Any | None = None,
        fluid_density_scale: Any | None = None,
        source_waveform: Any | None = None,
        porosity_scale: Any | None = None,
        tortuosity_scale: Any | None = None,
        grain_bulk_scale: Any | None = None,
    ) -> Any:
        """Differentiable checkpointed Biot poroelastic forward pass returning PyTorch tensor."""
        torch = _import_torch()
        from torch.utils.checkpoint import checkpoint

        el_mode, el_val = self._resolve_elasticity_mode(
            stiffness_scale, lame_scale, lame_params, voigt_scale, voigt_C
        )
        s_dens = self._to_param_tensor(density_scale, self.n_solid_regions, 1.0)
        s_damp = self._to_param_tensor(damping_scale, self.n_solid_regions, 1.0)
        s_fbulk = self._to_param_tensor(fluid_bulk_scale, self.n_fluid_regions, 1.0)
        s_fdens = self._to_param_tensor(fluid_density_scale, self.n_fluid_regions, 1.0)
        s_phi = self._to_param_tensor(porosity_scale, self.n_fluid_regions, 1.0)
        s_alpha = self._to_param_tensor(tortuosity_scale, self.n_fluid_regions, 1.0)
        s_kgrain = self._to_param_tensor(grain_bulk_scale, self.n_fluid_regions, 1.0)

        def _src_t(base: np.ndarray | None, override: Any | None, length: int) -> Any | None:
            if base is None:
                return None
            if override is not None:
                t = override if isinstance(override, torch.Tensor) else torch.as_tensor(override)
                if t.ndim != 1:
                    raise ValueError(
                        f"source_waveform must be a 1D tensor or sequence, got shape {tuple(t.shape)}"
                    )
                t = t.to(device=self.t_device, dtype=self.t_dtype)
                if t.numel() < self.n_steps:
                    raise ValueError(
                        f"source_waveform length {t.numel()} is shorter than n_steps={self.n_steps}"
                    )
                if t.numel() >= length:
                    return t[:length]
                # length == n_steps + 1 with exact n_steps waveform: hold final sample for half-kick
                return torch.cat([t, t[-1:]])
            return torch.as_tensor(base, dtype=self.t_dtype, device=self.t_device)

        s_u_t = _src_t(
            self._s_u_base, source_waveform if self._F_u is not None else None, self.n_steps + 1
        )
        s_p_t = _src_t(
            self._s_p_base,
            source_waveform if (self._F_p is not None and self._F_u is None) else None,
            self.n_steps,
        )
        s_pdir_t = _src_t(
            self._s_pdir_base,
            source_waveform
            if (self._pdir_idx is not None and self._F_u is None and self._F_p is None)
            else None,
            self.n_steps + 1,
        )

        err_msg = self._validate_poro_trial(
            el_mode,
            el_val,
            s_dens,
            s_damp,
            s_fbulk,
            s_fdens,
            s_phi,
            s_alpha,
            s_kgrain,
            (s_u_t, s_p_t, s_pdir_t),
        )
        if err_msg is not None:
            if self.out_of_box_mode == "raise":
                raise StabilityBoundError(err_msg)
            return _make_oob_sentinel(
                self.out_of_box_mode,
                self._out_shape,
                self.t_dtype,
                self.t_device,
                [
                    el_val,
                    s_dens,
                    s_damp,
                    s_fbulk,
                    s_fdens,
                    s_phi,
                    s_alpha,
                    s_kgrain,
                    s_u_t,
                    s_p_t,
                    s_pdir_t,
                ],
            )

        if not self.is_structured:
            out = self._forward_unstructured(
                el_mode,
                el_val,
                s_dens,
                s_damp,
                s_fbulk,
                s_fdens,
                s_phi,
                s_alpha,
                s_kgrain,
                s_u_t,
                s_p_t,
                s_pdir_t,
                checkpoint,
            )
        else:
            out = self._forward_structured(
                el_mode,
                el_val,
                s_dens,
                s_damp,
                s_fbulk,
                s_fdens,
                s_phi,
                s_alpha,
                s_kgrain,
                s_u_t,
                s_p_t,
                s_pdir_t,
                checkpoint,
            )
        if not bool(torch.isfinite(out).all()):
            raise NonFiniteStateError("Non-finite output in poroelastic autograd forward pass")
        return out

    # ------------------------------------------------------------------
    # Structured forward pass (2D & 3D, isotropic/anisotropic/graded/JCA)
    # ------------------------------------------------------------------
    def _forward_structured(
        self,
        el_mode: str,
        el_val: Any,
        s_dens: Any,
        s_damp: Any,
        s_fbulk: Any,
        s_fdens: Any,
        s_phi: Any,
        s_alpha: Any,
        s_kgrain: Any,
        s_u_t: Any | None,
        s_p_t: Any | None,
        s_pdir_t: Any | None,
        checkpoint: Any,
    ) -> Any:
        torch = _import_torch()
        tiny = float(torch.finfo(self.t_dtype).tiny)
        dt_f = float(self.dt)
        half_dt = 0.5 * dt_f
        n_s = self.model.n_solid_nodes
        n_p = self.model.n_pressure_nodes

        # Build per-(s_row, a_y, nv, nv) drained elasticity tensor s_C, per-row Kb, and per-region Kb
        s_Kb_reg_for_rad: Any | None = None
        if el_mode == "stiffness_scale":
            s_st_r = el_val[self._s_row_sreg]
            s_C = self._s_C0 * s_st_r[:, None, None, None]
            s_Kb = self._s_Kb0 * s_st_r[:, None]
            p_sreg_safe = torch.clamp(self._p_row_sreg, min=0)
            p_Kb = self._p_Kb0 * el_val[p_sreg_safe][:, None]
            if self.n_solid_regions > 0:
                s_Kb_reg_for_rad = _kb_from_C_t(self._sreg_C0 * el_val[:, None, None], self.dim)
        elif el_mode == "lame_scale":
            ls_r = el_val[self._s_row_sreg]  # (n_s_rows, 2)
            lam_s = self._s_lam0 * ls_r[:, 0:1]
            mu_s = self._s_mu0 * ls_r[:, 1:2]
            s_C = _lame_to_voigt_t(lam_s, mu_s, self.dim)
            s_Kb = lam_s + (2.0 / 3.0) * mu_s
            p_s_idx = torch.clamp(self._p_to_s_row, min=0)
            p_Kb = torch.where(self._p_to_s_row[:, None] >= 0, s_Kb[p_s_idx], self._p_Kb0)
            if self.n_solid_regions > 0:
                s_Kb_reg_for_rad = (
                    self._sreg_lam0 * el_val[:, 0] + (2.0 / 3.0) * self._sreg_mu0 * el_val[:, 1]
                )
        elif el_mode == "lame_params":
            lp_r = el_val[self._s_row_sreg]  # (n_s_rows, 2)
            lam_s = lp_r[:, 0:1].expand_as(self._s_lam0)
            mu_s = lp_r[:, 1:2].expand_as(self._s_mu0)
            s_C = _lame_to_voigt_t(lam_s, mu_s, self.dim)
            s_Kb = lam_s + (2.0 / 3.0) * mu_s
            p_s_idx = torch.clamp(self._p_to_s_row, min=0)
            p_Kb = torch.where(self._p_to_s_row[:, None] >= 0, s_Kb[p_s_idx], self._p_Kb0)
            if self.n_solid_regions > 0:
                s_Kb_reg_for_rad = el_val[:, 0] + (2.0 / 3.0) * el_val[:, 1]
        elif el_mode == "voigt_scale":
            vs_r = el_val[self._s_row_sreg]  # (n_s_rows, n_voigt)
            v0 = _mat_to_voigt_vec_t(self._s_C0, self.dim)  # (n_s_rows, p1, n_voigt)
            s_C = _voigt_vec_to_mat_t(v0 * vs_r[:, None, :], self.dim)
            s_Kb = _kb_from_C_t(s_C, self.dim)
            p_s_idx = torch.clamp(self._p_to_s_row, min=0)
            p_Kb = torch.where(self._p_to_s_row[:, None] >= 0, s_Kb[p_s_idx], self._p_Kb0)
            if self.n_solid_regions > 0:
                v0_reg = _mat_to_voigt_vec_t(self._sreg_C0, self.dim)
                s_Kb_reg_for_rad = _kb_from_C_t(
                    _voigt_vec_to_mat_t(v0_reg * el_val, self.dim), self.dim
                )
        else:  # voigt_C
            vc_r = el_val[self._s_row_sreg]  # (n_s_rows, n_voigt)
            s_C = _voigt_vec_to_mat_t(
                vc_r[:, None, :].expand(self.n_s_rows, self.p1, self.n_voigt), self.dim
            )
            s_Kb = _kb_from_C_t(s_C, self.dim)
            p_s_idx = torch.clamp(self._p_to_s_row, min=0)
            p_Kb = torch.where(self._p_to_s_row[:, None] >= 0, s_Kb[p_s_idx], self._p_Kb0)
            if self.n_solid_regions > 0:
                s_Kb_reg_for_rad = _kb_from_C_t(_voigt_vec_to_mat_t(el_val, self.dim), self.dim)

        s_dn_r = s_dens[self._s_row_sreg]
        s_dp_r = s_damp[self._s_row_sreg]
        s_freg_safe = torch.clamp(self._s_row_freg, min=0)
        s_fd_r = s_fdens[s_freg_safe]
        s_ph_r = s_phi[s_freg_safe]
        s_kg_r = s_kgrain[s_freg_safe]
        s_Cv = (self._s_Cv0 * s_dp_r[:, None, None, None]) if self._s_Cv0 is not None else None

        is_po_s = self._s_is_po[:, None]
        phi_s = self._s_phi0 * s_ph_r[:, None]
        rho_s_eff = (1.0 - phi_s) * (self._s_rho_s0 * s_dn_r[:, None]) + phi_s * (
            self._s_rho_f0 * s_fd_r[:, None]
        )
        s_rho = torch.where(is_po_s, rho_s_eff, self._s_rho_row0 * s_dn_r[:, None])
        inv_Kg_s = self._s_inv_Kg0 / s_kg_r[:, None]
        s_alpha_B = torch.where(is_po_s, 1.0 - s_Kb * inv_Kg_s, self._s_alphaB_row0)

        p_fb_r = s_fbulk[self._p_row_freg]
        p_fd_r = s_fdens[self._p_row_freg]
        p_ph_r = s_phi[self._p_row_freg]
        p_al_r = s_alpha[self._p_row_freg]
        p_kg_r = s_kgrain[self._p_row_freg]
        p_sreg_safe = torch.clamp(self._p_row_sreg, min=0)
        p_dp_r = s_damp[p_sreg_safe]

        is_po_p = self._p_is_po[:, None]
        phi_p = self._p_phi0 * p_ph_r[:, None]
        alpha_p = self._p_alpha0 * p_al_r[:, None]
        Kf_p = self._p_Kf0 * p_fb_r[:, None]
        inv_Kg_p = self._p_inv_Kg0 / p_kg_r[:, None]
        rho_f_p = self._p_rho_f0 * p_fd_r[:, None]

        inv_M_po = (1.0 - phi_p - p_Kb * inv_Kg_p) * inv_Kg_p + phi_p / torch.clamp(Kf_p, min=tiny)
        inv_M_fl = self._p_inv_M0 / p_fb_r[:, None]
        p_inv_M = torch.where(is_po_p, inv_M_po, inv_M_fl)
        p_alpha_B = torch.where(is_po_p, 1.0 - p_Kb * inv_Kg_p, self._p_alphaB_row0)
        p_rho_f = torch.where(is_po_p, rho_f_p, self._p_rho_f_row0)

        if self.has_aniso_ab:
            s_ab_v_an = _alpha_B_voigt_t(s_C, inv_Kg_s, self.dim)
            s_ab_v_sc = s_alpha_B.unsqueeze(-1) * self._normal_voigt_mask
            s_ab_v = torch.where(self._s_aniso_bw[:, None, None], s_ab_v_an, s_ab_v_sc)
            p_s_idx_safe = torch.clamp(self._p_to_s_row, min=0)
            p_ab_v_sc = p_alpha_B.unsqueeze(-1) * self._normal_voigt_mask
            s_alpha_B_voigt: Any | None = s_ab_v
            p_alpha_B_voigt: Any | None = torch.where(
                self._p_aniso_bw[:, None, None], s_ab_v[p_s_idx_safe], p_ab_v_sc
            )
        else:
            s_alpha_B_voigt = p_alpha_B_voigt = None

        M_u_rho = self._scatter_s_scalar(self._s_vol * self._expand_y(s_rho))
        M_u_sp = (
            self._scatter_s_scalar(
                self.mf.alpha_sp * self._s_gsp * self._s_vol * self._expand_y(s_rho)
            )
            if self.mf.alpha_sp > 0.0
            else torch.zeros_like(M_u_rho)
        )
        M_p_lump = self._scatter_p_scalar(self._p_vol * self._expand_y(p_inv_M))
        D_p_sp = self._scatter_p_scalar(
            self.mf.alpha_sp * self._p_gsp * self._p_vol * self._expand_y(p_inv_M)
        )
        D_th_diag, th_groups_t = self._build_thermal_t(
            self._s_th_by_gf, s_phi, s_fbulk, half_dt, n_p
        )
        if self._s_has_rad and self.n_fluid_regions > 0:
            rad_sc = self._rad_scale_by_freg(
                s_fbulk, s_fdens, s_phi, s_alpha, s_kgrain, s_Kb_reg_for_rad
            )
            D_p_rad = torch.sum(self._s_D_p_rad_by_freg * rad_sc.unsqueeze(-1), dim=0)
        else:
            D_p_rad = self._D_p_rad_extra
        D_p_diag = D_p_sp + D_p_rad + D_th_diag

        rf_cell = self._expand_y(p_rho_f)
        aniso_p = (
            self.has_aniso_pores
            and self._p_m_vec0 is not None
            and self._p_b_vec0 is not None
            and self._p_jkd_idx_vec is not None
            and self._p_pore_R is not None
        )
        if aniso_p:
            assert (
                self._p_m_vec0 is not None
                and self._p_b_vec0 is not None
                and self._p_jkd_idx_vec is not None
                and self._p_pore_R is not None
            )
            alpha_vp = self._p_alpha_vec0 * p_al_r[:, None, None]
            p_m_vec = torch.where(
                is_po_p.unsqueeze(-1),
                alpha_vp * rho_f_p.unsqueeze(-1) / torch.clamp(phi_p.unsqueeze(-1), min=tiny),
                self._p_m_vec0 * p_fd_r[:, None, None],
            )
            p_b_vec = torch.where(
                is_po_p.unsqueeze(-1), self._p_b_vec0 * p_dp_r[:, None, None], self._p_b_vec0
            )
            m_loc_cell = self._expand_y(p_m_vec)
            b_loc_cell = self._expand_y(p_b_vec)
            if self.max_poles > 0:
                w_p64 = self._jkd_w_tab64[self._p_jkd_idx_vec]
                th_p64 = self._jkd_th_tab64[self._p_jkd_idx_vec]
                ht = float(half_dt) * th_p64
                c_k64 = 1.0 / (1.0 + ht)
                b_ac = p_b_vec.unsqueeze(-1) * (w_p64 * c_k64).to(dtype=self.t_dtype)
                b_eff_loc = self._expand_y(p_b_vec + torch.sum(b_ac, dim=-1))
                b_ac_exp = self._expand_y(b_ac)
                zeta_a_exp = self._expand_y(((1.0 - ht) * c_k64).to(dtype=self.t_dtype))
                zeta_b_exp = self._expand_y((ht * c_k64).to(dtype=self.t_dtype))
            else:
                b_eff_loc = b_loc_cell
                b_ac_exp = zeta_a_exp = zeta_b_exp = None
            d_q_loc = b_eff_loc + (self.mf.alpha_sp * self._p_gsp.unsqueeze(-1)) * m_loc_cell
            inv_m_eff_loc = 1.0 / (m_loc_cell + half_dt * d_q_loc)
            dt_inv_meff_loc = dt_f * inv_m_eff_loc
            rf_inv_meff_loc = rf_cell.unsqueeze(-1) * inv_m_eff_loc
            R_exp = (
                self._p_pore_R[:, None, None, None, :, :]
                if self.dim == 2
                else self._p_pore_R[:, None, None, None, None, None, :, :]
            )
            eye_d = torch.eye(self.dim, dtype=self.t_dtype, device=self.t_device)
            M_hat_mat = (M_u_rho + half_dt * M_u_sp)[:, None, None] * eye_d.unsqueeze(0)
            if n_s > 0 and n_p > 0 and self._poro_pt_idx.numel() > 0:
                inv_m_g = torch.sum(
                    (R_exp * inv_m_eff_loc.unsqueeze(-2)).unsqueeze(-2) * R_exp.unsqueeze(-3),
                    dim=-1,
                )
                sub_m = (
                    (self._p_vol * (rf_cell * rf_cell)).unsqueeze(-1).unsqueeze(-1) * inv_m_g
                ).reshape(-1, self.dim, self.dim)[self._poro_pt_idx]
                M_hat_mat = M_hat_mat.index_add(0, self._poro_s_target, -sub_m)
            inv_M_hat_mat = _invert_spd_batch_t(M_hat_mat, self._free_s_2d)
            R_poro = (
                torch.broadcast_to(R_exp, (*self._cell_shape_p, self.dim, self.dim)).reshape(
                    -1, self.dim, self.dim
                )[self._poro_pt_idx]
                if (n_s > 0 and n_p > 0 and self._poro_pt_idx.numel() > 0)
                else None
            )
            rf_invm_loc_poro = (
                torch.broadcast_to(rf_inv_meff_loc, (*self._cell_shape_p, self.dim)).reshape(
                    -1, self.dim
                )[self._poro_pt_idx]
                if (n_s > 0 and n_p > 0 and self._poro_pt_idx.numel() > 0)
                else None
            )
            d_q = dt_inv_meff = rf_inv_meff = inv_M_hat_eff = rf_invm_poro = None
        else:
            p_m = torch.where(
                is_po_p,
                alpha_p * rho_f_p / torch.clamp(phi_p, min=tiny),
                self._p_m0 * p_fd_r[:, None],
            )
            p_b = torch.where(is_po_p, self._p_b0 * p_dp_r[:, None], self._p_b0)
            m_cell = self._expand_y(p_m)
            b_cell = self._expand_y(p_b)
            if self.max_poles > 0:
                w_p64 = self._jkd_w_tab64[self._p_jkd_idx]
                th_p64 = self._jkd_th_tab64[self._p_jkd_idx]
                ht = float(half_dt) * th_p64
                c_k64 = 1.0 / (1.0 + ht)
                b_ac = p_b.unsqueeze(-1) * (w_p64 * c_k64).to(dtype=self.t_dtype)
                b_eff_cell = self._expand_y(p_b + torch.sum(b_ac, dim=-1))
                zeta_a = ((1.0 - ht) * c_k64).to(dtype=self.t_dtype)
                zeta_b = (ht * c_k64).to(dtype=self.t_dtype)
                if self.dim == 2:
                    b_ac_exp = b_ac[:, None, :, None, None, :]
                    zeta_a_exp = zeta_a[:, None, :, None, None, :]
                    zeta_b_exp = zeta_b[:, None, :, None, None, :]
                else:
                    b_ac_exp = b_ac[:, None, None, :, None, None, None, :]
                    zeta_a_exp = zeta_a[:, None, None, :, None, None, None, :]
                    zeta_b_exp = zeta_b[:, None, None, :, None, None, None, :]
            else:
                b_eff_cell = b_cell
                b_ac_exp = zeta_a_exp = zeta_b_exp = None

            d_q = b_eff_cell + (self.mf.alpha_sp * self._p_gsp) * m_cell
            inv_m_eff = 1.0 / (m_cell + half_dt * d_q)
            dt_inv_meff = dt_f * inv_m_eff
            rf_inv_meff = rf_cell * inv_m_eff

            M_hat_eff = M_u_rho + half_dt * M_u_sp
            if n_s > 0 and n_p > 0 and self._poro_pt_idx.numel() > 0:
                sub_eff = (self._p_vol * (rf_cell * rf_cell) * inv_m_eff).reshape(-1)[
                    self._poro_pt_idx
                ]
                M_hat_eff = M_hat_eff.index_add(0, self._poro_s_target, -sub_eff)
            inv_M_hat_eff = (
                torch.where(
                    M_hat_eff > 0.0,
                    1.0 / torch.clamp(M_hat_eff, min=tiny),
                    torch.zeros_like(M_hat_eff),
                ).unsqueeze(-1)
                * self._free_s_2d
            )
            rf_invm_poro = (
                torch.broadcast_to(rf_inv_meff, self._cell_shape_p).reshape(-1)[self._poro_pt_idx]
                if (n_s > 0 and n_p > 0 and self._poro_pt_idx.numel() > 0)
                else None
            )
            d_q_loc = dt_inv_meff_loc = R_exp = inv_M_hat_mat = R_poro = rf_invm_loc_poro = None

        p_den = M_p_lump + half_dt * D_p_diag
        p_decay = (
            torch.where(
                p_den > 0.0,
                (M_p_lump - half_dt * D_p_diag) / torch.clamp(p_den, min=tiny),
                torch.zeros_like(p_den),
            )
            * self._free_p_1d
        )
        p_scale = (
            torch.where(p_den > 0.0, dt_f / torch.clamp(p_den, min=tiny), torch.zeros_like(p_den))
            * self._free_p_1d
        )

        imp_pairs = []
        if self.mf.imp_interfaces:
            n_plane = self.mf.Nz * self.mf.Nx
            for pa_r, pb_r, ks in self.mf.imp_interfaces:
                ia = torch.arange(n_plane, dtype=torch.int64, device=self.t_device) + pa_r * n_plane
                ib = torch.arange(n_plane, dtype=torch.int64, device=self.t_device) + pb_r * n_plane
                wk = ks * self._w_area_flat
                fa = self._free_p_1d[ia]
                fb = self._free_p_1d[ib]
                caa, cab, cbb, h_dt, c_pa0, c_pb0 = _imp_2x2_coeffs_t(
                    M_p_lump[ia], M_p_lump[ib], D_p_diag[ia], D_p_diag[ib], wk, fa, fb, half_dt
                )
                lift_a: Any | None = None
                lift_b: Any | None = None
                if self._s_pdir_unit_t is not None:
                    lift_a = (h_dt * (1.0 - fb)) * self._s_pdir_unit_t[ib]
                    lift_b = (h_dt * (1.0 - fa)) * self._s_pdir_unit_t[ia]
                imp_pairs.append((ia, ib, caa, cab, cbb, h_dt, c_pa0, c_pb0, lift_a, lift_b))

        w_rf_poro = (
            (self._p_vol * rf_cell).reshape(-1)[self._poro_pt_idx]
            if (n_s > 0 and n_p > 0 and self._poro_pt_idx.numel() > 0)
            else None
        )
        phi_sens = (
            self._sensor_phi_base * s_phi[self._sensor_freg_t]
            if (self._sensor_phi_base is not None and self._sensor_freg_t is not None)
            else None
        )

        def _kick(
            step_i: int, u_s: Any, v_s: Any, p_s: Any, q_s: Any, z_s: Any, upd_z: bool
        ) -> tuple[Any, Any, Any]:
            if n_s > 0:
                ru = -self._solid_internal_t(u_s, v_s, p_s, s_C, s_Cv, s_alpha_B, s_alpha_B_voigt)
                if self._F_u is not None and s_u_t is not None:
                    ru = ru + s_u_t[step_i] * self._F_u
                rhs_v = dt_f * (ru - M_u_sp.unsqueeze(-1) * v_s)
            else:
                rhs_v = None

            q_loc = dq_star_loc = None
            if n_p > 0:
                gp = self._grad_p_t(p_s)
                if (
                    aniso_p
                    and R_exp is not None
                    and dt_inv_meff_loc is not None
                    and d_q_loc is not None
                ):
                    gp_loc = torch.sum(R_exp * gp.unsqueeze(-1), dim=-2)
                    q_loc = torch.sum(R_exp * q_s.unsqueeze(-1), dim=-2)
                    if self.max_poles > 0 and b_ac_exp is not None:
                        h_mem = torch.sum(b_ac_exp * z_s, dim=-1)
                        dq_star_loc = dt_inv_meff_loc * (-gp_loc - d_q_loc * q_loc + h_mem)
                    else:
                        dq_star_loc = dt_inv_meff_loc * (-gp_loc - d_q_loc * q_loc)
                    dq_star = torch.sum(R_exp * dq_star_loc.unsqueeze(-2), dim=-1)
                else:
                    assert dt_inv_meff is not None and d_q is not None
                    if self.max_poles > 0 and b_ac_exp is not None:
                        h_mem = torch.sum(b_ac_exp * z_s, dim=-1)
                        dq_star = dt_inv_meff.unsqueeze(-1) * (
                            -gp - d_q.unsqueeze(-1) * q_s + h_mem
                        )
                    else:
                        dq_star = dt_inv_meff.unsqueeze(-1) * (-gp - d_q.unsqueeze(-1) * q_s)
                if rhs_v is not None and w_rf_poro is not None:
                    dqs_p = dq_star.reshape(-1, self.dim)[self._poro_pt_idx]
                    rhs_v = rhs_v.index_add(
                        0, self._poro_s_target, -w_rf_poro.unsqueeze(-1) * dqs_p
                    )
            else:
                dq_star = None

            if n_s > 0 and rhs_v is not None:
                if aniso_p and inv_M_hat_mat is not None:
                    dv = torch.sum(inv_M_hat_mat * rhs_v.unsqueeze(-2), dim=-1)
                else:
                    dv = rhs_v * inv_M_hat_eff
                v_n = v_s + dv
            else:
                dv = None
                v_n = v_s

            if n_p > 0 and dq_star is not None:
                if aniso_p and R_exp is not None and dq_star_loc is not None and q_loc is not None:
                    dq_loc = dq_star_loc
                    if dv is not None and R_poro is not None and rf_invm_loc_poro is not None:
                        dv_p = dv[self._poro_s_target]
                        dv_loc = torch.sum(R_poro * dv_p.unsqueeze(-1), dim=-2)
                        corr = torch.zeros_like(dq_loc.reshape(-1, self.dim))
                        corr = corr.index_add(0, self._poro_pt_idx, -rf_invm_loc_poro * dv_loc)
                        dq_loc = dq_loc + corr.reshape(dq_loc.shape)
                    q_n_loc = q_loc + dq_loc
                    q_n = torch.sum(R_exp * q_n_loc.unsqueeze(-2), dim=-1)
                    if (
                        upd_z
                        and self.max_poles > 0
                        and zeta_a_exp is not None
                        and zeta_b_exp is not None
                    ):
                        z_n = zeta_a_exp * z_s + zeta_b_exp * (q_n_loc + q_loc).unsqueeze(-1)
                    else:
                        z_n = z_s
                else:
                    dq = dq_star
                    if dv is not None and rf_invm_poro is not None:
                        dv_p = dv[self._poro_s_target]
                        corr = torch.zeros_like(dq.reshape(-1, self.dim))
                        corr = corr.index_add(
                            0, self._poro_pt_idx, -rf_invm_poro.unsqueeze(-1) * dv_p
                        )
                        dq = dq + corr.reshape(dq.shape)
                    q_n = q_s + dq
                    if (
                        upd_z
                        and self.max_poles > 0
                        and zeta_a_exp is not None
                        and zeta_b_exp is not None
                    ):
                        z_n = zeta_a_exp * z_s + zeta_b_exp * (q_n + q_s).unsqueeze(-1)
                    else:
                        z_n = z_s
            else:
                q_n, z_n = q_s, z_s
            return v_n, q_n, z_n

        # Pack thermal states into a single flat tensor (total_th_poles, n_p) for checkpointing
        th_slices: list[tuple[int, int]] = []
        tot_th = 0
        for g_i in range(self.n_th_groups):
            lg = len(self._th_poles_t64[g_i])
            th_slices.append((tot_th, tot_th + lg))
            tot_th += lg

        def _advance_chunk(
            s0: int, s1: int, u_s: Any, v_s: Any, p_s: Any, q_s: Any, z_s: Any, xi_s: Any
        ) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
            rec: list[Any] = []
            for st in range(s0, s1):
                vp, qp = v_s, q_s
                v_s, q_s, z_s = _kick(st, u_s, vp, p_s, qp, z_s, True)
                if st > 0 and st % self.sample_every == 0:
                    rec.append(
                        self._sample_t(u_s, 0.5 * (vp + v_s), p_s, 0.5 * (qp + q_s), phi_sens)
                    )
                if n_s > 0:
                    u_s = u_s + dt_f * v_s
                if n_p > 0:
                    rp = -self._biot_div_v_t(v_s, p_alpha_B, p_alpha_B_voigt) + self._div_flux_p_t(
                        self._p_vol.unsqueeze(-1) * q_s
                    )
                    if self._F_p is not None and s_p_t is not None:
                        rp = rp + s_p_t[st] * self._F_p
                    if tot_th > 0:
                        for g_i, (m_g, wt_c, _, _) in enumerate(th_groups_t):
                            a0, a1 = th_slices[g_i]
                            rp = rp + m_g * torch.sum(wt_c.unsqueeze(-1) * xi_s[a0:a1], dim=0)
                    p_old = p_s
                    p_s = p_decay * p_old + p_scale * rp
                    if imp_pairs:
                        p_upd = p_s.clone()
                        for ia, ib, caa, cab, cbb, h_dt, c_pa0, c_pb0, lift_a, lift_b in imp_pairs:
                            pa0, pb0 = p_old[ia], p_old[ib]
                            h_diff = h_dt * (pa0 - pb0)
                            ra = c_pa0 * pa0 + dt_f * rp[ia] - h_diff
                            rb = c_pb0 * pb0 + dt_f * rp[ib] + h_diff
                            if lift_a is not None and lift_b is not None and s_pdir_t is not None:
                                ra = ra + s_pdir_t[st + 1] * lift_a
                                rb = rb + s_pdir_t[st + 1] * lift_b
                            p_upd[ia] = caa * ra + cab * rb
                            p_upd[ib] = cab * ra + cbb * rb
                        p_s = p_upd
                    if (
                        self._pdir_idx is not None
                        and self._pdir_vals is not None
                        and s_pdir_t is not None
                    ):
                        p_s = p_s.clone()
                        p_s[self._pdir_idx] = self._pdir_vals * s_pdir_t[st + 1]
                    if tot_th > 0:
                        p_sum = p_s + p_old
                        xi_parts = []
                        for g_i, (_, _, a_k, b_k) in enumerate(th_groups_t):
                            a0, a1 = th_slices[g_i]
                            xi_parts.append(
                                a_k.unsqueeze(-1) * xi_s[a0:a1]
                                + b_k.unsqueeze(-1) * p_sum.unsqueeze(0)
                            )
                        xi_s = torch.cat(xi_parts, dim=0)
            out_c = (
                torch.stack(rec, dim=0)
                if rec
                else torch.zeros(
                    (0, *self._out_shape[1:]), dtype=self.t_dtype, device=self.t_device
                )
            )
            return u_s, v_s, p_s, q_s, z_s, xi_s, out_c

        u = torch.zeros((n_s, self.dim), dtype=self.t_dtype, device=self.t_device)
        v = torch.zeros((n_s, self.dim), dtype=self.t_dtype, device=self.t_device)
        p = torch.zeros((n_p,), dtype=self.t_dtype, device=self.t_device)
        q = torch.zeros(self.q_shape, dtype=self.t_dtype, device=self.t_device)
        z = (
            torch.zeros((*self.q_shape, self.max_poles), dtype=self.t_dtype, device=self.t_device)
            if self.max_poles > 0
            else torch.zeros((1,), dtype=self.t_dtype, device=self.t_device)
        )
        xi = (
            torch.zeros((tot_th, n_p), dtype=self.t_dtype, device=self.t_device)
            if tot_th > 0
            else torch.zeros((1,), dtype=self.t_dtype, device=self.t_device)
        )
        if self._pdir_idx is not None and self._pdir_vals is not None and s_pdir_t is not None:
            p = p.clone()
            p[self._pdir_idx] = self._pdir_vals * s_pdir_t[0]

        chunks_out: list[Any] = [self._sample_t(u, v, p, q, phi_sens).unsqueeze(0)]
        K = max(1, self.checkpoint_every)
        use_ckpt = torch.is_grad_enabled() and self.n_steps > K
        for s0 in range(0, self.n_steps, K):
            s1 = min(s0 + K, self.n_steps)
            if use_ckpt:
                u, v, p, q, z, xi, out_c = checkpoint(
                    lambda uu, vv, pp, qq, zz, xx, a=s0, b=s1: _advance_chunk(
                        a, b, uu, vv, pp, qq, zz, xx
                    ),
                    u,
                    v,
                    p,
                    q,
                    z,
                    xi,
                    use_reentrant=False,
                )
            else:
                u, v, p, q, z, xi, out_c = _advance_chunk(s0, s1, u, v, p, q, z, xi)
            if out_c.shape[0] > 0:
                chunks_out.append(out_c)

        if self.n_steps > 0 and self.n_steps % self.sample_every == 0:
            if self.observable in ("velocity", "darcy_velocity", "particle_velocity"):
                vp, qp = v, q
                v_e, q_e, _ = _kick(self.n_steps, u, vp, p, qp, z, False)
                chunks_out.append(
                    self._sample_t(u, 0.5 * (vp + v_e), p, 0.5 * (qp + q_e), phi_sens).unsqueeze(0)
                )
            else:
                chunks_out.append(self._sample_t(u, v, p, q, phi_sens).unsqueeze(0))

        return torch.cat(chunks_out, dim=0)

    # ------------------------------------------------------------------
    # Unstructured per-region forward pass (full Biot + Lame/Voigt + JCA + aniso)
    # ------------------------------------------------------------------
    def _forward_unstructured(
        self,
        el_mode: str,
        el_val: Any,
        s_dens: Any,
        s_damp: Any,
        s_fbulk: Any,
        s_fdens: Any,
        s_phi: Any,
        s_alpha: Any,
        s_kgrain: Any,
        s_u_t: Any | None,
        s_p_t: Any | None,
        s_pdir_t: Any | None,
        checkpoint: Any,
    ) -> Any:
        torch = _import_torch()
        tiny = float(torch.finfo(self.t_dtype).tiny)
        dt_f = float(self.dt)
        half_dt = 0.5 * dt_f
        dim = self.dim
        N_u = self.model.n_solid_all_dofs
        N_p = self.model.n_fluid_all_dofs
        n_q = len(self._ops.q_vol)

        # Resolve per-solid-region elasticity tensors C_r (n_solid_regions, nv, nv) & Kb_r
        use_voigt_basis = el_mode != "stiffness_scale"
        if use_voigt_basis or self.has_aniso_ab:
            self._ensure_unstructured_voigt_basis()
        if el_mode == "stiffness_scale":
            s_stiff = el_val  # (n_sreg,)
            s_C_reg = self._sreg_C0 * s_stiff[:, None, None]
            s_Kb_reg = self._u_s_Kb0 * s_stiff
            s_voigt_w = None
        elif el_mode == "lame_scale":
            lam_r = self._sreg_lam0 * el_val[:, 0]
            mu_r = self._sreg_mu0 * el_val[:, 1]
            s_C_reg = _lame_to_voigt_t(lam_r, mu_r, dim)
            s_Kb_reg = lam_r + (2.0 / 3.0) * mu_r
            s_voigt_w = _mat_to_voigt_vec_t(s_C_reg, dim)
            s_stiff = None
        elif el_mode == "lame_params":
            lam_r, mu_r = el_val[:, 0], el_val[:, 1]
            s_C_reg = _lame_to_voigt_t(lam_r, mu_r, dim)
            s_Kb_reg = lam_r + (2.0 / 3.0) * mu_r
            s_voigt_w = _mat_to_voigt_vec_t(s_C_reg, dim)
            s_stiff = None
        elif el_mode == "voigt_scale":
            v0_r = _mat_to_voigt_vec_t(self._sreg_C0, dim)
            s_voigt_w = v0_r * el_val
            s_C_reg = _voigt_vec_to_mat_t(s_voigt_w, dim)
            s_Kb_reg = _kb_from_C_t(s_C_reg, dim)
            s_stiff = None
        else:  # voigt_C
            s_voigt_w = el_val
            s_C_reg = _voigt_vec_to_mat_t(s_voigt_w, dim)
            s_Kb_reg = _kb_from_C_t(s_C_reg, dim)
            s_stiff = None

        # Per-solid-region Biot-Willis scalar & optional Voigt tensor
        s_invKg_r = self._u_s_invKg0 / s_kgrain[self._u_sreg_to_freg_safe]
        s_ab_r = torch.where(
            self._u_s_is_po, 1.0 - s_Kb_reg * s_invKg_r, torch.zeros_like(s_Kb_reg)
        )
        s_ab_voigt_r = _alpha_B_voigt_t(s_C_reg, s_invKg_r, dim) if self.has_aniso_ab else None

        # Exact affine lumped solid & pressure masses (supports both uniform & spatially graded!)
        if self.n_solid_regions > 0:
            s_phi_s = s_phi[self._u_sreg_to_freg_safe]
            s_fd_s = s_fdens[self._u_sreg_to_freg_safe]
            w_rs = s_dens.unsqueeze(-1)
            w_prs = (s_phi_s * s_dens).unsqueeze(-1)
            w_prf = (s_phi_s * s_fd_s).unsqueeze(-1)
            M_u_l = torch.sum(
                w_rs * self._u_Mu_rhos - w_prs * self._u_Mu_phirhos + w_prf * self._u_Mu_phirhof,
                dim=0,
            )
            M_u_sp = torch.sum(
                w_rs * self._u_Mu_sp_rhos
                - w_prs * self._u_Mu_sp_phirhos
                + w_prf * self._u_Mu_sp_phirhof,
                dim=0,
            )
        else:
            M_u_l = torch.zeros((N_u,), dtype=self.t_dtype, device=self.t_device)
            M_u_sp = torch.zeros((N_u,), dtype=self.t_dtype, device=self.t_device)

        if self.n_fluid_regions > 0:
            inv_kg_s = 1.0 / s_kgrain
            inv_kg2_s = inv_kg_s * inv_kg_s
            phi_inv_kf_s = s_phi / s_fbulk
            M_p_l = torch.zeros((N_p,), dtype=self.t_dtype, device=self.t_device)
            D_p_sp = torch.zeros((N_p,), dtype=self.t_dtype, device=self.t_device)
            for fr in range(self.n_fluid_regions):
                if not self._u_f_is_po_host[fr]:
                    inv_fb = 1.0 / s_fbulk[fr]
                    M_p_l = M_p_l + inv_fb * self._u_Mp_phi_invKf0[fr]
                    D_p_sp = D_p_sp + inv_fb * self._u_Mp_sp_phi_invKf0[fr]
                    continue
                sr_m = self._freg_to_sreg[fr]
                ikg_f = inv_kg_s[fr]
                ikg2_f = inv_kg2_s[fr]
                ph_f = s_phi[fr]
                if el_mode == "stiffness_scale":
                    assert s_stiff is not None
                    st_f = s_stiff[sr_m]
                    kb_mp = st_f * (self._u_Mp_lam_invKg2[fr] + self._u_Mp_23mu_invKg2[fr])
                    kb_sp = st_f * (self._u_Mp_sp_lam_invKg2[fr] + self._u_Mp_sp_23mu_invKg2[fr])
                elif el_mode == "lame_scale":
                    kb_mp = (
                        el_val[sr_m, 0] * self._u_Mp_lam_invKg2[fr]
                        + el_val[sr_m, 1] * self._u_Mp_23mu_invKg2[fr]
                    )
                    kb_sp = (
                        el_val[sr_m, 0] * self._u_Mp_sp_lam_invKg2[fr]
                        + el_val[sr_m, 1] * self._u_Mp_sp_23mu_invKg2[fr]
                    )
                elif el_mode == "voigt_scale" and self._u_f_is_graded_host[fr]:
                    assert (
                        self._u_Mp_vkb_invKg2 is not None
                        and self._u_Mp_sp_vkb_invKg2 is not None
                        and self._u_kb_voigt_idx is not None
                    )
                    w_kb_v = el_val[sr_m, self._u_kb_voigt_idx]
                    kb_mp = torch.sum(w_kb_v.unsqueeze(-1) * self._u_Mp_vkb_invKg2[fr], dim=0)
                    kb_sp = torch.sum(w_kb_v.unsqueeze(-1) * self._u_Mp_sp_vkb_invKg2[fr], dim=0)
                else:
                    # lame_params / voigt_C (uniform tensor) or uniform voigt_scale
                    kb_mp = s_Kb_reg[sr_m] * self._u_Mp_invKg2[fr]
                    kb_sp = s_Kb_reg[sr_m] * self._u_Mp_sp_invKg2[fr]
                M_p_l = (
                    M_p_l
                    + ikg_f * self._u_Mp_invKg0[fr]
                    - (ph_f * ikg_f) * self._u_Mp_phi_invKg0[fr]
                    - ikg2_f * kb_mp
                    + phi_inv_kf_s[fr] * self._u_Mp_phi_invKf0[fr]
                )
                D_p_sp = (
                    D_p_sp
                    + ikg_f * self._u_Mp_sp_invKg0[fr]
                    - (ph_f * ikg_f) * self._u_Mp_sp_phi_invKg0[fr]
                    - ikg2_f * kb_sp
                    + phi_inv_kf_s[fr] * self._u_Mp_sp_phi_invKf0[fr]
                )
        else:
            M_p_l = torch.zeros((N_p,), dtype=self.t_dtype, device=self.t_device)
            D_p_sp = torch.zeros((N_p,), dtype=self.t_dtype, device=self.t_device)

        D_th_diag, th_groups_t = self._build_thermal_t(
            self._u_th_by_gf, s_phi, s_fbulk, half_dt, N_p
        )
        if self._u_has_rad and self.n_fluid_regions > 0:
            rad_sc_u = self._rad_scale_by_freg(
                s_fbulk,
                s_fdens,
                s_phi,
                s_alpha,
                s_kgrain,
                s_Kb_reg if self.n_solid_regions > 0 else None,
            )
            D_p_rad_u = torch.sum(self._u_D_p_rad_by_freg * rad_sc_u.unsqueeze(-1), dim=0)
        else:
            D_p_rad_u = self._u_D_p_rad_extra
        D_p_d = D_p_sp + D_p_rad_u + D_th_diag

        # Per-q-point differentiable Biot Darcy/JKD parameters
        q_fd = s_fdens[self._u_q_freg]
        q_ph = s_phi[self._u_q_freg]
        q_al = s_alpha[self._u_q_freg]
        q_dp = (
            s_damp[self._u_q_sreg_safe]
            if self.n_solid_regions > 0
            else torch.ones((n_q,), dtype=self.t_dtype, device=self.t_device)
        )
        q_rf_full = self._u_q_rho_f0 * q_fd
        q_rf = torch.where(self._u_q_is_po, q_rf_full, self._q_rho_f0)
        q_phi_pt = self._u_q_phi0 * q_ph

        aniso_p = (
            self.has_aniso_pores
            and self._q_m_vec0 is not None
            and self._q_b_vec0 is not None
            and self._q_jkd_idx_vec is not None
            and self._q_pore_R is not None
        )
        if aniso_p and n_q > 0:
            assert (
                self._q_m_vec0 is not None
                and self._q_b_vec0 is not None
                and self._q_jkd_idx_vec is not None
                and self._q_pore_R is not None
            )
            q_m_vec = torch.where(
                self._u_q_is_po.unsqueeze(-1),
                (self._u_q_alpha_vec0 * q_al.unsqueeze(-1))
                * q_rf_full.unsqueeze(-1)
                / torch.clamp(q_phi_pt.unsqueeze(-1), min=tiny),
                self._q_m_vec0 * q_fd.unsqueeze(-1),
            )
            q_b_vec = torch.where(
                self._u_q_is_po.unsqueeze(-1), self._q_b_vec0 * q_dp.unsqueeze(-1), self._q_b_vec0
            )
            if self.max_poles > 0:
                w_p64 = self._jkd_w_tab64[self._q_jkd_idx_vec]
                th_p64 = self._jkd_th_tab64[self._q_jkd_idx_vec]
                ht = float(half_dt) * th_p64
                c_k64 = 1.0 / (1.0 + ht)
                b_ac = q_b_vec.unsqueeze(-1) * (w_p64 * c_k64).to(dtype=self.t_dtype)
                b_eff_loc = q_b_vec + torch.sum(b_ac, dim=-1)
                zeta_a = ((1.0 - ht) * c_k64).to(dtype=self.t_dtype)
                zeta_b = (ht * c_k64).to(dtype=self.t_dtype)
            else:
                b_eff_loc = q_b_vec
                b_ac = zeta_a = zeta_b = None
            d_q_loc = b_eff_loc + self._q_alpha_sp.unsqueeze(-1) * q_m_vec
            inv_m_eff_loc = 1.0 / (q_m_vec + half_dt * d_q_loc)
            dt_inv_meff_loc = dt_f * inv_m_eff_loc
            n_s_nodes = self.model.n_solid_nodes
            eye_d = torch.eye(dim, dtype=self.t_dtype, device=self.t_device)
            m_u_n = (
                (M_u_l + half_dt * M_u_sp).reshape(n_s_nodes, dim)[:, 0]
                if n_s_nodes > 0
                else torch.zeros((0,), dtype=self.t_dtype, device=self.t_device)
            )
            M_hat_mat = m_u_n[:, None, None] * eye_d.unsqueeze(0)
            if N_u > 0 and self._u_poro_pt.numel() > 0:
                R_p = self._q_pore_R[self._u_poro_pt]
                inv_m_p = inv_m_eff_loc[self._u_poro_pt]
                inv_m_g = torch.sum(
                    (R_p * inv_m_p.unsqueeze(-2)).unsqueeze(-2) * R_p.unsqueeze(-3), dim=-1
                )
                sub_m = (self._q_vol * (q_rf * q_rf))[self._u_poro_pt, None, None] * inv_m_g
                M_hat_mat = M_hat_mat.index_add(0, self._u_poro_sn, -sub_m)
            inv_M_hat_mat = (
                _invert_spd_batch_t(M_hat_mat, self._free_s_u.reshape(n_s_nodes, dim))
                if n_s_nodes > 0
                else None
            )
            R_poro_u = self._q_pore_R[self._u_poro_pt] if self._u_poro_pt.numel() > 0 else None
            rf_invm_loc_u = (
                (q_rf.unsqueeze(-1) * inv_m_eff_loc)[self._u_poro_pt]
                if self._u_poro_pt.numel() > 0
                else None
            )
            d_q = dt_inv_meff = inv_M_hat = rf_invm_p = None
        else:
            q_m = torch.where(
                self._u_q_is_po,
                (self._u_q_alpha0 * q_al) * q_rf_full / torch.clamp(q_phi_pt, min=tiny),
                self._q_m0 * q_fd,
            )
            q_b = torch.where(self._u_q_is_po, self._q_b0 * q_dp, self._q_b0)
            if self.max_poles > 0 and n_q > 0:
                w_p64 = self._jkd_w_tab64[self._q_jkd_idx]
                th_p64 = self._jkd_th_tab64[self._q_jkd_idx]
                ht = float(half_dt) * th_p64
                c_k64 = 1.0 / (1.0 + ht)
                b_ac = q_b.unsqueeze(-1) * (w_p64 * c_k64).to(dtype=self.t_dtype)
                b_eff = q_b + torch.sum(b_ac, dim=-1)
                zeta_a = ((1.0 - ht) * c_k64).to(dtype=self.t_dtype)
                zeta_b = (ht * c_k64).to(dtype=self.t_dtype)
            else:
                b_eff = q_b
                b_ac = zeta_a = zeta_b = None
            d_q = b_eff + self._q_alpha_sp * q_m
            inv_m_eff = 1.0 / (q_m + half_dt * d_q)
            dt_inv_meff = dt_f * inv_m_eff
            M_hat_eff = M_u_l + half_dt * M_u_sp
            if N_u > 0 and self._u_poro_pt.numel() > 0:
                sub = (self._q_vol * (q_rf * q_rf) * inv_m_eff)[self._u_poro_pt]
                for d in range(dim):
                    M_hat_eff = M_hat_eff.index_add(0, self._u_poro_sn * dim + d, -sub)
            inv_M_hat = (
                torch.where(
                    M_hat_eff > 0.0,
                    1.0 / torch.clamp(M_hat_eff, min=tiny),
                    torch.zeros_like(M_hat_eff),
                )
                * self._free_s_u
            )
            rf_invm_p = (q_rf * inv_m_eff)[self._u_poro_pt] if self._u_poro_pt.numel() > 0 else None
            d_q_loc = dt_inv_meff_loc = inv_M_hat_mat = R_poro_u = rf_invm_loc_u = None

        p_den = M_p_l + half_dt * D_p_d
        p_decay = (
            torch.where(
                p_den > 0.0,
                (M_p_l - half_dt * D_p_d) / torch.clamp(p_den, min=tiny),
                torch.zeros_like(p_den),
            )
            * self._free_p_u
        )
        p_scale = (
            torch.where(p_den > 0.0, dt_f / torch.clamp(p_den, min=tiny), torch.zeros_like(p_den))
            * self._free_p_u
        )

        # Differentiable Dirichlet-projected imperfect membrane coefficients (2x2 + multi-pair components)
        imp_pair_plan: tuple[Any, ...] | None = None
        if (
            self._imp_pair_ia is not None
            and self._imp_pair_ib is not None
            and self._imp_pair_wk is not None
        ):
            ia, ib, wk = self._imp_pair_ia, self._imp_pair_ib, self._imp_pair_wk
            fa = self._free_p_u[ia]
            fb = self._free_p_u[ib]
            caa, cab, cbb, h_dt, c_pa0, c_pb0 = _imp_2x2_coeffs_t(
                M_p_l[ia], M_p_l[ib], D_p_d[ia], D_p_d[ib], wk, fa, fb, half_dt
            )
            lift_a_u: Any | None = None
            lift_b_u: Any | None = None
            if self._u_pdir_unit_t is not None:
                lift_a_u = (h_dt * (1.0 - fb)) * self._u_pdir_unit_t[ib]
                lift_b_u = (h_dt * (1.0 - fa)) * self._u_pdir_unit_t[ia]
            imp_pair_plan = (ia, ib, caa, cab, cbb, h_dt, c_pa0, c_pb0, lift_a_u, lift_b_u)

        imp_comp_plans: list[tuple[Any, ...]] = []
        for nodes_t, L_t in self._imp_comp_groups:
            h_L = half_dt * L_t
            mp_c = M_p_l[nodes_t]
            dp_c = D_p_d[nodes_t]
            f_c = self._free_p_u[nodes_t]
            c_p0_c = mp_c - half_dt * dp_c
            A_c = torch.diag_embed(mp_c + half_dt * dp_c) + h_L
            diag_c = torch.diagonal(A_c, dim1=-2, dim2=-1)
            bad_free = (f_c > 0.0) & ((~torch.isfinite(diag_c)) | (diag_c <= 0.0))
            if bool(torch.any(bad_free)):
                raise torch.linalg.LinAlgError(
                    "Non-positive or non-finite free-DOF diagonal in imperfect membrane matrix"
                )
            safe_diag_c = torch.where(f_c > 0.0, diag_c.detach(), torch.ones_like(diag_c))
            d_eq = torch.where(f_c > 0.0, 1.0 / torch.sqrt(safe_diag_c), torch.zeros_like(f_c))
            A_eq = (d_eq.unsqueeze(-1) * A_c * d_eq.unsqueeze(-2)) + torch.diag_embed(1.0 - f_c)
            L_eq = _cholesky_spd_t(A_eq)
            lift_c: Any | None = None
            if self._u_pdir_unit_t is not None:
                pdir_c = (1.0 - f_c) * self._u_pdir_unit_t[nodes_t]
                lift_c = -torch.sum(h_L * pdir_c.unsqueeze(-2), dim=-1) * f_c
            imp_comp_plans.append((nodes_t, h_L, c_p0_c, d_eq, L_eq, lift_c))

        w_rf_p = (self._q_vol * q_rf)[self._u_poro_pt] if self._u_poro_pt.numel() > 0 else None
        phi_sens_u = (
            self._sensor_phi_base * s_phi[self._sensor_freg_t]
            if (self._sensor_phi_base is not None and self._sensor_freg_t is not None)
            else None
        )

        # Pre-combine unstructured sparse operators ONCE per forward pass (1 SpMV per step!)
        any_graded_s = any(self._u_s_is_graded_host)
        if el_mode == "stiffness_scale":
            assert s_stiff is not None
            k_weights = [s_stiff[sr] for sr in range(self.n_solid_regions)]
            d_weights = k_weights + [s_damp[sr] for sr in range(self.n_solid_regions)]
            K_u_comb = self._u_K_stiff_comb.combine(k_weights)
            D_u_comb = self._u_D_stiff_comb.combine(d_weights)
        elif el_mode == "lame_scale" and any_graded_s and self._u_lame_k_comb is not None:
            assert self._u_lame_d_comb is not None
            k_weights = [el_val[sr, c] for sr in range(self.n_solid_regions) for c in range(2)]
            d_weights = k_weights + [s_damp[sr] for sr in range(self.n_solid_regions)]
            K_u_comb = self._u_lame_k_comb.combine(k_weights)
            D_u_comb = self._u_lame_d_comb.combine(d_weights)
        elif el_mode == "voigt_scale" and any_graded_s and self._u_vscale_k_comb is not None:
            assert self._u_vscale_d_comb is not None
            k_weights = [
                el_val[sr, k] for sr in range(self.n_solid_regions) for k in range(self.n_voigt)
            ]
            d_weights = k_weights + [s_damp[sr] for sr in range(self.n_solid_regions)]
            K_u_comb = self._u_vscale_k_comb.combine(k_weights)
            D_u_comb = self._u_vscale_d_comb.combine(d_weights)
        else:
            assert (
                self._u_voigt_k_comb is not None
                and self._u_voigt_d_comb is not None
                and s_voigt_w is not None
            )
            k_weights = [
                s_voigt_w[sr, k] for sr in range(self.n_solid_regions) for k in range(self.n_voigt)
            ]
            d_weights = k_weights + [s_damp[sr] for sr in range(self.n_solid_regions)]
            K_u_comb = self._u_voigt_k_comb.combine(k_weights)
            D_u_comb = self._u_voigt_d_comb.combine(d_weights)

        z_scalar = torch.zeros((), dtype=self.t_dtype, device=self.t_device)
        one_scalar = torch.ones((), dtype=self.t_dtype, device=self.t_device)
        neg_one_scalar = -one_scalar

        def _scalar_q_weights(sr: int) -> list[Any]:
            if not self._u_Qunit_has[sr]:
                return [z_scalar, z_scalar, z_scalar, z_scalar]
            if not self._u_s_is_graded_host[sr]:
                return [s_ab_r[sr], z_scalar, z_scalar, z_scalar]
            fr_m = self._sreg_to_freg[sr]
            inv_kg_sc = 1.0 / s_kgrain[fr_m]
            if el_mode == "stiffness_scale":
                assert s_stiff is not None
                w_kb = -s_stiff[sr] * inv_kg_sc
                return [one_scalar, w_kb, w_kb, z_scalar]
            if el_mode == "lame_scale":
                return [
                    one_scalar,
                    -el_val[sr, 0] * inv_kg_sc,
                    -el_val[sr, 1] * inv_kg_sc,
                    z_scalar,
                ]
            if el_mode == "voigt_scale":
                w_kb = -(s_Kb_reg[sr] / torch.clamp(self._u_s_Kb0[sr], min=tiny)) * inv_kg_sc
                return [one_scalar, w_kb, w_kb, z_scalar]
            return [one_scalar, z_scalar, z_scalar, -s_Kb_reg[sr] * inv_kg_sc]

        if (
            el_mode == "voigt_scale"
            and any_graded_s
            and self._u_B_vscale_comb is not None
            and self._u_BT_vscale_comb is not None
        ):
            kb_terms_u = _KB_VOIGT_TERMS_2D if dim == 2 else _KB_VOIGT_TERMS_3D
            bvs_weights: list[Any] = [neg_one_scalar]
            for sr in range(self.n_solid_regions):
                if self._u_s_abw_host[sr]:
                    assert s_ab_voigt_r is not None
                    bvs_weights.extend([s_ab_voigt_r[sr, vi] for vi in range(self.nv)])
                elif self._u_s_is_graded_host[sr]:
                    if not self._u_Qunit_has[sr]:
                        bvs_weights.extend([z_scalar] * (1 + len(kb_terms_u)))
                    else:
                        fr_m = self._sreg_to_freg[sr]
                        inv_kg_sc = 1.0 / s_kgrain[fr_m]
                        bvs_weights.append(one_scalar)
                        for k_v, _, _, _ in kb_terms_u:
                            bvs_weights.append(-el_val[sr, k_v] * inv_kg_sc)
                else:
                    bvs_weights.append(s_ab_r[sr] if self._u_Qunit_has[sr] else z_scalar)
            B_tot_comb = self._u_B_vscale_comb.combine(bvs_weights)
            B_tot_T_comb = self._u_BT_vscale_comb.combine(bvs_weights)
        elif (
            self.has_aniso_ab
            and self._u_B_voigt_comb is not None
            and self._u_BT_voigt_comb is not None
        ):
            assert s_ab_voigt_r is not None
            b_weights: list[Any] = [neg_one_scalar]
            for sr in range(self.n_solid_regions):
                if self._u_s_abw_host[sr]:
                    b_weights.extend([s_ab_voigt_r[sr, vi] for vi in range(self.nv)])
                else:
                    b_weights.extend(_scalar_q_weights(sr))
            B_tot_comb = self._u_B_voigt_comb.combine(b_weights)
            B_tot_T_comb = self._u_BT_voigt_comb.combine(b_weights)
        else:
            b_weights = [neg_one_scalar]
            for sr in range(self.n_solid_regions):
                b_weights.extend(_scalar_q_weights(sr))
            B_tot_comb = self._u_B_scalar_comb.combine(b_weights)
            B_tot_T_comb = self._u_BT_scalar_comb.combine(b_weights)

        def _kick_u(
            st: int, u_s: Any, v_s: Any, p_s: Any, q_s: Any, z_s: Any, upd_z: bool
        ) -> tuple[Any, Any, Any]:
            if N_u > 0:
                ru = (
                    -_spmm_vec(K_u_comb, u_s)
                    if K_u_comb is not None
                    else torch.zeros((N_u,), dtype=self.t_dtype, device=self.t_device)
                )
                if D_u_comb is not None:
                    ru = ru - _spmm_vec(D_u_comb, v_s)
                if B_tot_comb is not None and N_p > 0:
                    ru = ru + _spmm_vec(B_tot_comb, p_s)
                if self._F_u is not None and s_u_t is not None:
                    ru = ru + s_u_t[st] * self._F_u
                rhs_v = dt_f * (ru - M_u_sp * v_s)
            else:
                rhs_v = None

            q_loc = dq_star_loc = None
            if n_q > 0:
                if (
                    aniso_p
                    and self._q_pore_R is not None
                    and dt_inv_meff_loc is not None
                    and d_q_loc is not None
                ):
                    gp_all = torch.stack(
                        [_spmm_vec(self._G_p_t[d], p_s) for d in range(dim)], dim=-1
                    )
                    gp_loc = torch.sum(self._q_pore_R * gp_all.unsqueeze(-1), dim=-2)
                    q_loc = torch.sum(self._q_pore_R * q_s.unsqueeze(-1), dim=-2)
                    if self.max_poles > 0 and b_ac is not None:
                        h_mem = torch.sum(b_ac * z_s, dim=-1)
                        dq_star_loc = dt_inv_meff_loc * (-gp_loc - d_q_loc * q_loc + h_mem)
                    else:
                        dq_star_loc = dt_inv_meff_loc * (-gp_loc - d_q_loc * q_loc)
                    dq_star = torch.sum(self._q_pore_R * dq_star_loc.unsqueeze(-2), dim=-1)
                else:
                    h_mem = (
                        torch.sum(b_ac.unsqueeze(1) * z_s, dim=-1)
                        if (self.max_poles > 0 and b_ac is not None)
                        else None
                    )
                    cols = []
                    for d in range(dim):
                        gpd = _spmm_vec(self._G_p_t[d], p_s)
                        term = -gpd - d_q * q_s[:, d] + (h_mem[:, d] if h_mem is not None else 0.0)
                        cols.append(dt_inv_meff * term)
                    dq_star = torch.stack(cols, dim=-1)
                if rhs_v is not None and w_rf_p is not None:
                    for d in range(dim):
                        rhs_v = rhs_v.index_add(
                            0, self._u_poro_sn * dim + d, -w_rf_p * dq_star[self._u_poro_pt, d]
                        )
            else:
                dq_star = None

            if N_u > 0 and rhs_v is not None:
                if aniso_p and inv_M_hat_mat is not None:
                    dv = torch.sum(
                        inv_M_hat_mat * rhs_v.reshape(self.model.n_solid_nodes, dim).unsqueeze(-2),
                        dim=-1,
                    ).reshape(N_u)
                else:
                    dv = rhs_v * inv_M_hat
                v_n = v_s + dv
            else:
                dv, v_n = None, v_s

            if n_q > 0 and dq_star is not None:
                if (
                    aniso_p
                    and self._q_pore_R is not None
                    and dq_star_loc is not None
                    and q_loc is not None
                ):
                    dq_loc = dq_star_loc
                    if dv is not None and R_poro_u is not None and rf_invm_loc_u is not None:
                        dv_p = dv.reshape(self.model.n_solid_nodes, dim)[self._u_poro_sn]
                        dv_loc = torch.sum(R_poro_u * dv_p.unsqueeze(-1), dim=-2)
                        corr = torch.zeros_like(dq_loc).index_add(
                            0, self._u_poro_pt, -rf_invm_loc_u * dv_loc
                        )
                        dq_loc = dq_loc + corr
                    q_n_loc = q_loc + dq_loc
                    q_n = torch.sum(self._q_pore_R * q_n_loc.unsqueeze(-2), dim=-1)
                    if upd_z and self.max_poles > 0 and zeta_a is not None and zeta_b is not None:
                        z_n = zeta_a * z_s + zeta_b * (q_n_loc + q_loc).unsqueeze(-1)
                    else:
                        z_n = z_s
                else:
                    dq = dq_star
                    if dv is not None and rf_invm_p is not None:
                        corr_cols = [
                            torch.zeros((n_q,), dtype=self.t_dtype, device=self.t_device).index_add(
                                0, self._u_poro_pt, -rf_invm_p * dv[self._u_poro_sn * dim + d]
                            )
                            for d in range(dim)
                        ]
                        dq = dq + torch.stack(corr_cols, dim=-1)
                    q_n = q_s + dq
                    if upd_z and self.max_poles > 0 and zeta_a is not None and zeta_b is not None:
                        z_n = zeta_a.unsqueeze(1) * z_s + zeta_b.unsqueeze(1) * (
                            q_n + q_s
                        ).unsqueeze(-1)
                    else:
                        z_n = z_s
            else:
                q_n, z_n = q_s, z_s
            return v_n, q_n, z_n

        th_slices: list[tuple[int, int]] = []
        tot_th = 0
        for g_i in range(self.n_th_groups):
            lg = len(self._th_poles_t64[g_i])
            th_slices.append((tot_th, tot_th + lg))
            tot_th += lg

        def _chunk_u(
            s0: int, s1: int, u_s: Any, v_s: Any, p_s: Any, q_s: Any, z_s: Any, xi_s: Any
        ) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
            rec: list[Any] = []
            for st in range(s0, s1):
                vp, qp = v_s, q_s
                v_s, q_s, z_s = _kick_u(st, u_s, vp, p_s, qp, z_s, True)
                if st > 0 and st % self.sample_every == 0:
                    rec.append(
                        self._sample_t(u_s, 0.5 * (vp + v_s), p_s, 0.5 * (qp + q_s), phi_sens_u)
                    )
                if N_u > 0:
                    u_s = u_s + dt_f * v_s
                if N_p > 0:
                    rp = (
                        -_spmm_vec(B_tot_T_comb, v_s)
                        if (N_u > 0 and B_tot_T_comb is not None)
                        else torch.zeros((N_p,), dtype=self.t_dtype, device=self.t_device)
                    )
                    for d in range(dim):
                        rp = rp + _spmm_vec(self._G_p_T_t[d], self._q_vol * q_s[:, d])
                    if self._F_p is not None and s_p_t is not None:
                        rp = rp + s_p_t[st] * self._F_p
                    if tot_th > 0:
                        for g_i, (m_g, wt_c, _, _) in enumerate(th_groups_t):
                            a0, a1 = th_slices[g_i]
                            rp = rp + m_g * torch.sum(wt_c.unsqueeze(-1) * xi_s[a0:a1], dim=0)
                    p_old = p_s
                    p_s = p_decay * p_old + p_scale * rp
                    if imp_pair_plan is not None or imp_comp_plans:
                        p_upd = p_s.clone()
                        if imp_pair_plan is not None:
                            ia, ib, caa, cab, cbb, h_dt, c_pa0, c_pb0, lift_a_u, lift_b_u = (
                                imp_pair_plan
                            )
                            pa0, pb0 = p_old[ia], p_old[ib]
                            h_diff = h_dt * (pa0 - pb0)
                            ra = c_pa0 * pa0 + dt_f * rp[ia] - h_diff
                            rb = c_pb0 * pb0 + dt_f * rp[ib] + h_diff
                            if (
                                lift_a_u is not None
                                and lift_b_u is not None
                                and s_pdir_t is not None
                            ):
                                ra = ra + s_pdir_t[st + 1] * lift_a_u
                                rb = rb + s_pdir_t[st + 1] * lift_b_u
                            p_upd[ia] = caa * ra + cab * rb
                            p_upd[ib] = cab * ra + cbb * rb
                        for nodes_t, h_L, c_p0_c, d_eq, L_eq, lift_c in imp_comp_plans:
                            p0_c = p_old[nodes_t]
                            r_c = (
                                c_p0_c * p0_c
                                + dt_f * rp[nodes_t]
                                - torch.sum(h_L * p0_c.unsqueeze(-2), dim=-1)
                            )
                            if lift_c is not None and s_pdir_t is not None:
                                r_c = r_c + s_pdir_t[st + 1] * lift_c
                            p_upd[nodes_t] = d_eq * _cholesky_solve_from_L_t(L_eq, d_eq * r_c)
                        p_s = p_upd
                    if (
                        self._pdir_idx is not None
                        and self._pdir_vals is not None
                        and s_pdir_t is not None
                    ):
                        p_s = p_s.clone()
                        p_s[self._pdir_idx] = self._pdir_vals * s_pdir_t[st + 1]
                    if tot_th > 0:
                        p_sum = p_s + p_old
                        xi_parts = []
                        for g_i, (_, _, a_k, b_k) in enumerate(th_groups_t):
                            a0, a1 = th_slices[g_i]
                            xi_parts.append(
                                a_k.unsqueeze(-1) * xi_s[a0:a1]
                                + b_k.unsqueeze(-1) * p_sum.unsqueeze(0)
                            )
                        xi_s = torch.cat(xi_parts, dim=0)
            out_c = (
                torch.stack(rec, dim=0)
                if rec
                else torch.zeros(
                    (0, *self._out_shape[1:]), dtype=self.t_dtype, device=self.t_device
                )
            )
            return u_s, v_s, p_s, q_s, z_s, xi_s, out_c

        u = torch.zeros((N_u,), dtype=self.t_dtype, device=self.t_device)
        v = torch.zeros((N_u,), dtype=self.t_dtype, device=self.t_device)
        p = torch.zeros((N_p,), dtype=self.t_dtype, device=self.t_device)
        q = torch.zeros((n_q, dim), dtype=self.t_dtype, device=self.t_device)
        z = (
            torch.zeros((n_q, dim, self.max_poles), dtype=self.t_dtype, device=self.t_device)
            if self.max_poles > 0
            else torch.zeros((1,), dtype=self.t_dtype, device=self.t_device)
        )
        xi = (
            torch.zeros((tot_th, N_p), dtype=self.t_dtype, device=self.t_device)
            if tot_th > 0
            else torch.zeros((1,), dtype=self.t_dtype, device=self.t_device)
        )
        if self._pdir_idx is not None and self._pdir_vals is not None and s_pdir_t is not None:
            p = p.clone()
            p[self._pdir_idx] = self._pdir_vals * s_pdir_t[0]
        chunks_out: list[Any] = [self._sample_t(u, v, p, q, phi_sens_u).unsqueeze(0)]
        K = max(1, self.checkpoint_every)
        use_ckpt = torch.is_grad_enabled() and self.n_steps > K
        for s0 in range(0, self.n_steps, K):
            s1 = min(s0 + K, self.n_steps)
            if use_ckpt:
                u, v, p, q, z, xi, out_c = checkpoint(
                    lambda uu, vv, pp, qq, zz, xx, a=s0, b=s1: _chunk_u(
                        a, b, uu, vv, pp, qq, zz, xx
                    ),
                    u,
                    v,
                    p,
                    q,
                    z,
                    xi,
                    use_reentrant=False,
                )
            else:
                u, v, p, q, z, xi, out_c = _chunk_u(s0, s1, u, v, p, q, z, xi)
            if out_c.shape[0] > 0:
                chunks_out.append(out_c)
        if self.n_steps > 0 and self.n_steps % self.sample_every == 0:
            if self.observable in ("velocity", "darcy_velocity", "particle_velocity"):
                vp, qp = v, q
                v_e, q_e, _ = _kick_u(self.n_steps, u, vp, p, qp, z, False)
                chunks_out.append(
                    self._sample_t(u, 0.5 * (vp + v_e), p, 0.5 * (qp + q_e), phi_sens_u).unsqueeze(
                        0
                    )
                )
            else:
                chunks_out.append(self._sample_t(u, v, p, q, phi_sens_u).unsqueeze(0))
        return torch.cat(chunks_out, dim=0)
