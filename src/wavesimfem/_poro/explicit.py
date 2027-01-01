"""Explicit CPU and CUDA time-domain Biot poroelasticity solver (matrix-free GLL + sparse CSR).

Integrates the unified mixed (u, v, p, q, zeta_k) poroelastic-elastic-fluid system
using a 2nd-order symplectic velocity-pressure leapfrog scheme with exact
unconditionally stable pointwise Crank-Nicolson treatment of:
  - Darcy viscous drag b = eta / k0 (stable across 20+ permeability decades)
  - High-frequency JKD/JCA diffusive memory poles (strictly passive)
  - Mass-proportional ALID absorbing sponges and Sommerfeld radiation BCs
  - Deresiewicz-Skalak imperfect membrane conductance kappa_s (exact 2x2 solve)

Supports:
  - 2D and 3D structured layered meshes via matrix-free tensor-product GLL on CPU & CUDA
  - 2D and 3D unstructured meshes (Tri3/6/7, Quad4/9, Tet4/10/15, Hex8/27/64/125) on CPU & CUDA
  - Explicit CSR mode on structured meshes for exact matrix-free vs CSR verification
"""

from __future__ import annotations

import contextlib
import math
import time as pytime
from typing import Any

import numpy as np

from wavesimfem._poro.model import PoroSparseOperators, PoroStructuredMFData, PoroWaveModel
from wavesimfem._publishing import (
    MatrixFreeAcousticResult,
    MatrixFreeSolveResult,
    package_solve_result,
)
from wavesimfem.device import CPU_DEVICE, DeviceInfo, select_device
from wavesimfem.errors import NonFiniteStateError, StabilityBoundError
from wavesimfem.gpu.graphs import check_arrays_finite_gpu, history_ring_rows
from wavesimfem.materials import sampled_time_grid
from wavesimfem.matrix_free.model import _normalize_precision
from wavesimfem.reporting import log
from wavesimfem.sources import compile_source
from wavesimfem.storage import HistoryStore, all_finite_history
from wavesimfem.units import fmt_time


def _checked_cast_xp(arr: Any, xp: Any, dtype: Any, label: str) -> Any:
    """Cast ``arr`` to ``dtype`` on ``xp``, raising ``ValueError`` on FP32 overflow."""
    if dtype == xp.float64:
        return xp.asarray(arr, dtype=dtype)
    if isinstance(arr, np.ndarray) or not hasattr(arr, "get"):
        src_np = np.asarray(arr)
        src_fin = bool(np.all(np.isfinite(src_np))) if src_np.size > 0 else True
        with np.errstate(over="ignore", invalid="ignore"):
            dst_np = src_np.astype(np.float32, copy=False)
        if src_fin and not bool(np.all(np.isfinite(dst_np))):
            raise ValueError(
                f"Poroelastic FP32 overflow converting '{label}' to float32; use precision='double'"
            )
        return xp.asarray(dst_np, dtype=dtype)
    src_fin = bool(xp.all(xp.isfinite(arr))) if arr.size > 0 else True
    dst = arr.astype(dtype, copy=False)
    if src_fin and not bool(xp.all(xp.isfinite(dst))):
        raise ValueError(
            f"Poroelastic FP32 overflow converting '{label}' to float32; use precision='double'"
        )
    return dst


def _check_fp32_pos_mass(arr_f64: Any, arr_f32: Any, free_mask: Any, xp: Any, label: str) -> None:
    """Reject FP32 underflow to <= 0 or non-finite values on active free DOFs."""
    if arr_f32.dtype != xp.float32 or arr_f32.size == 0:
        return
    a64 = xp.asarray(arr_f64, dtype=xp.float64).ravel()
    a32 = arr_f32.ravel()
    fm = xp.asarray(free_mask, dtype=xp.float64).ravel()
    if a64.size != fm.size and fm.size % a64.size == 0:
        dim_r = fm.size // a64.size
        fm = xp.max(fm.reshape(a64.size, dim_r), axis=1)
    active = fm > 0.0
    if bool(xp.any(active & xp.isfinite(a64) & (~xp.isfinite(a32)))):
        raise ValueError(f"Poroelastic FP32 overflow in active '{label}'; use precision='double'")
    if bool(xp.any(active & (a64 > 0.0) & (a32 <= 0.0))):
        raise ValueError(f"Poroelastic FP32 underflow in active '{label}'; use precision='double'")


def _check_fp32_active_positive(
    arr: Any, active_mask: Any | None, xp: Any, dtype: Any, label: str
) -> None:
    """Reject FP32 overflow/underflow to non-finite or <= 0 values on active DOFs."""
    if dtype != xp.float32 or arr.size == 0:
        return
    bad = ~xp.isfinite(arr) | (arr <= 0.0)
    if active_mask is not None:
        bad = (active_mask > 0.0) & bad
    if bool(xp.any(bad)):
        raise ValueError(
            f"Poroelastic FP32 overflow/underflow in '{label}'; use precision='double'"
        )


def _jkd_cn_coeffs(
    w_tab64: Any, th_tab64: Any, idx: Any, half_dt: float, xp: Any, dtype: Any
) -> tuple[Any, Any, Any]:
    """Cancellation-free float64 JKD Crank-Nicolson ``(w*c_k, a_k, b_k)`` cast to ``dtype``."""
    w64 = w_tab64[idx]
    th64 = th_tab64[idx]
    ht = float(half_dt) * th64
    c_k = 1.0 / (1.0 + ht)
    w_ck = _checked_cast_xp(w64 * c_k, xp, dtype, "jkd_w_ck")
    a_k = ((1.0 - ht) * c_k).astype(dtype, copy=False)
    b_k = (ht * c_k).astype(dtype, copy=False)
    return w_ck, a_k, b_k


def _resolve_poro_requested_dt(cfg: Any, dt_limit: float, label: str) -> float:
    """Validate explicit ``dt`` / ``CFL`` and verify against ``dt_limit``."""
    raw_dt = cfg.get("dt")
    if raw_dt is not None:
        if isinstance(raw_dt, (bool, np.bool_)):
            raise ValueError(f"{label} dt must be a positive finite number, got {raw_dt!r}")
        requested_dt = float(raw_dt)
        if not math.isfinite(requested_dt) or requested_dt <= 0.0:
            raise ValueError(f"{label} dt must be positive and finite, got {raw_dt!r}")
    else:
        raw_cfl = cfg.get("CFL")
        if raw_cfl is None:
            cfl = 0.8
        else:
            if isinstance(raw_cfl, (bool, np.bool_)):
                raise ValueError(f"{label} CFL must be a positive finite number, got {raw_cfl!r}")
            cfl = float(raw_cfl)
            if not math.isfinite(cfl) or cfl <= 0.0:
                raise ValueError(f"{label} CFL must be positive and finite, got {raw_cfl!r}")
        requested_dt = cfl * dt_limit
    if requested_dt > dt_limit * (1.0 + 1e-12):
        raise StabilityBoundError(
            f"Requested dt={requested_dt:g} exceeds {label} stability limit {dt_limit:g}"
        )
    return requested_dt


# ---------------------------------------------------------------------------
# Source Waveform Table Builder
# ---------------------------------------------------------------------------
def _build_source_tables(
    model: PoroWaveModel,
    dt: float,
    n_steps: int,
    *,
    force_s_u: bool = False,
    force_s_p: bool = False,
    force_s_pdir: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Precompute ``(s_u[n], s_p[n+1/2], s_pdir[n])`` source time series."""
    cfg = model.cfg
    src_type = str(cfg.get("source_type", "ricker"))
    f_center = float(cfg["f_center"])
    n_cycles = cfg.get("n_cycles")

    t_int = np.arange(n_steps + 1, dtype=np.float64) * dt
    t_mid = (np.arange(n_steps, dtype=np.float64) + 0.5) * dt

    s_u: np.ndarray | None = None
    s_p: np.ndarray | None = None
    s_pdir: np.ndarray | None = None

    if force_s_u or (model.F_u_vec is not None and np.any(model.F_u_vec != 0.0)):
        amp = float(cfg.get("traction_max", 1.0e6))
        fn = compile_source(src_type, f_center, amp, n_cycles)
        s_u = np.array([fn(float(tv)) for tv in t_int], dtype=np.float64)

    if force_s_p or (model.F_p_vec is not None and np.any(model.F_p_vec != 0.0)):
        amp = float(cfg.get("source_amplitude", 1.0))
        fn = compile_source(src_type, f_center, amp, n_cycles)
        if model.p_source_integrate:
            vals_int = np.array([fn(float(tv)) for tv in t_int], dtype=np.float64)
            vals_mid = np.array([fn(float(tv)) for tv in t_mid], dtype=np.float64)
            cum = np.zeros(n_steps, dtype=np.float64)
            if n_steps > 0:
                cum[0] = 0.25 * dt * (vals_int[0] + vals_mid[0])
                for n in range(1, n_steps):
                    cum[n] = cum[n - 1] + dt * vals_int[n]
            s_p = cum
        else:
            s_p = np.array([fn(float(tv)) for tv in t_mid], dtype=np.float64)

    if force_s_pdir or (model.pres_dir_idx is not None and len(model.pres_dir_idx) > 0):
        amp = float(cfg.get("source_amplitude", 1.0))
        fn = compile_source(src_type, f_center, amp, n_cycles)
        s_pdir = np.array([fn(float(tv)) for tv in t_int], dtype=np.float64)

    return s_u, s_p, s_pdir


def _invert_spd_batch(A: Any, free_2d: Any, xp: Any) -> Any:
    """Invert a batch of ``(N, dim, dim)`` SPD matrices restricted to ``free_2d`` (cuBLAS-free)."""
    if A.shape[0] == 0:
        return xp.zeros_like(A)
    out_dtype = A.dtype
    dim = A.shape[-1]
    A64 = A.astype(xp.float64, copy=False)
    F = free_2d.astype(xp.float64, copy=False)
    eye = xp.eye(dim, dtype=xp.float64)
    # Rescale each block by its max free diagonal before projecting constrained DOFs to 1.0
    # so det(M) stays O(1) without underflow/overflow on sub-mm grids or FP32 inputs.
    has_any_free = xp.any(F > 0.0, axis=-1)
    if bool(xp.any(has_any_free & (~xp.all(xp.isfinite(A64), axis=(-2, -1))))):
        raise ValueError(
            "Poroelastic effective mass matrix is non-finite on active DOFs; use precision='double'"
        )
    diag_A = xp.stack([A64[:, i, i] for i in range(dim)], axis=-1)
    s_raw = xp.max(diag_A * F, axis=-1)
    if bool(xp.any(has_any_free & ((~xp.isfinite(s_raw)) | (s_raw <= 0.0)))):
        raise ValueError(
            "Poroelastic effective mass matrix is non-positive on active DOFs; "
            "use precision='double'"
        )
    has_free = s_raw > 0.0
    s = xp.where(has_free, s_raw, 1.0)
    inv_s = xp.where(has_free, 1.0 / s, 0.0)
    As = A64 * inv_s[:, None, None]
    M = As * (F[:, :, None] * F[:, None, :]) + (1.0 - F)[:, :, None] * eye[None, :, :]
    inv = xp.zeros_like(M)
    if dim == 2:
        a00, a01 = M[:, 0, 0], M[:, 0, 1]
        a10, a11 = M[:, 1, 0], M[:, 1, 1]
        det = a00 * a11 - a01 * a10
        if bool(xp.any(has_any_free & ((~xp.isfinite(det)) | (det <= 0.0)))):
            raise ValueError(
                "Poroelastic effective mass matrix is singular or non-positive-definite on active "
                "DOFs; use precision='double'"
            )
        inv_d = xp.where(det > 0.0, 1.0 / xp.where(det > 0.0, det, 1.0), 0.0)
        inv[:, 0, 0] = a11 * inv_d
        inv[:, 0, 1] = -a01 * inv_d
        inv[:, 1, 0] = -a10 * inv_d
        inv[:, 1, 1] = a00 * inv_d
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
        if bool(xp.any(has_any_free & ((~xp.isfinite(det)) | (det <= 0.0)))):
            raise ValueError(
                "Poroelastic effective mass matrix is singular or non-positive-definite on active "
                "DOFs; use precision='double'"
            )
        inv_d = xp.where(det > 0.0, 1.0 / xp.where(det > 0.0, det, 1.0), 0.0)
        inv[:, 0, 0], inv[:, 0, 1], inv[:, 0, 2] = c00 * inv_d, c10 * inv_d, c20 * inv_d
        inv[:, 1, 0], inv[:, 1, 1], inv[:, 1, 2] = c01 * inv_d, c11 * inv_d, c21 * inv_d
        inv[:, 2, 0], inv[:, 2, 1], inv[:, 2, 2] = c02 * inv_d, c12 * inv_d, c22 * inv_d
    # Undo block scale and zero constrained rows/cols so output dv strictly respects Dirichlet BCs
    res = (inv * inv_s[:, None, None]) * (F[:, :, None] * F[:, None, :])
    return _checked_cast_xp(res, xp, out_dtype, "inv_M_hat_mat")


def _build_imp_2x2_coeffs(
    mp_a: Any,
    mp_b: Any,
    dp_a: Any,
    dp_b: Any,
    wk: Any,
    fa: Any,
    fb: Any,
    half_dt: float,
    xp: Any,
    dtype: Any,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Build cancellation-free, scale-normalized, Dirichlet-projected 2x2 CN membrane coeffs.

    Returns ``(caa, cab, cbb, h_dt, c_pa0, c_pb0)`` in ``dtype`` where:
      ``p[ia] = caa * ra + cab * rb``, ``p[ib] = cab * ra + cbb * rb``.
    """
    f64 = xp.float64
    mp_a64 = mp_a.astype(f64, copy=False)
    mp_b64 = mp_b.astype(f64, copy=False)
    dp_a64 = dp_a.astype(f64, copy=False)
    dp_b64 = dp_b.astype(f64, copy=False)
    wk64 = wk.astype(f64, copy=False)
    fa64 = fa.astype(f64, copy=False)
    fb64 = fb.astype(f64, copy=False)

    da0 = mp_a64 + half_dt * dp_a64
    db0 = mp_b64 + half_dt * dp_b64
    h = half_dt * wk64
    if not (
        bool(xp.all(xp.isfinite(da0)))
        and bool(xp.all(xp.isfinite(db0)))
        and bool(xp.all(xp.isfinite(h)))
    ):
        raise ValueError(
            "Poroelastic non-finite imperfect membrane coefficients; use precision='double'"
        )
    aaa = da0 + h
    abb = db0 + h
    s = xp.maximum(xp.maximum(aaa, abb), 1e-300)
    t_da0 = da0 / s
    t_db0 = db0 / s
    t_h = h / s
    t_aaa = aaa / s
    t_abb = abb / s
    fafb = fa64 * fb64
    # Exact cancellation-free scaled determinant:
    #   fa*fb == 1 -> da0*db0 + h*(da0+db0)
    #   fa*fb == 0 -> (da0+h)*(db0+h)
    t_det = t_da0 * t_db0 + t_h * (t_da0 + t_db0) + (1.0 - fafb) * (t_h * t_h)
    inv_sd = xp.where(t_det > 0.0, 1.0 / (xp.where(t_det > 0.0, t_det, 1.0) * s), 0.0)
    caa = _checked_cast_xp(t_abb * inv_sd * fa64, xp, dtype, "imp_caa")
    cbb = _checked_cast_xp(t_aaa * inv_sd * fb64, xp, dtype, "imp_cbb")
    cab = _checked_cast_xp(t_h * inv_sd * fafb, xp, dtype, "imp_cab")
    h_dt = _checked_cast_xp(h, xp, dtype, "imp_h_dt")
    c_pa0 = _checked_cast_xp(mp_a64 - half_dt * dp_a64, xp, dtype, "imp_c_pa0")
    c_pb0 = _checked_cast_xp(mp_b64 - half_dt * dp_b64, xp, dtype, "imp_c_pb0")
    return caa, cab, cbb, h_dt, c_pa0, c_pb0


class _ImperfectMembranePlan:
    """Dirichlet-projected, scale-normalized CN solver for arbitrary imperfect membrane graphs.

    Disjoint 2-node pairs run in one vectorized 2x2 batch; shared multi-pair / triple-junction
    nodes are partitioned into exact connected components solved with precomputed equilibrated
    inverses (zero overwrites, zero FP32 underflow, exact one-sided Dirichlet BC lifting).
    """

    def __init__(
        self,
        ia_h: np.ndarray,
        ib_h: np.ndarray,
        wk_h: np.ndarray,
        mp_h: np.ndarray,
        dp_h: np.ndarray,
        free_p_h: np.ndarray,
        pdir_unit_h: np.ndarray | None,
        half_dt: float,
        xp: Any,
        dtype: Any,
    ) -> None:
        self.xp = xp
        self.dtype = dtype
        self.pair_batch: tuple[Any, ...] | None = None
        self.comp_batches: list[tuple[Any, ...]] = []
        self.active = False

        if len(ia_h) == 0:
            return

        # Coalesce duplicate pairs and drop self-loops / non-positive conductances
        edge_map: dict[tuple[int, int], float] = {}
        for a_raw, b_raw, w_raw in zip(ia_h, ib_h, wk_h, strict=True):
            a_i, b_i, w_f = int(a_raw), int(b_raw), float(w_raw)
            if a_i == b_i or w_f <= 0.0:
                continue
            key = (a_i, b_i) if a_i < b_i else (b_i, a_i)
            edge_map[key] = edge_map.get(key, 0.0) + w_f
        if not edge_map:
            return
        self.active = True

        # Build adjacency to separate disjoint 2-node pairs from multi-pair components (m >= 3)
        adj: dict[int, list[tuple[int, float]]] = {}
        for (a_i, b_i), w_f in edge_map.items():
            adj.setdefault(a_i, []).append((b_i, w_f))
            adj.setdefault(b_i, []).append((a_i, w_f))

        pair_a: list[int] = []
        pair_b: list[int] = []
        pair_w: list[float] = []
        visited: set[int] = set()
        comps_by_size: dict[int, list[list[int]]] = {}

        for node in sorted(adj):
            if node in visited:
                continue
            # BFS connected component
            comp: list[int] = []
            stack = [node]
            visited.add(node)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nbr, _ in adj[cur]:
                    if nbr not in visited:
                        visited.add(nbr)
                        stack.append(nbr)
            if len(comp) == 2:
                u0, u1 = (comp[0], comp[1]) if comp[0] < comp[1] else (comp[1], comp[0])
                pair_a.append(u0)
                pair_b.append(u1)
                pair_w.append(edge_map[(u0, u1)])
            elif len(comp) >= 3:
                comp.sort()
                comps_by_size.setdefault(len(comp), []).append(comp)

        if pair_a:
            ia_arr = np.asarray(pair_a, dtype=np.int64)
            ib_arr = np.asarray(pair_b, dtype=np.int64)
            wk_arr = np.asarray(pair_w, dtype=np.float64)
            fa_arr = free_p_h[ia_arr]
            fb_arr = free_p_h[ib_arr]
            caa, cab, cbb, h_dt, c_pa0, c_pb0 = _build_imp_2x2_coeffs(
                mp_h[ia_arr],
                mp_h[ib_arr],
                dp_h[ia_arr],
                dp_h[ib_arr],
                wk_arr,
                fa_arr,
                fb_arr,
                half_dt,
                np,
                dtype,
            )
            lift_a: Any | None = None
            lift_b: Any | None = None
            if pdir_unit_h is not None:
                la_h = half_dt * wk_arr * (1.0 - fb_arr) * pdir_unit_h[ib_arr]
                lb_h = half_dt * wk_arr * (1.0 - fa_arr) * pdir_unit_h[ia_arr]
                if np.any(la_h != 0.0) or np.any(lb_h != 0.0):
                    lift_a = _checked_cast_xp(la_h, xp, dtype, "imp_lift_a")
                    lift_b = _checked_cast_xp(lb_h, xp, dtype, "imp_lift_b")
            self.pair_batch = (
                xp.asarray(ia_arr, dtype=xp.int64),
                xp.asarray(ib_arr, dtype=xp.int64),
                xp.asarray(caa, dtype=dtype),
                xp.asarray(cab, dtype=dtype),
                xp.asarray(cbb, dtype=dtype),
                xp.asarray(h_dt, dtype=dtype),
                xp.asarray(c_pa0, dtype=dtype),
                xp.asarray(c_pb0, dtype=dtype),
                lift_a,
                lift_b,
            )

        for m_sz, comp_list in sorted(comps_by_size.items()):
            n_c = len(comp_list)
            nodes_m = np.asarray(comp_list, dtype=np.int64)  # (n_c, m)
            h_L_m = np.zeros((n_c, m_sz, m_sz), dtype=np.float64)
            inv_A_m = np.zeros((n_c, m_sz, m_sz), dtype=np.float64)
            c_p0_m = np.zeros((n_c, m_sz), dtype=np.float64)
            lift_m_h = np.zeros((n_c, m_sz), dtype=np.float64)
            has_lift = False
            for ci, nodes in enumerate(comp_list):
                loc = {nid: idx for idx, nid in enumerate(nodes)}
                L_c = np.zeros((m_sz, m_sz), dtype=np.float64)
                for u_n in nodes:
                    lu = loc[u_n]
                    for v_n, w_f in adj[u_n]:
                        if u_n < v_n:
                            lv = loc[v_n]
                            L_c[lu, lu] += w_f
                            L_c[lv, lv] += w_f
                            L_c[lu, lv] -= w_f
                            L_c[lv, lu] -= w_f
                h_L = half_dt * L_c
                h_L_m[ci] = h_L
                mp_c = mp_h[nodes]
                dp_c = dp_h[nodes]
                f_c = free_p_h[nodes]
                c_p0_m[ci] = mp_c - half_dt * dp_c
                A_c = np.diag(mp_c + half_dt * dp_c) + h_L
                diag_free = np.diag(A_c) * f_c
                d_eq = np.where(f_c > 0.0, 1.0 / np.sqrt(np.maximum(diag_free, 1e-300)), 0.0)
                A_eq = (d_eq[:, None] * A_c * d_eq[None, :]) + np.diag(1.0 - f_c)
                inv_eq = np.linalg.inv(A_eq)
                inv_A_m[ci] = d_eq[:, None] * inv_eq * d_eq[None, :]
                if pdir_unit_h is not None:
                    pdir_c = (1.0 - f_c) * pdir_unit_h[nodes]
                    if np.any(pdir_c != 0.0):
                        lift_m_h[ci] = -(h_L @ pdir_c) * f_c
                        has_lift = True
            self.comp_batches.append(
                (
                    xp.asarray(nodes_m, dtype=xp.int64),
                    _checked_cast_xp(h_L_m, xp, dtype, "imp_h_L"),
                    _checked_cast_xp(inv_A_m, xp, dtype, "imp_inv_A"),
                    _checked_cast_xp(c_p0_m, xp, dtype, "imp_c_p0"),
                    _checked_cast_xp(lift_m_h, xp, dtype, "imp_lift") if has_lift else None,
                )
            )

    def apply(
        self,
        p_out: Any,
        p_old: Any,
        rp: Any,
        dt_f: float,
        s_pdir_next: float,
    ) -> None:
        if not self.active:
            return
        xp = self.xp
        if self.pair_batch is not None:
            ia, ib, caa, cab, cbb, h_dt, c_pa0, c_pb0, lift_a, lift_b = self.pair_batch
            pa0 = p_old[ia]
            pb0 = p_old[ib]
            h_diff = h_dt * (pa0 - pb0)
            ra = c_pa0 * pa0 + dt_f * rp[ia] - h_diff
            rb = c_pb0 * pb0 + dt_f * rp[ib] + h_diff
            if lift_a is not None and lift_b is not None and s_pdir_next != 0.0:
                ra = ra + s_pdir_next * lift_a
                rb = rb + s_pdir_next * lift_b
            p_out[ia] = caa * ra + cab * rb
            p_out[ib] = cab * ra + cbb * rb

        for nodes_m, h_L_m, inv_A_m, c_p0_m, lift_m in self.comp_batches:
            p0_c = p_old[nodes_m]
            r_c = c_p0_m * p0_c + dt_f * rp[nodes_m] - xp.sum(h_L_m * p0_c[:, None, :], axis=-1)
            if lift_m is not None and s_pdir_next != 0.0:
                r_c = r_c + s_pdir_next * lift_m
            p_out[nodes_m] = xp.sum(inv_A_m * r_c[:, None, :], axis=-1)


class _PoroSensorRecorder:
    """Host or GPU-buffered sensor sampler eliminating per-sample full-field D2H stalls."""

    def __init__(
        self,
        model: PoroWaveModel,
        histories: list[np.ndarray],
        *,
        is_gpu: bool,
        dtype: Any,
        n_samples: int,
    ) -> None:
        self.model = model
        self.histories = histories
        self.is_gpu = is_gpu
        self.dtype = dtype
        self.dim = model.dim
        self.obs = model.observable
        self.n_sens = len(model.sensor_coords)
        self.n_comp = len(histories)
        self._buf_rows = 0
        self._buf_pos = 0
        self._flush_start = 0
        self._buf_dev: list[Any] | None = None
        self._S_u_d: Any | None = None
        self._S_p_d: Any | None = None
        self._S_q_d: Any | None = None
        self._has_poro_sens = bool(
            model.sensor_is_poro is not None and np.any(model.sensor_is_poro)
        )
        self._sens_is_poro_d: Any | None = None
        self._sens_phi_d: Any | None = None

        if is_gpu and self.n_sens > 0 and n_samples > 0:
            import cupy as cp
            import cupyx.scipy.sparse as csp

            if self.obs in ("displacement", "velocity") or (
                self.obs == "particle_velocity" and self._has_poro_sens
            ):
                assert model.S_u is not None
                self._S_u_d = csp.csr_matrix(model.S_u.astype(dtype))
            if self.obs == "pressure":
                assert model.S_p is not None
                self._S_p_d = csp.csr_matrix(model.S_p.astype(dtype))
            if self.obs in ("darcy_velocity", "particle_velocity"):
                assert model.S_q_pts is not None
                self._S_q_d = csp.csr_matrix(model.S_q_pts.astype(dtype))
            if self.obs == "particle_velocity" and self._has_poro_sens:
                assert model.sensor_is_poro is not None and model.sensor_phi is not None
                self._sens_is_poro_d = cp.asarray(model.sensor_is_poro, dtype=cp.bool_)[:, None]
                self._sens_phi_d = cp.asarray(model.sensor_phi, dtype=dtype)[:, None]

            row_bytes = max(1, self.n_sens * 8 * max(1, self.n_comp))
            self._buf_rows = history_ring_rows(n_samples, row_bytes, max_rows=None)
            self._buf_dev = [
                cp.empty((self._buf_rows, self.n_sens), dtype=cp.float64)
                for _ in range(self.n_comp)
            ]

    def record(
        self,
        idx: int,
        u: Any,
        v_prev: Any,
        v_curr: Any,
        p: Any,
        q_prev: Any | None,
        q_curr: Any | None,
    ) -> None:
        if self.n_sens == 0:
            return
        if not self.is_gpu or self._buf_dev is None:
            self._record_host(idx, u, v_prev, v_curr, p, q_prev, q_curr)
            return

        import cupy as cp

        if self._buf_pos == 0:
            self._flush_start = idx
        pos = self._buf_pos
        obs = self.obs
        dim = self.dim

        if obs == "displacement":
            assert self._S_u_d is not None
            vals = (self._S_u_d @ u.ravel()).reshape(self.n_sens, dim)
            for d in range(dim):
                self._buf_dev[d][pos, :] = vals[:, d]
        elif obs == "velocity":
            assert self._S_u_d is not None
            v_int = v_curr.ravel() if v_prev is v_curr else 0.5 * (v_prev.ravel() + v_curr.ravel())
            vals = (self._S_u_d @ v_int).reshape(self.n_sens, dim)
            for d in range(dim):
                self._buf_dev[d][pos, :] = vals[:, d]
        elif obs == "pressure":
            assert self._S_p_d is not None
            self._buf_dev[0][pos, :] = self._S_p_d @ p
        elif obs == "darcy_velocity":
            assert self._S_q_d is not None and q_prev is not None and q_curr is not None
            q_c2 = q_curr.reshape(-1, dim)
            if q_prev is q_curr:
                for d in range(dim):
                    self._buf_dev[d][pos, :] = self._S_q_d @ cp.ascontiguousarray(q_c2[:, d])
            else:
                q_p2 = q_prev.reshape(-1, dim)
                for d in range(dim):
                    self._buf_dev[d][pos, :] = self._S_q_d @ (0.5 * (q_p2[:, d] + q_c2[:, d]))
        elif obs == "particle_velocity":
            assert self._S_q_d is not None and q_prev is not None and q_curr is not None
            q_c2 = q_curr.reshape(-1, dim)
            if q_prev is q_curr:
                q_cols = [self._S_q_d @ cp.ascontiguousarray(q_c2[:, d]) for d in range(dim)]
            else:
                q_p2 = q_prev.reshape(-1, dim)
                q_cols = [self._S_q_d @ (0.5 * (q_p2[:, d] + q_c2[:, d])) for d in range(dim)]
            q_s = cp.stack(q_cols, axis=-1)
            if self._has_poro_sens:
                assert (
                    self._S_u_d is not None
                    and self._sens_is_poro_d is not None
                    and self._sens_phi_d is not None
                )
                v_int = (
                    v_curr.ravel() if v_prev is v_curr else 0.5 * (v_prev.ravel() + v_curr.ravel())
                )
                v_s = (self._S_u_d @ v_int).reshape(self.n_sens, dim)
                out = cp.where(self._sens_is_poro_d, v_s + q_s / self._sens_phi_d, q_s)
                for d in range(dim):
                    self._buf_dev[d][pos, :] = out[:, d]
            else:
                for d in range(dim):
                    self._buf_dev[d][pos, :] = q_s[:, d]

        self._buf_pos += 1
        if self._buf_pos >= self._buf_rows:
            self.flush()

    def flush(self) -> None:
        if self._buf_dev is None or self._buf_pos == 0:
            return
        r0 = self._flush_start
        r1 = r0 + self._buf_pos
        for d in range(self.n_comp):
            self.histories[d][r0:r1, :] = self._buf_dev[d][: self._buf_pos, :].get()
        self._buf_pos = 0

    def _record_host(
        self,
        idx: int,
        u: Any,
        v_prev: Any,
        v_curr: Any,
        p: Any,
        q_prev: Any | None,
        q_curr: Any | None,
    ) -> None:
        obs = self.obs
        dim = self.dim
        if obs == "displacement":
            assert self.model.S_u is not None
            vals = (self.model.S_u @ np.asarray(u, dtype=np.float64).ravel()).reshape(-1, dim)
            for d in range(dim):
                self.histories[d][idx, :] = vals[:, d]
        elif obs == "velocity":
            assert self.model.S_u is not None
            v_int = (
                np.asarray(v_curr, dtype=np.float64)
                if v_prev is v_curr
                else 0.5
                * (np.asarray(v_prev, dtype=np.float64) + np.asarray(v_curr, dtype=np.float64))
            )
            vals = (self.model.S_u @ v_int.ravel()).reshape(-1, dim)
            for d in range(dim):
                self.histories[d][idx, :] = vals[:, d]
        elif obs == "pressure":
            assert self.model.S_p is not None
            self.histories[0][idx, :] = self.model.S_p @ np.asarray(p, dtype=np.float64)
        elif obs == "darcy_velocity":
            assert self.model.S_q_pts is not None and q_prev is not None and q_curr is not None
            q_int = (
                np.asarray(q_curr, dtype=np.float64)
                if q_prev is q_curr
                else 0.5
                * (np.asarray(q_prev, dtype=np.float64) + np.asarray(q_curr, dtype=np.float64))
            ).reshape(-1, dim)
            for d in range(dim):
                self.histories[d][idx, :] = self.model.S_q_pts @ q_int[:, d]
        elif obs == "particle_velocity":
            assert self.model.S_q_pts is not None and q_prev is not None and q_curr is not None
            q_int = (
                np.asarray(q_curr, dtype=np.float64)
                if q_prev is q_curr
                else 0.5
                * (np.asarray(q_prev, dtype=np.float64) + np.asarray(q_curr, dtype=np.float64))
            ).reshape(-1, dim)
            q_s = np.column_stack([self.model.S_q_pts @ q_int[:, d] for d in range(dim)])
            if self._has_poro_sens:
                assert self.model.S_u is not None and self.model.sensor_phi is not None
                assert self.model.sensor_is_poro is not None
                v_int = (
                    np.asarray(v_curr, dtype=np.float64)
                    if v_prev is v_curr
                    else 0.5
                    * (np.asarray(v_prev, dtype=np.float64) + np.asarray(v_curr, dtype=np.float64))
                )
                v_s = (self.model.S_u @ v_int.ravel()).reshape(-1, dim)
                mask = self.model.sensor_is_poro[:, None]
                phi = self.model.sensor_phi[:, None]
                out = np.where(mask, v_s + q_s / phi, q_s)
                for d in range(dim):
                    self.histories[d][idx, :] = out[:, d]
            else:
                for d in range(dim):
                    self.histories[d][idx, :] = q_s[:, d]


def _detect_isotropic_voigt(C_arr: np.ndarray, dim: int) -> tuple[bool, np.ndarray, np.ndarray]:
    """Check whether ``C_arr`` of shape ``(..., nv, nv)`` is isotropic and extract ``(lam, mu)``."""
    if C_arr.size == 0:
        empty = np.empty(C_arr.shape[:-2], dtype=np.float64)
        return True, empty, empty
    lam = C_arr[..., 0, 1]
    mu = C_arr[..., 2, 2] if dim == 2 else C_arr[..., 3, 3]
    p = lam + 2.0 * mu
    z = np.zeros_like(lam)
    if dim == 2:
        C_iso = np.stack(
            [
                np.stack([p, lam, z], axis=-1),
                np.stack([lam, p, z], axis=-1),
                np.stack([z, z, mu], axis=-1),
            ],
            axis=-2,
        )
    else:
        C_iso = np.stack(
            [
                np.stack([p, lam, lam, z, z, z], axis=-1),
                np.stack([lam, p, lam, z, z, z], axis=-1),
                np.stack([lam, lam, p, z, z, z], axis=-1),
                np.stack([z, z, z, mu, z, z], axis=-1),
                np.stack([z, z, z, z, mu, z], axis=-1),
                np.stack([z, z, z, z, z, mu], axis=-1),
            ],
            axis=-2,
        )
    scale = max(float(np.max(np.abs(C_arr))), 1.0)
    is_iso = bool(float(np.max(np.abs(C_arr - C_iso))) <= 1e-12 * scale)
    return is_iso, np.ascontiguousarray(lam), np.ascontiguousarray(mu)


class _ThermalPoroState:
    """Crank-Nicolson passive diffusive-memory state for gas-saturated Champoux-Allard JCA."""

    def __init__(
        self,
        thermal_groups: tuple[Any, ...],
        M_p_th_by_grp: Any | None,
        dt_f: float,
        xp: Any,
        dtype: Any,
    ) -> None:
        self.xp = xp
        self.active = bool(thermal_groups) and M_p_th_by_grp is not None
        self.D_th_diag: Any | None = None
        self._groups: list[tuple[Any, Any, Any, Any, Any]] = []
        if not self.active or M_p_th_by_grp is None:
            return
        half_dt = 0.5 * float(dt_f)
        n_p = int(M_p_th_by_grp.shape[1])
        D_tot64 = xp.zeros(n_p, dtype=xp.float64)
        for g_idx, grp in enumerate(thermal_groups):
            m_g64 = xp.asarray(M_p_th_by_grp[g_idx], dtype=xp.float64)
            m_g = _checked_cast_xp(m_g64, xp, dtype, "M_p_th_by_grp")
            w_g64 = xp.asarray(grp.weights, dtype=xp.float64)
            th_g64 = xp.asarray(grp.poles, dtype=xp.float64)
            ht = half_dt * th_g64
            c_k = 1.0 / (1.0 + ht)
            a_k = ((1.0 - ht) * c_k).astype(dtype, copy=False)
            b_k = (ht * c_k).astype(dtype, copy=False)
            wt_c64 = w_g64 * th_g64 * c_k
            wt_c = _checked_cast_xp(wt_c64, xp, dtype, "thermal_wt_c")
            D_tot64 = D_tot64 + m_g64 * xp.sum(wt_c64)
            xi_g = xp.zeros((len(grp.poles), n_p), dtype=dtype)
            self._groups.append((m_g, wt_c, a_k, b_k, xi_g))
        self.D_th_diag = _checked_cast_xp(D_tot64, xp, dtype, "D_th_diag")

    def memory_rhs(self) -> Any:
        xp = self.xp
        out: Any = None
        for m_g, wt_c, _, _, xi_g in self._groups:
            term = m_g * xp.sum(wt_c[:, None] * xi_g, axis=0)
            out = term if out is None else (out + term)
        return out

    def update(self, p_old: Any, p_new: Any) -> None:
        p_sum = p_new + p_old
        for _, _, a_k, b_k, xi_g in self._groups:
            xi_g *= a_k[:, None]
            xi_g += b_k[:, None] * p_sum[None, :]


# ---------------------------------------------------------------------------
# Unified Structured Matrix-Free GLL Backend (2D & 3D, CPU NumPy & GPU CuPy)
# ---------------------------------------------------------------------------
class _StructuredMFBackend:
    """Matrix-free tensor-product GLL backend for 2D/3D layered poroelastic models on CPU or CUDA."""

    def __init__(
        self,
        model: PoroWaveModel,
        xp: Any,
        *,
        is_gpu: bool,
        dtype: Any,
    ) -> None:
        assert model.mf_data is not None
        self.model = model
        self.mf: PoroStructuredMFData = model.mf_data
        self.xp = xp
        self.is_gpu = is_gpu
        self.dtype = dtype
        self.dim = self.mf.dim
        self.deg = self.mf.degree
        self.p1 = self.deg + 1
        self.n_loc = self.p1**self.dim

        mf = self.mf
        self.D1 = xp.asarray(mf.gll_D1, dtype=dtype)
        self.D1_T = xp.ascontiguousarray(self.D1.T)
        self.gw = xp.asarray(mf.gll_weights, dtype=dtype)
        self.hx = float(mf.hx)
        self.hz = float(mf.hz)
        self.inv_hx = 1.0 / self.hx
        self.inv_hz = 1.0 / self.hz if self.dim == 3 else 0.0

        # Solid vertical cell row counts & material tensors
        p1 = self.p1
        self.n_s_rows = len(mf.s_row_node_base)
        self.n_p_rows = len(mf.p_row_node_base)
        self._s_hy = _checked_cast_xp(mf.s_row_hy, xp, dtype, "s_row_hy")
        self._s_inv_hy: Any = (
            _checked_cast_xp(1.0 / mf.s_row_hy, xp, dtype, "s_inv_hy")
            if self.n_s_rows > 0
            else xp.empty(0, dtype=dtype)
        )
        self._s_C = _checked_cast_xp(mf.s_row_C, xp, dtype, "s_row_C")
        s_iso, s_lam_h, s_mu_h = _detect_isotropic_voigt(mf.s_row_C, self.dim)
        self._s_is_iso = s_iso
        self._s_lam = _checked_cast_xp(s_lam_h, xp, dtype, "s_lam") if s_iso else None
        self._s_mu = _checked_cast_xp(s_mu_h, xp, dtype, "s_mu") if s_iso else None
        self._s_2mu = _checked_cast_xp(2.0 * s_mu_h, xp, dtype, "s_2mu") if s_iso else None
        self._s_Cv = (
            _checked_cast_xp(mf.s_row_Cv, xp, dtype, "s_row_Cv")
            if mf.s_row_Cv is not None
            else None
        )
        if mf.s_row_Cv is not None:
            cv_iso, cv_lam_h, cv_mu_h = _detect_isotropic_voigt(mf.s_row_Cv, self.dim)
            self._s_Cv_is_iso = cv_iso
            self._s_Cv_lam = _checked_cast_xp(cv_lam_h, xp, dtype, "s_Cv_lam") if cv_iso else None
            self._s_Cv_mu = _checked_cast_xp(cv_mu_h, xp, dtype, "s_Cv_mu") if cv_iso else None
            self._s_Cv_2mu = (
                _checked_cast_xp(2.0 * cv_mu_h, xp, dtype, "s_Cv_2mu") if cv_iso else None
            )
        else:
            self._s_Cv_is_iso = False
            self._s_Cv_lam = self._s_Cv_mu = self._s_Cv_2mu = None
        self._s_alpha_B = _checked_cast_xp(mf.s_row_alpha_B, xp, dtype, "s_row_alpha_B")
        self._s_alpha_B_voigt = (
            _checked_cast_xp(mf.s_row_alpha_B_voigt, xp, dtype, "s_row_alpha_B_voigt")
            if mf.s_row_alpha_B_voigt is not None
            else None
        )
        self._s_rho = _checked_cast_xp(mf.s_row_rho, xp, dtype, "s_row_rho")
        self._s_gy = _checked_cast_xp(mf.s_row_gy, xp, dtype, "s_row_gy")

        self._p_hy = _checked_cast_xp(mf.p_row_hy, xp, dtype, "p_row_hy")
        self._p_inv_hy: Any = (
            _checked_cast_xp(1.0 / mf.p_row_hy, xp, dtype, "p_inv_hy")
            if self.n_p_rows > 0
            else xp.empty(0, dtype=dtype)
        )
        self._p_rho_f = _checked_cast_xp(mf.p_row_rho_f, xp, dtype, "p_row_rho_f")
        self._p_m = _checked_cast_xp(mf.p_row_m, xp, dtype, "p_row_m")
        self._p_b = _checked_cast_xp(mf.p_row_b, xp, dtype, "p_row_b")
        self._p_alpha_B = _checked_cast_xp(mf.p_row_alpha_B, xp, dtype, "p_row_alpha_B")
        self._p_alpha_B_voigt = (
            _checked_cast_xp(mf.p_row_alpha_B_voigt, xp, dtype, "p_row_alpha_B_voigt")
            if mf.p_row_alpha_B_voigt is not None
            else None
        )
        self._p_gy = _checked_cast_xp(mf.p_row_gy, xp, dtype, "p_row_gy")
        self.has_aniso_pores = bool(
            model.has_anisotropic_pores
            and mf.p_row_m_vec is not None
            and mf.p_row_b_vec is not None
            and mf.p_row_jkd_idx_vec is not None
            and mf.p_row_pore_R is not None
        )
        self._p_m_vec = (
            _checked_cast_xp(mf.p_row_m_vec, xp, dtype, "p_row_m_vec")
            if self.has_aniso_pores
            else None
        )
        self._p_b_vec = (
            _checked_cast_xp(mf.p_row_b_vec, xp, dtype, "p_row_b_vec")
            if self.has_aniso_pores
            else None
        )
        self._p_jkd_idx_vec = (
            xp.asarray(mf.p_row_jkd_idx_vec, dtype=xp.int32) if self.has_aniso_pores else None
        )
        self._p_pore_R = (
            _checked_cast_xp(mf.p_row_pore_R, xp, dtype, "p_row_pore_R")
            if self.has_aniso_pores
            else None
        )
        self.M_p_th_by_grp = (
            _checked_cast_xp(mf.M_p_th_by_grp, xp, dtype, "M_p_th_by_grp")
            if mf.M_p_th_by_grp is not None
            else None
        )

        self._gx_cell = _checked_cast_xp(mf.gx_cell, xp, dtype, "gx_cell")
        self._gz_cell = (
            _checked_cast_xp(mf.gz_cell, xp, dtype, "gz_cell") if mf.gz_cell is not None else None
        )
        self.alpha_sp = float(mf.alpha_sp)
        self.beta_sp = float(mf.beta_sp)

        # Grids and masks
        self.free_s = xp.asarray(mf.free_s_grid, dtype=dtype)
        self.free_p = xp.asarray(mf.free_p_grid, dtype=dtype)
        self.M_p_lump = _checked_cast_xp(mf.M_p_lump_grid, xp, dtype, "M_p_lump")
        self.D_p_diag = _checked_cast_xp(mf.D_p_diag_grid, xp, dtype, "D_p_diag")
        _check_fp32_pos_mass(mf.M_p_lump_grid, self.M_p_lump, mf.free_p_grid, xp, "M_p_lump")

        # Horizontal plane boundary area weights for C_if and imperfect membranes
        wx_1d = np.zeros(mf.Nx, dtype=np.float64)
        for ix in range(mf.nx):
            for a in range(p1):
                gid = (ix * self.deg + a) % mf.Nx if mf.periodic_x else (ix * self.deg + a)
                wx_1d[gid] += self.hx * mf.gll_weights[a]
        if self.dim == 3:
            wz_1d = np.zeros(mf.Nz, dtype=np.float64)
            for iz in range(mf.nz):
                for a in range(p1):
                    gid = (iz * self.deg + a) % mf.Nz if mf.periodic_z else (iz * self.deg + a)
                    wz_1d[gid] += self.hz * mf.gll_weights[a]
            w_area = wz_1d[:, None] * wx_1d[None, :]
        else:
            w_area = wx_1d
        self._w_area = _checked_cast_xp(w_area, xp, dtype, "w_area")

        # Precompute 2D/3D cell GLL weight tensors & sponge fields
        self.q_shape: tuple[int, ...]
        if self.dim == 2:
            # Solid cell shape: (n_s_rows, nx, p1_y, p1_x)
            self._s_vol = xp.broadcast_to(
                self._s_hy[:, None, None, None]
                * self.hx
                * self.gw[None, None, :, None]
                * self.gw[None, None, None, :],
                (self.n_s_rows, mf.nx, p1, p1),
            ).copy()
            self._s_gsp = self._s_gy[:, None, :, None] + self._gx_cell[None, :, None, :]
            self._p_vol = xp.broadcast_to(
                self._p_hy[:, None, None, None]
                * self.hx
                * self.gw[None, None, :, None]
                * self.gw[None, None, None, :],
                (self.n_p_rows, mf.nx, p1, p1),
            ).copy()
            self._p_gsp = self._p_gy[:, None, :, None] + self._gx_cell[None, :, None, :]
            self.q_shape = (self.n_p_rows, mf.nx, p1, p1, 2)
        else:
            # 3D cell shape: (n_rows, nz, nx, p1_y, p1_z, p1_x)
            self._s_vol = xp.broadcast_to(
                self._s_hy[:, None, None, None, None, None]
                * (self.hz * self.hx)
                * self.gw[None, None, None, :, None, None]
                * self.gw[None, None, None, None, :, None]
                * self.gw[None, None, None, None, None, :],
                (self.n_s_rows, mf.nz, mf.nx, p1, p1, p1),
            ).copy()
            assert self._gz_cell is not None
            self._s_gsp = (
                self._s_gy[:, None, None, :, None, None]
                + self._gz_cell[None, :, None, None, :, None]
                + self._gx_cell[None, None, :, None, None, :]
            )
            self._p_vol = xp.broadcast_to(
                self._p_hy[:, None, None, None, None, None]
                * (self.hz * self.hx)
                * self.gw[None, None, None, :, None, None]
                * self.gw[None, None, None, None, :, None]
                * self.gw[None, None, None, None, None, :],
                (self.n_p_rows, mf.nz, mf.nx, p1, p1, p1),
            ).copy()
            self._p_gsp = (
                self._p_gy[:, None, None, :, None, None]
                + self._gz_cell[None, :, None, None, :, None]
                + self._gx_cell[None, None, :, None, None, :]
            )
            self.q_shape = (self.n_p_rows, mf.nz, mf.nx, p1, p1, p1, 3)

        # Precompute flat scatter indices for solid and pressure cells (vectorized np.add.at / cp.add.at)
        self._build_scatter_maps()

        # Precompute bulk solid lumped mass & mass sponge on solid grid
        self.M_u_rho = self._scatter_s_scalar(self._s_vol * self._expand_s_y(self._s_rho))
        if dtype == xp.float32 and self.M_u_rho.size > 0 and self.n_s_rows > 0:
            s_hy64 = xp.asarray(mf.s_row_hy, dtype=xp.float64)
            gw64 = xp.asarray(mf.gll_weights, dtype=xp.float64)
            if self.dim == 2:
                s_vol64 = xp.broadcast_to(
                    s_hy64[:, None, None, None]
                    * self.hx
                    * gw64[None, None, :, None]
                    * gw64[None, None, None, :],
                    (self.n_s_rows, mf.nx, p1, p1),
                )
            else:
                s_vol64 = xp.broadcast_to(
                    s_hy64[:, None, None, None, None, None]
                    * (self.hz * self.hx)
                    * gw64[None, None, None, :, None, None]
                    * gw64[None, None, None, None, :, None]
                    * gw64[None, None, None, None, None, :],
                    (self.n_s_rows, mf.nz, mf.nx, p1, p1, p1),
                )
            m_u_rho64 = xp.zeros(self.model.n_solid_nodes, dtype=xp.float64)
            self._scatter_add(
                m_u_rho64,
                self._s_flat_idx,
                (s_vol64 * self._expand_s_y(xp.asarray(mf.s_row_rho, dtype=xp.float64))).ravel(),
            )
            _check_fp32_pos_mass(m_u_rho64, self.M_u_rho, mf.free_s_grid, xp, "M_u_rho")
        self.M_u_sp = (
            self._scatter_s_scalar(
                self.alpha_sp * self._s_gsp * self._s_vol * self._expand_s_y(self._s_rho)
            )
            if self.alpha_sp > 0.0
            else xp.zeros_like(self.M_u_rho)
        )
        if (
            dtype == xp.float32
            and self.M_u_sp.size > 0
            and not bool(xp.all(xp.isfinite(self.M_u_sp)))
        ):
            raise ValueError("Poroelastic FP32 overflow in 'M_u_sp'; use precision='double'")

        # Precompute JKD padded pole tables (G+1, L_max) for fully vectorized updates on CPU & GPU
        self.max_poles = max((len(g.poles) for g in model.jkd_groups), default=0)
        n_grp = len(model.jkd_groups) + 1
        w_tab = np.zeros((n_grp, self.max_poles), dtype=np.float64)
        th_tab = np.zeros((n_grp, self.max_poles), dtype=np.float64)
        for gi, grp in enumerate(model.jkd_groups, start=1):
            L = len(grp.poles)
            w_tab[gi, :L] = grp.weights
            th_tab[gi, :L] = grp.poles
        self._jkd_w_tab64 = xp.asarray(w_tab, dtype=xp.float64)
        self._jkd_th_tab64 = xp.asarray(th_tab, dtype=xp.float64)
        self._p_jkd_idx = xp.asarray(mf.p_row_jkd_idx, dtype=xp.int32)  # (n_p_rows, p1)

    def _expand_s_y(self, arr_ry: Any) -> Any:
        tail = (slice(None),) * (arr_ry.ndim - 2)
        if self.dim == 2:
            return arr_ry[(slice(None), None, slice(None), None, *tail)]
        return arr_ry[(slice(None), None, None, slice(None), None, None, *tail)]

    def _expand_p_y(self, arr_ry: Any) -> Any:
        tail = (slice(None),) * (arr_ry.ndim - 2)
        if self.dim == 2:
            return arr_ry[(slice(None), None, slice(None), None, *tail)]
        return arr_ry[(slice(None), None, None, slice(None), None, None, *tail)]

    def _build_scatter_maps(self) -> None:
        mf = self.mf
        xp = self.xp
        p1 = self.p1
        ax = np.arange(p1, dtype=np.int64)
        ix_m = np.arange(mf.nx, dtype=np.int64)[:, None] * self.deg + ax[None, :]
        if mf.periodic_x:
            ix_m %= mf.Nx

        if self.dim == 2:
            if self.n_s_rows > 0:
                sy = mf.s_row_node_base[:, None].astype(np.int64) + ax[None, :]
                s_flat = sy[:, None, :, None] * mf.Nx + ix_m[None, :, None, :]
                self._s_flat_idx = xp.asarray(s_flat.ravel(), dtype=xp.int64)
            else:
                self._s_flat_idx = xp.empty(0, dtype=xp.int64)

            if self.n_p_rows > 0:
                py = mf.p_row_node_base[:, None].astype(np.int64) + ax[None, :]
                p_flat = py[:, None, :, None] * mf.Nx + ix_m[None, :, None, :]
                self._p_flat_idx = xp.asarray(p_flat.ravel(), dtype=xp.int64)
                # Map poro pressure cells -> solid flat node index (-1 for fluid)
                ps_y = np.where(
                    mf.p_row_s_node_base[:, None] >= 0,
                    mf.p_row_s_node_base[:, None].astype(np.int64) + ax[None, :],
                    0,
                )
                ps_flat = ps_y[:, None, :, None] * mf.Nx + ix_m[None, :, None, :]
                self._ps_flat_idx = xp.asarray(ps_flat.ravel(), dtype=xp.int64)
                self._p_poro_mask_flat = xp.asarray(
                    np.broadcast_to(
                        mf.p_row_is_poro[:, None, None, None], (self.n_p_rows, mf.nx, p1, p1)
                    ).ravel(),
                    dtype=bool,
                )
                # Map solid cells -> pressure flat node index for poro solid cells
                sp_y = np.where(
                    mf.s_row_p_node_base[:, None] >= 0,
                    mf.s_row_p_node_base[:, None].astype(np.int64) + ax[None, :],
                    0,
                )
                sp_flat = sp_y[:, None, :, None] * mf.Nx + ix_m[None, :, None, :]
                self._sp_flat_idx = xp.asarray(sp_flat.ravel(), dtype=xp.int64)
            else:
                self._p_flat_idx = xp.empty(0, dtype=xp.int64)
                self._ps_flat_idx = xp.empty(0, dtype=xp.int64)
                self._p_poro_mask_flat = xp.empty(0, dtype=bool)
                self._sp_flat_idx = xp.empty(0, dtype=xp.int64)
        else:
            iz_m = np.arange(mf.nz, dtype=np.int64)[:, None] * self.deg + ax[None, :]
            if mf.periodic_z:
                iz_m %= mf.Nz
            if self.n_s_rows > 0:
                sy = mf.s_row_node_base[:, None].astype(np.int64) + ax[None, :]
                s_flat = (
                    sy[:, None, None, :, None, None] * mf.Nz + iz_m[None, :, None, None, :, None]
                ) * mf.Nx + ix_m[None, None, :, None, None, :]
                self._s_flat_idx = xp.asarray(s_flat.ravel(), dtype=xp.int64)
            else:
                self._s_flat_idx = xp.empty(0, dtype=xp.int64)

            if self.n_p_rows > 0:
                py = mf.p_row_node_base[:, None].astype(np.int64) + ax[None, :]
                p_flat = (
                    py[:, None, None, :, None, None] * mf.Nz + iz_m[None, :, None, None, :, None]
                ) * mf.Nx + ix_m[None, None, :, None, None, :]
                self._p_flat_idx = xp.asarray(p_flat.ravel(), dtype=xp.int64)
                ps_y = np.where(
                    mf.p_row_s_node_base[:, None] >= 0,
                    mf.p_row_s_node_base[:, None].astype(np.int64) + ax[None, :],
                    0,
                )
                ps_flat = (
                    ps_y[:, None, None, :, None, None] * mf.Nz + iz_m[None, :, None, None, :, None]
                ) * mf.Nx + ix_m[None, None, :, None, None, :]
                self._ps_flat_idx = xp.asarray(ps_flat.ravel(), dtype=xp.int64)
                self._p_poro_mask_flat = xp.asarray(
                    np.broadcast_to(
                        mf.p_row_is_poro[:, None, None, None, None, None],
                        (self.n_p_rows, mf.nz, mf.nx, p1, p1, p1),
                    ).ravel(),
                    dtype=bool,
                )
                sp_y = np.where(
                    mf.s_row_p_node_base[:, None] >= 0,
                    mf.s_row_p_node_base[:, None].astype(np.int64) + ax[None, :],
                    0,
                )
                sp_flat = (
                    sp_y[:, None, None, :, None, None] * mf.Nz + iz_m[None, :, None, None, :, None]
                ) * mf.Nx + ix_m[None, None, :, None, None, :]
                self._sp_flat_idx = xp.asarray(sp_flat.ravel(), dtype=xp.int64)
            else:
                self._p_flat_idx = xp.empty(0, dtype=xp.int64)
                self._ps_flat_idx = xp.empty(0, dtype=xp.int64)
                self._p_poro_mask_flat = xp.empty(0, dtype=bool)
                self._sp_flat_idx = xp.empty(0, dtype=xp.int64)

        # Compact indices for poro-only entries of pressure cells (used for solid inertial scatter)
        self._all_p_poro = bool(
            self.n_p_rows > 0 and self.n_s_rows > 0 and np.all(mf.p_row_is_poro)
        )
        self._poro_pt_idx = xp.flatnonzero(self._p_poro_mask_flat)
        self._poro_s_target = (
            self._ps_flat_idx if self._all_p_poro else self._ps_flat_idx[self._poro_pt_idx]
        )

    def _scatter_add(self, out: Any, idx: Any, vals: Any) -> None:
        self.xp.add.at(out, idx, vals)

    def _scatter_s_scalar(self, cell_vals: Any) -> Any:
        """Scatter scalar cell-node tensor onto ``(n_solid_nodes,)``."""
        xp = self.xp
        n_s = self.model.n_solid_nodes
        out = xp.zeros(n_s, dtype=cell_vals.dtype)
        if n_s > 0:
            self._scatter_add(out, self._s_flat_idx, cell_vals.ravel())
        return out

    def _scatter_s_vec(self, cell_vec: Any) -> Any:
        """Scatter ``(..., dim)`` cell-node vector onto ``(n_solid_nodes, dim)``."""
        xp = self.xp
        n_s = self.model.n_solid_nodes
        out = xp.zeros((n_s, self.dim), dtype=cell_vec.dtype)
        if n_s > 0:
            flat_v = cell_vec.reshape(-1, self.dim)
            for d in range(self.dim):
                self._scatter_add(out[:, d], self._s_flat_idx, flat_v[:, d])
        return out

    def _scatter_p_scalar(self, cell_vals: Any) -> Any:
        """Scatter scalar cell-node tensor onto ``(n_pressure_nodes,)``."""
        xp = self.xp
        n_p = self.model.n_pressure_nodes
        out = xp.zeros(n_p, dtype=cell_vals.dtype)
        if n_p > 0:
            self._scatter_add(out, self._p_flat_idx, cell_vals.ravel())
        return out

    def _cell_shape_s(self) -> tuple[int, ...]:
        if self.dim == 2:
            return (self.n_s_rows, self.mf.nx, self.p1, self.p1)
        return (self.n_s_rows, self.mf.nz, self.mf.nx, self.p1, self.p1, self.p1)

    def _cell_shape_p(self) -> tuple[int, ...]:
        if self.dim == 2:
            return (self.n_p_rows, self.mf.nx, self.p1, self.p1)
        return (self.n_p_rows, self.mf.nz, self.mf.nx, self.p1, self.p1, self.p1)

    def _d1_fwd(self, arr: Any, axis: int) -> Any:
        """Apply 1D reference derivative ``D1`` along ``axis`` (cuBLAS-free on GPU)."""
        xp = self.xp
        if self.is_gpu:
            a = arr if axis == -1 else xp.moveaxis(arr, axis, -1)
            out = xp.sum(a[..., None, :] * self.D1, axis=-1)
            return out if axis == -1 else xp.moveaxis(out, -1, axis)
        out = xp.tensordot(arr, self.D1, axes=([axis], [1]))
        return out if axis == -1 else xp.moveaxis(out, -1, axis)

    def _d1_adj(self, arr: Any, axis: int) -> Any:
        """Apply transpose ``D1^T`` along ``axis`` (cuBLAS-free on GPU)."""
        xp = self.xp
        if self.is_gpu:
            a = arr if axis == -1 else xp.moveaxis(arr, axis, -1)
            out = xp.sum(a[..., None, :] * self.D1_T, axis=-1)
            return out if axis == -1 else xp.moveaxis(out, -1, axis)
        out = xp.tensordot(arr, self.D1, axes=([axis], [0]))
        return out if axis == -1 else xp.moveaxis(out, -1, axis)

    def _grad_scalar_p(self, p_flat: Any) -> Any:
        """Matrix-free element-local gradient ``G_p p`` -> shape ``(*cell_shape_p, dim)``."""
        xp = self.xp
        p_cell = p_flat[self._p_flat_idx].reshape(self._cell_shape_p())
        if self.dim == 2:
            # p_cell: (ry, nx, ay, ax)
            gx = self._d1_fwd(p_cell, -1) * self.inv_hx
            gy = self._d1_fwd(p_cell, -2) * self._p_inv_hy[:, None, None, None]
            return xp.stack([gx, gy], axis=-1)
        # 3D: (ry, nz, nx, ay, az, ax)
        gx = self._d1_fwd(p_cell, -1) * self.inv_hx
        gy = self._d1_fwd(p_cell, -3) * self._p_inv_hy[:, None, None, None, None, None]
        gz = self._d1_fwd(p_cell, -2) * self.inv_hz
        return xp.stack([gx, gy, gz], axis=-1)

    def _div_flux_p(self, wq_cell: Any) -> Any:
        """Matrix-free exact transpose ``G_p^T (W q)`` -> shape ``(n_pressure_nodes,)``."""
        if self.dim == 2:
            # wq_cell: (ry, nx, ay, ax, 2)
            rx = self._d1_adj(wq_cell[..., 0], -1) * self.inv_hx
            ry = self._d1_adj(wq_cell[..., 1], -2) * self._p_inv_hy[:, None, None, None]
            return self._scatter_p_scalar(rx + ry)
        rx = self._d1_adj(wq_cell[..., 0], -1) * self.inv_hx
        ry = self._d1_adj(wq_cell[..., 1], -3) * self._p_inv_hy[:, None, None, None, None, None]
        rz = self._d1_adj(wq_cell[..., 2], -2) * self.inv_hz
        return self._scatter_p_scalar(rx + ry + rz)

    def _solid_internal_and_biot(
        self,
        u_nodal: Any,  # (n_s_nodes, dim)
        v_nodal: Any | None,  # (n_s_nodes, dim) or None
        p_flat: Any | None,  # (n_p_nodes,) or None
        *,
        include_k: bool = True,
        include_d: bool = True,
        include_p: bool = True,
    ) -> Any:
        """Matrix-free ``K_u u + D_u_visc v - Q_alpha p + C_if p`` -> ``(n_s_nodes, dim)``."""
        xp = self.xp
        dtypes = [self.dtype]
        if include_k:
            dtypes.append(u_nodal.dtype)
        if include_d and v_nodal is not None:
            dtypes.append(v_nodal.dtype)
        if include_p and p_flat is not None:
            dtypes.append(p_flat.dtype)
        work_dtype = xp.result_type(*dtypes)

        if self.n_s_rows == 0:
            return xp.zeros((0, self.dim), dtype=work_dtype)

        c_sh = self._cell_shape_s()
        nv = 6 if self.dim == 3 else 3

        def _strain_of(vec_nodal: Any) -> Any:
            uc = vec_nodal[self._s_flat_idx].reshape((*c_sh, self.dim))
            if self.dim == 2:
                ux, uy = uc[..., 0], uc[..., 1]
                ihy = self._s_inv_hy[:, None, None, None]
                dux_dx = self._d1_fwd(ux, -1) * self.inv_hx
                dux_dy = self._d1_fwd(ux, -2) * ihy
                duy_dx = self._d1_fwd(uy, -1) * self.inv_hx
                duy_dy = self._d1_fwd(uy, -2) * ihy
                return xp.stack([dux_dx, duy_dy, dux_dy + duy_dx], axis=-1)
            ux, uy, uz = uc[..., 0], uc[..., 1], uc[..., 2]
            ihy = self._s_inv_hy[:, None, None, None, None, None]
            dux_dx = self._d1_fwd(ux, -1) * self.inv_hx
            dux_dy = self._d1_fwd(ux, -3) * ihy
            dux_dz = self._d1_fwd(ux, -2) * self.inv_hz
            duy_dx = self._d1_fwd(uy, -1) * self.inv_hx
            duy_dy = self._d1_fwd(uy, -3) * ihy
            duy_dz = self._d1_fwd(uy, -2) * self.inv_hz
            duz_dx = self._d1_fwd(uz, -1) * self.inv_hx
            duz_dy = self._d1_fwd(uz, -3) * ihy
            duz_dz = self._d1_fwd(uz, -2) * self.inv_hz
            return xp.stack(
                [dux_dx, duy_dy, duz_dz, duy_dz + duz_dy, dux_dz + duz_dx, dux_dy + duy_dx],
                axis=-1,
            )

        def _apply_iso(eps: Any, lam_ry: Any, mu_ry: Any, two_mu_ry: Any) -> Any:
            lam_e = self._expand_s_y(lam_ry)
            mu_e = self._expand_s_y(mu_ry)
            tmu_e = self._expand_s_y(two_mu_ry)
            if self.dim == 2:
                e0, e1, e2 = eps[..., 0], eps[..., 1], eps[..., 2]
                ltr = lam_e * (e0 + e1)
                return xp.stack([ltr + tmu_e * e0, ltr + tmu_e * e1, mu_e * e2], axis=-1)
            e0, e1, e2 = eps[..., 0], eps[..., 1], eps[..., 2]
            ltr = lam_e * (e0 + e1 + e2)
            return xp.stack(
                [
                    ltr + tmu_e * e0,
                    ltr + tmu_e * e1,
                    ltr + tmu_e * e2,
                    mu_e * eps[..., 3],
                    mu_e * eps[..., 4],
                    mu_e * eps[..., 5],
                ],
                axis=-1,
            )

        def _apply_aniso(eps: Any, C_ry: Any) -> Any:
            C_exp = self._expand_s_y(C_ry)
            if not self.is_gpu:
                return xp.einsum("...ij,...j->...i", C_exp, eps)
            return xp.sum(C_exp * eps[..., None, :], axis=-1)

        has_ksp = bool(
            include_d
            and v_nodal is not None
            and self.beta_sp > 0.0
            and self.model.has_stiffness_sponge
        )
        has_cv = bool(include_d and v_nodal is not None and self._s_Cv is not None)
        eps_v = _strain_of(v_nodal) if (has_ksp or has_cv) else None

        sig: Any | None = None
        if include_k or has_ksp:
            if include_k and has_ksp and eps_v is not None:
                eps_eff = _strain_of(u_nodal) + (self.beta_sp * self._s_gsp[..., None]) * eps_v
            elif include_k:
                eps_eff = _strain_of(u_nodal)
            else:
                assert eps_v is not None
                eps_eff = (self.beta_sp * self._s_gsp[..., None]) * eps_v
            if (
                self._s_is_iso
                and self._s_lam is not None
                and self._s_mu is not None
                and self._s_2mu is not None
            ):
                sig = _apply_iso(eps_eff, self._s_lam, self._s_mu, self._s_2mu)
            else:
                sig = _apply_aniso(eps_eff, self._s_C)

        if has_cv and eps_v is not None and self._s_Cv is not None:
            if (
                self._s_Cv_is_iso
                and self._s_Cv_lam is not None
                and self._s_Cv_mu is not None
                and self._s_Cv_2mu is not None
            ):
                sig_cv = _apply_iso(eps_v, self._s_Cv_lam, self._s_Cv_mu, self._s_Cv_2mu)
            else:
                sig_cv = _apply_aniso(eps_v, self._s_Cv)
            sig = sig_cv if sig is None else (sig + sig_cv)

        if sig is None:
            sig = xp.zeros((*c_sh, nv), dtype=work_dtype)

        if include_p and p_flat is not None and self.n_p_rows > 0:
            # Subtract alpha_B * p (or Voigt tensor alpha_B_voigt * p) from drained stress
            p_on_s = p_flat[self._sp_flat_idx].reshape(c_sh)
            if self._s_alpha_B_voigt is not None:
                sig = sig - self._expand_s_y(self._s_alpha_B_voigt) * p_on_s[..., None]
            else:
                ab_p = self._expand_s_y(self._s_alpha_B) * p_on_s
                for d in range(self.dim):
                    sig[..., d] = sig[..., d] - ab_p

        # Multiply by cell GLL quadrature weights and apply B^T
        wsig = sig * self._s_vol[..., None]
        if self.dim == 2:
            ihy = self._s_inv_hy[:, None, None, None]
            fx = self._d1_adj(wsig[..., 0], -1) * self.inv_hx + self._d1_adj(wsig[..., 2], -2) * ihy
            fy = self._d1_adj(wsig[..., 2], -1) * self.inv_hx + self._d1_adj(wsig[..., 1], -2) * ihy
            res = self._scatter_s_vec(xp.stack([fx, fy], axis=-1))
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
            res = self._scatter_s_vec(xp.stack([fx, fy, fz], axis=-1))

        # Add solid-fluid interface coupling +C_if p on y-component
        if include_p and p_flat is not None and self.mf.sf_interfaces:
            n_plane = self.mf.Nz * self.mf.Nx
            p_rows = p_flat.reshape(self.mf.Ny_f, n_plane)
            res_rows = res.reshape(self.mf.Ny_s, n_plane, self.dim)
            wa = self._w_area.ravel()
            for s_r, p_r, sign_y in self.mf.sf_interfaces:
                res_rows[s_r, :, 1] += sign_y * wa * p_rows[p_r]
        return res

    def _biot_div_v_and_if(self, v_nodal: Any) -> Any:
        """Matrix-free ``B_tot^T v = (Q_alpha^T - C_if^T) v`` -> ``(n_pressure_nodes,)``."""
        xp = self.xp
        work_dtype = xp.result_type(self.dtype, v_nodal.dtype)
        if self.n_p_rows == 0:
            return xp.zeros(0, dtype=work_dtype)
        out = xp.zeros(self.model.n_pressure_nodes, dtype=work_dtype)
        if self.n_s_rows > 0:
            c_sh = self._cell_shape_p()
            vc = v_nodal[self._ps_flat_idx].reshape((*c_sh, self.dim))
            if self._p_alpha_B_voigt is not None:
                if self.dim == 2:
                    vx, vy = vc[..., 0], vc[..., 1]
                    ihy = self._p_inv_hy[:, None, None, None]
                    eps_v = xp.stack(
                        [
                            self._d1_fwd(vx, -1) * self.inv_hx,
                            self._d1_fwd(vy, -2) * ihy,
                            self._d1_fwd(vx, -2) * ihy + self._d1_fwd(vy, -1) * self.inv_hx,
                        ],
                        axis=-1,
                    )
                else:
                    vx, vy, vz = vc[..., 0], vc[..., 1], vc[..., 2]
                    ihy = self._p_inv_hy[:, None, None, None, None, None]
                    eps_v = xp.stack(
                        [
                            self._d1_fwd(vx, -1) * self.inv_hx,
                            self._d1_fwd(vy, -3) * ihy,
                            self._d1_fwd(vz, -2) * self.inv_hz,
                            self._d1_fwd(vy, -2) * self.inv_hz + self._d1_fwd(vz, -3) * ihy,
                            self._d1_fwd(vx, -2) * self.inv_hz + self._d1_fwd(vz, -1) * self.inv_hx,
                            self._d1_fwd(vx, -3) * ihy + self._d1_fwd(vy, -1) * self.inv_hx,
                        ],
                        axis=-1,
                    )
                ab_eps = xp.sum(self._expand_p_y(self._p_alpha_B_voigt) * eps_v, axis=-1)
                out = self._scatter_p_scalar(self._p_vol * ab_eps)
            else:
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
                out = self._scatter_p_scalar(
                    self._p_vol * self._expand_p_y(self._p_alpha_B) * div_v
                )

        if self.mf.sf_interfaces and self.n_s_rows > 0:
            n_plane = self.mf.Nz * self.mf.Nx
            v_rows = v_nodal.reshape(self.mf.Ny_s, n_plane, self.dim)
            out_rows = out.reshape(self.mf.Ny_f, n_plane)
            wa = self._w_area.ravel()
            for s_r, p_r, sign_y in self.mf.sf_interfaces:
                out_rows[p_r] -= sign_y * wa * v_rows[s_r, :, 1]
        return out

    def compute_stability_bounds(self) -> tuple[float, float]:
        """Compute exact ``(omega_max, gamma_D)`` via float64 S_up-symmetric power iteration."""
        # Always compute spectral bounds from un-truncated float64 mf arrays (prevents FP32 loss)
        if self.dtype != self.xp.float64:
            return _StructuredMFBackend(
                self.model, self.xp, is_gpu=self.is_gpu, dtype=self.xp.float64
            ).compute_stability_bounds()
        xp = self.xp
        f64 = xp.float64
        n_s = self.model.n_solid_nodes
        n_p = self.model.n_pressure_nodes
        free_s_2d = self.free_s.reshape(n_s, self.dim).astype(f64, copy=False)
        free_p_1d = self.free_p.ravel().astype(f64, copy=False)
        mp_lump64 = self.M_p_lump.ravel().astype(f64, copy=False)
        p_vol64 = self._p_vol.astype(f64, copy=False)

        # Inviscid (b = 0) effective solid mass M_hat = M_rho - sum W * rho_f^2 / m in float64
        m_cell = self._expand_p_y(self._p_m).astype(f64, copy=False)
        rf_cell = self._expand_p_y(self._p_rho_f).astype(f64, copy=False)
        inv_m_cell = 1.0 / m_cell
        M_hat = self.M_u_rho.astype(f64, copy=True)
        has_poro = n_s > 0 and n_p > 0 and len(self._poro_pt_idx) > 0
        if has_poro:
            sub_flat = (p_vol64 * (rf_cell * rf_cell) * inv_m_cell).ravel()
            sub_term = sub_flat if self._all_p_poro else sub_flat[self._poro_pt_idx]
            self._scatter_add(M_hat, self._poro_s_target, -sub_term)
        inv_M_hat = xp.where(M_hat > 0.0, 1.0 / M_hat, 0.0)[:, None] * free_s_2d
        inv_M_p = xp.where(mp_lump64 > 0.0, 1.0 / mp_lump64, 0.0) * free_p_1d

        w_rf_invm = (
            (p_vol64 * rf_cell * inv_m_cell).ravel()
            if (has_poro and self._all_p_poro)
            else ((p_vol64 * rf_cell * inv_m_cell).ravel()[self._poro_pt_idx] if has_poro else None)
        )
        rf_invm_poro = (
            xp.broadcast_to(rf_cell * inv_m_cell, self._cell_shape_p()).ravel()
            if (has_poro and self._all_p_poro)
            else (
                xp.broadcast_to(rf_cell * inv_m_cell, self._cell_shape_p()).ravel()[
                    self._poro_pt_idx
                ]
                if has_poro
                else None
            )
        )

        rng = np.random.default_rng(20260401)
        u = xp.asarray(rng.standard_normal((n_s, self.dim)), dtype=f64) * free_s_2d
        p = xp.asarray(rng.standard_normal(n_p), dtype=f64) * free_p_1d
        ku = (
            self._solid_internal_and_biot(
                u, None, None, include_k=True, include_d=False, include_p=False
            )
            if n_s > 0
            else xp.zeros((0, self.dim), dtype=f64)
        )

        # Exact S_up = diag(K_u, M_p) symmetric energy inner product:
        #   <(u1, p1), (u2, p2)>_{S_up} = (K_u u1) . u2 + p1 . (M_p p2)
        def _sup_dot(ku_a: Any, p_a: Any, u_b: Any, p_b: Any) -> float:
            val = 0.0
            if n_s > 0:
                val += float(xp.sum(ku_a * u_b))
            if n_p > 0:
                val += float(xp.sum(mp_lump64 * p_a * p_b))
            return val

        nrm = math.sqrt(max(_sup_dot(ku, p, u, p), 0.0))
        if nrm > 1e-300:
            u = u / nrm
            ku = ku / nrm
            p = p / nrm

        lam_max = 0.0
        prev_rq = 0.0
        for it in range(100):
            # f_u = -K_u u + B_tot p + sum W * (rho_f / m) * grad(p)
            if n_s > 0 and n_p > 0:
                fp_to_u = -self._solid_internal_and_biot(
                    u, None, p, include_k=False, include_d=False, include_p=True
                )
                rhs_u = -ku + fp_to_u
            elif n_s > 0:
                rhs_u = -ku
            else:
                rhs_u = xp.zeros((0, self.dim), dtype=f64)
            gp = self._grad_scalar_p(p) if n_p > 0 else None
            if has_poro and gp is not None and w_rf_invm is not None:
                gp_flat = gp.reshape(-1, self.dim)
                gp_poro = gp_flat if self._all_p_poro else gp_flat[self._poro_pt_idx]
                for d in range(self.dim):
                    self._scatter_add(rhs_u[:, d], self._poro_s_target, w_rf_invm * gp_poro[:, d])
            au = rhs_u * inv_M_hat if n_s > 0 else xp.zeros((0, self.dim), dtype=f64)

            if n_p > 0 and gp is not None:
                aq = -gp * inv_m_cell[..., None]
                if has_poro and rf_invm_poro is not None:
                    au_poro = au[self._poro_s_target]
                    aq_flat = aq.reshape(-1, self.dim)
                    if self._all_p_poro:
                        aq_flat -= rf_invm_poro[:, None] * au_poro
                    else:
                        aq_flat[self._poro_pt_idx] -= rf_invm_poro[:, None] * au_poro
                    aq = aq_flat.reshape(aq.shape)
                rp = -self._biot_div_v_and_if(au) + self._div_flux_p(p_vol64[..., None] * aq)
                ap = rp * inv_M_p
            else:
                ap = xp.zeros(0, dtype=f64)

            lu, lp = -au, -ap
            k_lu = (
                self._solid_internal_and_biot(
                    lu, None, None, include_k=True, include_d=False, include_p=False
                )
                if n_s > 0
                else xp.zeros((0, self.dim), dtype=f64)
            )
            rq = _sup_dot(ku, p, lu, lp)
            lam_max = max(lam_max, rq)
            nrm = math.sqrt(max(_sup_dot(k_lu, lp, lu, lp), 0.0))
            if it >= 10 and prev_rq > 0.0 and rq > 0.0 and abs(rq - prev_rq) / rq < 1e-4:
                break
            prev_rq = rq
            if nrm <= 1e-300:
                break
            u, ku, p = lu / nrm, k_lu / nrm, lp / nrm

        omega_max = math.sqrt(max(lam_max, 0.0)) * 1.03

        # Non-diagonal solid damping bound gamma_D = lambda_max(M_hat^-1 D_u_visc) in float64
        gamma_D = 0.0
        if n_s > 0 and (
            self._s_Cv is not None or (self.beta_sp > 0.0 and self.model.has_stiffness_sponge)
        ):
            v_vec = xp.asarray(rng.standard_normal((n_s, self.dim)), dtype=f64) * free_s_2d
            vn = math.sqrt(max(float(xp.sum(M_hat[:, None] * v_vec * v_vec)), 0.0))
            if vn > 1e-300:
                v_vec = v_vec / vn
                prev_gd = 0.0
                for it_d in range(60):
                    dv = self._solid_internal_and_biot(
                        v_vec, v_vec, None, include_k=False, include_d=True, include_p=False
                    )
                    lv = dv * inv_M_hat
                    rq_d = float(xp.sum(M_hat[:, None] * v_vec * lv))
                    gamma_D = max(gamma_D, rq_d)
                    vn = math.sqrt(max(float(xp.sum(M_hat[:, None] * lv * lv)), 0.0))
                    if (
                        it_d >= 10
                        and prev_gd > 0.0
                        and rq_d > 0.0
                        and abs(rq_d - prev_gd) / rq_d < 1e-4
                    ):
                        break
                    prev_gd = rq_d
                    if vn <= 1e-300:
                        break
                    v_vec = lv / vn
                gamma_D *= 1.03
        return omega_max, gamma_D

    def run_loop(
        self,
        *,
        dt: float,
        n_steps: int,
        stride: int,
        s_u: np.ndarray | None,
        s_p: np.ndarray | None,
        s_pdir: np.ndarray | None,
        histories: list[np.ndarray],
        vtk_writer: Any | None,
        snap_every: int,
    ) -> float:
        """Execute full explicit leapfrog time loop on CPU or CUDA."""
        xp = self.xp
        dt_f = float(dt)
        half_dt = 0.5 * dt_f
        n_s = self.model.n_solid_nodes
        n_p = self.model.n_pressure_nodes
        free_s_2d = self.free_s.reshape(n_s, self.dim)
        free_p_1d = self.free_p.ravel()

        # Precompute time-step-dependent Crank-Nicolson Darcy, JKD & anisotropic pore coefficients
        c_sh_p = self._cell_shape_p()
        rf_cell = self._expand_p_y(self._p_rho_f)
        has_poro = n_s > 0 and n_p > 0 and len(self._poro_pt_idx) > 0
        aniso_p = self.has_aniso_pores and self._p_m_vec is not None and self._p_b_vec is not None

        if aniso_p:
            assert self._p_m_vec is not None and self._p_b_vec is not None
            assert self._p_jkd_idx_vec is not None and self._p_pore_R is not None
            m_loc_cell = self._expand_p_y(self._p_m_vec)  # (*c_sh_p, dim)
            b_loc_cell = self._expand_p_y(self._p_b_vec)  # (*c_sh_p, dim)
            if self.max_poles > 0:
                w_ck, zeta_a, zeta_b = _jkd_cn_coeffs(
                    self._jkd_w_tab64,
                    self._jkd_th_tab64,
                    self._p_jkd_idx_vec,
                    half_dt,
                    xp,
                    self.dtype,
                )
                b_ac = self._p_b_vec[:, :, :, None] * w_ck
                b_eff_loc = self._expand_p_y(self._p_b_vec + xp.sum(b_ac, axis=-1))
                b_ac_exp = self._expand_p_y(b_ac)
                zeta_a_exp = self._expand_p_y(zeta_a)
                zeta_b_exp = self._expand_p_y(zeta_b)
                zeta = xp.zeros((*self.q_shape, self.max_poles), dtype=self.dtype)
            else:
                b_eff_loc = b_loc_cell
                zeta = None
                b_ac_exp = zeta_a_exp = zeta_b_exp = None

            d_q_loc = b_eff_loc + (self.alpha_sp * self._p_gsp[..., None]) * m_loc_cell
            m_eff_loc = m_loc_cell + half_dt * d_q_loc
            _check_fp32_active_positive(m_eff_loc, None, xp, self.dtype, "m_eff")
            inv_m_eff_loc = 1.0 / m_eff_loc  # (*c_sh_p, dim)
            dt_inv_meff_loc = dt_f * inv_m_eff_loc
            rf_inv_meff_loc = rf_cell[..., None] * inv_m_eff_loc
            R_exp = (
                self._p_pore_R[:, None, None, None, :, :]
                if self.dim == 2
                else self._p_pore_R[:, None, None, None, None, None, :, :]
            )  # broadcastable to (*c_sh_p, dim, dim)

            # Full dxd SPD solid effective mass tensor M_hat_eff_mat = (M_u_rho + half_dt*M_u_sp)*I - sum W*rf^2 * R diag(inv_m_eff_loc) R^T
            eye_d = xp.eye(self.dim, dtype=self.dtype)
            M_hat_mat = (self.M_u_rho + half_dt * self.M_u_sp)[:, None, None] * eye_d[None, :, :]
            if has_poro:
                inv_m_glob = xp.sum(
                    (R_exp * inv_m_eff_loc[..., None, :])[..., :, None, :] * R_exp[..., None, :, :],
                    axis=-1,
                )  # (*c_sh_p, dim, dim)
                sub_mat_all = (
                    (self._p_vol * (rf_cell * rf_cell))[..., None, None] * inv_m_glob
                ).reshape(-1, self.dim, self.dim)
                sub_mat = sub_mat_all if self._all_p_poro else sub_mat_all[self._poro_pt_idx]
                for i_d in range(self.dim):
                    for j_d in range(self.dim):
                        self._scatter_add(
                            M_hat_mat[:, i_d, j_d], self._poro_s_target, -sub_mat[:, i_d, j_d]
                        )
            inv_M_hat_mat = _invert_spd_batch(M_hat_mat, free_s_2d, xp)
            # Unused in aniso path
            d_q = dt_inv_meff = rf_inv_meff = inv_M_hat_eff = None
            if has_poro:
                R_bcast = xp.broadcast_to(R_exp, (*c_sh_p, self.dim, self.dim)).reshape(
                    -1, self.dim, self.dim
                )
                rf_loc_bcast = xp.broadcast_to(rf_inv_meff_loc, (*c_sh_p, self.dim)).reshape(
                    -1, self.dim
                )
                R_poro = R_bcast if self._all_p_poro else R_bcast[self._poro_pt_idx]
                rf_invm_loc_poro = (
                    rf_loc_bcast if self._all_p_poro else rf_loc_bcast[self._poro_pt_idx]
                )
            else:
                R_poro = rf_invm_loc_poro = None
        else:
            m_cell = self._expand_p_y(self._p_m)
            b_cell = self._expand_p_y(self._p_b)
            if self.max_poles > 0:
                w_ck, zeta_a, zeta_b = _jkd_cn_coeffs(
                    self._jkd_w_tab64,
                    self._jkd_th_tab64,
                    self._p_jkd_idx,
                    half_dt,
                    xp,
                    self.dtype,
                )
                b_ac = self._p_b[:, :, None] * w_ck  # (n_p_rows, p1, L)
                b_eff_ry = self._p_b + xp.sum(b_ac, axis=-1)  # (n_p_rows, p1)
                b_eff_cell = self._expand_p_y(b_eff_ry)
                if self.dim == 2:
                    b_ac_exp = b_ac[:, None, :, None, None, :]
                    zeta_a_exp = zeta_a[:, None, :, None, None, :]
                    zeta_b_exp = zeta_b[:, None, :, None, None, :]
                else:
                    b_ac_exp = b_ac[:, None, None, :, None, None, None, :]
                    zeta_a_exp = zeta_a[:, None, None, :, None, None, None, :]
                    zeta_b_exp = zeta_b[:, None, None, :, None, None, None, :]
                zeta = xp.zeros((*self.q_shape, self.max_poles), dtype=self.dtype)
            else:
                b_eff_cell = b_cell
                zeta = None
                b_ac_exp = zeta_a_exp = zeta_b_exp = None

            d_q = b_eff_cell + (self.alpha_sp * self._p_gsp) * m_cell  # total Darcy + sponge drag
            m_eff = m_cell + half_dt * d_q
            _check_fp32_active_positive(m_eff, None, xp, self.dtype, "m_eff")
            inv_m_eff = 1.0 / m_eff
            dt_inv_meff = dt_f * inv_m_eff
            rf_inv_meff = rf_cell * inv_m_eff

            M_hat_eff = self.M_u_rho + half_dt * self.M_u_sp
            if has_poro:
                sub_eff_all = (self._p_vol * (rf_cell * rf_cell) * inv_m_eff).ravel()
                sub_eff = sub_eff_all if self._all_p_poro else sub_eff_all[self._poro_pt_idx]
                self._scatter_add(M_hat_eff, self._poro_s_target, -sub_eff)
            _check_fp32_active_positive(
                M_hat_eff,
                xp.any(free_s_2d > 0.0, axis=1) if n_s > 0 else None,
                xp,
                self.dtype,
                "M_hat_eff",
            )
            inv_M_hat_eff = xp.where(M_hat_eff > 0.0, 1.0 / M_hat_eff, 0.0)[:, None] * free_s_2d
            d_q_loc = dt_inv_meff_loc = R_exp = inv_M_hat_mat = R_poro = rf_invm_loc_poro = None

        # Gas-saturated JCA thermal relaxation Crank-Nicolson state (zero cost if inactive)
        th_state = _ThermalPoroState(
            self.model.thermal_groups, self.M_p_th_by_grp, dt_f, xp, self.dtype
        )

        # Pressure Crank-Nicolson update coefficients (includes D_th_diag when gas JCA active)
        mp_1d = self.M_p_lump.ravel()
        dp_1d = (
            self.D_p_diag.ravel() + th_state.D_th_diag
            if (th_state.active and th_state.D_th_diag is not None)
            else self.D_p_diag.ravel()
        )
        p_den = mp_1d + half_dt * dp_1d
        _check_fp32_active_positive(p_den, free_p_1d, xp, self.dtype, "p_den")
        p_decay = xp.where(p_den > 0.0, (mp_1d - half_dt * dp_1d) / p_den, 0.0) * free_p_1d
        p_scale = xp.where(p_den > 0.0, dt_f / p_den, 0.0) * free_p_1d

        pdir_unit_d: Any | None = None
        if (
            self.model.pres_dir_idx is not None
            and len(self.model.pres_dir_idx) > 0
            and self.model.pres_dir_vals is not None
        ):
            pdir_unit_h = np.zeros(n_p, dtype=np.float64)
            pdir_unit_h[self.model.pres_dir_idx] = self.model.pres_dir_vals
            pdir_unit_d = xp.asarray(pdir_unit_h, dtype=xp.float64)

        # Precompute normalized, Dirichlet-projected imperfect membrane 2x2 coefficients
        imp_pairs = []
        if self.mf.imp_interfaces:
            n_plane = self.mf.Nz * self.mf.Nx
            wa = self._w_area.ravel()
            for pa_r, pb_r, ks in self.mf.imp_interfaces:
                ia = xp.arange(n_plane, dtype=xp.int64) + pa_r * n_plane
                ib = xp.arange(n_plane, dtype=xp.int64) + pb_r * n_plane
                wk = float(ks) * wa.astype(xp.float64)
                fa = free_p_1d[ia]
                fb = free_p_1d[ib]
                caa, cab, cbb, h_dt, c_pa0, c_pb0 = _build_imp_2x2_coeffs(
                    mp_1d[ia], mp_1d[ib], dp_1d[ia], dp_1d[ib], wk, fa, fb, half_dt, xp, self.dtype
                )
                lift_a: Any | None = None
                lift_b: Any | None = None
                if pdir_unit_d is not None:
                    la = (
                        half_dt * wk.astype(xp.float64) * (1.0 - fb.astype(xp.float64))
                    ) * pdir_unit_d[ib]
                    lb = (
                        half_dt * wk.astype(xp.float64) * (1.0 - fa.astype(xp.float64))
                    ) * pdir_unit_d[ia]
                    if bool(xp.any(la != 0.0)) or bool(xp.any(lb != 0.0)):
                        lift_a = _checked_cast_xp(la, xp, self.dtype, "imp_lift_a")
                        lift_b = _checked_cast_xp(lb, xp, self.dtype, "imp_lift_b")
                imp_pairs.append((ia, ib, caa, cab, cbb, h_dt, c_pa0, c_pb0, lift_a, lift_b))

        # Upload forcing vectors & Dirichlet pressure drive
        F_u = (
            _checked_cast_xp(self.model.F_u_vec.reshape(n_s, self.dim), xp, self.dtype, "F_u")
            if self.model.F_u_vec is not None
            else None
        )
        F_p = (
            _checked_cast_xp(self.model.F_p_vec, xp, self.dtype, "F_p")
            if self.model.F_p_vec is not None
            else None
        )
        pdir_idx = (
            xp.asarray(self.model.pres_dir_idx, dtype=xp.int64)
            if self.model.pres_dir_idx is not None and len(self.model.pres_dir_idx) > 0
            else None
        )
        pdir_vals = (
            _checked_cast_xp(self.model.pres_dir_vals, xp, self.dtype, "pres_dir_vals")
            if pdir_idx is not None and self.model.pres_dir_vals is not None
            else None
        )

        # State arrays and reusable JKD scratch buffers
        u = xp.zeros((n_s, self.dim), dtype=self.dtype)
        v = xp.zeros((n_s, self.dim), dtype=self.dtype)
        p = xp.zeros(n_p, dtype=self.dtype)
        q = xp.zeros(self.q_shape, dtype=self.dtype) if n_p > 0 else None
        q_sum_buf = (
            xp.empty(self.q_shape, dtype=self.dtype) if (zeta is not None and n_p > 0) else None
        )
        h_mem_buf = (
            xp.empty(self.q_shape, dtype=self.dtype) if (zeta is not None and n_p > 0) else None
        )

        # Precomputed poro weight factor for solid momentum recoil
        if has_poro:
            w_rf_all = (self._p_vol * rf_cell).ravel()
            w_rf_poro = w_rf_all if self._all_p_poro else w_rf_all[self._poro_pt_idx]
        else:
            w_rf_poro = None
        if not aniso_p and has_poro:
            rf_invm_all = xp.broadcast_to(rf_inv_meff, c_sh_p).ravel()
            rf_invm_poro = rf_invm_all if self._all_p_poro else rf_invm_all[self._poro_pt_idx]
        else:
            rf_invm_poro = None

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
                ru = -self._solid_internal_and_biot(
                    u_st, v_st, p_st, include_k=True, include_d=True, include_p=True
                )
                if F_u is not None and s_u is not None:
                    su_n = float(s_u[step_idx])
                    if su_n != 0.0:
                        ru = ru + su_n * F_u
                rhs_v = dt_f * (ru - self.M_u_sp[:, None] * v_st)
            else:
                rhs_v = None

            q_loc: Any = None
            dq_star_loc: Any = None
            if n_p > 0 and q_st is not None:
                gp = self._grad_scalar_p(p_st)
                if (
                    aniso_p
                    and R_exp is not None
                    and dt_inv_meff_loc is not None
                    and d_q_loc is not None
                ):
                    gp_loc = xp.sum(R_exp * gp[..., :, None], axis=-2)
                    q_loc = xp.sum(R_exp * q_st[..., :, None], axis=-2)
                    if zeta_st is not None and b_ac_exp is not None and h_mem_buf is not None:
                        if not self.is_gpu:
                            xp.multiply(b_ac_exp[..., 0], zeta_st[..., 0], out=h_mem_buf)
                            for k_p in range(1, self.max_poles):
                                xp.add(
                                    h_mem_buf,
                                    b_ac_exp[..., k_p] * zeta_st[..., k_p],
                                    out=h_mem_buf,
                                )
                            h_mem_loc = h_mem_buf
                        else:
                            h_mem_loc = xp.sum(b_ac_exp * zeta_st, axis=-1)
                        dq_star_loc = dt_inv_meff_loc * (-gp_loc - d_q_loc * q_loc + h_mem_loc)
                    else:
                        dq_star_loc = dt_inv_meff_loc * (-gp_loc - d_q_loc * q_loc)
                    dq_star = xp.sum(R_exp * dq_star_loc[..., None, :], axis=-1)
                else:
                    assert dt_inv_meff is not None and d_q is not None
                    if zeta_st is not None and b_ac_exp is not None and h_mem_buf is not None:
                        if not self.is_gpu:
                            xp.multiply(b_ac_exp[..., 0], zeta_st[..., 0], out=h_mem_buf)
                            for k_p in range(1, self.max_poles):
                                xp.add(
                                    h_mem_buf,
                                    b_ac_exp[..., k_p] * zeta_st[..., k_p],
                                    out=h_mem_buf,
                                )
                            h_mem = h_mem_buf
                        else:
                            h_mem = xp.sum(b_ac_exp * zeta_st, axis=-1)
                        dq_star = dt_inv_meff[..., None] * (-gp - d_q[..., None] * q_st + h_mem)
                    else:
                        dq_star = dt_inv_meff[..., None] * (-gp - d_q[..., None] * q_st)
                if rhs_v is not None and w_rf_poro is not None:
                    dqs_flat = dq_star.reshape(-1, self.dim)
                    dqs_poro = dqs_flat if self._all_p_poro else dqs_flat[self._poro_pt_idx]
                    for d in range(self.dim):
                        self._scatter_add(
                            rhs_v[:, d], self._poro_s_target, -w_rf_poro * dqs_poro[:, d]
                        )
            else:
                dq_star = None

            if n_s > 0 and rhs_v is not None:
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
                        dv_poro = dv[self._poro_s_target]
                        dv_loc = xp.sum(R_poro * dv_poro[:, :, None], axis=-2)
                        dq_lflat = dq_loc.reshape(-1, self.dim)
                        if self._all_p_poro:
                            dq_lflat -= rf_invm_loc_poro * dv_loc
                        else:
                            dq_lflat[self._poro_pt_idx] -= rf_invm_loc_poro * dv_loc
                        dq_loc = dq_lflat.reshape(dq_loc.shape)
                    q_next_loc = q_loc + dq_loc
                    q_next = xp.sum(R_exp * q_next_loc[..., None, :], axis=-1)
                    if (
                        update_zeta
                        and zeta_st is not None
                        and zeta_a_exp is not None
                        and zeta_b_exp is not None
                        and q_sum_buf is not None
                    ):
                        xp.add(q_next_loc, q_loc, out=q_sum_buf)
                        if not self.is_gpu:
                            for k_p in range(self.max_poles):
                                zeta_st[..., k_p] *= zeta_a_exp[..., k_p]
                                zeta_st[..., k_p] += zeta_b_exp[..., k_p] * q_sum_buf
                        else:
                            zeta_st *= zeta_a_exp
                            zeta_st += zeta_b_exp * q_sum_buf[..., None]
                        zeta_next = zeta_st
                    else:
                        zeta_next = zeta_st
                else:
                    dq = dq_star
                    if dv is not None and rf_invm_poro is not None:
                        dv_poro = dv[self._poro_s_target]
                        dq_flat = dq.reshape(-1, self.dim)
                        if self._all_p_poro:
                            dq_flat -= rf_invm_poro[:, None] * dv_poro
                        else:
                            dq_flat[self._poro_pt_idx] -= rf_invm_poro[:, None] * dv_poro
                        dq = dq_flat.reshape(dq.shape)
                    q_next = q_st + dq
                    if (
                        update_zeta
                        and zeta_st is not None
                        and zeta_a_exp is not None
                        and zeta_b_exp is not None
                        and q_sum_buf is not None
                    ):
                        xp.add(q_next, q_st, out=q_sum_buf)
                        if not self.is_gpu:
                            for k_p in range(self.max_poles):
                                zeta_st[..., k_p] *= zeta_a_exp[..., k_p]
                                zeta_st[..., k_p] += zeta_b_exp[..., k_p] * q_sum_buf
                        else:
                            zeta_st *= zeta_a_exp
                            zeta_st += zeta_b_exp * q_sum_buf[..., None]
                        zeta_next = zeta_st
                    else:
                        zeta_next = zeta_st
            else:
                q_next = q_st
                zeta_next = zeta_st
            return v_next, q_next, zeta_next

        n_samples = n_steps // stride + 1
        recorder = _PoroSensorRecorder(
            self.model, histories, is_gpu=self.is_gpu, dtype=self.dtype, n_samples=n_samples
        )
        rep = max(50, n_steps // 10)

        # Record initial sample n = 0
        if pdir_idx is not None and pdir_vals is not None and s_pdir is not None:
            p[pdir_idx] = pdir_vals * float(s_pdir[0])
        recorder.record(0, u, v, v, p, q, q)
        if vtk_writer is not None:
            self._write_vtk(vtk_writer, 0, 0.0, u, v, p)

        t0 = pytime.perf_counter()
        sample_idx = 1
        for step in range(n_steps):
            # 1. Kick (v^{n-1/2}, q^{n-1/2}) -> (v^{n+1/2}, q^{n+1/2}) across t_n
            v_prev = v
            q_prev = q
            v, q, zeta = _kick_vq(step, u, v_prev, p, q_prev, zeta, update_zeta=True)

            # 2. Record synchronized 2nd-order state (u^n, v^n, p^n, q^n) at exact t_n
            if step > 0:
                if step % stride == 0:
                    recorder.record(sample_idx, u, v_prev, v, p, q_prev, q)
                    sample_idx += 1
                if vtk_writer is not None and snap_every > 0 and step % snap_every == 0:
                    self._write_vtk(vtk_writer, step, step * dt_f, u, 0.5 * (v_prev + v), p)

            # 3. Advance displacement u^{n+1} and pressure p^{n+1}
            if n_s > 0:
                u = u + dt_f * v
            if n_p > 0 and q is not None:
                rp = -self._biot_div_v_and_if(v) + self._div_flux_p(self._p_vol[..., None] * q)
                if F_p is not None and s_p is not None:
                    sp_n = float(s_p[step])
                    if sp_n != 0.0:
                        rp = rp + sp_n * F_p
                if th_state.active:
                    rp = rp + th_state.memory_rhs()
                p_old = p
                p = p_decay * p_old + p_scale * rp
                if imp_pairs:
                    s_pdir_next = float(s_pdir[step + 1]) if s_pdir is not None else 0.0
                    for ia, ib, caa, cab, cbb, h_dt, c_pa0, c_pb0, lift_a, lift_b in imp_pairs:
                        pa0, pb0 = p_old[ia], p_old[ib]
                        h_diff = h_dt * (pa0 - pb0)
                        ra = c_pa0 * pa0 + dt_f * rp[ia] - h_diff
                        rb = c_pb0 * pb0 + dt_f * rp[ib] + h_diff
                        if lift_a is not None and lift_b is not None and s_pdir_next != 0.0:
                            ra = ra + s_pdir_next * lift_a
                            rb = rb + s_pdir_next * lift_b
                        p[ia] = caa * ra + cab * rb
                        p[ib] = cab * ra + cbb * rb
                if pdir_idx is not None and pdir_vals is not None and s_pdir is not None:
                    p[pdir_idx] = pdir_vals * float(s_pdir[step + 1])
                if th_state.active:
                    th_state.update(p_old, p)

            step_done = step + 1
            if (step_done % rep == 0 or step_done == n_steps) and not check_arrays_finite_gpu(
                u, v, p, q
            ):
                raise NonFiniteStateError(
                    f"Non-finite poroelastic explicit state at step {step_done}/{n_steps}"
                )

        # Final synchronized sample / VTK snapshot at t_N
        need_final_sample = n_steps > 0 and (n_steps % stride == 0)
        need_final_vtk = vtk_writer is not None and snap_every > 0 and n_steps > 0
        if need_final_sample or need_final_vtk:
            need_vq = need_final_vtk or self.model.observable in (
                "velocity",
                "darcy_velocity",
                "particle_velocity",
            )
            if need_vq:
                v_prev = v
                q_prev = q
                v_end, q_end, _ = _kick_vq(n_steps, u, v_prev, p, q_prev, zeta, update_zeta=False)
            else:
                v_prev = v_end = v
                q_prev = q_end = q
            if need_final_sample:
                recorder.record(sample_idx, u, v_prev, v_end, p, q_prev, q_end)
            if need_final_vtk:
                self._write_vtk(vtk_writer, n_steps, n_steps * dt_f, u, 0.5 * (v_prev + v_end), p)

        recorder.flush()
        if self.is_gpu:
            import cupy as cp

            cp.cuda.Stream.null.synchronize()
        return pytime.perf_counter() - t0

    def _to_host(self, arr: Any) -> np.ndarray:
        if self.is_gpu:
            return np.asarray(arr.get(), dtype=np.float64)
        return np.asarray(arr, dtype=np.float64)

    def _write_vtk(self, vtk_writer: Any, step: int, t_val: float, u: Any, v: Any, p: Any) -> None:
        mf = self.mf
        u_h = self._to_host(u)
        v_h = self._to_host(v)
        p_h = self._to_host(p)
        if not (np.all(np.isfinite(u_h)) and np.all(np.isfinite(v_h)) and np.all(np.isfinite(p_h))):
            raise NonFiniteStateError(
                f"Non-finite poroelastic explicit state before VTK export at step {step}"
            )
        if self.dim == 2:
            u_g = u_h.reshape(mf.Ny_s, mf.Nx, 2) if mf.Ny_s > 0 else None
            v_g = v_h.reshape(mf.Ny_s, mf.Nx, 2) if mf.Ny_s > 0 else None
            p_g = p_h.reshape(mf.Ny_f, mf.Nx) if mf.Ny_f > 0 else None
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
            u_g3 = u_h.reshape(mf.Ny_s, mf.Nz, mf.Nx, 3) if mf.Ny_s > 0 else None
            v_g3 = v_h.reshape(mf.Ny_s, mf.Nz, mf.Nx, 3) if mf.Ny_s > 0 else None
            p_g3 = p_h.reshape(mf.Ny_f, mf.Nz, mf.Nx) if mf.Ny_f > 0 else None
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


# ---------------------------------------------------------------------------
# Unified Sparse CSR + Element-Local Backend (Unstructured 2D/3D + Structured CSR, CPU & CUDA)
# ---------------------------------------------------------------------------
class _SparsePoroBackend:
    """Explicit poroelastic backend using CSR operators (SciPy CPU or cupyx CUDA)."""

    def __init__(
        self,
        model: PoroWaveModel,
        ops: PoroSparseOperators,
        xp: Any,
        *,
        is_gpu: bool,
        dtype: Any,
    ) -> None:
        self.model = model
        self.ops = ops
        self.xp = xp
        self.is_gpu = is_gpu
        self.dtype = dtype
        self.dim = model.dim

        def _csr(mat: Any, label: str) -> Any:
            if dtype == xp.float32 and mat.nnz > 0:
                _ = _checked_cast_xp(mat.data, np, np.float32, label)
            if is_gpu:
                import cupyx.scipy.sparse as csp

                return csp.csr_matrix(mat.astype(dtype))
            return mat.astype(dtype, copy=False)

        self.K_u = _csr(ops.K_u, "K_u")
        self.D_u_visc = _csr(ops.D_u_visc, "D_u_visc")
        self.has_visc = ops.D_u_visc.nnz > 0
        self.B_tot = _csr(ops.B_tot, "B_tot")
        self.B_tot_T = _csr(ops.B_tot.T.tocsr(), "B_tot_T")
        self.G_p = tuple(_csr(g, "G_p") for g in ops.G_p)
        self.G_p_T = tuple(_csr(g.T.tocsr(), "G_p_T") for g in ops.G_p)

        self.M_u_lump = _checked_cast_xp(ops.M_u_lump, xp, dtype, "M_u_lump")
        self.M_u_sp = _checked_cast_xp(ops.M_u_sp_diag, xp, dtype, "M_u_sp_diag")
        self.M_p_lump = _checked_cast_xp(ops.M_p_lump, xp, dtype, "M_p_lump")
        self.D_p_diag = _checked_cast_xp(ops.D_p_diag, xp, dtype, "D_p_diag")
        self.free_s = xp.asarray(model.free_s_mask, dtype=dtype)
        self.free_p = xp.asarray(model.free_p_mask, dtype=dtype)
        _check_fp32_pos_mass(ops.M_u_lump, self.M_u_lump, model.free_s_mask, xp, "M_u_lump")
        _check_fp32_pos_mass(ops.M_p_lump, self.M_p_lump, model.free_p_mask, xp, "M_p_lump")

        self.q_vol = _checked_cast_xp(ops.q_vol, xp, dtype, "q_vol")
        self.q_rho_f = _checked_cast_xp(ops.q_rho_f, xp, dtype, "q_rho_f")
        self.q_m = _checked_cast_xp(ops.q_m, xp, dtype, "q_m")
        self.q_b = _checked_cast_xp(ops.q_b, xp, dtype, "q_b")
        self.q_alpha_sp = _checked_cast_xp(ops.q_alpha_sp, xp, dtype, "q_alpha_sp")
        self.q_jkd_idx = xp.asarray(ops.q_jkd_idx, dtype=xp.int32)
        self.n_q_pts = len(ops.q_vol)
        self.has_aniso_pores = bool(
            model.has_anisotropic_pores
            and ops.q_m_vec is not None
            and ops.q_b_vec is not None
            and ops.q_jkd_idx_vec is not None
            and ops.q_pore_R is not None
        )
        self.q_m_vec = (
            _checked_cast_xp(ops.q_m_vec, xp, dtype, "q_m_vec") if self.has_aniso_pores else None
        )
        self.q_b_vec = (
            _checked_cast_xp(ops.q_b_vec, xp, dtype, "q_b_vec") if self.has_aniso_pores else None
        )
        self.q_jkd_idx_vec = (
            xp.asarray(ops.q_jkd_idx_vec, dtype=xp.int32) if self.has_aniso_pores else None
        )
        self.q_pore_R = (
            _checked_cast_xp(ops.q_pore_R, xp, dtype, "q_pore_R") if self.has_aniso_pores else None
        )
        self.M_p_th_by_grp = (
            _checked_cast_xp(ops.M_p_th_by_grp, xp, dtype, "M_p_th_by_grp")
            if ops.M_p_th_by_grp is not None
            else None
        )

        poro_mask = ops.q_s_node >= 0
        self._all_p_poro = bool(
            self.n_q_pts > 0 and model.n_solid_all_dofs > 0 and np.all(poro_mask)
        )
        self._poro_pt_idx = xp.asarray(np.flatnonzero(poro_mask), dtype=xp.int64)
        self._poro_s_node = xp.asarray(ops.q_s_node[poro_mask], dtype=xp.int64)

        self.max_poles = max((len(g.poles) for g in model.jkd_groups), default=0)
        n_grp = len(model.jkd_groups) + 1
        w_tab = np.zeros((n_grp, self.max_poles), dtype=np.float64)
        th_tab = np.zeros((n_grp, self.max_poles), dtype=np.float64)
        for gi, grp in enumerate(model.jkd_groups, start=1):
            L = len(grp.poles)
            w_tab[gi, :L] = grp.weights
            th_tab[gi, :L] = grp.poles
        self._jkd_w_tab64 = xp.asarray(w_tab, dtype=xp.float64)
        self._jkd_th_tab64 = xp.asarray(th_tab, dtype=xp.float64)

    def _scatter_add(self, out: Any, idx: Any, vals: Any) -> None:
        self.xp.add.at(out, idx, vals)

    def compute_stability_bounds(self) -> tuple[float, float]:
        """Compute exact ``(omega_max, gamma_D)`` via float64 S_up-symmetric power iteration."""
        # Always run spectral bound estimation in float64 (prevents FP32 overflow/underflow)
        if self.dtype != self.xp.float64:
            return _SparsePoroBackend(
                self.model, self.ops, np, is_gpu=False, dtype=np.float64
            ).compute_stability_bounds()

        xp = self.xp
        dim = self.dim
        N_u = self.model.n_solid_all_dofs
        N_p = self.model.n_fluid_all_dofs
        has_poro = N_u > 0 and len(self._poro_pt_idx) > 0

        M_hat = self.M_u_lump.copy()
        inv_m = 1.0 / self.q_m if self.n_q_pts > 0 else xp.empty(0, dtype=xp.float64)
        if has_poro:
            sub_all = self.q_vol * (self.q_rho_f * self.q_rho_f) * inv_m
            sub = sub_all if self._all_p_poro else sub_all[self._poro_pt_idx]
            for d in range(dim):
                self._scatter_add(M_hat, self._poro_s_node * dim + d, -sub)
        inv_M_hat = xp.where(M_hat > 0.0, 1.0 / M_hat, 0.0) * self.free_s
        inv_M_p = xp.where(self.M_p_lump > 0.0, 1.0 / self.M_p_lump, 0.0) * self.free_p

        rng = np.random.default_rng(20260401)
        u = xp.asarray(rng.standard_normal(N_u), dtype=xp.float64) * self.free_s
        p = xp.asarray(rng.standard_normal(N_p), dtype=xp.float64) * self.free_p
        ku = (self.K_u @ u) if N_u > 0 else xp.zeros(0, dtype=xp.float64)

        def _sup_dot(ku_a: Any, p_a: Any, u_b: Any, p_b: Any) -> float:
            val = 0.0
            if N_u > 0:
                val += float(xp.sum(ku_a * u_b))
            if N_p > 0:
                val += float(xp.sum(self.M_p_lump * p_a * p_b))
            return val

        nrm = math.sqrt(max(_sup_dot(ku, p, u, p), 0.0))
        if nrm > 1e-300:
            u, ku, p = u / nrm, ku / nrm, p / nrm

        if has_poro:
            w_rf_all = self.q_vol * self.q_rho_f * inv_m
            w_rf_invm = w_rf_all if self._all_p_poro else w_rf_all[self._poro_pt_idx]
            rf_all = self.q_rho_f * inv_m
            rf_invm = rf_all if self._all_p_poro else rf_all[self._poro_pt_idx]
        else:
            w_rf_invm = rf_invm = None

        lam_max = 0.0
        prev_rq = 0.0
        for it in range(100):
            rhs_u = (-ku + self.B_tot @ p) if N_u > 0 else xp.zeros(0, dtype=xp.float64)
            gp = [self.G_p[d] @ p for d in range(dim)] if self.n_q_pts > 0 else []
            if has_poro and w_rf_invm is not None:
                for d in range(dim):
                    gp_d = gp[d] if self._all_p_poro else gp[d][self._poro_pt_idx]
                    self._scatter_add(rhs_u, self._poro_s_node * dim + d, w_rf_invm * gp_d)
            au = rhs_u * inv_M_hat if N_u > 0 else xp.zeros(0, dtype=xp.float64)
            if N_p > 0:
                rp = -self.B_tot_T @ au if N_u > 0 else xp.zeros(N_p, dtype=xp.float64)
                for d in range(dim):
                    aq_d = -gp[d] * inv_m
                    if rf_invm is not None:
                        if self._all_p_poro:
                            aq_d -= rf_invm * au[self._poro_s_node * dim + d]
                        else:
                            aq_d[self._poro_pt_idx] -= rf_invm * au[self._poro_s_node * dim + d]
                    rp = rp + self.G_p_T[d] @ (self.q_vol * aq_d)
                ap = rp * inv_M_p
            else:
                ap = xp.zeros(0, dtype=xp.float64)

            lu, lp = -au, -ap
            k_lu = (self.K_u @ lu) if N_u > 0 else xp.zeros(0, dtype=xp.float64)
            rq = _sup_dot(ku, p, lu, lp)
            lam_max = max(lam_max, rq)
            nrm = math.sqrt(max(_sup_dot(k_lu, lp, lu, lp), 0.0))
            if it >= 10 and prev_rq > 0.0 and rq > 0.0 and abs(rq - prev_rq) / rq < 1e-4:
                break
            prev_rq = rq
            if nrm <= 1e-300:
                break
            u, ku, p = lu / nrm, k_lu / nrm, lp / nrm

        omega_max = math.sqrt(max(lam_max, 0.0)) * 1.03

        gamma_D = 0.0
        if N_u > 0 and self.has_visc:
            vv = xp.asarray(rng.standard_normal(N_u), dtype=xp.float64) * self.free_s
            vn = math.sqrt(max(float(xp.sum(M_hat * vv * vv)), 0.0))
            if vn > 1e-300:
                vv = vv / vn
                prev_gd = 0.0
                for it_d in range(60):
                    lv = (self.D_u_visc @ vv) * inv_M_hat
                    rq_d = float(xp.sum(M_hat * vv * lv))
                    gamma_D = max(gamma_D, rq_d)
                    vn = math.sqrt(max(float(xp.sum(M_hat * lv * lv)), 0.0))
                    if (
                        it_d >= 10
                        and prev_gd > 0.0
                        and rq_d > 0.0
                        and abs(rq_d - prev_gd) / rq_d < 1e-4
                    ):
                        break
                    prev_gd = rq_d
                    if vn <= 1e-300:
                        break
                    vv = lv / vn
                gamma_D *= 1.03
        return omega_max, gamma_D

    def run_loop(
        self,
        *,
        dt: float,
        n_steps: int,
        stride: int,
        s_u: np.ndarray | None,
        s_p: np.ndarray | None,
        s_pdir: np.ndarray | None,
        histories: list[np.ndarray],
        vtk_writer: Any | None,
        snap_every: int,
    ) -> float:
        xp = self.xp
        dim = self.dim
        dt_f = float(dt)
        half_dt = 0.5 * dt_f
        N_u = self.model.n_solid_all_dofs
        N_p = self.model.n_fluid_all_dofs

        aniso_p = (
            self.has_aniso_pores
            and self.q_m_vec is not None
            and self.q_b_vec is not None
            and self.q_jkd_idx_vec is not None
            and self.q_pore_R is not None
        )
        if aniso_p and self.n_q_pts > 0:
            assert self.q_m_vec is not None and self.q_b_vec is not None
            assert self.q_jkd_idx_vec is not None and self.q_pore_R is not None
            if self.max_poles > 0:
                w_ck, zeta_a, zeta_b = _jkd_cn_coeffs(
                    self._jkd_w_tab64,
                    self._jkd_th_tab64,
                    self.q_jkd_idx_vec,
                    half_dt,
                    xp,
                    self.dtype,
                )
                b_ac = self.q_b_vec[:, :, None] * w_ck
                b_eff_loc = self.q_b_vec + xp.sum(b_ac, axis=-1)
                zeta = xp.zeros((self.n_q_pts, dim, self.max_poles), dtype=self.dtype)
            else:
                b_eff_loc = self.q_b_vec
                zeta = None
                b_ac = zeta_a = zeta_b = None
            d_q_loc = b_eff_loc + self.q_alpha_sp[:, None] * self.q_m_vec
            m_eff_loc = self.q_m_vec + half_dt * d_q_loc
            _check_fp32_active_positive(m_eff_loc, None, xp, self.dtype, "m_eff")
            inv_m_eff_loc = 1.0 / m_eff_loc  # (N_q, dim)
            dt_inv_meff_loc = dt_f * inv_m_eff_loc

            n_s_nodes = self.model.n_solid_nodes
            eye_d = xp.eye(dim, dtype=self.dtype)
            m_u_node = (
                (self.M_u_lump + half_dt * self.M_u_sp).reshape(n_s_nodes, dim)[:, 0]
                if n_s_nodes > 0
                else xp.empty(0, dtype=self.dtype)
            )
            M_hat_mat = m_u_node[:, None, None] * eye_d[None, :, :]
            if N_u > 0 and len(self._poro_pt_idx) > 0:
                R_p = self.q_pore_R[self._poro_pt_idx]  # (N_poro, dim, dim)
                inv_m_p = inv_m_eff_loc[self._poro_pt_idx]  # (N_poro, dim)
                inv_m_g = xp.sum(
                    (R_p * inv_m_p[:, None, :])[:, :, None, :] * R_p[:, None, :, :], axis=-1
                )
                sub_mat = (self.q_vol * (self.q_rho_f * self.q_rho_f))[
                    self._poro_pt_idx, None, None
                ] * inv_m_g
                for i_d in range(dim):
                    for j_d in range(dim):
                        self._scatter_add(
                            M_hat_mat[:, i_d, j_d], self._poro_s_node, -sub_mat[:, i_d, j_d]
                        )
            inv_M_hat_mat = (
                _invert_spd_batch(M_hat_mat, self.free_s.reshape(n_s_nodes, dim), xp)
                if n_s_nodes > 0
                else None
            )
            R_poro_u = self.q_pore_R[self._poro_pt_idx] if len(self._poro_pt_idx) > 0 else None
            rf_invm_loc_u = (
                (self.q_rho_f[:, None] * inv_m_eff_loc)[self._poro_pt_idx]
                if len(self._poro_pt_idx) > 0
                else None
            )
            d_q = inv_m_eff = dt_inv_meff = inv_M_hat_eff = None
        else:
            if self.max_poles > 0 and self.n_q_pts > 0:
                w_ck, zeta_a, zeta_b = _jkd_cn_coeffs(
                    self._jkd_w_tab64,
                    self._jkd_th_tab64,
                    self.q_jkd_idx,
                    half_dt,
                    xp,
                    self.dtype,
                )
                b_ac = self.q_b[:, None] * w_ck  # (N_q, L)
                b_eff = self.q_b + xp.sum(b_ac, axis=-1)
                zeta = xp.zeros((self.n_q_pts, dim, self.max_poles), dtype=self.dtype)
            else:
                b_eff = self.q_b
                zeta = None
                b_ac = zeta_a = zeta_b = None

            d_q = b_eff + self.q_alpha_sp * self.q_m
            m_eff = self.q_m + half_dt * d_q
            _check_fp32_active_positive(m_eff, None, xp, self.dtype, "m_eff")
            inv_m_eff = 1.0 / m_eff if self.n_q_pts > 0 else xp.empty(0, dtype=self.dtype)
            dt_inv_meff = dt_f * inv_m_eff

            M_hat_eff = self.M_u_lump + half_dt * self.M_u_sp
            if N_u > 0 and len(self._poro_pt_idx) > 0:
                sub = (self.q_vol * (self.q_rho_f * self.q_rho_f) * inv_m_eff)[self._poro_pt_idx]
                for d in range(dim):
                    self._scatter_add(M_hat_eff, self._poro_s_node * dim + d, -sub)
            _check_fp32_active_positive(M_hat_eff, self.free_s, xp, self.dtype, "M_hat_eff")
            inv_M_hat_eff = xp.where(M_hat_eff > 0.0, 1.0 / M_hat_eff, 0.0) * self.free_s
            d_q_loc = dt_inv_meff_loc = inv_M_hat_mat = R_poro_u = rf_invm_loc_u = None

        th_state = _ThermalPoroState(
            self.model.thermal_groups, self.M_p_th_by_grp, dt_f, xp, self.dtype
        )
        dp_eff = (
            self.D_p_diag + th_state.D_th_diag
            if (th_state.active and th_state.D_th_diag is not None)
            else self.D_p_diag
        )

        p_den = self.M_p_lump + half_dt * dp_eff
        _check_fp32_active_positive(p_den, self.free_p, xp, self.dtype, "p_den")
        p_decay = (
            xp.where(p_den > 0.0, (self.M_p_lump - half_dt * dp_eff) / p_den, 0.0) * self.free_p
        )
        p_scale = xp.where(p_den > 0.0, dt_f / p_den, 0.0) * self.free_p

        pdir_unit_h: np.ndarray | None = None
        if (
            self.model.pres_dir_idx is not None
            and len(self.model.pres_dir_idx) > 0
            and self.model.pres_dir_vals is not None
        ):
            pdir_unit_h = np.zeros(N_p, dtype=np.float64)
            pdir_unit_h[self.model.pres_dir_idx] = self.model.pres_dir_vals

        # Build exact host-float64 imperfect membrane plan (2x2 disjoint pairs + multi-pair components)
        if len(self.ops.imp_idx_a) > 0:
            dp_eff_h = self._to_host(dp_eff)
            imp_plan = _ImperfectMembranePlan(
                self.ops.imp_idx_a,
                self.ops.imp_idx_b,
                self.ops.imp_w_kappa,
                self.ops.M_p_lump,
                dp_eff_h,
                self.model.free_p_mask,
                pdir_unit_h,
                half_dt,
                xp,
                self.dtype,
            )
        else:
            imp_plan = None

        F_u = (
            _checked_cast_xp(self.model.F_u_vec, xp, self.dtype, "F_u")
            if self.model.F_u_vec is not None
            else None
        )
        F_p = (
            _checked_cast_xp(self.model.F_p_vec, xp, self.dtype, "F_p")
            if self.model.F_p_vec is not None
            else None
        )
        pdir_idx = (
            xp.asarray(self.model.pres_dir_idx, dtype=xp.int64)
            if self.model.pres_dir_idx is not None and len(self.model.pres_dir_idx) > 0
            else None
        )
        pdir_vals = (
            _checked_cast_xp(self.model.pres_dir_vals, xp, self.dtype, "pres_dir_vals")
            if pdir_idx is not None and self.model.pres_dir_vals is not None
            else None
        )

        has_poro = len(self._poro_pt_idx) > 0
        if has_poro:
            w_rf_all = self.q_vol * self.q_rho_f
            w_rf_poro = w_rf_all if self._all_p_poro else w_rf_all[self._poro_pt_idx]
        else:
            w_rf_poro = None
        if not aniso_p and has_poro:
            rf_invm_all = self.q_rho_f * inv_m_eff
            rf_invm_poro = rf_invm_all if self._all_p_poro else rf_invm_all[self._poro_pt_idx]
        else:
            rf_invm_poro = None

        u = xp.zeros(N_u, dtype=self.dtype)
        v = xp.zeros(N_u, dtype=self.dtype)
        p = xp.zeros(N_p, dtype=self.dtype)
        q = xp.zeros((self.n_q_pts, dim), dtype=self.dtype)
        q_sum_buf = xp.empty((self.n_q_pts, dim), dtype=self.dtype) if zeta is not None else None

        def _kick_vq(
            step_idx: int,
            u_st: Any,
            v_st: Any,
            p_st: Any,
            q_st: Any,
            zeta_st: Any | None,
            update_zeta: bool,
        ) -> tuple[Any, Any, Any | None]:
            if N_u > 0:
                ru = -self.K_u @ u_st + self.B_tot @ p_st
                if self.has_visc:
                    ru = ru - self.D_u_visc @ v_st
                if F_u is not None and s_u is not None:
                    su_n = float(s_u[step_idx])
                    if su_n != 0.0:
                        ru = ru + su_n * F_u
                rhs_v = dt_f * (ru - self.M_u_sp * v_st)
            else:
                rhs_v = None

            q_loc: Any = None
            dq_star_loc: Any = None
            if self.n_q_pts > 0:
                if (
                    aniso_p
                    and self.q_pore_R is not None
                    and dt_inv_meff_loc is not None
                    and d_q_loc is not None
                ):
                    gp_all = xp.stack([self.G_p[d] @ p_st for d in range(dim)], axis=-1)
                    gp_loc = xp.sum(self.q_pore_R * gp_all[:, :, None], axis=-2)
                    q_loc = xp.sum(self.q_pore_R * q_st[:, :, None], axis=-2)
                    if zeta_st is not None and b_ac is not None:
                        h_mem_loc = xp.sum(b_ac * zeta_st, axis=-1)
                        dq_star_loc = dt_inv_meff_loc * (-gp_loc - d_q_loc * q_loc + h_mem_loc)
                    else:
                        dq_star_loc = dt_inv_meff_loc * (-gp_loc - d_q_loc * q_loc)
                    dq_star = xp.sum(self.q_pore_R * dq_star_loc[:, None, :], axis=-1)
                else:
                    dq_star = xp.empty_like(q_st)
                    if zeta_st is not None and b_ac is not None:
                        h_mem = xp.sum(b_ac[:, None, :] * zeta_st, axis=-1)
                        for d in range(dim):
                            dq_star[:, d] = dt_inv_meff * (
                                -(self.G_p[d] @ p_st) - d_q * q_st[:, d] + h_mem[:, d]
                            )
                    else:
                        for d in range(dim):
                            dq_star[:, d] = dt_inv_meff * (-(self.G_p[d] @ p_st) - d_q * q_st[:, d])
                if rhs_v is not None and w_rf_poro is not None:
                    for d in range(dim):
                        dqs_d = dq_star[:, d] if self._all_p_poro else dq_star[self._poro_pt_idx, d]
                        self._scatter_add(rhs_v, self._poro_s_node * dim + d, -w_rf_poro * dqs_d)
            else:
                dq_star = None

            if N_u > 0 and rhs_v is not None:
                if aniso_p and inv_M_hat_mat is not None:
                    dv_2d = xp.sum(
                        inv_M_hat_mat * rhs_v.reshape(self.model.n_solid_nodes, dim)[:, None, :],
                        axis=-1,
                    )
                    dv = dv_2d.reshape(N_u)
                else:
                    dv = rhs_v * inv_M_hat_eff
                v_next = v_st + dv
            else:
                dv = None
                v_next = v_st

            if self.n_q_pts > 0 and dq_star is not None:
                if (
                    aniso_p
                    and self.q_pore_R is not None
                    and dq_star_loc is not None
                    and q_loc is not None
                ):
                    dq_loc = dq_star_loc
                    if dv is not None and R_poro_u is not None and rf_invm_loc_u is not None:
                        dv_poro = dv.reshape(self.model.n_solid_nodes, dim)[self._poro_s_node]
                        dv_loc = xp.sum(R_poro_u * dv_poro[:, :, None], axis=-2)
                        if self._all_p_poro:
                            dq_loc -= rf_invm_loc_u * dv_loc
                        else:
                            dq_loc[self._poro_pt_idx] -= rf_invm_loc_u * dv_loc
                    q_next_loc = q_loc + dq_loc
                    q_next = xp.sum(self.q_pore_R * q_next_loc[:, None, :], axis=-1)
                    if (
                        update_zeta
                        and zeta_st is not None
                        and zeta_a is not None
                        and zeta_b is not None
                        and q_sum_buf is not None
                    ):
                        xp.add(q_next_loc, q_loc, out=q_sum_buf)
                        if not self.is_gpu:
                            for k_p in range(self.max_poles):
                                zeta_st[..., k_p] *= zeta_a[..., k_p]
                                zeta_st[..., k_p] += zeta_b[..., k_p] * q_sum_buf
                        else:
                            zeta_st *= zeta_a
                            zeta_st += zeta_b * q_sum_buf[:, :, None]
                        zeta_next = zeta_st
                    else:
                        zeta_next = zeta_st
                else:
                    dq = dq_star
                    if dv is not None and rf_invm_poro is not None:
                        for d in range(dim):
                            if self._all_p_poro:
                                dq[:, d] -= rf_invm_poro * dv[self._poro_s_node * dim + d]
                            else:
                                dq[self._poro_pt_idx, d] -= (
                                    rf_invm_poro * dv[self._poro_s_node * dim + d]
                                )
                    q_next = q_st + dq
                    if (
                        update_zeta
                        and zeta_st is not None
                        and zeta_a is not None
                        and zeta_b is not None
                        and q_sum_buf is not None
                    ):
                        xp.add(q_next, q_st, out=q_sum_buf)
                        if not self.is_gpu:
                            for k_p in range(self.max_poles):
                                zeta_st[..., k_p] *= zeta_a[:, None, k_p]
                                zeta_st[..., k_p] += zeta_b[:, None, k_p] * q_sum_buf
                        else:
                            zeta_st *= zeta_a[:, None, :]
                            zeta_st += zeta_b[:, None, :] * q_sum_buf[:, :, None]
                        zeta_next = zeta_st
                    else:
                        zeta_next = zeta_st
            else:
                q_next = q_st
                zeta_next = zeta_st
            return v_next, q_next, zeta_next

        n_samples = n_steps // stride + 1
        recorder = _PoroSensorRecorder(
            self.model, histories, is_gpu=self.is_gpu, dtype=self.dtype, n_samples=n_samples
        )
        rep = max(50, n_steps // 10)

        if pdir_idx is not None and pdir_vals is not None and s_pdir is not None:
            p[pdir_idx] = pdir_vals * float(s_pdir[0])
        recorder.record(0, u, v, v, p, q, q)
        if vtk_writer is not None:
            self._write_vtk(vtk_writer, 0, 0.0, u, v, p)

        t0 = pytime.perf_counter()
        sample_idx = 1
        for step in range(n_steps):
            v_prev = v
            q_prev = q
            v, q, zeta = _kick_vq(step, u, v_prev, p, q_prev, zeta, update_zeta=True)

            if step > 0:
                if step % stride == 0:
                    recorder.record(sample_idx, u, v_prev, v, p, q_prev, q)
                    sample_idx += 1
                if vtk_writer is not None and snap_every > 0 and step % snap_every == 0:
                    self._write_vtk(vtk_writer, step, step * dt_f, u, 0.5 * (v_prev + v), p)

            if N_u > 0:
                u = u + dt_f * v
            if N_p > 0:
                rp = -self.B_tot_T @ v if N_u > 0 else xp.zeros(N_p, dtype=self.dtype)
                for d in range(dim):
                    rp = rp + self.G_p_T[d] @ (self.q_vol * q[:, d])
                if F_p is not None and s_p is not None:
                    sp_n = float(s_p[step])
                    if sp_n != 0.0:
                        rp = rp + sp_n * F_p
                if th_state.active:
                    rp = rp + th_state.memory_rhs()
                p_old = p
                p = p_decay * p_old + p_scale * rp
                if imp_plan is not None and imp_plan.active:
                    s_pdir_next = float(s_pdir[step + 1]) if s_pdir is not None else 0.0
                    imp_plan.apply(p, p_old, rp, dt_f, s_pdir_next)
                if pdir_idx is not None and pdir_vals is not None and s_pdir is not None:
                    p[pdir_idx] = pdir_vals * float(s_pdir[step + 1])
                if th_state.active:
                    th_state.update(p_old, p)

            step_done = step + 1
            if (step_done % rep == 0 or step_done == n_steps) and not check_arrays_finite_gpu(
                u, v, p, q
            ):
                raise NonFiniteStateError(
                    f"Non-finite poroelastic explicit state at step {step_done}/{n_steps}"
                )

        need_final_sample = n_steps > 0 and (n_steps % stride == 0)
        need_final_vtk = vtk_writer is not None and snap_every > 0 and n_steps > 0
        if need_final_sample or need_final_vtk:
            need_vq = need_final_vtk or self.model.observable in (
                "velocity",
                "darcy_velocity",
                "particle_velocity",
            )
            if need_vq:
                v_prev = v
                q_prev = q
                v_end, q_end, _ = _kick_vq(n_steps, u, v_prev, p, q_prev, zeta, update_zeta=False)
            else:
                v_prev = v_end = v
                q_prev = q_end = q
            if need_final_sample:
                recorder.record(sample_idx, u, v_prev, v_end, p, q_prev, q_end)
            if need_final_vtk:
                self._write_vtk(vtk_writer, n_steps, n_steps * dt_f, u, 0.5 * (v_prev + v_end), p)

        recorder.flush()
        if self.is_gpu:
            import cupy as cp

            cp.cuda.Stream.null.synchronize()
        return pytime.perf_counter() - t0

    def _to_host(self, arr: Any) -> np.ndarray:
        if self.is_gpu:
            return np.asarray(arr.get(), dtype=np.float64)
        return np.asarray(arr, dtype=np.float64)

    def _write_vtk(self, vtk_writer: Any, step: int, t_val: float, u: Any, v: Any, p: Any) -> None:
        u_h = self._to_host(u)
        v_h = self._to_host(v)
        p_h = self._to_host(p)
        if not (np.all(np.isfinite(u_h)) and np.all(np.isfinite(v_h)) and np.all(np.isfinite(p_h))):
            raise NonFiniteStateError(
                f"Non-finite poroelastic explicit state before VTK export at step {step}"
            )
        dim = self.dim
        if self.model.is_unstructured:
            u_n = u_h.reshape(-1, dim) if len(u_h) > 0 else None
            v_n = v_h.reshape(-1, dim) if len(v_h) > 0 else None
            vtk_writer.write_step(
                step,
                t_val,
                u1=u_n[:, 0] if u_n is not None else None,
                u2=u_n[:, 1] if u_n is not None else None,
                u3=u_n[:, 2] if (u_n is not None and dim == 3) else None,
                v1=v_n[:, 0] if v_n is not None else None,
                v2=v_n[:, 1] if v_n is not None else None,
                v3=v_n[:, 2] if (v_n is not None and dim == 3) else None,
                p=p_h if len(p_h) > 0 else None,
            )
            return
        mf = self.model.mf_data
        assert mf is not None
        if dim == 2:
            u_g = u_h.reshape(mf.Ny_s, mf.Nx, 2) if mf.Ny_s > 0 else None
            v_g = v_h.reshape(mf.Ny_s, mf.Nx, 2) if mf.Ny_s > 0 else None
            p_g = p_h.reshape(mf.Ny_f, mf.Nx) if mf.Ny_f > 0 else None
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
            u_g3 = u_h.reshape(mf.Ny_s, mf.Nz, mf.Nx, 3) if mf.Ny_s > 0 else None
            v_g3 = v_h.reshape(mf.Ny_s, mf.Nz, mf.Nx, 3) if mf.Ny_s > 0 else None
            p_g3 = p_h.reshape(mf.Ny_f, mf.Nz, mf.Nx) if mf.Ny_f > 0 else None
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


# ---------------------------------------------------------------------------
# Public Poroelastic Explicit Entrypoint
# ---------------------------------------------------------------------------
def solve_poro_explicit(
    model: PoroWaveModel,
    *,
    device: DeviceInfo | str | None = None,
    engine: str | None = None,
    history_store: HistoryStore | None = None,
    quiet: bool = False,
    vtk_writer: Any | None = None,
) -> MatrixFreeSolveResult | MatrixFreeAcousticResult:
    """Solve a 2D/3D layered or unstructured :class:`PoroWaveModel` explicitly on CPU or CUDA."""
    cfg = model.cfg
    if isinstance(device, DeviceInfo):
        dev = device
    else:
        req = cfg.get("device", "auto") if device is None else str(device)
        dev = (
            CPU_DEVICE if req == "cpu" else select_device(str(req), log_func=None if quiet else log)
        )

    prec = _normalize_precision(str(cfg.get("precision", "double")))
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

    raw_engine = cfg.get("engine", "auto") if engine is None else engine
    req_engine = str(raw_engine).strip().lower().replace("-", "_")
    if req_engine not in ("auto", "matrix_free", "csr"):
        raise ValueError(
            f"Unknown poroelastic explicit engine {raw_engine!r}; choose 'auto', 'matrix_free', or 'csr'"
        )
    use_mf = (not model.is_unstructured) and (req_engine != "csr")

    t_setup = pytime.perf_counter()
    ctx = xp.cuda.Device(dev_id) if is_gpu else _null_context()
    with ctx:
        backend: _StructuredMFBackend | _SparsePoroBackend
        if use_mf:
            backend = _StructuredMFBackend(model, xp, is_gpu=is_gpu, dtype=dtype)
            eng_name = f"poro_matrix_free_{'cuda' if is_gpu else 'cpu'}"
        else:
            ops = model.ensure_sparse_operators()
            backend = _SparsePoroBackend(model, ops, xp, is_gpu=is_gpu, dtype=dtype)
            eng_name = f"poro_csr_{'cuda' if is_gpu else 'cpu'}"

        omega_max, gamma_D = backend.compute_stability_bounds()
        if omega_max <= 0.0 and gamma_D <= 0.0:
            raise StabilityBoundError("Poroelastic operator has zero spectral radius")
        # Exact Schur-Cohn damped leapfrog stability limit:
        #   omega^2 * dt^2 + 2 * gamma_D * dt <= 4  =>  dt <= 4 / (sqrt(gamma_D^2 + 4*omega^2) + gamma_D)
        dt_limit = 4.0 / (math.sqrt(gamma_D * gamma_D + 4.0 * omega_max * omega_max) + gamma_D)

        requested_dt = _resolve_poro_requested_dt(cfg, dt_limit, "poroelastic explicit")
        layout_any: Any = model.layout
        dt_val, n_steps, stride = sampled_time_grid(cfg, layout_any, requested_dt)
        s_u, s_p, s_pdir = _build_source_tables(model, dt_val, n_steps)
        setup_seconds = pytime.perf_counter() - t_setup

        if not quiet:
            log(
                f"  Poroelastic explicit ({eng_name}): {model.n_solid_dofs} solid DOFs, "
                f"{model.n_fluid_dofs} pressure DOFs, {len(model.jkd_groups)} JKD pole group(s)"
            )
            log(
                f"  Spectral bounds: ω_max={omega_max:.2e} rad/s, γ_D={gamma_D:.2e} 1/s, "
                f"dt_limit={fmt_time(dt_limit)}, Δt={fmt_time(dt_val)} ({n_steps} steps)"
            )

        n_samples = n_steps // stride + 1
        n_sens = len(model.sensor_coords)
        n_comp = 1 if model.observable == "pressure" else model.dim
        if history_store is not None:
            histories = [
                history_store.zeros((n_samples, n_sens), dtype=np.float64) for _ in range(n_comp)
            ]
        else:
            histories = [np.zeros((n_samples, n_sens), dtype=np.float64) for _ in range(n_comp)]

        target_snaps = int(cfg.get("target_snapshots", 200))
        want_vtk = bool(cfg.get("write_vtk", False) or cfg.get("write_vtx", False))
        with contextlib.ExitStack() as vstack:
            active_vtk = vtk_writer
            if active_vtk is None and want_vtk:
                from wavesimfem.vtk_export import StructuredVTKWriter, UnstructuredVTKWriter

                out_dir = cfg.get("output_dir") or "results_wavesim_explicit"
                writer_cls = UnstructuredVTKWriter if model.is_unstructured else StructuredVTKWriter
                active_vtk = vstack.enter_context(writer_cls(out_dir, model))
            snap_every = max(1, n_steps // max(1, target_snaps)) if active_vtk is not None else 0

            loop_seconds = backend.run_loop(
                dt=dt_val,
                n_steps=n_steps,
                stride=stride,
                s_u=s_u,
                s_p=s_p,
                s_pdir=s_pdir,
                histories=histories,
                vtk_writer=active_vtk,
                snap_every=snap_every,
            )

    if not all(all_finite_history(h) for h in histories):
        raise NonFiniteStateError("Poroelastic explicit solver produced non-finite sensor history")
    times = np.arange(n_samples, dtype=np.float64) * (stride * dt_val)
    runtime = {
        "solver": "explicit",
        "engine": eng_name,
        "integrator": "poro_leapfrog_cn",
        "device": dev.device,
        "precision": prec,
        "dt": dt_val,
        "dt_limit": dt_limit,
        "omega_max": omega_max,
        "damping_bound": gamma_D,
        "steps": n_steps,
        "n_steps": n_steps,
        "sample_stride": stride,
        "jkd_pole_groups": len(model.jkd_groups),
        "poroelastic": True,
        "fallbacks": [],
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


class _null_context:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: object) -> None:
        return None
