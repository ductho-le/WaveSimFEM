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
from wavesimfem.materials import sampled_time_grid
from wavesimfem.reporting import log
from wavesimfem.sources import compile_source
from wavesimfem.storage import HistoryStore, all_finite_history
from wavesimfem.units import fmt_time


# ---------------------------------------------------------------------------
# Source Waveform Table Builder
# ---------------------------------------------------------------------------
def _build_source_tables(
    model: PoroWaveModel, dt: float, n_steps: int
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

    if model.F_u_vec is not None and np.any(model.F_u_vec != 0.0):
        amp = float(cfg.get("traction_max", 1.0e6))
        fn = compile_source(src_type, f_center, amp, n_cycles)
        s_u = np.array([fn(float(tv)) for tv in t_int], dtype=np.float64)

    if model.F_p_vec is not None and np.any(model.F_p_vec != 0.0):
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

    if model.pres_dir_idx is not None and len(model.pres_dir_idx) > 0:
        amp = float(cfg.get("source_amplitude", 1.0))
        fn = compile_source(src_type, f_center, amp, n_cycles)
        s_pdir = np.array([fn(float(tv)) for tv in t_int], dtype=np.float64)

    return s_u, s_p, s_pdir


def _invert_spd_batch(A: Any, free_2d: Any, xp: Any) -> Any:
    """Invert a batch of ``(N, dim, dim)`` SPD matrices restricted to ``free_2d`` (cuBLAS-free)."""
    dim = A.shape[-1]
    eye = xp.eye(dim, dtype=A.dtype)
    # Project constrained DOFs to identity so roller/fixed BCs decouple cleanly from free DOFs
    F = free_2d
    M = A * (F[:, :, None] * F[:, None, :]) + (1.0 - F)[:, :, None] * eye[None, :, :]
    inv = xp.zeros_like(M)
    if dim == 2:
        a00, a01 = M[:, 0, 0], M[:, 0, 1]
        a10, a11 = M[:, 1, 0], M[:, 1, 1]
        det = a00 * a11 - a01 * a10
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
        inv_d = xp.where(det > 0.0, 1.0 / xp.where(det > 0.0, det, 1.0), 0.0)
        inv[:, 0, 0], inv[:, 0, 1], inv[:, 0, 2] = c00 * inv_d, c10 * inv_d, c20 * inv_d
        inv[:, 1, 0], inv[:, 1, 1], inv[:, 1, 2] = c01 * inv_d, c11 * inv_d, c21 * inv_d
        inv[:, 2, 0], inv[:, 2, 1], inv[:, 2, 2] = c02 * inv_d, c12 * inv_d, c22 * inv_d
    # Zero constrained rows/cols so output dv strictly respects Dirichlet BCs
    return inv * (F[:, :, None] * F[:, None, :])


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
        D_tot = xp.zeros(n_p, dtype=dtype)
        for g_idx, grp in enumerate(thermal_groups):
            m_g = xp.asarray(M_p_th_by_grp[g_idx], dtype=dtype)
            w_g = xp.asarray(grp.weights, dtype=dtype)
            th_g = xp.asarray(grp.poles, dtype=dtype)
            c_k = 1.0 / (1.0 + half_dt * th_g)
            a_k = 2.0 * c_k - 1.0
            b_k = 1.0 - c_k
            wt_c = w_g * th_g * c_k  # (L_g,)
            D_tot = D_tot + m_g * xp.sum(wt_c)
            xi_g = xp.zeros((len(grp.poles), n_p), dtype=dtype)
            self._groups.append((m_g, wt_c, a_k, b_k, xi_g))
        self.D_th_diag = D_tot

    def memory_rhs(self) -> Any:
        xp = self.xp
        out: Any = None
        for m_g, wt_c, _, _, xi_g in self._groups:
            term = m_g * xp.sum(wt_c[:, None] * xi_g, axis=0)
            out = term if out is None else (out + term)
        return out

    def update(self, p_old: Any, p_new: Any) -> None:
        p_sum = p_new + p_old
        for i, (m_g, wt_c, a_k, b_k, xi_g) in enumerate(self._groups):
            xi_next = a_k[:, None] * xi_g + b_k[:, None] * p_sum[None, :]
            self._groups[i] = (m_g, wt_c, a_k, b_k, xi_next)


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

        # Precompute cell->node index maps along x and z (supports periodic wrap)
        p1 = self.p1
        ax_i = np.arange(p1, dtype=np.int64)
        ix_map = np.arange(mf.nx, dtype=np.int64)[:, None] * self.deg + ax_i[None, :]
        if mf.periodic_x:
            ix_map %= mf.Nx
        self._ix_map = xp.asarray(ix_map, dtype=xp.int64)  # (nx, p1)

        if self.dim == 3:
            iz_map = np.arange(mf.nz, dtype=np.int64)[:, None] * self.deg + ax_i[None, :]
            if mf.periodic_z:
                iz_map %= mf.Nz
            self._iz_map = xp.asarray(iz_map, dtype=xp.int64)  # (nz, p1)
        else:
            self._iz_map = None

        # Solid vertical cell row node maps & material tensors
        self.n_s_rows = len(mf.s_row_node_base)
        self.n_p_rows = len(mf.p_row_node_base)
        self._sy_map = (
            xp.asarray(mf.s_row_node_base[:, None].astype(np.int64) + ax_i[None, :], dtype=xp.int64)
            if self.n_s_rows > 0
            else None
        )
        self._sp_map = (
            xp.asarray(
                np.where(
                    mf.s_row_p_node_base[:, None] >= 0,
                    mf.s_row_p_node_base[:, None].astype(np.int64) + ax_i[None, :],
                    0,
                ),
                dtype=xp.int64,
            )
            if self.n_s_rows > 0
            else None
        )
        self._s_has_p = (
            xp.asarray(mf.s_row_p_node_base >= 0, dtype=bool) if self.n_s_rows > 0 else None
        )
        self._s_hy = xp.asarray(mf.s_row_hy, dtype=dtype)
        self._s_inv_hy: Any = (
            xp.asarray(1.0 / mf.s_row_hy, dtype=dtype)
            if self.n_s_rows > 0
            else xp.empty(0, dtype=dtype)
        )
        self._s_C = xp.asarray(mf.s_row_C, dtype=dtype)
        self._s_Cv = xp.asarray(mf.s_row_Cv, dtype=dtype) if mf.s_row_Cv is not None else None
        self._s_alpha_B = xp.asarray(mf.s_row_alpha_B, dtype=dtype)
        self._s_alpha_B_voigt = (
            xp.asarray(mf.s_row_alpha_B_voigt, dtype=dtype)
            if mf.s_row_alpha_B_voigt is not None
            else None
        )
        self._s_rho = xp.asarray(mf.s_row_rho, dtype=dtype)
        self._s_gy = xp.asarray(mf.s_row_gy, dtype=dtype)

        self._py_map = (
            xp.asarray(mf.p_row_node_base[:, None].astype(np.int64) + ax_i[None, :], dtype=xp.int64)
            if self.n_p_rows > 0
            else None
        )
        self._ps_map = (
            xp.asarray(
                np.where(
                    mf.p_row_s_node_base[:, None] >= 0,
                    mf.p_row_s_node_base[:, None].astype(np.int64) + ax_i[None, :],
                    0,
                ),
                dtype=xp.int64,
            )
            if self.n_p_rows > 0
            else None
        )
        self._p_is_poro = xp.asarray(mf.p_row_is_poro, dtype=bool) if self.n_p_rows > 0 else None
        self._p_hy = xp.asarray(mf.p_row_hy, dtype=dtype)
        self._p_inv_hy: Any = (
            xp.asarray(1.0 / mf.p_row_hy, dtype=dtype)
            if self.n_p_rows > 0
            else xp.empty(0, dtype=dtype)
        )
        self._p_rho_f = xp.asarray(mf.p_row_rho_f, dtype=dtype)
        self._p_m = xp.asarray(mf.p_row_m, dtype=dtype)
        self._p_b = xp.asarray(mf.p_row_b, dtype=dtype)
        self._p_alpha_B = xp.asarray(mf.p_row_alpha_B, dtype=dtype)
        self._p_alpha_B_voigt = (
            xp.asarray(mf.p_row_alpha_B_voigt, dtype=dtype)
            if mf.p_row_alpha_B_voigt is not None
            else None
        )
        self._p_gy = xp.asarray(mf.p_row_gy, dtype=dtype)
        self.has_aniso_pores = bool(
            model.has_anisotropic_pores
            and mf.p_row_m_vec is not None
            and mf.p_row_b_vec is not None
            and mf.p_row_jkd_idx_vec is not None
            and mf.p_row_pore_R is not None
        )
        self._p_m_vec = xp.asarray(mf.p_row_m_vec, dtype=dtype) if self.has_aniso_pores else None
        self._p_b_vec = xp.asarray(mf.p_row_b_vec, dtype=dtype) if self.has_aniso_pores else None
        self._p_jkd_idx_vec = (
            xp.asarray(mf.p_row_jkd_idx_vec, dtype=xp.int32) if self.has_aniso_pores else None
        )
        self._p_pore_R = xp.asarray(mf.p_row_pore_R, dtype=dtype) if self.has_aniso_pores else None
        self.M_p_th_by_grp = (
            xp.asarray(mf.M_p_th_by_grp, dtype=dtype) if mf.M_p_th_by_grp is not None else None
        )

        self._gx_cell = xp.asarray(mf.gx_cell, dtype=dtype)
        self._gz_cell = xp.asarray(mf.gz_cell, dtype=dtype) if mf.gz_cell is not None else None
        self.alpha_sp = float(mf.alpha_sp)
        self.beta_sp = float(mf.beta_sp)

        # Grids and masks
        self.free_s = xp.asarray(mf.free_s_grid, dtype=dtype)
        self.free_p = xp.asarray(mf.free_p_grid, dtype=dtype)
        self.M_p_lump = xp.asarray(mf.M_p_lump_grid, dtype=dtype)
        self.D_p_diag = xp.asarray(mf.D_p_diag_grid, dtype=dtype)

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
        self._w_area = xp.asarray(w_area, dtype=dtype)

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
        self.M_u_sp = (
            self._scatter_s_scalar(
                self.alpha_sp * self._s_gsp * self._s_vol * self._expand_s_y(self._s_rho)
            )
            if self.alpha_sp > 0.0
            else xp.zeros_like(self.M_u_rho)
        )

        # Precompute JKD padded pole tables (G+1, L_max) for fully vectorized updates on CPU & GPU
        self.max_poles = max((len(g.poles) for g in model.jkd_groups), default=0)
        n_grp = len(model.jkd_groups) + 1
        w_tab = np.zeros((n_grp, self.max_poles), dtype=np.float64)
        th_tab = np.zeros((n_grp, self.max_poles), dtype=np.float64)
        for gi, grp in enumerate(model.jkd_groups, start=1):
            L = len(grp.poles)
            w_tab[gi, :L] = grp.weights
            th_tab[gi, :L] = grp.poles
        self._jkd_w_tab = xp.asarray(w_tab, dtype=dtype)
        self._jkd_th_tab = xp.asarray(th_tab, dtype=dtype)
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
                self._s_poro_mask = xp.asarray(mf.s_row_p_node_base >= 0, dtype=bool)
            else:
                self._p_flat_idx = xp.empty(0, dtype=xp.int64)
                self._ps_flat_idx = xp.empty(0, dtype=xp.int64)
                self._p_poro_mask_flat = xp.empty(0, dtype=bool)
                self._sp_flat_idx = xp.empty(0, dtype=xp.int64)
                self._s_poro_mask = xp.empty(0, dtype=bool)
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
                self._s_poro_mask = xp.asarray(mf.s_row_p_node_base >= 0, dtype=bool)
            else:
                self._p_flat_idx = xp.empty(0, dtype=xp.int64)
                self._ps_flat_idx = xp.empty(0, dtype=xp.int64)
                self._p_poro_mask_flat = xp.empty(0, dtype=bool)
                self._sp_flat_idx = xp.empty(0, dtype=xp.int64)
                self._s_poro_mask = xp.empty(0, dtype=bool)

        # Compact indices for poro-only entries of pressure cells (used for solid inertial scatter)
        self._poro_pt_idx = xp.flatnonzero(self._p_poro_mask_flat)
        self._poro_s_target = self._ps_flat_idx[self._poro_pt_idx]

    def _scatter_add(self, out: Any, idx: Any, vals: Any) -> None:
        self.xp.add.at(out, idx, vals)

    def _scatter_s_scalar(self, cell_vals: Any) -> Any:
        """Scatter scalar cell-node tensor onto ``(n_solid_nodes,)``."""
        xp = self.xp
        n_s = self.model.n_solid_nodes
        out = xp.zeros(n_s, dtype=self.dtype)
        if n_s > 0:
            self._scatter_add(out, self._s_flat_idx, cell_vals.ravel())
        return out

    def _scatter_s_vec(self, cell_vec: Any) -> Any:
        """Scatter ``(..., dim)`` cell-node vector onto ``(n_solid_nodes, dim)``."""
        xp = self.xp
        n_s = self.model.n_solid_nodes
        out = xp.zeros((n_s, self.dim), dtype=self.dtype)
        if n_s > 0:
            flat_v = cell_vec.reshape(-1, self.dim)
            for d in range(self.dim):
                self._scatter_add(out[:, d], self._s_flat_idx, flat_v[:, d])
        return out

    def _scatter_p_scalar(self, cell_vals: Any) -> Any:
        """Scatter scalar cell-node tensor onto ``(n_pressure_nodes,)``."""
        xp = self.xp
        n_p = self.model.n_pressure_nodes
        out = xp.zeros(n_p, dtype=self.dtype)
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
        if self.n_s_rows == 0:
            return xp.zeros((0, self.dim), dtype=self.dtype)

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

        sig = xp.zeros((*c_sh, nv), dtype=self.dtype)
        C_exp = self._expand_s_y(self._s_C)  # (*broadcast, nv, nv)
        if include_k:
            eps_u = _strain_of(u_nodal)
            sig = sig + xp.sum(C_exp * eps_u[..., None, :], axis=-1)
        if (
            include_d
            and v_nodal is not None
            and (self._s_Cv is not None or (self.beta_sp > 0.0 and self.model.has_stiffness_sponge))
        ):
            eps_v = _strain_of(v_nodal)
            if self._s_Cv is not None:
                Cv_exp = self._expand_s_y(self._s_Cv)
                sig = sig + xp.sum(Cv_exp * eps_v[..., None, :], axis=-1)
            if self.beta_sp > 0.0 and self.model.has_stiffness_sponge:
                sig = sig + (self.beta_sp * self._s_gsp[..., None]) * xp.sum(
                    C_exp * eps_v[..., None, :], axis=-1
                )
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
        if self.n_p_rows == 0:
            return xp.zeros(0, dtype=self.dtype)
        out = xp.zeros(self.model.n_pressure_nodes, dtype=self.dtype)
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
        """Compute exact ``(omega_max, gamma_D)`` via power iteration on the discrete operator."""
        xp = self.xp
        n_s = self.model.n_solid_nodes
        n_p = self.model.n_pressure_nodes
        free_s_2d = self.free_s.reshape(n_s, self.dim)
        free_p_1d = self.free_p.ravel()

        # Inviscid (b = 0) effective solid mass M_hat = M_rho - sum W * rho_f^2 / m
        m_cell = self._expand_p_y(self._p_m)
        rf_cell = self._expand_p_y(self._p_rho_f)
        inv_m_cell = 1.0 / m_cell
        M_hat = self.M_u_rho.copy()
        if n_s > 0 and n_p > 0 and len(self._poro_pt_idx) > 0:
            sub_term = (self._p_vol * (rf_cell * rf_cell) * inv_m_cell).ravel()[self._poro_pt_idx]
            self._scatter_add(M_hat, self._poro_s_target, -sub_term)
        inv_M_hat = xp.where(M_hat > 0.0, 1.0 / M_hat, 0.0)[:, None] * free_s_2d
        inv_M_p = (
            xp.where(self.M_p_lump.ravel() > 0.0, 1.0 / self.M_p_lump.ravel(), 0.0) * free_p_1d
        )

        rng = np.random.default_rng(20260401)
        u = xp.asarray(rng.standard_normal((n_s, self.dim)), dtype=self.dtype) * free_s_2d
        p = xp.asarray(rng.standard_normal(n_p), dtype=self.dtype) * free_p_1d

        def _norm_E(u_v: Any, p_v: Any) -> float:
            val = float(xp.sum(M_hat[:, None] * u_v * u_v)) + float(
                xp.sum(self.M_p_lump.ravel() * p_v * p_v)
            )
            return math.sqrt(max(val, 1e-300))

        nrm = _norm_E(u, p)
        if nrm > 0.0:
            u = u / nrm
            p = p / nrm

        lam_max = 0.0
        for _ in range(35):
            # f_u = -K_u u + B_tot p
            fu = -self._solid_internal_and_biot(
                u, None, p, include_k=True, include_d=False, include_p=True
            )
            gp = self._grad_scalar_p(p) if n_p > 0 else None
            rhs_u = fu
            if n_s > 0 and n_p > 0 and gp is not None and len(self._poro_pt_idx) > 0:
                w_rf_invm = (self._p_vol * rf_cell * inv_m_cell).ravel()[self._poro_pt_idx]
                gp_poro = gp.reshape(-1, self.dim)[self._poro_pt_idx]
                for d in range(self.dim):
                    self._scatter_add(rhs_u[:, d], self._poro_s_target, w_rf_invm * gp_poro[:, d])
            au = rhs_u * inv_M_hat

            if n_p > 0 and gp is not None:
                aq = -gp * inv_m_cell[..., None]
                if n_s > 0 and len(self._poro_pt_idx) > 0:
                    au_poro = au[self._poro_s_target]
                    rf_invm_poro = xp.broadcast_to(
                        rf_cell * inv_m_cell, self._cell_shape_p()
                    ).ravel()[self._poro_pt_idx]
                    aq_flat = aq.reshape(-1, self.dim)
                    aq_flat[self._poro_pt_idx] -= rf_invm_poro[:, None] * au_poro
                    aq = aq_flat.reshape(aq.shape)
                rp = -self._biot_div_v_and_if(au) + self._div_flux_p(self._p_vol[..., None] * aq)
                ap = rp * inv_M_p
            else:
                ap = xp.zeros(0, dtype=self.dtype)

            # L(u, p) = (-au, -ap)
            lu, lp = -au, -ap
            rq = float(xp.sum(M_hat[:, None] * u * lu)) + float(
                xp.sum(self.M_p_lump.ravel() * p * lp)
            )
            lam_max = max(lam_max, rq)
            nrm = _norm_E(lu, lp)
            if nrm <= 1e-300:
                break
            u, p = lu / nrm, lp / nrm

        omega_max = math.sqrt(max(lam_max, 0.0)) * 1.02

        # Non-diagonal solid damping bound gamma_D = lambda_max(M_hat^-1 D_u_visc)
        gamma_D = 0.0
        if n_s > 0 and (
            self._s_Cv is not None or (self.beta_sp > 0.0 and self.model.has_stiffness_sponge)
        ):
            v_vec = xp.asarray(rng.standard_normal((n_s, self.dim)), dtype=self.dtype) * free_s_2d
            vn = math.sqrt(max(float(xp.sum(M_hat[:, None] * v_vec * v_vec)), 1e-300))
            v_vec = v_vec / vn
            for _ in range(25):
                dv = self._solid_internal_and_biot(
                    v_vec, v_vec, None, include_k=False, include_d=True, include_p=False
                )
                lv = dv * inv_M_hat
                rq_d = float(xp.sum(M_hat[:, None] * v_vec * lv))
                gamma_D = max(gamma_D, rq_d)
                vn = math.sqrt(max(float(xp.sum(M_hat[:, None] * lv * lv)), 1e-300))
                if vn <= 1e-300:
                    break
                v_vec = lv / vn
            gamma_D *= 1.02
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
        aniso_p = self.has_aniso_pores and self._p_m_vec is not None and self._p_b_vec is not None

        if aniso_p:
            assert self._p_m_vec is not None and self._p_b_vec is not None
            assert self._p_jkd_idx_vec is not None and self._p_pore_R is not None
            m_loc_cell = self._expand_p_y(self._p_m_vec)  # (*c_sh_p, dim)
            b_loc_cell = self._expand_p_y(self._p_b_vec)  # (*c_sh_p, dim)
            if self.max_poles > 0:
                w_p = self._jkd_w_tab[self._p_jkd_idx_vec]  # (n_p_rows, p1, dim, L)
                th_p = self._jkd_th_tab[self._p_jkd_idx_vec]  # (n_p_rows, p1, dim, L)
                c_k = 1.0 / (1.0 + half_dt * th_p)
                b_ac = self._p_b_vec[:, :, :, None] * w_p * c_k
                b_eff_loc = self._expand_p_y(self._p_b_vec + xp.sum(b_ac, axis=-1))
                zeta_a = 2.0 * c_k - 1.0
                zeta_b = 1.0 - c_k
                b_ac_exp = self._expand_p_y(b_ac)
                zeta_a_exp = self._expand_p_y(zeta_a)
                zeta_b_exp = self._expand_p_y(zeta_b)
                zeta = xp.zeros((*self.q_shape, self.max_poles), dtype=self.dtype)
            else:
                b_eff_loc = b_loc_cell
                zeta = None
                b_ac_exp = zeta_a_exp = zeta_b_exp = None

            d_q_loc = b_eff_loc + (self.alpha_sp * self._p_gsp[..., None]) * m_loc_cell
            inv_m_eff_loc = 1.0 / (m_loc_cell + half_dt * d_q_loc)  # (*c_sh_p, dim)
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
            if n_s > 0 and n_p > 0 and len(self._poro_pt_idx) > 0:
                inv_m_glob = xp.sum(
                    (R_exp * inv_m_eff_loc[..., None, :])[..., :, None, :] * R_exp[..., None, :, :],
                    axis=-1,
                )  # (*c_sh_p, dim, dim)
                sub_mat = (
                    (self._p_vol * (rf_cell * rf_cell))[..., None, None] * inv_m_glob
                ).reshape(-1, self.dim, self.dim)[self._poro_pt_idx]
                for i_d in range(self.dim):
                    for j_d in range(self.dim):
                        self._scatter_add(
                            M_hat_mat[:, i_d, j_d], self._poro_s_target, -sub_mat[:, i_d, j_d]
                        )
            inv_M_hat_mat = _invert_spd_batch(M_hat_mat, free_s_2d, xp)
            # Unused in aniso path
            d_q = dt_inv_meff = rf_inv_meff = inv_M_hat_eff = None
            R_poro = (
                xp.broadcast_to(R_exp, (*c_sh_p, self.dim, self.dim)).reshape(
                    -1, self.dim, self.dim
                )[self._poro_pt_idx]
                if (n_s > 0 and n_p > 0 and len(self._poro_pt_idx) > 0)
                else None
            )
            rf_invm_loc_poro = (
                xp.broadcast_to(rf_inv_meff_loc, (*c_sh_p, self.dim)).reshape(-1, self.dim)[
                    self._poro_pt_idx
                ]
                if (n_s > 0 and n_p > 0 and len(self._poro_pt_idx) > 0)
                else None
            )
        else:
            m_cell = self._expand_p_y(self._p_m)
            b_cell = self._expand_p_y(self._p_b)
            if self.max_poles > 0:
                w_p = self._jkd_w_tab[self._p_jkd_idx]  # (n_p_rows, p1, L)
                th_p = self._jkd_th_tab[self._p_jkd_idx]  # (n_p_rows, p1, L)
                c_k = 1.0 / (1.0 + half_dt * th_p)  # (n_p_rows, p1, L)
                b_ac = self._p_b[:, :, None] * w_p * c_k  # (n_p_rows, p1, L)
                b_eff_ry = self._p_b + xp.sum(b_ac, axis=-1)  # (n_p_rows, p1)
                b_eff_cell = self._expand_p_y(b_eff_ry)
                zeta_a = 2.0 * c_k - 1.0
                zeta_b = 1.0 - c_k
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
            inv_m_eff = 1.0 / m_eff
            dt_inv_meff = dt_f * inv_m_eff
            rf_inv_meff = rf_cell * inv_m_eff

            M_hat_eff = self.M_u_rho + half_dt * self.M_u_sp
            if n_s > 0 and n_p > 0 and len(self._poro_pt_idx) > 0:
                sub_eff = (self._p_vol * (rf_cell * rf_cell) * inv_m_eff).ravel()[self._poro_pt_idx]
                self._scatter_add(M_hat_eff, self._poro_s_target, -sub_eff)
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
        p_decay = xp.where(p_den > 0.0, (mp_1d - half_dt * dp_1d) / p_den, 0.0) * free_p_1d
        p_scale = xp.where(p_den > 0.0, dt_f / p_den, 0.0) * free_p_1d

        # Precompute imperfect membrane 2x2 coefficients
        imp_pairs = []
        if self.mf.imp_interfaces:
            n_plane = self.mf.Nz * self.mf.Nx
            wa = self._w_area.ravel()
            for pa_r, pb_r, ks in self.mf.imp_interfaces:
                ia = xp.arange(n_plane, dtype=xp.int64) + pa_r * n_plane
                ib = xp.arange(n_plane, dtype=xp.int64) + pb_r * n_plane
                wk = ks * wa
                aaa = mp_1d[ia] + half_dt * (dp_1d[ia] + wk)
                abb = mp_1d[ib] + half_dt * (dp_1d[ib] + wk)
                aab = -half_dt * wk
                det = aaa * abb - aab * aab
                imp_pairs.append((ia, ib, wk, aaa, abb, aab, 1.0 / det))

        # Upload forcing vectors & Dirichlet pressure drive
        F_u = (
            xp.asarray(self.model.F_u_vec.reshape(n_s, self.dim), dtype=self.dtype)
            if self.model.F_u_vec is not None
            else None
        )
        F_p = (
            xp.asarray(self.model.F_p_vec, dtype=self.dtype)
            if self.model.F_p_vec is not None
            else None
        )
        pdir_idx = (
            xp.asarray(self.model.pres_dir_idx, dtype=xp.int64)
            if self.model.pres_dir_idx is not None and len(self.model.pres_dir_idx) > 0
            else None
        )
        pdir_vals = (
            xp.asarray(self.model.pres_dir_vals, dtype=self.dtype)
            if pdir_idx is not None and self.model.pres_dir_vals is not None
            else None
        )

        # State arrays
        u = xp.zeros((n_s, self.dim), dtype=self.dtype)
        v = xp.zeros((n_s, self.dim), dtype=self.dtype)
        p = xp.zeros(n_p, dtype=self.dtype)
        q = xp.zeros(self.q_shape, dtype=self.dtype) if n_p > 0 else None

        # Precomputed poro weight factor for solid momentum recoil
        w_rf_poro = (
            (self._p_vol * rf_cell).ravel()[self._poro_pt_idx]
            if (n_s > 0 and n_p > 0 and len(self._poro_pt_idx) > 0)
            else None
        )
        rf_invm_poro = (
            xp.broadcast_to(rf_inv_meff, c_sh_p).ravel()[self._poro_pt_idx]
            if (not aniso_p and n_s > 0 and n_p > 0 and len(self._poro_pt_idx) > 0)
            else None
        )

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
                if rhs_v is not None and w_rf_poro is not None:
                    dqs_poro = dq_star.reshape(-1, self.dim)[self._poro_pt_idx]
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
                        dq_lflat[self._poro_pt_idx] -= rf_invm_loc_poro * dv_loc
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
                        dv_poro = dv[self._poro_s_target]
                        dq_flat = dq.reshape(-1, self.dim)
                        dq_flat[self._poro_pt_idx] -= rf_invm_poro[:, None] * dv_poro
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

        # Record initial sample n = 0
        if pdir_idx is not None and pdir_vals is not None and s_pdir is not None:
            p[pdir_idx] = pdir_vals * float(s_pdir[0])
        self._record_sample(0, u, v, v, p, q, q, histories)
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
                    self._record_sample(sample_idx, u, v_prev, v, p, q_prev, q, histories)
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
                self._record_sample(sample_idx, u, v_prev, v_end, p, q_prev, q_end, histories)
            if need_final_vtk:
                self._write_vtk(vtk_writer, n_steps, n_steps * dt_f, u, 0.5 * (v_prev + v_end), p)

        if self.is_gpu:
            import cupy as cp

            cp.cuda.Stream.null.synchronize()
        return pytime.perf_counter() - t0

    def _to_host(self, arr: Any) -> np.ndarray:
        if self.is_gpu:
            return np.asarray(arr.get(), dtype=np.float64)
        return np.asarray(arr, dtype=np.float64)

    def _record_sample(
        self,
        idx: int,
        u: Any,
        v_prev: Any,
        v_curr: Any,
        p: Any,
        q_prev: Any | None,
        q_curr: Any | None,
        histories: list[np.ndarray],
    ) -> None:
        obs = self.model.observable
        dim = self.dim
        if obs == "displacement":
            assert self.model.S_u is not None
            vals = (self.model.S_u @ self._to_host(u).ravel()).reshape(-1, dim)
            for d in range(dim):
                histories[d][idx, :] = vals[:, d]
        elif obs == "velocity":
            assert self.model.S_u is not None
            v_int = 0.5 * (self._to_host(v_prev) + self._to_host(v_curr))
            vals = (self.model.S_u @ v_int.ravel()).reshape(-1, dim)
            for d in range(dim):
                histories[d][idx, :] = vals[:, d]
        elif obs == "pressure":
            assert self.model.S_p is not None
            histories[0][idx, :] = self.model.S_p @ self._to_host(p)
        elif obs == "darcy_velocity":
            assert self.model.S_q_pts is not None and q_prev is not None and q_curr is not None
            q_int = 0.5 * (self._to_host(q_prev) + self._to_host(q_curr)).reshape(-1, dim)
            for d in range(dim):
                histories[d][idx, :] = self.model.S_q_pts @ q_int[:, d]
        elif obs == "particle_velocity":
            assert self.model.S_q_pts is not None and q_prev is not None and q_curr is not None
            q_int = 0.5 * (self._to_host(q_prev) + self._to_host(q_curr)).reshape(-1, dim)
            q_s = np.column_stack([self.model.S_q_pts @ q_int[:, d] for d in range(dim)])
            if self.model.sensor_is_poro is not None and np.any(self.model.sensor_is_poro):
                assert self.model.S_u is not None and self.model.sensor_phi is not None
                v_int = 0.5 * (self._to_host(v_prev) + self._to_host(v_curr))
                v_s = (self.model.S_u @ v_int.ravel()).reshape(-1, dim)
                mask = self.model.sensor_is_poro[:, None]
                phi = self.model.sensor_phi[:, None]
                out = np.where(mask, v_s + q_s / phi, q_s)
                for d in range(dim):
                    histories[d][idx, :] = out[:, d]
            else:
                for d in range(dim):
                    histories[d][idx, :] = q_s[:, d]

    def _write_vtk(self, vtk_writer: Any, step: int, t_val: float, u: Any, v: Any, p: Any) -> None:
        mf = self.mf
        u_h = self._to_host(u)
        v_h = self._to_host(v)
        p_h = self._to_host(p)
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

        def _csr(mat: Any) -> Any:
            if is_gpu:
                import cupyx.scipy.sparse as csp

                return csp.csr_matrix(mat.astype(dtype))
            return mat.astype(dtype, copy=False)

        self.K_u = _csr(ops.K_u)
        self.D_u_visc = _csr(ops.D_u_visc)
        self.has_visc = ops.D_u_visc.nnz > 0
        self.B_tot = _csr(ops.B_tot)
        self.B_tot_T = _csr(ops.B_tot.T.tocsr())
        self.G_p = tuple(_csr(g) for g in ops.G_p)
        self.G_p_T = tuple(_csr(g.T.tocsr()) for g in ops.G_p)

        self.M_u_lump = xp.asarray(ops.M_u_lump, dtype=dtype)
        self.M_u_sp = xp.asarray(ops.M_u_sp_diag, dtype=dtype)
        self.M_p_lump = xp.asarray(ops.M_p_lump, dtype=dtype)
        self.D_p_diag = xp.asarray(ops.D_p_diag, dtype=dtype)
        self.free_s = xp.asarray(model.free_s_mask, dtype=dtype)
        self.free_p = xp.asarray(model.free_p_mask, dtype=dtype)

        self.q_vol = xp.asarray(ops.q_vol, dtype=dtype)
        self.q_rho_f = xp.asarray(ops.q_rho_f, dtype=dtype)
        self.q_m = xp.asarray(ops.q_m, dtype=dtype)
        self.q_b = xp.asarray(ops.q_b, dtype=dtype)
        self.q_alpha_sp = xp.asarray(ops.q_alpha_sp, dtype=dtype)
        self.q_jkd_idx = xp.asarray(ops.q_jkd_idx, dtype=xp.int32)
        self.n_q_pts = len(ops.q_vol)
        self.has_aniso_pores = bool(
            model.has_anisotropic_pores
            and ops.q_m_vec is not None
            and ops.q_b_vec is not None
            and ops.q_jkd_idx_vec is not None
            and ops.q_pore_R is not None
        )
        self.q_m_vec = xp.asarray(ops.q_m_vec, dtype=dtype) if self.has_aniso_pores else None
        self.q_b_vec = xp.asarray(ops.q_b_vec, dtype=dtype) if self.has_aniso_pores else None
        self.q_jkd_idx_vec = (
            xp.asarray(ops.q_jkd_idx_vec, dtype=xp.int32) if self.has_aniso_pores else None
        )
        self.q_pore_R = xp.asarray(ops.q_pore_R, dtype=dtype) if self.has_aniso_pores else None
        self.M_p_th_by_grp = (
            xp.asarray(ops.M_p_th_by_grp, dtype=dtype) if ops.M_p_th_by_grp is not None else None
        )

        poro_mask = ops.q_s_node >= 0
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
        self._jkd_w_tab = xp.asarray(w_tab, dtype=dtype)
        self._jkd_th_tab = xp.asarray(th_tab, dtype=dtype)

        self.imp_idx_a = xp.asarray(ops.imp_idx_a, dtype=xp.int64)
        self.imp_idx_b = xp.asarray(ops.imp_idx_b, dtype=xp.int64)
        self.imp_w_kappa = xp.asarray(ops.imp_w_kappa, dtype=dtype)

    def _scatter_add(self, out: Any, idx: Any, vals: Any) -> None:
        self.xp.add.at(out, idx, vals)

    def compute_stability_bounds(self) -> tuple[float, float]:
        """Compute exact ``(omega_max, gamma_D)`` via power iteration on sparse operators."""
        xp = self.xp
        dim = self.dim
        N_u = self.model.n_solid_all_dofs
        N_p = self.model.n_fluid_all_dofs

        M_hat = self.M_u_lump.copy()
        inv_m = 1.0 / self.q_m if self.n_q_pts > 0 else xp.empty(0, dtype=self.dtype)
        if N_u > 0 and len(self._poro_pt_idx) > 0:
            sub = (self.q_vol * (self.q_rho_f * self.q_rho_f) * inv_m)[self._poro_pt_idx]
            for d in range(dim):
                self._scatter_add(M_hat, self._poro_s_node * dim + d, -sub)
        inv_M_hat = xp.where(M_hat > 0.0, 1.0 / M_hat, 0.0) * self.free_s
        inv_M_p = xp.where(self.M_p_lump > 0.0, 1.0 / self.M_p_lump, 0.0) * self.free_p

        rng = np.random.default_rng(20260401)
        u = xp.asarray(rng.standard_normal(N_u), dtype=self.dtype) * self.free_s
        p = xp.asarray(rng.standard_normal(N_p), dtype=self.dtype) * self.free_p

        def _norm_E(uv: Any, pv: Any) -> float:
            return math.sqrt(
                max(float(xp.sum(M_hat * uv * uv)) + float(xp.sum(self.M_p_lump * pv * pv)), 1e-300)
            )

        nrm = _norm_E(u, p)
        u, p = u / nrm, p / nrm

        w_rf_invm = (
            (self.q_vol * self.q_rho_f * inv_m)[self._poro_pt_idx]
            if len(self._poro_pt_idx) > 0
            else None
        )
        rf_invm = (self.q_rho_f * inv_m)[self._poro_pt_idx] if len(self._poro_pt_idx) > 0 else None

        lam_max = 0.0
        for _ in range(35):
            rhs_u = (-self.K_u @ u + self.B_tot @ p) if N_u > 0 else xp.zeros(0, dtype=self.dtype)
            gp = [self.G_p[d] @ p for d in range(dim)] if self.n_q_pts > 0 else []
            if N_u > 0 and w_rf_invm is not None:
                for d in range(dim):
                    self._scatter_add(
                        rhs_u, self._poro_s_node * dim + d, w_rf_invm * gp[d][self._poro_pt_idx]
                    )
            au = rhs_u * inv_M_hat
            if N_p > 0:
                rp = -self.B_tot_T @ au
                for d in range(dim):
                    aq_d = -gp[d] * inv_m
                    if rf_invm is not None:
                        aq_d[self._poro_pt_idx] -= rf_invm * au[self._poro_s_node * dim + d]
                    rp = rp + self.G_p_T[d] @ (self.q_vol * aq_d)
                ap = rp * inv_M_p
            else:
                ap = xp.zeros(0, dtype=self.dtype)

            lu, lp = -au, -ap
            rq = float(xp.sum(M_hat * u * lu)) + float(xp.sum(self.M_p_lump * p * lp))
            lam_max = max(lam_max, rq)
            nrm = _norm_E(lu, lp)
            if nrm <= 1e-300:
                break
            u, p = lu / nrm, lp / nrm

        omega_max = math.sqrt(max(lam_max, 0.0)) * 1.02

        gamma_D = 0.0
        if N_u > 0 and self.has_visc:
            vv = xp.asarray(rng.standard_normal(N_u), dtype=self.dtype) * self.free_s
            vn = math.sqrt(max(float(xp.sum(M_hat * vv * vv)), 1e-300))
            vv = vv / vn
            for _ in range(25):
                lv = (self.D_u_visc @ vv) * inv_M_hat
                gamma_D = max(gamma_D, float(xp.sum(M_hat * vv * lv)))
                vn = math.sqrt(max(float(xp.sum(M_hat * lv * lv)), 1e-300))
                if vn <= 1e-300:
                    break
                vv = lv / vn
            gamma_D *= 1.02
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
                w_p = self._jkd_w_tab[self.q_jkd_idx_vec]  # (N_q, dim, L)
                th_p = self._jkd_th_tab[self.q_jkd_idx_vec]  # (N_q, dim, L)
                c_k = 1.0 / (1.0 + half_dt * th_p)
                b_ac = self.q_b_vec[:, :, None] * w_p * c_k
                b_eff_loc = self.q_b_vec + xp.sum(b_ac, axis=-1)
                zeta_a = 2.0 * c_k - 1.0
                zeta_b = 1.0 - c_k
                zeta = xp.zeros((self.n_q_pts, dim, self.max_poles), dtype=self.dtype)
            else:
                b_eff_loc = self.q_b_vec
                zeta = None
                b_ac = zeta_a = zeta_b = None
            d_q_loc = b_eff_loc + self.q_alpha_sp[:, None] * self.q_m_vec
            inv_m_eff_loc = 1.0 / (self.q_m_vec + half_dt * d_q_loc)  # (N_q, dim)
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
                w_p = self._jkd_w_tab[self.q_jkd_idx]  # (N_q, L)
                th_p = self._jkd_th_tab[self.q_jkd_idx]  # (N_q, L)
                c_k = 1.0 / (1.0 + half_dt * th_p)
                b_ac = self.q_b[:, None] * w_p * c_k  # (N_q, L)
                b_eff = self.q_b + xp.sum(b_ac, axis=-1)
                zeta_a = 2.0 * c_k - 1.0
                zeta_b = 1.0 - c_k
                zeta = xp.zeros((self.n_q_pts, dim, self.max_poles), dtype=self.dtype)
            else:
                b_eff = self.q_b
                zeta = None
                b_ac = zeta_a = zeta_b = None

            d_q = b_eff + self.q_alpha_sp * self.q_m
            m_eff = self.q_m + half_dt * d_q
            inv_m_eff = 1.0 / m_eff if self.n_q_pts > 0 else xp.empty(0, dtype=self.dtype)
            dt_inv_meff = dt_f * inv_m_eff

            M_hat_eff = self.M_u_lump + half_dt * self.M_u_sp
            if N_u > 0 and len(self._poro_pt_idx) > 0:
                sub = (self.q_vol * (self.q_rho_f * self.q_rho_f) * inv_m_eff)[self._poro_pt_idx]
                for d in range(dim):
                    self._scatter_add(M_hat_eff, self._poro_s_node * dim + d, -sub)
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
        p_decay = (
            xp.where(p_den > 0.0, (self.M_p_lump - half_dt * dp_eff) / p_den, 0.0) * self.free_p
        )
        p_scale = xp.where(p_den > 0.0, dt_f / p_den, 0.0) * self.free_p

        has_imp = len(self.imp_idx_a) > 0
        if has_imp:
            ia, ib, wk = self.imp_idx_a, self.imp_idx_b, self.imp_w_kappa
            imp_aaa = self.M_p_lump[ia] + half_dt * (dp_eff[ia] + wk)
            imp_abb = self.M_p_lump[ib] + half_dt * (dp_eff[ib] + wk)
            imp_aab = -half_dt * wk
            imp_inv_det = 1.0 / (imp_aaa * imp_abb - imp_aab * imp_aab)
        else:
            ia = ib = wk = imp_aaa = imp_abb = imp_aab = imp_inv_det = None

        F_u = (
            xp.asarray(self.model.F_u_vec, dtype=self.dtype)
            if self.model.F_u_vec is not None
            else None
        )
        F_p = (
            xp.asarray(self.model.F_p_vec, dtype=self.dtype)
            if self.model.F_p_vec is not None
            else None
        )
        pdir_idx = (
            xp.asarray(self.model.pres_dir_idx, dtype=xp.int64)
            if self.model.pres_dir_idx is not None and len(self.model.pres_dir_idx) > 0
            else None
        )
        pdir_vals = (
            xp.asarray(self.model.pres_dir_vals, dtype=self.dtype)
            if pdir_idx is not None and self.model.pres_dir_vals is not None
            else None
        )

        w_rf_poro = (
            (self.q_vol * self.q_rho_f)[self._poro_pt_idx] if len(self._poro_pt_idx) > 0 else None
        )
        rf_invm_poro = (
            (self.q_rho_f * inv_m_eff)[self._poro_pt_idx]
            if (not aniso_p and len(self._poro_pt_idx) > 0)
            else None
        )

        u = xp.zeros(N_u, dtype=self.dtype)
        v = xp.zeros(N_u, dtype=self.dtype)
        p = xp.zeros(N_p, dtype=self.dtype)
        q = xp.zeros((self.n_q_pts, dim), dtype=self.dtype)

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
                        self._scatter_add(
                            rhs_v,
                            self._poro_s_node * dim + d,
                            -w_rf_poro * dq_star[self._poro_pt_idx, d],
                        )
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
                        dq_loc[self._poro_pt_idx] -= rf_invm_loc_u * dv_loc
                    q_next_loc = q_loc + dq_loc
                    q_next = xp.sum(self.q_pore_R * q_next_loc[:, None, :], axis=-1)
                    if (
                        update_zeta
                        and zeta_st is not None
                        and zeta_a is not None
                        and zeta_b is not None
                    ):
                        zeta_next = zeta_a * zeta_st + zeta_b * (q_next_loc + q_loc)[:, :, None]
                    else:
                        zeta_next = zeta_st
                else:
                    dq = dq_star
                    if dv is not None and rf_invm_poro is not None:
                        for d in range(dim):
                            dq[self._poro_pt_idx, d] -= (
                                rf_invm_poro * dv[self._poro_s_node * dim + d]
                            )
                    q_next = q_st + dq
                    if (
                        update_zeta
                        and zeta_st is not None
                        and zeta_a is not None
                        and zeta_b is not None
                    ):
                        zeta_next = (
                            zeta_a[:, None, :] * zeta_st
                            + zeta_b[:, None, :] * (q_next + q_st)[:, :, None]
                        )
                    else:
                        zeta_next = zeta_st
            else:
                q_next = q_st
                zeta_next = zeta_st
            return v_next, q_next, zeta_next

        if pdir_idx is not None and pdir_vals is not None and s_pdir is not None:
            p[pdir_idx] = pdir_vals * float(s_pdir[0])
        self._record_sample(0, u, v, v, p, q, q, histories)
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
                    self._record_sample(sample_idx, u, v_prev, v, p, q_prev, q, histories)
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
                if has_imp and ia is not None and ib is not None and wk is not None:
                    pa0, pb0 = p_old[ia], p_old[ib]
                    diff0 = pa0 - pb0
                    ra = (
                        (self.M_p_lump[ia] - half_dt * dp_eff[ia]) * pa0
                        + dt_f * rp[ia]
                        - half_dt * wk * diff0
                    )
                    rb = (
                        (self.M_p_lump[ib] - half_dt * dp_eff[ib]) * pb0
                        + dt_f * rp[ib]
                        + half_dt * wk * diff0
                    )
                    p[ia] = ((imp_abb * ra - imp_aab * rb) * imp_inv_det) * self.free_p[ia]
                    p[ib] = ((imp_aaa * rb - imp_aab * ra) * imp_inv_det) * self.free_p[ib]
                if pdir_idx is not None and pdir_vals is not None and s_pdir is not None:
                    p[pdir_idx] = pdir_vals * float(s_pdir[step + 1])
                if th_state.active:
                    th_state.update(p_old, p)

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
                self._record_sample(sample_idx, u, v_prev, v_end, p, q_prev, q_end, histories)
            if need_final_vtk:
                self._write_vtk(vtk_writer, n_steps, n_steps * dt_f, u, 0.5 * (v_prev + v_end), p)

        if self.is_gpu:
            import cupy as cp

            cp.cuda.Stream.null.synchronize()
        return pytime.perf_counter() - t0

    def _to_host(self, arr: Any) -> np.ndarray:
        if self.is_gpu:
            return np.asarray(arr.get(), dtype=np.float64)
        return np.asarray(arr, dtype=np.float64)

    def _record_sample(
        self,
        idx: int,
        u: Any,
        v_prev: Any,
        v_curr: Any,
        p: Any,
        q_prev: Any,
        q_curr: Any,
        histories: list[np.ndarray],
    ) -> None:
        obs = self.model.observable
        dim = self.dim
        if obs == "displacement":
            assert self.model.S_u is not None
            vals = (self.model.S_u @ self._to_host(u)).reshape(-1, dim)
            for d in range(dim):
                histories[d][idx, :] = vals[:, d]
        elif obs == "velocity":
            assert self.model.S_u is not None
            v_int = 0.5 * (self._to_host(v_prev) + self._to_host(v_curr))
            vals = (self.model.S_u @ v_int).reshape(-1, dim)
            for d in range(dim):
                histories[d][idx, :] = vals[:, d]
        elif obs == "pressure":
            assert self.model.S_p is not None
            histories[0][idx, :] = self.model.S_p @ self._to_host(p)
        elif obs == "darcy_velocity":
            assert self.model.S_q_pts is not None
            q_int = 0.5 * (self._to_host(q_prev) + self._to_host(q_curr))
            for d in range(dim):
                histories[d][idx, :] = self.model.S_q_pts @ q_int[:, d]
        elif obs == "particle_velocity":
            assert self.model.S_q_pts is not None
            q_int = 0.5 * (self._to_host(q_prev) + self._to_host(q_curr))
            q_s = np.column_stack([self.model.S_q_pts @ q_int[:, d] for d in range(dim)])
            if self.model.sensor_is_poro is not None and np.any(self.model.sensor_is_poro):
                assert self.model.S_u is not None and self.model.sensor_phi is not None
                v_int = 0.5 * (self._to_host(v_prev) + self._to_host(v_curr))
                v_s = (self.model.S_u @ v_int).reshape(-1, dim)
                mask = self.model.sensor_is_poro[:, None]
                phi = self.model.sensor_phi[:, None]
                out = np.where(mask, v_s + q_s / phi, q_s)
                for d in range(dim):
                    histories[d][idx, :] = out[:, d]
            else:
                for d in range(dim):
                    histories[d][idx, :] = q_s[:, d]

    def _write_vtk(self, vtk_writer: Any, step: int, t_val: float, u: Any, v: Any, p: Any) -> None:
        u_h = self._to_host(u)
        v_h = self._to_host(v)
        p_h = self._to_host(p)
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

    prec = str(cfg.get("precision", "double")).strip().lower()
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

    req_engine = str(engine or cfg.get("engine", "auto")).strip().lower().replace("-", "_")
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

        cfl = float(cfg.get("CFL") or 0.8)
        requested_dt = float(cfg["dt"]) if cfg.get("dt") is not None else cfl * dt_limit
        if requested_dt > dt_limit * (1.0 + 1e-12):
            raise StabilityBoundError(
                f"Requested dt={requested_dt:g} exceeds poroelastic explicit stability limit {dt_limit:g}"
            )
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
        "n_steps": n_steps,
        "sample_stride": stride,
        "jkd_pole_groups": len(model.jkd_groups),
        "poroelastic": True,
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
