"""Pure-NumPy/SciPy vectorized sparse operator assembly on structured Q1/Q2 grids.

Constructs the exact finite element mass, stiffness, damping, interface
coupling, Dirichlet-lifting, and point-sensor CSR matrices directly from
:class:`wavesimfem.matrix_free.StructuredWaveModel` in pure NumPy and SciPy.

Exploits the separable tensor-product structure of layered structured grids:
all 2D slab operators are assembled as exact Kronecker products of tiny 1D
banded CSR operators using precomputed index maps and 2x2 BSR interleaving
(zero Python element loops; ~50-70 ms on 150k Q2 DOFs).

Algebraic conventions
---------------------
* Solid displacement DOFs (``n_solid_dofs = 2 * Ny_s * Nx``) are interleaved
  per structured node ``nid = j * Nx + i``: ``u1`` at ``2 * nid`` and ``u2`` at
  ``2 * nid + 1``.
* Active fluid nodes (``n_fluid_all_dofs = Ny_f * Nx``) use row-major indexing
  ``gid = j * Nx + i``. Free pressure DOFs (``n_fluid_dofs``) are selected in
  ascending order by ``free_p_idx = flatnonzero(model.free_p_mask)``.
* The semi-discrete coupled equations match the variational weak forms to
  machine precision (``< 1e-13`` relative Frobenius norm):

  .. math::
      M_s \\ddot{u} + D_s \\dot{u} + K_s u + C p = f_s(t), \\\\
      M_p \\ddot{p} + D_p \\dot{p} + K_p p - C^T \\ddot{u} = f_p(t).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

from wavesimfem.matrix_free.model import StructuredWaveModel, _eval_lagrange_1d, _ref_1d_basis
from wavesimfem.numerics import RK4_STABILITY_RADIUS, csr_row_abs_sums, operator_bound

__all__ = [
    "SparseWaveOperators",
    "assemble_sparse_operators",
    "coupled_bounds_from_sparse",
    "coupled_lanczos_bounds_from_sparse",
    "node_coordinates",
    "operator_bound",
]


@dataclass
class SparseWaveOperators:
    """Assembled SciPy CSR operators, forcing vectors, and sensor matrices."""

    model: StructuredWaveModel

    # Solid operators (n_solid_dofs x n_solid_dofs)
    M_s: sp.csr_matrix
    M_s_lump: np.ndarray  # (n_solid_dofs,)
    K_s: sp.csr_matrix
    D_s: sp.csr_matrix

    # Free-DOF fluid operators (n_fluid_dofs x n_fluid_dofs)
    M_p: sp.csr_matrix
    M_p_lump: np.ndarray  # (n_fluid_dofs,) pre-elimination GLL mass on free nodes
    K_p: sp.csr_matrix
    D_p: sp.csr_matrix

    # Full-grid active fluid operators (n_fluid_all_dofs x n_fluid_all_dofs) for energy & lifting
    M_p_full: sp.csr_matrix
    K_p_full: sp.csr_matrix
    D_p_full: sp.csr_matrix
    free_p_idx: np.ndarray  # (n_fluid_dofs,) int64 indices into full fluid grid

    # Fluid-solid interface coupling: (n_solid_dofs, n_fluid_dofs) and full-fluid version
    C: sp.csr_matrix
    C_full: sp.csr_matrix

    # Physical unit-amplitude spatial forcing vectors (None if identically zero)
    # Time multipliers: (c0, c1, c2) = (amp*g, -amp*g'', -amp*g') for acoustic sources,
    # or (traction_max*s, 0, 0) for traction loads.
    F_s_vec: np.ndarray | None  # (n_solid_dofs,) multiplied by c0
    F_p0_vec: np.ndarray | None  # (n_fluid_dofs,) multiplied by c0
    F_p_ddp_vec: np.ndarray | None  # (n_fluid_dofs,) consistent-mass lift M_{p,fD} p_D (mult by c1)
    F_p_dp_vec: np.ndarray | None  # (n_fluid_dofs,) damping lift D_{p,fD} p_D (mult by c2)
    pres_vec: np.ndarray | None  # (n_fluid_all_dofs,) physical unit-amplitude p_D

    # Exact sparse sensor evaluation operators (None when not on that field's side)
    S_disp: sp.csr_matrix | None  # (2*n_sensors, n_solid_dofs)
    S_vel: sp.csr_matrix | None  # (2*n_sensors, n_solid_dofs)
    S_pres: sp.csr_matrix | None  # (n_sensors, n_fluid_dofs)
    S_pvel_x: sp.csr_matrix | None  # (n_sensors, n_fluid_dofs)
    S_pvel_y: sp.csr_matrix | None  # (n_sensors, n_fluid_dofs)

    # Prescribed-pressure sensor offsets (unit amplitude)
    sens_pres_val: np.ndarray | None  # (n_sensors,)
    sens_pres_grad_x: np.ndarray | None  # (n_sensors,)
    sens_pres_grad_y: np.ndarray | None  # (n_sensors,)

    # Physical structured coordinates
    x_coords: np.ndarray  # (Nx,)
    y_solid: np.ndarray  # (Ny_s,)
    y_fluid: np.ndarray  # (Ny_f,)

    @property
    def n_solid_dofs(self) -> int:
        return self.model.n_solid_dofs

    @property
    def n_fluid_dofs(self) -> int:
        return self.model.n_fluid_dofs

    @property
    def ndofs_global(self) -> int:
        return self.model.ndofs_global


def node_coordinates(model: StructuredWaveModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return 1D structured coordinates ``(x_coords, y_solid, y_fluid)``."""
    x_coords = np.linspace(0.0, float(model.layout.plate_length), model.Nx, dtype=np.float64)
    y_solid = np.empty(model.Ny_s, dtype=np.float64)
    y_fluid = np.empty(model.Ny_f, dtype=np.float64)
    for rs in model.regions:
        n_rows = rs.node_row_end - rs.node_row_start + 1
        vals = np.linspace(rs.y_bot, rs.y_top, n_rows, dtype=np.float64)
        if rs.is_fluid:
            y_fluid[rs.node_row_start : rs.node_row_end + 1] = vals
        else:
            y_solid[rs.node_row_start : rs.node_row_end + 1] = vals
    return x_coords, y_solid, y_fluid


# ---------------------------------------------------------------------------
# Fast 1D Banded Pattern + Separable 2D Kronecker CSR / 2x2 BSR Builders
# ---------------------------------------------------------------------------
def _build_1d_pattern(
    n_nodes: int, bases: np.ndarray, p1: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build sorted 1D CSR pattern ``(indptr, indices, coo_to_slot)`` for a cell subset."""
    n_c = len(bases)
    if n_c == 0 or n_nodes == 0:
        return (
            np.zeros(n_nodes + 1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
        )
    a = np.arange(p1, dtype=np.int32)
    nodes = bases[:, None] + a[None, :]  # (n_c, p1)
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


def _asm_1d_data(slots: np.ndarray, nnz: int, mats: np.ndarray, n_cells: int) -> np.ndarray:
    """Accumulate cell ``(n_cells, p1, p1)`` or broadcast ``(p1, p1)`` into 1D CSR data."""
    if nnz == 0 or n_cells == 0:
        return np.zeros(nnz, dtype=np.float64)
    if mats.ndim == 2:
        p1 = mats.shape[0]
        vals = np.broadcast_to(mats[None, :, :], (n_cells, p1, p1)).ravel()
    else:
        vals = np.ascontiguousarray(mats, dtype=np.float64).ravel()
    return np.bincount(slots, weights=vals, minlength=nnz)


def _build_kron_maps(
    indptr_y: np.ndarray,
    indices_y: np.ndarray,
    indptr_x: np.ndarray,
    indices_x: np.ndarray,
    Nx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 2D CSR ``(indptr, indices, iy_map, ix_map)`` of ``kron(pat_y, pat_x)``."""
    ry = np.diff(indptr_y)
    rx = np.diff(indptr_x)
    n_y = len(ry)
    counts = (ry[:, None] * rx[None, :]).ravel()
    indptr_2d = np.empty(n_y * Nx + 1, dtype=np.int32)
    indptr_2d[0] = 0
    np.cumsum(counts, out=indptr_2d[1:])
    nnz_2d = int(indptr_2d[-1])
    if nnz_2d == 0:
        empty = np.empty(0, dtype=np.int32)
        return indptr_2d, empty, empty.copy(), empty.copy()

    x_nnz = len(indices_x)
    templates: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for r_val in np.unique(ry):
        r = int(r_val)
        if r == 0:
            continue
        rx_rep = np.repeat(rx, r)
        p_local = np.repeat(np.tile(np.arange(r, dtype=np.int32), Nx), rx_rep)
        starts = np.repeat(indptr_x[:-1], r)
        block_starts = np.empty(len(rx_rep), dtype=np.int32)
        block_starts[0] = 0
        if len(rx_rep) > 1:
            np.cumsum(rx_rep[:-1], out=block_starts[1:])
        q_idx = np.arange(r * x_nnz, dtype=np.int32) - np.repeat(block_starts - starts, rx_rep)
        templates[r] = (p_local, q_idx, indices_x[q_idx])

    indices_2d = np.empty(nnz_2d, dtype=np.int32)
    iy_map = np.empty(nnz_2d, dtype=np.int32)
    ix_map = np.empty(nnz_2d, dtype=np.int32)
    pos = 0
    for i in range(n_y):
        r = int(ry[i])
        if r == 0:
            continue
        py0 = int(indptr_y[i])
        p_local, q_idx, x_col = templates[r]
        n_seg = len(q_idx)
        sl = slice(pos, pos + n_seg)
        iy_seg = py0 + p_local
        iy_map[sl] = iy_seg
        ix_map[sl] = q_idx
        indices_2d[sl] = indices_y[iy_seg] * np.int32(Nx) + x_col
        pos += n_seg

    return indptr_2d, indices_2d, iy_map, ix_map


def _diag_kron_eye2(
    data: np.ndarray, indices: np.ndarray, indptr: np.ndarray, n_nodes: int
) -> sp.csr_matrix:
    """Construct ``csr(data, indices, indptr) kron I_2`` directly in CSR without COO overhead."""
    nnz = len(data)
    if nnz == 0 or n_nodes == 0:
        return sp.csr_matrix((2 * n_nodes, 2 * n_nodes), dtype=np.float64)
    rc = np.diff(indptr)
    m_ip = np.empty(2 * n_nodes + 1, dtype=np.int32)
    m_ip[0] = 0
    m_ip[1::2] = rc
    m_ip[2::2] = rc
    np.cumsum(m_ip[1:], out=m_ip[1:])
    rc2 = np.repeat(rc, 2)
    starts = np.repeat(indptr[:-1], 2)
    src = np.arange(2 * nnz, dtype=np.int32) - np.repeat(m_ip[:-1] - starts, rc2)
    parity = np.repeat(np.tile(np.array([0, 1], dtype=np.int32), n_nodes), rc2)
    m_idx = (indices[src] << np.int32(1)) | parity
    m_dat = data[src]
    return sp.csr_matrix((m_dat, m_idx, m_ip), shape=(2 * n_nodes, 2 * n_nodes), copy=False)


def _eval_solid_2x2_bsr(
    ip_2d: np.ndarray,
    idx_2d: np.ndarray,
    iy_m: np.ndarray,
    ix_m: np.ndarray,
    n_nodes: int,
    *,
    mx_d: np.ndarray,
    kx_d: np.ndarray,
    gx_d: np.ndarray,
    gxt_d: np.ndarray,
    my_d11: np.ndarray,
    my_d66: np.ndarray,
    ky_d66: np.ndarray,
    ky_d22: np.ndarray,
    gy_d12: np.ndarray,
    gyt_d12: np.ndarray,
    gy_d66: np.ndarray,
    gyt_d66: np.ndarray,
    my_d16: np.ndarray | None = None,
    ky_d26: np.ndarray | None = None,
    gy_d16: np.ndarray | None = None,
    gyt_d16: np.ndarray | None = None,
    gy_d26: np.ndarray | None = None,
    gyt_d26: np.ndarray | None = None,
    my_mass_extra: np.ndarray | None = None,
) -> sp.csr_matrix:
    """Evaluate interleaved 2x2 solid BSR->CSR via a single BLAS DGEMM on 1D factors."""
    nnz_2d = len(idx_2d)
    if nnz_2d == 0:
        return sp.csr_matrix((2 * n_nodes, 2 * n_nodes), dtype=np.float64)

    nnz_y = len(my_d11)
    # X_t: (nnz_x, 4) with columns [kx, mx, gx, gxt]
    X_t = np.column_stack([kx_d, mx_d, gx_d, gxt_d])
    # Y_t: (4, nnz_y, 4) so X_t @ Y_t.reshape(4, nnz_y * 4) -> (nnz_x, nnz_y, 4) directly!
    Y_t = np.zeros((4, nnz_y, 4), dtype=np.float64)
    # Component 0 -> b11, 1 -> b12, 2 -> b21, 3 -> b22
    Y_t[0, :, 0] = my_d11
    Y_t[1, :, 0] = ky_d66
    Y_t[2, :, 1] = gyt_d66
    Y_t[3, :, 1] = gy_d12
    Y_t[2, :, 2] = gyt_d12
    Y_t[3, :, 2] = gy_d66
    Y_t[0, :, 3] = my_d66
    Y_t[1, :, 3] = ky_d22

    if my_mass_extra is not None:
        Y_t[1, :, 0] += my_mass_extra
        Y_t[1, :, 3] += my_mass_extra
    if my_d16 is not None:
        assert gy_d16 is not None and gyt_d16 is not None
        Y_t[2, :, 0] += gyt_d16
        Y_t[3, :, 0] += gy_d16
        Y_t[0, :, 1] += my_d16
        Y_t[0, :, 2] += my_d16
    if ky_d26 is not None:
        assert gy_d26 is not None and gyt_d26 is not None
        Y_t[1, :, 1] += ky_d26
        Y_t[1, :, 2] += ky_d26
        Y_t[2, :, 3] += gyt_d26
        Y_t[3, :, 3] += gy_d26

    # Single BLAS DGEMM -> contiguous (nnz_x * nnz_y, 4) blocks, zero transpose!
    W = (X_t @ Y_t.reshape(4, nnz_y * 4)).reshape(-1, 4)
    flat_idx = ix_m.astype(np.int64) * np.int64(nnz_y) + iy_m.astype(np.int64)
    blocks = W[flat_idx].reshape(nnz_2d, 2, 2)
    out = sp.bsr_matrix((blocks, idx_2d, ip_2d), shape=(2 * n_nodes, 2 * n_nodes)).tocsr()
    out.eliminate_zeros()
    return out


def _assemble_solid_operators(
    model: StructuredWaveModel,
    ip_x: np.ndarray,
    idx_x: np.ndarray,
    mx_d: np.ndarray,
    kx_d: np.ndarray,
    gx_d: np.ndarray,
    gxt_d: np.ndarray,
) -> tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
    """Assemble ``(M_s, K_s, D_s)`` via separable 1D Kronecker maps + 2x2 BSR."""
    n_dofs = model.n_solid_dofs
    if n_dofs == 0:
        empty = sp.csr_matrix((0, 0), dtype=np.float64)
        return empty, empty.copy(), empty.copy()

    deg = model.degree
    p1 = deg + 1
    Nx, hx = model.Nx, model.hx
    Ny_s = model.Ny_s
    n_nodes = Ny_s * Nx
    ny_c = model.ny_s_cells
    _, _, m1, k1, g1 = _ref_1d_basis(deg)
    g1t = g1.T

    yb = model.s_cell_node_base
    hy = model.s_cell_hy
    rho = model.s_cell_rho
    D = model.s_cell_D

    ip_y, idx_y, sl_y = _build_1d_pattern(Ny_s, yb, p1)
    nnz_y = len(idx_y)
    ip_2d, idx_2d, iy_m, ix_m = _build_kron_maps(ip_y, idx_y, ip_x, idx_x, Nx)

    # --- Mass M_s ---
    my_rho_d = _asm_1d_data(sl_y, nnz_y, (rho * hy)[:, None, None] * m1[None], ny_c)
    M_s = _diag_kron_eye2(my_rho_d[iy_m] * mx_d[ix_m], idx_2d, ip_2d, n_nodes)

    # --- Stiffness K_s ---
    def _build_y_elastic(
        slots: np.ndarray,
        nnz: int,
        hy_c: np.ndarray,
        D_c: np.ndarray,
        my_mats: np.ndarray,
        ky_mats: np.ndarray,
        gy_mats: np.ndarray,
    ) -> dict[str, np.ndarray | None]:
        nc = len(hy_c)
        gyt_mats = np.swapaxes(gy_mats, -1, -2)
        has_16 = bool(np.any(D_c[:, 2] != 0.0))
        has_26 = bool(np.any(D_c[:, 4] != 0.0))
        return {
            "my_d11": _asm_1d_data(slots, nnz, (D_c[:, 0] * hy_c)[:, None, None] * my_mats, nc),
            "my_d66": _asm_1d_data(slots, nnz, (D_c[:, 5] * hy_c)[:, None, None] * my_mats, nc),
            "ky_d66": _asm_1d_data(slots, nnz, (D_c[:, 5] / hy_c)[:, None, None] * ky_mats, nc),
            "ky_d22": _asm_1d_data(slots, nnz, (D_c[:, 3] / hy_c)[:, None, None] * ky_mats, nc),
            "gy_d12": _asm_1d_data(slots, nnz, D_c[:, 1, None, None] * gy_mats, nc),
            "gyt_d12": _asm_1d_data(slots, nnz, D_c[:, 1, None, None] * gyt_mats, nc),
            "gy_d66": _asm_1d_data(slots, nnz, D_c[:, 5, None, None] * gy_mats, nc),
            "gyt_d66": _asm_1d_data(slots, nnz, D_c[:, 5, None, None] * gyt_mats, nc),
            "my_d16": (
                _asm_1d_data(slots, nnz, (D_c[:, 2] * hy_c)[:, None, None] * my_mats, nc)
                if has_16
                else None
            ),
            "ky_d26": (
                _asm_1d_data(slots, nnz, (D_c[:, 4] / hy_c)[:, None, None] * ky_mats, nc)
                if has_26
                else None
            ),
            "gy_d16": (
                _asm_1d_data(slots, nnz, D_c[:, 2, None, None] * gy_mats, nc) if has_16 else None
            ),
            "gyt_d16": (
                _asm_1d_data(slots, nnz, D_c[:, 2, None, None] * gyt_mats, nc) if has_16 else None
            ),
            "gy_d26": (
                _asm_1d_data(slots, nnz, D_c[:, 4, None, None] * gy_mats, nc) if has_26 else None
            ),
            "gyt_d26": (
                _asm_1d_data(slots, nnz, D_c[:, 4, None, None] * gyt_mats, nc) if has_26 else None
            ),
        }

    k_y = _build_y_elastic(sl_y, nnz_y, hy, D, m1[None], k1[None], g1[None])
    K_s = _eval_solid_2x2_bsr(
        ip_2d, idx_2d, iy_m, ix_m, n_nodes, mx_d=mx_d, kx_d=kx_d, gx_d=gx_d, gxt_d=gxt_d, **k_y
    )

    # --- Damping D_s (viscoelastic + vertical y-sponge + lateral x-sponge) ---
    if not model.solid_has_damping:
        return M_s, K_s, sp.csr_matrix((n_dofs, n_dofs), dtype=np.float64)

    alpha, beta = model.alpha_sp, model.beta_sp
    d_parts: list[sp.csr_matrix] = []

    # Part A: Viscoelastic rows + vertical y-sponge rows (both share full unweighted x pattern!)
    visco_mask = model.s_cell_has_visco != 0
    gy_mask = (model.s_cell_has_gy != 0) & (alpha != 0.0 or beta != 0.0)
    fullx_cells = np.flatnonzero(visco_mask | gy_mask)
    if len(fullx_cells) > 0:
        ip_yv, idx_yv, sl_yv = _build_1d_pattern(Ny_s, yb[fullx_cells], p1)
        nnz_yv = len(idx_yv)
        ip_2dv, idx_2dv, iy_mv, ix_mv = _build_kron_maps(ip_yv, idx_yv, ip_x, idx_x, Nx)

        # Accumulate combined y-arrays across viscoelastic and y-sponge cells
        hy_sub = hy[fullx_cells]
        rho_sub = rho[fullx_cells]
        D_sub = D[fullx_cells]
        Dv_sub = model.s_cell_Dv[fullx_cells]
        is_v = visco_mask[fullx_cells]
        is_gy = gy_mask[fullx_cells]
        nc_sub = len(fullx_cells)

        def _accum_y(arr_v: np.ndarray | None, arr_gy: np.ndarray | None) -> np.ndarray:
            tot = np.zeros((nc_sub, p1, p1), dtype=np.float64)
            if arr_v is not None:
                tot[is_v] += arr_v
            if arr_gy is not None:
                tot[is_gy] += arr_gy
            return _asm_1d_data(sl_yv, nnz_yv, tot, nc_sub)

        any_v = bool(np.any(is_v))
        any_gy = bool(np.any(is_gy))
        sm_y = model.s_sy_m[fullx_cells[is_gy]] if any_gy else None
        sk_y = model.s_sy_k[fullx_cells[is_gy]] if any_gy else None
        sg_y = model.s_sy_g[fullx_cells[is_gy]] if any_gy else None
        sgt_y = np.swapaxes(sg_y, -1, -2) if sg_y is not None else None

        dv_v = Dv_sub[is_v] if any_v else None
        hy_v = hy_sub[is_v] if any_v else None
        d_g = (beta * D_sub[is_gy]) if (any_gy and beta != 0.0) else None
        hy_g = hy_sub[is_gy] if any_gy else None

        has_16 = bool(
            (dv_v is not None and np.any(dv_v[:, 2] != 0.0))
            or (d_g is not None and np.any(d_g[:, 2] != 0.0))
        )
        has_26 = bool(
            (dv_v is not None and np.any(dv_v[:, 4] != 0.0))
            or (d_g is not None and np.any(d_g[:, 4] != 0.0))
        )
        my_mass_extra = (
            _accum_y(
                None,
                (alpha * rho_sub[is_gy] * hy_g)[:, None, None] * sm_y
                if (any_gy and alpha != 0.0 and sm_y is not None and hy_g is not None)
                else None,
            )
            if (any_gy and alpha != 0.0)
            else None
        )

        def _comp(idx_c: int, kind: str) -> np.ndarray:
            v_part = None
            if dv_v is not None and hy_v is not None:
                if kind == "my":
                    v_part = (dv_v[:, idx_c] * hy_v)[:, None, None] * m1[None]
                elif kind == "ky":
                    v_part = (dv_v[:, idx_c] / hy_v)[:, None, None] * k1[None]
                elif kind == "gy":
                    v_part = dv_v[:, idx_c, None, None] * g1[None]
                else:
                    v_part = dv_v[:, idx_c, None, None] * g1t[None]
            g_part = None
            if d_g is not None and hy_g is not None:
                if kind == "my":
                    assert sm_y is not None
                    g_part = (d_g[:, idx_c] * hy_g)[:, None, None] * sm_y
                elif kind == "ky":
                    assert sk_y is not None
                    g_part = (d_g[:, idx_c] / hy_g)[:, None, None] * sk_y
                elif kind == "gy":
                    assert sg_y is not None
                    g_part = d_g[:, idx_c, None, None] * sg_y
                else:
                    assert sgt_y is not None
                    g_part = d_g[:, idx_c, None, None] * sgt_y
            return _accum_y(v_part, g_part)

        d_parts.append(
            _eval_solid_2x2_bsr(
                ip_2dv,
                idx_2dv,
                iy_mv,
                ix_mv,
                n_nodes,
                mx_d=mx_d,
                kx_d=kx_d,
                gx_d=gx_d,
                gxt_d=gxt_d,
                my_d11=_comp(0, "my"),
                my_d66=_comp(5, "my"),
                ky_d66=_comp(5, "ky"),
                ky_d22=_comp(3, "ky"),
                gy_d12=_comp(1, "gy"),
                gyt_d12=_comp(1, "gyt"),
                gy_d66=_comp(5, "gy"),
                gyt_d66=_comp(5, "gyt"),
                my_d16=_comp(2, "my") if has_16 else None,
                ky_d26=_comp(4, "ky") if has_26 else None,
                gy_d16=_comp(2, "gy") if has_16 else None,
                gyt_d16=_comp(2, "gyt") if has_16 else None,
                gy_d26=_comp(4, "gy") if has_26 else None,
                gyt_d26=_comp(4, "gyt") if has_26 else None,
                my_mass_extra=my_mass_extra,
            )
        )

    # Part B: Lateral x-sponge columns (sparse subset of x!)
    gx_cols = np.flatnonzero(model.col_has_gx)
    if len(gx_cols) > 0 and (alpha != 0.0 or beta != 0.0):
        x_gx = gx_cols.astype(np.int32) * np.int32(deg)
        ip_xs, idx_xs, sl_xs = _build_1d_pattern(Nx, x_gx, p1)
        nnz_xs = len(idx_xs)
        n_gx = len(gx_cols)
        smx_d = _asm_1d_data(sl_xs, nnz_xs, hx * model.sx_m[gx_cols], n_gx)
        skx_d = _asm_1d_data(sl_xs, nnz_xs, (1.0 / hx) * model.sx_k[gx_cols], n_gx)
        sgx_d = _asm_1d_data(sl_xs, nnz_xs, model.sx_g[gx_cols], n_gx)
        sgxt_d = _asm_1d_data(sl_xs, nnz_xs, np.swapaxes(model.sx_g[gx_cols], -1, -2), n_gx)
        ip_2ds, idx_2ds, iy_ms, ix_ms = _build_kron_maps(ip_y, idx_y, ip_xs, idx_xs, Nx)

        if beta != 0.0:
            k_y_b = {k: (beta * v if v is not None else None) for k, v in k_y.items()}
            d_parts.append(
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
                    my_mass_extra=(alpha * my_rho_d) if alpha != 0.0 else None,
                    **k_y_b,
                )
            )
        elif alpha != 0.0:
            d_sp = _diag_kron_eye2(
                (alpha * my_rho_d)[iy_ms] * smx_d[ix_ms], idx_2ds, ip_2ds, n_nodes
            )
            d_sp.eliminate_zeros()
            d_parts.append(d_sp)

    if not d_parts:
        D_s = sp.csr_matrix((n_dofs, n_dofs), dtype=np.float64)
    elif len(d_parts) == 1:
        D_s = d_parts[0]
    else:
        D_s = sum(d_parts[1:], d_parts[0]).tocsr()
        D_s.eliminate_zeros()

    return M_s, K_s, D_s


def _assemble_fluid_operators(
    model: StructuredWaveModel,
    ip_x: np.ndarray,
    idx_x: np.ndarray,
    mx_d: np.ndarray,
    kx_d: np.ndarray,
) -> tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
    """Assemble full-grid ``(M_p_full, K_p_full, D_p_full)`` on all active fluid nodes."""
    n_all = model.n_fluid_all_dofs
    if n_all == 0:
        empty = sp.csr_matrix((0, 0), dtype=np.float64)
        return empty, empty.copy(), empty.copy()

    deg = model.degree
    p1 = deg + 1
    nx, Nx, hx = model.nx, model.Nx, model.hx
    Ny_f = model.Ny_f
    ny_c = model.ny_f_cells
    _, _, m1, k1, _ = _ref_1d_basis(deg)

    yb = model.f_cell_node_base
    hy = model.f_cell_hy
    inv_K = model.f_cell_inv_K
    inv_rho = model.f_cell_inv_rho

    ip_y, idx_y, sl_y = _build_1d_pattern(Ny_f, yb, p1)
    nnz_y = len(idx_y)
    ip_2d, idx_2d, iy_m, ix_m = _build_kron_maps(ip_y, idx_y, ip_x, idx_x, Nx)

    my_invK_d = _asm_1d_data(sl_y, nnz_y, (inv_K * hy)[:, None, None] * m1[None], ny_c)
    my_invR_d = _asm_1d_data(sl_y, nnz_y, (inv_rho * hy)[:, None, None] * m1[None], ny_c)
    ky_invR_d = _asm_1d_data(sl_y, nnz_y, (inv_rho / hy)[:, None, None] * k1[None], ny_c)

    mx_e = mx_d[ix_m]
    kx_e = kx_d[ix_m]
    M_p_full = sp.csr_matrix(
        (my_invK_d[iy_m] * mx_e, idx_2d.copy(), ip_2d.copy()), shape=(n_all, n_all)
    )
    K_p_full = sp.csr_matrix(
        (my_invR_d[iy_m] * kx_e + ky_invR_d[iy_m] * mx_e, idx_2d, ip_2d), shape=(n_all, n_all)
    )
    M_p_full.eliminate_zeros()
    K_p_full.eliminate_zeros()

    if not model.fluid_has_damping:
        return M_p_full, K_p_full, sp.csr_matrix((n_all, n_all), dtype=np.float64)

    alpha, beta = model.alpha_sp, model.beta_sp
    d_parts: list[sp.csr_matrix] = []

    # 1. Lateral x-sponge columns
    gx_cols = np.flatnonzero(model.col_has_gx)
    if len(gx_cols) > 0 and (alpha != 0.0 or beta != 0.0):
        x_gx = gx_cols.astype(np.int32) * np.int32(deg)
        ip_xs, idx_xs, sl_xs = _build_1d_pattern(Nx, x_gx, p1)
        nnz_xs = len(idx_xs)
        n_gx = len(gx_cols)
        smx_d = _asm_1d_data(sl_xs, nnz_xs, hx * model.sx_m[gx_cols], n_gx)
        skx_d = _asm_1d_data(sl_xs, nnz_xs, (1.0 / hx) * model.sx_k[gx_cols], n_gx)
        ip_2ds, idx_2ds, iy_ms, ix_ms = _build_kron_maps(ip_y, idx_y, ip_xs, idx_xs, Nx)
        vals = np.zeros(len(idx_2ds), dtype=np.float64)
        if alpha != 0.0:
            vals += (alpha * my_invK_d)[iy_ms] * smx_d[ix_ms]
        if beta != 0.0:
            vals += (beta * my_invR_d)[iy_ms] * skx_d[ix_ms] + (beta * ky_invR_d)[iy_ms] * smx_d[
                ix_ms
            ]
        d_x = sp.csr_matrix((vals, idx_2ds, ip_2ds), shape=(n_all, n_all))
        d_x.eliminate_zeros()
        d_parts.append(d_x)

    # 2. Vertical y-sponge rows
    gy_cells = np.flatnonzero(model.f_cell_has_gy)
    if len(gy_cells) > 0 and (alpha != 0.0 or beta != 0.0):
        ip_ys, idx_ys, sl_ys = _build_1d_pattern(Ny_f, yb[gy_cells], p1)
        nnz_ys = len(idx_ys)
        n_gy = len(gy_cells)
        sm_y = model.f_sy_m[gy_cells]
        sk_y = model.f_sy_k[gy_cells]
        hy_g = hy[gy_cells]
        ip_2dg, idx_2dg, iy_mg, ix_mg = _build_kron_maps(ip_ys, idx_ys, ip_x, idx_x, Nx)
        vals = np.zeros(len(idx_2dg), dtype=np.float64)
        if alpha != 0.0:
            smy_k = _asm_1d_data(
                sl_ys, nnz_ys, (alpha * inv_K[gy_cells] * hy_g)[:, None, None] * sm_y, n_gy
            )
            vals += smy_k[iy_mg] * mx_d[ix_mg]
        if beta != 0.0:
            smy_r = _asm_1d_data(
                sl_ys, nnz_ys, (beta * inv_rho[gy_cells] * hy_g)[:, None, None] * sm_y, n_gy
            )
            sky_r = _asm_1d_data(
                sl_ys, nnz_ys, (beta * inv_rho[gy_cells] / hy_g)[:, None, None] * sk_y, n_gy
            )
            vals += smy_r[iy_mg] * kx_d[ix_mg] + sky_r[iy_mg] * mx_d[ix_mg]
        d_y = sp.csr_matrix((vals, idx_2dg, ip_2dg), shape=(n_all, n_all))
        d_y.eliminate_zeros()
        d_parts.append(d_y)

    # 3. Exterior radiation BCs (1D boundary integrals)
    rad_r: list[np.ndarray] = []
    rad_c: list[np.ndarray] = []
    rad_v: list[np.ndarray] = []
    a_tab = np.arange(p1, dtype=np.int32)
    x_all = np.arange(nx, dtype=np.int32) * np.int32(deg)
    for col_idx, rad_arr in ((0, model.rad_left), (Nx - 1, model.rad_right)):
        active = np.flatnonzero(rad_arr != 0.0)
        if len(active) == 0:
            continue
        nodes_1d = (yb[active, None] + a_tab[None, :]) * np.int32(Nx) + np.int32(col_idx)
        rad_r.append(np.broadcast_to(nodes_1d[:, :, None], (len(active), p1, p1)).ravel())
        rad_c.append(np.broadcast_to(nodes_1d[:, None, :], (len(active), p1, p1)).ravel())
        rad_v.append(((rad_arr[active] * hy[active])[:, None, None] * m1[None, :, :]).ravel())
    for gj in np.flatnonzero(model.rad_horiz != 0.0):
        imp = float(model.rad_horiz[gj])
        nodes_1d = np.int32(gj * Nx) + (x_all[:, None] + a_tab[None, :])
        rad_r.append(np.broadcast_to(nodes_1d[:, :, None], (nx, p1, p1)).ravel())
        rad_c.append(np.broadcast_to(nodes_1d[:, None, :], (nx, p1, p1)).ravel())
        rad_v.append(np.broadcast_to((imp * hx * m1)[None, :, :], (nx, p1, p1)).ravel())
    if rad_r:
        d_rad = sp.coo_matrix(
            (np.concatenate(rad_v), (np.concatenate(rad_r), np.concatenate(rad_c))),
            shape=(n_all, n_all),
        ).tocsr()
        d_rad.eliminate_zeros()
        d_parts.append(d_rad)

    if not d_parts:
        D_p_full = sp.csr_matrix((n_all, n_all), dtype=np.float64)
    elif len(d_parts) == 1:
        D_p_full = d_parts[0]
    else:
        D_p_full = sum(d_parts[1:], d_parts[0]).tocsr()
        D_p_full.eliminate_zeros()

    return M_p_full, K_p_full, D_p_full


def _assemble_interface_coupling(model: StructuredWaveModel) -> sp.csr_matrix:
    """Assemble full-fluid interface coupling ``C_full`` of shape ``(n_solid_dofs, n_fluid_all_dofs)``."""
    ns, nf = model.n_solid_dofs, model.n_fluid_all_dofs
    if ns == 0 or nf == 0 or model.n_ifaces == 0:
        return sp.csr_matrix((ns, nf), dtype=np.float64)

    deg = model.degree
    p1 = deg + 1
    nx, Nx, hx = model.nx, model.Nx, model.hx
    _, _, m1, _, _ = _ref_1d_basis(deg)
    x_all = np.arange(nx, dtype=np.int32) * np.int32(deg)
    a_tab = np.arange(p1, dtype=np.int32)

    rows_l: list[np.ndarray] = []
    cols_l: list[np.ndarray] = []
    vals_l: list[np.ndarray] = []
    for _, s_row, f_row, sign in model.interfaces:
        s_nodes = np.int32(s_row * Nx) + (x_all[:, None] + a_tab[None, :])
        f_nodes = np.int32(f_row * Nx) + (x_all[:, None] + a_tab[None, :])
        s_dofs = np.int32(2) * s_nodes + np.int32(1)
        rows_l.append(np.broadcast_to(s_dofs[:, :, None], (nx, p1, p1)).ravel())
        cols_l.append(np.broadcast_to(f_nodes[:, None, :], (nx, p1, p1)).ravel())
        vals_l.append(np.broadcast_to((sign * hx * m1)[None, :, :], (nx, p1, p1)).ravel())

    C_full = sp.coo_matrix(
        (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(ns, nf),
    ).tocsr()
    C_full.eliminate_zeros()
    return C_full


def _assemble_sensor_matrices(
    model: StructuredWaveModel,
    free_p_idx: np.ndarray,
) -> tuple[
    sp.csr_matrix | None,
    sp.csr_matrix | None,
    sp.csr_matrix | None,
    sp.csr_matrix | None,
    sp.csr_matrix | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Assemble exact sparse sensor interpolation / gradient operators."""
    n_sensors = len(model.sensor_x)
    deg = model.degree
    p1 = deg + 1
    Nx = model.Nx
    obs = model.observable

    if obs in ("displacement", "velocity"):
        if n_sensors == 0:
            empty_s = sp.csr_matrix((0, model.n_solid_dofs), dtype=np.float64)
            return empty_s, empty_s.copy(), None, None, None, None, None
        ay_tab, ax_tab = np.divmod(np.arange(p1 * p1, dtype=np.int32), p1)
        nodes = (model.sens_ybase[:, None] + ay_tab[None, :]) * np.int32(Nx) + (
            model.sens_xbase[:, None] + ax_tab[None, :]
        )
        weights = (model.sens_wy[:, :, None] * model.sens_wx[:, None, :]).reshape(n_sensors, -1)
        k_idx = np.repeat(np.arange(n_sensors, dtype=np.int32), p1 * p1)
        n_flat = nodes.ravel()
        w_flat = weights.ravel()
        keep = np.abs(w_flat) > 1e-15
        k_k, n_k, w_k = k_idx[keep], n_flat[keep], w_flat[keep]
        rows = np.concatenate([2 * k_k, 2 * k_k + 1])
        cols = np.concatenate([2 * n_k, 2 * n_k + 1])
        vals = np.concatenate([w_k, w_k])
        S_solid = sp.coo_matrix(
            (vals, (rows, cols)), shape=(2 * n_sensors, model.n_solid_dofs)
        ).tocsr()
        S_solid.eliminate_zeros()
        return S_solid, S_solid, None, None, None, None, None

    if n_sensors == 0:
        empty_f = sp.csr_matrix((0, model.n_fluid_dofs), dtype=np.float64)
        return None, None, empty_f, empty_f.copy(), empty_f.copy(), None, None

    ay_tab, ax_tab = np.divmod(np.arange(p1 * p1, dtype=np.int32), p1)
    nodes = (model.sens_ybase[:, None] + ay_tab[None, :]) * np.int32(Nx) + (
        model.sens_xbase[:, None] + ax_tab[None, :]
    )
    k_idx = np.repeat(np.arange(n_sensors, dtype=np.int32), p1 * p1)
    n_flat = nodes.ravel()

    def _build_fluid_s(w_2d: np.ndarray) -> sp.csr_matrix:
        w_flat = w_2d.reshape(-1)
        keep = np.abs(w_flat) > 1e-15
        S_full = sp.coo_matrix(
            (w_flat[keep], (k_idx[keep], n_flat[keep])),
            shape=(n_sensors, model.n_fluid_all_dofs),
        ).tocsr()
        S_free = S_full[:, free_p_idx].tocsr()
        S_free.eliminate_zeros()
        return S_free

    S_pres = _build_fluid_s(model.sens_wy[:, :, None] * model.sens_wx[:, None, :])

    if model.sens_dwx is not None and model.sens_dwy is not None:
        dwx = model.sens_dwx
        dwy = model.sens_dwy
    else:
        sel_rs = next(
            rs
            for rs in model.regions
            if rs.is_fluid and rs.node_row_start <= int(model.sens_ybase[0]) <= rs.node_row_end
        )
        u_x = model.sensor_x / model.hx
        ex_s = np.floor(u_x).astype(np.int64)
        on_x = (ex_s >= 1) & np.isclose(u_x, ex_s, rtol=0.0, atol=1e-12)
        ex_s = np.clip(np.where(on_x, ex_s - 1, ex_s), 0, model.nx - 1)
        xi_s = np.clip((model.sensor_x - ex_s * model.hx) / model.hx, 0.0, 1.0)
        ey_loc = (int(model.sens_ybase[0]) - sel_rs.node_row_start) // deg
        eta_val = float(
            np.clip((model.sensor_y - (sel_rs.y_bot + ey_loc * sel_rs.hy)) / sel_rs.hy, 0.0, 1.0)
        )
        _, dwx_ref = _eval_lagrange_1d(deg, xi_s)
        _, dwy_1 = _eval_lagrange_1d(deg, np.array([eta_val], dtype=np.float64))
        inv_rho_f = -1.0 / float(model.sensor_region["rho"])
        dwx = (inv_rho_f / model.hx) * dwx_ref
        dwy = np.broadcast_to((inv_rho_f / sel_rs.hy) * dwy_1, (n_sensors, p1)).copy()

    S_pvel_x = _build_fluid_s(model.sens_wy[:, :, None] * dwx[:, None, :])
    S_pvel_y = _build_fluid_s(dwy[:, :, None] * model.sens_wx[:, None, :])

    pres_gx = model.sens_pres_grad_x
    pres_gy = model.sens_pres_grad_y
    if pres_gx is None and model.pres_field is not None:
        p_d = model.pres_field.ravel()
        wx_full = (model.sens_wy[:, :, None] * dwx[:, None, :]).reshape(n_sensors, -1)
        wy_full = (dwy[:, :, None] * model.sens_wx[:, None, :]).reshape(n_sensors, -1)
        pgx = np.einsum("ki,ki->k", wx_full, p_d[nodes])
        pgy = np.einsum("ki,ki->k", wy_full, p_d[nodes])
        if np.any(pgx != 0.0) or np.any(pgy != 0.0):
            pres_gx = pgx
            pres_gy = pgy

    return None, None, S_pres, S_pvel_x, S_pvel_y, pres_gx, pres_gy


def assemble_sparse_operators(model: StructuredWaveModel) -> SparseWaveOperators:
    """Assemble all exact SciPy CSR wave operators from a :class:`StructuredWaveModel`."""
    deg = model.degree
    p1 = deg + 1
    nx, Nx, hx = model.nx, model.Nx, model.hx
    _, _, m1, k1, g1 = _ref_1d_basis(deg)

    # Shared 1D x-direction CSR pattern & operators (reused across solid and fluid)
    x_bases = np.arange(nx, dtype=np.int32) * np.int32(deg)
    ip_x, idx_x, sl_x = _build_1d_pattern(Nx, x_bases, p1)
    nnz_x = len(idx_x)
    mx_d = _asm_1d_data(sl_x, nnz_x, hx * m1, nx)
    kx_d = _asm_1d_data(sl_x, nnz_x, (1.0 / hx) * k1, nx)
    gx_d = _asm_1d_data(sl_x, nnz_x, g1, nx)
    gxt_d = _asm_1d_data(sl_x, nnz_x, g1.T, nx)

    M_s, K_s, D_s = _assemble_solid_operators(model, ip_x, idx_x, mx_d, kx_d, gx_d, gxt_d)
    M_p_full, K_p_full, D_p_full = _assemble_fluid_operators(model, ip_x, idx_x, mx_d, kx_d)
    C_full = _assemble_interface_coupling(model)

    free_p_idx = (
        np.flatnonzero(model.free_p_mask.ravel()).astype(np.int64)
        if model.Ny_f > 0
        else np.empty(0, dtype=np.int64)
    )
    if model.n_fluid_dofs == model.n_fluid_all_dofs:
        M_p, K_p, D_p = M_p_full, K_p_full, D_p_full
        C = C_full
    else:
        M_p = M_p_full[free_p_idx, :][:, free_p_idx].tocsr()
        K_p = K_p_full[free_p_idx, :][:, free_p_idx].tocsr()
        D_p = D_p_full[free_p_idx, :][:, free_p_idx].tocsr()
        M_p.eliminate_zeros()
        K_p.eliminate_zeros()
        D_p.eliminate_zeros()
        C = C_full[:, free_p_idx].tocsr()
        C.eliminate_zeros()

    if model.n_solid_dofs > 0:
        ms_node = (model.wy_s[:, None] * model.wx[None, :]).ravel()
        M_s_lump = np.repeat(ms_node, 2)
    else:
        M_s_lump = np.empty(0, dtype=np.float64)

    if model.n_fluid_dofs > 0:
        mp_node = (model.wy_p[:, None] * model.wx[None, :]).ravel()
        M_p_lump = mp_node[free_p_idx].copy()
    else:
        M_p_lump = np.empty(0, dtype=np.float64)

    F_s_vec: np.ndarray | None = None
    F_p0_vec: np.ndarray | None = None
    F_p_ddp_vec: np.ndarray | None = None
    F_p_dp_vec: np.ndarray | None = None
    pres_vec: np.ndarray | None = (
        np.ascontiguousarray(model.pres_field.ravel(), dtype=np.float64)
        if model.pres_field is not None
        else None
    )

    if model.n_solid_dofs > 0:
        if pres_vec is not None:
            fs = -(C_full @ pres_vec)
            if np.max(np.abs(fs), initial=0.0) > 0.0:
                F_s_vec = np.asarray(fs, dtype=np.float64)
        elif model.load_u1 is not None or model.load_u2 is not None:
            sqrt_ms = np.sqrt(model.wy_s[:, None] * model.wx[None, :])
            fs = np.zeros(model.n_solid_dofs, dtype=np.float64)
            if model.load_u1 is not None:
                fs[0::2] = (model.load_u1 * sqrt_ms).ravel()
            if model.load_u2 is not None:
                fs[1::2] = (model.load_u2 * sqrt_ms).ravel()
            if np.max(np.abs(fs), initial=0.0) > 0.0:
                F_s_vec = fs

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
            sqrt_mp = np.sqrt(model.wy_p[:, None] * model.wx[None, :])
            fp0 = (model.load_p0 * sqrt_mp).ravel()[free_p_idx]
            if np.max(np.abs(fp0), initial=0.0) > 0.0:
                F_p0_vec = np.asarray(fp0, dtype=np.float64)

    S_disp, S_vel, S_pres, S_pvel_x, S_pvel_y, pres_gx, pres_gy = _assemble_sensor_matrices(
        model, free_p_idx
    )
    x_coords, y_solid, y_fluid = node_coordinates(model)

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
        sens_pres_val=model.sens_pres_val,
        sens_pres_grad_x=pres_gx,
        sens_pres_grad_y=pres_gy,
        x_coords=x_coords,
        y_solid=y_solid,
        y_fluid=y_fluid,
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

    k_max = max(bk_s, bk_p)
    d_max = max(bd_s, bd_p)
    field_layout = bool(getattr(getattr(ops, "model", None), "field_layout", ops.n_fluid_dofs > 0))
    if not field_layout:
        radius = max(math.sqrt(bk_s), bd_s)
    else:
        radius = 0.5 * (d_max + g_coupling + math.hypot(d_max + g_coupling, 2.0 * math.sqrt(k_max)))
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


def _lanczos_max_eig_csr(
    matvec: Any,
    n: int,
    *,
    xp: Any = np,
    n_iters: int = 60,
    seed: int = 20260412,
) -> float:
    """Deterministic symmetric Lanczos largest-eigenvalue estimator on CPU or CuPy GPU."""
    if n <= 0:
        return 0.0
    m = min(int(n_iters), n)
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(n).astype(np.float64)
    v0 /= float(np.linalg.norm(v0))
    q = xp.asarray(v0, dtype=xp.float64)
    q_prev = xp.zeros(n, dtype=xp.float64)

    alphas: list[float] = []
    betas: list[float] = []
    beta = 0.0
    for _ in range(m):
        w = matvec(q)
        if beta > 0.0:
            w = w - beta * q_prev
        alpha = float(xp.dot(q, w))
        w = w - alpha * q
        alphas.append(alpha)
        beta_next = float(xp.linalg.norm(w))
        if not math.isfinite(beta_next) or beta_next <= 1e-13 * max(1.0, abs(alpha)):
            break
        betas.append(beta_next)
        q_prev = q
        q = w / beta_next
        beta = beta_next

    k = len(alphas)
    if k == 0:
        return 0.0
    T = np.diag(np.asarray(alphas, dtype=np.float64))
    if k > 1:
        off = np.asarray(betas[: k - 1], dtype=np.float64)
        T += np.diag(off, 1) + np.diag(off, -1)
    eigs = np.linalg.eigvalsh(T)
    return float(max(0.0, float(eigs[-1])))


def coupled_lanczos_bounds_from_sparse(
    ops: SparseWaveOperators,
    *,
    backend: Any | None = None,
    n_iters: int = 60,
    safety: float = 1.005,
) -> dict[str, float]:
    """Lanczos estimates guarded by independent sparse norm certificates.

    Ritz values (even with a safety factor) are not upper bounds. For symmetric
    operators we certify ``||A||_2 <= sqrt(||A @ A||_inf)``; for coupling we use
    ``||C||_2 <= sqrt(||C.T @ C||_inf)`` (or the smaller Gram matrix). Products
    with excessive predicted fill fall back to the original Gershgorin bound.
    Thus a missed Lanczos mode can never enlarge the approved time step.
    """
    if isinstance(n_iters, bool) or not isinstance(n_iters, (int, np.integer)) or n_iters < 1:
        raise ValueError("n_iters must be a positive integer")
    if isinstance(safety, bool) or not math.isfinite(safety) or safety < 1.0:
        raise ValueError("safety must be finite and >= 1")
    gersh = coupled_bounds_from_sparse(ops)
    use_gpu = bool(
        backend is not None
        and (getattr(backend, "name", "") == "cupy" or getattr(backend, "is_gpu", False))
    )
    ctx = (
        backend.context() if (use_gpu and hasattr(backend, "context")) else contextlib.nullcontext()
    )
    if use_gpu:
        from wavesimfem.device import ensure_cuda_dll_directories

        ensure_cuda_dll_directories()
        import cupy as cp
        import cupyx.scipy.sparse as cpsp

        xp: Any = cp

        def _to_dev(mat: sp.csr_matrix) -> Any:
            return cpsp.csr_matrix(mat.astype(np.float64))
    else:
        xp = np

        def _to_dev(mat: sp.csr_matrix) -> Any:
            return mat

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
        # Bound scalar multiplication work before allocating a potentially dense
        # product. This also bounds its output nnz, preserving sparse scalability.
        col_counts = np.diff(left.tocsc().indptr).astype(np.float64)
        row_counts = np.diff(right.indptr).astype(np.float64)
        if float(col_counts @ row_counts) > 5_000_000:
            return None
        product = (left @ right).tocsr()
        row_sums = np.asarray(abs(product).sum(axis=1)).ravel()
        return float(np.max(row_sums, initial=0.0))

    def _sym_norm(mat: sp.csr_matrix, inv_m: np.ndarray, cap: float, seed: int) -> float:
        if mat.nnz == 0 or cap <= 0.0:
            return 0.0
        normalized = _norm_mat(mat, inv_m, inv_m)
        n_mat = _to_dev(normalized)
        est = _lanczos_max_eig_csr(
            lambda v: n_mat @ v, mat.shape[0], xp=xp, n_iters=n_iters, seed=seed
        )
        certificate = _product_certificate(normalized, normalized)
        if certificate is None:
            return float(cap)
        return float(min(cap, safety * max(est, math.sqrt(certificate))))

    with ctx:
        bk_s = _sym_norm(ops.K_s, inv_s, gersh["stiffness_solid"], 101)
        bd_s = _sym_norm(ops.D_s, inv_s, gersh["damping_solid"], 102)
        bk_p = _sym_norm(ops.K_p, inv_p, gersh["stiffness_fluid"], 103)
        bd_p = _sym_norm(ops.D_p, inv_p, gersh["damping_fluid"], 104)

        g_coupling = 0.0
        if (
            ops.n_solid_dofs > 0
            and ops.n_fluid_dofs > 0
            and ops.C.nnz > 0
            and gersh["coupling"] > 0.0
        ):
            c_norm = _norm_mat(ops.C, inv_s, inv_p)
            c_dev = _to_dev(c_norm)
            ct_dev = _to_dev(c_norm.T.tocsr())
            if ops.n_fluid_dofs <= ops.n_solid_dofs:
                lam_c = _lanczos_max_eig_csr(
                    lambda v: ct_dev @ (c_dev @ v),
                    ops.n_fluid_dofs,
                    xp=xp,
                    n_iters=n_iters,
                    seed=105,
                )
            else:
                lam_c = _lanczos_max_eig_csr(
                    lambda v: c_dev @ (ct_dev @ v),
                    ops.n_solid_dofs,
                    xp=xp,
                    n_iters=n_iters,
                    seed=105,
                )
            if ops.n_fluid_dofs <= ops.n_solid_dofs:
                certificate = _product_certificate(c_norm.T.tocsr(), c_norm)
            else:
                certificate = _product_certificate(c_norm, c_norm.T.tocsr())
            g_coupling = float(gersh["coupling"])
            if certificate is not None:
                g_coupling = float(
                    min(g_coupling, safety * math.sqrt(max(0.0, lam_c, certificate)))
                )

    k_max = max(bk_s, bk_p)
    d_max = max(bd_s, bd_p)
    field_layout = bool(getattr(getattr(ops, "model", None), "field_layout", ops.n_fluid_dofs > 0))
    if not field_layout:
        radius = min(gersh["radius"], max(math.sqrt(bk_s), bd_s))
    else:
        radius = min(
            gersh["radius"],
            0.5 * (d_max + g_coupling + math.hypot(d_max + g_coupling, 2.0 * math.sqrt(k_max))),
        )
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
