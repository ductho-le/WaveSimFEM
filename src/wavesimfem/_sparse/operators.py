"""Core sparse operator container, coordinates, and 1D/Kronecker primitives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from wavesimfem.matrix_free.model import StructuredWaveModel, _cell_gll_coords_1d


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
    S_disp: sp.csr_matrix | None  # (dim*n_sensors, n_solid_dofs)
    S_vel: sp.csr_matrix | None  # (dim*n_sensors, n_solid_dofs)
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

    # Optional certified element-level Rayleigh-quotient bounds (assembled on unstructured meshes)
    element_bounds: dict[str, float] | None = None

    # Optional 3D extensions (defaults keep 2D callers 100% unchanged)
    S_pvel_z: sp.csr_matrix | None = None  # (n_sensors, n_fluid_dofs)
    sens_pres_grad_z: np.ndarray | None = None  # (n_sensors,)
    z_coords: np.ndarray | None = None  # (Nz,)
    dim: int = 2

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
    """Return 1D structured GLL nodal coordinates ``(x_coords, y_solid, y_fluid)``."""
    deg = model.degree
    x_starts = np.arange(model.nx, dtype=np.float64) * model.hx
    x_coords = _cell_gll_coords_1d(deg, x_starts, np.full(model.nx, model.hx, dtype=np.float64))
    y_solid = np.empty(model.Ny_s, dtype=np.float64)
    y_fluid = np.empty(model.Ny_f, dtype=np.float64)
    for rs in model.regions:
        y_starts = rs.y_bot + np.arange(rs.ny, dtype=np.float64) * rs.hy
        vals = _cell_gll_coords_1d(deg, y_starts, np.full(rs.ny, rs.hy, dtype=np.float64))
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
