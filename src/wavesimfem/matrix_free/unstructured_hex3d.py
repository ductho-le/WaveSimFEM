"""Unstructured matrix-free curved hexahedral 3D collocated GLL engine (Hex8/27/64/125).

Supports arbitrary conforming curved 3D hexahedral meshes from Gmsh/CAD/parametric
builders (``hex8``, ``hex27``, ``hex64``, ``hex125``; ``degree = 1..4``) with:
  - Zero assembled stiffness/damping CSR matrices (~24 B/DOF on GPU with
    on-the-fly curved 3x3 Jacobian inversion inside 3-shared-array CUDA kernels)
  - Exact equidistant-to-GLL curved coordinate remapping for ``hex64``/``hex125``
    (preserving exact C0 conformity and curved CAD geometry with strictly positive
    collocated diagonal GLL mass lumping)
  - Exact GLL-to-equidistant Lagrange resampling for distortion-free VTK 72
    (``VTK_LAGRANGE_HEXAHEDRON``) ParaView ``.vtu`` export
  - Full 21-component anisotropic and Kelvin-Voigt viscoelastic 3D solids coupled
    to inviscid pressure fluids via exact node-wise block-diagonal curved GLL
    interface normals
  - Greedy vertex-conflict cell coloring (zero ``atomicAdd``, deterministic FP64/FP32)
  - Certified Proposition 1/2 bounds, RK4 & Proposition 2 ``rkl2_split``, and
    multi-step CUDA Graphs matching the vectorized NumPy CPU oracle to ``< 1e-12``.
"""

from __future__ import annotations

import contextlib
import math
import time as pytime
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from wavesimfem._publishing import (
    MatrixFreeAcousticResult,
    MatrixFreeSolveResult,
    package_solve_result,
)
from wavesimfem.constitutive_3d import (
    isotropic_voigt_3d,
    lame_voigt_3d,
    mandel_speed_bounds_3d,
    matrix_to_voigt21,
    parse_voigt_3d,
    voigt21_to_matrix,
)
from wavesimfem.device import CPU_DEVICE, DeviceInfo, ensure_cuda_dll_directories, select_device
from wavesimfem.geometry_spec import IrregularGeometrySpec
from wavesimfem.materials import _gll_1d, sampled_time_grid
from wavesimfem.matrix_free.cuda import _null_or_arr, _synced_stream
from wavesimfem.matrix_free.kernels._sem_gll_3d import sem_gll_3d_block_size
from wavesimfem.matrix_free.model import _normalize_precision, _precompute_source_table
from wavesimfem.meshing import UnstructuredMesh
from wavesimfem.numerics import (
    RK4_STABILITY_RADIUS,
    coupled_spectral_radius,
    rkl2_coefficients,
    rkl2_stage_count,
    strang_split_dt_limit,
)
from wavesimfem.reporting import log, warn
from wavesimfem.storage import HistoryStore, all_finite_history
from wavesimfem.units import fmt_time
from wavesimfem.unstructured_ops import UnstructuredLayout
from wavesimfem.unstructured_ops_3d import (
    _build_sponge_evaluator_3d,
    _resolve_unstructured_source_3d,
    _source_boundary_group_3d,
)

__all__ = [
    "HEX_TENSOR_TO_GMSH",
    "QUAD_TENSOR_TO_GMSH",
    "UnstructuredHexCPUExecutor3D",
    "UnstructuredHexCUDAExecutor3D",
    "UnstructuredHexModel3D",
    "build_unstructured_hex_model_3d",
    "hex_gmsh_to_vtk72_perm",
    "hex_vtk72_tensor_order",
    "solve_unstructured_hex_3d",
    "unstructured_hex3d_bounds",
]

_MAX_GRAPH_NODES = 32768

# ---------------------------------------------------------------------------
# Machine-verified Gmsh 4.15.2 <-> 3D/2D Tensor-Product Node Permutations
# Tensor index: t = iz * (p+1)^2 + iy * (p+1) + ix  (x fastest, z slowest)
# ---------------------------------------------------------------------------
HEX_TENSOR_TO_GMSH: dict[int, tuple[int, ...]] = {
    1: (0, 1, 3, 2, 4, 5, 7, 6),
    2: (
        0,
        8,
        1,
        9,
        20,
        11,
        3,
        13,
        2,
        10,
        21,
        12,
        22,
        26,
        23,
        15,
        24,
        14,
        4,
        16,
        5,
        17,
        25,
        18,
        7,
        19,
        6,
    ),
    3: (
        0,
        8,
        9,
        1,
        10,
        32,
        35,
        14,
        11,
        33,
        34,
        15,
        3,
        19,
        18,
        2,
        12,
        36,
        37,
        16,
        40,
        56,
        57,
        44,
        43,
        59,
        58,
        45,
        22,
        49,
        48,
        20,
        13,
        39,
        38,
        17,
        41,
        60,
        61,
        47,
        42,
        63,
        62,
        46,
        23,
        50,
        51,
        21,
        4,
        24,
        25,
        5,
        26,
        52,
        53,
        28,
        27,
        55,
        54,
        29,
        7,
        31,
        30,
        6,
    ),
    4: (
        0,
        8,
        9,
        10,
        1,
        11,
        44,
        51,
        47,
        17,
        12,
        48,
        52,
        50,
        18,
        13,
        45,
        49,
        46,
        19,
        3,
        25,
        24,
        23,
        2,
        14,
        53,
        57,
        54,
        20,
        62,
        98,
        106,
        99,
        71,
        69,
        107,
        118,
        109,
        75,
        65,
        101,
        111,
        100,
        72,
        29,
        81,
        84,
        80,
        26,
        15,
        60,
        61,
        58,
        21,
        66,
        108,
        119,
        110,
        78,
        70,
        120,
        124,
        121,
        79,
        68,
        113,
        122,
        112,
        76,
        30,
        85,
        88,
        87,
        27,
        16,
        56,
        59,
        55,
        22,
        63,
        102,
        114,
        103,
        74,
        67,
        115,
        123,
        116,
        77,
        64,
        105,
        117,
        104,
        73,
        31,
        82,
        86,
        83,
        28,
        4,
        32,
        33,
        34,
        5,
        35,
        89,
        93,
        90,
        38,
        36,
        96,
        97,
        94,
        39,
        37,
        92,
        95,
        91,
        40,
        7,
        43,
        42,
        41,
        6,
    ),
}

QUAD_TENSOR_TO_GMSH: dict[int, tuple[int, ...]] = {
    1: (0, 1, 3, 2),
    2: (0, 4, 1, 7, 8, 5, 3, 6, 2),
    3: (0, 4, 5, 1, 11, 12, 13, 6, 10, 15, 14, 7, 3, 9, 8, 2),
    4: (
        0,
        4,
        5,
        6,
        1,
        15,
        16,
        20,
        17,
        7,
        14,
        23,
        24,
        21,
        8,
        13,
        19,
        22,
        18,
        9,
        3,
        12,
        11,
        10,
        2,
    ),
}


def hex_vtk72_tensor_order(degree: int) -> tuple[int, ...]:
    """Return tensor indices ``iz*(p+1)^2 + iy*(p+1) + ix`` in VTK 72 (``VTK_LAGRANGE_HEXAHEDRON``) order.

    Follows ``vtkHigherOrderHexahedron::PointIndexFromIJK`` exactly, including
    VTK's non-cyclic vertical edge order ``0-4, 1-5, 3-7, 2-6``.
    """
    p = int(degree)
    p1 = p + 1

    def _t(i: int, j: int, k: int) -> int:
        return k * p1 * p1 + j * p1 + i

    out: list[int] = [
        _t(0, 0, 0),
        _t(p, 0, 0),
        _t(p, p, 0),
        _t(0, p, 0),
        _t(0, 0, p),
        _t(p, 0, p),
        _t(p, p, p),
        _t(0, p, p),
    ]
    # 12 edges (increasing coordinate along each edge; vertical order 0-4, 1-5, 3-7, 2-6)
    for i in range(1, p):
        out.append(_t(i, 0, 0))
    for j in range(1, p):
        out.append(_t(p, j, 0))
    for i in range(1, p):
        out.append(_t(i, p, 0))
    for j in range(1, p):
        out.append(_t(0, j, 0))
    for i in range(1, p):
        out.append(_t(i, 0, p))
    for j in range(1, p):
        out.append(_t(p, j, p))
    for i in range(1, p):
        out.append(_t(i, p, p))
    for j in range(1, p):
        out.append(_t(0, j, p))
    for k in range(1, p):
        out.append(_t(0, 0, k))
    for k in range(1, p):
        out.append(_t(p, 0, k))
    for k in range(1, p):
        out.append(_t(0, p, k))
    for k in range(1, p):
        out.append(_t(p, p, k))
    # 6 faces: -x, +x, -y, +y, -z, +z
    for k in range(1, p):
        for j in range(1, p):
            out.append(_t(0, j, k))
    for k in range(1, p):
        for j in range(1, p):
            out.append(_t(p, j, k))
    for k in range(1, p):
        for i in range(1, p):
            out.append(_t(i, 0, k))
    for k in range(1, p):
        for i in range(1, p):
            out.append(_t(i, p, k))
    for j in range(1, p):
        for i in range(1, p):
            out.append(_t(i, j, 0))
    for j in range(1, p):
        for i in range(1, p):
            out.append(_t(i, j, p))
    # Interior (i fastest, k slowest)
    for k in range(1, p):
        for j in range(1, p):
            for i in range(1, p):
                out.append(_t(i, j, k))
    return tuple(out)


def hex_gmsh_to_vtk72_perm(degree: int) -> tuple[int, ...]:
    """Return Gmsh local node indices ordered for VTK 72 (``VTK_LAGRANGE_HEXAHEDRON``)."""
    t2g = HEX_TENSOR_TO_GMSH[int(degree)]
    return tuple(t2g[t] for t in hex_vtk72_tensor_order(int(degree)))


def _lagrange_1d_eval(nodes: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 1D Lagrange basis ``L[q, a]`` and derivatives ``dL[q, a]`` at ``pts``."""
    x = np.asarray(nodes, dtype=np.float64)
    q = np.asarray(pts, dtype=np.float64)
    n = len(x)
    L = np.ones((len(q), n), dtype=np.float64)
    dL = np.zeros((len(q), n), dtype=np.float64)
    for a in range(n):
        denom = 1.0
        for b in range(n):
            if b != a:
                denom *= x[a] - x[b]
        for b in range(n):
            if b != a:
                L[:, a] *= (q - x[b]) / (x[a] - x[b])
        for c in range(n):
            if c == a:
                continue
            prod = np.ones(len(q), dtype=np.float64)
            for b in range(n):
                if b != a and b != c:
                    prod *= q - x[b]
            dL[:, a] += prod / denom
    return L, dL


def _gll_1d_m11(degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return GLL ``(xi, w, D)`` on ``[-1, 1]`` where ``D[i, j] = dL_j/dxi(xi_i)``."""
    x01, w01, d01 = _gll_1d(int(degree))
    return 2.0 * x01 - 1.0, 2.0 * w01, 0.5 * d01


def _tensor_resample_3d(T: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Apply ``(T (x) T (x) T)`` to ``vals`` of shape ``(..., P1, P1, P1, C)`` or ``(..., P1, P1, P1)``."""
    has_c = vals.ndim == 5
    arr = vals if has_c else vals[..., None]
    # arr: (E, k, j, i, c); T: (p1_dst, p1_src)
    tmp = np.einsum("ai,ekjic->ekjac", T, arr)
    tmp = np.einsum("bj,ekjac->ekbac", T, tmp)
    out = np.einsum("dk,ekbac->edbac", T, tmp)
    return out if has_c else out[..., 0]


def _greedy_color_cells(conn: np.ndarray, n_nodes: int) -> list[np.ndarray]:
    """Deterministic greedy vertex-conflict coloring of elements (zero GPU atomics)."""
    n_cells = len(conn)
    if n_cells == 0:
        return []
    # Nodes with cell incidence <= 1 (cell-interior and unshared boundary nodes) never conflict
    deg = np.bincount(conn.ravel(), minlength=n_nodes)
    shared = deg > 1
    if not np.any(shared):
        return [np.arange(n_cells, dtype=np.int32)]
    shared_id = np.full(n_nodes, -1, dtype=np.int32)
    n_shared = int(np.sum(shared))
    shared_id[shared] = np.arange(n_shared, dtype=np.int32)
    conn_s = shared_id[conn]
    mask = conn_s >= 0
    counts = mask.sum(axis=1)
    offsets = np.empty(n_cells + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    flat_nd = conn_s[mask].tolist()
    off_list = offsets.tolist()

    colors = np.full(n_cells, -1, dtype=np.int32)
    # Python int bitmask per shared node gives exact greedy coloring at ~50x lower RAM than sets
    node_used = [0] * n_shared
    max_color = -1
    for e in range(n_cells):
        s_nodes = flat_nd[off_list[e] : off_list[e + 1]]
        forbidden = 0
        for nd in s_nodes:
            forbidden |= node_used[nd]
        nxt = forbidden + 1
        c = (nxt & -nxt).bit_length() - 1
        colors[e] = c
        if c > max_color:
            max_color = c
        bit = 1 << c
        for nd in s_nodes:
            node_used[nd] |= bit
    return [np.flatnonzero(colors == c).astype(np.int32) for c in range(max_color + 1)]


# Local tensor-index faces of a reference hex (k, j, i in 0..p), oriented consistently
def _hex_local_faces(degree: int) -> tuple[tuple[tuple[int, int, int, int], np.ndarray], ...]:
    """Return 6 faces as ``(corner_tensor_ids_4, face_tensor_grid (P1, P1))``."""
    p = int(degree)
    p1 = p + 1
    idx = np.arange(p1 * p1 * p1, dtype=np.int32).reshape(p1, p1, p1)  # (k, j, i)
    faces = [
        idx[0, :, :],  # -z (k=0): (j, i)
        idx[p, :, :],  # +z (k=p): (j, i)
        idx[:, 0, :],  # -y (j=0): (k, i)
        idx[:, p, :],  # +y (j=p): (k, i)
        idx[:, :, 0],  # -x (i=0): (k, j)
        idx[:, :, p],  # +x (i=p): (k, j)
    ]
    out = []
    for fg in faces:
        corners = (int(fg[0, 0]), int(fg[0, p]), int(fg[p, p]), int(fg[p, 0]))
        out.append((corners, fg.copy()))
    return tuple(out)


def _match_quad_face_orientation(
    nodes_src: np.ndarray, grid_src: np.ndarray, nodes_dst: np.ndarray, grid_dst: np.ndarray
) -> np.ndarray:
    """Reorient ``grid_dst (P1, P1)`` so its node IDs match ``grid_src`` pointwise."""
    # Try all 8 dihedral symmetries of the square; reject nonconforming high-order faces
    for k_rot in range(4):
        rot = np.rot90(grid_dst, k_rot)
        for cand in (rot, np.fliplr(rot)):
            if np.array_equal(cand, grid_src):
                return cand
    raise ValueError(
        "Nonconforming 3D fluid-solid hex interface face: high-order face nodes do not match"
    )


def _eval_hex_jacobian_batch(
    xyz: np.ndarray, D: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(J, detJ, invJ)`` at all ``(P1, P1, P1)`` GLL nodes for ``xyz (E, P1, P1, P1, 3)``.

    ``J[..., d, a] = dx_d / dxi_a`` (``a = 0, 1, 2`` for ``xi, eta, zeta``).
    """
    # d/dxi acts on axis 3 (i), d/deta on axis 2 (j), d/dzeta on axis 1 (k)
    dxi = np.einsum("ia,ekjad->ekjid", D, xyz)
    deta = np.einsum("jb,ekbid->ekjid", D, xyz)
    dzeta = np.einsum("kc,ecjid->ekjid", D, xyz)
    J = np.stack([dxi, deta, dzeta], axis=-1)  # (E, k, j, i, 3_phys, 3_ref)
    j00, j01, j02 = J[..., 0, 0], J[..., 0, 1], J[..., 0, 2]
    j10, j11, j12 = J[..., 1, 0], J[..., 1, 1], J[..., 1, 2]
    j20, j21, j22 = J[..., 2, 0], J[..., 2, 1], J[..., 2, 2]
    c00 = j11 * j22 - j12 * j21
    c01 = -(j10 * j22 - j12 * j20)
    c02 = j10 * j21 - j11 * j20
    c10 = -(j01 * j22 - j02 * j21)
    c11 = j00 * j22 - j02 * j20
    c12 = -(j00 * j21 - j01 * j20)
    c20 = j01 * j12 - j02 * j11
    c21 = -(j00 * j12 - j02 * j10)
    c22 = j00 * j11 - j01 * j10
    det = j00 * c00 + j01 * c01 + j02 * c02
    inv_det = 1.0 / det
    invJ = np.empty_like(J)
    # invJ[a, d] = cof[d, a] / det
    invJ[..., 0, 0] = c00 * inv_det
    invJ[..., 0, 1] = c10 * inv_det
    invJ[..., 0, 2] = c20 * inv_det
    invJ[..., 1, 0] = c01 * inv_det
    invJ[..., 1, 1] = c11 * inv_det
    invJ[..., 1, 2] = c21 * inv_det
    invJ[..., 2, 0] = c02 * inv_det
    invJ[..., 2, 1] = c12 * inv_det
    invJ[..., 2, 2] = c22 * inv_det
    return J, det, invJ


def _eval_quad_surface_normal_area(
    xyz_face: np.ndarray, D: np.ndarray, w1: np.ndarray
) -> np.ndarray:
    """Compute nodal GLL area normal vectors ``(P1, P1, 3)`` = ``(dx/ds x dx/dt) * w_s * w_t``."""
    # xyz_face: (P1_t, P1_s, 3) -> s is axis 1, t is axis 0
    ds = np.einsum("ia,tad->tid", D, xyz_face)
    dt = np.einsum("jb,bid->jid", D, xyz_face)
    n_vec = np.cross(ds, dt)
    w2 = w1[:, None] * w1[None, :]
    return n_vec * w2[:, :, None]


def _voigt21_from_region(reg: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return ``(D21, Dv21, has_visco)`` for a 3D solid region dict."""
    if "C_mat" in reg:
        C6 = np.asarray(reg["C_mat"], dtype=np.float64)
    elif "C" in reg and reg["C"] is not None:
        C6 = parse_voigt_3d(reg["C"], name=f"region '{reg.get('name', '?')}' C")
    elif "lmbda" in reg and "mu" in reg:
        C6 = lame_voigt_3d(float(reg["lmbda"]), float(reg["mu"]))
    else:
        C6 = isotropic_voigt_3d(float(reg["E"]), float(reg["nu"]))
    D21 = matrix_to_voigt21(C6)

    Dv21 = np.zeros(21, dtype=np.float64)
    has_visco = False
    if "Cv_mat" in reg and reg["Cv_mat"] is not None:
        Cv6 = np.asarray(reg["Cv_mat"], dtype=np.float64)
        Dv21 = matrix_to_voigt21(Cv6)
        has_visco = bool(np.any(Dv21 != 0.0))
    elif "Cv" in reg and reg["Cv"] is not None:
        Cv6 = parse_voigt_3d(reg["Cv"], name=f"region '{reg.get('name', '?')}' Cv")
        Dv21 = matrix_to_voigt21(Cv6)
        has_visco = bool(np.any(Dv21 != 0.0))
    return D21, Dv21, has_visco


@dataclass
class UnstructuredHexModel3D:
    """Curved unstructured 3D hexahedral collocated GLL matrix-free model (``Q1-Q4``)."""

    cfg: dict[str, Any]
    summary: dict[str, Any]
    spec: IrregularGeometrySpec
    mesh: UnstructuredMesh
    layout: UnstructuredLayout
    dim: int  # 3
    degree: int  # 1..4
    quadrature: str  # "gll"
    field_layout: bool
    load_y: float

    # Global remapped GLL node coordinates (equidistant original stays in mesh.nodes)
    nodes_gll: np.ndarray  # (n_nodes, 3) float64
    cells_tensor: np.ndarray  # (n_cells, P1^3) int64

    # Subdomain partitions (compatible with UnstructuredVTKWriter)
    solid_cells: np.ndarray  # (n_s_cells,) int64 indices into mesh.cells
    fluid_cells: np.ndarray  # (n_f_cells,) int64 indices into mesh.cells
    solid_node_ids: np.ndarray  # (n_s_nodes,) int64
    fluid_node_ids: np.ndarray  # (n_f_nodes,) int64
    global_to_solid: np.ndarray  # (n_nodes,) int64 (-1 outside solid)
    global_to_fluid: np.ndarray  # (n_nodes,) int64 (-1 outside fluid)
    s_conn: np.ndarray  # (n_s_cells, P1^3) int32 local solid node indices
    f_conn: np.ndarray  # (n_f_cells, P1^3) int32 local fluid node indices
    s_nodes_gll: np.ndarray  # (n_s_nodes, 3) float64
    f_nodes_gll: np.ndarray  # (n_f_nodes, 3) float64

    # Greedy vertex-conflict cell color lists
    s_color_cells: list[np.ndarray]
    f_color_cells: list[np.ndarray]

    # Exact diagonal collocated GLL masses & energy-scaling reciprocals
    mass_s: np.ndarray  # (n_s_nodes,) float64
    mass_p: np.ndarray  # (n_f_nodes,) float64
    inv_sqrt_ms: np.ndarray  # (n_s_nodes,) float64
    inv_sqrt_mp: np.ndarray  # (n_f_nodes,) float64

    # Material properties
    s_cell_reg: np.ndarray  # (n_s_cells,) int32
    s_cell_rho: np.ndarray  # (n_s_cells,) float64
    s_reg_D: np.ndarray  # (n_s_regs, 21) float64
    s_reg_Dv: np.ndarray  # (n_s_regs, 21) float64
    s_cell_has_visco: np.ndarray  # (n_s_cells,) int8
    f_cell_inv_K: np.ndarray  # (n_f_cells,) float64
    f_cell_inv_rho: np.ndarray  # (n_f_cells,) float64

    # BCs & sponges
    free_u: np.ndarray  # (n_s_nodes, 3) int8
    free_p: np.ndarray  # (n_f_nodes,) int8
    has_s_dir: bool
    has_f_dir: bool
    f_rad_diag: np.ndarray  # (n_f_nodes,) float64 [1/s]
    has_f_rad: bool
    alpha_sp: float
    beta_sp: float
    s_gamma: np.ndarray  # (n_s_nodes,) float64
    f_gamma: np.ndarray  # (n_f_nodes,) float64
    s_gamma_alpha: np.ndarray  # (n_s_nodes,) float64 mass-weighted alpha-sponge profile
    f_gamma_alpha: np.ndarray  # (n_f_nodes,) float64 mass-weighted alpha-sponge profile
    s_cell_sponge: np.ndarray  # (n_s_cells,) int8 (1=sponge active, 0=non-sponge)
    f_cell_sponge: np.ndarray  # (n_f_cells,) int8 (1=sponge active, 0=non-sponge)
    solid_has_damping: bool
    fluid_has_damping: bool

    # Block-diagonal curved GLL fluid-solid interface coupling
    iface_s_nodes: np.ndarray  # (n_iface_nodes,) int32
    iface_f_nodes: np.ndarray  # (n_iface_nodes,) int32
    iface_c: np.ndarray  # (n_iface_nodes, 3) float64 energy-scaled (cx, cy, cz)

    # Energy-scaled spatial forcing
    load_u1: np.ndarray | None  # (n_s_nodes,)
    load_u2: np.ndarray | None
    load_u3: np.ndarray | None
    load_p0: np.ndarray | None  # (n_f_nodes,)
    load_dp: np.ndarray | None
    pres_field: np.ndarray | None  # (n_f_nodes,) physical prescribed p_D

    # Sensors
    sensor_coords: np.ndarray  # (n_sensors, 3)
    sensor_x: np.ndarray
    sensor_y: np.ndarray
    sensor_z: np.ndarray
    sensor_regions: list[str]
    sensor_region: dict[str, Any]
    observable: str
    sens_nodes: np.ndarray  # (n_sensors, P1^3) int32 (solid or fluid local ids)
    sens_w: np.ndarray  # (n_sensors, P1^3) float64
    sens_dwx: np.ndarray | None  # (n_sensors, P1^3) for particle_velocity
    sens_dwy: np.ndarray | None
    sens_dwz: np.ndarray | None
    sens_pres_val: np.ndarray | None
    sens_pres_grad_x: np.ndarray | None
    sens_pres_grad_y: np.ndarray | None
    sens_pres_grad_z: np.ndarray | None

    # Precomputed certified per-cell metric bounds
    _s_metric_bk: float
    _s_metric_bd_visco: float
    _f_metric_bk: float
    is_unstructured: bool = True

    @property
    def n_solid_nodes(self) -> int:
        return len(self.solid_node_ids)

    @property
    def n_fluid_nodes(self) -> int:
        return len(self.fluid_node_ids)

    @property
    def n_solid_dofs(self) -> int:
        return int(np.sum(self.free_u)) if self.n_solid_nodes > 0 else 0

    @property
    def n_fluid_dofs(self) -> int:
        return int(np.sum(self.free_p)) if self.n_fluid_nodes > 0 else 0

    @property
    def ndofs_global(self) -> int:
        return self.n_solid_dofs + self.n_fluid_dofs

    @property
    def n_ifaces(self) -> int:
        return len(self.iface_s_nodes)

    def resample_gll_to_equidistant(self, field: np.ndarray, *, is_solid: bool) -> np.ndarray:
        """Resample a nodal GLL array back onto equidistant VTK 72 nodes via ``T_{GLL->eq}^3``."""
        arr = np.asarray(field, dtype=np.float64)
        if self.degree <= 2:
            return arr.copy()
        p = self.degree
        p1 = p + 1
        xi_gll, _, _ = _gll_1d_m11(p)
        xi_eq = np.linspace(-1.0, 1.0, p1)
        T, _ = _lagrange_1d_eval(xi_gll, xi_eq)
        conn = self.s_conn if is_solid else self.f_conn
        n_nodes = self.n_solid_nodes if is_solid else self.n_fluid_nodes
        out_shape = (n_nodes, *arr.shape[1:])
        acc = np.zeros(out_shape, dtype=np.float64)
        cnt = np.zeros(n_nodes, dtype=np.int32)
        for start in range(0, len(conn), 512):
            c_blk = conn[start : start + 512]
            vals = arr[c_blk].reshape((len(c_blk), p1, p1, p1, *arr.shape[1:]))
            res = _tensor_resample_3d(T, vals).reshape((len(c_blk), p1**3, *arr.shape[1:]))
            np.add.at(acc, c_blk.ravel(), res.reshape((-1, *arr.shape[1:])))
            np.add.at(cnt, c_blk.ravel(), 1)
        cnt = np.maximum(cnt, 1)
        if arr.ndim == 2:
            return acc / cnt[:, None]
        return acc / cnt


def _locate_sensors_hex3d(
    nodes_gll: np.ndarray,
    conn: np.ndarray,
    degree: int,
    sensor_coords: np.ndarray,
    cell_inv_rho: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray,
]:
    """Exact 3D curved isoparametric Newton sensor projection on ``[-1, 1]^3`` GLL hexes."""
    n_s = len(sensor_coords)
    p = int(degree)
    p1 = p + 1
    n_loc = p1**3
    if n_s == 0:
        empty_i = np.zeros((0, n_loc), dtype=np.int32)
        empty_f = np.zeros((0, n_loc), dtype=np.float64)
        return empty_i, empty_f, None, None, None, np.zeros(0, dtype=np.int64)
    if len(conn) == 0:
        raise ValueError("No matching 3D hex cells available for sensor placement")

    xi_gll, _, _ = _gll_1d_m11(p)
    centroids = np.mean(nodes_gll[conn], axis=1)  # (n_cells, 3)
    tree = cKDTree(centroids)
    k_cand = min(32, len(conn))
    cand_bboxes: tuple[np.ndarray, ...] | None = None

    sens_nodes = np.zeros((n_s, n_loc), dtype=np.int32)
    sens_w = np.zeros((n_s, n_loc), dtype=np.float64)
    matched_cells = np.zeros(n_s, dtype=np.int64)
    want_grad = cell_inv_rho is not None
    sens_dwx = np.zeros((n_s, n_loc), dtype=np.float64) if want_grad else None
    sens_dwy = np.zeros((n_s, n_loc), dtype=np.float64) if want_grad else None
    sens_dwz = np.zeros((n_s, n_loc), dtype=np.float64) if want_grad else None

    def _try_cell(cid: int, pt: np.ndarray) -> np.ndarray | None:
        xyz_e = nodes_gll[conn[cid]].reshape(p1, p1, p1, 3)
        lo = xyz_e.min(axis=(0, 1, 2))
        hi = xyz_e.max(axis=(0, 1, 2))
        h_cell = max(float(np.linalg.norm(hi - lo)), 1e-15)
        pad = 0.25 * (hi - lo) + 1e-5 * h_cell
        if np.any(pt < lo - pad) or np.any(pt > hi + pad):
            return None
        xi = np.zeros(3, dtype=np.float64)
        for _ in range(15):
            Lx, dLx = _lagrange_1d_eval(xi_gll, np.array([xi[0]]))
            Ly, dLy = _lagrange_1d_eval(xi_gll, np.array([xi[1]]))
            Lz, dLz = _lagrange_1d_eval(xi_gll, np.array([xi[2]]))
            lx, ly, lz = Lx[0], Ly[0], Lz[0]
            dlx, dly, dlz = dLx[0], dLy[0], dLz[0]
            x_cur = np.einsum("k,j,i,kjid->d", lz, ly, lx, xyz_e)
            res = x_cur - pt
            if float(np.linalg.norm(res)) < 1e-13 * h_cell:
                break
            J = np.column_stack(
                [
                    np.einsum("k,j,i,kjid->d", lz, ly, dlx, xyz_e),
                    np.einsum("k,j,i,kjid->d", lz, dly, lx, xyz_e),
                    np.einsum("k,j,i,kjid->d", dlz, ly, lx, xyz_e),
                ]
            )
            try:
                step = np.linalg.solve(J, res)
            except np.linalg.LinAlgError:
                return None
            xi -= step
            if float(np.max(np.abs(xi))) > 5.0:
                return None
        Lx, _ = _lagrange_1d_eval(xi_gll, np.array([xi[0]]))
        Ly, _ = _lagrange_1d_eval(xi_gll, np.array([xi[1]]))
        Lz, _ = _lagrange_1d_eval(xi_gll, np.array([xi[2]]))
        x_cur = np.einsum("k,j,i,kjid->d", Lz[0], Ly[0], Lx[0], xyz_e)
        dist = float(np.linalg.norm(x_cur - pt))
        if bool(np.all(np.abs(xi) <= 1.0 + 1e-5)) and dist <= 1e-5 * h_cell:
            return np.clip(xi, -1.0, 1.0)
        return None

    for si in range(n_s):
        pt = sensor_coords[si]
        _, cands = tree.query(pt, k=k_cand)
        cand_list = [int(cands)] if np.ndim(cands) == 0 else [int(c) for c in cands]
        best_cell = -1
        best_xi: np.ndarray | None = None
        for cid in cand_list:
            xi_hit = _try_cell(cid, pt)
            if xi_hit is not None:
                best_cell = cid
                best_xi = xi_hit
                break
        if best_xi is None:
            # Full-mesh cell-bbox fallback for graded/high-aspect-ratio meshes
            if cand_bboxes is None:
                pts_c = nodes_gll[conn]
                c_min = pts_c.min(axis=1)
                c_max = pts_c.max(axis=1)
                c_h = np.maximum(np.linalg.norm(c_max - c_min, axis=1), 1e-15)
                c_pad = 0.25 * (c_max - c_min) + 1e-5 * c_h[:, None]
                cand_bboxes = (c_min - c_pad, c_max + c_pad)
            b_lo, b_hi = cand_bboxes
            box_hits = np.flatnonzero(np.all((pt >= b_lo) & (pt <= b_hi), axis=1))
            tried_set = set(cand_list)
            for cid_np in box_hits:
                cid = int(cid_np)
                if cid in tried_set:
                    continue
                xi_hit = _try_cell(cid, pt)
                if xi_hit is not None:
                    best_cell = cid
                    best_xi = xi_hit
                    break
        if best_xi is None or best_cell < 0:
            raise ValueError(
                f"3D sensor {si} at ({pt[0]:g}, {pt[1]:g}, {pt[2]:g}) m does not lie inside "
                "any matching hex cell"
            )

        matched_cells[si] = best_cell
        sens_nodes[si] = conn[best_cell]
        Lx, dLx = _lagrange_1d_eval(xi_gll, np.array([best_xi[0]]))
        Ly, dLy = _lagrange_1d_eval(xi_gll, np.array([best_xi[1]]))
        Lz, dLz = _lagrange_1d_eval(xi_gll, np.array([best_xi[2]]))
        lx, ly, lz = Lx[0], Ly[0], Lz[0]
        dlx, dly, dlz = dLx[0], dLy[0], dLz[0]
        w3 = (lz[:, None, None] * ly[None, :, None] * lx[None, None, :]).ravel()
        sens_w[si] = w3
        if want_grad:
            assert cell_inv_rho is not None
            assert sens_dwx is not None and sens_dwy is not None and sens_dwz is not None
            xyz_e = nodes_gll[conn[best_cell]].reshape(p1, p1, p1, 3)
            J = np.column_stack(
                [
                    np.einsum("k,j,i,kjid->d", lz, ly, dlx, xyz_e),
                    np.einsum("k,j,i,kjid->d", lz, dly, lx, xyz_e),
                    np.einsum("k,j,i,kjid->d", dlz, ly, lx, xyz_e),
                ]
            )
            invJT = np.linalg.inv(J).T
            g_xi = (lz[:, None, None] * ly[None, :, None] * dlx[None, None, :]).ravel()
            g_et = (lz[:, None, None] * dly[None, :, None] * lx[None, None, :]).ravel()
            g_ze = (dlz[:, None, None] * ly[None, :, None] * lx[None, None, :]).ravel()
            g_phys = invJT @ np.vstack([g_xi, g_et, g_ze])  # (3, n_loc)
            scale = -float(cell_inv_rho[best_cell])
            sens_dwx[si] = scale * g_phys[0]
            sens_dwy[si] = scale * g_phys[1]
            sens_dwz[si] = scale * g_phys[2]

    return sens_nodes, sens_w, sens_dwx, sens_dwy, sens_dwz, matched_cells


def build_unstructured_hex_model_3d(
    cfg: Mapping[str, Any],
    summary: Mapping[str, Any],
    spec: IrregularGeometrySpec,
    mesh: UnstructuredMesh,
) -> UnstructuredHexModel3D:
    """Build a curved 3D hexahedral collocated GLL matrix-free model (``hex8/27/64/125``)."""
    if mesh.dim != 3 or not mesh.cell_type.startswith("hex"):
        raise ValueError(
            f"UnstructuredHexModel3D requires a 3D hex mesh (hex8/27/64/125), "
            f"got dim={mesh.dim}, cell_type={mesh.cell_type!r}"
        )
    p = int(mesh.degree)
    if p not in HEX_TENSOR_TO_GMSH:
        raise ValueError(f"Unsupported curved hex degree={p}; supported degrees are 1..4")
    if spec.lumping not in ("auto", "gll"):
        raise ValueError(
            f"UnstructuredHexModel3D requires collocated GLL mass lumping ('auto' or 'gll'), "
            f"got lumping={spec.lumping!r}"
        )
    p1 = p + 1
    xi_gll, w_gll, D_gll = _gll_1d_m11(p)
    w3_ref = (w_gll[:, None, None] * w_gll[None, :, None] * w_gll[None, None, :]).ravel()

    # Reorder all mesh cells from Gmsh node order to tensor-product (k, j, i) order
    t2g = np.asarray(HEX_TENSOR_TO_GMSH[p], dtype=np.int64)
    cells_tensor = np.ascontiguousarray(mesh.cells[:, t2g], dtype=np.int64)

    # Remap curved equidistant Gmsh coordinates to exact collocated GLL nodes for p >= 3
    if p >= 3:
        xi_eq = np.linspace(-1.0, 1.0, p1)
        T_eq_to_gll, _ = _lagrange_1d_eval(xi_eq, xi_gll)
        nodes_gll = np.zeros_like(mesh.nodes)
        counts = np.zeros(len(mesh.nodes), dtype=np.int32)
        for start in range(0, len(cells_tensor), 512):
            c_blk = cells_tensor[start : start + 512]
            xyz_eq = mesh.nodes[c_blk].reshape(len(c_blk), p1, p1, p1, 3)
            xyz_g = _tensor_resample_3d(T_eq_to_gll, xyz_eq).reshape(-1, 3)
            np.add.at(nodes_gll, c_blk.ravel(), xyz_g)
            np.add.at(counts, c_blk.ravel(), 1)
        nodes_gll[counts > 0] /= counts[counts > 0, None]
        nodes_gll[counts == 0] = mesh.nodes[counts == 0]
    else:
        nodes_gll = mesh.nodes.copy()

    # Map Physical Volume tags -> region dicts
    regions = list(summary["all_regions"])
    tag_to_reg: dict[int, tuple[int, dict[str, Any]]] = {}
    for idx_r, reg in enumerate(regions):
        ptag = reg.get("physical_tag")
        if ptag is None:
            ptag = mesh.physical_tag(reg["name"], dim=3)
        tag_to_reg[int(ptag)] = (idx_r, reg)

    solid_cell_list: list[int] = []
    fluid_cell_list: list[int] = []
    s_reg_ids: list[int] = []
    s_reg_map: dict[int, int] = {}
    s_reg_D_list: list[np.ndarray] = []
    s_reg_Dv_list: list[np.ndarray] = []
    s_reg_has_visco: list[bool] = []
    s_cell_rho_list: list[float] = []
    s_cell_visco_list: list[int] = []
    f_inv_K_list: list[float] = []
    f_inv_rho_list: list[float] = []
    cell_reg_name = [""] * len(cells_tensor)

    for ci in range(len(cells_tensor)):
        ptag = int(mesh.cell_tags[ci])
        if ptag not in tag_to_reg:
            raise ValueError(f"3D hex cell {ci} references unknown Physical Group tag {ptag}")
        r_idx, reg = tag_to_reg[ptag]
        cell_reg_name[ci] = str(reg["name"])
        if reg.get("is_acoustic", False):
            fluid_cell_list.append(ci)
            rho_f = float(reg["rho"])
            K_f = float(reg["K"])
            f_inv_rho_list.append(1.0 / rho_f)
            f_inv_K_list.append(1.0 / K_f)
        else:
            solid_cell_list.append(ci)
            if r_idx not in s_reg_map:
                D21, Dv21, hv = _voigt21_from_region(reg)
                s_reg_map[r_idx] = len(s_reg_D_list)
                s_reg_D_list.append(D21)
                s_reg_Dv_list.append(Dv21)
                s_reg_has_visco.append(hv)
            loc_r = s_reg_map[r_idx]
            s_reg_ids.append(loc_r)
            s_cell_rho_list.append(float(reg["rho"]))
            s_cell_visco_list.append(1 if s_reg_has_visco[loc_r] else 0)

    solid_cells = np.asarray(solid_cell_list, dtype=np.int64)
    fluid_cells = np.asarray(fluid_cell_list, dtype=np.int64)
    n_nodes = len(nodes_gll)

    global_to_solid = np.full(n_nodes, -1, dtype=np.int64)
    if len(solid_cells) > 0:
        solid_node_ids = np.unique(cells_tensor[solid_cells].ravel()).astype(np.int64)
        global_to_solid[solid_node_ids] = np.arange(len(solid_node_ids), dtype=np.int64)
        s_conn = np.ascontiguousarray(global_to_solid[cells_tensor[solid_cells]], dtype=np.int32)
        s_nodes_gll = np.ascontiguousarray(nodes_gll[solid_node_ids], dtype=np.float64)
    else:
        solid_node_ids = np.empty(0, dtype=np.int64)
        s_conn = np.empty((0, p1**3), dtype=np.int32)
        s_nodes_gll = np.empty((0, 3), dtype=np.float64)

    global_to_fluid = np.full(n_nodes, -1, dtype=np.int64)
    if len(fluid_cells) > 0:
        fluid_node_ids = np.unique(cells_tensor[fluid_cells].ravel()).astype(np.int64)
        global_to_fluid[fluid_node_ids] = np.arange(len(fluid_node_ids), dtype=np.int64)
        f_conn = np.ascontiguousarray(global_to_fluid[cells_tensor[fluid_cells]], dtype=np.int32)
        f_nodes_gll = np.ascontiguousarray(nodes_gll[fluid_node_ids], dtype=np.float64)
    else:
        fluid_node_ids = np.empty(0, dtype=np.int64)
        f_conn = np.empty((0, p1**3), dtype=np.int32)
        f_nodes_gll = np.empty((0, 3), dtype=np.float64)

    s_cell_reg = np.asarray(s_reg_ids, dtype=np.int32)
    s_cell_rho = np.asarray(s_cell_rho_list, dtype=np.float64)
    s_cell_has_visco = np.asarray(s_cell_visco_list, dtype=np.int8)
    s_reg_D = (
        np.asarray(s_reg_D_list, dtype=np.float64)
        if s_reg_D_list
        else np.empty((0, 21), dtype=np.float64)
    )
    s_reg_Dv = (
        np.asarray(s_reg_Dv_list, dtype=np.float64)
        if s_reg_Dv_list
        else np.empty((0, 21), dtype=np.float64)
    )
    f_cell_inv_K = np.asarray(f_inv_K_list, dtype=np.float64)
    f_cell_inv_rho = np.asarray(f_inv_rho_list, dtype=np.float64)

    # Resolve sponge configuration and per-cell sponge flags before mass assembly
    region_name_to_tag = {str(reg["name"]): ptag for ptag, (_, reg) in tag_to_reg.items()}
    alpha_sp = float(cfg.get("absorb_alpha", 0.0) or 0.0)
    beta_sp = float(cfg.get("absorb_beta", 0.0) or 0.0)
    sponge_eval: Any | None = None
    sponge_tags: set[int] = set()
    if spec.sponge.kind == "none":
        alpha_sp = 0.0
        beta_sp = 0.0
    else:
        sponge_eval, sponge_tags = _build_sponge_evaluator_3d(spec.sponge, mesh, region_name_to_tag)

    if sponge_tags:
        s_cell_sponge = np.asarray(
            [1 if int(mesh.cell_tags[int(ci)]) in sponge_tags else 0 for ci in solid_cells],
            dtype=np.int8,
        )
        f_cell_sponge = np.asarray(
            [1 if int(mesh.cell_tags[int(ci)]) in sponge_tags else 0 for ci in fluid_cells],
            dtype=np.int8,
        )
    else:
        s_cell_sponge = np.ones(len(solid_cells), dtype=np.int8)
        f_cell_sponge = np.ones(len(fluid_cells), dtype=np.int8)

    # Assemble exact collocated GLL masses & certified curved-metric spectral bounds
    inv_sw = 1.0 / np.sqrt(w_gll)
    # 1D scaled GLL stiffness matrix K1 = D^T diag(w) D on [-1, 1]
    K1 = D_gll.T @ (w_gll[:, None] * D_gll)
    K1_s = (K1 * inv_sw[:, None]) * inv_sw[None, :]
    lam1d_gll = float(np.linalg.eigvalsh(0.5 * (K1_s + K1_s.T))[-1])

    mass_s = np.zeros(len(solid_node_ids), dtype=np.float64)
    mass_s_sponge = np.zeros(len(solid_node_ids), dtype=np.float64) if sponge_tags else None
    s_metric_bk = 0.0
    s_metric_bd_visco = 0.0
    if len(solid_cells) > 0:
        # Per-region Mandel max wave-speed squared (c_max^2 and c_visco_max^2)
        reg_c2 = np.zeros(len(s_reg_D), dtype=np.float64)
        reg_cv2 = np.zeros(len(s_reg_D), dtype=np.float64)
        for ri in range(len(s_reg_D)):
            C6 = voigt21_to_matrix(s_reg_D[ri])
            _, c_hi = mandel_speed_bounds_3d(C6, 1.0)
            reg_c2[ri] = c_hi * c_hi
            if np.any(s_reg_Dv[ri] != 0.0):
                Cv6 = voigt21_to_matrix(s_reg_Dv[ri])
                # Mandel max eigenvalue of Cv6
                m_sc = np.array([1.0, 1.0, 1.0, math.sqrt(2.0), math.sqrt(2.0), math.sqrt(2.0)])
                cv_m = (m_sc[:, None] * Cv6) * m_sc[None, :]
                reg_cv2[ri] = max(0.0, float(np.linalg.eigvalsh(0.5 * (cv_m + cv_m.T))[-1]))

        for start in range(0, len(s_conn), 256):
            end = min(len(s_conn), start + 256)
            c_blk = s_conn[start:end]
            xyz_b = s_nodes_gll[c_blk].reshape(end - start, p1, p1, p1, 3)
            _, det, invJ = _eval_hex_jacobian_batch(xyz_b, D_gll)
            if float(np.min(det)) <= 0.0 or not np.isfinite(det).all():
                raise ValueError(
                    f"Inverted or degenerate curved solid hex element (min detJ={float(np.min(det)):g})"
                )
            rho_b = s_cell_rho[start:end]
            m_loc = det.reshape(end - start, -1) * w3_ref[None, :] * rho_b[:, None]
            np.add.at(mass_s, c_blk.ravel(), m_loc.ravel())
            if mass_s_sponge is not None:
                sp_b = s_cell_sponge[start:end] != 0
                if np.any(sp_b):
                    np.add.at(mass_s_sponge, c_blk[sp_b].ravel(), m_loc[sp_b].ravel())

            # Certified metric upper bound: (det_max/det_min) * max_q ||invJ||_2^2 * (3 * lam1d) * c_max^2 / rho
            # Actually compute exact 3x3 spectral norm of G = invJ @ invJ^T for tightness!
            G = np.einsum("ekjiad,ekjibd->ekjiab", invJ, invJ)
            g_max = np.max(np.linalg.eigvalsh(G)[..., -1], axis=(1, 2, 3))
            det_flat = det.reshape(end - start, -1)
            det_ratio = np.max(det_flat, axis=1) / np.min(det_flat, axis=1)
            fac = det_ratio * g_max * (3.0 * lam1d_gll) / rho_b
            r_blk = s_cell_reg[start:end]
            s_metric_bk = max(s_metric_bk, float(np.max(fac * reg_c2[r_blk])))
            if np.any(reg_cv2[r_blk] > 0.0):
                s_metric_bd_visco = max(s_metric_bd_visco, float(np.max(fac * reg_cv2[r_blk])))

    mass_p = np.zeros(len(fluid_node_ids), dtype=np.float64)
    mass_p_sponge = np.zeros(len(fluid_node_ids), dtype=np.float64) if sponge_tags else None
    f_metric_bk = 0.0
    if len(fluid_cells) > 0:
        for start in range(0, len(f_conn), 256):
            end = min(len(f_conn), start + 256)
            c_blk = f_conn[start:end]
            xyz_b = f_nodes_gll[c_blk].reshape(end - start, p1, p1, p1, 3)
            _, det, invJ = _eval_hex_jacobian_batch(xyz_b, D_gll)
            if float(np.min(det)) <= 0.0 or not np.isfinite(det).all():
                raise ValueError(
                    f"Inverted or degenerate curved fluid hex element (min detJ={float(np.min(det)):g})"
                )
            ik_b = f_cell_inv_K[start:end]
            ir_b = f_cell_inv_rho[start:end]
            m_loc = det.reshape(end - start, -1) * w3_ref[None, :] * ik_b[:, None]
            np.add.at(mass_p, c_blk.ravel(), m_loc.ravel())
            if mass_p_sponge is not None:
                sp_b = f_cell_sponge[start:end] != 0
                if np.any(sp_b):
                    np.add.at(mass_p_sponge, c_blk[sp_b].ravel(), m_loc[sp_b].ravel())

            G = np.einsum("ekjiad,ekjibd->ekjiab", invJ, invJ)
            g_max = np.max(np.linalg.eigvalsh(G)[..., -1], axis=(1, 2, 3))
            det_flat = det.reshape(end - start, -1)
            det_ratio = np.max(det_flat, axis=1) / np.min(det_flat, axis=1)
            c2_f = ir_b / ik_b
            f_metric_bk = max(
                f_metric_bk, float(np.max(det_ratio * g_max * (3.0 * lam1d_gll) * c2_f))
            )

    inv_sqrt_ms = 1.0 / np.sqrt(mass_s) if len(mass_s) > 0 else np.empty(0, dtype=np.float64)
    inv_sqrt_mp = 1.0 / np.sqrt(mass_p) if len(mass_p) > 0 else np.empty(0, dtype=np.float64)

    # Sponge profiles at GLL nodes (alpha damping weighted by sponge-cell mass only)
    if sponge_eval is None:
        s_gamma = np.zeros(len(solid_node_ids), dtype=np.float64)
        f_gamma = np.zeros(len(fluid_node_ids), dtype=np.float64)
        s_gamma_alpha = s_gamma
        f_gamma_alpha = f_gamma
    else:
        if len(solid_node_ids) > 0:
            s_gamma = np.asarray(sponge_eval(s_nodes_gll), dtype=np.float64)
            if sponge_tags:
                assert mass_s_sponge is not None
                s_active = mass_s_sponge > 0.0
                s_gamma = np.where(s_active, s_gamma, 0.0)
                s_gamma_alpha = s_gamma * (mass_s_sponge / np.maximum(mass_s, 1e-300))
            else:
                s_gamma_alpha = s_gamma
        else:
            s_gamma = np.empty(0, dtype=np.float64)
            s_gamma_alpha = s_gamma
        if len(fluid_node_ids) > 0:
            f_gamma = np.asarray(sponge_eval(f_nodes_gll), dtype=np.float64)
            if sponge_tags:
                assert mass_p_sponge is not None
                f_active = mass_p_sponge > 0.0
                f_gamma = np.where(f_active, f_gamma, 0.0)
                f_gamma_alpha = f_gamma * (mass_p_sponge / np.maximum(mass_p, 1e-300))
            else:
                f_gamma_alpha = f_gamma
        else:
            f_gamma = np.empty(0, dtype=np.float64)
            f_gamma_alpha = f_gamma

    # Boundary conditions on tagged 2D quad facets
    solid_bc_map = {bc.physical_group: bc.kind for bc in spec.solid_boundaries}
    fluid_bc_map = {bc.physical_group: bc.kind for bc in spec.fluid_boundaries}
    q_t2g = np.asarray(QUAD_TENSOR_TO_GMSH[p], dtype=np.int64)
    facets_tensor = (
        np.ascontiguousarray(mesh.facets[:, q_t2g], dtype=np.int64)
        if len(mesh.facets) > 0
        else np.empty((0, p1 * p1), dtype=np.int64)
    )

    free_u = np.ones((len(solid_node_ids), 3), dtype=np.int8)
    for bname, bkind in solid_bc_map.items():
        if bkind == "periodic":
            raise ValueError(
                "Periodic boundaries are not supported on unstructured 3D meshes; "
                "use mesh.source='layered' for periodic 3D domains."
            )
        if bkind == "free":
            continue
        f_ids = mesh.facet_indices(bname)
        if len(f_ids) == 0:
            continue
        g_nodes = np.unique(facets_tensor[f_ids].ravel())
        s_loc = global_to_solid[g_nodes]
        s_loc = s_loc[s_loc >= 0]
        if len(s_loc) == 0:
            continue
        if bkind == "fixed":
            free_u[s_loc, :] = 0
        elif bkind == "roller_x":
            free_u[s_loc, 0] = 0
        elif bkind == "roller_y":
            free_u[s_loc, 1] = 0
        elif bkind == "roller_z":
            free_u[s_loc, 2] = 0
    has_s_dir = bool(len(free_u) > 0 and not np.all(free_u == 1))

    # Build facet -> adjacent fluid/solid cell lookups for radiation, interfaces, and source_region
    hex_faces = _hex_local_faces(p)
    fluid_face_map: dict[tuple[int, int, int, int], list[tuple[int, np.ndarray]]] = {}
    for fl_i in range(len(fluid_cells)):
        c_g = cells_tensor[fluid_cells[fl_i]]
        for c4, fg in hex_faces:
            key = tuple(sorted(int(c_g[k]) for k in c4))
            fluid_face_map.setdefault(key, []).append((fl_i, c_g[fg]))

    solid_face_cells: dict[tuple[int, int, int, int], list[int]] = {}
    for sl_i in range(len(solid_cells)):
        c_g = cells_tensor[solid_cells[sl_i]]
        for c4, _ in hex_faces:
            key = tuple(sorted(int(c_g[k]) for k in c4))
            solid_face_cells.setdefault(key, []).append(sl_i)

    free_p = np.ones(len(fluid_node_ids), dtype=np.int8)
    f_rad_raw = np.zeros(len(fluid_node_ids), dtype=np.float64)
    nonrigid_fluid_tags: dict[int, str] = {}
    for bname, bkind in fluid_bc_map.items():
        if bkind == "periodic":
            raise ValueError(
                "Periodic boundaries are not supported on unstructured 3D meshes; "
                "use mesh.source='layered' for periodic 3D domains."
            )
        if bkind == "rigid":
            continue
        btag = mesh.physical_tag(bname, dim=2)
        nonrigid_fluid_tags[btag] = bkind
        f_ids = mesh.facet_indices(bname)
        if len(f_ids) == 0:
            continue
        if bkind == "pressure_release":
            g_nodes = np.unique(facets_tensor[f_ids].ravel())
            f_loc = global_to_fluid[g_nodes]
            f_loc = f_loc[f_loc >= 0]
            free_p[f_loc] = 0
        elif bkind == "radiation":
            for fid in f_ids:
                fg = facets_tensor[fid].reshape(p1, p1)
                key = tuple(sorted((int(fg[0, 0]), int(fg[0, p]), int(fg[p, p]), int(fg[p, 0]))))
                adj_list = fluid_face_map.get(key)
                if not adj_list:
                    continue
                fl_i, _ = adj_list[0]
                inv_rho = float(f_cell_inv_rho[fl_i])
                inv_K = float(f_cell_inv_K[fl_i])
                c_f = math.sqrt(inv_rho / inv_K)
                # Radiation damping term in pressure PDE: (1/(rho_f c_f)) int p_t N_i dA
                n_area = _eval_quad_surface_normal_area(nodes_gll[fg], D_gll, w_gll)
                dA = np.linalg.norm(n_area, axis=-1)
                f_loc = global_to_fluid[fg.ravel()]
                np.add.at(f_rad_raw, f_loc, (inv_rho / c_f) * dA.ravel())

    f_rad_diag = np.where(free_p > 0, f_rad_raw / np.maximum(mass_p, 1e-300), 0.0)
    has_f_dir = bool(len(free_p) > 0 and not np.all(free_p == 1))
    has_f_rad = bool(len(f_rad_diag) > 0 and np.any(f_rad_diag > 0.0))

    # Topological curved 2D fluid-solid interface matching & exact GLL normals
    iface_accum: dict[tuple[int, int], np.ndarray] = {}
    if len(solid_cells) > 0 and len(fluid_cells) > 0:
        for sl_i in range(len(solid_cells)):
            c_g = cells_tensor[solid_cells[sl_i]]
            s_cent = np.mean(nodes_gll[c_g], axis=0)
            for c4, fg in hex_faces:
                key = tuple(sorted(int(c_g[k]) for k in c4))
                adj_list = fluid_face_map.get(key)
                if not adj_list:
                    continue
                fl_i, f_grid = adj_list[0]
                s_grid = c_g[fg]
                f_grid_aligned = _match_quad_face_orientation(nodes_gll, s_grid, nodes_gll, f_grid)
                f_cent = np.mean(nodes_gll[cells_tensor[fluid_cells[fl_i]]], axis=0)
                n_vec = _eval_quad_surface_normal_area(nodes_gll[s_grid], D_gll, w_gll)
                # Orient outward from solid into fluid: (f_cent - s_cent) . mean(n_vec) > 0
                if float(np.dot(f_cent - s_cent, np.sum(n_vec, axis=(0, 1)))) < 0.0:
                    n_vec = -n_vec
                s_loc_f = global_to_solid[s_grid.ravel()]
                f_loc_f = global_to_fluid[f_grid_aligned.ravel()]
                n_flat = n_vec.reshape(-1, 3)
                for k_n in range(len(s_loc_f)):
                    sn = int(s_loc_f[k_n])
                    fn = int(f_loc_f[k_n])
                    pair = (sn, fn)
                    if pair in iface_accum:
                        iface_accum[pair] += n_flat[k_n]
                    else:
                        iface_accum[pair] = n_flat[k_n].copy()

    if iface_accum:
        pairs = sorted(iface_accum.keys())
        iface_s_nodes = np.asarray([k[0] for k in pairs], dtype=np.int32)
        iface_f_nodes = np.asarray([k[1] for k in pairs], dtype=np.int32)
        if len(np.unique(iface_s_nodes)) != len(iface_s_nodes) or len(
            np.unique(iface_f_nodes)
        ) != len(iface_f_nodes):
            raise ValueError(
                "Nonconforming 3D fluid-solid interface: duplicate interface node mapping"
            )
        raw_c = np.asarray([iface_accum[k] for k in pairs], dtype=np.float64)
        # Mask constrained solid/fluid DOFs and apply energy scaling inv_sqrt_ms * inv_sqrt_mp
        mask_s = free_u[iface_s_nodes].astype(np.float64)
        mask_f = free_p[iface_f_nodes].astype(np.float64)[:, None]
        scale = (inv_sqrt_ms[iface_s_nodes] * inv_sqrt_mp[iface_f_nodes])[:, None]
        iface_c = np.ascontiguousarray(raw_c * mask_s * mask_f * scale, dtype=np.float64)
    else:
        iface_s_nodes = np.empty(0, dtype=np.int32)
        iface_f_nodes = np.empty(0, dtype=np.int32)
        iface_c = np.empty((0, 3), dtype=np.float64)

    # Filter boundary source facets against phase & excitation.source_region before resolving center
    src_kind_raw = str(cfg.get("source_kind", "traction")).strip().lower()
    src_f_ids: np.ndarray | None = None
    src_adj_cells: list[int] | None = None
    src_boundary_facets: np.ndarray | None = None
    if src_kind_raw in ("traction", "acoustic_pressure", "acoustic_normal_acceleration"):
        src_pg = _source_boundary_group_3d(cfg)
        if src_kind_raw in ("acoustic_pressure", "acoustic_normal_acceleration"):
            src_tag = mesh.physical_tag(src_pg, dim=2)
            conflict = nonrigid_fluid_tags.get(src_tag)
            if conflict is not None:
                raise ValueError(
                    f"A driven '{src_kind_raw}' 3D boundary ('{src_pg}') cannot also specify '{conflict}'"
                )
        raw_f_ids = mesh.facet_indices(src_pg)
        if len(raw_f_ids) == 0:
            raise ValueError(f"Source Physical Group '{src_pg}' has no 2D facets")
        target_reg = cfg.get("source_region")
        target_tag = None
        if target_reg is not None:
            if str(target_reg) not in region_name_to_tag:
                raise ValueError(f"Unknown excitation.source_region {target_reg!r}")
            target_tag = region_name_to_tag[str(target_reg)]
        is_solid_src = src_kind_raw == "traction"
        phase_cells = solid_cells if is_solid_src else fluid_cells
        kept_fids: list[int] = []
        kept_adj: list[int] = []
        for fid in raw_f_ids:
            fg = facets_tensor[int(fid)].reshape(p1, p1)
            key = tuple(sorted((int(fg[0, 0]), int(fg[0, p]), int(fg[p, p]), int(fg[p, 0]))))
            if is_solid_src:
                cand_loc = solid_face_cells.get(key)
            else:
                adj_f = fluid_face_map.get(key)
                cand_loc = [item[0] for item in adj_f] if adj_f else None
            if not cand_loc:
                continue
            matched_loc = -1
            for loc_ci in cand_loc:
                if (
                    target_tag is None
                    or int(mesh.cell_tags[int(phase_cells[loc_ci])]) == target_tag
                ):
                    matched_loc = loc_ci
                    break
            if matched_loc >= 0:
                kept_fids.append(int(fid))
                kept_adj.append(matched_loc)
        if not kept_fids:
            phase = "solid" if is_solid_src else "fluid"
            raise ValueError(
                f"3D Source Physical Group '{src_pg}' has no 2D facets adjacent to {phase} cells "
                "in the selected region"
            )
        src_f_ids = np.asarray(kept_fids, dtype=np.int64)
        src_adj_cells = kept_adj
        src_boundary_facets = mesh.facets[src_f_ids]

    # Unit-amplitude source forcing assembly (time-domain scaling applied by _precompute_source_table)
    cfg_resolved = _resolve_unstructured_source_3d(cfg, mesh, src_boundary_facets)
    src_kind = str(cfg_resolved["source_kind"]).strip().lower()
    raw_u = np.zeros((len(solid_node_ids), 3), dtype=np.float64)
    raw_p = np.zeros(len(fluid_node_ids), dtype=np.float64)
    pres_field: np.ndarray | None = None
    profile = str(cfg_resolved.get("spatial_profile") or "gaussian").strip().lower()
    width = float(cfg_resolved.get("excitation_width") or 0.0)
    sigma = width / 3.0 if width > 0.0 else 0.0
    piston_r = float(cfg_resolved.get("piston_radius") or 0.0)
    x_s = np.asarray(cfg_resolved["source_center"], dtype=np.float64)

    def _spatial_env(pts: np.ndarray) -> np.ndarray:
        if profile == "uniform":
            return np.ones(len(pts), dtype=np.float64)
        if profile == "line_z":
            if sigma <= 0.0:
                return np.ones(len(pts), dtype=np.float64)
            d2 = (pts[:, 0] - x_s[0]) ** 2 + (pts[:, 1] - x_s[1]) ** 2
            return np.exp(-0.5 * d2 / (sigma * sigma))
        if profile == "piston":
            r = np.linalg.norm(pts - x_s[None, :], axis=1)
            if piston_r <= 0.0:
                raise ValueError("spatial_profile='piston' requires positive piston_radius")
            edge = max(0.05 * piston_r, 1e-12)
            t = np.clip((r - (piston_r - edge)) / edge, 0.0, 1.0)
            return np.where(
                r <= piston_r - edge,
                1.0,
                np.where(r >= piston_r, 0.0, 1.0 - t * t * (3.0 - 2.0 * t)),
            )
        if sigma <= 0.0:
            return np.ones(len(pts), dtype=np.float64)
        r2 = np.sum((pts - x_s[None, :]) ** 2, axis=1)
        return np.exp(-0.5 * r2 / (sigma * sigma))

    if src_kind == "acoustic_volume":
        if len(fluid_cells) == 0:
            raise ValueError("acoustic_volume source requires a fluid region")
        target_reg = cfg_resolved.get("source_region")
        target_tag = mesh.physical_tag(str(target_reg), dim=3) if target_reg else None
        norm_g = (
            (1.0 / ((2.0 * math.pi * sigma * sigma) ** 1.5))
            if (profile == "gaussian" and sigma > 0.0)
            else 1.0
        )
        f_sel = (
            np.flatnonzero(mesh.cell_tags[fluid_cells] == target_tag)
            if target_tag is not None
            else np.arange(len(fluid_cells), dtype=np.int64)
        )
        for start in range(0, len(f_sel), 256):
            c_blk = f_conn[f_sel[start : start + 256]]
            xyz_b = f_nodes_gll[c_blk].reshape(len(c_blk), p1, p1, p1, 3)
            _, det, _ = _eval_hex_jacobian_batch(xyz_b, D_gll)
            dV = det.reshape(len(c_blk), -1) * w3_ref[None, :]
            pts = f_nodes_gll[c_blk].reshape(-1, 3)
            g_val = norm_g * _spatial_env(pts)
            np.add.at(raw_p, c_blk.ravel(), g_val * dV.ravel())
    elif src_kind == "traction":
        orient = str(cfg_resolved.get("source_orientation") or "global").strip().lower()
        fdir = np.array(
            [
                float(cfg_resolved.get("source_fx", 0.0)),
                float(cfg_resolved.get("source_fy", -1.0)),
                float(cfg_resolved.get("source_fz", 0.0)),
            ],
            dtype=np.float64,
        )
        fnorm = float(np.linalg.norm(fdir))
        if fnorm > 0.0:
            fdir /= fnorm
        assert src_f_ids is not None and src_adj_cells is not None
        for fid, sl_i in zip(src_f_ids, src_adj_cells, strict=True):
            fg = facets_tensor[int(fid)].reshape(p1, p1)
            pts = nodes_gll[fg].reshape(-1, 3)
            n_area = _eval_quad_surface_normal_area(nodes_gll[fg], D_gll, w_gll).reshape(-1, 3)
            dA = np.linalg.norm(n_area, axis=1)
            if orient in ("normal", "inward_normal"):
                s_cent = np.mean(s_nodes_gll[s_conn[sl_i]], axis=0)
                if float(np.dot(np.mean(pts, axis=0) - s_cent, np.sum(n_area, axis=0))) < 0.0:
                    n_area = -n_area
                dir_pts = n_area / np.maximum(dA[:, None], 1e-300)
                if orient == "inward_normal":
                    dir_pts = -dir_pts
            else:
                dir_pts = np.broadcast_to(fdir[None, :], (len(pts), 3))
            g_val = _spatial_env(pts)
            s_loc = global_to_solid[fg.ravel()]
            valid = s_loc >= 0
            if np.any(valid):
                w_loc = g_val[valid] * dA[valid]
                for comp in range(3):
                    np.add.at(raw_u[:, comp], s_loc[valid], w_loc * dir_pts[valid, comp])
    elif src_kind == "body_force":
        fdir = np.array(
            [
                float(cfg_resolved.get("source_fx", 0.0)),
                float(cfg_resolved.get("source_fy", -1.0)),
                float(cfg_resolved.get("source_fz", 0.0)),
            ],
            dtype=np.float64,
        )
        fnorm = float(np.linalg.norm(fdir))
        if fnorm > 0.0:
            fdir /= fnorm
        target_reg = cfg_resolved.get("source_region")
        target_tag = mesh.physical_tag(str(target_reg), dim=3) if target_reg else None
        norm_g = (
            (1.0 / ((2.0 * math.pi * sigma * sigma) ** 1.5))
            if (profile == "gaussian" and sigma > 0.0)
            else 1.0
        )
        load_s = np.zeros(len(solid_node_ids), dtype=np.float64)
        s_sel = (
            np.flatnonzero(mesh.cell_tags[solid_cells] == target_tag)
            if target_tag is not None
            else np.arange(len(solid_cells), dtype=np.int64)
        )
        for start in range(0, len(s_sel), 256):
            c_blk = s_conn[s_sel[start : start + 256]]
            xyz_b = s_nodes_gll[c_blk].reshape(len(c_blk), p1, p1, p1, 3)
            _, det, _ = _eval_hex_jacobian_batch(xyz_b, D_gll)
            dV = det.reshape(len(c_blk), -1) * w3_ref[None, :]
            pts = s_nodes_gll[c_blk].reshape(-1, 3)
            g_val = norm_g * _spatial_env(pts)
            np.add.at(load_s, c_blk.ravel(), g_val * dV.ravel())
        if profile == "uniform" and float(np.sum(load_s)) > 0.0:
            load_s /= float(np.sum(load_s))
        for comp in range(3):
            raw_u[:, comp] += load_s * fdir[comp]
    elif src_kind == "acoustic_normal_acceleration":
        assert src_f_ids is not None
        for fid in src_f_ids:
            fg = facets_tensor[int(fid)].reshape(p1, p1)
            pts = nodes_gll[fg].reshape(-1, 3)
            n_area = _eval_quad_surface_normal_area(nodes_gll[fg], D_gll, w_gll)
            dA = np.linalg.norm(n_area, axis=-1).ravel()
            g_val = _spatial_env(pts)
            f_loc = global_to_fluid[fg.ravel()]
            valid = f_loc >= 0
            if np.any(valid):
                np.add.at(raw_p, f_loc[valid], g_val[valid] * dA[valid])
    elif src_kind == "acoustic_pressure":
        pg = str(cfg_resolved["source_physical_group"])
        assert src_f_ids is not None
        g_nodes = np.unique(facets_tensor[src_f_ids].ravel())
        f_loc = global_to_fluid[g_nodes]
        f_loc = f_loc[f_loc >= 0]
        pres_field = np.zeros(len(fluid_node_ids), dtype=np.float64)
        pres_field[f_loc] = _spatial_env(f_nodes_gll[f_loc])
        if np.any(free_p[f_loc] == 0):
            raise ValueError(
                f"Driven acoustic_pressure boundary '{pg}' shares nodes with a pressure_release boundary"
            )
        free_p[f_loc] = 0
        has_f_dir = True
        f_rad_diag = np.where(free_p > 0, f_rad_diag, 0.0)
        has_f_rad = bool(len(f_rad_diag) > 0 and np.any(f_rad_diag > 0.0))
        # Re-mask interface coupling for newly constrained fluid nodes & lift -C * p_D to solid
        if len(iface_s_nodes) > 0:
            for sn, fn in zip(iface_s_nodes, iface_f_nodes, strict=True):
                pf_val = float(pres_field[int(fn)])
                if pf_val != 0.0:
                    raw_c_k = iface_accum[(int(sn), int(fn))]
                    raw_u[int(sn)] -= raw_c_k * pf_val
            mask_f_new = free_p[iface_f_nodes].astype(np.float64)[:, None]
            iface_c = np.ascontiguousarray(iface_c * mask_f_new, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported source_kind {src_kind!r} on 3D curved hex model")

    if not ((len(free_u) > 0 and np.any(free_u != 0)) or (len(free_p) > 0 and np.any(free_p != 0))):
        raise ValueError("Boundary conditions constrain all 3D degrees of freedom")

    load_u1 = load_u2 = load_u3 = None
    if len(solid_node_ids) > 0:
        lu = raw_u * free_u.astype(np.float64) * inv_sqrt_ms[:, None]
        if np.any(lu[:, 0] != 0.0):
            load_u1 = np.ascontiguousarray(lu[:, 0], dtype=np.float64)
        if np.any(lu[:, 1] != 0.0):
            load_u2 = np.ascontiguousarray(lu[:, 1], dtype=np.float64)
        if np.any(lu[:, 2] != 0.0):
            load_u3 = np.ascontiguousarray(lu[:, 2], dtype=np.float64)

    load_p0: np.ndarray | None = None
    load_dp: np.ndarray | None = None
    if len(fluid_node_ids) > 0:
        if pres_field is not None:
            # Dirichlet lifting: -K_p p_D -> load_p0; +D_p p_D -> load_dp (src_table col 1 is -amp*g')
            kp_pd = _apply_uhex_fluid_op_cpu_raw(
                f_nodes_gll,
                f_conn,
                f_cell_inv_rho,
                f_gamma,
                p,
                D_gll,
                w_gll,
                pres_field,
                include_k=True,
                include_d=False,
                beta_sp=beta_sp,
            )
            lp0 = (-kp_pd * free_p.astype(np.float64)) * inv_sqrt_mp
            if np.any(lp0 != 0.0):
                load_p0 = np.ascontiguousarray(lp0, dtype=np.float64)
            if beta_sp > 0.0 and np.any(f_cell_sponge != 0) and np.any(f_gamma > 0.0):
                dp_pd = _apply_uhex_fluid_op_cpu_raw(
                    f_nodes_gll,
                    f_conn,
                    f_cell_inv_rho,
                    f_gamma,
                    p,
                    D_gll,
                    w_gll,
                    pres_field,
                    include_k=False,
                    include_d=True,
                    beta_sp=beta_sp,
                    f_cell_sponge=f_cell_sponge,
                )
                ldp = (dp_pd * free_p.astype(np.float64)) * inv_sqrt_mp
                if np.any(ldp != 0.0):
                    load_dp = np.ascontiguousarray(ldp, dtype=np.float64)
        else:
            lp = (raw_p * free_p.astype(np.float64)) * inv_sqrt_mp
            if np.any(lp != 0.0):
                load_p0 = np.ascontiguousarray(lp, dtype=np.float64)

    # Sensors & layout (filter candidate cells by sensors.region and record per-sensor true region)
    observable = str(spec.sensors.observable)
    if observable == "auto":
        on_fluid = len(solid_cells) == 0
        if spec.sensors.region is not None:
            if str(spec.sensors.region) not in region_name_to_tag:
                raise ValueError(f"Unknown sensors.region {spec.sensors.region!r}")
            sel_tag = region_name_to_tag[str(spec.sensors.region)]
            on_fluid = bool(tag_to_reg[sel_tag][1].get("is_acoustic", False))
        observable = "pressure" if on_fluid else "displacement"
    sensor_coords = np.asarray(spec.sensors.coords, dtype=np.float64).reshape(-1, 3)

    is_fluid_obs = observable in ("pressure", "particle_velocity")
    if is_fluid_obs:
        if len(fluid_cells) == 0 and len(sensor_coords) > 0:
            raise ValueError(
                f"sensor_observable='{observable}' requires at least one acoustic fluid region"
            )
        cand_idx = np.arange(len(fluid_cells), dtype=np.int64)
        if spec.sensors.region is not None:
            if str(spec.sensors.region) not in region_name_to_tag:
                raise ValueError(f"Unknown sensors.region {spec.sensors.region!r}")
            sel_tag = region_name_to_tag[str(spec.sensors.region)]
            cand_idx = cand_idx[mesh.cell_tags[fluid_cells] == sel_tag]
            if len(cand_idx) == 0 and len(sensor_coords) > 0:
                raise ValueError(
                    f"sensors.region='{spec.sensors.region}' has no matching fluid cells for "
                    f"observable='{observable}'"
                )
        sens_nodes, sens_w, sens_dwx, sens_dwy, sens_dwz, matched_sub = _locate_sensors_hex3d(
            f_nodes_gll,
            f_conn[cand_idx],
            p,
            sensor_coords,
            cell_inv_rho=f_cell_inv_rho[cand_idx] if observable == "particle_velocity" else None,
        )
        matched_global = fluid_cells[cand_idx[matched_sub]]
    else:
        if len(solid_cells) == 0 and len(sensor_coords) > 0:
            raise ValueError(f"sensor_observable='{observable}' requires at least one solid region")
        cand_idx = np.arange(len(solid_cells), dtype=np.int64)
        if spec.sensors.region is not None:
            if str(spec.sensors.region) not in region_name_to_tag:
                raise ValueError(f"Unknown sensors.region {spec.sensors.region!r}")
            sel_tag = region_name_to_tag[str(spec.sensors.region)]
            cand_idx = cand_idx[mesh.cell_tags[solid_cells] == sel_tag]
            if len(cand_idx) == 0 and len(sensor_coords) > 0:
                raise ValueError(
                    f"sensors.region='{spec.sensors.region}' has no matching solid cells for "
                    f"observable='{observable}'"
                )
        sens_nodes, sens_w, sens_dwx, sens_dwy, sens_dwz, matched_sub = _locate_sensors_hex3d(
            s_nodes_gll, s_conn[cand_idx], p, sensor_coords, cell_inv_rho=None
        )
        matched_global = solid_cells[cand_idx[matched_sub]]

    if len(matched_global) > 0:
        sensor_tags = mesh.cell_tags[matched_global]
        sensor_regions = [str(tag_to_reg[int(t)][1]["name"]) for t in sensor_tags]
        if np.all(sensor_tags == sensor_tags[0]):
            sens_reg_dict = tag_to_reg[int(sensor_tags[0])][1]
        else:
            sens_reg_dict = {"name": "multiple"}
    else:
        sensor_regions = []
        if spec.sensors.region is not None:
            sens_reg_dict = tag_to_reg[region_name_to_tag[str(spec.sensors.region)]][1]
        else:
            sens_reg_dict = next(
                (r for r in regions if bool(r.get("is_acoustic", False)) == is_fluid_obs),
                regions[0],
            )

    f0 = float(cfg_resolved["f_center"])
    mesh_freq = float(cfg_resolved.get("max_frequency") or 3.0 * f0)
    bbox = mesh.quality.bbox
    plate_len = max(bbox[1] - bbox[0], bbox[3] - bbox[2], bbox[5] - bbox[4])
    duration = (
        float(cfg_resolved["duration"])
        if cfg_resolved.get("duration") is not None
        else float(10.0 / f0)
    )
    layout = UnstructuredLayout(
        duration=duration,
        mesh_frequency=mesh_freq,
        plate_length=plate_len,
        h_min=mesh.quality.h_min,
        h_max=mesh.quality.h_max,
    )
    load_y = float(cfg_resolved["source_center"][1])

    sens_pres_val = sens_pres_grad_x = sens_pres_grad_y = sens_pres_grad_z = None
    if pres_field is not None and is_fluid_obs and len(sensor_coords) > 0:
        if observable == "pressure":
            sens_pres_val = np.sum(sens_w * pres_field[sens_nodes], axis=1)
        else:
            assert sens_dwx is not None and sens_dwy is not None and sens_dwz is not None
            pf = pres_field[sens_nodes]
            sens_pres_grad_x = np.sum(sens_dwx * pf, axis=1)
            sens_pres_grad_y = np.sum(sens_dwy * pf, axis=1)
            sens_pres_grad_z = np.sum(sens_dwz * pf, axis=1)

    # Greedy cell coloring for zero-atomic CUDA execution
    s_color_cells = _greedy_color_cells(s_conn, len(solid_node_ids))
    f_color_cells = _greedy_color_cells(f_conn, len(fluid_node_ids))

    solid_has_damping = bool(
        len(solid_cells) > 0
        and (
            np.any(s_cell_has_visco != 0)
            or (alpha_sp > 0.0 and np.any(s_gamma_alpha > 0.0))
            or (beta_sp > 0.0 and np.any(s_cell_sponge != 0) and np.any(s_gamma > 0.0))
        )
    )
    fluid_has_damping = bool(
        len(fluid_cells) > 0
        and (
            has_f_rad
            or (alpha_sp > 0.0 and np.any(f_gamma_alpha > 0.0))
            or (beta_sp > 0.0 and np.any(f_cell_sponge != 0) and np.any(f_gamma > 0.0))
        )
    )

    return UnstructuredHexModel3D(
        cfg=dict(cfg_resolved),
        summary=dict(summary),
        spec=spec,
        mesh=mesh,
        layout=layout,
        dim=3,
        degree=p,
        quadrature="gll",
        field_layout=True,
        load_y=load_y,
        nodes_gll=nodes_gll,
        cells_tensor=cells_tensor,
        solid_cells=solid_cells,
        fluid_cells=fluid_cells,
        solid_node_ids=solid_node_ids,
        fluid_node_ids=fluid_node_ids,
        global_to_solid=global_to_solid,
        global_to_fluid=global_to_fluid,
        s_conn=s_conn,
        f_conn=f_conn,
        s_nodes_gll=s_nodes_gll,
        f_nodes_gll=f_nodes_gll,
        s_color_cells=s_color_cells,
        f_color_cells=f_color_cells,
        mass_s=mass_s,
        mass_p=mass_p,
        inv_sqrt_ms=inv_sqrt_ms,
        inv_sqrt_mp=inv_sqrt_mp,
        s_cell_reg=s_cell_reg,
        s_cell_rho=s_cell_rho,
        s_reg_D=s_reg_D,
        s_reg_Dv=s_reg_Dv,
        s_cell_has_visco=s_cell_has_visco,
        f_cell_inv_K=f_cell_inv_K,
        f_cell_inv_rho=f_cell_inv_rho,
        free_u=free_u,
        free_p=free_p,
        has_s_dir=has_s_dir,
        has_f_dir=has_f_dir,
        f_rad_diag=f_rad_diag,
        has_f_rad=has_f_rad,
        alpha_sp=alpha_sp,
        beta_sp=beta_sp,
        s_gamma=s_gamma,
        f_gamma=f_gamma,
        s_gamma_alpha=s_gamma_alpha,
        f_gamma_alpha=f_gamma_alpha,
        s_cell_sponge=s_cell_sponge,
        f_cell_sponge=f_cell_sponge,
        solid_has_damping=solid_has_damping,
        fluid_has_damping=fluid_has_damping,
        iface_s_nodes=iface_s_nodes,
        iface_f_nodes=iface_f_nodes,
        iface_c=iface_c,
        load_u1=load_u1,
        load_u2=load_u2,
        load_u3=load_u3,
        load_p0=load_p0,
        load_dp=load_dp,
        pres_field=pres_field,
        sensor_coords=sensor_coords,
        sensor_x=sensor_coords[:, 0].copy(),
        sensor_y=sensor_coords[:, 1].copy(),
        sensor_z=sensor_coords[:, 2].copy(),
        sensor_regions=sensor_regions,
        sensor_region=sens_reg_dict,
        observable=observable,
        sens_nodes=sens_nodes,
        sens_w=sens_w,
        sens_dwx=sens_dwx,
        sens_dwy=sens_dwy,
        sens_dwz=sens_dwz,
        sens_pres_val=sens_pres_val,
        sens_pres_grad_x=sens_pres_grad_x,
        sens_pres_grad_y=sens_pres_grad_y,
        sens_pres_grad_z=sens_pres_grad_z,
        _s_metric_bk=s_metric_bk,
        _s_metric_bd_visco=s_metric_bd_visco,
        _f_metric_bk=f_metric_bk,
    )


def unstructured_hex3d_bounds(model: UnstructuredHexModel3D) -> dict[str, float]:
    """Certified Proposition 1/2 spectral upper bounds for curved 3D GLL hexahedra."""
    bk_s = float(model._s_metric_bk)
    bk_p = float(model._f_metric_bk)
    gs_a_max = float(np.max(model.s_gamma_alpha)) if len(model.s_gamma_alpha) > 0 else 0.0
    gs_b_max = (
        float(np.max(model.s_gamma))
        if (len(model.s_gamma) > 0 and np.any(model.s_cell_sponge != 0))
        else 0.0
    )
    gf_a_max = float(np.max(model.f_gamma_alpha)) if len(model.f_gamma_alpha) > 0 else 0.0
    gf_b_max = (
        float(np.max(model.f_gamma))
        if (len(model.f_gamma) > 0 and np.any(model.f_cell_sponge != 0))
        else 0.0
    )
    bd_s = (
        float(model._s_metric_bd_visco)
        + gs_a_max * model.alpha_sp
        + gs_b_max * model.beta_sp * bk_s
    )
    rad_max = float(np.max(model.f_rad_diag)) if model.has_f_rad else 0.0
    bd_p = rad_max + gf_a_max * model.alpha_sp + gf_b_max * model.beta_sp * bk_p
    g_c = float(np.max(np.linalg.norm(model.iface_c, axis=1))) if model.n_ifaces > 0 else 0.0
    k_max = max(bk_s, bk_p)
    d_max = max(bd_s, bd_p)
    radius = coupled_spectral_radius(k_max, d_max, g_c)
    dt_limit = float(RK4_STABILITY_RADIUS / radius) if radius > 0.0 else float("inf")
    return {
        "stiffness": k_max,
        "stiffness_solid": bk_s,
        "stiffness_fluid": bk_p,
        "damping": d_max,
        "damping_solid": bd_s,
        "damping_fluid": bd_p,
        "coupling": g_c,
        "radius": radius,
        "dt_limit": dt_limit,
    }


# ---------------------------------------------------------------------------
# Vectorized NumPy CPU Physical Element Operators (Reference Oracle)
# ---------------------------------------------------------------------------
def _apply_voigt21_batch(D: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Apply symmetric 21-Voigt ``D (E, 21)`` to strain ``e (E, k, j, i, 6)``."""
    e0, e1, e2, e3, e4, e5 = (e[..., m] for m in range(6))
    d = [D[:, m][:, None, None, None] for m in range(21)]
    s0 = d[0] * e0 + d[1] * e1 + d[2] * e2 + d[3] * e3 + d[4] * e4 + d[5] * e5
    s1 = d[1] * e0 + d[6] * e1 + d[7] * e2 + d[8] * e3 + d[9] * e4 + d[10] * e5
    s2 = d[2] * e0 + d[7] * e1 + d[11] * e2 + d[12] * e3 + d[13] * e4 + d[14] * e5
    s3 = d[3] * e0 + d[8] * e1 + d[12] * e2 + d[15] * e3 + d[16] * e4 + d[17] * e5
    s4 = d[4] * e0 + d[9] * e1 + d[13] * e2 + d[16] * e3 + d[18] * e4 + d[19] * e5
    s5 = d[5] * e0 + d[10] * e1 + d[14] * e2 + d[17] * e3 + d[19] * e4 + d[20] * e5
    return np.stack([s0, s1, s2, s3, s4, s5], axis=-1)


def _apply_uhex_solid_op_cpu(
    m: UnstructuredHexModel3D,
    u1: np.ndarray,
    u2: np.ndarray,
    u3: np.ndarray,
    *,
    include_k: bool,
    include_d: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate physical ``K_s u`` and/or ``D_s v`` (visco + beta sponge; alpha added nodally)."""
    n_s = m.n_solid_nodes
    r1 = np.zeros(n_s, dtype=np.float64)
    r2 = np.zeros(n_s, dtype=np.float64)
    r3 = np.zeros(n_s, dtype=np.float64)
    if len(m.s_conn) == 0:
        return r1, r2, r3
    p1 = m.degree + 1
    _, w1, D = _gll_1d_m11(m.degree)
    w3 = w1[:, None, None] * w1[None, :, None] * w1[None, None, :]

    for start in range(0, len(m.s_conn), 256):
        end = min(len(m.s_conn), start + 256)
        c_blk = m.s_conn[start:end]
        e_len = end - start
        xyz = m.s_nodes_gll[c_blk].reshape(e_len, p1, p1, p1, 3)
        _, det, invJ = _eval_hex_jacobian_batch(xyz, D)
        u_blk = np.stack([u1[c_blk], u2[c_blk], u3[c_blk]], axis=-1).reshape(e_len, p1, p1, p1, 3)

        # Reference derivatives du/dxi, du/deta, du/dzeta
        du_xi = np.einsum("ia,ekjad->ekjid", D, u_blk)
        du_et = np.einsum("jb,ekbid->ekjid", D, u_blk)
        du_ze = np.einsum("kc,ecjid->ekjid", D, u_blk)
        du_ref = np.stack([du_xi, du_et, du_ze], axis=-1)  # (E, k, j, i, comp, ref)
        # Physical gradient: grad[comp, phys] = sum_ref du_ref[comp, ref] * invJ[ref, phys]
        g = np.einsum("ekjica,ekjiap->ekjicp", du_ref, invJ)
        eps = np.stack(
            [
                g[..., 0, 0],
                g[..., 1, 1],
                g[..., 2, 2],
                g[..., 1, 2] + g[..., 2, 1],
                g[..., 0, 2] + g[..., 2, 0],
                g[..., 0, 1] + g[..., 1, 0],
            ],
            axis=-1,
        )

        r_blk = m.s_cell_reg[start:end]
        sig = np.zeros_like(eps)
        if include_k:
            sig += _apply_voigt21_batch(m.s_reg_D[r_blk], eps)
        if include_d:
            if np.any(m.s_cell_has_visco[start:end] != 0):
                sig += _apply_voigt21_batch(m.s_reg_Dv[r_blk], eps)
            if m.beta_sp > 0.0:
                sp_blk = m.s_cell_sponge[start:end]
                if np.any(sp_blk != 0):
                    gam = m.s_gamma[c_blk].reshape(e_len, p1, p1, p1) * sp_blk[:, None, None, None]
                    if np.any(gam > 0.0):
                        sig += (m.beta_sp * gam[..., None]) * _apply_voigt21_batch(
                            m.s_reg_D[r_blk], eps
                        )

        # Cauchy stress tensor S[comp, phys]
        S = np.empty_like(g)
        S[..., 0, 0] = sig[..., 0]
        S[..., 1, 1] = sig[..., 1]
        S[..., 2, 2] = sig[..., 2]
        S[..., 1, 2] = S[..., 2, 1] = sig[..., 3]
        S[..., 0, 2] = S[..., 2, 0] = sig[..., 4]
        S[..., 0, 1] = S[..., 1, 0] = sig[..., 5]

        # Pullback: P[comp, ref] = w3 * det * sum_phys S[comp, phys] * invJ[ref, phys]
        wdet = (det * w3[None, :, :, :])[..., None, None]
        P = wdet * np.einsum("ekjicp,ekjiap->ekjica", S, invJ)
        # Divergence transpose via D^T along each reference axis
        f_loc = (
            np.einsum("ai,ekjac->ekjic", D, P[..., 0])
            + np.einsum("bj,ekbic->ekjic", D, P[..., 1])
            + np.einsum("dk,edjic->ekjic", D, P[..., 2])
        )
        flat_n = c_blk.ravel()
        f_flat = f_loc.reshape(-1, 3)
        np.add.at(r1, flat_n, f_flat[:, 0])
        np.add.at(r2, flat_n, f_flat[:, 1])
        np.add.at(r3, flat_n, f_flat[:, 2])
    return r1, r2, r3


def _apply_uhex_fluid_op_cpu_raw(
    f_nodes_gll: np.ndarray,
    f_conn: np.ndarray,
    f_cell_inv_rho: np.ndarray,
    f_gamma: np.ndarray,
    degree: int,
    D: np.ndarray,
    w1: np.ndarray,
    p_phys: np.ndarray,
    *,
    include_k: bool,
    include_d: bool,
    beta_sp: float,
    f_cell_sponge: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate physical ``K_p p`` and/or beta-sponge ``D_p w`` on curved 3D GLL hexes."""
    n_f = len(f_nodes_gll)
    rp = np.zeros(n_f, dtype=np.float64)
    if len(f_conn) == 0:
        return rp
    p1 = degree + 1
    w3 = w1[:, None, None] * w1[None, :, None] * w1[None, None, :]

    for start in range(0, len(f_conn), 256):
        end = min(len(f_conn), start + 256)
        c_blk = f_conn[start:end]
        e_len = end - start
        xyz = f_nodes_gll[c_blk].reshape(e_len, p1, p1, p1, 3)
        _, det, invJ = _eval_hex_jacobian_batch(xyz, D)
        p_b = p_phys[c_blk].reshape(e_len, p1, p1, p1)
        dp_xi = np.einsum("ia,ekja->ekji", D, p_b)
        dp_et = np.einsum("jb,ekbi->ekji", D, p_b)
        dp_ze = np.einsum("kc,ecji->ekji", D, p_b)
        dp_ref = np.stack([dp_xi, dp_et, dp_ze], axis=-1)
        gp = np.einsum("ekjia,ekjiap->ekjip", dp_ref, invJ)

        coeff = np.zeros((e_len, p1, p1, p1), dtype=np.float64)
        ir = f_cell_inv_rho[start:end][:, None, None, None]
        if include_k:
            coeff += ir
        if include_d and beta_sp > 0.0:
            if f_cell_sponge is None:
                coeff += (beta_sp * ir) * f_gamma[c_blk].reshape(e_len, p1, p1, p1)
            else:
                sp_blk = f_cell_sponge[start:end]
                if np.any(sp_blk != 0):
                    coeff += (
                        (beta_sp * ir)
                        * f_gamma[c_blk].reshape(e_len, p1, p1, p1)
                        * sp_blk[:, None, None, None]
                    )
        if not np.any(coeff != 0.0):
            continue
        Q = (det * w3[None, :, :, :] * coeff)[..., None] * np.einsum(
            "ekjip,ekjiap->ekjia", gp, invJ
        )
        f_loc = (
            np.einsum("ai,ekja->ekji", D, Q[..., 0])
            + np.einsum("bj,ekbi->ekji", D, Q[..., 1])
            + np.einsum("ck,ecji->ekji", D, Q[..., 2])
        )
        np.add.at(rp, c_blk.ravel(), f_loc.ravel())
    return rp


# ---------------------------------------------------------------------------
# Vectorized NumPy CPU Executor
# ---------------------------------------------------------------------------
class UnstructuredHexCPUExecutor3D:
    """Pure-NumPy CPU executor for curved unstructured 3D GLL hexahedra (``Q1-Q4``)."""

    def __init__(self, model: UnstructuredHexModel3D, precision: str = "double") -> None:
        self.model = model
        prec = _normalize_precision(precision)
        self.dtype = np.dtype(np.float32 if prec == "single" else np.float64)
        self.precision = prec
        self.engine_name = "matrix_free_uhex_cpu_3d"
        self.used_cuda_graphs = False
        _, self._w1, self._D = _gll_1d_m11(model.degree)

    def _stage_rhs(
        self,
        u1: np.ndarray | None,
        u2: np.ndarray | None,
        u3: np.ndarray | None,
        v1: np.ndarray | None,
        v2: np.ndarray | None,
        v3: np.ndarray | None,
        p: np.ndarray | None,
        w: np.ndarray | None,
        s_row: np.ndarray,
        *,
        ph_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
        ph_t_idx: int = 0,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        m = self.model
        dt_t = self.dtype
        a1 = a2 = a3 = ap = None
        if m.n_solid_nodes > 0:
            assert u1 is not None and u2 is not None and u3 is not None
            assert v1 is not None and v2 is not None and v3 is not None
            inv_s = m.inv_sqrt_ms
            fm = m.free_u.astype(np.float64)
            u1_p = u1.astype(np.float64) * fm[:, 0] * inv_s
            u2_p = u2.astype(np.float64) * fm[:, 1] * inv_s
            u3_p = u3.astype(np.float64) * fm[:, 2] * inv_s
            r1, r2, r3 = _apply_uhex_solid_op_cpu(
                m, u1_p, u2_p, u3_p, include_k=True, include_d=False
            )
            has_s_nondiag = bool(
                np.any(m.s_cell_has_visco != 0)
                or (m.beta_sp > 0.0 and np.any(m.s_cell_sponge != 0) and np.any(m.s_gamma > 0.0))
            )
            if has_s_nondiag:
                v1_p = v1.astype(np.float64) * fm[:, 0] * inv_s
                v2_p = v2.astype(np.float64) * fm[:, 1] * inv_s
                v3_p = v3.astype(np.float64) * fm[:, 2] * inv_s
                d1, d2, d3 = _apply_uhex_solid_op_cpu(
                    m, v1_p, v2_p, v3_p, include_k=False, include_d=True
                )
                r1 += d1
                r2 += d2
                r3 += d3
            a1 = (-r1 * inv_s).astype(dt_t)
            a2 = (-r2 * inv_s).astype(dt_t)
            a3 = (-r3 * inv_s).astype(dt_t)
            if m.alpha_sp > 0.0 and np.any(m.s_gamma_alpha > 0.0):
                da = (m.alpha_sp * m.s_gamma_alpha).astype(dt_t)
                a1 -= da * v1
                a2 -= da * v2
                a3 -= da * v3
            if m.n_ifaces > 0 and p is not None:
                pf = p[m.iface_f_nodes]
                np.add.at(a1, m.iface_s_nodes, -m.iface_c[:, 0].astype(dt_t) * pf)
                np.add.at(a2, m.iface_s_nodes, -m.iface_c[:, 1].astype(dt_t) * pf)
                np.add.at(a3, m.iface_s_nodes, -m.iface_c[:, 2].astype(dt_t) * pf)
            sf = dt_t.type(s_row[0])
            if sf != 0.0:
                if m.load_u1 is not None:
                    a1 += sf * m.load_u1.astype(dt_t)
                if m.load_u2 is not None:
                    a2 += sf * m.load_u2.astype(dt_t)
                if m.load_u3 is not None:
                    a3 += sf * m.load_u3.astype(dt_t)
            if m.has_s_dir:
                a1 *= m.free_u[:, 0].astype(dt_t)
                a2 *= m.free_u[:, 1].astype(dt_t)
                a3 *= m.free_u[:, 2].astype(dt_t)

        if m.n_fluid_nodes > 0:
            assert p is not None and w is not None
            inv_p = m.inv_sqrt_mp
            fp = m.free_p.astype(np.float64)
            p_p = p.astype(np.float64) * fp * inv_p
            rp = _apply_uhex_fluid_op_cpu_raw(
                m.f_nodes_gll,
                m.f_conn,
                m.f_cell_inv_rho,
                m.f_gamma,
                m.degree,
                self._D,
                self._w1,
                p_p,
                include_k=True,
                include_d=False,
                beta_sp=m.beta_sp,
            )
            if m.beta_sp > 0.0 and np.any(m.f_cell_sponge != 0) and np.any(m.f_gamma > 0.0):
                w_p = w.astype(np.float64) * fp * inv_p
                rp += _apply_uhex_fluid_op_cpu_raw(
                    m.f_nodes_gll,
                    m.f_conn,
                    m.f_cell_inv_rho,
                    m.f_gamma,
                    m.degree,
                    self._D,
                    self._w1,
                    w_p,
                    include_k=False,
                    include_d=True,
                    beta_sp=m.beta_sp,
                    f_cell_sponge=m.f_cell_sponge,
                )
            ap = (-rp * inv_p).astype(dt_t)
            d_diag = m.f_rad_diag.copy()
            if m.alpha_sp > 0.0:
                d_diag += m.alpha_sp * m.f_gamma_alpha
            if np.any(d_diag > 0.0):
                ap -= d_diag.astype(dt_t) * w
            if m.n_ifaces > 0 and a1 is not None and a2 is not None and a3 is not None:
                c_dot_a = (
                    m.iface_c[:, 0].astype(dt_t) * a1[m.iface_s_nodes]
                    + m.iface_c[:, 1].astype(dt_t) * a2[m.iface_s_nodes]
                    + m.iface_c[:, 2].astype(dt_t) * a3[m.iface_s_nodes]
                )
                np.add.at(ap, m.iface_f_nodes, c_dot_a)
            s0 = dt_t.type(s_row[0])
            if m.load_p0 is not None and s0 != 0.0:
                ap += s0 * m.load_p0.astype(dt_t)
            if len(s_row) > 1 and m.load_dp is not None:
                s1 = dt_t.type(s_row[1])
                if s1 != 0.0:
                    ap += s1 * m.load_dp.astype(dt_t)
            if ph_data is not None:
                ph_nodes, ph_weights, ph_elem, ph_src = ph_data
                np.add.at(ap, ph_nodes, ph_src[ph_elem, ph_t_idx] * ph_weights)
            if m.has_f_dir:
                ap *= m.free_p.astype(dt_t)
        return a1, a2, a3, ap

    def sample_sensors(
        self,
        u1: np.ndarray | None,
        u2: np.ndarray | None,
        u3: np.ndarray | None,
        v1: np.ndarray | None,
        v2: np.ndarray | None,
        v3: np.ndarray | None,
        p: np.ndarray | None,
        p_int: np.ndarray | None,
        pres_g: float,
        pres_I: float,
    ) -> list[np.ndarray]:
        m = self.model
        dt = self.dtype
        n_s = len(m.sensor_coords)
        ncomp = 1 if m.observable == "pressure" else 3
        if n_s == 0:
            return [np.empty(0, dtype=dt) for _ in range(ncomp)]
        sn = m.sens_nodes
        sw = m.sens_w.astype(dt)
        if m.observable in ("displacement", "velocity"):
            f1, f2, f3 = (u1, u2, u3) if m.observable == "displacement" else (v1, v2, v3)
            assert f1 is not None and f2 is not None and f3 is not None
            inv_s = m.inv_sqrt_ms.astype(dt)
            w_eff = sw * inv_s[sn]
            return [
                np.sum(w_eff * f1[sn], axis=1),
                np.sum(w_eff * f2[sn], axis=1),
                np.sum(w_eff * f3[sn], axis=1),
            ]
        if m.observable == "pressure":
            assert p is not None
            inv_p = m.inv_sqrt_mp.astype(dt)
            out = np.sum((sw * inv_p[sn]) * p[sn], axis=1)
            if m.sens_pres_val is not None and pres_g != 0.0:
                out += dt.type(pres_g) * m.sens_pres_val.astype(dt)
            return [out]
        assert p_int is not None
        assert m.sens_dwx is not None and m.sens_dwy is not None and m.sens_dwz is not None
        inv_p = m.inv_sqrt_mp.astype(dt)
        pv = p_int[sn] * inv_p[sn]
        vx = np.sum(m.sens_dwx.astype(dt) * pv, axis=1)
        vy = np.sum(m.sens_dwy.astype(dt) * pv, axis=1)
        vz = np.sum(m.sens_dwz.astype(dt) * pv, axis=1)
        if (
            m.sens_pres_grad_x is not None
            and m.sens_pres_grad_y is not None
            and m.sens_pres_grad_z is not None
            and pres_I != 0.0
        ):
            cI = dt.type(pres_I)
            vx += cI * m.sens_pres_grad_x.astype(dt)
            vy += cI * m.sens_pres_grad_y.astype(dt)
            vz += cI * m.sens_pres_grad_z.astype(dt)
        return [vx, vy, vz]

    def fluid_energy(
        self, p: np.ndarray | None, p_int: np.ndarray | None, pres_g: float, pres_I: float
    ) -> tuple[float, float]:
        m = self.model
        if m.n_fluid_nodes == 0 or p is None or p_int is None:
            return 0.0, 0.0
        p_ph = p.astype(np.float64) * m.inv_sqrt_mp
        I_ph = p_int.astype(np.float64) * m.inv_sqrt_mp
        if m.pres_field is not None:
            if pres_g != 0.0:
                p_ph = p_ph + pres_g * m.pres_field
            if pres_I != 0.0:
                I_ph = I_ph + pres_I * m.pres_field
        ep = 0.5 * float(np.sum(m.mass_p * p_ph * p_ph))
        kI = _apply_uhex_fluid_op_cpu_raw(
            m.f_nodes_gll,
            m.f_conn,
            m.f_cell_inv_rho,
            m.f_gamma,
            m.degree,
            self._D,
            self._w1,
            I_ph,
            include_k=True,
            include_d=False,
            beta_sp=0.0,
        )
        ek = 0.5 * float(np.sum(I_ph * kI))
        return ep, ek

    def total_energy(
        self,
        u1: np.ndarray | None,
        u2: np.ndarray | None,
        u3: np.ndarray | None,
        v1: np.ndarray | None,
        v2: np.ndarray | None,
        v3: np.ndarray | None,
        p: np.ndarray | None,
        p_int: np.ndarray | None,
        pres_g: float = 0.0,
        pres_I: float = 0.0,
    ) -> float:
        m = self.model
        e_tot = 0.0
        if m.n_solid_nodes > 0 and u1 is not None and v1 is not None:
            assert u2 is not None and u3 is not None and v2 is not None and v3 is not None
            e_tot += 0.5 * float(
                np.sum(v1.astype(np.float64) ** 2)
                + np.sum(v2.astype(np.float64) ** 2)
                + np.sum(v3.astype(np.float64) ** 2)
            )
            inv_s = m.inv_sqrt_ms
            u1_p = u1.astype(np.float64) * inv_s
            u2_p = u2.astype(np.float64) * inv_s
            u3_p = u3.astype(np.float64) * inv_s
            k1, k2, k3 = _apply_uhex_solid_op_cpu(
                m, u1_p, u2_p, u3_p, include_k=True, include_d=False
            )
            e_tot += 0.5 * float(np.sum(u1_p * k1 + u2_p * k2 + u3_p * k3))
        ep, ek = self.fluid_energy(p, p_int, pres_g, pres_I)
        return e_tot + ep + ek

    def _emit_vtk(
        self,
        vtk_writer: Any | None,
        step: int,
        dt: float,
        gk: float,
        u1: np.ndarray | None,
        u2: np.ndarray | None,
        u3: np.ndarray | None,
        v1: np.ndarray | None,
        v2: np.ndarray | None,
        v3: np.ndarray | None,
        p: np.ndarray | None,
    ) -> None:
        if vtk_writer is None:
            return
        m = self.model
        u1_p = (
            m.resample_gll_to_equidistant(u1 * m.inv_sqrt_ms, is_solid=True)
            if u1 is not None
            else None
        )
        u2_p = (
            m.resample_gll_to_equidistant(u2 * m.inv_sqrt_ms, is_solid=True)
            if u2 is not None
            else None
        )
        u3_p = (
            m.resample_gll_to_equidistant(u3 * m.inv_sqrt_ms, is_solid=True)
            if u3 is not None
            else None
        )
        v1_p = (
            m.resample_gll_to_equidistant(v1 * m.inv_sqrt_ms, is_solid=True)
            if v1 is not None
            else None
        )
        v2_p = (
            m.resample_gll_to_equidistant(v2 * m.inv_sqrt_ms, is_solid=True)
            if v2 is not None
            else None
        )
        v3_p = (
            m.resample_gll_to_equidistant(v3 * m.inv_sqrt_ms, is_solid=True)
            if v3 is not None
            else None
        )
        if p is not None:
            pp = p * m.inv_sqrt_mp
            if m.pres_field is not None and gk != 0.0:
                pp = pp + gk * m.pres_field
            p_p = m.resample_gll_to_equidistant(pp, is_solid=False)
        else:
            p_p = None
        vtk_writer.write_step(
            step, step * dt, u1=u1_p, u2=u2_p, u3=u3_p, v1=v1_p, v2=v2_p, v3=v3_p, p=p_p
        )

    def run(
        self,
        dt: float,
        n_steps: int,
        stride: int,
        *,
        integrator: str = "rk4",
        record_energy: bool = True,
        history_store: HistoryStore | None = None,
        report_every: int | None = None,
        log_func: Callable[[str], None] | None = None,
        vtk_writer: Any | None = None,
        save_every: int = 1,
        initial_p: np.ndarray | None = None,
        initial_u: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        s_solid: int | None = None,
        s_fluid: int | None = None,
        phased_fluid: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        if integrator == "rkl2_split":
            return self._run_rkl2_split(
                dt,
                n_steps,
                stride,
                record_energy=record_energy,
                history_store=history_store,
                report_every=report_every,
                log_func=log_func,
                vtk_writer=vtk_writer,
                save_every=save_every,
                initial_p=initial_p,
                initial_u=initial_u,
                s_solid=s_solid,
                s_fluid=s_fluid,
                phased_fluid=phased_fluid,
            )
        if integrator != "rk4":
            raise ValueError(
                f"UnstructuredHexCPUExecutor3D supports 'rk4' or 'rkl2_split', got {integrator!r}"
            )
        m = self.model
        dt_t = self.dtype
        dt_s = dt_t.type(dt)
        half_dt = dt_t.type(0.5 * dt)
        dt6 = dt_t.type(dt / 6.0)
        two = dt_t.type(2.0)

        src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=4
        )
        ph_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        if phased_fluid is not None and m.n_fluid_nodes > 0:
            ph_nodes_h, ph_weights_h, ph_elem_h, ph_src_h = phased_fluid
            if len(ph_nodes_h) > 0:
                ph_src_arr = np.ascontiguousarray(ph_src_h, dtype=dt_t)
                ph_data = (
                    np.ascontiguousarray(ph_nodes_h, dtype=np.int32),
                    np.ascontiguousarray(ph_weights_h, dtype=dt_t),
                    np.ascontiguousarray(ph_elem_h, dtype=np.int32),
                    ph_src_arr.reshape(ph_src_arr.shape[0], -1),
                )
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 3
        n_sensors = len(m.sensor_coords)
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        u1 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        u2 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        u3 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        v1 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        v2 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        v3 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        if initial_u is not None and u1 is not None and u2 is not None and u3 is not None:
            u1[:] = (np.asarray(initial_u[0], dtype=np.float64) / m.inv_sqrt_ms).astype(
                dt_t
            ) * m.free_u[:, 0].astype(dt_t)
            u2[:] = (np.asarray(initial_u[1], dtype=np.float64) / m.inv_sqrt_ms).astype(
                dt_t
            ) * m.free_u[:, 1].astype(dt_t)
            u3[:] = (np.asarray(initial_u[2], dtype=np.float64) / m.inv_sqrt_ms).astype(
                dt_t
            ) * m.free_u[:, 2].astype(dt_t)
        p = np.zeros(m.n_fluid_nodes, dtype=dt_t) if m.n_fluid_nodes > 0 else None
        w = np.zeros(m.n_fluid_nodes, dtype=dt_t) if m.n_fluid_nodes > 0 else None
        p_int = np.zeros(m.n_fluid_nodes, dtype=dt_t) if m.n_fluid_nodes > 0 else None
        if initial_p is not None and p is not None:
            p[:] = (np.asarray(initial_p, dtype=np.float64) / m.inv_sqrt_mp).astype(
                dt_t
            ) * m.free_p.astype(dt_t)

        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
        for c_i, val in enumerate(self.sample_sensors(u1, u2, u3, v1, v2, v3, p, p_int, g0, I0)):
            histories[c_i][0] = val
        if record_energy and m.n_fluid_nodes > 0:
            fluid_energy[0] = self.fluid_energy(p, p_int, g0, I0)
        self._emit_vtk(vtk_writer, 0, dt, g0, u1, u2, u3, v1, v2, v3, p)
        save_every_use = max(1, int(save_every))
        rep = report_every if report_every is not None else max(1, n_steps // 10)
        t_loop = pytime.perf_counter()

        for step_idx in range(n_steps):
            st = src_table[step_idx]
            a1_1, a2_1, a3_1, ap_1 = self._stage_rhs(
                u1, u2, u3, v1, v2, v3, p, w, st[0], ph_data=ph_data, ph_t_idx=step_idx * 4 + 0
            )
            if m.n_solid_nodes > 0:
                assert u1 is not None and u2 is not None and u3 is not None
                assert v1 is not None and v2 is not None and v3 is not None
                assert a1_1 is not None and a2_1 is not None and a3_1 is not None
                acc_u1, acc_u2, acc_u3 = v1.copy(), v2.copy(), v3.copy()
                acc_v1, acc_v2, acc_v3 = a1_1.copy(), a2_1.copy(), a3_1.copy()
                tu1, tu2, tu3 = u1 + half_dt * v1, u2 + half_dt * v2, u3 + half_dt * v3
                tv1, tv2, tv3 = v1 + half_dt * a1_1, v2 + half_dt * a2_1, v3 + half_dt * a3_1
            else:
                tu1 = tu2 = tu3 = tv1 = tv2 = tv3 = None
            if m.n_fluid_nodes > 0:
                assert p is not None and w is not None and ap_1 is not None
                acc_p, acc_w, acc_I = w.copy(), ap_1.copy(), p.copy()
                tp, tw = p + half_dt * w, w + half_dt * ap_1
            else:
                tp = tw = None

            a1_2, a2_2, a3_2, ap_2 = self._stage_rhs(
                tu1,
                tu2,
                tu3,
                tv1,
                tv2,
                tv3,
                tp,
                tw,
                st[1],
                ph_data=ph_data,
                ph_t_idx=step_idx * 4 + 1,
            )
            if m.n_solid_nodes > 0:
                assert tv1 is not None and tv2 is not None and tv3 is not None
                assert a1_2 is not None and a2_2 is not None and a3_2 is not None
                acc_u1 += two * tv1
                acc_u2 += two * tv2
                acc_u3 += two * tv3
                acc_v1 += two * a1_2
                acc_v2 += two * a2_2
                acc_v3 += two * a3_2
                tu1, tu2, tu3 = u1 + half_dt * tv1, u2 + half_dt * tv2, u3 + half_dt * tv3
                tv1, tv2, tv3 = v1 + half_dt * a1_2, v2 + half_dt * a2_2, v3 + half_dt * a3_2
            if m.n_fluid_nodes > 0:
                assert tp is not None and tw is not None and ap_2 is not None
                acc_p += two * tw
                acc_w += two * ap_2
                acc_I += two * tp
                tp, tw = p + half_dt * tw, w + half_dt * ap_2

            a1_3, a2_3, a3_3, ap_3 = self._stage_rhs(
                tu1,
                tu2,
                tu3,
                tv1,
                tv2,
                tv3,
                tp,
                tw,
                st[2],
                ph_data=ph_data,
                ph_t_idx=step_idx * 4 + 2,
            )
            if m.n_solid_nodes > 0:
                assert tv1 is not None and tv2 is not None and tv3 is not None
                assert a1_3 is not None and a2_3 is not None and a3_3 is not None
                acc_u1 += two * tv1
                acc_u2 += two * tv2
                acc_u3 += two * tv3
                acc_v1 += two * a1_3
                acc_v2 += two * a2_3
                acc_v3 += two * a3_3
                tu1, tu2, tu3 = u1 + dt_s * tv1, u2 + dt_s * tv2, u3 + dt_s * tv3
                tv1, tv2, tv3 = v1 + dt_s * a1_3, v2 + dt_s * a2_3, v3 + dt_s * a3_3
            if m.n_fluid_nodes > 0:
                assert tp is not None and tw is not None and ap_3 is not None
                acc_p += two * tw
                acc_w += two * ap_3
                acc_I += two * tp
                tp, tw = p + dt_s * tw, w + dt_s * ap_3

            a1_4, a2_4, a3_4, ap_4 = self._stage_rhs(
                tu1,
                tu2,
                tu3,
                tv1,
                tv2,
                tv3,
                tp,
                tw,
                st[3],
                ph_data=ph_data,
                ph_t_idx=step_idx * 4 + 3,
            )
            if m.n_solid_nodes > 0:
                assert tv1 is not None and tv2 is not None and tv3 is not None
                assert a1_4 is not None and a2_4 is not None and a3_4 is not None
                u1 += dt6 * (acc_u1 + tv1)
                u2 += dt6 * (acc_u2 + tv2)
                u3 += dt6 * (acc_u3 + tv3)
                v1 += dt6 * (acc_v1 + a1_4)
                v2 += dt6 * (acc_v2 + a2_4)
                v3 += dt6 * (acc_v3 + a3_4)
            if m.n_fluid_nodes > 0:
                assert p_int is not None and tp is not None and tw is not None and ap_4 is not None
                p += dt6 * (acc_p + tw)
                w += dt6 * (acc_w + ap_4)
                p_int += dt6 * (acc_I + tp)

            step = step_idx + 1
            gk_step = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
            if step % stride == 0:
                row = step // stride
                Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
                for c_i, val in enumerate(
                    self.sample_sensors(u1, u2, u3, v1, v2, v3, p, p_int, gk_step, Ik)
                ):
                    histories[c_i][row] = val
                if record_energy and m.n_fluid_nodes > 0:
                    fluid_energy[row] = self.fluid_energy(p, p_int, gk_step, Ik)
            if vtk_writer is not None and (step % save_every_use == 0 or step == n_steps):
                self._emit_vtk(vtk_writer, step, dt, gk_step, u1, u2, u3, v1, v2, v3, p)
            if step % rep == 0 or step == n_steps:
                for arr in (u1, u2, u3, v1, v2, v3, p, w, p_int):
                    if arr is not None and not np.isfinite(arr).all():
                        raise FloatingPointError(
                            f"Non-finite 3D uhex state at step {step}/{n_steps}"
                        )
                if log_func is not None and step % rep == 0:
                    elapsed = pytime.perf_counter() - t_loop
                    log_func(
                        f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps}  "
                        f"elapsed {elapsed:.1f}s"
                    )

        self._last_state = (u1, u2, u3, v1, v2, v3, p, w, p_int)
        return times, histories, fluid_energy, pytime.perf_counter() - t_loop

    def _run_rkl2_split(
        self,
        dt: float,
        n_steps: int,
        stride: int,
        *,
        record_energy: bool = True,
        history_store: HistoryStore | None = None,
        report_every: int | None = None,
        log_func: Callable[[str], None] | None = None,
        vtk_writer: Any | None = None,
        save_every: int = 1,
        initial_p: np.ndarray | None = None,
        initial_u: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        s_solid: int | None = None,
        s_fluid: int | None = None,
        phased_fluid: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        m = self.model
        dt_t = self.dtype
        dt_s = dt_t.type(dt)
        half_dt = dt_t.type(0.5 * dt)
        dt6 = dt_t.type(dt / 6.0)
        two = dt_t.type(2.0)

        if s_solid is None or s_fluid is None:
            b = unstructured_hex3d_bounds(m)
            if s_solid is None:
                s_solid = rkl2_stage_count(dt, b["damping_solid"]) if m.solid_has_damping else 0
            if s_fluid is None:
                s_fluid = rkl2_stage_count(dt, b["damping_fluid"]) if m.fluid_has_damping else 0
        for label, s_val in (("s_solid", int(s_solid)), ("s_fluid", int(s_fluid))):
            if s_val != 0 and (s_val < 3 or s_val % 2 == 0):
                raise ValueError(f"{label} must be 0 or an odd integer >= 3, got {s_val}")
        s_s = int(s_solid) if m.solid_has_damping else 0
        s_p = int(s_fluid) if m.fluid_has_damping else 0
        rkl_s = rkl2_coefficients(s_s) if s_s >= 3 else None
        rkl_p = rkl2_coefficients(s_p) if s_p >= 3 else None

        src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=4, impulse_mode=True
        )
        ph_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        if phased_fluid is not None and m.n_fluid_nodes > 0:
            ph_nodes_h, ph_weights_h, ph_elem_h, ph_src_h = phased_fluid
            if len(ph_nodes_h) > 0:
                ph_src_arr = np.ascontiguousarray(ph_src_h, dtype=dt_t)
                ph_data = (
                    np.ascontiguousarray(ph_nodes_h, dtype=np.int32),
                    np.ascontiguousarray(ph_weights_h, dtype=dt_t),
                    np.ascontiguousarray(ph_elem_h, dtype=np.int32),
                    ph_src_arr.reshape(ph_src_arr.shape[0], -1),
                )
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 3
        n_sensors = len(m.sensor_coords)
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        u1 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        u2 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        u3 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        v1 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        v2 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        v3 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        if initial_u is not None and u1 is not None and u2 is not None and u3 is not None:
            u1[:] = (np.asarray(initial_u[0], dtype=np.float64) / m.inv_sqrt_ms).astype(
                dt_t
            ) * m.free_u[:, 0].astype(dt_t)
            u2[:] = (np.asarray(initial_u[1], dtype=np.float64) / m.inv_sqrt_ms).astype(
                dt_t
            ) * m.free_u[:, 1].astype(dt_t)
            u3[:] = (np.asarray(initial_u[2], dtype=np.float64) / m.inv_sqrt_ms).astype(
                dt_t
            ) * m.free_u[:, 2].astype(dt_t)
        p = np.zeros(m.n_fluid_nodes, dtype=dt_t) if m.n_fluid_nodes > 0 else None
        z = np.zeros(m.n_fluid_nodes, dtype=dt_t) if m.n_fluid_nodes > 0 else None
        if initial_p is not None and p is not None:
            p[:] = (np.asarray(initial_p, dtype=np.float64) / m.inv_sqrt_mp).astype(
                dt_t
            ) * m.free_p.astype(dt_t)
        h0 = None
        if p is not None and np.any(p != 0.0):
            # H0 = D_p p(0) for exact initial-pressure first-integral conservation
            p_ph = p.astype(np.float64) * m.inv_sqrt_mp
            dp0 = np.zeros_like(p_ph)
            if m.beta_sp > 0.0 and np.any(m.f_cell_sponge != 0) and np.any(m.f_gamma > 0.0):
                dp0 += _apply_uhex_fluid_op_cpu_raw(
                    m.f_nodes_gll,
                    m.f_conn,
                    m.f_cell_inv_rho,
                    m.f_gamma,
                    m.degree,
                    self._D,
                    self._w1,
                    p_ph,
                    include_k=False,
                    include_d=True,
                    beta_sp=m.beta_sp,
                    f_cell_sponge=m.f_cell_sponge,
                )
            d_diag = m.f_rad_diag + m.alpha_sp * m.f_gamma_alpha
            h0 = ((dp0 * m.inv_sqrt_mp + d_diag * p.astype(np.float64)) * m.free_p).astype(dt_t)

        has_s_nondiag_damp = bool(
            m.n_solid_nodes > 0
            and (
                np.any(m.s_cell_has_visco != 0)
                or (m.beta_sp > 0.0 and np.any(m.s_cell_sponge != 0) and np.any(m.s_gamma > 0.0))
            )
        )
        has_f_nondiag_damp = bool(
            m.n_fluid_nodes > 0
            and m.beta_sp > 0.0
            and np.any(m.f_cell_sponge != 0)
            and np.any(m.f_gamma > 0.0)
        )

        def _damp_solid(
            x1: np.ndarray, x2: np.ndarray, x3: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            inv_s = m.inv_sqrt_ms
            fm = m.free_u.astype(np.float64)
            if has_s_nondiag_damp:
                d1, d2, d3 = _apply_uhex_solid_op_cpu(
                    m,
                    x1.astype(np.float64) * fm[:, 0] * inv_s,
                    x2.astype(np.float64) * fm[:, 1] * inv_s,
                    x3.astype(np.float64) * fm[:, 2] * inv_s,
                    include_k=False,
                    include_d=True,
                )
                l1 = (-d1 * inv_s).astype(dt_t)
                l2 = (-d2 * inv_s).astype(dt_t)
                l3 = (-d3 * inv_s).astype(dt_t)
            else:
                l1 = np.zeros(m.n_solid_nodes, dtype=dt_t)
                l2 = np.zeros(m.n_solid_nodes, dtype=dt_t)
                l3 = np.zeros(m.n_solid_nodes, dtype=dt_t)
            if m.alpha_sp > 0.0:
                da = (m.alpha_sp * m.s_gamma_alpha).astype(dt_t)
                l1 -= da * x1
                l2 -= da * x2
                l3 -= da * x3
            if m.has_s_dir:
                l1 *= m.free_u[:, 0].astype(dt_t)
                l2 *= m.free_u[:, 1].astype(dt_t)
                l3 *= m.free_u[:, 2].astype(dt_t)
            return l1, l2, l3

        def _damp_fluid(xp: np.ndarray) -> np.ndarray:
            inv_p = m.inv_sqrt_mp
            fp = m.free_p.astype(np.float64)
            if has_f_nondiag_damp:
                rp = _apply_uhex_fluid_op_cpu_raw(
                    m.f_nodes_gll,
                    m.f_conn,
                    m.f_cell_inv_rho,
                    m.f_gamma,
                    m.degree,
                    self._D,
                    self._w1,
                    xp.astype(np.float64) * fp * inv_p,
                    include_k=False,
                    include_d=True,
                    beta_sp=m.beta_sp,
                    f_cell_sponge=m.f_cell_sponge,
                )
                lp = (-rp * inv_p).astype(dt_t)
            else:
                lp = np.zeros(m.n_fluid_nodes, dtype=dt_t)
            d_diag = m.f_rad_diag + m.alpha_sp * m.f_gamma_alpha
            if np.any(d_diag > 0.0):
                lp -= d_diag.astype(dt_t) * xp
            if m.has_f_dir:
                lp *= m.free_p.astype(dt_t)
            return lp

        def _rkl2_half_solid(
            x1: np.ndarray | None, x2: np.ndarray | None, x3: np.ndarray | None
        ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
            if rkl_s is None or x1 is None or x2 is None or x3 is None:
                return x1, x2, x3
            mu_t1, mu, nu, mu_t, gamma_t = rkl_s
            dt_h = 0.5 * dt
            l1_0, l2_0, l3_0 = _damp_solid(x1, x2, x3)
            ym2 = (x1, x2, x3)
            c1 = dt_t.type(mu_t1 * dt_h)
            ym1 = (x1 + c1 * l1_0, x2 + c1 * l2_0, x3 + c1 * l3_0)
            for j in range(s_s - 1):
                lj1, lj2, lj3 = _damp_solid(ym1[0], ym1[1], ym1[2])
                c_mu = dt_t.type(mu[j])
                c_nu = dt_t.type(nu[j])
                c_0 = dt_t.type(1.0 - mu[j] - nu[j])
                c_mt = dt_t.type(mu_t[j] * dt_h)
                c_gt = dt_t.type(gamma_t[j] * dt_h)
                yn = (
                    c_mu * ym1[0] + c_nu * ym2[0] + c_0 * x1 + c_mt * lj1 + c_gt * l1_0,
                    c_mu * ym1[1] + c_nu * ym2[1] + c_0 * x2 + c_mt * lj2 + c_gt * l2_0,
                    c_mu * ym1[2] + c_nu * ym2[2] + c_0 * x3 + c_mt * lj3 + c_gt * l3_0,
                )
                ym2, ym1 = ym1, yn
            return ym1

        def _rkl2_half_fluid(xp: np.ndarray | None) -> np.ndarray | None:
            if rkl_p is None or xp is None:
                return xp
            mu_t1, mu, nu, mu_t, gamma_t = rkl_p
            dt_h = 0.5 * dt
            l0 = _damp_fluid(xp)
            ym2 = xp
            ym1 = xp + dt_t.type(mu_t1 * dt_h) * l0
            for j in range(s_p - 1):
                lj = _damp_fluid(ym1)
                yn = (
                    dt_t.type(mu[j]) * ym1
                    + dt_t.type(nu[j]) * ym2
                    + dt_t.type(1.0 - mu[j] - nu[j]) * xp
                    + dt_t.type(mu_t[j] * dt_h) * lj
                    + dt_t.type(gamma_t[j] * dt_h) * l0
                )
                ym2, ym1 = ym1, yn
            return ym1

        def _wave_rhs(
            u1_i: np.ndarray | None,
            u2_i: np.ndarray | None,
            u3_i: np.ndarray | None,
            v1_i: np.ndarray | None,
            v2_i: np.ndarray | None,
            v3_i: np.ndarray | None,
            z_i: np.ndarray | None,
            p_i: np.ndarray | None,
            s_row: np.ndarray,
            ph_t_idx: int = 0,
        ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
            a1 = a2 = a3 = dp = None
            if m.n_solid_nodes > 0:
                assert u1_i is not None and u2_i is not None and u3_i is not None
                inv_s = m.inv_sqrt_ms
                fm = m.free_u.astype(np.float64)
                r1, r2, r3 = _apply_uhex_solid_op_cpu(
                    m,
                    u1_i.astype(np.float64) * fm[:, 0] * inv_s,
                    u2_i.astype(np.float64) * fm[:, 1] * inv_s,
                    u3_i.astype(np.float64) * fm[:, 2] * inv_s,
                    include_k=True,
                    include_d=False,
                )
                a1 = (-r1 * inv_s).astype(dt_t)
                a2 = (-r2 * inv_s).astype(dt_t)
                a3 = (-r3 * inv_s).astype(dt_t)
                if m.n_ifaces > 0 and p_i is not None:
                    pf = p_i[m.iface_f_nodes]
                    np.add.at(a1, m.iface_s_nodes, -m.iface_c[:, 0].astype(dt_t) * pf)
                    np.add.at(a2, m.iface_s_nodes, -m.iface_c[:, 1].astype(dt_t) * pf)
                    np.add.at(a3, m.iface_s_nodes, -m.iface_c[:, 2].astype(dt_t) * pf)
                sf = dt_t.type(s_row[0])
                if sf != 0.0:
                    if m.load_u1 is not None:
                        a1 += sf * m.load_u1.astype(dt_t)
                    if m.load_u2 is not None:
                        a2 += sf * m.load_u2.astype(dt_t)
                    if m.load_u3 is not None:
                        a3 += sf * m.load_u3.astype(dt_t)
                if m.has_s_dir:
                    a1 *= m.free_u[:, 0].astype(dt_t)
                    a2 *= m.free_u[:, 1].astype(dt_t)
                    a3 *= m.free_u[:, 2].astype(dt_t)
            if m.n_fluid_nodes > 0:
                assert z_i is not None
                inv_p = m.inv_sqrt_mp
                fp = m.free_p.astype(np.float64)
                rz = _apply_uhex_fluid_op_cpu_raw(
                    m.f_nodes_gll,
                    m.f_conn,
                    m.f_cell_inv_rho,
                    m.f_gamma,
                    m.degree,
                    self._D,
                    self._w1,
                    z_i.astype(np.float64) * fp * inv_p,
                    include_k=True,
                    include_d=False,
                    beta_sp=0.0,
                )
                dp = (-rz * inv_p).astype(dt_t)
                if m.n_ifaces > 0 and v1_i is not None and v2_i is not None and v3_i is not None:
                    c_dot_v = (
                        m.iface_c[:, 0].astype(dt_t) * v1_i[m.iface_s_nodes]
                        + m.iface_c[:, 1].astype(dt_t) * v2_i[m.iface_s_nodes]
                        + m.iface_c[:, 2].astype(dt_t) * v3_i[m.iface_s_nodes]
                    )
                    np.add.at(dp, m.iface_f_nodes, c_dot_v)
                if h0 is not None:
                    dp += h0
                if len(s_row) >= 2 and m.load_p0 is not None:
                    s_ig = dt_t.type(s_row[1])
                    if s_ig != 0.0:
                        dp += s_ig * m.load_p0.astype(dt_t)
                if len(s_row) >= 3 and m.load_dp is not None:
                    s_dp = dt_t.type(s_row[2])
                    if s_dp != 0.0:
                        dp += s_dp * m.load_dp.astype(dt_t)
                if ph_data is not None:
                    ph_nodes, ph_weights, ph_elem, ph_src = ph_data
                    np.add.at(dp, ph_nodes, ph_src[ph_elem, ph_t_idx] * ph_weights)
                if m.has_f_dir:
                    dp *= m.free_p.astype(dt_t)
            return a1, a2, a3, dp

        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
        for c_i, val in enumerate(self.sample_sensors(u1, u2, u3, v1, v2, v3, p, z, g0, I0)):
            histories[c_i][0] = val
        if record_energy and m.n_fluid_nodes > 0:
            fluid_energy[0] = self.fluid_energy(p, z, g0, I0)
        self._emit_vtk(vtk_writer, 0, dt, g0, u1, u2, u3, v1, v2, v3, p)
        save_every_use = max(1, int(save_every))
        rep = report_every if report_every is not None else max(1, n_steps // 10)
        t_loop = pytime.perf_counter()

        for step_idx in range(n_steps):
            v1, v2, v3 = _rkl2_half_solid(v1, v2, v3)
            p = _rkl2_half_fluid(p)
            st = src_table[step_idx]
            a1_1, a2_1, a3_1, dp_1 = _wave_rhs(
                u1, u2, u3, v1, v2, v3, z, p, st[0], step_idx * 4 + 0
            )
            if m.n_solid_nodes > 0:
                assert u1 is not None and u2 is not None and u3 is not None
                assert v1 is not None and v2 is not None and v3 is not None
                assert a1_1 is not None and a2_1 is not None and a3_1 is not None
                acc_u1, acc_u2, acc_u3 = v1.copy(), v2.copy(), v3.copy()
                acc_v1, acc_v2, acc_v3 = a1_1.copy(), a2_1.copy(), a3_1.copy()
                tu1, tu2, tu3 = u1 + half_dt * v1, u2 + half_dt * v2, u3 + half_dt * v3
                tv1, tv2, tv3 = v1 + half_dt * a1_1, v2 + half_dt * a2_1, v3 + half_dt * a3_1
            else:
                tu1 = tu2 = tu3 = tv1 = tv2 = tv3 = None
            if m.n_fluid_nodes > 0:
                assert z is not None and p is not None and dp_1 is not None
                acc_z, acc_p = p.copy(), dp_1.copy()
                tz, tp = z + half_dt * p, p + half_dt * dp_1
            else:
                tz = tp = None

            a1_2, a2_2, a3_2, dp_2 = _wave_rhs(
                tu1, tu2, tu3, tv1, tv2, tv3, tz, tp, st[1], step_idx * 4 + 1
            )
            if m.n_solid_nodes > 0:
                assert tv1 is not None and tv2 is not None and tv3 is not None
                assert a1_2 is not None and a2_2 is not None and a3_2 is not None
                acc_u1 += two * tv1
                acc_u2 += two * tv2
                acc_u3 += two * tv3
                acc_v1 += two * a1_2
                acc_v2 += two * a2_2
                acc_v3 += two * a3_2
                tu1, tu2, tu3 = u1 + half_dt * tv1, u2 + half_dt * tv2, u3 + half_dt * tv3
                tv1, tv2, tv3 = v1 + half_dt * a1_2, v2 + half_dt * a2_2, v3 + half_dt * a3_2
            if m.n_fluid_nodes > 0:
                assert tp is not None and dp_2 is not None
                acc_z += two * tp
                acc_p += two * dp_2
                tz, tp = z + half_dt * tp, p + half_dt * dp_2

            a1_3, a2_3, a3_3, dp_3 = _wave_rhs(
                tu1, tu2, tu3, tv1, tv2, tv3, tz, tp, st[2], step_idx * 4 + 2
            )
            if m.n_solid_nodes > 0:
                assert tv1 is not None and tv2 is not None and tv3 is not None
                assert a1_3 is not None and a2_3 is not None and a3_3 is not None
                acc_u1 += two * tv1
                acc_u2 += two * tv2
                acc_u3 += two * tv3
                acc_v1 += two * a1_3
                acc_v2 += two * a2_3
                acc_v3 += two * a3_3
                tu1, tu2, tu3 = u1 + dt_s * tv1, u2 + dt_s * tv2, u3 + dt_s * tv3
                tv1, tv2, tv3 = v1 + dt_s * a1_3, v2 + dt_s * a2_3, v3 + dt_s * a3_3
            if m.n_fluid_nodes > 0:
                assert tp is not None and dp_3 is not None
                acc_z += two * tp
                acc_p += two * dp_3
                tz, tp = z + dt_s * tp, p + dt_s * dp_3

            a1_4, a2_4, a3_4, dp_4 = _wave_rhs(
                tu1, tu2, tu3, tv1, tv2, tv3, tz, tp, st[3], step_idx * 4 + 3
            )
            if m.n_solid_nodes > 0:
                assert tv1 is not None and tv2 is not None and tv3 is not None
                assert a1_4 is not None and a2_4 is not None and a3_4 is not None
                u1 += dt6 * (acc_u1 + tv1)
                u2 += dt6 * (acc_u2 + tv2)
                u3 += dt6 * (acc_u3 + tv3)
                v1 += dt6 * (acc_v1 + a1_4)
                v2 += dt6 * (acc_v2 + a2_4)
                v3 += dt6 * (acc_v3 + a3_4)
            if m.n_fluid_nodes > 0:
                assert tp is not None and dp_4 is not None
                z += dt6 * (acc_z + tp)
                p += dt6 * (acc_p + dp_4)

            v1, v2, v3 = _rkl2_half_solid(v1, v2, v3)
            p = _rkl2_half_fluid(p)

            step = step_idx + 1
            gk_step = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
            if step % stride == 0:
                row = step // stride
                Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
                for c_i, val in enumerate(
                    self.sample_sensors(u1, u2, u3, v1, v2, v3, p, z, gk_step, Ik)
                ):
                    histories[c_i][row] = val
                if record_energy and m.n_fluid_nodes > 0:
                    fluid_energy[row] = self.fluid_energy(p, z, gk_step, Ik)
            if vtk_writer is not None and (step % save_every_use == 0 or step == n_steps):
                self._emit_vtk(vtk_writer, step, dt, gk_step, u1, u2, u3, v1, v2, v3, p)
            if step % rep == 0 or step == n_steps:
                for arr in (u1, u2, u3, v1, v2, v3, p, z):
                    if arr is not None and not np.isfinite(arr).all():
                        raise FloatingPointError(
                            f"Non-finite 3D uhex RKL2 state at step {step}/{n_steps}"
                        )

        self._last_state = (u1, u2, u3, v1, v2, v3, p, None, z)
        return times, histories, fluid_energy, pytime.perf_counter() - t_loop


# ---------------------------------------------------------------------------
# On-the-Fly Curved Jacobian 3-Shared-Array CUDA Kernel Source (Q1-Q4)
# ---------------------------------------------------------------------------
_UHEX_3D_CUDA_BODY = r"""
#define P3 (P1 * P1 * P1)

__device__ __forceinline__ void invert_3x3(
    REAL j00, REAL j01, REAL j02,
    REAL j10, REAL j11, REAL j12,
    REAL j20, REAL j21, REAL j22,
    REAL &det,
    REAL &i00, REAL &i01, REAL &i02,
    REAL &i10, REAL &i11, REAL &i12,
    REAL &i20, REAL &i21, REAL &i22
) {
    const REAL c00 = j11 * j22 - j12 * j21;
    const REAL c01 = -(j10 * j22 - j12 * j20);
    const REAL c02 = j10 * j21 - j11 * j20;
    const REAL c10 = -(j01 * j22 - j02 * j21);
    const REAL c11 = j00 * j22 - j02 * j20;
    const REAL c12 = -(j00 * j21 - j01 * j20);
    const REAL c20 = j01 * j12 - j02 * j11;
    const REAL c21 = -(j00 * j12 - j02 * j10);
    const REAL c22 = j00 * j11 - j01 * j10;
    det = j00 * c00 + j01 * c01 + j02 * c02;
    const REAL inv_d = (REAL)1.0 / det;
    i00 = c00 * inv_d; i01 = c10 * inv_d; i02 = c20 * inv_d;
    i10 = c01 * inv_d; i11 = c11 * inv_d; i12 = c21 * inv_d;
    i20 = c02 * inv_d; i21 = c12 * inv_d; i22 = c22 * inv_d;
}

__global__ LAUNCH_BOUNDS_OP void uhex_3d_solid_op(
    const REAL* __restrict__ U1, const REAL* __restrict__ U2, const REAL* __restrict__ U3,
    const REAL* __restrict__ V1, const REAL* __restrict__ V2, const REAL* __restrict__ V3,
    REAL* __restrict__ R1, REAL* __restrict__ R2, REAL* __restrict__ R3,
    const REAL* __restrict__ coords,
    const int* __restrict__ conn,
    const int* __restrict__ color_cells,
    const int* __restrict__ cell_reg,
    const signed char* __restrict__ cell_visco,
    const signed char* __restrict__ cell_sponge,
    const REAL* __restrict__ reg_D,
    const REAL* __restrict__ reg_Dv,
    const REAL* __restrict__ inv_sqrt_m,
    const signed char* __restrict__ free_u,
    const REAL* __restrict__ gamma_node,
    int n_color_cells,
    int mode,  // 0=K(U), 1=D(V), 2=K(U)+D(V)
    REAL beta_sp
) {
    __shared__ REAL sh0[KC * P3];
    __shared__ REAL sh1[KC * P3];
    __shared__ REAL sh2[KC * P3];

    const int tid = threadIdx.x;
    const int lc = tid / P3;
    const int lnode = tid - lc * P3;
    const int c_slot = blockIdx.x * KC + lc;
    const int valid = (c_slot < n_color_cells);

    const int iz = lnode / (P1 * P1);
    const int rem_z = lnode - iz * (P1 * P1);
    const int iy = rem_z / P1;
    const int ix = rem_z - iy * P1;
    const int c_base = lc * P3;

    int cid = 0;
    int nid = 0;
    if (valid) {
        cid = color_cells[c_slot];
        nid = conn[(size_t)cid * P3 + lnode];
        sh0[tid] = coords[(size_t)nid * 3 + 0];
        sh1[tid] = coords[(size_t)nid * 3 + 1];
        sh2[tid] = coords[(size_t)nid * 3 + 2];
    } else {
        sh0[tid] = (REAL)0.0; sh1[tid] = (REAL)0.0; sh2[tid] = (REAL)0.0;
    }
    __syncthreads();

    // Compute curved 3x3 Jacobian J and inverse on-the-fly in registers!
    REAL j00 = (REAL)0.0, j01 = (REAL)0.0, j02 = (REAL)0.0;
    REAL j10 = (REAL)0.0, j11 = (REAL)0.0, j12 = (REAL)0.0;
    REAL j20 = (REAL)0.0, j21 = (REAL)0.0, j22 = (REAL)0.0;
    if (valid) {
        #pragma unroll
        for (int a = 0; a < P1; ++a) {
            const REAL dx = GLL_D[ix * P1 + a];
            const int idx_x = c_base + (iz * P1 + iy) * P1 + a;
            j00 += dx * sh0[idx_x]; j10 += dx * sh1[idx_x]; j20 += dx * sh2[idx_x];

            const REAL dy = GLL_D[iy * P1 + a];
            const int idx_y = c_base + (iz * P1 + a) * P1 + ix;
            j01 += dy * sh0[idx_y]; j11 += dy * sh1[idx_y]; j21 += dy * sh2[idx_y];

            const REAL dz = GLL_D[iz * P1 + a];
            const int idx_z = c_base + (a * P1 + iy) * P1 + ix;
            j02 += dz * sh0[idx_z]; j12 += dz * sh1[idx_z]; j22 += dz * sh2[idx_z];
        }
    }
    REAL det = (REAL)1.0;
    REAL i00 = (REAL)1.0, i01 = (REAL)0.0, i02 = (REAL)0.0;
    REAL i10 = (REAL)0.0, i11 = (REAL)1.0, i12 = (REAL)0.0;
    REAL i20 = (REAL)0.0, i21 = (REAL)0.0, i22 = (REAL)1.0;
    if (valid) {
        invert_3x3(j00, j01, j02, j10, j11, j12, j20, j21, j22,
                   det, i00, i01, i02, i10, i11, i12, i20, i21, i22);
    }

    REAL p00 = (REAL)0.0, p01 = (REAL)0.0, p02 = (REAL)0.0;
    REAL p10 = (REAL)0.0, p11 = (REAL)0.0, p12 = (REAL)0.0;
    REAL p20 = (REAL)0.0, p21 = (REAL)0.0, p22 = (REAL)0.0;

    const int reg = valid ? cell_reg[cid] : 0;
    const REAL inv_m = valid ? inv_sqrt_m[nid] : (REAL)0.0;
    const REAL m0 = (valid && HAS_S_DIR) ? (REAL)free_u[(size_t)nid * 3 + 0] : (REAL)1.0;
    const REAL m1 = (valid && HAS_S_DIR) ? (REAL)free_u[(size_t)nid * 3 + 1] : (REAL)1.0;
    const REAL m2 = (valid && HAS_S_DIR) ? (REAL)free_u[(size_t)nid * 3 + 2] : (REAL)1.0;
    const REAL wdet = valid ? (GLL_W[ix] * GLL_W[iy] * GLL_W[iz] * det) : (REAL)0.0;

    // Pass 1: Stiffness K(U)
    if (mode == 0 || mode == 2) {
        __syncthreads();
        if (valid) {
            sh0[tid] = U1[nid] * inv_m * m0;
            sh1[tid] = U2[nid] * inv_m * m1;
            sh2[tid] = U3[nid] * inv_m * m2;
        }
        __syncthreads();
        if (valid) {
            REAL ux_x = (REAL)0.0, ux_y = (REAL)0.0, ux_z = (REAL)0.0;
            REAL uy_x = (REAL)0.0, uy_y = (REAL)0.0, uy_z = (REAL)0.0;
            REAL uz_x = (REAL)0.0, uz_y = (REAL)0.0, uz_z = (REAL)0.0;
            #pragma unroll
            for (int a = 0; a < P1; ++a) {
                const REAL dx = GLL_D[ix * P1 + a];
                const int idx_x = c_base + (iz * P1 + iy) * P1 + a;
                ux_x += dx * sh0[idx_x]; uy_x += dx * sh1[idx_x]; uz_x += dx * sh2[idx_x];

                const REAL dy = GLL_D[iy * P1 + a];
                const int idx_y = c_base + (iz * P1 + a) * P1 + ix;
                ux_y += dy * sh0[idx_y]; uy_y += dy * sh1[idx_y]; uz_y += dy * sh2[idx_y];

                const REAL dz = GLL_D[iz * P1 + a];
                const int idx_z = c_base + (a * P1 + iy) * P1 + ix;
                ux_z += dz * sh0[idx_z]; uy_z += dz * sh1[idx_z]; uz_z += dz * sh2[idx_z];
            }
            const REAL g00 = ux_x * i00 + ux_y * i10 + ux_z * i20;
            const REAL g01 = ux_x * i01 + ux_y * i11 + ux_z * i21;
            const REAL g02 = ux_x * i02 + ux_y * i12 + ux_z * i22;
            const REAL g10 = uy_x * i00 + uy_y * i10 + uy_z * i20;
            const REAL g11 = uy_x * i01 + uy_y * i11 + uy_z * i21;
            const REAL g12 = uy_x * i02 + uy_y * i12 + uy_z * i22;
            const REAL g20 = uz_x * i00 + uz_y * i10 + uz_z * i20;
            const REAL g21 = uz_x * i01 + uz_y * i11 + uz_z * i21;
            const REAL g22 = uz_x * i02 + uz_y * i12 + uz_z * i22;

            const REAL e0 = g00, e1 = g11, e2 = g22;
            const REAL e3 = g12 + g21, e4 = g02 + g20, e5 = g01 + g10;
            const REAL* D = reg_D + reg * 21;
            const REAL s0 = D[0]*e0 + D[1]*e1 + D[2]*e2 + D[3]*e3 + D[4]*e4 + D[5]*e5;
            const REAL s1 = D[1]*e0 + D[6]*e1 + D[7]*e2 + D[8]*e3 + D[9]*e4 + D[10]*e5;
            const REAL s2 = D[2]*e0 + D[7]*e1 + D[11]*e2 + D[12]*e3 + D[13]*e4 + D[14]*e5;
            const REAL s3 = D[3]*e0 + D[8]*e1 + D[12]*e2 + D[15]*e3 + D[16]*e4 + D[17]*e5;
            const REAL s4 = D[4]*e0 + D[9]*e1 + D[13]*e2 + D[16]*e3 + D[18]*e4 + D[19]*e5;
            const REAL s5 = D[5]*e0 + D[10]*e1 + D[14]*e2 + D[17]*e3 + D[19]*e4 + D[20]*e5;

            p00 += wdet * (s0 * i00 + s5 * i01 + s4 * i02);
            p01 += wdet * (s0 * i10 + s5 * i11 + s4 * i12);
            p02 += wdet * (s0 * i20 + s5 * i21 + s4 * i22);
            p10 += wdet * (s5 * i00 + s1 * i01 + s3 * i02);
            p11 += wdet * (s5 * i10 + s1 * i11 + s3 * i12);
            p12 += wdet * (s5 * i20 + s1 * i21 + s3 * i22);
            p20 += wdet * (s4 * i00 + s3 * i01 + s2 * i02);
            p21 += wdet * (s4 * i10 + s3 * i11 + s2 * i12);
            p22 += wdet * (s4 * i20 + s3 * i21 + s2 * i22);
        }
    }

    // Pass 2: Viscoelastic + beta-sponge damping D(V)
    if (mode == 1 || mode == 2) {
        const int hv = valid ? (int)cell_visco[cid] : 0;
        const int hsp = valid ? (int)cell_sponge[cid] : 0;
        const REAL bg = (valid && hsp != 0 && beta_sp != (REAL)0.0) ? (beta_sp * gamma_node[nid]) : (REAL)0.0;
        __syncthreads();
        if (valid) {
            sh0[tid] = V1[nid] * inv_m * m0;
            sh1[tid] = V2[nid] * inv_m * m1;
            sh2[tid] = V3[nid] * inv_m * m2;
        }
        __syncthreads();
        if (valid && (hv != 0 || bg != (REAL)0.0)) {
            REAL vx_x = (REAL)0.0, vx_y = (REAL)0.0, vx_z = (REAL)0.0;
            REAL vy_x = (REAL)0.0, vy_y = (REAL)0.0, vy_z = (REAL)0.0;
            REAL vz_x = (REAL)0.0, vz_y = (REAL)0.0, vz_z = (REAL)0.0;
            #pragma unroll
            for (int a = 0; a < P1; ++a) {
                const REAL dx = GLL_D[ix * P1 + a];
                const int idx_x = c_base + (iz * P1 + iy) * P1 + a;
                vx_x += dx * sh0[idx_x]; vy_x += dx * sh1[idx_x]; vz_x += dx * sh2[idx_x];

                const REAL dy = GLL_D[iy * P1 + a];
                const int idx_y = c_base + (iz * P1 + a) * P1 + ix;
                vx_y += dy * sh0[idx_y]; vy_y += dy * sh1[idx_y]; vz_y += dy * sh2[idx_y];

                const REAL dz = GLL_D[iz * P1 + a];
                const int idx_z = c_base + (a * P1 + iy) * P1 + ix;
                vx_z += dz * sh0[idx_z]; vy_z += dz * sh1[idx_z]; vz_z += dz * sh2[idx_z];
            }
            const REAL g00 = vx_x * i00 + vx_y * i10 + vx_z * i20;
            const REAL g01 = vx_x * i01 + vx_y * i11 + vx_z * i21;
            const REAL g02 = vx_x * i02 + vx_y * i12 + vx_z * i22;
            const REAL g10 = vy_x * i00 + vy_y * i10 + vy_z * i20;
            const REAL g11 = vy_x * i01 + vy_y * i11 + vy_z * i21;
            const REAL g12 = vy_x * i02 + vy_y * i12 + vy_z * i22;
            const REAL g20 = vz_x * i00 + vz_y * i10 + vz_z * i20;
            const REAL g21 = vz_x * i01 + vz_y * i11 + vz_z * i21;
            const REAL g22 = vz_x * i02 + vz_y * i12 + vz_z * i22;
            const REAL e0 = g00, e1 = g11, e2 = g22;
            const REAL e3 = g12 + g21, e4 = g02 + g20, e5 = g01 + g10;
            REAL s0 = (REAL)0.0, s1 = (REAL)0.0, s2 = (REAL)0.0;
            REAL s3 = (REAL)0.0, s4 = (REAL)0.0, s5 = (REAL)0.0;
            if (hv != 0) {
                const REAL* Dv = reg_Dv + reg * 21;
                s0 += Dv[0]*e0 + Dv[1]*e1 + Dv[2]*e2 + Dv[3]*e3 + Dv[4]*e4 + Dv[5]*e5;
                s1 += Dv[1]*e0 + Dv[6]*e1 + Dv[7]*e2 + Dv[8]*e3 + Dv[9]*e4 + Dv[10]*e5;
                s2 += Dv[2]*e0 + Dv[7]*e1 + Dv[11]*e2 + Dv[12]*e3 + Dv[13]*e4 + Dv[14]*e5;
                s3 += Dv[3]*e0 + Dv[8]*e1 + Dv[12]*e2 + Dv[15]*e3 + Dv[16]*e4 + Dv[17]*e5;
                s4 += Dv[4]*e0 + Dv[9]*e1 + Dv[13]*e2 + Dv[16]*e3 + Dv[18]*e4 + Dv[19]*e5;
                s5 += Dv[5]*e0 + Dv[10]*e1 + Dv[14]*e2 + Dv[17]*e3 + Dv[19]*e4 + Dv[20]*e5;
            }
            if (bg != (REAL)0.0) {
                const REAL* D = reg_D + reg * 21;
                s0 += bg * (D[0]*e0 + D[1]*e1 + D[2]*e2 + D[3]*e3 + D[4]*e4 + D[5]*e5);
                s1 += bg * (D[1]*e0 + D[6]*e1 + D[7]*e2 + D[8]*e3 + D[9]*e4 + D[10]*e5);
                s2 += bg * (D[2]*e0 + D[7]*e1 + D[11]*e2 + D[12]*e3 + D[13]*e4 + D[14]*e5);
                s3 += bg * (D[3]*e0 + D[8]*e1 + D[12]*e2 + D[15]*e3 + D[16]*e4 + D[17]*e5);
                s4 += bg * (D[4]*e0 + D[9]*e1 + D[13]*e2 + D[16]*e3 + D[18]*e4 + D[19]*e5);
                s5 += bg * (D[5]*e0 + D[10]*e1 + D[14]*e2 + D[17]*e3 + D[19]*e4 + D[20]*e5);
            }
            p00 += wdet * (s0 * i00 + s5 * i01 + s4 * i02);
            p01 += wdet * (s0 * i10 + s5 * i11 + s4 * i12);
            p02 += wdet * (s0 * i20 + s5 * i21 + s4 * i22);
            p10 += wdet * (s5 * i00 + s1 * i01 + s3 * i02);
            p11 += wdet * (s5 * i10 + s1 * i11 + s3 * i12);
            p12 += wdet * (s5 * i20 + s1 * i21 + s3 * i22);
            p20 += wdet * (s4 * i00 + s3 * i01 + s2 * i02);
            p21 += wdet * (s4 * i10 + s3 * i11 + s2 * i12);
            p22 += wdet * (s4 * i20 + s3 * i21 + s2 * i22);
        }
    }

    // Contract P[comp, ref] with D^T across 3 shared-memory passes (one component at a time -> 3 arrays!)
    REAL out0 = (REAL)0.0, out1 = (REAL)0.0, out2 = (REAL)0.0;
    __syncthreads();
    sh0[tid] = p00; sh1[tid] = p01; sh2[tid] = p02;
    __syncthreads();
    if (valid) {
        #pragma unroll
        for (int a = 0; a < P1; ++a) {
            out0 += GLL_D[a * P1 + ix] * sh0[c_base + (iz * P1 + iy) * P1 + a];
            out0 += GLL_D[a * P1 + iy] * sh1[c_base + (iz * P1 + a) * P1 + ix];
            out0 += GLL_D[a * P1 + iz] * sh2[c_base + (a * P1 + iy) * P1 + ix];
        }
    }
    __syncthreads();
    sh0[tid] = p10; sh1[tid] = p11; sh2[tid] = p12;
    __syncthreads();
    if (valid) {
        #pragma unroll
        for (int a = 0; a < P1; ++a) {
            out1 += GLL_D[a * P1 + ix] * sh0[c_base + (iz * P1 + iy) * P1 + a];
            out1 += GLL_D[a * P1 + iy] * sh1[c_base + (iz * P1 + a) * P1 + ix];
            out1 += GLL_D[a * P1 + iz] * sh2[c_base + (a * P1 + iy) * P1 + ix];
        }
    }
    __syncthreads();
    sh0[tid] = p20; sh1[tid] = p21; sh2[tid] = p22;
    __syncthreads();
    if (valid) {
        #pragma unroll
        for (int a = 0; a < P1; ++a) {
            out2 += GLL_D[a * P1 + ix] * sh0[c_base + (iz * P1 + iy) * P1 + a];
            out2 += GLL_D[a * P1 + iy] * sh1[c_base + (iz * P1 + a) * P1 + ix];
            out2 += GLL_D[a * P1 + iz] * sh2[c_base + (a * P1 + iy) * P1 + ix];
        }
        R1[nid] += out0;
        R2[nid] += out1;
        R3[nid] += out2;
    }
}

__global__ LAUNCH_BOUNDS_OP void uhex_3d_fluid_op(
    const REAL* __restrict__ P,
    const REAL* __restrict__ W,
    REAL* __restrict__ R,
    const REAL* __restrict__ coords,
    const int* __restrict__ conn,
    const int* __restrict__ color_cells,
    const REAL* __restrict__ cell_inv_rho,
    const signed char* __restrict__ cell_sponge,
    const REAL* __restrict__ inv_sqrt_m,
    const signed char* __restrict__ free_p,
    const REAL* __restrict__ gamma_node,
    int n_color_cells,
    int mode,  // 0=K(P), 1=D_beta(W), 2=K(P)+D_beta(W)
    REAL beta_sp
) {
    __shared__ REAL sh0[KC * P3];
    __shared__ REAL sh1[KC * P3];
    __shared__ REAL sh2[KC * P3];

    const int tid = threadIdx.x;
    const int lc = tid / P3;
    const int lnode = tid - lc * P3;
    const int c_slot = blockIdx.x * KC + lc;
    const int valid = (c_slot < n_color_cells);

    const int iz = lnode / (P1 * P1);
    const int rem_z = lnode - iz * (P1 * P1);
    const int iy = rem_z / P1;
    const int ix = rem_z - iy * P1;
    const int c_base = lc * P3;

    int cid = 0;
    int nid = 0;
    if (valid) {
        cid = color_cells[c_slot];
        nid = conn[(size_t)cid * P3 + lnode];
        sh0[tid] = coords[(size_t)nid * 3 + 0];
        sh1[tid] = coords[(size_t)nid * 3 + 1];
        sh2[tid] = coords[(size_t)nid * 3 + 2];
    } else {
        sh0[tid] = (REAL)0.0; sh1[tid] = (REAL)0.0; sh2[tid] = (REAL)0.0;
    }
    __syncthreads();

    REAL j00 = (REAL)0.0, j01 = (REAL)0.0, j02 = (REAL)0.0;
    REAL j10 = (REAL)0.0, j11 = (REAL)0.0, j12 = (REAL)0.0;
    REAL j20 = (REAL)0.0, j21 = (REAL)0.0, j22 = (REAL)0.0;
    if (valid) {
        #pragma unroll
        for (int a = 0; a < P1; ++a) {
            const REAL dx = GLL_D[ix * P1 + a];
            const int idx_x = c_base + (iz * P1 + iy) * P1 + a;
            j00 += dx * sh0[idx_x]; j10 += dx * sh1[idx_x]; j20 += dx * sh2[idx_x];
            const REAL dy = GLL_D[iy * P1 + a];
            const int idx_y = c_base + (iz * P1 + a) * P1 + ix;
            j01 += dy * sh0[idx_y]; j11 += dy * sh1[idx_y]; j21 += dy * sh2[idx_y];
            const REAL dz = GLL_D[iz * P1 + a];
            const int idx_z = c_base + (a * P1 + iy) * P1 + ix;
            j02 += dz * sh0[idx_z]; j12 += dz * sh1[idx_z]; j22 += dz * sh2[idx_z];
        }
    }
    REAL det = (REAL)1.0;
    REAL i00 = (REAL)1.0, i01 = (REAL)0.0, i02 = (REAL)0.0;
    REAL i10 = (REAL)0.0, i11 = (REAL)1.0, i12 = (REAL)0.0;
    REAL i20 = (REAL)0.0, i21 = (REAL)0.0, i22 = (REAL)1.0;
    if (valid) {
        invert_3x3(j00, j01, j02, j10, j11, j12, j20, j21, j22,
                   det, i00, i01, i02, i10, i11, i12, i20, i21, i22);
    }

    const REAL inv_m = valid ? inv_sqrt_m[nid] : (REAL)0.0;
    const REAL fp = (valid && HAS_F_DIR) ? (REAL)free_p[nid] : (REAL)1.0;
    const REAL irho = valid ? cell_inv_rho[cid] : (REAL)0.0;
    const REAL wdet = valid ? (GLL_W[ix] * GLL_W[iy] * GLL_W[iz] * det * irho) : (REAL)0.0;

    REAL q0 = (REAL)0.0, q1 = (REAL)0.0, q2 = (REAL)0.0;
    if (mode == 0 || mode == 2) {
        __syncthreads();
        sh0[tid] = valid ? (P[nid] * inv_m * fp) : (REAL)0.0;
        __syncthreads();
        if (valid) {
            REAL px = (REAL)0.0, py = (REAL)0.0, pz = (REAL)0.0;
            #pragma unroll
            for (int a = 0; a < P1; ++a) {
                px += GLL_D[ix * P1 + a] * sh0[c_base + (iz * P1 + iy) * P1 + a];
                py += GLL_D[iy * P1 + a] * sh0[c_base + (iz * P1 + a) * P1 + ix];
                pz += GLL_D[iz * P1 + a] * sh0[c_base + (a * P1 + iy) * P1 + ix];
            }
            const REAL gx = px * i00 + py * i10 + pz * i20;
            const REAL gy = px * i01 + py * i11 + pz * i21;
            const REAL gz = px * i02 + py * i12 + pz * i22;
            q0 += wdet * (gx * i00 + gy * i01 + gz * i02);
            q1 += wdet * (gx * i10 + gy * i11 + gz * i12);
            q2 += wdet * (gx * i20 + gy * i21 + gz * i22);
        }
    }
    if ((mode == 1 || mode == 2) && beta_sp != (REAL)0.0) {
        const int hsp = valid ? (int)cell_sponge[cid] : 0;
        const REAL bg = (valid && hsp != 0) ? (beta_sp * gamma_node[nid]) : (REAL)0.0;
        __syncthreads();
        sh0[tid] = valid ? (W[nid] * inv_m * fp) : (REAL)0.0;
        __syncthreads();
        if (valid && bg != (REAL)0.0) {
            REAL wx = (REAL)0.0, wy = (REAL)0.0, wz = (REAL)0.0;
            #pragma unroll
            for (int a = 0; a < P1; ++a) {
                wx += GLL_D[ix * P1 + a] * sh0[c_base + (iz * P1 + iy) * P1 + a];
                wy += GLL_D[iy * P1 + a] * sh0[c_base + (iz * P1 + a) * P1 + ix];
                wz += GLL_D[iz * P1 + a] * sh0[c_base + (a * P1 + iy) * P1 + ix];
            }
            const REAL gx = wx * i00 + wy * i10 + wz * i20;
            const REAL gy = wx * i01 + wy * i11 + wz * i21;
            const REAL gz = wx * i02 + wy * i12 + wz * i22;
            const REAL wb = wdet * bg;
            q0 += wb * (gx * i00 + gy * i01 + gz * i02);
            q1 += wb * (gx * i10 + gy * i11 + gz * i12);
            q2 += wb * (gx * i20 + gy * i21 + gz * i22);
        }
    }
    __syncthreads();
    sh0[tid] = q0; sh1[tid] = q1; sh2[tid] = q2;
    __syncthreads();
    if (valid) {
        REAL out = (REAL)0.0;
        #pragma unroll
        for (int a = 0; a < P1; ++a) {
            out += GLL_D[a * P1 + ix] * sh0[c_base + (iz * P1 + iy) * P1 + a];
            out += GLL_D[a * P1 + iy] * sh1[c_base + (iz * P1 + a) * P1 + ix];
            out += GLL_D[a * P1 + iz] * sh2[c_base + (a * P1 + iy) * P1 + ix];
        }
        R[nid] += out;
    }
}

__global__ void uhex_3d_iface_s_coupling(
    REAL* __restrict__ A1, REAL* __restrict__ A2, REAL* __restrict__ A3,
    const REAL* __restrict__ P_in,
    const int* __restrict__ iface_s,
    const int* __restrict__ iface_f,
    const REAL* __restrict__ iface_c,
    int n_iface
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_iface) return;
    const int sn = iface_s[k];
    const REAL pf = P_in[iface_f[k]];
    A1[sn] -= iface_c[(size_t)k * 3 + 0] * pf;
    A2[sn] -= iface_c[(size_t)k * 3 + 1] * pf;
    A3[sn] -= iface_c[(size_t)k * 3 + 2] * pf;
}

__global__ void uhex_3d_iface_f_coupling(
    REAL* __restrict__ AP,
    const REAL* __restrict__ S1, const REAL* __restrict__ S2, const REAL* __restrict__ S3,
    const int* __restrict__ iface_s,
    const int* __restrict__ iface_f,
    const REAL* __restrict__ iface_c,
    int n_iface
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_iface) return;
    const int sn = iface_s[k];
    const int fn = iface_f[k];
    AP[fn] += iface_c[(size_t)k * 3 + 0] * S1[sn]
            + iface_c[(size_t)k * 3 + 1] * S2[sn]
            + iface_c[(size_t)k * 3 + 2] * S3[sn];
}

__global__ void uhex_3d_solid_accel(
    REAL* __restrict__ A1, REAL* __restrict__ A2, REAL* __restrict__ A3,
    REAL* __restrict__ R1, REAL* __restrict__ R2, REAL* __restrict__ R3,
    const REAL* __restrict__ V1_in, const REAL* __restrict__ V2_in, const REAL* __restrict__ V3_in,
    const REAL* __restrict__ inv_sqrt_m,
    const signed char* __restrict__ free_u,
    const REAL* __restrict__ gamma_node,
    const REAL* __restrict__ load_u1,
    const REAL* __restrict__ load_u2,
    const REAL* __restrict__ load_u3,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset, int stage_idx, int src_stride,
    int n_nodes, REAL alpha_sp, int with_alpha
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_nodes) return;
    const REAL inv_m = inv_sqrt_m[i];
    REAL a1 = -R1[i] * inv_m;
    REAL a2 = -R2[i] * inv_m;
    REAL a3 = -R3[i] * inv_m;
    R1[i] = (REAL)0.0; R2[i] = (REAL)0.0; R3[i] = (REAL)0.0;
    if (with_alpha && alpha_sp != (REAL)0.0) {
        const REAL da = alpha_sp * gamma_node[i];
        a1 -= da * V1_in[i];
        a2 -= da * V2_in[i];
        a3 -= da * V3_in[i];
    }
    const REAL sf = src_table[((size_t)(d_step[0] + step_offset) * 4 + (size_t)stage_idx) * (size_t)src_stride];
    if (sf != (REAL)0.0) {
        if (load_u1 != 0) a1 += sf * load_u1[i];
        if (load_u2 != 0) a2 += sf * load_u2[i];
        if (load_u3 != 0) a3 += sf * load_u3[i];
    }
    if (HAS_S_DIR) {
        a1 *= (REAL)free_u[(size_t)i * 3 + 0];
        a2 *= (REAL)free_u[(size_t)i * 3 + 1];
        a3 *= (REAL)free_u[(size_t)i * 3 + 2];
    }
    A1[i] = a1; A2[i] = a2; A3[i] = a3;
}

__global__ void uhex_3d_solid_rk4_step(
    REAL* __restrict__ U1_b, REAL* __restrict__ U2_b, REAL* __restrict__ U3_b,
    REAL* __restrict__ V1_b, REAL* __restrict__ V2_b, REAL* __restrict__ V3_b,
    const REAL* V1_in, const REAL* V2_in, const REAL* V3_in,
    const REAL* __restrict__ A1, const REAL* __restrict__ A2, const REAL* __restrict__ A3,
    REAL* __restrict__ U1_o, REAL* __restrict__ U2_o, REAL* __restrict__ U3_o,
    REAL* V1_o, REAL* V2_o, REAL* V3_o,
    REAL* __restrict__ acc_u1, REAL* __restrict__ acc_u2, REAL* __restrict__ acc_u3,
    REAL* __restrict__ acc_v1, REAL* __restrict__ acc_v2, REAL* __restrict__ acc_v3,
    const signed char* __restrict__ free_u,
    int stage_idx, int n_nodes, REAL dt
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_nodes) return;
    REAL a1 = A1[i], a2 = A2[i], a3 = A3[i];
    if (HAS_S_DIR) {
        a1 *= (REAL)free_u[(size_t)i * 3 + 0];
        a2 *= (REAL)free_u[(size_t)i * 3 + 1];
        a3 *= (REAL)free_u[(size_t)i * 3 + 2];
    }
    const REAL v1 = V1_in[i], v2 = V2_in[i], v3 = V3_in[i];
    if (stage_idx == 0) {
        acc_u1[i] = v1; acc_u2[i] = v2; acc_u3[i] = v3;
        acc_v1[i] = a1; acc_v2[i] = a2; acc_v3[i] = a3;
        const REAL h = (REAL)0.5 * dt;
        U1_o[i] = U1_b[i] + h * v1; U2_o[i] = U2_b[i] + h * v2; U3_o[i] = U3_b[i] + h * v3;
        V1_o[i] = V1_b[i] + h * a1; V2_o[i] = V2_b[i] + h * a2; V3_o[i] = V3_b[i] + h * a3;
    } else if (stage_idx == 1) {
        acc_u1[i] += (REAL)2.0 * v1; acc_u2[i] += (REAL)2.0 * v2; acc_u3[i] += (REAL)2.0 * v3;
        acc_v1[i] += (REAL)2.0 * a1; acc_v2[i] += (REAL)2.0 * a2; acc_v3[i] += (REAL)2.0 * a3;
        const REAL h = (REAL)0.5 * dt;
        U1_o[i] = U1_b[i] + h * v1; U2_o[i] = U2_b[i] + h * v2; U3_o[i] = U3_b[i] + h * v3;
        V1_o[i] = V1_b[i] + h * a1; V2_o[i] = V2_b[i] + h * a2; V3_o[i] = V3_b[i] + h * a3;
    } else if (stage_idx == 2) {
        acc_u1[i] += (REAL)2.0 * v1; acc_u2[i] += (REAL)2.0 * v2; acc_u3[i] += (REAL)2.0 * v3;
        acc_v1[i] += (REAL)2.0 * a1; acc_v2[i] += (REAL)2.0 * a2; acc_v3[i] += (REAL)2.0 * a3;
        U1_o[i] = U1_b[i] + dt * v1; U2_o[i] = U2_b[i] + dt * v2; U3_o[i] = U3_b[i] + dt * v3;
        V1_o[i] = V1_b[i] + dt * a1; V2_o[i] = V2_b[i] + dt * a2; V3_o[i] = V3_b[i] + dt * a3;
    } else {
        const REAL c6 = dt / (REAL)6.0;
        U1_b[i] += c6 * (acc_u1[i] + v1);
        U2_b[i] += c6 * (acc_u2[i] + v2);
        U3_b[i] += c6 * (acc_u3[i] + v3);
        V1_b[i] += c6 * (acc_v1[i] + a1);
        V2_b[i] += c6 * (acc_v2[i] + a2);
        V3_b[i] += c6 * (acc_v3[i] + a3);
    }
}

__global__ void uhex_3d_fluid_accel(
    REAL* __restrict__ AP,
    REAL* __restrict__ RP,
    const REAL* __restrict__ W_in,
    const REAL* __restrict__ inv_sqrt_m,
    const signed char* __restrict__ free_p,
    const REAL* __restrict__ rad_diag,
    const REAL* __restrict__ gamma_node,
    const REAL* __restrict__ load_p0,
    const REAL* __restrict__ load_dp,
    const REAL* __restrict__ h0,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset, int stage_idx, int src_stride,
    int n_nodes, REAL alpha_sp, int wave_mode
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_nodes) return;
    const REAL r_val = RP[i];
    RP[i] = (REAL)0.0;
    if (HAS_F_DIR && !free_p[i]) {
        AP[i] = (REAL)0.0;
        return;
    }
    REAL ap = -r_val * inv_sqrt_m[i];
    if (!wave_mode) {
        const REAL dd = rad_diag[i] + alpha_sp * gamma_node[i];
        if (dd != (REAL)0.0) ap -= dd * W_in[i];
        const size_t s_off = ((size_t)(d_step[0] + step_offset) * 4 + (size_t)stage_idx) * (size_t)src_stride;
        if (load_p0 != 0) ap += src_table[s_off] * load_p0[i];
        if (src_stride > 1 && load_dp != 0) ap += src_table[s_off + 1] * load_dp[i];
    } else {
        if (h0 != 0) ap += h0[i];
        const size_t s_off = ((size_t)(d_step[0] + step_offset) * 4 + (size_t)stage_idx) * (size_t)src_stride;
        if (src_stride >= 2 && load_p0 != 0) ap += src_table[s_off + 1] * load_p0[i];
        if (src_stride >= 3 && load_dp != 0) ap += src_table[s_off + 2] * load_dp[i];
    }
    AP[i] = ap;
}

__global__ void uhex_3d_phased_fluid_add(
    REAL* __restrict__ AP,
    const signed char* __restrict__ free_p,
    const int* __restrict__ ph_nodes,
    const REAL* __restrict__ ph_weights,
    const int* __restrict__ ph_elem,
    const REAL* __restrict__ ph_src,
    const int* __restrict__ d_step,
    int step_offset, int stage_idx, int n_steps_4, int n_entries
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_entries) return;
    const int nid = ph_nodes[idx];
    if (HAS_F_DIR && !free_p[nid]) return;
    const int eid = ph_elem[idx];
    const size_t t_idx = (size_t)(d_step[0] + step_offset) * 4 + (size_t)stage_idx;
    const REAL sf = ph_src[(size_t)eid * (size_t)n_steps_4 + t_idx];
    if (sf != (REAL)0.0) atomicAdd(&AP[nid], sf * ph_weights[idx]);
}

__global__ void uhex_3d_fluid_rk4_step(
    REAL* __restrict__ P_b, REAL* __restrict__ W_b, REAL* __restrict__ I_b,
    const REAL* P_in, const REAL* W_in,
    const REAL* __restrict__ AP,
    REAL* P_o, REAL* W_o,
    REAL* __restrict__ acc_p, REAL* __restrict__ acc_w, REAL* __restrict__ acc_I,
    const signed char* __restrict__ free_p,
    int stage_idx, int n_nodes, REAL dt, int wave_mode
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_nodes) return;
    if (HAS_F_DIR && !free_p[i]) {
        if (stage_idx < 3) { P_o[i] = (REAL)0.0; W_o[i] = (REAL)0.0; }
        return;
    }
    const REAL ap = AP[i];
    if (!wave_mode) {
        const REAL pi = P_in[i], wi = W_in[i];
        if (stage_idx == 0) {
            acc_p[i] = wi; acc_w[i] = ap; acc_I[i] = pi;
            const REAL h = (REAL)0.5 * dt;
            P_o[i] = P_b[i] + h * wi; W_o[i] = W_b[i] + h * ap;
        } else if (stage_idx == 1) {
            acc_p[i] += (REAL)2.0 * wi; acc_w[i] += (REAL)2.0 * ap; acc_I[i] += (REAL)2.0 * pi;
            const REAL h = (REAL)0.5 * dt;
            P_o[i] = P_b[i] + h * wi; W_o[i] = W_b[i] + h * ap;
        } else if (stage_idx == 2) {
            acc_p[i] += (REAL)2.0 * wi; acc_w[i] += (REAL)2.0 * ap; acc_I[i] += (REAL)2.0 * pi;
            P_o[i] = P_b[i] + dt * wi; W_o[i] = W_b[i] + dt * ap;
        } else {
            const REAL c6 = dt / (REAL)6.0;
            P_b[i] += c6 * (acc_p[i] + wi);
            W_b[i] += c6 * (acc_w[i] + ap);
            I_b[i] += c6 * (acc_I[i] + pi);
        }
    } else {
        // Wave-RK4: W_b holds z (=I), P_b holds p; dz/dt = p, dp/dt = AP
        const REAL pi = P_in[i];
        if (stage_idx == 0) {
            acc_w[i] = pi; acc_p[i] = ap;
            const REAL h = (REAL)0.5 * dt;
            W_o[i] = W_b[i] + h * pi; P_o[i] = P_b[i] + h * ap;
        } else if (stage_idx == 1) {
            acc_w[i] += (REAL)2.0 * pi; acc_p[i] += (REAL)2.0 * ap;
            const REAL h = (REAL)0.5 * dt;
            W_o[i] = W_b[i] + h * pi; P_o[i] = P_b[i] + h * ap;
        } else if (stage_idx == 2) {
            acc_w[i] += (REAL)2.0 * pi; acc_p[i] += (REAL)2.0 * ap;
            W_o[i] = W_b[i] + dt * pi; P_o[i] = P_b[i] + dt * ap;
        } else {
            const REAL c6 = dt / (REAL)6.0;
            W_b[i] += c6 * (acc_w[i] + pi);
            P_b[i] += c6 * (acc_p[i] + ap);
        }
    }
}

__global__ void uhex_3d_rkl2_solid_stage(
    const REAL* Y0_1, const REAL* Y0_2, const REAL* Y0_3,
    const REAL* YM1_1, const REAL* YM1_2, const REAL* YM1_3,
    const REAL* YM2_1, const REAL* YM2_2, const REAL* YM2_3,
    REAL* __restrict__ L0_1, REAL* __restrict__ L0_2, REAL* __restrict__ L0_3,
    REAL* __restrict__ R1, REAL* __restrict__ R2, REAL* __restrict__ R3,
    REAL* YN_1, REAL* YN_2, REAL* YN_3,
    const REAL* __restrict__ inv_sqrt_m,
    const signed char* __restrict__ free_u,
    const REAL* __restrict__ gamma_node,
    int n_nodes, int is_first, REAL alpha_sp,
    REAL c_mu, REAL c_nu, REAL c_0, REAL c_mt, REAL c_gt
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_nodes) return;
    const REAL inv_m = inv_sqrt_m[i];
    const REAL da = alpha_sp * gamma_node[i];
    REAL l1 = -R1[i] * inv_m - da * YM1_1[i];
    REAL l2 = -R2[i] * inv_m - da * YM1_2[i];
    REAL l3 = -R3[i] * inv_m - da * YM1_3[i];
    R1[i] = (REAL)0.0; R2[i] = (REAL)0.0; R3[i] = (REAL)0.0;
    if (HAS_S_DIR) {
        l1 *= (REAL)free_u[(size_t)i * 3 + 0];
        l2 *= (REAL)free_u[(size_t)i * 3 + 1];
        l3 *= (REAL)free_u[(size_t)i * 3 + 2];
    }
    if (is_first) {
        L0_1[i] = l1; L0_2[i] = l2; L0_3[i] = l3;
        YN_1[i] = Y0_1[i] + c_mt * l1;
        YN_2[i] = Y0_2[i] + c_mt * l2;
        YN_3[i] = Y0_3[i] + c_mt * l3;
    } else {
        YN_1[i] = c_mu * YM1_1[i] + c_nu * YM2_1[i] + c_0 * Y0_1[i] + c_mt * l1 + c_gt * L0_1[i];
        YN_2[i] = c_mu * YM1_2[i] + c_nu * YM2_2[i] + c_0 * Y0_2[i] + c_mt * l2 + c_gt * L0_2[i];
        YN_3[i] = c_mu * YM1_3[i] + c_nu * YM2_3[i] + c_0 * Y0_3[i] + c_mt * l3 + c_gt * L0_3[i];
    }
}

__global__ void uhex_3d_rkl2_fluid_stage(
    const REAL* Y0, const REAL* YM1, const REAL* YM2,
    REAL* __restrict__ L0, REAL* __restrict__ RP, REAL* YN,
    const REAL* __restrict__ inv_sqrt_m,
    const signed char* __restrict__ free_p,
    const REAL* __restrict__ rad_diag,
    const REAL* __restrict__ gamma_node,
    int n_nodes, int is_first, REAL alpha_sp,
    REAL c_mu, REAL c_nu, REAL c_0, REAL c_mt, REAL c_gt
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_nodes) return;
    const REAL r_val = RP[i];
    RP[i] = (REAL)0.0;
    if (HAS_F_DIR && !free_p[i]) {
        if (is_first) L0[i] = (REAL)0.0;
        YN[i] = (REAL)0.0;
        return;
    }
    const REAL lp = -r_val * inv_sqrt_m[i] - (rad_diag[i] + alpha_sp * gamma_node[i]) * YM1[i];
    if (is_first) {
        L0[i] = lp;
        YN[i] = Y0[i] + c_mt * lp;
    } else {
        YN[i] = c_mu * YM1[i] + c_nu * YM2[i] + c_0 * Y0[i] + c_mt * lp + c_gt * L0[i];
    }
}

__global__ void uhex_3d_sample_sensors(
    const REAL* __restrict__ F1, const REAL* __restrict__ F2, const REAL* __restrict__ F3,
    const REAL* __restrict__ inv_sqrt_m,
    const int* __restrict__ sens_nodes,
    const REAL* __restrict__ sens_w,
    const REAL* __restrict__ sens_dwx,
    const REAL* __restrict__ sens_dwy,
    const REAL* __restrict__ sens_dwz,
    const REAL* __restrict__ pres_val,
    const REAL* __restrict__ pres_gx,
    const REAL* __restrict__ pres_gy,
    const REAL* __restrict__ pres_gz,
    const REAL* __restrict__ pres_hist,
    REAL* __restrict__ ring,
    const int* __restrict__ d_row,
    const int* __restrict__ d_sample_idx,
    int n_sensors, int obs_mode
) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_sensors) return;
    const int row = d_row[0];
    const size_t base = (size_t)s * P3;
    if (obs_mode == 0) {
        REAL o1 = (REAL)0.0, o2 = (REAL)0.0, o3 = (REAL)0.0;
        for (int q = 0; q < P3; ++q) {
            const int nid = sens_nodes[base + q];
            const REAL wt = sens_w[base + q] * inv_sqrt_m[nid];
            o1 += wt * F1[nid]; o2 += wt * F2[nid]; o3 += wt * F3[nid];
        }
        const size_t ro = (size_t)row * (size_t)(3 * n_sensors) + (size_t)(3 * s);
        ring[ro + 0] = o1; ring[ro + 1] = o2; ring[ro + 2] = o3;
    } else if (obs_mode == 1) {
        REAL op = (REAL)0.0;
        for (int q = 0; q < P3; ++q) {
            const int nid = sens_nodes[base + q];
            op += sens_w[base + q] * inv_sqrt_m[nid] * F1[nid];
        }
        if (pres_val != 0 && pres_hist != 0) op += pres_hist[d_sample_idx[0]] * pres_val[s];
        ring[(size_t)row * (size_t)n_sensors + (size_t)s] = op;
    } else {
        REAL vx = (REAL)0.0, vy = (REAL)0.0, vz = (REAL)0.0;
        for (int q = 0; q < P3; ++q) {
            const int nid = sens_nodes[base + q];
            const REAL pv = F1[nid] * inv_sqrt_m[nid];
            vx += sens_dwx[base + q] * pv;
            vy += sens_dwy[base + q] * pv;
            vz += sens_dwz[base + q] * pv;
        }
        if (pres_gx != 0 && pres_hist != 0) {
            const REAL gI = pres_hist[d_sample_idx[0]];
            vx += gI * pres_gx[s]; vy += gI * pres_gy[s]; vz += gI * pres_gz[s];
        }
        const size_t ro = (size_t)row * (size_t)(3 * n_sensors) + (size_t)(3 * s);
        ring[ro + 0] = vx; ring[ro + 1] = vy; ring[ro + 2] = vz;
    }
}

__global__ void uhex_3d_bump_counters(
    int* __restrict__ d_step, int ds,
    int* __restrict__ d_row, int dr,
    int* __restrict__ d_sample_idx, int dsi
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (d_step != 0 && ds != 0) d_step[0] += ds;
        if (d_row != 0 && dr != 0) d_row[0] += dr;
        if (d_sample_idx != 0 && dsi != 0) d_sample_idx[0] += dsi;
    }
}
"""


@lru_cache(maxsize=64)
def _compile_uhex_3d_module(
    degree: int,
    dtype_name: str,
    device_id: int = 0,
    *,
    has_s_dir: bool = False,
    has_f_dir: bool = True,
) -> Any:
    ensure_cuda_dll_directories()
    import cupy as cp

    kc, blk = sem_gll_3d_block_size(degree)
    real = "float" if dtype_name == "float32" else "double"
    p1 = int(degree) + 1
    _, w_gll, D_gll = _gll_1d_m11(degree)
    sfx = "f" if dtype_name == "float32" else ""
    d_vals = ", ".join(f"{float(v):.17e}{sfx}" for v in D_gll.ravel())
    w_vals = ", ".join(f"{float(v):.17e}{sfx}" for v in w_gll.ravel())
    # Launch bounds prevent register spills across Q1-Q4 FP64 on SM 8.x
    lb_op = f"__launch_bounds__({blk}, 2)" if dtype_name == "float64" else ""
    src = (
        f"#define DEG {int(degree)}\n"
        f"#define P1 {p1}\n"
        f"#define KC {kc}\n"
        f"#define BLOCK_SIZE {blk}\n"
        f"#define REAL {real}\n"
        f"#define LAUNCH_BOUNDS_OP {lb_op}\n"
        f"#define HAS_S_DIR {1 if has_s_dir else 0}\n"
        f"#define HAS_F_DIR {1 if has_f_dir else 0}\n"
        f"__constant__ REAL GLL_D[{p1 * p1}] = {{{d_vals}}};\n"
        f"__constant__ REAL GLL_W[{p1}] = {{{w_vals}}};\n"
        'extern "C" {\n' + _UHEX_3D_CUDA_BODY + '\n}  // extern "C"\n'
    )
    with cp.cuda.Device(device_id):
        mod = cp.RawModule(code=src, options=("--std=c++11",))
        for name in (
            "uhex_3d_solid_op",
            "uhex_3d_fluid_op",
            "uhex_3d_iface_s_coupling",
            "uhex_3d_iface_f_coupling",
            "uhex_3d_solid_accel",
            "uhex_3d_solid_rk4_step",
            "uhex_3d_fluid_accel",
            "uhex_3d_fluid_rk4_step",
            "uhex_3d_rkl2_solid_stage",
            "uhex_3d_rkl2_fluid_stage",
            "uhex_3d_sample_sensors",
            "uhex_3d_bump_counters",
        ):
            mod.get_function(name)
    return mod


def _cuda_device_id(device: DeviceInfo) -> int:
    """Parse CUDA device ordinal from ``DeviceInfo.device`` (e.g. ``'cuda:1' -> 1``)."""
    return int(device.device.split(":", 1)[1]) if ":" in device.device else 0


class UnstructuredHexCUDAExecutor3D:
    """CuPy CUDA-Graph executor for curved unstructured 3D GLL hexahedra (``Q1-Q4``)."""

    def __init__(
        self,
        model: UnstructuredHexModel3D,
        device: DeviceInfo,
        *,
        precision: str = "double",
        cuda_graphs: bool = True,
    ) -> None:
        ensure_cuda_dll_directories()
        import cupy as cp

        self.model = model
        self.device = device
        self.device_id = _cuda_device_id(device)
        prec = _normalize_precision(precision)
        self.dtype = np.dtype(np.float32 if prec == "single" else np.float64)
        self.precision = prec
        self.cuda_graphs_requested = bool(cuda_graphs)
        self.used_cuda_graphs = False
        self.engine_name = "matrix_free_uhex_cuda_3d"
        self._kc, self._op_blk = sem_gll_3d_block_size(model.degree)
        self._scalar = np.float32 if self.dtype == np.float32 else np.float64

        self._mod = _compile_uhex_3d_module(
            model.degree,
            self.dtype.name,
            self.device_id,
            has_s_dir=model.has_s_dir,
            has_f_dir=model.has_f_dir,
        )
        self._k_s_op = self._mod.get_function("uhex_3d_solid_op")
        self._k_f_op = self._mod.get_function("uhex_3d_fluid_op")
        self._k_if_s = self._mod.get_function("uhex_3d_iface_s_coupling")
        self._k_if_f = self._mod.get_function("uhex_3d_iface_f_coupling")
        self._k_s_acc = self._mod.get_function("uhex_3d_solid_accel")
        self._k_s_rk4 = self._mod.get_function("uhex_3d_solid_rk4_step")
        self._k_f_acc = self._mod.get_function("uhex_3d_fluid_accel")
        self._k_f_phased = self._mod.get_function("uhex_3d_phased_fluid_add")
        self._k_f_rk4 = self._mod.get_function("uhex_3d_fluid_rk4_step")
        self._k_rkl_s = self._mod.get_function("uhex_3d_rkl2_solid_stage")
        self._k_rkl_f = self._mod.get_function("uhex_3d_rkl2_fluid_stage")
        self._k_sample = self._mod.get_function("uhex_3d_sample_sensors")
        self._k_bump = self._mod.get_function("uhex_3d_bump_counters")

        with cp.cuda.Device(self.device_id):
            dt = self.dtype
            # Center coordinates in float64 before casting so FP32 on-the-fly J = dx/dxi avoids cancellation
            self._d_s_coords = (
                cp.asarray(model.s_nodes_gll - model.s_nodes_gll.mean(axis=0), dtype=dt)
                if model.n_solid_nodes
                else None
            )
            self._d_s_conn = (
                cp.asarray(model.s_conn, dtype=np.int32) if model.n_solid_nodes else None
            )
            self._d_s_colors = [cp.asarray(c, dtype=np.int32) for c in model.s_color_cells]
            self._d_s_reg = (
                cp.asarray(model.s_cell_reg, dtype=np.int32) if model.n_solid_nodes else None
            )
            self._d_s_visco = (
                cp.asarray(model.s_cell_has_visco, dtype=np.int8) if model.n_solid_nodes else None
            )
            self._d_s_sponge = (
                cp.asarray(model.s_cell_sponge, dtype=np.int8) if model.n_solid_nodes else None
            )
            self._d_s_D = cp.asarray(model.s_reg_D, dtype=dt) if len(model.s_reg_D) else None
            self._d_s_Dv = cp.asarray(model.s_reg_Dv, dtype=dt) if len(model.s_reg_Dv) else None
            self._d_inv_ms = (
                cp.asarray(model.inv_sqrt_ms, dtype=dt) if model.n_solid_nodes else None
            )
            self._d_free_u = (
                cp.asarray(model.free_u, dtype=np.int8) if model.n_solid_nodes else None
            )
            self._d_s_gam = cp.asarray(model.s_gamma, dtype=dt) if model.n_solid_nodes else None
            self._d_s_gam_alpha = (
                self._d_s_gam
                if model.s_gamma_alpha is model.s_gamma
                else (cp.asarray(model.s_gamma_alpha, dtype=dt) if model.n_solid_nodes else None)
            )
            self._d_lu1 = cp.asarray(model.load_u1, dtype=dt) if model.load_u1 is not None else None
            self._d_lu2 = cp.asarray(model.load_u2, dtype=dt) if model.load_u2 is not None else None
            self._d_lu3 = cp.asarray(model.load_u3, dtype=dt) if model.load_u3 is not None else None

            self._d_f_coords = (
                cp.asarray(model.f_nodes_gll - model.f_nodes_gll.mean(axis=0), dtype=dt)
                if model.n_fluid_nodes
                else None
            )
            self._d_f_conn = (
                cp.asarray(model.f_conn, dtype=np.int32) if model.n_fluid_nodes else None
            )
            self._d_f_colors = [cp.asarray(c, dtype=np.int32) for c in model.f_color_cells]
            self._d_f_irho = (
                cp.asarray(model.f_cell_inv_rho, dtype=dt) if model.n_fluid_nodes else None
            )
            self._d_f_sponge = (
                cp.asarray(model.f_cell_sponge, dtype=np.int8) if model.n_fluid_nodes else None
            )
            self._d_inv_mp = (
                cp.asarray(model.inv_sqrt_mp, dtype=dt) if model.n_fluid_nodes else None
            )
            self._d_free_p = (
                cp.asarray(model.free_p, dtype=np.int8) if model.n_fluid_nodes else None
            )
            self._d_f_rad = cp.asarray(model.f_rad_diag, dtype=dt) if model.n_fluid_nodes else None
            self._d_f_gam = cp.asarray(model.f_gamma, dtype=dt) if model.n_fluid_nodes else None
            self._d_f_gam_alpha = (
                self._d_f_gam
                if model.f_gamma_alpha is model.f_gamma
                else (cp.asarray(model.f_gamma_alpha, dtype=dt) if model.n_fluid_nodes else None)
            )
            self._d_lp0 = cp.asarray(model.load_p0, dtype=dt) if model.load_p0 is not None else None
            self._d_ldp = cp.asarray(model.load_dp, dtype=dt) if model.load_dp is not None else None

            self._d_if_s = (
                cp.asarray(model.iface_s_nodes, dtype=np.int32) if model.n_ifaces else None
            )
            self._d_if_f = (
                cp.asarray(model.iface_f_nodes, dtype=np.int32) if model.n_ifaces else None
            )
            self._d_if_c = cp.asarray(model.iface_c, dtype=dt) if model.n_ifaces else None

            self._n_sensors = len(model.sensor_coords)
            if self._n_sensors > 0:
                self._d_sn = cp.asarray(model.sens_nodes, dtype=np.int32)
                self._d_sw = cp.asarray(model.sens_w, dtype=dt)
                self._d_sdwx = (
                    cp.asarray(model.sens_dwx, dtype=dt) if model.sens_dwx is not None else None
                )
                self._d_sdwy = (
                    cp.asarray(model.sens_dwy, dtype=dt) if model.sens_dwy is not None else None
                )
                self._d_sdwz = (
                    cp.asarray(model.sens_dwz, dtype=dt) if model.sens_dwz is not None else None
                )
                self._d_spv = (
                    cp.asarray(model.sens_pres_val, dtype=dt)
                    if model.sens_pres_val is not None
                    else None
                )
                self._d_spgx = (
                    cp.asarray(model.sens_pres_grad_x, dtype=dt)
                    if model.sens_pres_grad_x is not None
                    else None
                )
                self._d_spgy = (
                    cp.asarray(model.sens_pres_grad_y, dtype=dt)
                    if model.sens_pres_grad_y is not None
                    else None
                )
                self._d_spgz = (
                    cp.asarray(model.sens_pres_grad_z, dtype=dt)
                    if model.sens_pres_grad_z is not None
                    else None
                )

    def _capture_graph(self, cp: Any, est_nodes: int, emit_fn: Callable[[], None]) -> Any:
        """Capture a stride CUDA Graph within the node cap, cleaning up and warning on failure."""
        if est_nodes > _MAX_GRAPH_NODES:
            warn(
                f"Skipping 3D uhex CUDA Graph capture ({est_nodes} nodes > {_MAX_GRAPH_NODES}); "
                "using direct kernel launches."
            )
            self.used_cuda_graphs = False
            return None
        cap_stream = cp.cuda.Stream(non_blocking=True)
        capturing = False
        try:
            cp.cuda.get_current_stream().synchronize()
            with cap_stream:
                cap_stream.begin_capture()
                capturing = True
                emit_fn()
                graph = cap_stream.end_capture()
                capturing = False
            self.used_cuda_graphs = True
            return graph
        except Exception as exc:
            if capturing:
                with contextlib.suppress(Exception):
                    cap_stream.end_capture()
            warn(
                f"3D uhex CUDA Graph capture unavailable ({exc}); "
                "falling back to direct kernel launches."
            )
            self.used_cuda_graphs = False
            return None

    def _launch_solid_colors(
        self,
        u1: Any,
        u2: Any,
        u3: Any,
        v1: Any,
        v2: Any,
        v3: Any,
        r1: Any,
        r2: Any,
        r3: Any,
        mode: int,
    ) -> None:
        m = self.model
        sc = self._scalar
        for d_cells in self._d_s_colors:
            nc = int(d_cells.size)
            if nc == 0:
                continue
            grid = ((nc + self._kc - 1) // self._kc,)
            self._k_s_op(
                grid,
                (self._op_blk,),
                (
                    _null_or_arr(u1),
                    _null_or_arr(u2),
                    _null_or_arr(u3),
                    _null_or_arr(v1),
                    _null_or_arr(v2),
                    _null_or_arr(v3),
                    r1,
                    r2,
                    r3,
                    self._d_s_coords,
                    self._d_s_conn,
                    d_cells,
                    self._d_s_reg,
                    self._d_s_visco,
                    self._d_s_sponge,
                    self._d_s_D,
                    self._d_s_Dv,
                    self._d_inv_ms,
                    self._d_free_u,
                    self._d_s_gam,
                    np.int32(nc),
                    np.int32(mode),
                    sc(m.beta_sp),
                ),
            )

    def _launch_fluid_colors(self, p: Any, w: Any, rp: Any, mode: int) -> None:
        m = self.model
        sc = self._scalar
        for d_cells in self._d_f_colors:
            nc = int(d_cells.size)
            if nc == 0:
                continue
            grid = ((nc + self._kc - 1) // self._kc,)
            self._k_f_op(
                grid,
                (self._op_blk,),
                (
                    _null_or_arr(p),
                    _null_or_arr(w),
                    rp,
                    self._d_f_coords,
                    self._d_f_conn,
                    d_cells,
                    self._d_f_irho,
                    self._d_f_sponge,
                    self._d_inv_mp,
                    self._d_free_p,
                    self._d_f_gam,
                    np.int32(nc),
                    np.int32(mode),
                    sc(m.beta_sp),
                ),
            )

    def run(
        self,
        dt: float,
        n_steps: int,
        stride: int,
        *,
        integrator: str = "rk4",
        record_energy: bool = True,
        history_store: HistoryStore | None = None,
        report_every: int | None = None,
        log_func: Callable[[str], None] | None = None,
        vtk_writer: Any | None = None,
        save_every: int = 1,
        stream: Any | None = None,
        initial_p: np.ndarray | None = None,
        initial_u: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        s_solid: int | None = None,
        s_fluid: int | None = None,
        phased_fluid: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        import cupy as cp

        if integrator not in ("rk4", "rkl2_split"):
            raise ValueError(
                f"UnstructuredHexCUDAExecutor3D supports 'rk4' or 'rkl2_split', got {integrator!r}"
            )
        m = self.model
        dt_t = self.dtype
        sc = self._scalar
        is_rkl2 = integrator == "rkl2_split"
        s_s = s_p = 0
        rkl_s = rkl_p = None
        if is_rkl2:
            if s_solid is None or s_fluid is None:
                b = unstructured_hex3d_bounds(m)
                if s_solid is None:
                    s_solid = rkl2_stage_count(dt, b["damping_solid"]) if m.solid_has_damping else 0
                if s_fluid is None:
                    s_fluid = rkl2_stage_count(dt, b["damping_fluid"]) if m.fluid_has_damping else 0
            for label, s_val in (("s_solid", int(s_solid)), ("s_fluid", int(s_fluid))):
                if s_val != 0 and (s_val < 3 or s_val % 2 == 0):
                    raise ValueError(f"{label} must be 0 or an odd integer >= 3, got {s_val}")
            s_s = int(s_solid) if m.solid_has_damping else 0
            s_p = int(s_fluid) if m.fluid_has_damping else 0
            rkl_s = rkl2_coefficients(s_s) if s_s >= 3 else None
            rkl_p = rkl2_coefficients(s_p) if s_p >= 3 else None

        src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=4, impulse_mode=is_rkl2
        )
        src_stride = int(src_table.shape[2])
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 3
        n_sensors = self._n_sensors
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        nth = 256
        ns, nf = m.n_solid_nodes, m.n_fluid_nodes
        s_grid = ((ns + nth - 1) // nth,)
        f_grid = ((nf + nth - 1) // nth,)
        if_grid = ((m.n_ifaces + nth - 1) // nth,)

        pres_ep_const = 0.0
        pres_ek_const = 0.0
        if record_energy and nf > 0 and m.pres_field is not None:
            pres_ep_const = 0.5 * float(np.sum(m.mass_p * m.pres_field * m.pres_field))
            _, w1_e, D_e = _gll_1d_m11(m.degree)
            kp_pd_e = _apply_uhex_fluid_op_cpu_raw(
                m.f_nodes_gll,
                m.f_conn,
                m.f_cell_inv_rho,
                m.f_gamma,
                m.degree,
                D_e,
                w1_e,
                m.pres_field,
                include_k=True,
                include_d=False,
                beta_sp=0.0,
            )
            pres_ek_const = 0.5 * float(np.sum(m.pres_field * kp_pd_e))

        cpu_vtk = (
            UnstructuredHexCPUExecutor3D(m, precision=self.precision)
            if vtk_writer is not None
            else None
        )
        has_s_nondiag_damp = bool(
            ns > 0
            and (
                np.any(m.s_cell_has_visco != 0)
                or (m.beta_sp > 0.0 and np.any(m.s_cell_sponge != 0) and np.any(m.s_gamma > 0.0))
            )
        )
        has_f_nondiag_damp = bool(
            nf > 0 and m.beta_sp > 0.0 and np.any(m.f_cell_sponge != 0) and np.any(m.f_gamma > 0.0)
        )

        with (
            cp.cuda.Device(self.device_id),
            _synced_stream(cp.cuda.Stream.null if stream is None else stream),
        ):
            d_src = cp.asarray(np.ascontiguousarray(src_table, dtype=dt_t))
            d_ph_nodes = d_ph_weights = d_ph_elem = d_ph_src = None
            ph_n_entries = 0
            ph_n_steps_4 = int(n_steps) * 4
            ph_grid = (1,)
            if phased_fluid is not None and nf > 0:
                ph_nodes_h, ph_weights_h, ph_elem_h, ph_src_h = phased_fluid
                ph_n_entries = len(ph_nodes_h)
                if ph_n_entries > 0:
                    d_ph_nodes = cp.asarray(np.ascontiguousarray(ph_nodes_h, dtype=np.int32))
                    d_ph_weights = cp.asarray(np.ascontiguousarray(ph_weights_h, dtype=dt_t))
                    d_ph_elem = cp.asarray(np.ascontiguousarray(ph_elem_h, dtype=np.int32))
                    d_ph_src = cp.asarray(np.ascontiguousarray(ph_src_h, dtype=dt_t))
                    ph_n_steps_4 = (
                        int(d_ph_src.shape[1])
                        if d_ph_src.ndim == 2
                        else int(d_ph_src.shape[1] * d_ph_src.shape[2])
                    )
                    ph_grid = ((ph_n_entries + nth - 1) // nth,)
            d_pres_g = (
                cp.asarray(np.ascontiguousarray(pres_g_steps[::stride], dtype=dt_t))
                if pres_g_steps is not None
                else None
            )
            d_pres_I = (
                cp.asarray(np.ascontiguousarray(pres_I_steps[::stride], dtype=dt_t))
                if pres_I_steps is not None
                else None
            )

            if ns > 0:
                u1, u2, u3 = (
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                )
                if initial_u is not None:
                    u1.set(
                        np.ascontiguousarray(
                            (np.asarray(initial_u[0], dtype=np.float64) / m.inv_sqrt_ms).astype(
                                dt_t
                            )
                            * m.free_u[:, 0].astype(dt_t)
                        )
                    )
                    u2.set(
                        np.ascontiguousarray(
                            (np.asarray(initial_u[1], dtype=np.float64) / m.inv_sqrt_ms).astype(
                                dt_t
                            )
                            * m.free_u[:, 1].astype(dt_t)
                        )
                    )
                    u3.set(
                        np.ascontiguousarray(
                            (np.asarray(initial_u[2], dtype=np.float64) / m.inv_sqrt_ms).astype(
                                dt_t
                            )
                            * m.free_u[:, 2].astype(dt_t)
                        )
                    )
                v1, v2, v3 = (
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                )
                tu1, tu2, tu3 = (
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                )
                tv1, tv2, tv3 = (
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                )
                au1, au2, au3 = (
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                )
                av1, av2, av3 = (
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                )
                r1, r2, r3 = (
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                )
                a1, a2, a3 = (
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                )
            else:
                u1 = u2 = u3 = v1 = v2 = v3 = tu1 = tu2 = tu3 = tv1 = tv2 = tv3 = None
                au1 = au2 = au3 = av1 = av2 = av3 = r1 = r2 = r3 = a1 = a2 = a3 = None

            if nf > 0:
                p = cp.zeros(nf, dtype=dt_t)
                if initial_p is not None:
                    p.set(
                        np.ascontiguousarray(
                            (np.asarray(initial_p, dtype=np.float64) / m.inv_sqrt_mp).astype(dt_t)
                            * m.free_p.astype(dt_t)
                        )
                    )
                w = cp.zeros(nf, dtype=dt_t)  # holds z in rkl2_split
                p_int = cp.zeros(nf, dtype=dt_t) if not is_rkl2 else w
                tp, tw = cp.zeros(nf, dtype=dt_t), cp.zeros(nf, dtype=dt_t)
                acc_p, acc_w, acc_I = (
                    cp.zeros(nf, dtype=dt_t),
                    cp.zeros(nf, dtype=dt_t),
                    cp.zeros(nf, dtype=dt_t),
                )
                rp, ap = cp.zeros(nf, dtype=dt_t), cp.zeros(nf, dtype=dt_t)
                d_h0 = None
                if is_rkl2 and initial_p is not None and np.any(initial_p != 0.0):
                    p_ph = cp.asnumpy(p).astype(np.float64) * m.inv_sqrt_mp
                    _, w1, D = _gll_1d_m11(m.degree)
                    dp0 = (
                        _apply_uhex_fluid_op_cpu_raw(
                            m.f_nodes_gll,
                            m.f_conn,
                            m.f_cell_inv_rho,
                            m.f_gamma,
                            m.degree,
                            D,
                            w1,
                            p_ph,
                            include_k=False,
                            include_d=True,
                            beta_sp=m.beta_sp,
                            f_cell_sponge=m.f_cell_sponge,
                        )
                        if has_f_nondiag_damp
                        else np.zeros_like(p_ph)
                    )
                    dd = m.f_rad_diag + m.alpha_sp * m.f_gamma_alpha
                    h0_host = (
                        dp0 * m.inv_sqrt_mp + dd * cp.asnumpy(p).astype(np.float64)
                    ) * m.free_p
                    d_h0 = cp.asarray(h0_host, dtype=dt_t)
            else:
                p = w = p_int = tp = tw = acc_p = acc_w = acc_I = rp = ap = d_h0 = None

            ring_rows = min(max(1, n_samples), 256)
            d_ring = cp.zeros((ring_rows, max(1, n_sensors * ncomp)), dtype=dt_t)
            d_e_ring = (
                cp.zeros((ring_rows, 2), dtype=cp.float64) if (record_energy and nf > 0) else None
            )
            d_step = cp.zeros((1,), dtype=np.int32)
            d_row = cp.zeros((1,), dtype=np.int32)
            d_sidx = cp.zeros((1,), dtype=np.int32)

            dt_half_f = 0.5 * dt

            def _emit_rkl2_s() -> None:
                if rkl_s is None or ns == 0:
                    return
                mu_t1, mu, nu, mu_t, gamma_t = rkl_s
                L0 = (au1, au2, au3)
                bufs = [(tu1, tu2, tu3), (tv1, tv2, tv3), (av1, av2, av3)]
                if has_s_nondiag_damp:
                    self._launch_solid_colors(None, None, None, v1, v2, v3, r1, r2, r3, 1)
                self._k_rkl_s(
                    s_grid,
                    (nth,),
                    (
                        v1,
                        v2,
                        v3,
                        v1,
                        v2,
                        v3,
                        v1,
                        v2,
                        v3,
                        L0[0],
                        L0[1],
                        L0[2],
                        r1,
                        r2,
                        r3,
                        bufs[0][0],
                        bufs[0][1],
                        bufs[0][2],
                        self._d_inv_ms,
                        self._d_free_u,
                        self._d_s_gam_alpha,
                        np.int32(ns),
                        np.int32(1),
                        sc(m.alpha_sp),
                        sc(0.0),
                        sc(0.0),
                        sc(0.0),
                        sc(mu_t1 * dt_half_f),
                        sc(0.0),
                    ),
                )
                ym2 = (v1, v2, v3)
                ym1 = bufs[0]
                ring_b = [bufs[1], bufs[2], bufs[0]]
                for j in range(s_s - 1):
                    yout = (v1, v2, v3) if j == s_s - 2 else ring_b[j % 3]
                    if has_s_nondiag_damp:
                        self._launch_solid_colors(
                            None, None, None, ym1[0], ym1[1], ym1[2], r1, r2, r3, 1
                        )
                    self._k_rkl_s(
                        s_grid,
                        (nth,),
                        (
                            v1,
                            v2,
                            v3,
                            ym1[0],
                            ym1[1],
                            ym1[2],
                            ym2[0],
                            ym2[1],
                            ym2[2],
                            L0[0],
                            L0[1],
                            L0[2],
                            r1,
                            r2,
                            r3,
                            yout[0],
                            yout[1],
                            yout[2],
                            self._d_inv_ms,
                            self._d_free_u,
                            self._d_s_gam_alpha,
                            np.int32(ns),
                            np.int32(0),
                            sc(m.alpha_sp),
                            sc(mu[j]),
                            sc(nu[j]),
                            sc(1.0 - mu[j] - nu[j]),
                            sc(mu_t[j] * dt_half_f),
                            sc(gamma_t[j] * dt_half_f),
                        ),
                    )
                    ym2, ym1 = ym1, yout

            def _emit_rkl2_f() -> None:
                if rkl_p is None or nf == 0:
                    return
                mu_t1, mu, nu, mu_t, gamma_t = rkl_p
                L0, b0, b1, b2 = acc_w, tp, tw, acc_p
                if has_f_nondiag_damp:
                    self._launch_fluid_colors(None, p, rp, 1)
                self._k_rkl_f(
                    f_grid,
                    (nth,),
                    (
                        p,
                        p,
                        p,
                        L0,
                        rp,
                        b0,
                        self._d_inv_mp,
                        self._d_free_p,
                        self._d_f_rad,
                        self._d_f_gam_alpha,
                        np.int32(nf),
                        np.int32(1),
                        sc(m.alpha_sp),
                        sc(0.0),
                        sc(0.0),
                        sc(0.0),
                        sc(mu_t1 * dt_half_f),
                        sc(0.0),
                    ),
                )
                ym2, ym1 = p, b0
                ring_b = [b1, b2, b0]
                for j in range(s_p - 1):
                    yout = p if j == s_p - 2 else ring_b[j % 3]
                    if has_f_nondiag_damp:
                        self._launch_fluid_colors(None, ym1, rp, 1)
                    self._k_rkl_f(
                        f_grid,
                        (nth,),
                        (
                            p,
                            ym1,
                            ym2,
                            L0,
                            rp,
                            yout,
                            self._d_inv_mp,
                            self._d_free_p,
                            self._d_f_rad,
                            self._d_f_gam_alpha,
                            np.int32(nf),
                            np.int32(0),
                            sc(m.alpha_sp),
                            sc(mu[j]),
                            sc(nu[j]),
                            sc(1.0 - mu[j] - nu[j]),
                            sc(mu_t[j] * dt_half_f),
                            sc(gamma_t[j] * dt_half_f),
                        ),
                    )
                    ym2, ym1 = ym1, yout

            def _emit_step(step_offset: int) -> None:
                if is_rkl2:
                    _emit_rkl2_s()
                    _emit_rkl2_f()
                s_mode = 0 if is_rkl2 else (2 if has_s_nondiag_damp else 0)
                f_mode = 0 if is_rkl2 else (2 if has_f_nondiag_damp else 0)
                for stg in range(4):
                    u1i, u2i, u3i = (u1, u2, u3) if stg == 0 else (tu1, tu2, tu3)
                    v1i, v2i, v3i = (v1, v2, v3) if stg == 0 else (tv1, tv2, tv3)
                    pi, wi = (p, w) if stg == 0 else (tp, tw)
                    if ns > 0:
                        self._launch_solid_colors(u1i, u2i, u3i, v1i, v2i, v3i, r1, r2, r3, s_mode)
                        self._k_s_acc(
                            s_grid,
                            (nth,),
                            (
                                a1,
                                a2,
                                a3,
                                r1,
                                r2,
                                r3,
                                v1i,
                                v2i,
                                v3i,
                                self._d_inv_ms,
                                self._d_free_u,
                                self._d_s_gam_alpha,
                                _null_or_arr(self._d_lu1),
                                _null_or_arr(self._d_lu2),
                                _null_or_arr(self._d_lu3),
                                d_src,
                                d_step,
                                np.int32(step_offset),
                                np.int32(stg),
                                np.int32(src_stride),
                                np.int32(ns),
                                sc(m.alpha_sp),
                                np.int32(0 if is_rkl2 else 1),
                            ),
                        )
                        if m.n_ifaces > 0 and nf > 0:
                            self._k_if_s(
                                if_grid,
                                (nth,),
                                (
                                    a1,
                                    a2,
                                    a3,
                                    pi,
                                    self._d_if_s,
                                    self._d_if_f,
                                    self._d_if_c,
                                    np.int32(m.n_ifaces),
                                ),
                            )
                    if nf > 0:
                        self._launch_fluid_colors(
                            wi if is_rkl2 else pi, None if is_rkl2 else wi, rp, f_mode
                        )
                        self._k_f_acc(
                            f_grid,
                            (nth,),
                            (
                                ap,
                                rp,
                                wi,
                                self._d_inv_mp,
                                self._d_free_p,
                                self._d_f_rad,
                                self._d_f_gam_alpha,
                                _null_or_arr(self._d_lp0),
                                _null_or_arr(self._d_ldp),
                                _null_or_arr(d_h0),
                                d_src,
                                d_step,
                                np.int32(step_offset),
                                np.int32(stg),
                                np.int32(src_stride),
                                np.int32(nf),
                                sc(m.alpha_sp),
                                np.int32(1 if is_rkl2 else 0),
                            ),
                        )
                        if ph_n_entries > 0:
                            self._k_f_phased(
                                ph_grid,
                                (nth,),
                                (
                                    ap,
                                    self._d_free_p,
                                    d_ph_nodes,
                                    d_ph_weights,
                                    d_ph_elem,
                                    d_ph_src,
                                    d_step,
                                    np.int32(step_offset),
                                    np.int32(stg),
                                    np.int32(ph_n_steps_4),
                                    np.int32(ph_n_entries),
                                ),
                            )
                        if m.n_ifaces > 0 and ns > 0:
                            s1c, s2c, s3c = (v1i, v2i, v3i) if is_rkl2 else (a1, a2, a3)
                            self._k_if_f(
                                if_grid,
                                (nth,),
                                (
                                    ap,
                                    s1c,
                                    s2c,
                                    s3c,
                                    self._d_if_s,
                                    self._d_if_f,
                                    self._d_if_c,
                                    np.int32(m.n_ifaces),
                                ),
                            )
                    if ns > 0:
                        self._k_s_rk4(
                            s_grid,
                            (nth,),
                            (
                                u1,
                                u2,
                                u3,
                                v1,
                                v2,
                                v3,
                                v1i,
                                v2i,
                                v3i,
                                a1,
                                a2,
                                a3,
                                tu1,
                                tu2,
                                tu3,
                                tv1,
                                tv2,
                                tv3,
                                au1,
                                au2,
                                au3,
                                av1,
                                av2,
                                av3,
                                self._d_free_u,
                                np.int32(stg),
                                np.int32(ns),
                                sc(dt),
                            ),
                        )
                    if nf > 0:
                        self._k_f_rk4(
                            f_grid,
                            (nth,),
                            (
                                p,
                                w,
                                p_int,
                                pi,
                                wi,
                                ap,
                                tp,
                                tw,
                                acc_p,
                                acc_w,
                                acc_I,
                                self._d_free_p,
                                np.int32(stg),
                                np.int32(nf),
                                sc(dt),
                                np.int32(1 if is_rkl2 else 0),
                            ),
                        )
                if is_rkl2:
                    _emit_rkl2_s()
                    _emit_rkl2_f()

            def _emit_sample() -> None:
                if n_sensors == 0:
                    return
                obs = m.observable
                if obs == "displacement":
                    f1, f2, f3, inv_m, om, ph = u1, u2, u3, self._d_inv_ms, 0, None
                elif obs == "velocity":
                    f1, f2, f3, inv_m, om, ph = v1, v2, v3, self._d_inv_ms, 0, None
                elif obs == "pressure":
                    f1, f2, f3, inv_m, om, ph = p, None, None, self._d_inv_mp, 1, d_pres_g
                else:
                    f1, f2, f3, inv_m, om, ph = p_int, None, None, self._d_inv_mp, 2, d_pres_I
                self._k_sample(
                    ((n_sensors + 127) // 128,),
                    (128,),
                    (
                        _null_or_arr(f1),
                        _null_or_arr(f2),
                        _null_or_arr(f3),
                        inv_m,
                        self._d_sn,
                        self._d_sw,
                        _null_or_arr(self._d_sdwx),
                        _null_or_arr(self._d_sdwy),
                        _null_or_arr(self._d_sdwz),
                        _null_or_arr(self._d_spv),
                        _null_or_arr(self._d_spgx),
                        _null_or_arr(self._d_spgy),
                        _null_or_arr(self._d_spgz),
                        _null_or_arr(ph),
                        d_ring,
                        d_row,
                        d_sidx,
                        np.int32(n_sensors),
                        np.int32(om),
                    ),
                )

            def _record_fluid_energy_gpu(r_slot: int, gk: float, Ik: float) -> None:
                assert d_e_ring is not None and p is not None and p_int is not None
                assert rp is not None and tp is not None and self._d_inv_mp is not None
                p64 = p if dt_t == np.float64 else p.astype(cp.float64)
                ep_d = 0.5 * cp.dot(p64, p64)
                if pres_ep_const != 0.0 and gk != 0.0:
                    ep_d = ep_d + (gk * gk * pres_ep_const)
                self._launch_fluid_colors(p_int, None, rp, 0)
                cp.multiply(p_int, self._d_inv_mp, out=tp)
                tp64 = tp if dt_t == np.float64 else tp.astype(cp.float64)
                rp64 = rp if dt_t == np.float64 else rp.astype(cp.float64)
                ek_d = 0.5 * cp.dot(tp64, rp64)
                rp.fill(0)
                if Ik != 0.0 and m.pres_field is not None:
                    if self._d_lp0 is not None:
                        pi64 = p_int if dt_t == np.float64 else p_int.astype(cp.float64)
                        lp064 = (
                            self._d_lp0 if dt_t == np.float64 else self._d_lp0.astype(cp.float64)
                        )
                        ek_d = ek_d - Ik * cp.dot(pi64, lp064)
                    if pres_ek_const != 0.0:
                        ek_d = ek_d + (Ik * Ik * pres_ek_const)
                d_e_ring[r_slot, 0] = ep_d
                d_e_ring[r_slot, 1] = ek_d

            sample_cursor = 0
            ring_fill = 0

            def _flush_ring() -> None:
                nonlocal sample_cursor, ring_fill
                if ring_fill == 0:
                    return
                if n_sensors > 0:
                    h_chunk = cp.asnumpy(d_ring[:ring_fill])
                    if ncomp == 1:
                        histories[0][sample_cursor : sample_cursor + ring_fill] = h_chunk[
                            :, :n_sensors
                        ]
                    else:
                        h3 = h_chunk[:, : 3 * n_sensors].reshape(ring_fill, n_sensors, 3)
                        for c_i in range(3):
                            histories[c_i][sample_cursor : sample_cursor + ring_fill] = h3[
                                :, :, c_i
                            ]
                if d_e_ring is not None:
                    fluid_energy[sample_cursor : sample_cursor + ring_fill] = cp.asnumpy(
                        d_e_ring[:ring_fill]
                    )
                sample_cursor += ring_fill
                ring_fill = 0
                d_row.fill(0)

            _emit_sample()
            self._k_bump(
                (1,), (1,), (np.uint64(0), np.int32(0), d_row, np.int32(1), d_sidx, np.int32(1))
            )
            g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
            I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
            if d_e_ring is not None:
                _record_fluid_energy_gpu(0, g0, I0)
            ring_fill = 1
            _flush_ring()

            if cpu_vtk is not None:
                cpu_vtk._emit_vtk(
                    vtk_writer,
                    0,
                    dt,
                    g0,
                    cp.asnumpy(u1) if u1 is not None else None,
                    cp.asnumpy(u2) if u2 is not None else None,
                    cp.asnumpy(u3) if u3 is not None else None,
                    cp.asnumpy(v1) if v1 is not None else None,
                    cp.asnumpy(v2) if v2 is not None else None,
                    cp.asnumpy(v3) if v3 is not None else None,
                    cp.asnumpy(p) if p is not None else None,
                )

            save_every_use = max(1, int(save_every))
            rep = report_every if report_every is not None else max(1, n_steps // 10)
            stride_graph = None
            self.used_cuda_graphs = False
            can_graph = (
                self.cuda_graphs_requested
                and n_steps >= stride
                and (vtk_writer is None or save_every_use % stride == 0)
            )
            if can_graph:
                n_s_col = sum(1 for d_c in self._d_s_colors if int(d_c.size) > 0) if ns > 0 else 0
                n_f_col = sum(1 for d_c in self._d_f_colors if int(d_c.size) > 0) if nf > 0 else 0
                step_nodes = 4 * (
                    (n_s_col + 2 if ns > 0 else 0)
                    + (n_f_col + 2 if nf > 0 else 0)
                    + (1 if m.n_ifaces > 0 else 0)
                    + (1 if ph_n_entries > 0 else 0)
                )
                if is_rkl2:
                    if rkl_s is not None and ns > 0:
                        step_nodes += 2 * s_s * (1 + (n_s_col if has_s_nondiag_damp else 0))
                    if rkl_p is not None and nf > 0:
                        step_nodes += 2 * s_p * (1 + (n_f_col if has_f_nondiag_damp else 0))

                def _emit_run_graph() -> None:
                    for off_s in range(stride):
                        _emit_step(off_s)
                    _emit_sample()
                    self._k_bump(
                        (1,),
                        (1,),
                        (d_step, np.int32(stride), d_row, np.int32(1), d_sidx, np.int32(1)),
                    )

                stride_graph = self._capture_graph(cp, stride * step_nodes + 4, _emit_run_graph)

            cp.cuda.get_current_stream().synchronize()
            t_loop = pytime.perf_counter()
            step = 0
            next_rep = rep
            while step < n_steps:
                if stride_graph is not None and (n_steps - step) >= stride:
                    stride_graph.launch()
                    step += stride
                    if d_e_ring is not None:
                        gk = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
                        Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
                        _record_fluid_energy_gpu(ring_fill, gk, Ik)
                    ring_fill += 1
                    if ring_fill == ring_rows:
                        _flush_ring()
                else:
                    _emit_step(0)
                    self._k_bump(
                        (1,),
                        (1,),
                        (d_step, np.int32(1), np.uint64(0), np.int32(0), np.uint64(0), np.int32(0)),
                    )
                    step += 1
                    if step % stride == 0:
                        _emit_sample()
                        self._k_bump(
                            (1,),
                            (1,),
                            (np.uint64(0), np.int32(0), d_row, np.int32(1), d_sidx, np.int32(1)),
                        )
                        if d_e_ring is not None:
                            gk = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
                            Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
                            _record_fluid_energy_gpu(ring_fill, gk, Ik)
                        ring_fill += 1
                        if ring_fill == ring_rows:
                            _flush_ring()
                if cpu_vtk is not None and (step % save_every_use == 0 or step == n_steps):
                    gk = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
                    cpu_vtk._emit_vtk(
                        vtk_writer,
                        step,
                        dt,
                        gk,
                        cp.asnumpy(u1) if u1 is not None else None,
                        cp.asnumpy(u2) if u2 is not None else None,
                        cp.asnumpy(u3) if u3 is not None else None,
                        cp.asnumpy(v1) if v1 is not None else None,
                        cp.asnumpy(v2) if v2 is not None else None,
                        cp.asnumpy(v3) if v3 is not None else None,
                        cp.asnumpy(p) if p is not None else None,
                    )
                if step >= next_rep or step == n_steps:
                    while next_rep <= step:
                        next_rep += rep
                    _flush_ring()
                    for arr in (u1, u2, u3, v1, v2, v3, p, w):
                        if arr is not None and not bool(cp.isfinite(arr).all()):
                            raise FloatingPointError(
                                f"Non-finite 3D CUDA uhex state at step {step}/{n_steps}"
                            )
                    if log_func is not None:
                        elapsed = pytime.perf_counter() - t_loop
                        log_func(
                            f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps}  "
                            f"elapsed {elapsed:.1f}s"
                        )

            _flush_ring()
            cp.cuda.get_current_stream().synchronize()
            loop_seconds = pytime.perf_counter() - t_loop

        return times, histories, fluid_energy, loop_seconds


def solve_unstructured_hex_3d(
    model: UnstructuredHexModel3D,
    *,
    device: DeviceInfo | str | None = None,
    history_store: HistoryStore | None = None,
    quiet: bool = False,
    vtk_writer: Any | None = None,
) -> MatrixFreeSolveResult | MatrixFreeAcousticResult:
    """High-level solver entry point for curved 3D matrix-free hexahedral models (``Q1-Q4``)."""
    cfg = model.cfg
    if isinstance(device, DeviceInfo):
        dev = device
    else:
        req = str(cfg.get("device", "auto") if device is None else device)
        dev = CPU_DEVICE if req == "cpu" else select_device(req, log_func=None if quiet else log)

    precision = _normalize_precision(str(cfg.get("precision", "double")))
    integrator = str(cfg.get("integrator", "rk4")).lower().strip().replace("-", "_")
    if integrator not in ("rk4", "rkl2_split"):
        raise ValueError(
            f"3D unstructured hex matrix-free supports 'rk4' or 'rkl2_split', got {integrator!r}"
        )
    record_energy = bool(cfg.get("record_energy", True))
    cuda_graphs = bool(cfg.get("cuda_graphs", True))

    t_setup = pytime.perf_counter()
    bounds = unstructured_hex3d_bounds(model)
    dt_limit = (
        strang_split_dt_limit(
            bounds["stiffness"], bounds["coupling"] if model.field_layout else 0.0
        )
        if integrator == "rkl2_split"
        else float(bounds["dt_limit"])
    )
    requested_dt = float(cfg["dt"] or float(cfg["CFL"]) * dt_limit)
    if requested_dt > dt_limit * (1.0 + 1e-12):
        raise ValueError(
            f"Requested dt={requested_dt:g} exceeds curved-hex stability limit {dt_limit:g}"
        )
    dt_val, n_steps, stride = sampled_time_grid(cfg, model.layout, requested_dt)
    s_solid = (
        rkl2_stage_count(dt_val, bounds["damping_solid"])
        if (integrator == "rkl2_split" and model.solid_has_damping)
        else 0
    )
    s_fluid = (
        rkl2_stage_count(dt_val, bounds["damping_fluid"])
        if (integrator == "rkl2_split" and model.fluid_has_damping)
        else 0
    )

    executor: UnstructuredHexCPUExecutor3D | UnstructuredHexCUDAExecutor3D
    if dev.is_gpu:
        executor = UnstructuredHexCUDAExecutor3D(
            model, dev, precision=precision, cuda_graphs=cuda_graphs
        )
    else:
        executor = UnstructuredHexCPUExecutor3D(model, precision=precision)
    setup_seconds = pytime.perf_counter() - t_setup

    if not quiet:
        log(
            f"  Curved 3D Matrix-Free Hex (Q{model.degree}, {len(model.s_color_cells)}s/{len(model.f_color_cells)}f colors): "
            f"{model.n_solid_dofs} solid + {model.n_fluid_dofs} fluid DOFs; "
            f"dt={fmt_time(dt_val)} (limit={fmt_time(dt_limit)}), {n_steps} steps on {dev.summary()}"
        )

    save_every = max(1, n_steps // int(cfg["target_snapshots"]))
    want_vtk = bool(cfg.get("write_vtk", False) or cfg.get("write_vtx", False))
    with contextlib.ExitStack() as stack:
        active_vtk = vtk_writer
        if active_vtk is None and want_vtk:
            from wavesimfem.vtk_export import UnstructuredVTKWriter

            out_dir = cfg.get("output_dir") or "results_wavesim_uhex3d"
            active_vtk = stack.enter_context(UnstructuredVTKWriter(out_dir, model))
        times, raw_histories, fluid_energy, loop_seconds = executor.run(
            dt_val,
            n_steps,
            stride,
            integrator=integrator,
            record_energy=record_energy,
            history_store=history_store,
            report_every=max(1, n_steps // 10),
            log_func=None if quiet else log,
            vtk_writer=active_vtk,
            save_every=save_every,
            s_solid=s_solid,
            s_fluid=s_fluid,
        )

    if not all(all_finite_history(h) for h in raw_histories) or not np.isfinite(fluid_energy).all():
        raise FloatingPointError("Non-finite histories in curved 3D matrix-free hex simulation")

    runtime: dict[str, Any] = {
        "integrator": "RKL2-split" if integrator == "rkl2_split" else "RK4",
        "engine": executor.engine_name,
        "device": dev.device,
        "precision": executor.dtype.name,
        "quadrature": "gll",
        "cell_type": model.mesh.cell_type,
        "cuda_graphs": bool(executor.used_cuda_graphs),
        "n_solid_colors": len(model.s_color_cells),
        "n_fluid_colors": len(model.f_color_cells),
        "stiffness_bound": float(bounds["stiffness"]),
        "damping_bound": float(bounds["damping"]),
        "dt_limit": dt_limit,
        "sample_stride": stride,
    }
    if integrator == "rkl2_split":
        runtime["rkl2_stages_solid"] = int(s_solid)
        runtime["rkl2_stages_fluid"] = int(s_fluid)

    return package_solve_result(
        model,
        times=times,
        histories=raw_histories,
        dt=dt_val,
        n_steps=n_steps,
        setup_seconds=setup_seconds,
        loop_seconds=loop_seconds,
        runtime=runtime,
        fluid_energy=fluid_energy,
        coupling_bound=float(bounds["coupling"]) if model.field_layout else None,
    )
