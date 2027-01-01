"""Gmsh/VTK tensor permutations, GLL/Lagrange tables, coloring, and curved hex geometry helpers."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from wavesimfem.constitutive_3d import (
    isotropic_voigt_3d,
    lame_voigt_3d,
    matrix_to_voigt21,
    parse_voigt_3d,
)
from wavesimfem.errors import MeshError
from wavesimfem.materials import _gll_1d

if TYPE_CHECKING:
    from wavesimfem.matrix_free._uhex.model import UnstructuredHexModel3D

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
    """Return tensor indices ``iz*(p+1)^2 + iy*(p+1) + ix`` in VTK 72 lagrange-hex order.

    Follows ``vtkHigherOrderHexahedron::PointIndexFromIJK`` exactly, including
    VTK's non-cyclic vertical edge order ``0-4, 1-5, 3-7, 2-6``.
    """
    p = int(degree)
    if p < 1:
        raise ValueError(f"hex_vtk72_tensor_order requires degree >= 1, got {degree}")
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
    """Apply ``(T (x) T (x) T)`` to ``(..., P1, P1, P1, C)`` or ``(..., P1, P1, P1)``."""
    has_c = vals.ndim == 5
    arr = vals if has_c else vals[..., None]
    # arr: (E, k, j, i, c); T: (p1_dst, p1_src)
    tmp = np.einsum("ai,ekjic->ekjac", T, arr)
    tmp = np.einsum("bj,ekjac->ekbac", T, tmp)
    out = np.einsum("dk,ekbac->edbac", T, tmp)
    return cast(np.ndarray, out if has_c else out[..., 0])


def _greedy_color_bitmask(sub_conn: np.ndarray) -> list[np.ndarray]:
    """Deterministic sequential bitmask greedy coloring on compact shared nodes."""
    n_cells = len(sub_conn)
    if n_cells == 0:
        return []
    uniq, inv = np.unique(sub_conn, return_inverse=True)
    inv_1d = inv.ravel()
    deg = np.bincount(inv_1d, minlength=len(uniq))
    shared = deg > 1
    if not np.any(shared):
        return [np.arange(n_cells, dtype=np.int32)]
    n_shared = int(np.sum(shared))
    width = int(sub_conn.shape[1])

    if width == 8:
        # Unrolled 8-corner loop avoids per-cell slice allocations and Python inner loops
        shared_id = np.full(len(uniq), n_shared, dtype=np.int32)
        shared_id[shared] = np.arange(n_shared, dtype=np.int32)
        conn_s = shared_id[inv_1d].reshape(n_cells, 8)
        node_used = [0] * (n_shared + 1)
        colors_list = [0] * n_cells
        for e, (n0, n1, n2, n3, n4, n5, n6, n7) in enumerate(conn_s.tolist()):
            fb = (
                node_used[n0]
                | node_used[n1]
                | node_used[n2]
                | node_used[n3]
                | node_used[n4]
                | node_used[n5]
                | node_used[n6]
                | node_used[n7]
            )
            nxt = fb + 1
            c = (nxt & -nxt).bit_length() - 1
            colors_list[e] = c
            bit = 1 << c
            node_used[n0] |= bit
            node_used[n1] |= bit
            node_used[n2] |= bit
            node_used[n3] |= bit
            node_used[n4] |= bit
            node_used[n5] |= bit
            node_used[n6] |= bit
            node_used[n7] |= bit
            node_used[-1] = 0
        colors_arr = np.asarray(colors_list, dtype=np.int32)
        max_color = int(colors_arr.max())
        return [np.flatnonzero(colors_arr == c).astype(np.int32) for c in range(max_color + 1)]

    shared_id = np.full(len(uniq), -1, dtype=np.int32)
    shared_id[shared] = np.arange(n_shared, dtype=np.int32)
    conn_s_gen = shared_id[inv_1d].reshape(sub_conn.shape)
    mask = conn_s_gen >= 0
    counts = mask.sum(axis=1)
    offsets = np.empty(n_cells + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    flat_nd = conn_s_gen[mask].tolist()
    off_list = offsets.tolist()

    colors_arr = np.empty(n_cells, dtype=np.int32)
    node_used = [0] * n_shared
    max_color = -1
    for e in range(n_cells):
        s_nodes = flat_nd[off_list[e] : off_list[e + 1]]
        forbidden = 0
        for nd in s_nodes:
            forbidden |= node_used[nd]
        nxt = forbidden + 1
        c = (nxt & -nxt).bit_length() - 1
        colors_arr[e] = c
        if c > max_color:
            max_color = c
        bit = 1 << c
        for nd in s_nodes:
            node_used[nd] |= bit
    return [np.flatnonzero(colors_arr == c).astype(np.int32) for c in range(max_color + 1)]


def _verify_coloring_conflict_free(
    conn: np.ndarray, n_nodes: int, groups: list[np.ndarray]
) -> bool:
    """Exact O(E * K) chunked NumPy check that no two same-color cells share any node."""
    k = int(conn.shape[1])
    seen = np.full(n_nodes, -1, dtype=np.int32)
    for g in groups:
        for s in range(0, len(g), 8192):
            sub = g[s : s + 8192]
            nds = conn[sub].ravel()
            cids = np.repeat(sub, k)
            if np.any(seen[nds] >= 0):
                return False
            seen[nds] = cids
            if np.any(seen[nds] != cids):
                return False
        for s in range(0, len(g), 8192):
            seen[conn[g[s : s + 8192]].ravel()] = -1
    return True


def _color_incidences_vectorized(conn: np.ndarray, n_nodes: int) -> list[np.ndarray]:
    """Vectorized NumPy maximal-independent-set coloring fallback for general large meshes."""
    n_cells = len(conn)
    deg = np.bincount(conn.ravel(), minlength=n_nodes)
    shared = deg > 1
    if not np.any(shared):
        return [np.arange(n_cells, dtype=np.int32)]
    n_shared = int(np.sum(shared))
    shared_id = np.full(n_nodes, -1, dtype=np.int32)
    shared_id[shared] = np.arange(n_shared, dtype=np.int32)
    del deg, shared

    c_idx = np.arange(n_cells, dtype=np.uint32)
    prio = ((c_idx * np.uint32(2654435761)) ^ (c_idx >> np.uint32(16))).astype(np.int64)
    order = np.argsort(prio, kind="mergesort")[::-1].astype(np.int32)
    counts = np.empty(n_cells, dtype=np.int32)
    chunk = 8192
    for s in range(0, n_cells, chunk):
        e = min(n_cells, s + chunk)
        counts[s:e] = np.sum(shared_id[conn[order[s:e]]] >= 0, axis=1)
    total_nnz = int(counts.sum())
    act_nodes = np.empty(total_nnz, dtype=np.int32)
    act_cids = np.empty(total_nnz, dtype=np.int32)
    pos = 0
    for s in range(0, n_cells, chunk):
        e = min(n_cells, s + chunk)
        ord_blk = order[s:e]
        cs = shared_id[conn[ord_blk]]
        m = cs >= 0
        nv = int(m.sum())
        act_nodes[pos : pos + nv] = cs[m]
        act_cids[pos : pos + nv] = np.repeat(ord_blk, counts[s:e])
        pos += nv
    del shared_id, counts, order, prio, c_idx

    colors = np.full(n_cells, -1, dtype=np.int32)
    node_owner = np.empty(n_shared, dtype=np.int32)
    blocked_node = np.empty(n_shared, dtype=np.bool_)
    active_mask = np.ones(n_cells, dtype=np.bool_)
    color_groups: list[np.ndarray] = []
    c = 0
    while act_nodes.size > 0:
        el_nodes = act_nodes
        el_cids = act_cids
        el_mask = active_mask.copy()
        blocked_node.fill(False)
        color_cells: list[np.ndarray] = []
        while el_nodes.size > 0:
            node_owner[el_nodes] = el_cids
            lost = node_owner[el_nodes] != el_cids
            won_mask = el_mask.copy()
            won_mask[el_cids[lost]] = False
            won_cells = np.flatnonzero(won_mask).astype(np.int32)
            if won_cells.size == 0:
                break
            colors[won_cells] = c
            color_cells.append(won_cells)
            active_mask[won_cells] = False
            blocked_node[el_nodes[won_mask[el_cids]]] = True
            el_mask[won_cells] = False
            el_mask[el_cids[blocked_node[el_nodes]]] = False
            keep_el = el_mask[el_cids]
            if not np.any(keep_el):
                break
            el_nodes = el_nodes[keep_el]
            el_cids = el_cids[keep_el]
        if color_cells:
            grp = np.concatenate(color_cells) if len(color_cells) > 1 else color_cells[0]
            grp.sort()
            color_groups.append(grp)
            c += 1
        keep_act = active_mask[act_cids]
        act_nodes = act_nodes[keep_act]
        act_cids = act_cids[keep_act]

    rem = np.flatnonzero(colors < 0).astype(np.int32)
    if rem.size > 0:
        if color_groups:
            color_groups[0] = np.sort(np.concatenate([color_groups[0], rem]))
        else:
            color_groups.append(rem)
    return color_groups


def _greedy_color_cells(conn: np.ndarray, n_nodes: int) -> list[np.ndarray]:
    """Deterministic vertex-conflict coloring of elements (zero GPU atomics).

    For conforming tensor-product hexahedra (``p = 1..4``), colors the 8 cell
    corners directly and verifies exact conflict-freedom across all ``(p+1)^3``
    nodes in ``O(E * (p+1)^3)`` chunked NumPy operations (keeping peak RAM well
    below 100 MB and wall time under 1 s even for 50,000 ``p=4`` cells), falling
    back to full-incidence coloring if any non-corner conflict exists.
    """
    n_cells = len(conn)
    if n_cells == 0:
        return []
    k = int(conn.shape[1])
    p_cand = round(k ** (1.0 / 3.0)) - 1
    if k == 8:
        return _greedy_color_bitmask(conn)
    if p_cand >= 2 and (p_cand + 1) ** 3 == k:
        p1 = p_cand + 1
        corners_idx = [
            0,
            p_cand,
            p_cand * p1,
            p_cand * p1 + p_cand,
            p_cand * p1 * p1,
            p_cand * p1 * p1 + p_cand,
            p_cand * p1 * p1 + p_cand * p1,
            k - 1,
        ]
        groups = _greedy_color_bitmask(conn[:, corners_idx])
        if _verify_coloring_conflict_free(conn, n_nodes, groups):
            return groups
    if conn.size <= 500_000:
        return _greedy_color_bitmask(conn)
    return _color_incidences_vectorized(conn, n_nodes)


# Local tensor-index faces of a reference hex (k, j, i in 0..p), oriented consistently
def _hex_local_faces(degree: int) -> tuple[tuple[tuple[int, int, int, int], np.ndarray], ...]:
    """Return 6 faces as ``(corner_tensor_ids_4, face_tensor_grid (P1, P1))``."""
    p = int(degree)
    if p < 1:
        raise ValueError(f"_hex_local_faces requires degree >= 1, got {degree}")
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
    raise MeshError(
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
    with np.errstate(divide="ignore", invalid="ignore"):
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


@lru_cache(maxsize=8)
def _hex_interior_gauss_ops(degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Return read-only ``(L, dL)`` of shape ``(degree+2, degree+1)`` at Gauss-Legendre points."""
    p = int(degree)
    xi_gll, _, _ = _gll_1d_m11(p)
    xi_gl, _ = np.polynomial.legendre.leggauss(p + 2)
    L, dL = _lagrange_1d_eval(xi_gll, xi_gl)
    L.setflags(write=False)
    dL.setflags(write=False)
    return L, dL


def _min_hex_interior_jacobian_batch(xyz: np.ndarray, degree: int) -> float:
    """Return minimum interior Gauss-Legendre ``det(J)`` over ``xyz (E, P1, P1, P1, 3)``."""
    L, dL = _hex_interior_gauss_ops(int(degree))
    tx_L = np.einsum("ai,ekjid->ekjad", L, xyz)
    tx_dL = np.einsum("ai,ekjid->ekjad", dL, xyz)
    ty_LL = np.einsum("bj,ekjad->ekbad", L, tx_L)
    ty_dLL = np.einsum("bj,ekjad->ekbad", dL, tx_L)
    ty_LdL = np.einsum("bj,ekjad->ekbad", L, tx_dL)
    dxi = np.einsum("ck,ekbad->ecbad", L, ty_LdL)
    deta = np.einsum("ck,ekbad->ecbad", L, ty_dLL)
    dzeta = np.einsum("ck,ekbad->ecbad", dL, ty_LL)
    c00 = deta[..., 1] * dzeta[..., 2] - deta[..., 2] * dzeta[..., 1]
    c01 = -(deta[..., 0] * dzeta[..., 2] - deta[..., 2] * dzeta[..., 0])
    c02 = deta[..., 0] * dzeta[..., 1] - deta[..., 1] * dzeta[..., 0]
    det = dxi[..., 0] * c00 + dxi[..., 1] * c01 + dxi[..., 2] * c02
    if not np.isfinite(det).all():
        return float("nan")
    return float(np.min(det))


def _eval_quad_surface_normal_area(
    xyz_face: np.ndarray, D: np.ndarray, w1: np.ndarray
) -> np.ndarray:
    """Compute nodal GLL area normal vectors ``(P1, P1, 3)`` = ``(dx/ds x dx/dt) * w_s * w_t``."""
    # xyz_face: (P1_t, P1_s, 3) -> s is axis 1, t is axis 0
    ds = np.einsum("ia,tad->tid", D, xyz_face)
    dt = np.einsum("jb,bid->jid", D, xyz_face)
    n_vec = np.cross(ds, dt)
    w2 = w1[:, None] * w1[None, :]
    return cast(np.ndarray, n_vec * w2[:, :, None])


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
