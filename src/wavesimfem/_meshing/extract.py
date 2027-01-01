"""Mesh extraction, element orientation, Jacobian quality metrics, and crack splitting."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np

from wavesimfem._meshing.session import (
    _GMSH_1D_TYPES,
    _GMSH_2D_FACET_TYPES,
    _GMSH_2D_TYPES,
    _GMSH_3D_TYPES,
    MeshQualityReport,
    UnstructuredMesh,
)
from wavesimfem.errors import MeshError
from wavesimfem.geometry_spec import CrackSpec


def _orient_cells_positive(
    nodes: np.ndarray, cells: np.ndarray, cell_type: str
) -> tuple[np.ndarray, np.ndarray]:
    """Ensure every 2D element has positive signed area (counter-clockwise vertices)."""
    c = cells.copy()
    p0 = nodes[c[:, 0]]
    p1 = nodes[c[:, 1]]
    p2 = nodes[c[:, 2]]
    if cell_type.startswith("tri"):
        area2 = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (
            p2[:, 0] - p0[:, 0]
        )
        flip = area2 < 0.0
        if np.any(flip):
            if cell_type == "tri3":
                c[flip, 1], c[flip, 2] = c[flip, 2].copy(), c[flip, 1].copy()
            else:  # tri6: [0, 1, 2, 3(0-1), 4(1-2), 5(2-0)] -> swap (1,2) and (3,5)
                c[flip, 1], c[flip, 2] = c[flip, 2].copy(), c[flip, 1].copy()
                c[flip, 3], c[flip, 5] = c[flip, 5].copy(), c[flip, 3].copy()
            area2 = np.abs(area2)
        min_jac = area2  # 2 * area = det(J) for affine triangle
    else:
        p3 = nodes[c[:, 3]]
        # Shoelace 2*area of quad (0, 1, 2, 3)
        area2 = (
            (p0[:, 0] * p1[:, 1] - p1[:, 0] * p0[:, 1])
            + (p1[:, 0] * p2[:, 1] - p2[:, 0] * p1[:, 1])
            + (p2[:, 0] * p3[:, 1] - p3[:, 0] * p2[:, 1])
            + (p3[:, 0] * p0[:, 1] - p0[:, 0] * p3[:, 1])
        )
        flip = area2 < 0.0
        if np.any(flip):
            if cell_type == "quad4":
                c[flip, 1], c[flip, 3] = c[flip, 3].copy(), c[flip, 1].copy()
            else:  # quad9: [0,1,2,3, 4(0-1),5(1-2),6(2-3),7(3-0), 8(center)]
                c[flip, 1], c[flip, 3] = c[flip, 3].copy(), c[flip, 1].copy()
                c[flip, 4], c[flip, 7] = c[flip, 7].copy(), c[flip, 4].copy()
                c[flip, 5], c[flip, 6] = c[flip, 6].copy(), c[flip, 5].copy()
            area2 = np.abs(area2)
        min_jac = 0.25 * area2  # average det(J) on [-1,1]^2
    return c, min_jac


def _gl_tensor_2d(*orders: int) -> tuple[np.ndarray, np.ndarray]:
    xs_list, ys_list = [], []
    for n in orders:
        g, _ = np.polynomial.legendre.leggauss(n)
        gx, gy = np.meshgrid(g, g, indexing="ij")
        xs_list.append(gx.ravel())
        ys_list.append(gy.ravel())
    return np.concatenate(xs_list), np.concatenate(ys_list)


def _gl_tensor_3d(*orders: int) -> np.ndarray:
    blocks = []
    for n in orders:
        g, _ = np.polynomial.legendre.leggauss(n)
        gx, gy, gz = np.meshgrid(g, g, g, indexing="ij")
        blocks.append(np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]))
    return np.vstack(blocks)


_Q2_GL_XI, _Q2_GL_ETA = _gl_tensor_2d(3, 4)
_Q1_GL_XI, _Q1_GL_ETA = _gl_tensor_2d(2)
# 6-point interior triangle Gauss points (degree 4 exact) + centroid
_TRI_A1, _TRI_B1 = 0.445948490915965, 0.108103018168070
_TRI_A2, _TRI_B2 = 0.091576213509771, 0.816847572980459
_TRI_INT_XI = np.array(
    [1.0 / 3.0, _TRI_A1, _TRI_A1, _TRI_B1, _TRI_A2, _TRI_A2, _TRI_B2], dtype=np.float64
)
_TRI_INT_ETA = np.array(
    [1.0 / 3.0, _TRI_A1, _TRI_B1, _TRI_A1, _TRI_A2, _TRI_B2, _TRI_A2], dtype=np.float64
)

_NODAL_CHECK_PTS: dict[str, tuple[np.ndarray, np.ndarray]] = {
    "quad4": (
        np.concatenate([np.array([-1.0, 1.0, 1.0, -1.0], dtype=np.float64), _Q1_GL_XI]),
        np.concatenate([np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64), _Q1_GL_ETA]),
    ),
    "quad9": (
        np.concatenate(
            [
                np.array([-1.0, 1.0, 1.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0], dtype=np.float64),
                _Q2_GL_XI,
            ]
        ),
        np.concatenate(
            [
                np.array([-1.0, -1.0, 1.0, 1.0, -1.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64),
                _Q2_GL_ETA,
            ]
        ),
    ),
    "tri6": (
        np.concatenate([np.array([0.0, 1.0, 0.0, 0.5, 0.5, 0.0], dtype=np.float64), _TRI_INT_XI]),
        np.concatenate([np.array([0.0, 0.0, 1.0, 0.0, 0.5, 0.5], dtype=np.float64), _TRI_INT_ETA]),
    ),
    "tri7": (
        np.concatenate([np.array([0.0, 1.0, 0.0, 0.5, 0.5, 0.0], dtype=np.float64), _TRI_INT_XI]),
        np.concatenate([np.array([0.0, 0.0, 1.0, 0.0, 0.5, 0.5], dtype=np.float64), _TRI_INT_ETA]),
    ),
}


def _nodal_basis_derivatives(cell_type: str) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(dN_dxi, dN_deta)`` evaluated at the element's nodal/GLL check points."""
    if cell_type not in _NODAL_CHECK_PTS:
        raise MeshError(f"Unsupported cell_type {cell_type!r}")
    from wavesimfem.unstructured_ops import eval_reference_basis

    xi, eta = _NODAL_CHECK_PTS[cell_type]
    _, dxi, deta = eval_reference_basis(cell_type, xi, eta)
    return dxi, deta


def _min_nodal_jacobian(
    nodes: np.ndarray, cells: np.ndarray, cell_type: str, linear_jac: np.ndarray
) -> float:
    """Compute exact minimum isoparametric Jacobian across element nodal/GLL points."""
    if cell_type == "tri3":
        return float(np.min(linear_jac))
    dxi, deta = _nodal_basis_derivatives(cell_type)
    xy = nodes[cells]
    dx_dxi = np.einsum("qi,ci->cq", dxi, xy[:, :, 0])
    dx_deta = np.einsum("qi,ci->cq", deta, xy[:, :, 0])
    dy_dxi = np.einsum("qi,ci->cq", dxi, xy[:, :, 1])
    dy_deta = np.einsum("qi,ci->cq", deta, xy[:, :, 1])
    det_j = dx_dxi * dy_deta - dx_deta * dy_dxi
    return float(np.min(det_j))


def _edge_lengths(nodes: np.ndarray, cells: np.ndarray, cell_type: str) -> tuple[float, float]:
    """Return ``(h_min, h_max)`` over primary vertex edges of all 2D elements."""
    pairs = (
        ((0, 1), (1, 2), (2, 0))
        if cell_type.startswith("tri")
        else ((0, 1), (1, 2), (2, 3), (3, 0))
    )
    h_min = float("inf")
    h_max = 0.0
    for a, b in pairs:
        d = np.linalg.norm(nodes[cells[:, b]] - nodes[cells[:, a]], axis=1)
        h_min = min(h_min, float(np.min(d)))
        h_max = max(h_max, float(np.max(d)))
    return h_min, h_max


def _orient_cells_positive_3d(
    nodes: np.ndarray, cells: np.ndarray, cell_type: str
) -> tuple[np.ndarray, np.ndarray]:
    """Ensure every 3D volume element has positive signed Jacobian / volume."""
    c = cells.copy()
    if cell_type.startswith("tet"):
        p0 = nodes[c[:, 0]]
        p1 = nodes[c[:, 1]]
        p2 = nodes[c[:, 2]]
        p3 = nodes[c[:, 3]]
        vol6 = np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), p3 - p0)
        flip = vol6 < 0.0
        if np.any(flip):
            c[flip, 1], c[flip, 2] = c[flip, 2].copy(), c[flip, 1].copy()
            if cell_type in ("tet10", "tet15"):
                # Gmsh edges: 4=(0,1)<->6=(2,0), 8=(2,3)<->9=(1,3)
                c[flip, 4], c[flip, 6] = c[flip, 6].copy(), c[flip, 4].copy()
                c[flip, 8], c[flip, 9] = c[flip, 9].copy(), c[flip, 8].copy()
            if cell_type == "tet15":
                c[flip, 11], c[flip, 12] = c[flip, 12].copy(), c[flip, 11].copy()
            vol6 = np.abs(vol6)
        return c, vol6

    # hex8 / hex27 / hex64 / hex125: check Jacobian determinant at cell center (0, 0, 0)
    if cell_type in ("hex64", "hex125"):
        from wavesimfem.matrix_free._uhex.mesh import (
            HEX_TENSOR_TO_GMSH,
            _eval_hex_jacobian_batch,
            _lagrange_1d_eval,
        )

        p = 3 if cell_type == "hex64" else 4
        p1 = p + 1
        t2g = np.asarray(HEX_TENSOR_TO_GMSH[p], dtype=np.int64)
        xi_eq = np.linspace(-1.0, 1.0, p1)
        _, D_eq = _lagrange_1d_eval(xi_eq, xi_eq)
        xyz_t = nodes[c[:, t2g]].reshape(len(c), p1, p1, p1, 3)
        _, det_all, _ = _eval_hex_jacobian_batch(xyz_t, D_eq)
        det0 = np.mean(det_all, axis=(1, 2, 3))
        flip = det0 < 0.0
        if np.any(flip):
            # Reverse zeta plane k -> p - k on tensor ordering, then scatter back to Gmsh ordering
            g2t = np.argsort(t2g)
            c_tens = c[flip][:, t2g].reshape(-1, p1, p1, p1)[:, ::-1, :, :].reshape(-1, p1**3)
            c[flip] = c_tens[:, g2t]
            det0 = np.abs(det0)
        return c, det0

    from wavesimfem.unstructured_ops_3d import eval_reference_basis_3d

    _, dxi, deta, dzeta = eval_reference_basis_3d(
        cell_type, np.array([0.0]), np.array([0.0]), np.array([0.0])
    )
    xyz = nodes[c]
    j0 = np.einsum("qa,ead->eqd", dxi, xyz)[:, 0, :]
    j1 = np.einsum("qa,ead->eqd", deta, xyz)[:, 0, :]
    j2 = np.einsum("qa,ead->eqd", dzeta, xyz)[:, 0, :]
    det0 = np.einsum("ij,ij->i", np.cross(j0, j1), j2)
    flip = det0 < 0.0
    if np.any(flip):
        # Reverse zeta: swap bottom (0..3) <-> top (4..7) and matching hex27 nodes
        swaps = [(0, 4), (1, 5), (2, 6), (3, 7)]
        if cell_type == "hex27":
            swaps.extend([(8, 16), (9, 17), (11, 18), (13, 19), (20, 25)])
        for a, b in swaps:
            c[flip, a], c[flip, b] = c[flip, b].copy(), c[flip, a].copy()
        det0 = np.abs(det0)
    return c, det0


def _eval_hex_jacobian_tensor_grid(
    xyz_t: np.ndarray, L_1d: np.ndarray, D_1d: np.ndarray
) -> np.ndarray:
    """Evaluate 3D tensor-product hex Jacobian determinants on an arbitrary 1D point grid."""

    # xyz_t has shape (E, p1, p1, p1, 3) with axes (e, iz, iy, ix, d)
    # Sum-factorize along ix, iy, iz for each partial derivative
    def _apply3(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
        t1 = np.einsum("ia,ecbad->ecbid", C, xyz_t)
        t2 = np.einsum("jb,ecbid->ecjid", B, t1)
        out: np.ndarray = np.einsum("kc,ecjid->ekjid", A, t2)
        return out

    j_xi = _apply3(L_1d, L_1d, D_1d)
    j_eta = _apply3(L_1d, D_1d, L_1d)
    j_zeta = _apply3(D_1d, L_1d, L_1d)
    det: np.ndarray = np.einsum("...i,...i->...", np.cross(j_xi, j_eta), j_zeta)
    return det


def _min_nodal_jacobian_3d(
    nodes: np.ndarray, cells: np.ndarray, cell_type: str, linear_jac: np.ndarray
) -> float:
    """Compute exact minimum 3D isoparametric Jacobian across nodal and interior Gauss points."""
    if cell_type == "tet4":
        return float(np.min(linear_jac))
    if cell_type in ("hex64", "hex125"):
        from wavesimfem.matrix_free._uhex.mesh import (
            HEX_TENSOR_TO_GMSH,
            _eval_hex_jacobian_batch,
            _lagrange_1d_eval,
        )

        p = 3 if cell_type == "hex64" else 4
        p1 = p + 1
        t2g = np.asarray(HEX_TENSOR_TO_GMSH[p], dtype=np.int64)
        xi_eq = np.linspace(-1.0, 1.0, p1)
        _, D_eq = _lagrange_1d_eval(xi_eq, xi_eq)
        xi_gl, _ = np.polynomial.legendre.leggauss(p1)
        L_gl, D_gl = _lagrange_1d_eval(xi_eq, xi_gl)
        min_j = float("inf")
        for start in range(0, len(cells), 512):
            xyz_t = nodes[cells[start : start + 512][:, t2g]].reshape(-1, p1, p1, p1, 3)
            _, det_eq, _ = _eval_hex_jacobian_batch(xyz_t, D_eq)
            det_gl = _eval_hex_jacobian_tensor_grid(xyz_t, L_gl, D_gl)
            min_j = min(min_j, float(np.min(det_eq)), float(np.min(det_gl)))
        return min_j
    from wavesimfem._unstructured.elements_3d import (
        _HEX8_GRID_POS,
        _HEX27_GRID_POS,
        eval_reference_basis_3d,
    )

    if cell_type in ("tet10", "tet15"):
        a4 = (5.0 + 3.0 * np.sqrt(5.0)) / 20.0
        b4 = (5.0 - np.sqrt(5.0)) / 20.0
        a11, b11 = 11.0 / 14.0, 1.0 / 14.0
        pts = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.5, 0.0, 0.0],
                [0.5, 0.5, 0.0],
                [0.0, 0.5, 0.0],
                [0.0, 0.0, 0.5],
                [0.0, 0.5, 0.5],
                [0.5, 0.0, 0.5],
                [0.25, 0.25, 0.25],
                [a4, b4, b4],
                [b4, a4, b4],
                [b4, b4, a4],
                [b4, b4, b4],
                [a11, b11, b11],
                [b11, a11, b11],
                [b11, b11, a11],
                [b11, b11, b11],
            ],
            dtype=np.float64,
        )
        eval_type = "tet10"
        cell_slice = cells[:, :10]
    elif cell_type == "hex8":
        pts = np.vstack([np.asarray(_HEX8_GRID_POS, dtype=np.float64), _gl_tensor_3d(2)])
        eval_type = cell_type
        cell_slice = cells
    elif cell_type == "hex27":
        pts = np.vstack([np.asarray(_HEX27_GRID_POS, dtype=np.float64), _gl_tensor_3d(2, 3, 4)])
        eval_type = cell_type
        cell_slice = cells
    else:
        raise MeshError(f"Unsupported 3D cell_type {cell_type!r}")

    _, dxi, deta, dzeta = eval_reference_basis_3d(eval_type, pts[:, 0], pts[:, 1], pts[:, 2])
    min_j = float("inf")
    for start in range(0, len(cell_slice), 512):
        xyz = nodes[cell_slice[start : start + 512]]
        j0 = np.einsum("qa,ead->eqd", dxi, xyz)
        j1 = np.einsum("qa,ead->eqd", deta, xyz)
        j2 = np.einsum("qa,ead->eqd", dzeta, xyz)
        det = np.einsum("eqi,eqi->eq", np.cross(j0, j1), j2)
        min_j = min(min_j, float(np.min(det)))
    return min_j


def _check_conforming_2d(nodes: np.ndarray, cells: np.ndarray, cell_type: str) -> None:
    """Reject nonconforming 2D meshes with hanging corner vertices on unmatched cell edges."""
    if len(cells) < 2:
        return
    from scipy.spatial import cKDTree

    edge_defs: tuple[tuple[int, int, int], ...]
    if cell_type.startswith("tri"):
        edge_defs = (
            ((0, 1, 3), (1, 2, 4), (2, 0, 5))
            if cell_type != "tri3"
            else ((0, 1, -1), (1, 2, -1), (2, 0, -1))
        )
    else:
        edge_defs = (
            ((0, 1, 4), (1, 2, 5), (2, 3, 6), (3, 0, 7))
            if cell_type != "quad4"
            else ((0, 1, -1), (1, 2, -1), (2, 3, -1), (3, 0, -1))
        )

    edge_counts: dict[tuple[int, int], int] = {}
    edge_mid: dict[tuple[int, int], int] = {}
    for a_i, b_i, m_i in edge_defs:
        na = cells[:, a_i]
        nb = cells[:, b_i]
        lo = np.minimum(na, nb)
        hi = np.maximum(na, nb)
        if m_i >= 0:
            nm = cells[:, m_i]
            for u, v, mid in zip(lo.tolist(), hi.tolist(), nm.tolist(), strict=True):
                key = (u, v)
                edge_counts[key] = edge_counts.get(key, 0) + 1
                edge_mid[key] = mid
        else:
            for u, v in zip(lo.tolist(), hi.tolist(), strict=True):
                key = (u, v)
                edge_counts[key] = edge_counts.get(key, 0) + 1

    unmatched = [k for k, cnt in edge_counts.items() if cnt == 1]
    if not unmatched:
        return
    bdy_verts = sorted({v for edge in unmatched for v in edge})
    bdy_arr = np.asarray(bdy_verts, dtype=np.int64)
    bdy_pts = nodes[bdy_arr]
    tree = cKDTree(bdy_pts)

    for u, v in unmatched:
        pa = nodes[u]
        pb = nodes[v]
        ab = pb - pa
        seg_len = float(np.hypot(ab[0], ab[1]))
        if seg_len <= 0.0:
            continue
        mid_pt = 0.5 * (pa + pb)
        tol = 1e-5 * seg_len
        radius = 0.5 * seg_len + tol
        mid_node = edge_mid.get((u, v), -1)
        if mid_node >= 0:
            pm = nodes[mid_node]
            radius = max(radius, float(np.hypot(*(pm - mid_pt))) + tol)
        cand_idx = tree.query_ball_point(mid_pt, radius)
        ab_sq = seg_len * seg_len
        for ci in cand_idx:
            nid = int(bdy_arr[ci])
            if nid in (u, v, mid_node):
                continue
            p = bdy_pts[ci]
            # Exclude coincident endpoints (e.g., split nodes on valid cracks)
            if float(np.hypot(*(p - pa))) <= tol or float(np.hypot(*(p - pb))) <= tol:
                continue
            # Check interior of linear segment (pa, pb)
            ap = p - pa
            t = float(ap[0] * ab[0] + ap[1] * ab[1]) / ab_sq
            if 1e-4 < t < 1.0 - 1e-4:
                proj = pa + t * ab
                if float(np.hypot(*(p - proj))) <= tol:
                    raise MeshError(
                        f"Nonconforming 2D mesh detected: vertex {nid} lies as a hanging node "
                        f"on unmatched edge ({u}, {v})."
                    )
            # For curved P2/Q2 edges, also check coincidence with the mid-edge node
            if mid_node >= 0 and float(np.hypot(*(p - nodes[mid_node]))) <= tol:
                raise MeshError(
                    f"Nonconforming 2D mesh detected: vertex {nid} coincides with mid-edge node "
                    f"{mid_node} of unmatched curved edge ({u}, {v})."
                )


def _check_conforming_3d(nodes: np.ndarray, cells: np.ndarray, cell_type: str) -> None:
    """Reject nonconforming 3D meshes with hanging corner vertices on unmatched cell faces."""
    if len(cells) < 2:
        return
    from scipy.spatial import cKDTree

    if cell_type.startswith("tet"):
        local_faces: tuple[tuple[int, ...], ...] = (
            (1, 2, 3),
            (0, 3, 2),
            (0, 1, 3),
            (0, 2, 1),
        )
    else:
        local_faces = (
            (0, 3, 2, 1),
            (4, 5, 6, 7),
            (0, 1, 5, 4),
            (3, 7, 6, 2),
            (0, 4, 7, 3),
            (1, 2, 6, 5),
        )

    face_counts: dict[tuple[int, ...], int] = {}
    face_ordered: dict[tuple[int, ...], tuple[int, ...]] = {}
    for lf in local_faces:
        sub = cells[:, list(lf)]
        for row in sub.tolist():
            key = tuple(sorted(row))
            face_counts[key] = face_counts.get(key, 0) + 1
            if key not in face_ordered:
                face_ordered[key] = tuple(row)

    unmatched = [face_ordered[k] for k, cnt in face_counts.items() if cnt == 1]
    if not unmatched:
        return
    bdy_verts = sorted({v for fac in unmatched for v in fac})
    bdy_arr = np.asarray(bdy_verts, dtype=np.int64)
    bdy_pts = nodes[bdy_arr]
    tree = cKDTree(bdy_pts)

    def _point_in_tri(
        p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, tol: float
    ) -> bool:
        ab = b - a
        ac = c - a
        n = np.cross(ab, ac)
        n_norm = float(np.linalg.norm(n))
        if n_norm <= 0.0:
            return False
        dist_plane = abs(float(np.dot(p - a, n))) / n_norm
        if dist_plane > tol:
            return False
        ap = p - a
        d00 = float(np.dot(ab, ab))
        d01 = float(np.dot(ab, ac))
        d11 = float(np.dot(ac, ac))
        d20 = float(np.dot(ap, ab))
        d21 = float(np.dot(ap, ac))
        denom = d00 * d11 - d01 * d01
        if abs(denom) <= 0.0:
            return False
        v = (d11 * d20 - d01 * d21) / denom
        w = (d00 * d21 - d01 * d20) / denom
        u = 1.0 - v - w
        return u >= -1e-4 and v >= -1e-4 and w >= -1e-4

    for fac in unmatched:
        f_pts = nodes[list(fac)]
        ctr = np.mean(f_pts, axis=0)
        dists = np.linalg.norm(f_pts - ctr[None, :], axis=1)
        h_face = float(np.max(dists))
        if h_face <= 0.0:
            continue
        tol = 1e-5 * h_face
        cand_idx = tree.query_ball_point(ctr, h_face + tol)
        tris = (
            ((f_pts[0], f_pts[1], f_pts[2]),)
            if len(fac) == 3
            else ((f_pts[0], f_pts[1], f_pts[2]), (f_pts[0], f_pts[2], f_pts[3]))
        )
        fac_set = set(fac)
        for ci in cand_idx:
            nid = int(bdy_arr[ci])
            if nid in fac_set:
                continue
            p = bdy_pts[ci]
            # Exclude vertices coinciding with any corner of this face (e.g., valid split 3D cracks)
            if float(np.min(np.linalg.norm(f_pts - p[None, :], axis=1))) <= tol:
                continue
            if any(_point_in_tri(p, a, b, c, tol) for a, b, c in tris):
                raise MeshError(
                    f"Nonconforming 3D mesh detected: vertex {nid} lies as a hanging node "
                    f"on unmatched face {fac}."
                )


def _edge_lengths_3d(nodes: np.ndarray, cells: np.ndarray, cell_type: str) -> tuple[float, float]:
    """Return ``(h_min, h_max)`` over primary vertex edges of all 3D elements."""
    pairs = (
        ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
        if cell_type.startswith("tet")
        else (
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        )
    )
    h_min = float("inf")
    h_max = 0.0
    for a, b in pairs:
        d = np.linalg.norm(nodes[cells[:, b]] - nodes[cells[:, a]], axis=1)
        h_min = min(h_min, float(np.min(d)))
        h_max = max(h_max, float(np.max(d)))
    return h_min, h_max


def _extract_from_gmsh_model_3d(
    gmsh: Any,
    *,
    unit_scale: float = 1.0,
    source_description: str = "",
) -> UnstructuredMesh:
    """Extract a standalone pure-NumPy 3D :class:`UnstructuredMesh` from the active Gmsh model."""
    phys_groups: dict[str, tuple[int, int]] = {}
    phys_groups_by_dim: dict[tuple[int, str], int] = {}
    phys_entities_3d: dict[int, list[int]] = {}
    phys_entities_2d: dict[int, list[int]] = {}
    for gdim, tag in gmsh.model.getPhysicalGroups():
        name = gmsh.model.getPhysicalName(gdim, tag).strip()
        if not name:
            name = f"group_{gdim}d_{tag}"
        if (gdim, name) in phys_groups_by_dim:
            raise MeshError(f"Duplicate Physical Group name {name!r} in dimension {gdim}")
        if name not in phys_groups or int(gdim) > phys_groups[name][0]:
            phys_groups[name] = (int(gdim), int(tag))
        phys_groups_by_dim[(int(gdim), name)] = int(tag)
        ents = [int(e) for e in gmsh.model.getEntitiesForPhysicalGroup(gdim, tag)]
        if gdim == 3:
            phys_entities_3d[int(tag)] = ents
        elif gdim == 2:
            phys_entities_2d[int(tag)] = ents

    node_tags, coords_flat, _ = gmsh.model.mesh.getNodes()
    if len(node_tags) == 0:
        raise MeshError("3D Gmsh mesh contains zero nodes")
    node_tags_arr = np.asarray(node_tags, dtype=np.int64)
    coords_3d = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)
    if not np.isfinite(coords_3d).all():
        raise MeshError("3D Gmsh mesh contains non-finite node coordinates")
    nodes_all = coords_3d * float(unit_scale)

    order = np.argsort(node_tags_arr)
    sorted_tags = node_tags_arr[order]
    nodes_sorted = nodes_all[order]

    def _remap(raw_conn: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(sorted_tags, raw_conn)
        if np.any(idx >= len(sorted_tags)) or not np.all(sorted_tags[idx] == raw_conn):
            raise MeshError("3D mesh element references unknown Gmsh node tag")
        return idx.astype(np.int64)

    entity_to_pg3: dict[int, int] = {}
    for ptag, ents in phys_entities_3d.items():
        for ent in ents:
            if ent in entity_to_pg3 and entity_to_pg3[ent] != ptag:
                raise MeshError(
                    f"3D volume entity {ent} belongs to multiple 3D Physical Groups "
                    f"({entity_to_pg3[ent]} and {ptag}); assign each volume to exactly one region."
                )
            entity_to_pg3[ent] = ptag

    if not entity_to_pg3:
        raise MeshError(
            "3D Gmsh mesh defines no 3D Physical Groups. Assign at least one named 3D Physical "
            "Volume so WaveSimFEM can map 3D mesh regions to materials."
        )
    for _, ent in gmsh.model.getEntities(3):
        if ent not in entity_to_pg3 and len(gmsh.model.mesh.getElementTypes(3, ent)):
            raise MeshError(f"Meshed 3D volume entity {ent} has no Physical Group")

    detected_3d_types: set[int] = set()
    cell_blocks: list[np.ndarray] = []
    cell_tag_blocks: list[np.ndarray] = []
    for ent, ptag in sorted(entity_to_pg3.items()):
        etypes, _, enode_lists = gmsh.model.mesh.getElements(3, ent)
        for etype, enodes in zip(etypes, enode_lists, strict=True):
            et = int(etype)
            if et not in _GMSH_3D_TYPES:
                raise MeshError(
                    f"Unsupported 3D Gmsh element type {et}. Supported types: "
                    "Tet4 (4), Tet10 (11), Hex8 (5), Hex27 (12), Hex64 (92), Hex125 (93). "
                    "For Q2-Q4 hexes, ensure Mesh.SecondOrderIncomplete = 0."
                )
            detected_3d_types.add(et)
            _, _, n_loc = _GMSH_3D_TYPES[et]
            conn = _remap(np.asarray(enodes, dtype=np.int64)).reshape(-1, n_loc)
            cell_blocks.append(conn)
            cell_tag_blocks.append(np.full(len(conn), ptag, dtype=np.int32))

    if len(detected_3d_types) == 0:
        raise MeshError("No 3D volume elements found inside declared 3D Physical Groups")
    if len(detected_3d_types) > 1:
        names = [_GMSH_3D_TYPES[t][0] for t in sorted(detected_3d_types)]
        raise MeshError(
            f"Mixed 3D element types {names} are not supported; "
            "use pure tetrahedra (element_type: tet) or pure hexahedra (element_type: hex)."
        )

    et_3d = next(iter(detected_3d_types))
    cell_type, degree, _ = _GMSH_3D_TYPES[et_3d]
    cells_raw = np.vstack(cell_blocks)
    cell_tags = np.concatenate(cell_tag_blocks)

    # Extract 2D tagged surface facets matching the 3D element family and degree
    expected_2d_et = {
        "tet4": 2,  # tri3
        "tet10": 9,  # tri6
        "hex8": 3,  # quad4
        "hex27": 10,  # quad9
        "hex64": 36,  # quad16
        "hex125": 37,  # quad25
    }[cell_type]
    facet_type, _, n_fnode = _GMSH_2D_FACET_TYPES[expected_2d_et]
    facet_blocks: list[np.ndarray] = []
    facet_tag_blocks: list[np.ndarray] = []
    for ptag, ents in sorted(phys_entities_2d.items()):
        for ent in ents:
            etypes, _, enode_lists = gmsh.model.mesh.getElements(2, ent)
            for etype, enodes in zip(etypes, enode_lists, strict=True):
                et = int(etype)
                if et not in _GMSH_2D_FACET_TYPES:
                    continue
                if et != expected_2d_et:
                    raise MeshError(
                        f"2D facet element type {et} does not match 3D cell type '{cell_type}' "
                        f"(expected Gmsh type {expected_2d_et})"
                    )
                fconn = _remap(np.asarray(enodes, dtype=np.int64)).reshape(-1, n_fnode)
                facet_blocks.append(fconn)
                facet_tag_blocks.append(np.full(len(fconn), ptag, dtype=np.int32))

    if facet_blocks:
        facets_raw = np.vstack(facet_blocks)
        facet_tags = np.concatenate(facet_tag_blocks)
    else:
        facets_raw = np.zeros((0, n_fnode), dtype=np.int64)
        facet_tags = np.zeros(0, dtype=np.int32)

    used = np.zeros(len(nodes_sorted), dtype=bool)
    used[cells_raw.ravel()] = True
    if len(facets_raw) > 0:
        used[facets_raw.ravel()] = True
    old_to_new = np.full(len(nodes_sorted), -1, dtype=np.int64)
    old_to_new[used] = np.arange(int(np.sum(used)), dtype=np.int64)
    nodes = np.ascontiguousarray(nodes_sorted[used], dtype=np.float64)
    cells = old_to_new[cells_raw]
    facets = old_to_new[facets_raw] if len(facets_raw) > 0 else facets_raw

    cells, elem_jac = _orient_cells_positive_3d(nodes, cells, cell_type)
    min_jac = _min_nodal_jacobian_3d(nodes, cells, cell_type, elem_jac)
    if not np.isfinite(min_jac) or min_jac <= 0.0:
        raise MeshError(f"Degenerate or inverted 3D element detected (min Jacobian={min_jac:g})")
    _check_conforming_3d(nodes, cells, cell_type)

    h_min, h_max = _edge_lengths_3d(nodes, cells, cell_type)
    bbox = (
        float(np.min(nodes[:, 0])),
        float(np.max(nodes[:, 0])),
        float(np.min(nodes[:, 1])),
        float(np.max(nodes[:, 1])),
        float(np.min(nodes[:, 2])),
        float(np.max(nodes[:, 2])),
    )
    quality = MeshQualityReport(
        cell_type=cell_type,
        degree=degree,
        n_nodes=len(nodes),
        n_cells=len(cells),
        n_facets=len(facets),
        h_min=h_min,
        h_max=h_max,
        min_jacobian=min_jac,
        bbox=bbox,
        physical_groups=dict(phys_groups),
        dim=3,
    )
    return UnstructuredMesh(
        nodes=nodes,
        cell_type=cell_type,
        degree=degree,
        cells=cells,
        cell_tags=cell_tags,
        facets=facets,
        facet_tags=facet_tags,
        physical_groups=phys_groups,
        quality=quality,
        source_description=source_description,
        physical_groups_by_dim=phys_groups_by_dim,
        dim=3,
        facet_type=facet_type,
    )


def _extract_from_gmsh_model(
    gmsh: Any,
    *,
    unit_scale: float = 1.0,
    source_description: str = "",
    dim: int | None = None,
) -> UnstructuredMesh:
    """Extract a standalone pure-NumPy 2D or 3D :class:`UnstructuredMesh` from the active Gmsh model."""
    if dim is None:
        has_3d_pg = any(d == 3 for d, _ in gmsh.model.getPhysicalGroups())
        has_3d_elem = len(gmsh.model.mesh.getElementTypes(3)) > 0
        dim = 3 if (has_3d_pg or has_3d_elem) else 2
    if dim == 3:
        return _extract_from_gmsh_model_3d(
            gmsh, unit_scale=unit_scale, source_description=source_description
        )
    # Gather Physical Groups first
    phys_groups: dict[str, tuple[int, int]] = {}
    phys_groups_by_dim: dict[tuple[int, str], int] = {}
    phys_entities_2d: dict[int, list[int]] = {}
    phys_entities_1d: dict[int, list[int]] = {}
    for dim, tag in gmsh.model.getPhysicalGroups():
        name = gmsh.model.getPhysicalName(dim, tag).strip()
        if not name:
            name = f"group_{dim}d_{tag}"
        if (dim, name) in phys_groups_by_dim:
            raise MeshError(f"Duplicate Physical Group name {name!r} in dimension {dim}")
        if name not in phys_groups or int(dim) > phys_groups[name][0]:
            phys_groups[name] = (int(dim), int(tag))
        phys_groups_by_dim[(int(dim), name)] = int(tag)
        ents = [int(e) for e in gmsh.model.getEntitiesForPhysicalGroup(dim, tag)]
        if dim == 2:
            phys_entities_2d[int(tag)] = ents
        elif dim == 1:
            phys_entities_1d[int(tag)] = ents

    # Extract all nodes and map Gmsh 1-based tags -> dense 0-based indices
    node_tags, coords_flat, _ = gmsh.model.mesh.getNodes()
    if len(node_tags) == 0:
        raise MeshError("Gmsh mesh contains zero nodes")
    node_tags_arr = np.asarray(node_tags, dtype=np.int64)
    coords_3d = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)
    if not np.isfinite(coords_3d).all():
        raise MeshError("Gmsh mesh contains non-finite node coordinates")
    if np.max(np.abs(coords_3d[:, 2])) > 1e-6 * max(1.0, float(np.ptp(coords_3d[:, :2]))):
        raise MeshError(
            "Input mesh is not planar 2D (non-negligible z coordinates found); "
            "WaveSimFEM irregular meshes must lie in the x-y plane (z = 0)."
        )
    nodes_all = coords_3d[:, :2] * float(unit_scale)

    order = np.argsort(node_tags_arr)
    sorted_tags = node_tags_arr[order]
    nodes_sorted = nodes_all[order]

    def _remap(raw_conn: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(sorted_tags, raw_conn)
        if np.any(idx >= len(sorted_tags)) or not np.all(sorted_tags[idx] == raw_conn):
            raise MeshError("Mesh element references unknown Gmsh node tag")
        return idx.astype(np.int64)

    # Extract 2D elements grouped by 2D Physical Group
    entity_to_pg2: dict[int, int] = {}
    for ptag, ents in phys_entities_2d.items():
        for ent in ents:
            if ent in entity_to_pg2 and entity_to_pg2[ent] != ptag:
                raise MeshError(
                    f"2D surface entity {ent} belongs to multiple 2D Physical Groups "
                    f"({entity_to_pg2[ent]} and {ptag}); assign each surface to exactly one region."
                )
            entity_to_pg2[ent] = ptag

    if not entity_to_pg2:
        raise MeshError(
            "Gmsh mesh defines no 2D Physical Groups. Assign at least one named 2D Physical "
            "Surface so WaveSimFEM can map mesh regions to materials."
        )

    for _, ent in gmsh.model.getEntities(2):
        if ent not in entity_to_pg2 and len(gmsh.model.mesh.getElementTypes(2, ent)):
            raise MeshError(f"Meshed 2D surface entity {ent} has no Physical Group")

    detected_2d_types: set[int] = set()
    cell_blocks: list[np.ndarray] = []
    cell_tag_blocks: list[np.ndarray] = []

    for ent, ptag in sorted(entity_to_pg2.items()):
        etypes, _, enode_lists = gmsh.model.mesh.getElements(2, ent)
        for etype, enodes in zip(etypes, enode_lists, strict=True):
            et = int(etype)
            if et not in _GMSH_2D_TYPES:
                raise MeshError(
                    f"Unsupported 2D Gmsh element type {et}. Supported types: "
                    "Tri3 (2), Tri6 (9), Quad4 (3), Quad9 (10). "
                    "For Q2 quads, ensure Mesh.SecondOrderIncomplete = 0."
                )
            detected_2d_types.add(et)
            _, _, n_loc = _GMSH_2D_TYPES[et]
            conn = _remap(np.asarray(enodes, dtype=np.int64)).reshape(-1, n_loc)
            cell_blocks.append(conn)
            cell_tag_blocks.append(np.full(len(conn), ptag, dtype=np.int32))

    if len(detected_2d_types) == 0:
        raise MeshError("No 2D mesh elements found inside declared 2D Physical Groups")
    if len(detected_2d_types) > 1:
        names = [_GMSH_2D_TYPES[t][0] for t in sorted(detected_2d_types)]
        raise MeshError(
            f"Mixed 2D element types {names} are not supported; "
            "recombine all cells into quads (element_type: quad) or use pure triangles."
        )

    et_2d = next(iter(detected_2d_types))
    cell_type, degree, _ = _GMSH_2D_TYPES[et_2d]
    cells_raw = np.vstack(cell_blocks)
    cell_tags = np.concatenate(cell_tag_blocks)

    # Extract 1D tagged facets
    expected_1d_et = 1 if degree == 1 else 8
    n_edge = 2 if degree == 1 else 3
    facet_blocks: list[np.ndarray] = []
    facet_tag_blocks: list[np.ndarray] = []

    for ptag, ents in sorted(phys_entities_1d.items()):
        for ent in ents:
            etypes, _, enode_lists = gmsh.model.mesh.getElements(1, ent)
            for etype, enodes in zip(etypes, enode_lists, strict=True):
                et = int(etype)
                if et not in _GMSH_1D_TYPES:
                    continue
                if et != expected_1d_et:
                    raise MeshError(
                        f"1D facet element type {et} does not match 2D mesh degree {degree}"
                    )
                fconn = _remap(np.asarray(enodes, dtype=np.int64)).reshape(-1, n_edge)
                facet_blocks.append(fconn)
                facet_tag_blocks.append(np.full(len(fconn), ptag, dtype=np.int32))

    if facet_blocks:
        facets_raw = np.vstack(facet_blocks)
        facet_tags = np.concatenate(facet_tag_blocks)
    else:
        facets_raw = np.zeros((0, n_edge), dtype=np.int64)
        facet_tags = np.zeros(0, dtype=np.int32)

    # Prune unused nodes (e.g., geometric construction centers) and compact numbering
    used = np.zeros(len(nodes_sorted), dtype=bool)
    used[cells_raw.ravel()] = True
    if len(facets_raw) > 0:
        used[facets_raw.ravel()] = True
    old_to_new = np.full(len(nodes_sorted), -1, dtype=np.int64)
    old_to_new[used] = np.arange(int(np.sum(used)), dtype=np.int64)
    nodes = np.ascontiguousarray(nodes_sorted[used], dtype=np.float64)
    cells = old_to_new[cells_raw]
    facets = old_to_new[facets_raw] if len(facets_raw) > 0 else facets_raw

    cells, elem_jac = _orient_cells_positive(nodes, cells, cell_type)
    min_jac = _min_nodal_jacobian(nodes, cells, cell_type, elem_jac)
    if not np.isfinite(min_jac) or min_jac <= 0.0:
        raise MeshError(f"Degenerate or inverted 2D element detected (min Jacobian={min_jac:g})")
    _check_conforming_2d(nodes, cells, cell_type)

    h_min, h_max = _edge_lengths(nodes, cells, cell_type)
    bbox = (
        float(np.min(nodes[:, 0])),
        float(np.max(nodes[:, 0])),
        float(np.min(nodes[:, 1])),
        float(np.max(nodes[:, 1])),
    )
    quality = MeshQualityReport(
        cell_type=cell_type,
        degree=degree,
        n_nodes=len(nodes),
        n_cells=len(cells),
        n_facets=len(facets),
        h_min=h_min,
        h_max=h_max,
        min_jacobian=min_jac,
        bbox=bbox,
        physical_groups=dict(phys_groups),
    )
    return UnstructuredMesh(
        nodes=nodes,
        cell_type=cell_type,
        degree=degree,
        cells=cells,
        cell_tags=cell_tags,
        facets=facets,
        facet_tags=facet_tags,
        physical_groups=phys_groups,
        quality=quality,
        source_description=source_description,
        physical_groups_by_dim=phys_groups_by_dim,
    )


def _gmsh_hex27_min_jacobian(gmsh: Any) -> float:
    """Evaluate minimum Hex27 nodal Jacobian directly on the active Gmsh 3D mesh."""
    node_tags, coords_flat, _ = gmsh.model.mesh.getNodes()
    etypes, _, enode_lists = gmsh.model.mesh.getElements(3)
    hex_blocks = [
        np.asarray(nl, dtype=np.int64).reshape(-1, 27)
        for et, nl in zip(etypes, enode_lists, strict=True)
        if int(et) == 12
    ]
    if not hex_blocks or len(node_tags) == 0:
        return 1.0
    tags_arr = np.asarray(node_tags, dtype=np.int64)
    order = np.argsort(tags_arr)
    sorted_tags = tags_arr[order]
    nodes = np.asarray(coords_flat, dtype=np.float64).reshape(-1, 3)[order]
    cells = np.searchsorted(sorted_tags, np.vstack(hex_blocks))
    cells, elem_jac = _orient_cells_positive_3d(nodes, cells, "hex27")
    return _min_nodal_jacobian_3d(nodes, cells, "hex27", elem_jac)


def _generate_and_optimize_3d_mesh(gmsh: Any, *, degree: int) -> None:
    """Generate a 3D mesh, elevate to ``degree``, and optimize curved high-order elements.

    Notes
    -----
    When ``degree == 2`` and Gmsh's ``HighOrder`` (``OptHom``) optimizer runs on
    curved elements outside ``[HighOrderThresholdMin, HighOrderThresholdMax]``,
    node coordinates are not bit-for-bit deterministic across fresh processes
    even with single-threaded Gmsh options (internal patch ordering depends on
    heap allocation order). Persist the mesh once via ``save_msh_path`` /
    ``mesh.save_mesh: true`` and reload via :func:`load_msh` for bit-exact
    reproducibility.
    """
    gmsh.model.mesh.generate(3)
    if degree > 1:
        gmsh.model.mesh.setOrder(int(degree))
        if degree == 2:
            # Gmsh's Bezier HighOrder optimizer hangs on irregular high-valence
            # Hex27 meshes from SubdivisionAlgorithm=2; skip it unless nodal
            # Jacobians are non-positive, and cap iterations if ever invoked.
            subdiv = round(gmsh.option.getNumber("Mesh.SubdivisionAlgorithm"))
            if subdiv != 2:
                gmsh.model.mesh.optimize("HighOrder")
            elif _gmsh_hex27_min_jacobian(gmsh) <= 0.0:
                old_iter = gmsh.option.getNumber("Mesh.HighOrderIterMax")
                try:
                    gmsh.option.setNumber("Mesh.HighOrderIterMax", 20)
                    gmsh.model.mesh.optimize("HighOrder")
                finally:
                    gmsh.option.setNumber("Mesh.HighOrderIterMax", old_iter)


def _prepare_imported_cracks_3d(
    gmsh: Any, cracks: tuple[CrackSpec, ...]
) -> list[tuple[str, int, tuple[int, ...]]]:
    """Resolve embedded 2D crack surface Physical Groups and open 1D perimeter curves in 3D."""
    if not cracks:
        return []
    groups = {gmsh.model.getPhysicalName(d, t): t for d, t in gmsh.model.getPhysicalGroups(2)}
    # Exterior 1D curves lie on 2D surfaces adjacent to only one 3D volume
    surf_counts: dict[int, int] = {}
    for vol in gmsh.model.getEntities(3):
        for _, surf in gmsh.model.getBoundary([vol], oriented=False):
            surf_counts[abs(int(surf))] = surf_counts.get(abs(int(surf)), 0) + 1
    exterior_curves: set[int] = set()
    for surf, count in surf_counts.items():
        if count == 1:
            _, down_curves = gmsh.model.getAdjacencies(2, surf)
            exterior_curves.update(int(abs(c)) for c in down_curves)

    result: list[tuple[str, int, tuple[int, ...]]] = []
    for crack in cracks:
        group = crack.physical_group or crack.name
        tag = groups.get(group)
        if tag is None:
            try:
                tag = int(group)
            except ValueError:
                raise MeshError(
                    f"3D Crack '{crack.name}': unknown 2D surface Physical Group '{group}'"
                ) from None
        surfs = [int(s) for s in gmsh.model.getEntitiesForPhysicalGroup(2, tag)]
        if not surfs:
            raise MeshError(f"3D Crack '{crack.name}' Physical Group '{group}' has no 2D surfaces")
        boundary_curves = gmsh.model.getBoundary(
            [(2, s) for s in surfs], combined=True, oriented=False
        )
        perim = sorted({abs(int(t)) for d, t in boundary_curves if d == 1})
        if crack.open_tips == "none":
            open_curves: tuple[int, ...] = ()
        elif crack.open_tips == "both":
            open_curves = tuple(perim)
        elif crack.open_tips == "auto":
            open_curves = tuple(c for c in perim if c in exterior_curves)
        else:
            raise MeshError(
                f"3D Crack '{crack.name}' does not support open_tips='{crack.open_tips}'; "
                "use 'auto', 'none', or 'both'."
            )
        result.append((crack.name, int(tag), open_curves))
    return result


def _apply_cracks_plugin_3d(
    gmsh: Any,
    crack_surface_tags: list[tuple[str, int, tuple[int, ...]]],
) -> None:
    """Split embedded interior 2D crack surfaces in a 3D mesh with Gmsh ``Plugin(Crack)``."""
    if not crack_surface_tags:
        return
    for name, surf_pg_tag, open_curve_tags in crack_surface_tags:
        # Validate every crack 2D facet is an unsplit interior face shared by exactly 2 3D cells
        face_counts: dict[tuple[int, ...], int] = {}
        types3, _, node_lists3 = gmsh.model.mesh.getElements(3)
        for etype, node_list in zip(types3, node_lists3, strict=True):
            et = int(etype)
            if et not in _GMSH_3D_TYPES:
                raise MeshError(f"3D Crack '{name}': unsupported 3D element type {et}")
            ctype, _, n_loc = _GMSH_3D_TYPES[et]
            local_faces = (
                ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))
                if ctype.startswith("tet")
                else (
                    (0, 3, 2, 1),
                    (4, 5, 6, 7),
                    (0, 1, 5, 4),
                    (3, 7, 6, 2),
                    (0, 4, 7, 3),
                    (1, 2, 6, 5),
                )
            )
            for cell in np.asarray(node_list, dtype=np.int64).reshape(-1, n_loc):
                for lf in local_faces:
                    key = tuple(sorted(int(cell[k]) for k in lf))
                    face_counts[key] = face_counts.get(key, 0) + 1

        n_facets = 0
        for surf in gmsh.model.getEntitiesForPhysicalGroup(2, surf_pg_tag):
            types2, _, node_lists2 = gmsh.model.mesh.getElements(2, int(surf))
            for etype, node_list in zip(types2, node_lists2, strict=True):
                et = int(etype)
                if et not in _GMSH_2D_FACET_TYPES:
                    raise MeshError(f"3D Crack '{name}': unsupported 2D facet type {et}")
                ftype, _, n_fn = _GMSH_2D_FACET_TYPES[et]
                n_v = 3 if ftype.startswith("tri") else 4
                for fac in np.asarray(node_list, dtype=np.int64).reshape(-1, n_fn):
                    key = tuple(sorted(int(fac[k]) for k in range(n_v)))
                    if face_counts.get(key) != 2:
                        raise MeshError(
                            f"3D Crack '{name}' must be an unsplit embedded 2D surface with two "
                            "adjacent 3D cells per facet; exterior or already split cracks cannot "
                            "be split again"
                        )
                    n_facets += 1
        if n_facets == 0:
            raise MeshError(f"3D Crack '{name}' has no 2D mesh facets")

        n_before = len(gmsh.model.mesh.getNodes()[0])
        if open_curve_tags:
            open_pg = gmsh.model.addPhysicalGroup(
                1, list(open_curve_tags), name=f"{name}_open_front"
            )
        else:
            open_pg = 0
        gmsh.plugin.setNumber("Crack", "Dimension", 2)
        gmsh.plugin.setNumber("Crack", "PhysicalGroup", int(surf_pg_tag))
        gmsh.plugin.setNumber("Crack", "OpenBoundaryPhysicalGroup", int(open_pg))
        gmsh.plugin.run("Crack")
        if len(gmsh.model.mesh.getNodes()[0]) <= n_before:
            raise MeshError(f"3D Crack '{name}' produced no split nodes; refine the crack mesh")
    gmsh.model.mesh.renumberNodes()
    gmsh.model.mesh.renumberElements()


def _apply_cracks_plugin(
    gmsh: Any,
    crack_curve_tags: list[tuple[str, int, tuple[int, ...]]],
) -> None:
    """Split embedded interior curves with Gmsh ``Plugin(Crack)`` and renumber contiguously."""
    for name, curve_pg_tag, open_tip_point_tags in crack_curve_tags:
        # A crack must be embedded in an unsplit mesh: each segment must have
        # exactly two adjacent cells. This rejects exterior groups, already
        # split imports, and nonconforming curves instead of silently doing
        # nothing (or splitting an existing slit a second time).
        edge_counts: dict[tuple[int, int], int] = {}
        types, _, node_lists = gmsh.model.mesh.getElements(2)
        for element_type, node_list in zip(types, node_lists, strict=True):
            if int(element_type) not in _GMSH_2D_TYPES:
                raise MeshError(f"Crack '{name}': unsupported 2D element type {element_type}")
            cell_type, _, n_local = _GMSH_2D_TYPES[int(element_type)]
            pairs = (
                ((0, 1), (1, 2), (2, 0))
                if cell_type.startswith("tri")
                else ((0, 1), (1, 2), (2, 3), (3, 0))
            )
            for cell in np.asarray(node_list).reshape(-1, n_local):
                for a, b in pairs:
                    na, nb = int(cell[a]), int(cell[b])
                    key = (na, nb) if na <= nb else (nb, na)
                    edge_counts[key] = edge_counts.get(key, 0) + 1
        n_segments = 0
        for curve in gmsh.model.getEntitiesForPhysicalGroup(1, curve_pg_tag):
            types, _, node_lists = gmsh.model.mesh.getElements(1, int(curve))
            for element_type, node_list in zip(types, node_lists, strict=True):
                if int(element_type) not in _GMSH_1D_TYPES:
                    raise MeshError(f"Crack '{name}': unsupported 1D element type {element_type}")
                n_local = _GMSH_1D_TYPES[int(element_type)][2]
                for edge in np.asarray(node_list).reshape(-1, n_local):
                    e0, e1 = int(edge[0]), int(edge[1])
                    key = (e0, e1) if e0 <= e1 else (e1, e0)
                    if edge_counts.get(key) != 2:
                        raise MeshError(
                            f"Crack '{name}' must be an unsplit embedded curve with two adjacent "
                            "cells per segment; exterior or already split cracks cannot be split again"
                        )
                    n_segments += 1
        if n_segments == 0:
            raise MeshError(f"Crack '{name}' has no mesh segments")
        n_before = len(gmsh.model.mesh.getNodes()[0])
        if open_tip_point_tags:
            tip_pg = gmsh.model.addPhysicalGroup(
                0, list(open_tip_point_tags), name=f"{name}_open_tips"
            )
        else:
            tip_pg = 0
        gmsh.plugin.setNumber("Crack", "Dimension", 1)
        gmsh.plugin.setNumber("Crack", "PhysicalGroup", int(curve_pg_tag))
        gmsh.plugin.setNumber("Crack", "OpenBoundaryPhysicalGroup", int(tip_pg))
        gmsh.plugin.run("Crack")
        if len(gmsh.model.mesh.getNodes()[0]) <= n_before:
            raise MeshError(f"Crack '{name}' produced no split nodes; refine the crack mesh")
    if crack_curve_tags:
        gmsh.model.mesh.renumberNodes()
        gmsh.model.mesh.renumberElements()


def _prepare_imported_cracks(
    gmsh: Any, cracks: tuple[CrackSpec, ...], *, unit_scale: float = 1.0
) -> list[tuple[str, int, tuple[int, ...]]]:
    """Resolve existing embedded curve groups and select genuinely open tips."""
    if not cracks:
        return []
    groups = {gmsh.model.getPhysicalName(d, t): t for d, t in gmsh.model.getPhysicalGroups(1)}
    # Exterior means incident to only one surface, not a shared material seam.
    exterior_points: set[int] = set()
    boundary_counts: dict[int, int] = {}
    for surface in gmsh.model.getEntities(2):
        for _, curve in gmsh.model.getBoundary([surface], oriented=False):
            boundary_counts[curve] = boundary_counts.get(curve, 0) + 1
    for curve, count in boundary_counts.items():
        if count == 1:
            # Use downward adjacencies rather than getBoundary so closed periodic
            # boundary curves (e.g., circular/elliptical holes) still expose their
            # seam vertex instead of cancelling it to an empty boundary.
            _, down_points = gmsh.model.getAdjacencies(1, curve)
            exterior_points.update(int(abs(t)) for t in down_points)
    result = []
    for crack in cracks:
        group = crack.physical_group or crack.name
        tag = groups.get(group)
        if tag is None:
            try:
                tag = int(group)
            except ValueError:
                raise MeshError(
                    f"Crack '{crack.name}': unknown curve Physical Group '{group}'"
                ) from None
        curves = list(gmsh.model.getEntitiesForPhysicalGroup(1, tag))
        # An open curve needs endpoint geometry for automatic/start/end tip
        # selection. Actual unsplit mesh connectivity is checked by the plugin
        # wrapper after meshing, including on imported discrete meshes.
        endpoints = gmsh.model.getBoundary([(1, c) for c in curves], oriented=False)
        tips = sorted({t for d, t in endpoints if d == 0})
        if not tips:
            raise MeshError(f"Crack '{crack.name}' must be an unsplit embedded open curve")
        open_points = []
        if crack.open_tips in ("start", "end") and crack.endpoints is None:
            raise MeshError(
                f"Crack '{crack.name}' needs endpoints for open_tips='{crack.open_tips}'"
            )
        for point in tips:
            xy = np.asarray(gmsh.model.getValue(0, point, []))[:2] * unit_scale
            requested = crack.open_tips == "both" or (
                crack.open_tips == "auto" and point in exterior_points
            )
            if crack.open_tips in ("start", "end"):
                assert crack.endpoints is not None
                endpoint = crack.endpoints[0 if crack.open_tips == "start" else 1]
                requested = bool(np.linalg.norm(xy - endpoint) < 1e-9)
            if requested:
                open_points.append(point)
        if crack.open_tips in ("start", "end") and not open_points:
            raise MeshError(
                f"Crack '{crack.name}': requested open tip does not match a curve endpoint"
            )
        result.append((crack.name, int(tag), tuple(open_points)))
    return result


def _dispatch_apply_cracks_plugin(
    gmsh: Any, crack_defs: list[tuple[str, int, tuple[int, ...]]]
) -> None:
    """Invoke ``_apply_cracks_plugin``, honoring monkeypatches on ``wavesimfem.meshing``."""
    facade = sys.modules.get("wavesimfem.meshing")
    fn = (
        getattr(facade, "_apply_cracks_plugin", _apply_cracks_plugin)
        if facade is not None
        else _apply_cracks_plugin
    )
    fn(gmsh, crack_defs)


def _dispatch_apply_cracks_plugin_3d(
    gmsh: Any, crack_defs: list[tuple[str, int, tuple[int, ...]]]
) -> None:
    """Invoke ``_apply_cracks_plugin_3d``, honoring monkeypatches on ``wavesimfem.meshing``."""
    facade = sys.modules.get("wavesimfem.meshing")
    fn = (
        getattr(facade, "_apply_cracks_plugin_3d", _apply_cracks_plugin_3d)
        if facade is not None
        else _apply_cracks_plugin_3d
    )
    fn(gmsh, crack_defs)
