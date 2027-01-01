"""3D isoparametric reference elements, quadrature, topology, and source helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import roots_jacobi

from wavesimfem._unstructured.elements_2d import eval_reference_basis, reference_quadrature
from wavesimfem._unstructured.types import (
    _BoundaryQuadRule,
    _DimOps,
    _NodalQuadRule,
    _VolumeQuadRule,
)
from wavesimfem.constitutive_3d import isotropic_voigt_3d, lame_voigt_3d, parse_voigt_3d
from wavesimfem.errors import MeshError
from wavesimfem.meshing import UnstructuredMesh

# ---------------------------------------------------------------------------
# Reference 3D Elements & Quadrature Rules (Exact Gmsh 4.15.2 Node Ordering)
# ---------------------------------------------------------------------------
_HEX8_GRID_POS = (
    (-1, -1, -1),
    (1, -1, -1),
    (1, 1, -1),
    (-1, 1, -1),
    (-1, -1, 1),
    (1, -1, 1),
    (1, 1, 1),
    (-1, 1, 1),
)
_HEX27_GRID_POS = (
    (-1, -1, -1),
    (1, -1, -1),
    (1, 1, -1),
    (-1, 1, -1),
    (-1, -1, 1),
    (1, -1, 1),
    (1, 1, 1),
    (-1, 1, 1),
    (0, -1, -1),
    (-1, 0, -1),
    (-1, -1, 0),
    (1, 0, -1),
    (1, -1, 0),
    (0, 1, -1),
    (1, 1, 0),
    (-1, 1, 0),
    (0, -1, 1),
    (-1, 0, 1),
    (1, 0, 1),
    (0, 1, 1),
    (0, 0, -1),
    (0, -1, 0),
    (-1, 0, 0),
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
    (0, 0, 0),
)
_HEX27_GLL_W1D = {-1: 1.0 / 3.0, 0: 4.0 / 3.0, 1: 1.0 / 3.0}

# Gmsh tet10 local edge endpoints: 4=(0,1), 5=(1,2), 6=(2,0), 7=(0,3), 8=(2,3), 9=(1,3)
_TET10_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (2, 3), (1, 3))

# Canonical tet faces ordered so face k is opposite vertex k (with outward orientation):
# Each entry gives (v0, v1, v2, e01, e12, e20) in Gmsh tet10 local node indices.
_TET10_FACES_OPP = (
    (1, 2, 3, 5, 8, 9),  # opp v0 -> face centroid local node 10
    (0, 3, 2, 7, 8, 6),  # opp v1 -> face centroid local node 11
    (0, 1, 3, 4, 9, 7),  # opp v2 -> face centroid local node 12
    (0, 2, 1, 6, 5, 4),  # opp v3 -> face centroid local node 13
)

# Canonical hex faces in Gmsh quad4 / quad9 local order (outward oriented):
_HEX8_FACES = (
    (0, 3, 2, 1),  # -z
    (4, 5, 6, 7),  # +z
    (0, 1, 5, 4),  # -y
    (3, 7, 6, 2),  # +y
    (0, 4, 7, 3),  # -x
    (1, 2, 6, 5),  # +x
)
_HEX27_FACES = (
    (0, 3, 2, 1, 9, 13, 11, 8, 20),  # -z
    (4, 5, 6, 7, 16, 18, 19, 17, 25),  # +z
    (0, 1, 5, 4, 8, 12, 16, 10, 21),  # -y
    (3, 7, 6, 2, 15, 19, 14, 13, 24),  # +y
    (0, 4, 7, 3, 10, 17, 15, 9, 22),  # -x
    (1, 2, 6, 5, 11, 14, 18, 12, 23),  # +x
)


def conical_gauss_jacobi_tet(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly positive ``n^3``-point Conical Gauss-Jacobi quadrature on the unit tetrahedron.

    Exact for all 3D polynomials of total degree ``<= 2*n - 1`` with strictly
    positive weights summing to ``1/6``:
      * ``n = 3`` (27 pts): exact through ``P_5`` (``tet4``, ``tet10``)
      * ``n = 4`` (64 pts): exact through ``P_7`` (``tet15`` stiffness ``K_e``)
      * ``n = 5`` (125 pts): exact through ``P_9`` (``tet15`` mass/damping ``M_e/D_e``, exact on ``b_c^2``)
    """
    r_a, w_a = roots_jacobi(n, 2, 0)
    r_b, w_b = roots_jacobi(n, 1, 0)
    r_c, w_c = leggauss(n)
    a = 0.5 * (1.0 + r_a)
    b = 0.5 * (1.0 + r_b)
    c = 0.5 * (1.0 + r_c)
    wa = w_a / 8.0
    wb = w_b / 4.0
    wc = w_c / 2.0
    aa, bb, cc = np.meshgrid(a, b, c, indexing="ij")
    xi = aa.ravel()
    eta = ((1.0 - aa) * bb).ravel()
    zeta = ((1.0 - aa) * (1.0 - bb) * cc).ravel()
    w = (wa[:, None, None] * wb[None, :, None] * wc[None, None, :]).ravel()
    return xi, eta, zeta, w


def eval_reference_basis_3d(
    cell_type: str,
    xi: np.ndarray,
    eta: np.ndarray,
    zeta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 3D reference basis ``(N, dN_dxi, dN_deta, dN_dzeta)`` at ``(xi, eta, zeta)``.

    Returns arrays of shape ``(*xi.shape, n_loc)`` matching exact Gmsh 4.15.2
    local node ordering for ``tet4``, ``tet10``, ``tet15``, ``hex8``, and ``hex27``.
    """
    xi = np.asarray(xi, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)
    zeta = np.asarray(zeta, dtype=np.float64)
    zeros = np.zeros_like(xi)
    ones = np.ones_like(xi)

    if cell_type == "tet4":
        l0 = 1.0 - xi - eta - zeta
        N = np.stack([l0, xi, eta, zeta], axis=-1)
        dN_xi = np.stack([-ones, ones, zeros, zeros], axis=-1)
        dN_eta = np.stack([-ones, zeros, ones, zeros], axis=-1)
        dN_zeta = np.stack([-ones, zeros, zeros, ones], axis=-1)
        return N, dN_xi, dN_eta, dN_zeta

    if cell_type == "tet10":
        l0 = 1.0 - xi - eta - zeta
        l1, l2, l3 = xi, eta, zeta
        N = np.stack(
            [
                l0 * (2.0 * l0 - 1.0),
                l1 * (2.0 * l1 - 1.0),
                l2 * (2.0 * l2 - 1.0),
                l3 * (2.0 * l3 - 1.0),
                4.0 * l0 * l1,
                4.0 * l1 * l2,
                4.0 * l2 * l0,
                4.0 * l0 * l3,
                4.0 * l2 * l3,
                4.0 * l1 * l3,
            ],
            axis=-1,
        )
        dN_xi = np.stack(
            [
                1.0 - 4.0 * l0,
                4.0 * l1 - 1.0,
                zeros,
                zeros,
                4.0 * (l0 - l1),
                4.0 * l2,
                -4.0 * l2,
                -4.0 * l3,
                zeros,
                4.0 * l3,
            ],
            axis=-1,
        )
        dN_eta = np.stack(
            [
                1.0 - 4.0 * l0,
                zeros,
                4.0 * l2 - 1.0,
                zeros,
                -4.0 * l1,
                4.0 * l1,
                4.0 * (l0 - l2),
                -4.0 * l3,
                4.0 * l3,
                zeros,
            ],
            axis=-1,
        )
        dN_zeta = np.stack(
            [
                1.0 - 4.0 * l0,
                zeros,
                zeros,
                4.0 * l3 - 1.0,
                -4.0 * l1,
                zeros,
                -4.0 * l2,
                4.0 * (l0 - l3),
                4.0 * l2,
                4.0 * l1,
            ],
            axis=-1,
        )
        return N, dN_xi, dN_eta, dN_zeta

    if cell_type == "tet15":
        l0 = 1.0 - xi - eta - zeta
        l1, l2, l3 = xi, eta, zeta
        lams = (l0, l1, l2, l3)
        dl_xi = (-ones, ones, zeros, zeros)
        dl_eta = (-ones, zeros, ones, zeros)
        dl_zeta = (-ones, zeros, zeros, ones)

        # Quartic cell bubble b_c = 256 * l0 * l1 * l2 * l3
        bc = 256.0 * l0 * l1 * l2 * l3
        dbc_xi = 256.0 * l2 * l3 * (l0 - l1)
        dbc_eta = 256.0 * l1 * l3 * (l0 - l2)
        dbc_zeta = 256.0 * l1 * l2 * (l0 - l3)

        # Face bubbles b_{f_k} = 27 * prod_{j!=k} l_j - (27/64) * b_c (node 10+k opp vertex k)
        c_bc = 27.0 / 64.0
        bf = []
        dbf_xi = []
        dbf_eta = []
        dbf_zeta = []
        for k in range(4):
            a, b, c = (j for j in range(4) if j != k)
            la, lb, lc = lams[a], lams[b], lams[c]
            bf.append(27.0 * la * lb * lc - c_bc * bc)
            dbf_xi.append(
                27.0 * (dl_xi[a] * lb * lc + la * dl_xi[b] * lc + la * lb * dl_xi[c])
                - c_bc * dbc_xi
            )
            dbf_eta.append(
                27.0 * (dl_eta[a] * lb * lc + la * dl_eta[b] * lc + la * lb * dl_eta[c])
                - c_bc * dbc_eta
            )
            dbf_zeta.append(
                27.0 * (dl_zeta[a] * lb * lc + la * dl_zeta[b] * lc + la * lb * dl_zeta[c])
                - c_bc * dbc_zeta
            )

        n_list = []
        dx_list = []
        dy_list = []
        dz_list = []
        c_v = 1.0 / 9.0
        c_vc = 0.125
        for i in range(4):
            li = lams[i]
            f_sum = sum(bf[k] for k in range(4) if k != i)
            dfx = sum(dbf_xi[k] for k in range(4) if k != i)
            dfy = sum(dbf_eta[k] for k in range(4) if k != i)
            dfz = sum(dbf_zeta[k] for k in range(4) if k != i)
            n_list.append(li * (2.0 * li - 1.0) + c_v * f_sum + c_vc * bc)
            dx_list.append((4.0 * li - 1.0) * dl_xi[i] + c_v * dfx + c_vc * dbc_xi)
            dy_list.append((4.0 * li - 1.0) * dl_eta[i] + c_v * dfy + c_vc * dbc_eta)
            dz_list.append((4.0 * li - 1.0) * dl_zeta[i] + c_v * dfz + c_vc * dbc_zeta)

        c_e = 4.0 / 9.0
        c_ec = 0.25
        for a, b in _TET10_EDGES:
            la, lb = lams[a], lams[b]
            f_sum = sum(bf[k] for k in range(4) if k != a and k != b)
            dfx = sum(dbf_xi[k] for k in range(4) if k != a and k != b)
            dfy = sum(dbf_eta[k] for k in range(4) if k != a and k != b)
            dfz = sum(dbf_zeta[k] for k in range(4) if k != a and k != b)
            n_list.append(4.0 * la * lb - c_e * f_sum - c_ec * bc)
            dx_list.append(4.0 * (dl_xi[a] * lb + la * dl_xi[b]) - c_e * dfx - c_ec * dbc_xi)
            dy_list.append(4.0 * (dl_eta[a] * lb + la * dl_eta[b]) - c_e * dfy - c_ec * dbc_eta)
            dz_list.append(4.0 * (dl_zeta[a] * lb + la * dl_zeta[b]) - c_e * dfz - c_ec * dbc_zeta)

        n_list.extend(bf)
        dx_list.extend(dbf_xi)
        dy_list.extend(dbf_eta)
        dz_list.extend(dbf_zeta)

        n_list.append(bc)
        dx_list.append(dbc_xi)
        dy_list.append(dbc_eta)
        dz_list.append(dbc_zeta)

        return (
            np.stack(n_list, axis=-1),
            np.stack(dx_list, axis=-1),
            np.stack(dy_list, axis=-1),
            np.stack(dz_list, axis=-1),
        )

    if cell_type == "hex8":
        lx = {-1: 0.5 * (1.0 - xi), 1: 0.5 * (1.0 + xi)}
        dlx = {-1: -0.5 * ones, 1: 0.5 * ones}
        ly = {-1: 0.5 * (1.0 - eta), 1: 0.5 * (1.0 + eta)}
        dly = {-1: -0.5 * ones, 1: 0.5 * ones}
        lz = {-1: 0.5 * (1.0 - zeta), 1: 0.5 * (1.0 + zeta)}
        dlz = {-1: -0.5 * ones, 1: 0.5 * ones}
        N = np.stack([lx[i] * ly[j] * lz[k] for i, j, k in _HEX8_GRID_POS], axis=-1)
        dN_xi = np.stack([dlx[i] * ly[j] * lz[k] for i, j, k in _HEX8_GRID_POS], axis=-1)
        dN_eta = np.stack([lx[i] * dly[j] * lz[k] for i, j, k in _HEX8_GRID_POS], axis=-1)
        dN_zeta = np.stack([lx[i] * ly[j] * dlz[k] for i, j, k in _HEX8_GRID_POS], axis=-1)
        return N, dN_xi, dN_eta, dN_zeta

    if cell_type == "hex27":
        lx = {-1: 0.5 * xi * (xi - 1.0), 0: 1.0 - xi * xi, 1: 0.5 * xi * (xi + 1.0)}
        dlx = {-1: xi - 0.5, 0: -2.0 * xi, 1: xi + 0.5}
        ly = {-1: 0.5 * eta * (eta - 1.0), 0: 1.0 - eta * eta, 1: 0.5 * eta * (eta + 1.0)}
        dly = {-1: eta - 0.5, 0: -2.0 * eta, 1: eta + 0.5}
        lz = {-1: 0.5 * zeta * (zeta - 1.0), 0: 1.0 - zeta * zeta, 1: 0.5 * zeta * (zeta + 1.0)}
        dlz = {-1: zeta - 0.5, 0: -2.0 * zeta, 1: zeta + 0.5}
        N = np.stack([lx[i] * ly[j] * lz[k] for i, j, k in _HEX27_GRID_POS], axis=-1)
        dN_xi = np.stack([dlx[i] * ly[j] * lz[k] for i, j, k in _HEX27_GRID_POS], axis=-1)
        dN_eta = np.stack([lx[i] * dly[j] * lz[k] for i, j, k in _HEX27_GRID_POS], axis=-1)
        dN_zeta = np.stack([lx[i] * ly[j] * dlz[k] for i, j, k in _HEX27_GRID_POS], axis=-1)
        return N, dN_xi, dN_eta, dN_zeta

    raise MeshError(f"Unsupported 3D cell_type {cell_type!r}")


def reference_quadrature_3d(
    cell_type: str, *, for_mass: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return strictly positive 3D quadrature ``(xi, eta, zeta, weights)`` for ``cell_type``."""
    if cell_type in ("tet4", "tet10"):
        return conical_gauss_jacobi_tet(3)
    if cell_type == "tet15":
        return conical_gauss_jacobi_tet(5 if for_mass else 4)
    if cell_type == "hex8":
        p1, w1 = leggauss(3)
        xi, eta, zeta = np.meshgrid(p1, p1, p1, indexing="ij")
        w = (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).ravel()
        return xi.ravel(), eta.ravel(), zeta.ravel(), w
    if cell_type == "hex27":
        p1, w1 = leggauss(4)
        xi, eta, zeta = np.meshgrid(p1, p1, p1, indexing="ij")
        w = (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).ravel()
        return xi.ravel(), eta.ravel(), zeta.ravel(), w
    raise MeshError(f"Unsupported 3D cell_type {cell_type!r}")


def _hex_gll_nodes_weights_3d(
    cell_type: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return 3D GLL nodal quadrature ``(xi, eta, zeta, w)`` aligned with local hex nodes."""
    if cell_type == "hex8":
        pts = np.asarray(_HEX8_GRID_POS, dtype=np.float64)
        return pts[:, 0], pts[:, 1], pts[:, 2], np.ones(8, dtype=np.float64)
    if cell_type == "hex27":
        pts = np.asarray(_HEX27_GRID_POS, dtype=np.float64)
        w = np.array(
            [
                _HEX27_GLL_W1D[i] * _HEX27_GLL_W1D[j] * _HEX27_GLL_W1D[k]
                for i, j, k in _HEX27_GRID_POS
            ],
            dtype=np.float64,
        )
        return pts[:, 0], pts[:, 1], pts[:, 2], w
    raise MeshError(f"3D GLL nodal quadrature only applies to hex elements, got {cell_type!r}")


def _tet15_cjt_nodes_weights() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return P3-exact CJT nodal quadrature ``(xi, eta, zeta, w)`` aligned with ``tet15`` nodes."""
    t = 1.0 / 3.0
    q = 0.25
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
            [t, t, t],
            [0.0, t, t],
            [t, 0.0, t],
            [t, t, 0.0],
            [q, q, q],
        ],
        dtype=np.float64,
    )
    w = (
        np.array(
            [
                17.0,
                17.0,
                17.0,
                17.0,
                32.0,
                32.0,
                32.0,
                32.0,
                32.0,
                32.0,
                81.0,
                81.0,
                81.0,
                81.0,
                256.0,
            ],
            dtype=np.float64,
        )
        / 5040.0
    )
    return pts[:, 0], pts[:, 1], pts[:, 2], w


def _element_jacobians_3d(
    coords_e: np.ndarray,
    dN_xi: np.ndarray,
    dN_eta: np.ndarray,
    dN_zeta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(detJ, invJ_T)`` where ``detJ`` has shape ``(E, Q)`` and ``invJ_T`` ``(E, Q, 3, 3)``."""
    j00 = np.einsum("qa,ea->eq", dN_xi, coords_e[:, :, 0])
    j01 = np.einsum("qa,ea->eq", dN_eta, coords_e[:, :, 0])
    j02 = np.einsum("qa,ea->eq", dN_zeta, coords_e[:, :, 0])
    j10 = np.einsum("qa,ea->eq", dN_xi, coords_e[:, :, 1])
    j11 = np.einsum("qa,ea->eq", dN_eta, coords_e[:, :, 1])
    j12 = np.einsum("qa,ea->eq", dN_zeta, coords_e[:, :, 1])
    j20 = np.einsum("qa,ea->eq", dN_xi, coords_e[:, :, 2])
    j21 = np.einsum("qa,ea->eq", dN_eta, coords_e[:, :, 2])
    j22 = np.einsum("qa,ea->eq", dN_zeta, coords_e[:, :, 2])

    c00 = j11 * j22 - j12 * j21
    c01 = j12 * j20 - j10 * j22
    c02 = j10 * j21 - j11 * j20
    detJ = j00 * c00 + j01 * c01 + j02 * c02
    if np.any(~np.isfinite(detJ) | (detJ <= 0.0)):
        raise MeshError(
            f"Non-positive or non-finite 3D isoparametric Jacobian determinant detected "
            f"(min={float(np.min(detJ)):g}). Check 3D mesh quality or curvature."
        )
    inv_det = 1.0 / detJ

    c10 = j02 * j21 - j01 * j22
    c11 = j00 * j22 - j02 * j20
    c12 = j01 * j20 - j00 * j21
    c20 = j01 * j12 - j02 * j11
    c21 = j02 * j10 - j00 * j12
    c22 = j00 * j11 - j01 * j10

    inv_jt = np.empty((*detJ.shape, 3, 3), dtype=np.float64)
    inv_jt[:, :, 0, 0] = c00 * inv_det
    inv_jt[:, :, 0, 1] = c01 * inv_det
    inv_jt[:, :, 0, 2] = c02 * inv_det
    inv_jt[:, :, 1, 0] = c10 * inv_det
    inv_jt[:, :, 1, 1] = c11 * inv_det
    inv_jt[:, :, 1, 2] = c12 * inv_det
    inv_jt[:, :, 2, 0] = c20 * inv_det
    inv_jt[:, :, 2, 1] = c21 * inv_det
    inv_jt[:, :, 2, 2] = c22 * inv_det
    return detJ, inv_jt


def _phys_grads_3d(
    dN_xi: np.ndarray,
    dN_eta: np.ndarray,
    dN_zeta: np.ndarray,
    inv_jt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(dN_dx, dN_dy, dN_dz)`` each of shape ``(E, Q, n_loc)``."""
    dN_dx = (
        inv_jt[:, :, 0, 0, None] * dN_xi[None, :, :]
        + inv_jt[:, :, 0, 1, None] * dN_eta[None, :, :]
        + inv_jt[:, :, 0, 2, None] * dN_zeta[None, :, :]
    )
    dN_dy = (
        inv_jt[:, :, 1, 0, None] * dN_xi[None, :, :]
        + inv_jt[:, :, 1, 1, None] * dN_eta[None, :, :]
        + inv_jt[:, :, 1, 2, None] * dN_zeta[None, :, :]
    )
    dN_dz = (
        inv_jt[:, :, 2, 0, None] * dN_xi[None, :, :]
        + inv_jt[:, :, 2, 1, None] * dN_eta[None, :, :]
        + inv_jt[:, :, 2, 2, None] * dN_zeta[None, :, :]
    )
    return dN_dx, dN_dy, dN_dz


def _rows_to_void_view(arr: np.ndarray) -> np.ndarray:
    """View a contiguous 2D int64 array ``(M, k)`` as 1D fixed-width byte records for sorting/search."""
    c = np.ascontiguousarray(arr, dtype=np.int64)
    return c.view(np.dtype((np.void, c.dtype.itemsize * c.shape[1]))).ravel()


def enrich_tet10_to_tet15(mesh: UnstructuredMesh) -> UnstructuredMesh:
    """Enrich a curved ``tet10`` mesh into ``tet15`` by adding shared face and cell centroids.

    Places each face centroid at ``x_f = -1/9*(v0+v1+v2) + 4/9*(e01+e12+e20)``
    (exact curved P2 midpoint invariance) and each cell centroid at
    ``x_c = -1/8*sum(v) + 1/4*sum(e)``, upgrades ``tri6`` facets in
    ``mesh.facets`` to ``tri7`` using the exact same shared face centroid node
    IDs, and validates positive isoparametric Jacobians at all 15 nodes.
    """
    if mesh.cell_type != "tet10":
        raise MeshError(f"enrich_tet10_to_tet15 expects cell_type='tet10', got {mesh.cell_type!r}")

    E = mesh.n_cells
    n_old = mesh.n_nodes
    cells10 = mesh.cells
    nodes = mesh.nodes

    f_idx_arr = np.asarray(_TET10_FACES_OPP, dtype=np.int64)
    all_faces = cells10[:, f_idx_arr].reshape(4 * E, 6)
    face_v_sorted = np.sort(all_faces, axis=1)
    v_view = _rows_to_void_view(face_v_sorted)
    uniq_view, first_idx, inv_face = np.unique(v_view, return_index=True, return_inverse=True)
    n_faces = len(uniq_view)

    uf = all_faces[first_idx]
    f_xyz = (-1.0 / 9.0) * (nodes[uf[:, 0]] + nodes[uf[:, 1]] + nodes[uf[:, 2]]) + (4.0 / 9.0) * (
        nodes[uf[:, 3]] + nodes[uf[:, 4]] + nodes[uf[:, 5]]
    )

    c_xyz_all = nodes[cells10]
    c_xyz = (-0.125) * np.sum(c_xyz_all[:, :4, :], axis=1) + 0.25 * np.sum(
        c_xyz_all[:, 4:10, :], axis=1
    )

    face_node_ids = (n_old + inv_face).reshape(E, 4).astype(np.int64)
    cell_node_ids = np.arange(n_old + n_faces, n_old + n_faces + E, dtype=np.int64)

    nodes_15 = np.ascontiguousarray(np.vstack([nodes, f_xyz, c_xyz]), dtype=np.float64)
    cells_15 = np.ascontiguousarray(
        np.column_stack([cells10, face_node_ids, cell_node_ids]), dtype=np.int64
    )

    facets_15 = mesh.facets
    facet_type_15 = mesh.facet_type
    if len(mesh.facets) > 0 and mesh.facets.shape[1] == 6:
        fv_sorted = np.sort(mesh.facets, axis=1)
        fv_view = _rows_to_void_view(fv_sorted)
        pos = np.searchsorted(uniq_view, fv_view)
        in_range = pos < n_faces
        matched = in_range & (uniq_view[np.minimum(pos, max(0, n_faces - 1))] == fv_view)
        if not np.all(matched):
            extra_idx = np.flatnonzero(~matched)
            ef = mesh.facets[extra_idx]
            ef_xyz = (-1.0 / 9.0) * (nodes[ef[:, 0]] + nodes[ef[:, 1]] + nodes[ef[:, 2]]) + (
                4.0 / 9.0
            ) * (nodes[ef[:, 3]] + nodes[ef[:, 4]] + nodes[ef[:, 5]])
            fc_ids = np.empty(len(mesh.facets), dtype=np.int64)
            fc_ids[matched] = n_old + pos[matched]
            fc_ids[extra_idx] = len(nodes_15) + np.arange(len(extra_idx), dtype=np.int64)
            nodes_15 = np.ascontiguousarray(np.vstack([nodes_15, ef_xyz]), dtype=np.float64)
        else:
            fc_ids = (n_old + pos).astype(np.int64)
        facets_15 = np.ascontiguousarray(np.column_stack([mesh.facets, fc_ids]), dtype=np.int64)
        facet_type_15 = "tri7"

    xi_n, eta_n, zeta_n, _ = _tet15_cjt_nodes_weights()
    _, dxi_n, deta_n, dzeta_n = eval_reference_basis_3d("tet15", xi_n, eta_n, zeta_n)
    min_j = float("inf")
    for start in range(0, E, 2048):
        det_j, _ = _element_jacobians_3d(
            nodes_15[cells_15[start : start + 2048]], dxi_n, deta_n, dzeta_n
        )
        min_j = min(min_j, float(np.min(det_j)))

    bbox = (
        float(np.min(nodes_15[:, 0])),
        float(np.max(nodes_15[:, 0])),
        float(np.min(nodes_15[:, 1])),
        float(np.max(nodes_15[:, 1])),
        float(np.min(nodes_15[:, 2])),
        float(np.max(nodes_15[:, 2])),
    )
    quality_15 = replace(
        mesh.quality,
        cell_type="tet15",
        n_nodes=len(nodes_15),
        min_jacobian=min_j,
        bbox=bbox,
    )
    return replace(
        mesh,
        nodes=nodes_15,
        cell_type="tet15",
        cells=cells_15,
        facets=facets_15,
        facet_type=facet_type_15,
        quality=quality_15,
    )


# ---------------------------------------------------------------------------
# Topological Curved 2D Face Discovery & Normal Computation in 3D
# ---------------------------------------------------------------------------
def _cell_local_faces_3d(cell_type: str) -> tuple[tuple[int, ...], ...]:
    """Return local node index tuples for each 2D face of a 3D cell in Gmsh 2D facet order."""
    if cell_type == "tet4":
        return tuple(f[:3] for f in _TET10_FACES_OPP)
    if cell_type == "tet10":
        return _TET10_FACES_OPP
    if cell_type == "tet15":
        return tuple((*f, 10 + k) for k, f in enumerate(_TET10_FACES_OPP))
    if cell_type == "hex8":
        return _HEX8_FACES
    if cell_type == "hex27":
        return _HEX27_FACES
    raise MeshError(f"Unsupported 3D cell_type {cell_type!r}")


def _facet_cell_type_for_3d(cell_type: str) -> tuple[str, int, int]:
    """Return ``(facet_type, n_corners, n_face_nodes)`` for a 3D volume ``cell_type``."""
    return {
        "tet4": ("tri3", 3, 3),
        "tet10": ("tri6", 3, 6),
        "tet15": ("tri7", 3, 7),
        "hex8": ("quad4", 4, 4),
        "hex27": ("quad9", 4, 9),
    }[cell_type]


def _build_cell_face_index_3d(
    mesh: UnstructuredMesh, cell_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a sorted face table ``(keys_view, cell_ids, face_nodes)`` for ``cell_indices``."""
    _, _, n_fn = _facet_cell_type_for_3d(mesh.cell_type)
    if len(cell_indices) == 0:
        empty_keys = _rows_to_void_view(np.zeros((0, n_fn), dtype=np.int64))
        return (
            empty_keys,
            np.empty(0, dtype=np.int64),
            np.empty((0, n_fn), dtype=np.int64),
        )
    local_faces = np.asarray(_cell_local_faces_3d(mesh.cell_type), dtype=np.int64)
    n_lf = len(local_faces)
    sub = mesh.cells[cell_indices]
    fnodes = sub[:, local_faces].reshape(-1, n_fn)
    cids = np.repeat(np.asarray(cell_indices, dtype=np.int64), n_lf)
    keys = _rows_to_void_view(np.sort(fnodes, axis=1))
    order = np.argsort(keys, kind="mergesort")
    return keys[order], cids[order], fnodes[order]


def _discover_fluid_solid_facets_3d(
    mesh: UnstructuredMesh,
    is_solid_cell: np.ndarray,
    is_fluid_cell: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Find every 2D interior face shared by one solid cell and one fluid cell."""
    facet_type, _, n_fn = _facet_cell_type_for_3d(mesh.cell_type)
    n_corners = 3 if facet_type.startswith("tri") else 4
    s_keys, s_cids, s_fnodes = _build_cell_face_index_3d(mesh, np.flatnonzero(is_solid_cell))
    f_keys, _, f_fnodes = _build_cell_face_index_3d(mesh, np.flatnonzero(is_fluid_cell))
    if len(s_keys) == 0 or len(f_keys) == 0:
        return np.zeros((0, n_fn), dtype=np.int64), np.zeros(0, dtype=np.int64)
    pos = np.searchsorted(s_keys, f_keys)
    valid = (pos < len(s_keys)) & (s_keys[np.minimum(pos, len(s_keys) - 1)] == f_keys)
    if n_fn > n_corners and not np.all(valid):
        # Detect P2 nonconforming FSI faces that share corner vertices but differ on mid-nodes.
        s_ckeys = _rows_to_void_view(np.sort(s_fnodes[:, :n_corners], axis=1))
        s_ckeys_sorted = np.sort(s_ckeys)
        unmatched_f = f_fnodes[~valid]
        f_ckeys = _rows_to_void_view(np.sort(unmatched_f[:, :n_corners], axis=1))
        cpos = np.searchsorted(s_ckeys_sorted, f_ckeys)
        chits = (cpos < len(s_ckeys_sorted)) & (
            s_ckeys_sorted[np.minimum(cpos, len(s_ckeys_sorted) - 1)] == f_ckeys
        )
        if np.any(chits):
            raise MeshError(
                "Nonconforming 3D fluid-solid interface: mismatched mid-edge/mid-face nodes"
            )
    if not np.any(valid):
        return np.zeros((0, n_fn), dtype=np.int64), np.zeros(0, dtype=np.int64)
    hits = pos[valid]
    return (
        np.ascontiguousarray(s_fnodes[hits], dtype=np.int64),
        np.ascontiguousarray(s_cids[hits], dtype=np.int64),
    )


def _facet_adjacent_cells_3d(
    mesh: UnstructuredMesh,
    facets: np.ndarray,
    allowed_cells: np.ndarray,
) -> np.ndarray:
    """Map each 2D facet in ``facets`` to its adjacent 3D cell index within ``allowed_cells``."""
    if len(facets) == 0:
        return np.empty(0, dtype=np.int64)
    _, n_corners, n_fn = _facet_cell_type_for_3d(mesh.cell_type)
    if facets.shape[1] != n_fn:
        raise MeshError(f"Expected {n_fn} nodes per 3D facet, got {facets.shape[1]}")
    keys, cids, fnodes = _build_cell_face_index_3d(mesh, allowed_cells)
    if len(keys) == 0:
        return np.full(len(facets), -1, dtype=np.int64)
    fkeys = _rows_to_void_view(np.sort(facets, axis=1))
    pos = np.searchsorted(keys, fkeys)
    found = (pos < len(keys)) & (keys[np.minimum(pos, len(keys) - 1)] == fkeys)
    if n_fn > n_corners and not np.all(found):
        ckeys = np.sort(_rows_to_void_view(np.sort(fnodes[:, :n_corners], axis=1)))
        unmatched = facets[~found]
        f_ckeys = _rows_to_void_view(np.sort(unmatched[:, :n_corners], axis=1))
        cpos = np.searchsorted(ckeys, f_ckeys)
        chits = (cpos < len(ckeys)) & (ckeys[np.minimum(cpos, len(ckeys) - 1)] == f_ckeys)
        if np.any(chits):
            raise MeshError("Nonconforming 3D boundary facet: mismatched mid-edge/mid-face nodes")
    out = np.full(len(facets), -1, dtype=np.int64)
    out[found] = cids[pos[found]]
    return out


def _facet_surface_metrics(
    coords_f: np.ndarray,
    dN_xi: np.ndarray,
    dN_eta: np.ndarray,
    outward_ref: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(dA, n_vec)`` of shapes ``(F, Q)`` and ``(F, Q, 3)`` for curved 2D facets in 3D."""
    t_xi = np.einsum("qa,ead->eqd", dN_xi, coords_f)
    t_eta = np.einsum("qa,ead->eqd", dN_eta, coords_f)
    cross = np.cross(t_xi, t_eta)
    dA = np.linalg.norm(cross, axis=2)
    if np.any(~np.isfinite(dA) | (dA <= 0.0)):
        raise MeshError("Degenerate 2D boundary/interface facet encountered in 3D mesh")
    n_vec = cross / dA[:, :, None]
    if outward_ref is not None:
        n_v = 3 if coords_f.shape[1] in (3, 6, 7) else 4
        face_mids = np.mean(coords_f[:, :n_v, :], axis=1)
        mean_n = np.mean(n_vec, axis=1)
        flip = np.sum((face_mids - outward_ref) * mean_n, axis=1) < 0.0
        n_vec[flip] *= -1.0
    return dA, n_vec


# ---------------------------------------------------------------------------
# Constitutive 6x6, Source Resolution & Point Inversion in 3D
# ---------------------------------------------------------------------------
def _region_elastic_6x6(reg: Mapping[str, Any]) -> np.ndarray:
    if "C_mat" in reg and np.shape(reg["C_mat"]) == (6, 6):
        return np.asarray(reg["C_mat"], dtype=np.float64)
    if "C" in reg and reg["C"] is not None:
        return parse_voigt_3d(reg["C"], name="C")
    if "lmbda" in reg and "mu" in reg:
        return lame_voigt_3d(float(reg["lmbda"]), float(reg["mu"]))
    return isotropic_voigt_3d(float(reg["E"]), float(reg["nu"]))


def _region_visco_6x6(reg: Mapping[str, Any]) -> np.ndarray | None:
    if "Cv_mat" in reg and reg["Cv_mat"] is not None and np.shape(reg["Cv_mat"]) == (6, 6):
        return np.asarray(reg["Cv_mat"], dtype=np.float64)
    if "Cv" in reg and reg["Cv"] is not None:
        return parse_voigt_3d(reg["Cv"], name="Cv")
    return None


def _source_boundary_group_3d(cfg: Mapping[str, Any]) -> str:
    group = cfg.get("source_physical_group") or cfg.get("source_boundary")
    return "top" if not group or str(group).strip().lower() == "auto" else str(group)


def _resolve_unstructured_source_3d(
    cfg: Mapping[str, Any], mesh: UnstructuredMesh, boundary: np.ndarray | None = None
) -> dict[str, Any]:
    """Resolve one 3D source location and boundary surface for elimination and assembly."""
    resolved = dict(cfg)
    kind = str(cfg.get("source_kind", "traction")).strip().lower()
    boundary_source = kind in ("traction", "acoustic_pressure", "acoustic_normal_acceleration")
    if boundary_source:
        group = _source_boundary_group_3d(cfg)
        resolved["source_physical_group"] = group
        if boundary is None:
            boundary = mesh.facets[mesh.facet_indices(group)]
        if len(boundary) == 0:
            raise MeshError(f"Source Physical Group '{group}' has no 2D facets")

    center = cfg.get("source_center")
    if center is not None:
        center = np.asarray(center, dtype=np.float64)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("excitation.source_center must be a finite [x, y, z] triple in 3D")
    elif (
        cfg.get("source_x") is not None
        and cfg.get("source_y") is not None
        and cfg.get("source_z") is not None
    ):
        center = np.array(
            [float(cfg["source_x"]), float(cfg["source_y"]), float(cfg["source_z"])],
            dtype=np.float64,
        )
    elif boundary is not None:
        pts = mesh.nodes[np.unique(boundary)]
        target = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
        for axis, key in enumerate(("source_x", "source_y", "source_z")):
            if cfg.get(key) is not None:
                target[axis] = float(cfg[key])
        dists = np.sum((pts - target[None, :]) ** 2, axis=1)
        center = pts[int(np.argmin(dists))].copy()
    elif str(cfg.get("spatial_profile", "gaussian")).strip().lower() == "uniform":
        center = np.zeros(3, dtype=np.float64)
    else:
        raise ValueError(
            f"3D source_kind='{kind}' requires excitation.source_center "
            "(or source_x, source_y, and source_z)"
        )
    if not np.isfinite(center).all():
        raise ValueError("3D source coordinates must be finite")
    resolved["source_kind"] = kind
    resolved["source_center"] = [float(v) for v in center]
    resolved["source_x"], resolved["source_y"], resolved["source_z"] = resolved["source_center"]
    return resolved


def _invert_point_in_cell_3d(
    cell_type: str,
    coords_e: np.ndarray,
    target_xyz: np.ndarray,
    *,
    tol: float = 1e-11,
    inside_tol: float = 1e-6,
    max_iter: int = 20,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Invert ``x_e(xi, eta, zeta) = target_xyz`` via 3x3 Newton iteration."""
    is_tet = cell_type.startswith("tet")
    xi = 0.25 if is_tet else 0.0
    eta = 0.25 if is_tet else 0.0
    zeta = 0.25 if is_tet else 0.0

    for _ in range(max_iter):
        N, dxi, deta, dzeta = eval_reference_basis_3d(
            cell_type, np.array(xi), np.array(eta), np.array(zeta)
        )
        xyz = N @ coords_e
        res = target_xyz - xyz
        if float(np.linalg.norm(res)) < tol:
            break
        J = np.column_stack([dxi @ coords_e, deta @ coords_e, dzeta @ coords_e])
        det = float(np.linalg.det(J))
        if abs(det) < 1e-30:
            z0 = np.zeros_like(N)
            return False, N, z0, z0, z0
        delta = np.linalg.solve(J, res)
        xi += float(delta[0])
        eta += float(delta[1])
        zeta += float(delta[2])
        if float(np.max(np.abs(delta))) < tol:
            break

    N, dxi, deta, dzeta = eval_reference_basis_3d(
        cell_type, np.array(xi), np.array(eta), np.array(zeta)
    )
    xyz = N @ coords_e
    scale = float(np.max(np.ptp(coords_e, axis=0))) + 1e-30
    z0 = np.zeros_like(N)
    if float(np.linalg.norm(target_xyz - xyz)) > 1e-5 * scale:
        return False, N, z0, z0, z0

    if is_tet:
        inside = (
            xi >= -inside_tol
            and eta >= -inside_tol
            and zeta >= -inside_tol
            and (xi + eta + zeta) <= 1.0 + inside_tol
        )
    else:
        inside = (
            (-1.0 - inside_tol <= xi <= 1.0 + inside_tol)
            and (-1.0 - inside_tol <= eta <= 1.0 + inside_tol)
            and (-1.0 - inside_tol <= zeta <= 1.0 + inside_tol)
        )
    if not inside:
        return False, N, z0, z0, z0

    J = np.column_stack([dxi @ coords_e, deta @ coords_e, dzeta @ coords_e])
    det = float(np.linalg.det(J))
    if not np.isfinite(det) or abs(det) < 1e-30:
        return False, N, z0, z0, z0
    grad_ref = np.vstack([dxi, deta, dzeta])
    grad_phys = np.linalg.solve(J.T, grad_ref)
    return True, N, grad_phys[0], grad_phys[1], grad_phys[2]


# ---------------------------------------------------------------------------
# 3D Dimension-Operator Adapter
# ---------------------------------------------------------------------------
def _volume_quad_3d(cell_type: str, for_mass: bool) -> _VolumeQuadRule:
    xi, eta, zeta, w = reference_quadrature_3d(cell_type, for_mass=for_mass)
    N, dN_xi, dN_eta, dN_zeta = eval_reference_basis_3d(cell_type, xi, eta, zeta)
    return _VolumeQuadRule(N=N, dN_ref=(dN_xi, dN_eta, dN_zeta), w=w)


def _nodal_quad_3d(cell_type: str, lumping: str) -> _NodalQuadRule | None:
    if cell_type.startswith("hex") and lumping == "gll":
        xi_n, eta_n, zeta_n, w_n = _hex_gll_nodes_weights_3d(cell_type)
        _, dxi, deta, dzeta = eval_reference_basis_3d(cell_type, xi_n, eta_n, zeta_n)
        return _NodalQuadRule(dN_ref=(dxi, deta, dzeta), w=w_n)
    if cell_type == "tet15" and lumping == "cjt":
        xi_n, eta_n, zeta_n, w_n = _tet15_cjt_nodes_weights()
        _, dxi, deta, dzeta = eval_reference_basis_3d(cell_type, xi_n, eta_n, zeta_n)
        return _NodalQuadRule(dN_ref=(dxi, deta, dzeta), w=w_n)
    return None


def _boundary_quad_3d(mesh: UnstructuredMesh) -> _BoundaryQuadRule:
    facet_type, _, n_fn = _facet_cell_type_for_3d(mesh.cell_type)
    xi_2d, eta_2d, w_2d = reference_quadrature(facet_type)
    N_2d, dN_xi_2d, dN_eta_2d = eval_reference_basis(facet_type, xi_2d, eta_2d)
    return _BoundaryQuadRule(N=N_2d, dN_ref=(dN_xi_2d, dN_eta_2d), w=w_2d, n_nodes=n_fn)


def _eval_detJ_and_grads_3d(
    coords_e: np.ndarray, quad: _VolumeQuadRule
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    dN_xi, dN_eta, dN_zeta = quad.dN_ref
    detJ, inv_jt = _element_jacobians_3d(coords_e, dN_xi, dN_eta, dN_zeta)
    dN_dx, dN_dy, dN_dz = _phys_grads_3d(dN_xi, dN_eta, dN_zeta, inv_jt)
    return detJ, (dN_dx, dN_dy, dN_dz)


def _eval_detJ_only_3d(coords_e: np.ndarray, dN_ref: tuple[np.ndarray, ...]) -> np.ndarray:
    detJ, _ = _element_jacobians_3d(coords_e, dN_ref[0], dN_ref[1], dN_ref[2])
    return detJ


def _build_strain_B_3d(grads: tuple[np.ndarray, ...], E: int, n_q: int, n_loc: int) -> np.ndarray:
    dN_dx, dN_dy, dN_dz = grads
    B = np.zeros((E, n_q, 6, 3 * n_loc), dtype=np.float64)
    B[:, :, 0, 0::3] = dN_dx
    B[:, :, 1, 1::3] = dN_dy
    B[:, :, 2, 2::3] = dN_dz
    B[:, :, 3, 1::3] = dN_dz
    B[:, :, 3, 2::3] = dN_dy
    B[:, :, 4, 0::3] = dN_dz
    B[:, :, 4, 2::3] = dN_dx
    B[:, :, 5, 0::3] = dN_dy
    B[:, :, 5, 1::3] = dN_dx
    return B


def _elastic_to_voigt_base_3d(D_mat: np.ndarray) -> np.ndarray:
    return np.array(
        [D_mat[r, c] for r in range(6) for c in range(r, 6)],
        dtype=np.float64,
    )


def _facet_measure_3d(bquad: _BoundaryQuadRule, coords_f: np.ndarray) -> np.ndarray:
    dA, _ = _facet_surface_metrics(coords_f, bquad.dN_ref[0], bquad.dN_ref[1])
    return dA


def _facet_measure_and_normal_3d(
    bquad: _BoundaryQuadRule, coords_f: np.ndarray, outward_ref: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    return _facet_surface_metrics(
        coords_f, bquad.dN_ref[0], bquad.dN_ref[1], outward_ref=outward_ref
    )


def _invert_point_3d_adapter(
    cell_type: str, coords_e: np.ndarray, pt: np.ndarray
) -> tuple[bool, np.ndarray, tuple[np.ndarray, ...]]:
    ok, N, dx, dy, dz = _invert_point_in_cell_3d(cell_type, coords_e, pt)
    return ok, N, (dx, dy, dz)


OPS_3D = _DimOps(
    dim=3,
    volume_quad=_volume_quad_3d,
    nodal_quad=_nodal_quad_3d,
    boundary_quad=_boundary_quad_3d,
    eval_detJ_and_grads=_eval_detJ_and_grads_3d,
    eval_detJ_only=_eval_detJ_only_3d,
    build_strain_B=_build_strain_B_3d,
    region_elastic=_region_elastic_6x6,
    region_visco=_region_visco_6x6,
    elastic_to_voigt_base=_elastic_to_voigt_base_3d,
    n_cell_corners=lambda ct: 4 if ct.startswith("tet") else 8,
    discover_fluid_solid_facets=_discover_fluid_solid_facets_3d,
    facet_adjacent_cells=_facet_adjacent_cells_3d,
    facet_measure=_facet_measure_3d,
    facet_measure_and_normal=_facet_measure_and_normal_3d,
    source_boundary_group=_source_boundary_group_3d,
    resolve_source=_resolve_unstructured_source_3d,
    invert_point_in_cell=_invert_point_3d_adapter,
    sensor_k_try=48,
    sensor_bbox_tol_factor=1e-5,
    solid_chunk_size=lambda n_loc: 256 if n_loc >= 15 else 512,
    fluid_chunk_size=lambda n_loc: 512 if n_loc >= 15 else 1024,
    body_chunk_size=512,
    region_basis_chunk_size=lambda n_loc: 256 if n_loc >= 15 else 512,
)
