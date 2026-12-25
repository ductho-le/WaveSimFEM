"""Standalone vectorized NumPy/SciPy 3D isoparametric FEM assembler for irregular 3D domains.

Supports arbitrary unstructured 3D meshes (``tet4``, ``tet10``, ``tet15``,
``hex8``, ``hex27``) with:
  - Curved isoparametric geometry (``tet10``, ``tet15``, ``hex27``)
  - Strictly positive Conical Gauss-Jacobi quadrature on tetrahedra (``27/64/125`` pts)
    and tensor-product Gauss-Legendre quadrature on hexahedra
  - Strictly positive pre-elimination explicit mass lumping:
      * ``hex8`` / ``hex27``: exact 3D GLL nodal quadrature (GLL == equidistant on ``hex27``)
      * ``tet4``: exact row-sum lumping
      * ``tet10``: Hinton-Rock-Zienkiewicz (HRZ) diagonal scaling
      * ``tet15``: P3-exact closed-form Cohen-Joly-Tordjman (CJT) lumping
        ``w = (17*4, 32*6, 81*4, 256*1) / 5040`` with automatic ``tet10 -> tet15``
        curved isoparametric enrichment (upgrading ``tri6`` facets to ``tri7``)
  - Full 21-component anisotropic and Kelvin-Voigt viscoelastic 3D solids + inviscid fluids
  - Topological curved 2D solid-fluid interface coupling C (exact cross-product normals)
  - Generalized quintic 3D absorbing layers (6-face box, spherical, cylindrical, regions, none)
  - 3D solid/fluid Dirichlet BCs (``fixed``, ``roller_x/y/z``, ``pressure_release``),
    Sommerfeld radiation, curved surface tractions, 3D body forces, normalized 3D
    Gaussian monopoles, and Dirichlet pressure lifting
  - Exact 3D isoparametric point sensor projection via 3x3 Newton inversion

Produces the standard :class:`~wavesimfem.sparse_ops.SparseWaveOperators` dataclass
consumed by explicit CPU/GPU CSR RK4, RKL2-split, 2-level LTS-RK4, implicit
Newmark/Generalized-alpha, and 3D differentiable adjoint solvers.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp
from numpy.polynomial.legendre import leggauss
from scipy.spatial import cKDTree
from scipy.special import roots_jacobi

from wavesimfem.constitutive_3d import (
    isotropic_voigt_3d,
    lame_voigt_3d,
    parse_voigt_3d,
    voigt21_to_matrix,
)
from wavesimfem.geometry_spec import IrregularGeometrySpec, SpongeSpec
from wavesimfem.meshing import UnstructuredMesh
from wavesimfem.numerics import operator_bound
from wavesimfem.unstructured_ops import (
    UnstructuredLayout,
    UnstructuredWaveModel,
    eval_reference_basis,
    reference_quadrature,
)

if TYPE_CHECKING:
    from wavesimfem.sparse_ops import SparseWaveOperators

__all__ = [
    "assemble_unstructured_operators_3d",
    "assemble_unstructured_region_basis_3d",
    "build_unstructured_model_3d",
    "conical_gauss_jacobi_tet",
    "enrich_tet10_to_tet15",
    "eval_reference_basis_3d",
    "reference_quadrature_3d",
]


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

        # Base P2 functions + hierarchical bubble corrections so Kronecker delta holds at all 15 nodes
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

    raise ValueError(f"Unsupported 3D cell_type {cell_type!r}")


def reference_quadrature_3d(
    cell_type: str, *, for_mass: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return strictly positive 3D quadrature ``(xi, eta, zeta, weights)`` for ``cell_type``."""
    if cell_type in ("tet4", "tet10"):
        return conical_gauss_jacobi_tet(3)  # 27 pts, P5 exact
    if cell_type == "tet15":
        return conical_gauss_jacobi_tet(5 if for_mass else 4)  # 125 pts (P9) / 64 pts (P7)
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
    raise ValueError(f"Unsupported 3D cell_type {cell_type!r}")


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
    raise ValueError(f"3D GLL nodal quadrature only applies to hex elements, got {cell_type!r}")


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
            [t, t, t],  # opp v0
            [0.0, t, t],  # opp v1
            [t, 0.0, t],  # opp v2
            [t, t, 0.0],  # opp v3
            [q, q, q],  # cell centroid
        ],
        dtype=np.float64,
    )
    # Volume of unit reference tet is 1/6; total weights = 1/6 = 840/5040.
    # (17*4 + 32*6 + 81*4 + 256*1) = 68 + 192 + 324 + 256 = 840 -> / 5040 = 1/6.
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
    coords_e: np.ndarray,  # (E, n_loc, 3)
    dN_xi: np.ndarray,  # (Q, n_loc)
    dN_eta: np.ndarray,  # (Q, n_loc)
    dN_zeta: np.ndarray,  # (Q, n_loc)
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(detJ, invJ_T)`` where ``detJ`` has shape ``(E, Q)`` and ``invJ_T`` ``(E, Q, 3, 3)``.

    ``invJ_T[e, q]`` maps ``(dN/dxi, dN/deta, dN/dzeta)`` to ``(dN/dx, dN/dy, dN/dz)``:
    ``grad_phys = einsum('eqij,qa->eqia', invJ_T, grad_ref)``.
    """
    # J[e, q, phys_dir, ref_dir]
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
        raise ValueError(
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

    # inv(J)^T = cofactor(J) / detJ -> row i gives d(ref)/d(x_i)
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
        raise ValueError(f"enrich_tet10_to_tet15 expects cell_type='tet10', got {mesh.cell_type!r}")

    E = mesh.n_cells
    n_old = mesh.n_nodes
    cells10 = mesh.cells  # (E, 10)
    nodes = mesh.nodes  # (N, 3)

    # Extract all 4*E triangular faces (v0, v1, v2, e01, e12, e20).
    # Key by all 6 sorted nodes so opposite faces of a closed 3D crack with
    # shared perimeter corners never collide onto one face-centroid node.
    f_idx_arr = np.asarray(_TET10_FACES_OPP, dtype=np.int64)  # (4, 6)
    all_faces = cells10[:, f_idx_arr].reshape(4 * E, 6)  # (4E, 6)
    face_v_sorted = np.sort(all_faces, axis=1)
    v_view = _rows_to_void_view(face_v_sorted)
    uniq_view, first_idx, inv_face = np.unique(v_view, return_index=True, return_inverse=True)
    n_faces = len(uniq_view)

    # Compute exact curved P2 face centroids for unique faces
    uf = all_faces[first_idx]  # (n_faces, 6)
    f_xyz = (-1.0 / 9.0) * (nodes[uf[:, 0]] + nodes[uf[:, 1]] + nodes[uf[:, 2]]) + (4.0 / 9.0) * (
        nodes[uf[:, 3]] + nodes[uf[:, 4]] + nodes[uf[:, 5]]
    )

    # Compute exact curved P2 cell centroids for every cell
    c_xyz_all = nodes[cells10]  # (E, 10, 3)
    c_xyz = (-0.125) * np.sum(c_xyz_all[:, :4, :], axis=1) + 0.25 * np.sum(
        c_xyz_all[:, 4:10, :], axis=1
    )

    face_node_ids = (n_old + inv_face).reshape(E, 4).astype(np.int64)
    cell_node_ids = np.arange(n_old + n_faces, n_old + n_faces + E, dtype=np.int64)

    nodes_15 = np.ascontiguousarray(np.vstack([nodes, f_xyz, c_xyz]), dtype=np.float64)
    cells_15 = np.ascontiguousarray(
        np.column_stack([cells10, face_node_ids, cell_node_ids]), dtype=np.int64
    )

    # Upgrade tagged tri6 facets -> tri7 using the exact same shared face centroid IDs
    facets_15 = mesh.facets
    facet_type_15 = mesh.facet_type
    if len(mesh.facets) > 0 and mesh.facets.shape[1] == 6:
        fv_sorted = np.sort(mesh.facets, axis=1)
        fv_view = _rows_to_void_view(fv_sorted)
        pos = np.searchsorted(uniq_view, fv_view)
        in_range = pos < n_faces
        matched = in_range & (uniq_view[np.minimum(pos, max(0, n_faces - 1))] == fv_view)
        if not np.all(matched):
            # Detached/orphan facet fallback: compute centroid directly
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

    # Validate strictly positive nodal Jacobian at all 15 CJT nodes of every cell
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
# 3D Sponge Evaluation
# ---------------------------------------------------------------------------
def _build_sponge_evaluator_3d(
    sponge: SpongeSpec,
    mesh: UnstructuredMesh,
    region_tags: Mapping[str, int],
) -> tuple[Any, set[int]]:
    """Return ``(eval_fn(pts_xyz) -> g, active_region_tags)`` for a 3D sponge."""
    if sponge.kind == "none":
        return lambda pts: np.zeros(pts.shape[:-1], dtype=np.float64), set()

    if sponge.kind in ("spherical", "radial"):
        cx, cy, cz = sponge.radial_center
        r_in = float(sponge.radial_r_in)
        inv_w = 1.0 / float(sponge.radial_r_out - r_in)

        def _eval_spherical(pts: np.ndarray) -> np.ndarray:
            r = np.sqrt((pts[..., 0] - cx) ** 2 + (pts[..., 1] - cy) ** 2 + (pts[..., 2] - cz) ** 2)
            s = np.clip((r - r_in) * inv_w, 0.0, 1.0)
            return s**5

        return _eval_spherical, set()

    if sponge.kind == "cylindrical":
        c = np.asarray(sponge.radial_center, dtype=np.float64)
        axis = np.asarray(sponge.cylindrical_axis, dtype=np.float64)
        r_in = float(sponge.radial_r_in)
        inv_w = 1.0 / float(sponge.radial_r_out - r_in)

        def _eval_cylindrical(pts: np.ndarray) -> np.ndarray:
            d = pts - c
            proj = np.einsum("...i,i->...", d, axis)
            perp = d - proj[..., None] * axis
            r = np.linalg.norm(perp, axis=-1)
            s = np.clip((r - r_in) * inv_w, 0.0, 1.0)
            return s**5

        return _eval_cylindrical, set()

    if sponge.kind == "box":
        assert sponge.box_inner is not None
        x0, x1, y0, y1, z0, z1 = sponge.box_inner
        wl, wr, wb, wt, wbk, wfr = sponge.box_widths

        def _eval_box(pts: np.ndarray) -> np.ndarray:
            g = np.zeros(pts.shape[:-1], dtype=np.float64)
            x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
            if wl > 0.0:
                g += np.clip((x0 - x) / wl, 0.0, 1.0) ** 5
            if wr > 0.0:
                g += np.clip((x - x1) / wr, 0.0, 1.0) ** 5
            if wb > 0.0:
                g += np.clip((y0 - y) / wb, 0.0, 1.0) ** 5
            if wt > 0.0:
                g += np.clip((y - y1) / wt, 0.0, 1.0) ** 5
            if wbk > 0.0:
                g += np.clip((z0 - z) / wbk, 0.0, 1.0) ** 5
            if wfr > 0.0:
                g += np.clip((z - z1) / wfr, 0.0, 1.0) ** 5
            return g

        return _eval_box, set()

    # sponge.kind == "regions"
    assert sponge.distance_from is not None
    f_idx = mesh.facet_indices(sponge.distance_from)
    if len(f_idx) == 0:
        raise ValueError(
            f"absorbing_boundaries.regions.distance_from='{sponge.distance_from}' has no 2D facets"
        )
    ref_nodes = np.unique(mesh.facets[f_idx].ravel())
    tree = cKDTree(mesh.nodes[ref_nodes])
    inv_t = 1.0 / float(sponge.region_thickness)
    active_tags = {
        region_tags[name] if name in region_tags else mesh.physical_tag(name, dim=3)
        for name in sponge.region_names
    }

    def _eval_regions(pts: np.ndarray) -> np.ndarray:
        flat = pts.reshape(-1, 3)
        dist, _ = tree.query(flat)
        s = np.clip(dist * inv_t, 0.0, 1.0)
        return (s**5).reshape(pts.shape[:-1])

    return _eval_regions, active_tags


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
    raise ValueError(f"Unsupported 3D cell_type {cell_type!r}")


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
    # Key by all face nodes (corners + mid-edges/face centroids) so split
    # opposite faces of closed quadratic cracks never collide on corners.
    keys = _rows_to_void_view(np.sort(fnodes, axis=1))
    order = np.argsort(keys, kind="mergesort")
    return keys[order], cids[order], fnodes[order]


def _discover_fluid_solid_facets_3d(
    mesh: UnstructuredMesh,
    is_solid_cell: np.ndarray,
    is_fluid_cell: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Find every 2D interior face shared by one solid cell and one fluid cell."""
    _, _, n_fn = _facet_cell_type_for_3d(mesh.cell_type)
    s_keys, s_cids, s_fnodes = _build_cell_face_index_3d(mesh, np.flatnonzero(is_solid_cell))
    f_keys, _, _ = _build_cell_face_index_3d(mesh, np.flatnonzero(is_fluid_cell))
    if len(s_keys) == 0 or len(f_keys) == 0:
        return np.zeros((0, n_fn), dtype=np.int64), np.zeros(0, dtype=np.int64)
    pos = np.searchsorted(s_keys, f_keys)
    valid = (pos < len(s_keys)) & (s_keys[np.minimum(pos, len(s_keys) - 1)] == f_keys)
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
    _, _, n_fn = _facet_cell_type_for_3d(mesh.cell_type)
    if facets.shape[1] != n_fn:
        raise ValueError(f"Expected {n_fn} nodes per 3D facet, got {facets.shape[1]}")
    keys, cids, _ = _build_cell_face_index_3d(mesh, allowed_cells)
    if len(keys) == 0:
        return np.full(len(facets), -1, dtype=np.int64)
    fkeys = _rows_to_void_view(np.sort(facets, axis=1))
    pos = np.searchsorted(keys, fkeys)
    found = (pos < len(keys)) & (keys[np.minimum(pos, len(keys) - 1)] == fkeys)
    out = np.full(len(facets), -1, dtype=np.int64)
    out[found] = cids[pos[found]]
    return out


def _facet_surface_metrics(
    coords_f: np.ndarray,  # (F, n_fn, 3)
    dN_xi: np.ndarray,  # (Q, n_fn)
    dN_eta: np.ndarray,  # (Q, n_fn)
    outward_ref: np.ndarray | None = None,  # (F, 3) interior cell centroids to orient outward
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(dA, n_vec)`` of shapes ``(F, Q)`` and ``(F, Q, 3)`` for curved 2D facets in 3D."""
    t_xi = np.einsum("qa,ead->eqd", dN_xi, coords_f)
    t_eta = np.einsum("qa,ead->eqd", dN_eta, coords_f)
    cross = np.cross(t_xi, t_eta)  # (F, Q, 3)
    dA = np.linalg.norm(cross, axis=2)  # (F, Q)
    if np.any(~np.isfinite(dA) | (dA <= 0.0)):
        raise ValueError("Degenerate 2D boundary/interface facet encountered in 3D mesh")
    n_vec = cross / dA[:, :, None]
    if outward_ref is not None:
        n_v = 3 if coords_f.shape[1] in (3, 6, 7) else 4
        face_mids = np.mean(coords_f[:, :n_v, :], axis=1)
        mean_n = np.mean(n_vec, axis=1)
        flip = np.sum((face_mids - outward_ref) * mean_n, axis=1) < 0.0
        n_vec[flip] *= -1.0
    return dA, n_vec


# ---------------------------------------------------------------------------
# Constitutive 6x6 Helpers & Local Spectral Bounds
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


def _max_elem_eig_3d(elem_mats: np.ndarray, inv_sqrt_m: np.ndarray) -> float:
    """Maximum local Rayleigh quotient ``max_e λ_max(M_{e,L}^{-1/2} A_e M_{e,L}^{-1/2})``."""
    scaled = elem_mats * (inv_sqrt_m[:, :, None] * inv_sqrt_m[:, None, :])
    scaled = 0.5 * (scaled + scaled.swapaxes(1, 2))
    return float(np.max(np.linalg.eigvalsh(scaled)[:, -1], initial=0.0))


def _resolve_lumping_3d(cell_type: str, requested: str) -> str:
    lumping = requested
    if lumping == "auto":
        if cell_type.startswith("hex"):
            lumping = "gll"
        elif cell_type == "tet4":
            lumping = "row_sum"
        elif cell_type == "tet15":
            lumping = "cjt"
        else:
            lumping = "hrz"
    if lumping == "gll" and not cell_type.startswith("hex"):
        raise ValueError(
            f"3D GLL mass lumping applies to hexahedral elements only, not cell_type={cell_type!r}"
        )
    if lumping == "cjt" and cell_type != "tet15":
        raise ValueError(
            f"3D CJT mass lumping requires cell_type='tet15', got cell_type={cell_type!r}"
        )
    if lumping == "row_sum" and cell_type in ("tet10", "tet15"):
        raise ValueError(
            f"Row-sum mass lumping is invalid on P2 tetrahedra ({cell_type}); "
            "use 'cjt', 'hrz', or 'auto'"
        )
    return lumping


# ---------------------------------------------------------------------------
# Vectorized 3D Matrix Assembly
# ---------------------------------------------------------------------------
def _assemble_solid_matrices_3d(
    model: UnstructuredWaveModel,
    sponge_eval: Any,
    sponge_region_tags: set[int],
) -> tuple[sp.csr_matrix, np.ndarray, sp.csr_matrix, sp.csr_matrix, float, float]:
    """Assemble full-solid 3D ``(M_s, M_s_lump, K_s, D_s, elem_bk_s, elem_bd_s)``."""
    n_s_nodes = len(model.solid_node_ids)
    ns_all = 3 * n_s_nodes
    if ns_all == 0:
        z = sp.csr_matrix((0, 0), dtype=np.float64)
        return z, np.zeros(0, dtype=np.float64), z.copy(), z.copy(), 0.0, 0.0

    mesh = model.mesh
    ct = mesh.cell_type
    lumping = _resolve_lumping_3d(ct, model.spec.lumping)

    # Stiffness quadrature (64-pt on tet15) and mass/damping quadrature (125-pt on tet15)
    xi_k, eta_k, zeta_k, w_k = reference_quadrature_3d(ct, for_mass=False)
    N_k, dN_xi_k, dN_eta_k, dN_zeta_k = eval_reference_basis_3d(ct, xi_k, eta_k, zeta_k)
    n_loc = N_k.shape[1]

    if ct == "tet15":
        xi_m, eta_m, zeta_m, w_m = reference_quadrature_3d(ct, for_mass=True)
        N_m, dN_xi_m, dN_eta_m, dN_zeta_m = eval_reference_basis_3d(ct, xi_m, eta_m, zeta_m)
    else:
        w_m, N_m, dN_xi_m, dN_eta_m, dN_zeta_m = w_k, N_k, dN_xi_k, dN_eta_k, dN_zeta_k

    if ct.startswith("hex") and lumping == "gll":
        xi_nod, eta_nod, zeta_nod, w_nod = _hex_gll_nodes_weights_3d(ct)
        _, dxi_nod, deta_nod, dzeta_nod = eval_reference_basis_3d(ct, xi_nod, eta_nod, zeta_nod)
    elif ct == "tet15" and lumping == "cjt":
        xi_nod, eta_nod, zeta_nod, w_nod = _tet15_cjt_nodes_weights()
        _, dxi_nod, deta_nod, dzeta_nod = eval_reference_basis_3d(ct, xi_nod, eta_nod, zeta_nod)
    else:
        w_nod = dxi_nod = deta_nod = dzeta_nod = None

    alpha_sp = float(model.cfg["absorb_alpha"])
    beta_sp = float(model.cfg["absorb_beta"])

    M_s: sp.csr_matrix | None = None
    K_s: sp.csr_matrix | None = None
    D_s: sp.csr_matrix | None = None
    m_lump_node = np.zeros(n_s_nodes, dtype=np.float64)
    elem_bk_s = 0.0
    elem_bd_s = 0.0

    solid_tags = np.unique(mesh.cell_tags[model.solid_cells])
    # Keep per-chunk memory compact (3*27=81 DOFs -> 81x81x512 ~ 26 MB)
    chunk_size = 256 if n_loc >= 15 else 512

    for tag in solid_tags:
        reg = model.cell_tag_to_region[int(tag)]
        rho = float(reg["rho"])
        D_mat = _region_elastic_6x6(reg)
        Dv_mat = _region_visco_6x6(reg)
        has_visco = Dv_mat is not None and bool(np.any(Dv_mat != 0.0))
        allow_sponge = (not sponge_region_tags) or (int(tag) in sponge_region_tags)

        c_indices = model.solid_cells[mesh.cell_tags[model.solid_cells] == tag]
        for start in range(0, len(c_indices), chunk_size):
            batch = c_indices[start : start + chunk_size]
            E = len(batch)
            g_nodes = mesh.cells[batch]  # (E, n_loc)
            s_nodes = model.global_to_solid[g_nodes]
            coords_e = mesh.nodes[g_nodes]  # (E, n_loc, 3)

            detJ_k, inv_jt_k = _element_jacobians_3d(coords_e, dN_xi_k, dN_eta_k, dN_zeta_k)
            dN_dx, dN_dy, dN_dz = _phys_grads_3d(dN_xi_k, dN_eta_k, dN_zeta_k, inv_jt_k)
            wdet_k = detJ_k * w_k[None, :]

            if ct == "tet15":
                detJ_m, _ = _element_jacobians_3d(coords_e, dN_xi_m, dN_eta_m, dN_zeta_m)
                wdet_m = detJ_m * w_m[None, :]
            else:
                wdet_m = wdet_k

            Me_scalar = np.einsum("eq,qa,qb->eab", rho * wdet_m, N_m, N_m)

            if lumping in ("gll", "cjt"):
                assert w_nod is not None and dxi_nod is not None
                assert deta_nod is not None and dzeta_nod is not None
                detJ_nod, _ = _element_jacobians_3d(coords_e, dxi_nod, deta_nod, dzeta_nod)
                ml_e = rho * detJ_nod * w_nod[None, :]
            elif lumping == "row_sum":
                ml_e = np.sum(Me_scalar, axis=2)
            elif lumping == "hrz":
                m_tot = np.sum(Me_scalar, axis=(1, 2))
                m_diag = np.diagonal(Me_scalar, axis1=1, axis2=2)
                ml_e = m_diag * (m_tot / np.sum(m_diag, axis=1))[:, None]
            else:
                raise ValueError(f"Unsupported 3D solid mass lumping '{lumping}'")

            if np.any(~np.isfinite(ml_e) | (ml_e <= 0.0)):
                raise ValueError(
                    f"Non-positive or non-finite 3D lumped solid mass with lumping='{lumping}' "
                    f"on cell_type='{ct}' (min={float(np.min(ml_e)):g})"
                )
            np.add.at(m_lump_node, s_nodes, ml_e)

            # 3D strain-displacement matrix B: (E, Q_k, 6, 3*n_loc), IEEE-176 order
            # [exx, eyy, ezz, gyz, gxz, gxy]
            B = np.zeros((E, len(w_k), 6, 3 * n_loc), dtype=np.float64)
            B[:, :, 0, 0::3] = dN_dx
            B[:, :, 1, 1::3] = dN_dy
            B[:, :, 2, 2::3] = dN_dz
            B[:, :, 3, 1::3] = dN_dz
            B[:, :, 3, 2::3] = dN_dy
            B[:, :, 4, 0::3] = dN_dz
            B[:, :, 4, 2::3] = dN_dx
            B[:, :, 5, 0::3] = dN_dy
            B[:, :, 5, 1::3] = dN_dx

            DB = np.einsum("ij,eqja->eqia", D_mat, B)
            Ke = np.einsum("eq,eqia,eqib->eab", wdet_k, B, DB)
            inv_sqrt_m = np.repeat(1.0 / np.sqrt(ml_e), 3, axis=1)
            elem_bk_s = max(elem_bk_s, _max_elem_eig_3d(Ke, inv_sqrt_m))

            # Block-diagonal consistent mass (3 copies on x, y, z DOFs)
            s_rr = np.repeat(s_nodes, n_loc, axis=1).ravel()
            s_cc = np.tile(s_nodes, (1, n_loc)).ravel()
            me_flat = Me_scalar.ravel()
            m_chunk = sp.coo_matrix(
                (
                    np.concatenate([me_flat, me_flat, me_flat]),
                    (
                        np.concatenate([3 * s_rr, 3 * s_rr + 1, 3 * s_rr + 2]),
                        np.concatenate([3 * s_cc, 3 * s_cc + 1, 3 * s_cc + 2]),
                    ),
                ),
                shape=(ns_all, ns_all),
            ).tocsr()
            M_s = m_chunk if M_s is None else M_s + m_chunk

            dofs = np.empty((E, 3 * n_loc), dtype=np.int64)
            dofs[:, 0::3] = 3 * s_nodes
            dofs[:, 1::3] = 3 * s_nodes + 1
            dofs[:, 2::3] = 3 * s_nodes + 2
            rr = np.repeat(dofs, 3 * n_loc, axis=1).ravel()
            cc = np.tile(dofs, (1, 3 * n_loc)).ravel()
            k_chunk = sp.coo_matrix((Ke.ravel(), (rr, cc)), shape=(ns_all, ns_all)).tocsr()
            K_s = k_chunk if K_s is None else K_s + k_chunk

            # Damping De (viscoelastic + 3D sponge)
            g_k = (
                sponge_eval(np.einsum("qa,ead->eqd", N_k, coords_e))
                if allow_sponge
                else np.zeros((E, len(w_k)), dtype=np.float64)
            )
            g_m = (
                sponge_eval(np.einsum("qa,ead->eqd", N_m, coords_e))
                if (allow_sponge and ct == "tet15")
                else g_k
            )
            has_sp = bool(
                (np.any(g_k != 0.0) or np.any(g_m != 0.0)) and (alpha_sp > 0.0 or beta_sp > 0.0)
            )
            if has_visco or has_sp:
                De = np.zeros((E, 3 * n_loc, 3 * n_loc), dtype=np.float64)
                if has_visco and Dv_mat is not None:
                    DvB = np.einsum("ij,eqja->eqia", Dv_mat, B)
                    De += np.einsum("eq,eqia,eqib->eab", wdet_k, B, DvB)
                if has_sp:
                    if alpha_sp > 0.0:
                        De_m = np.einsum("eq,qa,qb->eab", alpha_sp * rho * g_m * wdet_m, N_m, N_m)
                        De[:, 0::3, 0::3] += De_m
                        De[:, 1::3, 1::3] += De_m
                        De[:, 2::3, 2::3] += De_m
                    if beta_sp > 0.0:
                        De += np.einsum("eq,eqia,eqib->eab", beta_sp * g_k * wdet_k, B, DB)
                elem_bd_s = max(elem_bd_s, _max_elem_eig_3d(De, inv_sqrt_m))
                d_chunk = sp.coo_matrix((De.ravel(), (rr, cc)), shape=(ns_all, ns_all)).tocsr()
                d_chunk.eliminate_zeros()
                D_s = d_chunk if D_s is None else D_s + d_chunk

    if M_s is None:
        M_s = sp.csr_matrix((ns_all, ns_all), dtype=np.float64)
    if K_s is None:
        K_s = sp.csr_matrix((ns_all, ns_all), dtype=np.float64)
    if D_s is None:
        D_s = sp.csr_matrix((ns_all, ns_all), dtype=np.float64)
    else:
        D_s.eliminate_zeros()

    M_s_lump = np.repeat(m_lump_node, 3)
    return M_s, M_s_lump, K_s, D_s, elem_bk_s, elem_bd_s


def _assemble_fluid_matrices_3d(
    model: UnstructuredWaveModel,
    sponge_eval: Any,
    sponge_region_tags: set[int],
) -> tuple[sp.csr_matrix, np.ndarray, sp.csr_matrix, sp.csr_matrix, float, float]:
    """Assemble full-fluid 3D ``(M_p_full, M_p_lump_full, K_p_full, D_p_full, elem_bk_p, elem_bd_p)``."""
    nf_all = len(model.fluid_node_ids)
    if nf_all == 0:
        z = sp.csr_matrix((0, 0), dtype=np.float64)
        return z, np.zeros(0, dtype=np.float64), z.copy(), z.copy(), 0.0, 0.0

    mesh = model.mesh
    ct = mesh.cell_type
    lumping = _resolve_lumping_3d(ct, model.spec.lumping)

    xi_k, eta_k, zeta_k, w_k = reference_quadrature_3d(ct, for_mass=False)
    N_k, dN_xi_k, dN_eta_k, dN_zeta_k = eval_reference_basis_3d(ct, xi_k, eta_k, zeta_k)
    n_loc = N_k.shape[1]

    if ct == "tet15":
        xi_m, eta_m, zeta_m, w_m = reference_quadrature_3d(ct, for_mass=True)
        N_m, dN_xi_m, dN_eta_m, dN_zeta_m = eval_reference_basis_3d(ct, xi_m, eta_m, zeta_m)
    else:
        w_m, N_m, dN_xi_m, dN_eta_m, dN_zeta_m = w_k, N_k, dN_xi_k, dN_eta_k, dN_zeta_k

    if ct.startswith("hex") and lumping == "gll":
        xi_nod, eta_nod, zeta_nod, w_nod = _hex_gll_nodes_weights_3d(ct)
        _, dxi_nod, deta_nod, dzeta_nod = eval_reference_basis_3d(ct, xi_nod, eta_nod, zeta_nod)
    elif ct == "tet15" and lumping == "cjt":
        xi_nod, eta_nod, zeta_nod, w_nod = _tet15_cjt_nodes_weights()
        _, dxi_nod, deta_nod, dzeta_nod = eval_reference_basis_3d(ct, xi_nod, eta_nod, zeta_nod)
    else:
        w_nod = dxi_nod = deta_nod = dzeta_nod = None

    alpha_sp = float(model.cfg["absorb_alpha"])
    beta_sp = float(model.cfg["absorb_beta"])

    M_p: sp.csr_matrix | None = None
    K_p: sp.csr_matrix | None = None
    D_p: sp.csr_matrix | None = None
    D_p_rad: sp.csr_matrix | None = None
    m_lump = np.zeros(nf_all, dtype=np.float64)
    elem_bk_p = 0.0
    elem_bd_p = 0.0

    fluid_tags = np.unique(mesh.cell_tags[model.fluid_cells])
    chunk_size = 512 if n_loc >= 15 else 1024

    for tag in fluid_tags:
        reg = model.cell_tag_to_region[int(tag)]
        inv_K = 1.0 / float(reg["K"])
        inv_rho = 1.0 / float(reg["rho"])
        allow_sponge = (not sponge_region_tags) or (int(tag) in sponge_region_tags)

        c_indices = model.fluid_cells[mesh.cell_tags[model.fluid_cells] == tag]
        for start in range(0, len(c_indices), chunk_size):
            batch = c_indices[start : start + chunk_size]
            g_nodes = mesh.cells[batch]
            f_nodes = model.global_to_fluid[g_nodes]
            coords_e = mesh.nodes[g_nodes]

            detJ_k, inv_jt_k = _element_jacobians_3d(coords_e, dN_xi_k, dN_eta_k, dN_zeta_k)
            dN_dx, dN_dy, dN_dz = _phys_grads_3d(dN_xi_k, dN_eta_k, dN_zeta_k, inv_jt_k)
            wdet_k = detJ_k * w_k[None, :]

            if ct == "tet15":
                detJ_m, _ = _element_jacobians_3d(coords_e, dN_xi_m, dN_eta_m, dN_zeta_m)
                wdet_m = detJ_m * w_m[None, :]
            else:
                wdet_m = wdet_k

            Me = np.einsum("eq,qa,qb->eab", inv_K * wdet_m, N_m, N_m)
            Ke = (
                np.einsum("eq,eqa,eqb->eab", inv_rho * wdet_k, dN_dx, dN_dx)
                + np.einsum("eq,eqa,eqb->eab", inv_rho * wdet_k, dN_dy, dN_dy)
                + np.einsum("eq,eqa,eqb->eab", inv_rho * wdet_k, dN_dz, dN_dz)
            )

            if lumping in ("gll", "cjt"):
                assert w_nod is not None and dxi_nod is not None
                assert deta_nod is not None and dzeta_nod is not None
                detJ_nod, _ = _element_jacobians_3d(coords_e, dxi_nod, deta_nod, dzeta_nod)
                ml_e = inv_K * detJ_nod * w_nod[None, :]
            elif lumping == "row_sum":
                ml_e = np.sum(Me, axis=2)
            elif lumping == "hrz":
                m_tot = np.sum(Me, axis=(1, 2))
                m_diag = np.diagonal(Me, axis1=1, axis2=2)
                ml_e = m_diag * (m_tot / np.sum(m_diag, axis=1))[:, None]
            else:
                raise ValueError(f"Unsupported 3D fluid mass lumping '{lumping}'")

            if np.any(~np.isfinite(ml_e) | (ml_e <= 0.0)):
                raise ValueError(
                    f"Non-positive or non-finite 3D lumped fluid mass with lumping='{lumping}' "
                    f"on cell_type='{ct}' (min={float(np.min(ml_e)):g})"
                )
            np.add.at(m_lump, f_nodes, ml_e)
            inv_sqrt_m = 1.0 / np.sqrt(ml_e)
            elem_bk_p = max(elem_bk_p, _max_elem_eig_3d(Ke, inv_sqrt_m))

            rr = np.repeat(f_nodes, n_loc, axis=1).ravel()
            cc = np.tile(f_nodes, (1, n_loc)).ravel()
            m_chunk = sp.coo_matrix((Me.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
            k_chunk = sp.coo_matrix((Ke.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
            M_p = m_chunk if M_p is None else M_p + m_chunk
            K_p = k_chunk if K_p is None else K_p + k_chunk

            g_k = (
                sponge_eval(np.einsum("qa,ead->eqd", N_k, coords_e))
                if allow_sponge
                else np.zeros((len(batch), len(w_k)), dtype=np.float64)
            )
            g_m = (
                sponge_eval(np.einsum("qa,ead->eqd", N_m, coords_e))
                if (allow_sponge and ct == "tet15")
                else g_k
            )
            if (np.any(g_k != 0.0) or np.any(g_m != 0.0)) and (alpha_sp > 0.0 or beta_sp > 0.0):
                De = np.zeros((len(batch), n_loc, n_loc), dtype=np.float64)
                if alpha_sp > 0.0:
                    De += np.einsum("eq,qa,qb->eab", alpha_sp * inv_K * g_m * wdet_m, N_m, N_m)
                if beta_sp > 0.0:
                    gw = beta_sp * inv_rho * g_k * wdet_k
                    De += (
                        np.einsum("eq,eqa,eqb->eab", gw, dN_dx, dN_dx)
                        + np.einsum("eq,eqa,eqb->eab", gw, dN_dy, dN_dy)
                        + np.einsum("eq,eqa,eqb->eab", gw, dN_dz, dN_dz)
                    )
                elem_bd_p = max(elem_bd_p, _max_elem_eig_3d(De, inv_sqrt_m))
                d_chunk = sp.coo_matrix((De.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
                d_chunk.eliminate_zeros()
                D_p = d_chunk if D_p is None else D_p + d_chunk

    # First-order 3D Sommerfeld radiation surface integrals: int (1 / (rho * c)) psi z dA
    facet_type, _, n_fn = _facet_cell_type_for_3d(ct)
    xi_2d, eta_2d, w_2d = reference_quadrature(facet_type)
    N_2d, dN_xi_2d, dN_eta_2d = eval_reference_basis(facet_type, xi_2d, eta_2d)

    for bc in model.spec.fluid_boundaries:
        if bc.kind != "radiation":
            continue
        f_idx = mesh.facet_indices(bc.physical_group)
        if len(f_idx) == 0:
            continue
        facets = mesh.facets[f_idx]
        adj_cells = _facet_adjacent_cells_3d(mesh, facets, model.fluid_cells)
        valid = adj_cells >= 0
        if not np.any(valid):
            continue
        facets = facets[valid]
        adj_cells = adj_cells[valid]
        f_nodes = model.global_to_fluid[facets]
        coords_f = mesh.nodes[facets]
        dA, _ = _facet_surface_metrics(coords_f, dN_xi_2d, dN_eta_2d)
        inv_zc = np.array(
            [
                1.0
                / (
                    float(model.cell_tag_to_region[int(mesh.cell_tags[ci])]["rho"])
                    * float(
                        model.cell_tag_to_region[int(mesh.cell_tags[ci])].get(
                            "c_fluid",
                            model.cell_tag_to_region[int(mesh.cell_tags[ci])].get("c_L"),
                        )
                    )
                )
                for ci in adj_cells
            ],
            dtype=np.float64,
        )
        De_rad = np.einsum("eq,qa,qb->eab", inv_zc[:, None] * dA * w_2d[None, :], N_2d, N_2d)
        rr = np.repeat(f_nodes, n_fn, axis=1).ravel()
        cc = np.tile(f_nodes, (1, n_fn)).ravel()
        d_chunk = sp.coo_matrix((De_rad.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
        d_chunk.eliminate_zeros()
        D_p = d_chunk if D_p is None else D_p + d_chunk
        D_p_rad = d_chunk if D_p_rad is None else D_p_rad + d_chunk

    if M_p is None:
        M_p = sp.csr_matrix((nf_all, nf_all), dtype=np.float64)
    if K_p is None:
        K_p = sp.csr_matrix((nf_all, nf_all), dtype=np.float64)
    if D_p is None:
        D_p = sp.csr_matrix((nf_all, nf_all), dtype=np.float64)
    else:
        D_p.eliminate_zeros()
    if D_p_rad is not None and D_p_rad.nnz > 0:
        elem_bd_p += operator_bound(D_p_rad, m_lump)

    return M_p, m_lump, K_p, D_p, elem_bk_p, elem_bd_p


def _assemble_curved_interface_coupling_3d(model: UnstructuredWaveModel) -> sp.csr_matrix:
    """Assemble curved 3D fluid-solid interface coupling ``C_full`` ``(3*N_s_nodes, N_f_nodes)``."""
    ns_all = model.n_solid_all_dofs
    nf_all = model.n_fluid_all_dofs
    if ns_all == 0 or nf_all == 0:
        return sp.csr_matrix((ns_all, nf_all), dtype=np.float64)

    mesh = model.mesh
    is_solid_cell = np.zeros(mesh.n_cells, dtype=bool)
    is_fluid_cell = np.zeros(mesh.n_cells, dtype=bool)
    is_solid_cell[model.solid_cells] = True
    is_fluid_cell[model.fluid_cells] = True

    iface_facets, solid_cells = _discover_fluid_solid_facets_3d(mesh, is_solid_cell, is_fluid_cell)
    if len(iface_facets) == 0:
        return sp.csr_matrix((ns_all, nf_all), dtype=np.float64)

    facet_type, _, n_fn = _facet_cell_type_for_3d(mesh.cell_type)
    xi_2d, eta_2d, w_2d = reference_quadrature(facet_type)
    N_2d, dN_xi_2d, dN_eta_2d = eval_reference_basis(facet_type, xi_2d, eta_2d)

    n_corners = 4 if mesh.cell_type.startswith("tet") else 8
    solid_centroids = np.mean(mesh.nodes[mesh.cells[solid_cells, :n_corners]], axis=1)
    coords_f = mesh.nodes[iface_facets]
    dA, n_vec = _facet_surface_metrics(coords_f, dN_xi_2d, dN_eta_2d, outward_ref=solid_centroids)

    wdA_n = (w_2d[None, :] * dA)[:, :, None] * n_vec  # (F, Q, 3)
    Cx = np.einsum("eq,qa,qb->eab", wdA_n[:, :, 0], N_2d, N_2d)
    Cy = np.einsum("eq,qa,qb->eab", wdA_n[:, :, 1], N_2d, N_2d)
    Cz = np.einsum("eq,qa,qb->eab", wdA_n[:, :, 2], N_2d, N_2d)

    s_nodes = model.global_to_solid[iface_facets]
    f_nodes = model.global_to_fluid[iface_facets]

    rx = np.repeat(3 * s_nodes, n_fn, axis=1).ravel()
    ry = np.repeat(3 * s_nodes + 1, n_fn, axis=1).ravel()
    rz = np.repeat(3 * s_nodes + 2, n_fn, axis=1).ravel()
    cc = np.tile(f_nodes, (1, n_fn)).ravel()

    C_full = sp.coo_matrix(
        (
            np.concatenate([Cx.ravel(), Cy.ravel(), Cz.ravel()]),
            (np.concatenate([rx, ry, rz]), np.concatenate([cc, cc, cc])),
        ),
        shape=(ns_all, nf_all),
    ).tocsr()
    C_full.eliminate_zeros()
    return C_full


# ---------------------------------------------------------------------------
# 3D Sources & Forcing Vectors
# ---------------------------------------------------------------------------
def _source_boundary_group_3d(cfg: Mapping[str, Any]) -> str:
    group = cfg.get("source_physical_group") or cfg.get("source_boundary")
    return "top" if not group or str(group).strip().lower() == "auto" else str(group)


def _boundary_phase_nodes_3d(
    mesh: UnstructuredMesh, group: str, node_map: np.ndarray, cells: np.ndarray, phase: str
) -> np.ndarray:
    """Return unique compact phase node indices on a 2D boundary Physical Group in 3D."""
    indices = mesh.facet_indices(group)
    facets = mesh.facets[indices]
    valid = _facet_adjacent_cells_3d(mesh, facets, cells) >= 0
    if not np.any(valid):
        raise ValueError(
            f"Boundary Physical Group '{group}' has no 2D facets adjacent to {phase} cells"
        )
    return np.unique(node_map[facets[valid]].ravel())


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
            raise ValueError(f"Source Physical Group '{group}' has no 2D facets")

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
        # Snap to nearest boundary node for robust surface centering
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


def _assemble_unstructured_forcing_3d(
    model: UnstructuredWaveModel,
    M_p_full: sp.csr_matrix,
    K_p_full: sp.csr_matrix,
    D_p_full: sp.csr_matrix,
    C_full: sp.csr_matrix,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Assemble unit-amplitude 3D forcing vectors and Dirichlet pressure lifting."""
    cfg = model.cfg
    mesh = model.mesh
    kind = str(cfg["source_kind"]).strip().lower()
    ns_all = model.n_solid_all_dofs
    nf_all = model.n_fluid_all_dofs

    F_s_full = np.zeros(ns_all, dtype=np.float64)
    F_p0_full = np.zeros(nf_all, dtype=np.float64)
    pres_vec: np.ndarray | None = None

    facet_type, _, _ = _facet_cell_type_for_3d(mesh.cell_type)
    xi_2d, eta_2d, w_2d = reference_quadrature(facet_type)
    N_2d, dN_xi_2d, dN_eta_2d = eval_reference_basis(facet_type, xi_2d, eta_2d)

    region_tags = {reg["name"]: tag for tag, reg in model.cell_tag_to_region.items()}
    profile = str(cfg.get("spatial_profile") or "gaussian").strip().lower()
    width = float(cfg.get("excitation_width") or 0.0)
    sigma = width / 3.0 if width > 0.0 else 0.0
    piston_r = float(cfg.get("piston_radius") or 0.0)
    src_c = np.asarray(cfg["source_center"], dtype=np.float64)

    def _spatial_env(pts: np.ndarray) -> np.ndarray:
        if profile == "uniform":
            return np.ones(pts.shape[:-1], dtype=np.float64)
        if profile == "piston":
            r = np.linalg.norm(pts - src_c, axis=-1)
            if piston_r <= 0.0:
                raise ValueError("spatial_profile='piston' requires positive piston_radius")
            # Smooth C^2-tapered circular piston aperture
            edge = max(0.05 * piston_r, 1e-12)
            t = np.clip((r - (piston_r - edge)) / edge, 0.0, 1.0)
            return np.where(
                r <= piston_r - edge,
                1.0,
                np.where(r >= piston_r, 0.0, 1.0 - t * t * (3.0 - 2.0 * t)),
            )
        if sigma <= 0.0:
            return np.ones(pts.shape[:-1], dtype=np.float64)
        d2 = np.sum((pts - src_c) ** 2, axis=-1)
        return np.exp(-0.5 * d2 / (sigma * sigma))

    if kind == "traction":
        facets, adj = model.source_facets, model.source_cells
        assert facets is not None and adj is not None
        s_nodes = model.global_to_solid[facets]
        coords_f = mesh.nodes[facets]
        pts_q = np.einsum("qa,ead->eqd", N_2d, coords_f)
        n_corners = 4 if mesh.cell_type.startswith("tet") else 8
        centroids = np.mean(mesh.nodes[mesh.cells[adj, :n_corners]], axis=1)
        dA, n_q = _facet_surface_metrics(coords_f, dN_xi_2d, dN_eta_2d, outward_ref=centroids)
        env = _spatial_env(pts_q)

        orient = str(cfg.get("source_orientation") or "global").strip().lower()
        if orient == "tangent":
            raise ValueError(
                "source_orientation='tangent' is ambiguous in 3D; use 'global' with "
                "(source_fx, source_fy, source_fz), or 'normal'/'inward_normal'."
            )
        if orient == "global":
            fx = float(cfg.get("source_fx", 0.0))
            fy = float(cfg.get("source_fy", -1.0))
            fz = float(cfg.get("source_fz", 0.0))
            norm = math.sqrt(fx * fx + fy * fy + fz * fz)
            if norm <= 0.0:
                raise ValueError("3D source force direction (fx, fy, fz) must be non-zero")
            dir_q = np.broadcast_to(
                np.array([fx / norm, fy / norm, fz / norm], dtype=np.float64), pts_q.shape
            ).copy()
        elif orient == "normal":
            dir_q = n_q
        elif orient == "inward_normal":
            dir_q = -n_q
        else:
            raise ValueError(
                f"Unknown 3D source_orientation {orient!r}; choose global|normal|inward_normal"
            )

        wdA_env = w_2d[None, :] * dA * env
        for comp in range(3):
            fe = np.einsum("eq,qa->ea", wdA_env * dir_q[:, :, comp], N_2d)
            np.add.at(F_s_full, 3 * s_nodes + comp, fe)

    elif kind in ("body_force", "acoustic_volume"):
        solid = kind == "body_force"
        if solid and profile == "gaussian" and sigma <= 0.0:
            raise ValueError("Gaussian 3D body_force requires positive excitation_width")
        target_cells = model.solid_cells if solid else model.fluid_cells
        if cfg.get("source_region") is not None:
            target_cells = target_cells[
                mesh.cell_tags[target_cells] == region_tags[str(cfg["source_region"])]
            ]
        if not len(target_cells):
            raise ValueError(f"No matching 3D cells for {kind} source")

        xi_q, eta_q, zeta_q, w_q = reference_quadrature_3d(mesh.cell_type, for_mass=True)
        N_q, dN_xi, dN_eta, dN_zeta = eval_reference_basis_3d(mesh.cell_type, xi_q, eta_q, zeta_q)
        nodes_map = model.global_to_solid if solid else model.global_to_fluid
        load = np.zeros(ns_all // 3, dtype=np.float64) if solid else F_p0_full
        gauss_norm = 1.0 / ((2.0 * math.pi * sigma * sigma) ** 1.5) if sigma > 0.0 else 1.0
        for start in range(0, len(target_cells), 512):
            g_nodes = mesh.cells[target_cells[start : start + 512]]
            coords_e = mesh.nodes[g_nodes]
            detJ, _ = _element_jacobians_3d(coords_e, dN_xi, dN_eta, dN_zeta)
            weights = detJ * w_q[None, :]
            if profile == "gaussian" and sigma > 0.0:
                pts_q = np.einsum("qa,ead->eqd", N_q, coords_e)
                weights *= _spatial_env(pts_q) * gauss_norm
            elif profile != "uniform":
                pts_q = np.einsum("qa,ead->eqd", N_q, coords_e)
                weights *= _spatial_env(pts_q)
            np.add.at(load, nodes_map[g_nodes], weights @ N_q)
        if solid:
            fx = float(cfg.get("source_fx", 0.0))
            fy = float(cfg.get("source_fy", -1.0))
            fz = float(cfg.get("source_fz", 0.0))
            norm = math.sqrt(fx * fx + fy * fy + fz * fz)
            if norm <= 0.0:
                raise ValueError("3D body_force direction (fx, fy, fz) must be non-zero")
            if profile == "uniform":
                load /= load.sum()
            F_s_full[0::3] = (fx / norm) * load
            F_s_full[1::3] = (fy / norm) * load
            F_s_full[2::3] = (fz / norm) * load

    elif kind == "acoustic_normal_acceleration":
        facets = model.source_facets
        assert facets is not None
        f_nodes = model.global_to_fluid[facets]
        coords_f = mesh.nodes[facets]
        pts_q = np.einsum("qa,ead->eqd", N_2d, coords_f)
        dA, _ = _facet_surface_metrics(coords_f, dN_xi_2d, dN_eta_2d)
        fe = np.einsum("eq,qa->ea", w_2d[None, :] * dA * _spatial_env(pts_q), N_2d)
        np.add.at(F_p0_full, f_nodes, fe)

    elif kind == "acoustic_pressure":
        assert model.source_facets is not None
        f_nodes_all = np.unique(model.global_to_fluid[model.source_facets])
        pres_vec = np.zeros(nf_all, dtype=np.float64)
        pts_d = mesh.nodes[model.fluid_node_ids[f_nodes_all]]
        pres_vec[f_nodes_all] = _spatial_env(pts_d)
        if ns_all > 0 and C_full.nnz > 0:
            F_s_full -= C_full @ pres_vec
        F_p0_full -= K_p_full @ pres_vec
    else:
        raise ValueError(f"Unsupported 3D source_kind '{kind}'")

    F_s_vec = F_s_full[model.free_s_idx] if ns_all > 0 and np.any(F_s_full != 0.0) else None
    F_p0_vec = F_p0_full[model.free_p_idx] if nf_all > 0 and np.any(F_p0_full != 0.0) else None

    F_p_ddp_vec: np.ndarray | None = None
    F_p_dp_vec: np.ndarray | None = None
    if pres_vec is not None and model.n_fluid_dofs > 0:
        lift_m = (M_p_full @ pres_vec)[model.free_p_idx]
        lift_d = (D_p_full @ pres_vec)[model.free_p_idx]
        if np.any(lift_m != 0.0):
            F_p_ddp_vec = lift_m
        if np.any(lift_d != 0.0):
            F_p_dp_vec = lift_d

    return F_s_vec, F_p0_vec, F_p_ddp_vec, F_p_dp_vec, pres_vec


# ---------------------------------------------------------------------------
# Exact 3D Isoparametric Point Sensor Inversion
# ---------------------------------------------------------------------------
def _invert_point_in_cell_3d(
    cell_type: str,
    coords_e: np.ndarray,  # (n_loc, 3)
    target_xyz: np.ndarray,  # (3,)
    *,
    tol: float = 1e-11,
    inside_tol: float = 1e-6,
    max_iter: int = 20,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Invert ``x_e(xi, eta, zeta) = target_xyz`` via 3x3 Newton iteration.

    Returns ``(is_inside, N, dN_dx, dN_dy, dN_dz)``.
    """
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
        J = np.column_stack([dxi @ coords_e, deta @ coords_e, dzeta @ coords_e])  # (3, 3)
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
    grad_ref = np.vstack([dxi, deta, dzeta])  # (3, n_loc)
    grad_phys = np.linalg.solve(J.T, grad_ref)  # (3, n_loc)
    return True, N, grad_phys[0], grad_phys[1], grad_phys[2]


def _assemble_unstructured_sensors_3d(
    model: UnstructuredWaveModel,
    pres_vec: np.ndarray | None,
) -> tuple[
    sp.csr_matrix | None,
    sp.csr_matrix | None,
    sp.csr_matrix | None,
    sp.csr_matrix | None,
    sp.csr_matrix | None,
    sp.csr_matrix | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Build exact 3D isoparametric sparse sensor projection operators."""
    coords = model.sensor_coords
    n_sens = len(coords)
    obs = model.observable
    on_fluid = obs in ("pressure", "particle_velocity")
    mesh = model.mesh

    if n_sens == 0:
        z_s = sp.csr_matrix((0, model.n_solid_dofs), dtype=np.float64)
        z_f = sp.csr_matrix((0, model.n_fluid_dofs), dtype=np.float64)
        if on_fluid:
            return None, None, z_f, z_f.copy(), z_f.copy(), z_f.copy(), None, None, None, None
        return z_s, z_s.copy(), None, None, None, None, None, None, None, None

    cand_cells = model.fluid_cells if on_fluid else model.solid_cells
    if model.spec.sensors.region is not None:
        rtag = model.sensor_region["tag"]
        cand_cells = cand_cells[mesh.cell_tags[cand_cells] == rtag]
    if len(cand_cells) == 0:
        raise ValueError(
            f"No 3D {'fluid' if on_fluid else 'solid'} cells available for sensor observable '{obs}'"
        )

    n_corners = 4 if mesh.cell_type.startswith("tet") else 8
    centroids = np.mean(mesh.nodes[mesh.cells[cand_cells, :n_corners]], axis=1)
    tree = cKDTree(centroids)
    k_try = min(48, len(cand_cells))
    cand_bboxes: tuple[np.ndarray, ...] | None = None

    def _locate_cell(
        pt: np.ndarray,
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        nonlocal cand_bboxes
        _, idxs = tree.query(pt, k=k_try)
        tried = np.atleast_1d(idxs)
        for idx in tried:
            ci = int(cand_cells[int(idx)])
            ok, N, dx, dy, dz = _invert_point_in_cell_3d(
                mesh.cell_type, mesh.nodes[mesh.cells[ci]], pt
            )
            if ok:
                return ci, N, dx, dy, dz
        if cand_bboxes is None:
            pts_c = mesh.nodes[mesh.cells[cand_cells]]
            cand_bboxes = (
                pts_c[:, :, 0].min(axis=1),
                pts_c[:, :, 0].max(axis=1),
                pts_c[:, :, 1].min(axis=1),
                pts_c[:, :, 1].max(axis=1),
                pts_c[:, :, 2].min(axis=1),
                pts_c[:, :, 2].max(axis=1),
            )
        xmin, xmax, ymin, ymax, zmin, zmax = cand_bboxes
        tol = 1e-5 * max(mesh.quality.h_max, 1e-12)
        box_hits = np.flatnonzero(
            (pt[0] >= xmin - tol)
            & (pt[0] <= xmax + tol)
            & (pt[1] >= ymin - tol)
            & (pt[1] <= ymax + tol)
            & (pt[2] >= zmin - tol)
            & (pt[2] <= zmax + tol)
        )
        tried_set = {int(i) for i in tried}
        for idx in box_hits:
            if int(idx) in tried_set:
                continue
            ci = int(cand_cells[int(idx)])
            ok, N, dx, dy, dz = _invert_point_in_cell_3d(
                mesh.cell_type, mesh.nodes[mesh.cells[ci]], pt
            )
            if ok:
                return ci, N, dx, dy, dz
        return None

    sensor_tags = np.empty(n_sens, dtype=np.int64)

    def _record_regions() -> None:
        model.sensor_regions = tuple(model.cell_tag_to_region[int(t)]["name"] for t in sensor_tags)
        if np.all(sensor_tags == sensor_tags[0]):
            model.sensor_region = model.cell_tag_to_region[int(sensor_tags[0])]
        else:
            model.sensor_region = {"name": "multiple"}

    if not on_fluid:
        s_full_to_free = np.full(model.n_solid_all_dofs, -1, dtype=np.int64)
        s_full_to_free[model.free_s_idx] = np.arange(model.n_solid_dofs, dtype=np.int64)
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for si, pt in enumerate(coords):
            hit = _locate_cell(pt)
            if hit is None:
                raise ValueError(
                    f"3D sensor {si} at ({pt[0]:g}, {pt[1]:g}, {pt[2]:g}) m does not lie inside "
                    "any matching solid cell"
                )
            ci, N, _, _, _ = hit
            sensor_tags[si] = mesh.cell_tags[ci]
            s_nodes = model.global_to_solid[mesh.cells[ci]]
            for a, sn in enumerate(s_nodes):
                w = float(N[a])
                if w == 0.0:
                    continue
                for comp in range(3):
                    fid = int(s_full_to_free[3 * sn + comp])
                    if fid >= 0:
                        rows.append(3 * si + comp)
                        cols.append(fid)
                        vals.append(w)
        S_disp = sp.coo_matrix((vals, (rows, cols)), shape=(3 * n_sens, model.n_solid_dofs)).tocsr()
        S_disp.eliminate_zeros()
        _record_regions()
        return S_disp, S_disp.copy(), None, None, None, None, None, None, None, None

    f_full_to_free = np.full(model.n_fluid_all_dofs, -1, dtype=np.int64)
    f_full_to_free[model.free_p_idx] = np.arange(model.n_fluid_dofs, dtype=np.int64)

    p_r, p_c, p_v = [], [], []
    gx_r, gx_c, gx_v = [], [], []
    gy_r, gy_c, gy_v = [], [], []
    gz_r, gz_c, gz_v = [], [], []

    sens_p_off = np.zeros(n_sens, dtype=np.float64) if pres_vec is not None else None
    sens_gx_off = np.zeros(n_sens, dtype=np.float64) if pres_vec is not None else None
    sens_gy_off = np.zeros(n_sens, dtype=np.float64) if pres_vec is not None else None
    sens_gz_off = np.zeros(n_sens, dtype=np.float64) if pres_vec is not None else None

    for si, pt in enumerate(coords):
        hit = _locate_cell(pt)
        if hit is None:
            raise ValueError(
                f"3D sensor {si} at ({pt[0]:g}, {pt[1]:g}, {pt[2]:g}) m does not lie inside "
                "any matching fluid cell"
            )
        ci, N, dN_dx, dN_dy, dN_dz = hit
        sensor_tags[si] = mesh.cell_tags[ci]
        inv_rho = 1.0 / float(model.cell_tag_to_region[int(mesh.cell_tags[ci])]["rho"])
        f_nodes = model.global_to_fluid[mesh.cells[ci]]
        for a, fn in enumerate(f_nodes):
            w = float(N[a])
            wx = -inv_rho * float(dN_dx[a])
            wy = -inv_rho * float(dN_dy[a])
            wz = -inv_rho * float(dN_dz[a])
            free_id = int(f_full_to_free[fn])
            if free_id >= 0:
                if w != 0.0:
                    p_r.append(si)
                    p_c.append(free_id)
                    p_v.append(w)
                if wx != 0.0:
                    gx_r.append(si)
                    gx_c.append(free_id)
                    gx_v.append(wx)
                if wy != 0.0:
                    gy_r.append(si)
                    gy_c.append(free_id)
                    gy_v.append(wy)
                if wz != 0.0:
                    gz_r.append(si)
                    gz_c.append(free_id)
                    gz_v.append(wz)
            elif pres_vec is not None:
                pv = float(pres_vec[fn])
                assert sens_p_off is not None and sens_gx_off is not None
                assert sens_gy_off is not None and sens_gz_off is not None
                sens_p_off[si] += w * pv
                sens_gx_off[si] += wx * pv
                sens_gy_off[si] += wy * pv
                sens_gz_off[si] += wz * pv

    S_pres = sp.coo_matrix((p_v, (p_r, p_c)), shape=(n_sens, model.n_fluid_dofs)).tocsr()
    S_pvel_x = sp.coo_matrix((gx_v, (gx_r, gx_c)), shape=(n_sens, model.n_fluid_dofs)).tocsr()
    S_pvel_y = sp.coo_matrix((gy_v, (gy_r, gy_c)), shape=(n_sens, model.n_fluid_dofs)).tocsr()
    S_pvel_z = sp.coo_matrix((gz_v, (gz_r, gz_c)), shape=(n_sens, model.n_fluid_dofs)).tocsr()
    for m_s in (S_pres, S_pvel_x, S_pvel_y, S_pvel_z):
        m_s.eliminate_zeros()

    if sens_p_off is not None and not np.any(sens_p_off != 0.0):
        sens_p_off = None
    if (
        sens_gx_off is not None
        and sens_gy_off is not None
        and sens_gz_off is not None
        and not (
            np.any(sens_gx_off != 0.0) or np.any(sens_gy_off != 0.0) or np.any(sens_gz_off != 0.0)
        )
    ):
        sens_gx_off = sens_gy_off = sens_gz_off = None

    _record_regions()
    return (
        None,
        None,
        S_pres,
        S_pvel_x,
        S_pvel_y,
        S_pvel_z,
        sens_p_off,
        sens_gx_off,
        sens_gy_off,
        sens_gz_off,
    )


# ---------------------------------------------------------------------------
# Model Construction & Public 3D Assembly Entrypoints
# ---------------------------------------------------------------------------
def build_unstructured_model_3d(
    cfg: Mapping[str, Any],
    summary: Mapping[str, Any],
    spec: IrregularGeometrySpec,
    mesh: UnstructuredMesh,
) -> UnstructuredWaveModel:
    """Bind 3D material regions, BCs, and sensors onto ``mesh`` into an :class:`UnstructuredWaveModel`."""
    if mesh.dim != 3:
        raise ValueError(f"build_unstructured_model_3d requires a 3D mesh, got dim={mesh.dim}")

    # Automatically upgrade explicit tet10 to P3-exact curved tet15 when lumping is 'cjt' or 'auto'
    is_explicit = str(cfg.get("solver_type", "explicit")).strip().lower() == "explicit"
    if mesh.cell_type == "tet10" and (
        spec.lumping == "cjt" or (spec.lumping == "auto" and is_explicit)
    ):
        mesh = enrich_tet10_to_tet15(mesh)

    region_tags: dict[str, int] = {}
    cell_tag_to_region: dict[int, dict[str, Any]] = {}
    for rspec in spec.regions:
        tag = (
            rspec.physical_tag
            if rspec.physical_tag is not None
            else mesh.physical_tag(rspec.name, dim=3)
        )
        if rspec.name in region_tags:
            raise ValueError(f"Duplicate 3D material region name {rspec.name!r}")
        if tag in cell_tag_to_region:
            raise ValueError(f"Multiple material regions resolve to 3D Physical Group tag {tag}")
        region_tags[rspec.name] = int(tag)
        cell_tag_to_region[int(tag)] = {**rspec.material, "name": rspec.name, "tag": int(tag)}

    mesh_tags = set(map(int, np.unique(mesh.cell_tags)))
    missing_tags = sorted(mesh_tags - set(cell_tag_to_region))
    if missing_tags:
        raise ValueError(
            f"3D mesh contains volume Physical Group tag(s) {missing_tags} with no assigned "
            "material in structure.regions"
        )
    unused_tags = sorted(set(cell_tag_to_region) - mesh_tags)
    if unused_tags:
        raise ValueError(f"Configured 3D Physical Group tag(s) {unused_tags} have no mesh cells")

    fluid_tags = [tag for tag, reg in cell_tag_to_region.items() if reg.get("is_acoustic")]
    is_fluid_cell = np.isin(mesh.cell_tags, fluid_tags)
    solid_cells = np.flatnonzero(~is_fluid_cell)
    fluid_cells = np.flatnonzero(is_fluid_cell)

    solid_node_ids = (
        np.unique(mesh.cells[solid_cells].ravel())
        if len(solid_cells) > 0
        else np.zeros(0, dtype=np.int64)
    )
    fluid_node_ids = (
        np.unique(mesh.cells[fluid_cells].ravel())
        if len(fluid_cells) > 0
        else np.zeros(0, dtype=np.int64)
    )

    global_to_solid = np.full(mesh.n_nodes, -1, dtype=np.int64)
    global_to_solid[solid_node_ids] = np.arange(len(solid_node_ids), dtype=np.int64)
    global_to_fluid = np.full(mesh.n_nodes, -1, dtype=np.int64)
    global_to_fluid[fluid_node_ids] = np.arange(len(fluid_node_ids), dtype=np.int64)

    # 3D solid Dirichlet elimination (fixed, roller_x, roller_y, roller_z)
    ns_all = 3 * len(solid_node_ids)
    solid_fixed_mask = np.zeros(ns_all, dtype=bool)
    for bc in spec.solid_boundaries:
        if bc.kind == "periodic":
            raise ValueError(
                "Periodic boundaries are not supported on unstructured 3D meshes; "
                "use mesh.source='layered' for periodic 3D domains."
            )
        s_nodes = _boundary_phase_nodes_3d(
            mesh, bc.physical_group, global_to_solid, solid_cells, "solid"
        )
        if bc.kind == "free":
            continue
        if bc.kind in ("fixed", "roller_x"):
            solid_fixed_mask[3 * s_nodes] = True
        if bc.kind in ("fixed", "roller_y"):
            solid_fixed_mask[3 * s_nodes + 1] = True
        if bc.kind in ("fixed", "roller_z"):
            solid_fixed_mask[3 * s_nodes + 2] = True
    free_s_idx = np.flatnonzero(~solid_fixed_mask).astype(np.int64)

    # 3D fluid Dirichlet elimination & BC/source conflict checks
    nf_all = len(fluid_node_ids)
    fluid_fixed_mask = np.zeros(nf_all, dtype=bool)
    nonrigid_fluid_tags: dict[int, str] = {}
    for bc in spec.fluid_boundaries:
        if bc.kind == "periodic":
            raise ValueError(
                "Periodic boundaries are not supported on unstructured 3D meshes; "
                "use mesh.source='layered' for periodic 3D domains."
            )
        f_nodes = _boundary_phase_nodes_3d(
            mesh, bc.physical_group, global_to_fluid, fluid_cells, "fluid"
        )
        btag = mesh.physical_tag(bc.physical_group, dim=2)
        if bc.kind != "rigid":
            nonrigid_fluid_tags[btag] = bc.kind
        if bc.kind == "pressure_release":
            fluid_fixed_mask[f_nodes] = True

    src_kind = str(cfg.get("source_kind", "traction")).strip().lower()
    source_facets = source_cells = None
    pg = ""
    if src_kind in ("traction", "acoustic_pressure", "acoustic_normal_acceleration"):
        pg = _source_boundary_group_3d(cfg)
        source_facets = mesh.facets[mesh.facet_indices(pg)]
        allowed = solid_cells if src_kind == "traction" else fluid_cells
        if cfg.get("source_region") is not None:
            tag = region_tags[str(cfg["source_region"])]
            allowed = allowed[mesh.cell_tags[allowed] == tag]
        adjacent = _facet_adjacent_cells_3d(mesh, source_facets, allowed)
        valid = adjacent >= 0
        if not np.any(valid):
            phase = "solid" if src_kind == "traction" else "fluid"
            raise ValueError(
                f"3D Source Physical Group '{pg}' has no 2D facets adjacent to {phase} cells "
                "in the selected region"
            )
        source_facets, source_cells = source_facets[valid], adjacent[valid]
    cfg = _resolve_unstructured_source_3d(cfg, mesh, source_facets)

    if src_kind in ("acoustic_pressure", "acoustic_normal_acceleration"):
        assert source_facets is not None
        f_nodes = np.unique(global_to_fluid[source_facets])
        src_tag = mesh.physical_tag(pg, dim=2)
        conflict = nonrigid_fluid_tags.get(src_tag)
        if conflict is not None:
            raise ValueError(
                f"A driven '{src_kind}' 3D boundary ('{pg}') cannot also specify '{conflict}'"
            )
        if src_kind == "acoustic_pressure":
            if np.any(fluid_fixed_mask[f_nodes]):
                raise ValueError(
                    f"Driven acoustic_pressure boundary '{pg}' shares nodes with a "
                    "pressure_release boundary; keep Dirichlet pressure boundaries disjoint"
                )
            fluid_fixed_mask[f_nodes] = True

    free_p_idx = np.flatnonzero(~fluid_fixed_mask).astype(np.int64)
    if not (free_s_idx.size or free_p_idx.size):
        raise ValueError("Boundary conditions constrain all 3D degrees of freedom")

    obs = spec.sensors.observable
    if obs == "auto":
        on_fluid = not len(solid_cells)
        if spec.sensors.region is not None:
            on_fluid = bool(cell_tag_to_region[region_tags[spec.sensors.region]].get("is_acoustic"))
        obs = "pressure" if on_fluid else "displacement"
    if obs in ("pressure", "particle_velocity") and len(fluid_cells) == 0:
        raise ValueError(f"sensor_observable='{obs}' requires at least one acoustic fluid region")
    if obs in ("displacement", "velocity") and len(solid_cells) == 0:
        raise ValueError(f"sensor_observable='{obs}' requires at least one solid region")

    if spec.sensors.region is not None:
        sensor_reg = cell_tag_to_region[region_tags[spec.sensors.region]]
    else:
        want_fl = obs in ("pressure", "particle_velocity")
        sensor_reg = next(
            r for r in cell_tag_to_region.values() if bool(r.get("is_acoustic", False)) == want_fl
        )

    sensor_coords = spec.sensors.coords
    sensor_x = (
        sensor_coords[:, 0].copy() if len(sensor_coords) > 0 else np.zeros(0, dtype=np.float64)
    )
    sensor_y = float(np.mean(sensor_coords[:, 1])) if len(sensor_coords) > 0 else 0.0
    sensor_z = (
        sensor_coords[:, 2].copy() if len(sensor_coords) > 0 else np.zeros(0, dtype=np.float64)
    )
    load_y = float(cfg["source_center"][1])

    f0 = float(cfg["f_center"])
    mesh_freq = float(cfg.get("max_frequency") or 3.0 * f0)
    bbox = mesh.quality.bbox
    plate_len = max(bbox[1] - bbox[0], bbox[3] - bbox[2], bbox[5] - bbox[4])
    duration = float(cfg["duration"]) if cfg.get("duration") is not None else float(10.0 / f0)
    layout = UnstructuredLayout(
        duration=duration,
        mesh_frequency=mesh_freq,
        plate_length=plate_len,
        h_min=mesh.quality.h_min,
        h_max=mesh.quality.h_max,
    )

    model = UnstructuredWaveModel(
        cfg=dict(cfg),
        summary=dict(summary),
        spec=spec,
        mesh=mesh,
        layout=layout,
        solid_node_ids=solid_node_ids,
        fluid_node_ids=fluid_node_ids,
        global_to_solid=global_to_solid,
        global_to_fluid=global_to_fluid,
        free_s_idx=free_s_idx,
        free_p_idx=free_p_idx,
        n_solid_all_dofs=ns_all,
        n_solid_dofs=len(free_s_idx),
        n_fluid_all_dofs=nf_all,
        n_fluid_dofs=len(free_p_idx),
        solid_cells=solid_cells,
        fluid_cells=fluid_cells,
        cell_tag_to_region=cell_tag_to_region,
        observable=obs,
        sensor_coords=sensor_coords,
        sensor_x=sensor_x,
        sensor_y=sensor_y,
        sensor_region=sensor_reg,
        load_y=load_y,
        source_facets=source_facets,
        source_cells=source_cells,
    )
    model.dim = 3  # type: ignore[attr-defined]
    model.sensor_z = sensor_z  # type: ignore[attr-defined]
    return model


def assemble_unstructured_operators_3d(model: UnstructuredWaveModel) -> SparseWaveOperators:
    """Assemble full and free-DOF 3D :class:`SparseWaveOperators` for ``model``."""
    from wavesimfem.sparse_ops import SparseWaveOperators

    region_tags = {reg["name"]: tag for tag, reg in model.cell_tag_to_region.items()}
    sponge_eval, sponge_tags = _build_sponge_evaluator_3d(
        model.spec.sponge, model.mesh, region_tags
    )

    M_s_full, M_s_lump_full, K_s_full, D_s_full, elem_bk_s, elem_bd_s = _assemble_solid_matrices_3d(
        model, sponge_eval, sponge_tags
    )
    M_p_full, M_p_lump_full, K_p_full, D_p_full, elem_bk_p, elem_bd_p = _assemble_fluid_matrices_3d(
        model, sponge_eval, sponge_tags
    )
    C_full = _assemble_curved_interface_coupling_3d(model)

    fs = model.free_s_idx
    fp = model.free_p_idx

    if len(fs) == model.n_solid_all_dofs:
        M_s, K_s, D_s = M_s_full, K_s_full, D_s_full
        M_s_lump = M_s_lump_full
    else:
        M_s = M_s_full[fs][:, fs].tocsr()
        K_s = K_s_full[fs][:, fs].tocsr()
        D_s = D_s_full[fs][:, fs].tocsr()
        M_s_lump = M_s_lump_full[fs].copy()

    if len(fp) == model.n_fluid_all_dofs:
        M_p, K_p, D_p = M_p_full, K_p_full, D_p_full
        M_p_lump = M_p_lump_full
    else:
        M_p = M_p_full[fp][:, fp].tocsr()
        K_p = K_p_full[fp][:, fp].tocsr()
        D_p = D_p_full[fp][:, fp].tocsr()
        M_p_lump = M_p_lump_full[fp].copy()

    if C_full.nnz > 0:
        C_s = C_full if len(fs) == model.n_solid_all_dofs else C_full[fs, :]
        C = (C_s if len(fp) == model.n_fluid_all_dofs else C_s[:, fp]).tocsr()
        C.eliminate_zeros()
    else:
        C = sp.csr_matrix((model.n_solid_dofs, model.n_fluid_dofs), dtype=np.float64)

    F_s_vec, F_p0_vec, F_p_ddp_vec, F_p_dp_vec, pres_vec = _assemble_unstructured_forcing_3d(
        model, M_p_full, K_p_full, D_p_full, C_full
    )
    (
        S_disp,
        S_vel,
        S_pres,
        S_pvel_x,
        S_pvel_y,
        S_pvel_z,
        sens_p_off,
        sens_gx_off,
        sens_gy_off,
        sens_gz_off,
    ) = _assemble_unstructured_sensors_3d(model, pres_vec)

    return SparseWaveOperators(
        model=model,  # type: ignore[arg-type]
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
        free_p_idx=fp,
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
        S_pvel_z=S_pvel_z,
        sens_pres_val=sens_p_off,
        sens_pres_grad_x=sens_gx_off,
        sens_pres_grad_y=sens_gy_off,
        sens_pres_grad_z=sens_gz_off,
        x_coords=np.zeros(0, dtype=np.float64),
        y_solid=np.zeros(0, dtype=np.float64),
        y_fluid=np.zeros(0, dtype=np.float64),
        z_coords=np.zeros(0, dtype=np.float64),
        dim=3,
        element_bounds={
            "stiffness_solid": elem_bk_s,
            "damping_solid": elem_bd_s,
            "stiffness_fluid": elem_bk_p,
            "damping_fluid": elem_bd_p,
        },
    )


def assemble_unstructured_region_basis_3d(
    model: UnstructuredWaveModel,
    *,
    parameterization: str = "scalar",
) -> Any:
    """Assemble per-region 3D operator basis for :class:`~wavesimfem.autograd.DifferentiableWaveSolver`.

    ``parameterization`` controls how many stiffness basis CSR matrices are
    assembled per solid region so isotropic/scalar 3D FWI never allocates 21 CSR
    matrices unnecessarily:
      * ``"scalar"``: 0 extra unit matrices (uses baseline ``K`` & ``D_ksponge``)
      * ``"isotropic"``: 2 unit matrices for Lamé ``(lambda, mu)``
      * ``"voigt"``: 21 unit matrices for the full 3D IEEE-176 Voigt upper triangle
    """
    from wavesimfem.sparse_ops import FluidRegionBasis, RegionOperatorBasis, SolidRegionBasis

    param = str(parameterization).strip().lower()
    if param not in ("scalar", "isotropic", "voigt"):
        raise ValueError(
            f"3D parameterization must be 'scalar', 'isotropic', or 'voigt', got {param!r}"
        )

    ops = assemble_unstructured_operators_3d(model)
    mesh = model.mesh
    ct = mesh.cell_type
    lumping = _resolve_lumping_3d(ct, model.spec.lumping)

    xi_k, eta_k, zeta_k, w_k = reference_quadrature_3d(ct, for_mass=False)
    N_k, dN_xi_k, dN_eta_k, dN_zeta_k = eval_reference_basis_3d(ct, xi_k, eta_k, zeta_k)
    n_loc = N_k.shape[1]

    if ct == "tet15":
        xi_m, eta_m, zeta_m, w_m = reference_quadrature_3d(ct, for_mass=True)
        N_m, dN_xi_m, dN_eta_m, dN_zeta_m = eval_reference_basis_3d(ct, xi_m, eta_m, zeta_m)
    else:
        w_m, N_m, dN_xi_m, dN_eta_m, dN_zeta_m = w_k, N_k, dN_xi_k, dN_eta_k, dN_zeta_k

    if ct.startswith("hex") and lumping == "gll":
        xi_nod, eta_nod, zeta_nod, w_nod = _hex_gll_nodes_weights_3d(ct)
        _, dxi_nod, deta_nod, dzeta_nod = eval_reference_basis_3d(ct, xi_nod, eta_nod, zeta_nod)
    elif ct == "tet15" and lumping == "cjt":
        xi_nod, eta_nod, zeta_nod, w_nod = _tet15_cjt_nodes_weights()
        _, dxi_nod, deta_nod, dzeta_nod = eval_reference_basis_3d(ct, xi_nod, eta_nod, zeta_nod)
    else:
        w_nod = dxi_nod = deta_nod = dzeta_nod = None

    region_tags = {reg["name"]: tag for tag, reg in model.cell_tag_to_region.items()}
    sponge_eval, sponge_region_tags = _build_sponge_evaluator_3d(
        model.spec.sponge, model.mesh, region_tags
    )
    alpha_sp = float(model.cfg["absorb_alpha"])
    beta_sp = float(model.cfg["absorb_beta"])

    if param == "voigt":
        basis_mats = tuple(voigt21_to_matrix(np.eye(21)[c]) for c in range(21))
    elif param == "isotropic":
        basis_mats = (
            lame_voigt_3d(1.0, 0.0),
            lame_voigt_3d(0.0, 1.0),
        )
    else:
        basis_mats = ()
    n_basis = len(basis_mats)

    fs = model.free_s_idx
    fp = model.free_p_idx
    ns_all = model.n_solid_all_dofs
    nf_all = model.n_fluid_all_dofs
    ns = model.n_solid_dofs
    np_ = model.n_fluid_dofs
    chunk_size = 256 if n_loc >= 15 else 512

    def _slice_s(mat: sp.csr_matrix | None) -> sp.csr_matrix:
        if mat is None or mat.nnz == 0:
            return sp.csr_matrix((ns, ns), dtype=np.float64)
        out = mat[fs, :][:, fs].tocsr() if ns != ns_all else mat.tocsr()
        out.eliminate_zeros()
        return out

    def _slice_p(mat: sp.csr_matrix | None) -> sp.csr_matrix:
        if mat is None or mat.nnz == 0:
            return sp.csr_matrix((np_, np_), dtype=np.float64)
        out = mat[fp, :][:, fp].tocsr() if np_ != nf_all else mat.tocsr()
        out.eliminate_zeros()
        return out

    solid_present = (
        set(map(int, np.unique(mesh.cell_tags[model.solid_cells])))
        if len(model.solid_cells)
        else set()
    )
    fluid_present = (
        set(map(int, np.unique(mesh.cell_tags[model.fluid_cells])))
        if len(model.fluid_cells)
        else set()
    )
    solid_tags = [tag for tag in model.cell_tag_to_region if tag in solid_present]
    fluid_tags = [tag for tag in model.cell_tag_to_region if tag in fluid_present]

    solid_regions: list[SolidRegionBasis] = []
    for tag in solid_tags:
        reg = model.cell_tag_to_region[int(tag)]
        rho = float(reg["rho"])
        D_mat = _region_elastic_6x6(reg)
        D_base = np.array(
            [D_mat[r, c] for r in range(6) for c in range(r, 6)],
            dtype=np.float64,
        )
        Dv_mat = _region_visco_6x6(reg)
        has_visco = Dv_mat is not None and bool(np.any(Dv_mat != 0.0))
        allow_sponge = (not sponge_region_tags) or (int(tag) in sponge_region_tags)

        m_lump_node = np.zeros(len(model.solid_node_ids), dtype=np.float64)
        K_r: sp.csr_matrix | None = None
        K_b: list[sp.csr_matrix | None] = [None] * n_basis
        D_visc_r: sp.csr_matrix | None = None
        D_ms_r: sp.csr_matrix | None = None
        D_ks_r: sp.csr_matrix | None = None
        D_ksb: list[sp.csr_matrix | None] = [None] * n_basis

        c_indices = model.solid_cells[mesh.cell_tags[model.solid_cells] == tag]
        for start in range(0, len(c_indices), chunk_size):
            batch = c_indices[start : start + chunk_size]
            E = len(batch)
            g_nodes = mesh.cells[batch]
            s_nodes = model.global_to_solid[g_nodes]
            coords_e = mesh.nodes[g_nodes]

            detJ_k, inv_jt_k = _element_jacobians_3d(coords_e, dN_xi_k, dN_eta_k, dN_zeta_k)
            dN_dx, dN_dy, dN_dz = _phys_grads_3d(dN_xi_k, dN_eta_k, dN_zeta_k, inv_jt_k)
            wdet_k = detJ_k * w_k[None, :]
            if ct == "tet15":
                detJ_m, _ = _element_jacobians_3d(coords_e, dN_xi_m, dN_eta_m, dN_zeta_m)
                wdet_m = detJ_m * w_m[None, :]
            else:
                wdet_m = wdet_k

            if lumping in ("gll", "cjt"):
                assert w_nod is not None and dxi_nod is not None
                assert deta_nod is not None and dzeta_nod is not None
                detJ_nod, _ = _element_jacobians_3d(coords_e, dxi_nod, deta_nod, dzeta_nod)
                ml_e = rho * detJ_nod * w_nod[None, :]
            elif lumping == "row_sum":
                Me_s = np.einsum("eq,qa,qb->eab", rho * wdet_m, N_m, N_m)
                ml_e = np.sum(Me_s, axis=2)
            else:
                Me_s = np.einsum("eq,qa,qb->eab", rho * wdet_m, N_m, N_m)
                m_tot = np.sum(Me_s, axis=(1, 2))
                m_diag = np.diagonal(Me_s, axis1=1, axis2=2)
                ml_e = m_diag * (m_tot / np.sum(m_diag, axis=1))[:, None]
            np.add.at(m_lump_node, s_nodes, ml_e)

            B = np.zeros((E, len(w_k), 6, 3 * n_loc), dtype=np.float64)
            B[:, :, 0, 0::3] = dN_dx
            B[:, :, 1, 1::3] = dN_dy
            B[:, :, 2, 2::3] = dN_dz
            B[:, :, 3, 1::3] = dN_dz
            B[:, :, 3, 2::3] = dN_dy
            B[:, :, 4, 0::3] = dN_dz
            B[:, :, 4, 2::3] = dN_dx
            B[:, :, 5, 0::3] = dN_dy
            B[:, :, 5, 1::3] = dN_dx

            dofs = np.empty((E, 3 * n_loc), dtype=np.int64)
            dofs[:, 0::3] = 3 * s_nodes
            dofs[:, 1::3] = 3 * s_nodes + 1
            dofs[:, 2::3] = 3 * s_nodes + 2
            rr = np.repeat(dofs, 3 * n_loc, axis=1).ravel()
            cc = np.tile(dofs, (1, 3 * n_loc)).ravel()

            DB = np.einsum("ij,eqja->eqia", D_mat, B)
            Ke = np.einsum("eq,eqia,eqib->eab", wdet_k, B, DB)
            kc = sp.coo_matrix((Ke.ravel(), (rr, cc)), shape=(ns_all, ns_all)).tocsr()
            K_r = kc if K_r is None else K_r + kc

            for c in range(n_basis):
                DBc = np.einsum("ij,eqja->eqia", basis_mats[c], B)
                Kec = np.einsum("eq,eqia,eqib->eab", wdet_k, B, DBc)
                kcc = sp.coo_matrix((Kec.ravel(), (rr, cc)), shape=(ns_all, ns_all)).tocsr()
                K_b[c] = kcc if K_b[c] is None else K_b[c] + kcc

            if has_visco and Dv_mat is not None:
                DvB = np.einsum("ij,eqja->eqia", Dv_mat, B)
                Dve = np.einsum("eq,eqia,eqib->eab", wdet_k, B, DvB)
                dc = sp.coo_matrix((Dve.ravel(), (rr, cc)), shape=(ns_all, ns_all)).tocsr()
                D_visc_r = dc if D_visc_r is None else D_visc_r + dc

            g_k = (
                sponge_eval(np.einsum("qa,ead->eqd", N_k, coords_e))
                if allow_sponge
                else np.zeros((E, len(w_k)), dtype=np.float64)
            )
            g_m = (
                sponge_eval(np.einsum("qa,ead->eqd", N_m, coords_e))
                if (allow_sponge and ct == "tet15")
                else g_k
            )
            if np.any(g_k != 0.0) or np.any(g_m != 0.0):
                if alpha_sp > 0.0:
                    De_m = np.einsum("eq,qa,qb->eab", alpha_sp * rho * g_m * wdet_m, N_m, N_m)
                    s_rr = np.repeat(s_nodes, n_loc, axis=1).ravel()
                    s_cc = np.tile(s_nodes, (1, n_loc)).ravel()
                    mf = De_m.ravel()
                    dmc = sp.coo_matrix(
                        (
                            np.concatenate([mf, mf, mf]),
                            (
                                np.concatenate([3 * s_rr, 3 * s_rr + 1, 3 * s_rr + 2]),
                                np.concatenate([3 * s_cc, 3 * s_cc + 1, 3 * s_cc + 2]),
                            ),
                        ),
                        shape=(ns_all, ns_all),
                    ).tocsr()
                    D_ms_r = dmc if D_ms_r is None else D_ms_r + dmc
                if beta_sp > 0.0:
                    De_k = np.einsum("eq,eqia,eqib->eab", beta_sp * g_k * wdet_k, B, DB)
                    dkc = sp.coo_matrix((De_k.ravel(), (rr, cc)), shape=(ns_all, ns_all)).tocsr()
                    D_ks_r = dkc if D_ks_r is None else D_ks_r + dkc
                    for c in range(n_basis):
                        DBc = np.einsum("ij,eqja->eqia", basis_mats[c], B)
                        De_kc = np.einsum("eq,eqia,eqib->eab", beta_sp * g_k * wdet_k, B, DBc)
                        dkcc = sp.coo_matrix(
                            (De_kc.ravel(), (rr, cc)), shape=(ns_all, ns_all)
                        ).tocsr()
                        D_ksb[c] = dkcc if D_ksb[c] is None else D_ksb[c] + dkcc

        M_L_full = np.repeat(m_lump_node, 3)
        M_L_r = M_L_full[fs].copy() if ns != ns_all else M_L_full
        D_ks_sliced = _slice_s(D_ks_r)
        solid_regions.append(
            SolidRegionBasis(
                name=str(reg.get("name", f"solid_{int(tag)}")),
                M_L=M_L_r,
                K=_slice_s(K_r),
                D_base=D_base,
                K_voigt_unit=tuple(_slice_s(m) for m in K_b),
                D_visc=_slice_s(D_visc_r),
                D_msponge=_slice_s(D_ms_r),
                D_ksponge=D_ks_sliced,
                D_ksponge_voigt_unit=(
                    tuple(_slice_s(m) for m in D_ksb)
                    if (D_ks_sliced.nnz > 0 and n_basis > 0)
                    else None
                ),
            )
        )

    # Radiation BCs grouped by adjacent fluid cell tag
    rad_by_tag: dict[int, sp.csr_matrix] = {}
    if fluid_tags:
        facet_type, _, n_fn = _facet_cell_type_for_3d(ct)
        xi_2d, eta_2d, w_2d = reference_quadrature(facet_type)
        N_2d, dN_xi_2d, dN_eta_2d = eval_reference_basis(facet_type, xi_2d, eta_2d)
        for bc in model.spec.fluid_boundaries:
            if bc.kind != "radiation":
                continue
            f_idx = mesh.facet_indices(bc.physical_group)
            if len(f_idx) == 0:
                continue
            facets = mesh.facets[f_idx]
            adj_cells = _facet_adjacent_cells_3d(mesh, facets, model.fluid_cells)
            valid = adj_cells >= 0
            if not np.any(valid):
                continue
            facets = facets[valid]
            adj_cells = adj_cells[valid]
            adj_tags = mesh.cell_tags[adj_cells]
            for tag in np.unique(adj_tags):
                mask = adj_tags == tag
                ft = facets[mask]
                reg = model.cell_tag_to_region[int(tag)]
                inv_zc = 1.0 / (float(reg["rho"]) * float(reg.get("c_fluid", reg.get("c_L"))))
                f_nodes = model.global_to_fluid[ft]
                dA, _ = _facet_surface_metrics(mesh.nodes[ft], dN_xi_2d, dN_eta_2d)
                De_rad = np.einsum("eq,qa,qb->eab", inv_zc * dA * w_2d[None, :], N_2d, N_2d)
                rr = np.repeat(f_nodes, n_fn, axis=1).ravel()
                cc = np.tile(f_nodes, (1, n_fn)).ravel()
                d_chunk = sp.coo_matrix((De_rad.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
                d_chunk.eliminate_zeros()
                t_int = int(tag)
                rad_by_tag[t_int] = (
                    d_chunk if t_int not in rad_by_tag else rad_by_tag[t_int] + d_chunk
                )

    fluid_regions: list[FluidRegionBasis] = []
    for tag in fluid_tags:
        reg = model.cell_tag_to_region[int(tag)]
        inv_K = 1.0 / float(reg["K"])
        inv_rho = 1.0 / float(reg["rho"])
        allow_sponge = (not sponge_region_tags) or (int(tag) in sponge_region_tags)

        m_lump = np.zeros(nf_all, dtype=np.float64)
        K_r = None
        D_ms_r = None
        D_ks_r = None

        c_indices = model.fluid_cells[mesh.cell_tags[model.fluid_cells] == tag]
        for start in range(0, len(c_indices), chunk_size):
            batch = c_indices[start : start + chunk_size]
            g_nodes = mesh.cells[batch]
            f_nodes = model.global_to_fluid[g_nodes]
            coords_e = mesh.nodes[g_nodes]
            detJ_k, inv_jt_k = _element_jacobians_3d(coords_e, dN_xi_k, dN_eta_k, dN_zeta_k)
            dN_dx, dN_dy, dN_dz = _phys_grads_3d(dN_xi_k, dN_eta_k, dN_zeta_k, inv_jt_k)
            wdet_k = detJ_k * w_k[None, :]
            if ct == "tet15":
                detJ_m, _ = _element_jacobians_3d(coords_e, dN_xi_m, dN_eta_m, dN_zeta_m)
                wdet_m = detJ_m * w_m[None, :]
            else:
                wdet_m = wdet_k

            Ke = (
                np.einsum("eq,eqa,eqb->eab", inv_rho * wdet_k, dN_dx, dN_dx)
                + np.einsum("eq,eqa,eqb->eab", inv_rho * wdet_k, dN_dy, dN_dy)
                + np.einsum("eq,eqa,eqb->eab", inv_rho * wdet_k, dN_dz, dN_dz)
            )
            if lumping in ("gll", "cjt"):
                assert w_nod is not None and dxi_nod is not None
                assert deta_nod is not None and dzeta_nod is not None
                detJ_nod, _ = _element_jacobians_3d(coords_e, dxi_nod, deta_nod, dzeta_nod)
                ml_e = inv_K * detJ_nod * w_nod[None, :]
            elif lumping == "row_sum":
                Me = np.einsum("eq,qa,qb->eab", inv_K * wdet_m, N_m, N_m)
                ml_e = np.sum(Me, axis=2)
            else:
                Me = np.einsum("eq,qa,qb->eab", inv_K * wdet_m, N_m, N_m)
                m_tot = np.sum(Me, axis=(1, 2))
                m_diag = np.diagonal(Me, axis1=1, axis2=2)
                ml_e = m_diag * (m_tot / np.sum(m_diag, axis=1))[:, None]
            np.add.at(m_lump, f_nodes, ml_e)

            rr = np.repeat(f_nodes, n_loc, axis=1).ravel()
            cc = np.tile(f_nodes, (1, n_loc)).ravel()
            kc = sp.coo_matrix((Ke.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
            K_r = kc if K_r is None else K_r + kc

            g_k = (
                sponge_eval(np.einsum("qa,ead->eqd", N_k, coords_e))
                if allow_sponge
                else np.zeros((len(batch), len(w_k)), dtype=np.float64)
            )
            g_m = (
                sponge_eval(np.einsum("qa,ead->eqd", N_m, coords_e))
                if (allow_sponge and ct == "tet15")
                else g_k
            )
            if np.any(g_k != 0.0) or np.any(g_m != 0.0):
                if alpha_sp > 0.0:
                    Dem = np.einsum("eq,qa,qb->eab", alpha_sp * inv_K * g_m * wdet_m, N_m, N_m)
                    dmc = sp.coo_matrix((Dem.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
                    D_ms_r = dmc if D_ms_r is None else D_ms_r + dmc
                if beta_sp > 0.0:
                    gw = beta_sp * inv_rho * g_k * wdet_k
                    Dek = (
                        np.einsum("eq,eqa,eqb->eab", gw, dN_dx, dN_dx)
                        + np.einsum("eq,eqa,eqb->eab", gw, dN_dy, dN_dy)
                        + np.einsum("eq,eqa,eqb->eab", gw, dN_dz, dN_dz)
                    )
                    dkc = sp.coo_matrix((Dek.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
                    D_ks_r = dkc if D_ks_r is None else D_ks_r + dkc

        M_L_r = m_lump[fp].copy() if np_ != nf_all else m_lump
        fluid_regions.append(
            FluidRegionBasis(
                name=str(reg.get("name", f"fluid_{int(tag)}")),
                M_L=M_L_r,
                K=_slice_p(K_r),
                D_msponge=_slice_p(D_ms_r),
                D_ksponge=_slice_p(D_ks_r),
                D_rad=_slice_p(rad_by_tag.get(int(tag))),
            )
        )

    sens_f_idx: int | None = None
    sens_f_indices: tuple[int, ...] | None = None
    if model.observable == "particle_velocity" and fluid_regions:
        name_to_fidx = {fr.name: i for i, fr in enumerate(fluid_regions)}
        s_names = getattr(model, "sensor_regions", None)
        if s_names is not None and len(s_names) == len(model.sensor_x):
            if len(s_names) == 0:
                sens_f_indices = ()
            elif all(name in name_to_fidx for name in s_names):
                sens_f_indices = tuple(name_to_fidx[name] for name in s_names)
                if len(set(sens_f_indices)) == 1:
                    sens_f_idx = sens_f_indices[0]
        elif model.sensor_region is not None:
            s_name = model.sensor_region.get("name")
            if s_name in name_to_fidx:
                sens_f_idx = name_to_fidx[s_name]
                sens_f_indices = (sens_f_idx,) * len(model.sensor_x)

    return RegionOperatorBasis(
        ops=ops,
        solid_regions=tuple(solid_regions),
        fluid_regions=tuple(fluid_regions),
        sensor_fluid_region_idx=sens_f_idx,
        sensor_fluid_region_indices=sens_f_indices,
    )
