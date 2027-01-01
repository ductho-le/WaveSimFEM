"""2D isoparametric reference elements, quadrature, topology, and source helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from wavesimfem._unstructured.types import (
    _BoundaryQuadRule,
    _DimOps,
    _NodalQuadRule,
    _VolumeQuadRule,
)
from wavesimfem.errors import MeshError
from wavesimfem.meshing import UnstructuredMesh

# ---------------------------------------------------------------------------
# Reference Elements & Quadrature Rules (Exact Gmsh 4.15.2 Node Ordering)
# ---------------------------------------------------------------------------
_QUAD9_GRID_POS = (
    (-1, -1),
    (1, -1),
    (1, 1),
    (-1, 1),
    (0, -1),
    (1, 0),
    (0, 1),
    (-1, 0),
    (0, 0),
)
_QUAD9_GLL_WEIGHTS_1D = {-1: 1.0 / 3.0, 0: 4.0 / 3.0, 1: 1.0 / 3.0}


def eval_reference_basis(
    cell_type: str, xi: np.ndarray, eta: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 2D reference basis ``(N, dN_dxi, dN_deta)`` at ``(xi, eta)``.

    Returns arrays of shape ``(*xi.shape, n_loc)`` matching exact Gmsh local
    node ordering for ``quad4``, ``quad9``, ``tri3``, ``tri6``, and ``tri7``.
    """
    xi = np.asarray(xi, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)

    if cell_type == "quad4":
        xm, xp = 1.0 - xi, 1.0 + xi
        em, ep = 1.0 - eta, 1.0 + eta
        N = 0.25 * np.stack([xm * em, xp * em, xp * ep, xm * ep], axis=-1)
        dN_xi = 0.25 * np.stack([-em, em, ep, -ep], axis=-1)
        dN_eta = 0.25 * np.stack([-xm, -xp, xp, xm], axis=-1)
        return N, dN_xi, dN_eta

    if cell_type == "quad9":
        # 1D quadratic Lagrange on {-1, 0, +1}
        lx = {-1: 0.5 * xi * (xi - 1.0), 0: 1.0 - xi * xi, 1: 0.5 * xi * (xi + 1.0)}
        dlx = {-1: xi - 0.5, 0: -2.0 * xi, 1: xi + 0.5}
        ly = {-1: 0.5 * eta * (eta - 1.0), 0: 1.0 - eta * eta, 1: 0.5 * eta * (eta + 1.0)}
        dly = {-1: eta - 0.5, 0: -2.0 * eta, 1: eta + 0.5}
        N = np.stack([lx[i] * ly[j] for i, j in _QUAD9_GRID_POS], axis=-1)
        dN_xi = np.stack([dlx[i] * ly[j] for i, j in _QUAD9_GRID_POS], axis=-1)
        dN_eta = np.stack([lx[i] * dly[j] for i, j in _QUAD9_GRID_POS], axis=-1)
        return N, dN_xi, dN_eta

    if cell_type == "tri3":
        l0 = 1.0 - xi - eta
        ones = np.ones_like(xi)
        zeros = np.zeros_like(xi)
        N = np.stack([l0, xi, eta], axis=-1)
        dN_xi = np.stack([-ones, ones, zeros], axis=-1)
        dN_eta = np.stack([-ones, zeros, ones], axis=-1)
        return N, dN_xi, dN_eta

    if cell_type == "tri6":
        l0 = 1.0 - xi - eta
        l1 = xi
        l2 = eta
        N = np.stack(
            [
                l0 * (2.0 * l0 - 1.0),
                l1 * (2.0 * l1 - 1.0),
                l2 * (2.0 * l2 - 1.0),
                4.0 * l0 * l1,
                4.0 * l1 * l2,
                4.0 * l2 * l0,
            ],
            axis=-1,
        )
        dN_xi = np.stack(
            [
                1.0 - 4.0 * l0,
                4.0 * l1 - 1.0,
                np.zeros_like(xi),
                4.0 * (l0 - l1),
                4.0 * l2,
                -4.0 * l2,
            ],
            axis=-1,
        )
        dN_eta = np.stack(
            [
                1.0 - 4.0 * l0,
                np.zeros_like(xi),
                4.0 * l2 - 1.0,
                -4.0 * l1,
                4.0 * l1,
                4.0 * (l0 - l2),
            ],
            axis=-1,
        )
        return N, dN_xi, dN_eta

    if cell_type == "tri7":
        l0 = 1.0 - xi - eta
        l1 = xi
        l2 = eta
        b = 27.0 * l0 * l1 * l2
        db_xi = 27.0 * l2 * (l0 - l1)
        db_eta = 27.0 * l1 * (l0 - l2)
        c_v = 1.0 / 9.0
        c_e = 4.0 / 9.0
        N = np.stack(
            [
                l0 * (2.0 * l0 - 1.0) + c_v * b,
                l1 * (2.0 * l1 - 1.0) + c_v * b,
                l2 * (2.0 * l2 - 1.0) + c_v * b,
                4.0 * l0 * l1 - c_e * b,
                4.0 * l1 * l2 - c_e * b,
                4.0 * l2 * l0 - c_e * b,
                b,
            ],
            axis=-1,
        )
        dN_xi = np.stack(
            [
                1.0 - 4.0 * l0 + c_v * db_xi,
                4.0 * l1 - 1.0 + c_v * db_xi,
                c_v * db_xi,
                4.0 * (l0 - l1) - c_e * db_xi,
                4.0 * l2 - c_e * db_xi,
                -4.0 * l2 - c_e * db_xi,
                db_xi,
            ],
            axis=-1,
        )
        dN_eta = np.stack(
            [
                1.0 - 4.0 * l0 + c_v * db_eta,
                c_v * db_eta,
                4.0 * l2 - 1.0 + c_v * db_eta,
                -4.0 * l1 - c_e * db_eta,
                4.0 * l1 - c_e * db_eta,
                4.0 * (l0 - l2) - c_e * db_eta,
                db_eta,
            ],
            axis=-1,
        )
        return N, dN_xi, dN_eta

    raise MeshError(f"Unsupported 2D cell_type {cell_type!r}")


def _eval_edge_basis_1d(degree: int, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 1D Gmsh edge basis ``(N, dN_dxi)`` on ``[-1, 1]`` (line2 or line3)."""
    xi = np.asarray(xi, dtype=np.float64)
    if degree == 1:
        N = np.stack([0.5 * (1.0 - xi), 0.5 * (1.0 + xi)], axis=-1)
        dN = np.stack([-0.5 * np.ones_like(xi), 0.5 * np.ones_like(xi)], axis=-1)
        return N, dN
    if degree == 2:
        # Gmsh line3 node order: [-1, +1, 0]
        N = np.stack(
            [0.5 * xi * (xi - 1.0), 0.5 * xi * (xi + 1.0), 1.0 - xi * xi],
            axis=-1,
        )
        dN = np.stack([xi - 0.5, xi + 0.5, -2.0 * xi], axis=-1)
        return N, dN
    raise MeshError(f"Unsupported edge degree {degree}")


def reference_quadrature(cell_type: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return accurate 2D Gauss quadrature ``(xi, eta, weights)`` for ``cell_type``."""
    if cell_type == "quad4":
        p1, w1 = leggauss(3)
        xi, eta = np.meshgrid(p1, p1, indexing="ij")
        w = np.outer(w1, w1).ravel()
        return xi.ravel(), eta.ravel(), w

    if cell_type == "quad9":
        p1, w1 = leggauss(5)
        xi, eta = np.meshgrid(p1, p1, indexing="ij")
        w = np.outer(w1, w1).ravel()
        return xi.ravel(), eta.ravel(), w

    if cell_type in ("tri3", "tri6"):
        # 7-point degree-5 Dunavant rule on the unit reference triangle (area = 1/2)
        a1 = 0.05971587178976982
        b1 = 0.47014206410511509
        a2 = 0.79742698535308732
        b2 = 0.10128650732345633
        xi = np.array([1.0 / 3.0, a1, b1, b1, a2, b2, b2], dtype=np.float64)
        eta = np.array([1.0 / 3.0, b1, a1, b1, b2, a2, b2], dtype=np.float64)
        w = 0.5 * np.array(
            [
                0.225,
                0.13239415278850618,
                0.13239415278850618,
                0.13239415278850618,
                0.12593918054482715,
                0.12593918054482715,
                0.12593918054482715,
            ],
            dtype=np.float64,
        )
        return xi, eta, w

    if cell_type == "tri7":
        # 12-point degree-6 Dunavant rule on the unit reference triangle (exact for P6, covers b^2)
        a1, b1, wt1 = 0.87382197101701919, 0.063089014491490431, 0.050844906370189964
        a2, b2, wt2 = 0.50142650965808411, 0.24928674517095797, 0.11678627572630296
        c1, c2, c3, wt3 = (
            0.63650249912140777,
            0.31035245103374437,
            0.053145049844847858,
            0.082851075618420186,
        )
        xi = np.array([a1, b1, b1, a2, b2, b2, c1, c2, c1, c3, c2, c3], dtype=np.float64)
        eta = np.array([b1, a1, b1, b2, a2, b2, c2, c1, c3, c1, c3, c2], dtype=np.float64)
        w = 0.5 * np.array(
            [wt1, wt1, wt1, wt2, wt2, wt2, wt3, wt3, wt3, wt3, wt3, wt3],
            dtype=np.float64,
        )
        return xi, eta, w

    raise MeshError(f"Unsupported 2D cell_type {cell_type!r}")


def _quad_gll_nodes_weights(cell_type: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return GLL nodal quadrature ``(xi, eta, w)`` aligned 1-to-1 with local quad nodes."""
    if cell_type == "quad4":
        xi = np.array([-1.0, 1.0, 1.0, -1.0], dtype=np.float64)
        eta = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)
        w = np.ones(4, dtype=np.float64)
        return xi, eta, w
    if cell_type == "quad9":
        xi = np.array([float(i) for i, _ in _QUAD9_GRID_POS], dtype=np.float64)
        eta = np.array([float(j) for _, j in _QUAD9_GRID_POS], dtype=np.float64)
        w = np.array(
            [_QUAD9_GLL_WEIGHTS_1D[i] * _QUAD9_GLL_WEIGHTS_1D[j] for i, j in _QUAD9_GRID_POS],
            dtype=np.float64,
        )
        return xi, eta, w
    raise MeshError(f"GLL nodal quadrature only applies to quads, got {cell_type!r}")


def _tri7_cjt_nodes_weights() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return P3-exact CJT nodal quadrature ``(xi, eta, w)`` aligned with local ``tri7`` nodes."""
    xi = np.array([0.0, 1.0, 0.0, 0.5, 0.5, 0.0, 1.0 / 3.0], dtype=np.float64)
    eta = np.array([0.0, 0.0, 1.0, 0.0, 0.5, 0.5, 1.0 / 3.0], dtype=np.float64)
    w = 0.5 * np.array([3.0, 3.0, 3.0, 8.0, 8.0, 8.0, 27.0], dtype=np.float64) / 60.0
    return xi, eta, w


def _enrich_tri6_to_tri7(mesh: UnstructuredMesh) -> UnstructuredMesh:
    """Append one curved isoparametric centroid node per ``tri6`` cell to form ``tri7``."""
    if mesh.cell_type != "tri6":
        raise MeshError(f"_enrich_tri6_to_tri7 expects cell_type='tri6', got {mesh.cell_type!r}")
    c_xy = mesh.nodes[mesh.cells]  # (E, 6, 2)
    x6 = (-1.0 / 9.0) * (c_xy[:, 0] + c_xy[:, 1] + c_xy[:, 2]) + (4.0 / 9.0) * (
        c_xy[:, 3] + c_xy[:, 4] + c_xy[:, 5]
    )
    n_old = mesh.n_nodes
    new_ids = np.arange(n_old, n_old + mesh.n_cells, dtype=np.int64)
    nodes_7 = np.ascontiguousarray(np.vstack([mesh.nodes, x6]), dtype=np.float64)
    cells_7 = np.ascontiguousarray(np.column_stack([mesh.cells, new_ids]), dtype=np.int64)
    bbox = (
        float(np.min(nodes_7[:, 0])),
        float(np.max(nodes_7[:, 0])),
        float(np.min(nodes_7[:, 1])),
        float(np.max(nodes_7[:, 1])),
    )
    quality_7 = replace(mesh.quality, cell_type="tri7", n_nodes=len(nodes_7), bbox=bbox)
    return replace(mesh, nodes=nodes_7, cell_type="tri7", cells=cells_7, quality=quality_7)


# ---------------------------------------------------------------------------
# Topological Curved 1D Edge Discovery & Normal Computation in 2D
# ---------------------------------------------------------------------------
def _cell_local_edges(cell_type: str) -> tuple[tuple[int, ...], ...]:
    """Return local node index tuples for each edge in canonical Gmsh order."""
    if cell_type == "quad4":
        return ((0, 1), (1, 2), (2, 3), (3, 0))
    if cell_type == "quad9":
        return ((0, 1, 4), (1, 2, 5), (2, 3, 6), (3, 0, 7))
    if cell_type == "tri3":
        return ((0, 1), (1, 2), (2, 0))
    if cell_type in ("tri6", "tri7"):
        return ((0, 1, 3), (1, 2, 4), (2, 0, 5))
    raise MeshError(f"Unsupported cell_type {cell_type!r}")


def _build_cell_edge_index(
    mesh: UnstructuredMesh, cell_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a sorted packed-key edge table ``(keys, cell_ids, edge_nodes)`` for ``cell_indices``."""
    n_edge = 2 if mesh.degree == 1 else 3
    if len(cell_indices) == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty((0, n_edge), dtype=np.int64),
        )
    local_edges = np.asarray(_cell_local_edges(mesh.cell_type), dtype=np.int64)
    n_le = len(local_edges)
    sub = mesh.cells[cell_indices]  # (E, n_loc)
    enodes = sub[:, local_edges].reshape(-1, n_edge)  # (E * n_le, n_edge)
    cids = np.repeat(np.asarray(cell_indices, dtype=np.int64), n_le)
    a, b = enodes[:, 0], enodes[:, 1]
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    stride = int(mesh.n_nodes) + 1
    keys = lo * stride + hi
    order = np.argsort(keys, kind="mergesort")
    return keys[order], cids[order], enodes[order]


def _discover_fluid_solid_edges(
    mesh: UnstructuredMesh,
    is_solid_cell: np.ndarray,
    is_fluid_cell: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Find every interior edge shared by one solid cell and one fluid cell."""
    n_edge = 2 if mesh.degree == 1 else 3
    s_keys, s_cids, s_enodes = _build_cell_edge_index(mesh, np.flatnonzero(is_solid_cell))
    f_keys, _, f_enodes = _build_cell_edge_index(mesh, np.flatnonzero(is_fluid_cell))
    if len(s_keys) == 0 or len(f_keys) == 0:
        return np.zeros((0, n_edge), dtype=np.int64), np.zeros(0, dtype=np.int64)
    pos = np.searchsorted(s_keys, f_keys)
    valid = (pos < len(s_keys)) & (s_keys[np.minimum(pos, len(s_keys) - 1)] == f_keys)
    if not np.any(valid):
        return np.zeros((0, n_edge), dtype=np.int64), np.zeros(0, dtype=np.int64)
    hits = pos[valid]
    if mesh.degree == 2 and np.any(s_enodes[hits, 2] != f_enodes[valid, 2]):
        raise MeshError("Nonconforming fluid-solid interface: mismatched mid-edge nodes")
    return np.ascontiguousarray(s_enodes[hits], dtype=np.int64), np.ascontiguousarray(
        s_cids[hits], dtype=np.int64
    )


def _facet_adjacent_cells(
    mesh: UnstructuredMesh,
    facets: np.ndarray,
    allowed_cells: np.ndarray,
) -> np.ndarray:
    """Map each 1D facet in ``facets`` to its adjacent cell index within ``allowed_cells``."""
    if len(facets) == 0:
        return np.empty(0, dtype=np.int64)
    keys, cids, edge_nodes = _build_cell_edge_index(mesh, allowed_cells)
    if len(keys) == 0:
        return np.full(len(facets), -1, dtype=np.int64)
    a, b = facets[:, 0], facets[:, 1]
    fkeys = np.minimum(a, b) * (int(mesh.n_nodes) + 1) + np.maximum(a, b)
    pos = np.searchsorted(keys, fkeys)
    found = (pos < len(keys)) & (keys[np.minimum(pos, len(keys) - 1)] == fkeys)
    out = np.full(len(facets), -1, dtype=np.int64)
    if mesh.degree == 2 and np.any(edge_nodes[pos[found], 2] != facets[found, 2]):
        raise MeshError("Nonconforming boundary facet: mismatched mid-edge nodes")
    out[found] = cids[pos[found]]
    return out


# ---------------------------------------------------------------------------
# Constitutive 3x3 & Jacobian Helpers
# ---------------------------------------------------------------------------
def _voigt_3x3(voigt6: Any) -> np.ndarray:
    c11, c12, c16, c22, c26, c66 = (float(v) for v in voigt6)
    return np.array(
        [[c11, c12, c16], [c12, c22, c26], [c16, c26, c66]],
        dtype=np.float64,
    )


def _region_elastic_3x3(reg: Mapping[str, Any]) -> np.ndarray:
    if "C_mat" in reg:
        return np.asarray(reg["C_mat"], dtype=np.float64)
    if "C" in reg:
        return _voigt_3x3(reg["C"])
    lam = float(reg["lmbda"])
    mu = float(reg["mu"])
    return np.array(
        [[lam + 2.0 * mu, lam, 0.0], [lam, lam + 2.0 * mu, 0.0], [0.0, 0.0, mu]],
        dtype=np.float64,
    )


def _region_visco_3x3(reg: Mapping[str, Any]) -> np.ndarray | None:
    if "Cv_mat" in reg and reg["Cv_mat"] is not None:
        return np.asarray(reg["Cv_mat"], dtype=np.float64)
    if "Cv" in reg and reg["Cv"] is not None:
        return _voigt_3x3(reg["Cv"])
    return None


def _element_jacobians(
    coords_e: np.ndarray,
    dN_xi: np.ndarray,
    dN_eta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(detJ, invJ00, invJ01, invJ10, invJ11)`` each of shape ``(E, Q)``."""
    dx_dxi = np.einsum("qa,ea->eq", dN_xi, coords_e[:, :, 0])
    dx_deta = np.einsum("qa,ea->eq", dN_eta, coords_e[:, :, 0])
    dy_dxi = np.einsum("qa,ea->eq", dN_xi, coords_e[:, :, 1])
    dy_deta = np.einsum("qa,ea->eq", dN_eta, coords_e[:, :, 1])
    detJ = dx_dxi * dy_deta - dx_deta * dy_dxi
    if np.any(~np.isfinite(detJ) | (detJ <= 0.0)):
        raise MeshError(
            f"Non-positive or non-finite isoparametric Jacobian determinant detected "
            f"(min={float(np.min(detJ)):g}). Check mesh element quality or curvature."
        )
    inv_det = 1.0 / detJ
    return detJ, dy_deta * inv_det, -dy_dxi * inv_det, -dx_deta * inv_det, dx_dxi * inv_det


def _phys_grads(
    dN_xi: np.ndarray,
    dN_eta: np.ndarray,
    j00: np.ndarray,
    j01: np.ndarray,
    j10: np.ndarray,
    j11: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(dN_dx, dN_dy)`` of shape ``(E, Q, n_loc)``."""
    dN_dx = j00[:, :, None] * dN_xi[None, :, :] + j01[:, :, None] * dN_eta[None, :, :]
    dN_dy = j10[:, :, None] * dN_xi[None, :, :] + j11[:, :, None] * dN_eta[None, :, :]
    return dN_dx, dN_dy


# ---------------------------------------------------------------------------
# 2D Source Resolution & Point Inversion
# ---------------------------------------------------------------------------
def _source_boundary_group(cfg: Mapping[str, Any]) -> str:
    group = cfg.get("source_physical_group") or cfg.get("source_boundary")
    return "top" if not group or str(group).strip().lower() == "auto" else str(group)


def _nearest_boundary_point(edges: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Project onto straight edges and test all stationary points of curved edges."""
    left, right = edges[:, 0], edges[:, 1]
    chord = right - left
    length_sq = np.einsum("ij,ij->i", chord, chord)
    if np.any(length_sq <= 0.0):
        raise MeshError("Degenerate source boundary edge")
    t = np.clip(np.einsum("ij,ij->i", target - left, chord) / length_sq, 0.0, 1.0)
    projected = left + t[:, None] * chord
    if edges.shape[1] == 2:
        best_linear: np.ndarray = projected[np.argmin(np.sum((projected - target) ** 2, axis=1))]
        return best_linear

    mid = edges[:, 2]
    a = 0.5 * (left + right) - mid
    b = 0.5 * chord
    curved = np.sum(a * a, axis=1) > 1e-26 * length_sq
    for i in np.flatnonzero(curved):
        u, v, w = a[i], b[i], mid[i] - target
        roots = np.roots([2 * (u @ u), 3 * (u @ v), v @ v + 2 * (u @ w), v @ w])
        params = [-1.0, 1.0, *(r.real for r in roots if abs(r.imag) < 1e-10 and abs(r.real) <= 1.0)]
        s = np.asarray(params)[:, None]
        candidates = mid[i] + s * (v + s * u)
        projected[i] = candidates[np.argmin(np.sum((candidates - target) ** 2, axis=1))]
    best: np.ndarray = projected[np.argmin(np.sum((projected - target) ** 2, axis=1))]
    return best


def _resolve_unstructured_source(
    cfg: Mapping[str, Any], mesh: UnstructuredMesh, boundary: np.ndarray | None = None
) -> dict[str, Any]:
    """Resolve one source location and boundary for elimination and assembly alike."""
    resolved = dict(cfg)
    kind = str(cfg.get("source_kind", "traction")).strip().lower()
    boundary_source = kind in ("traction", "acoustic_pressure", "acoustic_normal_acceleration")
    if boundary_source:
        group = _source_boundary_group(cfg)
        resolved["source_physical_group"] = group
        if boundary is None:
            boundary = mesh.facets[mesh.facet_indices(group)]
        if len(boundary) == 0:
            raise MeshError(f"Source Physical Group '{group}' has no 1D facets")

    center = cfg.get("source_center")
    if center is not None:
        center = np.asarray(center, dtype=np.float64)
        if center.shape != (2,) or not np.isfinite(center).all():
            raise ValueError("excitation.source_center must be a finite [x, y] pair")
    elif cfg.get("source_x") is not None and cfg.get("source_y") is not None:
        center = np.array([cfg["source_x"], cfg["source_y"]], dtype=np.float64)
    elif boundary is not None:
        points = mesh.nodes[np.unique(boundary)]
        target = 0.5 * (points.min(axis=0) + points.max(axis=0))
        for axis, key in enumerate(("source_x", "source_y")):
            if cfg.get(key) is not None:
                target[axis] = float(cfg[key])
        center = _nearest_boundary_point(mesh.nodes[boundary], target)
    elif str(cfg.get("spatial_profile", "gaussian")) == "uniform":
        center = np.zeros(2)
    else:
        raise ValueError(
            f"source_kind='{kind}' requires excitation.source_center (or source_x and source_y)"
        )
    if not np.isfinite(center).all():
        raise ValueError("Source coordinates must be finite")
    resolved["source_kind"] = kind
    resolved["source_center"] = [float(v) for v in center]
    resolved["source_x"], resolved["source_y"] = resolved["source_center"]
    return resolved


def _invert_point_in_cell(
    cell_type: str,
    coords_e: np.ndarray,
    target_xy: np.ndarray,
    *,
    tol: float = 1e-11,
    inside_tol: float = 1e-6,
    max_iter: int = 16,
) -> tuple[bool, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Invert ``x_e(xi, eta) = target_xy`` via 2D Newton iteration."""
    xi = 1.0 / 3.0 if cell_type.startswith("tri") else 0.0
    eta = 1.0 / 3.0 if cell_type.startswith("tri") else 0.0

    for _ in range(max_iter):
        N, dN_xi, dN_eta = eval_reference_basis(cell_type, np.array(xi), np.array(eta))
        xy = N @ coords_e
        res = target_xy - xy
        if float(np.hypot(res[0], res[1])) < tol:
            break
        J00 = float(dN_xi @ coords_e[:, 0])
        J01 = float(dN_eta @ coords_e[:, 0])
        J10 = float(dN_xi @ coords_e[:, 1])
        J11 = float(dN_eta @ coords_e[:, 1])
        det = J00 * J11 - J01 * J10
        if abs(det) < 1e-30:
            return False, xi, eta, N, np.zeros_like(N), np.zeros_like(N)
        dxi = (J11 * res[0] - J01 * res[1]) / det
        deta = (-J10 * res[0] + J00 * res[1]) / det
        xi += dxi
        eta += deta
        if max(abs(dxi), abs(deta)) < tol:
            break

    N, dN_xi, dN_eta = eval_reference_basis(cell_type, np.array(xi), np.array(eta))
    xy = N @ coords_e
    scale = float(np.max(np.ptp(coords_e, axis=0))) + 1e-30
    if float(np.hypot(target_xy[0] - xy[0], target_xy[1] - xy[1])) > 1e-5 * scale:
        return False, xi, eta, N, np.zeros_like(N), np.zeros_like(N)

    if cell_type.startswith("tri"):
        inside = xi >= -inside_tol and eta >= -inside_tol and (xi + eta) <= 1.0 + inside_tol
    else:
        inside = (-1.0 - inside_tol <= xi <= 1.0 + inside_tol) and (
            -1.0 - inside_tol <= eta <= 1.0 + inside_tol
        )
    if not inside:
        return False, xi, eta, N, np.zeros_like(N), np.zeros_like(N)

    J00 = float(dN_xi @ coords_e[:, 0])
    J01 = float(dN_eta @ coords_e[:, 0])
    J10 = float(dN_xi @ coords_e[:, 1])
    J11 = float(dN_eta @ coords_e[:, 1])
    det = J00 * J11 - J01 * J10
    if not np.isfinite(det) or abs(det) < 1e-30:
        return False, xi, eta, N, np.zeros_like(N), np.zeros_like(N)
    dN_dx = (J11 * dN_xi - J10 * dN_eta) / det
    dN_dy = (-J01 * dN_xi + J00 * dN_eta) / det
    return True, xi, eta, N, dN_dx, dN_dy


# ---------------------------------------------------------------------------
# 2D Dimension-Operator Adapter
# ---------------------------------------------------------------------------
def _volume_quad_2d(cell_type: str, _for_mass: bool) -> _VolumeQuadRule:
    xi_q, eta_q, w_q = reference_quadrature(cell_type)
    N_q, dN_xi, dN_eta = eval_reference_basis(cell_type, xi_q, eta_q)
    return _VolumeQuadRule(N=N_q, dN_ref=(dN_xi, dN_eta), w=w_q)


def _nodal_quad_2d(cell_type: str, lumping: str) -> _NodalQuadRule | None:
    if cell_type.startswith("quad") and lumping == "gll":
        xi_nod, eta_nod, w_nod = _quad_gll_nodes_weights(cell_type)
        _, dN_xi_nod, dN_eta_nod = eval_reference_basis(cell_type, xi_nod, eta_nod)
        return _NodalQuadRule(dN_ref=(dN_xi_nod, dN_eta_nod), w=w_nod)
    if cell_type == "tri7" and lumping == "cjt":
        xi_nod, eta_nod, w_nod = _tri7_cjt_nodes_weights()
        _, dN_xi_nod, dN_eta_nod = eval_reference_basis(cell_type, xi_nod, eta_nod)
        return _NodalQuadRule(dN_ref=(dN_xi_nod, dN_eta_nod), w=w_nod)
    return None


def _boundary_quad_2d(mesh: UnstructuredMesh) -> _BoundaryQuadRule:
    xi_1d, w_1d = leggauss(6)
    N_1d, dN_1d = _eval_edge_basis_1d(mesh.degree, xi_1d)
    return _BoundaryQuadRule(N=N_1d, dN_ref=(dN_1d,), w=w_1d, n_nodes=N_1d.shape[1])


def _eval_detJ_and_grads_2d(
    coords_e: np.ndarray, quad: _VolumeQuadRule
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    dN_xi, dN_eta = quad.dN_ref
    detJ, j00, j01, j10, j11 = _element_jacobians(coords_e, dN_xi, dN_eta)
    dN_dx, dN_dy = _phys_grads(dN_xi, dN_eta, j00, j01, j10, j11)
    return detJ, (dN_dx, dN_dy)


def _eval_detJ_only_2d(coords_e: np.ndarray, dN_ref: tuple[np.ndarray, ...]) -> np.ndarray:
    detJ, *_ = _element_jacobians(coords_e, dN_ref[0], dN_ref[1])
    return detJ


def _build_strain_B_2d(grads: tuple[np.ndarray, ...], E: int, n_q: int, n_loc: int) -> np.ndarray:
    dN_dx, dN_dy = grads
    B = np.zeros((E, n_q, 3, 2 * n_loc), dtype=np.float64)
    B[:, :, 0, 0::2] = dN_dx
    B[:, :, 1, 1::2] = dN_dy
    B[:, :, 2, 0::2] = dN_dy
    B[:, :, 2, 1::2] = dN_dx
    return B


def _elastic_to_voigt_base_2d(D_mat: np.ndarray) -> np.ndarray:
    return np.array(
        [D_mat[0, 0], D_mat[0, 1], D_mat[0, 2], D_mat[1, 1], D_mat[1, 2], D_mat[2, 2]],
        dtype=np.float64,
    )


def _facet_measure_2d(bquad: _BoundaryQuadRule, coords_f: np.ndarray) -> np.ndarray:
    tau = np.einsum("qa,ead->eqd", bquad.dN_ref[0], coords_f)
    meas: np.ndarray = np.linalg.norm(tau, axis=2)
    if np.any(~np.isfinite(meas) | (meas <= 0.0)):
        raise MeshError("Degenerate 1D boundary/interface facet encountered in 2D mesh")
    return meas


def _facet_measure_and_normal_2d(
    bquad: _BoundaryQuadRule, coords_f: np.ndarray, outward_ref: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    tau = np.einsum("qa,ead->eqd", bquad.dN_ref[0], coords_f)
    ds = np.linalg.norm(tau, axis=2)
    if np.any(~np.isfinite(ds) | (ds <= 0.0)):
        raise MeshError("Degenerate 1D boundary/interface facet encountered in 2D mesh")
    n_vec = np.stack([tau[:, :, 1], -tau[:, :, 0]], axis=2) / ds[:, :, None]
    edge_mids = np.mean(coords_f[:, :2, :], axis=1)
    mid_normal = np.mean(n_vec, axis=1)
    flip = np.sum((edge_mids - outward_ref) * mid_normal, axis=1) < 0.0
    n_vec[flip] *= -1.0
    return ds, n_vec


def _invert_point_2d_adapter(
    cell_type: str, coords_e: np.ndarray, pt: np.ndarray
) -> tuple[bool, np.ndarray, tuple[np.ndarray, ...]]:
    ok, _, _, N, dN_dx, dN_dy = _invert_point_in_cell(cell_type, coords_e, pt)
    return ok, N, (dN_dx, dN_dy)


OPS_2D = _DimOps(
    dim=2,
    volume_quad=_volume_quad_2d,
    nodal_quad=_nodal_quad_2d,
    boundary_quad=_boundary_quad_2d,
    eval_detJ_and_grads=_eval_detJ_and_grads_2d,
    eval_detJ_only=_eval_detJ_only_2d,
    build_strain_B=_build_strain_B_2d,
    region_elastic=_region_elastic_3x3,
    region_visco=_region_visco_3x3,
    elastic_to_voigt_base=_elastic_to_voigt_base_2d,
    n_cell_corners=lambda ct: 3 if ct.startswith("tri") else 4,
    discover_fluid_solid_facets=_discover_fluid_solid_edges,
    facet_adjacent_cells=_facet_adjacent_cells,
    facet_measure=_facet_measure_2d,
    facet_measure_and_normal=_facet_measure_and_normal_2d,
    source_boundary_group=_source_boundary_group,
    resolve_source=_resolve_unstructured_source,
    invert_point_in_cell=_invert_point_2d_adapter,
    sensor_k_try=32,
    sensor_bbox_tol_factor=1e-6,
    solid_chunk_size=lambda _n_loc: 2048,
    fluid_chunk_size=lambda _n_loc: 2048,
    body_chunk_size=2048,
    region_basis_chunk_size=lambda _n_loc: 2048,
)
