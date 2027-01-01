"""Curved 3D hexahedral collocated GLL model, builder, sensor locator, and spectral bounds."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from scipy.linalg import eigh as _scipy_eigh
from scipy.linalg import lapack as _scipy_lapack

from wavesimfem._unstructured.elements_3d import (
    _resolve_unstructured_source_3d,
    _source_boundary_group_3d,
)
from wavesimfem.constitutive_3d import mandel_speed_bounds_3d, voigt21_to_matrix
from wavesimfem.errors import MeshError
from wavesimfem.geometry_spec import IrregularGeometrySpec
from wavesimfem.matrix_free._uhex.mesh import (
    HEX_TENSOR_TO_GMSH,
    QUAD_TENSOR_TO_GMSH,
    _apply_uhex_fluid_op_cpu_raw,
    _eval_hex_jacobian_batch,
    _eval_quad_surface_normal_area,
    _gll_1d_m11,
    _greedy_color_cells,
    _hex_local_faces,
    _lagrange_1d_eval,
    _match_quad_face_orientation,
    _min_hex_interior_jacobian_batch,
    _tensor_resample_3d,
    _voigt21_from_region,
)
from wavesimfem.meshing import UnstructuredMesh
from wavesimfem.numerics import (
    RK4_STABILITY_RADIUS,
    check_grid_index_bounds,
    coupled_spectral_radius,
)
from wavesimfem.spec import (
    locate_points_in_mesh_cells,
    resolve_unstructured_boundaries,
    resolve_unstructured_layout_params,
    resolve_unstructured_regions,
    resolve_unstructured_sensors,
    resolve_unstructured_source_facets,
)
from wavesimfem.unstructured_ops import UnstructuredLayout
from wavesimfem.unstructured_ops_3d import _build_sponge_evaluator_3d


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


def _max_sym_eig_single(mat: np.ndarray) -> float:
    """Largest eigenvalue of a single symmetric ``(N, N)`` matrix."""
    nd = int(mat.shape[-1])
    if nd <= 81:
        return float(np.linalg.eigvalsh(mat)[-1])
    return float(
        _scipy_eigh(
            mat,
            subset_by_index=(nd - 1, nd - 1),
            eigvals_only=True,
            check_finite=False,
        )[0]
    )


def _cholesky_below_bound(mat: np.ndarray, threshold: float, diag_idx: np.ndarray) -> bool:
    """Return ``True`` only when ``threshold * I - mat`` is provably SPD via LAPACK ``dpotrf``."""
    shifted = -mat.copy()
    shifted[diag_idx, diag_idx] += threshold
    _, info = _scipy_lapack.dpotrf(shifted, lower=1, overwrite_a=1)
    return int(info) == 0


def _voigt6_to_c9x9(c6: np.ndarray) -> np.ndarray:
    """Map symmetric ``(6, 6)`` Voigt stiffness to ``(9, 9)`` block contraction matrix.

    ``c9[alpha * 3 + beta, d1 * 3 + d2] = C_{(alpha, d1), (beta, d2)}`` so that
    ``u^T K_e u = sum_{alpha,beta,d1,d2} C_{(alpha,d1),(beta,d2)} u_{alpha,d1}^T u_{beta,d2}``
    holds identically for arbitrary 21-constant anisotropic elasticity or viscosity tensors.
    """
    vmap = ((0, 5, 4), (5, 1, 3), (4, 3, 2))
    c9 = np.empty((9, 9), dtype=np.float64)
    for a in range(3):
        for b in range(3):
            for d1 in range(3):
                v1 = vmap[a][d1]
                for d2 in range(3):
                    v2 = vmap[b][d2]
                    c9[a * 3 + b, d1 * 3 + d2] = c6[v1, v2]
    return c9


def _line_metric_upper_factor(det: np.ndarray, invJ: np.ndarray, lam1d_gll: float) -> np.ndarray:
    """Certified 1D-line absolute row-sum metric factor ``(E,)`` for curved hex elements.

    Using ``x^T G x <= sum_a (sum_b |G_{ab}|) x_a^2`` and 1D GLL Rayleigh quotients along
    each reference line yields a sharper, eigvalsh-free certified element upper bound.
    """
    G = np.einsum("ekjiad,ekjibd->ekjiab", invJ, invJ)
    r_abs = np.sum(np.abs(G), axis=-1)
    f0 = np.max(np.max(det * r_abs[..., 0], axis=3) / np.min(det, axis=3), axis=(1, 2))
    f1 = np.max(np.max(det * r_abs[..., 1], axis=2) / np.min(det, axis=2), axis=(1, 2))
    f2 = np.max(np.max(det * r_abs[..., 2], axis=1) / np.min(det, axis=1), axis=(1, 2))
    return cast(np.ndarray, (f0 + f1 + f2) * lam1d_gll)


def _hex_ref_grad_ops(p: int, D_gll: np.ndarray) -> np.ndarray:
    """Build tensor-product reference gradient matrices ``(3, n_loc, n_loc)`` on ``(k, j, i)``."""
    I1 = np.eye(p + 1, dtype=np.float64)
    return np.stack(
        [
            np.kron(np.kron(I1, I1), D_gll),
            np.kron(np.kron(I1, D_gll), I1),
            np.kron(np.kron(D_gll, I1), I1),
        ],
        axis=0,
    )


def _certified_solid_elem_rq_bounds(
    s_nodes_gll: np.ndarray,
    s_conn: np.ndarray,
    s_cell_reg: np.ndarray,
    s_cell_rho: np.ndarray,
    s_reg_D: np.ndarray,
    s_reg_Dv: np.ndarray,
    reg_c2: np.ndarray,
    reg_cv2: np.ndarray,
    s_upper_k: np.ndarray,
    s_upper_v: np.ndarray,
    p: int,
    D_gll: np.ndarray,
    w3_ref: np.ndarray,
) -> tuple[float, float]:
    """Certified ``max_e lam_max(M_e^-1/2 A_e M_e^-1/2)`` via 2-level branch-and-bound."""
    if len(s_conn) == 0:
        return 0.0, 0.0
    p1 = p + 1
    n_loc = p1**3
    nd = 3 * n_loc
    G_ref = _hex_ref_grad_ops(p, D_gll)
    g0 = G_ref[0][None, :, None, :]
    g1 = G_ref[1][None, :, None, :]
    g2 = G_ref[2][None, :, None, :]
    c9_list: list[np.ndarray | None] = [
        _voigt6_to_c9x9(voigt21_to_matrix(s_reg_D[ri])) for ri in range(len(s_reg_D))
    ]
    cv9_list: list[np.ndarray | None] = [
        _voigt6_to_c9x9(voigt21_to_matrix(s_reg_Dv[ri])) if np.any(s_reg_Dv[ri] != 0.0) else None
        for ri in range(len(s_reg_Dv))
    ]
    bs = 64 if p <= 2 else (16 if p == 3 else 8)
    diag_s = np.arange(n_loc)
    diag_3 = np.arange(nd)

    def _branch_and_bound(
        upper: np.ndarray,
        mat9_list: list[np.ndarray | None],
        reg_scale: np.ndarray,
    ) -> float:
        cand = np.flatnonzero(upper > 0.0)
        if len(cand) == 0:
            return 0.0
        order = cand[np.argsort(upper[cand])[::-1]]
        best = 0.0
        for start in range(0, len(order), bs):
            if float(upper[order[start]]) <= best:
                break
            blk = order[start : start + bs]
            blk = blk[upper[blk] > best]
            if len(blk) == 0:
                break
            E = len(blk)
            xyz_b = s_nodes_gll[s_conn[blk]].reshape(E, p1, p1, p1, 3)
            _, det, invJ = _eval_hex_jacobian_batch(xyz_b, D_gll)
            det_f = det.reshape(E, n_loc)
            invJ_f = invJ.reshape(E, n_loc, 3, 3)
            wdet = det_f * w3_ref[None, :]
            inv_sqrt_mscal = 1.0 / np.sqrt(wdet)
            sw_invJ = invJ_f * np.sqrt(wdet)[:, :, None, None]
            x_scal = (
                sw_invJ[:, :, 0, :, None] * g0
                + sw_invJ[:, :, 1, :, None] * g1
                + sw_invJ[:, :, 2, :, None] * g2
            )
            x_scal *= inv_sqrt_mscal[:, None, None, :]

            # Level-2 certified scalar Laplacian upper bound:
            # lam_max(M_e^-1/2 A_e M_e^-1/2) <= (lam_max(C_Mandel)/rho) * lam_max(K_lap)
            x_lap = x_scal.reshape(E, 3 * n_loc, n_loc)
            k_lap = np.matmul(x_lap.swapaxes(1, 2), x_lap)
            k_lap = 0.5 * (k_lap + k_lap.swapaxes(1, 2))
            r_blk = s_cell_reg[blk]
            rho_blk = s_cell_rho[blk]
            scale_blk = reg_scale[r_blk] / rho_blk

            if best == 0.0:
                lap_lams = np.linalg.eigvalsh(k_lap)[:, -1] * scale_blk
                keep_idx = [int(i) for i in np.argsort(lap_lams)[::-1]]
            else:
                g_lap = np.max(np.sum(np.abs(k_lap), axis=2), axis=1) * scale_blk
                keep_idx = []
                for ei in range(E):
                    sc_e = float(scale_blk[ei])
                    if sc_e <= 0.0 or float(g_lap[ei]) <= best:
                        continue
                    if _cholesky_below_bound(k_lap[ei], (best / sc_e) * (1.0 - 1e-11), diag_s):
                        continue
                    keep_idx.append(ei)

            for ei in keep_idx:
                ri = int(r_blk[ei])
                mat9 = mat9_list[ri]
                sc_e = float(scale_blk[ei])
                if mat9 is None or sc_e <= 0.0:
                    continue
                if best > 0.0 and _cholesky_below_bound(
                    k_lap[ei], (best / sc_e) * (1.0 - 1e-11), diag_s
                ):
                    continue
                xs_2d = (x_scal[ei] / math.sqrt(float(rho_blk[ei]))).reshape(n_loc, nd)
                s_mat = (xs_2d.T @ xs_2d).reshape(3, n_loc, 3, n_loc)
                s_9 = s_mat.transpose(0, 2, 1, 3).reshape(9, n_loc * n_loc)
                a_em = (
                    (mat9 @ s_9).reshape(3, 3, n_loc, n_loc).transpose(0, 2, 1, 3).reshape(nd, nd)
                )
                a_em = 0.5 * (a_em + a_em.T)
                if float(np.max(np.sum(np.abs(a_em), axis=1))) <= best:
                    continue
                # Backward error of dpotrf is O(nd * eps) < 1e-13; 2e-13 prunes exact symmetric
                # ties while staying 5x below the final (1 + 1e-12) safety factor.
                if best > 0.0 and _cholesky_below_bound(a_em, best * (1.0 + 2e-13), diag_3):
                    continue
                val = _max_sym_eig_single(a_em)
                if val > best:
                    best = val
        return best * (1.0 + 1e-12)

    bk_s = _branch_and_bound(s_upper_k, c9_list, reg_c2)
    bd_v = _branch_and_bound(s_upper_v, cv9_list, reg_cv2)
    return bk_s, bd_v


def _certified_fluid_elem_rq_bound(
    f_nodes_gll: np.ndarray,
    f_conn: np.ndarray,
    f_cell_inv_K: np.ndarray,
    f_cell_inv_rho: np.ndarray,
    f_upper_k: np.ndarray,
    p: int,
    D_gll: np.ndarray,
    w3_ref: np.ndarray,
) -> float:
    """Certified ``max_e lam_max(M_e^-1/2 K_e M_e^-1/2)`` via branch-and-bound for fluid."""
    if len(f_conn) == 0:
        return 0.0
    p1 = p + 1
    n_loc = p1**3
    G_ref = _hex_ref_grad_ops(p, D_gll)
    g0 = G_ref[0][None, :, None, :]
    g1 = G_ref[1][None, :, None, :]
    g2 = G_ref[2][None, :, None, :]
    bs = 64 if p <= 2 else (32 if p == 3 else 8)
    diag_f = np.arange(n_loc)
    order = np.argsort(f_upper_k)[::-1]
    best = 0.0
    for start in range(0, len(order), bs):
        if float(f_upper_k[order[start]]) <= best:
            break
        blk = order[start : start + bs]
        blk = blk[f_upper_k[blk] > best]
        if len(blk) == 0:
            break
        E = len(blk)
        xyz_b = f_nodes_gll[f_conn[blk]].reshape(E, p1, p1, p1, 3)
        _, det, invJ = _eval_hex_jacobian_batch(xyz_b, D_gll)
        det_f = det.reshape(E, n_loc)
        invJ_f = invJ.reshape(E, n_loc, 3, 3)
        wdet = det_f * w3_ref[None, :]
        inv_sqrt_me = 1.0 / np.sqrt(wdet * f_cell_inv_K[blk, None])
        sw_invJ = invJ_f * np.sqrt(wdet * f_cell_inv_rho[blk, None])[:, :, None, None]
        xf = (
            sw_invJ[:, :, 0, :, None] * g0
            + sw_invJ[:, :, 1, :, None] * g1
            + sw_invJ[:, :, 2, :, None] * g2
        )
        xf *= inv_sqrt_me[:, None, None, :]
        xf_2d = xf.reshape(E, 3 * n_loc, n_loc)
        k_em = np.matmul(xf_2d.swapaxes(1, 2), xf_2d)
        k_em = 0.5 * (k_em + k_em.swapaxes(1, 2))
        g_ub = np.max(np.sum(np.abs(k_em), axis=2), axis=1)
        for ei in range(E):
            if float(g_ub[ei]) <= best:
                continue
            if best > 0.0 and _cholesky_below_bound(k_em[ei], best * (1.0 + 2e-13), diag_f):
                continue
            val = _max_sym_eig_single(k_em[ei])
            if val > best:
                best = val
    return best * (1.0 + 1e-12)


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
        raise MeshError("No matching 3D hex cells available for sensor placement")

    xi_gll, _, _ = _gll_1d_m11(p)
    centroids = np.mean(nodes_gll[conn], axis=1)  # (n_cells, 3)
    cand_bboxes: tuple[np.ndarray, np.ndarray] | None = None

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
            if not np.isfinite(xi).all() or float(np.max(np.abs(xi))) > 5.0:
                return None
        Lx, _ = _lagrange_1d_eval(xi_gll, np.array([xi[0]]))
        Ly, _ = _lagrange_1d_eval(xi_gll, np.array([xi[1]]))
        Lz, _ = _lagrange_1d_eval(xi_gll, np.array([xi[2]]))
        x_cur = np.einsum("k,j,i,kjid->d", Lz[0], Ly[0], Lx[0], xyz_e)
        dist = float(np.linalg.norm(x_cur - pt))
        if bool(np.all(np.abs(xi) <= 1.0 + 1e-5)) and dist <= 1e-5 * h_cell:
            return np.clip(xi, -1.0, 1.0)
        return None

    def _bbox_hits(pt: np.ndarray) -> np.ndarray:
        nonlocal cand_bboxes
        if cand_bboxes is None:
            pts_c = nodes_gll[conn]
            c_min = pts_c.min(axis=1)
            c_max = pts_c.max(axis=1)
            c_h = np.maximum(np.linalg.norm(c_max - c_min, axis=1), 1e-15)
            c_pad = 0.25 * (c_max - c_min) + 1e-5 * c_h[:, None]
            cand_bboxes = (c_min - c_pad, c_max + c_pad)
        b_lo, b_hi = cand_bboxes
        return np.flatnonzero(np.all((pt >= b_lo) & (pt <= b_hi), axis=1))

    located = locate_points_in_mesh_cells(
        centroids,
        sensor_coords,
        _try_cell,
        _bbox_hits,
        k_try=32,
        dim=3,
        phase_label="hex",
    )

    for si, (best_cell, best_xi) in enumerate(located):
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
        raise MeshError(
            f"UnstructuredHexModel3D requires a 3D hex mesh (hex8/27/64/125), "
            f"got dim={mesh.dim}, cell_type={mesh.cell_type!r}"
        )
    p = int(mesh.degree)
    if p not in HEX_TENSOR_TO_GMSH:
        raise MeshError(f"Unsupported curved hex degree={p}; supported degrees are 1..4")
    if spec.lumping not in ("auto", "gll"):
        raise ValueError(
            f"UnstructuredHexModel3D requires collocated GLL mass lumping ('auto' or 'gll'), "
            f"got lumping={spec.lumping!r}"
        )
    if summary.get("has_poroelastic", False):
        raise ValueError(
            "UnstructuredHexModel3D does not support poroelastic regions; "
            "use the unstructured Biot solver instead."
        )
    p1 = p + 1
    n_cells_in = int(mesh.n_cells)
    n_nodes_in = len(mesh.nodes)
    check_grid_index_bounds(
        degree=p,
        dim=3,
        n_elements=n_cells_in,
        n_dofs=3 * n_nodes_in,
        buffer_bytes=n_cells_in * (p1**3) * 8 + n_nodes_in * 3 * 8,
        context="build_unstructured_hex_model_3d",
    )
    xi_gll, w_gll, D_gll = _gll_1d_m11(p)
    w3_ref = (w_gll[:, None, None] * w_gll[None, :, None] * w_gll[None, None, :]).ravel()

    # Reorder all mesh cells from Gmsh node order to tensor-product (k, j, i) order
    n_cell_nodes = p1**3
    if mesh.cells.ndim != 2 or mesh.cells.shape[1] != n_cell_nodes:
        raise MeshError(
            f"Degree-{p} hex mesh requires {n_cell_nodes} nodes per cell, "
            f"got cells shape {mesh.cells.shape}"
        )
    t2g = np.asarray(HEX_TENSOR_TO_GMSH[p], dtype=np.int64)
    cells_tensor = np.ascontiguousarray(mesh.cells[:, t2g], dtype=np.int64)

    # Remap curved equidistant Gmsh coordinates to exact collocated GLL nodes for p >= 3
    if p >= 3:
        xi_eq = np.linspace(-1.0, 1.0, p1)
        T_eq_to_gll, _ = _lagrange_1d_eval(xi_eq, xi_gll)
        nodes_gll = np.zeros_like(mesh.nodes)
        counts = np.zeros(len(mesh.nodes), dtype=np.int32)
        ref_gll = np.empty_like(mesh.nodes)
        seen_gll = np.zeros(len(mesh.nodes), dtype=bool)
        max_remap_diff = 0.0
        for start in range(0, len(cells_tensor), 512):
            c_cells = cells_tensor[start : start + 512]
            xyz_eq = mesh.nodes[c_cells].reshape(len(c_cells), p1, p1, p1, 3)
            xyz_g = _tensor_resample_3d(T_eq_to_gll, xyz_eq).reshape(-1, 3)
            flat = c_cells.ravel()
            np.add.at(nodes_gll, flat, xyz_g)
            np.add.at(counts, flat, 1)
            unseen = ~seen_gll[flat]
            if np.any(unseen):
                ref_gll[flat[unseen]] = xyz_g[unseen]
                seen_gll[flat] = True
            diff = float(np.max(np.abs(xyz_g - ref_gll[flat])))
            if not math.isfinite(diff) or diff > max_remap_diff:
                max_remap_diff = diff
        scale_h = max(float(mesh.quality.h_max), float(np.ptp(mesh.nodes)), 1e-12)
        if not math.isfinite(max_remap_diff) or max_remap_diff > 1e-8 * scale_h:
            raise MeshError(
                f"Nonconforming degree-{p} hex mesh: shared-face GLL coordinate mismatch "
                f"{max_remap_diff:.3e} exceeds tolerance"
            )
        nodes_gll[counts > 0] /= counts[counts > 0, None]
        nodes_gll[counts == 0] = mesh.nodes[counts == 0]
    else:
        nodes_gll = mesh.nodes.copy()

    # Map Physical Volume tags -> region dicts & partition solid/fluid cells via shared spec layer
    binding = resolve_unstructured_regions(spec, mesh)
    solid_cells = binding.solid_cells
    fluid_cells = binding.fluid_cells
    solid_node_ids = binding.solid_node_ids
    fluid_node_ids = binding.fluid_node_ids
    global_to_solid = binding.global_to_solid
    global_to_fluid = binding.global_to_fluid
    cell_tag_to_region = binding.cell_tag_to_region
    region_name_to_tag = binding.region_tags

    s_reg_ids: list[int] = []
    s_reg_map: dict[int, int] = {}
    s_reg_D_list: list[np.ndarray] = []
    s_reg_Dv_list: list[np.ndarray] = []
    s_reg_has_visco: list[bool] = []
    s_cell_rho_list: list[float] = []
    s_cell_visco_list: list[int] = []
    for ci in solid_cells:
        ptag = int(mesh.cell_tags[int(ci)])
        reg = cell_tag_to_region[ptag]
        if ptag not in s_reg_map:
            D21, Dv21, hv = _voigt21_from_region(reg)
            s_reg_map[ptag] = len(s_reg_D_list)
            s_reg_D_list.append(D21)
            s_reg_Dv_list.append(Dv21)
            s_reg_has_visco.append(hv)
        loc_r = s_reg_map[ptag]
        s_reg_ids.append(loc_r)
        s_cell_rho_list.append(float(reg["rho"]))
        s_cell_visco_list.append(1 if s_reg_has_visco[loc_r] else 0)

    f_inv_K_list = [
        1.0 / float(cell_tag_to_region[int(mesh.cell_tags[int(ci)])]["K"]) for ci in fluid_cells
    ]
    f_inv_rho_list = [
        1.0 / float(cell_tag_to_region[int(mesh.cell_tags[int(ci)])]["rho"]) for ci in fluid_cells
    ]

    if len(solid_cells) > 0:
        s_conn = np.ascontiguousarray(global_to_solid[cells_tensor[solid_cells]], dtype=np.int32)
        s_nodes_gll = np.ascontiguousarray(nodes_gll[solid_node_ids], dtype=np.float64)
    else:
        s_conn = np.empty((0, p1**3), dtype=np.int32)
        s_nodes_gll = np.empty((0, 3), dtype=np.float64)

    if len(fluid_cells) > 0:
        f_conn = np.ascontiguousarray(global_to_fluid[cells_tensor[fluid_cells]], dtype=np.int32)
        f_nodes_gll = np.ascontiguousarray(nodes_gll[fluid_node_ids], dtype=np.float64)
    else:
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

        s_upper_k = np.zeros(len(s_conn), dtype=np.float64)
        s_upper_v = np.zeros(len(s_conn), dtype=np.float64)
        for start in range(0, len(s_conn), 256):
            end = min(len(s_conn), start + 256)
            c_blk = s_conn[start:end]
            xyz_b = s_nodes_gll[c_blk].reshape(end - start, p1, p1, p1, 3)
            _, det, invJ = _eval_hex_jacobian_batch(xyz_b, D_gll)
            if float(np.min(det)) <= 0.0 or not np.isfinite(det).all():
                raise MeshError(
                    "Inverted or degenerate curved solid hex element "
                    f"(min detJ={float(np.min(det)):g})"
                )
            min_det_int = _min_hex_interior_jacobian_batch(xyz_b, p)
            if not math.isfinite(min_det_int) or min_det_int <= 0.0:
                raise MeshError(
                    "Inverted or folded curved solid hex element in interior "
                    f"(min Gauss detJ={min_det_int:g})"
                )
            rho_b = s_cell_rho[start:end]
            m_loc = det.reshape(end - start, -1) * w3_ref[None, :] * rho_b[:, None]
            np.add.at(mass_s, c_blk.ravel(), m_loc.ravel())
            if mass_s_sponge is not None:
                sp_b = s_cell_sponge[start:end] != 0
                if np.any(sp_b):
                    np.add.at(mass_s_sponge, c_blk[sp_b].ravel(), m_loc[sp_b].ravel())

            # Certified per-cell 1D-line metric upper bound for exact branch-and-bound pruning
            fac = _line_metric_upper_factor(det, invJ, lam1d_gll) / rho_b
            r_blk = s_cell_reg[start:end]
            s_upper_k[start:end] = fac * reg_c2[r_blk]
            if np.any(reg_cv2[r_blk] > 0.0):
                s_upper_v[start:end] = fac * reg_cv2[r_blk]

        s_metric_bk, s_metric_bd_visco = _certified_solid_elem_rq_bounds(
            s_nodes_gll,
            s_conn,
            s_cell_reg,
            s_cell_rho,
            s_reg_D,
            s_reg_Dv,
            reg_c2,
            reg_cv2,
            s_upper_k,
            s_upper_v,
            p,
            D_gll,
            w3_ref,
        )

    mass_p = np.zeros(len(fluid_node_ids), dtype=np.float64)
    mass_p_sponge = np.zeros(len(fluid_node_ids), dtype=np.float64) if sponge_tags else None
    f_metric_bk = 0.0
    if len(fluid_cells) > 0:
        f_upper_k = np.zeros(len(f_conn), dtype=np.float64)
        for start in range(0, len(f_conn), 256):
            end = min(len(f_conn), start + 256)
            c_blk = f_conn[start:end]
            xyz_b = f_nodes_gll[c_blk].reshape(end - start, p1, p1, p1, 3)
            _, det, invJ = _eval_hex_jacobian_batch(xyz_b, D_gll)
            if float(np.min(det)) <= 0.0 or not np.isfinite(det).all():
                raise MeshError(
                    "Inverted or degenerate curved fluid hex element "
                    f"(min detJ={float(np.min(det)):g})"
                )
            min_det_int = _min_hex_interior_jacobian_batch(xyz_b, p)
            if not math.isfinite(min_det_int) or min_det_int <= 0.0:
                raise MeshError(
                    "Inverted or folded curved fluid hex element in interior "
                    f"(min Gauss detJ={min_det_int:g})"
                )
            ik_b = f_cell_inv_K[start:end]
            ir_b = f_cell_inv_rho[start:end]
            m_loc = det.reshape(end - start, -1) * w3_ref[None, :] * ik_b[:, None]
            np.add.at(mass_p, c_blk.ravel(), m_loc.ravel())
            if mass_p_sponge is not None:
                sp_b = f_cell_sponge[start:end] != 0
                if np.any(sp_b):
                    np.add.at(mass_p_sponge, c_blk[sp_b].ravel(), m_loc[sp_b].ravel())

            c2_f = ir_b / ik_b
            f_upper_k[start:end] = _line_metric_upper_factor(det, invJ, lam1d_gll) * c2_f

        f_metric_bk = _certified_fluid_elem_rq_bound(
            f_nodes_gll,
            f_conn,
            f_cell_inv_K,
            f_cell_inv_rho,
            f_upper_k,
            p,
            D_gll,
            w3_ref,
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

    # Boundary conditions on tagged 2D quad facets (validated identically to UCSR via spec.py)
    n_facet_nodes = p1 * p1
    if len(mesh.facets) > 0 and (mesh.facets.ndim != 2 or mesh.facets.shape[1] != n_facet_nodes):
        raise MeshError(
            f"Degree-{p} hex mesh requires {n_facet_nodes} nodes per quad facet, "
            f"got facets shape {mesh.facets.shape}"
        )
    q_t2g = np.asarray(QUAD_TENSOR_TO_GMSH[p], dtype=np.int64)
    facets_tensor = (
        np.ascontiguousarray(mesh.facets[:, q_t2g], dtype=np.int64)
        if len(mesh.facets) > 0
        else np.empty((0, p1 * p1), dtype=np.int64)
    )

    # Build facet -> adjacent fluid/solid cell lookups for BCs, radiation, interfaces, and sources
    hex_faces = _hex_local_faces(p)
    fluid_face_map: dict[tuple[int, ...], list[tuple[int, np.ndarray]]] = {}
    all_face_global_cells: dict[tuple[int, ...], list[int]] = {}
    for fl_i, g_ci_np in enumerate(fluid_cells):
        g_ci = int(g_ci_np)
        c_g = cells_tensor[g_ci]
        for c4, fg in hex_faces:
            key = tuple(sorted(int(c_g[k]) for k in c4))
            fluid_face_map.setdefault(key, []).append((fl_i, c_g[fg]))
            all_face_global_cells.setdefault(key, []).append(g_ci)

    for g_ci_np in solid_cells:
        g_ci = int(g_ci_np)
        c_g = cells_tensor[g_ci]
        for c4, _ in hex_faces:
            key = tuple(sorted(int(c_g[k]) for k in c4))
            all_face_global_cells.setdefault(key, []).append(g_ci)

    global_cell_to_solid_local = np.full(mesh.n_cells, -1, dtype=np.int64)
    global_cell_to_solid_local[solid_cells] = np.arange(len(solid_cells), dtype=np.int64)
    global_cell_to_fluid_local = np.full(mesh.n_cells, -1, dtype=np.int64)
    global_cell_to_fluid_local[fluid_cells] = np.arange(len(fluid_cells), dtype=np.int64)

    def _hex_facet_adjacent(f_ids: np.ndarray, allowed_cells: np.ndarray) -> np.ndarray:
        if len(f_ids) == 0:
            return np.empty(0, dtype=np.int64)
        if len(allowed_cells) == 0:
            return np.full(len(f_ids), -1, dtype=np.int64)
        allowed_mask = np.zeros(mesh.n_cells, dtype=bool)
        allowed_mask[allowed_cells] = True
        out = np.full(len(f_ids), -1, dtype=np.int64)
        for i, fid in enumerate(f_ids):
            fg = facets_tensor[int(fid)].reshape(p1, p1)
            key = tuple(sorted((int(fg[0, 0]), int(fg[0, p]), int(fg[p, p]), int(fg[p, 0]))))
            for g_ci in all_face_global_cells.get(key, ()):
                if allowed_mask[g_ci]:
                    out[i] = g_ci
                    break
        return out

    bnd = resolve_unstructured_boundaries(
        spec, mesh, binding, facet_adjacent_fn=_hex_facet_adjacent
    )
    free_u = np.ascontiguousarray((~bnd.solid_fixed_mask).astype(np.int8))
    has_s_dir = bool(len(free_u) > 0 and not np.all(free_u == 1))

    free_p = np.ascontiguousarray((~bnd.fluid_fixed_mask).astype(np.int8))
    f_rad_raw = np.zeros(len(fluid_node_ids), dtype=np.float64)
    for _, rad_fids, rad_gcells in bnd.radiation_groups:
        for fid, g_ci in zip(rad_fids, rad_gcells, strict=True):
            fg = facets_tensor[int(fid)].reshape(p1, p1)
            fl_i = int(global_cell_to_fluid_local[int(g_ci)])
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

    # Topological curved 2D fluid-solid interface matching & exact GLL normals.
    # For positively oriented hexes (detJ > 0 verified above), _hex_local_faces(p)
    # faces (-z, +z, -y, +y, -x, +x) have exact outward normal signs via Nanson's formula.
    _hex_face_outward_sign = (-1.0, 1.0, 1.0, -1.0, -1.0, 1.0)
    iface_accum: dict[tuple[int, int], np.ndarray] = {}
    seen_iface_faces: set[tuple[int, ...]] = set()
    if len(solid_cells) > 0 and len(fluid_cells) > 0:
        for sl_i in range(len(solid_cells)):
            c_g = cells_tensor[solid_cells[sl_i]]
            for face_idx, (c4, fg) in enumerate(hex_faces):
                key = tuple(sorted(int(c_g[k]) for k in c4))
                adj_list = fluid_face_map.get(key)
                if not adj_list:
                    continue
                if len(adj_list) > 1 or key in seen_iface_faces:
                    raise MeshError(
                        "Non-manifold 3D fluid-solid interface: face shared by more than one "
                        "solid or fluid cell"
                    )
                seen_iface_faces.add(key)
                _, f_grid = adj_list[0]
                s_grid = c_g[fg]
                f_grid_aligned = _match_quad_face_orientation(nodes_gll, s_grid, nodes_gll, f_grid)
                n_vec = _hex_face_outward_sign[face_idx] * _eval_quad_surface_normal_area(
                    nodes_gll[s_grid], D_gll, w_gll
                )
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
            raise MeshError(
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

    # Filter boundary source facets against phase, source_region & fluid BC conflicts via spec.py
    src = resolve_unstructured_source_facets(
        cfg,
        mesh,
        binding,
        bnd,
        facet_adjacent_fn=_hex_facet_adjacent,
        source_group_fn=_source_boundary_group_3d,
    )
    src_f_ids = src.facet_indices
    src_adj_cells = (
        [int(global_cell_to_solid_local[int(g)]) for g in src.cells]
        if (src.cells is not None and src.kind == "traction")
        else None
    )
    src_boundary_facets = src.facets

    # Unit-amplitude source forcing (time scaling applied by _precompute_source_table)
    cfg_resolved = _resolve_unstructured_source_3d(cfg, mesh, src_boundary_facets)
    src_kind = str(cfg_resolved["source_kind"]).strip().lower()
    raw_u = np.zeros((len(solid_node_ids), 3), dtype=np.float64)
    raw_p = np.zeros(len(fluid_node_ids), dtype=np.float64)
    pres_field: np.ndarray | None = None
    profile = str(cfg_resolved.get("spatial_profile") or "gaussian").strip().lower()
    if profile not in ("gaussian", "uniform", "line_z", "piston"):
        raise ValueError(
            f"Unknown 3D spatial_profile {profile!r}; choose gaussian|uniform|line_z|piston"
        )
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
            return cast(np.ndarray, np.exp(-0.5 * d2 / (sigma * sigma)))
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
        return cast(np.ndarray, np.exp(-0.5 * r2 / (sigma * sigma)))

    if src_kind == "acoustic_volume":
        if profile == "piston":
            raise ValueError(
                "spatial_profile='piston' is not supported for source_kind='acoustic_volume'; "
                "use 'gaussian' or 'uniform'."
            )
        target_reg = cfg_resolved.get("source_region")
        if target_reg is not None:
            reg_name = str(target_reg)
            if reg_name not in region_name_to_tag:
                raise ValueError(f"Unknown excitation.source_region {target_reg!r}")
            target_tag: int | None = region_name_to_tag[reg_name]
        else:
            target_tag = None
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
        if len(f_sel) == 0:
            raise MeshError("No matching 3D cells for acoustic_volume source")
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
        if orient == "tangent":
            raise ValueError(
                "source_orientation='tangent' is ambiguous in 3D; use 'global' with "
                "(source_fx, source_fy, source_fz), or 'normal'/'inward_normal'."
            )
        if orient not in ("global", "normal", "inward_normal"):
            raise ValueError(
                f"Unknown 3D source_orientation {orient!r}; choose global|normal|inward_normal"
            )
        fdir = np.array(
            [
                float(cfg_resolved.get("source_fx", 0.0)),
                float(cfg_resolved.get("source_fy", -1.0)),
                float(cfg_resolved.get("source_fz", 0.0)),
            ],
            dtype=np.float64,
        )
        if orient == "global":
            fnorm = float(np.linalg.norm(fdir))
            if fnorm <= 0.0 or not math.isfinite(fnorm):
                raise ValueError(
                    "3D source force direction (fx, fy, fz) must be finite and non-zero"
                )
            fdir /= fnorm
        assert src_f_ids is not None and src_adj_cells is not None
        for fid, sl_i in zip(src_f_ids, src_adj_cells, strict=True):
            fg = facets_tensor[int(fid)].reshape(p1, p1)
            face_grid = fg
            n_area_3d: np.ndarray | None = None
            if orient in ("normal", "inward_normal"):
                c_g = cells_tensor[solid_cells[sl_i]]
                f_key = tuple(sorted((int(fg[0, 0]), int(fg[0, p]), int(fg[p, p]), int(fg[p, 0]))))
                for face_idx, (c4, h_fg) in enumerate(hex_faces):
                    if tuple(sorted(int(c_g[k]) for k in c4)) == f_key:
                        face_grid = c_g[h_fg]
                        n_area_3d = _hex_face_outward_sign[
                            face_idx
                        ] * _eval_quad_surface_normal_area(nodes_gll[face_grid], D_gll, w_gll)
                        break
            pts = nodes_gll[face_grid].reshape(-1, 3)
            if n_area_3d is not None:
                n_area = n_area_3d.reshape(-1, 3)
            else:
                n_area = _eval_quad_surface_normal_area(nodes_gll[face_grid], D_gll, w_gll).reshape(
                    -1, 3
                )
            dA = np.linalg.norm(n_area, axis=1)
            if orient in ("normal", "inward_normal"):
                if n_area_3d is None:
                    s_cent = np.mean(s_nodes_gll[s_conn[sl_i]], axis=0)
                    if float(np.dot(np.mean(pts, axis=0) - s_cent, np.sum(n_area, axis=0))) < 0.0:
                        n_area = -n_area
                dir_pts = n_area / np.maximum(dA[:, None], 1e-300)
                if orient == "inward_normal":
                    dir_pts = -dir_pts
            else:
                dir_pts = np.broadcast_to(fdir[None, :], (len(pts), 3))
            g_val = _spatial_env(pts)
            s_loc = global_to_solid[face_grid.ravel()]
            valid = s_loc >= 0
            if np.any(valid):
                w_loc = g_val[valid] * dA[valid]
                for comp in range(3):
                    np.add.at(raw_u[:, comp], s_loc[valid], w_loc * dir_pts[valid, comp])
    elif src_kind == "body_force":
        if profile == "piston":
            raise ValueError(
                "spatial_profile='piston' is not supported for source_kind='body_force'; "
                "use 'gaussian' or 'uniform'."
            )
        if profile == "gaussian" and sigma <= 0.0:
            raise ValueError("Gaussian 3D body_force requires positive excitation_width")
        fdir = np.array(
            [
                float(cfg_resolved.get("source_fx", 0.0)),
                float(cfg_resolved.get("source_fy", -1.0)),
                float(cfg_resolved.get("source_fz", 0.0)),
            ],
            dtype=np.float64,
        )
        fnorm = float(np.linalg.norm(fdir))
        if fnorm <= 0.0 or not math.isfinite(fnorm):
            raise ValueError("3D body_force direction (fx, fy, fz) must be finite and non-zero")
        fdir /= fnorm
        target_reg = cfg_resolved.get("source_region")
        if target_reg is not None:
            reg_name = str(target_reg)
            if reg_name not in region_name_to_tag:
                raise ValueError(f"Unknown excitation.source_region {target_reg!r}")
            target_tag = region_name_to_tag[reg_name]
        else:
            target_tag = None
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
        if len(s_sel) == 0:
            raise MeshError("No matching 3D cells for body_force source")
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
        assert src.driven_fluid_nodes is not None
        f_loc = src.driven_fluid_nodes
        pres_field = np.zeros(len(fluid_node_ids), dtype=np.float64)
        pres_field[f_loc] = _spatial_env(f_nodes_gll[f_loc])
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
            # Dirichlet lifting: -K_p p_D -> load_p0; +D_p p_D -> load_dp (col 1 is -amp*g')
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

    # Sensors & layout resolved via shared spec layer
    sens = resolve_unstructured_sensors(spec, mesh, binding)
    observable = sens.observable
    is_fluid_obs = sens.on_fluid
    sensor_coords = sens.coords
    if is_fluid_obs:
        cand_idx = global_cell_to_fluid_local[sens.candidate_cells]
        sens_nodes, sens_w, sens_dwx, sens_dwy, sens_dwz, matched_sub = _locate_sensors_hex3d(
            f_nodes_gll,
            f_conn[cand_idx],
            p,
            sensor_coords,
            cell_inv_rho=f_cell_inv_rho[cand_idx] if observable == "particle_velocity" else None,
        )
        matched_global = fluid_cells[cand_idx[matched_sub]]
    else:
        cand_idx = global_cell_to_solid_local[sens.candidate_cells]
        sens_nodes, sens_w, sens_dwx, sens_dwy, sens_dwz, matched_sub = _locate_sensors_hex3d(
            s_nodes_gll, s_conn[cand_idx], p, sensor_coords, cell_inv_rho=None
        )
        matched_global = solid_cells[cand_idx[matched_sub]]

    if len(matched_global) > 0:
        sensor_tags = mesh.cell_tags[matched_global]
        sensor_regions = [str(cell_tag_to_region[int(t)]["name"]) for t in sensor_tags]
        if np.all(sensor_tags == sensor_tags[0]):
            sens_reg_dict = cell_tag_to_region[int(sensor_tags[0])]
        else:
            sens_reg_dict = {"name": "multiple"}
    else:
        sensor_regions = []
        sens_reg_dict = sens.primary_region

    duration, mesh_freq, plate_len, h_min, h_max = resolve_unstructured_layout_params(
        cfg_resolved, mesh
    )
    layout = UnstructuredLayout(
        duration=duration,
        mesh_frequency=mesh_freq,
        plate_length=plate_len,
        h_min=h_min,
        h_max=h_max,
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
