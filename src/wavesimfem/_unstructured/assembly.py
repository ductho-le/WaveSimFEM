"""Dimension-independent 2D/3D unstructured isoparametric FEM assembly core."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from wavesimfem._unstructured.types import (
    UnstructuredLayout,
    UnstructuredWaveModel,
    _DimOps,
    _NodalQuadRule,
    _SensorProjection,
)
from wavesimfem.errors import MeshError
from wavesimfem.geometry_spec import IrregularGeometrySpec, SpongeSpec
from wavesimfem.meshing import UnstructuredMesh
from wavesimfem.numerics import operator_bound
from wavesimfem.spec import (
    locate_points_in_mesh_cells,
    resolve_unstructured_boundaries,
    resolve_unstructured_layout_params,
    resolve_unstructured_regions,
    resolve_unstructured_sensors,
    resolve_unstructured_source_facets,
)

if TYPE_CHECKING:
    from wavesimfem.sparse_ops import SparseWaveOperators


# ---------------------------------------------------------------------------
# Sponge Evaluation, Mass Lumping & Local Spectral Bounds
# ---------------------------------------------------------------------------
def build_sponge_evaluator(
    sponge: SpongeSpec,
    mesh: UnstructuredMesh,
    region_tags: Mapping[str, int],
    *,
    dim: int,
) -> tuple[Any, set[int]]:
    """Return ``(eval_fn(pts) -> g, active_region_tags)`` for a 2D or 3D sponge."""
    if sponge.kind == "none":
        return lambda pts: np.zeros(pts.shape[:-1], dtype=np.float64), set()

    if sponge.kind in ("spherical", "radial"):
        r_in = float(sponge.radial_r_in)
        inv_w = 1.0 / float(sponge.radial_r_out - r_in)
        if dim == 2:
            cx, cy = sponge.radial_center

            def _eval_radial_2d(pts: np.ndarray) -> np.ndarray:
                r = np.hypot(pts[..., 0] - cx, pts[..., 1] - cy)
                s = np.clip((r - r_in) * inv_w, 0.0, 1.0)
                out: np.ndarray = s**5
                return out

            return _eval_radial_2d, set()

        cx, cy, cz = sponge.radial_center

        def _eval_spherical_3d(pts: np.ndarray) -> np.ndarray:
            r = np.sqrt((pts[..., 0] - cx) ** 2 + (pts[..., 1] - cy) ** 2 + (pts[..., 2] - cz) ** 2)
            s = np.clip((r - r_in) * inv_w, 0.0, 1.0)
            out: np.ndarray = s**5
            return out

        return _eval_spherical_3d, set()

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
            out: np.ndarray = s**5
            return out

        return _eval_cylindrical, set()

    if sponge.kind == "box":
        assert sponge.box_inner is not None
        inner = sponge.box_inner
        widths = sponge.box_widths

        def _eval_box(pts: np.ndarray) -> np.ndarray:
            g = np.zeros(pts.shape[:-1], dtype=np.float64)
            for axis in range(dim):
                coord = pts[..., axis]
                lo, hi = inner[2 * axis], inner[2 * axis + 1]
                w_lo, w_hi = widths[2 * axis], widths[2 * axis + 1]
                if w_lo > 0.0:
                    g += np.clip((lo - coord) / w_lo, 0.0, 1.0) ** 5
                if w_hi > 0.0:
                    g += np.clip((coord - hi) / w_hi, 0.0, 1.0) ** 5
            return g

        return _eval_box, set()

    # sponge.kind == "regions"
    assert sponge.distance_from is not None
    f_idx = mesh.facet_indices(sponge.distance_from)
    if len(f_idx) == 0:
        facet_dim = "1D" if dim == 2 else "2D"
        raise MeshError(
            f"absorbing_boundaries.regions.distance_from='{sponge.distance_from}' "
            f"has no {facet_dim} facets"
        )
    ref_nodes = np.unique(mesh.facets[f_idx].ravel())
    tree = cKDTree(mesh.nodes[ref_nodes])
    inv_t = 1.0 / float(sponge.region_thickness)
    active_tags = {
        region_tags[name] if name in region_tags else mesh.physical_tag(name, dim=dim)
        for name in sponge.region_names
    }

    def _eval_regions(pts: np.ndarray) -> np.ndarray:
        flat = pts.reshape(-1, dim)
        dist, _ = tree.query(flat)
        s = np.clip(dist * inv_t, 0.0, 1.0)
        out: np.ndarray = (s**5).reshape(pts.shape[:-1])
        return out

    return _eval_regions, active_tags


def resolve_lumping(cell_type: str, requested: str, *, dim: int) -> str:
    """Resolve and validate mass lumping mode for 2D or 3D unstructured elements."""
    lumping = requested
    if dim == 2:
        if lumping == "auto":
            lumping = (
                "gll"
                if cell_type.startswith("quad")
                else (
                    "row_sum" if cell_type == "tri3" else ("cjt" if cell_type == "tri7" else "hrz")
                )
            )
        if lumping == "gll" and not cell_type.startswith("quad"):
            raise MeshError(
                f"GLL mass lumping applies to quadrilateral elements only, "
                f"not cell_type={cell_type!r}"
            )
        if lumping == "cjt" and cell_type != "tri7":
            raise MeshError(
                f"CJT mass lumping requires cell_type='tri7', got cell_type={cell_type!r}"
            )
        if lumping == "row_sum" and cell_type in ("tri6", "tri7"):
            raise MeshError(
                f"Row-sum mass lumping is invalid on P2 triangles ({cell_type}); "
                "use 'hrz', 'cjt', or 'auto'"
            )
        return lumping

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
        raise MeshError(
            f"3D GLL mass lumping applies to hexahedral elements only, not cell_type={cell_type!r}"
        )
    if lumping == "cjt" and cell_type != "tet15":
        raise MeshError(
            f"3D CJT mass lumping requires cell_type='tet15', got cell_type={cell_type!r}"
        )
    if lumping == "row_sum" and cell_type in ("tet10", "tet15"):
        raise MeshError(
            f"Row-sum mass lumping is invalid on P2 tetrahedra ({cell_type}); "
            "use 'cjt', 'hrz', or 'auto'"
        )
    return lumping


def max_elem_eig(elem_mats: np.ndarray, inv_sqrt_m: np.ndarray) -> float:
    """Maximum local Rayleigh quotient ``max_e λ_max(M_{e,L}^{-1/2} A_e M_{e,L}^{-1/2})``."""
    scaled = elem_mats * (inv_sqrt_m[:, :, None] * inv_sqrt_m[:, None, :])
    scaled = 0.5 * (scaled + scaled.swapaxes(1, 2))
    return float(np.max(np.linalg.eigvalsh(scaled)[:, -1], initial=0.0))


def compute_element_lumped_mass(
    lumping: str,
    scale: float,
    Me_scalar: np.ndarray | None,
    coords_e: np.ndarray,
    *,
    nod_quad: _NodalQuadRule | None,
    ops: _DimOps,
    N_m: np.ndarray | None = None,
    wdet_m: np.ndarray | None = None,
    cell_type: str = "",
    phase_label: str = "solid",
    validate: bool = True,
) -> np.ndarray:
    """Compute element-wise diagonal lumped mass ``ml_e`` of shape ``(E, n_loc)``."""
    ml_e: np.ndarray
    if lumping in ("gll", "cjt"):
        assert nod_quad is not None
        detJ_nod = ops.eval_detJ_only(coords_e, nod_quad.dN_ref)
        ml_e = scale * detJ_nod * nod_quad.w[None, :]
    elif lumping in ("row_sum", "hrz"):
        if Me_scalar is None:
            assert N_m is not None and wdet_m is not None
            Me_scalar = np.einsum("eq,qa,qb->eab", scale * wdet_m, N_m, N_m)
        if lumping == "row_sum":
            ml_e = np.sum(Me_scalar, axis=2)
        else:
            m_tot = np.sum(Me_scalar, axis=(1, 2))
            m_diag = np.diagonal(Me_scalar, axis1=1, axis2=2)
            ml_e = m_diag * (m_tot / np.sum(m_diag, axis=1))[:, None]
    else:
        prefix = "3D " if ops.dim == 3 else ""
        raise MeshError(f"Unsupported {prefix}{phase_label} mass lumping '{lumping}'")

    if validate and np.any(~np.isfinite(ml_e) | (ml_e <= 0.0)):
        prefix = "3D " if ops.dim == 3 else ""
        raise MeshError(
            f"Non-positive or non-finite {prefix}lumped {phase_label} mass "
            f"with lumping='{lumping}' on cell_type='{cell_type}' (min={float(np.min(ml_e)):g})"
        )
    return np.asarray(ml_e, dtype=np.float64)


def block_diag_mass_chunk(
    s_nodes: np.ndarray,
    Me_scalar: np.ndarray,
    n_loc: int,
    ns_all: int,
    dim: int,
) -> sp.csr_matrix:
    """Pack scalar element mass blocks onto ``dim`` interleaved displacement components."""
    s_rr = np.repeat(s_nodes, n_loc, axis=1).ravel()
    s_cc = np.tile(s_nodes, (1, n_loc)).ravel()
    me_flat = Me_scalar.ravel()
    return sp.coo_matrix(
        (
            np.concatenate([me_flat] * dim),
            (
                np.concatenate([dim * s_rr + c for c in range(dim)]),
                np.concatenate([dim * s_cc + c for c in range(dim)]),
            ),
        ),
        shape=(ns_all, ns_all),
    ).tocsr()


def interleaved_dof_indices(s_nodes: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Build flattened COO ``(rows, cols)`` for interleaved vector element matrices."""
    E, n_loc = s_nodes.shape
    nd = dim * n_loc
    dofs = np.empty((E, nd), dtype=np.int64)
    for c in range(dim):
        dofs[:, c::dim] = dim * s_nodes + c
    rr = np.repeat(dofs, nd, axis=1).ravel()
    cc = np.tile(dofs, (1, nd)).ravel()
    return rr, cc


def grad_stiffness_batch(weight: np.ndarray, grads: tuple[np.ndarray, ...]) -> np.ndarray:
    """Accumulate ``sum_d einsum('eq,eqa,eqb->eab', weight, grad_d, grad_d)`` left-to-right."""
    out: np.ndarray = np.einsum("eq,eqa,eqb->eab", weight, grads[0], grads[0])
    for g in grads[1:]:
        out = out + np.einsum("eq,eqa,eqb->eab", weight, g, g)
    return out


def accumulate_radiation_damping(
    model: UnstructuredWaveModel,
    ops: _DimOps,
    nf_all: int,
    *,
    group_by_tag: bool,
) -> sp.csr_matrix | dict[int, sp.csr_matrix] | None:
    """Assemble first-order Sommerfeld radiation boundary damping matrices."""
    mesh = model.mesh
    bquad = ops.boundary_quad(mesh)
    N_b, w_b, n_b = bquad.N, bquad.w, bquad.n_nodes

    total: sp.csr_matrix | None = None
    by_tag: dict[int, sp.csr_matrix] = {}

    for bc in model.spec.fluid_boundaries:
        if bc.kind != "radiation":
            continue
        f_idx = mesh.facet_indices(bc.physical_group)
        if len(f_idx) == 0:
            continue
        facets = mesh.facets[f_idx]
        adj_cells = ops.facet_adjacent_cells(mesh, facets, model.fluid_cells)
        valid = adj_cells >= 0
        if not np.any(valid):
            continue
        facets = facets[valid]
        adj_cells = adj_cells[valid]

        def _region_inv_zc(reg: Mapping[str, Any]) -> float:
            c_val = reg.get("c_fluid", reg.get("c_L"))
            assert c_val is not None
            return 1.0 / (float(reg["rho"]) * float(c_val))

        if not group_by_tag:
            f_nodes = model.global_to_fluid[facets]
            meas = ops.facet_measure(bquad, mesh.nodes[facets])
            inv_zc = np.array(
                [
                    _region_inv_zc(model.cell_tag_to_region[int(mesh.cell_tags[ci])])
                    for ci in adj_cells
                ],
                dtype=np.float64,
            )
            De_rad = np.einsum("eq,qa,qb->eab", inv_zc[:, None] * meas * w_b[None, :], N_b, N_b)
            rr = np.repeat(f_nodes, n_b, axis=1).ravel()
            cc = np.tile(f_nodes, (1, n_b)).ravel()
            d_chunk = sp.coo_matrix((De_rad.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
            d_chunk.eliminate_zeros()
            total = d_chunk if total is None else total + d_chunk
        else:
            adj_tags = mesh.cell_tags[adj_cells]
            for tag in np.unique(adj_tags):
                mask = adj_tags == tag
                ft = facets[mask]
                reg = model.cell_tag_to_region[int(tag)]
                inv_zc_scalar = _region_inv_zc(reg)
                f_nodes = model.global_to_fluid[ft]
                meas = ops.facet_measure(bquad, mesh.nodes[ft])
                De_rad = np.einsum("eq,qa,qb->eab", inv_zc_scalar * meas * w_b[None, :], N_b, N_b)
                rr = np.repeat(f_nodes, n_b, axis=1).ravel()
                cc = np.tile(f_nodes, (1, n_b)).ravel()
                d_chunk = sp.coo_matrix((De_rad.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
                d_chunk.eliminate_zeros()
                t_int = int(tag)
                by_tag[t_int] = d_chunk if t_int not in by_tag else by_tag[t_int] + d_chunk

    return by_tag if group_by_tag else total


# ---------------------------------------------------------------------------
# Vectorized Solid, Fluid & Interface Matrix Assembly
# ---------------------------------------------------------------------------
def assemble_solid_matrices(
    model: UnstructuredWaveModel,
    ops: _DimOps,
    sponge_eval: Any,
    sponge_region_tags: set[int],
) -> tuple[sp.csr_matrix, np.ndarray, sp.csr_matrix, sp.csr_matrix, float, float]:
    """Assemble full-solid ``(M_s, M_s_lump, K_s, D_s, elem_bk_s, elem_bd_s)``."""
    dim = ops.dim
    n_s_nodes = len(model.solid_node_ids)
    ns_all = dim * n_s_nodes
    if ns_all == 0:
        z = sp.csr_matrix((0, 0), dtype=np.float64)
        return z, np.zeros(0, dtype=np.float64), z.copy(), z.copy(), 0.0, 0.0

    mesh = model.mesh
    ct = mesh.cell_type
    lumping = resolve_lumping(ct, model.spec.lumping, dim=dim)

    quad_k = ops.volume_quad(ct, False)
    n_loc = quad_k.N.shape[1]
    separate_mass_quad = ct == "tet15"
    quad_m = ops.volume_quad(ct, True) if separate_mass_quad else quad_k
    nod_quad = ops.nodal_quad(ct, lumping)

    alpha_sp = float(model.cfg["absorb_alpha"])
    beta_sp = float(model.cfg["absorb_beta"])

    M_s: sp.csr_matrix | None = None
    K_s: sp.csr_matrix | None = None
    D_s: sp.csr_matrix | None = None
    m_lump_node = np.zeros(n_s_nodes, dtype=np.float64)
    elem_bk_s = 0.0
    elem_bd_s = 0.0

    solid_tags = np.unique(mesh.cell_tags[model.solid_cells])
    chunk_size = ops.solid_chunk_size(n_loc)

    for tag in solid_tags:
        reg = model.cell_tag_to_region[int(tag)]
        rho = float(reg["rho"])
        D_mat = ops.region_elastic(reg)
        Dv_mat = ops.region_visco(reg)
        has_visco = Dv_mat is not None and bool(np.any(Dv_mat != 0.0))
        allow_sponge = (not sponge_region_tags) or (int(tag) in sponge_region_tags)

        c_indices = model.solid_cells[mesh.cell_tags[model.solid_cells] == tag]
        for start in range(0, len(c_indices), chunk_size):
            batch = c_indices[start : start + chunk_size]
            E = len(batch)
            g_nodes = mesh.cells[batch]
            s_nodes = model.global_to_solid[g_nodes]
            coords_e = mesh.nodes[g_nodes]

            detJ_k, grads = ops.eval_detJ_and_grads(coords_e, quad_k)
            wdet_k = detJ_k * quad_k.w[None, :]
            if separate_mass_quad:
                detJ_m = ops.eval_detJ_only(coords_e, quad_m.dN_ref)
                wdet_m = detJ_m * quad_m.w[None, :]
            else:
                wdet_m = wdet_k

            Me_scalar = np.einsum("eq,qa,qb->eab", rho * wdet_m, quad_m.N, quad_m.N)
            ml_e = compute_element_lumped_mass(
                lumping,
                rho,
                Me_scalar,
                coords_e,
                nod_quad=nod_quad,
                ops=ops,
                cell_type=ct,
                phase_label="solid",
            )
            np.add.at(m_lump_node, s_nodes, ml_e)

            B = ops.build_strain_B(grads, E, len(quad_k.w), n_loc)
            DB = np.einsum("ij,eqja->eqia", D_mat, B)
            Ke = np.einsum("eq,eqia,eqib->eab", wdet_k, B, DB)
            inv_sqrt_m = np.repeat(1.0 / np.sqrt(ml_e), dim, axis=1)
            elem_bk_s = max(elem_bk_s, max_elem_eig(Ke, inv_sqrt_m))

            m_chunk = block_diag_mass_chunk(s_nodes, Me_scalar, n_loc, ns_all, dim)
            M_s = m_chunk if M_s is None else M_s + m_chunk

            rr, cc = interleaved_dof_indices(s_nodes, dim)
            k_chunk = sp.coo_matrix((Ke.ravel(), (rr, cc)), shape=(ns_all, ns_all)).tocsr()
            K_s = k_chunk if K_s is None else K_s + k_chunk

            g_k = (
                sponge_eval(np.einsum("qa,ead->eqd", quad_k.N, coords_e))
                if allow_sponge
                else np.zeros((E, len(quad_k.w)), dtype=np.float64)
            )
            g_m = (
                sponge_eval(np.einsum("qa,ead->eqd", quad_m.N, coords_e))
                if (allow_sponge and separate_mass_quad)
                else g_k
            )
            has_sp = bool(
                (np.any(g_k != 0.0) or np.any(g_m != 0.0)) and (alpha_sp > 0.0 or beta_sp > 0.0)
            )
            if has_visco or has_sp:
                De = np.zeros((E, dim * n_loc, dim * n_loc), dtype=np.float64)
                if has_visco and Dv_mat is not None:
                    DvB = np.einsum("ij,eqja->eqia", Dv_mat, B)
                    De += np.einsum("eq,eqia,eqib->eab", wdet_k, B, DvB)
                if has_sp:
                    if alpha_sp > 0.0:
                        De_m = np.einsum(
                            "eq,qa,qb->eab", alpha_sp * rho * g_m * wdet_m, quad_m.N, quad_m.N
                        )
                        for comp in range(dim):
                            De[:, comp::dim, comp::dim] += De_m
                    if beta_sp > 0.0:
                        De += np.einsum("eq,eqia,eqib->eab", beta_sp * g_k * wdet_k, B, DB)
                elem_bd_s = max(elem_bd_s, max_elem_eig(De, inv_sqrt_m))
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

    M_s_lump = np.repeat(m_lump_node, dim)
    return M_s, M_s_lump, K_s, D_s, elem_bk_s, elem_bd_s


def assemble_fluid_matrices(
    model: UnstructuredWaveModel,
    ops: _DimOps,
    sponge_eval: Any,
    sponge_region_tags: set[int],
) -> tuple[sp.csr_matrix, np.ndarray, sp.csr_matrix, sp.csr_matrix, float, float]:
    """Assemble full-fluid ``(M_p_full, M_p_lump_full, K_p_full, D_p_full, elem_bk_p, elem_bd_p)``."""
    nf_all = len(model.fluid_node_ids)
    if nf_all == 0:
        z = sp.csr_matrix((0, 0), dtype=np.float64)
        return z, np.zeros(0, dtype=np.float64), z.copy(), z.copy(), 0.0, 0.0

    mesh = model.mesh
    ct = mesh.cell_type
    lumping = resolve_lumping(ct, model.spec.lumping, dim=ops.dim)

    quad_k = ops.volume_quad(ct, False)
    n_loc = quad_k.N.shape[1]
    separate_mass_quad = ct == "tet15"
    quad_m = ops.volume_quad(ct, True) if separate_mass_quad else quad_k
    nod_quad = ops.nodal_quad(ct, lumping)

    alpha_sp = float(model.cfg["absorb_alpha"])
    beta_sp = float(model.cfg["absorb_beta"])

    M_p: sp.csr_matrix | None = None
    K_p: sp.csr_matrix | None = None
    D_p: sp.csr_matrix | None = None
    m_lump = np.zeros(nf_all, dtype=np.float64)
    elem_bk_p = 0.0
    elem_bd_p = 0.0

    fluid_tags = np.unique(mesh.cell_tags[model.fluid_cells])
    chunk_size = ops.fluid_chunk_size(n_loc)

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

            detJ_k, grads = ops.eval_detJ_and_grads(coords_e, quad_k)
            wdet_k = detJ_k * quad_k.w[None, :]
            if separate_mass_quad:
                detJ_m = ops.eval_detJ_only(coords_e, quad_m.dN_ref)
                wdet_m = detJ_m * quad_m.w[None, :]
            else:
                wdet_m = wdet_k

            Me = np.einsum("eq,qa,qb->eab", inv_K * wdet_m, quad_m.N, quad_m.N)
            Ke = grad_stiffness_batch(inv_rho * wdet_k, grads)

            ml_e = compute_element_lumped_mass(
                lumping,
                inv_K,
                Me,
                coords_e,
                nod_quad=nod_quad,
                ops=ops,
                cell_type=ct,
                phase_label="fluid",
            )
            np.add.at(m_lump, f_nodes, ml_e)
            inv_sqrt_m = 1.0 / np.sqrt(ml_e)
            elem_bk_p = max(elem_bk_p, max_elem_eig(Ke, inv_sqrt_m))

            rr = np.repeat(f_nodes, n_loc, axis=1).ravel()
            cc = np.tile(f_nodes, (1, n_loc)).ravel()
            m_chunk = sp.coo_matrix((Me.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
            k_chunk = sp.coo_matrix((Ke.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
            M_p = m_chunk if M_p is None else M_p + m_chunk
            K_p = k_chunk if K_p is None else K_p + k_chunk

            g_k = (
                sponge_eval(np.einsum("qa,ead->eqd", quad_k.N, coords_e))
                if allow_sponge
                else np.zeros((len(batch), len(quad_k.w)), dtype=np.float64)
            )
            g_m = (
                sponge_eval(np.einsum("qa,ead->eqd", quad_m.N, coords_e))
                if (allow_sponge and separate_mass_quad)
                else g_k
            )
            if (np.any(g_k != 0.0) or np.any(g_m != 0.0)) and (alpha_sp > 0.0 or beta_sp > 0.0):
                De = np.zeros((len(batch), n_loc, n_loc), dtype=np.float64)
                if alpha_sp > 0.0:
                    De += np.einsum(
                        "eq,qa,qb->eab", alpha_sp * inv_K * g_m * wdet_m, quad_m.N, quad_m.N
                    )
                if beta_sp > 0.0:
                    De += grad_stiffness_batch(beta_sp * inv_rho * g_k * wdet_k, grads)
                elem_bd_p = max(elem_bd_p, max_elem_eig(De, inv_sqrt_m))
                d_chunk = sp.coo_matrix((De.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
                d_chunk.eliminate_zeros()
                D_p = d_chunk if D_p is None else D_p + d_chunk

    D_p_rad = accumulate_radiation_damping(model, ops, nf_all, group_by_tag=False)
    assert not isinstance(D_p_rad, dict)
    if D_p_rad is not None:
        D_p = D_p_rad if D_p is None else D_p + D_p_rad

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


def assemble_interface_coupling(model: UnstructuredWaveModel, ops: _DimOps) -> sp.csr_matrix:
    """Assemble curved fluid-solid interface coupling ``C_full``."""
    ns_all = model.n_solid_all_dofs
    nf_all = model.n_fluid_all_dofs
    if ns_all == 0 or nf_all == 0:
        return sp.csr_matrix((ns_all, nf_all), dtype=np.float64)

    mesh = model.mesh
    is_solid_cell = np.zeros(mesh.n_cells, dtype=bool)
    is_fluid_cell = np.zeros(mesh.n_cells, dtype=bool)
    is_solid_cell[model.solid_cells] = True
    is_fluid_cell[model.fluid_cells] = True

    iface_facets, solid_cells = ops.discover_fluid_solid_facets(mesh, is_solid_cell, is_fluid_cell)
    if len(iface_facets) == 0:
        return sp.csr_matrix((ns_all, nf_all), dtype=np.float64)

    bquad = ops.boundary_quad(mesh)
    n_corners = ops.n_cell_corners(mesh.cell_type)
    solid_centroids = np.mean(mesh.nodes[mesh.cells[solid_cells, :n_corners]], axis=1)
    coords_f = mesh.nodes[iface_facets]
    meas, n_vec = ops.facet_measure_and_normal(bquad, coords_f, solid_centroids)

    w_n = (bquad.w[None, :] * meas)[:, :, None] * n_vec
    s_nodes = model.global_to_solid[iface_facets]
    f_nodes = model.global_to_fluid[iface_facets]
    dim = ops.dim

    c_blocks = [
        np.einsum("eq,qa,qb->eab", w_n[:, :, comp], bquad.N, bquad.N).ravel() for comp in range(dim)
    ]
    rows = np.concatenate(
        [np.repeat(dim * s_nodes + comp, bquad.n_nodes, axis=1).ravel() for comp in range(dim)]
    )
    cc = np.tile(f_nodes, (1, bquad.n_nodes)).ravel()
    C_full = sp.coo_matrix(
        (np.concatenate(c_blocks), (rows, np.concatenate([cc] * dim))),
        shape=(ns_all, nf_all),
    ).tocsr()
    C_full.eliminate_zeros()
    return C_full


# ---------------------------------------------------------------------------
# Forcing Vectors & Dirichlet Pressure Lifting
# ---------------------------------------------------------------------------
def _normalized_force_direction(cfg: Mapping[str, Any], dim: int, label: str) -> tuple[float, ...]:
    fx = float(cfg.get("source_fx", 0.0))
    fy = float(cfg.get("source_fy", -1.0))
    if dim == 2:
        norm = math.hypot(fx, fy)
        if norm <= 0.0 or not math.isfinite(norm):
            raise ValueError(f"2D {label} direction (fx, fy) must be finite and non-zero")
        return (fx / norm, fy / norm)
    fz = float(cfg.get("source_fz", 0.0))
    norm = math.hypot(fx, fy, fz)
    if norm <= 0.0 or not math.isfinite(norm):
        raise ValueError(f"3D {label} direction (fx, fy, fz) must be finite and non-zero")
    return (fx / norm, fy / norm, fz / norm)


def assemble_forcing(
    model: UnstructuredWaveModel,
    ops: _DimOps,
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
    """Assemble unit-amplitude forcing vectors and Dirichlet pressure lifting."""
    cfg = model.cfg
    mesh = model.mesh
    dim = ops.dim
    kind = str(cfg["source_kind"]).strip().lower()
    ns_all = model.n_solid_all_dofs
    nf_all = model.n_fluid_all_dofs

    F_s_full = np.zeros(ns_all, dtype=np.float64)
    F_p0_full = np.zeros(nf_all, dtype=np.float64)
    pres_vec: np.ndarray | None = None

    bquad = ops.boundary_quad(mesh)
    region_tags = {reg["name"]: tag for tag, reg in model.cell_tag_to_region.items()}
    profile = str(cfg.get("spatial_profile") or "gaussian").strip().lower()
    width = float(cfg.get("excitation_width") or 0.0)
    sigma = width / 3.0 if width > 0.0 else 0.0
    piston_r = float(cfg.get("piston_radius") or 0.0)

    src_center_raw = cfg.get("source_center")
    if src_center_raw is not None:
        src_c = np.asarray(src_center_raw, dtype=np.float64)
    else:
        src_c = np.array([float(cfg.get("source_x", 0.0)), float(model.load_y)], dtype=np.float64)

    def _spatial_env(pts: np.ndarray) -> np.ndarray:
        if profile == "uniform":
            return np.ones(pts.shape[:-1], dtype=np.float64)
        if dim == 3 and profile == "piston":
            r = np.linalg.norm(pts - src_c, axis=-1)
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
            return np.ones(pts.shape[:-1], dtype=np.float64)
        if dim == 2:
            d2 = (pts[..., 0] - src_c[0]) ** 2 + (pts[..., 1] - src_c[1]) ** 2
        else:
            d2 = np.sum((pts - src_c) ** 2, axis=-1)
        out: np.ndarray = np.exp(-0.5 * d2 / (sigma * sigma))
        return out

    if kind == "traction":
        facets, adj = model.source_facets, model.source_cells
        assert facets is not None and adj is not None
        s_nodes = model.global_to_solid[facets]
        coords_f = mesh.nodes[facets]
        pts_q = np.einsum("qa,ead->eqd", bquad.N, coords_f)
        env = _spatial_env(pts_q)

        orient = str(cfg.get("source_orientation") or "global").strip().lower()
        if orient == "global":
            meas = ops.facet_measure(bquad, coords_f)
            f_dir = _normalized_force_direction(cfg, dim, "source force")
            dir_q = np.broadcast_to(np.array(f_dir, dtype=np.float64), pts_q.shape).copy()
        else:
            if dim == 3 and orient == "tangent":
                raise ValueError(
                    "source_orientation='tangent' is ambiguous in 3D; use 'global' with "
                    "(source_fx, source_fy, source_fz), or 'normal'/'inward_normal'."
                )
            n_corners = ops.n_cell_corners(mesh.cell_type)
            centroids = np.mean(mesh.nodes[mesh.cells[adj, :n_corners]], axis=1)
            meas, n_q = ops.facet_measure_and_normal(bquad, coords_f, centroids)
            if orient == "inward_normal":
                dir_q = -n_q
            elif orient == "normal":
                dir_q = n_q
            elif dim == 2 and orient == "tangent":
                dir_q = np.stack([-n_q[:, :, 1], n_q[:, :, 0]], axis=2)
            else:
                if dim == 2:
                    raise ValueError(
                        f"Unknown source_orientation {orient!r}; "
                        "choose global|normal|inward_normal|tangent"
                    )
                raise ValueError(
                    f"Unknown 3D source_orientation {orient!r}; choose global|normal|inward_normal"
                )

        wmeas_env = bquad.w[None, :] * meas * env
        for comp in range(dim):
            fe = np.einsum("eq,qa->ea", wmeas_env * dir_q[:, :, comp], bquad.N)
            np.add.at(F_s_full, dim * s_nodes + comp, fe)

    elif kind in ("body_force", "acoustic_volume"):
        if profile == "piston":
            raise ValueError(
                f"spatial_profile='piston' is not supported for {kind!r}; "
                "use 'gaussian' or 'uniform'."
            )
        solid = kind == "body_force"
        if solid and profile == "gaussian" and sigma <= 0.0:
            prefix = "3D " if dim == 3 else ""
            raise ValueError(f"Gaussian {prefix}body_force requires positive excitation_width")
        target_cells = model.solid_cells if solid else model.fluid_cells
        if cfg.get("source_region") is not None:
            src_reg_name = str(cfg["source_region"])
            if src_reg_name not in region_tags:
                prefix = "3D " if dim == 3 else ""
                raise MeshError(f"Unknown {prefix}source_region {src_reg_name!r} for {kind} source")
            target_cells = target_cells[mesh.cell_tags[target_cells] == region_tags[src_reg_name]]
        if not len(target_cells):
            prefix = "3D " if dim == 3 else ""
            raise MeshError(f"No matching {prefix}cells for {kind} source")

        quad_q = ops.volume_quad(mesh.cell_type, True)
        nodes_map = model.global_to_solid if solid else model.global_to_fluid
        load = np.zeros(ns_all // dim, dtype=np.float64) if solid else F_p0_full
        gauss_norm = (
            (1.0 / ((2.0 * math.pi * sigma * sigma) ** 1.5)) if (dim == 3 and sigma > 0.0) else 1.0
        )
        for start in range(0, len(target_cells), ops.body_chunk_size):
            g_nodes = mesh.cells[target_cells[start : start + ops.body_chunk_size]]
            coords_e = mesh.nodes[g_nodes]
            detJ = ops.eval_detJ_only(coords_e, quad_q.dN_ref)
            weights = detJ * quad_q.w[None, :]
            if profile == "gaussian" and sigma > 0.0:
                pts_q = np.einsum("qa,ead->eqd", quad_q.N, coords_e)
                if dim == 2:
                    weights *= _spatial_env(pts_q) / (2.0 * math.pi * sigma * sigma)
                else:
                    weights *= _spatial_env(pts_q) * gauss_norm
            elif dim == 3 and profile != "uniform":
                pts_q = np.einsum("qa,ead->eqd", quad_q.N, coords_e)
                weights *= _spatial_env(pts_q)
            np.add.at(load, nodes_map[g_nodes], weights @ quad_q.N)
        if solid:
            f_dir = _normalized_force_direction(cfg, dim, "body_force")
            if profile == "uniform":
                load /= load.sum()
            for comp in range(dim):
                F_s_full[comp::dim] = f_dir[comp] * load

    elif kind == "acoustic_normal_acceleration":
        facets = model.source_facets
        assert facets is not None
        f_nodes = model.global_to_fluid[facets]
        coords_f = mesh.nodes[facets]
        pts_q = np.einsum("qa,ead->eqd", bquad.N, coords_f)
        meas = ops.facet_measure(bquad, coords_f)
        fe = np.einsum("eq,qa->ea", bquad.w[None, :] * meas * _spatial_env(pts_q), bquad.N)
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
        prefix = "3D " if dim == 3 else ""
        raise ValueError(f"Unsupported {prefix}source_kind '{kind}'")

    F_s_vec: np.ndarray | None = None
    if ns_all > 0 and model.n_solid_dofs > 0:
        fs_red = F_s_full[model.free_s_idx]
        if np.any(fs_red != 0.0):
            F_s_vec = fs_red
    F_p0_vec: np.ndarray | None = None
    if nf_all > 0 and model.n_fluid_dofs > 0:
        fp_red = F_p0_full[model.free_p_idx]
        if np.any(fp_red != 0.0):
            F_p0_vec = fp_red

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
# Isoparametric Sensor Projection
# ---------------------------------------------------------------------------
def assemble_sensors(
    model: UnstructuredWaveModel,
    ops: _DimOps,
    pres_vec: np.ndarray | None,
) -> _SensorProjection:
    """Build exact 2D or 3D isoparametric sparse sensor projection operators."""
    coords = model.sensor_coords
    n_sens = len(coords)
    obs = model.observable
    on_fluid = obs in ("pressure", "particle_velocity")
    mesh = model.mesh
    dim = ops.dim

    if n_sens == 0:
        z_s = sp.csr_matrix((0, model.n_solid_dofs), dtype=np.float64)
        z_f = sp.csr_matrix((0, model.n_fluid_dofs), dtype=np.float64)
        if on_fluid:
            return _SensorProjection(
                S_disp=None,
                S_vel=None,
                S_pres=z_f,
                S_pvel=tuple(z_f.copy() for _ in range(dim)),
                sens_p_off=None,
                sens_g_offs=None,
            )
        return _SensorProjection(
            S_disp=z_s,
            S_vel=z_s.copy(),
            S_pres=None,
            S_pvel=None,
            sens_p_off=None,
            sens_g_offs=None,
        )

    cand_cells = model.fluid_cells if on_fluid else model.solid_cells
    if model.spec.sensors.region is not None:
        rtag = model.sensor_region["tag"]
        cand_cells = cand_cells[mesh.cell_tags[cand_cells] == rtag]
    if len(cand_cells) == 0:
        prefix = "3D " if dim == 3 else ""
        raise MeshError(
            f"No {prefix}{'fluid' if on_fluid else 'solid'} cells available "
            f"for sensor observable '{obs}'"
        )

    n_corners = ops.n_cell_corners(mesh.cell_type)
    centroids = np.mean(mesh.nodes[mesh.cells[cand_cells, :n_corners]], axis=1)
    cand_bboxes: tuple[tuple[np.ndarray, np.ndarray], ...] | None = None
    bbox_tol = ops.sensor_bbox_tol_factor * max(mesh.quality.h_max, 1e-12)

    def _try_cell(
        idx: int, pt: np.ndarray
    ) -> tuple[int, np.ndarray, tuple[np.ndarray, ...]] | None:
        ci = int(cand_cells[idx])
        ok, N, grads = ops.invert_point_in_cell(mesh.cell_type, mesh.nodes[mesh.cells[ci]], pt)
        return (ci, N, grads) if ok else None

    def _bbox_hits(pt: np.ndarray) -> np.ndarray:
        nonlocal cand_bboxes
        if cand_bboxes is None:
            pts_c = mesh.nodes[mesh.cells[cand_cells]]
            cand_bboxes = tuple(
                (pts_c[:, :, axis].min(axis=1), pts_c[:, :, axis].max(axis=1))
                for axis in range(dim)
            )
        mask = np.ones(len(cand_cells), dtype=bool)
        for axis in range(dim):
            lo, hi = cand_bboxes[axis]
            mask &= (pt[axis] >= lo - bbox_tol) & (pt[axis] <= hi + bbox_tol)
        return np.flatnonzero(mask)

    located = locate_points_in_mesh_cells(
        centroids,
        coords,
        _try_cell,
        _bbox_hits,
        k_try=ops.sensor_k_try,
        dim=dim,
        phase_label="fluid" if on_fluid else "solid",
    )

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
        for si, (_, hit) in enumerate(located):
            ci, N, _ = hit
            sensor_tags[si] = mesh.cell_tags[ci]
            s_nodes = model.global_to_solid[mesh.cells[ci]]
            for a, sn in enumerate(s_nodes):
                w = float(N[a])
                if w == 0.0:
                    continue
                for comp in range(dim):
                    fid = int(s_full_to_free[dim * sn + comp])
                    if fid >= 0:
                        rows.append(dim * si + comp)
                        cols.append(fid)
                        vals.append(w)
        S_disp = sp.coo_matrix(
            (vals, (rows, cols)), shape=(dim * n_sens, model.n_solid_dofs)
        ).tocsr()
        S_disp.eliminate_zeros()
        _record_regions()
        return _SensorProjection(
            S_disp=S_disp,
            S_vel=S_disp.copy(),
            S_pres=None,
            S_pvel=None,
            sens_p_off=None,
            sens_g_offs=None,
        )

    f_full_to_free = np.full(model.n_fluid_all_dofs, -1, dtype=np.int64)
    f_full_to_free[model.free_p_idx] = np.arange(model.n_fluid_dofs, dtype=np.int64)

    p_r: list[int] = []
    p_c: list[int] = []
    p_v: list[float] = []
    g_r: list[list[int]] = [[] for _ in range(dim)]
    g_c: list[list[int]] = [[] for _ in range(dim)]
    g_v: list[list[float]] = [[] for _ in range(dim)]

    sens_p_off = np.zeros(n_sens, dtype=np.float64) if pres_vec is not None else None
    sens_g_offs = (
        [np.zeros(n_sens, dtype=np.float64) for _ in range(dim)] if pres_vec is not None else None
    )

    for si, (_, hit) in enumerate(located):
        ci, N, grads = hit
        sensor_tags[si] = mesh.cell_tags[ci]
        inv_rho = 1.0 / float(model.cell_tag_to_region[int(mesh.cell_tags[ci])]["rho"])
        f_nodes = model.global_to_fluid[mesh.cells[ci]]
        for a, fn in enumerate(f_nodes):
            w = float(N[a])
            wg = tuple(-inv_rho * float(grads[comp][a]) for comp in range(dim))
            free_id = int(f_full_to_free[fn])
            if free_id >= 0:
                if w != 0.0:
                    p_r.append(si)
                    p_c.append(free_id)
                    p_v.append(w)
                for comp in range(dim):
                    if wg[comp] != 0.0:
                        g_r[comp].append(si)
                        g_c[comp].append(free_id)
                        g_v[comp].append(wg[comp])
            elif pres_vec is not None:
                pv = float(pres_vec[fn])
                assert sens_p_off is not None and sens_g_offs is not None
                sens_p_off[si] += w * pv
                for comp in range(dim):
                    sens_g_offs[comp][si] += wg[comp] * pv

    S_pres = sp.coo_matrix((p_v, (p_r, p_c)), shape=(n_sens, model.n_fluid_dofs)).tocsr()
    S_pres.eliminate_zeros()
    S_pvel_list = []
    for comp in range(dim):
        mat = sp.coo_matrix(
            (g_v[comp], (g_r[comp], g_c[comp])), shape=(n_sens, model.n_fluid_dofs)
        ).tocsr()
        mat.eliminate_zeros()
        S_pvel_list.append(mat)

    if sens_p_off is not None and not np.any(sens_p_off != 0.0):
        sens_p_off = None
    g_offs_tuple: tuple[np.ndarray, ...] | None = None
    if sens_g_offs is not None and any(np.any(arr != 0.0) for arr in sens_g_offs):
        g_offs_tuple = tuple(sens_g_offs)

    _record_regions()
    return _SensorProjection(
        S_disp=None,
        S_vel=None,
        S_pres=S_pres,
        S_pvel=tuple(S_pvel_list),
        sens_p_off=sens_p_off,
        sens_g_offs=g_offs_tuple,
    )


# ---------------------------------------------------------------------------
# Model Construction & Operator Assembly Entrypoints
# ---------------------------------------------------------------------------
def build_model_core(
    cfg: Mapping[str, Any],
    summary: Mapping[str, Any],
    spec: IrregularGeometrySpec,
    mesh: UnstructuredMesh,
    ops: _DimOps,
) -> UnstructuredWaveModel:
    """Bind regions, BCs, source, and sensors onto ``mesh`` into an ``UnstructuredWaveModel``."""
    dim = ops.dim
    binding = resolve_unstructured_regions(spec, mesh)

    def _adj_fn(f_idx: np.ndarray, allowed: np.ndarray) -> np.ndarray:
        return ops.facet_adjacent_cells(mesh, mesh.facets[f_idx], allowed)

    bnd = resolve_unstructured_boundaries(spec, mesh, binding, facet_adjacent_fn=_adj_fn)
    src = resolve_unstructured_source_facets(
        cfg,
        mesh,
        binding,
        bnd,
        facet_adjacent_fn=_adj_fn,
        source_group_fn=ops.source_boundary_group,
    )
    resolved_cfg = ops.resolve_source(cfg, mesh, src.facets)

    ns_all = dim * len(binding.solid_node_ids)
    nf_all = len(binding.fluid_node_ids)
    free_s_idx = np.flatnonzero(~bnd.solid_fixed_mask.ravel()).astype(np.int64)
    fluid_fixed = bnd.fluid_fixed_mask.copy()
    if src.driven_fluid_nodes is not None:
        fluid_fixed[src.driven_fluid_nodes] = True
    free_p_idx = np.flatnonzero(~fluid_fixed).astype(np.int64)
    if not (free_s_idx.size or free_p_idx.size):
        prefix = "3D " if dim == 3 else ""
        raise MeshError(f"Boundary conditions constrain all {prefix}degrees of freedom")

    sens = resolve_unstructured_sensors(spec, mesh, binding)
    sensor_coords = sens.coords
    sensor_x = (
        sensor_coords[:, 0].copy() if len(sensor_coords) > 0 else np.zeros(0, dtype=np.float64)
    )
    sensor_y = float(np.mean(sensor_coords[:, 1])) if len(sensor_coords) > 0 else 0.0
    sensor_z: np.ndarray | None = (
        (sensor_coords[:, 2].copy() if len(sensor_coords) > 0 else np.zeros(0, dtype=np.float64))
        if dim == 3
        else None
    )

    src_c_raw = resolved_cfg.get("source_center")
    load_y = (
        float(src_c_raw[1]) if src_c_raw is not None else float(resolved_cfg.get("source_y") or 0.0)
    )

    duration, mesh_freq, plate_len, h_min, h_max = resolve_unstructured_layout_params(
        resolved_cfg, mesh
    )
    layout = UnstructuredLayout(
        duration=duration,
        mesh_frequency=mesh_freq,
        plate_length=plate_len,
        h_min=h_min,
        h_max=h_max,
    )

    return UnstructuredWaveModel(
        cfg=dict(resolved_cfg),
        summary=dict(summary),
        spec=spec,
        mesh=mesh,
        layout=layout,
        solid_node_ids=binding.solid_node_ids,
        fluid_node_ids=binding.fluid_node_ids,
        global_to_solid=binding.global_to_solid,
        global_to_fluid=binding.global_to_fluid,
        free_s_idx=free_s_idx,
        free_p_idx=free_p_idx,
        n_solid_all_dofs=ns_all,
        n_solid_dofs=len(free_s_idx),
        n_fluid_all_dofs=nf_all,
        n_fluid_dofs=len(free_p_idx),
        solid_cells=binding.solid_cells,
        fluid_cells=binding.fluid_cells,
        cell_tag_to_region=dict(binding.cell_tag_to_region),
        observable=sens.observable,
        sensor_coords=sensor_coords,
        sensor_x=sensor_x,
        sensor_y=sensor_y,
        sensor_region=sens.primary_region,
        load_y=load_y,
        source_facets=src.facets,
        source_cells=src.cells,
        dim=dim,
        sensor_z=sensor_z,
    )


def assemble_operators_core(model: UnstructuredWaveModel, ops: _DimOps) -> SparseWaveOperators:
    """Assemble full and free-DOF 2D or 3D :class:`SparseWaveOperators` for ``model``."""
    from wavesimfem.sparse_ops import SparseWaveOperators

    dim = ops.dim
    region_tags = {reg["name"]: tag for tag, reg in model.cell_tag_to_region.items()}
    sponge_eval, sponge_tags = build_sponge_evaluator(
        model.spec.sponge, model.mesh, region_tags, dim=dim
    )

    M_s_full, M_s_lump_full, K_s_full, D_s_full, elem_bk_s, elem_bd_s = assemble_solid_matrices(
        model, ops, sponge_eval, sponge_tags
    )
    M_p_full, M_p_lump_full, K_p_full, D_p_full, elem_bk_p, elem_bd_p = assemble_fluid_matrices(
        model, ops, sponge_eval, sponge_tags
    )
    C_full = assemble_interface_coupling(model, ops)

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

    F_s_vec, F_p0_vec, F_p_ddp_vec, F_p_dp_vec, pres_vec = assemble_forcing(
        model, ops, M_p_full, K_p_full, D_p_full, C_full
    )
    sens = assemble_sensors(model, ops, pres_vec)

    S_pvel_x = sens.S_pvel[0] if sens.S_pvel is not None else None
    S_pvel_y = sens.S_pvel[1] if sens.S_pvel is not None else None
    S_pvel_z = sens.S_pvel[2] if (dim == 3 and sens.S_pvel is not None) else None
    sens_gx_off = sens.sens_g_offs[0] if sens.sens_g_offs is not None else None
    sens_gy_off = sens.sens_g_offs[1] if sens.sens_g_offs is not None else None
    sens_gz_off = sens.sens_g_offs[2] if (dim == 3 and sens.sens_g_offs is not None) else None

    kwargs: dict[str, Any] = {
        "model": model,
        "M_s": M_s,
        "M_s_lump": M_s_lump,
        "K_s": K_s,
        "D_s": D_s,
        "M_p": M_p,
        "M_p_lump": M_p_lump,
        "K_p": K_p,
        "D_p": D_p,
        "M_p_full": M_p_full,
        "K_p_full": K_p_full,
        "D_p_full": D_p_full,
        "free_p_idx": fp,
        "C": C,
        "C_full": C_full,
        "F_s_vec": F_s_vec,
        "F_p0_vec": F_p0_vec,
        "F_p_ddp_vec": F_p_ddp_vec,
        "F_p_dp_vec": F_p_dp_vec,
        "pres_vec": pres_vec,
        "S_disp": sens.S_disp,
        "S_vel": sens.S_vel,
        "S_pres": sens.S_pres,
        "S_pvel_x": S_pvel_x,
        "S_pvel_y": S_pvel_y,
        "sens_pres_val": sens.sens_p_off,
        "sens_pres_grad_x": sens_gx_off,
        "sens_pres_grad_y": sens_gy_off,
        "x_coords": np.zeros(0, dtype=np.float64),
        "y_solid": np.zeros(0, dtype=np.float64),
        "y_fluid": np.zeros(0, dtype=np.float64),
        "element_bounds": {
            "stiffness_solid": elem_bk_s,
            "damping_solid": elem_bd_s,
            "stiffness_fluid": elem_bk_p,
            "damping_fluid": elem_bd_p,
        },
    }
    if dim == 3:
        kwargs["S_pvel_z"] = S_pvel_z
        kwargs["sens_pres_grad_z"] = sens_gz_off
        kwargs["z_coords"] = np.zeros(0, dtype=np.float64)
        kwargs["dim"] = 3
    return SparseWaveOperators(**kwargs)
