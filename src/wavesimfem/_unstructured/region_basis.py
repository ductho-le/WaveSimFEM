"""Dimension-independent per-region differentiable operator basis assembly."""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp

from wavesimfem._unstructured.assembly import (
    accumulate_radiation_damping,
    block_diag_mass_chunk,
    build_sponge_evaluator,
    compute_element_lumped_mass,
    grad_stiffness_batch,
    interleaved_dof_indices,
    resolve_lumping,
)
from wavesimfem._unstructured.types import UnstructuredWaveModel, _DimOps


def assemble_region_basis_core(
    model: UnstructuredWaveModel,
    ops: _DimOps,
    *,
    base_ops: Any,
    basis_mats: tuple[np.ndarray, ...],
) -> Any:
    """Assemble per-region & per-Voigt operator basis for 2D or 3D unstructured models."""
    from wavesimfem.sparse_ops import FluidRegionBasis, RegionOperatorBasis, SolidRegionBasis

    dim = ops.dim
    mesh = model.mesh
    ct = mesh.cell_type
    lumping = resolve_lumping(ct, model.spec.lumping, dim=dim)

    quad_k = ops.volume_quad(ct, False)
    n_loc = quad_k.N.shape[1]
    separate_mass_quad = ct == "tet15"
    quad_m = ops.volume_quad(ct, True) if separate_mass_quad else quad_k
    nod_quad = ops.nodal_quad(ct, lumping)

    region_tags = {reg["name"]: tag for tag, reg in model.cell_tag_to_region.items()}
    sponge_eval, sponge_region_tags = build_sponge_evaluator(
        model.spec.sponge, model.mesh, region_tags, dim=dim
    )
    alpha_sp = float(model.cfg["absorb_alpha"])
    beta_sp = float(model.cfg["absorb_beta"])
    n_basis = len(basis_mats)

    fs = model.free_s_idx
    fp = model.free_p_idx
    ns_all = model.n_solid_all_dofs
    nf_all = model.n_fluid_all_dofs
    ns = model.n_solid_dofs
    np_ = model.n_fluid_dofs
    chunk_size = ops.region_basis_chunk_size(n_loc)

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
        D_mat = ops.region_elastic(reg)
        D_base = ops.elastic_to_voigt_base(D_mat)
        Dv_mat = ops.region_visco(reg)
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

            detJ_k, grads = ops.eval_detJ_and_grads(coords_e, quad_k)
            wdet_k = detJ_k * quad_k.w[None, :]
            if separate_mass_quad:
                detJ_m = ops.eval_detJ_only(coords_e, quad_m.dN_ref)
                wdet_m = detJ_m * quad_m.w[None, :]
            else:
                wdet_m = wdet_k

            ml_e = compute_element_lumped_mass(
                lumping,
                rho,
                None,
                coords_e,
                nod_quad=nod_quad,
                ops=ops,
                N_m=quad_m.N,
                wdet_m=wdet_m,
                cell_type=ct,
                phase_label="solid",
                validate=False,
            )
            np.add.at(m_lump_node, s_nodes, ml_e)

            B = ops.build_strain_B(grads, E, len(quad_k.w), n_loc)
            rr, cc = interleaved_dof_indices(s_nodes, dim)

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
                sponge_eval(np.einsum("qa,ead->eqd", quad_k.N, coords_e))
                if allow_sponge
                else np.zeros((E, len(quad_k.w)), dtype=np.float64)
            )
            g_m = (
                sponge_eval(np.einsum("qa,ead->eqd", quad_m.N, coords_e))
                if (allow_sponge and separate_mass_quad)
                else g_k
            )
            if np.any(g_k != 0.0) or np.any(g_m != 0.0):
                if alpha_sp > 0.0:
                    De_m = np.einsum(
                        "eq,qa,qb->eab", alpha_sp * rho * g_m * wdet_m, quad_m.N, quad_m.N
                    )
                    dmc = block_diag_mass_chunk(s_nodes, De_m, n_loc, ns_all, dim)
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

        M_L_full = np.repeat(m_lump_node, dim)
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

    rad_by_tag: dict[int, sp.csr_matrix] = {}
    if fluid_tags:
        rad_res = accumulate_radiation_damping(model, ops, nf_all, group_by_tag=True)
        assert isinstance(rad_res, dict)
        rad_by_tag = rad_res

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

            detJ_k, grads = ops.eval_detJ_and_grads(coords_e, quad_k)
            wdet_k = detJ_k * quad_k.w[None, :]
            if separate_mass_quad:
                detJ_m = ops.eval_detJ_only(coords_e, quad_m.dN_ref)
                wdet_m = detJ_m * quad_m.w[None, :]
            else:
                wdet_m = wdet_k

            Ke = grad_stiffness_batch(inv_rho * wdet_k, grads)
            ml_e = compute_element_lumped_mass(
                lumping,
                inv_K,
                None,
                coords_e,
                nod_quad=nod_quad,
                ops=ops,
                N_m=quad_m.N,
                wdet_m=wdet_m,
                cell_type=ct,
                phase_label="fluid",
                validate=False,
            )
            np.add.at(m_lump, f_nodes, ml_e)

            rr = np.repeat(f_nodes, n_loc, axis=1).ravel()
            cc = np.tile(f_nodes, (1, n_loc)).ravel()
            kc = sp.coo_matrix((Ke.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
            K_r = kc if K_r is None else K_r + kc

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
            if np.any(g_k != 0.0) or np.any(g_m != 0.0):
                if alpha_sp > 0.0:
                    Dem = np.einsum(
                        "eq,qa,qb->eab", alpha_sp * inv_K * g_m * wdet_m, quad_m.N, quad_m.N
                    )
                    dmc = sp.coo_matrix((Dem.ravel(), (rr, cc)), shape=(nf_all, nf_all)).tocsr()
                    D_ms_r = dmc if D_ms_r is None else D_ms_r + dmc
                if beta_sp > 0.0:
                    Dek = grad_stiffness_batch(beta_sp * inv_rho * g_k * wdet_k, grads)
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
        ops=base_ops,
        solid_regions=tuple(solid_regions),
        fluid_regions=tuple(fluid_regions),
        sensor_fluid_region_idx=sens_f_idx,
        sensor_fluid_region_indices=sens_f_indices,
    )
