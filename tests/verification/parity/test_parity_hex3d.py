"""Unstructured / curved 3D hexahedral cross-engine parity tests (UHex CPU/CUDA, UCSR CPU/CUDA, Implicit)."""

from __future__ import annotations

import copy
import math
from dataclasses import replace
from functools import lru_cache
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp_s
from tests.verification.parity._matrix import (
    UNSTRUCTURED_HEX_CASES,
    HexParityCase,
    build_box_hex_mesh,
)
from tests.verification.parity._runner import (
    HAS_GMSH,
    HAS_GPU,
    assert_implicit_crosscheck,
    assert_result_parity,
    compute_history_rel_error,
    make_pytest_param,
    parity_rtol,
    synced_dt_and_duration_hex,
)

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.constitutive_3d import (
    isotropic_voigt_3d,
    matrix_to_voigt21,
    rotate_voigt_3d,
    rotation_matrix_y,
    voigt21_to_matrix,
)
from wavesimfem.geometry_spec import parse_irregular_spec
from wavesimfem.materials import structure_from_config
from wavesimfem.matrix_free import (
    build_unstructured_hex_model_3d,
    solve_unstructured_hex_3d,
    unstructured_hex3d_bounds,
)
from wavesimfem.matrix_free.model import _precompute_source_table
from wavesimfem.meshing import (
    UnstructuredMesh,
    build_irregular_cavity_3d_mesh,
    build_sphere_in_fluid_mesh,
)
from wavesimfem.solvers import solve_explicit_csr, solve_implicit
from wavesimfem.unstructured_ops_3d import (
    assemble_unstructured_operators_3d,
    build_unstructured_model_3d,
)

IMPLICIT_CROSSCHECK_RTOL = 0.06
RKL2_VS_RK4_RTOL = 0.06


# ---------------------------------------------------------------------------
# Independent pure-NumPy collocated-GLL reference solver for curved hex3d
# (zero shared operator or time-stepping code with UnstructuredHexCPUExecutor3D)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _indep_gll_1d(p: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 1D Gauss-Lobatto-Legendre nodes, weights, and Lagrange D matrix from scratch."""
    if p == 1:
        xi = np.array([-1.0, 1.0], dtype=np.float64)
        w = np.array([1.0, 1.0], dtype=np.float64)
        D = np.array([[-0.5, 0.5], [-0.5, 0.5]], dtype=np.float64)
        return xi, w, D
    leg_p = np.polynomial.legendre.Legendre.basis(p)
    interior = np.sort(leg_p.deriv().roots().real)
    xi = np.concatenate(([-1.0], interior, [1.0]))
    vals = leg_p(xi)
    w = 2.0 / (p * (p + 1) * vals * vals)
    n = p + 1
    bary = np.ones(n, dtype=np.float64)
    for j in range(n):
        diff = xi[j] - np.delete(xi, j)
        bary[j] = 1.0 / float(np.prod(diff))
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                D[i, j] = (bary[j] / bary[i]) / (xi[i] - xi[j])
        D[i, i] = -float(np.sum(D[i]))
    return xi, w, D


def _indep_precompute_hex_geom(
    nodes: np.ndarray, conn: np.ndarray, D: np.ndarray, w1: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(w3_detJ, invJ)`` directly via ``np.linalg.det`` / ``np.linalg.inv``."""
    p1 = len(w1)
    n_el = len(conn)
    xyz = nodes[conn].reshape(n_el, p1, p1, p1, 3)
    dx_xi = np.einsum("ia,ekjad->ekjid", D, xyz)
    dx_et = np.einsum("jb,ekbid->ekjid", D, xyz)
    dx_ze = np.einsum("kc,ecjid->ekjid", D, xyz)
    J = np.stack([dx_xi, dx_et, dx_ze], axis=-1)  # (E, k, j, i, phys, ref)
    det = np.linalg.det(J)
    invJ = np.linalg.inv(J)  # (E, k, j, i, ref, phys)
    w3 = w1[:, None, None] * w1[None, :, None] * w1[None, None, :]
    return det * w3[None, :, :, :], invJ


def _run_independent_uhex_rk4(m: Any, dt: float, n_steps: int) -> SimpleNamespace:
    """Independent textbook collocated-GLL RK4 solver for :class:`UnstructuredHexModel3D`."""
    p1 = m.degree + 1
    _, w1, D = _indep_gll_1d(m.degree)

    n_s = m.n_solid_nodes
    n_f = m.n_fluid_nodes
    has_s = n_s > 0
    has_f = n_f > 0

    if has_s:
        s_wdet, s_invJ = _indep_precompute_hex_geom(m.s_nodes_gll, m.s_conn, D, w1)
        s_D6 = np.stack([voigt21_to_matrix(v) for v in m.s_reg_D], axis=0)[m.s_cell_reg]
        s_has_v = bool(np.any(m.s_cell_has_visco != 0))
        s_Dv6 = (
            np.stack([voigt21_to_matrix(v) for v in m.s_reg_Dv], axis=0)[m.s_cell_reg]
            if s_has_v
            else None
        )
        s_gam_e = (
            m.s_gamma[m.s_conn].reshape(len(m.s_conn), p1, p1, p1)
            * m.s_cell_sponge[:, None, None, None]
        )
        s_beta_active = bool(m.beta_sp > 0.0 and np.any(s_gam_e > 0.0))
        s_mask = m.free_u.astype(np.float64)
        s_inv = m.inv_sqrt_ms
        s_flat = m.s_conn.ravel()
    if has_f:
        f_wdet, f_invJ = _indep_precompute_hex_geom(m.f_nodes_gll, m.f_conn, D, w1)
        f_ir = m.f_cell_inv_rho[:, None, None, None]
        f_gam_e = (
            m.f_gamma[m.f_conn].reshape(len(m.f_conn), p1, p1, p1)
            * m.f_cell_sponge[:, None, None, None]
        )
        f_beta_active = bool(m.beta_sp > 0.0 and np.any(f_gam_e > 0.0))
        f_mask = m.free_p.astype(np.float64)
        f_inv = m.inv_sqrt_mp
        f_flat = m.f_conn.ravel()
        f_ddiag = m.f_rad_diag + (m.alpha_sp * m.f_gamma_alpha if m.alpha_sp > 0.0 else 0.0)

    def _solid_op(
        u_phys: np.ndarray, *, mat6: np.ndarray, scale: np.ndarray | None = None
    ) -> np.ndarray:
        n_el = len(m.s_conn)
        ue = u_phys[m.s_conn].reshape(n_el, p1, p1, p1, 3)
        du_ref = np.stack(
            [
                np.einsum("ia,ekjad->ekjid", D, ue),
                np.einsum("jb,ekbid->ekjid", D, ue),
                np.einsum("kc,ecjid->ekjid", D, ue),
            ],
            axis=-1,
        )
        g = np.einsum("ekjica,ekjiap->ekjicp", du_ref, s_invJ)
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
        sig = np.einsum("euv,ekjiv->ekjiu", mat6, eps)
        if scale is not None:
            sig = sig * scale[..., None]
        S = np.empty_like(g)
        S[..., 0, 0], S[..., 1, 1], S[..., 2, 2] = sig[..., 0], sig[..., 1], sig[..., 2]
        S[..., 1, 2] = S[..., 2, 1] = sig[..., 3]
        S[..., 0, 2] = S[..., 2, 0] = sig[..., 4]
        S[..., 0, 1] = S[..., 1, 0] = sig[..., 5]
        P = s_wdet[..., None, None] * np.einsum("ekjicp,ekjiap->ekjica", S, s_invJ)
        fl = (
            np.einsum("ai,ekjac->ekjic", D, P[..., 0])
            + np.einsum("bj,ekbic->ekjic", D, P[..., 1])
            + np.einsum("dk,edjic->ekjic", D, P[..., 2])
        )
        out = np.zeros((n_s, 3), dtype=np.float64)
        np.add.at(out, s_flat, fl.reshape(-1, 3))
        return out

    def _fluid_op(p_phys: np.ndarray, *, coeff: np.ndarray) -> np.ndarray:
        n_el = len(m.f_conn)
        pe = p_phys[m.f_conn].reshape(n_el, p1, p1, p1)
        dp_ref = np.stack(
            [
                np.einsum("ia,ekja->ekji", D, pe),
                np.einsum("jb,ekbi->ekji", D, pe),
                np.einsum("kc,ecji->ekji", D, pe),
            ],
            axis=-1,
        )
        gp = np.einsum("ekjia,ekjiap->ekjip", dp_ref, f_invJ)
        Q = (f_wdet * coeff)[..., None] * np.einsum("ekjip,ekjiap->ekjia", gp, f_invJ)
        fl = (
            np.einsum("ai,ekja->ekji", D, Q[..., 0])
            + np.einsum("bj,ekbi->ekji", D, Q[..., 1])
            + np.einsum("ck,ecji->ekji", D, Q[..., 2])
        )
        out = np.zeros(n_f, dtype=np.float64)
        np.add.at(out, f_flat, fl.ravel())
        return out

    def _rhs(
        u: np.ndarray | None,
        v: np.ndarray | None,
        p: np.ndarray | None,
        w: np.ndarray | None,
        s_row: np.ndarray,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        a_s = None
        if has_s:
            assert u is not None and v is not None
            u_p = u * s_mask * s_inv[:, None]
            r = _solid_op(u_p, mat6=s_D6)
            if s_has_v or s_beta_active:
                v_p = v * s_mask * s_inv[:, None]
                if s_has_v and s_Dv6 is not None:
                    r += _solid_op(v_p, mat6=s_Dv6)
                if s_beta_active:
                    r += _solid_op(v_p, mat6=s_D6, scale=m.beta_sp * s_gam_e)
            a_s = -r * s_inv[:, None]
            if m.alpha_sp > 0.0:
                a_s -= (m.alpha_sp * m.s_gamma_alpha)[:, None] * v
            if len(m.iface_s_nodes) > 0 and p is not None:
                np.add.at(a_s, m.iface_s_nodes, -m.iface_c * p[m.iface_f_nodes, None])
            s0 = float(s_row[0])
            if s0 != 0.0:
                for ci, ld in enumerate((m.load_u1, m.load_u2, m.load_u3)):
                    if ld is not None:
                        a_s[:, ci] += s0 * ld
            if m.has_s_dir:
                a_s *= s_mask

        a_p = None
        if has_f:
            assert p is not None and w is not None
            p_p = p * f_mask * f_inv
            rp = _fluid_op(p_p, coeff=f_ir)
            if f_beta_active:
                w_p = w * f_mask * f_inv
                rp += _fluid_op(w_p, coeff=(m.beta_sp * f_ir) * f_gam_e)
            a_p = -rp * f_inv
            if np.any(f_ddiag > 0.0):
                a_p -= f_ddiag * w
            if len(m.iface_f_nodes) > 0 and a_s is not None:
                c_dot_a = np.sum(m.iface_c * a_s[m.iface_s_nodes], axis=1)
                np.add.at(a_p, m.iface_f_nodes, c_dot_a)
            s0 = float(s_row[0])
            if m.load_p0 is not None and s0 != 0.0:
                a_p += s0 * m.load_p0
            if len(s_row) > 1 and m.load_dp is not None:
                s1 = float(s_row[1])
                if s1 != 0.0:
                    a_p += s1 * m.load_dp
            if m.has_f_dir:
                a_p *= f_mask
        return a_s, a_p

    src_table, pres_g, pres_I = _precompute_source_table(
        m.cfg, dt, n_steps, m.field_layout, n_stages=4
    )
    times = np.arange(n_steps + 1, dtype=np.float64) * dt
    u = np.zeros((n_s, 3), dtype=np.float64) if has_s else None
    v = np.zeros((n_s, 3), dtype=np.float64) if has_s else None
    p = np.zeros(n_f, dtype=np.float64) if has_f else None
    w = np.zeros(n_f, dtype=np.float64) if has_f else None
    p_int = np.zeros(n_f, dtype=np.float64) if has_f else None

    obs = m.observable
    keys = (
        ["sensor_data_pressure"]
        if obs == "pressure"
        else (
            ["sensor_data_x", "sensor_data_y", "sensor_data_z"]
            if obs == "displacement"
            else (
                ["sensor_data_vx", "sensor_data_vy", "sensor_data_vz"]
                if obs in ("velocity", "particle_velocity")
                else []
            )
        )
    )
    hists = {k: np.zeros((n_steps + 1, len(m.sensor_coords)), dtype=np.float64) for k in keys}

    def _sample(row: int, gk: float, ik: float) -> None:
        sn = m.sens_nodes
        if obs in ("displacement", "velocity"):
            arr = u if obs == "displacement" else v
            assert arr is not None
            phys = arr * s_inv[:, None]
            for ci, k in enumerate(keys):
                hists[k][row] = np.sum(m.sens_w * phys[sn, ci], axis=1)
        elif obs == "pressure":
            assert p is not None
            val = np.sum(m.sens_w * (p[sn] * f_inv[sn]), axis=1)
            if m.sens_pres_val is not None and gk != 0.0:
                val = val + gk * m.sens_pres_val
            hists["sensor_data_pressure"][row] = val
        else:
            assert p_int is not None
            pv = p_int[sn] * f_inv[sn]
            for k, dw, pg in (
                ("sensor_data_vx", m.sens_dwx, m.sens_pres_grad_x),
                ("sensor_data_vy", m.sens_dwy, m.sens_pres_grad_y),
                ("sensor_data_vz", m.sens_dwz, m.sens_pres_grad_z),
            ):
                val = np.sum(dw * pv, axis=1)
                if pg is not None and ik != 0.0:
                    val = val + ik * pg
                hists[k][row] = val

    _sample(
        0,
        float(pres_g[0]) if pres_g is not None else 0.0,
        float(pres_I[0]) if pres_I is not None else 0.0,
    )
    h_dt = 0.5 * dt
    dt6 = dt / 6.0
    for step_idx in range(n_steps):
        st = src_table[step_idx]
        a1, ap1 = _rhs(u, v, p, w, st[0])
        u2 = u + h_dt * v if has_s else None
        v2 = v + h_dt * a1 if has_s else None
        p2 = p + h_dt * w if has_f else None
        w2 = w + h_dt * ap1 if has_f else None

        a2, ap2 = _rhs(u2, v2, p2, w2, st[1])
        u3 = u + h_dt * v2 if has_s else None
        v3 = v + h_dt * a2 if has_s else None
        p3 = p + h_dt * w2 if has_f else None
        w3 = w + h_dt * ap2 if has_f else None

        a3, ap3 = _rhs(u3, v3, p3, w3, st[2])
        u4 = u + dt * v3 if has_s else None
        v4 = v + dt * a3 if has_s else None
        p4 = p + dt * w3 if has_f else None
        w4 = w + dt * ap3 if has_f else None

        a4, ap4 = _rhs(u4, v4, p4, w4, st[3])
        if has_s:
            assert (
                u is not None
                and v is not None
                and v2 is not None
                and v3 is not None
                and v4 is not None
            )
            assert a1 is not None and a2 is not None and a3 is not None and a4 is not None
            u = u + dt6 * (v + 2.0 * v2 + 2.0 * v3 + v4)
            v = v + dt6 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        if has_f:
            assert p is not None and w is not None and p_int is not None
            assert p2 is not None and p3 is not None and p4 is not None
            assert w2 is not None and w3 is not None and w4 is not None
            assert ap1 is not None and ap2 is not None and ap3 is not None and ap4 is not None
            p_int = p_int + dt6 * (p + 2.0 * p2 + 2.0 * p3 + p4)
            p = p + dt6 * (w + 2.0 * w2 + 2.0 * w3 + w4)
            w = w + dt6 * (ap1 + 2.0 * ap2 + 2.0 * ap3 + ap4)

        step = step_idx + 1
        _sample(
            step,
            float(pres_g[step]) if pres_g is not None else 0.0,
            float(pres_I[step]) if pres_I is not None else 0.0,
        )

    return SimpleNamespace(times=times, n_steps=n_steps, histories=hists, fluid_energy=None)


@lru_cache(maxsize=32)
def _get_hex_mesh(mesh_kind: str, degree: int) -> UnstructuredMesh:
    """Build (and cache per process) the synthetic warped or Gmsh curved hex mesh."""
    if mesh_kind == "warped_solid":
        return build_box_hex_mesh(
            nx=2,
            ny_per_region=[2],
            nz=2,
            lx=4.0e-3,
            thicknesses=[3.0e-3],
            lz=4.0e-3,
            region_names=["solid"],
            degree=degree,
            warp=0.05,
        )
    if mesh_kind == "warped_fluid":
        return build_box_hex_mesh(
            nx=2,
            ny_per_region=[2],
            nz=2,
            lx=4.0e-3,
            thicknesses=[3.0e-3],
            lz=4.0e-3,
            region_names=["fluid"],
            degree=degree,
            warp=0.05,
        )
    if mesh_kind == "warped_coupled":
        return build_box_hex_mesh(
            nx=2,
            ny_per_region=[1, 1],
            nz=2,
            lx=4.0e-3,
            thicknesses=[1.5e-3, 1.5e-3],
            lz=4.0e-3,
            region_names=["solid", "fluid"],
            degree=degree,
            warp=0.05,
        )
    if mesh_kind == "warped_multi_solid":
        return build_box_hex_mesh(
            nx=2,
            ny_per_region=[1, 1],
            nz=2,
            lx=4.0e-3,
            thicknesses=[1.5e-3, 1.5e-3],
            lz=4.0e-3,
            region_names=["Al", "Steel"],
            degree=degree,
            warp=0.05,
        )
    if mesh_kind == "warped_multi_fluid":
        return build_box_hex_mesh(
            nx=2,
            ny_per_region=[1, 1],
            nz=2,
            lx=4.0e-3,
            thicknesses=[1.5e-3, 1.5e-3],
            lz=4.0e-3,
            region_names=["WaterBot", "OilTop"],
            degree=degree,
            warp=0.05,
        )
    if mesh_kind == "gmsh_cavity":
        return build_irregular_cavity_3d_mesh(
            width=4.0e-3,
            height=3.0e-3,
            depth=4.0e-3,
            interface_amplitude=0.0,
            h_mesh=2.0e-3,
            element_type="hex",
            degree=degree,
        )
    if mesh_kind == "gmsh_sphere":
        return build_sphere_in_fluid_mesh(
            radius_sphere=1.5e-3,
            radius_outer=2.5e-3,
            h_sphere=2.2e-3,
            h_fluid=2.2e-3,
            element_type="hex",
            degree=degree,
        )
    raise ValueError(f"Unknown mesh_kind {mesh_kind!r}")


def _solid_mat_dict(
    name: str,
    tag: int,
    *,
    anisotropic: bool,
    visco: bool,
    stiff: bool = False,
    young_e: float | None = None,
) -> dict[str, Any]:
    e_val = float(young_e) if young_e is not None else (200.0e9 if stiff else 70.0e9)
    if anisotropic:
        c0 = isotropic_voigt_3d(180.0e9 if (stiff and young_e is None) else e_val, 0.30)
        c0[0, 0] *= 1.2
        c_rot = rotate_voigt_3d(c0, rotation_matrix_y(18.0))
        d: dict[str, Any] = {
            "name": name,
            "physical_tag": tag,
            "material_model": "viscoelastic" if visco else "anisotropic",
            "rho": 7800.0 if stiff else 2700.0,
            "C": matrix_to_voigt21(c_rot).tolist(),
        }
        if visco:
            d["Cv"] = matrix_to_voigt21(3.0e-10 * c_rot).tolist()
        return d
    if visco:
        c6 = isotropic_voigt_3d(180.0e9 if (stiff and young_e is None) else e_val, 0.30)
        return {
            "name": name,
            "physical_tag": tag,
            "material_model": "viscoelastic",
            "rho": 7800.0 if stiff else 2700.0,
            "C": matrix_to_voigt21(c6).tolist(),
            "Cv": matrix_to_voigt21(3.0e-10 * c6).tolist(),
        }
    return {
        "name": name,
        "physical_tag": tag,
        "material_model": "isotropic",
        "rho": 7800.0 if stiff else 2700.0,
        "E": e_val,
        "nu": 0.29 if stiff else 0.33,
    }


def _build_hex_config(
    case: HexParityCase,
    mesh: UnstructuredMesh,
    *,
    engine: str = "matrix_free",
    solver_type: str = "explicit",
    dt: float | None = None,
    duration: float | None = None,
    sample_rate: float | None = None,
    visco_override: bool | None = None,
) -> dict[str, Any]:
    mk = case.mesh_kind
    visco = (case.integrator == "rkl2_split") if visco_override is None else visco_override
    is_sphere = mk == "gmsh_sphere"

    if mk == "warped_solid":
        regions = [
            _solid_mat_dict(
                "solid",
                mesh.physical_tag("solid", dim=3),
                anisotropic=case.anisotropic,
                visco=visco,
            )
        ]
    elif mk == "warped_fluid":
        regions = [
            {
                "name": "fluid",
                "physical_tag": mesh.physical_tag("fluid", dim=3),
                "material_model": "fluid",
                "rho": 1000.0,
                "c_fluid": 1480.0,
            }
        ]
    elif mk in ("warped_coupled", "gmsh_cavity"):
        regions = [
            _solid_mat_dict(
                "solid",
                mesh.physical_tag("solid", dim=3),
                anisotropic=case.anisotropic,
                visco=visco,
            ),
            {
                "name": "fluid",
                "physical_tag": mesh.physical_tag("fluid", dim=3),
                "material_model": "fluid",
                "rho": 1000.0,
                "c_fluid": 1480.0,
            },
        ]
    elif mk == "warped_multi_solid":
        regions = [
            _solid_mat_dict(
                "Al",
                mesh.physical_tag("Al", dim=3),
                anisotropic=case.anisotropic,
                visco=visco,
                stiff=False,
            ),
            _solid_mat_dict(
                "Steel",
                mesh.physical_tag("Steel", dim=3),
                anisotropic=False,
                visco=visco,
                stiff=True,
            ),
        ]
    elif mk == "warped_multi_fluid":
        regions = [
            {
                "name": "WaterBot",
                "physical_tag": mesh.physical_tag("WaterBot", dim=3),
                "material_model": "fluid",
                "rho": 1000.0,
                "c_fluid": 1480.0,
            },
            {
                "name": "OilTop",
                "physical_tag": mesh.physical_tag("OilTop", dim=3),
                "material_model": "fluid",
                "rho": 850.0,
                "c_fluid": 1350.0,
            },
        ]
    elif mk == "gmsh_sphere":
        regions = [
            _solid_mat_dict(
                "sphere",
                mesh.physical_tag("sphere", dim=3),
                anisotropic=case.anisotropic,
                visco=visco,
                young_e=20.0e9,
            ),
            {
                "name": "fluid",
                "physical_tag": mesh.physical_tag("fluid", dim=3),
                "material_model": "fluid",
                "rho": 1000.0,
                "c_fluid": 1480.0,
            },
        ]
    else:
        raise ValueError(f"Unknown mesh_kind {mk!r}")

    has_solid = mk not in ("warped_fluid", "warped_multi_fluid")
    has_fluid = mk not in ("warped_solid", "warped_multi_solid")
    opp = {
        "top": "bottom",
        "bottom": "top",
        "left": "right",
        "right": "left",
        "back": "front",
        "front": "back",
    }

    # Faces touching each phase on box meshes (avoids placing a BC on a non-adjacent phase face)
    solid_faces = (
        ("bottom", "left", "right", "back", "front")
        if mk in ("warped_coupled", "gmsh_cavity")
        else (("top", "bottom", "left", "right", "back", "front") if has_solid else ())
    )
    fluid_faces = (
        ("top", "left", "right", "back", "front")
        if mk in ("warped_coupled", "gmsh_cavity")
        else (("top", "bottom", "left", "right", "back", "front") if has_fluid else ())
    )

    sbcs: dict[str, str] = {}
    abcs: dict[str, str] = {}
    ab: dict[str, Any] = {"type": "none"}

    if is_sphere:
        if case.bc_set == "radiation":
            abcs["outer"] = "radiation"
        elif case.bc_set == "sponge":
            ab = {
                "type": "spherical",
                "radial": {"center": [0.0, 0.0, 0.0], "r_in": 2.0e-3, "r_out": 2.5e-3},
                "alpha": 5.0e5,
                "beta": 2.0e-9,
            }
    else:
        if case.bc_set == "fixed":
            f_opp = opp.get(case.face, "right")
            if has_solid:
                s_fix = (
                    f_opp
                    if f_opp in solid_faces
                    else ("bottom" if case.face != "bottom" else "right")
                )
                if s_fix in solid_faces:
                    sbcs[s_fix] = "fixed"
            if has_fluid:
                f_pr = f_opp if f_opp in fluid_faces else ("top" if case.face != "top" else "right")
                if f_pr in fluid_faces and f_pr != case.face:
                    # For acoustic_pressure, pick strictly non-adjacent face to avoid node sharing
                    if case.source_kind == "acoustic_pressure":
                        if f_opp in fluid_faces:
                            abcs[f_opp] = "pressure_release"
                    else:
                        abcs[f_pr] = "pressure_release"
        elif case.bc_set == "roller" and has_solid:
            rface = "back" if case.face != "back" else "front"
            if rface in solid_faces:
                sbcs[rface] = "roller_z"
        elif case.bc_set == "radiation" and has_fluid:
            for s in fluid_faces:
                if s != case.face:
                    abcs[s] = "radiation"
        elif case.bc_set == "sponge":
            ab = {
                "type": "box",
                "box": {
                    "x_min": 0.8e-3,
                    "x_max": 3.2e-3,
                    "y_min": 0.0,
                    "y_max": 3.0e-3,
                    "z_min": 0.8e-3,
                    "z_max": 3.2e-3,
                    "width": 0.8e-3,
                },
                "alpha": 5.0e5,
                "beta": 2.0e-9,
            }

    # Excitation center & parameters
    f_center = (1.5e6 if is_sphere else 1.0e6) * max(1, case.degree)
    exc: dict[str, Any] = {
        "source_type": "ricker" if is_sphere else "tone_burst",
        "f_center": f_center,
        "source_kind": case.source_kind,
        "spatial_profile": case.spatial_profile,
        "excitation_width": 1.4e-3,
    }
    if not is_sphere:
        exc["n_cycles"] = 2
    if case.spatial_profile == "piston":
        exc["piston_radius"] = 1.4e-3 if is_sphere else 1.1e-3

    if case.source_kind in ("traction", "body_force"):
        exc["traction_max"] = 1.0e5
        exc["source_fx"] = 0.4
        exc["source_fy"] = -0.85
        exc["source_fz"] = 0.0 if case.bc_set == "roller" else 0.3
    else:
        exc["source_amplitude"] = 1.0e6 if is_sphere else 1.0e4

    if case.source_kind in ("traction", "acoustic_pressure", "acoustic_normal_acceleration"):
        exc["source_boundary"] = case.face
        if case.source_region is not None:
            exc["source_region"] = case.source_region
        if is_sphere:
            exc["source_center"] = [-2.5e-3, 0.0, 0.0]
        else:
            # Put source center right on the target face & target region y-range
            yc = 1.5e-3
            if case.source_region in ("Al", "solid", "WaterBot") or (
                mk in ("warped_coupled", "gmsh_cavity") and case.source_kind == "traction"
            ):
                yc = 0.75e-3
            elif case.source_region in ("Steel", "fluid", "OilTop") or (
                mk in ("warped_coupled", "gmsh_cavity") and case.source_kind != "traction"
            ):
                yc = 2.25e-3
            face_centers = {
                "top": [2.0e-3, 3.0e-3, 2.0e-3],
                "bottom": [2.0e-3, 0.0, 2.0e-3],
                "left": [0.0, yc, 2.0e-3],
                "right": [4.0e-3, yc, 2.0e-3],
                "back": [2.0e-3, yc, 0.0],
                "front": [2.0e-3, yc, 4.0e-3],
            }
            exc["source_center"] = face_centers[case.face]
    else:
        if case.source_region is not None:
            exc["source_region"] = case.source_region
        if is_sphere:
            exc["source_center"] = (
                [0.0, 0.0, 0.0] if case.source_kind == "body_force" else [-2.0e-3, 0.0, 0.0]
            )
        elif case.source_region in ("Al", "solid", "WaterBot"):
            exc["source_center"] = [2.0e-3, 0.75e-3, 2.0e-3]
        elif case.source_region in ("Steel", "fluid", "OilTop"):
            exc["source_center"] = [2.0e-3, 2.25e-3, 2.0e-3]
        else:
            exc["source_center"] = [2.0e-3, 1.5e-3, 2.0e-3]

    # Sensor points strictly inside active phase (and spanning both layers for multi-layer meshes!)
    want_fluid_obs = case.observable in ("pressure", "particle_velocity")
    if is_sphere:
        # Place sensors near the r=1.5 mm fluid-solid interface (and near the outer driven surface
        # for fluid observables) so physical waves arrive well above floating-point noise (VER-04).
        spts = (
            [[-1.40e-3, 0.0, 0.0], [0.5e-3, 0.2e-3, -0.1e-3]]
            if not want_fluid_obs
            else [[-1.55e-3, 0.0, 0.0], [-2.25e-3, 0.0, 0.0]]
        )
    elif mk in ("warped_multi_solid", "warped_multi_fluid"):
        if case.sensor_region in ("Al", "WaterBot"):
            spts = [[1.2e-3, 0.75e-3, 1.6e-3], [2.8e-3, 0.75e-3, 2.4e-3]]
        elif case.sensor_region in ("Steel", "OilTop"):
            spts = [[1.2e-3, 2.25e-3, 1.6e-3], [2.8e-3, 2.25e-3, 2.4e-3]]
        else:
            # Multi-layer sensors spanning bottom and top layers simultaneously!
            spts = [[1.2e-3, 0.75e-3, 1.8e-3], [2.6e-3, 2.25e-3, 2.2e-3]]
    elif mk in ("warped_coupled", "gmsh_cavity"):
        # Place sensors near the coupled interface so cross-phase waves arrive within 6-10 steps
        y_s = 1.85e-3 if want_fluid_obs else 1.15e-3
        spts = [[1.2e-3, y_s, 1.6e-3], [2.8e-3, y_s, 2.4e-3]]
    else:
        spts = [[1.2e-3, 1.0e-3, 1.6e-3], [2.8e-3, 2.0e-3, 2.4e-3]]

    sensors: dict[str, Any] = {"points": spts, "observable": case.observable}
    if case.sensor_region is not None:
        sensors["region"] = case.sensor_region
    if sample_rate is not None:
        sensors["sample_rate"] = sample_rate

    solver_cfg: dict[str, Any] = {
        "type": solver_type,
        "device": "cpu",
        "precision": case.precision if solver_type == "explicit" else "double",
        "duration": 1.0e-6 if duration is None else float(duration),
        "record_energy": True,
    }
    if solver_type == "explicit":
        solver_cfg["engine"] = engine
        solver_cfg["integrator"] = case.integrator
        solver_cfg["CFL"] = 0.45
        if dt is not None:
            solver_cfg["dt"] = float(dt)
    else:
        if dt is not None:
            solver_cfg["dt"] = float(dt)

    raw: dict[str, Any] = {
        "geometry": {"dimension": 3},
        "mesh": {
            "source": "msh",
            "file": f"{mk}_q{case.degree}.msh",
            "element_type": "hex",
            "degree": case.degree,
            "lumping": "gll",
        },
        "structure": {"mode": "custom_mesh", "regions": regions},
        "solid_boundaries": sbcs,
        "acoustic_boundaries": abcs,
        "absorbing_boundaries": ab,
        "excitation": exc,
        "sensors": sensors,
        "solver": solver_cfg,
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False, "write_vtk": False},
    }
    return parse_and_resolve_config(custom_cfg=raw)


def _prepare_hex(case: HexParityCase):
    if case.mesh_kind.startswith("gmsh") and not HAS_GMSH:
        pytest.skip("gmsh is required for Gmsh curved hex parity cases")
    mesh = _get_hex_mesh(case.mesh_kind, case.degree)
    cfg0 = _build_hex_config(case, mesh, engine="matrix_free")
    sum0 = structure_from_config(cfg0)
    spec0 = parse_irregular_spec(cfg0, list(sum0["all_regions"]))
    m_uhex0 = build_unstructured_hex_model_3d(cfg0, sum0, spec0, mesh)

    m_ucsr0 = None
    if case.degree <= 2:
        cfg_c0 = _build_hex_config(case, mesh, engine="csr")
        sum_c0 = structure_from_config(cfg_c0)
        spec_c0 = parse_irregular_spec(cfg_c0, list(sum_c0["all_regions"]))
        m_ucsr0 = build_unstructured_model_3d(cfg_c0, sum_c0, spec_c0, mesh)

    want_fluid_obs = case.observable in ("pressure", "particle_velocity")
    if case.mesh_kind == "gmsh_sphere":
        dt_est = 0.45 * float(unstructured_hex3d_bounds(m_uhex0)["dt_limit"])
        if (
            case.source_kind in ("acoustic_pressure", "acoustic_normal_acceleration")
            and not want_fluid_obs
        ):
            # Propagate across the 1.0 mm fluid shell (~0.68 us) so a physical wave reaches the sphere
            n_steps = max(40, min(220, math.ceil(0.75e-6 / dt_est)))
        elif (
            case.source_kind == "acoustic_volume"
            and case.spatial_profile == "uniform"
            and case.observable == "particle_velocity"
        ):
            n_steps = 120
        elif case.degree >= 4:
            n_steps = 16
        else:
            n_steps = 16
    elif case.degree >= 4:
        n_steps = 5
    else:
        n_steps = 8
    dt, dur, sr = synced_dt_and_duration_hex(m_uhex0, ucsr_model=m_ucsr0, n_steps=n_steps, cfl=0.45)

    cfg_uhex = _build_hex_config(
        case, mesh, engine="matrix_free", dt=dt, duration=dur, sample_rate=sr
    )
    sum_uhex = structure_from_config(cfg_uhex)
    spec_uhex = parse_irregular_spec(cfg_uhex, list(sum_uhex["all_regions"]))
    m_uhex = build_unstructured_hex_model_3d(cfg_uhex, sum_uhex, spec_uhex, mesh)

    m_ucsr = None
    if case.degree <= 2:
        cfg_csr = _build_hex_config(case, mesh, engine="csr", dt=dt, duration=dur, sample_rate=sr)
        sum_csr = structure_from_config(cfg_csr)
        spec_csr = parse_irregular_spec(cfg_csr, list(sum_csr["all_regions"]))
        m_ucsr = build_unstructured_model_3d(cfg_csr, sum_csr, spec_csr, mesh)

    return mesh, m_uhex, m_ucsr, dt, dur, sr, n_steps


def _build_hex_models_for(
    case: HexParityCase,
    mesh: UnstructuredMesh,
    *,
    dt: float,
    dur: float,
    engine: str,
    visco_override: bool | None = None,
) -> Any:
    cfg = _build_hex_config(
        case,
        mesh,
        engine=engine,
        dt=dt,
        duration=dur,
        sample_rate=1.0 / dt,
        visco_override=visco_override,
    )
    s = structure_from_config(cfg)
    sp = parse_irregular_spec(cfg, list(s["all_regions"]))
    if engine == "matrix_free":
        return build_unstructured_hex_model_3d(cfg, s, sp, mesh)
    return build_unstructured_model_3d(cfg, s, sp, mesh)


@pytest.mark.parametrize(
    "case",
    [make_pytest_param(c, scope="hex_cpu") for c in UNSTRUCTURED_HEX_CASES],
)
def test_parity_hex3d_cpu(case: HexParityCase) -> None:
    """Curved/warped 3D hex CPU parity: UHex3D vs independent GLL ref & UCSR vs implicit/FP64/RK4."""
    mesh, m_uhex, m_ucsr, dt, dur, _, n_steps = _prepare_hex(case)
    rtol = parity_rtol(case.precision)

    r_uhex = solve_unstructured_hex_3d(m_uhex, device="cpu", quiet=True)
    if case.mesh_kind == "gmsh_sphere":
        _, peak_sp = compute_history_rel_error(r_uhex, r_uhex)
        assert peak_sp >= 1e-13, (
            f"[{case.case_id}] gmsh_sphere signal peak {peak_sp:.3e} is below physical arrival floor"
        )

    # 1. Numerical cross-check of UHex3D on CPU against independent pure-NumPy collocated-GLL RK4
    if case.integrator == "rk4":
        ref_indep = _run_independent_uhex_rk4(m_uhex, dt=dt, n_steps=n_steps)
        assert_result_parity(
            ref_indep,
            r_uhex,
            rtol=rtol,
            label=f"{case.case_id} uhex_cpu vs indep_gll_ref",
            check_energy=False,
        )
    else:
        # RKL2-split: cross-check against independent RK4 reference at fine dt / 4 (O(dt^2) tol)
        if case.precision == "single":
            m_f64 = _build_hex_models_for(
                replace(case, precision="double"), mesh, dt=dt, dur=dur, engine="matrix_free"
            )
            r_f64 = solve_unstructured_hex_3d(m_f64, device="cpu", quiet=True)
            assert_result_parity(
                r_f64, r_uhex, rtol=rtol, label=f"{case.case_id} uhex_rkl2 fp64 vs fp32"
            )
        sub = 4
        dt_f = (dt / sub) * (1.0 + 1e-12)
        m_rkl_f = _build_hex_models_for(
            replace(case, precision="double"), mesh, dt=dt_f, dur=dur, engine="matrix_free"
        )
        r_rkl_f = solve_unstructured_hex_3d(m_rkl_f, device="cpu", quiet=True)
        ref_rk4_f = _run_independent_uhex_rk4(m_rkl_f, dt=dt_f, n_steps=n_steps * sub)
        assert_implicit_crosscheck(
            ref_rk4_f,
            r_rkl_f,
            rtol=RKL2_VS_RK4_RTOL,
            label=f"{case.case_id} uhex_rkl2 vs indep_gll_rk4",
        )

    # 2. Numerical cross-check of UCSR (Q1-Q2) on CPU against a second solver/precision/integrator
    if m_ucsr is not None:
        r_ucsr = solve_explicit_csr(m_ucsr, device="cpu", quiet=True)
        if case.precision == "single":
            m_c64 = _build_hex_models_for(
                replace(case, precision="double"), mesh, dt=dt, dur=dur, engine="csr"
            )
            r_c64 = solve_explicit_csr(m_c64, device="cpu", quiet=True)
            assert_result_parity(
                r_c64, r_ucsr, rtol=rtol, label=f"{case.case_id} ucsr fp64 vs fp32"
            )
        elif case.integrator == "rkl2_split":
            dt_f = (dt / 4.0) * (1.0 + 1e-12)
            m_c_rkl = _build_hex_models_for(
                case, mesh, dt=dt_f, dur=dur, engine="csr", visco_override=True
            )
            m_c_rk4 = _build_hex_models_for(
                replace(case, integrator="rk4"),
                mesh,
                dt=dt_f,
                dur=dur,
                engine="csr",
                visco_override=True,
            )
            r_c_rkl = solve_explicit_csr(m_c_rkl, device="cpu", quiet=True)
            r_c_rk4 = solve_explicit_csr(m_c_rk4, device="cpu", quiet=True)
            assert_implicit_crosscheck(
                r_c_rk4,
                r_c_rkl,
                rtol=RKL2_VS_RK4_RTOL,
                label=f"{case.case_id} ucsr_rkl2 vs ucsr_rk4",
            )
        else:
            # Cross-check UCSR RK4 against lumped-mass solve_implicit at fine dt_imp on the
            # identical lumped-mass operator (isolates 2nd-order Newmark temporal error).
            sub_imp = 2 if case.mesh_kind == "gmsh_sphere" else 8
            dt_imp = (dt / sub_imp) * (1.0 + 1e-12)
            m_c_fine = _build_hex_models_for(case, mesh, dt=dt_imp, dur=dur, engine="csr")
            cfg_imp = _build_hex_config(
                case,
                mesh,
                engine="auto",
                solver_type="implicit",
                dt=dt_imp,
                duration=dur,
                sample_rate=1.0 / dt_imp,
            )
            sum_imp = structure_from_config(cfg_imp)
            spec_imp = parse_irregular_spec(cfg_imp, list(sum_imp["all_regions"]))
            m_imp = build_unstructured_model_3d(cfg_imp, sum_imp, spec_imp, mesh)
            ops_lump = copy.copy(assemble_unstructured_operators_3d(m_imp))
            if ops_lump.n_solid_dofs > 0:
                ops_lump.M_s = sp_s.diags(ops_lump.M_s_lump, format="csr")
            if ops_lump.n_fluid_dofs > 0:
                ops_lump.M_p = sp_s.diags(ops_lump.M_p_lump, format="csr")
                ops_lump.F_p_ddp_vec = None
            r_c_fine = solve_explicit_csr(m_c_fine, device="cpu", quiet=True)
            r_imp = solve_implicit(m_imp, ops=ops_lump, device="cpu", quiet=True)
            assert_implicit_crosscheck(
                r_c_fine,
                r_imp,
                rtol=IMPLICIT_CROSSCHECK_RTOL,
                label=f"{case.case_id} ucsr_cpu vs uimplicit",
            )


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_GPU, reason="CUDA GPU required")
@pytest.mark.parametrize(
    "case",
    [make_pytest_param(c, scope="hex_gpu") for c in UNSTRUCTURED_HEX_CASES],
)
def test_parity_hex3d_gpu(case: HexParityCase) -> None:
    """Curved/warped 3D hex CPU == CUDA parity: UHex3D (Q1-Q4) & UCSR (Q1-Q2) to FP64 1e-12 / FP32 1e-5."""
    _, m_uhex, m_ucsr, _, _, _, _ = _prepare_hex(case)
    rtol = parity_rtol(case.precision)

    r_uhex_cpu = solve_unstructured_hex_3d(m_uhex, device="cpu", quiet=True)
    r_uhex_gpu = solve_unstructured_hex_3d(m_uhex, device="cuda", quiet=True)
    assert_result_parity(
        r_uhex_cpu, r_uhex_gpu, rtol=rtol, label=f"{case.case_id} uhex_cpu vs uhex_cuda"
    )

    if m_ucsr is not None:
        r_ucsr_cpu = solve_explicit_csr(m_ucsr, device="cpu", quiet=True)
        r_ucsr_gpu = solve_explicit_csr(m_ucsr, device="cuda", quiet=True)
        assert_result_parity(
            r_ucsr_cpu, r_ucsr_gpu, rtol=rtol, label=f"{case.case_id} ucsr_cpu vs ucsr_cuda"
        )
