"""Property tests verifying certified stability bounds >= true maximum eigenvalues."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.constitutive_3d import matrix_to_voigt21
from wavesimfem.geometry_spec import parse_irregular_spec
from wavesimfem.materials import structure_from_config
from wavesimfem.matrix_free import (
    build_matrix_free_model,
    build_matrix_free_model_3d,
    matrix_free_certified_bounds_3d,
    matrix_free_gershgorin_bounds,
    matrix_free_gershgorin_bounds_3d,
    matrix_free_lanczos_bounds,
    unstructured_hex3d_bounds,
)
from wavesimfem.matrix_free.unstructured_hex3d import (
    HEX_TENSOR_TO_GMSH,
    QUAD_TENSOR_TO_GMSH,
    _apply_uhex_fluid_op_cpu_raw,
    _apply_uhex_solid_op_cpu,
    _gll_1d_m11,
    build_unstructured_hex_model_3d,
)
from wavesimfem.meshing import MeshQualityReport, UnstructuredMesh
from wavesimfem.sparse_ops import (
    assemble_sparse_operators,
    coupled_bounds_from_sparse,
    coupled_lanczos_bounds_from_sparse,
)


def _true_coupled_spectrum(ops) -> dict[str, float]:
    """Compute exact dense eigenvalues of M_L^{-1/2} K M_L^{-1/2}, D, C, and coupled state matrix."""
    ns = ops.n_solid_dofs
    nf = ops.n_fluid_dofs

    def _max_sym_eig(mat, m_lump) -> float:
        if mat.shape[0] == 0 or mat.nnz == 0:
            return 0.0
        inv_s = 1.0 / np.sqrt(m_lump)
        a = (inv_s[:, None] * mat.toarray()) * inv_s[None, :]
        a = 0.5 * (a + a.T)
        return float(max(0.0, np.linalg.eigvalsh(a)[-1]))

    ks = _max_sym_eig(ops.K_s, ops.M_s_lump)
    ds = _max_sym_eig(ops.D_s, ops.M_s_lump)
    kp = _max_sym_eig(ops.K_p, ops.M_p_lump)
    dp = _max_sym_eig(ops.D_p, ops.M_p_lump)

    g_true = 0.0
    if ns > 0 and nf > 0 and ops.C.nnz > 0:
        c_hat = (
            (1.0 / np.sqrt(ops.M_s_lump))[:, None]
            * ops.C.toarray()
            * (1.0 / np.sqrt(ops.M_p_lump))[None, :]
        )
        g_true = float(np.linalg.svd(c_hat, compute_uv=False)[0])
    else:
        c_hat = np.zeros((ns, nf), dtype=np.float64)

    # Exact first-order coupled generator eigenvalue radius (for small problems <= 300 DOFs)
    n_tot = ns + nf
    rad_true = 0.0
    if 0 < n_tot <= 220:
        inv_ms = 1.0 / np.sqrt(ops.M_s_lump) if ns > 0 else np.empty(0)
        inv_mp = 1.0 / np.sqrt(ops.M_p_lump) if nf > 0 else np.empty(0)
        Ks_hat = (
            (inv_ms[:, None] * ops.K_s.toarray()) * inv_ms[None, :] if ns > 0 else np.zeros((0, 0))
        )
        Ds_hat = (
            (inv_ms[:, None] * ops.D_s.toarray()) * inv_ms[None, :] if ns > 0 else np.zeros((0, 0))
        )
        Kp_hat = (
            (inv_mp[:, None] * ops.K_p.toarray()) * inv_mp[None, :] if nf > 0 else np.zeros((0, 0))
        )
        Dp_hat = (
            (inv_mp[:, None] * ops.D_p.toarray()) * inv_mp[None, :] if nf > 0 else np.zeros((0, 0))
        )

        # State vector y = [u_hat, v_hat, z_hat, p_hat] where p_hat = z_hat' (pressure-impulse form):
        # u' = v
        # v' = -Ks u - Ds v - C p
        # z' = p  -> Wait: M_p p'' + D_p p' + K_p p - C^T u'' = 0
        # First-order equivalent in (u, v, q, p) with q = int p dt, p_tilde = p - C^T v:
        # Easier exact quadratic eigenproblem: (lam^2 I + lam B + A) x = 0 via companion matrix!
        # Blocks: M_hat = I, B_hat = [[Ds, C], [-C^T, Dp]], K_hat = [[Ks, 0], [0, Kp]]
        # Wait: in (u, p_int) coordinates: u'' + Ds u' + Ks u + C p_int' = 0; p_int'' + Dp p_int' + Kp p_int - C^T u' = 0
        B_hat = np.zeros((n_tot, n_tot), dtype=np.float64)
        K_hat = np.zeros((n_tot, n_tot), dtype=np.float64)
        if ns > 0:
            B_hat[:ns, :ns] = Ds_hat
            K_hat[:ns, :ns] = Ks_hat
        if nf > 0:
            B_hat[ns:, ns:] = Dp_hat
            K_hat[ns:, ns:] = Kp_hat
        if ns > 0 and nf > 0:
            B_hat[:ns, ns:] = c_hat
            B_hat[ns:, :ns] = -c_hat.T
        G = np.zeros((2 * n_tot, 2 * n_tot), dtype=np.float64)
        G[:n_tot, n_tot:] = np.eye(n_tot)
        G[n_tot:, :n_tot] = -K_hat
        G[n_tot:, n_tot:] = -B_hat
        rad_true = float(np.max(np.abs(np.linalg.eigvals(G))))

    return {
        "stiffness_solid": ks,
        "damping_solid": ds,
        "stiffness_fluid": kp,
        "damping_fluid": dp,
        "coupling": g_true,
        "radius": rad_true,
    }


@pytest.mark.ci
@settings(max_examples=20, derandomize=True, database=None, deadline=None)
@given(
    layering=st.sampled_from(["solid", "fluid", "coupled"]),
    degree=st.integers(1, 3),
    quadrature=st.sampled_from(["exact", "gll"]),
    with_sponge=st.booleans(),
    with_visco=st.booleans(),
    seed=st.integers(0, 100_000),
)
def test_2d_certified_bounds_dominate_true_spectrum(
    layering: str, degree: int, quadrature: str, with_sponge: bool, with_visco: bool, seed: int
) -> None:
    """2D Gershgorin and certified bounds >= exact dense eigenvalues on random small models."""
    rng = np.random.default_rng(seed)
    a2 = rng.standard_normal((3, 3))
    c2 = 0.5 * ((a2.T @ a2 + 2.0 * np.eye(3)) * 2e10 + ((a2.T @ a2 + 2.0 * np.eye(3)) * 2e10).T)
    c2_list = [
        float(c2[0, 0]),
        float(c2[0, 1]),
        float(c2[0, 2]),
        float(c2[1, 1]),
        float(c2[1, 2]),
        float(c2[2, 2]),
    ]
    solid_layer: dict = {
        "name": "Solid",
        "thickness": float(rng.uniform(0.8e-3, 2.5e-3)),
        "material_model": "viscoelastic" if with_visco else "anisotropic",
        "rho": float(rng.uniform(1200.0, 7000.0)),
        "C": c2_list,
    }
    if with_visco:
        eta_v = float(rng.uniform(1e-9, 5e-8))
        solid_layer["Cv"] = [v * eta_v for v in c2_list]
    fluid_layer: dict = {
        "name": "Fluid",
        "thickness": float(rng.uniform(0.8e-3, 2.5e-3)),
        "material_model": "fluid",
        "fluid_formulation": "acoustic",
        "rho": float(rng.uniform(700.0, 1400.0)),
        "c": float(rng.uniform(1000.0, 2000.0)),
    }
    if layering == "solid":
        struct = {"mode": "1_layer", "single_layer": solid_layer}
        ny_list = [1]
        exc = {"source_kind": "traction", "f_center": 5e5, "source_x": 3e-3}
        abcs = {}
        abs_len = 2e-3 if with_sponge else 1e-4
    elif layering == "fluid":
        struct = {"mode": "1_layer", "single_layer": fluid_layer}
        ny_list = [1]
        exc = {
            "source_kind": "acoustic_normal_acceleration",
            "source_amplitude": 1.0,
            "source_boundary": "top",
            "f_center": 5e5,
            "source_x": 3e-3,
        }
        abcs = {
            "top": "rigid",
            "bottom": "radiation",
            "left": "radiation",
            "right": "pressure_release",
        }
        abs_len = 2e-3 if with_sponge else 0.0
    else:
        struct = {"mode": "N_layers", "layers": [solid_layer, fluid_layer]}
        ny_list = [1, 1]
        exc = {
            "source_kind": "traction",
            "source_boundary": "bottom",
            "f_center": 5e5,
            "source_x": 3e-3,
        }
        abcs = {
            "top": "radiation",
            "bottom": "rigid",
            "left": "radiation",
            "right": "pressure_release",
        }
        abs_len = 2e-3 if with_sponge else 0.0

    alpha = float(rng.uniform(1e4, 5e5)) if with_sponge else 0.0
    beta = float(rng.uniform(1e-10, 5e-9)) if with_sponge else 0.0
    cfg = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-6, "device": "cpu"},
            "geometry": {"dimension": 2, "sensing_length": 5e-3, "absorb_length": abs_len},
            "absorbing_boundaries": {"alpha": alpha, "beta": beta},
            "structure": struct,
            "acoustic_boundaries": abcs,
            "excitation": exc,
            "mesh": {
                "nx": 2,
                "ny_per_region": ny_list,
                "degree": degree,
                "quadrature": quadrature if degree <= 2 else "gll",
            },
            "sensors": {"n_sensors": 2, "sensor_offset": 0.5e-3, "sensor_pitch": 0.5e-3},
            "postprocess": {"run_postprocess": False},
            "output": {"quick_plot": False},
        }
    )
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)
    true = _true_coupled_spectrum(ops)

    mf_gersh = matrix_free_gershgorin_bounds(model)
    mf_cert = matrix_free_lanczos_bounds(model)
    sp_gersh = coupled_bounds_from_sparse(ops)
    sp_cert = coupled_lanczos_bounds_from_sparse(ops)

    assert true["radius"] > 0.0
    eps = 1.0 - 1e-11
    for name, bnd in (
        ("mf_gersh", mf_gersh),
        ("mf_cert", mf_cert),
        ("sp_gersh", sp_gersh),
        ("sp_cert", sp_cert),
    ):
        for key in (
            "stiffness_solid",
            "damping_solid",
            "stiffness_fluid",
            "damping_fluid",
            "coupling",
            "radius",
        ):
            assert bnd[key] >= true[key] * eps - 1e-12, (
                f"{name}[{key}]={bnd[key]:.6e} < true={true[key]:.6e}"
            )
    assert mf_cert["radius"] <= mf_gersh["radius"] * (1.0 + 1e-12)


@settings(max_examples=12, derandomize=True, database=None, deadline=None)
@given(
    layering=st.sampled_from(["solid", "fluid", "coupled"]),
    degree=st.integers(1, 2),
    periodic_x=st.booleans(),
    with_damping=st.booleans(),
    seed=st.integers(0, 100_000),
)
def test_3d_certified_bounds_dominate_true_spectrum(
    layering: str, degree: int, periodic_x: bool, with_damping: bool, seed: int
) -> None:
    """3D Gershgorin and certified bounds >= exact dense eigenvalues on random small 3D models."""
    rng = np.random.default_rng(seed)
    a3 = rng.standard_normal((6, 6))
    c3 = 0.5 * ((a3.T @ a3 + 3.0 * np.eye(6)) * 2e10 + ((a3.T @ a3 + 3.0 * np.eye(6)) * 2e10).T)
    c3_list = matrix_to_voigt21(c3).tolist()
    solid_layer: dict = {
        "name": "Solid3D",
        "thickness": float(rng.uniform(0.8e-3, 2.5e-3)),
        "material_model": "viscoelastic" if with_damping else "anisotropic",
        "rho": float(rng.uniform(1400.0, 6000.0)),
        "C": c3_list,
    }
    if with_damping:
        eta_v = float(rng.uniform(1e-10, 5e-9))
        solid_layer["Cv"] = [v * eta_v for v in c3_list]
    fluid_layer: dict = {
        "name": "Fluid3D",
        "thickness": float(rng.uniform(0.8e-3, 2.5e-3)),
        "material_model": "fluid",
        "fluid_formulation": "acoustic",
        "rho": float(rng.uniform(800.0, 1400.0)),
        "c": float(rng.uniform(1100.0, 1900.0)),
    }
    has_s = layering in ("solid", "coupled")
    has_f = layering in ("fluid", "coupled")
    sbcs = (
        {
            "left": "periodic" if periodic_x else "free",
            "right": "periodic" if periodic_x else "free",
            "bottom": "fixed" if (with_damping and has_s and not has_f) else "free",
            "top": "free",
            "back": "free",
            "front": "free",
        }
        if has_s
        else {}
    )
    abcs = (
        {
            "left": "periodic" if periodic_x else ("radiation" if with_damping else "rigid"),
            "right": "periodic"
            if periodic_x
            else ("pressure_release" if with_damping else "rigid"),
            "top": "radiation" if (with_damping and layering == "coupled") else "rigid",
            "bottom": "rigid",
            "back": "rigid",
            "front": "radiation" if with_damping else "rigid",
        }
        if has_f
        else {}
    )
    if layering == "solid":
        struct = {"mode": "1_layer", "single_layer": solid_layer}
        ny_list = [1]
        exc = {"source_kind": "traction", "spatial_profile": "uniform", "f_center": 5e5}
    elif layering == "fluid":
        struct = {"mode": "1_layer", "single_layer": fluid_layer}
        ny_list = [1]
        exc = {
            "source_kind": "acoustic_normal_acceleration",
            "source_amplitude": 1.0,
            "source_boundary": "top",
            "spatial_profile": "uniform",
            "f_center": 5e5,
        }
    else:
        struct = {"mode": "N_layers", "layers": [solid_layer, fluid_layer]}
        ny_list = [1, 1]
        exc = {
            "source_kind": "traction",
            "source_boundary": "bottom",
            "spatial_profile": "uniform",
            "f_center": 5e5,
        }

    abs_x = 0.0 if (periodic_x or not with_damping) else 1.5e-3
    cfg = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.4, "duration": 1e-7, "device": "cpu"},
            "geometry": {
                "dimension": 3,
                "sensing_length": 4e-3,
                "absorb_length": abs_x,
                "sensing_width": 4e-3,
                "absorb_width": 0.0,
            },
            "absorbing_boundaries": {
                "alpha": 1e5 if with_damping else 0.0,
                "beta": 1e-9 if with_damping else 0.0,
            },
            "structure": struct,
            "solid_boundaries": sbcs,
            "acoustic_boundaries": abcs,
            "excitation": exc,
            "mesh": {
                "nx": 2 if periodic_x else 1,
                "ny_per_region": ny_list,
                "nz": 1,
                "degree": degree,
                "quadrature": "gll",
            },
            "sensors": {"n_sensors": 2, "sensor_offset": 0.5e-3, "sensor_pitch": 0.5e-3},
            "postprocess": {"run_postprocess": False},
            "output": {"quick_plot": False},
        }
    )
    model = build_matrix_free_model_3d(cfg)
    ops = assemble_sparse_operators(model)
    true = _true_coupled_spectrum(ops)

    gersh = matrix_free_gershgorin_bounds_3d(model)
    cert = matrix_free_certified_bounds_3d(model)
    assert true["radius"] > 0.0
    eps = 1.0 - 1e-11
    for name, bnd in (("gersh_3d", gersh), ("cert_3d", cert)):
        for key in (
            "stiffness_solid",
            "damping_solid",
            "stiffness_fluid",
            "damping_fluid",
            "coupling",
            "radius",
        ):
            assert bnd[key] >= true[key] * eps - 1e-12, (
                f"{name}[{key}]={bnd[key]:.6e} < true={true[key]:.6e}"
            )
    assert cert["radius"] <= gersh["radius"] * (1.0 + 1e-12)


def _build_warped_single_hex_mesh(
    degree: int, rng: np.random.Generator, warp: float
) -> UnstructuredMesh:
    """Build a valid single-cell warped hex8/hex27 UnstructuredMesh in pure NumPy."""
    p = degree
    p1 = p + 1
    xi = np.linspace(0.0, 1.0, p1)
    zz, yy, xx = np.meshgrid(xi, xi, xi, indexing="ij")
    pts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]) * 1e-2
    # Smooth C1 diffeomorphism preserving positive Jacobian
    if warp > 0.0:
        d = rng.uniform(-warp, warp, size=(3,))
        pts[:, 0] += d[0] * 1e-2 * np.sin(np.pi * yy.ravel()) * (1.0 + 0.3 * zz.ravel())
        pts[:, 1] += d[1] * 1e-2 * np.sin(np.pi * xx.ravel())
        pts[:, 2] += d[2] * 1e-2 * np.sin(np.pi * xx.ravel()) * np.sin(np.pi * yy.ravel())

    t2g = np.asarray(HEX_TENSOR_TO_GMSH[p], dtype=np.int64)
    g2t = np.argsort(t2g)
    cells = g2t[None, :].astype(np.int64)  # so cells[:, t2g] == [0, 1, ..., p1^3-1]

    # Top face (+y, iy=p): tensor grid (k, i) -> node id k*p1^2 + p*p1 + i
    idx3 = np.arange(p1**3, dtype=np.int64).reshape(p1, p1, p1)
    q_t2g = np.asarray(QUAD_TENSOR_TO_GMSH[p], dtype=np.int64)
    q_g2t = np.argsort(q_t2g)
    top_t = idx3[:, p, :].ravel()
    bot_t = idx3[:, 0, :].ravel()
    facets = np.vstack([top_t[q_g2t], bot_t[q_g2t]]).astype(np.int64)
    facet_tags = np.array([10, 11], dtype=np.int32)
    phys = {"domain": (3, 1), "top": (2, 10), "bottom": (2, 11)}
    phys_by_dim = {(3, "domain"): 1, (2, "top"): 10, (2, "bottom"): 11}
    bbox = (
        float(pts[:, 0].min()),
        float(pts[:, 0].max()),
        float(pts[:, 1].min()),
        float(pts[:, 1].max()),
        float(pts[:, 2].min()),
        float(pts[:, 2].max()),
    )
    ct = {1: "hex8", 2: "hex27"}[p]
    ft = {1: "quad4", 2: "quad9"}[p]
    qual = MeshQualityReport(
        cell_type=ct,
        degree=p,
        n_nodes=len(pts),
        n_cells=1,
        n_facets=2,
        h_min=0.8e-2,
        h_max=1.2e-2,
        min_jacobian=1.0,
        bbox=bbox,
        physical_groups=phys,
        dim=3,
    )
    return UnstructuredMesh(
        nodes=pts,
        cell_type=ct,
        degree=p,
        cells=cells,
        cell_tags=np.array([1], dtype=np.int32),
        facets=facets,
        facet_tags=facet_tags,
        physical_groups=phys,
        quality=qual,
        physical_groups_by_dim=phys_by_dim,
        dim=3,
        facet_type=ft,
    )


@settings(max_examples=10, derandomize=True, database=None, deadline=None)
@given(
    phase=st.sampled_from(["solid", "fluid"]),
    degree=st.integers(1, 2),
    warp=st.floats(0.0, 0.08, allow_nan=False, allow_infinity=False),
    seed=st.integers(0, 100_000),
)
def test_uhex3d_certified_bounds_dominate_true_spectrum(
    phase: str, degree: int, warp: float, seed: int
) -> None:
    """Curved-hex unstructured_hex3d_bounds >= true operator max eigenvalue on warped hexes."""
    rng = np.random.default_rng(seed)
    mesh = _build_warped_single_hex_mesh(degree, rng, warp)
    if phase == "solid":
        a3 = rng.standard_normal((6, 6))
        c3 = 0.5 * ((a3.T @ a3 + 3.0 * np.eye(6)) * 2e10 + ((a3.T @ a3 + 3.0 * np.eye(6)) * 2e10).T)
        reg = {
            "name": "domain",
            "physical_tag": 1,
            "material_model": "anisotropic",
            "rho": float(rng.uniform(1500.0, 5000.0)),
            "C": matrix_to_voigt21(c3).tolist(),
        }
        exc = {
            "source_kind": "traction",
            "source_boundary": "top",
            "spatial_profile": "uniform",
            "traction_max": 1e5,
            "f_center": 1e5,
        }
        obs = "displacement"
    else:
        reg = {
            "name": "domain",
            "physical_tag": 1,
            "material_model": "fluid",
            "rho": float(rng.uniform(800.0, 1400.0)),
            "c_fluid": float(rng.uniform(1200.0, 1800.0)),
        }
        exc = {
            "source_kind": "acoustic_normal_acceleration",
            "source_boundary": "top",
            "spatial_profile": "uniform",
            "source_amplitude": 1.0,
            "f_center": 1e5,
        }
        obs = "pressure"

    center = np.mean(mesh.nodes, axis=0).tolist()
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "mesh": {
                "source": "msh",
                "file": "synthetic.msh",
                "element_type": "hex",
                "degree": degree,
                "lumping": "gll",
            },
            "structure": {"mode": "custom_mesh", "regions": [reg]},
            "absorbing_boundaries": {"type": "none"},
            "excitation": exc,
            "sensors": {"points": [center], "observable": obs},
            "solver": {"type": "explicit", "engine": "matrix_free", "CFL": 0.5, "duration": 1e-6},
            "postprocess": {"run_postprocess": False},
        }
    )
    summary = structure_from_config(cfg)
    spec = parse_irregular_spec(cfg, list(summary["all_regions"]))
    model = build_unstructured_hex_model_3d(cfg, summary, spec, mesh)
    bounds = unstructured_hex3d_bounds(model)

    if phase == "solid":
        n = model.n_solid_nodes
        ndof = 3 * n
        K_mat = np.zeros((ndof, ndof), dtype=np.float64)
        for col in range(ndof):
            u = np.zeros((3, n), dtype=np.float64)
            u[col % 3, col // 3] = 1.0
            r1, r2, r3 = _apply_uhex_solid_op_cpu(
                model, u[0], u[1], u[2], include_k=True, include_d=False
            )
            K_mat[0::3, col] = r1
            K_mat[1::3, col] = r2
            K_mat[2::3, col] = r3
        inv_s = np.repeat(model.inv_sqrt_ms, 3)
        k_hat = (inv_s[:, None] * K_mat) * inv_s[None, :]
        true_k = float(np.linalg.eigvalsh(0.5 * (k_hat + k_hat.T))[-1])
        assert bounds["stiffness_solid"] >= true_k * (1.0 - 1e-11)
    else:
        n = model.n_fluid_nodes
        _, w1, D1 = _gll_1d_m11(degree)
        K_mat = np.zeros((n, n), dtype=np.float64)
        for col in range(n):
            e_vec = np.zeros(n, dtype=np.float64)
            e_vec[col] = 1.0
            K_mat[:, col] = _apply_uhex_fluid_op_cpu_raw(
                model.f_nodes_gll,
                model.f_conn,
                model.f_cell_inv_rho,
                model.f_gamma,
                degree,
                D1,
                w1,
                e_vec,
                include_k=True,
                include_d=False,
                beta_sp=0.0,
            )
        inv_s = model.inv_sqrt_mp
        k_hat = (inv_s[:, None] * K_mat) * inv_s[None, :]
        true_k = float(np.linalg.eigvalsh(0.5 * (k_hat + k_hat.T))[-1])
        assert bounds["stiffness_fluid"] >= true_k * (1.0 - 1e-11)
