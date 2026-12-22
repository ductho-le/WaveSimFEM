"""Stage 1 verification gate: exact-Gauss curved isoparametric Tri7 (lumping: cjt)."""

from __future__ import annotations

import math

import numpy as np
import pytest

gmsh = pytest.importorskip("gmsh")

from wavesimfem.config import parse_and_resolve_config  # noqa: E402
from wavesimfem.geometry_spec import (  # noqa: E402
    IrregularGeometrySpec,
    PhysicalRegionSpec,
    SensorLayoutSpec,
    SpongeSpec,
    parse_irregular_spec,
)
from wavesimfem.meshing import (  # noqa: E402
    MeshQualityReport,
    UnstructuredMesh,
    _min_nodal_jacobian,
    build_cylinder_in_fluid_mesh,
)
from wavesimfem.scattering import faran_transient_monopole_pressure  # noqa: E402
from wavesimfem.solvers import (  # noqa: E402
    build_problem,
    run_simulation,
    solve_explicit_csr,
    solve_implicit,
)
from wavesimfem.sparse_ops import (  # noqa: E402
    coupled_bounds_from_sparse,
    coupled_lanczos_bounds_from_sparse,
)
from wavesimfem.unstructured_ops import (  # noqa: E402
    _enrich_tri6_to_tri7,
    assemble_unstructured_operators,
    build_unstructured_model,
    eval_reference_basis,
    reference_quadrature,
)
from wavesimfem.vtk_export import UnstructuredVTKWriter, read_vtu_file  # noqa: E402


def _make_structured_tri6_square(L: float, n: int) -> UnstructuredMesh:
    """Build a uniform P2 ``tri6`` mesh of ``[0, L]^2`` split into ``2 * n^2`` right triangles."""
    n1d = 2 * n + 1
    xs = np.linspace(0.0, L, n1d, dtype=np.float64)
    gx, gy = np.meshgrid(xs, xs, indexing="xy")
    nodes = np.column_stack([gx.ravel(), gy.ravel()])

    def nid(ix: int, iy: int) -> int:
        return iy * n1d + ix

    cells = []
    for ey in range(n):
        j0, j1, j2 = 2 * ey, 2 * ey + 1, 2 * ey + 2
        for ex in range(n):
            i0, i1, i2 = 2 * ex, 2 * ex + 1, 2 * ex + 2
            # Lower-right triangle: (i0,j0)-(i2,j0)-(i2,j2)
            cells.append(
                [nid(i0, j0), nid(i2, j0), nid(i2, j2), nid(i1, j0), nid(i2, j1), nid(i1, j1)]
            )
            # Upper-left triangle: (i0,j0)-(i2,j2)-(i0,j2)
            cells.append(
                [nid(i0, j0), nid(i2, j2), nid(i0, j2), nid(i1, j1), nid(i1, j2), nid(i0, j1)]
            )
    cells_arr = np.asarray(cells, dtype=np.int64)
    cell_tags = np.ones(len(cells_arr), dtype=np.int32)
    h = L / n
    quality = MeshQualityReport(
        cell_type="tri6",
        degree=2,
        n_nodes=len(nodes),
        n_cells=len(cells_arr),
        n_facets=0,
        h_min=h,
        h_max=math.sqrt(2.0) * h,
        min_jacobian=h * h,
        bbox=(0.0, L, 0.0, L),
        physical_groups={"cavity": (2, 1)},
    )
    return UnstructuredMesh(
        nodes=nodes,
        cell_type="tri6",
        degree=2,
        cells=cells_arr,
        cell_tags=cell_tags,
        facets=np.zeros((0, 3), dtype=np.int64),
        facet_tags=np.zeros(0, dtype=np.int32),
        physical_groups={"cavity": (2, 1)},
        quality=quality,
        physical_groups_by_dim={(2, "cavity"): 1},
    )


def test_tri7_basis_quadrature_and_curved_geometry_invariance():
    """Tri7 basis is Lagrange, partitions unity, preserves curved Tri6 maps, and integrates P6 exactly."""
    # 1. Exact P6 integration for 12-point Dunavant rule
    xi_q, eta_q, w_q = reference_quadrature("tri7")
    assert len(w_q) == 12
    assert np.all(w_q > 0.0)
    for d in range(7):
        for i in range(d + 1):
            j = d - i
            exact = math.factorial(i) * math.factorial(j) / math.factorial(i + j + 2)
            approx = float(np.sum(w_q * (xi_q**i) * (eta_q**j)))
            assert abs(approx - exact) < 1e-15

    # 2. Lagrange property at all 7 CJT nodes and partition of unity everywhere
    xi_n = np.array([0.0, 1.0, 0.0, 0.5, 0.5, 0.0, 1.0 / 3.0])
    eta_n = np.array([0.0, 0.0, 1.0, 0.0, 0.5, 0.5, 1.0 / 3.0])
    N_n, _, _ = eval_reference_basis("tri7", xi_n, eta_n)
    assert np.allclose(N_n, np.eye(7), atol=1e-15)

    N_q, dxi_q, deta_q = eval_reference_basis("tri7", xi_q, eta_q)
    assert np.allclose(np.sum(N_q, axis=-1), 1.0, atol=1e-15)
    assert np.allclose(np.sum(dxi_q, axis=-1), 0.0, atol=1e-15)
    assert np.allclose(np.sum(deta_q, axis=-1), 0.0, atol=1e-15)

    # 3. Exact curved isoparametric map invariance on a Gmsh curved cylinder mesh
    mesh6 = build_cylinder_in_fluid_mesh(
        radius_cylinder=5e-3,
        radius_outer=14e-3,
        h_cylinder=2.0e-3,
        h_fluid=2.5e-3,
        element_type="triangle",
        degree=2,
    )
    assert mesh6.cell_type == "tri6"
    mesh7 = _enrich_tri6_to_tri7(mesh6)
    assert mesh7.cell_type == "tri7"
    assert mesh7.quality.cell_type == "tri7"
    assert mesh7.quality.n_nodes == mesh6.n_nodes + mesh6.n_cells
    assert mesh6.cell_type == "tri6"  # original mesh not mutated

    N6_q, _, _ = eval_reference_basis("tri6", xi_q, eta_q)
    xy6 = np.einsum("qa,ead->eqd", N6_q, mesh6.nodes[mesh6.cells])
    xy7 = np.einsum("qa,ead->eqd", N_q, mesh7.nodes[mesh7.cells])
    assert np.max(np.abs(xy7 - xy6)) < 1e-15

    # _min_nodal_jacobian supports tri7 and matches tri6 identically
    min_j6 = _min_nodal_jacobian(mesh6.nodes, mesh6.cells, "tri6", np.ones(mesh6.n_cells))
    min_j7 = _min_nodal_jacobian(mesh7.nodes, mesh7.cells, "tri7", np.ones(mesh7.n_cells))
    assert abs(min_j7 - min_j6) / abs(min_j6) < 1e-14
    assert min_j7 > 0.0


def test_cjt_lumping_validation_guards():
    """lumping='cjt' is only accepted for degree-2 triangles."""
    al = {"name": "plate", "material_model": "isotropic", "rho": 2700.0, "E": 70e9, "nu": 0.33}
    base = {
        "mesh_source": "parametric_defect",
        "parametric": {"geometry": "plate_with_defect", "length": 10e-3, "thickness": 2e-3},
        "lumping": "cjt",
    }
    with pytest.raises(ValueError, match="CJT"):
        parse_irregular_spec({**base, "element_type": "quad", "degree": 2}, [al])
    with pytest.raises(ValueError, match="CJT"):
        parse_irregular_spec({**base, "element_type": "triangle", "degree": 1}, [al])
    spec = parse_irregular_spec({**base, "element_type": "triangle", "degree": 2}, [al])
    assert spec.lumping == "cjt"


def test_tri7_mass_positivity_rigid_nullspace_prop1_and_vtk(tmp_path):
    """Verify mass conservation, positivity, 3-mode rigid nullspace on skewed monoclinic cells,
    Proposition 1 certified bounds, and VTK code 34 round-trip."""
    # 1. Curved cylinder: mass conservation + positivity + Prop. 1 spectral certificate + VTU code 34
    mesh6 = build_cylinder_in_fluid_mesh(
        radius_cylinder=5e-3,
        radius_outer=14e-3,
        h_cylinder=2.2e-3,
        h_fluid=2.8e-3,
        element_type="triangle",
        degree=2,
    )
    al = {
        "name": "cylinder",
        "material_model": "isotropic",
        "rho": 2700.0,
        "E": 70e9,
        "nu": 0.33,
        "lmbda": 70e9 * 0.33 / (1.33 * 0.34),
        "mu": 70e9 / (2.0 * 1.33),
        "is_acoustic": False,
    }
    wat = {
        "name": "fluid",
        "material_model": "fluid",
        "rho": 1000.0,
        "c_fluid": 1500.0,
        "K": 1000.0 * 1500.0**2,
        "is_acoustic": True,
    }
    spec = IrregularGeometrySpec(
        mesh_source="parametric_defect",
        mesh_file=None,
        element_type="triangle",
        degree=2,
        lumping="cjt",
        cad_units="M",
        unit_scale=1.0,
        mesh_size=None,
        defect_mesh_size=None,
        save_mesh=False,
        regions=(
            PhysicalRegionSpec("cylinder", al),
            PhysicalRegionSpec("fluid", wat),
        ),
        solid_boundaries=(),
        fluid_boundaries=(),
        cracks=(),
        sponge=SpongeSpec("none"),
        sensors=SensorLayoutSpec(
            coords=np.array([[9e-3, 0.0]]), observable="pressure", region="fluid"
        ),
    )
    cfg = {
        "f_center": 250e3,
        "duration": 2e-6,
        "absorb_alpha": 0.0,
        "absorb_beta": 0.0,
        "source_kind": "acoustic_volume",
        "source_type": "ricker",
        "source_amplitude": 1.0,
        "source_center": [-9e-3, 0.0],
        "excitation_width": 2e-3,
        "source_region": "fluid",
    }
    model = build_unstructured_model(
        cfg, {"structure_mode": "custom_mesh", "all_regions": [al, wat]}, spec, mesh6
    )
    assert model.mesh.cell_type == "tri7"
    ops = assemble_unstructured_operators(model)

    assert np.all(ops.M_s_lump > 0.0)
    assert np.all(ops.M_p_lump > 0.0)
    # Exact mass conservation against consistent mass
    assert np.isclose(np.sum(ops.M_s_lump), float(ops.M_s.sum()), rtol=1e-13)
    assert np.isclose(np.sum(ops.M_p_lump), float(ops.M_p.sum()), rtol=1e-13)

    # Proposition 1 spectral radius check against exact dense eigenvalues on a coarse mesh
    b_g = coupled_bounds_from_sparse(ops)
    b_c = coupled_lanczos_bounds_from_sparse(ops)
    assert b_c["dt_limit"] >= b_g["dt_limit"] * (1.0 - 1e-12)
    ns, np_ = ops.n_solid_dofs, ops.n_fluid_dofs
    inv_s = 1.0 / np.sqrt(ops.M_s_lump)
    inv_p = 1.0 / np.sqrt(ops.M_p_lump)
    Ks = (ops.K_s.toarray() * inv_s[:, None]) * inv_s[None, :]
    Kp = (ops.K_p.toarray() * inv_p[:, None]) * inv_p[None, :]
    C = (ops.C.toarray() * inv_s[:, None]) * inv_p[None, :]
    # Exact coupled first-order matrix G in mass-normalized coordinates
    n = ns + np_
    G = np.zeros((2 * n, 2 * n), dtype=np.float64)
    G[:ns, ns : 2 * ns] = np.eye(ns)
    G[ns : 2 * ns, :ns] = -Ks
    G[ns : 2 * ns, 2 * ns : 2 * ns + np_] = -C
    G[2 * ns : 2 * ns + np_, 2 * ns + np_ :] = np.eye(np_)
    G[2 * ns + np_ :, :ns] = -C.T @ Ks
    G[2 * ns + np_ :, 2 * ns : 2 * ns + np_] = -(Kp + C.T @ C)
    eigs = np.linalg.eigvals(G)
    assert float(np.max(np.abs(eigs))) <= b_c["radius"] * (1.0 + 1e-9)

    # VTK code == 34 round-trip
    out_vtk = tmp_path / "tri7_vtk"
    with UnstructuredVTKWriter(out_vtk, model, dtype="float64") as writer:
        u1 = np.linspace(0.0, 1.0, len(model.solid_node_ids))
        u2 = -0.5 * u1
        p = np.linspace(-1.0, 2.0, len(model.fluid_node_ids))
        writer.write_step(0, 0.0, u1=u1, u2=u2, p=p)
    sv = read_vtu_file(out_vtk / "vtk_snapshots" / "solid_step0000000.vtu")
    fv = read_vtu_file(out_vtk / "vtk_snapshots" / "fluid_step0000000.vtu")
    assert int(sv["types"][0]) == 34
    assert int(fv["types"][0]) == 34
    assert np.allclose(sv["point_data"]["displacement"][:, 0], u1)
    assert np.allclose(fv["point_data"]["pressure"], p)

    # 2. Skewed monoclinic solid mesh: exact 3-mode rigid-body nullspace
    sq6 = _make_structured_tri6_square(10e-3, 3)
    # Apply smooth nonlinear skewing keeping positive Jacobians
    skew_nodes = sq6.nodes.copy()
    skew_nodes[:, 0] += 0.15 * skew_nodes[:, 1] + 5.0 * (skew_nodes[:, 1] ** 2)
    skew_nodes[:, 1] += 0.10 * skew_nodes[:, 0]
    sq6_skew = UnstructuredMesh(
        nodes=skew_nodes,
        cell_type="tri6",
        degree=2,
        cells=sq6.cells,
        cell_tags=sq6.cell_tags,
        facets=sq6.facets,
        facet_tags=sq6.facet_tags,
        physical_groups={"cavity": (2, 1)},
        quality=sq6.quality,
        physical_groups_by_dim={(2, "cavity"): 1},
    )
    mono = {
        "name": "cavity",
        "material_model": "anisotropic",
        "rho": 1600.0,
        "C": [50e9, 12e9, 4.5e9, 24e9, -2.5e9, 8.5e9],
        "is_acoustic": False,
    }
    spec_m = IrregularGeometrySpec(
        mesh_source="parametric_defect",
        mesh_file=None,
        element_type="triangle",
        degree=2,
        lumping="cjt",
        cad_units="M",
        unit_scale=1.0,
        mesh_size=None,
        defect_mesh_size=None,
        save_mesh=False,
        regions=(PhysicalRegionSpec("cavity", mono),),
        solid_boundaries=(),
        fluid_boundaries=(),
        cracks=(),
        sponge=SpongeSpec("none"),
        sensors=SensorLayoutSpec(coords=np.array([[5e-3, 5e-3]]), observable="displacement"),
    )
    cfg_m = {
        "f_center": 200e3,
        "duration": 1e-6,
        "absorb_alpha": 0.0,
        "absorb_beta": 0.0,
        "source_kind": "body_force",
        "source_type": "ricker",
        "traction_max": 1.0,
        "source_center": [5e-3, 5e-3],
        "excitation_width": 2e-3,
        "source_fx": 0.0,
        "source_fy": 1.0,
    }
    m_mono = build_unstructured_model(
        cfg_m, {"structure_mode": "custom_mesh", "all_regions": [mono]}, spec_m, sq6_skew
    )
    ops_m = assemble_unstructured_operators(m_mono)
    xy_s = m_mono.mesh.nodes[m_mono.solid_node_ids]
    n_s = len(xy_s)
    r_tx = np.zeros(2 * n_s)
    r_tx[0::2] = 1.0
    r_ty = np.zeros(2 * n_s)
    r_ty[1::2] = 1.0
    r_rot = np.zeros(2 * n_s)
    r_rot[0::2] = -xy_s[:, 1]
    r_rot[1::2] = xy_s[:, 0]
    k_norm = float(np.max(np.abs(ops_m.K_s.data)))
    for mode_vec in (r_tx, r_ty, r_rot):
        res = ops_m.K_s @ mode_vec
        assert float(np.linalg.norm(res)) / (k_norm * float(np.linalg.norm(mode_vec))) < 1e-13


def test_tri7_implicit_newmark_consistency():
    """Explicit CJT Tri7 and consistent-mass Implicit Newmark agree on a curved fluid-solid mesh."""
    base_cfg = {
        "solver": {
            "type": "explicit",
            "CFL": 0.6,
            "step_bound": "certified",
            "duration": 16e-6,
            "device": "cpu",
        },
        "structure": {
            "mode": "custom_mesh",
            "regions": [
                {
                    "name": "cylinder",
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70e9,
                    "nu": 0.33,
                },
                {"name": "fluid", "material_model": "fluid", "rho": 1000.0, "c": 1500.0},
            ],
            "parametric": {
                "geometry": "cylinder_in_fluid",
                "radius_cylinder": 5e-3,
                "radius_outer": 15e-3,
                "h_cylinder": 1.4e-3,
                "h_fluid": 1.4e-3,
            },
        },
        "mesh": {
            "source": "parametric_defect",
            "element_type": "triangle",
            "degree": 2,
            "lumping": "cjt",
        },
        "excitation": {
            "source_kind": "acoustic_volume",
            "source_type": "ricker",
            "f_center": 200e3,
            "source_amplitude": 1.0,
            "source_center": [-10e-3, 0.0],
            "excitation_width": 3.0e-3,
            "source_region": "fluid",
        },
        "sensors": {
            "observable": "pressure",
            "region": "fluid",
            "points": [[0.0, 9e-3], [9e-3, 0.0]],
            "sample_rate": "5 MHz",
        },
    }
    prob_e = build_problem(parse_and_resolve_config(custom_cfg=base_cfg))
    assert prob_e.mesh.cell_type == "tri7"
    res_e = solve_explicit_csr(prob_e, quiet=True)

    cfg_i = parse_and_resolve_config(
        custom_cfg={**base_cfg, "solver": {"type": "implicit", "dt": 1e-7, "duration": 16e-6}}
    )
    prob_i = build_problem(cfg_i)
    assert prob_i.mesh.cell_type == "tri7"
    res_i = solve_implicit(prob_i, quiet=True)

    for k in range(2):
        p_e = np.interp(res_i.times, res_e.times, res_e.histories["sensor_data_pressure"][:, k])
        p_i = res_i.histories["sensor_data_pressure"][:, k]
        rel = float(np.linalg.norm(p_e - p_i) / np.linalg.norm(p_e))
        assert rel < 0.025


def test_tri7_2d_cavity_modal_fourth_order_convergence():
    """2D acoustic cavity modal eigenvalue convergence achieves order > 3.8 on Tri7 (CJT)."""
    L = 1.0
    rho, c = 1000.0, 1500.0
    wat = {
        "name": "cavity",
        "material_model": "fluid",
        "rho": rho,
        "c_fluid": c,
        "K": rho * c * c,
        "is_acoustic": True,
    }
    # Rigid-walled square cavity [0, L]^2 modes:
    # (1,0)/(0,1): omega^2 = (pi*c/L)^2, (1,1): omega^2 = 2*(pi*c/L)^2
    exact_10 = (math.pi * c / L) ** 2
    exact_11 = 2.0 * exact_10
    ns_list = [4, 8, 12]
    errs_10 = []
    errs_11 = []
    for n in ns_list:
        mesh6 = _make_structured_tri6_square(L, n)
        spec = IrregularGeometrySpec(
            mesh_source="parametric_defect",
            mesh_file=None,
            element_type="triangle",
            degree=2,
            lumping="cjt",
            cad_units="M",
            unit_scale=1.0,
            mesh_size=None,
            defect_mesh_size=None,
            save_mesh=False,
            regions=(PhysicalRegionSpec("cavity", wat),),
            solid_boundaries=(),
            fluid_boundaries=(),
            cracks=(),
            sponge=SpongeSpec("none"),
            sensors=SensorLayoutSpec(coords=np.array([[0.5, 0.5]]), observable="pressure"),
        )
        cfg = {
            "f_center": 1000.0,
            "duration": 1e-3,
            "absorb_alpha": 0.0,
            "absorb_beta": 0.0,
            "source_kind": "acoustic_volume",
            "source_type": "ricker",
            "source_amplitude": 1.0,
            "source_center": [0.5, 0.5],
            "excitation_width": 0.2,
            "source_region": "cavity",
        }
        model = build_unstructured_model(
            cfg, {"structure_mode": "custom_mesh", "all_regions": [wat]}, spec, mesh6
        )
        ops = assemble_unstructured_operators(model)
        inv_sqrt_m = 1.0 / np.sqrt(ops.M_p_lump)
        A = (ops.K_p.toarray() * inv_sqrt_m[:, None]) * inv_sqrt_m[None, :]
        A = 0.5 * (A + A.T)
        w2 = np.sort(np.linalg.eigvalsh(A))
        # Rigid cavity eigenvalues: 0 (const), pi^2 c^2 (1,0 & 0,1), 2 pi^2 c^2 (1,1)
        errs_10.append(abs(float(w2[1]) - exact_10) / exact_10)
        errs_11.append(abs(float(w2[3]) - exact_11) / exact_11)

    order_12 = math.log(errs_10[0] / errs_10[1]) / math.log(ns_list[1] / ns_list[0])
    order_23 = math.log(errs_10[1] / errs_10[2]) / math.log(ns_list[2] / ns_list[1])
    assert order_12 > 3.8
    assert order_23 > 3.8
    assert errs_11[-1] < 1e-5


def test_tri7_faran_curved_cylinder_convergence_order(tmp_path):
    """Curved fluid-solid Faran scattering achieves > 3.5th order on Tri7 (CJT) vs ~2nd on HRZ Tri6."""
    rho_s, E_s, nu_s = 2700.0, 70e9, 0.33
    mu = E_s / (2.0 * (1.0 + nu_s))
    lam = E_s * nu_s / ((1.0 + nu_s) * (1.0 - 2.0 * nu_s))
    c_L = math.sqrt((lam + 2.0 * mu) / rho_s)
    c_T = math.sqrt(mu / rho_s)
    a = 5.0e-3
    f0 = 250e3

    def _run_faran(h_val: float, lumping: str, tag: str) -> float:
        out_dir = tmp_path / f"faran_{lumping}_{tag}"
        cfg = {
            "solver": {
                "type": "explicit",
                "CFL": 0.75,
                "step_bound": "certified",
                "duration": 24e-6,
                "device": "cpu",
                "record_energy": False,
            },
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "cylinder",
                        "material_model": "isotropic",
                        "rho": rho_s,
                        "E": E_s,
                        "nu": nu_s,
                    },
                    {"name": "fluid", "material_model": "fluid", "rho": 1000.0, "c": 1500.0},
                ],
                "parametric": {
                    "geometry": "cylinder_in_fluid",
                    "radius_cylinder": a,
                    "radius_outer": 36e-3,
                    "radius_inner_sponge": 22e-3,
                    "h_cylinder": h_val,
                    "h_fluid": h_val,
                    "h_outer": 1.6 * h_val,
                },
            },
            "mesh": {
                "source": "parametric_defect",
                "element_type": "triangle",
                "degree": 2,
                "lumping": lumping,
            },
            "absorbing_boundaries": {
                "type": "radial",
                "radial": {"center": [0.0, 0.0], "r_in": 22e-3, "r_out": 36e-3},
            },
            "excitation": {
                "source_kind": "acoustic_volume",
                "source_type": "ricker",
                "f_center": f0,
                "source_amplitude": 1.0,
                "source_center": [-15e-3, 0.0],
                "excitation_width": 3.0e-3,
                "source_region": "fluid",
            },
            "sensors": {
                "observable": "pressure",
                "region": "fluid",
                "layout": {
                    "type": "circle",
                    "center": [0.0, 0.0],
                    "radius": 10e-3,
                    "n_sensors": 12,
                },
                "sample_rate": "10 MHz",
            },
            "output": {"output_dir": str(out_dir), "quick_plot": False, "write_vtk": False},
            "postprocess": {"run_postprocess": False},
        }
        npz_path, _ = run_simulation(cfg=cfg)
        data = np.load(npz_path)
        p_inc, p_scat = faran_transient_monopole_pressure(
            data["times"],
            data["sensor_coords"],
            source_center=(-15e-3, 0.0),
            excitation_width=3.0e-3,
            source_amplitude=1.0,
            source_type="ricker",
            f_center=f0,
            radius=a,
            rho_s=rho_s,
            c_L=c_L,
            c_T=c_T,
            rho_f=1000.0,
            c_f=1500.0,
        )
        p_ref = p_inc + p_scat
        return float(np.linalg.norm(data["sensor_data_pressure"] - p_ref) / np.linalg.norm(p_ref))

    h_coarse, h_fine = 2.6e-3, 1.3e-3
    err_cjt_c = _run_faran(h_coarse, "cjt", "coarse")
    err_cjt_f = _run_faran(h_fine, "cjt", "fine")
    err_hrz_f = _run_faran(h_fine, "hrz", "fine")

    order_cjt = math.log(err_cjt_c / err_cjt_f) / math.log(h_coarse / h_fine)
    assert order_cjt > 3.5, (
        f"Expected Tri7 CJT order > 3.5, got {order_cjt:.2f} ({err_cjt_c:.4e} -> {err_cjt_f:.4e})"
    )
    assert err_cjt_f < 0.35 * err_hrz_f
