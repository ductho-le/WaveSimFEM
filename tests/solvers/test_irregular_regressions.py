"""Regression coverage for irregular mesh boundaries, cracks, and stability certificates."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.geometry_spec import BoundarySpec, CrackSpec, parse_irregular_spec
from wavesimfem.materials import structure_from_config
from wavesimfem.meshing import (
    build_cad_mesh,
    build_cylinder_in_fluid_mesh,
    build_plate_with_defect_mesh,
    load_msh,
)
from wavesimfem.solvers import build_problem, run_simulation
from wavesimfem.sparse_ops import coupled_lanczos_bounds_from_sparse
from wavesimfem.unstructured_ops import (
    _resolve_unstructured_source,
    assemble_unstructured_operators,
    build_unstructured_model,
)


def _plate_config(*, fluid=False):
    material = (
        {"material_model": "fluid", "rho": 1000.0, "c": 1500.0}
        if fluid
        else {"rho": 2700.0, "E": 70e9, "nu": 0.33}
    )
    return {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1e-6},
        "structure": {
            "mode": "custom_mesh",
            "regions": [{"name": "plate", **material}],
            "parametric": {
                "geometry": "plate_with_defect",
                "length": 0.02,
                "thickness": 0.004,
                "h_mesh": 0.003,
            },
        },
        "mesh": {"source": "parametric_defect", "degree": 1},
        "excitation": {"f_center": 250e3, "excitation_width": 0.001},
        "sensors": {
            "observable": "pressure" if fluid else "displacement",
            "points": [[0.01, 0.002]],
        },
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False},
    }


def _spectral_ops(K, C=None):
    n = K.shape[0]
    p = 0 if C is None else C.shape[1]
    return SimpleNamespace(
        n_solid_dofs=n,
        n_fluid_dofs=p,
        M_s_lump=np.ones(n),
        M_p_lump=np.ones(p),
        K_s=sp.csr_matrix(K),
        D_s=sp.csr_matrix((n, n)),
        K_p=sp.csr_matrix((p, p)),
        D_p=sp.csr_matrix((p, p)),
        C=sp.csr_matrix((n, p)) if C is None else sp.csr_matrix(C),
        model=SimpleNamespace(field_layout=True),
    )


def test_lanczos_missed_mode_never_invalidates_certificate():
    q = np.random.default_rng(101).standard_normal(2)
    q /= np.linalg.norm(q)
    w = np.array([-q[1], q[0]])
    K = np.eye(2) + 99 * np.outer(w, w)
    ops = _spectral_ops(K)
    for iterations in (1, 2, 60):
        bound = coupled_lanczos_bounds_from_sparse(ops, n_iters=iterations)
        assert bound["stiffness"] >= np.linalg.eigvalsh(K)[-1] * (1 - 1e-14)
        assert bound["radius"] >= 10.0 * (1 - 1e-14)


def test_lanczos_coupling_certificate_and_input_validation():
    rng = np.random.default_rng(3)
    C = rng.normal(size=(6, 4))
    ops = _spectral_ops(np.eye(6), C)
    bound = coupled_lanczos_bounds_from_sparse(ops, n_iters=1)
    assert bound["coupling"] >= np.linalg.norm(C, 2)
    for kwargs in ({"n_iters": 0}, {"n_iters": True}, {"safety": 0.9}, {"safety": np.nan}):
        with pytest.raises(ValueError):
            coupled_lanczos_bounds_from_sparse(ops, **kwargs)


def test_lanczos_certificate_fill_guard_falls_back_to_gershgorin():
    # A dense 172 x 172 product exceeds the multiplication-work budget.
    K = np.ones((172, 172)) + np.eye(172)
    bound = coupled_lanczos_bounds_from_sparse(_spectral_ops(K), n_iters=1)
    assert bound["stiffness"] == pytest.approx(173.0)
    assert bound["dt_limit"] == bound["gershgorin_dt_limit"]


@pytest.mark.parametrize("kind", ["traction", "acoustic_pressure", "acoustic_normal_acceleration"])
def test_boundary_source_defaults_resolve_on_surface(kind):
    pytest.importorskip("gmsh")
    cfg = _plate_config(fluid=kind != "traction")
    cfg["excitation"].update(source_kind=kind)
    if kind != "traction":
        cfg["excitation"]["source_amplitude"] = 1.0
    model = build_problem(parse_and_resolve_config(custom_cfg=cfg))
    assert model.cfg["source_physical_group"] == "top"
    assert model.cfg["source_center"] == pytest.approx([0.01, 0.004], abs=1e-9)
    ops = assemble_unstructured_operators(model)
    if kind == "traction":
        assert np.linalg.norm(ops.F_s_vec) > 1e-5
    elif kind == "acoustic_pressure":
        assert model.n_fluid_dofs < model.n_fluid_all_dofs
        assert np.max(ops.pres_vec) > 0.9
    else:
        assert np.linalg.norm(ops.F_p0_vec) > 1e-5


def test_boundary_source_x_does_not_default_to_bottom():
    pytest.importorskip("gmsh")
    cfg = _plate_config()
    cfg["excitation"]["source_x"] = 0.007
    model = build_problem(parse_and_resolve_config(custom_cfg=cfg))
    assert model.cfg["source_center"] == pytest.approx([0.007, 0.004], abs=1e-9)


def test_explicit_source_coordinates_are_preserved():
    pytest.importorskip("gmsh")
    cfg = _plate_config()
    cfg["excitation"].update(source_x=0.007, source_y=0.003)
    model = build_problem(parse_and_resolve_config(custom_cfg=cfg))
    assert model.cfg["source_center"] == [0.007, 0.003]


def test_curved_boundary_source_default_is_on_edge():
    pytest.importorskip("gmsh")
    mesh = build_cylinder_in_fluid_mesh(
        radius_cylinder=0.004,
        radius_outer=0.01,
        h_cylinder=0.002,
        h_fluid=0.002,
        degree=2,
        element_type="triangle",
    )
    cfg = _resolve_unstructured_source(
        {"source_kind": "acoustic_pressure", "source_physical_group": "outer"}, mesh
    )
    assert np.linalg.norm(cfg["source_center"]) == pytest.approx(0.01, rel=2e-4)


def test_save_mesh_first_run_creates_output_directory(tmp_path):
    pytest.importorskip("gmsh")
    cfg = _plate_config()
    cfg["mesh"]["save_mesh"] = True
    cfg["output"]["output_dir"] = str(tmp_path / "new" / "results")
    archive, output = run_simulation(cfg=cfg)
    assert (tmp_path / "new" / "results" / "mesh.msh").is_file()
    assert np.load(archive)["sensor_coords"].shape == (1, 2)
    assert output == cfg["output"]["output_dir"]


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize(
    "mode,expected",
    [("auto", (1, 1)), ("none", (1, 1)), ("both", (2, 2)), ("start", (2, 1)), ("end", (1, 2))],
)
def test_internal_crack_tip_connectivity(mode, expected, degree):
    pytest.importorskip("gmsh")
    endpoints = ((0.008, 0.002), (0.012, 0.002))
    mesh = build_plate_with_defect_mesh(
        length=0.02,
        thickness=0.004,
        h_mesh=0.003,
        h_defect=0.001,
        degree=degree,
        element_type="triangle",
        cracks=(CrackSpec("slit", endpoints=endpoints, open_tips=mode),),
    )
    counts = tuple(int(np.sum(np.linalg.norm(mesh.nodes - p, axis=1) < 1e-10)) for p in endpoints)
    assert counts == expected
    # The slit interior must be split even when both tips are sealed.
    slit_nodes = np.unique(mesh.facets[mesh.facet_indices("slit")])
    xy = mesh.nodes[slit_nodes]
    assert len(np.unique(np.round(xy, 12), axis=0)) < len(slit_nodes)


def test_surface_crack_auto_opens_only_external_tip():
    pytest.importorskip("gmsh")
    endpoints = ((0.01, 0.004), (0.01, 0.002))
    mesh = build_plate_with_defect_mesh(
        length=0.02,
        thickness=0.004,
        h_mesh=0.003,
        h_defect=0.001,
        degree=1,
        element_type="triangle",
        cracks=(CrackSpec("slit", endpoints=endpoints),),
    )
    assert tuple(
        int(np.sum(np.linalg.norm(mesh.nodes - p, axis=1) < 1e-10)) for p in endpoints
    ) == (2, 1)


def _cad_plate(tmp_path):
    gmsh = pytest.importorskip("gmsh")
    path = tmp_path / "plate.brep"
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("regression_plate")
        gmsh.model.occ.addRectangle(0, 0, 0, 0.02, 0.004)
        gmsh.model.occ.synchronize()
        curves = {}
        for _, tag in gmsh.model.getEntities(1):
            x, y, _ = gmsh.model.occ.getCenterOfMass(1, tag)
            if abs(y - 0.004) < 1e-10:
                curves["top"] = [tag]
            if abs(x) < 1e-10:
                curves["left"] = [tag]
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path, curves


def test_cad_config_boundary_mapping_and_physical_tags(tmp_path):
    path, curves = _cad_plate(tmp_path)
    cfg = _plate_config()
    cfg["structure"]["regions"][0]["physical_tag"] = 17
    cfg["mesh"].update(
        source="cad",
        file=str(path),
        mesh_size=0.003,
        region_surfaces={"plate": [1]},
        boundary_curves=curves,
    )
    cfg["solid_boundaries"] = {"left": "fixed"}
    model = build_problem(parse_and_resolve_config(custom_cfg=cfg))
    assert set(model.mesh.cell_tags) == {17}
    assert model.n_solid_dofs < model.n_solid_all_dofs
    assert np.linalg.norm(assemble_unstructured_operators(model).F_s_vec) > 1e-5


def test_cad_and_msh_cracks_are_applied_and_fluid_bc_is_used(tmp_path):
    path, curves = _cad_plate(tmp_path)
    ends = ((0.008, 0.002), (0.012, 0.002))
    # Save an unsplit embedded-curve mesh by disabling only the plugin, then
    # exercise the public MSH import path on that mesh.
    from unittest.mock import patch

    unsplit = tmp_path / "embedded.msh"
    crack = CrackSpec("slit", endpoints=ends)
    with patch("wavesimfem.meshing._apply_cracks_plugin"):
        before = build_cad_mesh(
            path,
            boundary_curves=curves,
            cracks=(crack,),
            element_type="triangle",
            degree=1,
            mesh_size=0.001,
            save_msh_path=unsplit,
        )
    after = load_msh(unsplit, cracks=(CrackSpec("slit", physical_group="slit"),))
    assert after.n_nodes > before.n_nodes
    cad_split = build_cad_mesh(
        path, cracks=(crack,), element_type="triangle", degree=1, mesh_size=0.001
    )
    assert cad_split.n_nodes > before.n_nodes

    cfg = _plate_config(fluid=True)
    cfg["mesh"].update(source="msh", file=str(unsplit), element_type="triangle")
    cfg["structure"]["regions"][0]["name"] = "solid"
    cfg["structure"]["cracks"] = [
        {"name": "slit", "physical_group": "slit", "fluid_bc": "pressure_release"}
    ]
    cfg["excitation"].update(
        source_kind="acoustic_volume", source_amplitude=1, source_center=[0.004, 0.002]
    )
    model = build_problem(parse_and_resolve_config(custom_cfg=cfg))
    nodes = np.unique(model.global_to_fluid[model.mesh.facets[model.mesh.facet_indices("slit")]])
    assert not np.intersect1d(nodes, model.free_p_idx).size


def test_empty_or_wrong_phase_boundary_is_rejected():
    pytest.importorskip("gmsh")
    cfg = parse_and_resolve_config(custom_cfg=_plate_config())
    model = build_problem(cfg)
    summary = structure_from_config(cfg)
    spec = parse_irregular_spec(cfg, summary["all_regions"])
    spec = replace(spec, solid_boundaries=(BoundarySpec("999", "fixed", "solid"),))
    with pytest.raises(ValueError, match="Unknown Physical Group"):
        build_unstructured_model(cfg, summary, spec, model.mesh)
    empty_mesh = replace(
        model.mesh,
        physical_groups={**model.mesh.physical_groups, "empty_edge": (1, 999)},
        physical_groups_by_dim={**model.mesh.physical_groups_by_dim, (1, "empty_edge"): 999},
    )
    spec = replace(spec, solid_boundaries=(BoundarySpec("empty_edge", "fixed", "solid"),))
    with pytest.raises(ValueError, match="no facets adjacent"):
        build_unstructured_model(cfg, summary, spec, empty_mesh)
    spec = replace(
        spec,
        solid_boundaries=(),
        fluid_boundaries=(BoundarySpec("top", "pressure_release", "fluid"),),
    )
    with pytest.raises(ValueError, match="no facets adjacent to fluid"):
        build_unstructured_model(cfg, summary, spec, model.mesh)


def test_imported_exterior_and_already_split_cracks_are_rejected(tmp_path):
    pytest.importorskip("gmsh")
    path = tmp_path / "cracked.msh"
    build_plate_with_defect_mesh(
        length=0.02,
        thickness=0.004,
        h_mesh=0.002,
        h_defect=0.001,
        degree=1,
        element_type="triangle",
        cracks=(CrackSpec("slit", endpoints=((0.008, 0.002), (0.012, 0.002))),),
        save_msh_path=path,
    )
    for group in ("top", "slit"):
        with pytest.raises(ValueError, match="unsplit embedded"):
            load_msh(path, cracks=(CrackSpec(group, physical_group=group),))


def test_cad_fragmentation_preserves_multimaterial_assignments(tmp_path):
    gmsh = pytest.importorskip("gmsh")
    path = tmp_path / "materials.brep"
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("materials")
        gmsh.model.occ.addRectangle(0, 0, 0, 0.01, 0.004)
        gmsh.model.occ.addRectangle(0.01, 0, 0, 0.01, 0.004)
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    mesh = build_cad_mesh(
        path,
        region_surfaces={"left": [1], "right": [2]},
        region_tags={"left": 13, "right": 29},
        element_type="triangle",
        degree=1,
        mesh_size=0.002,
    )
    assert set(mesh.cell_tags) == {13, 29}
    centers = mesh.nodes[mesh.cells].mean(axis=1)
    assert np.all(centers[mesh.cell_tags == 13, 0] < 0.01)
    assert np.all(centers[mesh.cell_tags == 29, 0] > 0.01)
    # Material seam must use identical node IDs, not coincident disconnected nodes.
    left_nodes = np.unique(mesh.cells[mesh.cell_tags == 13])
    right_nodes = np.unique(mesh.cells[mesh.cell_tags == 29])
    assert len(np.intersect1d(left_nodes, right_nodes)) > 2


@pytest.mark.parametrize(
    "mesh_update,match",
    [
        ({"save_mesh": "yes"}, "save_mesh"),
        ({"boundary_curves": {"top": [0]}}, "positive integer"),
        ({"region_surfaces": {"plate": [1]}}, "only.*cad"),
    ],
)
def test_invalid_mesh_options_are_rejected(mesh_update, match):
    cfg = _plate_config()
    cfg["mesh"].update(mesh_update)
    with pytest.raises(ValueError, match=match):
        parse_and_resolve_config(custom_cfg=cfg)


def test_zero_source_direction_and_missing_interior_center_are_rejected():
    cfg = _plate_config()
    cfg["excitation"].update(source_fx=0.0, source_fy=0.0)
    with pytest.raises(ValueError, match=r"direction.*zero"):
        parse_and_resolve_config(custom_cfg=cfg)
    cfg["excitation"].update(source_fx=1.0, source_kind="body_force")
    resolved = parse_and_resolve_config(custom_cfg=cfg)
    pytest.importorskip("gmsh")
    with pytest.raises(ValueError, match=r"requires excitation\.source_center"):
        build_problem(resolved)


def test_faran_form_function_rigid_limit_and_transient_edge_cases():
    import warnings

    from wavesimfem.scattering import (
        faran_form_function,
        faran_transient_monopole_pressure,
        rigid_cylinder_modal_coefficients,
        subtract_baseline,
    )

    # Empty frequency list must not crash on np.max
    empty_f = faran_form_function(
        np.array([]),
        np.array([np.pi]),
        radius=0.005,
        rho_s=7800.0,
        c_L=5900.0,
        c_T=3200.0,
        rho_f=1000.0,
        c_f=1500.0,
    )
    assert empty_f.shape == (0, 1)

    # High-ka rigid-cylinder backscattering limit: |f_inf(pi)| -> 1.0 (not 2.0)
    a = 0.01
    c_f = 1500.0
    f_hi = np.array([15.0 * c_f / (2.0 * np.pi * a)])
    f_inf = faran_form_function(
        f_hi,
        np.array([np.pi]),
        radius=a,
        rho_s=1e8,
        c_L=1e6,
        c_T=5e5,
        rho_f=1000.0,
        c_f=c_f,
        n_max=40,
    )
    assert abs(f_inf[0, 0]) == pytest.approx(1.0, abs=0.15)

    # Small |ka| high-order modal coefficients stay finite with zero RuntimeWarning
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        coeffs = rigid_cylinder_modal_coefficients(np.array([1e-4 / a]), radius=a, n_max=30)
    assert np.isfinite(coeffs).all()

    # Transient monopole: damp_ratio=1.0 (no DC Hankel NaN) & nonzero t[0] phase-shift accuracy
    t_full = np.arange(0, 256) * 1e-7
    common_kw = dict(
        source_center=(-0.015, 0.0),
        excitation_width=0.001,
        source_amplitude=1.0,
        source_type="tone_burst",
        f_center=5e5,
        n_cycles=3,
        cylinder_center=(0.0, 0.0),
        radius=0.003,
        rho_s=2700.0,
        c_L=6200.0,
        c_T=3100.0,
        rho_f=1000.0,
        c_f=1500.0,
        damp_ratio=1.0,
    )
    p_inc_full, p_scat_full = faran_transient_monopole_pressure(
        t_full, np.array([[0.015, 0.0]]), **common_kw
    )
    assert np.isfinite(p_inc_full).all() and np.isfinite(p_scat_full).all()
    assert np.max(np.abs(p_inc_full)) > 0.0 and np.max(np.abs(p_scat_full)) > 0.0

    t_sub = t_full[40:200]
    p_inc_sub, p_scat_sub = faran_transient_monopole_pressure(
        t_sub, np.array([[0.015, 0.0]]), **common_kw
    )
    np.testing.assert_allclose(
        p_inc_sub, p_inc_full[40:200], rtol=1e-4, atol=1e-5 * np.max(np.abs(p_inc_full))
    )
    np.testing.assert_allclose(
        p_scat_sub, p_scat_full[40:200], rtol=1e-4, atol=1e-5 * np.max(np.abs(p_scat_full))
    )

    # Sensor on source rejected cleanly; empty sensor_coords in subtract_baseline doesn't crash
    with pytest.raises(ValueError, match="source_center"):
        faran_transient_monopole_pressure(t_full, np.array([[-0.015, 0.0]]), **common_kw)
    empty_arch = {
        "times": np.arange(4, dtype=float),
        "sensor_coords": np.zeros((0, 2)),
        "sensor_data_pressure": np.zeros((4, 0)),
    }
    res_sub = subtract_baseline(empty_arch, empty_arch)
    assert res_sub["scattered"].shape == (4, 0)


@pytest.mark.parametrize("boundary", ["left", "top"])
def test_unstructured_prescribed_pressure_particle_velocity_explicit_and_implicit(
    tmp_path, boundary
):
    pytest.importorskip("gmsh")
    base = _plate_config(fluid=True)
    base["solver"].update(duration=5.0e-6, CFL=0.6, steps_per_period=24)
    base["structure"]["parametric"].update(length=0.012, thickness=0.006, h_mesh=0.002)
    base["excitation"].update(
        source_kind="acoustic_pressure",
        source_physical_group=boundary,
        source_amplitude=1e4,
        source_type="tone_burst",
        n_cycles=2,
        f_center=250e3,
        excitation_width=None,
    )
    base["sensors"].update(
        observable="particle_velocity",
        points=[[0.006, 0.003], [0.004, 0.003]],
    )
    exp_npz, _ = run_simulation(
        cfg={**base, "output": {"output_dir": str(tmp_path / "exp"), "quick_plot": False}}
    )
    imp_cfg = {
        **base,
        "solver": {**base["solver"], "type": "implicit"},
        "output": {"output_dir": str(tmp_path / "imp"), "quick_plot": False},
    }
    imp_npz, _ = run_simulation(cfg=imp_cfg)
    with np.load(exp_npz) as de, np.load(imp_npz) as di:
        vx_e, vy_e = de["sensor_data_vx"], de["sensor_data_vy"]
        vx_i, vy_i = di["sensor_data_vx"], di["sensor_data_vy"]
        assert np.isfinite(vx_e).all() and np.isfinite(vy_e).all()
        assert np.isfinite(vx_i).all() and np.isfinite(vy_i).all()
        primary_e = vx_e if boundary == "left" else vy_e
        primary_i = vx_i if boundary == "left" else vy_i
        assert float(np.max(np.abs(primary_e))) > 1e-4
        assert float(np.max(np.abs(primary_i))) > 1e-4


def test_cad_unit_scale_ellipse_ry_gt_rx_and_hole_rim_crack(tmp_path):
    gmsh = pytest.importorskip("gmsh")

    # 1. CAD unit_scale=1e-3 (20mm x 4mm CAD in mm) with mesh_size=0.002m -> h_global=2mm
    brep = tmp_path / "mm_plate.brep"
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("mm_plate")
        gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, 20.0, 4.0)
        gmsh.model.occ.synchronize()
        gmsh.write(str(brep))
    finally:
        gmsh.finalize()
    mesh_mm = build_cad_mesh(
        brep,
        unit_scale=1e-3,
        element_type="triangle",
        degree=1,
        mesh_size=0.002,
    )
    assert mesh_mm.quality.bbox == pytest.approx((0.0, 0.02, 0.0, 0.004), abs=1e-9)
    assert mesh_mm.n_cells < 500  # would blow up to ~1e6 if h_global wasn't divided by unit_scale

    # 2. Elliptical hole with ry > rx builds cleanly with nodes on vertical semiaxis y = cy +- ry
    mesh_ell = build_plate_with_defect_mesh(
        length=0.02,
        thickness=0.01,
        h_mesh=0.0025,
        h_defect=0.001,
        degree=1,
        element_type="triangle",
        defect={"type": "hole", "x_center": 0.01, "y_center": 0.005, "rx": 0.001, "ry": 0.002},
    )
    assert mesh_ell.n_cells > 0
    assert np.any(np.linalg.norm(mesh_ell.nodes - (0.01, 0.007), axis=1) < 1e-6)
    assert np.any(np.linalg.norm(mesh_ell.nodes - (0.01, 0.003), axis=1) < 1e-6)

    # 3. Crack starting on a circular hole rim opens its rim tip under open_tips='auto'
    crack = CrackSpec("rim_crack", endpoints=((0.012, 0.005), (0.015, 0.005)), open_tips="auto")
    mesh_rc = build_plate_with_defect_mesh(
        length=0.02,
        thickness=0.01,
        h_mesh=0.0025,
        h_defect=0.0008,
        degree=1,
        element_type="triangle",
        defect={"type": "hole", "x_center": 0.01, "y_center": 0.005, "radius": 0.002},
        cracks=(crack,),
    )
    c_rim = int(np.sum(np.linalg.norm(mesh_rc.nodes - (0.012, 0.005), axis=1) < 1e-9))
    c_int = int(np.sum(np.linalg.norm(mesh_rc.nodes - (0.015, 0.005), axis=1) < 1e-9))
    assert (c_rim, c_int) == (2, 1)


def test_unstructured_validation_graded_locator_and_source_units(tmp_path):
    pytest.importorskip("gmsh")

    # 1. sensors.layout with n_sensors=None falls back cleanly to 32 points (no TypeError)
    from wavesimfem.geometry_spec import generate_sensor_coordinates

    spec_line = generate_sensor_coordinates(
        {
            "sensor_layout": {"type": "line", "start": [0.004, 0.002], "end": [0.016, 0.002]},
            "n_sensors": None,
            "sensor_observable": "displacement",
        }
    )
    assert spec_line.coords.shape == (32, 2)

    # 2. Non-mapping acoustic_boundaries rejected
    bad_ab = _plate_config(fluid=True)
    bad_ab["excitation"].update(
        source_kind="acoustic_volume", source_amplitude=1.0, source_center=[0.01, 0.002]
    )
    bad_ab["acoustic_boundaries"] = "rigid"
    with pytest.raises(ValueError, match="must map"):
        parse_and_resolve_config(custom_cfg=bad_ab)

    # 3. triangle + lumping='gll' rejected
    bad_gll = _plate_config()
    bad_gll["mesh"].update(element_type="triangle", lumping="gll")
    with pytest.raises(ValueError, match=r"gll|GLL"):
        parse_and_resolve_config(custom_cfg=bad_gll)

    # 4. Conflicting acoustic boundary source + pressure_release on same group rejected
    bad_bc = _plate_config(fluid=True)
    bad_bc["excitation"].update(
        source_kind="acoustic_pressure", source_physical_group="top", source_amplitude=1.0
    )
    bad_bc["acoustic_boundaries"] = {"top": "pressure_release"}
    with pytest.raises(ValueError, match=r"Cannot combine|pressure_release|acoustic"):
        build_problem(parse_and_resolve_config(custom_cfg=bad_bc))

    # 5. Fluid-named plate_with_defect archives exact source_units for acoustic_volume
    vol_cfg = _plate_config(fluid=True)
    vol_cfg["structure"]["regions"][0]["name"] = "water"
    vol_cfg["excitation"].update(
        source_kind="acoustic_volume", source_amplitude=1.0, source_center=[0.01, 0.002]
    )
    vol_cfg["output"]["output_dir"] = str(tmp_path / "vol_out")
    npz_path, _ = run_simulation(cfg=vol_cfg)
    with np.load(npz_path) as data:
        assert str(data["source_units"]) == "s^-2"
        assert str(data["source_amplitude_units"]) == "m^2/s^2"

    # 6. Graded mesh sensor inside a coarse cell triggers bbox fallback accurately
    graded = _plate_config()
    graded["structure"]["parametric"].update(
        length=0.04,
        thickness=0.01,
        h_mesh=0.006,
        h_defect=0.0005,
        defect={"type": "hole", "x_center": 0.005, "y_center": 0.005, "radius": 0.001},
    )
    graded["sensors"]["points"] = [[0.009, 0.005], [0.035, 0.005]]
    model = build_problem(parse_and_resolve_config(custom_cfg=graded))
    assert model.sensor_coords.shape == (2, 2)


def test_unstructured_sponge_orientations_rollers_aniso_and_tight_lanczos():
    pytest.importorskip("gmsh")

    # Anisotropic + viscoelastic solid with rollers, region sponge, and all source orientations
    cfg = _plate_config()
    cfg["structure"]["regions"] = [
        {
            "name": "plate",
            "material_model": "viscoelastic",
            "rho": 1600.0,
            "C": [42e9, 10e9, 3.0e9, 14e9, -1.5e9, 6.5e9],
            "Cv": [50.0, 8.0, 2.0, 15.0, -1.0, 7.0],
        }
    ]
    cfg["mesh"].update(degree=2, element_type="quad")
    cfg["solid_boundaries"] = {"left": "roller_x", "bottom": "roller_y"}
    cfg["absorbing_boundaries"] = {
        "type": "regions",
        "regions": {"names": ["plate"], "distance_from": "left", "thickness": 0.005},
        "alpha": 1e4,
        "beta": 0.0,
    }
    for orient in ("normal", "inward_normal", "tangent"):
        c = {
            **cfg,
            "excitation": {**cfg["excitation"], "source_orientation": orient},
        }
        model = build_problem(parse_and_resolve_config(custom_cfg=c))
        ops = assemble_unstructured_operators(model)
        assert np.linalg.norm(ops.F_s_vec) > 0.0
        assert ops.D_s.nnz > 0
        # Chunked A^2 certificate tightens Q2 unstructured dt_limit beyond Gershgorin
        bnd = coupled_lanczos_bounds_from_sparse(ops)
        assert bnd["dt_limit"] > bnd["gershgorin_dt_limit"]


def test_unstructured_material_assignments_are_unique():
    cfg = _plate_config()
    regions = cfg["structure"]["regions"]
    regions.append({**regions[0], "rho": 10.0})
    with pytest.raises(ValueError, match="Duplicate material region"):
        parse_and_resolve_config(custom_cfg=cfg)
    regions[0].update(physical_tag=1)
    regions[1].update(name="second", physical_tag=1)
    with pytest.raises(ValueError, match="Duplicate physical_tag"):
        parse_and_resolve_config(custom_cfg=cfg)


def test_mesh_tag_alias_used_by_uniform_load_sensors_and_sponge(tmp_path):
    pytest.importorskip("gmsh")
    path = tmp_path / "input.msh"
    mesh = build_plate_with_defect_mesh(
        length=0.02, thickness=0.004, h_mesh=0.002, degree=1, save_msh_path=path
    )
    cfg = _plate_config()
    cfg["mesh"].update(source="msh", file=str(path))
    cfg["structure"]["regions"][0].update(
        name="alloy", physical_tag=mesh.physical_tag("plate", dim=2)
    )
    cfg["sensors"].update(region="alloy")
    cfg["excitation"].update(
        source_kind="body_force",
        source_region="alloy",
        spatial_profile="uniform",
        excitation_width=None,
    )
    cfg["absorbing_boundaries"] = {
        "type": "regions",
        "regions": {"names": ["alloy"], "distance_from": "left", "thickness": 0.005},
    }
    model = build_problem(parse_and_resolve_config(custom_cfg=cfg))
    assert model.layout.mesh_frequency == 3 * cfg["excitation"]["f_center"]
    ops = assemble_unstructured_operators(model)
    assert ops.D_s.nnz > 0
    assert model.sensor_region["name"] == "alloy"
    np.testing.assert_allclose(ops.S_disp @ np.ones(model.n_solid_dofs), 1.0)
    # Shape function integrals divided by total area, before any constraints.
    mass = np.asarray(ops.M_s.sum(axis=1)).ravel()[1::2]
    np.testing.assert_allclose(ops.F_s_vec[1::2], mass / mass.sum(), atol=1e-14)
    np.testing.assert_array_equal(ops.F_s_vec[0::2], 0.0)
    cfg["excitation"].update(source_center=[0.01, 0.002], excitation_width=0.001)
    moved = assemble_unstructured_operators(build_problem(parse_and_resolve_config(custom_cfg=cfg)))
    np.testing.assert_allclose(ops.F_s_vec, moved.F_s_vec)
    cfg["structure"]["regions"].append({"name": "plate", "rho": 2700.0, "E": 70e9, "nu": 0.33})
    with pytest.raises(ValueError, match="Multiple material regions"):
        build_problem(parse_and_resolve_config(custom_cfg=cfg))


def test_auto_observable_on_explicit_fluid_region_and_wrong_source_side():
    pytest.importorskip("gmsh")
    cfg = _plate_config()
    cfg["structure"]["parametric"] = {"geometry": "irregular_cavity", "h_mesh": 0.16}
    cfg["structure"]["regions"].append(
        {"name": "water", "material_model": "fluid", "rho": 1000.0, "c": 1500.0}
    )
    cfg["sensors"].update(region="water", observable="auto", points=[[0.5, 0.75]])
    cfg["excitation"].update(
        source_kind="acoustic_volume",
        source_region="water",
        source_amplitude=1.0,
        source_center=[0.3, 0.8],
        excitation_width=0.2,
    )
    model = build_problem(parse_and_resolve_config(custom_cfg=cfg))
    assert model.observable == "pressure"
    assert assemble_unstructured_operators(model).S_pres.shape == (1, model.n_fluid_dofs)
    cfg["excitation"].update(source_kind="acoustic_pressure", source_physical_group="bottom")
    with pytest.raises(ValueError, match="no facets adjacent to fluid"):
        build_problem(parse_and_resolve_config(custom_cfg=cfg))


def test_caller_owned_gmsh_state_and_original_mesh_are_preserved(tmp_path):
    gmsh = pytest.importorskip("gmsh")
    path = tmp_path / "mesh.msh"
    gmsh.initialize()
    try:
        gmsh.model.add("caller")
        gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
        gmsh.model.occ.synchronize()
        gmsh.model.add("another")
        gmsh.model.setCurrent("caller")
        gmsh.option.setNumber("General.Terminal", 1)
        gmsh.option.setNumber("General.Verbosity", 3)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        original_models = gmsh.model.list()
        build_plate_with_defect_mesh(
            length=0.02, thickness=0.004, h_mesh=0.003, degree=2, save_msh_path=path
        )
        content = path.read_bytes()
        with pytest.raises(ValueError, match="overwrite"):
            load_msh(path, degree=1, save_msh_path=path)
        assert path.read_bytes() == content
        with pytest.raises(ValueError, match="unknown curve Physical Group"):
            load_msh(path, cracks=(CrackSpec("missing", physical_group="missing"),))
        assert load_msh(path).degree == 2
        assert gmsh.isInitialized()
        assert gmsh.model.list() == original_models
        assert gmsh.model.getCurrent() == "caller"
        assert gmsh.model.getEntities(2) == [(2, 1)]
        assert gmsh.option.getNumber("General.Terminal") == 1
        assert gmsh.option.getNumber("General.Verbosity") == 3
        assert gmsh.option.getNumber("Mesh.ElementOrder") == 1
    finally:
        gmsh.finalize()


@pytest.mark.parametrize("extra", [{"n_sensors": True}, {"n_sensors": 2.7}, {"start_deg": np.nan}])
def test_bad_circular_layout_is_rejected(extra):
    from wavesimfem.geometry_spec import generate_sensor_coordinates

    with pytest.raises(ValueError, match=r"sensors\.layout"):
        generate_sensor_coordinates({"sensor_layout": {"type": "circle", "radius": 1.0, **extra}})


def test_inconsistent_quadratic_facet_is_rejected():
    from wavesimfem.unstructured_ops import _discover_fluid_solid_edges, _facet_adjacent_cells

    mesh = SimpleNamespace(
        cell_type="tri6",
        degree=2,
        n_nodes=10,
        cells=np.array([[0, 1, 2, 3, 4, 5], [1, 0, 6, 7, 8, 9]]),
    )
    with pytest.raises(ValueError, match="mid-edge"):
        _facet_adjacent_cells(mesh, np.array([[0, 1, 7]]), np.array([0]))
    with pytest.raises(ValueError, match="mid-edge"):
        _discover_fluid_solid_edges(mesh, np.array([True, False]), np.array([False, True]))


@pytest.mark.parametrize(
    "layout, missing", [({"type": "circle"}, "radius"), ({"type": "line"}, "start")]
)
def test_incomplete_sensor_layout_reports_missing_key(layout, missing):
    cfg = _plate_config()
    cfg["sensors"] = {"layout": layout}
    with pytest.raises(ValueError, match=missing):
        parse_and_resolve_config(custom_cfg=cfg)


def test_irregular_mesh_rejects_missing_geometry_and_ignored_direction():
    cfg = _plate_config()
    cfg["excitation"].update(source_kind="body_force", source_orientation="normal")
    with pytest.raises(ValueError, match="source_orientation"):
        parse_and_resolve_config(custom_cfg=cfg)
    cfg["excitation"].update(source_orientation="global")
    del cfg["structure"]["parametric"]["length"]
    with pytest.raises(ValueError, match="length"):
        parse_and_resolve_config(custom_cfg=cfg)


def test_multimaterial_sensor_provenance_survives_replay(tmp_path):
    pytest.importorskip("gmsh")
    cfg = _plate_config()
    cfg["structure"]["parametric"].update(
        h_mesh=0.001,
        defect={"type": "inclusion", "x_center": 0.01, "y_center": 0.002, "radius": 0.001},
    )
    cfg["structure"]["regions"].append({"name": "insert", "rho": 5000.0, "E": 100e9, "nu": 0.29})
    cfg["sensors"]["points"] = [[0.002, 0.002], [0.01, 0.002]]
    cfg["output"]["output_dir"] = str(tmp_path)
    archive, _ = run_simulation(cfg=cfg)
    with np.load(archive, allow_pickle=False) as data:
        assert data["sensor_regions"].tolist() == ["plate", "insert"]
        assert str(data["sensor_region"]) == "multiple"
        original = data["sensor_data_y"]
    replay = parse_and_resolve_config(str(tmp_path / "simulation_config.yaml"))
    assert replay["sensor_region"] is None
    replay["output_dir"] = str(tmp_path / "replay")
    replay_archive, _ = run_simulation(cfg=replay)
    with np.load(replay_archive, allow_pickle=False) as data:
        np.testing.assert_allclose(data["sensor_data_y"], original, rtol=1e-10, atol=1e-18)


@pytest.mark.parametrize("fluid", [False, True])
def test_unstructured_element_bounds_certify_assembled_spectrum(fluid):
    pytest.importorskip("gmsh")
    from scipy.sparse.linalg import eigsh

    from wavesimfem.sparse_ops import coupled_bounds_from_sparse

    cfg = _plate_config(fluid=fluid)
    cfg["mesh"].update(element_type="quad", degree=2)
    cfg["structure"]["parametric"].update(h_mesh=0.0025)
    if fluid:
        cfg["excitation"].update(source_kind="acoustic_normal_acceleration", source_amplitude=1.0)
        cfg["acoustic_boundaries"] = {"right": "radiation"}
    model = build_problem(parse_and_resolve_config(custom_cfg=cfg))
    ops = assemble_unstructured_operators(model)
    assert ops.element_bounds is not None
    b_g = coupled_bounds_from_sparse(ops)
    b_c = coupled_lanczos_bounds_from_sparse(ops)
    assert b_c["dt_limit"] > 1.1 * b_g["dt_limit"]
    for csr, mass, key in (
        (ops.K_s, ops.M_s_lump, "stiffness_solid"),
        (ops.D_s, ops.M_s_lump, "damping_solid"),
        (ops.K_p, ops.M_p_lump, "stiffness_fluid"),
        (ops.D_p, ops.M_p_lump, "damping_fluid"),
    ):
        if csr.nnz == 0:
            continue
        inv = sp.diags(1.0 / np.sqrt(mass))
        sym = (inv @ csr @ inv).tocsr()
        exact = float(eigsh(sym, k=1, which="LA", return_eigenvectors=False)[0])
        assert ops.element_bounds[key] >= exact * (1.0 - 1e-12)
        assert b_c[key] >= exact * (1.0 - 1e-12)


def test_plate_with_defect_inclusion_name_order_invariance_2d_and_3d():
    """[MESH-F001] 2D and 3D plate_with_defect match inclusion/plate by role, never positional swap."""
    pytest.importorskip("gmsh")
    plate_reg = {"name": "plate", "rho": 2700.0, "E": 70e9, "nu": 0.33}
    inc_reg = {"name": "inclusion", "rho": 8000.0, "E": 200e9, "nu": 0.29}

    # 2D: reversed region order [inclusion, plate] must assign outer=plate (2700), inner=inclusion (8000)
    for regs in ([plate_reg, inc_reg], [inc_reg, plate_reg]):
        cfg = _plate_config()
        cfg["structure"]["regions"] = list(regs)
        cfg["structure"]["parametric"].update(
            h_mesh=0.0015,
            defect={"type": "inclusion", "x_center": 0.01, "y_center": 0.002, "radius": 0.001},
        )
        cfg["sensors"]["points"] = [[0.002, 0.002], [0.01, 0.002]]
        model = build_problem(parse_and_resolve_config(custom_cfg=cfg))
        centroids = np.mean(model.mesh.nodes[model.mesh.cells], axis=1)
        outer_cell = int(np.argmin(np.linalg.norm(centroids - np.array([0.002, 0.002]), axis=1)))
        inner_cell = int(np.argmin(np.linalg.norm(centroids - np.array([0.01, 0.002]), axis=1)))
        outer_reg = model.cell_tag_to_region[int(model.mesh.cell_tags[outer_cell])]
        inner_reg = model.cell_tag_to_region[int(model.mesh.cell_tags[inner_cell])]
        assert outer_reg["name"] == "plate" and outer_reg["rho"] == pytest.approx(2700.0)
        assert inner_reg["name"] == "inclusion" and inner_reg["rho"] == pytest.approx(8000.0)

    # 3D: reversed region order [inclusion, plate]
    cfg3 = {
        "geometry": {"dimension": 3},
        "solver": {"type": "explicit", "CFL": 0.5, "duration": 2e-6, "device": "cpu"},
        "structure": {
            "mode": "custom_mesh",
            "regions": [inc_reg, plate_reg],
            "parametric": {
                "geometry": "plate_with_defect_3d",
                "length": 0.02,
                "thickness": 0.004,
                "width": 0.004,
                "h_mesh": 0.002,
                "defect": {
                    "type": "inclusion",
                    "x_center": 0.01,
                    "y_center": 0.002,
                    "z_center": 0.002,
                    "radius": 0.0012,
                },
            },
        },
        "mesh": {"source": "parametric_defect", "element_type": "tet", "degree": 1},
        "excitation": {
            "f_center": 2e5,
            "source_kind": "traction",
            "source_physical_group": "top",
        },
        "sensors": {"points": [[0.002, 0.002, 0.002], [0.01, 0.002, 0.002]]},
        "postprocess": {"run_postprocess": False},
    }
    model3 = build_problem(parse_and_resolve_config(custom_cfg=cfg3))
    centroids3 = np.mean(model3.mesh.nodes[model3.mesh.cells], axis=1)
    outer_cell3 = int(
        np.argmin(np.linalg.norm(centroids3 - np.array([0.002, 0.002, 0.002]), axis=1))
    )
    inner_cell3 = int(
        np.argmin(np.linalg.norm(centroids3 - np.array([0.01, 0.002, 0.002]), axis=1))
    )
    outer_reg3 = model3.cell_tag_to_region[int(model3.mesh.cell_tags[outer_cell3])]
    inner_reg3 = model3.cell_tag_to_region[int(model3.mesh.cell_tags[inner_cell3])]
    assert outer_reg3["name"] == "plate" and outer_reg3["rho"] == pytest.approx(2700.0)
    assert inner_reg3["name"] == "inclusion" and inner_reg3["rho"] == pytest.approx(8000.0)


def test_load_msh_rejects_interior_folded_quad9_and_hex27(tmp_path):
    """[MESH-F002] High-order elements folded at interior Gauss points must fail load_msh."""
    gmsh = pytest.importorskip("gmsh")
    from wavesimfem.errors import MeshError
    from wavesimfem.meshing import load_msh

    # 2D folded Quad9: positive nodal Jacobian at all 9 GLL nodes, negative at interior Gauss pts
    p_q9 = tmp_path / "folded_quad9.msh"
    q9_pts = [
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
        (0.5, 0.0),
        (1.0, 0.5),
        (0.5, 1.0),
        (0.0, 0.5),
        (0.84, 0.84),  # shifted center creates negative interior detJ while nodal detJ > 0
    ]
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("fq9")
        s = gmsh.model.addDiscreteEntity(2)
        gmsh.model.mesh.addNodes(
            2, s, list(range(1, 10)), [v for x, y in q9_pts for v in (x, y, 0.0)]
        )
        gmsh.model.mesh.addElementsByType(s, 10, [1], list(range(1, 10)))
        gmsh.model.addPhysicalGroup(2, [s], tag=1, name="solid")
        gmsh.write(str(p_q9))
    finally:
        gmsh.finalize()
    with pytest.raises(MeshError, match="Degenerate or inverted"):
        load_msh(p_q9)

    # 3D folded Hex27: shift interior node 26 so nodal detJ > 0 but interior Gauss detJ < 0
    from wavesimfem._unstructured.elements_3d import _HEX27_GRID_POS

    p_h27 = tmp_path / "folded_hex27.msh"
    h27_pts = 0.5 * (np.asarray(_HEX27_GRID_POS, dtype=np.float64) + 1.0)
    h27_pts[26] = np.array([0.84, 0.84, 0.84])
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("fh27")
        vol = gmsh.model.addDiscreteEntity(3)
        gmsh.model.mesh.addNodes(3, vol, list(range(1, 28)), h27_pts.ravel().tolist())
        gmsh.model.mesh.addElementsByType(vol, 12, [1], list(range(1, 28)))
        gmsh.model.addPhysicalGroup(3, [vol], tag=1, name="solid")
        gmsh.write(str(p_h27))
    finally:
        gmsh.finalize()
    with pytest.raises(MeshError, match="Degenerate or inverted"):
        load_msh(p_h27, dim=3)


def test_load_msh_rejects_nonconforming_t_junction_2d_and_3d(tmp_path):
    """[MESH-F003] Nonconforming T-junction hanging nodes are rejected in 2D and 3D."""
    gmsh = pytest.importorskip("gmsh")
    from wavesimfem.errors import MeshError
    from wavesimfem.meshing import load_msh

    # 2D T-junction: 1 coarse quad meeting 2 refined quads along x=0.01 with hanging node (0.01,0.005)
    p_nc2 = tmp_path / "nc_2d.msh"
    pts2 = [
        (0.0, 0.0),
        (0.01, 0.0),
        (0.01, 0.01),
        (0.0, 0.01),
        (0.02, 0.0),
        (0.02, 0.005),
        (0.01, 0.005),
        (0.02, 0.01),
    ]
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("nc2")
        s1 = gmsh.model.addDiscreteEntity(2)
        s2 = gmsh.model.addDiscreteEntity(2)
        gmsh.model.mesh.addNodes(2, s1, [1, 2, 3, 4], [v for x, y in pts2[:4] for v in (x, y, 0.0)])
        gmsh.model.mesh.addNodes(2, s2, [5, 6, 7, 8], [v for x, y in pts2[4:] for v in (x, y, 0.0)])
        gmsh.model.mesh.addElementsByType(s1, 3, [1], [1, 2, 3, 4])
        gmsh.model.mesh.addElementsByType(s2, 3, [2, 3], [2, 5, 6, 7, 7, 6, 8, 3])
        gmsh.model.addPhysicalGroup(2, [s1, s2], tag=1, name="plate")
        gmsh.write(str(p_nc2))
    finally:
        gmsh.finalize()
    with pytest.raises(MeshError, match="Nonconforming"):
        load_msh(p_nc2)

    # 3D T-junction: 1 coarse hex8 meeting 2 refined hex8s along x=0.01
    p_nc3 = tmp_path / "nc_3d.msh"
    pts3 = [
        (0.0, 0.0, 0.0),
        (0.01, 0.0, 0.0),
        (0.01, 0.01, 0.0),
        (0.0, 0.01, 0.0),
        (0.0, 0.0, 0.01),
        (0.01, 0.0, 0.01),
        (0.01, 0.01, 0.01),
        (0.0, 0.01, 0.01),
        (0.02, 0.0, 0.0),
        (0.02, 0.005, 0.0),
        (0.01, 0.005, 0.0),
        (0.02, 0.0, 0.01),
        (0.02, 0.005, 0.01),
        (0.01, 0.005, 0.01),
        (0.02, 0.01, 0.0),
        (0.02, 0.01, 0.01),
    ]
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("nc3")
        v1 = gmsh.model.addDiscreteEntity(3)
        v2 = gmsh.model.addDiscreteEntity(3)
        gmsh.model.mesh.addNodes(3, v1, list(range(1, 9)), [v for pt in pts3[:8] for v in pt])
        gmsh.model.mesh.addNodes(3, v2, list(range(9, 17)), [v for pt in pts3[8:] for v in pt])
        gmsh.model.mesh.addElementsByType(v1, 5, [1], [1, 2, 3, 4, 5, 6, 7, 8])
        gmsh.model.mesh.addElementsByType(
            v2,
            5,
            [2, 3],
            [2, 9, 10, 11, 6, 12, 13, 14, 11, 10, 15, 3, 14, 13, 16, 7],
        )
        gmsh.model.addPhysicalGroup(3, [v1, v2], tag=1, name="plate")
        gmsh.write(str(p_nc3))
    finally:
        gmsh.finalize()
    with pytest.raises(MeshError, match="Nonconforming"):
        load_msh(p_nc3, dim=3)


def test_cad_units_accepts_schema_units_and_rejects_empty():
    """[MESH-F004] geometry_spec accepts ('M','MM','CM','UM','IN') and rejects ''."""
    for unit in ("M", "MM", "CM", "UM", "IN"):
        cfg = _plate_config()
        cfg["mesh"]["cad_units"] = unit
        resolved = parse_and_resolve_config(custom_cfg=cfg)
        summary = structure_from_config(resolved)
        spec = parse_irregular_spec(resolved, summary["all_regions"])
        assert spec.cad_units == unit

    bad = _plate_config()
    bad["mesh"]["cad_units"] = ""
    with pytest.raises(ValueError, match="cad_units"):
        parse_and_resolve_config(custom_cfg=bad)


def test_physical_tag_validates_numeric_tags_and_preserves_cross_dim_names(tmp_path):
    """[MESH-F005] Numeric physical_tag verifies existence/dim; same-name cross-dim groups preserved."""
    gmsh = pytest.importorskip("gmsh")
    from wavesimfem.errors import MeshError
    from wavesimfem.meshing import load_msh

    p_msh = tmp_path / "cross_dim.msh"
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("cdim")
        s = gmsh.model.addDiscreteEntity(2)
        c = gmsh.model.addDiscreteEntity(1)
        pts = [0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.01, 0.01, 0.0, 0.0, 0.01, 0.0]
        gmsh.model.mesh.addNodes(2, s, [1, 2, 3, 4], pts)
        gmsh.model.mesh.addElementsByType(s, 3, [1], [1, 2, 3, 4])
        gmsh.model.mesh.addElementsByType(c, 1, [2], [4, 3])
        gmsh.model.addPhysicalGroup(2, [s], tag=10, name="shared")
        gmsh.model.addPhysicalGroup(1, [c], tag=20, name="shared")
        gmsh.write(str(p_msh))
    finally:
        gmsh.finalize()

    mesh = load_msh(p_msh)
    assert mesh.physical_tag("shared", dim=2) == 10
    assert mesh.physical_tag("shared", dim=1) == 20
    assert mesh.physical_groups["shared"] == (2, 10)
    assert mesh.physical_tag("10", dim=2) == 10
    assert mesh.physical_tag("20", dim=1) == 20
    with pytest.raises(MeshError, match="dimension"):
        mesh.physical_tag("10", dim=1)
    with pytest.raises(MeshError, match="Unknown Physical Group"):
        mesh.physical_tag("999", dim=1)


def test_degenerate_2d_facet_and_collapsed_cell_rejection():
    """Zero-length 2D facets raise MeshError and collapsed cells return ok=False on centroid hit."""
    from types import SimpleNamespace

    from wavesimfem._unstructured.elements_2d import (
        _boundary_quad_2d,
        _facet_measure_2d,
        _facet_measure_and_normal_2d,
        _invert_point_in_cell,
    )
    from wavesimfem.errors import MeshError

    bquad = _boundary_quad_2d(SimpleNamespace(degree=1))  # type: ignore[arg-type]
    zero_edge = np.array([[[0.0, 0.0], [0.0, 0.0]]], dtype=np.float64)
    with pytest.raises(MeshError, match="Degenerate 1D"):
        _facet_measure_2d(bquad, zero_edge)
    with pytest.raises(MeshError, match="Degenerate 1D"):
        _facet_measure_and_normal_2d(bquad, zero_edge, np.array([[0.0, -1.0]]))

    collapsed = np.tile(np.array([1.0, 2.0]), (4, 1))
    ok, _, _, _, dnx, dny = _invert_point_in_cell("quad4", collapsed, np.array([1.0, 2.0]))
    assert ok is False
    assert np.isfinite(dnx).all() and np.isfinite(dny).all()
