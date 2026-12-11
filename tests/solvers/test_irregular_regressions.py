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
    with pytest.raises(ValueError, match="no facets adjacent"):
        build_unstructured_model(cfg, summary, spec, model.mesh)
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
