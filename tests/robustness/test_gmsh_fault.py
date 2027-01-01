"""Fault Mode 2: Gmsh exception mid-meshing must leave no dangling session or broken state.

Contract:
  1. When a Gmsh OCC/Geo/mesh/plugin call raises ``RuntimeError`` mid-meshing, the
     exception must propagate cleanly.
  2. If Gmsh was NOT initialized before the call, it must be finalized cleanly
     (``not gmsh.isInitialized()``) with no leaked session.
  3. If the caller ALREADY owned an initialized Gmsh session and active model, the
     session must remain initialized, the temporary WaveSimFEM model must be removed,
     caller options and active model (with its entities) must be restored intact.
  4. A subsequent normal Gmsh mesh build must succeed cleanly and produce a valid mesh.
"""

from __future__ import annotations

from pathlib import Path

import pytest

gmsh = pytest.importorskip("gmsh")

from wavesimfem.geometry_spec import CrackSpec  # noqa: E402
from wavesimfem.meshing import (  # noqa: E402
    build_cylinder_in_fluid_mesh,
    build_plate_with_defect_mesh,
)
from wavesimfem.solvers import build_problem  # noqa: E402


def _ensure_gmsh_clean() -> None:
    if gmsh.isInitialized():
        gmsh.finalize()


@pytest.mark.ci
@pytest.mark.parametrize(
    "hook_path",
    [
        ("model.mesh", "generate"),
        ("model.occ", "synchronize"),
        ("model.mesh", "setOrder"),
    ],
)
def test_gmsh_mid_meshing_exception_cleans_up_fresh_session(
    monkeypatch: pytest.MonkeyPatch, hook_path: tuple[str, str]
) -> None:
    """Injected RuntimeError mid-meshing finalizes Gmsh and leaves subsequent builds working."""
    _ensure_gmsh_clean()
    assert not gmsh.isInitialized()

    target_obj: object = gmsh
    for part in hook_path[0].split("."):
        target_obj = getattr(target_obj, part)

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError(f"injected gmsh failure in {hook_path[0]}.{hook_path[1]}")

    monkeypatch.setattr(target_obj, hook_path[1], _boom)
    with pytest.raises(RuntimeError, match="injected gmsh failure"):
        build_plate_with_defect_mesh(
            length=0.02,
            thickness=0.004,
            h_mesh=0.002,
            element_type="triangle",
            degree=2,
        )

    assert not gmsh.isInitialized(), "Gmsh session leaked after mid-meshing RuntimeError"

    # Undo fault injection and verify a subsequent normal mesh build succeeds cleanly
    monkeypatch.undo()
    mesh = build_plate_with_defect_mesh(
        length=0.02,
        thickness=0.004,
        h_mesh=0.002,
        element_type="triangle",
        degree=2,
    )
    assert not gmsh.isInitialized()
    assert mesh.n_cells > 0
    assert mesh.quality.min_jacobian > 0.0


@pytest.mark.ci
def test_gmsh_exception_in_geo_cylinder_and_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Injected RuntimeError during geo-kernel cylinder meshing leaves no leaked session."""
    _ensure_gmsh_clean()
    monkeypatch.setattr(
        gmsh.model.geo,
        "synchronize",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("injected geo failure")),
    )
    with pytest.raises(RuntimeError, match="injected geo failure"):
        build_cylinder_in_fluid_mesh(
            radius_cylinder=5e-3,
            radius_outer=20e-3,
            h_cylinder=3e-3,
            h_fluid=5e-3,
            h_outer=6e-3,
            element_type="quad",
            degree=1,
        )
    assert not gmsh.isInitialized()

    monkeypatch.undo()
    mesh = build_cylinder_in_fluid_mesh(
        radius_cylinder=5e-3,
        radius_outer=20e-3,
        h_cylinder=3e-3,
        h_fluid=5e-3,
        h_outer=6e-3,
        element_type="quad",
        degree=1,
    )
    assert not gmsh.isInitialized()
    assert mesh.n_cells > 0
    assert mesh.quality.min_jacobian > 0.0


@pytest.mark.ci
def test_gmsh_exception_in_crack_plugin_and_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Injected RuntimeError during Plugin(Crack) execution leaves no leaked session."""
    _ensure_gmsh_clean()
    crack = CrackSpec(name="slit", endpoints=((0.008, 0.002), (0.012, 0.002)))

    def _boom_plugin(name: str) -> None:
        raise RuntimeError(f"injected plugin failure ({name})")

    monkeypatch.setattr(gmsh.plugin, "run", _boom_plugin)
    with pytest.raises(RuntimeError, match="injected plugin failure"):
        build_plate_with_defect_mesh(
            length=0.02,
            thickness=0.004,
            h_mesh=0.002,
            cracks=(crack,),
            element_type="triangle",
            degree=1,
        )
    assert not gmsh.isInitialized()

    monkeypatch.undo()
    mesh = build_plate_with_defect_mesh(
        length=0.02,
        thickness=0.004,
        h_mesh=0.002,
        cracks=(crack,),
        element_type="triangle",
        degree=1,
    )
    assert not gmsh.isInitialized()
    assert mesh.n_cells > 0


@pytest.mark.ci
@pytest.mark.parametrize("caller_model_name", ["caller_owned_model", "plate_with_defect"])
def test_gmsh_mid_meshing_exception_restores_caller_owned_session(
    monkeypatch: pytest.MonkeyPatch, caller_model_name: str
) -> None:
    """When the caller already initialized Gmsh, mid-meshing errors restore caller model & options."""
    _ensure_gmsh_clean()
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Verbosity", 3)
        gmsh.model.add(caller_model_name)
        gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, 0.05, 0.01)
        gmsh.model.occ.synchronize()
        expected_entities = gmsh.model.getEntities(2)
        models_before = list(gmsh.model.list())

        def _boom(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("injected nested gmsh error")

        monkeypatch.setattr(gmsh.model.mesh, "generate", _boom)
        with pytest.raises(RuntimeError, match="injected nested gmsh error"):
            build_plate_with_defect_mesh(
                length=0.02,
                thickness=0.004,
                h_mesh=0.002,
                element_type="triangle",
                degree=1,
            )

        assert gmsh.isInitialized(), "Caller-owned Gmsh session must stay initialized"
        assert gmsh.model.getCurrent() == caller_model_name
        assert list(gmsh.model.list()) == models_before
        assert gmsh.model.getEntities(2) == expected_entities
        assert gmsh.option.getNumber("General.Verbosity") == pytest.approx(3.0)

        # Subsequent normal build inside the same caller-owned session also succeeds
        monkeypatch.undo()
        mesh = build_plate_with_defect_mesh(
            length=0.02,
            thickness=0.004,
            h_mesh=0.002,
            element_type="triangle",
            degree=1,
        )
        assert mesh.n_cells > 0
        assert gmsh.model.getCurrent() == caller_model_name
        assert gmsh.model.getEntities(2) == expected_entities
    finally:
        _ensure_gmsh_clean()


def test_build_problem_gmsh_fault_and_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """High-level ``build_problem`` propagates mid-meshing Gmsh errors and recovers cleanly."""
    _ensure_gmsh_clean()
    cfg = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1e-6},
        "geometry": {"dimension": 2},
        "structure": {
            "mode": "custom_mesh",
            "regions": [
                {
                    "name": "plate",
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70e9,
                    "nu": 0.33,
                }
            ],
            "parametric": {
                "geometry": "plate_with_defect",
                "length": 0.02,
                "thickness": 0.004,
                "h_mesh": 0.002,
            },
        },
        "mesh": {
            "source": "parametric_defect",
            "element_type": "triangle",
            "degree": 1,
            "lumping": "row_sum",
        },
        "excitation": {
            "source_kind": "traction",
            "f_center": 5e5,
            "traction_max": 1e6,
            "source_physical_group": "top",
            "source_center": [0.005, 0.004],
            "excitation_width": 2e-3,
        },
        "sensors": {"observable": "displacement", "points": [[0.01, 0.002]]},
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False},
    }

    monkeypatch.setattr(
        gmsh.model.mesh,
        "generate",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("injected build_problem gmsh error")),
    )
    with pytest.raises(RuntimeError, match="injected build_problem gmsh error"):
        build_problem(cfg)
    assert not gmsh.isInitialized()

    monkeypatch.undo()
    model = build_problem(cfg)
    assert not gmsh.isInitialized()
    assert model.n_solid_dofs > 0


@pytest.mark.ci
def test_3d_notch_clamps_z_extent_accurately_and_rejects_disjoint() -> None:
    """3D notch extending past z=0 clips width to [0, z_c + w_z/2], and disjoint z raises MeshError."""
    import numpy as np

    from wavesimfem.errors import MeshError
    from wavesimfem.meshing import build_plate_with_defect_3d_mesh

    _ensure_gmsh_clean()
    # Notch centered at z=0.002 with z_width=0.010 on W=0.020 spans z in [0.0, 0.007], NOT [0.0, 0.010]
    mesh = build_plate_with_defect_3d_mesh(
        length=0.02,
        thickness=0.006,
        width=0.02,
        h_mesh=0.004,
        defect={
            "type": "notch",
            "x_center": 0.01,
            "width": 0.004,
            "depth": 0.003,
            "side": "top",
            "z_center": 0.002,
            "z_width": 0.010,
        },
        element_type="tet",
        degree=1,
    )
    assert not gmsh.isInitialized()
    # A point on the top surface inside x in [0.008, 0.012] at z=0.0085 must remain intact (not cut out)
    top_nodes = mesh.nodes[mesh.nodes[:, 1] > 0.0059]
    in_intact_strip = (
        (top_nodes[:, 0] > 0.0085)
        & (top_nodes[:, 0] < 0.0115)
        & (top_nodes[:, 2] > 0.0075)
        & (top_nodes[:, 2] < 0.0105)
    )
    assert np.any(in_intact_strip), "3D notch over-cut beyond z_c + z_width/2 after z=0 clamp"

    with pytest.raises(MeshError, match="does not intersect"):
        build_plate_with_defect_3d_mesh(
            length=0.02,
            thickness=0.006,
            width=0.02,
            h_mesh=0.004,
            defect={
                "type": "notch",
                "x_center": 0.01,
                "width": 0.004,
                "depth": 0.003,
                "side": "top",
                "z_center": 0.030,
                "z_width": 0.004,
            },
            element_type="tet",
            degree=1,
        )
    assert not gmsh.isInitialized()


@pytest.mark.ci
def test_3d_crack_zero_normal_and_none_h_defect_guarded() -> None:
    """Zero crack normal raises MeshError cleanly, and h_defect=None falls back to spec default."""
    import numpy as np

    from wavesimfem.errors import MeshError
    from wavesimfem.geometry_spec import (
        IrregularGeometrySpec,
        PhysicalRegionSpec,
        SensorLayoutSpec,
        SpongeSpec,
    )
    from wavesimfem.meshing import build_mesh_from_spec, build_plate_with_defect_3d_mesh

    _ensure_gmsh_clean()
    bad_crack = CrackSpec(
        name="bad_normal",
        center=(0.01, 0.003, 0.01),
        radius=0.002,
        normal=(0.0, 0.0, 0.0),
    )
    with pytest.raises(MeshError, match="non-zero"):
        build_plate_with_defect_3d_mesh(
            length=0.02,
            thickness=0.006,
            width=0.02,
            h_mesh=0.004,
            cracks=(bad_crack,),
            element_type="tet",
            degree=1,
        )
    assert not gmsh.isInitialized()

    spec = IrregularGeometrySpec(
        mesh_source="parametric_defect",
        mesh_file=None,
        element_type="triangle",
        degree=1,
        lumping="row_sum",
        cad_units="M",
        unit_scale=1.0,
        mesh_size=0.004,
        defect_mesh_size=None,
        save_mesh=False,
        regions=(PhysicalRegionSpec(name="plate", material={"is_acoustic": False}),),
        solid_boundaries=(),
        fluid_boundaries=(),
        cracks=(),
        sponge=SpongeSpec(kind="none"),
        sensors=SensorLayoutSpec(coords=np.zeros((0, 2), dtype=np.float64)),
        parametric={
            "geometry": "plate_with_defect",
            "length": 0.02,
            "thickness": 0.004,
            "h_mesh": 0.004,
            "h_defect": None,
        },
        dim=2,
    )
    mesh = build_mesh_from_spec(spec)
    assert not gmsh.isInitialized()
    assert mesh.n_cells > 0


@pytest.mark.ci
def test_atomic_write_mesh_and_builder_validation_regressions(tmp_path: Path) -> None:
    """Atomic _write_mesh preserves prior file on write failure; dim/defect/None guards raise MeshError."""
    import numpy as np

    from wavesimfem._meshing.session import _write_mesh
    from wavesimfem.errors import MeshError
    from wavesimfem.geometry_spec import (
        IrregularGeometrySpec,
        PhysicalRegionSpec,
        SensorLayoutSpec,
        SpongeSpec,
    )
    from wavesimfem.meshing import (
        build_cad_mesh,
        build_mesh_from_spec,
        build_plate_with_defect_3d_mesh,
        build_plate_with_defect_mesh,
        load_msh,
    )

    _ensure_gmsh_clean()

    # 1. Atomic _write_mesh: failed gmsh.write leaves existing target intact and removes temp file
    target = tmp_path / "existing.msh"
    target.write_text("original-mesh-content", encoding="utf-8")

    class _FailingGmsh:
        def write(self, out_path: str) -> None:
            Path(out_path).write_text("partial-corrupt", encoding="utf-8")
            raise RuntimeError("disk full")

    with pytest.raises(RuntimeError, match="disk full"):
        _write_mesh(_FailingGmsh(), target)
    assert target.read_text(encoding="utf-8") == "original-mesh-content"
    assert list(tmp_path.iterdir()) == [target]

    # Successful _write_mesh replaces target atomically and preserves suffix for Gmsh format detection
    seen_suffixes: list[str] = []

    class _OkGmsh:
        def write(self, out_path: str) -> None:
            seen_suffixes.append(Path(out_path).suffix)
            Path(out_path).write_text("fresh-msh-data", encoding="utf-8")

    _write_mesh(_OkGmsh(), target)
    assert seen_suffixes == [".msh"]
    assert target.read_text(encoding="utf-8") == "fresh-msh-data"
    assert list(tmp_path.iterdir()) == [target]

    # 2. load_msh / build_cad_mesh reject invalid/bool dim cleanly
    dummy_msh = tmp_path / "dummy.msh"
    dummy_msh.write_text("", encoding="utf-8")
    for bad_dim in (1, 4, True, "3"):
        with pytest.raises(MeshError, match="dim must be"):
            load_msh(dummy_msh, dim=bad_dim)  # type: ignore[arg-type]
        with pytest.raises(MeshError, match="dim must be"):
            build_cad_mesh(dummy_msh, dim=bad_dim)  # type: ignore[arg-type]

    # 3. Direct builder calls reject negative/zero/bool defect & mesh sizes
    with pytest.raises(MeshError, match="finite and positive"):
        build_plate_with_defect_mesh(
            length=0.02,
            thickness=0.004,
            h_mesh=True,
            element_type="triangle",
            degree=1,  # type: ignore[arg-type]
        )
    with pytest.raises(MeshError, match="finite and positive"):
        build_plate_with_defect_mesh(
            length=0.02,
            thickness=0.004,
            h_mesh=0.004,
            defect={"type": "notch", "x_center": 0.01, "width": -0.002, "depth": 0.001},
            element_type="triangle",
            degree=1,
        )
    with pytest.raises(MeshError, match="radius"):
        build_plate_with_defect_mesh(
            length=0.02,
            thickness=0.004,
            h_mesh=0.004,
            defect={"type": "hole", "x_center": 0.01},
            element_type="triangle",
            degree=1,
        )
    with pytest.raises(MeshError, match="finite and positive"):
        build_plate_with_defect_3d_mesh(
            length=0.02,
            thickness=0.004,
            width=0.01,
            h_mesh=0.004,
            defect={"type": "hole", "x_center": 0.01, "radius": 0.0},
            element_type="tet",
            degree=1,
        )
    assert not gmsh.isInitialized()

    # 4. build_mesh_from_spec handles omitted/None geometry, None sizing, and radius=None fallback to rx
    spec = IrregularGeometrySpec(
        mesh_source="parametric_defect",
        mesh_file=None,
        element_type="triangle",
        degree=1,
        lumping="row_sum",
        cad_units="M",
        unit_scale=1.0,
        mesh_size=0.004,
        defect_mesh_size=None,
        save_mesh=False,
        regions=(PhysicalRegionSpec(name="plate", material={"is_acoustic": False}),),
        solid_boundaries=(),
        fluid_boundaries=(),
        cracks=(),
        sponge=SpongeSpec(kind="none"),
        sensors=SensorLayoutSpec(coords=np.zeros((0, 2), dtype=np.float64)),
        parametric={
            "geometry": None,
            "length": 0.02,
            "thickness": 0.006,
            "h_mesh": None,
            "h_defect": None,
            "defect": {"type": "hole", "x_center": 0.01, "radius": None, "rx": 0.001, "ry": None},
        },
        dim=2,
    )
    mesh2 = build_mesh_from_spec(spec)
    assert not gmsh.isInitialized()
    assert mesh2.n_cells > 0
