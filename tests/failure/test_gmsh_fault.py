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
