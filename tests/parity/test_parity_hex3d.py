"""Unstructured / curved 3D hexahedral cross-engine parity tests (UHex CPU/CUDA, UCSR CPU/CUDA, Implicit)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pytest
from tests.parity._matrix import (
    UNSTRUCTURED_HEX_CASES,
    HexParityCase,
    build_box_hex_mesh,
)
from tests.parity._runner import (
    HAS_GMSH,
    HAS_GPU,
    assert_implicit_crosscheck,
    assert_result_parity,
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
)
from wavesimfem.geometry_spec import parse_irregular_spec
from wavesimfem.materials import structure_from_config
from wavesimfem.matrix_free import (
    build_unstructured_hex_model_3d,
    solve_unstructured_hex_3d,
)
from wavesimfem.meshing import (
    UnstructuredMesh,
    build_irregular_cavity_3d_mesh,
    build_sphere_in_fluid_mesh,
)
from wavesimfem.solvers import solve_explicit_csr, solve_implicit
from wavesimfem.unstructured_ops_3d import build_unstructured_model_3d

IMPLICIT_CROSSCHECK_RTOL = 0.08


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
            radius_sphere=2.0e-3,
            radius_outer=6.0e-3,
            h_sphere=2.5e-3,
            h_fluid=3.2e-3,
            element_type="hex",
            degree=degree,
        )
    raise ValueError(f"Unknown mesh_kind {mesh_kind!r}")


def _solid_mat_dict(
    name: str, tag: int, *, anisotropic: bool, visco: bool, stiff: bool = False
) -> dict[str, Any]:
    if anisotropic:
        c0 = isotropic_voigt_3d(180.0e9 if stiff else 70.0e9, 0.30)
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
        c6 = isotropic_voigt_3d(180.0e9 if stiff else 70.0e9, 0.30)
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
        "E": 200.0e9 if stiff else 70.0e9,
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
) -> dict[str, Any]:
    mk = case.mesh_kind
    visco = case.integrator == "rkl2_split"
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
                "radial": {"center": [0.0, 0.0, 0.0], "r_in": 4.0e-3, "r_out": 6.0e-3},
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
    f_center = 1.0e6 * max(1, case.degree)
    exc: dict[str, Any] = {
        "source_type": "tone_burst",
        "n_cycles": 2,
        "f_center": f_center,
        "source_kind": case.source_kind,
        "spatial_profile": case.spatial_profile,
        "excitation_width": 1.8e-3 if is_sphere else 1.4e-3,
    }
    if case.spatial_profile == "piston":
        exc["piston_radius"] = 1.4e-3 if is_sphere else 1.1e-3

    if case.source_kind in ("traction", "body_force"):
        exc["traction_max"] = 1.0e5
        exc["source_fx"] = 0.4
        exc["source_fy"] = -0.85
        exc["source_fz"] = 0.0 if case.bc_set == "roller" else 0.3
    else:
        exc["source_amplitude"] = 1.0e4

    if case.source_kind in ("traction", "acoustic_pressure", "acoustic_normal_acceleration"):
        exc["source_boundary"] = case.face
        if case.source_region is not None:
            exc["source_region"] = case.source_region
        if is_sphere:
            exc["source_center"] = [-6.0e-3, 0.0, 0.0]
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
                [0.0, 0.0, 0.0] if case.source_kind == "body_force" else [-3.5e-3, 0.0, 0.0]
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
        # Place one point near the r=2.0 mm fluid-solid interface so cross-phase arrivals and
        # uniform-source pressure gradients are strongly resolved in 8-12 steps (incl. FP32).
        spts = (
            [[-1.8e-3, 0.0, 0.0], [0.6e-3, 0.3e-3, -0.2e-3]]
            if not want_fluid_obs
            else [[-2.05e-3, 0.0, 0.0], [3.5e-3, 0.0, 0.0]]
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

    if (
        case.mesh_kind == "gmsh_sphere"
        and case.source_kind == "acoustic_volume"
        and case.spatial_profile == "uniform"
        and case.observable == "particle_velocity"
    ):
        # Allow the curved fluid-solid interface to build a non-cancelling pressure gradient
        n_steps = 40
    elif case.degree >= 4:
        n_steps = 5
    elif case.mesh_kind == "gmsh_sphere" and case.degree <= 2:
        n_steps = 12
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

    return mesh, m_uhex, m_ucsr, dt, dur, sr


@pytest.mark.parametrize(
    "case",
    [make_pytest_param(c, scope="hex_cpu") for c in UNSTRUCTURED_HEX_CASES],
)
def test_parity_hex3d_cpu(case: HexParityCase) -> None:
    """Curved/warped 3D hex CPU verification: UHex3D + UCSR (Q1-Q2) + Implicit cross-check."""
    mesh, m_uhex, m_ucsr, dt, dur, _ = _prepare_hex(case)

    r_uhex = solve_unstructured_hex_3d(m_uhex, device="cpu", quiet=True)
    # Verify non-trivial finite response on UHex3D
    h_uhex = [np.asarray(r_uhex.histories[k], dtype=np.float64) for k in sorted(r_uhex.histories)]
    assert all(np.isfinite(a).all() for a in h_uhex)
    peak_uhex = max(float(np.max(np.abs(a))) for a in h_uhex)
    assert peak_uhex > 0.0, f"[{case.case_id}] UHex3D produced zero signal"

    if m_ucsr is not None:
        r_ucsr = solve_explicit_csr(m_ucsr, device="cpu", quiet=True)
        h_ucsr = [
            np.asarray(r_ucsr.histories[k], dtype=np.float64) for k in sorted(r_ucsr.histories)
        ]
        assert len(h_uhex) == len(h_ucsr)
        for a, b in zip(h_uhex, h_ucsr, strict=True):
            assert a.shape == b.shape
            assert np.isfinite(b).all()
        peak_ucsr = max(float(np.max(np.abs(a))) for a in h_ucsr)
        assert peak_ucsr > 0.0, f"[{case.case_id}] UCSR produced zero signal"

        # Implicit cross-check against UCSR at small dt on the identical lumped-mass operator
        # (isolates temporal Newmark accuracy from coarse-mesh consistent-vs-lumped mass shift)
        if case.check_implicit and case.precision == "double" and case.integrator == "rk4":
            import copy

            import scipy.sparse as sp_s
            from tests.parity._runner import implicit_substep_dt

            from wavesimfem.unstructured_ops_3d import assemble_unstructured_operators_3d

            dt_imp = implicit_substep_dt(dt, float(m_ucsr.cfg["f_center"]), max_sub=6)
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
            r_imp = solve_implicit(m_imp, ops=ops_lump, device="cpu", quiet=True)
            assert_implicit_crosscheck(
                r_ucsr,
                r_imp,
                rtol=0.06,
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
    _, m_uhex, m_ucsr, _, _, _ = _prepare_hex(case)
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
