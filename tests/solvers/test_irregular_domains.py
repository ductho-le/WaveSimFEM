"""Standalone irregular-domain 2D FEM verification tests.

Covers:
  1. Exact machine-precision parity on flat coupled Q2 meshes vs StructuredWaveModel.
  2. All 4 element types (quad4, quad9, tri3, tri6) and pre-elimination mass lumping
     (GLL, row-sum, HRZ) with total mass conservation and P2 row-sum rejection.
  3. Curved interface divergence theorem, exact curved area, Proposition 1 dense
     eigensolve verification (Gershgorin & Lanczos), and lossless curved cavity
     Newmark energy conservation + RK4 energy decay.
  4. Exact analytical Faran (1951) + Graf cylindrical monopole verification:
     optical-theorem unitarity, rigid Morse-Ingard limit, unscaled curved quad9
     waveform agreement, explicit vs implicit Newmark agreement, and VTU export.
  5. CAD (.brep) import, .msh reload, --inspect-mesh, notch & Plugin(Crack) slit
     meshes, solid Dirichlet BCs, body_force excitation, and baseline subtraction.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as sla

from wavesimfem.cli import main as cli_main
from wavesimfem.config import parse_and_resolve_config
from wavesimfem.geometry_spec import (
    BoundarySpec,
    CrackSpec,
    IrregularGeometrySpec,
    PhysicalRegionSpec,
    SensorLayoutSpec,
    SpongeSpec,
)
from wavesimfem.implicit import ImplicitNewmarkStepper
from wavesimfem.materials import structure_from_config
from wavesimfem.matrix_free.model import build_matrix_free_model
from wavesimfem.meshing import (
    MeshQualityReport,
    UnstructuredMesh,
    build_cad_mesh,
    build_cylinder_in_fluid_mesh,
    build_irregular_cavity_mesh,
    build_plate_with_defect_mesh,
    inspect_mesh,
    load_msh,
)
from wavesimfem.numerics import RK4_STABILITY_RADIUS, rk4_amplification
from wavesimfem.scattering import (
    faran_cylinder_modal_coefficients,
    faran_form_function,
    faran_transient_monopole_pressure,
    polar_directivity,
    rigid_cylinder_modal_coefficients,
    subtract_baseline,
)
from wavesimfem.solvers import build_problem, run_simulation, solve_explicit_csr, solve_implicit
from wavesimfem.sparse_ops import (
    assemble_sparse_operators,
    coupled_bounds_from_sparse,
    coupled_lanczos_bounds_from_sparse,
    node_coordinates,
)
from wavesimfem.unstructured_ops import assemble_unstructured_operators, build_unstructured_model
from wavesimfem.vtk_export import read_vtu_file

gmsh = pytest.importorskip("gmsh")

REPO_ROOT = Path(__file__).resolve().parents[2]
FARAN_CONFIG = REPO_ROOT / "configs" / "10_cylinder_faran_scattering.yaml"


def _al_water_regions() -> tuple[dict, dict]:
    cfg = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 2e-6},
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "al",
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70e9,
                        "nu": 0.33,
                    },
                    {"name": "water", "material_model": "fluid", "rho": 1000.0, "c": 1500.0},
                ],
                "parametric": {"geometry": "irregular_cavity"},
            },
            "mesh": {"source": "parametric_defect", "element_type": "quad", "degree": 2},
            "excitation": {
                "f_center": 250e3,
                "source_kind": "acoustic_volume",
                "source_amplitude": 1.0,
            },
        }
    )
    summary = structure_from_config(cfg)
    return summary["all_regions"][0], summary["all_regions"][1]


def test_flat_coupled_q2_exact_parity_with_structured():
    """Unstructured quad9 operators match structured Kronecker operators to machine precision."""
    cfg = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 2e-6},
            "geometry": {"sensing_length": 4e-3, "absorb_length": 2e-3},
            "structure": {
                "mode": "N_layers",
                "layers": [
                    {"name": "al", "thickness": 1e-3, "rho": 2700.0, "E": 70e9, "nu": 0.33},
                    {
                        "name": "water",
                        "thickness": 2e-3,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1500.0,
                    },
                ],
            },
            "excitation": {
                "f_center": 1e6,
                "source_kind": "traction",
                "source_boundary": "bottom",
                "source_x": 3e-3,
                "excitation_width": 1e-3,
            },
            "mesh": {"nx": 8, "ny_per_region": [2, 3], "degree": 2},
            "sensors": {
                "n_sensors": 3,
                "sensor_offset": 0.5e-3,
                "sensor_pitch": 0.5e-3,
                "sensor_y": 2.0e-3,
                "observable": "pressure",
                "region": "water",
            },
            "acoustic_boundaries": {
                "top": "radiation",
                "bottom": "rigid",
                "left": "rigid",
                "right": "rigid",
            },
        }
    )
    summary = structure_from_config(cfg)
    sm = build_matrix_free_model(cfg, summary)
    ops_ref = assemble_sparse_operators(sm)

    xc, ys, yf = node_coordinates(sm)
    y_all = np.concatenate([ys, yf[1:]])
    Nx, Ny = len(xc), len(y_all)
    XX, YY = np.meshgrid(xc, y_all, indexing="xy")
    nodes = np.column_stack([XX.ravel(), YY.ravel()])

    def nid(ix: int, iy: int) -> int:
        return iy * Nx + ix

    cells, ctags = [], []
    for ey in range(5):
        tag = 1 if ey < 2 else 2
        for ex in range(8):
            i0, i1, i2 = 2 * ex, 2 * ex + 1, 2 * ex + 2
            j0, j1, j2 = 2 * ey, 2 * ey + 1, 2 * ey + 2
            cells.append(
                [
                    nid(i0, j0),
                    nid(i2, j0),
                    nid(i2, j2),
                    nid(i0, j2),
                    nid(i1, j0),
                    nid(i2, j1),
                    nid(i1, j2),
                    nid(i0, j1),
                    nid(i1, j1),
                ]
            )
            ctags.append(tag)

    facets, ftags = [], []
    for ex in range(8):
        i0, i1, i2 = 2 * ex, 2 * ex + 1, 2 * ex + 2
        facets.append([nid(i0, 0), nid(i2, 0), nid(i1, 0)])
        ftags.append(10)
        facets.append([nid(i0, Ny - 1), nid(i2, Ny - 1), nid(i1, Ny - 1)])
        ftags.append(11)

    pg = {"al": (2, 1), "water": (2, 2), "bottom": (1, 10), "top": (1, 11)}
    umesh = UnstructuredMesh(
        nodes=nodes,
        cell_type="quad9",
        degree=2,
        cells=np.asarray(cells, dtype=np.int64),
        cell_tags=np.asarray(ctags, dtype=np.int32),
        facets=np.asarray(facets, dtype=np.int64),
        facet_tags=np.asarray(ftags, dtype=np.int32),
        physical_groups=pg,
        quality=MeshQualityReport(
            "quad9",
            2,
            len(nodes),
            len(cells),
            len(facets),
            1e-4,
            1e-3,
            1e-8,
            (0, 8e-3, 0, 3e-3),
            pg,
        ),
    )
    spec = IrregularGeometrySpec(
        mesh_source="msh",
        mesh_file="inmem",
        element_type="quad",
        degree=2,
        lumping="gll",
        cad_units="M",
        unit_scale=1.0,
        mesh_size=None,
        defect_mesh_size=None,
        save_mesh=False,
        regions=tuple(PhysicalRegionSpec(r["name"], r) for r in summary["all_regions"]),
        solid_boundaries=(),
        fluid_boundaries=(BoundarySpec("top", "radiation", "fluid"),),
        cracks=(),
        sponge=SpongeSpec(
            "box", box_inner=(2e-3, 6e-3, 0.0, 3e-3), box_widths=(2e-3, 2e-3, 0.0, 0.0)
        ),
        sensors=SensorLayoutSpec(
            coords=np.column_stack([sm.sensor_x, np.full_like(sm.sensor_x, sm.sensor_y)]),
            observable="pressure",
            region="water",
        ),
    )
    um = build_unstructured_model(
        {**cfg, "source_center": [3e-3, 0.0], "source_physical_group": "bottom"},
        summary,
        spec,
        umesh,
    )
    ops_u = assemble_unstructured_operators(um)

    for attr in ("M_s", "K_s", "D_s", "M_p", "K_p", "D_p", "C"):
        A = getattr(ops_ref, attr).toarray()
        B = getattr(ops_u, attr).toarray()
        assert np.linalg.norm(A - B) / np.linalg.norm(A) < 1e-13, f"Mismatch in {attr}"
    for attr in ("M_s_lump", "M_p_lump", "F_s_vec"):
        a = getattr(ops_ref, attr)
        b = getattr(ops_u, attr)
        assert np.linalg.norm(a - b) / np.linalg.norm(a) < 1e-13, f"Mismatch in {attr}"
    assert ops_ref.S_pres is not None and ops_u.S_pres is not None
    assert np.linalg.norm(ops_ref.S_pres.toarray() - ops_u.S_pres.toarray()) < 1e-14

    b_ref = coupled_bounds_from_sparse(ops_ref)
    b_u = coupled_bounds_from_sparse(ops_u)
    assert abs(b_ref["dt_limit"] - b_u["dt_limit"]) / b_ref["dt_limit"] < 1e-13


@pytest.mark.parametrize(
    ("element_type", "degree", "expected_cell"),
    [
        ("quad", 1, "quad4"),
        ("quad", 2, "quad9"),
        ("triangle", 1, "tri3"),
        ("triangle", 2, "tri6"),
    ],
)
def test_all_element_families_positive_lumping_and_mass_conservation(
    element_type, degree, expected_cell
):
    """GLL (quads), row-sum (tri3), and HRZ (tri6) yield strictly positive, mass-conserving diagonals."""
    al, wat = _al_water_regions()
    mesh = build_cylinder_in_fluid_mesh(
        radius_cylinder=5e-3,
        radius_outer=14e-3,
        h_cylinder=2.2e-3,
        h_fluid=3.0e-3,
        element_type=element_type,
        degree=degree,
    )
    assert mesh.cell_type == expected_cell
    spec = IrregularGeometrySpec(
        mesh_source="parametric_defect",
        mesh_file=None,
        element_type=element_type,
        degree=degree,
        lumping="auto",
        cad_units="M",
        unit_scale=1.0,
        mesh_size=None,
        defect_mesh_size=None,
        save_mesh=False,
        regions=(
            PhysicalRegionSpec("cylinder", {**al, "name": "cylinder"}),
            PhysicalRegionSpec("fluid", {**wat, "name": "fluid"}),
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
        cfg, {"structure_mode": "custom_mesh", "all_regions": [al, wat]}, spec, mesh
    )
    ops = assemble_unstructured_operators(model)

    assert np.all(ops.M_s_lump > 0.0)
    assert np.all(ops.M_p_lump > 0.0)
    # Total lumped mass equals exact total consistent mass
    assert float(np.sum(ops.M_s_lump)) == pytest.approx(float(ops.M_s.sum()), rel=1e-12)
    assert float(np.sum(ops.M_p_lump)) == pytest.approx(float(ops.M_p.sum()), rel=1e-12)
    # Closed-loop curved divergence theorem: C @ 1_p has zero net solid force
    f_net = ops.C @ np.ones(ops.n_fluid_dofs)
    assert abs(float(np.sum(f_net[0::2]))) < 1e-14
    assert abs(float(np.sum(f_net[1::2]))) < 1e-14
    # For curved quad9, area matches pi * a^2 to < 1e-4 even on a coarse 2.2 mm mesh!
    if expected_cell == "quad9":
        area_s = float(np.sum(ops.M_s_lump)) / (2.0 * al["rho"])
        assert abs(area_s - math.pi * (5e-3) ** 2) / (math.pi * (5e-3) ** 2) < 1e-4


def test_p2_triangle_row_sum_lumping_is_rejected():
    """Explicitly requesting invalid row-sum lumping on P2 triangles raises ValueError."""
    with pytest.raises(ValueError, match="Row-sum mass lumping is invalid on P2 triangles"):
        parse_and_resolve_config(
            custom_cfg={
                "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-6},
                "structure": {
                    "mode": "custom_mesh",
                    "regions": [
                        {
                            "name": "solid",
                            "material_model": "isotropic",
                            "rho": 2700.0,
                            "E": 70e9,
                            "nu": 0.33,
                        }
                    ],
                    "parametric": {
                        "geometry": "plate_with_defect",
                        "length": 10e-3,
                        "thickness": 2e-3,
                    },
                },
                "mesh": {
                    "source": "parametric_defect",
                    "element_type": "triangle",
                    "degree": 2,
                    "lumping": "row_sum",
                },
                "excitation": {"f_center": 250e3, "source_kind": "traction"},
            }
        )


def test_proposition1_spectral_bound_and_energy_conservation_on_curved_cavity():
    """Verify Proposition 1 (Gershgorin + Lanczos) vs dense eigensolve on a curved sinusoidal cavity."""
    al, wat = _al_water_regions()
    mesh = build_irregular_cavity_mesh(
        width=1.0, height=1.0, interface_amplitude=0.1, h_mesh=0.32, element_type="quad", degree=2
    )
    spec = IrregularGeometrySpec(
        mesh_source="parametric_defect",
        mesh_file=None,
        element_type="quad",
        degree=2,
        lumping="gll",
        cad_units="M",
        unit_scale=1.0,
        mesh_size=None,
        defect_mesh_size=None,
        save_mesh=False,
        regions=(
            PhysicalRegionSpec("solid", {**al, "name": "solid"}),
            PhysicalRegionSpec("fluid", {**wat, "name": "fluid"}),
        ),
        solid_boundaries=(BoundarySpec("bottom", "fixed", "solid"),),
        fluid_boundaries=(BoundarySpec("top", "pressure_release", "fluid"),),
        cracks=(),
        sponge=SpongeSpec("none"),
        sensors=SensorLayoutSpec(
            coords=np.array([[0.5, 0.75]]), observable="pressure", region="fluid"
        ),
    )
    cfg = {
        "f_center": 500.0,
        "duration": 2e-3,
        "absorb_alpha": 0.0,
        "absorb_beta": 0.0,
        "source_kind": "acoustic_volume",
        "source_type": "ricker",
        "source_amplitude": 1.0,
        "source_center": [0.5, 0.75],
        "excitation_width": 0.2,
        "source_region": "fluid",
    }
    model = build_unstructured_model(
        cfg, {"structure_mode": "custom_mesh", "all_regions": [al, wat]}, spec, mesh
    )
    ops = assemble_unstructured_operators(model)

    # Assemble dense scaled first-order coupled generator A in (U, V, Z, P) coordinates
    inv_ms = 1.0 / np.sqrt(ops.M_s_lump)
    inv_mp = 1.0 / np.sqrt(ops.M_p_lump)
    Ks_t = (inv_ms[:, None] * ops.K_s.toarray()) * inv_ms[None, :]
    Kp_t = (inv_mp[:, None] * ops.K_p.toarray()) * inv_mp[None, :]
    C_t = (inv_ms[:, None] * ops.C.toarray()) * inv_mp[None, :]
    ns, np_ = ops.n_solid_dofs, ops.n_fluid_dofs
    N_tot = 2 * ns + 2 * np_
    A = np.zeros((N_tot, N_tot), dtype=np.float64)
    A[:ns, ns : 2 * ns] = np.eye(ns)
    A[ns : 2 * ns, :ns] = -Ks_t
    A[ns : 2 * ns, 2 * ns + np_ :] = -C_t
    A[2 * ns : 2 * ns + np_, 2 * ns + np_ :] = np.eye(np_)
    A[2 * ns + np_ :, ns : 2 * ns] = C_t.T
    A[2 * ns + np_ :, 2 * ns : 2 * ns + np_] = -Kp_t

    eigs = sla.eigvals(A)
    rho_exact = float(np.max(np.abs(eigs)))

    b_g = coupled_bounds_from_sparse(ops)
    b_l = coupled_lanczos_bounds_from_sparse(ops, n_iters=60)
    assert rho_exact <= b_l["radius"] <= b_g["radius"] * (1.0 + 1e-12)
    assert (
        b_l["dt_limit"] > b_g["dt_limit"] * 1.25
    )  # Lanczos enlarges curved Q2 step significantly!
    # Every eigenvalue strictly inside the RK4 stability region at Lanczos dt_limit
    amp_max = float(np.max(np.abs(rk4_amplification(eigs * b_l["dt_limit"]))))
    assert amp_max <= 1.0 + 1e-10
    assert abs(b_l["dt_limit"] - RK4_STABILITY_RADIUS / b_l["radius"]) < 1e-15

    # Exact lossless discrete energy conservation on curved cavity under Newmark-beta
    p0 = np.sin(math.pi * mesh.nodes[model.fluid_node_ids[model.free_p_idx], 0])
    stepper = ImplicitNewmarkStepper(ops, dt=2e-5, use_model_forcing=False, initial={"p": p0})
    e0 = sum(stepper.solid_energy()) + sum(stepper.fluid_energy())
    for step_idx in range(25):
        stepper.step(step_idx * 2e-5)
    e25 = sum(stepper.solid_energy()) + sum(stepper.fluid_energy())
    assert abs(e25 - e0) / e0 < 1e-12


def test_faran_analytical_unitarity_and_rigid_limit():
    """Faran (1951) elastic cylinder coefficients satisfy exact unitarity and the rigid limit."""
    rho_s, E_s, nu_s = 2700.0, 70e9, 0.33
    mu = E_s / (2.0 * (1.0 + nu_s))
    lam = E_s * nu_s / ((1.0 + nu_s) * (1.0 - 2.0 * nu_s))
    c_L = math.sqrt((lam + 2.0 * mu) / rho_s)
    c_T = math.sqrt(mu / rho_s)
    w = 2.0 * math.pi * np.linspace(5e3, 1.2e6, 50)
    R_n = faran_cylinder_modal_coefficients(
        w, radius=5e-3, rho_s=rho_s, c_L=c_L, c_T=c_T, rho_f=1000.0, c_f=1500.0, n_max=25
    )
    assert np.max(np.abs(np.abs(1.0 + 2.0 * R_n) - 1.0)) < 1e-12

    R_stiff = faran_cylinder_modal_coefficients(
        w, radius=5e-3, rho_s=1e10, c_L=1e6, c_T=5e5, rho_f=1000.0, c_f=1500.0, n_max=10
    )
    R_rig = rigid_cylinder_modal_coefficients(w / 1500.0, radius=5e-3, n_max=10)
    assert np.max(np.abs(R_stiff - R_rig)) < 1e-6

    f_inf = faran_form_function(
        np.array([150e3, 250e3]),
        np.linspace(0.0, math.pi, 19),
        radius=5e-3,
        rho_s=rho_s,
        c_L=c_L,
        c_T=c_T,
        rho_f=1000.0,
        c_f=1500.0,
    )
    assert f_inf.shape == (2, 19)
    assert np.all(np.isfinite(f_inf))


def test_faran_curved_quad9_unscaled_waveform_and_vtu_roundtrip(tmp_path):
    """End-to-end curved quad9 elastic cylinder in water matches exact Faran + Graf unscaled."""
    rho_s, E_s, nu_s = 2700.0, 70e9, 0.33
    mu = E_s / (2.0 * (1.0 + nu_s))
    lam = E_s * nu_s / ((1.0 + nu_s) * (1.0 - 2.0 * nu_s))
    c_L = math.sqrt((lam + 2.0 * mu) / rho_s)
    c_T = math.sqrt(mu / rho_s)
    a = 5.0e-3
    f0 = 250e3

    out_dir = tmp_path / "faran_quad9"
    cfg = {
        "solver": {
            "type": "explicit",
            "CFL": 0.8,
            "step_bound": "lanczos",
            "duration": 26e-6,
            "device": "cpu",
            "record_energy": True,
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
                "radius_outer": 38e-3,
                "radius_inner_sponge": 22e-3,
                "h_cylinder": 1.1e-3,
                "h_fluid": 1.1e-3,
                "h_outer": 1.8e-3,
            },
        },
        "mesh": {"source": "parametric_defect", "element_type": "quad", "degree": 2},
        "absorbing_boundaries": {
            "type": "radial",
            "radial": {"center": [0.0, 0.0], "r_in": 22e-3, "r_out": 38e-3},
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
            "layout": {"type": "circle", "center": [0.0, 0.0], "radius": 10e-3, "n_sensors": 12},
            "sample_rate": "10 MHz",
        },
        "output": {
            "output_dir": str(out_dir),
            "quick_plot": False,
            "write_vtk": True,
            "target_snapshots": 3,
        },
        "postprocess": {"run_postprocess": False},
    }
    npz_path, _ = run_simulation(cfg=cfg)
    data = np.load(npz_path)
    times = data["times"]
    coords = data["sensor_coords"]
    p_fem = data["sensor_data_pressure"]
    angles = data["sensor_angles"]

    p_inc, p_scat = faran_transient_monopole_pressure(
        times,
        coords,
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
    rel_tot = float(np.linalg.norm(p_fem - p_ref) / np.linalg.norm(p_ref))
    rel_scat = float(np.linalg.norm((p_fem - p_inc) - p_scat) / np.linalg.norm(p_scat))
    assert rel_tot < 0.015  # < 1.5% unscaled total field error
    assert rel_scat < 0.025  # < 2.5% unscaled scattered field error

    # Verify polar_directivity & subtract_baseline helpers
    _, amps_fem = polar_directivity(times, p_fem - p_inc, angles, f0)
    _, amps_ref = polar_directivity(times, p_scat, angles, f0)
    assert float(np.linalg.norm(amps_fem - amps_ref) / np.linalg.norm(amps_ref)) < 0.03
    sub = subtract_baseline(
        {"times": times, "sensor_coords": coords, "sensor_data_pressure": p_fem},
        {"times": times, "sensor_coords": coords, "sensor_data_pressure": p_inc},
    )
    assert np.allclose(sub["scattered"], p_fem - p_inc)

    # Verify ParaView .vtu + .pvd files written and readable round-trip!
    assert (out_dir / "solid_wavefield.pvd").is_file()
    assert (out_dir / "fluid_pressure.pvd").is_file()
    solid_vtus = sorted((out_dir / "vtk_snapshots").glob("solid_step*.vtu"))
    fluid_vtus = sorted((out_dir / "vtk_snapshots").glob("fluid_step*.vtu"))
    assert len(solid_vtus) >= 2 and len(fluid_vtus) >= 2
    sv = read_vtu_file(solid_vtus[-1])
    fv = read_vtu_file(fluid_vtus[-1])
    assert int(sv["types"][0]) == 28  # VTK_BIQUADRATIC_QUAD
    assert "displacement" in sv["point_data"]
    assert "region_tag" in sv["cell_data"]
    assert "pressure" in fv["point_data"]
    assert np.max(np.abs(fv["point_data"]["pressure"])) > 0.0


def test_curved_cylinder_explicit_vs_implicit_newmark_agreement():
    """Explicit RK4 (Lanczos) and consistent-mass Implicit Newmark agree on a curved fluid-solid mesh."""
    base_cfg = {
        "solver": {
            "type": "explicit",
            "CFL": 0.6,
            "step_bound": "lanczos",
            "duration": 18e-6,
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
                "h_cylinder": 2.0e-3,
                "h_fluid": 2.0e-3,
            },
        },
        "mesh": {"source": "parametric_defect", "element_type": "quad", "degree": 2},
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
    cfg_e = parse_and_resolve_config(custom_cfg=base_cfg)
    prob = build_problem(cfg_e)
    res_e = solve_explicit_csr(prob, quiet=True)

    cfg_i = parse_and_resolve_config(
        custom_cfg={
            **base_cfg,
            "solver": {"type": "implicit", "dt": 1e-7, "duration": 18e-6},
        }
    )
    prob_i = build_problem(cfg_i)
    res_i = solve_implicit(prob_i, quiet=True)

    for k in range(2):
        p_e = np.interp(res_i.times, res_e.times, res_e.histories["sensor_data_pressure"][:, k])
        p_i = res_i.histories["sensor_data_pressure"][:, k]
        rel = float(np.linalg.norm(p_e - p_i) / np.linalg.norm(p_e))
        assert rel < 0.025


def test_crack_notch_msh_cad_brep_and_cli_inspect(tmp_path):
    """Verify Plugin(Crack) slit, notch, body_force, solid Dirichlet, .brep CAD import, and --inspect-mesh."""
    # 1. Crack plate -> save .msh -> reload via load_msh -> inspect_mesh -> CLI --inspect-mesh
    msh_path = tmp_path / "cracked_plate.msh"
    mc = build_plate_with_defect_mesh(
        length=20e-3,
        thickness=4e-3,
        h_mesh=2.0e-3,
        h_defect=1.0e-3,
        cracks=(CrackSpec(name="delam", endpoints=((8e-3, 2e-3), (12e-3, 2e-3))),),
        element_type="quad",
        degree=2,
        save_msh_path=msh_path,
    )
    reloaded = load_msh(msh_path)
    assert reloaded.n_nodes == mc.n_nodes
    assert reloaded.n_cells == mc.n_cells
    info = inspect_mesh(msh_path)
    assert info["kind"] == "msh"
    assert "plate" in info["physical_groups"]
    cli_main(["--inspect-mesh", str(msh_path), "-q"])

    # Run a short simulation on the reloaded cracked .msh with body_force + solid fixed BC
    out_dir = tmp_path / "crack_run"
    npz_path, _ = run_simulation(
        cfg={
            "solver": {"type": "explicit", "CFL": 0.7, "duration": 2e-6, "device": "cpu"},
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
            },
            "solid_boundaries": {"left": "fixed"},
            "mesh": {"source": "msh", "file": str(msh_path), "degree": 2},
            "excitation": {
                "source_kind": "body_force",
                "source_type": "ricker",
                "f_center": 300e3,
                "traction_max": 1e6,
                "source_center": [5e-3, 2e-3],
                "excitation_width": 2e-3,
                "source_fx": 0.0,
                "source_fy": -1.0,
            },
            "sensors": {"observable": "displacement", "points": [[15e-3, 2e-3]]},
            "output": {
                "output_dir": str(out_dir),
                "quick_plot": False,
                "write_vtk": True,
                "target_snapshots": 2,
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    d = np.load(npz_path)
    assert np.all(np.isfinite(d["sensor_data_y"]))
    assert float(np.max(np.abs(d["sensor_data_y"]))) > 0.0
    crack_vtus = sorted((out_dir / "vtk_snapshots").glob("solid_step*.vtu"))
    assert len(crack_vtus) >= 2
    cv = read_vtu_file(crack_vtus[-1])
    assert int(cv["types"][0]) == 28
    assert "displacement" in cv["point_data"]

    # 2. CAD .brep export + build_cad_mesh round-trip
    brep_path = tmp_path / "notched.brep"
    was_init = bool(gmsh.isInitialized())
    if not was_init:
        gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("cad_export")
    r1 = gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, 10e-3, 4e-3)
    c1 = gmsh.model.occ.addDisk(5e-3, 2e-3, 0.0, 1e-3, 1e-3)
    gmsh.model.occ.cut([(2, r1)], [(2, c1)])
    gmsh.model.occ.synchronize()
    gmsh.write(str(brep_path))
    gmsh.model.remove()
    if not was_init:
        gmsh.finalize()

    cad_info = inspect_mesh(brep_path)
    assert cad_info["kind"] == "cad"
    assert cad_info["n_surfaces"] == 1
    cad_mesh = build_cad_mesh(brep_path, element_type="quad", degree=2, mesh_size=1.2e-3)
    assert cad_mesh.cell_type == "quad9"
    assert cad_mesh.n_cells > 20
    assert cad_mesh.quality.min_jacobian > 0.0

    # 3. Shipped Faran YAML config validates cleanly in dry-run!
    cfg_faran = parse_and_resolve_config(str(FARAN_CONFIG))
    assert cfg_faran["mesh_source"] == "parametric_defect"
    assert cfg_faran["step_bound"] == "certified"


@pytest.mark.gpu
def test_irregular_cuda_gpu_parity_and_lanczos(tmp_path):
    """Verify curved fluid-solid & cracked-solid unstructured solves and Lanczos bounds on CUDA GPU."""
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("No CUDA GPU detected")
    except Exception:
        pytest.skip("CuPy CUDA GPU required for live unstructured GPU verification")

    from wavesimfem.device import select_device
    from wavesimfem.solvers_gpu import make_backend

    dev_gpu = select_device("cuda")

    # 1. Curved fluid-solid cylinder: GPU Lanczos == CPU Lanczos, GPU fp64 == CPU fp64, GPU fp32 close
    cfg_base = {
        "solver": {
            "type": "explicit",
            "CFL": 0.65,
            "step_bound": "lanczos",
            "duration": 18e-6,
            "device": "cpu",
            "precision": "double",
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
                "h_cylinder": 2.0e-3,
                "h_fluid": 2.0e-3,
            },
        },
        "mesh": {"source": "parametric_defect", "element_type": "quad", "degree": 2},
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
    cfg_cpu = parse_and_resolve_config(custom_cfg=cfg_base)
    model_cpu = build_problem(cfg_cpu)
    ops = assemble_unstructured_operators(model_cpu)

    b_cpu = coupled_lanczos_bounds_from_sparse(ops, backend=None, n_iters=60)
    b_gpu = coupled_lanczos_bounds_from_sparse(
        ops, backend=make_backend(dev_gpu, "double"), n_iters=60
    )
    assert abs(b_gpu["dt_limit"] - b_cpu["dt_limit"]) / b_cpu["dt_limit"] < 1e-11
    assert abs(b_gpu["radius"] - b_cpu["radius"]) / b_cpu["radius"] < 1e-11

    res_cpu = solve_explicit_csr(model_cpu, ops=ops, device="cpu", quiet=True)
    res_gpu64 = solve_explicit_csr(model_cpu, ops=ops, device=dev_gpu, quiet=True)
    assert res_gpu64.runtime["cuda_graphs"] is True
    p_cpu = res_cpu.histories["sensor_data_pressure"]
    p_gpu64 = res_gpu64.histories["sensor_data_pressure"]
    assert np.linalg.norm(p_gpu64 - p_cpu) / np.linalg.norm(p_cpu) < 1e-12

    # Verify CSR CUDA Graph output matches direct (cuda_graphs=False) CUDA execution
    orig_cg = model_cpu.cfg.get("cuda_graphs", True)
    try:
        model_cpu.cfg["cuda_graphs"] = False
        res_gpu64_ng = solve_explicit_csr(model_cpu, ops=ops, device=dev_gpu, quiet=True)
    finally:
        model_cpu.cfg["cuda_graphs"] = orig_cg
    assert res_gpu64_ng.runtime["cuda_graphs"] is False
    p_gpu64_ng = res_gpu64_ng.histories["sensor_data_pressure"]
    assert np.linalg.norm(p_gpu64 - p_gpu64_ng) / np.linalg.norm(p_gpu64_ng) < 1e-12

    cfg_fp32 = parse_and_resolve_config(
        custom_cfg={
            **cfg_base,
            "solver": {**cfg_base["solver"], "device": "cuda", "precision": "single"},
        }
    )
    res_gpu32 = solve_explicit_csr(build_problem(cfg_fp32), device=dev_gpu, quiet=True)
    p_gpu32 = res_gpu32.histories["sensor_data_pressure"]
    assert np.linalg.norm(p_gpu32 - p_cpu) / np.linalg.norm(p_cpu) < 1e-3

    # 2. Pure-solid cracked plate with Dirichlet BC + VTK on CUDA GPU matches CPU
    out_gpu = tmp_path / "crack_gpu"
    crack_cfg = {
        "solver": {
            "type": "explicit",
            "CFL": 0.7,
            "step_bound": "lanczos",
            "duration": 2e-6,
            "device": "cpu",
        },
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
                "length": 20e-3,
                "thickness": 4e-3,
                "h_mesh": 2.0e-3,
                "h_defect": 1.0e-3,
            },
        },
        "solid_boundaries": {"left": "fixed"},
        "cracks": [{"name": "delam", "endpoints": [[8e-3, 2e-3], [12e-3, 2e-3]]}],
        "mesh": {"source": "parametric_defect", "element_type": "quad", "degree": 2},
        "excitation": {
            "source_kind": "body_force",
            "source_type": "ricker",
            "f_center": 300e3,
            "traction_max": 1e6,
            "source_center": [5e-3, 2e-3],
            "excitation_width": 2e-3,
            "source_fx": 0.0,
            "source_fy": -1.0,
        },
        "sensors": {"observable": "displacement", "points": [[15e-3, 2e-3]]},
        "output": {
            "output_dir": str(out_gpu),
            "quick_plot": False,
            "write_vtk": True,
            "target_snapshots": 2,
        },
        "postprocess": {"run_postprocess": False},
    }
    res_s_cpu = solve_explicit_csr(
        build_problem(parse_and_resolve_config(custom_cfg=crack_cfg)), device="cpu", quiet=True
    )
    npz_gpu, _ = run_simulation(
        cfg={**crack_cfg, "solver": {**crack_cfg["solver"], "device": "cuda"}}
    )
    d_gpu = np.load(npz_gpu)
    y_cpu = res_s_cpu.histories["sensor_data_y"]
    assert np.linalg.norm(d_gpu["sensor_data_y"] - y_cpu) / np.linalg.norm(y_cpu) < 1e-12
    assert len(list((out_gpu / "vtk_snapshots").glob("solid_step*.vtu"))) >= 2


def test_cylinder_ogrid_quad9_no_seam_degeneracy_across_resolutions():
    """O-grid cylinder + conforming collar eliminates seam-corner GLL Jacobian collapse at all h."""
    from wavesimfem.meshing import _nodal_basis_derivatives

    al, wat = _al_water_regions()
    a, r_out = 5.0e-3, 15.0e-3
    dxi, deta = _nodal_basis_derivatives("quad9")
    for h_cyl, center in (
        (0.8e-3, (0.0, 0.0)),
        (1.4e-3, (0.0, 0.0)),
        (2.0e-3, (0.0, 0.0)),
        (2.0e-3, (1.5e-3, -1.0e-3)),
    ):
        mesh = build_cylinder_in_fluid_mesh(
            radius_cylinder=a,
            radius_outer=r_out,
            center=center,
            h_cylinder=h_cyl,
            h_fluid=max(h_cyl, 1.5e-3),
            element_type="quad",
            degree=2,
        )
        assert mesh.cell_type == "quad9"
        # Every curved boundary node lies on its exact analytical circle to machine precision
        iface_nodes = np.unique(mesh.facets[mesh.facet_indices("interface")].ravel())
        r_iface = np.hypot(
            mesh.nodes[iface_nodes, 0] - center[0],
            mesh.nodes[iface_nodes, 1] - center[1],
        )
        assert float(np.max(np.abs(r_iface - a))) < 1e-14
        outer_nodes = np.unique(mesh.facets[mesh.facet_indices("outer")].ravel())
        r_outer = np.hypot(
            mesh.nodes[outer_nodes, 0] - center[0],
            mesh.nodes[outer_nodes, 1] - center[1],
        )
        assert float(np.max(np.abs(r_outer - r_out))) < 1e-14

        # Exact nodal GLL min Jacobian is well-conditioned (not collapsed by a ~180 deg corner)
        assert mesh.quality.min_jacobian > 0.0
        xy = mesh.nodes[mesh.cells]
        det_j = np.einsum("qi,ci->cq", dxi, xy[:, :, 0]) * np.einsum(
            "qi,ci->cq", deta, xy[:, :, 1]
        ) - np.einsum("qi,ci->cq", deta, xy[:, :, 0]) * np.einsum("qi,ci->cq", dxi, xy[:, :, 1])
        scaled_j = np.min(det_j, axis=1) / np.mean(det_j, axis=1)
        assert float(np.min(scaled_j)) > 0.08
        assert mesh.quality.min_jacobian / float(np.median(np.mean(det_j, axis=1))) > 0.04

    # Coarse 2.0 mm cylinder must retain a healthy Courant-scale Lanczos dt_limit (> 15 ns,
    # vs ~0.49 ns before the O-grid + HighOrder fix).
    mesh_2mm = build_cylinder_in_fluid_mesh(
        radius_cylinder=a,
        radius_outer=15.0e-3,
        h_cylinder=2.0e-3,
        h_fluid=2.0e-3,
        element_type="quad",
        degree=2,
    )
    spec = IrregularGeometrySpec(
        mesh_source="parametric_defect",
        mesh_file=None,
        element_type="quad",
        degree=2,
        lumping="gll",
        cad_units="M",
        unit_scale=1.0,
        mesh_size=None,
        defect_mesh_size=None,
        save_mesh=False,
        regions=(
            PhysicalRegionSpec("cylinder", {**al, "name": "cylinder"}),
            PhysicalRegionSpec("fluid", {**wat, "name": "fluid"}),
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
        "f_center": 200e3,
        "duration": 18e-6,
        "absorb_alpha": 0.0,
        "absorb_beta": 0.0,
        "source_kind": "acoustic_volume",
        "source_type": "ricker",
        "source_amplitude": 1.0,
        "source_center": [-10e-3, 0.0],
        "excitation_width": 3.0e-3,
        "source_region": "fluid",
    }
    model = build_unstructured_model(
        cfg, {"structure_mode": "custom_mesh", "all_regions": [al, wat]}, spec, mesh_2mm
    )
    ops = assemble_unstructured_operators(model)
    b_l = coupled_lanczos_bounds_from_sparse(ops, n_iters=60)
    assert b_l["dt_limit"] > 15.0e-9
