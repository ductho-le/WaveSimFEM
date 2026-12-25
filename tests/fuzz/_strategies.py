"""Shared Hypothesis strategies, shipped-YAML loaders, and finding classifiers for config fuzzing."""

from __future__ import annotations

import copy
import traceback
from pathlib import Path
from typing import Any

from hypothesis import strategies as st

from wavesimfem.config import FLAT_KEYS, SECTION_KEYS, load_config

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"

#: Every shipped configuration YAML in ``configs/`` (sorted for deterministic indexing).
SHIPPED_CONFIG_PATHS: tuple[Path, ...] = tuple(sorted(CONFIG_DIR.glob("*.yaml")))
SHIPPED_CONFIGS: dict[str, dict[str, Any]] = {
    path.name: load_config(path) for path in SHIPPED_CONFIG_PATHS
}
SHIPPED_CONFIG_NAMES: tuple[str, ...] = tuple(SHIPPED_CONFIGS.keys())

#: Subset of shipped configs using structured layered meshes (fast for ``build_problem``).
LAYERED_CONFIG_NAMES: tuple[str, ...] = tuple(
    name
    for name, cfg in SHIPPED_CONFIGS.items()
    if str((cfg.get("mesh") or {}).get("source", "layered")).strip().lower() == "layered"
)

#: All ``(section, subkey)`` pairs from the canonical YAML schema plus boundary maps.
ALL_SCHEMA_KEYS: tuple[tuple[str, str], ...] = tuple(
    [(sec, sub) for sec, mapping in SECTION_KEYS.items() for sub in mapping]
    + [("acoustic_boundaries", s) for s in ("top", "bottom", "left", "right", "back", "front")]
    + [("solid_boundaries", s) for s in ("top", "bottom", "left", "right", "back", "front")]
)

#: Known contract violations already isolated as strict ``@pytest.mark.xfail`` repros in
#: ``tests/fuzz/test_fuzz_findings.py``. Keyed by ``(exc_type, filename, function_name)``
#: so ONLY these exact known crash sites are tolerated in Hypothesis loops; any OTHER
#: non-ValueError crash immediately fails the fuzz suite.
KNOWN_PARSE_FINDINGS: dict[tuple[str, str, str], str] = {
    ("TypeError", "config.py", "_int"): "WS4-01",
    ("TypeError", "config.py", "normalize_mpi_grid"): "WS4-02",
    ("TypeError", "materials.py", "count"): "WS4-03",
    ("TypeError", "geometry_spec.py", "_sensor_count"): "WS4-04",
    ("TypeError", "config.py", "_validate_unstructured_simulation"): "WS4-05",
    ("TypeError", "config.py", "_validate_simulation"): "WS4-05",
    ("ZeroDivisionError", "config.py", "_resolve_automatic_values"): "WS4-06",
    ("ZeroDivisionError", "materials.py", "sizing_wavelength"): "WS4-07",
    ("OverflowError", "config.py", "_resolve_layout_defaults"): "WS4-08",
    ("OverflowError", "materials.py", "_normalize_region"): "WS4-09",
    ("AttributeError", "geometry_spec.py", "parse_irregular_spec"): "WS4-10",
    ("TypeError", "geometry_spec.py", "_parse_length"): "WS4-11",
    ("TypeError", "geometry_spec.py", "generate_sensor_coordinates"): "WS4-12",
    ("TypeError", "geometry_spec.py", "_parse_sponge_spec"): "WS4-15",
    ("TypeError", "geometry_spec.py", "_parse_cracks"): "WS4-16",
    ("TypeError", "geometry_spec.py", "parse_irregular_spec"): "WS4-17",
    ("TypeError", "materials.py", "normalize_structure"): "WS4-18",
}

KNOWN_BUILD_FINDINGS: dict[tuple[str, str, str], str] = {
    ("IndexError", "meshing.py", "build_cylinder_in_fluid_mesh"): "WS4-19",
    ("TypeError", "meshing.py", "build_plate_with_defect_mesh"): "WS4-20",
    ("ZeroDivisionError", "model.py", "build_matrix_free_model"): "WS4-21",
    ("ZeroDivisionError", "model_3d.py", "build_matrix_free_model_3d"): "WS4-21",
    ("ZeroDivisionError", "model_3d.py", "_build_1d_gaussian_load_periodic"): "WS4-22",
}


def exception_signature(exc: BaseException) -> tuple[str, str, str]:
    """Return ``(exc_type_name, leaf_filename, leaf_funcname)`` for an exception."""
    tb = traceback.extract_tb(exc.__traceback__)
    if not tb:
        return (type(exc).__name__, "<unknown>", "<unknown>")
    leaf = tb[-1]
    return (type(exc).__name__, Path(leaf.filename).name, leaf.name)


def shrink_layered_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of a layered config shrunk to a tiny fast mesh for ``build_problem``."""
    out = copy.deepcopy(cfg)
    mesh = out.setdefault("mesh", {})
    if str(mesh.get("source", "layered")).strip().lower() != "layered":
        return out
    mesh["nx"] = min(max(int(mesh.get("nx") or 4), 2), 4)
    if mesh.get("nz") is not None:
        mesh["nz"] = min(max(int(mesh["nz"]), 2), 2)
    ny = mesh.get("ny_per_region")
    if isinstance(ny, list):
        mesh["ny_per_region"] = [min(max(int(x), 1), 2) for x in ny]
    mesh["degree"] = min(max(int(mesh.get("degree") or 2), 1), 2)
    out.setdefault("postprocess", {})["run_postprocess"] = False
    out["postprocess"]["lamb_modes"] = False
    out.setdefault("output", {})["quick_plot"] = False
    out["output"]["write_vtk"] = False
    return out


# ---------------------------------------------------------------------------
# Adversarial Value Strategies
# ---------------------------------------------------------------------------
WRONG_TYPE_VALUES = st.one_of(
    st.none(),
    st.booleans(),
    st.sampled_from(["true", "false", "True", "False", "0", "1", "2.5", "-3", "", "  "]),
    st.sampled_from(["nan", "inf", "-inf", "1 MHz", "-5 Hz", "0 Hz", "bogus_token"]),
    st.lists(
        st.one_of(st.integers(-3, 5), st.none(), st.booleans(), st.text(max_size=5)), max_size=4
    ),
    st.dictionaries(
        st.sampled_from(["a", "x", "left", "top", "type", "__unknown_nested__"]),
        st.one_of(
            st.none(), st.integers(-2, 3), st.sampled_from(["bad", "rigid", "periodic", "true"])
        ),
        max_size=3,
    ),
)

OUT_OF_RANGE_NUMBERS = st.one_of(
    st.sampled_from([0, -1, -100, 1, 2, 3, 6, 99, 10**25, -(10**25)]),
    st.sampled_from([0.0, -0.0, -1.0, -1e-6, 1e-308, 1e-12, 1e12, 1e200, 1e307, 1e308, -1e308]),
    st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    st.floats(allow_nan=True, allow_infinity=True),
)

DOMAIN_TOKENS = st.sampled_from(
    [
        "explicit",
        "implicit",
        "auto",
        "cpu",
        "cuda",
        "cuda:0",
        "double",
        "single",
        "matrix_free",
        "csr",
        "rk4",
        "central_diff",
        "rkl2_split",
        "gershgorin",
        "certified",
        "off",
        "direct",
        "pcg",
        "minres",
        "gmres",
        "block_jacobi",
        "schur",
        "spilu",
        "amg",
        "1_layer",
        "N_layers",
        "halfspace",
        "plate_on_halfspace",
        "plate_in_halfspaces",
        "custom_mesh",
        "layered",
        "msh",
        "cad",
        "parametric_defect",
        "quad",
        "triangle",
        "tet",
        "hex",
        "gll",
        "exact",
        "row_sum",
        "hrz",
        "cjt",
        "traction",
        "body_force",
        "acoustic_pressure",
        "acoustic_normal_acceleration",
        "acoustic_volume",
        "ricker",
        "tone_burst",
        "top",
        "bottom",
        "left",
        "right",
        "back",
        "front",
        "interface",
        "global",
        "normal",
        "inward_normal",
        "tangent",
        "gaussian",
        "piston",
        "line_z",
        "uniform",
        "displacement",
        "velocity",
        "pressure",
        "particle_velocity",
        "rigid",
        "pressure_release",
        "radiation",
        "periodic",
        "free",
        "fixed",
        "roller_x",
        "roller_y",
        "roller_z",
        "none",
        "box",
        "radial",
        "spherical",
        "cylindrical",
        "regions",
        "slices",
        "surface",
        "volume",
        "memory",
        "disk",
        "png",
        "pdf",
        "svg",
        "eps",
    ]
)

ADVERSARIAL_VALUE = st.one_of(WRONG_TYPE_VALUES, OUT_OF_RANGE_NUMBERS, DOMAIN_TOKENS)

#: Safe-ish value strategy for build_problem fuzzing (avoids huge valid mesh sizes).
BOUNDED_MUTATION_VALUE = st.one_of(
    st.none(),
    st.booleans(),
    st.sampled_from(["true", "false", "0", "1", "-1", "nan", "inf", "bogus"]),
    st.sampled_from([0, -1, 1, 2, 3, 4]),
    st.sampled_from(
        [0.0, -1.0, 1e-6, 1e-3, 0.5, 1.0, 1e6, float("nan"), float("inf"), float("-inf")]
    ),
    DOMAIN_TOKENS,
)


ALL_FLAT_KEYS: tuple[str, ...] = tuple(sorted(FLAT_KEYS))


def _apply_random_mutation(cfg: dict[str, Any], draw: st.DrawFn, *, bounded: bool = False) -> None:
    """Apply one adversarial mutation in-place to ``cfg``."""
    kind = draw(
        st.sampled_from(
            [
                "section_key",
                "flat_key",
                "section_wrong_type",
                "unknown_key",
                "nested_material",
                "nested_parametric",
                "nested_cracks",
                "nested_sensors",
                "nested_absorbing",
                "nested_postprocess",
                "nested_output_and_mesh",
                "contradictory_combo",
            ]
        )
    )
    val_st = BOUNDED_MUTATION_VALUE if bounded else ADVERSARIAL_VALUE

    if kind == "flat_key":
        fk = draw(st.sampled_from(ALL_FLAT_KEYS))
        val = draw(val_st)
        if bounded and fk in ("nx", "nz") and isinstance(val, int) and not isinstance(val, bool):
            val = min(val, 4)
        cfg[fk] = val
        return

    if kind == "nested_cracks":
        st_sec = cfg.get("structure")
        if not isinstance(st_sec, dict):
            return
        cracks = st_sec.get("cracks")
        if isinstance(cracks, list) and cracks and isinstance(cracks[0], dict):
            ck = draw(
                st.sampled_from(
                    [
                        "name",
                        "physical_group",
                        "endpoints",
                        "open_tips",
                        "fluid_bc",
                        "center",
                        "radius",
                        "normal",
                        "polygon",
                    ]
                )
            )
            cracks[0][ck] = draw(val_st)
        else:
            st_sec["cracks"] = draw(val_st)
        return

    if kind == "nested_output_and_mesh":
        sub = draw(st.sampled_from(["vtk_slices", "cad_maps", "source_center"]))
        if sub == "vtk_slices":
            out = cfg.setdefault("output", {})
            if isinstance(out, dict):
                out["vtk_slices"] = draw(
                    st.one_of(
                        val_st,
                        st.dictionaries(
                            st.sampled_from(["x", "y", "z", "w"]),
                            st.one_of(val_st, st.lists(val_st, max_size=3)),
                            max_size=3,
                        ),
                    )
                )
        elif sub == "cad_maps":
            mesh = cfg.setdefault("mesh", {})
            if isinstance(mesh, dict):
                mk = draw(
                    st.sampled_from(
                        [
                            "region_surfaces",
                            "boundary_curves",
                            "region_volumes",
                            "boundary_surfaces",
                        ]
                    )
                )
                mesh[mk] = draw(
                    st.one_of(
                        val_st,
                        st.dictionaries(
                            st.sampled_from(["solid", "top", "bad"]),
                            st.one_of(val_st, st.lists(val_st, max_size=3)),
                            max_size=2,
                        ),
                    )
                )
        else:
            exc = cfg.setdefault("excitation", {})
            if isinstance(exc, dict):
                exc["source_center"] = draw(val_st)
        return

    if kind == "section_key":
        sec, key = draw(st.sampled_from(ALL_SCHEMA_KEYS))
        val = draw(val_st)
        if (
            bounded
            and sec == "mesh"
            and key in ("nx", "nz")
            and isinstance(val, int)
            and not isinstance(val, bool)
        ):
            val = min(val, 4)
        if not isinstance(cfg.get(sec), dict):
            cfg[sec] = {}
        cfg[sec][key] = val
        return

    if kind == "section_wrong_type":
        sec = draw(
            st.sampled_from([*SECTION_KEYS.keys(), "acoustic_boundaries", "solid_boundaries"])
        )
        cfg[sec] = draw(
            st.one_of(
                st.none(),
                st.booleans(),
                st.integers(-2, 5),
                st.sampled_from(["true", "false", "bad"]),
                st.lists(st.integers(0, 3), max_size=3),
            )
        )
        return

    if kind == "unknown_key":
        target = draw(
            st.sampled_from(
                ["top_level", "section", "material", "parametric", "wave_char", "boundaries"]
            )
        )
        bogus_key = draw(st.sampled_from(["__unknown_key__", "typo_param", "extra_field_xyz"]))
        val = draw(val_st)
        if target == "top_level":
            cfg[bogus_key] = val
        elif target == "section":
            sec = draw(st.sampled_from(list(SECTION_KEYS.keys())))
            if isinstance(cfg.get(sec), dict):
                cfg[sec][bogus_key] = val
        elif target == "material":
            st_sec = cfg.get("structure")
            if isinstance(st_sec, dict):
                for mk in ("single_layer", "halfspace", "substrate", "superstrate"):
                    if isinstance(st_sec.get(mk), dict):
                        st_sec[mk][bogus_key] = val
                        return
                for lk in ("layers", "regions"):
                    if (
                        isinstance(st_sec.get(lk), list)
                        and st_sec[lk]
                        and isinstance(st_sec[lk][0], dict)
                    ):
                        st_sec[lk][0][bogus_key] = val
                        return
        elif target == "parametric":
            st_sec = cfg.get("structure")
            if isinstance(st_sec, dict) and isinstance(st_sec.get("parametric"), dict):
                st_sec["parametric"][bogus_key] = val
            elif isinstance(st_sec, dict):
                st_sec[bogus_key] = val
        elif target == "wave_char":
            pp = cfg.setdefault("postprocess", {})
            if isinstance(pp, dict):
                wc = pp.get("wave_characterisation")
                if not isinstance(wc, dict):
                    wc = {"enabled": True}
                    pp["wave_characterisation"] = wc
                wc[bogus_key] = val
        else:
            bsec = draw(st.sampled_from(["acoustic_boundaries", "solid_boundaries"]))
            if not isinstance(cfg.get(bsec), dict):
                cfg[bsec] = {}
            cfg[bsec][bogus_key] = "rigid"
        return

    if kind == "nested_material":
        st_sec = cfg.get("structure")
        if not isinstance(st_sec, dict):
            return
        mat_field = draw(
            st.sampled_from(
                [
                    "name",
                    "thickness",
                    "material_model",
                    "rho",
                    "E",
                    "nu",
                    "C",
                    "Cv",
                    "c",
                    "K",
                    "fluid_formulation",
                    "fluid_shear_reg",
                    "ply_angle_deg",
                    "orientation_deg",
                    "absorb_depth",
                    "physical_tag",
                ]
            )
        )
        val = draw(val_st)
        for mk in ("single_layer", "halfspace", "substrate", "superstrate"):
            if isinstance(st_sec.get(mk), dict):
                st_sec[mk][mat_field] = val
                return
        for lk in ("layers", "regions"):
            if isinstance(st_sec.get(lk), list) and st_sec[lk] and isinstance(st_sec[lk][0], dict):
                st_sec[lk][0][mat_field] = val
                return
        return

    if kind == "nested_parametric":
        st_sec = cfg.get("structure")
        if not isinstance(st_sec, dict):
            return
        if isinstance(st_sec.get("parametric"), dict):
            pk = draw(
                st.sampled_from(
                    [
                        "geometry",
                        "radius_cylinder",
                        "radius_sphere",
                        "radius_outer",
                        "radius_inner_sponge",
                        "center",
                        "length",
                        "thickness",
                        "width",
                        "height",
                        "h_mesh",
                        "h_defect",
                        "defect",
                    ]
                )
            )
            st_sec["parametric"][pk] = draw(val_st)
        else:
            st_sec["parametric"] = draw(val_st)
        return

    if kind == "nested_sensors":
        sens = cfg.get("sensors")
        if not isinstance(sens, dict):
            return
        if isinstance(sens.get("layout"), dict):
            lk = draw(
                st.sampled_from(
                    [
                        "type",
                        "n_sensors",
                        "radius",
                        "start_deg",
                        "end_deg",
                        "center",
                        "normal",
                        "start",
                        "end",
                        "origin",
                        "axis1",
                        "axis2",
                        "n1",
                        "n2",
                        "n_fibonacci",
                        "n_theta",
                        "n_phi",
                    ]
                )
            )
            sens["layout"][lk] = draw(val_st)
        else:
            sk = draw(st.sampled_from(["points", "layout", "observable", "region", "sample_rate"]))
            sens[sk] = draw(val_st)
        return

    if kind == "nested_absorbing":
        ab = cfg.get("absorbing_boundaries")
        if not isinstance(ab, dict):
            return
        for sub in ("radial", "box", "regions"):
            if isinstance(ab.get(sub), dict):
                ak = draw(
                    st.sampled_from(
                        [
                            "center",
                            "r_in",
                            "r_out",
                            "axis",
                            "x_min",
                            "x_max",
                            "y_min",
                            "y_max",
                            "z_min",
                            "z_max",
                            "left",
                            "right",
                            "names",
                            "distance_from",
                            "thickness",
                        ]
                    )
                )
                ab[sub][ak] = draw(val_st)
                return
        ab[draw(st.sampled_from(["alpha", "beta", "type", "box", "radial", "regions"]))] = draw(
            val_st
        )
        return

    if kind == "nested_postprocess":
        pp = cfg.setdefault("postprocess", {})
        if not isinstance(pp, dict):
            return
        if draw(st.booleans()):
            wc = pp.get("wave_characterisation")
            if not isinstance(wc, dict):
                wc = {}
                pp["wave_characterisation"] = wc
            wk = draw(
                st.sampled_from(
                    [
                        "enabled",
                        "component",
                        "frequency_band",
                        "time_window",
                        "min_relative_amplitude",
                        "spreading_model",
                    ]
                )
            )
            wc[wk] = draw(val_st)
        else:
            pk = draw(
                st.sampled_from(
                    [
                        "run_postprocess",
                        "structure_analysis",
                        "lamb_modes",
                        "f_min",
                        "f_max",
                        "k_min",
                        "k_max",
                        "f_min_disp_MHz",
                        "f_max_disp_MHz",
                    ]
                )
            )
            pp[pk] = draw(val_st)
        return

    # kind == "contradictory_combo"
    combo = draw(
        st.sampled_from(
            [
                "flip_dim",
                "flip_solver",
                "periodic_with_sponge",
                "acoustic_on_solid",
                "traction_on_fluid",
                "implicit_with_explicit_opts",
                "layered_with_irregular_keys",
                "bool_as_string",
            ]
        )
    )
    if combo == "flip_dim":
        geom = cfg.setdefault("geometry", {})
        if isinstance(geom, dict):
            geom["dimension"] = 3 if geom.get("dimension", 2) == 2 else 2
    elif combo == "flip_solver":
        sol = cfg.setdefault("solver", {})
        if isinstance(sol, dict):
            sol["type"] = "implicit" if sol.get("type", "explicit") == "explicit" else "explicit"
    elif combo == "periodic_with_sponge":
        cfg["solid_boundaries"] = {"left": "periodic", "right": "periodic"}
        geom = cfg.setdefault("geometry", {})
        if isinstance(geom, dict):
            geom["absorb_length"] = 0.01
    elif combo == "acoustic_on_solid":
        exc = cfg.setdefault("excitation", {})
        if isinstance(exc, dict):
            exc["source_kind"] = draw(
                st.sampled_from(
                    ["acoustic_pressure", "acoustic_volume", "acoustic_normal_acceleration"]
                )
            )
            exc["source_amplitude"] = 1.0
        sens = cfg.setdefault("sensors", {})
        if isinstance(sens, dict):
            sens["observable"] = draw(st.sampled_from(["pressure", "particle_velocity"]))
    elif combo == "traction_on_fluid":
        exc = cfg.setdefault("excitation", {})
        if isinstance(exc, dict):
            exc["source_kind"] = "traction"
            exc["source_amplitude"] = 1.0
    elif combo == "implicit_with_explicit_opts":
        sol = cfg.setdefault("solver", {})
        if isinstance(sol, dict):
            sol["type"] = "implicit"
            sol[draw(st.sampled_from(["engine", "integrator", "step_bound", "subcycling"]))] = draw(
                st.sampled_from(["matrix_free", "central_diff", "rkl2_split", "certified", 2])
            )
    elif combo == "layered_with_irregular_keys":
        mesh = cfg.setdefault("mesh", {})
        if isinstance(mesh, dict):
            mesh["source"] = "layered"
            mesh["element_type"] = "triangle"
    else:  # bool_as_string
        out = cfg.setdefault("output", {})
        if isinstance(out, dict):
            out[draw(st.sampled_from(["write_vtk", "quick_plot", "compress_output", "usetex"]))] = (
                draw(st.sampled_from(["true", "false", "True", "False"]))
            )


@st.composite
def mutated_shipped_config(
    draw: st.DrawFn, *, max_mutations: int = 4
) -> tuple[str, dict[str, Any]]:
    """Load a shipped ``configs/*.yaml``, deepcopy it, and apply 1..max_mutations mutations."""
    name = draw(st.sampled_from(SHIPPED_CONFIG_NAMES))
    cfg = copy.deepcopy(SHIPPED_CONFIGS[name])
    n_muts = draw(st.integers(min_value=1, max_value=max_mutations))
    for _ in range(n_muts):
        _apply_random_mutation(cfg, draw, bounded=False)
    return name, cfg


@st.composite
def structured_schema_config(draw: st.DrawFn) -> dict[str, Any]:
    """Generate a structured YAML-like config from scratch, then inject 0..3 schema mutations."""
    dim = draw(st.sampled_from([2, 3]))
    mesh_source = draw(st.sampled_from(["layered", "parametric_defect", "msh", "cad"]))
    solver_type = draw(st.sampled_from(["explicit", "implicit"]))

    material_kind = draw(st.sampled_from(["isotropic", "fluid", "anisotropic", "viscoelastic"]))
    if material_kind == "isotropic":
        mat: dict[str, Any] = {
            "name": "MatA",
            "thickness": 1.5e-3,
            "material_model": "isotropic",
            "rho": 2700.0,
            "E": 70e9,
            "nu": 0.33,
        }
    elif material_kind == "fluid":
        mat = {
            "name": "FluidA",
            "thickness": 1.5e-3,
            "material_model": "fluid",
            "fluid_formulation": draw(st.sampled_from(["acoustic", "regularized_elastic"])),
            "rho": 1000.0,
            "c": 1500.0,
        }
    elif material_kind == "anisotropic":
        c_val = (
            [
                1e11,
                3e10,
                3e10,
                0,
                0,
                0,
                1e11,
                3e10,
                0,
                0,
                0,
                1e11,
                0,
                0,
                0,
                3e10,
                0,
                0,
                3e10,
                0,
                3e10,
            ]
            if dim == 3
            else [1e11, 3e10, 0.0, 1e11, 0.0, 3e10]
        )
        mat = {
            "name": "AnisoA",
            "thickness": 1.5e-3,
            "material_model": "anisotropic",
            "rho": 1600.0,
            "C": c_val,
        }
    else:
        c_val = (
            [
                1e11,
                3e10,
                3e10,
                0,
                0,
                0,
                1e11,
                3e10,
                0,
                0,
                0,
                1e11,
                0,
                0,
                0,
                3e10,
                0,
                0,
                3e10,
                0,
                3e10,
            ]
            if dim == 3
            else [1e11, 3e10, 0.0, 1e11, 0.0, 3e10]
        )
        cv_val = [x * 1e-6 for x in c_val]
        mat = {
            "name": "ViscoA",
            "thickness": 1.5e-3,
            "material_model": "viscoelastic",
            "rho": 1600.0,
            "C": c_val,
            "Cv": cv_val,
        }

    cfg: dict[str, Any] = {
        "solver": {
            "type": solver_type,
            "CFL": 0.5 if solver_type == "explicit" else None,
            "device": "cpu",
            "duration": 1e-6,
        },
        "geometry": {"dimension": dim},
        "excitation": {
            "f_center": 1e6,
            "source_type": draw(st.sampled_from(["ricker", "tone_burst"])),
            "source_kind": draw(
                st.sampled_from(["traction", "acoustic_volume", "acoustic_pressure", "body_force"])
            ),
            "traction_max": 1e6,
        },
        "mesh": {"source": mesh_source, "degree": draw(st.sampled_from([1, 2, 3]))},
        "sensors": {
            "observable": draw(st.sampled_from(["auto", "displacement", "pressure", "velocity"]))
        },
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False},
    }

    if mesh_source == "layered":
        mode = draw(
            st.sampled_from(
                ["1_layer", "N_layers", "halfspace", "plate_on_halfspace", "plate_in_halfspaces"]
            )
        )
        cfg["geometry"]["sensing_length"] = 0.01
        cfg["geometry"]["absorb_length"] = 0.002
        if dim == 3:
            cfg["geometry"]["sensing_width"] = 0.01
            cfg["geometry"]["absorb_width"] = 0.002
            cfg["mesh"]["nz"] = 2
            cfg["mesh"]["quadrature"] = "gll"
        cfg["mesh"]["nx"] = 4
        if mode == "1_layer":
            cfg["structure"] = {"mode": "1_layer", "single_layer": mat}
            cfg["mesh"]["ny_per_region"] = [2]
        elif mode == "N_layers":
            mat2 = copy.deepcopy(mat)
            mat2["name"] = "MatB"
            cfg["structure"] = {"mode": "N_layers", "layers": [mat, mat2]}
            cfg["mesh"]["ny_per_region"] = [1, 1]
        elif mode == "halfspace":
            cfg["structure"] = {"mode": "halfspace", "halfspace": mat}
            cfg["mesh"]["ny_per_region"] = [2]
        elif mode == "plate_on_halfspace":
            sub = copy.deepcopy(mat)
            sub["name"] = "Sub"
            cfg["structure"] = {"mode": "plate_on_halfspace", "layers": [mat], "substrate": sub}
            cfg["mesh"]["ny_per_region"] = [1, 1]
        else:
            sub = copy.deepcopy(mat)
            sub["name"] = "Sub"
            sup = copy.deepcopy(mat)
            sup["name"] = "Sup"
            cfg["structure"] = {
                "mode": "plate_in_halfspaces",
                "layers": [mat],
                "substrate": sub,
                "superstrate": sup,
            }
            cfg["mesh"]["ny_per_region"] = [1, 1, 1]
    else:
        cfg["structure"] = {"mode": "custom_mesh", "regions": [mat]}
        if mesh_source == "parametric_defect":
            if dim == 3:
                cfg["structure"]["parametric"] = {
                    "geometry": "plate_with_defect_3d",
                    "length": 0.02,
                    "thickness": 0.004,
                    "width": 0.02,
                    "h_mesh": 0.004,
                }
            else:
                cfg["structure"]["parametric"] = {
                    "geometry": "plate_with_defect",
                    "length": 0.02,
                    "thickness": 0.004,
                    "h_mesh": 0.004,
                }
        else:
            cfg["mesh"]["file"] = "nonexistent.msh"

    n_muts = draw(st.integers(min_value=0, max_value=3))
    for _ in range(n_muts):
        _apply_random_mutation(cfg, draw, bounded=False)
    return cfg


@st.composite
def tiny_layered_mutated_config(draw: st.DrawFn) -> tuple[str, dict[str, Any]]:
    """Shrink a shipped layered config to a tiny fast mesh and mutate it for ``build_problem``.

    Mixes valid-domain perturbations (so many examples pass ``parse_and_resolve_config`` and
    actually execute ``build_problem``) with adversarial mutations.
    """
    name = draw(st.sampled_from(LAYERED_CONFIG_NAMES))
    cfg = shrink_layered_config(SHIPPED_CONFIGS[name])
    if draw(st.booleans()):
        # Valid-domain perturbation across degree, solver, integrator, source, and sponge options
        is_3d = cfg.get("geometry", {}).get("dimension", 2) == 3
        cfg["mesh"]["degree"] = draw(st.integers(1, 3))
        cfg["mesh"]["nx"] = draw(st.integers(2, 6))
        cfg["mesh"]["quadrature"] = draw(st.sampled_from(["auto", "exact", "gll"]))
        if is_3d:
            cfg["mesh"]["nz"] = draw(st.integers(2, 4))
            cfg["excitation"]["spatial_profile"] = draw(
                st.sampled_from(["gaussian", "piston", "line_z", "uniform"])
            )
            if cfg["excitation"]["spatial_profile"] == "piston":
                cfg["excitation"]["piston_radius"] = 1e-3
            else:
                cfg["excitation"].pop("piston_radius", None)
        stype = draw(st.sampled_from(["explicit", "implicit"]))
        cfg["solver"]["type"] = stype
        if stype == "implicit":
            for k in ("CFL", "engine", "step_bound", "integrator", "subcycling"):
                cfg["solver"].pop(k, None)
        else:
            cfg["solver"]["CFL"] = 0.5
            cfg["solver"]["integrator"] = draw(
                st.sampled_from(["rk4", "central_diff", "rkl2_split"])
            )
        src_type = draw(st.sampled_from(["ricker", "tone_burst"]))
        cfg["excitation"]["source_type"] = src_type
        if src_type == "tone_burst":
            cfg["excitation"]["n_cycles"] = draw(st.integers(2, 5))
        else:
            cfg["excitation"].pop("n_cycles", None)
        cfg["absorbing_boundaries"] = {
            "alpha": draw(st.sampled_from([None, 0.0, 1e6])),
            "beta": draw(st.sampled_from([None, 0.0, 1e-9])),
        }
        return name, cfg

    n_muts = draw(st.integers(min_value=1, max_value=3))
    for _ in range(n_muts):
        _apply_random_mutation(cfg, draw, bounded=True)
    return name, cfg
