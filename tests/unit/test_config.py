"""Configuration schema, resolution, and structure-validation tests."""

from __future__ import annotations

import argparse
import copy
import math

import numpy as np
import pytest

from wavesimfem.config import (
    ABSORB_ALPHA_REF,
    ABSORB_BETA_REF,
    LEGACY_DISPERSION_KEYS,
    MAX_AUTO_SENSORS,
    dump_config,
    flatten_config,
    load_config,
    parse_and_resolve_config,
)
from wavesimfem.materials import sizing_wavelength, structure_from_config
from wavesimfem.sources import DEFAULT_N_CYCLES

ALUMINUM = {"thickness": 1e-3, "rho": 2700.0, "E": 70e9, "nu": 0.33, "material_model": "isotropic"}


def _base(**overrides):
    cfg = {
        "solver": {"type": "explicit", "CFL": 0.8},
        "mesh": {"nx": 3213, "ny_per_region": [7]},
        "geometry": {"sensing_length": 0.3, "absorb_length": 0.1},
        "excitation": {"f_center": 1e6},
        "structure": {"mode": "1_layer", "single_layer": dict(ALUMINUM)},
    }
    for dotted, value in overrides.items():
        section, key = dotted.split("__")
        cfg.setdefault(section, {})[key] = value
    return cfg


def test_valid_base_resolves_with_defaults():
    cfg = parse_and_resolve_config(custom_cfg=_base())
    assert cfg["device"] == "auto"
    assert cfg["precision"] == "double"
    assert (cfg["nx"], cfg["ny_per_region"], cfg["CFL"]) == (3213, [7], 0.8)
    summary = structure_from_config(cfg)
    wavelength = sizing_wavelength(cfg, summary, 1e6)
    assert cfg["excitation_width"] == pytest.approx(wavelength / 2)
    assert cfg["source_x"] == pytest.approx(0.1 + wavelength)
    assert cfg["sensor_pitch"] == pytest.approx(
        min(wavelength / 8, sizing_wavelength(cfg, summary, 3e6) / 4)
    )
    assert cfg["steps_per_period"] == 40 and cfg["sensor_sample_rate"] is None
    assert cfg["absorb_alpha"] == pytest.approx(ABSORB_ALPHA_REF)  # f0 = 1 MHz reference
    assert cfg["absorb_beta"] == pytest.approx(ABSORB_BETA_REF)
    assert cfg["source_type"] == "ricker" and cfg["n_cycles"] is None
    assert cfg["figure_formats"] == ["png", "pdf", "svg", "eps"]
    assert cfg["usetex"] is False


@pytest.mark.parametrize("value,expected", [(False, False), (True, True), ("AUTO", "auto")])
def test_latex_setting_is_preserved(value, expected):
    cfg = parse_and_resolve_config(custom_cfg=_base(output__usetex=value))
    assert cfg["usetex"] == expected


def test_auto_layout_scales_with_wavelength():
    """Scaling every length by s and f0 by 1/s scales the automatic layout by s."""
    keys = ("excitation_width", "source_x", "sensor_offset", "sensor_pitch")
    small = parse_and_resolve_config(custom_cfg=_base())
    scale = 1000.0
    big = _base(excitation__f_center=1e6 / scale)
    big["geometry"] = {"sensing_length": 0.3 * scale, "absorb_length": 0.1 * scale}
    big["structure"]["single_layer"]["thickness"] = 1e-3 * scale
    big = parse_and_resolve_config(custom_cfg=big)
    for key in keys:
        assert big[key] == pytest.approx(scale * small[key]), key
    assert big["n_sensors"] == small["n_sensors"]


def test_auto_layout_fits_short_domains():
    """A wavelength much longer than the domain still yields a valid sensor array."""
    cfg = parse_and_resolve_config(custom_cfg=_base(excitation__f_center=15.0))
    sensing, absorb = 0.3, 0.1
    assert cfg["excitation_width"] == pytest.approx(sensing / 10)
    assert cfg["source_x"] == pytest.approx(absorb + sensing / 8)
    assert cfg["sensor_pitch"] == pytest.approx(sensing / 100)
    last = cfg["source_x"] + cfg["sensor_offset"] + (cfg["n_sensors"] - 1) * cfg["sensor_pitch"]
    assert last <= absorb + sensing + 1e-12


def test_auto_sensor_count_is_capped():
    cfg = _base()
    cfg["geometry"] = {"sensing_length": 10.0, "absorb_length": 0.1}
    assert parse_and_resolve_config(custom_cfg=cfg)["n_sensors"] == MAX_AUTO_SENSORS


@pytest.mark.parametrize(
    "key,value,match",
    [
        ("solver__steps_per_period", 2, "steps_per_period"),
        ("sensors__sample_rate", "-1 MHz", "sample_rate"),
        ("sensors__sample_rate", "fast", "sample_rate"),
    ],
)
def test_time_sampling_options_are_validated(key, value, match):
    with pytest.raises(ValueError, match=match):
        parse_and_resolve_config(custom_cfg=_base(**{key: value}))


def test_sample_rate_accepts_units():
    cfg = parse_and_resolve_config(custom_cfg=_base(sensors__sample_rate="20 MHz"))
    assert cfg["sensor_sample_rate"] == pytest.approx(20e6)


@pytest.mark.parametrize("f0", [15.0, 50e3, 5e6])
def test_sponge_damping_scales_with_frequency(f0):
    cfg = parse_and_resolve_config(custom_cfg=_base(excitation__f_center=f0))
    assert cfg["absorb_alpha"] / f0 == pytest.approx(ABSORB_ALPHA_REF / 1e6)
    assert cfg["absorb_beta"] * f0 == pytest.approx(ABSORB_BETA_REF * 1e6)


def test_explicit_sponge_damping_is_kept():
    cfg = parse_and_resolve_config(
        custom_cfg=_base(absorbing_boundaries__alpha=3.0, absorbing_boundaries__beta=0.0)
    )
    assert (cfg["absorb_alpha"], cfg["absorb_beta"]) == (3.0, 0.0)


def test_default_source_clears_sponge_by_excitation_width():
    cfg = _base(excitation__excitation_width=3.0)
    cfg["geometry"] = {"sensing_length": 100.0, "absorb_length": 60.0}
    cfg["sensors"] = {"sensor_offset": 10.0, "sensor_pitch": 1.0, "n_sensors": 50}
    assert parse_and_resolve_config(custom_cfg=cfg)["source_x"] == pytest.approx(63.0)


def test_hierarchical_device_and_precision_are_honoured():
    cfg = parse_and_resolve_config(
        custom_cfg=_base(solver__device="CUDA", solver__precision="Single")
    )
    assert cfg["device"] == "cuda:0"
    assert cfg["precision"] == "single"


@pytest.mark.parametrize(
    "key,value,match",
    [
        ("solver__device", "gpu", "Invalid device"),
        ("solver__precision", "half", "precision"),
        ("solver__type", "leapfrog", "solver_type"),
        ("solver__CFL", -1, "CFL"),
        ("solver__CFL", 1.5, "CFL"),
        ("excitation__f_center", 0, "f_center"),
        ("excitation__f_center", "fast", "f_center"),
        ("sensors__sensor_pitch", 0, "sensor_pitch"),
        ("sensors__n_sensors", 1, "n_sensors"),
        ("sensors__n_sensors", 3.5, "n_sensors"),
        ("sensors__sensor_y", 0.5, "sensor_y"),
        ("mesh__degree", 0, "degree"),
        ("mesh__degree", 6, "degree"),
        ("mesh__degree", True, "degree"),
        ("excitation__source_x", 10.0, "source_x"),
        ("postprocess__f_max_disp_MHz", -1.0, "postprocess.f_max"),
        ("postprocess__f_max", "-1 MHz", "nonnegative"),
        ("postprocess__f_max", "2 parsecs", "unknown frequency unit"),
        ("postprocess__k_max", "3 MHz", "unknown wavenumber unit"),
        ("postprocess__k_max", True, "boolean"),
        ("excitation__source_type", "chirp", "source_type"),
        ("excitation__n_cycles", 5, "only applies"),
        ("output__figure_formats", ["png", "tiff"], "figure format"),
        ("output__usetex", "maybe", "usetex"),
    ],
)
def test_invalid_values_are_rejected(key, value, match):
    with pytest.raises(ValueError, match=match):
        parse_and_resolve_config(custom_cfg=_base(**{key: value}))


@pytest.mark.parametrize("key", ["nx", "ny_per_region"])
@pytest.mark.parametrize("missing", [False, True])
def test_mesh_counts_are_required(key, missing):
    cfg = _base()
    if missing:
        del cfg["mesh"][key]
    else:
        cfg["mesh"][key] = None
    with pytest.raises(ValueError, match=rf"must specify 'mesh\.{key}'"):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.parametrize("value", [0, -1, 3.5, True, "4", float("nan"), float("inf")])
def test_longitudinal_count_must_be_a_positive_integer(value):
    with pytest.raises(ValueError, match="nx"):
        parse_and_resolve_config(custom_cfg=_base(mesh__nx=value))


@pytest.mark.parametrize(
    "value",
    [
        [],
        4,
        "4",
        (4,),
        {"plate": 4},
        [0],
        [-1],
        [True],
        [1.5],
        ["4"],
        [float("nan")],
        [float("inf")],
    ],
)
def test_region_counts_must_be_a_list_of_positive_integers(value):
    with pytest.raises(ValueError, match="ny_per_region"):
        parse_and_resolve_config(custom_cfg=_base(mesh__ny_per_region=value))


def test_integer_counts_are_normalized_without_mutating_input():
    cfg = _base(mesh__nx=3213.0, mesh__ny_per_region=[7.0])
    resolved = parse_and_resolve_config(custom_cfg=cfg)
    assert type(resolved["nx"]) is int
    assert type(resolved["ny_per_region"][0]) is int
    assert type(cfg["mesh"]["ny_per_region"][0]) is float


@pytest.mark.parametrize("counts", [[4], [4, 5, 6]])
def test_region_counts_must_match_the_normalized_structure(counts):
    cfg = _base(mesh__ny_per_region=counts)
    cfg["structure"] = {"mode": "N_layers", "layers": [dict(ALUMINUM), dict(ALUMINUM)]}
    with pytest.raises(ValueError, match="ny_per_region"):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.parametrize("key", ["elems_per_wavelength", "min_elems_x", "min_elems_y"])
@pytest.mark.parametrize("sectioned", [False, True])
def test_removed_automatic_mesh_keys_explain_migration(key, sectioned):
    cfg = _base()
    (cfg["mesh"] if sectioned else cfg)[key] = 8
    with pytest.raises(ValueError, match=r"no longer supported.*mesh\.nx.*mesh\.ny_per_region"):
        parse_and_resolve_config(custom_cfg=cfg)


def test_removed_regional_minimum_explains_migration():
    cfg = _base()
    cfg["structure"]["single_layer"]["min_elems_y"] = 4
    with pytest.raises(ValueError, match=r"min_elems_y.*ny_per_region"):
        parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.parametrize("dt", [None, 1e-9])
@pytest.mark.parametrize("missing", [False, True])
def test_explicit_cfl_is_required_even_with_a_dt_override(dt, missing):
    cfg = _base(solver__dt=dt, solver__CFL=None)
    if missing:
        del cfg["solver"]["CFL"]
    with pytest.raises(ValueError, match=r"must specify 'solver\.CFL'"):
        parse_and_resolve_config(custom_cfg=cfg)


def test_explicit_cfl_can_be_supplied_as_a_cli_override():
    cfg = _base()
    del cfg["solver"]["CFL"]
    resolved = parse_and_resolve_config(custom_cfg=cfg, args=argparse.Namespace(cfl=0.5))
    assert resolved["CFL"] == 0.5


def test_implicit_cfl_is_optional():
    cfg = _base(solver__type="implicit")
    del cfg["solver"]["CFL"]
    assert parse_and_resolve_config(custom_cfg=cfg)["CFL"] is None


@pytest.mark.parametrize("value", [0, -1, 1.1, True, float("nan"), float("inf")])
def test_implicit_cfl_is_validated_when_supplied(value):
    with pytest.raises(ValueError, match="CFL"):
        parse_and_resolve_config(custom_cfg=_base(solver__type="implicit", solver__CFL=value))


@pytest.mark.parametrize("n_cycles", [0, 2.5, True, "five"])
def test_tone_burst_cycles_are_strict(n_cycles):
    with pytest.raises(ValueError, match="n_cycles"):
        parse_and_resolve_config(
            custom_cfg=_base(excitation__source_type="tone_burst", excitation__n_cycles=n_cycles)
        )


def test_tone_burst_defaults_and_normalisation():
    cfg = parse_and_resolve_config(custom_cfg=_base(excitation__source_type="Tone-Burst"))
    assert cfg["source_type"] == "tone_burst"
    assert cfg["n_cycles"] == DEFAULT_N_CYCLES
    cfg = parse_and_resolve_config(
        custom_cfg=_base(excitation__source_type="tone_burst", excitation__n_cycles=3.0)
    )
    assert cfg["n_cycles"] == 3 and isinstance(cfg["n_cycles"], int)


def test_dispersion_limits_accept_si_numbers_and_unit_strings():
    cfg = parse_and_resolve_config(
        custom_cfg=_base(
            postprocess__f_min="100 kHz",
            postprocess__f_max=2e6,
            postprocess__k_min=0,
            postprocess__k_max="3 rad/mm",
        )
    )
    assert cfg["disp_f_min"] == pytest.approx(1e5)
    assert cfg["disp_f_max"] == pytest.approx(2e6)
    assert cfg["disp_k_min"] == 0.0
    assert cfg["disp_k_max"] == pytest.approx(3e3)


def test_legacy_dispersion_keys_are_converted():
    cfg = parse_and_resolve_config(
        custom_cfg=_base(postprocess__f_max_disp_MHz=1.5, postprocess__k_max_disp=2.0)
    )
    assert cfg["disp_f_max"] == pytest.approx(1.5e6)
    assert cfg["disp_k_max"] == pytest.approx(2e3)
    assert not set(LEGACY_DISPERSION_KEYS) & set(cfg)


def test_legacy_and_new_dispersion_keys_conflict():
    with pytest.raises(ValueError, match="only one of"):
        parse_and_resolve_config(
            custom_cfg=_base(postprocess__f_max="1 MHz", postprocess__f_max_disp_MHz=1.0)
        )


def test_dispersion_limits_must_be_ordered():
    with pytest.raises(ValueError, match=r"postprocess\.f_min < postprocess\.f_max"):
        parse_and_resolve_config(
            custom_cfg=_base(postprocess__f_min="2 MHz", postprocess__f_max="1 MHz")
        )


def test_automatic_dispersion_limits():
    cfg = parse_and_resolve_config(custom_cfg=_base(sensors__sensor_pitch=1e-3))
    c_t = (ALUMINUM["E"] / (2 * (1 + ALUMINUM["nu"])) / ALUMINUM["rho"]) ** 0.5
    assert cfg["disp_f_min"] == 0.0 and cfg["disp_f_max"] == pytest.approx(2e6)
    assert cfg["disp_k_min"] == 0.0
    assert cfg["disp_k_max"] == pytest.approx(min(2 * math.pi * 2e6 / c_t, math.pi / 1e-3))


def test_cli_dispersion_override_beats_legacy_file_key():
    args = argparse.Namespace(f_max="750 kHz")
    cfg = parse_and_resolve_config(custom_cfg=_base(postprocess__f_max_disp_MHz=1.0), args=args)
    assert cfg["disp_f_max"] == pytest.approx(7.5e5)


@pytest.mark.parametrize("value", ["false", "yes", 0, 1])
def test_booleans_are_strict(value):
    with pytest.raises(ValueError, match="true or false"):
        parse_and_resolve_config(custom_cfg=_base(output__write_vtk=value))


def test_write_vtx_backward_compat_alias(tmp_path):
    from wavesimfem.cli import build_parser

    with pytest.warns(DeprecationWarning, match="write_vtx"):
        cfg = parse_and_resolve_config(custom_cfg=_base(output__write_vtx=True))
    assert cfg["write_vtk"] is True
    assert "write_vtx" not in cfg

    # Mutating write_vtk on a resolved config and re-resolving must succeed cleanly.
    cfg["write_vtk"] = False
    reresolved = parse_and_resolve_config(custom_cfg=cfg)
    assert reresolved["write_vtk"] is False
    assert "write_vtx" not in reresolved

    # Dumped configs carry canonical write_vtk only (not deprecated write_vtx).
    dumped = tmp_path / "dumped.yaml"
    dump_config(reresolved, dumped)
    reloaded_raw = load_config(dumped)
    assert reloaded_raw["write_vtk"] is False
    assert "write_vtx" not in reloaded_raw

    # CLI --write-vtk cleanly overrides legacy v1 configs that define output.write_vtx.
    args = build_parser().parse_args(["--write-vtk"])
    with pytest.warns(DeprecationWarning, match="write_vtx"):
        overridden = parse_and_resolve_config(args=args, custom_cfg=_base(output__write_vtx=False))
    assert overridden["write_vtk"] is True
    assert "write_vtx" not in overridden

    # Conflicting output.write_vtk and output.write_vtx in the same raw config still fail.
    with pytest.raises(ValueError, match="Specify only one"):
        parse_and_resolve_config(custom_cfg=_base(output__write_vtk=True, output__write_vtx=False))

    # Deprecated CLI --write-vtx / --no-write-vtx maps to write_vtk with a DeprecationWarning.
    vtx_args = build_parser().parse_args(["--write-vtx"])
    with pytest.warns(DeprecationWarning, match="write_vtx"):
        cli_vtx = parse_and_resolve_config(args=vtx_args, custom_cfg=_base(output__write_vtk=False))
    assert cli_vtx["write_vtk"] is True
    assert "write_vtx" not in cli_vtx

    # Conflicting CLI --write-vtk and --no-write-vtx fail cleanly.
    conflict_args = build_parser().parse_args(["--write-vtk", "--no-write-vtx"])
    with pytest.raises(ValueError, match="Specify only one"):
        parse_and_resolve_config(args=conflict_args, custom_cfg=_base())


@pytest.mark.parametrize("value", ["false", 0, 1])
def test_structure_report_switch_is_strict(value):
    with pytest.raises(ValueError, match=r"structure_analysis.*true or false"):
        parse_and_resolve_config(custom_cfg=_base(postprocess__structure_analysis=value))


def test_structure_report_is_default_and_can_be_disabled():
    assert parse_and_resolve_config(custom_cfg=_base())["structure_analysis"] is True
    cfg = parse_and_resolve_config(custom_cfg=_base(postprocess__structure_analysis=False))
    assert cfg["structure_analysis"] is False


def test_unknown_section_key_suggests_correction():
    with pytest.raises(ValueError, match=r"Unknown key 'solver\.devcie'.*'device'"):
        flatten_config(_base(solver__devcie="cpu"))


def test_unknown_top_level_key_suggests_correction():
    with pytest.raises(ValueError, match=r"Unknown configuration key 'f_centre'.*'f_center'"):
        flatten_config({"f_centre": 1e6})


def test_duplicate_definition_is_rejected():
    cfg = _base()
    cfg["f_center"] = 2e6
    with pytest.raises(ValueError, match="defined twice"):
        flatten_config(cfg)


def test_section_must_be_mapping():
    with pytest.raises(ValueError, match="must be a mapping"):
        flatten_config({"solver": "explicit"})


def test_cli_overrides_take_precedence():
    args = argparse.Namespace(solver="implicit", device="cpu", cfl=0.25, no_postprocess=True)
    cfg = parse_and_resolve_config(custom_cfg=_base(), args=args)
    assert cfg["solver_type"] == "implicit"
    assert cfg["device"] == "cpu"
    assert cfg["CFL"] == 0.25
    assert cfg["run_postprocess"] is False


def test_halfspace_aliases():
    cfg = _base()
    cfg["mesh"]["ny_per_region"] = [8, 7]
    cfg["structure"] = {
        "mode": "plate_on_halfspace",
        "single_layer": dict(ALUMINUM),
        "substrate": {"thickness": 2e-3, "rho": 1000.0, "c": 1480.0, "material_model": "fluid"},
    }
    resolved = parse_and_resolve_config(custom_cfg=cfg)
    assert resolved["bottom_halfspace"]["c"] == 1480.0
    assert "substrate" not in resolved

    cfg["structure"]["bottom_halfspace"] = cfg["structure"]["substrate"]
    with pytest.raises(ValueError, match="only one of"):
        parse_and_resolve_config(custom_cfg=cfg)


def test_resolved_config_round_trips(tmp_path):
    """A dumped (provenance-carrying) configuration reloads and re-resolves."""
    cfg = parse_and_resolve_config(custom_cfg=_base())
    cfg["runtime"] = {"dt": 1e-9}
    cfg["load_y"] = 1e-3
    path = tmp_path / "simulation_config.yaml"
    dump_config(cfg, str(path))
    again = parse_and_resolve_config(str(path))
    assert again["runtime"]["dt"] == 1e-9
    for key in ("f_center", "device", "precision", "source_x", "single_layer"):
        assert again[key] == cfg[key]


def test_resolution_is_idempotent():
    once = parse_and_resolve_config(custom_cfg=_base())
    twice = parse_and_resolve_config(custom_cfg=copy.deepcopy(once))
    assert twice == once


@pytest.mark.parametrize("suffix", [".yaml", ".json"])
def test_dump_load_formats(tmp_path, suffix):
    path = tmp_path / f"cfg{suffix}"
    dump_config({"a": 1.5, "b": [1, 2], "c": True, "_internal": "dropped"}, str(path))
    assert load_config(str(path)) == {"a": 1.5, "b": [1, 2], "c": True}


def test_yaml_json_toml_resolve_identically(tmp_path):
    toml_text = """
[solver]
type = "explicit"
CFL = 0.8

[mesh]
nx = 3213
ny_per_region = [7]

[geometry]
sensing_length = 0.3
absorb_length = 0.1

[excitation]
source_type = "tone_burst"
n_cycles = 3
f_center = 1e6

[structure]
mode = "1_layer"

[structure.single_layer]
thickness = 1e-3
rho = 2700.0
E = 70e9
nu = 0.33
material_model = "isotropic"

[postprocess]
f_max = "2 MHz"
"""
    (tmp_path / "cfg.toml").write_text(toml_text, encoding="utf-8")
    base = _base(excitation__source_type="tone_burst", excitation__n_cycles=3)
    base["postprocess"] = {"f_max": "2 MHz"}
    dump_config(base, str(tmp_path / "cfg.yaml"))
    dump_config(base, str(tmp_path / "cfg.json"))
    resolved = [
        {
            k: v
            for k, v in parse_and_resolve_config(str(tmp_path / f"cfg{ext}")).items()
            if k[0] != "_"
        }
        for ext in (".toml", ".yaml", ".json")
    ]
    assert resolved[0] == resolved[1] == resolved[2]
    assert resolved[0]["n_cycles"] == 3 and resolved[0]["disp_f_max"] == pytest.approx(2e6)


def test_load_config_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(str(tmp_path / "missing.yaml"))
    bad = tmp_path / "cfg.ini"
    bad.write_text("x=1")
    with pytest.raises(ValueError, match="Unsupported"):
        load_config(str(bad))
    scalar = tmp_path / "cfg.yaml"
    scalar.write_text("42\n")
    with pytest.raises(TypeError, match="mapping"):
        load_config(str(scalar))


# ---------------------------------------------------------------------------
# Structure / material regions
# ---------------------------------------------------------------------------
def _structure(**kwargs):
    return structure_from_config({"structure_mode": kwargs.pop("mode", "1_layer"), **kwargs})


def test_unknown_region_field_suggests_correction():
    layer = dict(ALUMINUM, thicknes=1e-3)
    del layer["thickness"]
    with pytest.raises(ValueError, match=r"thicknes.*'thickness'"):
        _structure(single_layer=layer)


def test_missing_region_field_is_reported():
    layer = dict(ALUMINUM)
    del layer["rho"]
    with pytest.raises(ValueError, match="rho"):
        _structure(single_layer=layer)


def test_one_layer_mode_rejects_multiple_layers():
    with pytest.raises(ValueError, match="1_layer"):
        _structure(layers=[dict(ALUMINUM), dict(ALUMINUM)])


def test_viscous_tensor_requires_viscoelastic_model():
    layer = dict(ALUMINUM, Cv=[1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="viscoelastic"):
        _structure(single_layer=layer)


def test_absorb_depth_only_on_halfspaces():
    with pytest.raises(ValueError, match="absorb_depth"):
        _structure(single_layer=dict(ALUMINUM, absorb_depth=1e-4))


def test_material_model_is_inferred():
    layer = dict(ALUMINUM)
    del layer["material_model"]
    summary = _structure(single_layer=layer)
    assert summary["plate_layers"][0]["material_model"] == "isotropic"


def test_unknown_structure_mode():
    with pytest.raises(ValueError, match="mode"):
        _structure(mode="sandwich", single_layer=dict(ALUMINUM))


def test_anisotropic_layer_bounds_match_isotropic_equivalent():
    """An isotropic tensor entered as ``anisotropic`` gives the exact shear speed and a
    rigorous upper bound for the fastest speed (Kelvin eigenvalue bounds)."""
    E, nu, rho = ALUMINUM["E"], ALUMINUM["nu"], ALUMINUM["rho"]
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    tensor = [lam + 2 * mu, lam, 0.0, lam + 2 * mu, 0.0, mu]
    cfg = _base()
    cfg["structure"]["single_layer"] = {
        "thickness": 1e-3,
        "rho": rho,
        "material_model": "anisotropic",
        "C": tensor,
    }
    aniso = structure_from_config(parse_and_resolve_config(custom_cfg=cfg))["all_regions"][0]
    iso = structure_from_config(parse_and_resolve_config(custom_cfg=_base()))["all_regions"][0]
    assert aniso["c_T"] == pytest.approx(iso["c_T"], rel=1e-12)
    assert aniso["c_L"] >= iso["c_L"]
    assert np.allclose(aniso["C_mat"], aniso["C_mat"].T)


def test_readme_yaml_example_is_valid_config():
    """Complete README examples validate; labeled configuration fragments are not models."""
    import re
    from pathlib import Path

    import yaml

    readme = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```yaml\n(.*?)```", readme, flags=re.DOTALL)
    assert blocks, "Expected at least one ```yaml block in README.md"
    complete = [cfg for block in blocks if "solver" in (cfg := yaml.safe_load(block))]
    assert complete, "Expected at least one complete simulation configuration"
    for cfg in complete:
        resolved = parse_and_resolve_config(custom_cfg=cfg)
        assert resolved["structure_mode"] == cfg["structure"]["mode"]
        assert resolved["sensor_observable"] == cfg["sensors"]["observable"]


def test_sensor_placement_and_observable_compatibility_checked_at_config_time():
    """Incompatible sensor_region, sensor_y, and sensor_observable fail during config validation."""
    from wavesimfem.materials import preflight_estimate

    water = {"name": "water", "thickness": 1e-3, "rho": 1000.0, "c_sound": 1500.0}
    solid = dict(ALUMINUM, name="aluminum", thickness=1e-3)

    # Solid-solid stack: default sensor_y is top (aluminum), so sensor_region='bottom' cannot match
    two_solids = _base()
    two_solids["structure"] = {
        "mode": "N_layers",
        "layers": [dict(ALUMINUM, name="bottom", thickness=1e-3), solid],
    }
    two_solids["mesh"]["ny_per_region"] = [2, 2]
    two_solids.setdefault("sensors", {})["region"] = "bottom"
    with pytest.raises(ValueError, match="sensor_region 'bottom' does not contain or touch"):
        parse_and_resolve_config(custom_cfg=two_solids)

    # Even on an unvalidated raw dict, preflight_estimate must not misclassify empty candidates as pressure
    unvalidated = parse_and_resolve_config(custom_cfg=two_solids, validate_simulation=False)
    unvalidated.update(duration=1e-5, max_frequency=3e5, source_x=0.0, n_sensors=8)
    assert preflight_estimate(unvalidated, rank=1)["sensor_components_est"] == 2

    # Coupled water + solid: displacement inside water-only height fails immediately
    coupled = _base()
    coupled["structure"] = {"mode": "N_layers", "layers": [water, solid]}
    coupled["mesh"]["ny_per_region"] = [2, 2]
    coupled.setdefault("sensors", {}).update(sensor_y=0.5e-3, observable="displacement")
    with pytest.raises(ValueError, match="supports sensor_observable 'displacement'"):
        parse_and_resolve_config(custom_cfg=coupled)

    # Fluid-fluid interface with particle_velocity requires sensors.region
    two_fluids = _base()
    two_fluids["structure"] = {
        "mode": "N_layers",
        "layers": [water, dict(water, name="oil", rho=850.0, c_sound=1400.0)],
    }
    two_fluids["mesh"]["ny_per_region"] = [2, 2]
    two_fluids["excitation"] = {
        "f_center": 1e5,
        "source_kind": "acoustic_volume",
        "source_region": "water",
        "source_amplitude": 1.0,
    }
    two_fluids.setdefault("sensors", {}).update(sensor_y=1e-3, observable="particle_velocity")
    with pytest.raises(ValueError, match=r"requires sensors\.region"):
        parse_and_resolve_config(custom_cfg=two_fluids)


def test_yaml_mesh_frequency_unit_strings_and_cli_override(tmp_path):
    from types import SimpleNamespace

    cfg = _base()
    cfg["mesh"]["min_frequency"] = "200 kHz"
    cfg["mesh"]["max_frequency"] = "2 MHz"
    resolved = parse_and_resolve_config(custom_cfg=cfg)
    assert resolved["min_frequency"] == pytest.approx(2e5)
    assert resolved["max_frequency"] == pytest.approx(2e6)

    args = SimpleNamespace(
        solver=None,
        structure_mode=None,
        output=None,
        f_min=None,
        f_max=None,
        k_min=None,
        k_max=None,
        min_frequency=None,
        max_frequency=1.5e5,
        duration=None,
        dt=None,
        cfl=None,
        device=None,
        precision=None,
        usetex=None,
        no_postprocess=False,
    )
    overridden = parse_and_resolve_config(args=args, custom_cfg=cfg)
    assert overridden["max_frequency"] == pytest.approx(1.5e5)
    assert overridden["min_frequency"] is None

    bad = _base()
    bad["mesh"]["max_frequency"] = "2 mm"
    with pytest.raises(ValueError, match=r"mesh\.max_frequency"):
        parse_and_resolve_config(custom_cfg=bad)


def test_materials_reject_booleans_strings_and_allow_null_absorb_depth():
    from wavesimfem.materials import structure_from_config

    for key, val in (("rho", True), ("E", False), ("nu", True)):
        bad_iso = _base()
        bad_iso["structure"]["single_layer"] = dict(ALUMINUM, **{key: val})
        with pytest.raises(ValueError, match="must be a number"):
            structure_from_config(flatten_config(bad_iso))

    bad_voigt = _base()
    bad_voigt["structure"]["single_layer"] = {
        "name": "BadAniso",
        "thickness": 1e-3,
        "material_model": "anisotropic",
        "rho": 1600.0,
        "C": "900909",
    }
    with pytest.raises(ValueError, match=r"six (?:finite )?numbers"):
        structure_from_config(flatten_config(bad_voigt))

    bad_voigt["structure"]["single_layer"]["C"] = [1e10, True, 0.0, 1e10, 0.0, 1e10]
    with pytest.raises(ValueError, match="six finite numbers"):
        structure_from_config(flatten_config(bad_voigt))

    hs = _base()
    hs["structure"] = {
        "mode": "halfspace",
        "halfspace": {
            "name": "Steel",
            "thickness": 0.01,
            "absorb_depth": None,
            "material_model": "isotropic",
            "rho": 7850.0,
            "E": 210e9,
            "nu": 0.29,
        },
    }
    hs["mesh"]["ny_per_region"] = [10]
    summary = structure_from_config(flatten_config(hs))
    assert summary["bottom_halfspace"]["absorb_depth"] == pytest.approx(0.006)

    hs["structure"]["halfspace"]["absorb_depth"] = True
    with pytest.raises(ValueError, match="absorb_depth"):
        structure_from_config(flatten_config(hs))


def test_pathlike_inputs_supported_across_config_api(tmp_path):
    from wavesimfem.config import generate_template_config

    tpl_path = tmp_path / "tpl.yaml"
    generate_template_config(tpl_path)
    loaded = load_config(tpl_path)
    assert loaded["solver"]["type"] == "explicit"

    cfg_path = tmp_path / "custom.yaml"
    raw = _base()
    raw["output"] = {"output_dir": tmp_path / "out_dir"}
    dump_config(raw, cfg_path)
    resolved = parse_and_resolve_config(cfg_path)
    assert resolved["output_dir"] == str(tmp_path / "out_dir")


def test_right_boundary_auto_sensor_offset_tolerates_roundoff():
    # For a right-boundary acoustic source with absorb_length=0.05 and sensing_length=0.25,
    # last = 0.3 and 0.3 - 3 * 0.1 == -5.55e-17 in IEEE-754 float64, which clamps to 0.0.
    def _right_fluid(n_sensors: int) -> dict:
        cfg = _base()
        cfg["geometry"] = {"sensing_length": 0.25, "absorb_length": 0.05}
        cfg["structure"] = {
            "mode": "1_layer",
            "single_layer": {
                "thickness": 0.002,
                "rho": 1000.0,
                "c": 1500.0,
                "material_model": "fluid",
            },
        }
        cfg["excitation"] = {
            "f_center": 1e6,
            "source_kind": "acoustic_pressure",
            "source_amplitude": 1.0,
            "source_boundary": "right",
        }
        cfg["sensors"] = {
            "observable": "pressure",
            "n_sensors": n_sensors,
            "sensor_pitch": 0.1,
            "sensor_offset": None,
        }
        return cfg

    resolved = parse_and_resolve_config(custom_cfg=_right_fluid(4))
    assert resolved["source_x"] + resolved["sensor_offset"] == pytest.approx(0.0, abs=1e-15)

    # A genuinely oversized array must still be rejected.
    with pytest.raises(ValueError, match="must lie inside"):
        parse_and_resolve_config(custom_cfg=_right_fluid(5))


@pytest.mark.parametrize(
    "key,value",
    [
        ("mesh__file", "mesh.msh"),
        ("mesh__element_type", "triangle"),
        ("mesh__lumping", "hrz"),
        ("mesh__cad_units", "MM"),
        ("mesh__unit_scale", 1e-3),
        ("mesh__mesh_size", 1e-3),
        ("mesh__save_mesh", True),
        ("structure__mode", "custom_mesh"),
        (
            "structure__parametric",
            {"geometry": "plate_with_defect", "length": 0.1, "thickness": 0.01},
        ),
        ("structure__regions", [{"name": "plate", "rho": 2700.0, "E": 70e9, "nu": 0.33}]),
        ("sensors__points", [[0.1, 0.0]]),
        ("sensors__layout", {"type": "circle", "radius": 1e-3}),
        ("excitation__source_center", [0.01, 0.0]),
        ("excitation__source_orientation", "normal"),
        ("excitation__spatial_profile", "uniform"),
        ("absorbing_boundaries__type", "radial"),
        ("structure__cracks", [{"name": "slot"}]),
    ],
)
def test_layered_mesh_rejects_ignored_irregular_inputs(key, value):
    with pytest.raises(ValueError, match="irregular mesh"):
        parse_and_resolve_config(custom_cfg=_base(**{key: value}))


def test_newmark_gamma_matches_stepper_threshold():
    with pytest.raises(ValueError, match="Newmark"):
        parse_and_resolve_config(
            custom_cfg=_base(solver__type="implicit", solver__gamma=0.5 - 5e-13)
        )
    parse_and_resolve_config(
        custom_cfg=_base(solver__type="implicit", solver__gamma=0.6, solver__beta=0.3025)
    )


def test_flat_and_nested_explicit_implicit_tol_parity(tmp_path):
    """Flat and nested explicit configs must both reject explicit implicit_tol, while dump reload passes."""
    nested = _base(solver__type="explicit", solver__implicit_tol=1e-10)
    flat = {
        "solver_type": "explicit",
        "device": "cpu",
        "sensing_length": 0.02,
        "absorb_length": 0.005,
        "f_center": 1e6,
        "nx": 40,
        "ny_per_region": [4],
        "CFL": 0.8,
        "degree": 2,
        "structure_mode": "1_layer",
        "single_layer": {"thickness": 0.001, "rho": 2700.0, "E": 70e9, "nu": 0.33},
        "implicit_tol": 1e-10,
    }
    with pytest.raises(ValueError, match="implicit_tol"):
        parse_and_resolve_config(custom_cfg=nested)
    with pytest.raises(ValueError, match="implicit_tol"):
        parse_and_resolve_config(custom_cfg=flat)

    # Reloading a dumped resolved explicit config (which carries provenance keys) still succeeds
    resolved = parse_and_resolve_config(custom_cfg=_base(solver__type="explicit"))
    dumped = tmp_path / "resolved.yaml"
    dump_config(resolved, dumped)
    reloaded = parse_and_resolve_config(config_path=dumped)
    assert reloaded["solver_type"] == "explicit"


def test_source_amplitude_units_and_piston_rejection_on_body_sources():
    from wavesimfem.config import source_amplitude_units

    # Contract 4 unit matrix
    assert (
        source_amplitude_units(
            {
                "dimension": 3,
                "mesh_source": "layered",
                "source_kind": "acoustic_volume",
                "spatial_profile": "gaussian",
                "excitation_width": 0.002,
                "source_units": "s^-2",
            }
        )
        == "m^3/s^2"
    )
    assert (
        source_amplitude_units(
            {
                "dimension": 3,
                "mesh_source": "layered",
                "source_kind": "acoustic_volume",
                "spatial_profile": "uniform",
                "excitation_width": 0.002,
                "source_units": "s^-2",
            }
        )
        == "s^-2"
    )
    assert (
        source_amplitude_units(
            {
                "dimension": 2,
                "mesh_source": "layered",
                "source_kind": "acoustic_volume",
                "spatial_profile": "gaussian",
                "excitation_width": 0.002,
                "source_units": "s^-2",
            }
        )
        == "s^-2"
    )
    assert (
        source_amplitude_units(
            {
                "dimension": 2,
                "mesh_source": "parametric_defect",
                "source_kind": "acoustic_volume",
                "spatial_profile": "gaussian",
                "excitation_width": 0.002,
                "source_units": "s^-2",
            }
        )
        == "m^2/s^2"
    )
    assert (
        source_amplitude_units(
            {
                "dimension": 3,
                "mesh_source": "parametric_defect",
                "source_kind": "body_force",
                "spatial_profile": "uniform",
                "source_units": "N",
            }
        )
        == "N"
    )

    # Unstructured 3D piston profile rejected for both body_force and acoustic_volume
    for kind, region, extra_exc in (
        (
            "body_force",
            {"name": "plate", "material_model": "isotropic", "rho": 2700.0, "E": 70e9, "nu": 0.33},
            {"traction_max": 1.0e6},
        ),
        (
            "acoustic_volume",
            {"name": "water", "material_model": "acoustic_fluid", "rho": 1000.0, "c_fluid": 1500.0},
            {"source_amplitude": 1.0e6, "source_region": "water"},
        ),
    ):
        cfg = {
            "geometry": {"dimension": 3},
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu"},
            "structure": {
                "mode": "custom_mesh",
                "regions": [region],
                "parametric": {
                    "geometry": "plate_with_defect_3d",
                    "length": 0.02,
                    "width": 0.01,
                    "thickness": 0.004,
                    "h_mesh": 0.002,
                },
            },
            "mesh": {"source": "parametric_defect", "element_type": "tet", "degree": 1},
            "excitation": {
                "f_center": 250e3,
                "source_kind": kind,
                "spatial_profile": "piston",
                "piston_radius": 0.002,
                **extra_exc,
            },
            "sensors": {"points": [[0.01, 0.002, 0.005]]},
            "postprocess": {"run_postprocess": False},
        }
        with pytest.raises(ValueError, match="spatial_profile='piston'"):
            parse_and_resolve_config(custom_cfg=cfg)


@pytest.mark.ci
def test_poroelastic_periodic_pore_sources_explicit_options_and_zero_absorb_regressions():
    """Regressions for HIGH-4, HIGH-5, MED-2, and LOW-2 in config validation."""

    def _poro_3d(**overrides):
        cfg = {
            "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2e-6},
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.02,
                "absorb_length": 0.0,
                "sensing_width": 0.02,
                "absorb_width": 0.0,
            },
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "poro",
                    "thickness": 0.006,
                    "material_model": "poroelastic",
                    "phi": 0.4,
                    "alpha": 1.5,
                    "k0": 1e-10,
                    "rho_s": 2500.0,
                    "rho_f": 1000.0,
                    "eta": 1e-3,
                    "Kf": 2.2e9,
                    "K_grain": 36.0e9,
                    "Kb": 8.0e9,
                    "Ns": 5.0e9,
                },
            },
            "mesh": {"nx": 4, "nz": 4, "ny_per_region": [2], "degree": 2},
            "excitation": {
                "f_center": 200e3,
                "source_x": 0.01,
                "source_z": 0.01,
                "excitation_width": 0.004,
            },
            "sensors": {
                "observable": "pressure",
                "n_sensors": 2,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
                "sensor_y": 0.003,
                "sensor_z": 0.01,
            },
            "postprocess": {"run_postprocess": False},
        }
        for k, v in overrides.items():
            cfg[k] = v
        return cfg

    # HIGH-4: 3D periodic pore_boundaries invariants
    with pytest.raises(ValueError, match="periodic"):
        parse_and_resolve_config(custom_cfg=_poro_3d(pore_boundaries={"top": "periodic"}))
    # Cross-phase periodic mismatch (solid periodic, pore sealed)
    with pytest.raises(ValueError, match="periodic"):
        parse_and_resolve_config(
            custom_cfg=_poro_3d(
                solid_boundaries={"left": "periodic", "right": "periodic"},
                pore_boundaries={"left": "sealed", "right": "sealed"},
            )
        )
    # Non-zero sponge along periodic axis
    with pytest.raises(ValueError, match=r"absorb_length|sponge|periodic"):
        parse_and_resolve_config(
            custom_cfg=_poro_3d(
                geometry={
                    "dimension": 3,
                    "sensing_length": 0.02,
                    "absorb_length": 0.004,
                    "sensing_width": 0.02,
                    "absorb_width": 0.0,
                },
                solid_boundaries={"left": "periodic", "right": "periodic"},
                pore_boundaries={"left": "periodic", "right": "periodic"},
            )
        )
    # Odd nx with periodic x
    with pytest.raises(ValueError, match="even"):
        parse_and_resolve_config(
            custom_cfg=_poro_3d(
                mesh={"nx": 3, "nz": 4, "ny_per_region": [2], "degree": 2},
                solid_boundaries={"left": "periodic", "right": "periodic"},
                pore_boundaries={"left": "periodic", "right": "periodic"},
            )
        )
    # Valid 3D periodic both phases
    ok_per = parse_and_resolve_config(
        custom_cfg=_poro_3d(
            solid_boundaries={"left": "periodic", "right": "periodic"},
            pore_boundaries={"left": "periodic", "right": "periodic"},
        )
    )
    assert ok_per["pore_boundaries"]["left"] == "periodic"

    # HIGH-5: 3D pore_volume + piston rejected; pore_pressure/pore_flux require sealed face;
    # pore_pressure cannot intersect adjacent open face; valid 3D lateral pore_flux accepted.
    with pytest.raises(ValueError, match="piston"):
        parse_and_resolve_config(
            custom_cfg=_poro_3d(
                excitation={
                    "f_center": 200e3,
                    "source_kind": "pore_volume",
                    "source_amplitude": 1e3,
                    "spatial_profile": "piston",
                    "piston_radius": 0.002,
                    "source_x": 0.01,
                    "source_z": 0.01,
                }
            )
        )
    with pytest.raises(ValueError, match="sealed"):
        parse_and_resolve_config(
            custom_cfg=_poro_3d(
                pore_boundaries={"top": "open"},
                excitation={
                    "f_center": 200e3,
                    "source_kind": "pore_pressure",
                    "source_boundary": "top",
                    "source_amplitude": 1e3,
                    "source_x": 0.01,
                    "source_z": 0.01,
                },
            )
        )
    with pytest.raises(ValueError, match=r"open|adjacent|conflict"):
        parse_and_resolve_config(
            custom_cfg=_poro_3d(
                pore_boundaries={"top": "sealed", "left": "open"},
                excitation={
                    "f_center": 200e3,
                    "source_kind": "pore_pressure",
                    "source_boundary": "top",
                    "source_amplitude": 1e3,
                    "source_x": 0.01,
                    "source_z": 0.01,
                },
            )
        )
    with pytest.raises(ValueError, match="source_y"):
        parse_and_resolve_config(
            custom_cfg=_poro_3d(
                excitation={
                    "f_center": 200e3,
                    "source_kind": "pore_flux",
                    "source_boundary": "left",
                    "source_amplitude": 1e-3,
                    "source_y": 0.05,
                    "source_z": 0.01,
                }
            )
        )
    ok_lat = parse_and_resolve_config(
        custom_cfg=_poro_3d(
            excitation={
                "f_center": 200e3,
                "source_kind": "pore_flux",
                "source_boundary": "front",
                "source_amplitude": 1e-3,
                "source_x": 0.01,
                "source_y": 0.003,
            }
        )
    )
    assert ok_lat["source_boundary"] == "front"

    # MED-2: Reject rkl2_split, central_diff, and subcycling != 'off' on poroelastic
    for bad_solver in (
        {"type": "explicit", "CFL": 0.5, "integrator": "rkl2_split", "duration": 2e-6},
        {"type": "explicit", "CFL": 0.5, "integrator": "central_diff", "duration": 2e-6},
        {"type": "explicit", "CFL": 0.5, "subcycling": 2, "duration": 2e-6},
        {"type": "explicit", "CFL": 0.5, "subcycling": "auto", "duration": 2e-6},
    ):
        with pytest.raises(ValueError, match=r"poroelastic|integrator|subcycling"):
            parse_and_resolve_config(custom_cfg=_poro_3d(solver=bad_solver))

    # LOW-2: absorb_length == 0 allowed for 2D pure poroelastic, still rejected for 2D pure elastic
    poro_2d_no_abs = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 2e-6},
        "geometry": {"dimension": 2, "sensing_length": 0.02, "absorb_length": 0.0},
        "structure": _poro_3d()["structure"],
        "mesh": {"nx": 8, "ny_per_region": [2], "degree": 2},
        "excitation": {"f_center": 200e3, "source_x": 0.01},
        "sensors": {
            "observable": "pressure",
            "n_sensors": 2,
            "sensor_offset": 0.002,
            "sensor_pitch": 0.002,
            "sensor_y": 0.003,
        },
        "postprocess": {"run_postprocess": False},
    }
    res_p2 = parse_and_resolve_config(custom_cfg=poro_2d_no_abs)
    assert res_p2["absorb_length"] == 0.0
    with pytest.raises(ValueError, match="absorb_length"):
        parse_and_resolve_config(custom_cfg=_base(geometry__absorb_length=0.0))


def test_parametric_cracks_default_geometry_zero_length_and_unstructured_case_normalization() -> (
    None
):
    """Default parametric geometry allows cracks, zero-length cracks fail, and unstructured profile/orientation normalize."""
    base_param = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu"},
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
            "parametric": {"length": 0.02, "thickness": 0.004, "h_mesh": 0.002},
            "cracks": [{"name": "slit", "endpoints": [[0.008, 0.002], [0.012, 0.002]]}],
        },
        "mesh": {"source": "parametric_defect", "element_type": "triangle", "degree": 1},
        "excitation": {
            "f_center": 250e3,
            "spatial_profile": " Gaussian ",
            "source_orientation": " Normal ",
        },
        "sensors": {"points": [[0.01, 0.002]]},
    }
    res = parse_and_resolve_config(custom_cfg=base_param)
    assert res["spatial_profile"] == "gaussian"
    assert res["source_orientation"] == "normal"

    zero_crack = {
        **base_param,
        "structure": {
            **base_param["structure"],
            "cracks": [{"name": "bad", "endpoints": [[0.01, 0.002], [0.01, 0.002]]}],
        },
    }
    with pytest.raises(ValueError, match="distinct"):
        parse_and_resolve_config(custom_cfg=zero_crack)


@pytest.mark.ci
def test_parametric_none_defaults_3d_crack_guards_irregular_tags_and_figure_formats() -> None:
    """YAML null defaults in parametric/defect, 3D crack open_tips/conflict, bool degree/tag, padded figure_formats."""
    from wavesimfem.errors import ConfigError
    from wavesimfem.geometry_spec import parse_irregular_spec

    base_2d = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu"},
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
                "geometry": None,
                "length": 0.02,
                "thickness": 0.006,
                "h_mesh": None,
                "h_defect": None,
                "defect": {
                    "type": "hole",
                    "x_center": 0.01,
                    "y_center": None,
                    "radius": None,
                    "rx": 0.001,
                    "ry": None,
                },
            },
        },
        "mesh": {
            "source": "parametric_defect",
            "element_type": "triangle",
            "degree": 1,
            "mesh_size": 0.002,
        },
        "excitation": {"f_center": 250e3},
        "sensors": {"points": [[0.01, 0.002]]},
        "output": {"figure_formats": [" PNG ", " .pdf "]},
    }
    res = parse_and_resolve_config(custom_cfg=base_2d)
    assert res["figure_formats"] == ["png", "pdf"]
    assert (
        res["parametric"]["geometry"] is None
        or res["parametric"]["geometry"] == "plate_with_defect"
    )

    # 3D crack open_tips='start' and dual center+polygon rejected at validation time
    base_3d_crack = {
        "geometry": {"dimension": 3},
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu"},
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
                "geometry": None,
                "length": 0.02,
                "thickness": 0.006,
                "width": 0.02,
                "h_mesh": 0.003,
            },
            "cracks": [
                {
                    "name": "c3d",
                    "center": [0.01, 0.003, 0.01],
                    "radius": 0.002,
                    "open_tips": "start",
                }
            ],
        },
        "mesh": {"source": "parametric_defect", "element_type": "tet", "degree": 1},
        "excitation": {"f_center": 250e3},
        "sensors": {"points": [[0.01, 0.003, 0.01]]},
    }
    with pytest.raises(ValueError, match="for 3D cracks"):
        parse_and_resolve_config(custom_cfg=base_3d_crack)

    dual_crack = {
        **base_3d_crack,
        "structure": {
            **base_3d_crack["structure"],
            "cracks": [
                {
                    "name": "c_dual",
                    "center": [0.01, 0.003, 0.01],
                    "radius": 0.002,
                    "polygon": [[0.008, 0.003, 0.008], [0.012, 0.003, 0.008], [0.01, 0.003, 0.012]],
                }
            ],
        },
    }
    with pytest.raises(ConfigError, match="cannot specify both"):
        parse_and_resolve_config(custom_cfg=dual_crack)

    # parse_irregular_spec rejects bool degree and invalid physical_tag
    reg_ok = [{"name": "plate", "is_acoustic": False}]
    with pytest.raises(ValueError, match="degree must be an integer"):
        parse_irregular_spec(
            {
                "dimension": 2,
                "mesh_source": "parametric_defect",
                "element_type": "triangle",
                "degree": True,
                "parametric": {"length": 0.02, "thickness": 0.004},
                "sensor_points": [[0.01, 0.002]],
            },
            reg_ok,
        )
    for bad_tag in (True, 0, -5, 2**32):
        with pytest.raises(ConfigError, match="physical_tag"):
            parse_irregular_spec(
                {
                    "dimension": 2,
                    "mesh_source": "parametric_defect",
                    "element_type": "triangle",
                    "degree": 1,
                    "parametric": {"length": 0.02, "thickness": 0.004},
                    "sensor_points": [[0.01, 0.002]],
                },
                [{"name": "plate", "is_acoustic": False, "physical_tag": bad_tag}],
            )
