"""Tests for the single machine-readable config schema and generated template/docs (WS8.3)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from wavesimfem import config as cfg_mod
from wavesimfem import config_schema as cs

REPO = Path(__file__).resolve().parents[2]
GEN_SCRIPT = REPO / "tools" / "gen_config_docs.py"
CONFIGS_DIR = REPO / "configs"


@pytest.mark.ci
def test_gen_config_docs_check_passes() -> None:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, str(GEN_SCRIPT), "--check"],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


@pytest.mark.ci
def test_schema_drives_section_keys_defaults_and_templates() -> None:
    # Uniqueness of (section, key) and flat_key across CONFIG_SCHEMA
    sec_keys = [(s.section, s.key) for s in cs.CONFIG_SCHEMA]
    flat_keys = [s.flat_key for s in cs.CONFIG_SCHEMA]
    assert len(sec_keys) == len(set(sec_keys))
    assert len(flat_keys) == len(set(flat_keys))
    assert len(cs.CONFIG_SCHEMA) >= 120

    # config.py tables are derived directly from config_schema.py
    assert cfg_mod.SECTION_KEYS is cs.SECTION_KEYS
    assert cfg_mod.FLAT_KEYS is cs.FLAT_KEYS
    assert cfg_mod.DEFAULTS is cs.DEFAULTS
    assert cs.render_starter_template() == cfg_mod.TEMPLATE_CONFIG

    # Starter template resolves cleanly
    starter_raw = yaml.safe_load(cfg_mod.TEMPLATE_CONFIG)
    resolved_starter = cfg_mod.parse_and_resolve_config(custom_cfg=starter_raw)
    assert resolved_starter["nx"] == 640
    assert resolved_starter["ny_per_region"] == [6]
    assert resolved_starter["CFL"] == 0.8

    # Reference template matches generated output and resolves cleanly
    ref_text = (CONFIGS_DIR / "template.yaml").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert ref_text == cs.render_reference_template()
    resolved_ref = cfg_mod.parse_and_resolve_config(str(CONFIGS_DIR / "template.yaml"))
    assert resolved_ref["device"] == "cpu"
    assert resolved_ref["nx"] == 640


@pytest.mark.ci
def test_every_shipped_config_key_is_declared_in_schema() -> None:
    yaml_files = sorted(CONFIGS_DIR.glob("*.yaml"))
    assert len(yaml_files) >= 14

    top_level_allowed = set(cs.SECTION_KEYS) | set(cs.FLAT_KEYS)
    for yaml_path in yaml_files:
        raw = cfg_mod.load_config(yaml_path)
        for sec, val in raw.items():
            assert sec in top_level_allowed, f"{yaml_path.name}: undeclared top-level key {sec!r}"
            if sec in cs.SECTION_KEYS:
                assert isinstance(val, dict), f"{yaml_path.name}: section {sec!r} must be a dict"
                declared = set(cs.SECTION_KEYS[sec])
                unknown = set(val) - declared
                assert not unknown, f"{yaml_path.name}: undeclared keys in {sec}: {sorted(unknown)}"


@pytest.mark.ci
def test_schema_rejects_unknown_keys_and_parametric_typos() -> None:
    base = yaml.safe_load(cfg_mod.TEMPLATE_CONFIG)
    bad_solver = yaml.safe_load(cfg_mod.TEMPLATE_CONFIG)
    bad_solver["solver"]["bogus_option"] = 123
    with pytest.raises(ValueError, match=r"Unknown key 'solver\.bogus_option'"):
        cfg_mod.flatten_config(bad_solver)

    # structure.parametric unknown key rejected cleanly
    bad_param = {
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
                "geometry": "plate_with_defect",
                "length": 0.02,
                "thickness": 0.004,
                "h_mesh": 0.001,
                "bogus_param": 1.0,
            },
        },
        "mesh": {"source": "parametric_defect", "element_type": "triangle", "degree": 2},
        "excitation": {"f_center": 250e3},
        "sensors": {"points": [[0.01, 0.002]]},
    }
    with pytest.raises(ValueError, match="bogus_param"):
        cfg_mod.parse_and_resolve_config(custom_cfg=bad_param)

    assert base["solver"]["type"] == "explicit"


@pytest.mark.ci
def test_config_and_schema_modules_respect_g13_line_limit() -> None:
    for rel in ("src/wavesimfem/config.py", "src/wavesimfem/config_schema.py"):
        n_lines = len((REPO / rel).read_text(encoding="utf-8").splitlines())
        assert n_lines <= 1500, f"{rel} has {n_lines} lines (> 1500 G13 limit)"
