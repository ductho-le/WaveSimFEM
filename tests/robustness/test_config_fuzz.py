"""Hypothesis configuration fuzzing suite for ``parse_and_resolve_config`` and ``build_problem``.

Contract under test:
  1. Every mutated or schema-generated configuration MUST either resolve cleanly via
     ``parse_and_resolve_config(custom_cfg=...)`` OR raise ``ValueError``. Any other
     exception type (``TypeError``, ``AttributeError``, ``KeyError``, ``IndexError``,
     ``ZeroDivisionError``, ``OverflowError``, ``RuntimeError``, etc.) fails immediately.
  2. Every tiny bounded configuration that DOES pass ``parse_and_resolve_config`` MUST
     NOT crash inside ``build_problem(resolved)`` with an unexpected exception.

Zero bypasses / zero xfails are tolerated.
"""

from __future__ import annotations

import copy
import warnings
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from tests.robustness._strategies import (
    SHIPPED_CONFIG_NAMES,
    SHIPPED_CONFIGS,
    exception_signature,
    mutated_shipped_config,
    structured_schema_config,
    tiny_layered_mutated_config,
)

from wavesimfem.config import SECTION_KEYS, parse_and_resolve_config
from wavesimfem.solvers import build_problem


def _assert_parse_contract(cfg: dict[str, Any], context: str) -> dict[str, Any] | None:
    """Assert ``parse_and_resolve_config`` either succeeds or raises ``ValueError``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            return parse_and_resolve_config(custom_cfg=cfg)
        except ValueError:
            return None
        except Exception as exc:
            sig = exception_signature(exc)
            pytest.fail(
                f"Unexpected {type(exc).__name__} in parse_and_resolve_config ({context}) "
                f"at {sig[1]}:{sig[2]}: {exc!r}"
            )


def _assert_build_contract(resolved: dict[str, Any], context: str) -> None:
    """Assert ``build_problem`` does not crash with an unexpected exception on bounded meshes."""
    if resolved.get("mesh_source") != "layered":
        return
    nx = int(resolved.get("nx") or 0)
    nz = int(resolved.get("nz") or 1)
    ny_list = resolved.get("ny_per_region") or []
    deg = int(resolved.get("degree") or 2)
    if nx > 6 or nz > 4 or deg > 3 or any(int(n) > 3 for n in ny_list):
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            build_problem(resolved)
        except ValueError:
            return
        except Exception as exc:
            sig = exception_signature(exc)
            pytest.fail(
                f"Unexpected {type(exc).__name__} in build_problem ({context}) "
                f"at {sig[1]}:{sig[2]}: {exc!r}"
            )


# ---------------------------------------------------------------------------
# Fast deterministic contract checks (CI)
# ---------------------------------------------------------------------------
@pytest.mark.ci
@pytest.mark.parametrize("cfg_name", SHIPPED_CONFIG_NAMES)
def test_every_shipped_yaml_resolves_cleanly(cfg_name: str) -> None:
    """Every shipped ``configs/*.yaml`` resolves cleanly without modification."""
    resolved = parse_and_resolve_config(custom_cfg=copy.deepcopy(SHIPPED_CONFIGS[cfg_name]))
    assert isinstance(resolved, dict)
    assert resolved["dimension"] in (2, 3)


@pytest.mark.ci
def test_unknown_keys_rejected_with_value_error() -> None:
    """Unknown keys at top-level, every section, materials, parametric, and boundaries raise ValueError."""
    base_layered = copy.deepcopy(SHIPPED_CONFIGS["01_plate_aluminum_lamb.yaml"])
    # Top-level unknown key
    c = copy.deepcopy(base_layered)
    c["nonexistent_top_key"] = 123
    with pytest.raises(ValueError, match="Unknown configuration key"):
        parse_and_resolve_config(custom_cfg=c)

    # Unknown key in every section of SECTION_KEYS
    for section in SECTION_KEYS:
        c = copy.deepcopy(base_layered)
        if not isinstance(c.get(section), dict):
            c[section] = {}
        c[section]["__bogus_section_key__"] = 1
        with pytest.raises(ValueError, match="Unknown key"):
            parse_and_resolve_config(custom_cfg=c)

    # Unknown key in structure.single_layer
    c = copy.deepcopy(base_layered)
    c["structure"]["single_layer"]["__bogus_mat_key__"] = 1.0
    with pytest.raises(ValueError, match="unknown field"):
        parse_and_resolve_config(custom_cfg=c)

    # Unknown key in structure.layers[0]
    c = copy.deepcopy(SHIPPED_CONFIGS["05_layers_bone_qus.yaml"])
    c["structure"]["layers"][0]["__bogus_layer_key__"] = 1.0
    with pytest.raises(ValueError, match="unknown field"):
        parse_and_resolve_config(custom_cfg=c)

    # Unknown key in structure.regions[0] and structure.parametric
    c = copy.deepcopy(SHIPPED_CONFIGS["10_cylinder_faran_scattering.yaml"])
    c["structure"]["regions"][0]["__bogus_region_key__"] = 1.0
    with pytest.raises(ValueError, match="unknown field"):
        parse_and_resolve_config(custom_cfg=c)

    c = copy.deepcopy(SHIPPED_CONFIGS["10_cylinder_faran_scattering.yaml"])
    c["structure"]["parametric"]["__bogus_parametric_key__"] = 1.0
    with pytest.raises(ValueError, match=r"Unknown structure\.parametric key"):
        parse_and_resolve_config(custom_cfg=c)


@pytest.mark.ci
@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("solver", "record_energy"),
        ("solver", "cuda_graphs"),
        ("output", "write_vtk"),
        ("output", "quick_plot"),
        ("output", "compress_output"),
        ("output", "usetex"),
        ("postprocess", "run_postprocess"),
        ("postprocess", "structure_analysis"),
        ("postprocess", "lamb_modes"),
    ],
)
@pytest.mark.parametrize("bad_bool", ["true", "false", "True", "False"])
def test_bools_as_strings_rejected_with_value_error(section: str, key: str, bad_bool: str) -> None:
    """YAML string booleans ('true'/'false') must raise ValueError, never silently coerce."""
    c = copy.deepcopy(SHIPPED_CONFIGS["01_plate_aluminum_lamb.yaml"])
    c.setdefault(section, {})[key] = bad_bool
    with pytest.raises(ValueError):
        parse_and_resolve_config(custom_cfg=c)


@pytest.mark.ci
@pytest.mark.parametrize("bad_float", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("solver", "CFL"),
        ("solver", "time_factor"),
        ("geometry", "sensing_length"),
        ("geometry", "absorb_length"),
        ("excitation", "f_center"),
        ("excitation", "traction_max"),
        ("excitation", "excitation_width"),
        ("absorbing_boundaries", "alpha"),
        ("absorbing_boundaries", "beta"),
    ],
)
def test_nan_and_inf_floats_rejected_with_value_error(
    section: str, key: str, bad_float: float
) -> None:
    """NaN and +/-inf floats must raise ValueError across numeric fields."""
    c = copy.deepcopy(SHIPPED_CONFIGS["01_plate_aluminum_lamb.yaml"])
    c.setdefault(section, {})[key] = bad_float
    with pytest.raises(ValueError):
        parse_and_resolve_config(custom_cfg=c)


@pytest.mark.ci
def test_contradictory_combos_rejected_with_value_error() -> None:
    """Contradictory 2D/3D, solver/engine, boundary, and source/observable combos raise ValueError."""
    # 2D config with 3D-only geometry key
    c = copy.deepcopy(SHIPPED_CONFIGS["01_plate_aluminum_lamb.yaml"])
    c["geometry"]["sensing_width"] = 0.02
    with pytest.raises(ValueError, match="dimension=3"):
        parse_and_resolve_config(custom_cfg=c)

    # 3D config with periodic boundary and non-zero sponge
    c = copy.deepcopy(SHIPPED_CONFIGS["11_plate_3d_aluminum_lamb_sh.yaml"])
    c["solid_boundaries"] = {"left": "periodic", "right": "periodic"}
    with pytest.raises(ValueError, match="absorb_length == 0"):
        parse_and_resolve_config(custom_cfg=c)

    # Implicit solver with explicit-only engine / integrator / subcycling
    for key, val in [("engine", "matrix_free"), ("integrator", "central_diff"), ("subcycling", 2)]:
        c = copy.deepcopy(SHIPPED_CONFIGS["01_plate_aluminum_lamb.yaml"])
        c["solver"]["type"] = "implicit"
        c["solver"][key] = val
        with pytest.raises(ValueError):
            parse_and_resolve_config(custom_cfg=c)

    # Acoustic source / pressure observable on pure solid plate
    c = copy.deepcopy(SHIPPED_CONFIGS["01_plate_aluminum_lamb.yaml"])
    c["excitation"]["source_kind"] = "acoustic_pressure"
    c["excitation"]["source_amplitude"] = 1.0
    with pytest.raises(ValueError, match="acoustic fluid"):
        parse_and_resolve_config(custom_cfg=c)

    c = copy.deepcopy(SHIPPED_CONFIGS["01_plate_aluminum_lamb.yaml"])
    c["sensors"]["observable"] = "pressure"
    with pytest.raises(ValueError, match="acoustic fluid"):
        parse_and_resolve_config(custom_cfg=c)


# ---------------------------------------------------------------------------
# Hypothesis Fuzz Variants: CI (~200 examples, deterministic, fast)
# ---------------------------------------------------------------------------
@pytest.mark.ci
@settings(
    max_examples=200,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)
@given(sample=mutated_shipped_config(max_mutations=4))
def test_fuzz_shipped_configs_ci(sample: tuple[str, dict[str, Any]]) -> None:
    """CI fuzzer (200 examples, honours --hypothesis-seed) over mutated shipped ``configs/*.yaml``."""
    name, cfg = sample
    _assert_parse_contract(cfg, f"shipped:{name}")


@pytest.mark.ci
@settings(
    max_examples=200,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)
@given(cfg=structured_schema_config())
def test_fuzz_structured_schema_ci(cfg: dict[str, Any]) -> None:
    """CI fuzzer (200 examples, honours --hypothesis-seed) over structured schema-generated configs."""
    _assert_parse_contract(cfg, "structured_schema")


@pytest.mark.ci
@settings(
    max_examples=60,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)
@given(sample=tiny_layered_mutated_config())
def test_fuzz_build_problem_ci(sample: tuple[str, dict[str, Any]]) -> None:
    """CI fuzzer verifying bounded configs that parse cleanly do not crash in ``build_problem``."""
    name, cfg = sample
    resolved = _assert_parse_contract(cfg, f"build_ci:{name}")
    if resolved is not None:
        _assert_build_contract(resolved, f"build_ci:{name}")


# ---------------------------------------------------------------------------
# Hypothesis Fuzz Variants: Slow (10,000 examples, deep hunt)
# ---------------------------------------------------------------------------
@pytest.mark.slow
@settings(
    max_examples=10_000,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)
@given(
    source_is_shipped=st.booleans(),
    data=st.data(),
)
def test_fuzz_config_10k(source_is_shipped: bool, data: st.DataObject) -> None:
    """Deep fuzzer (10,000 examples, honours --hypothesis-seed) over shipped YAMLs + schema."""
    if source_is_shipped:
        name, cfg = data.draw(mutated_shipped_config(max_mutations=5))
        _assert_parse_contract(cfg, f"10k_shipped:{name}")
    else:
        cfg = data.draw(structured_schema_config())
        _assert_parse_contract(cfg, "10k_structured")


@pytest.mark.slow
@settings(
    max_examples=400,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)
@given(sample=tiny_layered_mutated_config())
def test_fuzz_build_problem_slow(sample: tuple[str, dict[str, Any]]) -> None:
    """Deep fuzzer (400 examples, honours --hypothesis-seed) checking parse -> build_problem."""
    name, cfg = sample
    resolved = _assert_parse_contract(cfg, f"build_slow:{name}")
    if resolved is not None:
        _assert_build_contract(resolved, f"build_slow:{name}")


@pytest.mark.ci
def test_fuzz_settings_do_not_hardcode_derandomize() -> None:
    """Hypothesis fuzz tests must not hardcode derandomize=True so --hypothesis-seed takes effect."""
    import inspect

    for fn in (
        test_fuzz_shipped_configs_ci,
        test_fuzz_structured_schema_ci,
        test_fuzz_build_problem_ci,
        test_fuzz_config_10k,
        test_fuzz_build_problem_slow,
    ):
        assert getattr(fn, "_hypothesis_internal_settings_applied", False)
        assert "derandomize=True" not in inspect.getsource(fn)
