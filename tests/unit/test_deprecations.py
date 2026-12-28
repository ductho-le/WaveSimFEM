"""WS8.2 Deprecation registry and contract tests.

Maintains a single authoritative registry of every deprecated API, CLI flag,
config key, and legacy alias in ``wavesimfem``. Every active deprecation must:

1. Emit :class:`DeprecationWarning` with a clear replacement hint when invoked.
2. Produce the same behavior as its non-deprecated replacement.
3. Keep the non-deprecated replacement completely free of ``DeprecationWarning``.
4. Be accounted for by an AST scan of ``src/wavesimfem/`` so no new
   ``DeprecationWarning`` can be added without registering it here.
"""

from __future__ import annotations

import argparse
import ast
import copy
import warnings
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from wavesimfem.characterisation import PacketRecord, measure_packets
from wavesimfem.cli import build_parser
from wavesimfem.config import (
    CONFIG_SCHEMA,
    LEGACY_DISPERSION_KEYS,
    SCHEMA_BY_SECTION_KEY,
    load_config,
    parse_and_resolve_config,
    resolve_and_apply_config,
)
from wavesimfem.numerics import normalize_step_bound

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "wavesimfem"
BASE_2D_CONFIG = load_config(REPO_ROOT / "configs" / "01_plate_aluminum_lamb.yaml")


@dataclass(frozen=True)
class DeprecationEntry:
    """One registered ``DeprecationWarning``-emitting compatibility path."""

    entry_id: str
    source_relpath: str
    deprecated_item: str
    replacement: str
    expected_hint: str
    invoke_deprecated: Callable[[], Any]
    invoke_replacement: Callable[[], Any]


def _synthetic_3d_packet_inputs() -> dict[str, Any]:
    """Build a small deterministic 3-component packet trace for ``measure_packets``."""
    rng = np.linspace(0.0, 20.0e-6, 256, dtype=np.float64)
    positions = np.linspace(0.01, 0.03, 5, dtype=np.float64)
    c_g = 2500.0
    f0 = 5.0e5
    sigma_t = 1.5e-6
    ux = np.zeros((len(rng), len(positions)), dtype=np.float64)
    uy = np.zeros_like(ux)
    uz = np.zeros_like(ux)
    for j, x in enumerate(positions):
        t0 = 4.0e-6 + (x - positions[0]) / c_g
        env = np.exp(-0.5 * ((rng - t0) / sigma_t) ** 2)
        carrier = np.cos(2.0 * np.pi * f0 * (rng - t0))
        uy[:, j] = env * carrier
        ux[:, j] = 0.25 * env * carrier
        uz[:, j] = 0.1 * env * carrier
    return {
        "times": rng,
        "positions": positions,
        "ux": ux,
        "uy": uy,
        "uz": uz,
        "options": {"enabled": True, "component": "y"},
    }


def _invoke_config_write_vtx() -> bool:
    cfg = copy.deepcopy(BASE_2D_CONFIG)
    cfg.setdefault("output", {}).pop("write_vtk", None)
    cfg["output"]["write_vtx"] = True
    resolved = parse_and_resolve_config(custom_cfg=cfg)
    return bool(resolved["write_vtk"])


def _invoke_config_write_vtk() -> bool:
    cfg = copy.deepcopy(BASE_2D_CONFIG)
    cfg.setdefault("output", {})["write_vtk"] = True
    resolved = parse_and_resolve_config(custom_cfg=cfg)
    return bool(resolved["write_vtk"])


def _invoke_cli_write_vtx() -> bool:
    cfg = copy.deepcopy(BASE_2D_CONFIG)
    args = build_parser().parse_args(["--write-vtx"])
    assert isinstance(args, argparse.Namespace)
    resolved = parse_and_resolve_config(args=args, custom_cfg=cfg)
    return bool(resolved["write_vtk"])


def _invoke_cli_write_vtk() -> bool:
    cfg = copy.deepcopy(BASE_2D_CONFIG)
    args = build_parser().parse_args(["--write-vtk"])
    assert isinstance(args, argparse.Namespace)
    resolved = parse_and_resolve_config(args=args, custom_cfg=cfg)
    return bool(resolved["write_vtk"])


def _invoke_measure_packets_legacy_6tuple() -> tuple[dict[str, Any], int]:
    inputs = _synthetic_3d_packet_inputs()
    report, traces = measure_packets(**inputs, as_record=False)
    assert isinstance(traces, tuple)
    assert len(traces) == 6
    return report, len(traces)


def _invoke_measure_packets_record() -> tuple[dict[str, Any], int]:
    inputs = _synthetic_3d_packet_inputs()
    report, record = measure_packets(**inputs, as_record=True)
    assert isinstance(record, PacketRecord)
    assert record.uz is not None
    return report, 6


#: Authoritative registry of every ``DeprecationWarning`` site in ``src/wavesimfem/``.
DEPRECATION_REGISTRY: tuple[DeprecationEntry, ...] = (
    DeprecationEntry(
        entry_id="config_output_write_vtx",
        source_relpath="config.py",
        deprecated_item="output.write_vtx",
        replacement="output.write_vtk",
        expected_hint="write_vtk",
        invoke_deprecated=_invoke_config_write_vtx,
        invoke_replacement=_invoke_config_write_vtk,
    ),
    DeprecationEntry(
        entry_id="cli_write_vtx",
        source_relpath="config.py",
        deprecated_item="--write-vtx",
        replacement="--write-vtk",
        expected_hint="--write-vtk",
        invoke_deprecated=_invoke_cli_write_vtx,
        invoke_replacement=_invoke_cli_write_vtk,
    ),
    DeprecationEntry(
        entry_id="measure_packets_6tuple",
        source_relpath="characterisation.py",
        deprecated_item="measure_packets(..., uz=..., as_record=False)",
        replacement="measure_packets(..., uz=..., as_record=True)",
        expected_hint="as_record=True",
        invoke_deprecated=_invoke_measure_packets_legacy_6tuple,
        invoke_replacement=_invoke_measure_packets_record,
    ),
)


def _scan_deprecation_warning_calls(src_root: Path) -> Counter[str]:
    """Count ``warnings.warn(..., DeprecationWarning)`` calls per relative source file."""
    counts: Counter[str] = Counter()
    for path in sorted(src_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(src_root).as_posix()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func_name = ast.unparse(node.func)
            if not (func_name == "warn" or func_name.endswith(".warn")):
                continue
            has_dep = any(
                isinstance(arg, ast.Name) and arg.id == "DeprecationWarning" for arg in node.args
            ) or any(
                kw.arg == "category"
                and isinstance(kw.value, ast.Name)
                and kw.value.id == "DeprecationWarning"
                for kw in node.keywords
            )
            if has_dep:
                counts[rel] += 1
    return counts


@pytest.mark.ci
def test_every_deprecation_warning_site_is_registered() -> None:
    """Every ``DeprecationWarning`` call in ``src/wavesimfem/`` must appear in ``DEPRECATION_REGISTRY``."""
    discovered = _scan_deprecation_warning_calls(SRC_ROOT)
    registered = Counter(entry.source_relpath for entry in DEPRECATION_REGISTRY)
    assert discovered == registered, (
        "DeprecationWarning site inventory drifted from DEPRECATION_REGISTRY: "
        f"discovered={dict(discovered)} vs registered={dict(registered)}"
    )


@pytest.mark.ci
@pytest.mark.parametrize("entry", DEPRECATION_REGISTRY, ids=lambda e: e.entry_id)
def test_deprecated_item_warns_and_replacement_is_clean(entry: DeprecationEntry) -> None:
    """Each deprecated entry emits ``DeprecationWarning`` with its replacement hint; replacement is clean."""
    with warnings.catch_warnings(record=True) as dep_caught:
        warnings.simplefilter("always", DeprecationWarning)
        dep_result = entry.invoke_deprecated()

    dep_warnings = [w for w in dep_caught if issubclass(w.category, DeprecationWarning)]
    assert dep_warnings, (
        f"Deprecated item {entry.deprecated_item!r} did not emit DeprecationWarning"
    )
    assert any(entry.expected_hint in str(w.message) for w in dep_warnings), (
        f"DeprecationWarning for {entry.deprecated_item!r} must mention replacement "
        f"{entry.expected_hint!r}; got {[str(w.message) for w in dep_warnings]}"
    )

    with warnings.catch_warnings(record=True) as rep_caught:
        warnings.simplefilter("always", DeprecationWarning)
        rep_result = entry.invoke_replacement()

    rep_warnings = [w for w in rep_caught if issubclass(w.category, DeprecationWarning)]
    assert not rep_warnings, (
        f"Non-deprecated replacement {entry.replacement!r} unexpectedly emitted "
        f"DeprecationWarning: {[str(w.message) for w in rep_warnings]}"
    )
    assert dep_result == rep_result


@pytest.mark.ci
def test_conflicting_write_vtx_and_write_vtk_raises() -> None:
    """Supplying contradictory ``write_vtx`` and ``write_vtk`` values must raise ``ValueError``."""
    cfg = copy.deepcopy(BASE_2D_CONFIG)
    cfg.setdefault("output", {})["write_vtk"] = False
    cfg["output"]["write_vtx"] = True
    with pytest.raises(ValueError, match="write_vtx"):
        parse_and_resolve_config(custom_cfg=cfg)

    args = build_parser().parse_args(["--no-write-vtk", "--write-vtx"])
    with pytest.raises(ValueError, match="write-vtx"):
        parse_and_resolve_config(args=args, custom_cfg=copy.deepcopy(BASE_2D_CONFIG))


@pytest.mark.ci
def test_matching_write_vtk_and_write_vtx_in_yaml_emits_deprecation_warning() -> None:
    """Matching output.write_vtx alongside output.write_vtk in YAML must still emit DeprecationWarning."""
    cfg = copy.deepcopy(BASE_2D_CONFIG)
    cfg.setdefault("output", {})["write_vtk"] = True
    cfg["output"]["write_vtx"] = True
    with pytest.warns(DeprecationWarning, match="write_vtx"):
        resolved = parse_and_resolve_config(custom_cfg=cfg)
    assert resolved["write_vtk"] is True
    assert "write_vtx" not in resolved


@pytest.mark.ci
def test_schema_deprecated_keys_and_legacy_aliases_map_to_canonical() -> None:
    """Every deprecated schema key and legacy alias resolves identically to its canonical form."""
    deprecated_specs = [spec for spec in CONFIG_SCHEMA if spec.deprecated]
    deprecated_names = {f"{spec.section}.{spec.key}" for spec in deprecated_specs}
    assert deprecated_names == {
        "output.write_vtx",
        "postprocess.f_min_disp_MHz",
        "postprocess.f_max_disp_MHz",
        "postprocess.k_min_disp",
        "postprocess.k_max_disp",
    }
    for spec in deprecated_specs:
        assert spec.alias_of is not None, f"Deprecated key {spec.section}.{spec.key} lacks alias_of"
        target_sec, target_key = spec.alias_of.split(".", 1)
        assert (target_sec, target_key) in SCHEMA_BY_SECTION_KEY

    # Legacy step_bound="lanczos" -> canonical "certified" (API and CLI)
    assert normalize_step_bound("lanczos") == "certified"
    assert normalize_step_bound("certified") == "certified"
    cli_args = build_parser().parse_args(["--step-bound", "lanczos"])
    assert cli_args.step_bound == "certified"

    # Legacy dispersion keys map to canonical SI keys and conflict if both are set
    cfg_legacy = copy.deepcopy(BASE_2D_CONFIG)
    cfg_legacy["postprocess"] = {
        "run_postprocess": True,
        "f_min_disp_MHz": 0.1,
        "f_max_disp_MHz": 2.0,
        "k_min_disp": 0.0,
        "k_max_disp": 4.0,
    }
    cfg_canon = copy.deepcopy(BASE_2D_CONFIG)
    cfg_canon["postprocess"] = {
        "run_postprocess": True,
        "f_min": "0.1 MHz",
        "f_max": "2.0 MHz",
        "k_min": 0.0,
        "k_max": "4.0 rad/mm",
    }
    res_legacy = parse_and_resolve_config(custom_cfg=cfg_legacy)
    res_canon = parse_and_resolve_config(custom_cfg=cfg_canon)
    for flat_key, _ in LEGACY_DISPERSION_KEYS.values():
        assert res_legacy[flat_key] == pytest.approx(res_canon[flat_key], rel=1e-12, abs=0.0)

    cfg_conflict = copy.deepcopy(cfg_legacy)
    cfg_conflict["postprocess"]["f_max"] = "2.0 MHz"
    with pytest.raises(ValueError, match="f_max_disp_MHz"):
        parse_and_resolve_config(custom_cfg=cfg_conflict)

    # Backward-compatibility function alias
    assert resolve_and_apply_config is parse_and_resolve_config
