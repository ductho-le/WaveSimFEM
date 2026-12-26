"""Public API surface freeze and dataclass positional-order contract tests (WS8.1)."""

from __future__ import annotations

import dataclasses
import difflib
import importlib
import re
from pathlib import Path

import pytest

import wavesimfem
import wavesimfem.matrix_free as mf

REPO_ROOT = Path(__file__).resolve().parents[1]
API_SURFACE_PATH = REPO_ROOT / "tests" / "fixtures" / "api_surface.txt"

_DC_LINE_RE = re.compile(
    r"^(?P<qname>[A-Za-z0-9_.]+): positional=\((?P<pos>[^)]*)\)(?: \| kw_only=\((?P<kw>[^)]*)\))?$"
)


def _load_gen_module():
    """Import ``tools/gen_api_surface.py`` without requiring ``tools`` to be installed."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_wavesimfem_gen_api_surface", REPO_ROOT / "tools" / "gen_api_surface.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.ci
def test_api_surface_matches_frozen_snapshot() -> None:
    """Regenerated public API surface matches ``tests/fixtures/api_surface.txt`` byte-for-byte."""
    assert API_SURFACE_PATH.is_file(), (
        f"Missing {API_SURFACE_PATH}; run `python tools/gen_api_surface.py`."
    )
    gen = _load_gen_module()
    expected = API_SURFACE_PATH.read_text(encoding="utf-8")
    actual = gen.render_api_surface()
    if actual != expected:
        diff = "".join(
            difflib.unified_diff(
                expected.splitlines(keepends=True),
                actual.splitlines(keepends=True),
                fromfile="tests/fixtures/api_surface.txt (frozen)",
                tofile="rendered (live)",
                n=2,
            )
        )
        pytest.fail(
            "Public API surface drifted from tests/fixtures/api_surface.txt! "
            "If intentional, update tests/fixtures/api_surface.txt via `python tools/gen_api_surface.py`.\n"
            + diff[:4000]
        )


@pytest.mark.ci
def test_all_exports_resolvable_and_complete() -> None:
    """Every symbol in ``wavesimfem.__all__`` and ``wavesimfem.matrix_free.__all__`` resolves cleanly."""
    for mod_name, mod in (("wavesimfem", wavesimfem), ("wavesimfem.matrix_free", mf)):
        exports = list(mod.__all__)
        assert len(exports) == len(set(exports)), f"Duplicate entries in {mod_name}.__all__"
        for name in exports:
            assert hasattr(mod, name), f"{mod_name}.__all__ lists missing symbol {name!r}"
            _ = getattr(mod, name)

    # Top-level __all__ must match lazy _EXPORTS map plus __version__
    assert set(wavesimfem.__all__) == set(wavesimfem._EXPORTS) | {"__version__"}


@pytest.mark.ci
def test_public_dataclass_positional_field_order_frozen() -> None:
    """Every public dataclass preserves its frozen positional field order from ``tests/fixtures/api_surface.txt``."""
    lines = API_SURFACE_PATH.read_text(encoding="utf-8").splitlines()
    in_section = False
    frozen_dcs: dict[str, tuple[list[str], list[str]]] = {}
    for line in lines:
        if line.startswith("[public_dataclasses.positional_fields]"):
            in_section = True
            continue
        if in_section:
            if not line.strip() or line.startswith("["):
                break
            m = _DC_LINE_RE.match(line.strip())
            assert m is not None, f"Unparseable dataclass freeze line: {line!r}"
            pos = [s.strip() for s in m.group("pos").split(",") if s.strip()]
            kw = [s.strip() for s in (m.group("kw") or "").split(",") if s.strip()]
            frozen_dcs[m.group("qname")] = (pos, kw)

    gen = _load_gen_module()
    live_dcs = gen.collect_public_dataclasses()
    assert set(frozen_dcs) == set(live_dcs), (
        f"Public dataclass set changed: added={set(live_dcs) - set(frozen_dcs)}, "
        f"removed={set(frozen_dcs) - set(live_dcs)}"
    )

    for qname, cls in live_dcs.items():
        expected_pos, expected_kw = frozen_dcs[qname]
        live_pos = [
            f.name for f in dataclasses.fields(cls) if f.init and not getattr(f, "kw_only", False)
        ]
        live_kw = [
            f.name for f in dataclasses.fields(cls) if f.init and getattr(f, "kw_only", False)
        ]
        assert live_pos == expected_pos, (
            f"{qname} positional dataclass fields changed!\n"
            f"  frozen: {expected_pos}\n"
            f"  live:   {live_pos}"
        )
        assert live_kw == expected_kw, (
            f"{qname} kw_only dataclass fields changed!\n"
            f"  frozen: {expected_kw}\n"
            f"  live:   {live_kw}"
        )
        # Ensure module resolution stays consistent
        mod_path, attr = qname.rsplit(".", 1)
        assert getattr(importlib.import_module(mod_path), attr) is cls
