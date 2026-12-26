"""Generate or verify the frozen public API surface snapshot (`tests/fixtures/api_surface.txt`).

Introspects ``wavesimfem.__all__``, ``wavesimfem.matrix_free.__all__``, and every
public dataclass (exported or referenced by exported APIs), emitting deterministic
sorted text covering names, signatures, exception bases, public methods, and
positional dataclass field order.

Usage:
    python tools/gen_api_surface.py            # write tests/fixtures/api_surface.txt
    python tools/gen_api_surface.py --check    # exit non-zero on drift
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import inspect
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "tests" / "fixtures" / "api_surface.txt"

# Nested / submodule public dataclasses used by exported functions & models whose
# positional field order is part of the backward-compatibility contract (WS8.1/8.5).
EXTRA_PUBLIC_DATACLASSES: tuple[tuple[str, str], ...] = (
    ("wavesimfem.characterisation", "PacketRecord"),
    ("wavesimfem.geometry_spec", "BoundarySpec"),
    ("wavesimfem.geometry_spec", "CrackSpec"),
    ("wavesimfem.geometry_spec", "PhysicalRegionSpec"),
    ("wavesimfem.geometry_spec", "SensorLayoutSpec"),
    ("wavesimfem.geometry_spec", "SpongeSpec"),
    ("wavesimfem.materials", "MeshLayout"),
    ("wavesimfem.meshing", "MeshQualityReport"),
    ("wavesimfem.unstructured_ops", "UnstructuredLayout"),
)

# Constants whose runtime value is intentionally omitted from the frozen text
# (e.g. package version string changes on every release).
_VALUE_EXCLUDED_CONSTANTS = frozenset({"__version__"})

_HEX_ADDR_RE = re.compile(r" at 0x[0-9a-fA-F]+>")


def _normalize_repr(text: str) -> str:
    """Normalize runtime- or platform-dependent substrings in signature/annotation reprs."""
    text = _HEX_ADDR_RE.sub(">", text)
    # Normalize WindowsPath / PosixPath class names if ever present in defaults
    text = text.replace("WindowsPath(", "Path(").replace("PosixPath(", "Path(")
    return text


def _format_signature(obj: Any) -> str:
    """Return a deterministic string representation of ``inspect.signature(obj)``."""
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return "(...)"
    return _normalize_repr(str(sig))


def _format_dataclass_fields(cls: type[Any]) -> list[str]:
    """Return ordered positional/keyword-only field lines for a dataclass."""
    lines: list[str] = []
    for idx, fld in enumerate(dataclasses.fields(cls)):
        if fld.default is not dataclasses.MISSING:
            default_tag = f" = {_normalize_repr(repr(fld.default))}"
        elif fld.default_factory is not dataclasses.MISSING:
            fac_name = getattr(fld.default_factory, "__name__", repr(fld.default_factory))
            default_tag = f" = <factory:{fac_name}>"
        else:
            default_tag = ""
        kw_tag = " [kw_only]" if getattr(fld, "kw_only", False) else ""
        init_tag = "" if fld.init else " [init=False]"
        type_str = _normalize_repr(str(fld.type))
        lines.append(f"  field[{idx}]: {fld.name}: {type_str}{default_tag}{kw_tag}{init_tag}")
    return lines


def _format_class_entry(name: str, cls: type[Any]) -> list[str]:
    bases = [b.__name__ for b in cls.__bases__ if b is not object]
    base_str = f"({', '.join(bases)})" if bases else ""
    is_dc = dataclasses.is_dataclass(cls)
    if is_dc:
        params = getattr(cls, "__dataclass_params__", None)
        frozen = bool(getattr(params, "frozen", False))
        dc_tag = f" [dataclass frozen={frozen}]"
    else:
        dc_tag = ""
    if issubclass(cls, BaseException) and "__init__" not in cls.__dict__:
        lines = [f"class {name}{base_str}: [exception]"]
    else:
        lines = [f"class {name}{base_str}{dc_tag}: {_format_signature(cls)}"]
    if is_dc:
        lines.extend(_format_dataclass_fields(cls))
    # Public methods and properties defined directly on the class (sorted deterministically)
    for attr_name in sorted(cls.__dict__):
        if attr_name.startswith("_"):
            continue
        raw = cls.__dict__[attr_name]
        if isinstance(raw, property):
            lines.append(f"  property {attr_name}")
        elif isinstance(raw, staticmethod):
            lines.append(f"  staticmethod {attr_name}{_format_signature(raw.__func__)}")
        elif isinstance(raw, classmethod):
            lines.append(f"  classmethod {attr_name}{_format_signature(raw.__func__)}")
        elif callable(raw):
            lines.append(f"  method {attr_name}{_format_signature(raw)}")
    return lines


def _format_symbol(name: str, obj: Any) -> list[str]:
    if isinstance(obj, type):
        return _format_class_entry(name, obj)
    if callable(obj):
        return [f"def {name}{_format_signature(obj)}"]
    tname = type(obj).__name__
    if name in _VALUE_EXCLUDED_CONSTANTS:
        return [f"const {name}: {tname}"]
    return [f"const {name}: {tname} = {_normalize_repr(repr(obj))}"]


def collect_public_dataclasses() -> dict[str, type[Any]]:
    """Return sorted ``qualified_name -> dataclass_type`` for all public dataclasses."""
    import wavesimfem
    import wavesimfem.matrix_free as mf

    found: dict[str, type[Any]] = {}
    for mod_name, mod in (("wavesimfem", wavesimfem), ("wavesimfem.matrix_free", mf)):
        for name in sorted(mod.__all__):
            obj = getattr(mod, name)
            if isinstance(obj, type) and dataclasses.is_dataclass(obj):
                found[f"{mod_name}.{name}"] = obj
    for mod_name, cls_name in EXTRA_PUBLIC_DATACLASSES:
        mod = importlib.import_module(mod_name)
        obj = getattr(mod, cls_name)
        assert isinstance(obj, type) and dataclasses.is_dataclass(obj), (
            f"{mod_name}.{cls_name} is not a dataclass"
        )
        found[f"{mod_name}.{cls_name}"] = obj
    return dict(sorted(found.items()))


def render_api_surface() -> str:
    """Render the complete deterministic public API surface text."""
    import wavesimfem
    import wavesimfem.matrix_free as mf

    out: list[str] = [
        "# WaveSimFEM Frozen Public API Surface (WS8.1)",
        "# Generated by tools/gen_api_surface.py — edit intentionally via PR review.",
        "",
    ]

    for mod_name, mod in (("wavesimfem", wavesimfem), ("wavesimfem.matrix_free", mf)):
        out.append(f"[{mod_name}.__all__] ({len(mod.__all__)} exports)")
        for name in sorted(mod.__all__):
            obj = getattr(mod, name)
            out.extend(_format_symbol(name, obj))
        out.append("")

    # Freeze exact positional field order for every public dataclass (including nested specs)
    dcs = collect_public_dataclasses()
    out.append(f"[public_dataclasses.positional_fields] ({len(dcs)} dataclasses)")
    for qname, cls in dcs.items():
        pos_fields = [
            f.name for f in dataclasses.fields(cls) if f.init and not getattr(f, "kw_only", False)
        ]
        kw_fields = [
            f.name for f in dataclasses.fields(cls) if f.init and getattr(f, "kw_only", False)
        ]
        kw_part = f" | kw_only=({', '.join(kw_fields)})" if kw_fields else ""
        out.append(f"{qname}: positional=({', '.join(pos_fields)}){kw_part}")
    out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify tests/fixtures/api_surface.txt."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path to the frozen API surface file (default: tests/fixtures/api_surface.txt).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare against existing file and exit 1 on mismatch instead of writing.",
    )
    args = parser.parse_args(argv)

    rendered = render_api_surface()
    if args.check:
        if not args.output.exists():
            print(f"MISSING: {args.output}", file=sys.stderr)
            return 1
        existing = args.output.read_text(encoding="utf-8")
        if existing != rendered:
            print(
                f"API surface drift detected vs {args.output}; run `python tools/gen_api_surface.py`.",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {args.output} matches current public API surface.")
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"Wrote {args.output} ({len(rendered.splitlines())} lines).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
