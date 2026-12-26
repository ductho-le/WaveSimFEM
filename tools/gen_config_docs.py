#!/usr/bin/env python3
"""Generate or verify ``configs/template.yaml`` and ``docs/config_reference.md`` from ``config_schema.py``.

Usage::

    python tools/gen_config_docs.py --write
    python tools/gen_config_docs.py --check
"""

from __future__ import annotations

import argparse
import difflib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = REPO_ROOT / "configs" / "template.yaml"
DOCS_PATH = REPO_ROOT / "docs" / "config_reference.md"


def expected_outputs(*, include_docs: bool = False) -> dict[Path, str]:
    from wavesimfem.config_schema import render_config_reference_md, render_reference_template

    outputs: dict[Path, str] = {TEMPLATE_PATH: render_reference_template()}
    if include_docs:
        outputs[DOCS_PATH] = render_config_reference_md()
    return outputs


def _normalize_lf(text: str) -> str:
    return text.replace("\r\n", "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--write",
        action="store_true",
        help="Write configs/template.yaml (and docs/config_reference.md with --include-docs)",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if generated files differ from wavesimfem.config_schema",
    )
    parser.add_argument(
        "--include-docs",
        action="store_true",
        help="Also generate or check local docs/config_reference.md.",
    )
    args = parser.parse_args(argv)

    targets = expected_outputs(include_docs=args.include_docs)
    if args.write:
        for path, content in targets.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8", newline="\n")
            print(f"Wrote {path.relative_to(REPO_ROOT)} ({len(content.splitlines())} lines)")
        return 0

    stale: list[Path] = []
    for path, expected in targets.items():
        if not path.is_file():
            print(f"MISSING: {path.relative_to(REPO_ROOT)}", file=sys.stderr)
            stale.append(path)
            continue
        actual = _normalize_lf(path.read_text(encoding="utf-8"))
        if actual != expected:
            stale.append(path)
            diff = "".join(
                difflib.unified_diff(
                    actual.splitlines(keepends=True),
                    expected.splitlines(keepends=True),
                    fromfile=str(path.relative_to(REPO_ROOT)),
                    tofile=f"generated:{path.relative_to(REPO_ROOT)}",
                    n=2,
                )
            )
            print(diff[:2000], file=sys.stderr)

    if stale:
        print(
            "Config template out of sync with src/wavesimfem/config_schema.py. "
            "Run `python tools/gen_config_docs.py --write`.",
            file=sys.stderr,
        )
        return 1
    checked = ", ".join(str(p.relative_to(REPO_ROOT)) for p in targets)
    print(f"OK: {checked} match config_schema.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
