#!/usr/bin/env python3
"""Validate release tags, offline release-evidence reports (Gate G15), and CI tool pins.

Runs without importing ``wavesimfem`` so release gating works in a minimal environment.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import yaml
from packaging.version import InvalidVersion, Version

_PINNED_TOOLS: tuple[tuple[str, str], ...] = (
    ("ruff", "ruff-pre-commit"),
    ("mypy", "mirrors-mypy"),
)


def release_metadata(version: str) -> dict[str, str | bool]:
    """Parse a canonical PEP 440 version string and return release metadata."""
    try:
        parsed = Version(version)
    except InvalidVersion as exc:
        raise ValueError(f"Invalid version {version!r}: {exc}") from exc
    if str(parsed) != version:
        raise ValueError(f"Version {version!r} is not canonical PEP 440 (expected {str(parsed)!r})")
    return {"version": version, "prerelease": parsed.is_prerelease}


def _read_pyproject_version(root: Path) -> str:
    pyproject_path = root / "pyproject.toml"
    try:
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"Unable to read {pyproject_path}: {exc}") from exc
    version = data.get("project", {}).get("version")
    if not isinstance(version, str) or not version.strip():
        raise ValueError(f"Missing [project].version in {pyproject_path}")
    return version.strip()


def _check_citation_version(root: Path, expected_version: str) -> None:
    citation_path = root / "CITATION.cff"
    if not citation_path.is_file():
        return
    try:
        data = yaml.safe_load(citation_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Unable to parse {citation_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("CITATION.cff must be a YAML mapping")
    raw_version = data.get("version")
    if raw_version is None:
        return
    if isinstance(raw_version, bool) or not isinstance(raw_version, (str, int, float)):
        raise ValueError("CITATION.cff 'version' must be a non-empty string")
    citation_version = str(raw_version).strip()
    if not citation_version:
        raise ValueError("CITATION.cff 'version' must be a non-empty string")
    if citation_version != expected_version:
        raise ValueError(
            f"CITATION.cff version {citation_version!r} does not match "
            f"pyproject.toml version {expected_version!r}"
        )


def _check_readme_bibtex_version(root: Path, expected_version: str) -> None:
    readme_path = root / "README.md"
    if not readme_path.is_file():
        return
    try:
        text = readme_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Unable to read {readme_path}: {exc}") from exc
    for block in re.findall(r"```bibtex\r?\n(.*?)\r?\n```", text, re.DOTALL):
        match = re.search(r"^\s*version\s*=\s*\{([^}]+)\}", block, re.MULTILINE)
        if match is None:
            continue
        readme_version = match.group(1).strip()
        if readme_version != expected_version:
            raise ValueError(
                f"README.md BibTeX version {readme_version!r} does not match "
                f"pyproject.toml version {expected_version!r}"
            )


def _git_tree_hash(root: Path, ref: str) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", ref],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise ValueError(f"Unable to invoke git rev-parse {ref}: {exc}") from exc
    if proc.returncode != 0 or not proc.stdout.strip():
        raise ValueError(f"git rev-parse {ref} failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def _extract_report_tree_hashes(data: dict[str, Any]) -> tuple[str | None, str | None]:
    """Read ``(src_tree, tests_tree)`` from either flat or nested ``git_trees`` schemas."""
    nested = data.get("git_trees")
    src_hash = data.get("git_src_tree")
    tests_hash = data.get("git_tests_tree")
    if isinstance(nested, dict):
        src_hash = src_hash or nested.get("src")
        tests_hash = tests_hash or nested.get("tests")
    return (
        str(src_hash).strip() if isinstance(src_hash, str) and src_hash.strip() else None,
        str(tests_hash).strip() if isinstance(tests_hash, str) and tests_hash.strip() else None,
    )


def _validate_report_file(
    path: Path,
    *,
    label: str,
    expected_src_tree: str,
    expected_tests_tree: str,
    expected_commit: str | None = None,
    is_hpc: bool = False,
) -> None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} report {path} is unreadable or invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{label} report {path} must contain a JSON object")
    if data.get("passed") is not True:
        raise ValueError(f"{label} report {path} has passed={data.get('passed')!r} (expected True)")
    if not is_hpc and data.get("quick_selftest") is True:
        raise ValueError(f"{label} report {path} was produced with --quick-selftest")
    if expected_commit is not None:
        rep_commit = data.get("git_commit")
        if not isinstance(rep_commit, str) or rep_commit.strip() != expected_commit:
            raise ValueError(
                f"{label} report {path} git commit mismatch: "
                f"report={rep_commit!r} != HEAD={expected_commit!r}"
            )
    if is_hpc:
        cfg = data.get("config")
        if not isinstance(cfg, dict):
            raise ValueError(f"{label} report {path} missing required 'config' metadata object")
        if cfg.get("local_test") is not False:
            raise ValueError(
                f"{label} report {path} was produced with --local-test or missing local_test=False, not real HPC"
            )
        checks = data.get("checks")
        if not isinstance(checks, dict) or not checks:
            raise ValueError(f"{label} report {path} missing required 'checks' results")
        for req_check in ("parity", "clean_abort"):
            chk = checks.get(req_check)
            if not isinstance(chk, dict) or chk.get("passed") is not True:
                raise ValueError(
                    f"{label} report {path} missing or failing required HPC check {req_check!r}"
                )
    else:
        pytest_stage = data.get("pytest")
        if not isinstance(pytest_stage, dict) or pytest_stage.get("passed") is not True:
            raise ValueError(f"{label} report {path} missing or failing 'pytest' stage")
        if int(pytest_stage.get("tests", 0)) <= 0:
            raise ValueError(
                f"{label} report {path} recorded pytest.tests={pytest_stage.get('tests')!r} (expected > 0)"
            )
        if (
            int(pytest_stage.get("failures", 0)) > 0
            or int(pytest_stage.get("failed", 0)) > 0
            or int(pytest_stage.get("errors", 0)) > 0
        ):
            raise ValueError(f"{label} report {path} recorded pytest failures/errors")
        for stage_name in ("coverage", "benchmarks", "docs"):
            stage = data.get(stage_name)
            if not isinstance(stage, dict):
                raise ValueError(f"{label} report {path} missing required stage {stage_name!r}")
            if stage.get("skipped") is True:
                raise ValueError(
                    f"{label} report {path} skipped required stage {stage_name!r} (not release-grade)"
                )
            if stage.get("passed") is not True:
                raise ValueError(f"{label} report {path} failed required stage {stage_name!r}")
        cov_stage = data["coverage"]
        if (
            cov_stage.get("gate_met") is False
            or int(cov_stage.get("num_statements", 0)) <= 0
            or int(cov_stage.get("num_branches", 0)) <= 0
        ):
            raise ValueError(
                f"{label} report {path} coverage stage did not meet non-empty Gate G6 requirements"
            )
    src_hash, tests_hash = _extract_report_tree_hashes(data)
    if src_hash != expected_src_tree:
        raise ValueError(
            f"{label} report {path} git src tree mismatch: "
            f"report={src_hash!r} != HEAD:src={expected_src_tree!r}"
        )
    if tests_hash != expected_tests_tree:
        raise ValueError(
            f"{label} report {path} git tests tree mismatch: "
            f"report={tests_hash!r} != HEAD:tests={expected_tests_tree!r}"
        )


def _report_sort_key(path: Path) -> tuple[str, int, str]:
    ts = ""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            ts = str(raw.get("timestamp_utc") or raw.get("created_utc") or "")
    except (OSError, json.JSONDecodeError):
        ts = ""
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        mtime = 0
    return (ts, mtime, path.name)


def check_release_reports(
    root: Path | str,
    reports_dir: Path | str = "reports",
    *,
    expected_src_tree: str | None = None,
    expected_tests_tree: str | None = None,
    expected_commit: str | None = None,
) -> dict[str, Path]:
    """Verify Gate G15 offline release evidence reports against ``HEAD:src`` & ``HEAD:tests``.

    Requires all four passing, complete, non-skipped latest reports:
    - ``<reports_dir>/full_suite/windows-*.json``
    - ``<reports_dir>/full_suite/linux-*.json``
    - ``<reports_dir>/full_suite/macos-*.json`` (or ``darwin-*.json``)
    - ``<reports_dir>/hpc/hpc_report.json``
    """
    root_p = Path(root)
    rep_p = Path(reports_dir)
    if not rep_p.is_absolute():
        rep_p = root_p / rep_p
    exp_src = expected_src_tree or _git_tree_hash(root_p, "HEAD:src")
    exp_tests = expected_tests_tree or _git_tree_hash(root_p, "HEAD:tests")
    exp_commit = expected_commit
    if exp_commit is None and expected_src_tree is None and expected_tests_tree is None:
        exp_commit = _git_tree_hash(root_p, "HEAD")

    full_dir = rep_p / "full_suite"
    hpc_path = rep_p / "hpc" / "hpc_report.json"

    platform_specs: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("windows", ("windows-*.json",)),
        ("linux", ("linux-*.json",)),
        ("macos", ("macos-*.json", "darwin-*.json")),
    )
    verified: dict[str, Path] = {}
    for label, patterns in platform_specs:
        candidates: list[Path] = []
        if full_dir.is_dir():
            for pat in patterns:
                candidates.extend(sorted(full_dir.glob(pat)))
        if not candidates:
            raise ValueError(
                f"Missing Gate G15 {label} full-suite report under {full_dir} "
                f"(expected {' or '.join(patterns)})"
            )
        # Validate the newest report first so an older passing file cannot shadow a newer failure.
        ordered = sorted(candidates, key=_report_sort_key, reverse=True)
        latest = ordered[0]
        _validate_report_file(
            latest,
            label=f"{label} full_suite",
            expected_src_tree=exp_src,
            expected_tests_tree=exp_tests,
            expected_commit=exp_commit,
            is_hpc=False,
        )
        verified[label] = latest

    if not hpc_path.is_file():
        raise ValueError(f"Missing Gate G15 HPC validation report: {hpc_path}")
    _validate_report_file(
        hpc_path,
        label="hpc",
        expected_src_tree=exp_src,
        expected_tests_tree=exp_tests,
        expected_commit=exp_commit,
        is_hpc=True,
    )
    verified["hpc"] = hpc_path
    return verified


def _extract_pin_from_dev_deps(dev_deps: list[str], tool: str) -> str:
    rx = re.compile(rf"^{re.escape(tool)}==([0-9A-Za-z._+-]+)$")
    for item in dev_deps:
        m = rx.match(str(item).strip())
        if m:
            return m.group(1)
    raise ValueError(
        f"pyproject.toml [project.optional-dependencies].dev missing pin '{tool}==...'"
    )


def _extract_pin_from_precommit(precommit_data: dict[str, Any], repo_substr: str, tool: str) -> str:
    repos = precommit_data.get("repos")
    if not isinstance(repos, list):
        raise ValueError(".pre-commit-config.yaml missing 'repos' list")
    for entry in repos:
        if not isinstance(entry, dict):
            continue
        repo_url = str(entry.get("repo", ""))
        if repo_substr in repo_url:
            rev = str(entry.get("rev", "")).strip()
            if not rev:
                raise ValueError(f".pre-commit-config.yaml entry for {tool} has empty rev")
            return rev.lstrip("v")
    raise ValueError(f".pre-commit-config.yaml missing pinned repo '{repo_substr}' for {tool}")


def _extract_pin_from_workflow(workflow_text: str, tool: str) -> str:
    rx = re.compile(rf"\b{re.escape(tool)}==([0-9A-Za-z._+-]+)\b")
    matches = sorted(set(rx.findall(workflow_text)))
    if not matches:
        raise ValueError(f".github/workflows/tests.yml missing pin '{tool}==...'")
    if len(matches) > 1:
        raise ValueError(f".github/workflows/tests.yml has conflicting pins for {tool}: {matches}")
    return matches[0]


def check_tool_pins(root: Path | str) -> dict[str, str]:
    """Verify CI tool version pins match across pyproject.toml, pre-commit, and tests.yml."""
    root_p = Path(root)
    pyproject_path = root_p / "pyproject.toml"
    precommit_path = root_p / ".pre-commit-config.yaml"
    workflow_path = root_p / ".github" / "workflows" / "tests.yml"

    try:
        pyproject_data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"Unable to read {pyproject_path}: {exc}") from exc
    dev_deps = pyproject_data.get("project", {}).get("optional-dependencies", {}).get("dev", [])
    if not isinstance(dev_deps, list):
        raise ValueError(f"Missing [project.optional-dependencies].dev list in {pyproject_path}")

    try:
        precommit_data = yaml.safe_load(precommit_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Unable to read {precommit_path}: {exc}") from exc
    if not isinstance(precommit_data, dict):
        raise ValueError(f"{precommit_path} must be a YAML mapping")

    try:
        workflow_text = workflow_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Unable to read {workflow_path}: {exc}") from exc

    pinned: dict[str, str] = {}
    for tool, precommit_repo in _PINNED_TOOLS:
        v_py = _extract_pin_from_dev_deps(dev_deps, tool)
        v_pc = _extract_pin_from_precommit(precommit_data, precommit_repo, tool)
        v_ci = _extract_pin_from_workflow(workflow_text, tool)
        if not (v_py == v_pc == v_ci):
            raise ValueError(
                f"Tool version pin mismatch for {tool!r}: "
                f"pyproject.toml={v_py!r}, .pre-commit-config.yaml={v_pc!r}, "
                f".github/workflows/tests.yml={v_ci!r}"
            )
        pinned[tool] = v_py
    return pinned


def check_release(
    root: Path | str,
    tag: str,
    *,
    require_reports: bool = False,
    reports_dir: Path | str = "reports",
) -> str:
    """Validate ``tag`` against ``pyproject.toml``, ``CITATION.cff``, and ``CHANGELOG.md``.

    When ``require_reports=True``, also enforces Gate G15 offline release evidence
    reports under ``reports_dir``. Returns the extracted Markdown release notes.
    """
    root_p = Path(root)
    version = _read_pyproject_version(root_p)
    release_metadata(version)
    if tag != f"v{version}":
        raise ValueError(f"Tag {tag} does not match package version {version}")
    _check_citation_version(root_p, version)
    _check_readme_bibtex_version(root_p, version)

    changelog_path = root_p / "CHANGELOG.md"
    try:
        changelog = changelog_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Unable to read {changelog_path}: {exc}") from exc

    target_ver = Version(version)
    section_rx = re.compile(
        r"^## \[([^\]]+)\]([^\n]*)\n(.*?)(?=^## \[|^\[[^\]]+\]:|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    matched_body: str | None = None
    for sec in section_rx.finditer(changelog):
        sec_label = sec.group(1).strip()
        sec_suffix = sec.group(2).strip()
        sec_body = sec.group(3).strip()
        if sec_label == version:
            if "unreleased" in sec_suffix.lower():
                raise ValueError(f"Version {version} is still marked unreleased in CHANGELOG.md")
            matched_body = sec_body
            break
        if sec_label.lower() == "unreleased":
            continue
        try:
            other_ver = Version(sec_label)
        except InvalidVersion:
            continue
        if other_ver > target_ver and sec_body:
            raise ValueError(
                f"CHANGELOG.md contains newer version section [{sec_label}] above [{version}]; "
                f"bump pyproject.toml/tag or clean CHANGELOG.md before releasing {tag}"
            )
    if not matched_body:
        raise ValueError(f"Version {version} has no release notes in CHANGELOG.md")
    if require_reports:
        check_release_reports(root_p, reports_dir)
    return matched_body + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=None, help="Git release tag (e.g. v1.6.1)")
    parser.add_argument(
        "--check-pins",
        action="store_true",
        help="Verify pinned CI tool versions match across pyproject, pre-commit, and workflows",
    )
    parser.add_argument(
        "--require-reports",
        action="store_true",
        help="Enforce Gate G15 offline release evidence reports matching HEAD:src and HEAD:tests",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports"),
        help="Directory containing full_suite/ and hpc/ reports (default: reports)",
    )
    parser.add_argument("--notes-file", type=Path, default=None, help="Output path for notes")
    parser.add_argument(
        "--metadata-file", type=Path, default=None, help="Output path for JSON metadata"
    )
    args = parser.parse_args(argv)
    if args.tag is None and not args.check_pins and not args.require_reports:
        parser.error("Provide --tag, --check-pins, and/or --require-reports")

    root = Path(__file__).resolve().parents[1]
    try:
        if args.check_pins:
            pins = check_tool_pins(root)
            print(f"OK: tool pins synchronized ({pins})")
        if args.tag is not None:
            notes = check_release(
                root,
                args.tag,
                require_reports=bool(args.require_reports),
                reports_dir=args.reports_dir,
            )
            if args.notes_file is not None:
                args.notes_file.write_text(notes, encoding="utf-8")
            if args.metadata_file is not None:
                args.metadata_file.write_text(
                    json.dumps(release_metadata(args.tag.removeprefix("v"))), encoding="utf-8"
                )
        elif args.require_reports:
            verified = check_release_reports(root, args.reports_dir)
            print(f"OK: Gate G15 reports verified ({sorted(verified)})")
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
