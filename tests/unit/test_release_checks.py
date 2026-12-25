"""Release gate tests: tags, notes, Gate G15 offline reports, tool pins, and CI workflows."""

from __future__ import annotations

import json
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
_helpers = runpy.run_path(str(REPO / "tools" / "check_release.py"))
check_release = _helpers["check_release"]
check_release_reports = _helpers["check_release_reports"]
check_tool_pins = _helpers["check_tool_pins"]
release_metadata = _helpers["release_metadata"]


@pytest.fixture
def release_tree(tmp_path: Path) -> Path:
    pkg = tmp_path / "src" / "wavesimfem"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text('raise RuntimeError("must not import")\n', encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "wavesimfem"\nversion = "1.2.3"\n'
        '[project.optional-dependencies]\ndev = ["ruff==0.16.9", "mypy==2.5.0"]\n',
        encoding="utf-8",
    )
    (tmp_path / "CITATION.cff").write_text(
        'cff-version: 1.2.0\ntitle: "WaveSimFEM"\nversion: 1.2.3\n', encoding="utf-8"
    )
    (tmp_path / "CHANGELOG.md").write_text(
        "## [Unreleased]\nPending.\n\n"
        "## [1.2.3] — 2026-11-21 — release polish\n"
        "### Added\n- Automated releases.\n\n"
        "## [1.2.2] — 2026-10-10\nOlder notes.\n",
        encoding="utf-8",
    )
    (tmp_path / ".pre-commit-config.yaml").write_text(
        "repos:\n"
        "  - repo: https://github.com/astral-sh/ruff-pre-commit\n"
        "    rev: v0.16.9\n"
        "  - repo: https://github.com/pre-commit/mirrors-mypy\n"
        "    rev: v2.5.0\n",
        encoding="utf-8",
    )
    wf_dir = tmp_path / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "tests.yml").write_text(
        'name: CI\njobs:\n  lint:\n    steps:\n      - run: pip install "ruff==0.16.9" "mypy==2.5.0"\n',
        encoding="utf-8",
    )
    return tmp_path


def _write_reports(
    root: Path,
    *,
    src_hash: str = "aaaa1111",
    tests_hash: str = "bbbb2222",
    nested_schema: bool = False,
    macos_name: str = "macos-github.json",
) -> Path:
    rep = root / "reports"
    full = rep / "full_suite"
    hpc = rep / "hpc"
    full.mkdir(parents=True, exist_ok=True)
    hpc.mkdir(parents=True, exist_ok=True)

    def _payload(*, is_hpc: bool = False) -> dict[str, Any]:
        doc: dict[str, Any] = {"schema_version": 1, "passed": True}
        if nested_schema:
            doc["git_trees"] = {"src": src_hash, "tests": tests_hash}
        else:
            doc["git_src_tree"] = src_hash
            doc["git_tests_tree"] = tests_hash
        if is_hpc:
            doc["config"] = {"local_test": False}
        else:
            doc["quick_selftest"] = False
        return doc

    for fname in ("windows-workstation.json", "linux-hpc01.json", macos_name):
        (full / fname).write_text(json.dumps(_payload()), encoding="utf-8")
    (hpc / "hpc_report.json").write_text(json.dumps(_payload(is_hpc=True)), encoding="utf-8")
    return rep


@pytest.mark.ci
def test_release_reads_version_without_importing_package(release_tree: Path) -> None:
    assert check_release(release_tree, "v1.2.3") == "### Added\n- Automated releases.\n"


@pytest.mark.ci
def test_release_rejects_wrong_tag(release_tree: Path) -> None:
    with pytest.raises(ValueError, match="does not match"):
        check_release(release_tree, "v1.2.4")


@pytest.mark.ci
def test_release_rejects_citation_version_mismatch(release_tree: Path) -> None:
    (release_tree / "CITATION.cff").write_text(
        'cff-version: 1.2.0\ntitle: "WaveSimFEM"\nversion: 1.2.2\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"CITATION\.cff version"):
        check_release(release_tree, "v1.2.3")


@pytest.mark.ci
def test_release_allows_citation_without_top_level_version(release_tree: Path) -> None:
    (release_tree / "CITATION.cff").write_text(
        'cff-version: 1.2.0\ntitle: "WaveSimFEM"\n', encoding="utf-8"
    )
    assert check_release(release_tree, "v1.2.3") == "### Added\n- Automated releases.\n"


@pytest.mark.ci
@pytest.mark.parametrize(
    "changelog",
    [
        "## [Unreleased]\nPending.\n",
        "## [1.2.3] - 2026-11-21\n\n## [1.2.2]\nOld.\n",
    ],
)
def test_release_rejects_missing_notes(release_tree: Path, changelog: str) -> None:
    (release_tree / "CHANGELOG.md").write_text(changelog, encoding="utf-8")
    with pytest.raises(ValueError, match="no release notes"):
        check_release(release_tree, "v1.2.3")


@pytest.mark.ci
@pytest.mark.parametrize(
    ("version", "prerelease"),
    [
        ("1.2.3a1", True),
        ("1.2.3b1", True),
        ("1.2.3rc1", True),
        ("1.2.3.dev1", True),
        ("1.2.3", False),
        ("1.2.3.post1", False),
        ("1.2.3.post1.dev1", True),
    ],
)
def test_release_prerelease_metadata_matches_python_versions(
    release_tree: Path, version: str, prerelease: bool
) -> None:
    (release_tree / "pyproject.toml").write_text(
        f'[project]\nname = "wavesimfem"\nversion = "{version}"\n', encoding="utf-8"
    )
    (release_tree / "CITATION.cff").write_text(
        f'cff-version: 1.2.0\ntitle: "WaveSimFEM"\nversion: {version}\n', encoding="utf-8"
    )
    (release_tree / "CHANGELOG.md").write_text(
        f"## [{version}]\nRelease notes.\n", encoding="utf-8"
    )
    assert check_release(release_tree, f"v{version}") == "Release notes.\n"
    assert release_metadata(version) == {"version": version, "prerelease": prerelease}


@pytest.mark.ci
def test_release_rejects_invalid_python_version(release_tree: Path) -> None:
    (release_tree / "pyproject.toml").write_text(
        '[project]\nname = "wavesimfem"\nversion = "invalid"\n', encoding="utf-8"
    )
    (release_tree / "CHANGELOG.md").write_text("## [invalid]\nRelease notes.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid version"):
        check_release(release_tree, "vinvalid")


@pytest.mark.ci
def test_release_cli_writes_notes_and_metadata(release_tree: Path, tmp_path: Path) -> None:
    script = release_tree / "tools" / "check_release.py"
    script.parent.mkdir()
    script.write_text((REPO / "tools" / "check_release.py").read_text(encoding="utf-8"))
    notes_file = tmp_path / "notes.md"
    metadata_file = tmp_path / "metadata.json"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--tag",
            "v1.2.3",
            "--check-pins",
            "--notes-file",
            str(notes_file),
            "--metadata-file",
            str(metadata_file),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert notes_file.read_text(encoding="utf-8") == "### Added\n- Automated releases.\n"
    assert json.loads(metadata_file.read_text(encoding="utf-8")) == {
        "version": "1.2.3",
        "prerelease": False,
    }


@pytest.mark.ci
def test_repository_current_version_and_tool_pins_pass() -> None:
    """Repository metadata, CHANGELOG, and CI/pre-commit/pyproject tool pins stay synchronized."""
    import tomllib

    version = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "version"
    ]
    notes = check_release(REPO, f"v{version}")
    assert notes.strip()
    pins = check_tool_pins(REPO)
    assert "ruff" in pins and "mypy" in pins


@pytest.mark.ci
def test_release_rejects_malformed_citation_and_non_canonical_version(release_tree: Path) -> None:
    (release_tree / "CITATION.cff").write_text("- not-a-mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        check_release(release_tree, "v1.2.3")

    (release_tree / "CITATION.cff").write_text("title: [broken\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Unable to parse.*CITATION\.cff"):
        check_release(release_tree, "v1.2.3")

    (release_tree / "CITATION.cff").write_text(
        'cff-version: 1.2.0\ntitle: "WaveSimFEM"\nversion: 1.2.03\n', encoding="utf-8"
    )
    (release_tree / "pyproject.toml").write_text(
        '[project]\nname = "wavesimfem"\nversion = "1.2.03"\n', encoding="utf-8"
    )
    (release_tree / "CHANGELOG.md").write_text("## [1.2.03]\nNotes.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="canonical PEP 440"):
        check_release(release_tree, "v1.2.03")


# ---------------------------------------------------------------------------
# Gate G15 Offline Release Report Verification & Tool Pin Sync Tests (WS9)
# ---------------------------------------------------------------------------
@pytest.mark.ci
@pytest.mark.parametrize("nested_schema", [False, True])
@pytest.mark.parametrize("macos_name", ["macos-github.json", "darwin-github.json"])
def test_require_reports_accepts_all_four_matching_reports(
    release_tree: Path, nested_schema: bool, macos_name: str
) -> None:
    """Gate G15 accepts matching windows/linux/macos+hpc reports in flat or nested hash format."""
    _write_reports(
        release_tree,
        src_hash="src123",
        tests_hash="tst456",
        nested_schema=nested_schema,
        macos_name=macos_name,
    )
    verified = check_release_reports(
        release_tree,
        "reports",
        expected_src_tree="src123",
        expected_tests_tree="tst456",
    )
    assert set(verified) == {"windows", "linux", "macos", "hpc"}


@pytest.mark.ci
def test_require_reports_rejects_missing_failed_selftest_and_stale_hashes(
    release_tree: Path,
) -> None:
    """Gate G15 rejects missing reports, failed runs, selftests, local HPC, and stale hashes."""
    # Missing directory entirely
    with pytest.raises(ValueError, match="Missing Gate G15 windows"):
        check_release_reports(
            release_tree, "reports", expected_src_tree="src123", expected_tests_tree="tst456"
        )

    rep = _write_reports(release_tree, src_hash="src123", tests_hash="tst456")

    # Stale src hash on linux report
    lin = rep / "full_suite" / "linux-hpc01.json"
    data = json.loads(lin.read_text(encoding="utf-8"))
    data["git_src_tree"] = "stale999"
    lin.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="git src tree mismatch"):
        check_release_reports(
            release_tree, "reports", expected_src_tree="src123", expected_tests_tree="tst456"
        )

    # Restore linux, mark quick_selftest=True -> rejected
    data["git_src_tree"] = "src123"
    data["quick_selftest"] = True
    lin.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="quick-selftest"):
        check_release_reports(
            release_tree, "reports", expected_src_tree="src123", expected_tests_tree="tst456"
        )

    # Restore linux, fail HPC report -> rejected
    data["quick_selftest"] = False
    lin.write_text(json.dumps(data), encoding="utf-8")
    hpc = rep / "hpc" / "hpc_report.json"
    hpc_doc = json.loads(hpc.read_text(encoding="utf-8"))
    hpc_doc["passed"] = False
    hpc.write_text(json.dumps(hpc_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="passed=False"):
        check_release_reports(
            release_tree, "reports", expected_src_tree="src123", expected_tests_tree="tst456"
        )

    # Mark HPC as local_test=True -> rejected
    hpc_doc["passed"] = True
    hpc_doc["config"]["local_test"] = True
    hpc.write_text(json.dumps(hpc_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="local-test"):
        check_release_reports(
            release_tree, "reports", expected_src_tree="src123", expected_tests_tree="tst456"
        )

    # Stale tests tree hash on HPC -> rejected
    hpc_doc["config"]["local_test"] = False
    hpc_doc["git_tests_tree"] = "old_tests"
    hpc.write_text(json.dumps(hpc_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="git tests tree mismatch"):
        check_release_reports(
            release_tree, "reports", expected_src_tree="src123", expected_tests_tree="tst456"
        )


@pytest.mark.ci
def test_check_tool_pins_detects_version_drift(release_tree: Path) -> None:
    """check_tool_pins fails immediately when ruff or mypy versions drift across files."""
    assert check_tool_pins(release_tree) == {"ruff": "0.16.9", "mypy": "2.5.0"}

    wf = release_tree / ".github" / "workflows" / "tests.yml"
    wf.write_text(
        wf.read_text(encoding="utf-8").replace("mypy==2.5.0", "mypy==2.4.0"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Tool version pin mismatch for 'mypy'"):
        check_tool_pins(release_tree)


@pytest.mark.ci
def test_github_workflows_yaml_valid_and_meet_ws9_contract() -> None:
    """CI and Release workflows parse cleanly as YAML and enforce WS9 jobs and gates."""
    tests_wf = yaml.safe_load((REPO / ".github" / "workflows" / "tests.yml").read_text("utf-8"))
    release_wf = yaml.safe_load((REPO / ".github" / "workflows" / "release.yml").read_text("utf-8"))
    assert isinstance(tests_wf, dict) and isinstance(release_wf, dict)

    jobs = tests_wf["jobs"]
    assert {"lint", "core", "mpi-smoke", "build", "full-cpu"} <= set(jobs)
    assert jobs["full-cpu"]["if"] == "github.event_name == 'workflow_dispatch'"
    core_matrix = jobs["core"]["strategy"]["matrix"]
    assert set(core_matrix["os"]) == {"ubuntu-latest", "windows-latest", "macos-latest"}
    assert set(core_matrix["python"]) == {"3.11", "3.13"}

    rel_jobs = release_wf["jobs"]
    assert {"validate", "checks", "publish", "release"} <= set(rel_jobs)
    validate_text = json.dumps(rel_jobs["validate"])
    assert "--require-reports" in validate_text
    assert "--check-pins" in validate_text
    release_text = json.dumps(rel_jobs["release"])
    assert "CycloneDX" in release_text
