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
    commit_hash: str = "cccc3333",
    nested_schema: bool = False,
    macos_name: str = "macos-github.json",
) -> Path:
    rep = root / "reports"
    full = rep / "full_suite"
    hpc = rep / "hpc"
    full.mkdir(parents=True, exist_ok=True)
    hpc.mkdir(parents=True, exist_ok=True)

    def _payload(*, is_hpc: bool = False) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema_version": 1,
            "passed": True,
            "git_commit": commit_hash,
            "timestamp_utc": "2026-12-27T12:00:00+00:00",
        }
        if nested_schema:
            doc["git_trees"] = {"src": src_hash, "tests": tests_hash}
        else:
            doc["git_src_tree"] = src_hash
            doc["git_tests_tree"] = tests_hash
        if is_hpc:
            doc["config"] = {"local_test": False}
            doc["checks"] = {
                "parity": {"passed": True},
                "clean_abort": {"passed": True},
            }
        else:
            doc["quick_selftest"] = False
            doc["pytest"] = {"passed": True, "tests": 1200, "failed": 0, "errors": 0}
            doc["coverage"] = {
                "passed": True,
                "gate_met": True,
                "num_statements": 10000,
                "num_branches": 4000,
            }
            doc["benchmarks"] = {"passed": True, "skipped": False}
            doc["docs"] = {"passed": True}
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
    assert "--check-pins" in validate_text
    release_text = json.dumps(rel_jobs["release"])
    assert "CycloneDX" in release_text


@pytest.mark.ci
def test_release_rejects_unreleased_changelog_section_above_target_version(
    release_tree: Path,
) -> None:
    """REL-F004 regression: tagging an older version or an unreleased section must fail."""
    # 1. Newer unreleased version section above target 1.2.3 must reject v1.2.3
    (release_tree / "CHANGELOG.md").write_text(
        "## [1.3.0] — unreleased\n### Added\n- New features.\n\n"
        "## [1.2.3] — 2026-11-21\n### Fixed\n- Patch.\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="newer version section"):
        check_release(release_tree, "v1.2.3")

    # 2. Tagging a version whose own CHANGELOG heading is still marked unreleased must fail
    (release_tree / "pyproject.toml").write_text(
        '[project]\nname = "wavesimfem"\nversion = "1.3.0"\n', encoding="utf-8"
    )
    (release_tree / "CITATION.cff").write_text(
        'cff-version: 1.2.0\ntitle: "WaveSimFEM"\nversion: 1.3.0\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="still marked unreleased"):
        check_release(release_tree, "v1.3.0")


@pytest.mark.ci
def test_g15_rejects_stubs_skipped_stages_zero_tests_and_shadowed_failures(
    release_tree: Path,
) -> None:
    """QA-F003 regression: Gate G15 rejects minimal stubs, skipped stages, 0 tests, commit drift, and shadowed failures."""
    rep = _write_reports(
        release_tree, src_hash="src123", tests_hash="tst456", commit_hash="deadbeef"
    )
    win = rep / "full_suite" / "windows-workstation.json"
    orig_win = json.loads(win.read_text(encoding="utf-8"))

    # 1. Minimal zero-stage stub rejected
    win.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "passed": True,
                "quick_selftest": False,
                "git_commit": "deadbeef",
                "git_src_tree": "src123",
                "git_tests_tree": "tst456",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing or failing 'pytest' stage"):
        check_release_reports(
            release_tree,
            "reports",
            expected_src_tree="src123",
            expected_tests_tree="tst456",
            expected_commit="deadbeef",
        )

    # 2. Skipped coverage / benchmarks / docs rejected
    for stage in ("coverage", "benchmarks", "docs"):
        bad = json.loads(json.dumps(orig_win))
        bad[stage] = {"passed": True, "skipped": True}
        win.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError, match=f"skipped required stage '{stage}'"):
            check_release_reports(
                release_tree,
                "reports",
                expected_src_tree="src123",
                expected_tests_tree="tst456",
                expected_commit="deadbeef",
            )

    # 3. pytest.tests == 0 rejected
    bad_zero = json.loads(json.dumps(orig_win))
    bad_zero["pytest"]["tests"] = 0
    win.write_text(json.dumps(bad_zero), encoding="utf-8")
    with pytest.raises(ValueError, match="pytest"):
        check_release_reports(
            release_tree,
            "reports",
            expected_src_tree="src123",
            expected_tests_tree="tst456",
            expected_commit="deadbeef",
        )

    # 3b. pytest.failures > 0 (real full_suite.py parse_junit_xml key) rejected
    bad_failures = json.loads(json.dumps(orig_win))
    bad_failures["pytest"] = {"passed": True, "tests": 1200, "failures": 2, "errors": 0}
    win.write_text(json.dumps(bad_failures), encoding="utf-8")
    with pytest.raises(ValueError, match="pytest failures/errors"):
        check_release_reports(
            release_tree,
            "reports",
            expected_src_tree="src123",
            expected_tests_tree="tst456",
            expected_commit="deadbeef",
        )

    # 4. Wrong git_commit rejected even when tree hashes match
    bad_commit = json.loads(json.dumps(orig_win))
    bad_commit["git_commit"] = "00000000"
    win.write_text(json.dumps(bad_commit), encoding="utf-8")
    with pytest.raises(ValueError, match="git commit mismatch"):
        check_release_reports(
            release_tree,
            "reports",
            expected_src_tree="src123",
            expected_tests_tree="tst456",
            expected_commit="deadbeef",
        )

    # Restore valid windows report, then add a NEWER failing report: older file must NOT shadow it
    win.write_text(json.dumps(orig_win), encoding="utf-8")
    newer_fail = json.loads(json.dumps(orig_win))
    newer_fail["timestamp_utc"] = "2026-12-28T00:00:00+00:00"
    newer_fail["passed"] = False
    (rep / "full_suite" / "windows-z-latest.json").write_text(
        json.dumps(newer_fail), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="passed=False"):
        check_release_reports(
            release_tree,
            "reports",
            expected_src_tree="src123",
            expected_tests_tree="tst456",
            expected_commit="deadbeef",
        )
    (rep / "full_suite" / "windows-z-latest.json").unlink()

    # 5. HPC report missing config or failing required checks rejected
    hpc = rep / "hpc" / "hpc_report.json"
    orig_hpc = json.loads(hpc.read_text(encoding="utf-8"))
    no_cfg = json.loads(json.dumps(orig_hpc))
    no_cfg.pop("config")
    hpc.write_text(json.dumps(no_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="config"):
        check_release_reports(
            release_tree,
            "reports",
            expected_src_tree="src123",
            expected_tests_tree="tst456",
            expected_commit="deadbeef",
        )
    bad_hpc_chk = json.loads(json.dumps(orig_hpc))
    bad_hpc_chk["checks"]["clean_abort"] = {"passed": False}
    hpc.write_text(json.dumps(bad_hpc_chk), encoding="utf-8")
    with pytest.raises(ValueError, match="clean_abort"):
        check_release_reports(
            release_tree,
            "reports",
            expected_src_tree="src123",
            expected_tests_tree="tst456",
            expected_commit="deadbeef",
        )


@pytest.mark.ci
def test_release_sbom_excludes_runner_packages_and_enforces_gates() -> None:
    """REL-F002 regression: SBOM uses isolated venv without runner/self leaks; release workflow smokes cross-OS sdist."""
    release_wf = yaml.safe_load((REPO / ".github" / "workflows" / "release.yml").read_text("utf-8"))
    tests_wf = yaml.safe_load((REPO / ".github" / "workflows" / "tests.yml").read_text("utf-8"))

    sbom_steps = [
        step
        for step in release_wf["jobs"]["release"]["steps"]
        if "sbom" in str(step.get("name", "")).lower()
    ]
    assert len(sbom_steps) == 1
    sbom_run = str(sbom_steps[0]["run"])
    assert "venv /tmp/sbom-venv" in sbom_run
    assert "wavesimfem" in sbom_run and "pip" in sbom_run and "setuptools" in sbom_run
    assert "RELEASE_VERSION" in sbom_steps[0].get("env", {})

    # release.yml must explicitly pass release=true to reusable tests.yml (github.event_name
    # inside workflow_call inherits the caller's 'push' event, never 'workflow_call').
    assert release_wf["jobs"]["checks"].get("with", {}).get("release") is True
    tests_text = (REPO / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    assert "github.event_name == 'workflow_call'" not in tests_text

    build_steps = tests_wf["jobs"]["build"]["steps"]
    cross_os_sdist = [
        s
        for s in build_steps
        if "sdist" in str(s.get("name", "")).lower() and "inputs.release" in str(s.get("if", ""))
    ]
    assert cross_os_sdist, (
        "tests.yml build job missing cross-OS sdist smoke gated on inputs.release"
    )


@pytest.mark.ci
def test_release_rejects_readme_bibtex_version_mismatch(release_tree: Path) -> None:
    """check_release rejects mismatched BibTeX version blocks in README.md."""
    (release_tree / "README.md").write_text(
        "```bibtex\n@software{le2026wavesimfem,\n"
        "  title = {{WaveSimFEM}: test},\n"
        "  version = {1.2.2},\n}\n```\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"README\.md BibTeX version"):
        check_release(release_tree, "v1.2.3")

    (release_tree / "README.md").write_text(
        "```bibtex\n@software{le2026wavesimfem,\n"
        "  title = {{WaveSimFEM}: test},\n"
        "  version = {1.2.3},\n}\n```\n",
        encoding="utf-8",
    )
    assert check_release(release_tree, "v1.2.3") == "### Added\n- Automated releases.\n"


@pytest.mark.ci
def test_hypothesis_cache_ignored_blocked_and_cleaned(tmp_path: Path) -> None:
    """Hypothesis cache directories are gitignored, blocked by forbid-junk, and cleaned."""
    import re

    assert ".hypothesis/" in (REPO / ".gitignore").read_text(encoding="utf-8")

    pc = yaml.safe_load((REPO / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    forbid = next(
        hook for repo in pc["repos"] for hook in repo["hooks"] if hook["id"] == "forbid-junk"
    )
    assert re.search(forbid["files"], ".hypothesis/constants/abc123")

    cj = runpy.run_path(str(REPO / "tools" / "clean_junk.py"))
    hyp = tmp_path / ".hypothesis" / "constants" / "abc123"
    hyp.parent.mkdir(parents=True)
    hyp.write_text("x", encoding="utf-8")
    assert cj["main"](["--root", str(tmp_path), "--allow-non-git", "-q"]) == 0
    assert not (tmp_path / ".hypothesis").exists()


@pytest.mark.ci
def test_ci_blas_thread_env_smoke_cuda999_and_full_suite_docs_tmp_isolation(tmp_path: Path) -> None:
    """Round-2 release tooling regressions: CI BLAS env, smoke cuda:999 config, full_suite TMP."""
    tests_wf = yaml.safe_load((REPO / ".github" / "workflows" / "tests.yml").read_text("utf-8"))
    for job_name in ("core", "mpi-smoke", "full-cpu"):
        env = tests_wf["jobs"][job_name].get("env", {})
        for var in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            assert env.get(var) == "1", f"tests.yml job {job_name} missing {var}='1'"

    # smoke_installed.py must exercise --device cuda:999 against a real generated config
    smoke_src = (REPO / "tools" / "smoke_installed.py").read_text(encoding="utf-8")
    assert '"--device",\n                "cuda:999"' in smoke_src
    assert '"nonexistent_wavesim_smoke_config.yaml", "--device", "cuda:999"' not in smoke_src

    # full_suite.py run_docs_check must parse CRLF README YAML and isolate notebook TMP/TEMP
    fs_mod = runpy.run_path(str(REPO / "tools" / "full_suite.py"))
    run_docs_check = fs_mod["run_docs_check"]
    nb_dir = tmp_path / "notebooks"
    nb_dir.mkdir()
    marker = tmp_path / "captured_tmp.txt"
    nb_payload = {
        "cells": [
            {
                "cell_type": "code",
                "source": [
                    "import os, pathlib\n",
                    f"pathlib.Path({str(marker)!r}).write_text(os.environ['TMP'], encoding='utf-8')\n",
                    "pathlib.Path(os.environ['TMP'], 'leaked.txt').write_text('x', encoding='utf-8')\n",
                ],
            }
        ]
    }
    (nb_dir / "quickstart.ipynb").write_text(json.dumps(nb_payload), encoding="utf-8")
    (tmp_path / "README.md").write_bytes(b"```yaml\r\nsolver:\r\n  type: explicit\r\n```\r\n")
    res = run_docs_check(tmp_path, quick=False)
    assert res["passed"] is True
    assert res["readme_yaml_blocks"] == 1
    captured_tmp = Path(marker.read_text(encoding="utf-8"))
    assert captured_tmp.name.startswith("wavesim_nb_")
    assert not captured_tmp.exists(), "Notebook temporary directory was not cleaned up"
