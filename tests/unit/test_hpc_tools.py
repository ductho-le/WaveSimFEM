"""Unit and integration tests for HPC validation (``tools/hpc_validate.py``) and offline runner (``tools/full_suite.py``)."""

from __future__ import annotations

import json
import os
import re
import runpy
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
HPC_SCRIPT = REPO / "tools" / "hpc_validate.py"
FULL_SUITE_SCRIPT = REPO / "tools" / "full_suite.py"
HPC_DIR = REPO / "tools" / "hpc"

_hpc_mod = runpy.run_path(str(HPC_SCRIPT))
_full_mod = runpy.run_path(str(FULL_SUITE_SCRIPT))


def _git_rev(ref: str) -> str | None:
    if not (REPO / ".git").exists():
        proc = subprocess.run(
            ["git", "rev-parse", ref],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else None
    proc = subprocess.run(
        ["git", "rev-parse", ref],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


# ---------------------------------------------------------------------------
# WS7.2: HPC validation CLI, parsers, Slurm templates & local-test harness
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_hpc_cli_parsers_and_git_hashes() -> None:
    parse_grid = _hpc_mod["parse_grid"]
    parse_modes = _hpc_mod["parse_modes"]
    parse_cpu_ranks = _hpc_mod["parse_cpu_ranks"]
    git_tree_hashes = _hpc_mod["git_tree_hashes"]

    assert parse_grid("auto", 1) == (1, 1)
    assert parse_grid("auto", 2) == (2, 1)
    assert parse_grid("auto", 4) == (2, 2)
    assert parse_grid("auto", 6) == (3, 2)
    assert parse_grid("auto", 8) == (4, 2)
    assert parse_grid("2x2", 4) == (2, 2)
    assert parse_grid("4x2", 8) == (4, 2)

    with pytest.raises(ValueError, match="requires 4 ranks"):
        parse_grid("2x2", 2)
    with pytest.raises(ValueError, match="expected 'auto' or 'PXxPZ'"):
        parse_grid("badgrid", 4)

    assert parse_modes("off,on,auto") == ["off", "on", "auto"]
    assert parse_modes("auto") == ["auto"]
    with pytest.raises(ValueError, match="Invalid --modes"):
        parse_modes("off,bogus")

    assert parse_cpu_ranks("1,2,4,6") == [1, 2, 4, 6]
    with pytest.raises(ValueError, match="Invalid --cpu-ranks"):
        parse_cpu_ranks("0,2")

    hashes = git_tree_hashes(REPO)
    if (REPO / ".git").exists():
        assert hashes["head"] == _git_rev("HEAD")
        assert hashes["src_tree"] == _git_rev("HEAD:src")
        assert hashes["tests_tree"] == _git_rev("HEAD:tests")
    else:
        assert set(hashes) == {"head", "src_tree", "tests_tree"}
        assert hashes["head"] == _git_rev("HEAD")
        assert hashes["src_tree"] == _git_rev("HEAD:src")
        assert hashes["tests_tree"] == _git_rev("HEAD:tests")


@pytest.mark.ci
def test_slurm_templates_and_readme_contract() -> None:
    readme = HPC_DIR / "README.md"
    assert readme.is_file()
    readme_text = readme.read_text(encoding="utf-8")
    for tpl_name in ("run_1n2g.sbatch", "run_2n2g.sbatch", "run_2n4g.sbatch"):
        assert tpl_name in readme_text

    parser = _hpc_mod["build_parser"]()
    expected_grids = {
        "run_1n2g.sbatch": "2x1",
        "run_2n2g.sbatch": "2x2",
        "run_2n4g.sbatch": "4x2",
    }

    for fname, expected_grid in expected_grids.items():
        fpath = HPC_DIR / fname
        assert fpath.is_file(), f"Missing Slurm template: {fpath}"
        # Verify LF line endings on the git object (robust under Windows core.autocrlf=true)
        blob_proc = subprocess.run(
            ["git", "cat-file", "-p", f"HEAD:tools/hpc/{fname}"],
            cwd=REPO,
            capture_output=True,
            check=False,
        )
        blob_bytes = blob_proc.stdout if blob_proc.returncode == 0 else fpath.read_bytes()
        assert b"\r\n" not in blob_bytes, f"{fname} must be stored with LF endings for Linux Slurm"
        text = fpath.read_bytes().decode("utf-8").replace("\r\n", "\n")

        assert text.startswith("#!/bin/bash\n")
        for placeholder in ("<ACCOUNT>", "<PARTITION>", "<ENV>"):
            assert placeholder in text, f"{fname} missing placeholder {placeholder}"

        # Walltime must be <= 30 minutes per plan risk register
        m_time = re.search(r"^#SBATCH\s+--time=(\d{2}):(\d{2}):(\d{2})\s*$", text, re.MULTILINE)
        assert m_time is not None, f"{fname} missing #SBATCH --time=HH:MM:SS"
        hh, mm, ss = (int(g) for g in m_time.groups())
        total_minutes = hh * 60 + mm + ss / 60.0
        assert 0 < total_minutes <= 30.0, f"{fname} walltime {total_minutes}m exceeds 30m limit"

        # Collapse line continuations and parse every tools/hpc_validate.py invocation
        collapsed = text.replace("\\\n", " ")
        invocations = re.findall(r"python\s+tools/hpc_validate\.py([^\n]+)", collapsed)
        assert invocations, f"{fname} does not invoke tools/hpc_validate.py"

        found_expected_grid = False
        for raw_args in invocations:
            concrete = raw_args.replace("${r}", "2")
            argv = shlex.split(concrete)
            parsed = parser.parse_args(argv)
            if parsed.gpu_grid == expected_grid:
                found_expected_grid = True
        assert found_expected_grid, f"{fname} missing expected --gpu-grid {expected_grid}"
        if fname == "run_1n2g.sbatch":
            cpu_invocations = [a for a in invocations if "--device cpu" in a]
            assert cpu_invocations, "run_1n2g.sbatch missing CPU rank sweep"
            assert all("--skip-abort" in a for a in cpu_invocations)


@pytest.mark.ci
def test_hpc_abort_env_sanitization_and_marker_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    sanitize = _hpc_mod["_sanitized_mpi_subprocess_env"]
    monkeypatch.setenv("PMIX_RANK", "0")
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "4")
    monkeypatch.setenv("OMPI_MCA_orte_hnp_uri", "tcp://127.0.0.1:1234")
    monkeypatch.setenv("OMPI_MCA_ORTE_JOBID", "9")
    monkeypatch.setenv("OMPI_MCA_ess_base_vpid", "0")
    monkeypatch.setenv("OMPI_MCA_btl", "^openib,ofi")
    monkeypatch.setenv("OMPI_MCA_mtl", "^ofi")
    monkeypatch.setenv("SLURM_STEP_ID", "12")
    monkeypatch.setenv("SLURM_LOCALID", "1")
    monkeypatch.setenv("KEEP_CUSTOM_HPC_VAR", "yes")
    cleaned = sanitize()
    # Windows os.environ uppercases keys; verify stripping/preservation case-insensitively.
    cleaned_upper = {k.upper(): v for k, v in cleaned.items()}
    for stripped in (
        "PMIX_RANK",
        "OMPI_COMM_WORLD_SIZE",
        "OMPI_MCA_orte_hnp_uri",
        "OMPI_MCA_ORTE_JOBID",
        "OMPI_MCA_ess_base_vpid",
        "SLURM_STEP_ID",
        "SLURM_LOCALID",
    ):
        assert stripped.upper() not in cleaned_upper
    assert cleaned_upper["OMPI_MCA_BTL"] == "^openib,ofi"
    assert cleaned_upper["OMPI_MCA_MTL"] == "^ofi"
    assert cleaned_upper["UCX_VFS_ENABLE"] == "n"
    assert cleaned_upper["KEEP_CUSTOM_HPC_VAR"] == "yes"
    assert cleaned_upper["PYTHONDONTWRITEBYTECODE"] == "1"


def test_hpc_validate_local_test_end_to_end(tmp_path: Path) -> None:
    report_path = tmp_path / "hpc_local_report.json"
    cmd = [
        sys.executable,
        str(HPC_SCRIPT),
        "--local-test",
        "--modes",
        "off,auto",
        "--cpu-ranks",
        "1,2,4,6",
        "--device",
        "cpu",
        "--abort-timeout",
        "60",
        "--out",
        str(report_path),
    ]
    proc = subprocess.run(
        cmd, cwd=REPO, env=_clean_env(), capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert report_path.is_file()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["schema_version"] == 1
    assert report["report_kind"] == "hpc_validate"
    assert report["git_commit"] == _git_rev("HEAD")
    assert report["git_src_tree"] == _git_rev("HEAD:src")
    assert report["git_tests_tree"] == _git_rev("HEAD:tests")
    assert report["passed"] is True

    checks = report["checks"]
    for name in (
        "parity",
        "cpu_rank_sweep",
        "device_binding",
        "ucx_host_staging",
        "scaling",
        "memory_onp_and_publish",
        "clean_abort",
    ):
        assert checks[name]["passed"] is True, f"Check {name!r} failed: {checks[name]}"

    # Parity cases: FP64 <= 1e-12 and FP32 <= 1e-5
    parity_cases = {c["case"]: c for c in checks["parity"]["cases"]}
    for expected_case in (
        "q2_rk4_nonperiodic_fp64",
        "q2_rk4_periodic_fp64",
        "q3_rk4_nonperiodic_fp64",
        "q2_rkl2_nonperiodic_fp64",
        "q2_rk4_nonperiodic_fp32",
    ):
        assert expected_case in parity_cases
        assert parity_cases[expected_case]["rel_linf"] <= parity_cases[expected_case]["tolerance"]

    # CPU rank sweep: 1, 2, 4, 6 ranks
    sweep_ranks = [c["ranks"] for c in checks["cpu_rank_sweep"]["cases"]]
    assert sweep_ranks == [1, 2, 4, 6]
    assert all(c["rel_linf"] <= 1e-12 for c in checks["cpu_rank_sweep"]["cases"])

    # UCX host-staging fallback
    ucx = checks["ucx_host_staging"]
    assert ucx["ucx_tls"] == "rc,sm,^cuda"
    assert ucx["resolved_cuda_aware"] is False
    assert ucx["runtime_cuda_aware"] is False
    assert ucx["rel_linf"] <= 1e-12

    # O(N/P) local DOFs & rank-0 archive publishing
    mem = checks["memory_onp_and_publish"]
    assert mem["max_local_to_global_dof_ratio"] < 0.85
    assert mem["rank0_meta_publish_ok"] is True

    # Bounded-timeout clean abort (2-rank injected marker verified in output)
    abort = checks["clean_abort"]
    assert abort["returncode"] != 0
    assert abort["marker_found"] is True
    assert abort["expected_marker"] == "injected rank-1 abort failure"
    assert abort["elapsed_s"] <= 60.0


# ---------------------------------------------------------------------------
# WS9.2: Offline full-suite runner gates (G6, G8, G14, G15)
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_compare_benchmarks_g8_regression_gate() -> None:
    compare_benchmarks = _full_mod["compare_benchmarks"]

    baseline: dict[str, Any] = {
        "environment": {"gpu": {"available": True}},
        "benchmarks": [
            {
                "key": "struct_3d_q4_cpu_fp64",
                "device": "cpu",
                "ms_per_step": 10.0,
                "setup_s": 0.20,
                "ram_delta_mb": 4.0,
                "peak_vram_mb": 0.0,
                "preflight_mem_est_mb": 4.0,
            },
            {
                "key": "struct_3d_q4_gpu_fp64",
                "device": "cuda:0",
                "ms_per_step": 2.0,
                "setup_s": 0.15,
                "ram_delta_mb": 2.0,
                "peak_vram_mb": 22.0,
                "preflight_mem_est_mb": 20.0,
            },
            {
                "key": "setup_coloring_uhex_3d_q3",
                "device": "cpu",
                "ms_per_step": None,
                "setup_s": 0.50,
                "ram_delta_mb": 1.0,
                "peak_vram_mb": 0.0,
                "preflight_mem_est_mb": None,
            },
            {
                "key": "setup_tiny_fast",
                "device": "cpu",
                "ms_per_step": None,
                "setup_s": 0.002,
                "ram_delta_mb": 0.1,
                "peak_vram_mb": 0.0,
                "preflight_mem_est_mb": None,
            },
        ],
    }

    # Within 5% tolerance (+4.5%) and speedup (-15%) passes; sub-10ms noise ignored
    ok_cur = json.loads(json.dumps(baseline))
    ok_cur["benchmarks"][0]["ms_per_step"] = 10.45  # +4.5%
    ok_cur["benchmarks"][1]["ms_per_step"] = 1.70  # -15.0%
    ok_cur["benchmarks"][2]["setup_s"] = 0.52  # +4.0%
    ok_cur["benchmarks"][3]["setup_s"] = 0.004  # below 10ms noise floor
    res_ok = compare_benchmarks(baseline, ok_cur, max_regression_pct=5.0)
    assert res_ok["passed"] is True
    assert res_ok["regressions"] == []
    assert res_ok["compared_count"] == 4
    assert len(res_ok["memory_audit"]) == 2

    # Simulated >5% solver regression (+5.5%) must fail and name the benchmark
    reg_cur = json.loads(json.dumps(baseline))
    reg_cur["benchmarks"][0]["ms_per_step"] = 10.55  # +5.5%
    res_reg = compare_benchmarks(baseline, reg_cur, max_regression_pct=5.0)
    assert res_reg["passed"] is False
    assert res_reg["regression_count"] == 1
    assert res_reg["regressions"][0]["key"] == "struct_3d_q4_cpu_fp64"
    assert res_reg["regressions"][0]["metric"] == "ms_per_step"
    assert res_reg["regressions"][0]["delta_pct"] == pytest.approx(5.5, abs=1e-3)

    # Simulated >5% setup-only regression (+12%) must fail
    setup_reg = json.loads(json.dumps(baseline))
    setup_reg["benchmarks"][2]["setup_s"] = 0.56  # +12%
    res_setup = compare_benchmarks(baseline, setup_reg, max_regression_pct=5.0)
    assert res_setup["passed"] is False
    assert [r["key"] for r in res_setup["regressions"]] == ["setup_coloring_uhex_3d_q3"]

    # CPU-only host omitting GPU benchmarks passes and records skipped_no_gpu
    cpu_only = {
        "environment": {"gpu": {"available": False}},
        "benchmarks": [b for b in baseline["benchmarks"] if b["device"] == "cpu"],
    }
    res_cpu = compare_benchmarks(baseline, cpu_only, max_regression_pct=5.0)
    assert res_cpu["passed"] is True
    assert res_cpu["skipped_no_gpu"] == ["struct_3d_q4_gpu_fp64"]
    assert res_cpu["missing_in_current"] == []

    # Silently dropping expected benchmarks must fail Gate G8 unless allow_missing=True
    dropped_gpu_host = {
        "environment": {"gpu": {"available": True}},
        "benchmarks": [baseline["benchmarks"][0]],
    }
    res_missing = compare_benchmarks(baseline, dropped_gpu_host, max_regression_pct=5.0)
    assert res_missing["passed"] is False
    assert set(res_missing["missing_in_current"]) == {
        "struct_3d_q4_gpu_fp64",
        "setup_coloring_uhex_3d_q3",
        "setup_tiny_fast",
    }
    res_allowed = compare_benchmarks(
        baseline, dropped_gpu_host, max_regression_pct=5.0, allow_missing=True
    )
    assert res_allowed["passed"] is True


@pytest.mark.ci
def test_evaluate_coverage_g6_gate(tmp_path: Path) -> None:
    evaluate_coverage = _full_mod["evaluate_coverage"]

    def _write_cov(name: str, stmts: int, cov: int, branches: int, cov_br: int) -> Path:
        p = tmp_path / name
        payload = {
            "totals": {
                "num_statements": stmts,
                "covered_lines": cov,
                "num_branches": branches,
                "covered_branches": cov_br,
                "percent_covered": 100.0 * (cov + cov_br) / max(1, stmts + branches),
            },
            "files": {
                "src/wavesimfem/example.py": {
                    "summary": {
                        "num_statements": stmts,
                        "covered_lines": cov,
                        "num_branches": branches,
                        "covered_branches": cov_br,
                    }
                }
            },
        }
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    ok_p = _write_cov("ok.json", 1000, 920, 400, 330)  # 92% line, 82.5% branch
    r_ok = evaluate_coverage(ok_p, min_line_cov=90.0, min_branch_cov=80.0)
    assert r_ok["passed"] is True
    assert r_ok["line_pct"] == 92.0
    assert r_ok["branch_pct"] == 82.5

    low_line = _write_cov("low_line.json", 1000, 895, 400, 340)  # 89.5% line
    r_line = evaluate_coverage(low_line, min_line_cov=90.0, min_branch_cov=80.0)
    assert r_line["passed"] is False
    assert any("line coverage" in f for f in r_line["failures"])

    low_br = _write_cov("low_br.json", 1000, 950, 400, 316)  # 79.0% branch
    r_br = evaluate_coverage(low_br, min_line_cov=90.0, min_branch_cov=80.0)
    assert r_br["passed"] is False
    assert any("branch coverage" in f for f in r_br["failures"])

    r_unenforced = evaluate_coverage(
        low_br, min_line_cov=90.0, min_branch_cov=80.0, enforce_gate=False
    )
    assert r_unenforced["gate_met"] is False
    assert r_unenforced["passed"] is True


@pytest.mark.ci
def test_docs_check_and_extra_envs(tmp_path: Path) -> None:
    run_docs_check = _full_mod["run_docs_check"]
    parse_extra_env = _full_mod["parse_extra_env"]
    run_extra_envs = _full_mod["run_extra_envs"]

    docs_ok = run_docs_check(REPO, quick=True)
    assert docs_ok["passed"] is True
    assert docs_ok["cells_checked"] >= 4
    assert docs_ok["readme_yaml_blocks"] >= 1

    # Broken notebook syntax must fail
    bad_nb_dir = tmp_path / "notebooks"
    bad_nb_dir.mkdir()
    (bad_nb_dir / "quickstart.ipynb").write_text(
        json.dumps({"cells": [{"cell_type": "code", "source": ["def broken(:\n"]}]}),
        encoding="utf-8",
    )
    docs_bad = run_docs_check(tmp_path, quick=True)
    assert docs_bad["passed"] is False
    assert "SyntaxError" in docs_bad["error"]

    # Missing notebook must fail
    docs_missing = run_docs_check(tmp_path / "missing_repo", quick=True)
    assert docs_missing["passed"] is False

    # Extra env parsing & execution
    with pytest.raises(ValueError, match="expected NAME=CMD"):
        parse_extra_env("no_equals_sign")
    with pytest.raises(ValueError, match="non-empty"):
        parse_extra_env("name=")

    ex_ok = run_extra_envs([f'py_ver="{sys.executable}" -V'], cwd=REPO)
    assert ex_ok["passed"] is True
    assert ex_ok["runs"][0]["returncode"] == 0

    ex_fail = run_extra_envs([f'py_fail="{sys.executable}" -c "import sys; sys.exit(3)"'], cwd=REPO)
    assert ex_fail["passed"] is False
    assert ex_fail["runs"][0]["returncode"] == 3


@pytest.mark.ci
def test_full_suite_failing_extra_env_flips_overall_passed(tmp_path: Path) -> None:
    report_path = tmp_path / "fail_extra.json"
    cmd = [
        sys.executable,
        str(FULL_SUITE_SCRIPT),
        "--quick-selftest",
        "--skip-coverage",
        "--skip-benchmarks",
        "--skip-docs",
        "--pytest-args",
        "tests/unit/test_release_checks.py -k test_release_reads_version -q",
        "--extra-env",
        f'broken_env="{sys.executable}" -c "import sys; sys.exit(2)"',
        "--out",
        str(report_path),
    ]
    proc = subprocess.run(
        cmd, cwd=REPO, env=_clean_env(), capture_output=True, text=True, check=False
    )
    assert proc.returncode == 1
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["pytest"]["passed"] is True
    assert report["extra_envs"]["passed"] is False
    assert report["passed"] is False


def test_full_suite_quick_selftest_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("pytest_cov")
    report_path = tmp_path / "full_suite_selftest.json"
    repo_cov_before = (REPO / ".coverage").exists()
    baseline_arg: list[str] = []
    if not (REPO / "benchmarks" / "baseline.json").is_file():
        synth_baseline = tmp_path / "baseline.json"
        synth_baseline.write_text(
            json.dumps(
                {
                    "environment": {"gpu": {"available": False}},
                    "benchmarks": [
                        {
                            "key": "struct_2d_q2_cpu_fp64",
                            "device": "cpu",
                            "ms_per_step": 1.0,
                            "setup_s": 0.05,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        baseline_arg = ["--baseline", str(synth_baseline)]
    cmd = [
        sys.executable,
        str(FULL_SUITE_SCRIPT),
        "--quick-selftest",
        *baseline_arg,
        "--extra-env",
        f'py_smoke="{sys.executable}" -V',
        "--out",
        str(report_path),
    ]
    proc = subprocess.run(
        cmd, cwd=REPO, env=_clean_env(), capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert report_path.is_file()
    if not repo_cov_before:
        assert not (REPO / ".coverage").exists(), "full_suite.py must not leave .coverage in repo"

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["schema_version"] == 1
    assert report["report_kind"] == "full_suite"
    assert report["quick_selftest"] is True
    assert report["git_commit"] == _git_rev("HEAD")
    assert report["git_src_tree"] == _git_rev("HEAD:src")
    assert report["git_tests_tree"] == _git_rev("HEAD:tests")
    assert report["passed"] is True
    assert report["pytest"]["passed"] is True
    assert report["pytest"]["tests"] >= 1
    assert report["coverage"]["passed"] is True
    assert report["coverage"]["num_statements"] > 0
    assert report["coverage"]["line_pct"] > 0.0
    assert report["benchmarks"]["passed"] is True
    assert report["benchmarks"]["compared_count"] >= 1
    assert report["docs"]["passed"] is True
    assert report["extra_envs"]["passed"] is True


def test_full_suite_coverage_gate_failure_flips_passed(tmp_path: Path) -> None:
    pytest.importorskip("pytest_cov")
    report_path = tmp_path / "cov_fail.json"
    cmd = [
        sys.executable,
        str(FULL_SUITE_SCRIPT),
        "--pytest-args",
        "tests/unit/test_units_sources.py -q",
        "--skip-benchmarks",
        "--skip-docs",
        "--min-line-cov",
        "99.9",
        "--min-branch-cov",
        "99.9",
        "--out",
        str(report_path),
    ]
    proc = subprocess.run(
        cmd, cwd=REPO, env=_clean_env(), capture_output=True, text=True, check=False
    )
    assert proc.returncode == 1
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["pytest"]["passed"] is True
    assert report["coverage"]["gate_enforced"] is True
    assert report["coverage"]["passed"] is False
    assert report["passed"] is False


@pytest.mark.ci
def test_hpc_validate_local_2x2_grid_all_channels_and_scaling_fields(tmp_path: Path) -> None:
    """--local-test honors --gpu-grid 2x2 (4 ranks), checks all channels+energy, and marks scaling threshold (MPI-F002)."""
    report_path = tmp_path / "hpc_local_2x2.json"
    cmd = [
        sys.executable,
        str(HPC_SCRIPT),
        "--local-test",
        "--gpu-grid",
        "2x2",
        "--modes",
        "off",
        "--cpu-ranks",
        "1,2",
        "--device",
        "cpu",
        "--skip-abort",
        "--out",
        str(report_path),
    ]
    proc = subprocess.run(
        cmd, cwd=REPO, env=_clean_env(), capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["environment"]["mpi_ranks"] == 4
    assert report["environment"]["mpi_grid"] == [2, 2]
    assert report["checks"]["scaling"]["threshold_enforced"] is False
    parity_cases = {c["case"]: c for c in report["checks"]["parity"]["cases"]}
    assert "q2_rk4_displacement_fp64" in parity_cases
    disp_case = parity_cases["q2_rk4_displacement_fp64"]
    assert set(disp_case["channel_errors"]) == {
        "sensor_data_x",
        "sensor_data_y",
        "sensor_data_z",
    }
    assert disp_case["energy_rel_linf"] <= 1e-12


@pytest.mark.ci
def test_hpc_compare_results_catches_non_primary_channel_and_energy_errors() -> None:
    """_compare_results catches corruption in secondary channels & fluid_energy (MPI-F002)."""
    from types import SimpleNamespace

    import numpy as np

    cmp = _hpc_mod["_compare_results"]
    ref = SimpleNamespace(
        times=np.array([0.0, 1.0]),
        histories={
            "sensor_data_x": np.array([[1.0], [2.0]]),
            "sensor_data_y": np.array([[1.0], [2.0]]),
            "sensor_data_z": np.array([[1.0], [2.0]]),
        },
        fluid_energy=np.array([[1.0, 0.5], [0.8, 0.7]]),
    )
    bad_z = SimpleNamespace(
        times=ref.times.copy(),
        histories={**ref.histories, "sensor_data_z": np.array([[1.0], [-2.0]])},
        fluid_energy=ref.fluid_energy.copy(),
    )
    rel_z, ch_z, _ = cmp(ref, bad_z)
    assert rel_z > 1.0 and ch_z["sensor_data_z"] > 1.0

    bad_e = SimpleNamespace(
        times=ref.times.copy(),
        histories=dict(ref.histories),
        fluid_energy=np.array([[1.0, 0.5], [5.0, 0.7]]),
    )
    rel_e, _, e_err = cmp(ref, bad_e)
    assert rel_e > 0.5 and e_err > 0.5


@pytest.mark.ci
def test_hpc_abort_launcher_slurm_detection_and_real_mpi_abort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_build_mpi_abort_command prefers srun inside Slurm; _inject_abort_worker calls comm.Abort(1) (MPI-F001)."""
    import types

    build_cmd = _hpc_mod["_build_mpi_abort_command"]
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setenv("SLURM_STEP_ID", "7")
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/srun" if name == "srun" else None)
    launch = build_cmd("/tmp/hpc_validate.py")
    assert launch is not None
    cmd, env = launch
    assert cmd[0] == "/usr/bin/srun" and "--mpi=pmix" in cmd
    assert env["SLURM_JOB_ID"] == "12345"
    assert "SLURM_STEP_ID" not in env

    # Mock mpi4py so _inject_abort_worker takes the real-MPI path and verify comm.Abort(1) is called
    abort_calls: list[int] = []

    class _FakeMPIRequest:
        @staticmethod
        def Waitall(_reqs: list[Any]) -> None:
            pass

    class _FakeComm:
        def Get_rank(self) -> int:
            return 1

        def Get_size(self) -> int:
            return 2

        def allreduce(self, val: Any, op: Any = None) -> Any:
            return val

        def Abort(self, code: int = 1) -> None:
            abort_calls.append(int(code))

    fake_mpi = types.SimpleNamespace(
        COMM_WORLD=_FakeComm(),
        SUM=1,
        MIN=2,
        MAX=3,
        Request=_FakeMPIRequest,
    )
    fake_pkg = types.ModuleType("mpi4py")
    fake_pkg.MPI = fake_mpi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mpi4py", fake_pkg)
    rc = _hpc_mod["_inject_abort_worker"]()
    assert rc == 1
    assert len(abort_calls) >= 1 and all(c == 1 for c in abort_calls)


@pytest.mark.ci
def test_hpc_local_abort_ignores_mpi4py_and_device_binding_wraps_comm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--local-test abort path uses LocalMPIComm even with mpi4py loaded; binding check wraps comm."""
    import types

    mpi_abort_called: list[int] = []
    shared_split_called: list[int] = []

    class _SharedComm:
        def Get_rank(self) -> int:
            return 0

        def Free(self) -> None:
            pass

    class _FakeComm:
        def Get_rank(self) -> int:
            return 0

        def Get_size(self) -> int:
            return 1

        def Split_type(self, split_type: int) -> _SharedComm:
            shared_split_called.append(int(split_type))
            return _SharedComm()

        def gather(self, val: Any, root: int = 0) -> list[Any]:
            return [val]

        def Abort(self, code: int = 1) -> None:
            mpi_abort_called.append(int(code))

    fake_mpi = types.SimpleNamespace(
        COMM_WORLD=_FakeComm(),
        COMM_TYPE_SHARED=99,
        SUM=1,
        MIN=2,
        MAX=3,
        Request=types.SimpleNamespace(Waitall=lambda _r: None),
    )
    fake_pkg = types.ModuleType("mpi4py")
    fake_pkg.MPI = fake_mpi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mpi4py", fake_pkg)

    with pytest.raises(RuntimeError, match=_hpc_mod["_INJECTED_ABORT_MARKER"]):
        _hpc_mod["_inject_abort_worker"](local_test=True)
    assert mpi_abort_called == []

    for env_var in (
        "SLURM_LOCALID",
        "OMPI_COMM_WORLD_LOCAL_RANK",
        "PMI_LOCAL_RANK",
        "MV2_COMM_WORLD_LOCAL_RANK",
    ):
        monkeypatch.delenv(env_var, raising=False)
    res = _hpc_mod["_run_device_binding_check"](local_test=False, comm=_FakeComm(), device="cpu")
    assert res["passed"] is True
    assert shared_split_called == [99]


@pytest.mark.ci
def test_hpc_measure_local_dofs_aborts_peer_ranks_on_single_rank_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_measure_local_dofs_local_mpi aborts peer threads instead of deadlocking on rank-1 fault."""
    from wavesimfem.matrix_free import mpi_3d

    orig_build = mpi_3d.build_local_submodel_3d

    def _flaky_build(cfg: Any, decomp: Any, comm: Any, summary: Any = None) -> Any:
        if decomp.rank == 1:
            raise RuntimeError("injected rank-1 submodel failure")
        return orig_build(cfg, decomp, comm, summary)

    monkeypatch.setattr(mpi_3d, "build_local_submodel_3d", _flaky_build)
    cfg = _hpc_mod["_coupled_3d_cfg"](nx=4, nz=4, n_steps=2, device="cpu")
    with pytest.raises(RuntimeError, match="injected rank-1 submodel failure"):
        _hpc_mod["_measure_local_dofs_local_mpi"](
            cfg, nx_global=4, nz_global=4, degree=1, mpi_grid=(2, 1)
        )


@pytest.mark.ci
def test_hpc_main_normalizes_auto_grid_case_and_rejects_bad_abort_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """main() handles --gpu-grid AUTO in --local-test mode and rejects non-positive --abort-timeout."""
    main = _hpc_mod["main"]
    with pytest.raises(ValueError, match="--abort-timeout"):
        main(["--local-test", "--abort-timeout", "0", "--out", str(tmp_path / "r.json")])
    with pytest.raises(ValueError, match="--abort-timeout"):
        main(["--local-test", "--abort-timeout", "nan", "--out", str(tmp_path / "r.json")])

    seen_grids: list[tuple[int, int]] = []

    def _stub_ok(*_a: Any, **kw: Any) -> dict[str, Any]:
        if "mpi_grid" in kw:
            seen_grids.append(kw["mpi_grid"])
        return {"passed": True}

    g = main.__globals__
    monkeypatch.setitem(g, "_run_parity_checks", _stub_ok)
    monkeypatch.setitem(g, "_run_cpu_rank_sweep_check", _stub_ok)
    monkeypatch.setitem(g, "_run_device_binding_check", _stub_ok)
    monkeypatch.setitem(g, "_run_ucx_host_staging_check", _stub_ok)
    monkeypatch.setitem(
        g,
        "_run_scaling_and_memory_checks",
        lambda *_a, **_kw: ({"passed": True}, {"passed": True}),
    )
    out = tmp_path / "auto_upper.json"
    rc = main(
        ["--local-test", "--gpu-grid", "AUTO", "--device", "cpu", "--skip-abort", "--out", str(out)]
    )
    assert rc == 0
    assert seen_grids and all(grid == (2, 1) for grid in seen_grids)
    assert json.loads(out.read_text(encoding="utf-8"))["config"]["gpu_grid"] == [2, 1]
