"""Container definitions, Pixi manifest, and GHCR workflow contract tests."""

from __future__ import annotations

import os
import re
import stat
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]


def _env_pins() -> dict[str, str]:
    env = yaml.safe_load((REPO / "environment.yml").read_text(encoding="utf-8"))
    pins: dict[str, str] = {}
    for dep in env["dependencies"]:
        if isinstance(dep, str) and "=" in dep:
            name, spec = dep.split("=", 1)
            pins[name.strip()] = spec.lstrip("=").strip()
    return pins


def test_dockerfile_pin_targets_and_hpc_safe_env() -> None:
    pins = _env_pins()
    dolfinx_ver = pins["fenics-dolfinx"]
    dockerfile = (REPO / "Dockerfile").read_text(encoding="utf-8")

    assert f"ARG DOLFINX_TAG=v{dolfinx_ver}" in dockerfile
    assert "FROM ghcr.io/fenics/dolfinx/dolfinx:${DOLFINX_TAG} AS base" in dockerfile
    assert "FROM base AS cuda" in dockerfile
    assert "FROM base AS cpu" in dockerfile
    assert dockerfile.rindex("FROM base AS cpu") > dockerfile.rindex("FROM base AS cuda")
    assert '"cupy-cuda12x[ctk]>=13"' in dockerfile
    assert "COPY configs /opt/wavesimfem/configs" in dockerfile
    assert "/usr/local/bin/wavesim-entrypoint" in dockerfile
    assert "constraints.txt" in dockerfile

    # Hardcoding shared /tmp cache paths in Docker ENV would cause cross-user
    # collisions when the image is pulled via Apptainer on multi-tenant HPC nodes.
    env_lines = "\n".join(
        line for line in dockerfile.splitlines() if re.match(r"^\s*(ENV\s|[A-Z_]+=)", line)
    )
    for forbidden in ("XDG_CACHE_HOME=", "MPLCONFIGDIR=", "CUPY_CACHE_DIR="):
        assert forbidden not in env_lines


@pytest.mark.parametrize(
    ("filename", "is_cuda"),
    [("Apptainer.def", False), ("Apptainer.cuda.def", True)],
)
def test_apptainer_definitions_match_dolfinx_pin_and_singularity_compat(
    filename: str, is_cuda: bool
) -> None:
    pins = _env_pins()
    dolfinx_ver = pins["fenics-dolfinx"]
    text = (REPO / "containers" / filename).read_text(encoding="utf-8")

    assert "Bootstrap: docker" in text
    assert f"From: ghcr.io/fenics/dolfinx/dolfinx:v{dolfinx_ver}" in text
    for section in ("%labels", "%help", "%files", "%post", "%environment", "%runscript", "%test"):
        assert section in text
    # Avoid Apptainer-only %arguments so SingularityCE 3.x clusters can build too.
    assert "%arguments" not in text

    # Every source path referenced in %files must exist at the repository root.
    files_block = re.search(r"^%files\s*\n(.*?)(?=^%[a-z]+|\Z)", text, re.MULTILINE | re.DOTALL)
    assert files_block is not None
    entries = [
        line.strip().split()[0]
        for line in files_block.group(1).splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert entries
    for src in entries:
        assert (REPO / src).exists(), f"{filename} %files entry missing: {src}"

    if is_cuda:
        assert '"cupy-cuda12x[ctk]>=13"' in text
        assert "import cupy" in text
    else:
        assert "cupy" not in text.lower()


def test_entrypoint_syntax_and_unwritable_home_fallback(tmp_path: Path) -> None:
    entrypoint = REPO / "containers" / "entrypoint.sh"
    assert entrypoint.is_file()
    assert entrypoint.stat().st_mode & stat.S_IXUSR, "entrypoint.sh must be executable"

    # POSIX sh syntax check.
    subprocess.run(["sh", "-n", str(entrypoint)], check=True, capture_output=True, text=True)

    probe = (
        "import os, json; "
        "print(json.dumps({k: os.environ.get(k) for k in "
        "('HOME', 'XDG_CACHE_HOME', 'MPLCONFIGDIR', 'CUPY_CACHE_DIR')}))"
    )

    # 1. Missing/unwritable HOME falls back to per-UID subdirectories under TMPDIR.
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()
    missing_home = tmp_path / "does-not-exist"
    env_bad_home = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(missing_home),
        "TMPDIR": str(tmp_dir),
    }
    res = subprocess.run(
        [str(entrypoint), sys.executable, "-c", probe],
        env=env_bad_home,
        check=True,
        capture_output=True,
        text=True,
    )
    import json

    out = json.loads(res.stdout)
    expected_root = tmp_dir / f"wavesimfem-{os.getuid()}"
    assert Path(out["HOME"]) == expected_root
    assert Path(out["XDG_CACHE_HOME"]) == expected_root / "cache"
    assert Path(out["MPLCONFIGDIR"]) == expected_root / "matplotlib"
    assert Path(out["CUPY_CACHE_DIR"]) == expected_root / "cupy"
    assert stat.S_IMODE(expected_root.stat().st_mode) == 0o700
    for key in ("HOME", "XDG_CACHE_HOME", "MPLCONFIGDIR", "CUPY_CACHE_DIR"):
        assert Path(out[key]).is_dir()

    # 2. Writable HOME is preserved untouched.
    ok_home = tmp_path / "ok-home"
    ok_home.mkdir()
    env_ok = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(ok_home),
        "TMPDIR": str(tmp_dir),
    }
    res_ok = subprocess.run(
        [str(entrypoint), sys.executable, "-c", probe],
        env=env_ok,
        check=True,
        capture_output=True,
        text=True,
    )
    out_ok = json.loads(res_ok.stdout)
    assert Path(out_ok["HOME"]) == ok_home
    assert out_ok["XDG_CACHE_HOME"] is None


def test_pixi_manifest_stays_synced_with_environment_and_pyproject() -> None:
    pins = _env_pins()
    pixi = tomllib.loads((REPO / "pixi.toml").read_text(encoding="utf-8"))
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))

    assert pixi["workspace"]["channels"] == ["conda-forge"]
    assert set(pixi["workspace"]["platforms"]) >= {"linux-64", "osx-arm64"}

    deps = pixi["dependencies"]
    assert deps["fenics-dolfinx"].lstrip("=") == pins["fenics-dolfinx"]
    assert deps["petsc"] == pins["petsc"]
    assert deps["petsc4py"] == pins["petsc4py"]
    assert pixi["pypi-dependencies"]["wavesimfem"] == {"path": ".", "editable": True}

    dev_ruff = pixi["feature"]["dev"]["dependencies"]["ruff"].lstrip("=")
    assert dev_ruff == pins["ruff"]
    assert f"ruff=={dev_ruff}" in pyproject["project"]["optional-dependencies"]["dev"]

    cuda_platforms = pixi["feature"]["cuda"]["platforms"]
    assert all(p.startswith("linux-") for p in cuda_platforms)
    assert "ctk" in pixi["feature"]["cuda"]["pypi-dependencies"]["cupy-cuda12x"]["extras"]


def _containers_workflow() -> dict:
    path = REPO / ".github" / "workflows" / "containers.yml"
    if not path.is_file() and not (REPO / ".git").exists():
        pytest.skip("GitHub workflows are not shipped in source distributions")
    return yaml.safe_load(path.read_text("utf-8"))


def test_containers_workflow_yaml_and_sha_pinning() -> None:
    wf = _containers_workflow()
    jobs = wf["jobs"]
    assert {"smoke-test", "publish"} <= set(jobs)
    assert "smoke-test" in jobs["publish"]["needs"]

    sha_re = re.compile(r"^[^@]+@[0-9a-f]{40}$")
    for job_name, job in jobs.items():
        for step in job.get("steps", []):
            uses = step.get("uses")
            if uses is not None:
                assert sha_re.match(uses), f"Action in {job_name} not SHA-pinned: {uses!r}"


@pytest.mark.parametrize(
    ("ref_type", "ref_name", "target", "manual", "expected"),
    [
        (
            "tag",
            "v0.5.1",
            "cpu",
            "",
            [
                "ghcr.io/ductho-le/wavesimfem:0.5.1",
                "ghcr.io/ductho-le/wavesimfem:0.5",
                "ghcr.io/ductho-le/wavesimfem:latest",
            ],
        ),
        (
            "tag",
            "v0.5.1",
            "cuda",
            "",
            [
                "ghcr.io/ductho-le/wavesimfem:0.5.1-cuda",
                "ghcr.io/ductho-le/wavesimfem:0.5-cuda",
                "ghcr.io/ductho-le/wavesimfem:cuda",
            ],
        ),
        ("tag", "v0.6.0rc1", "cpu", "", ["ghcr.io/ductho-le/wavesimfem:0.6.0rc1"]),
        ("branch", "main", "cpu", "latest", ["ghcr.io/ductho-le/wavesimfem:latest"]),
        ("branch", "main", "cuda", "latest", ["ghcr.io/ductho-le/wavesimfem:cuda"]),
        ("branch", "main", "cuda", "edge", ["ghcr.io/ductho-le/wavesimfem:edge-cuda"]),
    ],
)
def test_containers_workflow_tag_computation(
    tmp_path: Path,
    ref_type: str,
    ref_name: str,
    target: str,
    manual: str,
    expected: list[str],
) -> None:
    wf = _containers_workflow()
    step = next(s for s in wf["jobs"]["publish"]["steps"] if s.get("id") == "meta")
    py_code = "\n".join(step["run"].splitlines()[1:-1])
    out_file = tmp_path / "github_output.txt"
    env = {
        **os.environ,
        "REPO_NAME": "ductho-le/WaveSimFEM",
        "REF_TYPE": ref_type,
        "REF_NAME": ref_name,
        "GIT_SHA": "0" * 40,
        "TARGET": target,
        "MANUAL_TAG": manual,
        "GITHUB_OUTPUT": str(out_file),
    }
    subprocess.run(
        [sys.executable, "-c", py_code], cwd=REPO, env=env, check=True, capture_output=True
    )
    match = re.search(r"tags<<EOF\n(.*?)\nEOF", out_file.read_text("utf-8"), re.DOTALL)
    assert match is not None
    assert match.group(1).splitlines() == expected


def test_sdist_manifest_includes_containers_and_pixi() -> None:
    manifest = (REPO / "MANIFEST.in").read_text(encoding="utf-8")
    for token in ("Dockerfile", ".dockerignore", "pixi.toml", "recursive-include containers"):
        assert token in manifest
