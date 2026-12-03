"""Shared pytest fixtures and subprocess helpers for the WaveSimFEM test suite."""

from __future__ import annotations

import importlib.util
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
TOOLS_DIR = REPO_ROOT / "tools"


@pytest.fixture(autouse=True)
def _restore_wavesim_log_level():
    """Keep logger level isolated across tests that invoke CLI flags like -q / -v."""
    from wavesimfem.reporting import logger

    level = logger.level
    yield
    logger.setLevel(level)


def load_tool_module(name: str, filename: str | None = None) -> ModuleType:
    """Load a script from ``tools/`` without mutating ``sys.modules``."""
    path = TOOLS_DIR / (filename or f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load tool module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mpi_world_size() -> int:
    """Return active MPI world size if ``mpi4py`` is loaded/available, else 1."""
    if "mpi4py" in sys.modules or importlib.util.find_spec("mpi4py") is not None:
        from mpi4py import MPI

        return int(MPI.COMM_WORLD.size)
    return 1


def find_mpi_launcher() -> str:
    """Locate ``mpiexec`` or skip the calling test cleanly."""
    if mpi_world_size() > 1:
        pytest.skip("Subprocess MPI tests must run from a single-rank pytest process")
    launcher = shutil.which("mpiexec") or str(Path(sys.executable).with_name("mpiexec"))
    if not Path(launcher).is_file():
        pytest.skip("MPI launcher unavailable")
    return launcher


def parse_mpi_ranks_env(default_ranks: tuple[int, ...] | None = None) -> tuple[int, ...]:
    """Parse ``WAVESIM_TEST_MPI_RANKS`` safely, ensuring rank 1 is included first."""
    env_ranks = os.environ.get("WAVESIM_TEST_MPI_RANKS")
    if not env_ranks:
        if default_ranks is not None:
            return default_ranks
        cpu_count = os.cpu_count() or 1
        return (1, 2, 4) if cpu_count >= 4 else (1, 2)
    parsed: list[int] = []
    for token in env_ranks.split(","):
        item = token.strip()
        if not item:
            continue
        try:
            value = int(item)
        except ValueError as exc:
            raise ValueError(
                f"WAVESIM_TEST_MPI_RANKS must be a comma-separated list of positive integers, "
                f"got {env_ranks!r}."
            ) from exc
        if value < 1:
            raise ValueError(f"WAVESIM_TEST_MPI_RANKS entries must be >= 1, got {value}.")
        if value not in parsed:
            parsed.append(value)
    if not parsed:
        raise ValueError(f"WAVESIM_TEST_MPI_RANKS did not specify any rank counts: {env_ranks!r}.")
    if 1 not in parsed:
        parsed.insert(0, 1)
    elif parsed[0] != 1:
        parsed.remove(1)
        parsed.insert(0, 1)
    return tuple(parsed)


def run_mpi_subprocess(
    cmd: list[str],
    *,
    cwd: Path | str | None = None,
    env: dict[str, str] | None = None,
    timeout: float = 90.0,
) -> subprocess.CompletedProcess[str]:
    """Run an MPI child process in its own session and kill the full process group on timeout."""
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        stdout, stderr = proc.communicate()
        raise subprocess.TimeoutExpired(cmd, timeout, output=stdout, stderr=stderr) from None
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
