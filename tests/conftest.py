"""Shared pytest fixtures and module-loading helpers for the WaveSimFEM test suite."""

from __future__ import annotations

import importlib.util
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
