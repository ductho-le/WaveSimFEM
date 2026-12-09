"""Console entry point for the standalone ``wavesim`` CLI.

Optionally honours explicit user BLAS/OpenMP thread environment variables
without overriding them, then dispatches to :func:`wavesimfem.cli.main`.
"""

from __future__ import annotations

import os
from collections.abc import MutableMapping

THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
)


def cap_blas_threads(
    env: MutableMapping[str, str] | None = None, *, max_threads: int | None = 1
) -> None:
    """Set unset BLAS/OpenMP thread pool variables without overriding explicit user values."""
    if max_threads is None or max_threads < 1:
        return
    target: MutableMapping[str, str] = os.environ if env is None else env
    val = str(int(max_threads))
    for name in THREAD_ENV_VARS:
        target.setdefault(name, val)


def main() -> None:
    """Run the ``wavesim`` command-line interface."""
    from wavesimfem.cli import main as cli_main

    cli_main()
