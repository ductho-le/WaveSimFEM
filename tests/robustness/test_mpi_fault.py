"""Fault Mode 4: Exceptions inside ``LocalMPIComm`` halo exchanges and collectives.

Contract:
  An exception raised inside ``LocalMPIComm`` (``Isend``, ``Irecv``, ``Waitall``,
  ``allreduce_max``, ``allreduce_sum``, ``bcast``, ``gather``) during
  ``run_local_mpi_3d`` / ``solve_matrix_free_mpi_3d`` MUST propagate cleanly
  without hanging/deadlocking peer ranks or leaving leaked state, and subsequent
  normal MPI runs must succeed.
"""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
from tests.robustness._fixtures import tiny_3d_solid_cfg

from wavesimfem.matrix_free.mpi_3d import (
    LocalMPIComm,
    run_local_mpi_3d,
    solve_matrix_free_mpi_3d,
)


class _FaultySingleRankComm(LocalMPIComm):
    """Subclass of ``LocalMPIComm`` that injects ``RuntimeError`` on a chosen method."""

    def __init__(self, base: LocalMPIComm, *, fail_method: str) -> None:
        super().__init__(base.Get_rank(), base.Get_size(), base._fabric)
        self._fail_method = fail_method

    def allreduce_max(self, value: float) -> float:
        if self._fail_method == "allreduce_max":
            raise RuntimeError("injected subclass allreduce_max failure")
        return super().allreduce_max(value)

    def bcast(self, value: Any, root: int = 0) -> Any:
        if self._fail_method == "bcast":
            raise RuntimeError("injected subclass bcast failure")
        return super().bcast(value, root=root)

    def gather(self, value: Any, root: int = 0) -> list[Any] | None:
        if self._fail_method == "gather":
            raise RuntimeError("injected subclass gather failure")
        return super().gather(value, root=root)

    def Gatherv(self, sendbuf: Any, recvbuf: Any, root: int = 0) -> None:
        if self._fail_method == "Gatherv":
            raise RuntimeError("injected subclass Gatherv failure")
        super().Gatherv(sendbuf, recvbuf, root=root)


@pytest.mark.ci
@pytest.mark.parametrize(
    "method", ["Isend", "Irecv", "Waitall", "allreduce_max", "Gatherv", "bcast"]
)
def test_local_mpi_symmetric_fault_propagates_and_recovers(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """When every rank hits a transport RuntimeError in LocalMPIComm, it propagates without hanging."""
    cfg = tiny_3d_solid_cfg()

    def _boom(self: LocalMPIComm, *_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError(f"injected symmetric {method} failure on rank {self.Get_rank()}")

    monkeypatch.setattr(LocalMPIComm, method, _boom)
    with pytest.raises(RuntimeError, match=f"injected symmetric {method} failure"):
        run_local_mpi_3d(cfg, mpi_grid=(2, 1), device="cpu", quiet=True)

    # Subsequent normal multi-rank run succeeds cleanly
    monkeypatch.undo()
    res = run_local_mpi_3d(cfg, mpi_grid=(2, 1), device="cpu", quiet=True)
    assert np.isfinite(res.sensor_data_y).all()
    assert res.runtime["mpi_ranks"] == 2


@pytest.mark.ci
@pytest.mark.parametrize("method", ["allreduce_max", "gather", "Gatherv", "bcast"])
def test_solve_matrix_free_mpi_3d_subclassed_comm_fault(method: str) -> None:
    """Directly passing a failing ``LocalMPIComm`` subclass to ``solve_matrix_free_mpi_3d`` raises cleanly."""
    cfg = tiny_3d_solid_cfg()
    base_comm = LocalMPIComm.create_group(1)[0]
    faulty = _FaultySingleRankComm(base_comm, fail_method=method)
    with pytest.raises(RuntimeError, match=f"injected subclass {method} failure"):
        solve_matrix_free_mpi_3d(cfg, comm=faulty, mpi_grid=(1, 1), device="cpu", quiet=True)


def _run_asymmetric_mpi_probe(
    method: str, timeout_s: float = 15.0, *, fail_rank: int = 0
) -> subprocess.CompletedProcess[str]:
    """Run an asymmetric single-rank fault in a bounded subprocess so deadlocks never hang pytest."""
    cfg_json = json.dumps(tiny_3d_solid_cfg())
    script = f"""
import json
from unittest import mock
from wavesimfem.matrix_free.mpi_3d import LocalMPIComm, run_local_mpi_3d

cfg = json.loads({cfg_json!r})
orig = getattr(LocalMPIComm, {method!r})

def flaky(self, *args, **kwargs):
    if self.Get_rank() == {int(fail_rank)}:
        raise RuntimeError("injected single-rank {method} failure on rank {int(fail_rank)}")
    return orig(self, *args, **kwargs)

with mock.patch.object(LocalMPIComm, {method!r}, flaky):
    try:
        run_local_mpi_3d(cfg, mpi_grid=(2, 1), device="cpu", quiet=True)
    except RuntimeError as exc:
        print("CLEAN_PROPAGATION:", exc)
        raise SystemExit(0)
raise SystemExit(2)
"""
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )


@pytest.mark.ci
@pytest.mark.parametrize(
    "method", ["Isend", "Irecv", "Waitall", "allreduce_max", "Gatherv", "bcast"]
)
def test_local_mpi_single_rank_fault_does_not_deadlock(method: str) -> None:
    """Single-rank exception inside LocalMPIComm must abort peer ranks instead of deadlocking."""
    try:
        proc = _run_asymmetric_mpi_probe(method, timeout_s=15.0, fail_rank=0)
    except subprocess.TimeoutExpired:
        pytest.fail(
            f"run_local_mpi_3d deadlocked for >15s when rank 0 raised RuntimeError in {method}"
        )
    assert proc.returncode == 0, f"Unexpected exit {proc.returncode}: {proc.stderr}"
    assert f"injected single-rank {method} failure on rank 0" in proc.stdout


@pytest.mark.ci
def test_local_mpi_nonzero_rank_fault_surfaces_root_cause() -> None:
    """A fault on a non-zero rank must abort rank 0 and surface the original exception."""
    proc = _run_asymmetric_mpi_probe("allreduce_max", timeout_s=15.0, fail_rank=1)
    assert proc.returncode == 0, f"Unexpected exit {proc.returncode}: {proc.stderr}"
    assert "injected single-rank allreduce_max failure on rank 1" in proc.stdout
