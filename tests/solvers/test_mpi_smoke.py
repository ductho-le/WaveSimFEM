#!/usr/bin/env python3
"""Real 2-rank MPI smoke suite + LocalMPIComm CI tests.

Standalone execution under OpenMPI / MPICH::

    mpiexec --oversubscribe -n 2 python tests/solvers/test_mpi_smoke.py

Runs:
1. Two compact 3D parity cases (pure elastic solid + coupled solid/acoustic
   fluid) on 2 MPI ranks against the single-rank 3D matrix-free reference
   (relative error <= 1e-12).
2. One clean rank-1 failure abort test completing in < 60 s with non-zero exit
   code and the injected failure marker in output.

Also exposes ``@pytest.mark.ci`` unit tests exercising the exact same parity
configs and abort-harness helpers via ``run_local_mpi_3d`` so the smoke suite
stays continuously verified on hosts without ``mpi4py``.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.matrix_free import (
    build_matrix_free_model_3d,
    run_local_mpi_3d,
    solve_matrix_free,
    solve_matrix_free_mpi_3d,
)
from wavesimfem.matrix_free.mpi_3d import _MPI4PyWrapper
from wavesimfem.solvers import build_problem
from wavesimfem.storage import HistoryStore

HAS_REAL_MPI = (
    importlib.util.find_spec("mpi4py") is not None
    and (shutil.which("mpiexec") or shutil.which("mpirun")) is not None
)

INJECTED_ABORT_MARKER = "injected_mpi_smoke_abort_rank1"
MPI_ENV_STRIP_PREFIXES = ("PMIX_", "PMI_", "OPAL_", "SLURM_", "I_MPI_", "MPIR_", "HYDRA_")
# Strip OpenMPI runtime/job variables while preserving cluster fabric MCA config (btl/mtl/pml/coll).
OMPI_RUNTIME_MCA_PREFIXES = (
    "OMPI_MCA_ORTE_",
    "OMPI_MCA_ESS",
    "OMPI_MCA_PMIX",
    "OMPI_MCA_PRTE_",
    "OMPI_MCA_RMAPS_",
    "OMPI_MCA_SHMEM_",
    "OMPI_MCA_INITIAL_WDIR",
    "OMPI_MCA_MPI_OVERSUBSCRIBE",
)


def build_smoke_configs() -> dict[str, dict[str, Any]]:
    """Return the two compact 3D MPI parity configs (solid + coupled fluid-solid)."""
    solid_raw: dict[str, Any] = {
        "solver": {
            "type": "explicit",
            "integrator": "rk4",
            "step_bound": "certified",
            "CFL": 0.45,
            "duration": 2.0e-7,
            "device": "cpu",
            "precision": "double",
        },
        "geometry": {
            "dimension": 3,
            "sensing_length": 6.0e-3,
            "absorb_length": 0.0,
            "sensing_width": 6.0e-3,
            "absorb_width": 0.0,
        },
        "structure": {
            "mode": "N_layers",
            "layers": [
                {
                    "name": "Al",
                    "thickness": 1.5e-3,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70.0e9,
                    "nu": 0.33,
                }
            ],
        },
        "solid_boundaries": {
            "top": "free",
            "bottom": "free",
            "left": "free",
            "right": "free",
            "front": "free",
            "back": "free",
        },
        "excitation": {
            "source_kind": "traction",
            "source_type": "ricker",
            "source_boundary": "top",
            "f_center": 1.0e6,
            "traction_max": 1.0e5,
            "source_x": 3.0e-3,
            "source_z": 3.0e-3,
            "excitation_width": 1.5e-3,
            "source_fx": 0.25,
            "source_fy": -1.0,
            "source_fz": 0.15,
        },
        "mesh": {"nx": 4, "nz": 4, "ny_per_region": [1], "degree": 2, "quadrature": "gll"},
        "sensors": {
            "observable": "displacement",
            "n_sensors": 3,
            "sensor_y": 1.5e-3,
            "sensor_z": 3.0e-3,
            "sensor_offset": -1.5e-3,
            "sensor_pitch": 1.5e-3,
        },
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False},
    }

    coupled_raw: dict[str, Any] = {
        "solver": {
            "type": "explicit",
            "integrator": "rk4",
            "step_bound": "certified",
            "CFL": 0.45,
            "duration": 2.0e-7,
            "device": "cpu",
            "precision": "double",
        },
        "geometry": {
            "dimension": 3,
            "sensing_length": 6.0e-3,
            "absorb_length": 0.0,
            "sensing_width": 6.0e-3,
            "absorb_width": 0.0,
        },
        "structure": {
            "mode": "N_layers",
            "layers": [
                {
                    "name": "Al",
                    "thickness": 1.2e-3,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70.0e9,
                    "nu": 0.33,
                },
                {
                    "name": "Water",
                    "thickness": 1.2e-3,
                    "material_model": "fluid",
                    "fluid_formulation": "acoustic",
                    "rho": 1000.0,
                    "c": 1480.0,
                },
            ],
        },
        "solid_boundaries": {
            "top": "free",
            "bottom": "free",
            "left": "free",
            "right": "free",
            "front": "free",
            "back": "free",
        },
        "acoustic_boundaries": {
            "top": "rigid",
            "bottom": "rigid",
            "left": "rigid",
            "right": "rigid",
            "front": "rigid",
            "back": "rigid",
        },
        "excitation": {
            "source_kind": "traction",
            "source_type": "ricker",
            "source_boundary": "bottom",
            "f_center": 1.0e6,
            "traction_max": 1.0e5,
            "source_x": 3.0e-3,
            "source_z": 3.0e-3,
            "excitation_width": 1.5e-3,
            "source_fx": 0.0,
            "source_fy": 1.0,
            "source_fz": 0.0,
        },
        "mesh": {"nx": 4, "nz": 4, "ny_per_region": [1, 1], "degree": 2, "quadrature": "gll"},
        "sensors": {
            "observable": "pressure",
            "region": "Water",
            "n_sensors": 3,
            "sensor_y": 1.8e-3,
            "sensor_z": 3.0e-3,
            "sensor_offset": -1.5e-3,
            "sensor_pitch": 1.5e-3,
        },
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False},
    }

    poro_raw: dict[str, Any] = {
        "solver": {
            "type": "explicit",
            "CFL": 0.5,
            "duration": 5.0e-7,
            "device": "cpu",
            "precision": "double",
        },
        "geometry": {
            "dimension": 3,
            "sensing_length": 6.0e-3,
            "absorb_length": 2.0e-3,
            "sensing_width": 6.0e-3,
            "absorb_width": 2.0e-3,
        },
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "qf20",
                "thickness": 2.0e-3,
                "material_model": "poroelastic",
                "phi": 0.402,
                "alpha": 1.89,
                "k0": 16.8e-12,
                "m_pore": 1.75,
                "johnson_convention": "zhang",
                "rho_s": 2760.0,
                "rho_f": 1000.0,
                "eta": 1.0e-3,
                "Kf": 2.22e9,
                "K_grain": 36.6e9,
                "Kb": 9.47e9,
                "Ns": 7.63e9,
                "jkd_poles": 3,
            },
        },
        "solid_boundaries": {
            "top": "free",
            "bottom": "free",
            "left": "free",
            "right": "free",
            "front": "free",
            "back": "free",
        },
        "pore_boundaries": {
            "top": "open",
            "bottom": "sealed",
            "left": "sealed",
            "right": "sealed",
            "front": "sealed",
            "back": "sealed",
        },
        "absorbing_boundaries": {"alpha": 2.0e5, "beta": 5.0e-9},
        "excitation": {
            "source_kind": "traction",
            "source_type": "ricker",
            "source_boundary": "top",
            "f_center": 500.0e3,
            "traction_max": 1.0e5,
            "source_x": 5.0e-3,
            "source_z": 5.0e-3,
            "excitation_width": 2.0e-3,
            "source_fx": 0.3,
            "source_fy": -1.0,
            "source_fz": 0.2,
        },
        "mesh": {"nx": 4, "nz": 4, "ny_per_region": [1], "degree": 2, "quadrature": "gll"},
        "sensors": {
            "observable": "darcy_velocity",
            "n_sensors": 3,
            "sensor_y": 1.0e-3,
            "sensor_z": 5.0e-3,
            "sensor_offset": -1.5e-3,
            "sensor_pitch": 1.5e-3,
        },
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False},
    }

    return {
        "solid_plate_3d": parse_and_resolve_config(custom_cfg=solid_raw),
        "coupled_layered_3d": parse_and_resolve_config(custom_cfg=coupled_raw),
        "poroelastic_sponge_3d": parse_and_resolve_config(custom_cfg=poro_raw),
    }


def _extract_history_arrays(res: Any) -> list[np.ndarray]:
    if hasattr(res, "histories") and res.histories is not None:
        return [np.asarray(res.histories[k], dtype=np.float64) for k in sorted(res.histories)]
    arrs = [
        np.asarray(res.sensor_data_x, dtype=np.float64),
        np.asarray(res.sensor_data_y, dtype=np.float64),
    ]
    if getattr(res, "sensor_data_z", None) is not None:
        arrs.append(np.asarray(res.sensor_data_z, dtype=np.float64))
    return arrs


def compare_mpi_against_reference(mpi_res: Any, ref_res: Any) -> tuple[float, float]:
    """Return ``(max_rel_err, ref_peak)`` across all sensor components."""
    mpi_h = _extract_history_arrays(mpi_res)
    ref_h = _extract_history_arrays(ref_res)
    assert len(mpi_h) == len(ref_h) and len(ref_h) > 0
    peak = max(float(np.max(np.abs(a))) for a in ref_h)
    max_rel = 0.0
    for a, b in zip(mpi_h, ref_h, strict=True):
        assert a.shape == b.shape
        denom = max(peak, 1e-30)
        rel = float(np.max(np.abs(a - b)) / denom)
        max_rel = max(max_rel, rel)
    return max_rel, peak


def sanitize_mpi_subprocess_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Strip inherited MPI/Slurm job variables while preserving cluster OMPI_MCA_* transport config."""
    src = os.environ if env is None else env
    cleaned: dict[str, str] = {}
    for k, v in src.items():
        ku = k.upper()
        if ku.startswith(MPI_ENV_STRIP_PREFIXES):
            continue
        if ku.startswith("OMPI_") and (
            not ku.startswith("OMPI_MCA_") or ku.startswith(OMPI_RUNTIME_MCA_PREFIXES)
        ):
            continue
        cleaned[k] = v
    cleaned.setdefault("UCX_VFS_ENABLE", "n")
    return cleaned


class _FaultingMPI4PyWrapper(_MPI4PyWrapper):
    """``_MPI4PyWrapper`` subclass injecting a rank-1 failure during ``allreduce_max``."""

    def allreduce_max(self, value: float) -> float:
        if self.Get_rank() == 1:
            raise RuntimeError(
                f"{INJECTED_ABORT_MARKER}: synthetic rank-1 failure inside solve_matrix_free_mpi_3d"
            )
        return super().allreduce_max(value)


def _run_injected_abort_worker() -> int:
    """Subprocess target for ``--inject-abort``: fail rank 1 inside ``solve_matrix_free_mpi_3d``."""
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    if size < 2:
        print(f"Expected >= 2 ranks for abort probe, got {size}", file=sys.stderr, flush=True)
        return 2
    cfg = build_smoke_configs()["solid_plate_3d"]
    faulting_comm = _FaultingMPI4PyWrapper(comm, cuda_aware=False)
    try:
        solve_matrix_free_mpi_3d(
            cfg,
            comm=faulting_comm,
            mpi_grid=(2, 1),
            device="cpu",
            quiet=True,
        )
    except Exception as exc:
        print(f"[rank {rank}] {exc}", file=sys.stderr, flush=True)
        sys.stderr.flush()
        comm.Abort(1)
    return 0


def _run_poro_mpi_disk_check(comm: Any, disk_dir: str | None) -> bool:
    """Run 2-rank 3D MPI poroelastic + ALID sponge + disk memmap parity check."""
    rank = int(comm.Get_rank())
    cfg = build_smoke_configs()["poroelastic_sponge_3d"]
    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    store: HistoryStore | None = None
    if rank == 0:
        if disk_dir is not None:
            store_dir = Path(disk_dir)
            store_dir.mkdir(parents=True, exist_ok=True)
        else:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="mpi_poro_disk_")
            store_dir = Path(tmp_ctx.name)
        store = HistoryStore(mode="disk", directory=store_dir)
    ok = True
    try:
        res_mpi = solve_matrix_free_mpi_3d(
            cfg,
            comm=comm,
            mpi_grid=(2, 1),
            device="cpu",
            history_store=store,
            quiet=True,
        )
        if rank == 0:
            is_memmap = bool(
                res_mpi.histories
                and all(isinstance(arr, np.memmap) for arr in res_mpi.histories.values())
            )
            res_ref = solve_matrix_free(build_problem(cfg), device="cpu", quiet=True)
            rel_err, peak = compare_mpi_against_reference(res_mpi, res_ref)
            print(
                f"[mpi-smoke] poroelastic_sponge_3d: peak={peak:.3e}, max_rel_err={rel_err:.3e}, "
                f"is_memmap={is_memmap}",
                flush=True,
            )
            if not is_memmap or peak <= 0.0 or rel_err > 1e-12:
                print(
                    f"[mpi-smoke] FAIL poroelastic_sponge_3d: peak={peak:.3e}, "
                    f"max_rel_err={rel_err:.3e}, is_memmap={is_memmap}",
                    file=sys.stderr,
                    flush=True,
                )
                ok = False
    finally:
        if store is not None:
            store.close()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    return bool(comm.bcast(ok, root=0))


def _run_real_mpi_suite(*, poro_only: bool = False, disk_dir: str | None = None) -> int:
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    if size != 2:
        if rank == 0:
            print(f"Expected exactly 2 MPI ranks, got {size}", file=sys.stderr)
        return 2

    if poro_only:
        ok = _run_poro_mpi_disk_check(comm, disk_dir)
        comm.Barrier()
        return 0 if ok else 1

    configs = build_smoke_configs()
    ok = True
    for name in ("solid_plate_3d", "coupled_layered_3d"):
        cfg = configs[name]
        res_mpi = solve_matrix_free_mpi_3d(
            cfg, comm=comm, mpi_grid=(2, 1), device="cpu", quiet=True
        )
        if rank == 0:
            ref_model = build_matrix_free_model_3d(cfg)
            res_ref = solve_matrix_free(ref_model, device="cpu", quiet=True)
            rel_err, peak = compare_mpi_against_reference(res_mpi, res_ref)
            print(
                f"[mpi-smoke] {name}: peak={peak:.3e}, max_rel_err={rel_err:.3e}",
                flush=True,
            )
            if peak <= 0.0 or rel_err > 1e-12:
                print(
                    f"[mpi-smoke] FAIL {name}: peak={peak:.3e}, max_rel_err={rel_err:.3e}",
                    file=sys.stderr,
                    flush=True,
                )
                ok = False

    if not _run_poro_mpi_disk_check(comm, disk_dir):
        ok = False

    comm.Barrier()
    if rank == 0 and ok:
        mpiexec = shutil.which("mpiexec") or shutil.which("mpirun")
        if mpiexec is None:
            print("[mpi-smoke] FAIL: mpiexec not found on PATH", file=sys.stderr, flush=True)
            ok = False
        else:
            cmd = [
                mpiexec,
                "--oversubscribe",
                "-n",
                "2",
                sys.executable,
                __file__,
                "--inject-abort",
            ]
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    cmd,
                    env=sanitize_mpi_subprocess_env(),
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                print(
                    "[mpi-smoke] FAIL clean-abort: timed out after 60s",
                    file=sys.stderr,
                    flush=True,
                )
                ok = False
            else:
                elapsed = time.perf_counter() - t0
                combined = f"{proc.stdout}\n{proc.stderr}"
                abort_ok = proc.returncode != 0 and INJECTED_ABORT_MARKER in combined
                print(
                    f"[mpi-smoke] clean-abort: rc={proc.returncode}, elapsed={elapsed:.2f}s, "
                    f"marker={INJECTED_ABORT_MARKER in combined}",
                    flush=True,
                )
                if not abort_ok:
                    print(
                        f"[mpi-smoke] FAIL clean-abort: rc={proc.returncode}\n{combined}",
                        file=sys.stderr,
                        flush=True,
                    )
                    ok = False

    all_ok = bool(comm.bcast(ok, root=0))
    comm.Barrier()
    return 0 if all_ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Real 2-rank MPI CI smoke suite (Gate G11)")
    parser.add_argument(
        "--inject-abort",
        action="store_true",
        help="Internal worker flag: trigger rank-1 exception and verify clean COMM_WORLD.Abort",
    )
    parser.add_argument(
        "--poro-only",
        action="store_true",
        help="Run only the 2-rank 3D MPI poroelastic + ALID sponge + disk memmap parity check",
    )
    parser.add_argument(
        "--disk-dir",
        default=None,
        help="Directory for rank-0 HistoryStore(mode='disk') memmap buffers",
    )
    args = parser.parse_args(argv)
    if args.inject_abort:
        return _run_injected_abort_worker()
    return _run_real_mpi_suite(poro_only=args.poro_only, disk_dir=args.disk_dir)


# ---------------------------------------------------------------------------
# Fast in-process CI tests (run in PR CI without mpi4py via LocalMPIComm)
# ---------------------------------------------------------------------------
@pytest.mark.ci
@pytest.mark.parametrize(
    "case_name", ["solid_plate_3d", "coupled_layered_3d", "poroelastic_sponge_3d"]
)
def test_mpi_smoke_configs_match_single_rank_via_local_mpi(case_name: str, tmp_path: Path) -> None:
    """All real-MPI smoke configs match single-rank reference <= 1e-12 on LocalMPIComm (2x1)."""
    cfg = build_smoke_configs()[case_name]
    if case_name == "poroelastic_sponge_3d":
        with HistoryStore(mode="disk", directory=tmp_path) as store:
            res_mpi = run_local_mpi_3d(
                cfg, mpi_grid=(2, 1), device="cpu", history_store=store, quiet=True
            )
            assert res_mpi.histories and all(
                isinstance(arr, np.memmap) for arr in res_mpi.histories.values()
            )
            res_ref = solve_matrix_free(build_problem(cfg), device="cpu", quiet=True)
            rel_err, peak = compare_mpi_against_reference(res_mpi, res_ref)
    else:
        res_mpi = run_local_mpi_3d(cfg, mpi_grid=(2, 1), device="cpu", quiet=True)
        res_ref = solve_matrix_free(build_matrix_free_model_3d(cfg), device="cpu", quiet=True)
        rel_err, peak = compare_mpi_against_reference(res_mpi, res_ref)
    assert peak > 0.0
    assert rel_err <= 1e-12


@pytest.mark.skipif(not HAS_REAL_MPI, reason="mpi4py and mpiexec/mpirun required")
def test_real_mpi_poroelastic_sponge_disk_memmap_smoke(tmp_path: Path) -> None:
    """LOW-4: Real 2-rank mpiexec 3D poroelastic + ALID sponge + HistoryStore('disk') parity."""
    mpiexec = shutil.which("mpiexec") or shutil.which("mpirun")
    assert mpiexec is not None
    cmd = [
        mpiexec,
        "--oversubscribe",
        "-n",
        "2",
        sys.executable,
        __file__,
        "--poro-only",
        "--disk-dir",
        str(tmp_path),
    ]
    proc = subprocess.run(
        cmd,
        env=sanitize_mpi_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    combined = f"{proc.stdout}\n{proc.stderr}"
    assert proc.returncode == 0, f"Real 2-rank MPI poro smoke failed:\n{combined}"
    assert "is_memmap=True" in combined, f"Expected disk memmap verification:\n{combined}"


@pytest.mark.ci
def test_mpi_smoke_env_sanitization() -> None:
    """Nested mpiexec env sanitization strips MPI/Slurm job vars while keeping OMPI_MCA transport config."""
    raw = {
        "PATH": "/usr/bin",
        "PYTHONPATH": "/repo/src",
        "PMIX_RANK": "0",
        "OMPI_COMM_WORLD_SIZE": "2",
        "OMPI_MCA_orte_hnp_uri": "tcp://127.0.0.1:1234",
        "OMPI_MCA_ORTE_JOBID": "9",
        "OMPI_MCA_ess_base_vpid": "0",
        "OMPI_MCA_btl": "^openib,ofi",
        "OMPI_MCA_mtl": "^ofi",
        "SLURM_STEP_ID": "42",
        "PMI_RANK": "1",
    }
    clean = sanitize_mpi_subprocess_env(raw)
    assert clean == {
        "PATH": "/usr/bin",
        "PYTHONPATH": "/repo/src",
        "OMPI_MCA_btl": "^openib,ofi",
        "OMPI_MCA_mtl": "^ofi",
        "UCX_VFS_ENABLE": "n",
    }


@pytest.mark.ci
def test_mpi_smoke_faulting_wrapper_injects_rank1_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_FaultingMPI4PyWrapper delegates on rank 0 and raises the abort marker on rank 1."""
    import types

    class _DummyRawComm:
        def __init__(self, rank: int) -> None:
            self._rank = rank

        def Get_rank(self) -> int:
            return self._rank

        def Get_size(self) -> int:
            return 2

        def allreduce(self, val: float, op: Any = None) -> float:
            return float(val)

    fake_mpi = types.SimpleNamespace(MAX="MAX", MIN="MIN", SUM="SUM")
    fake_mpi4py = types.ModuleType("mpi4py")
    fake_mpi4py.MPI = fake_mpi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mpi4py", fake_mpi4py)

    w0 = _FaultingMPI4PyWrapper(_DummyRawComm(0), cuda_aware=False)
    w1 = _FaultingMPI4PyWrapper(_DummyRawComm(1), cuda_aware=False)
    assert isinstance(w0, _MPI4PyWrapper)
    assert w0.allreduce_max(3.5) == 3.5
    with pytest.raises(RuntimeError, match=INJECTED_ABORT_MARKER):
        w1.allreduce_max(3.5)


if __name__ == "__main__":
    raise SystemExit(main())
