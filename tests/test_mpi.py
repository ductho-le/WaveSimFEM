"""Serial-vs-MPI parity tests covering elastic and coupled acoustic solvers."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import find_mpi_launcher, parse_mpi_ranks_env, run_mpi_subprocess


def _run_parity(
    tmp_path: Path,
    *,
    case_kind: str,
    solver: str,
    history_storage: str,
    expected_keys: tuple[str, ...],
    expected_schema: int,
    check_fluid_energy: bool,
) -> None:
    launcher = find_mpi_launcher()
    driver = str(Path(__file__).with_name("mpi_case.py"))
    ranks_to_test = parse_mpi_ranks_env()

    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "BLIS_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )

    for ranks in ranks_to_test:
        cmd = [
            launcher,
            "-n",
            str(ranks),
            sys.executable,
            driver,
            str(tmp_path / str(ranks)),
            solver,
            history_storage,
            case_kind,
        ]
        try:
            completed = run_mpi_subprocess(cmd, timeout=90, env=env)
        except subprocess.TimeoutExpired as exc:
            pytest.fail(
                f"MPI job timed out: case={case_kind}, ranks={ranks}, solver={solver}\n"
                f"STDOUT:\n{exc.stdout or ''}\nSTDERR:\n{exc.stderr or ''}"
            )
        if completed.returncode != 0:
            pytest.fail(
                f"MPI job failed (rc={completed.returncode}): "
                f"case={case_kind}, ranks={ranks}, solver={solver}\n"
                f"Command: {' '.join(cmd)}\n"
                f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
            )

    with np.load(tmp_path / "1" / "sensor_data.npz", allow_pickle=False) as ref:
        assert int(ref["schema_version"]) == expected_schema
        for key in expected_keys:
            assert np.isfinite(ref[key]).all(), f"Non-finite serial {key}"
            assert np.linalg.norm(ref[key]) > 0, f"Zero serial signal for {key}"
        if check_fluid_energy:
            for ekey in ("fluid_pressure_energy", "fluid_kinetic_energy"):
                assert np.isfinite(ref[ekey]).all()
                assert np.max(ref[ekey]) > 0, f"Zero serial {ekey}"

        for ranks in ranks_to_test[1:]:
            with np.load(tmp_path / str(ranks) / "sensor_data.npz", allow_pickle=False) as dist:
                assert int(dist["schema_version"]) == expected_schema
                np.testing.assert_allclose(ref["times"], dist["times"], rtol=1e-12, atol=0)
                for key in expected_keys:
                    rel_err = np.linalg.norm(ref[key] - dist[key]) / np.linalg.norm(ref[key])
                    assert rel_err < 1e-8, (case_kind, solver, ranks, key, rel_err)
                if check_fluid_energy:
                    for ekey in ("fluid_pressure_energy", "fluid_kinetic_energy"):
                        rel_err = np.linalg.norm(ref[ekey] - dist[ekey]) / np.linalg.norm(ref[ekey])
                        assert rel_err < 1e-8, (case_kind, solver, ranks, ekey, rel_err)
    assert not list(tmp_path.glob("*/.wavesim-history-*"))


@pytest.mark.parametrize("solver", ["explicit", "implicit"])
@pytest.mark.parametrize("history_storage", ["memory", "disk"])
def test_serial_mpi_elastic_plate(tmp_path, solver, history_storage):
    """Verify pure-solid elastic MPI solvers (PetscRK4 & Newmark) match serial."""
    _run_parity(
        tmp_path,
        case_kind="elastic",
        solver=solver,
        history_storage=history_storage,
        expected_keys=("sensor_data_x", "sensor_data_y"),
        expected_schema=1,
        check_fluid_energy=False,
    )


@pytest.mark.parametrize("solver", ["explicit", "implicit"])
@pytest.mark.parametrize("history_storage", ["memory", "disk"])
def test_serial_mpi_embedded_plate_pressure(tmp_path, solver, history_storage):
    """Verify coupled acoustic pressure and fluid energies match across MPI ranks."""
    _run_parity(
        tmp_path,
        case_kind="acoustic_pressure",
        solver=solver,
        history_storage=history_storage,
        expected_keys=("sensor_data_pressure",),
        expected_schema=2,
        check_fluid_energy=True,
    )


@pytest.mark.parametrize("solver", ["explicit", "implicit"])
def test_serial_mpi_embedded_plate_particle_velocity(tmp_path, solver):
    """Verify coupled acoustic particle velocity and fluid energies match across MPI ranks."""
    _run_parity(
        tmp_path,
        case_kind="acoustic_velocity",
        solver=solver,
        history_storage="memory",
        expected_keys=("sensor_data_vx", "sensor_data_vy"),
        expected_schema=2,
        check_fluid_energy=True,
    )
