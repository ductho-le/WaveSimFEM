"""100-run resource-leak regression tests (WS5.8).

Verifies that repeated execution leaves zero leaked resources across:
  1. ``HistoryStore("disk")`` temporary scratch files/directories (including on exception).
  2. ``LocalMPIComm`` worker threads (``threading.active_count()`` stable across 100 runs).
  3. Gmsh sessions (both fresh-session finalize and caller-owned model restoration).
  4. CUDA Graphs & CuPy streams (0 B CuPy default memory-pool leak across 100 runs).
"""

from __future__ import annotations

import gc
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.device import is_cupy_available
from wavesimfem.materials import structure_from_config
from wavesimfem.matrix_free import build_matrix_free_model, build_matrix_free_model_3d
from wavesimfem.matrix_free.mpi_3d import run_local_mpi_3d
from wavesimfem.storage import HistoryStore


def _tiny_2d_cfg() -> dict[str, Any]:
    return parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 2, "sensing_length": 0.012, "absorb_length": 0.002},
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "al",
                    "thickness": 0.002,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70.0e9,
                    "nu": 0.33,
                },
            },
            "mesh": {"degree": 2, "quadrature": "gll", "nx": 8, "ny_per_region": [2]},
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "traction_max": 1.0e6,
                "source_x": 0.006,
                "excitation_width": 0.002,
                "source_fx": 0.0,
                "source_fy": -1.0,
            },
            "sensors": {
                "observable": "displacement",
                "n_sensors": 3,
                "sensor_offset": 0.003,
                "sensor_pitch": 0.002,
                "sensor_y": 0.002,
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "solver": {
                "type": "explicit",
                "engine": "matrix_free",
                "integrator": "rk4",
                "step_bound": "certified",
                "CFL": 0.5,
                "dt": 1.0e-8,
                "duration": 5.0e-8,
                "device": "cpu",
                "record_energy": False,
            },
            "postprocess": {"run_postprocess": False},
            "output": {"write_vtk": False, "quick_plot": False},
        }
    )


def _tiny_3d_cfg(
    *, nx: int = 4, nz: int = 4, ny: int = 1, degree: int = 1, n_steps: int = 3
) -> dict[str, Any]:
    dt = 1.0e-8
    return parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.012,
                "absorb_length": 0.0,
                "sensing_width": 0.012,
                "absorb_width": 0.0,
            },
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "al",
                    "thickness": 0.003,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70.0e9,
                    "nu": 0.33,
                },
            },
            "mesh": {
                "degree": degree,
                "quadrature": "gll",
                "nx": nx,
                "nz": nz,
                "ny_per_region": [ny],
            },
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "traction_max": 1.0e6,
                "source_x": 0.004,
                "source_z": 0.006,
                "excitation_width": 0.003,
                "source_fx": 0.0,
                "source_fy": -1.0,
                "source_fz": 0.0,
                "source_boundary": "top",
            },
            "sensors": {
                "observable": "displacement",
                "n_sensors": 2,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
                "sensor_y": 0.003,
                "sensor_z": 0.006,
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "solver": {
                "type": "explicit",
                "engine": "matrix_free",
                "integrator": "rk4",
                "step_bound": "certified",
                "CFL": 0.5,
                "dt": dt,
                "duration": dt * n_steps,
                "device": "cpu",
                "record_energy": False,
            },
            "postprocess": {"run_postprocess": False},
            "output": {"write_vtk": False, "quick_plot": False},
        }
    )


@pytest.mark.ci
def test_history_store_disk_100_runs_zero_leaked_files(tmp_path: Path) -> None:
    """100 disk-backed ``HistoryStore`` lifecycles (incl. error paths) leave 0 temp files."""
    for i in range(100):
        if i % 10 == 9:
            with (
                pytest.raises(RuntimeError, match="simulated failure"),
                HistoryStore("disk", directory=str(tmp_path)) as store,
            ):
                a = store.zeros((32, 8), dtype=np.float64)
                a[:] = float(i)
                raise RuntimeError("simulated failure")
        else:
            with HistoryStore("disk", directory=str(tmp_path)) as store:
                a = store.zeros((64, 16), dtype=np.float64)
                b = store.zeros((64, 16), dtype=np.float32)
                a[0, :] = float(i)
                b[-1, :] = float(i)
                assert np.all(a[0, :] == float(i))
        assert list(tmp_path.iterdir()) == [], f"Leaked scratch files after run {i}"


@pytest.mark.ci
def test_local_mpi_comm_100_runs_threads_stable() -> None:
    """100 ``LocalMPIComm`` 2x2 runs must join all worker threads cleanly with 0 thread leaks."""
    cfg = _tiny_3d_cfg(nx=4, nz=4, ny=1, degree=1, n_steps=2)

    # Warm up 1 run to settle any one-time thread pools (e.g. BLAS/pytest)
    res0: Any = run_local_mpi_3d(cfg, mpi_grid=(2, 2), device="cpu", quiet=True)
    assert np.isfinite(res0.histories["sensor_data_y"]).all()
    gc.collect()
    baseline_threads = threading.active_count()

    for i in range(100):
        res = run_local_mpi_3d(cfg, mpi_grid=(2, 2), device="cpu", quiet=True)
        assert res.n_steps >= 2
        if i % 25 == 24:
            gc.collect()
            assert threading.active_count() <= baseline_threads, (
                f"Thread count grew to {threading.active_count()} > {baseline_threads} at run {i}"
            )

    gc.collect()
    assert threading.active_count() == baseline_threads


def test_gmsh_session_100_runs_no_leak() -> None:
    """100 Gmsh mesh builds (50 fresh + 50 caller-owned) leak 0 sessions and 0 stray models."""
    gmsh = pytest.importorskip("gmsh")
    from wavesimfem.meshing import build_plate_with_defect_mesh

    if gmsh.isInitialized():
        gmsh.finalize()

    # 50 fresh-session builds: Gmsh must be finalized after every build
    for i in range(50):
        mesh = build_plate_with_defect_mesh(
            length=0.012,
            thickness=0.004,
            h_mesh=0.004,
            element_type="triangle",
            degree=1,
        )
        assert mesh.n_cells > 0
        assert not gmsh.isInitialized(), f"Gmsh session leaked on fresh run {i}"

    # 50 caller-owned builds: active model and model list must stay strictly preserved
    gmsh.initialize(interruptible=False)
    try:
        gmsh.model.add("caller_sentinel")
        gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, 0.02, 0.01)
        gmsh.model.occ.synchronize()
        expected_models = list(gmsh.model.list())
        expected_entities = gmsh.model.getEntities(2)

        for i in range(50):
            mesh = build_plate_with_defect_mesh(
                length=0.012,
                thickness=0.004,
                h_mesh=0.004,
                element_type="triangle",
                degree=1,
            )
            assert mesh.n_cells > 0
            assert gmsh.isInitialized(), f"Caller-owned Gmsh finalized unexpectedly on run {i}"
            assert gmsh.model.getCurrent() == "caller_sentinel"
            assert list(gmsh.model.list()) == expected_models
            assert gmsh.model.getEntities(2) == expected_entities
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()


@pytest.mark.gpu
def test_cuda_graphs_and_streams_100_runs_zero_pool_leak() -> None:
    """100 CUDA Graph + stream solves (2D + 3D) must leave 0 B leaked in CuPy's memory pool."""
    if not is_cupy_available():
        pytest.skip("CUDA device not available")
    cp = pytest.importorskip("cupy")
    from wavesimfem.device import select_device
    from wavesimfem.matrix_free.cuda import MatrixFreeCUDAExecutor
    from wavesimfem.matrix_free.cuda_3d import MatrixFreeCUDAExecutor3D

    dev = select_device("cuda:0")
    cfg2 = _tiny_2d_cfg()
    model2 = build_matrix_free_model(cfg2, structure_from_config(cfg2))
    cfg3 = _tiny_3d_cfg(nx=4, nz=4, ny=2, degree=2, n_steps=4)
    model3 = build_matrix_free_model_3d(cfg3, structure_from_config(cfg3))

    pool = cp.get_default_memory_pool()

    def _run_one_2d() -> bool:
        ex: Any = MatrixFreeCUDAExecutor(model2, dev, precision="double", cuda_graphs=True)
        stream = cp.cuda.Stream(non_blocking=True)
        _, hists, _, _ = ex.run(1.0e-8, 4, 2, record_energy=False, stream=stream)
        stream.synchronize()
        used_graph = bool(ex.used_cuda_graphs)
        assert np.isfinite(hists[1]).all()
        del ex, hists, stream
        return used_graph

    def _run_one_3d() -> bool:
        ex: Any = MatrixFreeCUDAExecutor3D(model3, dev, precision="double", cuda_graphs=True)
        stream = cp.cuda.Stream(non_blocking=True)
        _, hists, _, _ = ex.run(1.0e-8, 4, 2, record_energy=False, stream=stream)
        stream.synchronize()
        used_graph = bool(ex.used_cuda_graphs)
        assert np.isfinite(hists[1]).all()
        del ex, hists, stream
        return used_graph

    # Warmup to compile kernels & establish steady-state baseline
    assert _run_one_2d()
    assert _run_one_3d()
    gc.collect()
    cp.cuda.Device(0).synchronize()
    pool.free_all_blocks()
    baseline_used = int(pool.used_bytes())

    for i in range(50):
        assert _run_one_2d(), f"2D CUDA graph did not activate on run {i}"
        assert _run_one_3d(), f"3D CUDA graph did not activate on run {i}"

    gc.collect()
    cp.cuda.Device(0).synchronize()
    pool.free_all_blocks()
    after_used = int(pool.used_bytes())
    assert after_used == baseline_used, (
        f"CuPy pool leaked {after_used - baseline_used} bytes across 100 CUDA Graph+stream runs"
    )
