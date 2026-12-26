"""Fault Mode 3: Simulated CUDA OOM during executor init, run, graph capture, CSR, and autograd.

Contract:
  1. Simulated ``cp.cuda.memory.OutOfMemoryError`` or ``MemoryError`` during executor
     initialization or time-stepping must raise cleanly (or gracefully fall back from
     CUDA Graph capture when OOM happens solely during graph capture).
  2. No CUDA stream may be left non-null or stuck in capture mode, and the CuPy memory
     pool must not leak allocations once the failed call exits and GC runs.
  3. Subsequent normal GPU runs must succeed cleanly and produce finite accurate outputs.
"""

from __future__ import annotations

import gc
from typing import Any

import numpy as np
import pytest
from tests.robustness._fixtures import tiny_2d_coupled_cfg, tiny_2d_solid_cfg, tiny_3d_solid_cfg

from wavesimfem import solvers


def _has_cuda() -> bool:
    try:
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def _pool_used_bytes() -> int:
    import cupy as cp

    gc.collect()
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    return int(pool.used_bytes())


def _assert_cuda_clean(baseline_used: int) -> None:
    import cupy as cp

    cur_stream = cp.cuda.get_current_stream()
    assert cur_stream == cp.cuda.Stream.null, "Non-null CUDA stream leaked after OOM"
    assert not cur_stream.is_capturing(), "CUDA stream left in capture mode after OOM"
    cur_stream.synchronize()
    assert _pool_used_bytes() <= baseline_used, "Leaked CuPy memory pool allocations after OOM"


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA device not available")
@pytest.mark.parametrize("exc_cls_name", ["oom", "memory_error"])
@pytest.mark.parametrize("dim", [2, 3])
def test_cuda_oom_during_matrix_free_executor_init(
    monkeypatch: pytest.MonkeyPatch, exc_cls_name: str, dim: int
) -> None:
    """OOM midway through ``MatrixFreeCUDAExecutor[3D].__init__`` raises cleanly with zero leaks."""
    import cupy as cp

    model = solvers.build_problem(tiny_2d_solid_cfg() if dim == 2 else tiny_3d_solid_cfg())
    # Warm up baseline run once so module caches are populated before measuring pool baseline
    ref = solvers.solve_explicit(model, engine="matrix_free", device="cuda", quiet=True)
    assert np.isfinite(ref.sensor_data_y).all()
    baseline = _pool_used_bytes()

    orig_asarray = cp.asarray
    calls = [0]

    def _fail_on_third(*args: Any, **kwargs: Any) -> Any:
        calls[0] += 1
        if calls[0] == 3:
            if exc_cls_name == "oom":
                raise cp.cuda.memory.OutOfMemoryError(10**12, 10**12)
            raise MemoryError("simulated host/device memory exhaustion")
        return orig_asarray(*args, **kwargs)

    expected = cp.cuda.memory.OutOfMemoryError if exc_cls_name == "oom" else MemoryError
    monkeypatch.setattr(cp, "asarray", _fail_on_third)
    with pytest.raises(expected):
        solvers.solve_explicit(model, engine="matrix_free", device="cuda", quiet=True)

    monkeypatch.undo()
    _assert_cuda_clean(baseline)

    # Subsequent normal GPU run succeeds and matches reference
    recovered = solvers.solve_explicit(model, engine="matrix_free", device="cuda", quiet=True)
    np.testing.assert_allclose(recovered.sensor_data_y, ref.sensor_data_y, rtol=0.0, atol=1e-14)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA device not available")
@pytest.mark.parametrize("dim", [2, 3])
def test_cuda_oom_during_matrix_free_run_workspace_alloc(
    monkeypatch: pytest.MonkeyPatch, dim: int
) -> None:
    """OOM midway through state workspace allocation in ``run()`` leaks no stream or memory."""
    import cupy as cp

    model = solvers.build_problem(tiny_2d_solid_cfg() if dim == 2 else tiny_3d_solid_cfg())
    ref = solvers.solve_explicit(model, engine="matrix_free", device="cuda", quiet=True)
    baseline = _pool_used_bytes()

    orig_zeros = cp.zeros
    calls = [0]

    def _fail_workspace(*args: Any, **kwargs: Any) -> Any:
        calls[0] += 1
        if calls[0] == 4:
            raise cp.cuda.memory.OutOfMemoryError(10**12, 10**12)
        return orig_zeros(*args, **kwargs)

    monkeypatch.setattr(cp, "zeros", _fail_workspace)
    with pytest.raises(cp.cuda.memory.OutOfMemoryError):
        solvers.solve_explicit(model, engine="matrix_free", device="cuda", quiet=True)

    monkeypatch.undo()
    _assert_cuda_clean(baseline)

    recovered = solvers.solve_explicit(model, engine="matrix_free", device="cuda", quiet=True)
    np.testing.assert_allclose(recovered.sensor_data_y, ref.sensor_data_y, rtol=0.0, atol=1e-14)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA device not available")
def test_cuda_oom_during_graph_capture_falls_back_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OOM inside CUDA Graph capture falls back cleanly to direct launches without stuck capture."""
    import cupy as cp

    model = solvers.build_problem(tiny_2d_solid_cfg())
    ref = solvers.solve_explicit(model, engine="matrix_free", device="cuda", quiet=True)
    baseline = _pool_used_bytes()

    def _fail_capture(*_args: Any, **_kwargs: Any) -> None:
        raise cp.cuda.memory.OutOfMemoryError(10**12, 10**12)

    monkeypatch.setattr(cp.cuda.Stream, "begin_capture", _fail_capture)
    fallback = solvers.solve_explicit(model, engine="matrix_free", device="cuda", quiet=True)
    assert fallback.runtime["cuda_graphs"] is False
    np.testing.assert_allclose(fallback.sensor_data_y, ref.sensor_data_y, rtol=1e-12, atol=1e-14)

    monkeypatch.undo()
    _assert_cuda_clean(baseline)

    recovered = solvers.solve_explicit(model, engine="matrix_free", device="cuda", quiet=True)
    assert recovered.runtime["cuda_graphs"] is True
    np.testing.assert_allclose(recovered.sensor_data_y, ref.sensor_data_y, rtol=0.0, atol=1e-14)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA device not available")
@pytest.mark.parametrize("coupled", [False, True], ids=["elastic", "coupled"])
def test_cuda_oom_during_csr_explicit_solve(monkeypatch: pytest.MonkeyPatch, coupled: bool) -> None:
    """OOM during CuPy CSR solve raises cleanly, leaks nothing, and allows recovery."""
    import cupy as cp

    model = solvers.build_problem(tiny_2d_coupled_cfg() if coupled else tiny_2d_solid_cfg())
    ref = solvers.solve_explicit(model, engine="csr", device="cuda", quiet=True)
    baseline = _pool_used_bytes()

    orig_zeros = cp.zeros
    calls = [0]

    def _fail_csr_alloc(*args: Any, **kwargs: Any) -> Any:
        calls[0] += 1
        if calls[0] == 2:
            raise cp.cuda.memory.OutOfMemoryError(10**12, 10**12)
        return orig_zeros(*args, **kwargs)

    monkeypatch.setattr(cp, "zeros", _fail_csr_alloc)
    with pytest.raises(cp.cuda.memory.OutOfMemoryError):
        solvers.solve_explicit(model, engine="csr", device="cuda", quiet=True)

    monkeypatch.undo()
    _assert_cuda_clean(baseline)

    recovered = solvers.solve_explicit(model, engine="csr", device="cuda", quiet=True)
    if coupled:
        np.testing.assert_allclose(
            recovered.histories["sensor_data_y"],
            ref.histories["sensor_data_y"],
            rtol=0.0,
            atol=1e-14,
        )
    else:
        np.testing.assert_allclose(recovered.sensor_data_y, ref.sensor_data_y, rtol=0.0, atol=1e-14)


@pytest.mark.gpu
@pytest.mark.skipif(not (_has_cuda() and _has_torch()), reason="CUDA or PyTorch not available")
def test_cuda_oom_during_differentiable_solver_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OOM during ``DifferentiableWaveSolver`` CUDA forward raises cleanly and recovers."""
    import cupy as cp
    import torch

    from wavesimfem.autograd import DifferentiableWaveSolver

    model = solvers.build_problem(tiny_2d_solid_cfg())
    dws = DifferentiableWaveSolver(model, device="cuda", n_steps=4, sample_every=1)
    ref_out = dws().detach().cpu().numpy()

    monkeypatch.setattr(
        cp,
        "zeros",
        lambda *_a, **_kw: (_ for _ in ()).throw(cp.cuda.memory.OutOfMemoryError(10**12, 10**12)),
    )
    with pytest.raises(cp.cuda.memory.OutOfMemoryError):
        dws()

    monkeypatch.undo()
    assert cp.cuda.get_current_stream() == cp.cuda.Stream.null
    assert not cp.cuda.get_current_stream().is_capturing()

    rec_out = dws().detach().cpu().numpy()
    assert np.isfinite(rec_out).all()
    np.testing.assert_allclose(rec_out, ref_out, rtol=0.0, atol=1e-14)
    torch.cuda.synchronize()
