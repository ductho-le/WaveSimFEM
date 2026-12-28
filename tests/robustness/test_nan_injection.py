"""Fault Mode 1: NaN injection in RHS / source waveform across every solver engine.

Contract:
  Injecting NaN via ``traction_max``/``source_amplitude``, monkeypatched
  ``source_signal``/``compile_source``/``acoustic_waveform``, or
  ``DifferentiableWaveSolver(source_waveform=...)`` MUST raise cleanly
  (``FloatingPointError`` or ``ValueError`` / ``StabilityBoundError``) and MUST
  NEVER silently write NaN sensor histories or partial archives.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.robustness._fixtures import (
    tiny_2d_coupled_cfg,
    tiny_2d_fluid_cfg,
    tiny_2d_solid_cfg,
    tiny_3d_coupled_cfg,
    tiny_3d_solid_cfg,
)

from wavesimfem import implicit, solvers
from wavesimfem.config import parse_and_resolve_config
from wavesimfem.matrix_free import model as mf_model
from wavesimfem.matrix_free.mpi_3d import run_local_mpi_3d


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


def _nan_signal(t: Any, *_args: Any, **_kwargs: Any) -> Any:
    arr = np.asarray(t, dtype=np.float64)
    return np.full_like(arr, np.nan) if arr.ndim > 0 else float("nan")


def _nan_late_signal(t: Any, *_args: Any, **_kwargs: Any) -> Any:
    arr = np.asarray(t, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    if out.ndim >= 1 and len(out) > 0:
        out[-1] = np.nan
    return out


def _nan_acoustic_vec(
    t: Any, *_args: Any, **_kwargs: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.asarray(t, dtype=np.float64)
    nan_arr = np.full_like(arr, np.nan)
    return nan_arr, nan_arr.copy(), nan_arr.copy()


# ---------------------------------------------------------------------------
# Config-level & post-build NaN amplitude injection
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_nan_traction_max_and_source_amplitude_rejected_at_parse() -> None:
    c_solid = tiny_2d_solid_cfg()
    c_solid["excitation"]["traction_max"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        parse_and_resolve_config(custom_cfg=c_solid)

    c_fluid = tiny_2d_fluid_cfg()
    c_fluid["excitation"]["source_amplitude"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        parse_and_resolve_config(custom_cfg=c_fluid)


@pytest.mark.ci
@pytest.mark.parametrize("engine", ["matrix_free", "csr"])
def test_nan_mutated_traction_max_raises_in_explicit_2d(engine: str) -> None:
    model = solvers.build_problem(tiny_2d_solid_cfg())
    model.cfg["traction_max"] = float("nan")
    with pytest.raises((FloatingPointError, ValueError)):
        solvers.solve_explicit(model, engine=engine, device="cpu", quiet=True)


# ---------------------------------------------------------------------------
# Explicit Matrix-Free 2D & 3D (CPU & GPU)
# ---------------------------------------------------------------------------
@pytest.mark.ci
@pytest.mark.parametrize("integrator", ["rk4", "central_diff", "rkl2_split"])
@pytest.mark.parametrize("signal_fn", [_nan_signal, _nan_late_signal], ids=["all_nan", "late_nan"])
def test_nan_source_signal_matrix_free_2d_cpu(
    monkeypatch: pytest.MonkeyPatch, integrator: str, signal_fn: Any
) -> None:
    model = solvers.build_problem(tiny_2d_solid_cfg(integrator=integrator))
    monkeypatch.setattr(mf_model, "source_signal", signal_fn)
    with pytest.raises((FloatingPointError, ValueError)):
        solvers.solve_explicit(model, engine="matrix_free", device="cpu", quiet=True)


@pytest.mark.ci
def test_nan_source_signal_matrix_free_2d_lts_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    model = solvers.build_problem(tiny_2d_coupled_cfg(subcycling=2))
    monkeypatch.setattr(mf_model, "source_signal", _nan_signal)
    with pytest.raises((FloatingPointError, ValueError)):
        solvers.solve_explicit(model, engine="matrix_free", device="cpu", quiet=True)


@pytest.mark.ci
@pytest.mark.parametrize("integrator", ["rk4", "central_diff", "rkl2_split"])
def test_nan_source_signal_matrix_free_3d_cpu(
    monkeypatch: pytest.MonkeyPatch, integrator: str
) -> None:
    model = solvers.build_problem(tiny_3d_solid_cfg(integrator=integrator))
    monkeypatch.setattr(mf_model, "source_signal", _nan_signal)
    with pytest.raises((FloatingPointError, ValueError)):
        solvers.solve_explicit(model, engine="matrix_free", device="cpu", quiet=True)


def test_nan_source_signal_matrix_free_3d_lts_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    model = solvers.build_problem(tiny_3d_coupled_cfg(subcycling=2))
    monkeypatch.setattr(mf_model, "source_signal", _nan_signal)
    with pytest.raises((FloatingPointError, ValueError)):
        solvers.solve_explicit(model, engine="matrix_free", device="cpu", quiet=True)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA device not available")
@pytest.mark.parametrize("dim", [2, 3])
def test_nan_source_signal_matrix_free_gpu(monkeypatch: pytest.MonkeyPatch, dim: int) -> None:
    cfg = tiny_2d_solid_cfg() if dim == 2 else tiny_3d_solid_cfg()
    model = solvers.build_problem(cfg)
    monkeypatch.setattr(mf_model, "source_signal", _nan_signal)
    with pytest.raises((FloatingPointError, ValueError)):
        solvers.solve_explicit(model, engine="matrix_free", device="cuda", quiet=True)


# ---------------------------------------------------------------------------
# Explicit CSR (2D elastic, 2D coupled, 2D acoustic fluid, LTS, RKL2, GPU)
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_nan_source_csr_2d_elastic_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    model = solvers.build_problem(tiny_2d_solid_cfg())
    monkeypatch.setattr(solvers, "compile_source", lambda *_a, **_kw: lambda _t: float("nan"))
    with pytest.raises((FloatingPointError, ValueError)):
        solvers.solve_explicit(model, engine="csr", device="cpu", quiet=True)


@pytest.mark.ci
@pytest.mark.parametrize(
    "solver_kw",
    [{"integrator": "rk4"}, {"integrator": "rkl2_split"}, {"subcycling": 2}],
    ids=["rk4", "rkl2_split", "lts"],
)
def test_nan_source_csr_2d_coupled_cpu(
    monkeypatch: pytest.MonkeyPatch, solver_kw: dict[str, Any]
) -> None:
    model = solvers.build_problem(tiny_2d_coupled_cfg(**solver_kw))
    monkeypatch.setattr(mf_model, "source_signal", _nan_signal)
    with pytest.raises((FloatingPointError, ValueError)):
        solvers.solve_explicit(model, engine="csr", device="cpu", quiet=True)


@pytest.mark.ci
@pytest.mark.parametrize("engine", ["matrix_free", "csr"])
def test_nan_acoustic_waveform_fluid_2d(monkeypatch: pytest.MonkeyPatch, engine: str) -> None:
    model = solvers.build_problem(tiny_2d_fluid_cfg())
    monkeypatch.setattr(mf_model, "_acoustic_waveform_vec", _nan_acoustic_vec)
    with pytest.raises((FloatingPointError, ValueError)):
        solvers.solve_explicit(model, engine=engine, device="cpu", quiet=True)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA device not available")
def test_nan_source_csr_coupled_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    model = solvers.build_problem(tiny_2d_coupled_cfg())
    monkeypatch.setattr(mf_model, "source_signal", _nan_signal)
    with pytest.raises((FloatingPointError, ValueError)):
        solvers.solve_explicit(model, engine="csr", device="cuda", quiet=True)


# ---------------------------------------------------------------------------
# Explicit MPI 3D (LocalMPIComm)
# ---------------------------------------------------------------------------
def test_nan_source_signal_mpi_3d(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mf_model, "source_signal", _nan_signal)
    with pytest.raises((FloatingPointError, ValueError)):
        run_local_mpi_3d(tiny_3d_solid_cfg(), mpi_grid=(2, 1), device="cpu", quiet=True)


# ---------------------------------------------------------------------------
# Implicit Newmark & Generalized-alpha (2D direct, 2D fluid, 3D PCG/MINRES/GMRES)
# ---------------------------------------------------------------------------
@pytest.mark.ci
@pytest.mark.parametrize("late_only", [False, True], ids=["nan_from_t0", "nan_after_t0"])
def test_nan_source_implicit_2d_solid(monkeypatch: pytest.MonkeyPatch, late_only: bool) -> None:
    cfg = tiny_2d_solid_cfg(type="implicit", CFL=None, steps_per_period=10)
    model = solvers.build_problem(cfg)

    def _source_fn(t: float) -> float:
        return float("nan") if (not late_only or t > 0.0) else 0.0

    monkeypatch.setattr(implicit, "compile_source", lambda *_a, **_kw: _source_fn)
    with pytest.raises((FloatingPointError, ValueError)):
        solvers.solve_implicit(model, quiet=True)


@pytest.mark.ci
def test_nan_source_implicit_2d_fluid(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tiny_2d_fluid_cfg(type="implicit", CFL=None, steps_per_period=10)
    model = solvers.build_problem(cfg)
    monkeypatch.setattr(
        implicit,
        "acoustic_waveform",
        lambda *_a, **_kw: (float("nan"), float("nan"), float("nan")),
    )
    with pytest.raises((FloatingPointError, ValueError)):
        solvers.solve_implicit(model, quiet=True)


@pytest.mark.parametrize(
    ("imp_solver", "precond", "rho_inf"),
    [
        ("pcg", "block_jacobi", None),
        ("minres", "block_jacobi", None),
        ("gmres", "auto", 0.5),
    ],
)
def test_nan_source_implicit_3d_iterative(
    monkeypatch: pytest.MonkeyPatch,
    imp_solver: str,
    precond: str,
    rho_inf: float | None,
) -> None:
    kw: dict[str, Any] = {
        "type": "implicit",
        "CFL": None,
        "steps_per_period": 10,
        "implicit_solver": imp_solver,
        "implicit_precond": precond,
    }
    if rho_inf is not None:
        kw["rho_inf"] = rho_inf
    cfg = tiny_3d_coupled_cfg(**kw) if imp_solver == "minres" else tiny_3d_solid_cfg(**kw)
    model = solvers.build_problem(cfg)
    monkeypatch.setattr(implicit, "compile_source", lambda *_a, **_kw: lambda _t: float("nan"))
    with pytest.raises((FloatingPointError, ValueError)):
        solvers.solve_implicit(model, quiet=True)


# ---------------------------------------------------------------------------
# DifferentiableWaveSolver (source_waveform NaN on CSR 2D & Matrix-Free 3D)
# ---------------------------------------------------------------------------
@pytest.mark.ci
@pytest.mark.skipif(not _has_torch(), reason="PyTorch not installed")
def test_nan_source_waveform_differentiable_solver_csr_2d() -> None:
    import torch

    from wavesimfem.autograd import DifferentiableWaveSolver, StabilityBoundError

    model = solvers.build_problem(tiny_2d_solid_cfg())
    dws = DifferentiableWaveSolver(model, device="cpu", n_steps=4, sample_every=1)
    wf = torch.zeros(4, dtype=torch.float64)
    wf[2] = float("nan")
    with pytest.raises((StabilityBoundError, ValueError, FloatingPointError)):
        dws(source_waveform=wf)


@pytest.mark.ci
@pytest.mark.skipif(not _has_torch(), reason="PyTorch not installed")
def test_nan_source_waveform_differentiable_solver_mf_3d() -> None:
    import torch

    from wavesimfem.autograd import DifferentiableWaveSolver, StabilityBoundError

    model = solvers.build_problem(tiny_3d_solid_cfg())
    dws = DifferentiableWaveSolver(
        model, device="cpu", backend="matrix_free", n_steps=4, sample_every=1
    )
    wf = torch.zeros(4, dtype=torch.float64)
    wf[1] = float("nan")
    with pytest.raises((StabilityBoundError, ValueError, FloatingPointError)):
        dws(source_waveform=wf)

    # Also verify forward_cell_field rejects NaN in source_waveform and cell_lame
    cell_lame = torch.full((model.ny_s_cells, model.nz, model.nx, 2), 1.0e10, dtype=torch.float64)
    with pytest.raises((StabilityBoundError, ValueError, FloatingPointError)):
        dws.forward_cell_field(cell_lame, source_waveform=wf)
    bad_lame = cell_lame.clone()
    bad_lame[0, 0, 0, 0] = float("nan")
    with pytest.raises((StabilityBoundError, ValueError, FloatingPointError)):
        dws.forward_cell_field(bad_lame)


@pytest.mark.gpu
@pytest.mark.skipif(not (_has_cuda() and _has_torch()), reason="CUDA or PyTorch not available")
def test_nan_source_waveform_differentiable_solver_cuda() -> None:
    import torch

    from wavesimfem.autograd import DifferentiableWaveSolver, StabilityBoundError

    model = solvers.build_problem(tiny_2d_solid_cfg())
    dws = DifferentiableWaveSolver(model, device="cuda", n_steps=4, sample_every=1)
    wf = torch.zeros(4, dtype=torch.float64, device="cuda")
    wf[1] = float("nan")
    with pytest.raises((StabilityBoundError, ValueError, FloatingPointError)):
        dws(source_waveform=wf)


# ---------------------------------------------------------------------------
# End-to-end run_simulation: NaN must never write sensor_data.npz or partial archive
# ---------------------------------------------------------------------------
@pytest.mark.ci
@pytest.mark.parametrize("mode", ["matrix_free", "csr", "implicit"])
def test_run_simulation_nan_writes_no_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    out_dir = tmp_path / f"nan_{mode}"
    if mode == "implicit":
        cfg = tiny_2d_solid_cfg(type="implicit", CFL=None, steps_per_period=10)
        monkeypatch.setattr(implicit, "compile_source", lambda *_a, **_kw: lambda _t: float("nan"))
    elif mode == "csr":
        cfg = tiny_2d_solid_cfg(engine="csr")
        monkeypatch.setattr(solvers, "compile_source", lambda *_a, **_kw: lambda _t: float("nan"))
    else:
        cfg = tiny_2d_solid_cfg(engine="matrix_free")
        monkeypatch.setattr(mf_model, "source_signal", _nan_signal)
    cfg["output"]["output_dir"] = str(out_dir)

    with pytest.raises((FloatingPointError, ValueError)):
        solvers.run_simulation(cfg=cfg)

    assert not (out_dir / "sensor_data.npz").exists()
    assert not (out_dir / "simulation_config.yaml").exists()
    if out_dir.exists():
        assert list(out_dir.iterdir()) == []


@pytest.mark.ci
def test_run_simulation_nan_with_vtk_preserves_prior_pvd_and_writes_no_nan_vtr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mid-run NaN with write_vtk=True must preserve prior valid .pvd and write zero NaN .vtr files."""
    from wavesimfem.errors import NonFiniteStateError
    from wavesimfem.vtk_export import read_vtr_file

    out_dir = tmp_path / "vtk_prior"
    good_cfg = tiny_2d_solid_cfg(engine="matrix_free", duration=6.0e-7)
    good_cfg["output"].update(output_dir=str(out_dir), write_vtk=True, target_snapshots=4)
    good_npz, _ = solvers.run_simulation(cfg=good_cfg)
    prior_npz_bytes = Path(good_npz).read_bytes()
    prior_pvd_text = (out_dir / "solid_wavefield.pvd").read_text(encoding="utf-8")

    orig_src = mf_model.source_signal

    def _nan_after_step0(t: Any, *args: Any, **kwargs: Any) -> Any:
        out = np.asarray(orig_src(t, *args, **kwargs), dtype=np.float64).copy()
        if out.ndim >= 1 and len(out) > 2:
            out[1:] = np.nan
            return out
        return float(out)

    bad_cfg = tiny_2d_solid_cfg(engine="matrix_free", duration=6.0e-7)
    bad_cfg["output"].update(output_dir=str(out_dir), write_vtk=True, target_snapshots=20)
    monkeypatch.setattr(mf_model, "source_signal", _nan_after_step0)
    with pytest.raises(NonFiniteStateError):
        solvers.run_simulation(cfg=bad_cfg)

    assert Path(good_npz).read_bytes() == prior_npz_bytes
    assert (out_dir / "solid_wavefield.pvd").read_text(encoding="utf-8") == prior_pvd_text
    for vtr in (out_dir / "vtk_snapshots").glob("*.vtr"):
        assert np.isfinite(read_vtr_file(vtr)["point_data"]["displacement"]).all()

    fresh_dir = tmp_path / "vtk_fresh"
    fresh_cfg = tiny_2d_solid_cfg(engine="matrix_free", duration=6.0e-7)
    fresh_cfg["output"].update(output_dir=str(fresh_dir), write_vtk=True, target_snapshots=20)
    with pytest.raises(NonFiniteStateError):
        solvers.run_simulation(cfg=fresh_cfg)
    assert not (fresh_dir / "solid_wavefield.pvd").exists()
    assert not list((fresh_dir / "vtk_snapshots").glob("*.vtr"))
