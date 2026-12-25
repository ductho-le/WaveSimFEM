"""Unit tests for WS5B Part 1: error hierarchy, finiteness, overflow guard, fallbacks, CLI."""

from __future__ import annotations

import builtins
import math
import sys
import warnings
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import wavesimfem
import wavesimfem.autograd as autograd_mod
from wavesimfem import (
    BackendUnavailableError,
    ConfigError,
    DeviceUnavailableError,
    MeshError,
    NonFiniteStateError,
    StabilityBoundError,
    WaveSimFEMError,
    __version__,
    build_matrix_free_model,
    build_matrix_free_model_3d,
    solve_explicit_csr,
    solve_implicit,
    solve_matrix_free,
)
from wavesimfem._autograd.helpers import (
    StabilityBoundError as AutogradStabilityBoundError,
)
from wavesimfem._autograd.helpers import _import_torch
from wavesimfem._meshing.session import MeshQualityReport, UnstructuredMesh, _import_gmsh
from wavesimfem.cli import main as cli_main
from wavesimfem.device import CPU_DEVICE, is_cupy_available
from wavesimfem.errors import (
    StabilityBoundError as ErrorsStabilityBoundError,
)
from wavesimfem.gpu.backends import make_backend
from wavesimfem.gpu.csr_rk4 import integrate_explicit_rk4
from wavesimfem.gpu.graphs import capture_cuda_graph
from wavesimfem.implicit_precond import AdaptiveImplicitLinearSolver
from wavesimfem.matrix_free import MatrixFreeAdjoint3D, run_batched_sweep
from wavesimfem.numerics import INT32_MAX, check_grid_index_bounds


def _tiny_2d_plate_cfg(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "dimension": 2,
        "solver_type": "explicit",
        "device": "cpu",
        "structure_mode": "1_layer",
        "single_layer": {
            "name": "plate",
            "thickness": 1.0e-3,
            "rho": 2700.0,
            "E": 70.0e9,
            "nu": 0.33,
            "material_model": "isotropic",
        },
        "sensing_length": 4.0e-3,
        "absorb_length": 1.0e-3,
        "nx": 4,
        "ny_per_region": [2],
        "degree": 1,
        "f_center": 5.0e5,
        "max_frequency": 1.0e6,
        "duration": 2.0e-7,
        "CFL": 0.4,
        "n_sensors": 3,
        "sensor_offset": 0.5e-3,
        "sensor_pitch": 0.5e-3,
        "source_x": 1.0e-3,
        "run_postprocess": False,
        "quick_plot": False,
    }
    cfg.update(overrides)
    return cfg


def _tiny_3d_plate_cfg(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "dimension": 3,
        "solver_type": "explicit",
        "device": "cpu",
        "structure_mode": "1_layer",
        "single_layer": {
            "name": "plate",
            "thickness": 1.0e-3,
            "rho": 2700.0,
            "E": 70.0e9,
            "nu": 0.33,
            "material_model": "isotropic",
        },
        "sensing_length": 3.0e-3,
        "sensing_width": 3.0e-3,
        "absorb_length": 1.0e-3,
        "absorb_width": 1.0e-3,
        "nx": 2,
        "nz": 2,
        "ny_per_region": [1],
        "degree": 1,
        "f_center": 5.0e5,
        "max_frequency": 1.0e6,
        "duration": 1.0e-7,
        "CFL": 0.4,
        "n_sensors": 2,
        "sensor_offset": 0.5e-3,
        "sensor_pitch": 0.5e-3,
        "source_x": 1.0e-3,
        "source_z": 1.5e-3,
        "run_postprocess": False,
        "quick_plot": False,
    }
    cfg.update(overrides)
    return cfg


# ---------------------------------------------------------------------------
# 1. Top-level error exports & StabilityBoundError unification
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_top_level_error_exports_and_stability_bound_unification() -> None:
    """All 8 domain errors are exported from wavesimfem and StabilityBoundError is unified."""
    expected = {
        "WaveSimFEMError",
        "ConfigError",
        "MeshError",
        "StabilityBoundError",
        "ConvergenceError",
        "NonFiniteStateError",
        "BackendUnavailableError",
        "MPIError",
        "DeviceUnavailableError",
    }
    assert expected.issubset(set(wavesimfem.__all__))
    assert StabilityBoundError is ErrorsStabilityBoundError
    assert StabilityBoundError is AutogradStabilityBoundError
    assert autograd_mod.StabilityBoundError is ErrorsStabilityBoundError
    assert issubclass(StabilityBoundError, WaveSimFEMError)
    assert issubclass(StabilityBoundError, ValueError)
    assert issubclass(DeviceUnavailableError, BackendUnavailableError)
    for name in expected:
        assert issubclass(getattr(wavesimfem, name), WaveSimFEMError)


# ---------------------------------------------------------------------------
# 2. StabilityBoundError across CSR, Matrix-Free, Batched, and Adjoint
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_stability_bound_error_raised_by_explicit_runners() -> None:
    """dt > dt_limit raises StabilityBoundError (subclass of WaveSimFEMError & ValueError)."""
    cfg_bad = _tiny_2d_plate_cfg(dt=1.0, duration=2.0)
    model_2d = build_matrix_free_model(cfg_bad)

    with pytest.raises(StabilityBoundError, match="stability limit"):
        solve_explicit_csr(model_2d, device="cpu", quiet=True)

    with pytest.raises(StabilityBoundError, match="stability limit"):
        solve_matrix_free(model_2d, device="cpu", quiet=True)

    with pytest.raises(StabilityBoundError, match="stability limit"):
        run_batched_sweep([cfg_bad], device="cpu", quiet=True)

    model_3d = build_matrix_free_model_3d(_tiny_3d_plate_cfg())
    with pytest.raises(StabilityBoundError, match="stability limit"):
        MatrixFreeAdjoint3D(model_3d, device="cpu", dt=1.0, n_steps=2)


# ---------------------------------------------------------------------------
# 3. NonFiniteStateError across CPU CSR, Matrix-Free, Adjoint (and GPU)
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_non_finite_state_error_csr_cpu() -> None:
    """CPU CSR RK4 raises NonFiniteStateError when source injects NaN."""
    k_mat = sp.csr_matrix(np.array([[2.0, -1.0], [-1.0, 2.0]], dtype=np.float64))
    c_mat = sp.csr_matrix((2, 2), dtype=np.float64)
    inv_m = np.ones(2, dtype=np.float64)
    load = np.array([1.0, 0.0], dtype=np.float64)
    s_mat = sp.eye(2, format="csr")
    backend = make_backend(CPU_DEVICE, "double")

    with pytest.raises(NonFiniteStateError, match="Non-finite"):
        integrate_explicit_rk4(
            k_mat,
            c_mat,
            inv_m,
            load,
            s_mat,
            dt=1.0e-3,
            n_steps=2,
            source=lambda _t: math.nan,
            backend=backend,
        )


@pytest.mark.ci
def test_non_finite_state_error_matrix_free_cpu() -> None:
    """CPU matrix-free RK4 raises NonFiniteStateError when stepping overflows to non-finite."""
    model = build_matrix_free_model(_tiny_2d_plate_cfg(traction_max=1.0e200))
    assert model.load_u2 is not None
    model.load_u2 = model.load_u2 * 1.0e200

    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.raises(NonFiniteStateError, match="Non-finite"),
    ):
        solve_matrix_free(model, device="cpu", quiet=True)


@pytest.mark.ci
def test_non_finite_state_error_adjoint_forward_and_backward() -> None:
    """MatrixFreeAdjoint3D raises NonFiniteStateError on NaN forward state and backward gradient."""
    model_3d = build_matrix_free_model_3d(_tiny_3d_plate_cfg())
    adj = MatrixFreeAdjoint3D(model_3d, device="cpu", n_steps=3, sample_every=1, checkpoint_every=2)
    basis_w = np.ones((adj.n_solid_regions, adj._n_k_basis), dtype=np.float64)
    ones_s = np.ones(adj.n_solid_regions, dtype=np.float64)
    ones_f = np.ones(adj.n_fluid_regions, dtype=np.float64)

    # 1. Forward non-finite waveform triggers NonFiniteStateError
    bad_src = np.full((adj.n_steps, 4, 1), np.nan, dtype=np.float64)
    with pytest.raises(NonFiniteStateError, match="Non-finite"):
        adj._run_forward_core(basis_w, ones_s, ones_s, ones_f, ones_f, bad_src)

    # 2. Backward non-finite upstream cotangent triggers NonFiniteStateError
    good_src = np.ones((adj.n_steps, 4, 1), dtype=np.float64) * 1.0e3
    out_fwd, checkpoints = adj._run_forward_core(basis_w, ones_s, ones_s, ones_f, ones_f, good_src)
    assert np.isfinite(out_fwd).all()
    bad_grad_out = np.full_like(out_fwd, np.nan)
    with pytest.raises(NonFiniteStateError, match="Non-finite"):
        adj._run_backward_core(
            bad_grad_out,
            checkpoints,
            basis_w,
            ones_s,
            ones_s,
            ones_f,
            ones_f,
            good_src,
            need_stiff=True,
            need_basis=False,
            need_basis_mask=None,
            need_dens=True,
            need_damp=False,
            need_fbulk=False,
            need_fdens=False,
            need_src=True,
        )


@pytest.mark.gpu
@pytest.mark.skipif(not is_cupy_available(), reason="CuPy CUDA GPU unavailable")
def test_non_finite_state_error_matrix_free_cuda() -> None:
    """CUDA matrix-free RK4 raises NonFiniteStateError when stepping overflows to non-finite."""
    model = build_matrix_free_model(_tiny_2d_plate_cfg(traction_max=1.0e200))
    assert model.load_u2 is not None
    model.load_u2 = model.load_u2 * 1.0e200

    with pytest.raises(NonFiniteStateError, match="Non-finite"):
        solve_matrix_free(model, device="cuda", quiet=True)


# ---------------------------------------------------------------------------
# 4. MeshError on invalid mesh / Physical Group binding
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_mesh_error_on_invalid_physical_group_and_unstructured_binding() -> None:
    """Invalid Physical Group lookup raises MeshError (subclass of WaveSimFEMError & ValueError)."""
    quality = MeshQualityReport(
        cell_type="tri3",
        degree=1,
        n_nodes=3,
        n_cells=1,
        n_facets=1,
        h_min=1.0,
        h_max=1.414,
        min_jacobian=1.0,
        bbox=(0.0, 1.0, 0.0, 1.0),
        physical_groups={"solid": (2, 1), "bottom": (1, 10)},
        dim=2,
    )
    mesh = UnstructuredMesh(
        nodes=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64),
        cell_type="tri3",
        degree=1,
        cells=np.array([[0, 1, 2]], dtype=np.int64),
        cell_tags=np.array([1], dtype=np.int32),
        facets=np.array([[0, 1]], dtype=np.int64),
        facet_tags=np.array([10], dtype=np.int32),
        physical_groups={"solid": (2, 1), "bottom": (1, 10)},
        quality=quality,
        physical_groups_by_dim={(2, "solid"): 1, (1, "bottom"): 10},
        dim=2,
        facet_type="line2",
    )

    with pytest.raises(MeshError, match="Unknown Physical Group"):
        mesh.physical_tag("nonexistent_group", dim=2)

    with pytest.raises(MeshError, match="dimension"):
        mesh.physical_tag("solid", dim=1)

    with pytest.raises(ValueError):
        mesh.physical_tag("nonexistent_group", dim=2)


# ---------------------------------------------------------------------------
# 5. BackendUnavailableError + ImportError dual compatibility
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_missing_optional_backends_raise_backend_unavailable_and_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing torch/gmsh/pyamg raises BackendUnavailableError that also matches ImportError."""
    real_import = builtins.__import__

    def _block_pkg(blocked: str) -> Any:
        def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == blocked or name.startswith(f"{blocked}."):
                raise ImportError(f"blocked {blocked}")
            return real_import(name, *args, **kwargs)

        return _fake_import

    # torch
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_pkg("torch"))
    with pytest.raises(BackendUnavailableError, match=r"wavesimfem\[torch\]") as exc_torch:
        _import_torch()
    assert isinstance(exc_torch.value, ImportError)
    assert isinstance(exc_torch.value, WaveSimFEMError)

    # gmsh
    monkeypatch.delitem(sys.modules, "gmsh", raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_pkg("gmsh"))
    with pytest.raises(BackendUnavailableError, match=r"wavesimfem\[gmsh\]") as exc_gmsh:
        _import_gmsh()
    assert isinstance(exc_gmsh.value, ImportError)
    assert isinstance(exc_gmsh.value, WaveSimFEMError)

    # pyamg
    monkeypatch.setattr(builtins, "__import__", real_import)
    monkeypatch.setattr("wavesimfem.implicit_precond._try_import_pyamg", lambda: None)
    eye = sp.eye(6, format="csr")
    with pytest.raises(BackendUnavailableError, match=r"wavesimfem\[amg\]") as exc_amg:
        AdaptiveImplicitLinearSolver(
            As=eye,
            Ap=None,
            C_eq=None,
            dim=2,
            solver_mode="pcg",
            precond_mode="amg",
        )
    assert isinstance(exc_amg.value, ImportError)
    assert isinstance(exc_amg.value, WaveSimFEMError)


# ---------------------------------------------------------------------------
# 6. Host-side grid index-overflow guard (WS5.5)
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_check_grid_index_bounds_rejects_overflows_and_accepts_valid() -> None:
    """check_grid_index_bounds rejects overflowing cells, DOFs, element spans, buffers, and grids."""
    check_grid_index_bounds(
        nx=100,
        ny=50,
        nz=20,
        degree=2,
        dim=3,
        n_dofs=1_000_000,
        buffer_bytes=8_000_000,
        grid_dims=(1024, 1, 1),
    )

    with pytest.raises(ConfigError, match="nx\\*ny\\*nz"):
        check_grid_index_bounds(nx=2000, ny=2000, nz=1000, degree=1, dim=3)

    with pytest.raises(ConfigError, match=r"\(p\+1\)\^d"):
        check_grid_index_bounds(nx=1000, ny=1000, nz=100, degree=5, dim=3)

    with pytest.raises(ConfigError, match="total DOFs"):
        check_grid_index_bounds(nx=4, ny=4, degree=1, dim=2, n_dofs=INT32_MAX + 1)

    with pytest.raises(ConfigError, match="buffer size"):
        check_grid_index_bounds(
            nx=4, ny=4, degree=1, dim=2, buffer_bytes=1024, max_buffer_bytes=512
        )

    with pytest.raises(ConfigError, match="launch grid"):
        check_grid_index_bounds(nx=4, ny=4, degree=1, dim=2, grid_dims=(INT32_MAX + 1,))


@pytest.mark.ci
def test_model_builders_invoke_grid_index_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both 2D and 3D model builders call check_grid_index_bounds before array allocation."""
    calls: list[dict[str, Any]] = []

    def _spy(**kwargs: Any) -> None:
        calls.append(kwargs)
        check_grid_index_bounds(**kwargs)

    monkeypatch.setattr("wavesimfem.matrix_free.model.check_grid_index_bounds", _spy)
    monkeypatch.setattr("wavesimfem.matrix_free.model_3d.check_grid_index_bounds", _spy)

    build_matrix_free_model(_tiny_2d_plate_cfg())
    build_matrix_free_model_3d(_tiny_3d_plate_cfg())

    assert len(calls) == 2
    assert calls[0]["dim"] == 2
    assert calls[1]["dim"] == 3


# ---------------------------------------------------------------------------
# 7. runtime["fallbacks"] recording (CUDA Graphs, Implicit, CSR, Matrix-Free)
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_capture_cuda_graph_records_fallbacks_on_node_cap_and_error() -> None:
    """capture_cuda_graph appends reasons to fallbacks on node-cap skip and capture failure."""
    fb_cap: list[str] = []
    out = capture_cuda_graph(
        lambda: None,
        est_nodes=5000,
        max_nodes=128,
        warn_prefix="TestGraph",
        fallbacks=fb_cap,
    )
    assert out is None
    assert len(fb_cap) == 1
    assert "5000 nodes > 128" in fb_cap[0]

    ended = {"called": False}

    class _FailingStream:
        def begin_capture(self) -> None:
            pass

        def end_capture(self) -> None:
            ended["called"] = True

    def _boom() -> None:
        raise RuntimeError("synthetic capture error")

    fb_err: list[str] = []
    out2 = capture_cuda_graph(
        _boom,
        stream=_FailingStream(),
        warn_prefix="TestGraph",
        fallbacks=fb_err,
    )
    assert out2 is None
    assert ended["called"] is True
    assert len(fb_err) == 1
    assert "synthetic capture error" in fb_err[0]


@pytest.mark.ci
def test_runtime_fallbacks_recorded_in_implicit_and_explicit_solvers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Implicit spilu/precision/device fallbacks and explicit runtime['fallbacks'] are populated."""
    # 1. Explicit CSR & MF always include runtime['fallbacks'] as a list
    model = build_matrix_free_model(_tiny_2d_plate_cfg())
    res_csr = solve_explicit_csr(model, device="cpu", quiet=True)
    res_mf = solve_matrix_free(model, device="cpu", quiet=True)
    assert isinstance(res_csr.runtime.get("fallbacks"), list)
    assert isinstance(res_mf.runtime.get("fallbacks"), list)

    # 2. Implicit precision='single' + 2D device='cuda' recorded in runtime['fallbacks']
    cfg_imp = _tiny_2d_plate_cfg(
        solver_type="implicit",
        precision="single",
        device="cuda",
        dt=5.0e-8,
        duration=1.0e-7,
    )
    model_imp = build_matrix_free_model(cfg_imp)
    res_imp = solve_implicit(model_imp, quiet=True)
    fb_imp = res_imp.runtime.get("fallbacks", [])
    assert any("precision='single'" in msg for msg in fb_imp)
    assert any("device='cuda" in msg for msg in fb_imp)

    # 3. spilu failure falls back to Block-Jacobi and records fallback on solver
    def _fail_spilu(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("synthetic zero pivot")

    monkeypatch.setattr(spla, "spilu", _fail_spilu)
    a_spd = sp.diags([4.0] * 6, format="csr")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lin_solver = AdaptiveImplicitLinearSolver(
            As=a_spd,
            Ap=None,
            C_eq=None,
            dim=2,
            solver_mode="gmres",
            precond_mode="spilu",
        )
    assert lin_solver._mode == "cpu_pcg"
    assert "Block-Jacobi" in lin_solver.description
    assert any("spilu factorization failed" in msg for msg in lin_solver.fallbacks)


# ---------------------------------------------------------------------------
# 8. CLI --version and --version --verbose (WS10.2)
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_cli_version_plain_and_verbose(capsys: pytest.CaptureFixture[str]) -> None:
    """--version stays unchanged; --version --verbose prints feature maturity matrix."""
    with pytest.raises(SystemExit) as exc_plain:
        cli_main(["--version"])
    assert exc_plain.value.code == 0
    out_plain = capsys.readouterr().out
    assert out_plain == f"wavesim {__version__}\n"

    for argv in (["--version", "--verbose"], ["-v", "--version"]):
        with pytest.raises(SystemExit) as exc_verb:
            cli_main(argv)
        assert exc_verb.value.code == 0
        out_verb = capsys.readouterr().out
        assert out_verb.startswith(f"wavesim {__version__}\n")
        assert "Feature Maturity Matrix:" in out_verb
        assert "Stable" in out_verb
        assert "Multi-GPU" in out_verb
        assert "Optional backends:" in out_verb
