"""Regression tests for implicit solver tolerances, curved-hex executors, and characterisation API."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp

from wavesimfem.characterisation import PacketRecord, measure_packets, write_characterisation
from wavesimfem.config import parse_and_resolve_config
from wavesimfem.implicit_precond import (
    AdaptiveImplicitLinearSolver,
    _coupled_block_tols,
    preconditioned_cg,
)
from wavesimfem.matrix_free.unstructured_hex3d import UnstructuredHexCUDAExecutor3D


# ---------------------------------------------------------------------------
# REV-01: Coupled block tolerance roundoff floor & PCG rz_new <= 0 guard
# ---------------------------------------------------------------------------
def test_rev01_coupled_minres_and_gmres_weak_cancelled_block() -> None:
    """REV-01: MINRES and GMRES must converge when b_p=0 and ||x_p|| << ||x_s|| (near-orthogonal C)."""
    rng = np.random.default_rng(7)
    ns, nf = 60, 40
    # 1. Well-conditioned equilibrated coupled system with ||x_p|| ~ 1e-12 ||x_s||
    Rs = rng.standard_normal((ns, ns))
    As = sp.csr_matrix(Rs.T @ Rs + 20.0 * np.eye(ns))
    Rp = rng.standard_normal((nf, nf))
    Ap = sp.csr_matrix(-(Rp.T @ Rp + 20.0 * np.eye(nf)))
    v = rng.standard_normal(ns)
    v /= np.linalg.norm(v)
    C_dense = rng.standard_normal((ns, nf)) * 1.0e-2
    C_dense = C_dense - np.outer(v, v @ C_dense) + 1.0e-11 * np.outer(v, rng.standard_normal(nf))
    C = sp.csr_matrix(C_dense)
    x_true_s = v
    x_true_p = np.linalg.solve(Ap.toarray(), -C_dense.T @ x_true_s)
    b = np.concatenate([As.toarray() @ x_true_s + C_dense @ x_true_p, np.zeros(nf)])
    x_true = np.concatenate([x_true_s, x_true_p])

    for smode, pmode in (("minres", "schur"), ("gmres", "spilu")):
        solver = AdaptiveImplicitLinearSolver(
            As=As, Ap=Ap, C_eq=C, dim=1, solver_mode=smode, precond_mode=pmode, tol=1.0e-10
        )
        x_hat = solver.solve(b)
        rel_err = float(np.linalg.norm(x_hat - x_true) / np.linalg.norm(x_true))
        assert rel_err < 1.0e-9, f"{smode}/{pmode}: rel_err={rel_err:.3e}"
        assert solver.mean_iterations < 150

    # 2. Moderately conditioned (cond=1e5) coupled system: GMRES refinement must not stall/crash
    Q1, _ = np.linalg.qr(rng.standard_normal((ns, ns)))
    Q2, _ = np.linalg.qr(rng.standard_normal((nf, nf)))
    As_c = sp.csr_matrix(Q1 @ np.diag(np.geomspace(1.0, 1.0e5, ns)) @ Q1.T)
    Ap_c = sp.csr_matrix(-(Q2 @ np.diag(np.geomspace(1.0, 1.0e5, nf)) @ Q2.T))
    v_c = Q1[:, 0]
    C_c_d = rng.standard_normal((ns, nf)) * 1.0e-1
    C_c_d = C_c_d - np.outer(v_c, v_c @ C_c_d) + 1.0e-11 * np.outer(v_c, rng.standard_normal(nf))
    C_c = sp.csr_matrix(C_c_d)
    xp_c = np.linalg.solve(Ap_c.toarray(), -C_c_d.T @ v_c)
    b_c = np.concatenate([As_c.toarray() @ v_c + C_c_d @ xp_c, np.zeros(nf)])
    solver_gc = AdaptiveImplicitLinearSolver(
        As=As_c, Ap=Ap_c, C_eq=C_c, dim=1, solver_mode="gmres", precond_mode="spilu", tol=1.0e-10
    )
    x_gc = solver_gc.solve(b_c)
    assert np.isfinite(x_gc).all()
    assert float(np.linalg.norm(x_gc[:ns] - v_c) / np.linalg.norm(v_c)) < 1.0e-9
    assert solver_gc.mean_iterations < 500

    # 3. Direct check of _coupled_block_tols floor above float64 roundoff
    tol_s, tol_p = _coupled_block_tols(10.0, 0.0, 1.0, 1.0e-12, 1.0e-10, mat_norm=10.0)
    assert tol_s >= 1.0e-9
    assert tol_p >= 100.0 * np.finfo(np.float64).eps * 10.0


def test_rev01_pcg_detects_mid_loop_indefinite_preconditioner() -> None:
    """REV-01: preconditioned_cg terminates immediately with converged=False if rz_new <= 0."""
    A = np.diag([2.0, 3.0, 4.0, 5.0])
    # Indefinite preconditioner: positive on first residual, negative on subsequent residual
    b = np.array([1.0, 0.1, 0.0, 0.0])

    calls = 0

    def bad_precond(r: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return r.copy() if calls == 1 else -r.copy()

    _, iters, _, converged = preconditioned_cg(
        lambda x: A @ x, b, precond=bad_precond, rtol=1.0e-12, maxiter=50
    )
    assert not converged
    assert iters == 1


# ---------------------------------------------------------------------------
# REV-02: 3D layered config dry-run rejects acoustic_volume+piston & OOB lateral source_y
# ---------------------------------------------------------------------------
def test_rev02_config_rejects_acoustic_volume_piston_and_lateral_source_y_outside_phase() -> None:
    """REV-02: parse_and_resolve_config catches invalid 3D sources before assembly."""
    base_3d: dict[str, Any] = {
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.02,
            "absorb_length": 0.0,
            "sensing_width": 0.02,
            "absorb_width": 0.0,
        },
        "structure": {
            "mode": "N_layers",
            "layers": [
                {
                    "name": "water",
                    "thickness": 0.01,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1480.0,
                },
                {
                    "name": "steel",
                    "thickness": 0.002,
                    "material_model": "isotropic",
                    "rho": 7850.0,
                    "E": 200e9,
                    "nu": 0.3,
                },
            ],
        },
        "mesh": {"nx": 2, "ny_per_region": [2, 1], "nz": 2, "degree": 1},
        "sensors": {"points": [[0.01, 0.005, 0.01]], "observable": "pressure"},
        "solver": {"type": "explicit", "CFL": 0.5, "duration": 1.0e-6},
        "postprocess": {"run_postprocess": False},
    }

    # (a) acoustic_volume + piston must raise ValueError at config validation time
    cfg_piston = {
        **base_3d,
        "excitation": {
            "source_type": "ricker",
            "f_center": 200e3,
            "source_kind": "acoustic_volume",
            "source_region": "water",
            "source_x": 0.01,
            "source_y": 0.005,
            "source_z": 0.01,
            "source_amplitude": 1.0e5,
            "spatial_profile": "piston",
            "piston_radius": 0.002,
        },
    }
    with pytest.raises(ValueError, match="piston"):
        parse_and_resolve_config(custom_cfg=cfg_piston)

    # (b) Lateral traction on 'left' with source_y=0.005 (inside water, outside steel [0.01, 0.012])
    cfg_lat_solid = {
        **base_3d,
        "excitation": {
            "source_type": "ricker",
            "f_center": 200e3,
            "source_kind": "traction",
            "source_boundary": "left",
            "source_y": 0.005,
            "source_fy": -1.0,
            "excitation_width": 0.002,
        },
    }
    with pytest.raises(ValueError, match="outside eligible lateral region"):
        parse_and_resolve_config(custom_cfg=cfg_lat_solid)

    # (c) Lateral acoustic_normal_acceleration on 'left' with source_y=0.011 (inside steel, outside water [0, 0.01])
    cfg_lat_fluid = {
        **base_3d,
        "excitation": {
            "source_type": "ricker",
            "f_center": 200e3,
            "source_kind": "acoustic_normal_acceleration",
            "source_boundary": "left",
            "source_y": 0.011,
            "source_amplitude": 1.0e3,
            "excitation_width": 0.002,
        },
    }
    with pytest.raises(ValueError, match="outside eligible lateral region"):
        parse_and_resolve_config(custom_cfg=cfg_lat_fluid)


# ---------------------------------------------------------------------------
# REV-03: UnstructuredHexCUDAExecutor3D._capture_graph node cap, cleanup, warning
# ---------------------------------------------------------------------------
def test_rev03_uhex_cuda_capture_graph_cap_cleanup_and_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """REV-03: _capture_graph enforces node cap, calls end_capture on error, and warns cleanly."""
    import wavesimfem.matrix_free.unstructured_hex3d as uhex_mod

    warned: list[str] = []
    monkeypatch.setattr(uhex_mod, "warn", warned.append)

    exec_stub = object.__new__(UnstructuredHexCUDAExecutor3D)
    exec_stub.used_cuda_graphs = True

    # 1. Node cap exceeded -> skips capture, sets used_cuda_graphs=False, emits warning
    called = False

    def _never() -> None:
        nonlocal called
        called = True

    res_cap = exec_stub._capture_graph(None, uhex_mod._MAX_GRAPH_NODES + 1, _never)
    assert res_cap is None
    assert not called
    assert exec_stub.used_cuda_graphs is False
    assert any("Skipping 3D uhex CUDA Graph capture" in m for m in warned)

    # 2. Exception mid-capture -> end_capture() IS called for cleanup, warning emitted
    ended = False

    class _FakeStream:
        def __init__(self, non_blocking: bool = True) -> None:
            self.non_blocking = non_blocking

        def __enter__(self) -> _FakeStream:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def synchronize(self) -> None:
            return None

        def begin_capture(self) -> None:
            return None

        def end_capture(self) -> None:
            nonlocal ended
            ended = True

    class _FakeCuda:
        Stream = _FakeStream

        @staticmethod
        def get_current_stream() -> _FakeStream:
            return _FakeStream()

    class _FakeCp:
        cuda = _FakeCuda

    warned.clear()

    def _boom() -> None:
        raise RuntimeError("injected capture error")

    res_err = exec_stub._capture_graph(_FakeCp, 32, _boom)
    assert res_err is None
    assert ended is True
    assert exec_stub.used_cuda_graphs is False
    assert any("injected capture error" in m for m in warned)


# ---------------------------------------------------------------------------
# Phase B item 5: measure_packets(..., as_record=True) & 6-tuple DeprecationWarning
# ---------------------------------------------------------------------------
def _synthetic_packet_3d() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 2.0e-4, 400)
    x = np.array([0.05, 0.10, 0.15, 0.20])
    c = 3000.0
    f0 = 150e3
    tau = t[:, None] - (x[None, :] / c + 4.0e-5)
    sig = np.exp(-0.5 * (tau / 8.0e-6) ** 2) * np.cos(2.0 * np.pi * f0 * tau)
    return t, x, 0.2 * sig, sig, -0.5 * sig


def test_measure_packets_as_record_and_six_tuple_deprecation(tmp_path: Path) -> None:
    """Verify PacketRecord dataclass, no warning on 5-tuple/as_record, DeprecationWarning on 6-tuple."""
    t, x, ux, uy, uz = _synthetic_packet_3d()

    # 1. as_record=True (2D and 3D) returns frozen PacketRecord without warnings
    with warnings.catch_warnings(record=True) as rec_2d:
        warnings.simplefilter("always")
        rep_r2, pkt_2d = measure_packets(t, x, ux, uy, as_record=True)
    assert not [w for w in rec_2d if issubclass(w.category, DeprecationWarning)]
    assert isinstance(pkt_2d, PacketRecord)
    assert pkt_2d.uz is None
    assert pkt_2d.times.shape == (len(t),)
    assert pkt_2d.envelope.shape == uy.shape
    assert rep_r2["summary"]["fit_status"] == "accepted"

    with warnings.catch_warnings(record=True) as rec_3d:
        warnings.simplefilter("always")
        rep_r3, pkt_3d = measure_packets(
            t, x, ux, uy, options={"component": "z"}, uz=uz, as_record=True
        )
    assert not [w for w in rec_3d if issubclass(w.category, DeprecationWarning)]
    assert isinstance(pkt_3d, PacketRecord)
    assert pkt_3d.uz is not None
    assert pkt_3d.uz.shape == uz.shape
    assert rep_r3["summary"]["fit_status"] == "accepted"

    # 2. Legacy 5-tuple (uz=None, as_record=False) keeps working with NO DeprecationWarning
    with warnings.catch_warnings(record=True) as rec_t5:
        warnings.simplefilter("always")
        _, tup5 = measure_packets(t, x, ux, uy)
    assert not [w for w in rec_t5 if issubclass(w.category, DeprecationWarning)]
    assert isinstance(tup5, tuple) and len(tup5) == 5

    # 3. Legacy 6-tuple (uz provided, as_record=False) keeps working AND emits DeprecationWarning
    with pytest.warns(DeprecationWarning, match="as_record=True"):
        _, tup6 = measure_packets(t, x, ux, uy, options={"component": "z"}, uz=uz)
    assert isinstance(tup6, tuple) and len(tup6) == 6
    assert np.array_equal(tup6[0], pkt_3d.times)
    assert np.array_equal(tup6[5], pkt_3d.uz)

    # 4. write_characterisation on a 3D archive uses as_record=True and emits NO DeprecationWarning
    archive_path = tmp_path / "sensor_data.npz"
    np.savez(
        archive_path,
        dimension=3,
        times=t,
        sensor_x=x,
        sensor_data_x=ux,
        sensor_data_y=uy,
        sensor_data_z=uz,
        source_x=0.0,
    )
    with warnings.catch_warnings(record=True) as rec_w:
        warnings.simplefilter("always")
        rep_w = write_characterisation(
            archive_path,
            output_dir=tmp_path,
            options={"component": "z"},
            formats=("png",),
        )
    assert not [w for w in rec_w if issubclass(w.category, DeprecationWarning)]
    assert rep_w["summary"]["fit_status"] == "accepted"
