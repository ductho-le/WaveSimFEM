"""Independent oscillator, scaling, stability, and coupled Newmark/RK4 tests."""

from __future__ import annotations

import types

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.linalg import eigvals, expm

from wavesimfem.implicit import ImplicitNewmarkStepper
from wavesimfem.numerics import RK4_STABILITY_RADIUS
from wavesimfem.sparse_ops import SparseWaveOperators, coupled_bounds_from_sparse


def _toy_ops(
    ms: np.ndarray,
    ks: np.ndarray,
    ds: np.ndarray | None,
    mp: np.ndarray,
    kp: np.ndarray,
    dp: np.ndarray | None,
    c: np.ndarray,
) -> SparseWaveOperators:
    """Build a minimal SparseWaveOperators container from small dense arrays."""
    ms_csr = sp.csr_matrix(ms, dtype=np.float64)
    ks_csr = sp.csr_matrix(ks, dtype=np.float64)
    ds_csr = (
        sp.csr_matrix(ds, dtype=np.float64)
        if ds is not None
        else sp.csr_matrix(ms_csr.shape, dtype=np.float64)
    )
    mp_csr = sp.csr_matrix(mp, dtype=np.float64)
    kp_csr = sp.csr_matrix(kp, dtype=np.float64)
    dp_csr = (
        sp.csr_matrix(dp, dtype=np.float64)
        if dp is not None
        else sp.csr_matrix(mp_csr.shape, dtype=np.float64)
    )
    c_csr = sp.csr_matrix(c, dtype=np.float64)
    ns, np_ = ms_csr.shape[0], mp_csr.shape[0]
    ms_lump = np.asarray(ms_csr.sum(axis=1)).ravel() if ns > 0 else np.empty(0, dtype=np.float64)
    mp_lump = np.asarray(mp_csr.sum(axis=1)).ravel() if np_ > 0 else np.empty(0, dtype=np.float64)
    dummy_model = types.SimpleNamespace(
        n_solid_dofs=ns,
        n_fluid_dofs=np_,
        ndofs_global=ns + np_,
        cfg={},
    )
    return SparseWaveOperators(
        model=dummy_model,
        M_s=ms_csr,
        M_s_lump=ms_lump,
        K_s=ks_csr,
        D_s=ds_csr,
        M_p=mp_csr,
        M_p_lump=mp_lump,
        K_p=kp_csr,
        D_p=dp_csr,
        M_p_full=mp_csr,
        K_p_full=kp_csr,
        D_p_full=dp_csr,
        free_p_idx=np.arange(np_, dtype=np.int64),
        C=c_csr,
        C_full=c_csr,
        F_s_vec=None,
        F_p0_vec=None,
        F_p_ddp_vec=None,
        F_p_dp_vec=None,
        pres_vec=None,
        S_disp=None,
        S_vel=None,
        S_pres=None,
        S_pvel_x=None,
        S_pvel_y=None,
        sens_pres_val=None,
        sens_pres_grad_x=None,
        sens_pres_grad_y=None,
        x_coords=np.empty(0),
        y_solid=np.empty(0),
        y_fluid=np.empty(0),
    )


def _scalar_ops(*, damping: float = 0.0, scale: float = 1.0) -> SparseWaveOperators:
    return _toy_ops(
        np.array([[1.0]]),
        np.array([[4.0]]),
        np.array([[damping]]) if damping > 0.0 else None,
        np.array([[1.0 / scale**2]]),
        np.array([[9.0 / scale**2]]),
        np.array([[damping / scale**2]]) if damping > 0.0 else None,
        np.array([[2.0 / scale]]),
    )


def _mode_initial(ops: SparseWaveOperators, scale: float = 1.0):
    # Independent analytic roots: lambda**2 - 17 lambda + 36 = 0.
    lam = (17.0 + np.sqrt(145.0)) / 2.0
    pressure = scale * (lam - 4.0) / 2.0
    return {"u": np.ones(ops.n_solid_dofs), "p": np.full(ops.n_fluid_dofs, pressure)}, lam, pressure


def test_coupled_newmark_mode_has_second_order_temporal_convergence():
    ops = _scalar_ops()
    initial, lam, pressure = _mode_initial(ops)
    omega, end = np.sqrt(lam), 0.8
    errors = []
    for count in (20, 40, 80):
        dt = end / count
        solver = ImplicitNewmarkStepper(ops, dt, use_model_forcing=False, initial=initial)
        np.testing.assert_allclose(solver.a, -lam * initial["u"], rtol=1e-13)
        np.testing.assert_allclose(solver.pddot, -lam * initial["p"], rtol=1e-13)
        for step in range(count):
            solver.step(step * dt)
        errors.append(
            np.linalg.norm(
                np.array(
                    [
                        solver.u[0] - np.cos(omega * end),
                        solver.p[0] / pressure - np.cos(omega * end),
                        solver.v[0] / omega + np.sin(omega * end),
                    ]
                )
            )
        )
        integral = pressure * np.sin(omega * end) / omega
        assert solver.pressure_integral[0] == pytest.approx(integral, abs=0.01)
    observed = np.log2(np.array(errors[:-1]) / errors[1:])
    assert np.all(observed > 1.88), (errors, observed)


def test_pressure_unit_scaling_preserves_coupled_solution_and_bounds():
    outputs, limits = [], []
    for scale in (1.0, 1e9):
        ops = _scalar_ops(damping=0.3, scale=scale)
        initial, _, _ = _mode_initial(ops, scale)
        dt = 0.01
        solver = ImplicitNewmarkStepper(ops, dt, use_model_forcing=False, initial=initial)
        for step in range(50):
            solver.step(step * dt)
        outputs.append(np.array([solver.u[0], solver.p[0] / scale]))
        limits.append(coupled_bounds_from_sparse(ops)["dt_limit"])
    np.testing.assert_allclose(outputs[1], outputs[0], rtol=1e-10, atol=1e-11)
    assert limits[1] == pytest.approx(limits[0], rel=1e-14)


def test_coupled_damped_certificate_dominates_independent_spectrum():
    ops = _scalar_ops(damping=3.0)
    mass = np.array([[1.0, 0.0], [-2.0, 1.0]])
    stiffness = np.array([[4.0, 2.0], [0.0, 9.0]])
    damping = np.eye(2) * 3.0
    operator = np.block(
        [
            [np.zeros((2, 2)), np.eye(2)],
            [-np.linalg.solve(mass, stiffness), -np.linalg.solve(mass, damping)],
        ]
    )
    spectrum = eigvals(operator)
    bounds = coupled_bounds_from_sparse(ops)
    assert np.max(np.real(spectrum)) <= 1e-12
    assert np.max(np.abs(spectrum)) <= bounds["radius"] * (1.0 + 1e-12)
    assert bounds["coupling"] == pytest.approx(2.0)
    assert bounds["damping"] == pytest.approx(3.0)
    assert bounds["dt_limit"] * bounds["radius"] == pytest.approx(RK4_STABILITY_RADIUS)


def test_time_dependent_forcing_matches_independent_exponential():
    ops = _scalar_ops(damping=0.4)
    dt, end = 0.002, 0.5

    def force(t: float):
        return np.array([np.cos(5.0 * t)]), np.array([0.5 * np.sin(5.0 * t)])

    mass = np.array([[1.0, 0.0], [-2.0, 1.0]])
    stiffness = np.array([[4.0, 2.0], [0.0, 9.0]])
    damping = np.eye(2) * 0.4
    base = np.block(
        [
            [np.zeros((2, 2)), np.eye(2)],
            [-np.linalg.solve(mass, stiffness), -np.linalg.solve(mass, damping)],
        ]
    )
    augmented = np.zeros((6, 6))
    augmented[:4, :4] = base
    augmented[2:4, 4:6] = np.linalg.solve(mass, np.diag([1.0, 0.5]))
    augmented[4:6, 4:6] = [[0.0, -5.0], [5.0, 0.0]]
    expected = expm(end * augmented) @ np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0])

    solver = ImplicitNewmarkStepper(ops, dt, forcing=force)
    assert solver.a[0] == pytest.approx(1.0)
    assert solver.pddot[0] == pytest.approx(2.0)
    for step in range(round(end / dt)):
        solver.step(step * dt)
    actual = np.array([solver.u[0], solver.p[0], solver.v[0], solver.pdot[0]])
    np.testing.assert_allclose(actual, expected[:4], atol=3e-5, rtol=0)


def test_pure_fluid_uses_zero_size_solid_field():
    ops = _toy_ops(
        np.zeros((0, 0)),
        np.zeros((0, 0)),
        None,
        np.array([[2.0]]),
        np.array([[8.0]]),
        None,
        np.zeros((0, 1)),
    )
    solver = ImplicitNewmarkStepper(
        ops, 0.01, use_model_forcing=False, initial={"p": np.array([1.0])}
    )
    for step in range(100):
        solver.step(step * 0.01)
    assert solver.u.size == 0
    assert solver.p[0] == pytest.approx(np.cos(2.0), abs=8e-5)


def test_rectangular_coupling_matches_independent_exponential():
    """Differently sized solid/fluid fields, consistent mass, damping, and C^T."""
    ns, np_ = 3, 5
    ms = np.eye(ns) * 2.0 + np.ones((ns, ns)) * 0.1
    mp = np.eye(np_) * 0.5 + np.ones((np_, np_)) * 0.03
    ks, kp = np.diag([4.0, 5.0, 6.0]), np.diag([2.0, 3.0, 4.0, 5.0, 6.0])
    ds, dp = 0.3 * ms, 0.2 * mp
    coupling = np.random.default_rng(42).uniform(-1.0, 1.0, (ns, np_))
    ops = _toy_ops(ms, ks, ds, mp, kp, dp, coupling)

    mass = np.block([[ms, np.zeros((ns, np_))], [-coupling.T, mp]])
    stiffness = np.block([[ks, coupling], [np.zeros((np_, ns)), kp]])
    damping = np.block([[ds, np.zeros((ns, np_))], [np.zeros((np_, ns)), dp]])
    size = ns + np_
    generator = np.block(
        [
            [np.zeros((size, size)), np.eye(size)],
            [-np.linalg.solve(mass, stiffness), -np.linalg.solve(mass, damping)],
        ]
    )
    augmented = np.zeros((2 * size + np_, 2 * size + np_))
    augmented[: 2 * size, : 2 * size] = generator
    augmented[2 * size :, ns:size] = np.eye(np_)
    positions = np.linspace(0.1, 1.0, size)
    velocities = np.full(size, -0.1)
    initial = {
        "u": positions[:ns],
        "v": velocities[:ns],
        "p": positions[ns:],
        "pdot": velocities[ns:],
    }
    dt, end = 0.002, 0.1
    expected = expm(end * augmented) @ np.concatenate([positions, velocities, np.zeros(np_)])
    solver = ImplicitNewmarkStepper(ops, dt, use_model_forcing=False, initial=initial)
    for step in range(round(end / dt)):
        solver.step(step * dt)
    for state, reference in (
        (solver.u, expected[:ns]),
        (solver.p, expected[ns:size]),
        (solver.v, expected[size : size + ns]),
        (solver.pdot, expected[size + ns : 2 * size]),
        (solver.pressure_integral, expected[2 * size :]),
    ):
        np.testing.assert_allclose(state, reference, atol=5e-6, rtol=0)


def test_closed_cavity_constant_pressure_mode_is_preserved():
    """The physical zero-frequency pressure mode must survive an exactly singular Kp."""
    ops = _toy_ops(
        np.zeros((0, 0)),
        np.zeros((0, 0)),
        None,
        np.diag([2.0, 3.0]),
        np.array([[1.0, -1.0], [-1.0, 1.0]]),
        None,
        np.zeros((0, 2)),
    )
    initial = {"p": np.full(2, 3.0), "pdot": np.full(2, 2.0)}
    dt, end = 0.005, 0.5
    solver = ImplicitNewmarkStepper(ops, dt, use_model_forcing=False, initial=initial)
    for step in range(round(end / dt)):
        solver.step(step * dt)
    np.testing.assert_allclose(solver.p, 3.0 + 2.0 * end, atol=1e-10, rtol=0)
    np.testing.assert_allclose(solver.pdot, 2.0, atol=1e-9, rtol=0)
    np.testing.assert_allclose(solver.pressure_integral, 3.0 * end + end**2, atol=1e-10, rtol=0)


def test_coupled_newmark_iterative_fallback_and_validation(monkeypatch):
    import scipy.sparse.linalg as spla

    ops = _scalar_ops(damping=0.1)
    with pytest.raises(ValueError, match="beta"):
        ImplicitNewmarkStepper(ops, dt=0.01, use_model_forcing=False, gamma=0.5, beta=0.1)

    with pytest.raises(ValueError, match="non-finite"):
        ImplicitNewmarkStepper(
            ops, dt=0.01, use_model_forcing=False, initial={"p": np.array([np.nan])}
        )

    initial, lam, pressure = _mode_initial(ops)

    def _oom(_mat):
        raise MemoryError("simulated direct-LU OOM")

    monkeypatch.setattr(spla, "splu", _oom)
    dt, end = 0.01, 0.3
    ops_undamped = _scalar_ops(damping=0.0)
    # _compute_initial_acceleration also calls splu for M_s/M_p when non-zero; test on zero initial + forcing
    # or patch only inside _factor_or_iterative:
    monkeypatch.undo()
    import wavesimfem.implicit as imp_mod

    orig_splu = imp_mod.spla.splu
    calls = {"n": 0}

    def _oom_on_effective(mat):
        calls["n"] += 1
        # First two calls are M_s/M_p initial acceleration solves; 3rd is the coupled effective block!
        if calls["n"] >= 3:
            raise MemoryError("simulated effective-block OOM")
        return orig_splu(mat)

    monkeypatch.setattr(imp_mod.spla, "splu", _oom_on_effective)
    solver = ImplicitNewmarkStepper(ops_undamped, dt, use_model_forcing=False, initial=initial)
    assert "GMRES" in solver.linear_solver_description
    for step in range(round(end / dt)):
        solver.step(step * dt)
    np.testing.assert_allclose(solver.u, np.cos(np.sqrt(lam) * end), atol=2e-4, rtol=0)
    np.testing.assert_allclose(solver.p, pressure * np.cos(np.sqrt(lam) * end), atol=2e-3, rtol=0)
