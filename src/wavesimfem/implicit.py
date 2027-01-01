"""Pure-SciPy consistent-mass symmetric implicit Newmark-beta time integrator.

Supports pure elastic solids, pure acoustic fluids, and coupled fluid-solid
layered stacks built from :class:`wavesimfem.sparse_ops.SparseWaveOperators`
in pure NumPy and SciPy.

For coupled systems, the fluid row is scaled by ``-1 / a0`` and both fields are
diagonally equilibrated to form a symmetric indefinite block matrix:

.. math::
    \\begin{bmatrix}
      D_s K_{\\text{eff},s} D_s & D_s C D_p \\\\
      D_p C^T D_s & -\\frac{1}{a_0} D_p K_{\\text{eff},p} D_p
    \\end{bmatrix}

which is factored once via :func:`scipy.sparse.linalg.splu` (SuperLU) with an
automatic ``gmres`` + ``spilu`` iterative fallback if direct factorization
raises :class:`MemoryError`.
"""

from __future__ import annotations

import math
import time as pytime
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from wavesimfem._publishing import (
    MatrixFreeAcousticResult,
    MatrixFreeSolveResult,
    package_solve_result,
)
from wavesimfem.errors import ConvergenceError, NonFiniteStateError
from wavesimfem.materials import implicit_time_step, sampled_time_grid
from wavesimfem.matrix_free.model import StructuredWaveModel
from wavesimfem.reporting import log
from wavesimfem.sources import acoustic_waveform, compile_source
from wavesimfem.sparse_ops import SparseWaveOperators, assemble_sparse_operators
from wavesimfem.storage import HistoryStore, all_finite_history
from wavesimfem.units import fmt_time

__all__ = [
    "ImplicitNewmarkStepper",
    "solve_implicit",
]


def _make_source_coeffs(cfg: Mapping[str, Any]) -> Callable[[float], tuple[float, float, float]]:
    """Return ``t -> (c0, c1, c2)`` matching ``(amp*g, -amp*g'', -amp*g')``."""
    if cfg.get("source_kind", "traction") in ("traction", "body_force"):
        eval_s = compile_source(
            cfg["source_type"], cfg["f_center"], cfg["traction_max"], cfg.get("n_cycles")
        )
        return lambda t: (float(eval_s(t)), 0.0, 0.0)
    amp = float(cfg["source_amplitude"])
    if amp == 0.0:
        return lambda _t: (0.0, 0.0, 0.0)

    def _eval(t: float) -> tuple[float, float, float]:
        g, dg, ddg = acoustic_waveform(float(t), cfg)
        return float(amp * g), float(-amp * ddg), float(-amp * dg)

    return _eval


def _solve_spd_scaled(mat: sp.csr_matrix, rhs: np.ndarray) -> np.ndarray:
    """Solve ``mat @ x = rhs`` with diagonal ``1/sqrt(diag)`` equilibration.

    Consistent FE mass matrices are well-conditioned SPD (condition number O(10)),
    so Jacobi-equilibrated CG converges to machine precision in O(N) memory without
    a throwaway direct LU factorization; falls back to direct/GMRES if needed.
    """
    diag = mat.diagonal()
    if np.any(~np.isfinite(diag) | (diag <= 0.0)):
        raise ValueError("Consistent mass matrix has non-positive diagonal entries")
    scale = 1.0 / np.sqrt(diag)
    scaled = (sp.diags(scale) @ mat @ sp.diags(scale)).tocsr()
    b = scale * rhs
    y, info = spla.cg(scaled, b, rtol=1e-13, atol=0.0, maxiter=500)
    if info == 0 and np.isfinite(y).all():
        return np.asarray(scale * y, dtype=np.float64)
    solve_fn, _ = _factor_or_iterative(scaled.tocsc(), label_prefix="mass")
    return np.asarray(scale * solve_fn(b), dtype=np.float64)


def _factor_or_iterative(
    A_csc: sp.csc_matrix, *, label_prefix: str
) -> tuple[Callable[[np.ndarray], np.ndarray], str]:
    """Factor once via SuperLU ``splu``; fall back to ``gmres`` + ``spilu`` on ``MemoryError``."""
    ndofs = A_csc.shape[0]
    try:
        lu = spla.splu(A_csc)
        return lu.solve, f"SuperLU ({label_prefix} direct, {ndofs} DOFs)"
    except MemoryError:
        try:
            ilu = spla.spilu(A_csc, drop_tol=1e-4, fill_factor=10.0)
            precond: spla.LinearOperator | None = spla.LinearOperator(
                A_csc.shape, matvec=ilu.solve, dtype=np.float64
            )
            desc = f"GMRES + ILU ({label_prefix} iterative fallback, {ndofs} DOFs)"
        except (MemoryError, RuntimeError):
            diag = A_csc.diagonal()
            inv_d = np.where(np.abs(diag) > 0.0, 1.0 / diag, 1.0)
            precond = spla.LinearOperator(A_csc.shape, matvec=lambda x: inv_d * x, dtype=np.float64)
            desc = f"GMRES + Jacobi ({label_prefix} iterative fallback, {ndofs} DOFs)"

        def _iter_solve(b: np.ndarray) -> np.ndarray:
            sol, info = spla.gmres(
                A_csc, b, M=precond, rtol=1e-13, atol=0.0, restart=100, maxiter=2000
            )
            arr = np.asarray(sol, dtype=np.float64)
            if not np.isfinite(arr).all():
                raise NonFiniteStateError(
                    f"Implicit Newmark GMRES produced non-finite state (info={info})"
                )
            if info != 0:
                raise ConvergenceError(f"Implicit Newmark GMRES failed to converge (info={info})")
            return arr

        return _iter_solve, desc


def _extract_solid_node_coords(ops: SparseWaveOperators, dim: int) -> np.ndarray | None:
    """Return physical ``(n_solid_nodes, dim)`` coordinates for elasticity AMG near-nullspace."""
    m = ops.model
    if getattr(m, "is_unstructured", False):
        mesh = getattr(m, "mesh", None)
        s_ids = getattr(m, "solid_node_ids", None)
        if mesh is not None and s_ids is not None and len(s_ids) > 0:
            return np.asarray(mesh.nodes[s_ids, :dim], dtype=np.float64)
        return None
    x_c = getattr(ops, "x_coords", None)
    y_s = getattr(ops, "y_solid", None)
    if x_c is None or y_s is None or len(x_c) == 0 or len(y_s) == 0:
        return None
    if dim == 3:
        z_c = getattr(ops, "z_coords", None)
        if z_c is None or len(z_c) == 0:
            return None
        yy, zz, xx = np.meshgrid(y_s, z_c, x_c, indexing="ij")
        return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    if dim == 2:
        yy, xx = np.meshgrid(y_s, x_c, indexing="ij")
        return np.column_stack([xx.ravel(), yy.ravel()])
    return None


class ImplicitNewmarkStepper:
    """Reusable pure-SciPy consistent-mass Newmark-beta / Generalized-alpha time stepper.

    Handles pure solid, pure fluid, and coupled fluid-solid models identically.
    Default ``beta=0.25, gamma=0.5, rho_inf=None`` is the unconditionally stable,
    second-order, energy-conserving average-acceleration Newmark scheme. Setting
    ``rho_inf`` in ``[0, 1]`` enables Chung-Hulbert Generalized-alpha high-frequency
    numerical dissipation while preserving unconditional stability and second-order
    accuracy across coupled fluid-solid systems.
    """

    def __init__(
        self,
        ops: SparseWaveOperators,
        dt: float,
        *,
        forcing: Callable[[float], tuple[np.ndarray | None, np.ndarray | None]] | None = None,
        use_model_forcing: bool = True,
        initial: Mapping[str, np.ndarray] | None = None,
        beta: float = 0.25,
        gamma: float = 0.5,
        rho_inf: float | None = None,
        implicit_solver: str | None = None,
        implicit_precond: str | None = None,
        implicit_tol: float | None = None,
        device: Any | None = None,
        escalation_threshold: int | None = None,
    ) -> None:
        if isinstance(dt, (bool, np.bool_)) or not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("Implicit Newmark time step must be finite and positive")
        if rho_inf is not None:
            if (
                isinstance(rho_inf, (bool, np.bool_))
                or not np.isfinite(rho_inf)
                or float(rho_inf) < 0.0
                or float(rho_inf) > 1.0
            ):
                raise ValueError(
                    f"Generalized-alpha rho_inf must be finite in [0, 1], got {rho_inf!r}"
                )
            ri = float(rho_inf)
            self.rho_inf: float | None = ri
            self.alpha_m = (2.0 * ri - 1.0) / (ri + 1.0)
            self.alpha_f = ri / (ri + 1.0)
            self.gamma = 0.5 - self.alpha_m + self.alpha_f
            self.beta = 0.25 * (1.0 - self.alpha_m + self.alpha_f) ** 2
        else:
            if (
                isinstance(beta, (bool, np.bool_))
                or isinstance(gamma, (bool, np.bool_))
                or not np.isfinite(beta)
                or not np.isfinite(gamma)
                or gamma < 0.5
                or beta < 0.25 * (gamma + 0.5) ** 2 - 1e-12
            ):
                raise ValueError(
                    "Implicit Newmark requires finite gamma >= 0.5 and beta >= 0.25 * (gamma + 0.5)^2 "
                    f"(got beta={beta!r}, gamma={gamma!r})"
                )
            self.rho_inf = None
            self.alpha_m = 0.0
            self.alpha_f = 0.0
            self.beta = float(beta)
            self.gamma = float(gamma)

        self.ops = ops
        self.dt = float(dt)
        self._dim = int(getattr(ops, "dim", getattr(ops.model, "dim", 2)))
        cfg_m = ops.model.cfg
        raw_solver = (
            implicit_solver if implicit_solver is not None else cfg_m.get("implicit_solver", "auto")
        )
        raw_precond = (
            implicit_precond
            if implicit_precond is not None
            else cfg_m.get("implicit_precond", "auto")
        )
        self._implicit_solver = str(raw_solver).strip().lower().replace("-", "_")
        self._implicit_precond = str(raw_precond).strip().lower().replace("-", "_")
        if self._implicit_precond == "ilu":
            self._implicit_precond = "spilu"
        allowed_solvers = ("auto", "direct", "pcg", "minres", "gmres", "iterative")
        allowed_preconds = ("auto", "block_jacobi", "schur", "spilu", "amg")
        if self._implicit_solver not in allowed_solvers:
            raise ValueError(
                f"implicit_solver must be one of {allowed_solvers}, got {raw_solver!r}"
            )
        if self._implicit_precond not in allowed_preconds:
            raise ValueError(
                f"implicit_precond must be one of {allowed_preconds}, got {raw_precond!r}"
            )
        raw_tol = implicit_tol if implicit_tol is not None else cfg_m.get("implicit_tol", 1e-10)
        if (
            isinstance(raw_tol, (bool, np.bool_))
            or not np.isfinite(float(raw_tol))
            or float(raw_tol) <= 0.0
        ):
            raise ValueError(f"implicit_tol must be finite and positive, got {raw_tol!r}")
        self._implicit_tol = float(raw_tol)
        if isinstance(device, str):
            from wavesimfem.device import select_device

            device = select_device(device)
        self._device = device
        self._escalation_threshold = escalation_threshold
        self._adaptive_solver: Any | None = None
        self._linear_solver_description: str = ""
        self._inv_beta_dt2 = 1.0 / (self.beta * self.dt * self.dt)
        self._a0 = (1.0 - self.alpha_m) * self._inv_beta_dt2
        self._a1 = (1.0 - self.alpha_f) * self.gamma / (self.beta * self.dt)

        self._ns = ops.n_solid_dofs
        self._np = ops.n_fluid_dofs
        if self._ns + self._np == 0:
            raise ValueError("The wave system has no active unknowns")
        self._has_ds = bool(self._ns > 0 and ops.D_s.nnz > 0)
        self._has_dp = bool(self._np > 0 and ops.D_p.nnz > 0)
        self._has_c = bool(self._ns > 0 and self._np > 0 and ops.C.nnz > 0)

        self._custom_forcing = forcing
        self._source_coeffs = (
            _make_source_coeffs(ops.model.cfg) if (forcing is None and use_model_forcing) else None
        )

        # State vectors
        self.u = np.zeros(self._ns, dtype=np.float64)
        self.v = np.zeros(self._ns, dtype=np.float64)
        self.a = np.zeros(self._ns, dtype=np.float64)
        self.p = np.zeros(self._np, dtype=np.float64)
        self.pdot = np.zeros(self._np, dtype=np.float64)
        self.pddot = np.zeros(self._np, dtype=np.float64)
        self.pressure_integral = np.zeros(self._np, dtype=np.float64)

        if initial is not None:
            allowed = {"u", "v", "p", "pdot", "pressure_integral"}
            unknown = set(initial) - allowed
            if unknown:
                raise ValueError(f"Unknown initial fields: {sorted(unknown)}")
            for name, val in initial.items():
                arr = np.asarray(val, dtype=np.float64)
                target = getattr(self, name)
                if arr.shape != target.shape:
                    raise ValueError(
                        f"Initial {name} shape {arr.shape} does not match expected {target.shape}"
                    )
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"Initial {name} contains non-finite values")
                target[:] = arr

        self._compute_initial_acceleration()
        self._setup_effective_solver()

    def _eval_forcing(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        fs = np.zeros(self._ns, dtype=np.float64)
        fp = np.zeros(self._np, dtype=np.float64)
        if self._custom_forcing is not None:
            fs_c, fp_c = self._custom_forcing(float(t))
            if fs_c is not None:
                fs[:] = fs_c
            if fp_c is not None:
                fp[:] = fp_c
            return fs, fp
        if self._source_coeffs is None:
            self._last_c0 = 0.0
            return fs, fp
        c0, c1, c2 = self._source_coeffs(float(t))
        self._last_c0 = c0
        ops = self.ops
        if c0 != 0.0 and ops.F_s_vec is not None:
            fs += c0 * ops.F_s_vec
        if c0 != 0.0 and ops.F_p0_vec is not None:
            fp += c0 * ops.F_p0_vec
        if c1 != 0.0 and ops.F_p_ddp_vec is not None:
            fp += c1 * ops.F_p_ddp_vec
        if c2 != 0.0 and ops.F_p_dp_vec is not None:
            fp += c2 * ops.F_p_dp_vec
        return fs, fp

    def _compute_initial_acceleration(self) -> None:
        ops = self.ops
        fs, fp = self._eval_forcing(0.0)
        if self._ns > 0:
            rs = fs - ops.K_s @ self.u
            if self._has_ds:
                rs -= ops.D_s @ self.v
            if self._has_c:
                rs -= ops.C @ self.p
            if np.any(rs != 0.0):
                self.a[:] = _solve_spd_scaled(ops.M_s, rs)
                if self._has_c:
                    fp = fp + ops.C.T @ self.a
        if self._np > 0:
            rp = fp - ops.K_p @ self.p
            if self._has_dp:
                rp -= ops.D_p @ self.pdot
            if np.any(rp != 0.0):
                self.pddot[:] = _solve_spd_scaled(ops.M_p, rp)

    def _setup_effective_solver(self) -> None:
        ops = self.ops
        a0, a1 = self._a0, self._a1
        one_m_af = 1.0 - self.alpha_f

        k_eff_s: sp.csr_matrix | None = None
        k_eff_p: sp.csr_matrix | None = None
        if self._ns > 0:
            ks_scaled = ops.K_s if self.alpha_f == 0.0 else one_m_af * ops.K_s
            k_eff_s = (ks_scaled + a0 * ops.M_s).tocsr()
            if self._has_ds:
                k_eff_s = (k_eff_s + a1 * ops.D_s).tocsr()
            diag_s = k_eff_s.diagonal()
            if np.any(~np.isfinite(diag_s) | (diag_s <= 0.0)):
                raise ValueError("Solid effective Newmark operator has non-positive diagonal")
            self._scale_s = 1.0 / np.sqrt(diag_s)
        else:
            self._scale_s = np.empty(0, dtype=np.float64)

        if self._np > 0:
            kp_scaled = ops.K_p if self.alpha_f == 0.0 else one_m_af * ops.K_p
            k_eff_p = (kp_scaled + a0 * ops.M_p).tocsr()
            if self._has_dp:
                k_eff_p = (k_eff_p + a1 * ops.D_p).tocsr()
            diag_p = k_eff_p.diagonal()
            if np.any(~np.isfinite(diag_p) | (diag_p <= 0.0)):
                raise ValueError("Fluid effective Newmark operator has non-positive diagonal")
            self._scale_p = 1.0 / np.sqrt(diag_p)
        else:
            self._scale_p = np.empty(0, dtype=np.float64)

        use_adaptive = (
            self._dim == 3
            or self._implicit_solver in ("pcg", "minres", "gmres", "iterative")
            or (
                self._implicit_solver != "direct"
                and self._implicit_precond in ("block_jacobi", "schur", "spilu", "amg")
            )
        )
        free_s_idx = getattr(ops.model, "free_s_idx", None)
        solid_coords = (
            _extract_solid_node_coords(ops, self._dim) if (use_adaptive and self._ns > 0) else None
        )

        self._solve_fn: Callable[[np.ndarray], np.ndarray]
        if self._ns > 0 and self._np > 0:
            assert k_eff_s is not None and k_eff_p is not None
            # Symmetrize & diagonally equilibrate the coupled saddle-point block matrix
            fluid_scale = (-1.0 / a0) if self.alpha_f == 0.0 else (-one_m_af / a0)
            self._scale_p = self._scale_p * math.sqrt(-1.0 / fluid_scale)
            self._neg_inv_a0_scale_p = fluid_scale * self._scale_p
            ds_mat = sp.diags(self._scale_s)
            dp_mat = sp.diags(self._scale_p)
            As = (ds_mat @ k_eff_s @ ds_mat).tocsr()
            Ap = (fluid_scale * (dp_mat @ k_eff_p @ dp_mat)).tocsr()
            C_eq = (
                (ds_mat @ ops.C @ dp_mat)
                if self.alpha_f == 0.0
                else (one_m_af * (ds_mat @ ops.C @ dp_mat))
            ).tocsr()
            if use_adaptive:
                from wavesimfem.implicit_precond import (
                    ESCALATION_ITER_THRESHOLD,
                    AdaptiveImplicitLinearSolver,
                )

                self._adaptive_solver = AdaptiveImplicitLinearSolver(
                    As=As,
                    Ap=Ap,
                    C_eq=C_eq,
                    dim=self._dim,
                    free_s_idx=free_s_idx,
                    solver_mode=self._implicit_solver,
                    precond_mode=self._implicit_precond,
                    tol=self._implicit_tol,
                    device=self._device,
                    escalation_threshold=(
                        ESCALATION_ITER_THRESHOLD
                        if self._escalation_threshold is None
                        else self._escalation_threshold
                    ),
                    solid_coords=solid_coords,
                    scale_s=self._scale_s,
                )
                self._solve_fn = self._adaptive_solver.solve
            else:
                A_monolithic = sp.bmat([[As, C_eq], [C_eq.T, Ap]], format="csc")
                self._solve_fn, self._linear_solver_description = _factor_or_iterative(
                    A_monolithic, label_prefix="coupled"
                )
            self._rhs_buf = np.empty(self._ns + self._np, dtype=np.float64)
        elif self._ns > 0:
            assert k_eff_s is not None
            ds_mat = sp.diags(self._scale_s)
            A_s = (ds_mat @ k_eff_s @ ds_mat).tocsr()
            if use_adaptive:
                from wavesimfem.implicit_precond import (
                    ESCALATION_ITER_THRESHOLD,
                    AdaptiveImplicitLinearSolver,
                )

                self._adaptive_solver = AdaptiveImplicitLinearSolver(
                    As=A_s,
                    Ap=None,
                    C_eq=None,
                    dim=self._dim,
                    free_s_idx=free_s_idx,
                    solver_mode=self._implicit_solver,
                    precond_mode=self._implicit_precond,
                    tol=self._implicit_tol,
                    device=self._device,
                    escalation_threshold=(
                        ESCALATION_ITER_THRESHOLD
                        if self._escalation_threshold is None
                        else self._escalation_threshold
                    ),
                    solid_coords=solid_coords,
                    scale_s=self._scale_s,
                )
                self._solve_fn = self._adaptive_solver.solve
            else:
                self._solve_fn, self._linear_solver_description = _factor_or_iterative(
                    A_s.tocsc(), label_prefix="solid"
                )
            self._rhs_buf = np.empty(self._ns, dtype=np.float64)
        else:
            assert k_eff_p is not None
            dp_mat = sp.diags(self._scale_p)
            A_p = (dp_mat @ k_eff_p @ dp_mat).tocsr()
            if use_adaptive:
                from wavesimfem.implicit_precond import (
                    ESCALATION_ITER_THRESHOLD,
                    AdaptiveImplicitLinearSolver,
                )

                self._adaptive_solver = AdaptiveImplicitLinearSolver(
                    As=None,
                    Ap=A_p,
                    C_eq=None,
                    dim=self._dim,
                    free_s_idx=None,
                    solver_mode=self._implicit_solver,
                    precond_mode=self._implicit_precond,
                    tol=self._implicit_tol,
                    device=self._device,
                    escalation_threshold=(
                        ESCALATION_ITER_THRESHOLD
                        if self._escalation_threshold is None
                        else self._escalation_threshold
                    ),
                )
                self._solve_fn = self._adaptive_solver.solve
            else:
                self._solve_fn, self._linear_solver_description = _factor_or_iterative(
                    A_p.tocsc(), label_prefix="fluid"
                )
            self._rhs_buf = np.empty(self._np, dtype=np.float64)

    @property
    def linear_solver_description(self) -> str:
        """Current active linear solver description (reflects runtime escalation)."""
        if self._adaptive_solver is not None:
            desc: str = self._adaptive_solver.description
            return desc
        return self._linear_solver_description

    def step(self, t: float, dt: float | None = None) -> None:
        """Advance state from ``t`` to ``t + dt`` by one Newmark-beta or Generalized-alpha step."""
        step_dt = self.dt if dt is None else float(dt)
        if not np.isclose(step_dt, self.dt, rtol=1e-12, atol=0.0):
            raise ValueError("ImplicitNewmarkStepper has a fixed dt; rebuild to change dt")
        dt = step_dt
        ops = self.ops
        a0, a1 = self._a0, self._a1
        af, am = self.alpha_f, self.alpha_m
        one_m_af = 1.0 - af
        is_gen_alpha = self.rho_inf is not None
        c_acc = dt * dt * (0.5 - self.beta)
        c_vel = dt * (1.0 - self.gamma)

        p_old = self.p.copy() if self._np > 0 else None
        t_eval = t + one_m_af * dt if is_gen_alpha else t + dt
        fs, fp = self._eval_forcing(t_eval)

        u_pred: np.ndarray | None
        v_pred: np.ndarray | None
        rs: np.ndarray | None
        if self._ns > 0:
            u_pred = self.u + dt * self.v + c_acc * self.a
            v_pred = self.v + c_vel * self.a
            if not is_gen_alpha:
                rs = fs + a0 * (ops.M_s @ u_pred)
                if self._has_ds:
                    rs += ops.D_s @ (a1 * u_pred - v_pred)
            else:
                rs = fs + ops.M_s @ (a0 * u_pred - am * self.a)
                if self._has_ds:
                    rs += ops.D_s @ (a1 * u_pred - one_m_af * v_pred - af * self.v)
                if af != 0.0:
                    rs -= af * (ops.K_s @ self.u)
                    if self._has_c:
                        rs -= af * (ops.C @ self.p)
        else:
            u_pred = v_pred = rs = None

        p_pred: np.ndarray | None
        pdot_pred: np.ndarray | None
        rp: np.ndarray | None
        if self._np > 0:
            p_pred = self.p + dt * self.pdot + c_acc * self.pddot
            pdot_pred = self.pdot + c_vel * self.pddot
            if not is_gen_alpha:
                rp = fp + a0 * (ops.M_p @ p_pred)
                if self._has_dp:
                    rp += ops.D_p @ (a1 * p_pred - pdot_pred)
                if self._has_c:
                    assert u_pred is not None
                    rp -= a0 * (ops.C.T @ u_pred)
            else:
                rp = fp + ops.M_p @ (a0 * p_pred - am * self.pddot)
                if self._has_dp:
                    rp += ops.D_p @ (a1 * p_pred - one_m_af * pdot_pred - af * self.pdot)
                if af != 0.0:
                    rp -= af * (ops.K_p @ self.p)
                if self._has_c:
                    assert u_pred is not None
                    rp -= ops.C.T @ (a0 * u_pred - am * self.a)
        else:
            p_pred = pdot_pred = rp = None

        if self._ns > 0 and self._np > 0:
            assert rs is not None and rp is not None
            self._rhs_buf[: self._ns] = rs * self._scale_s
            self._rhs_buf[self._ns :] = rp * self._neg_inv_a0_scale_p
            sol = self._solve_fn(self._rhs_buf)
            self.u[:] = sol[: self._ns] * self._scale_s
            self.p[:] = sol[self._ns :] * self._scale_p
        elif self._ns > 0:
            assert rs is not None
            self._rhs_buf[:] = rs * self._scale_s
            sol = self._solve_fn(self._rhs_buf)
            self.u[:] = sol * self._scale_s
        else:
            assert rp is not None
            self._rhs_buf[:] = rp * self._scale_p
            sol = self._solve_fn(self._rhs_buf)
            self.p[:] = sol * self._scale_p

        inv_beta_dt2 = self._inv_beta_dt2
        if self._ns > 0:
            assert u_pred is not None and v_pred is not None
            self.a[:] = inv_beta_dt2 * (self.u - u_pred)
            self.v[:] = v_pred + self.gamma * dt * self.a

        if self._np > 0:
            assert p_pred is not None and pdot_pred is not None and p_old is not None
            self.pddot[:] = inv_beta_dt2 * (self.p - p_pred)
            self.pdot[:] = pdot_pred + self.gamma * dt * self.pddot
            self.pressure_integral += 0.5 * dt * (p_old + self.p)

    def all_finite(self) -> bool:
        return all(
            bool(np.isfinite(arr).all())
            for arr in (
                self.u,
                self.v,
                self.a,
                self.p,
                self.pdot,
                self.pddot,
                self.pressure_integral,
            )
        )

    def full_fluid_fields(
        self, p_pres_scale: float = 0.0, i_pres_scale: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Reconstruct full-grid physical ``(p_full, Z_full)`` including prescribed pressure."""
        ops = self.ops
        n_all = ops.model.n_fluid_all_dofs
        if n_all == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy()
        p_full = np.zeros(n_all, dtype=np.float64)
        z_full = np.zeros(n_all, dtype=np.float64)
        p_full[ops.free_p_idx] = self.p
        z_full[ops.free_p_idx] = self.pressure_integral
        if ops.pres_vec is not None:
            if p_pres_scale != 0.0:
                p_full += p_pres_scale * ops.pres_vec
            if i_pres_scale != 0.0:
                z_full += i_pres_scale * ops.pres_vec
        return p_full, z_full

    def fluid_energy(
        self, p_pres_scale: float = 0.0, i_pres_scale: float = 0.0
    ) -> tuple[float, float]:
        """Exact consistent fluid energy ``(0.5 p^T M_p p, 0.5 Z^T K_p Z)`` [J/m]."""
        ops = self.ops
        if ops.model.n_fluid_all_dofs == 0:
            return 0.0, 0.0
        p_full, z_full = self.full_fluid_fields(p_pres_scale, i_pres_scale)
        ep = 0.5 * float(np.dot(p_full, ops.M_p_full @ p_full))
        ek = 0.5 * float(np.dot(z_full, ops.K_p_full @ z_full))
        return ep, ek

    def solid_energy(self) -> tuple[float, float]:
        """Exact consistent solid energy ``(0.5 v^T M_s v, 0.5 u^T K_s u)`` [J/m]."""
        ops = self.ops
        if self._ns == 0:
            return 0.0, 0.0
        ek = 0.5 * float(np.dot(self.v, ops.M_s @ self.v))
        ep = 0.5 * float(np.dot(self.u, ops.K_s @ self.u))
        return ek, ep


def _sample_sensors_implicit(
    ops: SparseWaveOperators,
    stepper: ImplicitNewmarkStepper,
    p_pres_scale: float,
    i_pres_scale: float,
) -> list[np.ndarray]:
    """Evaluate configured 2D or 3D sensor observable from ``stepper``."""
    obs = ops.model.observable
    dim = int(getattr(ops, "dim", getattr(ops.model, "dim", 2)))
    n_sensors = len(ops.model.sensor_x)
    if obs == "pressure":
        if n_sensors == 0:
            return [np.empty(0, dtype=np.float64)]
        assert ops.S_pres is not None
        vals = np.asarray(ops.S_pres @ stepper.p, dtype=np.float64)
        if ops.sens_pres_val is not None and p_pres_scale != 0.0:
            vals = vals + p_pres_scale * ops.sens_pres_val
        return [vals]
    if obs == "particle_velocity":
        if n_sensors == 0:
            return [np.empty(0, dtype=np.float64) for _ in range(dim)]
        assert ops.S_pvel_x is not None and ops.S_pvel_y is not None
        vx = np.asarray(ops.S_pvel_x @ stepper.pressure_integral, dtype=np.float64)
        vy = np.asarray(ops.S_pvel_y @ stepper.pressure_integral, dtype=np.float64)
        if ops.sens_pres_grad_x is not None and i_pres_scale != 0.0:
            assert ops.sens_pres_grad_y is not None
            vx = vx + i_pres_scale * ops.sens_pres_grad_x
            vy = vy + i_pres_scale * ops.sens_pres_grad_y
        if dim == 3:
            assert ops.S_pvel_z is not None
            vz = np.asarray(ops.S_pvel_z @ stepper.pressure_integral, dtype=np.float64)
            if ops.sens_pres_grad_z is not None and i_pres_scale != 0.0:
                vz = vz + i_pres_scale * ops.sens_pres_grad_z
            return [vx, vy, vz]
        return [vx, vy]
    # displacement or velocity
    if n_sensors == 0:
        return [np.empty(0, dtype=np.float64) for _ in range(dim)]
    S_op = ops.S_disp if obs == "displacement" else ops.S_vel
    assert S_op is not None
    vec = stepper.u if obs == "displacement" else stepper.v
    vals = np.asarray(S_op @ vec, dtype=np.float64)
    return [vals[c::dim] for c in range(dim)]


def solve_implicit(
    model: StructuredWaveModel,
    ops: SparseWaveOperators | None = None,
    *,
    history_store: HistoryStore | None = None,
    quiet: bool = False,
    vtk_writer: Any | None = None,
    device: Any | None = None,
) -> MatrixFreeSolveResult | MatrixFreeAcousticResult:
    """Solve a 2D or 3D wave model using consistent-mass Newmark-beta or Generalized-alpha."""
    cfg = model.cfg
    dim = int(getattr(model, "dim", cfg.get("dimension", 2)))
    beta_val = float(cfg["beta_val"])
    gamma_val = float(cfg["gamma_val"])
    rho_inf_cfg = cfg.get("rho_inf")
    rho_inf = float(rho_inf_cfg) if rho_inf_cfg is not None else None
    dt_cfg = cfg.get("dt")
    dt_req = (
        float(dt_cfg)
        if dt_cfg is not None
        else implicit_time_step(model.layout.mesh_frequency, float(cfg["steps_per_period"]))
    )
    dt_val, n_steps, stride = sampled_time_grid(cfg, model.layout, dt_req)

    t_setup = pytime.perf_counter()
    if ops is not None:
        sparse_ops = ops
    elif getattr(model, "is_unstructured", False):
        if dim == 3:
            from wavesimfem.unstructured_ops_3d import assemble_unstructured_operators_3d

            sparse_ops = assemble_unstructured_operators_3d(model)  # type: ignore[arg-type]
        else:
            from wavesimfem.unstructured_ops import assemble_unstructured_operators

            sparse_ops = assemble_unstructured_operators(model)  # type: ignore[arg-type]
    else:
        sparse_ops = assemble_sparse_operators(model)
    stepper = ImplicitNewmarkStepper(
        sparse_ops,
        dt_val,
        beta=beta_val,
        gamma=gamma_val,
        rho_inf=rho_inf,
        implicit_solver=cfg.get("implicit_solver", "auto"),
        implicit_precond=cfg.get("implicit_precond", "auto"),
        implicit_tol=cfg.get("implicit_tol", 1e-10),
        device=device,
    )
    setup_seconds = pytime.perf_counter() - t_setup

    record_energy = bool(cfg.get("record_energy", True))
    n_samples = n_steps // stride + 1
    times = np.arange(n_samples, dtype=np.float64) * (stride * dt_val)
    ncomp = 1 if model.observable == "pressure" else dim
    n_sensors = len(model.sensor_x)
    alloc = history_store.zeros if history_store is not None else np.zeros
    histories = [alloc((n_samples, n_sensors), dtype=np.float64) for _ in range(ncomp)]
    fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

    is_prescribed = cfg.get("source_kind", "traction") == "acoustic_pressure"
    p_scale_prev = float(getattr(stepper, "_last_c0", 0.0)) if is_prescribed else 0.0
    boundary_integral = 0.0

    # Initial sample t = 0
    init_vals = _sample_sensors_implicit(sparse_ops, stepper, p_scale_prev, 0.0)
    for c_i in range(ncomp):
        histories[c_i][0] = init_vals[c_i]
    if record_energy and model.Ny_f > 0:
        fluid_energy[0] = stepper.fluid_energy(p_scale_prev, 0.0)

    def _emit_vtk(step_idx: int, t_now: float, p_scale: float) -> None:
        if vtk_writer is None:
            return
        if not stepper.all_finite():
            raise NonFiniteStateError(
                f"Non-finite implicit Newmark state before VTK snapshot at step {step_idx}"
            )
        is_unstruct = bool(getattr(model, "is_unstructured", False))
        u1 = u2 = u3 = v1 = v2 = v3 = None
        if model.Ny_s > 0:
            free_s_idx = getattr(model, "free_s_idx", None)
            if is_unstruct or free_s_idx is not None:
                n_all_s = int(getattr(model, "n_solid_all_dofs", len(stepper.u)))
                u_full = np.zeros(n_all_s, dtype=np.float64)
                v_full = np.zeros(n_all_s, dtype=np.float64)
                u_full[free_s_idx] = stepper.u
                v_full[free_s_idx] = stepper.v
            else:
                u_full, v_full = stepper.u, stepper.v
            if is_unstruct:
                u1, u2 = u_full[0::dim], u_full[1::dim]
                v1, v2 = v_full[0::dim], v_full[1::dim]
                if dim == 3:
                    u3, v3 = u_full[2::3], v_full[2::3]
            elif dim == 3:
                shape_s = (model.Ny_s, model.Nz, model.Nx)  # type: ignore[attr-defined]
                u1 = u_full[0::3].reshape(shape_s)
                u2 = u_full[1::3].reshape(shape_s)
                u3 = u_full[2::3].reshape(shape_s)
                v1 = v_full[0::3].reshape(shape_s)
                v2 = v_full[1::3].reshape(shape_s)
                v3 = v_full[2::3].reshape(shape_s)
            else:
                u1 = u_full[0::2].reshape(model.Ny_s, model.Nx)
                u2 = u_full[1::2].reshape(model.Ny_s, model.Nx)
                v1 = v_full[0::2].reshape(model.Ny_s, model.Nx)
                v2 = v_full[1::2].reshape(model.Ny_s, model.Nx)
        p_grid = None
        if model.Ny_f > 0:
            p_raw = stepper.full_fluid_fields(p_scale, 0.0)[0]
            if is_unstruct:
                p_grid = p_raw
            elif dim == 3:
                p_grid = p_raw.reshape(model.Ny_f, model.Nz, model.Nx)  # type: ignore[attr-defined]
            else:
                p_grid = p_raw.reshape(model.Ny_f, model.Nx)
        kw: dict[str, Any] = {"u1": u1, "u2": u2, "v1": v1, "v2": v2, "p": p_grid}
        if dim == 3:
            kw["u3"] = u3
            kw["v3"] = v3
        vtk_writer.write_step(step_idx, t_now, **kw)

    if not quiet:
        periods = 1.0 / (dt_val * model.layout.mesh_frequency)
        scheme_banner = (
            f"IMPLICIT Generalized-α (ρ∞={rho_inf:g})"
            if rho_inf is not None
            else "IMPLICIT Newmark-β"
        )
        log(f"  Solver: {stepper.linear_solver_description}")
        log(f"  Matrix assembled & factorised in {setup_seconds:.2f} s")
        log(
            f"  Time step Δt   = {fmt_time(dt_val)} ({periods:.1f} steps per mesh-frequency period)"
        )
        log(f"  Total time T   = {fmt_time(model.layout.duration)}")
        log(f"  Number of steps: {n_steps}; record stride: {stride}")
        log(f"\n{'═' * 58}\n  Starting {scheme_banner} time-stepping ({n_steps} steps)\n{'═' * 58}")

    save_every = max(1, n_steps // int(cfg["target_snapshots"]))
    report_every = max(1, n_steps // (10 if model.field_layout else 20))

    _emit_vtk(0, 0.0, p_scale_prev)
    t_loop = pytime.perf_counter()
    for i in range(n_steps):
        t = i * dt_val
        stepper.step(t, dt_val)
        step = i + 1
        t_now = step * dt_val
        if is_prescribed:
            if rho_inf is not None and stepper._source_coeffs is not None:
                # Forcing in step() is evaluated at t + (1 - alpha_f)*dt; sample
                # the prescribed boundary value at the exact nodal time t_now.
                p_scale = float(stepper._source_coeffs(t_now)[0])
            else:
                p_scale = float(getattr(stepper, "_last_c0", 0.0))
            boundary_integral += 0.5 * dt_val * (p_scale_prev + p_scale)
            p_scale_prev = p_scale
        else:
            p_scale = 0.0

        if step % stride == 0:
            row = step // stride
            vals = _sample_sensors_implicit(sparse_ops, stepper, p_scale, boundary_integral)
            for c_i in range(ncomp):
                histories[c_i][row] = vals[c_i]
            if record_energy and model.Ny_f > 0:
                fluid_energy[row] = stepper.fluid_energy(p_scale, boundary_integral)

        need_vtk = vtk_writer is not None and (step % save_every == 0 or step == n_steps)
        if (step % report_every == 0 or step == n_steps or need_vtk) and not stepper.all_finite():
            raise NonFiniteStateError(f"Non-finite implicit Newmark state at step {step}/{n_steps}")
        if need_vtk:
            _emit_vtk(step, t_now, p_scale)

        if not quiet and step % report_every == 0:
            elapsed = pytime.perf_counter() - t_loop
            eta = elapsed / step * (n_steps - step)
            log(
                f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps}  "
                f"elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
            )
    loop_seconds = pytime.perf_counter() - t_loop

    if not all(all_finite_history(h) for h in histories) or not np.isfinite(fluid_energy).all():
        raise NonFiniteStateError("Non-finite implicit Newmark sensor histories")

    final_desc = stepper.linear_solver_description
    active_dev = (
        stepper._adaptive_solver.active_device if stepper._adaptive_solver is not None else "cpu"
    )
    fallbacks: list[str] = []
    if str(cfg.get("precision", "double")) != "double":
        fallbacks.append("precision='single' is ignored by implicit solver; running float64")
    if dim != 3 and active_dev == "cpu" and str(cfg.get("device", "auto")) not in ("auto", "cpu"):
        fallbacks.append(
            f"device={cfg.get('device')!r} is ignored by 2D implicit solver; running SciPy CPU"
        )
    if stepper._adaptive_solver is not None:
        fallbacks.extend(stepper._adaptive_solver.fallbacks)
    runtime: dict[str, Any] = {
        "integrator": "Generalized-alpha" if rho_inf is not None else "Newmark",
        "engine": "cupy" if active_dev != "cpu" else "scipy",
        "device": active_dev,
        "precision": "float64",
        "linear_solver": final_desc,
        "sample_stride": stride,
        "record_energy": record_energy,
        "dt_limit": None,
        "fallbacks": fallbacks,
    }
    if stepper._adaptive_solver is not None and stepper._adaptive_solver._mode != "direct":
        runtime["mean_krylov_iters"] = float(stepper._adaptive_solver.mean_iterations)
        runtime["escalated"] = bool(stepper._adaptive_solver._escalated)
    if rho_inf is not None:
        runtime["rho_inf"] = rho_inf
    return package_solve_result(
        model,
        times=times,
        histories=histories,
        dt=dt_val,
        n_steps=n_steps,
        setup_seconds=setup_seconds,
        loop_seconds=loop_seconds,
        runtime=runtime,
        fluid_energy=fluid_energy,
    )
