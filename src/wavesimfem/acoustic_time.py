"""Distributed pressure/displacement time integration, independent of FE assembly.

The normal points from solid to fluid. The operators obey
``Ms u'' + Ds u' + Ks u + C p = fs`` and
``Mp p'' + Dp p' + Kp p - C.T u'' = fp``. Pressure velocity ``pdot`` is
the time derivative of pressure, in Pa/s, rather than particle velocity.

All matrices and owned vector entries use matching PETSc distributions. The
caller owns the matrices; the integrators own their states and work objects.
Prescribed DOFs must already be eliminated, including their force corrections.

A forcing callback receives zeroed PETSc vectors ``(t, fs, fp)`` and must be a
pure function of time: the RK4 integrators reuse the end-of-step acceleration
as the next step's first-stage derivative.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from petsc4py import PETSc

from wavesimfem.numerics import ITERATIVE_DOF_THRESHOLD, RK4_STABILITY_RADIUS, operator_bound

if TYPE_CHECKING:
    from wavesimfem.device import DeviceInfo

Forcing = Callable[[float, Any, Any], None]

# Classical RK4 (stage time fraction, accumulation weight).
_RK4_STAGES = ((0.0, 1.0), (0.5, 2.0), (0.5, 2.0), (1.0, 1.0))


@dataclass(frozen=True)
class SeparableForcing:
    """Load ``(fs, fp)(t) = sum_k c_k(t) * (solid[k], pressure[k])``.

    The spatial vectors are fixed PETSc vectors with the restricted field
    layouts; ``None`` marks an identically zero block. ``coefficients(t)``
    returns one scalar per term. Calling the object has the generic
    :data:`Forcing` signature (retaining consistent-mass boundary lifting), so
    every consistent-mass PETSc integrator accepts it unchanged.
    ``lumped_pressure`` optionally overrides ``pressure`` for lumped-mass
    explicit RK4 integrators, where pre-elimination GLL mass lumping is
    diagonal and therefore has zero off-diagonal Dirichlet-lifting entries.
    The caller owns the vectors.
    """

    solid: tuple[Any | None, ...]
    pressure: tuple[Any | None, ...]
    coefficients: Callable[[float], Sequence[float]]
    lumped_pressure: tuple[Any | None, ...] | None = None

    def __post_init__(self) -> None:
        if len(self.solid) != len(self.pressure):
            raise ValueError("SeparableForcing needs one solid and one pressure entry per term")
        if self.lumped_pressure is not None and len(self.lumped_pressure) != len(self.pressure):
            raise ValueError("SeparableForcing lumped_pressure must match pressure term count")

    def effective_pressure(self, *, lumped: bool = False) -> tuple[Any | None, ...]:
        if lumped and self.lumped_pressure is not None:
            return self.lumped_pressure
        return self.pressure

    def evaluate(self, t: float, fs: Any, fp: Any, *, lumped: bool = False) -> None:
        for coefficient, solid, pressure in zip(
            self.coefficients(t),
            self.solid,
            self.effective_pressure(lumped=lumped),
            strict=True,
        ):
            if coefficient == 0.0:
                continue
            if solid is not None:
                fs.axpy(float(coefficient), solid)
            if pressure is not None:
                fp.axpy(float(coefficient), pressure)

    def __call__(self, t: float, fs: Any, fp: Any) -> None:
        self.evaluate(t, fs, fp, lumped=False)


@dataclass(frozen=True)
class AcousticOperators:
    """Restricted assembled matrices; optional damping matrices may be ``None``.

    A pure fluid has square zero-sized solid matrices and a ``(0, np)`` C.
    A pure solid analogously has zero-sized fluid matrices. ``Ms``, ``Mp``
    are positive mass matrices, and stiffness/damping are symmetric positive
    semidefinite. No artificial interface mass belongs in either field mass.
    ``lumped_mp`` optionally stores pre-elimination fluid row-sum masses on the
    free pressure layout so explicit GLL lumping precedes Dirichlet elimination.
    """

    Ms: Any
    Ks: Any
    Ds: Any | None
    Mp: Any
    Kp: Any
    Dp: Any | None
    C: Any
    lumped_mp: Any | None = None

    def __post_init__(self) -> None:
        ns, np_ = self.Ms.getSize()[0], self.Mp.getSize()[0]
        for matrix, size, name in (
            (self.Ms, ns, "Ms"),
            (self.Ks, ns, "Ks"),
            (self.Ds, ns, "Ds"),
            (self.Mp, np_, "Mp"),
            (self.Kp, np_, "Kp"),
            (self.Dp, np_, "Dp"),
        ):
            if matrix is not None and matrix.getSize() != (size, size):
                raise ValueError(f"Acoustic matrix {name} has an incompatible shape")
        if self.C.getSize() != (ns, np_):
            raise ValueError("C must have solid rows and pressure columns")
        if self.lumped_mp is not None and (
            self.lumped_mp.getSize() != np_
            or self.lumped_mp.getOwnershipRange() != self.Mp.getOwnershipRange()
        ):
            raise ValueError("Acoustic lumped_mp must match Mp row distribution")
        if ns + np_ == 0:
            raise ValueError("The acoustic system has no active unknowns")


def _check_positive_mass(mass: np.ndarray, comm: Any) -> np.ndarray:
    from mpi4py import MPI

    bad = bool(np.any(~np.isfinite(mass) | (mass <= 0)))
    if comm.tompi4py().allreduce(bad, op=MPI.LOR):
        raise ValueError("Acoustic field mass lumping produced non-positive entries")
    return mass


def _mass_lump(matrix: Any) -> np.ndarray:
    if matrix.getSize()[0] == 0:
        return np.empty(0, dtype=float)
    ones, lumped = matrix.createVecRight(), matrix.createVecLeft()
    try:
        ones.set(1.0)
        matrix.mult(ones, lumped)
        return _check_positive_mass(lumped.array_r.copy(), matrix.comm)
    finally:
        ones.destroy()
        lumped.destroy()


def _pressure_lumped_mass(ops: AcousticOperators) -> np.ndarray:
    if ops.lumped_mp is None:
        return _mass_lump(ops.Mp)
    if ops.Mp.getSize()[0] == 0:
        return np.empty(0, dtype=float)
    return _check_positive_mass(ops.lumped_mp.array_r.copy(), ops.Mp.comm)


def coupled_rk4_bounds(ops: AcousticOperators) -> dict[str, float]:
    """Conservative spectral certificate for the *coupled*, damped RK4 system.

    Integrating the fluid equation once and setting p=z' gives symmetric mass
    and stiffness, PSD damping, and a skew velocity coupling G=[[0,C],[-C.T,0]].
    After mass normalization let k bound ||K||, d bound ||D||, and g bound ||G||.
    Every nonzero eigenvalue is in the left half-plane and satisfies
    |lambda|**2 <= (d+g)|lambda|+k. Thus the radius below bounds the full
    first-order spectrum. The original pressure system has the same nonzero
    eigenvalues. This argument also covers a stiffness nullspace.

    Rectangular coupling is normalized by both field masses before its 1/inf
    norm bound is taken; raw pressure/displacement row sums mix physical units
    and do not provide this certificate. No dense eigenproblem is assembled.
    """
    ms, mp = _mass_lump(ops.Ms), _pressure_lumped_mass(ops)

    def bound(matrix: Any, mass: np.ndarray) -> float:
        return 0.0 if matrix is None or matrix.getSize()[0] == 0 else operator_bound(matrix, mass)

    k = max(bound(ops.Ks, ms), bound(ops.Kp, mp))
    d = max(bound(ops.Ds, ms), bound(ops.Dp, mp))
    g = 0.0
    if all(ops.C.getSize()):
        coupling = ops.C.copy()
        left, right = coupling.createVecLeft(), coupling.createVecRight()
        try:
            left.array[:] = 1.0 / np.sqrt(ms)
            right.array[:] = 1.0 / np.sqrt(mp)
            coupling.diagonalScale(left, right)
            g = np.sqrt(
                coupling.norm(PETSc.NormType.NORM_1) * coupling.norm(PETSc.NormType.NORM_INFINITY)
            )
        finally:
            left.destroy()
            right.destroy()
            coupling.destroy()
    radius = 0.5 * (d + g + np.hypot(d + g, 2.0 * np.sqrt(k)))
    return {
        "stiffness": float(k),
        "damping": float(d),
        "coupling": float(g),
        "radius": float(radius),
        "dt_limit": float(RK4_STABILITY_RADIUS / radius) if radius > 0 else np.inf,
    }


def _direct_solver(matrix: Any, *, indefinite: bool = False) -> Any | None:
    """Once-factorised LU for a constant operator, or ``None`` to stay iterative.

    Serial runs always factorise (PETSc LU, or MUMPS for symmetric-indefinite
    operators because it pivots). Parallel runs factorise with MUMPS below
    :data:`ITERATIVE_DOF_THRESHOLD`; larger systems or builds without MUMPS
    return ``None`` so the caller keeps its preconditioned Krylov solver.
    """
    parallel = matrix.comm.getSize() > 1
    mumps = bool(PETSc.Sys.hasExternalPackage("mumps"))
    if parallel and (not mumps or matrix.getSize()[0] >= ITERATIVE_DOF_THRESHOLD):
        return None
    solver = PETSc.KSP().create(matrix.comm)
    try:
        solver.setOperators(matrix)
        solver.setType(PETSc.KSP.Type.PREONLY)
        pc = solver.getPC()
        pc.setType(PETSc.PC.Type.LU)
        if mumps and (parallel or indefinite):
            pc.setFactorSolverType("mumps")
        # Factorise now: failures surface at setup, not in the first step.
        solver.setUp()
    except PETSc.Error:
        solver.destroy()
        if not parallel and not indefinite:
            raise
        return None
    return solver


def _linear_solver(matrix: Any, *, mass: bool = False) -> Any:
    """Solver for a constant SPD operator.

    Serial: LU (factored immediately so setup timing includes factorization).
    Parallel effective operators: a once-factorised MUMPS LU when affordable,
    else CG + block-Jacobi/ICC. Parallel mass matrices: CG + Jacobi.
    """
    if matrix.comm.getSize() == 1:
        solver = PETSc.KSP().create(matrix.comm)
        try:
            solver.setOperators(matrix)
            solver.setType(PETSc.KSP.Type.PREONLY)
            solver.getPC().setType(PETSc.PC.Type.LU)
            solver.setUp()
        except BaseException:
            solver.destroy()
            raise
        return solver
    if not mass:
        direct = _direct_solver(matrix)
        if direct is not None:
            return direct
    solver = PETSc.KSP().create(matrix.comm)
    prefix = f"wavesim_ls_{id(solver)}_"
    opts = PETSc.Options(prefix) if not mass else None
    try:
        solver.setOperators(matrix)
        solver.setType(PETSc.KSP.Type.CG)
        solver.getPC().setType(PETSc.PC.Type.JACOBI if mass else PETSc.PC.Type.BJACOBI)
        solver.setTolerances(rtol=1e-12, atol=0.0, max_it=2000)
        if opts is not None:
            solver.setOptionsPrefix(prefix)
            opts["sub_pc_type"] = "icc"
            solver.setFromOptions()
        solver.setUp()
    except BaseException:
        solver.destroy()
        raise
    finally:
        if opts is not None and "sub_pc_type" in opts:
            del opts["sub_pc_type"]
    return solver


def _solve_checked(solver: Any, rhs: Any, solution: Any) -> None:
    solver.solve(rhs, solution)
    if solver.getConvergedReason() <= 0:
        raise RuntimeError(
            f"Acoustic linear solve failed (PETSc reason {solver.getConvergedReason()})"
        )


def _inverse_sqrt_diagonal(matrix: Any) -> Any:
    from mpi4py import MPI

    scale = matrix.createVecLeft()
    matrix.getDiagonal(scale)
    bad = bool(np.any(~np.isfinite(scale.array_r) | (scale.array_r <= 0)))
    if matrix.comm.tompi4py().allreduce(bad, op=MPI.LOR):
        scale.destroy()
        raise ValueError("Acoustic field operator has a non-positive diagonal")
    scale.array[:] = 1.0 / np.sqrt(scale.array_r)
    return scale


class _ScaledMassSolver:
    """Normalize a field mass before factoring it, including very small SI entries."""

    def __init__(self, mass: Any) -> None:
        self.scale = self.matrix = self.solver = self.rhs = self.solution = None
        try:
            self.scale = _inverse_sqrt_diagonal(mass)
            self.matrix = mass.copy()
            self.matrix.diagonalScale(self.scale, self.scale)
            self.solver = _linear_solver(self.matrix, mass=True)
            self.rhs = mass.createVecLeft()
            self.solution = mass.createVecRight()
        except BaseException:
            self.destroy()
            raise

    def solve(self, rhs: Any, solution: Any) -> None:
        self.rhs.pointwiseMult(rhs, self.scale)
        self.solver.solve(self.rhs, self.solution)
        solution.pointwiseMult(self.solution, self.scale)

    def getConvergedReason(self) -> int:
        return self.solver.getConvergedReason()

    def destroy(self) -> None:
        for name in ("solver", "matrix", "rhs", "solution", "scale"):
            obj = getattr(self, name, None)
            if obj is not None:
                obj.destroy()
                setattr(self, name, None)


class _CoupledState:
    def __init__(
        self,
        ops: AcousticOperators,
        forcing: Forcing | None,
        initial: Mapping[str, Any] | None,
        device: str,
    ) -> None:
        if device not in ("cpu", "auto"):
            raise NotImplementedError(
                "This PETSc acoustic integrator supports CPU execution (serial and MPI). "
                "Use CoupledArrayRK4 for serial CUDA explicit integration."
            )
        self.ops, self.forcing = ops, forcing
        self._objects: list[Any] = []
        self._ns, self._np = ops.Ms.getSize()[0], ops.Mp.getSize()[0]
        self._has_ds = bool(
            ops.Ds is not None
            and self._ns > 0
            and ops.Ds.getInfo(PETSc.Mat.InfoType.GLOBAL_SUM)["nz_used"] > 0
        )
        self._has_dp = bool(
            ops.Dp is not None
            and self._np > 0
            and ops.Dp.getInfo(PETSc.Mat.InfoType.GLOBAL_SUM)["nz_used"] > 0
        )
        for matrix, names in (
            (ops.Ms, ("u", "v", "a", "_fs", "_rs", "_ws")),
            (ops.Mp, ("p", "pdot", "pddot", "pressure_integral", "_fp", "_rp", "_wp")),
        ):
            for name in names:
                setattr(self, name, self._vector(matrix))
        allowed = {"u", "v", "p", "pdot", "pressure_integral"}
        error: str | None = None
        try:
            if initial is None:
                initial = {}
            if not isinstance(initial, Mapping):
                raise ValueError("Acoustic initial fields must be a mapping")
            unknown = set(initial) - allowed
            if unknown:
                raise ValueError(f"Unknown acoustic initial fields: {sorted(map(str, unknown))}")
            for name, values in initial.items():
                target = getattr(self, name)
                if isinstance(values, PETSc.Vec):
                    if (
                        values.getSize() != target.getSize()
                        or values.getOwnershipRange() != target.getOwnershipRange()
                    ):
                        raise ValueError(f"Initial {name} must match its field distribution")
                    array = values.array_r
                else:
                    array = np.asarray(values, dtype=PETSc.ScalarType)
                if array.shape != target.array.shape:
                    raise ValueError(f"Initial {name} must contain its owned field entries")
                if not np.all(np.isfinite(array)):
                    raise ValueError(f"Initial {name} contains non-finite entries")
                target.array[:] = array
        except (ValueError, TypeError, OverflowError, PETSc.Error) as exc:
            error = f"Invalid acoustic initial state: {exc}"
        errors = [e for e in ops.Ms.comm.tompi4py().allgather(error) if e is not None]
        if errors:
            self.destroy()
            raise ValueError(errors[0])

    def _vector(self, matrix: Any) -> Any:
        vector = matrix.createVecLeft()
        vector.set(0.0)
        self._objects.append(vector)
        return vector

    def _duplicate(self, vector: Any) -> Any:
        result = vector.duplicate()
        result.set(0.0)
        self._objects.append(result)
        return result

    _lumped_mass = False

    def _forces(self, t: float) -> None:
        self._fs.set(0.0)
        self._fp.set(0.0)
        if isinstance(self.forcing, SeparableForcing):
            self.forcing.evaluate(float(t), self._fs, self._fp, lumped=self._lumped_mass)
        elif self.forcing is not None:
            self.forcing(float(t), self._fs, self._fp)

    def _residuals(self, u: Any, v: Any, p: Any, pdot: Any, t: float) -> None:
        self._forces(t)
        self._fs.copy(self._rs)
        if self._ns:
            self.ops.Ks.mult(u, self._ws)
            self._rs.axpy(-1.0, self._ws)
            if self._has_ds:
                self.ops.Ds.mult(v, self._ws)
                self._rs.axpy(-1.0, self._ws)
            if self._np:
                self.ops.C.mult(p, self._ws)
                self._rs.axpy(-1.0, self._ws)
        self._fp.copy(self._rp)
        if self._np:
            self.ops.Kp.mult(p, self._wp)
            self._rp.axpy(-1.0, self._wp)
            if self._has_dp:
                self.ops.Dp.mult(pdot, self._wp)
                self._rp.axpy(-1.0, self._wp)

    @staticmethod
    def _check_dt(dt: float) -> None:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Acoustic time step must be finite and positive")

    def all_finite(self) -> bool:
        """True when all active state and integral entries are finite on this rank."""
        return all(
            bool(np.isfinite(vector.array_r).all())
            for vector in (self.u, self.v, self.p, self.pdot, self.pressure_integral)
        )

    def destroy(self) -> None:
        """Release states/work storage, leaving caller-owned operators intact."""
        for obj in reversed(self._objects):
            obj.destroy()
        self._objects.clear()

    def __enter__(self) -> _CoupledState:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy()


def _same_time(cached: float | None, t: float, dt: float) -> bool:
    return cached is not None and abs(t - cached) <= 1e-12 * max(abs(t), dt)


class CoupledRK4(_CoupledState):
    """Classical RK4 with separate row-sum masses and same-stage acceleration coupling.

    ``pressure_integral`` integrates pressure with RK4's stage weights; with
    initially resting fluid it permits v=-rho**-1 grad(integral(p dt)).
    Nonzero particle velocity needs a separate physical initial velocity field.

    The end-of-step acceleration ``a``/``pddot`` is reused as the first-stage
    derivative of the following step, so a step costs four, not five,
    operator evaluations. Reuse requires a matching time and unmodified state
    vectors (PETSc object states, agreed collectively across ranks).
    """

    _lumped_mass = True

    def __init__(
        self,
        ops: AcousticOperators,
        forcing: Forcing | None = None,
        *,
        initial: Mapping[str, Any] | None = None,
        device: str = "cpu",
    ) -> None:
        super().__init__(ops, forcing, initial, device)
        try:
            self._inv_ms, self._inv_mp = self._vector(ops.Ms), self._vector(ops.Mp)
            self._inv_ms.array[:] = 1.0 / _mass_lump(ops.Ms)
            self._inv_mp.array[:] = 1.0 / _pressure_lumped_mass(ops)
            self.bounds = coupled_rk4_bounds(ops)
            self._state = (self.u, self.v, self.p, self.pdot)
            self._stage = tuple(self._duplicate(v) for v in self._state)
            self._total = tuple(self._duplicate(v) for v in self._state)
            self._stage_acceleration = (self._duplicate(self.a), self._duplicate(self.pddot))
            self._integral_total = self._duplicate(self.p)
            self._acceleration_key: tuple[float, tuple[int, ...]] | None = None
            self._end_acceleration(0.0)
        except BaseException:
            self.destroy()
            raise

    def stable_dt(self, safety: float = 1.0) -> float:
        if not np.isfinite(safety) or not 0 < safety <= 1:
            raise ValueError("RK4 safety factor must be in (0, 1]")
        return float(safety * self.bounds["dt_limit"])

    def _acceleration(
        self,
        u: Any,
        v: Any,
        p: Any,
        pdot: Any,
        t: float,
        au: Any,
        ap: Any,
    ) -> None:
        self._residuals(u, v, p, pdot, t)
        au.pointwiseMult(self._rs, self._inv_ms)
        if self._ns and self._np:
            self.ops.C.multTranspose(au, self._wp)
            self._rp.axpy(1.0, self._wp)
        ap.pointwiseMult(self._rp, self._inv_mp)

    def _vector_states(self) -> tuple[int, ...]:
        return tuple(v.stateGet() for v in (*self._state, self.a, self.pddot))

    def _end_acceleration(self, t: float) -> None:
        self._acceleration(self.u, self.v, self.p, self.pdot, t, self.a, self.pddot)
        self._acceleration_key = (float(t), self._vector_states())

    def _reuse_acceleration(self, t: float, dt: float) -> bool:
        key = self._acceleration_key
        valid = key is not None and _same_time(key[0], t, dt)
        valid = valid and key[1] == self._vector_states()
        comm = self.ops.Ms.comm
        if comm.getSize() > 1:
            # Every rank must agree, since the evaluation is collective.
            from mpi4py import MPI

            valid = comm.tompi4py().allreduce(valid, op=MPI.LAND)
        return bool(valid)

    def step(self, t: float, dt: float) -> None:
        self._check_dt(dt)
        if dt > self.stable_dt() * (1.0 + 1e-12):
            raise ValueError("Acoustic RK4 time step exceeds the coupled stability certificate")
        dv, dpdot = self._stage_acceleration
        stage = self._state
        for index, (fraction, weight) in enumerate(_RK4_STAGES):
            u, v, p, pdot = stage
            if index == 0 and self._reuse_acceleration(t, dt):
                au, ap = self.a, self.pddot
            else:
                self._acceleration(u, v, p, pdot, t + fraction * dt, dv, dpdot)
                au, ap = dv, dpdot
            # Position derivatives are the stage velocities themselves.
            derivatives = (v, au, pdot, ap)
            if index == 0:
                for total, derivative in zip(self._total, derivatives, strict=True):
                    derivative.copy(total)
                p.copy(self._integral_total)
            else:
                for total, derivative in zip(self._total, derivatives, strict=True):
                    total.axpy(weight, derivative)
                self._integral_total.axpy(weight, p)
            if index < 3:
                h = (0.5 if index < 2 else 1.0) * dt
                # Field order (u, v, p, pdot) advances each position before
                # the stage velocity it reads is overwritten.
                for temporary, original, derivative in zip(
                    self._stage, self._state, derivatives, strict=True
                ):
                    temporary.waxpy(h, derivative, original)
                stage = self._stage
        for state, total in zip(self._state, self._total, strict=True):
            state.axpy(dt / 6.0, total)
        self.pressure_integral.axpy(dt / 6.0, self._integral_total)
        self._end_acceleration(t + dt)


_MIRRORS = ("u", "v", "a", "p", "pdot", "pddot", "pressure_integral")


def _mirror(name: str) -> property:
    """PETSc host view of a device state, downloaded only when it is read."""

    def getter(self: CoupledArrayRK4) -> Any:
        if name in self._stale:
            self._sync_mirror(name)
        return self._mirrors[name]

    def setter(self: CoupledArrayRK4, value: Any) -> None:
        self._mirrors[name] = value

    return property(getter, setter, doc=f"Host PETSc mirror of ``{name}`` (read-only state view).")


class CoupledArrayRK4(_CoupledState):
    """Single-process acoustic RK4 on SciPy or a requested CuPy CUDA device.

    The operators and state are normalized by each field's lumped mass before
    conversion to the requested precision. This avoids storing tiny acoustic
    SI mass coefficients in float32 and balances the two physical fields.
    The stage equations are identical to :class:`CoupledRK4`, including the
    same-stage solid acceleration in the pressure equation and the reuse of
    the end-of-step acceleration as the next first-stage derivative.

    ``u``, ``v``, ``p``, ``pdot``, ``a``, ``pddot``, and ``pressure_integral``
    are PETSc host mirrors that are downloaded lazily, on first access after a
    step, and checked for finiteness then. Steps that are not sampled
    therefore perform no device-to-host transfer. A :class:`SeparableForcing`
    is uploaded once and every stage load is formed on the device from its
    scalar coefficients; any other forcing callback is evaluated on PETSc host
    vectors and uploaded per stage. Specify initial fields at construction;
    mirrors are read-only state views for callers. MPI uses
    :class:`CoupledRK4` instead of this serial backend.
    """

    _lumped_mass = True
    u, v, a = _mirror("u"), _mirror("v"), _mirror("a")
    p, pdot, pddot = _mirror("p"), _mirror("pdot"), _mirror("pddot")
    pressure_integral = _mirror("pressure_integral")

    def __init__(
        self,
        ops: AcousticOperators,
        forcing: Forcing | None = None,
        *,
        initial: Mapping[str, Any] | None = None,
        device: str | DeviceInfo = "cpu",
        precision: str = "double",
    ) -> None:
        import scipy.sparse as sparse

        from wavesimfem.device import DeviceInfo, select_device
        from wavesimfem.solvers_gpu import make_backend

        if ops.Ms.comm.getSize() != 1 or ops.Mp.comm.getSize() != 1:
            raise ValueError("CoupledArrayRK4 requires one MPI rank; use CoupledRK4 for MPI")
        self.device_info = device if isinstance(device, DeviceInfo) else select_device(device)
        self.backend = make_backend(self.device_info, precision)
        self.precision = "single" if self.backend.dtype == np.dtype(np.float32) else "double"
        # The mirror properties store into these before the base class returns.
        self._mirrors: dict[str, Any] = {}
        self._stale: set[str] = set()
        super().__init__(ops, forcing, initial, "cpu")
        try:
            self.bounds = coupled_rk4_bounds(ops)
            self._sqrt_ms = np.sqrt(_mass_lump(ops.Ms))
            self._sqrt_mp = np.sqrt(_pressure_lumped_mass(ops))
            self._inv_sqrt_ms, self._inv_sqrt_mp = 1.0 / self._sqrt_ms, 1.0 / self._sqrt_mp

            def normalized_host(matrix: Any, left: np.ndarray, right: np.ndarray) -> Any:
                if matrix is None:
                    return None
                indptr, indices, values = matrix.getValuesCSR()
                host = sparse.csr_matrix(
                    (values, indices, indptr), shape=matrix.getSize(), copy=True
                )
                host.eliminate_zeros()
                if host.nnz == 0 and matrix in (ops.Ds, ops.Dp):
                    return None
                if host.nnz > 0:
                    rows = np.repeat(np.arange(host.shape[0], dtype=np.intp), np.diff(host.indptr))
                    host.data *= left[rows] * right[host.indices]
                if not np.isfinite(host.data).all():
                    raise ValueError("Mass-normalized acoustic operator contains non-finite values")
                return host

            def upload_csr(host: Any) -> Any:
                converted = self.backend.csr(host.tocsr())
                if not self.backend.all_finite(converted.data):
                    raise ValueError(
                        "Acoustic operator exceeds the requested floating-point precision"
                    )
                return converted

            with self.backend.context():
                ks_h = normalized_host(ops.Ks, self._inv_sqrt_ms, self._inv_sqrt_ms)
                ds_h = normalized_host(ops.Ds, self._inv_sqrt_ms, self._inv_sqrt_ms)
                kp_h = normalized_host(ops.Kp, self._inv_sqrt_mp, self._inv_sqrt_mp)
                dp_h = normalized_host(ops.Dp, self._inv_sqrt_mp, self._inv_sqrt_mp)
                c_h = normalized_host(ops.C, self._inv_sqrt_ms, self._inv_sqrt_mp)

                ns, np_ = self._ns, self._np
                if ns:
                    ds_block = (
                        ds_h if ds_h is not None else sparse.csr_matrix((ns, ns), dtype=np.float64)
                    )
                    solid_blocks = [ks_h, ds_block] + ([c_h] if np_ else [])
                    solid_h = sparse.hstack(solid_blocks, format="csr")
                    solid_h.eliminate_zeros()
                    self._solid_op = upload_csr(solid_h)
                else:
                    self._solid_op = None
                if np_:
                    dp_block = (
                        dp_h
                        if dp_h is not None
                        else sparse.csr_matrix((np_, np_), dtype=np.float64)
                    )
                    pressure_h = sparse.hstack([kp_h, dp_block], format="csr")
                    pressure_h.eliminate_zeros()
                    self._pressure_op = upload_csr(pressure_h)
                else:
                    self._pressure_op = None
                self._coupling_t = (
                    upload_csr(c_h.T.tocsr()) if (ns and np_ and c_h.nnz > 0) else None
                )

                n_total = 2 * ns + 2 * np_
                self._z = self.backend.zeros(n_total)
                if ns:
                    self._z[:ns] = self.backend.from_host(self.u.array_r * self._sqrt_ms)
                    self._z[ns : 2 * ns] = self.backend.from_host(self.v.array_r * self._sqrt_ms)
                if np_:
                    self._z[2 * ns : 2 * ns + np_] = self.backend.from_host(
                        self.p.array_r * self._sqrt_mp
                    )
                    self._z[2 * ns + np_ :] = self.backend.from_host(
                        self.pdot.array_r * self._sqrt_mp
                    )
                self._array_state = (
                    self._z[:ns],
                    self._z[ns : 2 * ns],
                    self._z[2 * ns : 2 * ns + np_],
                    self._z[2 * ns + np_ :],
                )
                self._z_stage = self.backend.zeros(n_total)
                self._z_total = self.backend.zeros(n_total)
                self._z_deriv = self.backend.zeros(n_total)
                self._z_scratch = (
                    self.backend.zeros(n_total)
                    if getattr(self.backend, "needs_scratch", True)
                    else None
                )
                self._array_integral = self.backend.from_host(
                    self.pressure_integral.array_r * self._sqrt_mp
                )
                if not self.backend.all_finite(self._z) or not self.backend.all_finite(
                    self._array_integral
                ):
                    raise ValueError(
                        "Acoustic initial state exceeds the requested floating-point precision"
                    )
                self._array_integral_total = self.backend.zeros(np_)
                self._array_a = self.backend.zeros(ns)
                self._array_pddot = self.backend.zeros(np_)
                self._device_forcing = self._upload_forcing(forcing)
                self._mirror_sources = {
                    "u": (self._array_state[0], self._inv_sqrt_ms),
                    "v": (self._array_state[1], self._inv_sqrt_ms),
                    "p": (self._array_state[2], self._inv_sqrt_mp),
                    "pdot": (self._array_state[3], self._inv_sqrt_mp),
                    "a": (self._array_a, self._inv_sqrt_ms),
                    "pddot": (self._array_pddot, self._inv_sqrt_mp),
                    "pressure_integral": (self._array_integral, self._inv_sqrt_mp),
                }
                self._array_acceleration(self._z, 0.0, self._array_a, self._array_pddot)
                self._acceleration_time: float | None = 0.0
            self._stale = set(_MIRRORS)
        except BaseException:
            self.destroy()
            raise

    stable_dt = CoupledRK4.stable_dt

    def all_finite(self) -> bool:
        """True when all device state and integral arrays are finite."""
        with self.backend.context():
            return self.backend.all_finite(self._z) and self.backend.all_finite(
                self._array_integral
            )

    def _upload_forcing(self, forcing: Forcing | None) -> tuple[tuple[Any, Any], ...] | None:
        """Mass-normalized device copies of separable source vectors."""
        if forcing is None:
            return ()
        if not isinstance(forcing, SeparableForcing):
            return None

        def upload(vector: Any, scale: np.ndarray) -> Any:
            if vector is None or not len(scale):
                return None
            values = vector.array_r
            if values.shape != scale.shape:
                raise ValueError("A separable source vector does not match its field layout")
            values = values * scale
            if not np.isfinite(values).all():
                raise ValueError("Mass-normalized acoustic source contains non-finite values")
            array = self.backend.from_host(values)
            if not self.backend.all_finite(array):
                raise ValueError("Acoustic source exceeds the requested floating-point precision")
            return array

        return tuple(
            (upload(solid, self._inv_sqrt_ms), upload(pressure, self._inv_sqrt_mp))
            for solid, pressure in zip(
                forcing.solid, forcing.effective_pressure(lumped=True), strict=True
            )
        )

    def _array_acceleration(self, stage_z: Any, t: float, au: Any, ap: Any) -> None:
        backend = self.backend
        ns, np_ = self._ns, self._np
        has_fs = False
        has_fp = False
        if self.forcing is None:
            pass
        elif self._device_forcing is None:
            self._forces(t)
            if ns:
                au[:] = backend.from_host(self._fs.array_r * self._inv_sqrt_ms)
                has_fs = True
            if np_:
                ap[:] = backend.from_host(self._fp.array_r * self._inv_sqrt_mp)
                has_fp = True
        else:
            scratch_s = self._z_scratch[:ns] if self._z_scratch is not None else None
            scratch_p = (
                self._z_scratch[2 * ns : 2 * ns + np_] if self._z_scratch is not None else None
            )
            for coefficient, (solid, pressure) in zip(
                self.forcing.coefficients(t), self._device_forcing, strict=True
            ):
                coefficient = float(coefficient)
                if coefficient == 0.0:
                    continue
                if solid is not None and ns:
                    if not has_fs:
                        backend.xp.multiply(solid, backend.dtype.type(coefficient), out=au)
                        has_fs = True
                    else:
                        backend.add_scaled(au, coefficient, solid, scratch_s)
                if pressure is not None and np_:
                    if not has_fp:
                        backend.xp.multiply(pressure, backend.dtype.type(coefficient), out=ap)
                        has_fp = True
                    else:
                        backend.add_scaled(ap, coefficient, pressure, scratch_p)
        if ns:
            res_s = backend.spmv(self._solid_op, stage_z[: 2 * ns + np_])
            if has_fs:
                au -= res_s
            else:
                backend.xp.negative(res_s, out=au)
        if np_:
            res_p = backend.spmv(self._pressure_op, stage_z[2 * ns :])
            if has_fp:
                ap -= res_p
            else:
                backend.xp.negative(res_p, out=ap)
            if self._coupling_t is not None:
                ap += backend.spmv(self._coupling_t, au)

    def _sync_mirror(self, name: str) -> None:
        state, scale = self._mirror_sources[name]
        with self.backend.context():
            host = self.backend.to_host(state)
        if not np.isfinite(host).all():
            raise FloatingPointError("Acoustic RK4 state contains non-finite values")
        # Rescale in PETSc precision, avoiding extra float32 rounding and
        # retaining representable SI outputs even for very small masses.
        self._mirrors[name].array[:] = host.astype(PETSc.ScalarType, copy=False) * scale
        self._stale.discard(name)

    def step(self, t: float, dt: float) -> None:
        self._check_dt(dt)
        if dt > self.stable_dt() * (1.0 + 1e-12):
            raise ValueError("Acoustic RK4 time step exceeds the coupled stability certificate")
        backend = self.backend
        ns, np_ = self._ns, self._np
        du_d = self._z_deriv[:ns]
        dv_d = self._z_deriv[ns : 2 * ns]
        dp_d = self._z_deriv[2 * ns : 2 * ns + np_]
        dpdot_d = self._z_deriv[2 * ns + np_ :]
        scr_p = self._z_scratch[2 * ns : 2 * ns + np_] if self._z_scratch is not None else None
        with backend.context():
            stage = self._z
            for index, (fraction, weight) in enumerate(_RK4_STAGES):
                if ns:
                    du_d[...] = stage[ns : 2 * ns]
                if np_:
                    dp_d[...] = stage[2 * ns + np_ :]
                if index == 0 and _same_time(self._acceleration_time, t, dt):
                    if ns:
                        dv_d[...] = self._array_a
                    if np_:
                        dpdot_d[...] = self._array_pddot
                else:
                    self._array_acceleration(stage, t + fraction * dt, dv_d, dpdot_d)
                stage_p = stage[2 * ns : 2 * ns + np_]
                if index == 0:
                    self._z_total[...] = self._z_deriv
                    if np_:
                        self._array_integral_total[...] = stage_p
                elif weight == 1.0:
                    backend.add_inplace(self._z_total, self._z_deriv)
                    if np_:
                        backend.add_inplace(self._array_integral_total, stage_p)
                else:
                    backend.add_scaled(self._z_total, weight, self._z_deriv, self._z_scratch)
                    if np_:
                        backend.add_scaled(self._array_integral_total, weight, stage_p, scr_p)
                if index < 3:
                    h = (0.5 if index < 2 else 1.0) * dt
                    backend.axpy(self._z_stage, self._z, h, self._z_deriv)
                    stage = self._z_stage
            backend.add_scaled(self._z, dt / 6.0, self._z_total, self._z_scratch)
            if np_:
                backend.add_scaled(
                    self._array_integral, dt / 6.0, self._array_integral_total, scr_p
                )
            self._acceleration_time = None
            self._array_acceleration(self._z, t + dt, self._array_a, self._array_pddot)
            self._acceleration_time = t + dt
        self._stale = set(_MIRRORS)

    def destroy(self) -> None:
        """Release state and device references without flushing shared CUDA pools."""
        super().destroy()
        self._stale.clear()
        for name in (
            "_solid_op",
            "_pressure_op",
            "_coupling_t",
            "_z",
            "_z_stage",
            "_z_total",
            "_z_deriv",
            "_z_scratch",
            "_array_state",
            "_array_integral",
            "_array_integral_total",
            "_array_a",
            "_array_pddot",
            "_device_forcing",
            "_mirror_sources",
        ):
            if hasattr(self, name):
                delattr(self, name)


class CoupledNewmark(_CoupledState):
    """Monolithic Newmark with the acceleration coupling in its effective operator.

    The fluid row is multiplied by -1/a0 to symmetrize the lossless coupling;
    positive diagonal scaling balances the pressure/solid units. GMRES with
    field preconditioning solves this indefinite effective system. The default
    beta=1/4, gamma=1/2 is the second-order average-acceleration method.
    """

    def __init__(
        self,
        ops: AcousticOperators,
        dt: float,
        forcing: Forcing | None = None,
        *,
        initial: Mapping[str, Any] | None = None,
        device: str = "cpu",
        beta: float = 0.25,
        gamma: float = 0.5,
    ) -> None:
        self._check_dt(dt)
        if (
            isinstance(beta, (bool, np.bool_))
            or isinstance(gamma, (bool, np.bool_))
            or not np.isfinite(beta)
            or not np.isfinite(gamma)
            or gamma < 0.5
            or beta < 0.25 * (gamma + 0.5) ** 2 - 1e-12
        ):
            raise ValueError(
                "Newmark requires finite gamma >= 0.5 and beta >= 0.25 * (gamma + 0.5)^2 "
                f"(got beta={beta!r}, gamma={gamma!r})"
            )
        super().__init__(ops, forcing, initial, device)
        try:
            self.dt, self.beta, self.gamma = float(dt), float(beta), float(gamma)
            self._a0, self._a1 = 1.0 / (beta * dt * dt), gamma / (beta * dt)
            self._up, self._vp = self._duplicate(self.u), self._duplicate(self.v)
            self._pp, self._pvp = self._duplicate(self.p), self._duplicate(self.pdot)
            self._old_pressure = self._duplicate(self.p)
            self._solid_damping_input = self._duplicate(self.u)
            self._pressure_damping_input = self._duplicate(self.p)
            self._initial_acceleration()
            self._setup_operator()
        except BaseException:
            self.destroy()
            raise

    def _initial_acceleration(self) -> None:
        self._residuals(self.u, self.v, self.p, self.pdot, 0.0)
        if self._ns and self._rs.norm() > 0.0:
            mass_solver = _ScaledMassSolver(self.ops.Ms)
            try:
                _solve_checked(mass_solver, self._rs, self.a)
            finally:
                mass_solver.destroy()
            if self._np:
                self.ops.C.multTranspose(self.a, self._wp)
                self._rp.axpy(1.0, self._wp)
        else:
            self.a.set(0.0)
        if self._np and self._rp.norm() > 0.0:
            mass_solver = _ScaledMassSolver(self.ops.Mp)
            try:
                _solve_checked(mass_solver, self._rp, self.pddot)
            finally:
                mass_solver.destroy()
        else:
            self.pddot.set(0.0)

    def _setup_operator(self) -> None:
        effective: list[Any] = []
        self._scales: list[Any] = []
        temp_mats: list[Any] = []
        try:
            for mass, stiffness, damping, size in (
                (self.ops.Ms, self.ops.Ks, self.ops.Ds, self._ns),
                (self.ops.Mp, self.ops.Kp, self.ops.Dp, self._np),
            ):
                if not size:
                    effective.append(None)
                    self._scales.append(None)
                    continue
                operator = stiffness.copy()
                temp_mats.append(operator)
                operator.axpy(
                    self._a0, mass, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN
                )
                if damping is not None:
                    operator.axpy(
                        self._a1, damping, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN
                    )
                scale = _inverse_sqrt_diagonal(operator)
                self._objects.append(scale)
                effective.append(operator)
                self._scales.append(scale)

            # In a coupled system balance the symmetric indefinite block. For a
            # single field retain its SPD effective operator and ordinary scaling.
            if self._ns and self._np:
                As, Ap = effective
                ss, sp = self._scales
                sp.scale(np.sqrt(self._a0))
                As.diagonalScale(ss, ss)
                Ap.scale(-1.0 / self._a0)
                Ap.diagonalScale(sp, sp)
                coupling = self.ops.C.copy()
                temp_mats.append(coupling)
                coupling.diagonalScale(ss, sp)
                # Build the lower transpose directly into a fresh Mat without
                # cloning coupling first.
                transpose = coupling.transpose(out=PETSc.Mat())
                temp_mats.append(transpose)
                nest_A = PETSc.Mat().createNest(
                    [[As, coupling], [transpose, Ap]], comm=self.ops.Ms.comm
                )
                temp_mats.append(nest_A)
                nest_A.assemble()
                self._neg_inv_a0_scale_p = self._duplicate(sp)
                sp.copy(self._neg_inv_a0_scale_p)
                self._neg_inv_a0_scale_p.scale(-1.0 / self._a0)
                ndofs = nest_A.getSize()[0]
                parallel = nest_A.comm.getSize() > 1
                mumps = bool(PETSc.Sys.hasExternalPackage("mumps"))
                self._solver = None
                if not parallel or (mumps and ndofs < ITERATIVE_DOF_THRESHOLD):
                    # PETSc's convert() defaults to an in-place operation; pass out=
                    # so the Nest operator stays intact if factorisation falls back.
                    monolithic = nest_A.convert(PETSc.Mat.Type.AIJ, out=PETSc.Mat())
                    try:
                        self._solver = _direct_solver(monolithic, indefinite=True)
                    except BaseException:
                        monolithic.destroy()
                        raise
                    if self._solver is not None:
                        # Direct monolithic LU only needs the factored AIJ matrix;
                        # release the Nest operator and its four block matrices now.
                        while temp_mats:
                            temp_mats.pop().destroy()
                        self._A = monolithic
                        self._solution = self._rhs = None
                        self._solution_fields = self._rhs_fields = None
                        self._objects.extend((monolithic, self._solver))
                        self._flat_solution, self._flat_rhs = monolithic.createVecs()
                        self._objects.extend((self._flat_solution, self._flat_rhs))
                        self._split = self.u.getLocalSize()
                        factor_pkg = self._solver.getPC().getFactorSolverType()
                        pkg = f"{str(factor_pkg).upper()} " if factor_pkg else ""
                        self.linear_solver_description = f"{pkg}LU (coupled direct, {ndofs} DOFs)"
                    else:
                        monolithic.destroy()
                if self._solver is None:
                    self._objects.extend(temp_mats)
                    temp_mats.clear()
                    self._A = nest_A
                    self._solution_fields = [self._duplicate(self.u), self._duplicate(self.p)]
                    self._rhs_fields = [self._duplicate(self.u), self._duplicate(self.p)]
                    self._solution = PETSc.Vec().createNest(
                        self._solution_fields, comm=self._A.comm
                    )
                    self._rhs = PETSc.Vec().createNest(self._rhs_fields, comm=self._A.comm)
                    self._objects.extend((self._solution, self._rhs))
                    self._flat_solution = self._flat_rhs = None
                    self._setup_fieldsplit_solver(As, Ap, ndofs)
            else:
                index = 0 if self._ns else 1
                self._A = effective[index]
                self._objects.extend(temp_mats)
                temp_mats.clear()
                scale = self._scales[index]
                self._A.diagonalScale(scale, scale)
                self._solution = self._duplicate(self.u if self._ns else self.p)
                self._rhs = self._duplicate(self._solution)
                self._solver = _linear_solver(self._A)
                self._objects.append(self._solver)
                ndofs = self._A.getSize()[0]
                if self._solver.getType() == PETSc.KSP.Type.PREONLY:
                    factor_pkg = self._solver.getPC().getFactorSolverType()
                    pkg = (
                        f"{str(factor_pkg).upper()} "
                        if factor_pkg and self._A.comm.getSize() > 1
                        else ""
                    )
                    mode = "parallel direct" if self._A.comm.getSize() > 1 else "serial direct"
                    self.linear_solver_description = f"{pkg}LU ({mode}, {ndofs} DOFs)"
                else:
                    self.linear_solver_description = f"CG + BJacobi/ICC (parallel, {ndofs} DOFs)"
        except BaseException:
            while temp_mats:
                temp_mats.pop().destroy()
            raise

    def _setup_fieldsplit_solver(self, As: Any, Ap: Any, ndofs: int) -> None:
        """Configure GMRES + additive FieldSplit without redundant ILU setup."""
        parallel = self._A.comm.getSize() > 1
        use_gamg = parallel and ndofs >= ITERATIVE_DOF_THRESHOLD
        p_mat: Any = self._A
        neg_ap: Any = None
        if use_gamg:
            # Build an SPD block-diagonal preconditioner blkdiag(As, -Ap) so
            # GAMG operates on positive-definite sub-blocks.
            neg_ap = Ap.copy()
            neg_ap.scale(-1.0)
            p_mat = PETSc.Mat().createNest([[As, None], [None, neg_ap]], comm=self._A.comm)
            p_mat.assemble()
        sub_pc_name = "lu" if not parallel else ("gamg" if use_gamg else "bjacobi")
        sub_label = "LU" if not parallel else ("GAMG" if use_gamg else "BJacobi")

        def _build(precond_mat: Any, pc_name: str) -> Any:
            ksp = PETSc.KSP().create(self._A.comm)
            prefix = f"wavesim_fs_{id(ksp)}_"
            opts = PETSc.Options(prefix)
            keys = (
                "fieldsplit_0_ksp_type",
                "fieldsplit_0_pc_type",
                "fieldsplit_1_ksp_type",
                "fieldsplit_1_pc_type",
            )
            try:
                ksp.setOperators(self._A, precond_mat)
                ksp.setType(PETSc.KSP.Type.GMRES)
                ksp.setGMRESRestart(100)
                # Displacement errors are divided by dt**2 to recover acceleration.
                # A loose effective-solve tolerance therefore accumulates visible
                # MPI error even when the position residual appears converged.
                # 1e-12 stays far below discretisation error without asking
                # GMRES for machine precision, where it can stagnate.
                ksp.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
                ksp.setTolerances(rtol=1e-12, atol=0.0, max_it=2000)
                pc = ksp.getPC()
                pc.setType(PETSc.PC.Type.FIELDSPLIT)
                pc.setFieldSplitType(PETSc.PC.CompositeType.ADDITIVE)
                ksp.setOptionsPrefix(prefix)
                opts["fieldsplit_0_ksp_type"] = "preonly"
                opts["fieldsplit_0_pc_type"] = pc_name
                opts["fieldsplit_1_ksp_type"] = "preonly"
                opts["fieldsplit_1_pc_type"] = pc_name
                ksp.setFromOptions()
                # Set up the FieldSplit preconditioner now (so setup timing
                # captures sub-block factorizations) without calling ksp.setUp()
                # prematurely on a MatNest before VecNest RHS/solution are bound.
                pc.setUp()
            except BaseException:
                ksp.destroy()
                raise
            finally:
                for key in keys:
                    if key in opts:
                        del opts[key]
            return ksp

        try:
            self._solver = _build(p_mat, sub_pc_name)
        except PETSc.Error:
            if not use_gamg:
                raise
            p_mat.destroy()
            neg_ap.destroy()
            p_mat = self._A
            neg_ap = None
            sub_label = "BJacobi"
            self._solver = _build(self._A, "bjacobi")
        if neg_ap is not None:
            self._objects.extend((neg_ap, p_mat))
        self._objects.append(self._solver)
        self.linear_solver_description = (
            f"GMRES + FieldSplit/{sub_label} (coupled iterative, {ndofs} DOFs)"
        )

    def step(self, t: float, dt: float) -> None:
        self._check_dt(dt)
        if not np.isclose(dt, self.dt, rtol=1e-12, atol=0.0):
            raise ValueError("CoupledNewmark has a fixed time step; rebuild it to change dt")
        self.p.copy(self._old_pressure)
        for position, velocity, acceleration, predictor, velocity_predictor in (
            (self.u, self.v, self.a, self._up, self._vp),
            (self.p, self.pdot, self.pddot, self._pp, self._pvp),
        ):
            position.copy(predictor)
            predictor.axpy(dt, velocity)
            predictor.axpy(dt * dt * (0.5 - self.beta), acceleration)
            velocity.copy(velocity_predictor)
            velocity_predictor.axpy(dt * (1.0 - self.gamma), acceleration)
        self._forces(t + dt)
        self._fs.copy(self._rs)
        self._fp.copy(self._rp)
        for (
            mass,
            damping,
            has_damping,
            predictor,
            velocity_predictor,
            residual,
            work,
            damping_input,
            size,
        ) in (
            (
                self.ops.Ms,
                self.ops.Ds,
                self._has_ds,
                self._up,
                self._vp,
                self._rs,
                self._ws,
                self._solid_damping_input,
                self._ns,
            ),
            (
                self.ops.Mp,
                self.ops.Dp,
                self._has_dp,
                self._pp,
                self._pvp,
                self._rp,
                self._wp,
                self._pressure_damping_input,
                self._np,
            ),
        ):
            if size:
                mass.mult(predictor, work)
                residual.axpy(self._a0, work)
                if has_damping:
                    damping_input.waxpy(-1.0 / self._a1, velocity_predictor, predictor)
                    damping.mult(damping_input, work)
                    residual.axpy(self._a1, work)
        if self._ns and self._np:
            self.ops.C.multTranspose(self._up, self._wp)
            self._rp.axpy(-self._a0, self._wp)
            if self._flat_rhs is not None:
                split = self._split
                self._flat_rhs.array[:split] = self._rs.array_r * self._scales[0].array_r
                self._flat_rhs.array[split:] = self._rp.array_r * self._neg_inv_a0_scale_p.array_r
                _solve_checked(self._solver, self._flat_rhs, self._flat_solution)
                solution = self._flat_solution.array_r
                self.u.array[:] = solution[:split] * self._scales[0].array_r
                self.p.array[:] = solution[split:] * self._scales[1].array_r
            else:
                self._rhs_fields[0].pointwiseMult(self._rs, self._scales[0])
                self._rhs_fields[1].pointwiseMult(self._rp, self._neg_inv_a0_scale_p)
                _solve_checked(self._solver, self._rhs, self._solution)
                self.u.pointwiseMult(self._solution_fields[0], self._scales[0])
                self.p.pointwiseMult(self._solution_fields[1], self._scales[1])
        else:
            index = 0 if self._ns else 1
            residual, state = (self._rs, self.u) if self._ns else (self._rp, self.p)
            self._rhs.pointwiseMult(residual, self._scales[index])
            _solve_checked(self._solver, self._rhs, self._solution)
            state.pointwiseMult(self._solution, self._scales[index])
        for position, velocity, acceleration, predictor, velocity_predictor in (
            (self.u, self.v, self.a, self._up, self._vp),
            (self.p, self.pdot, self.pddot, self._pp, self._pvp),
        ):
            acceleration.waxpy(-1.0, predictor, position)
            acceleration.scale(self._a0)
            velocity.waxpy(self.gamma * dt, acceleration, velocity_predictor)
        self.pressure_integral.axpy(0.5 * dt, self._old_pressure)
        self.pressure_integral.axpy(0.5 * dt, self.p)
