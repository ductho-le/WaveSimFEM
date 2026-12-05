"""Testable numerical utilities for WaveSimFEM.

The explicit solver uses classical RK4 on displacement and velocity. The
stability estimate assumes symmetric positive (semi)definite FE operators.

Explicit stability
------------------
For ``M_L ü + C u̇ + K u = f`` with diagonal positive ``M_L`` and symmetric
positive semidefinite ``K`` and ``C``, every eigenpair of the first-order system
satisfies ``λ² m + λ c + k = 0`` with Rayleigh quotients ``m > 0`` and
``c, k ≥ 0``. Complex roots have ``|λ|² = k/m ≤ ρ(M_L⁻¹K)``; real roots have
``|λ| ≤ c/m ≤ ρ(M_L⁻¹C)``; and always ``Re λ ≤ 0``. All eigenvalues therefore
lie in the closed left half-disk of radius ``Ω = max(√B_K, B_C)``, where
``B_K`` and ``B_C`` are Gershgorin bounds (:func:`operator_bound`). RK4 is
stable for ``Δt Ω ≤ R``, with ``R`` the radius of the largest left half-disk in
the RK4 stability region (:data:`RK4_STABILITY_RADIUS`).

Heavy dependencies (DOLFINx, mpi4py) are imported lazily so that configuration
handling and post-processing do not initialize MPI or the FEM stack.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np

if TYPE_CHECKING:
    from dolfinx.mesh import Mesh

ArrayT = TypeVar("ArrayT")

#: Radius of the largest closed half-disk ``{|z| ≤ R, Re z ≤ 0}`` inside the
#: classical RK4 stability region ``|1 + z + z²/2 + z³/6 + z⁴/24| ≤ 1``. The
#: exact value is 2.6156… (binding boundary point at ``arg z ≈ 122.5°``, see
#: :func:`rk4_half_disk_radius`); it is rounded down for a safety margin.
RK4_STABILITY_RADIUS = 2.6

#: Global DOF count from which implicit solvers stop factorising in parallel
#: (direct fill would dominate memory) and switch to preconditioned Krylov.
ITERATIVE_DOF_THRESHOLD = 500_000


def rk4_amplification(z: complex | np.ndarray) -> complex | np.ndarray:
    """RK4 amplification factor ``R(z) = 1 + z + z²/2 + z³/6 + z⁴/24``."""
    return 1.0 + z + z**2 / 2.0 + z**3 / 6.0 + z**4 / 24.0


def rk4_half_disk_radius(n_angles: int = 721, tol: float = 1e-12) -> float:
    """Numerically compute the largest left half-disk inside the RK4 stability region.

    For each ray ``z = r e^{iθ}`` with ``θ ∈ [π/2, π]`` the first exit radius is
    bracketed on a fine grid and refined by bisection; the result is the minimum
    over all rays. Used to verify :data:`RK4_STABILITY_RADIUS`.
    """
    radii = np.linspace(0.0, 3.5, 3501)
    best = np.inf
    for theta in np.linspace(np.pi / 2, np.pi, n_angles):
        ray = np.exp(1j * theta)
        unstable = np.abs(rk4_amplification(radii * ray)) > 1.0 + tol
        unstable[0] = False
        first = int(np.argmax(unstable))
        if not unstable[first]:
            continue
        lo, hi = radii[first - 1], radii[first]
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if abs(rk4_amplification(mid * ray)) > 1.0 + tol:
                hi = mid
            else:
                lo = mid
        best = min(best, lo)
    return float(best)


def rk4_step(
    u: ArrayT,
    v: ArrayT,
    t: float,
    dt: float,
    acceleration: Callable[[ArrayT, ArrayT, float], ArrayT],
) -> tuple[ArrayT, ArrayT]:
    """Advance ``ü = a(u, u̇, t)`` by one classical RK4 step.

    This functional reference implementation is the oracle for the distributed
    :class:`PetscRK4` integrator and for the array-backend engine in
    :mod:`wavesimfem.solvers_gpu`.
    """
    k1u = v
    k1v = acceleration(u, v, t)
    k2u = v + dt * k1v / 2
    k2v = acceleration(u + dt * k1u / 2, k2u, t + dt / 2)
    k3u = v + dt * k2v / 2
    k3v = acceleration(u + dt * k2u / 2, k3u, t + dt / 2)
    k4u = v + dt * k3v
    k4v = acceleration(u + dt * k3u, k4u, t + dt)
    return (
        u + dt * (k1u + 2 * k2u + 2 * k3u + k4u) / 6,
        v + dt * (k1v + 2 * k2v + 2 * k3v + k4v) / 6,
    )


class PetscRK4:
    """Allocation-free classical RK4 for ``M_L ü + C u̇ + K u = s(t) f`` on PETSc vectors.

    Algebraically identical to :func:`rk4_step` (the functional oracle), but all
    stage vectors are preallocated and updated with fused PETSc kernels, so a
    step costs eight SpMVs and a handful of BLAS-1 operations with no temporaries.

    Parameters
    ----------
    stiffness, damping
        Assembled PETSc matrices ``K`` and ``C`` (same parallel layout).
    inv_mass
        Owned entries of the inverse lumped mass ``M_L⁻¹``.
    load
        Owned entries of the spatial load vector ``f``.
    source
        Scalar time function ``s(t)``.
    """

    def __init__(
        self,
        stiffness: Any,
        damping: Any,
        inv_mass: np.ndarray,
        load: np.ndarray,
        source: Callable[[float], float],
    ) -> None:
        from petsc4py import PETSc

        self.K, self.C, self.source = stiffness, damping, source
        self._has_damping = bool(damping.getInfo(PETSc.Mat.InfoType.GLOBAL_SUM)["nz_used"] > 0)
        self._vectors: list[Any] = []
        try:
            self._neg_inv_mass = stiffness.createVecLeft()
            self._vectors.append(self._neg_inv_mass)
            self._neg_inv_mass.array[:] = -inv_mass
            scaled_load = inv_mass * load
            self._has_load = bool(np.any(scaled_load != 0.0))
            self._scaled_load = stiffness.createVecLeft()
            self._vectors.append(self._scaled_load)
            self._scaled_load.array[:] = scaled_load
            for name in ("u", "v", "_ut", "_vt", "_du", "_dv", "_a"):
                vec = stiffness.createVecLeft()
                self._vectors.append(vec)
                vec.set(0.0)
                setattr(self, name, vec)
        except Exception:
            self.destroy()
            raise

    def _acceleration(self, u: Any, v: Any, scale: float) -> Any:
        a = self._a
        self.K.mult(u, a)
        if self._has_damping:
            self.C.multAdd(v, a, a)  # a = K u + C v
        a.pointwiseMult(a, self._neg_inv_mass)
        if scale != 0.0 and self._has_load:
            a.axpy(scale, self._scaled_load)
        return a

    def step(self, t: float, dt: float) -> None:
        """Advance the state ``(u, v)`` from ``t`` to ``t + dt`` in place."""
        u, v, ut, vt, du, dv = self.u, self.v, self._ut, self._vt, self._du, self._dv
        h2 = 0.5 * dt
        s0 = float(self.source(t))
        s_mid = float(self.source(t + h2))
        s1 = float(self.source(t + dt))
        a = self._acceleration(u, v, s0)
        v.copy(du)
        a.copy(dv)
        ut.waxpy(h2, v, u)
        vt.waxpy(h2, a, v)  # k2u
        a = self._acceleration(ut, vt, s_mid)
        du.axpy(2.0, vt)
        dv.axpy(2.0, a)
        ut.waxpy(h2, vt, u)  # uses k2u before vt becomes k3u
        vt.waxpy(h2, a, v)
        a = self._acceleration(ut, vt, s_mid)
        du.axpy(2.0, vt)
        dv.axpy(2.0, a)
        ut.waxpy(dt, vt, u)
        vt.waxpy(dt, a, v)
        a = self._acceleration(ut, vt, s1)
        du.axpy(1.0, vt)
        dv.axpy(1.0, a)
        u.axpy(dt / 6.0, du)
        v.axpy(dt / 6.0, dv)

    def destroy(self) -> None:
        """Release the PETSc work vectors."""
        while self._vectors:
            self._vectors.pop().destroy()

    def __enter__(self) -> PetscRK4:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy()


def sample_stride(
    dt: float,
    n_steps: int,
    sample_rate: float,
    *,
    f_max: float | None = None,
    min_samples: int = 1,
) -> int:
    """Steps between recorded sensor samples for a target ``sample_rate`` [Hz].

    The stride is reduced when needed so that the Nyquist frequency stays above
    ``1.25 f_max`` and at least ``min_samples`` samples (including ``t = 0``) are
    recorded. The returned stride is always ≥ 1.
    """
    if not (np.isfinite(dt) and dt > 0 and np.isfinite(sample_rate) and sample_rate > 0):
        raise ValueError("dt and sample_rate must be finite and positive")
    stride = max(1, int(np.floor(1.0 / (sample_rate * dt) * (1.0 + 1e-9))))
    if f_max is not None and f_max > 0:
        stride = min(stride, max(1, int(np.floor(1.0 / (2.5 * f_max * dt)))))
    if min_samples > 1:
        stride = min(stride, max(1, n_steps // (min_samples - 1)))
    return stride


def csr_row_abs_sums(indptr: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Vectorized absolute row sums of a CSR matrix (empty rows give 0)."""
    indptr = np.asarray(indptr)
    n_rows = len(indptr) - 1
    if n_rows <= 0:
        return np.empty(0, dtype=np.float64)
    sums = np.zeros(n_rows, dtype=np.float64)
    nonempty = indptr[:-1] < indptr[1:]
    if np.any(nonempty):
        sums[nonempty] = np.add.reduceat(np.abs(values), indptr[:-1][nonempty])
    return sums


def operator_bound(matrix: Any, mass: np.ndarray) -> float:
    """Upper spectral bound from absolute row sums of ``M_L⁻¹ A`` (Gershgorin).

    Includes the assembled spatial damping, including overlapping sponges.
    Unlike a fixed number of power iterations, this cannot underestimate the
    spectral radius for real matrices (up to floating-point roundoff).
    """
    from mpi4py import MPI

    indptr, _, values = matrix.getValuesCSR()
    sums = csr_row_abs_sums(indptr, values)
    local = float(np.max(sums / mass, initial=0.0))
    return float(matrix.comm.tompi4py().allreduce(local, op=MPI.MAX))


def time_grid(duration: float, requested_dt: float) -> tuple[float, int]:
    """Fit an integer number of steps to the exact requested duration."""
    if (
        isinstance(duration, (bool, np.bool_))
        or isinstance(requested_dt, (bool, np.bool_))
        or not (
            np.isfinite(duration)
            and duration > 0
            and np.isfinite(requested_dt)
            and requested_dt > 0
        )
    ):
        raise ValueError("duration and time step must be finite and positive")
    ratio = float(duration) / float(requested_dt)
    nearest = round(ratio)
    if (
        nearest >= 1
        and abs(ratio - nearest) <= 1e-12 * max(1.0, ratio)
        and float(duration) / nearest <= float(requested_dt)
    ):
        steps = int(nearest)
    else:
        steps = max(1, int(np.ceil(ratio)))
    return float(duration) / steps, steps


def point_evaluation_matrix(function: Any, points: np.ndarray, cells: np.ndarray) -> Any:
    """Sparse ``W`` with ``W @ f.x.array == f.eval(points, cells).ravel()``.

    Columns span the rank-local DOF array (owned and ghost entries), so, as with
    ``Function.eval``, ghosts must be current (``scatter_forward``). Built from
    nodal basis values in node-disjoint cell colours: ``colours × cell nodes ×
    block size`` evaluations once, instead of a pull-back per point and sample.

    Rank-local and communication-free: ``function``'s array is used as scratch
    and restored on return, because allocating a new ``Function`` is collective
    and only sensor-owning ranks build this operator.
    """
    import scipy.sparse as sp

    space = function.function_space
    dofmap = space.dofmap
    bs = dofmap.index_map_bs
    n_cols = (dofmap.index_map.size_local + dofmap.index_map.num_ghosts) * bs
    array = function.x.array
    value_size = int(np.prod(function.ufl_shape)) if function.ufl_shape else 1
    points = np.asarray(points, dtype=space.mesh.geometry.x.dtype).reshape(-1, 3)
    cells = np.asarray(cells, dtype=np.int32)
    if len(points) != len(cells) or np.any(cells < 0):
        raise ValueError("All sensor points must have a valid local cell")
    if not len(points):
        return sp.csr_matrix((0, n_cols), dtype=array.dtype)
    nodes = np.asarray(dofmap.list)[cells]  # (points, cell nodes)
    # Greedy colouring: cells sharing a colour share no nodes, so setting node
    # j of every cell in a colour isolates one basis function per point.
    colour_nodes: list[set[int]] = []
    colour_of: dict[int, int] = {}
    for cell, cell_nodes in zip(cells.tolist(), nodes, strict=True):
        if cell in colour_of:
            continue
        node_set = set(cell_nodes.tolist())
        for k, used in enumerate(colour_nodes):
            if used.isdisjoint(node_set):
                used.update(node_set)
                colour_of[cell] = k
                break
        else:
            colour_nodes.append(node_set)
            colour_of[cell] = len(colour_nodes) - 1
    point_colour = np.array([colour_of[c] for c in cells.tolist()])
    rows, cols, data = [], [], []
    saved = array.copy()
    try:
        array[:] = 0.0
        for k in range(len(colour_nodes)):
            sel = np.flatnonzero(point_colour == k)
            for j in range(nodes.shape[1]):
                for comp in range(bs):
                    dofs = nodes[sel, j] * bs + comp
                    array[dofs] = 1.0
                    values = function.eval(points[sel], cells[sel]).reshape(len(sel), value_size)
                    array[dofs] = 0.0
                    for out in range(value_size):
                        weights = values[:, out]
                        keep = weights != 0.0
                        rows.append(sel[keep] * value_size + out)
                        cols.append(dofs[keep])
                        data.append(weights[keep])
    finally:
        array[:] = saved
    return sp.csr_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(points) * value_size, n_cols),
    )


class PointSensors:
    """Evaluate exact FE point values with exactly one owning rank per point."""

    def __init__(self, domain: Mesh, points: Sequence[Sequence[float]] | np.ndarray) -> None:
        from dolfinx import geometry
        from mpi4py import MPI

        self.comm = domain.comm
        points_arr = np.asarray(points, dtype=domain.geometry.x.dtype).reshape(-1, 3)
        if len(points_arr) == 0:
            self.indices = np.empty(0, dtype=np.intp)
            self.points = points_arr
            self.cells = np.empty(0, dtype=np.int32)
            self.count = 0
            return
        cells = np.arange(domain.topology.index_map(domain.topology.dim).size_local, dtype=np.int32)
        coords = domain.geometry.x
        scale = max(
            float(np.ptp(coords)) if len(coords) else 0.0,
            float(np.max(np.abs(points_arr))) if len(points_arr) else 0.0,
        )
        padding = max(1e-12, 1e-9 * scale)
        tree = geometry.bb_tree(domain, domain.topology.dim, entities=cells, padding=padding)
        candidates = geometry.compute_collisions_points(tree, points_arr)
        collisions = geometry.compute_colliding_cells(domain, candidates, points_arr)
        local_cells = np.array(
            [
                collisions.links(i)[0] if len(collisions.links(i)) else -1
                for i in range(len(points_arr))
            ],
            dtype=np.int32,
        )
        owners = np.where(local_cells >= 0, self.comm.rank, self.comm.size)
        self.comm.Allreduce(MPI.IN_PLACE, owners, op=MPI.MIN)
        if np.any(owners == self.comm.size):
            raise ValueError(
                "Sensor points outside the mesh: "
                f"{np.flatnonzero(owners == self.comm.size).tolist()}"
            )
        self.indices = np.flatnonzero(owners == self.comm.rank)
        self.points = points_arr[self.indices]
        self.cells = local_cells[self.indices]
        self.count = len(points_arr)

    def sample(self, field: Any) -> np.ndarray:
        """Return ``(n_owned, value_size)`` field values at the owned points.

        Uses a point-evaluation matrix cached per function space; ghost values
        must be current, exactly as for ``Function.eval``.
        """
        size = int(np.prod(field.ufl_shape)) if field.ufl_shape else 1
        if not len(self.indices):
            return np.empty((0, size))
        # Subclasses may bypass __init__, so create the cache lazily. Keep the
        # space alive with its operator so an id() is never reused while cached.
        cache = self.__dict__.setdefault("_evaluators", {})
        space = field.function_space
        if space.component():
            # Sub-function views address the parent's DOF array; use eval.
            return field.eval(self.points, self.cells).reshape(-1, size)
        entry = cache.get(id(space))
        if entry is None:
            entry = cache[id(space)] = (
                space,
                point_evaluation_matrix(field, self.points, self.cells),
            )
        return (entry[1] @ field.x.array).reshape(-1, size)

    def gather(
        self, local: np.ndarray, *, out: np.ndarray | None = None, chunk_bytes: int = 8 * 1024**2
    ) -> np.ndarray | None:
        """Assemble histories on rank 0 using bounded ``Gatherv`` chunks.

        ``out`` may be a disk-backed array on rank 0. Transfer buffers contain
        at most ``chunk_bytes`` each, or one complete sample row if larger.
        Returns ``None`` on other ranks. All ranks must supply the same number
        of times, dtype and chunk budget.
        """
        from mpi4py.util.dtlib import from_numpy_dtype

        local = np.asarray(local)
        error = None
        if local.ndim != 2 or local.shape[1] != len(self.indices):
            error = "History columns must match the locally owned sensors"
        elif not isinstance(chunk_bytes, int) or isinstance(chunk_bytes, bool) or chunk_bytes < 1:
            error = "chunk_bytes must be a positive integer"
        # Validate collectively so a bad rank-local argument cannot strand peers
        # in a later Gatherv when this helper is used outside run_simulation.
        metadata = self.comm.allgather((error, local.shape, local.dtype.str, chunk_bytes))
        errors = [entry[0] for entry in metadata if entry[0] is not None]
        if errors:
            raise ValueError(errors[0])
        if any(
            shape[0] != local.shape[0] or dtype != local.dtype.str or budget != chunk_bytes
            for _, shape, dtype, budget in metadata
        ):
            raise ValueError("History times, dtype and chunk budget must agree across ranks")
        n_times = local.shape[0]
        max_mpi_count = int(np.iinfo(np.int32).max)
        if self.count > max_mpi_count:
            raise ValueError(f"Sensor count {self.count} exceeds MPI 32-bit count limit")
        owners = np.asarray(self.comm.gather(len(self.indices), root=0) or [], dtype=np.int64)
        all_indices = self.comm.gather(self.indices, root=0)
        max_rows_mpi = max(1, max_mpi_count // max(1, self.count))
        rows = min(max_rows_mpi, max(1, chunk_bytes // max(1, self.count * local.dtype.itemsize)))
        mpi_dtype = from_numpy_dtype(local.dtype)
        if (
            self.comm.rank == 0
            and out is not None
            and (
                not isinstance(out, np.ndarray)
                or out.shape != (n_times, self.count)
                or out.dtype != local.dtype
                or not out.flags.writeable
            )
        ):
            error = (
                "Gather output must be a writable ndarray with the global history shape and dtype"
            )
        error = self.comm.bcast(error, root=0)
        if error is not None:
            raise ValueError(error)
        if self.comm.size == 1:
            identity = np.array_equal(self.indices, np.arange(self.count))
            if out is None:
                if identity:
                    return local.copy()
                result = np.empty((n_times, self.count), dtype=local.dtype)
                result[:, self.indices] = local
                return result
            if out is local and identity:
                return out
            for first in range(0, n_times, rows):
                last = min(first + rows, n_times)
                if identity:
                    out[first:last] = local[first:last]
                else:
                    out[first:last, self.indices] = local[first:last]
            return out
        if self.comm.rank == 0:
            result = np.empty((n_times, self.count), dtype=local.dtype) if out is None else out
            indices = np.concatenate(all_indices).astype(np.intp)
            recv = np.empty(min(n_times, rows) * self.count, dtype=local.dtype)
        for first in range(0, n_times, rows):
            last = min(first + rows, n_times)
            size = last - first
            send = np.ascontiguousarray(local[first:last].T)
            recv_spec = None
            if self.comm.rank == 0:
                counts = owners * size
                displs = np.concatenate([[0], np.cumsum(counts)[:-1]])
                recv_spec = [recv[: size * self.count], counts, displs, mpi_dtype]
            self.comm.Gatherv([send, mpi_dtype], recv_spec, root=0)
            if self.comm.rank == 0:
                result[first:last, indices] = recv[: size * self.count].reshape(-1, size).T
        return result if self.comm.rank == 0 else None


def validate_tensor(
    values: Sequence[float] | np.ndarray, name: str, positive: bool = True
) -> np.ndarray:
    """Return the symmetric 3×3 Voigt matrix after checking definiteness."""
    values_arr = np.asarray(values, dtype=float)
    if values_arr.shape != (6,) or not np.isfinite(values_arr).all():
        raise ValueError(f"{name} must contain six finite Voigt coefficients")
    a, b, c, d, e, f = values_arr
    matrix = np.array([[a, b, c], [b, d, e], [c, e, f]])
    eig = np.linalg.eigvalsh(matrix)
    if positive:
        if eig[0] <= 0:
            raise ValueError(f"{name} must be positive definite")
    elif eig[-1] <= 0:
        if eig[0] < 0:
            raise ValueError(f"{name} must be positive semidefinite")
    elif eig[0] < -1e-12 * abs(eig[-1]):
        raise ValueError(f"{name} must be positive semidefinite")
    return matrix


def dispersion_spectrum(
    values: np.ndarray,
    times: Sequence[float] | np.ndarray,
    positions: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return positive-frequency, forward-wave power on physical FFT bins.

    Hann tapers reduce leakage. Twofold zero padding interpolates the display,
    but does not improve the physical aperture/record resolution.

    Returns
    -------
    (frequencies [Hz], angular wavenumbers [rad/m], power)
    """
    values_arr = np.asarray(values)
    times_arr, positions_arr = np.asarray(times), np.asarray(positions)
    if (
        values_arr.ndim != 2
        or times_arr.ndim != 1
        or positions_arr.ndim != 1
        or values_arr.shape != (len(times_arr), len(positions_arr))
        or min(values_arr.shape) < 3
    ):
        raise ValueError(
            "Dispersion requires a 2D array with at least three times and three sensors"
        )
    if not np.isfinite(values_arr).all():
        raise ValueError("Dispersion input must be finite")
    for coordinates in (times_arr, positions_arr):
        spacing = np.diff(coordinates)
        if (
            not np.isfinite(coordinates).all()
            or np.any(spacing <= 0)
            or not np.allclose(spacing, spacing[0], rtol=1e-7, atol=0)
        ):
            raise ValueError("FFT coordinates must be finite, increasing and uniform")
    nt, nx = values_arr.shape
    dt = float(times_arr[-1] - times_arr[0]) / (nt - 1)
    dx = float(positions_arr[-1] - positions_arr[0]) / (nx - 1)
    windowed = values_arr * (np.hanning(nt)[:, None] * np.hanning(nx)[None, :])
    if np.isrealobj(windowed):
        # Exploit conjugate symmetry in time: rfft halves the frequency axis and
        # avoids allocating the negative-frequency half or fftshift copies.
        time_fft = np.fft.rfft(windowed, n=2 * nt, axis=0)[:-1]
        del windowed
        transform = np.fft.fft(time_fft, n=2 * nx, axis=1)
        del time_fft
        # Forward (+x) waves correspond to k_fft <= 0: bins [0, 2*nx-1, ..., nx].
        k_cols = np.empty(nx + 1, dtype=np.intp)
        k_cols[0] = 0
        k_cols[1:] = np.arange(2 * nx - 1, nx - 1, -1, dtype=np.intp)
        selected = transform[:, k_cols]
        power = selected.real * selected.real + selected.imag * selected.imag
        freqs = np.arange(nt, dtype=np.float64) / (2.0 * nt * dt)
        wavenums = np.arange(nx + 1, dtype=np.float64) * (np.pi / (nx * dx))
        return freqs, wavenums, power
    transform = np.fft.fftshift(np.fft.fft2(windowed, s=(2 * nt, 2 * nx)))
    frequencies = np.fft.fftshift(np.fft.fftfreq(2 * nt, dt))
    wavenumbers = np.fft.fftshift(np.fft.fftfreq(2 * nx, dx))
    fi = np.flatnonzero(frequencies >= 0)
    ki = np.flatnonzero(wavenumbers <= 0)[::-1]
    power = np.abs(transform[np.ix_(fi, ki)]) ** 2
    return frequencies[fi], -wavenumbers[ki] * 2.0 * np.pi, power
