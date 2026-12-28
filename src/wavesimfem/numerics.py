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
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

import numpy as np
import scipy.sparse as sp

from wavesimfem.errors import ConfigError

ArrayT = TypeVar("ArrayT")

#: Maximum signed 32-bit integer (host guard for ``int32`` kernel/grid indices).
INT32_MAX = (1 << 31) - 1

#: Conservative upper ceiling (1 TiB) for single state/scratch buffer allocations.
DEFAULT_MAX_BUFFER_BYTES = 1 << 40

#: Radius of the largest closed half-disk ``{|z| ≤ R, Re z ≤ 0}`` inside the
#: classical RK4 stability region ``|1 + z + z²/2 + z³/6 + z⁴/24| ≤ 1``. The
#: exact value is 2.6156… (binding boundary point at ``arg z ≈ 122.5°``, see
#: :func:`rk4_half_disk_radius`); it is rounded down for a safety margin.
RK4_STABILITY_RADIUS = 2.6

#: Exact imaginary-axis stability limit of classical RK4 (``|R(iy)| ≤ 1`` for
#: ``|y| ≤ 2√2``), used by the lossless wave propagator in Proposition 2.
RK4_IMAG_RADIUS = 2.0 * math.sqrt(2.0)

#: Default safety margin applied when sizing odd-stage RKL2 damping half-steps.
RKL2_SAFETY_MARGIN = 0.98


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
            if float(np.abs(rk4_amplification(mid * ray))) > 1.0 + tol:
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

    This functional reference implementation is the oracle for the array-backend
    engine in :mod:`wavesimfem.solvers_gpu` and :mod:`wavesimfem.matrix_free`.
    """
    u_a: Any = u
    v_a: Any = v
    k1u: Any = v_a
    k1v: Any = acceleration(u, v, t)
    k2u: Any = v_a + dt * k1v / 2
    k2v: Any = acceleration(u_a + dt * k1u / 2, k2u, t + dt / 2)
    k3u: Any = v_a + dt * k2v / 2
    k3v: Any = acceleration(u_a + dt * k2u / 2, k3u, t + dt / 2)
    k4u: Any = v_a + dt * k3v
    k4v: Any = acceleration(u_a + dt * k3u, k4u, t + dt)
    u_next: ArrayT = u_a + dt * (k1u + 2 * k2u + 2 * k3u + k4u) / 6
    v_next: ArrayT = v_a + dt * (k1v + 2 * k2v + 2 * k3v + k4v) / 6
    return (u_next, v_next)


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


def validate_uniform_axis(
    axis: np.ndarray,
    *,
    min_len: int = 2,
    rtol: float = 1e-7,
    message: str = "Coordinates must be finite, uniform, and strictly increasing",
) -> float:
    """Validate a 1D finite, strictly increasing, uniformly spaced coordinate axis.

    Returns the grid spacing ``axis[1] - axis[0]`` (or ``0.0`` if ``len(axis) < 2``).
    """
    arr = np.asarray(axis, dtype=float)
    if arr.ndim != 1 or len(arr) < min_len or not np.isfinite(arr).all():
        raise ValueError(message)
    if len(arr) < 2:
        return 0.0
    step = np.diff(arr)
    if np.any(step <= 0) or not np.allclose(step, step[0], rtol=rtol, atol=0.0):
        raise ValueError(message)
    return float(step[0])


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

    Accepts any SciPy sparse matrix (or dense 2D array). Includes assembled
    spatial damping, including overlapping sponges, and cannot underestimate the
    spectral radius for real matrices (up to floating-point roundoff).
    """
    if matrix is None:
        return 0.0
    if sp.issparse(matrix):
        csr = matrix.tocsr() if not sp.isspmatrix_csr(matrix) else matrix
        n_rows = int(csr.shape[0])
        mass_arr = np.asarray(mass, dtype=np.float64)
        if mass_arr.shape != (n_rows,) or np.any(~np.isfinite(mass_arr) | (mass_arr <= 0.0)):
            raise ValueError("Lumped mass entries must be finite and strictly positive")
        if n_rows == 0 or csr.nnz == 0:
            return 0.0
        sums = csr_row_abs_sums(csr.indptr, csr.data)
    else:
        arr = np.asarray(matrix, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError("Operator matrix must be two-dimensional")
        n_rows = int(arr.shape[0])
        mass_arr = np.asarray(mass, dtype=np.float64)
        if mass_arr.shape != (n_rows,) or np.any(~np.isfinite(mass_arr) | (mass_arr <= 0.0)):
            raise ValueError("Lumped mass entries must be finite and strictly positive")
        if n_rows == 0 or arr.size == 0:
            return 0.0
        sums = np.sum(np.abs(arr), axis=1)
    return float(np.max(sums / mass_arr, initial=0.0))


STEP_BOUNDS: tuple[str, ...] = ("gershgorin", "certified")
"""Supported explicit step-bound methods.

``gershgorin`` uses mass-scaled absolute row sums. ``certified`` takes the minimum of
element-level Rayleigh-quotient bounds, analytic or row-chunked sparse norm certificates,
and Gershgorin; it never relies on Krylov iterations.
"""

_STEP_BOUND_ALIASES: dict[str, str] = {"lanczos": "certified"}


def normalize_step_bound(value: Any) -> str:
    """Return the canonical step-bound name, accepting the legacy ``lanczos`` alias.

    Releases up to v1.1.3 exposed the certified bound as ``lanczos`` after an earlier
    Krylov implementation; that spelling is still accepted and mapped to ``certified``.
    """
    name = str("gershgorin" if value is None else value).lower().strip().replace("-", "_")
    name = _STEP_BOUND_ALIASES.get(name, name)
    if name not in STEP_BOUNDS:
        raise ValueError(
            f"step_bound must be one of {STEP_BOUNDS} (legacy alias 'lanczos' accepted), got {value!r}"
        )
    return name


def coupled_spectral_radius(k_max: float, d_max: float, g_coupling: float) -> float:
    """Upper bound on nonzero coupled eigenvalues (Proposition 1).

    For ``λ² + λ(d + i s) + k = 0`` with real ``d ∈ [0, d_max]``, ``k ∈ [0, k_max]``,
    and real skew term ``|s| ≤ g_coupling``, ``|d + i s| ≤ sqrt(d_max² + g_coupling²)``
    tightens the linear term relative to ``d_max + g_coupling`` at zero cost.
    When ``g_coupling == 0``, real roots satisfy the sharper ``max(√k_max, d_max)``.
    """
    k_val = max(0.0, float(k_max))
    d_val = max(0.0, float(d_max))
    g_val = max(0.0, float(g_coupling))
    if g_val == 0.0:
        return max(math.sqrt(k_val), d_val)
    gamma = math.hypot(d_val, g_val)
    return 0.5 * (gamma + math.hypot(gamma, 2.0 * math.sqrt(k_val)))


def strang_split_dt_limit(k_max: float, g_coupling: float) -> float:
    """Certified wave-step limit for Proposition 2 ``Strang(RKL2, Wave-RK4, RKL2)``.

    Because the lossless pressure-impulse wave generator ``G_0`` is skew-symmetric,
    its eigenvalues are purely imaginary with magnitude bounded by
    ``Ω_0 = g_Γ/2 + sqrt(g_Γ²/4 + B_K)``, permitting ``Δt ≤ 2√2 / Ω_0``.
    """
    omega0 = coupled_spectral_radius(k_max, 0.0, g_coupling)
    return float(RK4_IMAG_RADIUS / omega0) if omega0 > 0.0 else float("inf")


def rkl2_stage_count(
    dt: float,
    b_d: float,
    *,
    safety: float = RKL2_SAFETY_MARGIN,
) -> int:
    """Odd stage count ``s ≥ 3`` for one RKL2 damping half-step ``Δt/2`` (Proposition 2).

    Returns ``0`` when ``b_d ≤ 0`` (lossless phase skipped). Otherwise chooses the
    smallest odd ``s ≥ 3`` such that ``(s² + s - 2) / 2 ≥ (Δt / 2) * b_d / safety``.
    Enforcing odd ``s`` ensures ``R_s(-x_max) = 2 / (s(s+1)) ≤ 1/6`` rather than
    the undamped ``+1`` spike occurring at even ``s``.
    """
    if isinstance(dt, (bool, np.bool_)) or not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be finite and positive, got {dt!r}")
    if isinstance(b_d, (bool, np.bool_)) or not math.isfinite(b_d) or b_d < 0.0:
        raise ValueError(f"b_d must be finite and nonnegative, got {b_d!r}")
    if (
        isinstance(safety, (bool, np.bool_))
        or not math.isfinite(safety)
        or not (0.0 < safety <= 1.0)
    ):
        raise ValueError(f"safety must be in (0, 1], got {safety!r}")
    if b_d == 0.0:
        return 0
    x_eff = float(dt) * float(b_d) / float(safety)
    s = max(3, math.ceil(0.5 * (-1.0 + math.sqrt(1.0 + 4.0 * (2.0 + x_eff)))))
    if s % 2 == 0:
        s += 1
    return s


def rkl2_coefficients(
    s: int,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Meyer-Balsara-Aslam (2014) RKL2 Legendre recurrence coefficients for ``s ≥ 2`` stages.

    Returns ``(mu_tilde_1, mu, nu, mu_tilde, gamma_tilde)`` where each array has
    length ``s - 1`` corresponding to stages ``j = 2, ..., s``.
    """
    if isinstance(s, (bool, np.bool_)) or not isinstance(s, (int, np.integer)) or int(s) < 2:
        raise ValueError(f"RKL2 stage count s must be an integer >= 2, got {s!r}")
    s_int = int(s)

    def _b(j: int) -> float:
        return (1.0 / 3.0) if j < 2 else float(j * j + j - 2) / float(2 * j * (j + 1))

    w1 = 4.0 / float(s_int * s_int + s_int - 2)
    mu_tilde_1 = _b(1) * w1
    mu = np.empty(s_int - 1, dtype=np.float64)
    nu = np.empty(s_int - 1, dtype=np.float64)
    mu_tilde = np.empty(s_int - 1, dtype=np.float64)
    gamma_tilde = np.empty(s_int - 1, dtype=np.float64)
    for idx, j in enumerate(range(2, s_int + 1)):
        bj = _b(j)
        bj1 = _b(j - 1)
        bj2 = _b(j - 2)
        mu_j = ((2.0 * j - 1.0) / float(j)) * (bj / bj1)
        nu_j = -((j - 1.0) / float(j)) * (bj / bj2)
        mt_j = mu_j * w1
        mu[idx] = mu_j
        nu[idx] = nu_j
        mu_tilde[idx] = mt_j
        gamma_tilde[idx] = -(1.0 - bj1) * mt_j
    return mu_tilde_1, mu, nu, mu_tilde, gamma_tilde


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


def validate_tensor(
    values: Sequence[float] | np.ndarray, name: str, positive: bool = True
) -> np.ndarray:
    """Return the symmetric 3×3 Voigt matrix after checking definiteness."""
    if isinstance(values, np.ndarray):
        if np.issubdtype(values.dtype, np.bool_) or (
            values.dtype == object and any(isinstance(v, (bool, np.bool_)) for v in values.flat)
        ):
            raise ValueError(f"{name} must contain six numeric (non-boolean) Voigt coefficients")
    elif any(isinstance(v, (bool, np.bool_)) for v in values):
        raise ValueError(f"{name} must contain six numeric (non-boolean) Voigt coefficients")
    values_arr = np.asarray(values, dtype=float)
    if values_arr.shape != (6,) or not np.isfinite(values_arr).all():
        raise ValueError(f"{name} must contain six finite Voigt coefficients")
    a, b, c, d, e, f = values_arr
    matrix = np.array([[a, b, c], [b, d, e], [c, e, f]])
    eig = np.linalg.eigvalsh(matrix)
    if positive:
        if eig[-1] <= 0.0 or eig[0] <= 1e-12 * eig[-1]:
            raise ValueError(f"{name} must be positive definite")
    elif eig[-1] <= 0.0:
        if eig[0] < 0.0:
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


def check_grid_index_bounds(
    *,
    nx: int = 1,
    ny: int = 1,
    nz: int = 1,
    degree: int = 1,
    dim: int = 2,
    n_elements: int | None = None,
    n_dofs: int | None = None,
    buffer_bytes: int | None = None,
    grid_dims: Sequence[int] | None = None,
    max_index: int = INT32_MAX,
    max_buffer_bytes: int = DEFAULT_MAX_BUFFER_BYTES,
    context: str = "",
) -> None:
    """Reject grids, element DOF spans, buffers, or launch dims that overflow index bounds.

    Raises :class:`~wavesimfem.errors.ConfigError` before allocating oversized host/device
    buffers or launching kernels whose ``int32`` linear offsets or CUDA grid dimensions
    would wrap around.
    """
    prefix = f"{context}: " if context else ""
    for label, val in (
        ("nx", nx),
        ("ny", ny),
        ("nz", nz),
        ("degree", degree),
        ("dim", dim),
        ("max_index", max_index),
        ("max_buffer_bytes", max_buffer_bytes),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ConfigError(f"{prefix}{label} must be a non-negative integer, got {val!r}")
    if degree < 1 or dim not in (1, 2, 3):
        raise ConfigError(f"{prefix}invalid element order/dimension (degree={degree}, dim={dim})")

    cell_prod = nx * ny * nz
    if cell_prod > max_index:
        raise ConfigError(
            f"{prefix}grid cell count nx*ny*nz={cell_prod} ({nx}*{ny}*{nz}) exceeds "
            f"int32 index limit {max_index}"
        )

    elem_count = cell_prod if n_elements is None else n_elements
    if isinstance(elem_count, bool) or not isinstance(elem_count, int) or elem_count < 0:
        raise ConfigError(f"{prefix}n_elements must be a non-negative integer, got {elem_count!r}")
    if elem_count > max_index:
        raise ConfigError(
            f"{prefix}element count {elem_count} exceeds int32 index limit {max_index}"
        )

    elem_nodes_total = ((degree + 1) ** dim) * elem_count
    if elem_nodes_total > max_index:
        raise ConfigError(
            f"{prefix}per-element node span (p+1)^d * n_elem = "
            f"({degree}+1)^{dim} * {elem_count} = {elem_nodes_total} exceeds "
            f"int32 index limit {max_index}"
        )

    if n_dofs is not None:
        if isinstance(n_dofs, bool) or not isinstance(n_dofs, int) or n_dofs < 0:
            raise ConfigError(f"{prefix}n_dofs must be a non-negative integer, got {n_dofs!r}")
        if n_dofs > max_index:
            raise ConfigError(f"{prefix}total DOFs {n_dofs} exceeds int32 index limit {max_index}")

    if buffer_bytes is not None:
        if isinstance(buffer_bytes, bool) or not isinstance(buffer_bytes, int) or buffer_bytes < 0:
            raise ConfigError(
                f"{prefix}buffer_bytes must be a non-negative integer, got {buffer_bytes!r}"
            )
        if buffer_bytes > max_buffer_bytes:
            raise ConfigError(
                f"{prefix}requested buffer size {buffer_bytes} bytes exceeds "
                f"limit {max_buffer_bytes} bytes"
            )

    if grid_dims is not None:
        for axis, g in enumerate(grid_dims):
            if isinstance(g, bool) or not isinstance(g, int) or g < 0:
                raise ConfigError(
                    f"{prefix}launch grid dim[{axis}] must be a non-negative integer, got {g!r}"
                )
            if g > max_index:
                raise ConfigError(
                    f"{prefix}launch grid dim[{axis}]={g} exceeds int32 limit {max_index}"
                )
