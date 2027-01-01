"""Mesh layout, GLL reference quadrature, element bounds, and time-grid sizing."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from wavesimfem._materials.constitutive import compute_rayleigh_speed
from wavesimfem.constitutive_3d import lame_voigt_3d
from wavesimfem.errors import ConfigError
from wavesimfem.numerics import (
    RK4_STABILITY_RADIUS,
    sample_stride,
    strang_split_dt_limit,
    time_grid,
)
from wavesimfem.sources import source_duration
from wavesimfem.units import fmt_frequency

_MAX_MESH_COUNT = 2**31 - 1


# ---------------------------------------------------------------------------
# Mesh / time layout shared by the solver and the preflight estimator
# ---------------------------------------------------------------------------
@lru_cache(maxsize=256)
def a0_wavenumber(frequency: float, thickness: float, c_L: float, c_T: float) -> float:
    """Fundamental antisymmetric Rayleigh–Lamb root for a free isotropic plate.

    Solve the real, sub-shear branch using half-thickness-scaled variables.
    At very small/large frequency-thickness use its thin-plate/Rayleigh limit,
    avoiding cancellation of the characteristic equation in those limits.
    """
    from scipy.optimize import brentq

    if (
        any(isinstance(v, (bool, np.bool_)) for v in (frequency, thickness, c_L, c_T))
        or not all(np.isfinite(v) and v > 0 for v in (frequency, thickness, c_L, c_T))
        or 3.0 * (float(c_L) / float(c_T)) ** 2 <= 4.0
    ):
        raise ValueError(
            "A0 requires positive finite frequency/thickness and c_L > (2/sqrt(3)) * c_T (-1 < nu < 0.5)"
        )
    half = thickness / 2
    omega = 2 * np.pi * frequency
    s = omega * half / c_T
    ratio = c_T / c_L
    rayleigh = compute_rayleigh_speed(c_T, c_L=c_L)
    if not (np.isfinite(omega) and np.isfinite(s) and omega > 0.0 and rayleigh > 0.0):
        raise ConfigError(
            f"A0 dispersion calculation overflowed for frequency={frequency!r}, thickness={thickness!r}"
        )
    if s > 30:
        k_rayleigh = float(omega / rayleigh)
        if not np.isfinite(k_rayleigh) or k_rayleigh <= 0.0:
            raise ConfigError(f"A0 Rayleigh limit overflowed for frequency={frequency!r}")
        return k_rayleigh
    # omega = B k², B = h*c_T*sqrt((1-c_T²/c_L²)/3)
    bending = thickness * c_T * np.sqrt((1 - ratio**2) / 3)
    thin = float(np.sqrt(omega / bending))
    if s < 1e-5:
        return thin

    def residual(x: float) -> float:
        p = np.sqrt(x * x - (s * ratio) ** 2)
        q = np.sqrt(x * x - s * s)
        return float(np.tanh(q) / np.tanh(p) - (x * x + q * q) ** 2 / (4 * x * x * p * q))

    lower = s * (1 + 1e-9)
    upper = max(2 * thin * half, 2 * s * c_T / rayleigh)
    while residual(upper) <= 0.0:
        upper *= 2.0
    return float(brentq(residual, lower, upper, xtol=1e-13, rtol=1e-12) / half)


def _free_isotropic_plate(summary: Mapping[str, Any]) -> Mapping[str, Any] | None:
    regions = summary["all_regions"]
    if (
        len(regions) == 1
        and not regions[0]["is_halfspace"]
        and regions[0]["material_model"] == "isotropic"
    ):
        region: Mapping[str, Any] = regions[0]
        return region
    return None


def sizing_wavelength(
    cfg: Mapping[str, Any], summary: Mapping[str, Any], frequency: float
) -> float:
    """Shortest sizing wavelength, including A0 for a free isotropic plate.

    ``min_wavelength`` is a user-supplied conservative bound across the entire
    retained band, also used for sensor sampling and dispersion display.
    """
    if isinstance(frequency, (bool, np.bool_)) or not np.isfinite(frequency) or frequency <= 0.0:
        raise ConfigError(f"frequency must be positive and finite, got {frequency!r}")
    wavelength = reference_wave_speed(summary) / float(frequency)
    plate = _free_isotropic_plate(summary)
    if plate is not None:
        k_a0 = a0_wavenumber(float(frequency), plate["thickness"], plate["c_L"], plate["c_T"])
        if not np.isfinite(k_a0) or k_a0 <= 0.0:
            raise ConfigError(f"A0 wavenumber invalid for frequency={frequency!r}")
        wavelength = min(wavelength, 2 * np.pi / k_a0)
    if cfg.get("min_wavelength") is not None:
        wavelength = min(wavelength, float(cfg["min_wavelength"]))
    if not np.isfinite(wavelength) or wavelength <= 0.0:
        raise ConfigError(
            f"Sizing wavelength overflowed or underflowed for frequency={frequency!r}"
        )
    return wavelength


def sizing_group_velocity(cfg: Mapping[str, Any], summary: Mapping[str, Any]) -> float:
    """A0/reference packet-speed estimate over the arrival-sizing band.

    This is not an all-mode lower bound: higher Lamb modes can have arbitrarily
    small group velocities near their cutoffs. ``min_group_velocity`` supplies
    an independent lower bound for the particular modes/frequencies of interest.
    """
    speed = reference_wave_speed(summary)
    plate = _free_isotropic_plate(summary)
    if plate is not None:
        high = float(cfg.get("max_frequency") or 3 * float(cfg["f_center"]))
        low = float(cfg.get("min_frequency") or min(float(cfg["f_center"]) / 5, 0.5 * high))
        for frequency in np.geomspace(low, high, 32):
            delta = frequency * 1e-3
            args = (plate["thickness"], plate["c_L"], plate["c_T"])
            derivative = (
                a0_wavenumber(frequency + delta, *args) - a0_wavenumber(frequency - delta, *args)
            ) / (2 * delta)
            speed = min(speed, 2 * np.pi / derivative)
    if cfg.get("min_group_velocity") is not None:
        speed = min(speed, float(cfg["min_group_velocity"]))
    return speed


def duration_sizing_notes(
    cfg: Mapping[str, Any], summary: Mapping[str, Any]
) -> tuple[str, list[str]]:
    """Describe the arrival-window contract and identify unsupported guarantees.

    A finite recording window cannot capture every packet at a mode cutoff.
    User-provided duration or group velocity expresses the selected recording
    target; an automatic A0 window is only an estimate for that branch.
    """
    if cfg.get("duration") is not None:
        return "user-specified duration", []
    if cfg.get("min_group_velocity") is not None:
        return "user-supplied group-velocity bound with A0/reference estimate", []
    plate = _free_isotropic_plate(summary)
    if plate is not None:
        # First nonzero thickness resonance: a shear half-wave across the full
        # plate thickness (the A1 cutoff); c_L > c_T for a stable isotropic solid.
        cutoff = plate["c_T"] / (2 * plate["thickness"])
        high = float(cfg.get("max_frequency") or 3 * float(cfg["f_center"]))
        warnings = []
        if high >= cutoff:
            warnings.append(
                "Automatic duration estimates A0 arrivals only. The arrival-sizing band "
                f"extends to {fmt_frequency(high)}, reaching higher Lamb modes "
                f"(first cutoff {fmt_frequency(cutoff)}). Their group velocities can "
                "approach zero near cutoffs, so this window may truncate their arrivals. "
                "Set solver.duration or solver.min_group_velocity from the modes and "
                "frequencies you intend to retain; no finite window covers every cutoff."
            )
        return "A0/reference estimate over the arrival-sizing band", warnings
    if summary["structure_mode"] != "halfspace":
        return "bulk/reference estimate", [
            "Automatic duration uses a bulk/reference speed and does not bound guided-mode "
            "arrivals for this structure. Set solver.duration or solver.min_group_velocity "
            "from an independent dispersion calculation for the modes and frequencies "
            "you intend to retain."
        ]
    return "halfspace reference-speed estimate", []


@dataclass(frozen=True)
class MeshLayout:
    """Exact configured mesh counts and their resulting physical cell dimensions.

    ``mesh_frequency`` is the analysis/time-sampling band retained for API
    compatibility; it never determines the mesh counts.
    """

    mesh_frequency: float
    h_x: float
    h_y_per_region: list[float]
    plate_length: float
    nx: int
    ny_per_region: list[int]
    h_min: float
    duration: float
    nz: int = 1
    h_z: float | None = None
    plate_width: float | None = None
    dim: int = 2

    @property
    def ny(self) -> int:
        return sum(self.ny_per_region)

    @property
    def total_elements(self) -> int:
        return self.nx * self.ny * self.nz


def mesh_resolution(cfg: Mapping[str, Any], summary: Mapping[str, Any]) -> tuple[int, list[int]]:
    """Validate explicit element counts without selecting or refining a mesh."""

    def count(value: Any, name: str) -> int:
        if isinstance(value, (bool, np.bool_)):
            raise ConfigError(f"'{name}' must be a positive integer, got {value!r}")
        if isinstance(value, (int, np.integer)):
            iv = int(value)
        elif isinstance(value, (float, np.floating)):
            fv = float(value)
            if not math.isfinite(fv) or not fv.is_integer():
                raise ConfigError(f"'{name}' must be a positive integer, got {value!r}")
            if fv < 1 or fv > _MAX_MESH_COUNT:
                raise ConfigError(
                    f"'{name}' must be an integer in [1, {_MAX_MESH_COUNT}], got {value!r}"
                )
            iv = int(fv)
        else:
            raise ConfigError(f"'{name}' must be a positive integer, got {value!r}")
        if iv < 1 or iv > _MAX_MESH_COUNT:
            raise ConfigError(
                f"'{name}' must be an integer in [1, {_MAX_MESH_COUNT}], got {value!r}"
            )
        return iv

    if cfg.get("nx") is None or cfg.get("ny_per_region") is None:
        raise ValueError(
            "Specify mesh.nx and mesh.ny_per_region explicitly; automatic mesh sizing "
            "is no longer supported."
        )
    nx = count(cfg["nx"], "mesh.nx")
    values = cfg["ny_per_region"]
    if not isinstance(values, list):
        raise ValueError("'mesh.ny_per_region' must be a list of positive integers")
    regions = summary["all_regions"]
    if len(values) != len(regions):
        names = ", ".join(region["name"] for region in regions)
        raise ValueError(
            f"'mesh.ny_per_region' must have {len(regions)} entries in bottom-to-top "
            f"order ({names}); got {len(values)}"
        )
    return nx, [count(value, f"mesh.ny_per_region[{i}]") for i, value in enumerate(values)]


def mesh_vertical_tolerance(cfg: Mapping[str, Any], summary: Mapping[str, Any]) -> float:
    """Geometric tolerance shared by sensor selection and mesh assembly."""
    _, rows = mesh_resolution(cfg, summary)
    return float(
        min(r["thickness"] / n for r, n in zip(summary["all_regions"], rows, strict=True)) * 1e-6
    )


def sensor_region_candidates(
    cfg: Mapping[str, Any], summary: Mapping[str, Any]
) -> tuple[float, list[dict[str, Any]]]:
    """Resolve receiver height and touching regions using the mesh tolerance."""
    y = cfg.get("sensor_y")
    y = (
        float(summary["H_plate"] if summary["has_top_halfspace"] else summary["y_max"])
        if y is None
        else float(y)
    )
    tol = mesh_vertical_tolerance(cfg, summary)
    candidates = [
        r
        for r in summary["all_regions"]
        if r["y_bot"] - tol <= y <= r["y_top"] + tol
        and (cfg.get("sensor_region") is None or r["name"] == cfg["sensor_region"])
    ]
    return y, candidates


def resolve_sensor_region(
    cfg: Mapping[str, Any], summary: Mapping[str, Any]
) -> tuple[float, str, dict[str, Any]]:
    """Validate the receiver observable and select its material side."""
    y, candidates = sensor_region_candidates(cfg, summary)
    if not candidates:
        raise ValueError(
            f"sensor_region {cfg['sensor_region']!r} does not contain or touch sensor_y={y:g}"
            if cfg.get("sensor_region") is not None
            else f"No region at sensor_y={y:g}"
        )
    observable = cfg.get("sensor_observable", "auto")
    if observable == "auto":
        observable = (
            "pressure" if all(r.get("is_acoustic", False) for r in candidates) else "displacement"
        )
    if observable == "darcy_velocity":
        compatible = [r for r in candidates if r.get("is_poroelastic", False)]
    elif observable in ("pressure", "particle_velocity"):
        compatible = [
            r for r in candidates if r.get("is_acoustic", False) or r.get("is_poroelastic", False)
        ]
    else:
        compatible = [r for r in candidates if not r.get("is_acoustic", False)]
    if not compatible:
        raise ValueError(f"No region at sensor_y={y:g} supports sensor_observable {observable!r}")
    if (
        len(compatible) > 1
        and observable == "particle_velocity"
        and cfg.get("sensor_region") is None
    ):
        raise ValueError(
            "Particle velocity at a fluid-fluid interface requires sensors.region to select a side"
        )
    return y, observable, compatible[0]


def compute_mesh_layout(cfg: Mapping[str, Any], summary: Mapping[str, Any]) -> MeshLayout:
    """Use the exact user-supplied mesh, preserving every material interface."""
    dim = int(cfg.get("dimension", summary.get("dimension", 2)))
    f_center = float(cfg["f_center"])
    mesh_frequency = float(cfg.get("max_frequency") or 3.0 * f_center)
    plate_length = 2.0 * float(cfg["absorb_length"]) + float(cfg["sensing_length"])
    nx, ny_per_region = mesh_resolution(cfg, summary)
    regions = summary["all_regions"]
    h_x = plate_length / nx
    h_y_per_region = [r["thickness"] / n for r, n in zip(regions, ny_per_region, strict=True)]
    if dim == 3:
        raw_nz = cfg.get("nz")
        if raw_nz is None:
            raise ValueError("3D structured mesh requires mesh.nz")
        if (
            isinstance(raw_nz, (bool, np.bool_))
            or not isinstance(raw_nz, (int, np.integer))
            or int(raw_nz) < 1
            or int(raw_nz) > _MAX_MESH_COUNT
        ):
            raise ValueError(
                f"mesh.nz must be a positive integer in [1, {_MAX_MESH_COUNT}], got {raw_nz!r}"
            )
        nz = int(raw_nz)
        pw = 2.0 * float(cfg["absorb_width"]) + float(cfg["sensing_width"])
        hz_val = pw / nz
        plate_width: float | None = pw
        h_z: float | None = hz_val
        h_min = float(min(h_x, *h_y_per_region, hz_val))
    else:
        nz = 1
        plate_width = None
        h_z = None
        h_min = float(min(h_x, *h_y_per_region))
    if cfg.get("duration") is not None:
        duration = float(cfg["duration"])
    else:
        speed_for_T = sizing_group_velocity(cfg, summary)
        first = float(cfg.get("sensor_offset") or 0)
        last = first + (int(cfg.get("n_sensors") or 1) - 1) * float(cfg.get("sensor_pitch") or 0)
        travel_distance = max(float(cfg["sensing_length"]), abs(first), abs(last))
        pulse = source_duration(
            str(cfg.get("source_type") or "ricker"), f_center, cfg.get("n_cycles")
        )
        duration = travel_distance / speed_for_T * float(cfg["time_factor"]) + pulse
    return MeshLayout(
        mesh_frequency=mesh_frequency,
        h_x=h_x,
        h_y_per_region=h_y_per_region,
        plate_length=plate_length,
        nx=nx,
        ny_per_region=ny_per_region,
        h_min=h_min,
        duration=duration,
        nz=nz,
        h_z=h_z,
        plate_width=plate_width,
        dim=dim,
    )


def reference_wave_speed(summary: Mapping[str, Any]) -> float:
    """Bulk reference speed, using ``c_R`` for a halfspace when available.

    Sizing helpers tighten this reference with A0 dispersion and user-supplied
    conservative bounds; the reference alone does not bound all guided modes.
    """
    return float(summary.get("c_R") or summary["c_wave_min"])


def implicit_time_step(mesh_frequency: float, steps_per_period: float) -> float:
    """Accuracy-driven Newmark step ``1 / (steps_per_period · max_frequency)``.

    Trapezoidal Newmark is unconditionally stable, so the step is set by temporal
    accuracy at the highest resolved frequency only. It is deliberately independent
    of the smallest element: thin layers (adhesives, coatings) no longer force tiny
    steps.
    """
    if not (mesh_frequency > 0 and steps_per_period > 0):
        raise ValueError("mesh_frequency and steps_per_period must be positive")
    return 1.0 / (steps_per_period * mesh_frequency)


def _voigt_stiffness(region: Mapping[str, Any]) -> np.ndarray:
    if region["material_model"] in ("isotropic", "fluid"):
        lam, mu = float(region["lmbda"]), float(region["mu"])
        return np.array([[lam + 2 * mu, lam, 0.0], [lam, lam + 2 * mu, 0.0], [0.0, 0.0, mu]])
    return np.asarray(region["C_mat"], dtype=float)


def resolve_quadrature(degree: int, quadrature: str | None = "auto", *, dim: int = 2) -> str:
    """Resolve element quadrature mode to ``'exact'`` or ``'gll'``.

    In 2D, ``'auto'`` preserves exact Gauss-Legendre integration for Q1/Q2
    (bit-identical to v1.4.0) and selects collocated GLL for Q3-Q5.
    In 3D, ``'auto'`` selects collocated GLL across Q1-Q5.
    """
    deg = int(degree)
    if deg < 1:
        raise ValueError(f"Element degree must be >= 1, got {degree}")
    q = "auto" if quadrature is None else str(quadrature).lower().strip()
    if q not in ("auto", "exact", "gll"):
        raise ValueError(f"quadrature must be 'auto', 'exact', or 'gll', got {quadrature!r}")
    if q == "auto":
        if int(dim) == 3:
            return "gll"
        return "exact" if deg <= 2 else "gll"
    if q == "exact" and deg >= 3:
        raise ValueError(
            f"quadrature='exact' is only supported for Q1/Q2 (degree <= 2); "
            f"Q{deg} requires collocated GLL quadrature ('gll' or 'auto')"
        )
    return q


@lru_cache(maxsize=16)
def _gll_1d(degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1D Gauss-Lobatto-Legendre nodes, weights, and differentiation matrix on ``[0, 1]``.

    Returns ``(nodes, weights, D1)`` where ``D1[q, b] = dL_b/dxi(nodes[q])`` on ``[0, 1]``.
    """
    from numpy.polynomial.legendre import Legendre

    deg = int(degree)
    if deg < 1:
        raise ValueError(f"Element degree must be >= 1, got {degree}")
    if deg == 1:
        nodes = np.array([0.0, 1.0], dtype=np.float64)
        weights = np.array([0.5, 0.5], dtype=np.float64)
        d1 = np.array([[-1.0, 1.0], [-1.0, 1.0]], dtype=np.float64)
        for arr in (nodes, weights, d1):
            arr.setflags(write=False)
        return nodes, weights, d1

    p_leg = Legendre.basis(deg)
    interior = np.sort(p_leg.deriv().roots().real)
    xi = np.concatenate(([-1.0], interior, [1.0]))
    nodes = 0.5 * (1.0 + xi)
    nodes[0] = 0.0
    nodes[-1] = 1.0
    p_vals = p_leg(xi)
    weights = 1.0 / (deg * (deg + 1) * (p_vals**2))
    # Enforce exact symmetry and unit sum
    weights = 0.5 * (weights + weights[::-1])
    weights /= float(np.sum(weights))

    n1 = deg + 1
    d1 = np.zeros((n1, n1), dtype=np.float64)
    for q in range(n1):
        for b in range(n1):
            if q != b:
                d1[q, b] = (p_vals[q] / p_vals[b]) / (nodes[q] - nodes[b])
        d1[q, q] = -float(np.sum(d1[q]))
    for arr in (nodes, weights, d1):
        arr.setflags(write=False)
    return nodes, weights, d1


@lru_cache(maxsize=16)
def _gll_reference_1d(degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1D Gauss-Legendre weights and GLL Lagrange basis/derivatives on ``[0, 1]``."""
    from numpy.polynomial.legendre import leggauss

    nodes, _, _ = _gll_1d(degree)
    xi_q, w_q = leggauss(degree + 1)
    tq = 0.5 * (1.0 + xi_q)
    wq = 0.5 * w_q
    n1 = len(nodes)
    nq1 = len(tq)
    basis = np.ones((nq1, n1), dtype=float)
    dbasis = np.zeros((nq1, n1), dtype=float)
    for i in range(n1):
        for j in range(n1):
            if j != i:
                basis[:, i] *= (tq - nodes[j]) / (nodes[i] - nodes[j])
        for k in range(n1):
            if k == i:
                continue
            prod = np.full(nq1, 1.0 / (nodes[i] - nodes[k]), dtype=float)
            for j in range(n1):
                if j != i and j != k:
                    prod *= (tq - nodes[j]) / (nodes[i] - nodes[j])
            dbasis[:, i] += prod
    for arr in (wq, basis, dbasis):
        arr.setflags(write=False)
    return wq, basis, dbasis


def _element_integrands(
    hx: float, hy: float, degree: int, *, quadrature: str = "exact"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quadrature weights, scalar shape values and strain operators on an ``hx × hy`` cell.

    Supports exact Gauss-Legendre integration (``quadrature='exact'``) and
    collocated Gauss-Lobatto-Legendre spectral quadrature (``quadrature='gll'``).
    """
    quad = resolve_quadrature(degree, quadrature)
    if quad == "gll":
        _, wq, dbasis = _gll_1d(int(degree))
        basis = np.eye(len(wq), dtype=float)
    else:
        wq, basis, dbasis = _gll_reference_1d(int(degree))
    nq1, n1 = basis.shape
    weights = np.outer(wq, wq).ravel() * (hx * hy)
    shape = np.einsum("ai,bj->abij", basis, basis).reshape(nq1 * nq1, n1 * n1)
    d_dx = np.einsum("ai,bj->abij", dbasis, basis).reshape(nq1 * nq1, n1 * n1) / hx
    d_dy = np.einsum("ai,bj->abij", basis, dbasis).reshape(nq1 * nq1, n1 * n1) / hy
    strain = np.zeros((nq1 * nq1, 3, 2 * n1 * n1))  # [e_xx, e_yy, 2 e_xy], interleaved (u_x, u_y)
    strain[:, 0, 0::2] = d_dx
    strain[:, 1, 1::2] = d_dy
    strain[:, 2, 0::2] = d_dy
    strain[:, 2, 1::2] = d_dx
    return weights, shape, strain


def _tensor_row_sums(
    weights: np.ndarray, strain: np.ndarray, tensor: np.ndarray, *, absolute_integrand: bool
) -> np.ndarray:
    """Absolute row sums of ``∫ Bᵀ D B``; optionally of ``∫ |Bᵀ D B|`` (entry-wise bound)."""
    per_q = np.einsum("qai,ab,qbj->qij", strain, tensor, strain)
    if absolute_integrand:
        return np.asarray(np.einsum("q,qij->i", weights, np.abs(per_q)), dtype=np.float64)
    return np.asarray(np.abs(np.einsum("q,qij->ij", weights, per_q)).sum(axis=1), dtype=np.float64)


def _voigt_stiffness_3d(region: Mapping[str, Any]) -> np.ndarray:
    if "C_mat" in region:
        return np.asarray(region["C_mat"], dtype=np.float64)
    return lame_voigt_3d(float(region["lmbda"]), float(region["mu"]))


def _element_operator_bounds_3d(
    cfg: Mapping[str, Any], summary: Mapping[str, Any], layout: MeshLayout
) -> tuple[float, float]:
    """Memory-lean exact 3D element Gershgorin bounds ``(B_K, B_C)`` for Q1-Q5 hexes."""
    degree = int(cfg.get("degree", 2))
    quadrature = (
        "gll"
        if summary.get("has_poroelastic", False)
        else resolve_quadrature(degree, cfg.get("quadrature", "auto"), dim=3)
    )
    alpha = float(cfg.get("absorb_alpha") or 0.0)
    beta = float(cfg.get("absorb_beta") or 0.0)
    hx = layout.h_x
    assert layout.h_z is not None
    hz = float(layout.h_z)
    if quadrature == "gll":
        _, wq, dbasis = _gll_1d(degree)
        basis = np.eye(len(wq), dtype=np.float64)
    else:
        wq, basis, dbasis = _gll_reference_1d(degree)
    nq1, n1 = basis.shape
    nq = nq1**3
    nn = n1**3
    w_ref = np.einsum("a,b,c->abc", wq, wq, wq).ravel()  # (nq,)
    shape = np.einsum("ai,bj,ck->abcijk", basis, basis, basis).reshape(nq, nn)
    dx_ref = np.einsum("ai,bj,ck->abcijk", dbasis, basis, basis).reshape(nq, nn)
    dy_ref = np.einsum("ai,bj,ck->abcijk", basis, dbasis, basis).reshape(nq, nn)
    dz_ref = np.einsum("ai,bj,ck->abcijk", basis, basis, dbasis).reshape(nq, nn)
    m_ref = np.einsum("q,qi,qj->i", w_ref, shape, shape)
    abs_m_ref = np.einsum("q,qi,qj->i", w_ref, np.abs(shape), np.abs(shape))

    has_x = float(float(cfg.get("absorb_length") or 0.0) > 0.0)
    has_z = float(float(cfg.get("absorb_width") or 0.0) > 0.0)
    bound_k = bound_c = 0.0

    def _row_sums_chunked(
        b_mat: np.ndarray, tensor: np.ndarray, weights: np.ndarray, *, abs_integrand: bool
    ) -> np.ndarray:
        """Compute exact row sums of ``sum_q w_q B_q^T D B_q`` (or entrywise abs) in O(chunk) RAM."""
        ndof = b_mat.shape[2]
        ncomp = b_mat.shape[1]
        if not abs_integrand:
            # Form (nq*ncomp, ndof) scaled by w_q and D using BLAS GEMM
            db = np.einsum("ab,qbj->qaj", tensor, b_mat) * weights[:, None, None]
            k_e = b_mat.reshape(nq * ncomp, ndof).T @ db.reshape(nq * ncomp, ndof)
            return np.asarray(np.sum(np.abs(k_e), axis=1), dtype=np.float64)
        row_sum = np.zeros(ndof, dtype=np.float64)
        chunk = 16
        for q0 in range(0, nq, chunk):
            bq = b_mat[q0 : q0 + chunk]  # (c, ncomp, ndof)
            wq_c = weights[q0 : q0 + chunk]
            dbq = np.einsum("ab,qbj->qaj", tensor, bq)
            ke_q = np.einsum("qai,qaj->qij", bq, dbq)
            row_sum += np.einsum("q,qij->i", wq_c, np.abs(ke_q))
        return row_sum

    for region, ny in zip(summary["all_regions"], layout.ny_per_region, strict=True):
        hy = region["thickness"] / ny
        vol = hx * hy * hz
        weights = w_ref * vol
        d_dx = dx_ref / hx
        d_dy = dy_ref / hy
        d_dz = dz_ref / hz
        if region.get("is_acoustic", False):
            factor = 1.0 / float(region["K"])
            mass_rows = factor * vol * m_ref
            abs_mass_rows = factor * vol * abs_m_ref
            grad = np.stack((d_dx, d_dy, d_dz), axis=1)  # (nq, 3, nn)
            scalar_tensor = np.eye(3, dtype=np.float64) / float(region["rho"])
            k_rows = _row_sums_chunked(grad, scalar_tensor, weights, abs_integrand=False)
            abs_k_rows = _row_sums_chunked(grad, scalar_tensor, weights, abs_integrand=True)
        else:
            rho = float(region["rho"])
            mass_rows = np.repeat(rho * vol * m_ref, 3)
            abs_mass_rows = np.repeat(rho * vol * abs_m_ref, 3)
            strain = np.zeros((nq, 6, 3 * nn), dtype=np.float64)
            # IEEE-176: [exx, eyy, ezz, gyz, gxz, gxy]
            strain[:, 0, 0::3] = d_dx
            strain[:, 1, 1::3] = d_dy
            strain[:, 2, 2::3] = d_dz
            strain[:, 3, 1::3] = d_dz
            strain[:, 3, 2::3] = d_dy
            strain[:, 4, 0::3] = d_dz
            strain[:, 4, 2::3] = d_dx
            strain[:, 5, 0::3] = d_dy
            strain[:, 5, 1::3] = d_dx
            stiffness = _voigt_stiffness_3d(region)
            k_rows = _row_sums_chunked(strain, stiffness, weights, abs_integrand=False)
            abs_k_rows = _row_sums_chunked(strain, stiffness, weights, abs_integrand=True)
        bound_k = max(bound_k, float(np.max(k_rows / mass_rows)))
        indicator = has_x + has_z + float(bool(region.get("is_halfspace")))
        damping_rows = indicator * (alpha * abs_mass_rows + beta * abs_k_rows)
        if region.get("Cv_mat") is not None:
            damping_rows = damping_rows + _row_sums_chunked(
                strain, np.asarray(region["Cv_mat"], dtype=np.float64), weights, abs_integrand=False
            )
        bound_c = max(bound_c, float(np.max(damping_rows / mass_rows)))
    return bound_k, bound_c


def element_operator_bounds(
    cfg: Mapping[str, Any], summary: Mapping[str, Any], layout: MeshLayout
) -> tuple[float, float]:
    """Uncoupled element bounds ``B_K`` and ``B_C`` before meshing.

    With acoustic regions these omit interface coupling and are advisory only.

    For row-sum lumping, ``Σ_j |Σ_e Aᵉ_ij| / Σ_e mᵉ_i ≤ max_e Σ_j |Aᵉ_ij| / mᵉ_i``,
    so element-level bounds of each region's (uniform) cell bound the solver's
    assembled values from above. The sponge indicator is bounded by the number of
    active sponge axes (lateral when ``absorb_length > 0``, transverse when
    ``absorb_width > 0`` in 3D, plus vertical in halfspace regions); integrands
    are bounded entry-wise by their absolute values.

    Returns
    -------
    (B_K, B_C)
        Bounds of ``ρ(M_L⁻¹K)`` [rad²/s²] and ``ρ(M_L⁻¹C)`` [1/s].
    """
    if layout.dim == 3:
        return _element_operator_bounds_3d(cfg, summary, layout)
    degree = int(cfg.get("degree", 2))
    quadrature = (
        "gll"
        if summary.get("has_poroelastic", False)
        else resolve_quadrature(degree, cfg.get("quadrature", "auto"))
    )
    alpha = float(cfg.get("absorb_alpha") or 0.0)
    beta = float(cfg.get("absorb_beta") or 0.0)
    hx = layout.plate_length / layout.nx
    bound_k = bound_c = 0.0
    regions = summary["all_regions"]
    for region, ny in zip(regions, layout.ny_per_region, strict=True):
        weights, shape, strain = _element_integrands(
            hx, region["thickness"] / ny, degree, quadrature=quadrature
        )
        if region.get("is_acoustic", False):
            factor = 1.0 / float(region["K"])
            mass_rows = factor * np.einsum("q,qi,qj->i", weights, shape, shape)
            abs_mass_rows = factor * np.einsum("q,qi,qj->i", weights, np.abs(shape), np.abs(shape))
            gradient = np.stack((strain[:, 0, 0::2], strain[:, 1, 1::2]), axis=1)
            scalar_tensor = np.eye(2) / float(region["rho"])
            k_rows = _tensor_row_sums(weights, gradient, scalar_tensor, absolute_integrand=False)
            abs_k_rows = _tensor_row_sums(weights, gradient, scalar_tensor, absolute_integrand=True)
        else:
            rho = float(region["rho"])
            mass_rows = np.repeat(rho * np.einsum("q,qi,qj->i", weights, shape, shape), 2)
            abs_mass_rows = np.repeat(
                rho * np.einsum("q,qi,qj->i", weights, np.abs(shape), np.abs(shape)), 2
            )
            stiffness = _voigt_stiffness(region)
            k_rows = _tensor_row_sums(weights, strain, stiffness, absolute_integrand=False)
            abs_k_rows = _tensor_row_sums(weights, strain, stiffness, absolute_integrand=True)
        bound_k = max(bound_k, float(np.max(k_rows / mass_rows)))
        has_lateral = float(float(cfg.get("absorb_length") or 0.0) > 0.0)
        indicator = has_lateral + float(bool(region.get("is_halfspace")))
        damping_rows = indicator * (alpha * abs_mass_rows + beta * abs_k_rows)
        if region.get("Cv_mat") is not None:  # exact: Cv is not indicator-weighted
            damping_rows = damping_rows + _tensor_row_sums(
                weights, strain, np.asarray(region["Cv_mat"]), absolute_integrand=False
            )
        bound_c = max(bound_c, float(np.max(damping_rows / mass_rows)))
    return bound_k, bound_c


def explicit_time_step_estimate(
    cfg: Mapping[str, Any], summary: Mapping[str, Any], layout: MeshLayout
) -> float:
    """Pre-assembly explicit step from element bounds.

    Uses ``CFL · R_RK4 / max(√B_K, B_C)`` for ``integrator="rk4"``, the Jury
    bound ``CFL · 2 / (hypot(√B_K, B_C / 2) + B_C / 2)`` for
    ``integrator="central_diff"``, and ``CFL · 2√2 / √B_K`` for
    ``integrator="rkl2_split"`` (damping handled unconditionally by RKL2).

    For elastic-only models this is a conservative certificate. Acoustic models
    require a coupled assembled check; this estimate has no stability guarantee.
    """
    bound_k, bound_c = element_operator_bounds(cfg, summary, layout)
    integrator = str(cfg.get("integrator", "rk4")).lower().strip().replace("-", "_")
    if integrator == "central_diff":
        w0 = float(np.sqrt(max(0.0, bound_k)))
        denom = float(np.hypot(w0, 0.5 * bound_c) + 0.5 * bound_c)
        return float(cfg["CFL"]) * (2.0 / denom) if denom > 0.0 else float("inf")
    if integrator == "rkl2_split":
        return float(cfg["CFL"]) * strang_split_dt_limit(bound_k, 0.0)
    return float(cfg["CFL"]) * RK4_STABILITY_RADIUS / max(np.sqrt(bound_k), bound_c)


#: Minimum number of time samples required by the FFT post-processing.
MIN_POSTPROCESS_SAMPLES = 32
#: Default sensor sampling rate in multiples of the analysis maximum frequency.
AUTO_SAMPLES_PER_MESH_PERIOD = 20


def sampled_time_grid(
    cfg: Mapping[str, Any], layout: MeshLayout, requested_dt: float
) -> tuple[float, int, int]:
    """Shared solver/preflight grid with uniform samples ending at the duration.

    Round the step count up to a multiple of the recording stride. This can only
    reduce the requested maximum step, preserving its stability/accuracy limit.
    """
    dt, n_steps = time_grid(layout.duration, requested_dt)
    min_samples = MIN_POSTPROCESS_SAMPLES if cfg.get("run_postprocess", True) else 2
    if cfg.get("run_postprocess", True) and n_steps + 1 < min_samples:
        raise ValueError(
            f"Postprocessing requires at least {min_samples} time samples "
            f"(got {n_steps + 1}); reduce dt or disable postprocessing"
        )
    stride = sample_stride(
        dt,
        n_steps,
        float(
            cfg.get("sensor_sample_rate") or AUTO_SAMPLES_PER_MESH_PERIOD * layout.mesh_frequency
        ),
        # Keep the whole meshed band alias-free, not only the source band.
        f_max=max(
            float(cfg.get("disp_f_max") or 2 * cfg["f_center"]),
            3 * cfg["f_center"],
            float(layout.mesh_frequency),
        ),
        min_samples=min_samples,
    )
    if n_steps % stride:
        n_steps = -(-n_steps // stride) * stride
        dt = layout.duration / n_steps
    return dt, n_steps, stride


def _axis_is_periodic(
    cfg: Mapping[str, Any] | None,
    axis: str,
    *,
    has_solid: bool = True,
    has_acoustic: bool = True,
    has_poroelastic: bool = False,
) -> bool:
    if not cfg:
        return False
    sides = ("left", "right") if axis == "x" else ("back", "front")
    keys: list[str] = []
    if has_solid:
        keys.append("solid_boundaries")
    if has_acoustic:
        keys.append("acoustic_boundaries")
    if has_poroelastic:
        keys.append("pore_boundaries")
    for key in keys:
        bcs = cfg.get(key)
        if isinstance(bcs, Mapping) and any(
            str(bcs.get(side, "")).strip().lower() == "periodic" for side in sides
        ):
            return True
    return False


def restricted_field_dof_counts(
    summary: Mapping[str, Any],
    layout: MeshLayout,
    degree: int,
    *,
    cfg: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    """Exact unconstrained Q-degree field counts on the layered conforming mesh.

    Adjacent regions with the same field share their interface nodes. Solid and
    pressure fields have separate interface nodes; separated components retain
    their own rows, without unused degrees of freedom in other material cells.
    """
    row_counts = {"displacement": 0, "pressure": 0}
    prev_solid = False
    prev_pres = False
    prev_region: Mapping[str, Any] | None = None
    raw_pi = cfg.get("pore_interfaces") if cfg is not None else None
    has_poro_any = bool(summary.get("has_poroelastic", False)) or any(
        bool(r.get("is_poroelastic", False)) for r in summary["all_regions"]
    )
    if has_poro_any and raw_pi is not None:
        from wavesimfem._poro.physics import resolve_pore_interface_spec
    else:
        resolve_pore_interface_spec = None  # type: ignore[assignment]
    for idx, (region, ny) in enumerate(
        zip(summary["all_regions"], layout.ny_per_region, strict=True)
    ):
        has_s = not region.get("is_acoustic", False)
        has_p = bool(region.get("is_acoustic", False) or region.get("is_poroelastic", False))
        if has_s:
            row_counts["displacement"] += degree * ny + int(not prev_solid)
        if has_p:
            share_p = prev_pres
            if prev_pres and prev_region is not None and resolve_pore_interface_spec is not None:
                mode_if, _ = resolve_pore_interface_spec(
                    raw_pi,
                    str(prev_region["name"]),
                    str(region["name"]),
                    idx - 1,
                    is_poro_a=bool(prev_region.get("is_poroelastic", False)),
                    is_poro_b=bool(region.get("is_poroelastic", False)),
                    is_fluid_a=bool(prev_region.get("is_acoustic", False)),
                    is_fluid_b=bool(region.get("is_acoustic", False)),
                )
                share_p = mode_if == "open"
            row_counts["pressure"] += degree * ny + int(not share_p)
        prev_solid = has_s
        prev_pres = has_p
        prev_region = region
    if layout.dim == 3:
        has_solid = row_counts["displacement"] > 0
        has_acoustic = bool(summary.get("has_acoustic", False)) or any(
            bool(r.get("is_acoustic", False)) for r in summary["all_regions"]
        )
        has_poro = bool(summary.get("has_poroelastic", False)) or any(
            bool(r.get("is_poroelastic", False)) for r in summary["all_regions"]
        )
        nx_nodes = degree * layout.nx + (
            0
            if _axis_is_periodic(
                cfg,
                "x",
                has_solid=has_solid,
                has_acoustic=has_acoustic,
                has_poroelastic=has_poro,
            )
            else 1
        )
        nz_nodes = degree * layout.nz + (
            0
            if _axis_is_periodic(
                cfg,
                "z",
                has_solid=has_solid,
                has_acoustic=has_acoustic,
                has_poroelastic=has_poro,
            )
            else 1
        )
        return {
            "displacement": 3 * nx_nodes * nz_nodes * row_counts["displacement"],
            "pressure": nx_nodes * nz_nodes * row_counts["pressure"],
        }
    nx_nodes = degree * layout.nx + 1
    return {
        "displacement": 2 * nx_nodes * row_counts["displacement"],
        "pressure": nx_nodes * row_counts["pressure"],
    }
