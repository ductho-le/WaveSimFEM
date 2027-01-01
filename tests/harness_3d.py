"""Reusable 3D verification & validation (V&V) assertion utilities for WaveSimFEM tests.

Provides standardized checks across Tiers 0, 1, and 2 of the WaveSimFEM 3D test harness:
  - Log-log convergence-order verification
  - Proposition 1/2 discrete energy monotonicity
  - Cross-engine / cross-backend relative L-infinity waveform parity
  - Exact Gmsh-to-VTK cell-node coordinate bijection
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def assert_convergence_order(
    h_list: Sequence[float] | np.ndarray,
    err_list: Sequence[float] | np.ndarray,
    expected_order: float,
    *,
    tol: float = 0.25,
    min_points: int | None = None,
    max_final_err: float | None = None,
    label: str = "",
) -> float:
    """Assert log-log convergence order ``>= expected_order - tol`` with monotonic error decay."""
    hs = np.asarray(h_list, dtype=np.float64)
    errs = np.asarray(err_list, dtype=np.float64)
    req_points = (2 if expected_order >= 8.0 else 3) if min_points is None else int(min_points)
    if hs.ndim != 1 or errs.ndim != 1 or hs.shape != errs.shape or len(hs) < req_points:
        raise ValueError(
            f"h_list and err_list must be matching 1D sequences with length >= {req_points}"
        )
    if (
        np.any(hs <= 0.0)
        or np.any(errs <= 0.0)
        or not (np.isfinite(hs).all() and np.isfinite(errs).all())
    ):
        raise AssertionError(
            f"{label}: non-positive or non-finite h/err values: h={hs}, err={errs}"
        )
    order_idx = np.argsort(hs)[::-1]  # coarse -> fine
    hs = hs[order_idx]
    errs = errs[order_idx]
    if np.any(np.diff(hs) >= 0.0):
        raise AssertionError(f"{label}: mesh sizes h must be strictly distinct: h={hs}")
    if np.any(np.diff(errs) >= 0.0):
        raise AssertionError(f"{label}: errors did not strictly decrease as h refined: {errs}")
    effective_max_err = max_final_err
    if effective_max_err is None and len(hs) == 2:
        effective_max_err = 1e-4
    if effective_max_err is not None and float(errs[-1]) > float(effective_max_err):
        raise AssertionError(
            f"{label}: finest-grid error {float(errs[-1]):.3e} exceeds max_final_err "
            f"{float(effective_max_err):.3e}"
        )
    slope = float(np.polyfit(np.log(hs), np.log(errs), 1)[0])
    prefix = f"[{label}] " if label else ""
    assert slope >= expected_order - tol, (
        f"{prefix}Observed convergence order {slope:.3f} < expected {expected_order:.3f} - {tol:.3f} "
        f"(h={hs.tolist()}, err={errs.tolist()})"
    )
    return slope


def assert_energy_monotone(
    energies: Sequence[float] | np.ndarray,
    *,
    rtol: float = 1e-13,
    label: str = "",
) -> float:
    """Assert non-negative discrete energy satisfies ``E[n+1] <= E[n] + rtol * max(E[0], 1e-30)``."""
    arr = np.asarray(energies, dtype=np.float64)
    if arr.ndim != 1 or len(arr) < 2 or not np.isfinite(arr).all():
        raise AssertionError(f"{label}: energy history must be finite 1D with length >= 2")
    scale = max(float(np.max(np.abs(arr))), 1e-30)
    prefix = f"[{label}] " if label else ""
    min_energy = float(np.min(arr))
    assert min_energy >= -rtol * scale, (
        f"{prefix}Discrete energy became negative (min={min_energy:.3e}, scale={scale:.3e})"
    )
    diffs = np.diff(arr)
    worst = float(np.max(diffs))
    assert worst <= rtol * scale, (
        f"{prefix}Discrete energy increased by {worst:.3e} (rel {worst / scale:.3e} > {rtol:.3e})"
    )
    return worst / scale


def assert_parity(
    ref: np.ndarray,
    test: np.ndarray,
    *,
    rtol: float = 1e-12,
    atol: float = 1e-14,
    allow_zero: bool = False,
    label: str = "",
) -> float:
    """Assert relative L-infinity parity ``max|test - ref| / max(max|ref|, atol) <= rtol``."""
    a = np.asarray(ref, dtype=np.float64)
    b = np.asarray(test, dtype=np.float64)
    prefix = f"[{label}] " if label else ""
    assert a.shape == b.shape, f"{prefix}Shape mismatch: ref={a.shape} vs test={b.shape}"
    assert a.size > 0, f"{prefix}Empty array in parity check (vacuous comparison)"
    assert np.isfinite(a).all() and np.isfinite(b).all(), (
        f"{prefix}Non-finite values in parity check"
    )
    ref_peak = float(np.max(np.abs(a)))
    if not allow_zero:
        assert ref_peak > 0.0, (
            f"{prefix}Reference array is identically zero (vacuous parity check; "
            "pass allow_zero=True for expected zero-by-symmetry channels)"
        )
    abs_err = float(np.max(np.abs(b - a)))
    denom = max(ref_peak, float(atol))
    rel_err = abs_err / denom
    assert rel_err <= rtol, (
        f"{prefix}Relative L-inf error {rel_err:.3e} > {rtol:.3e} "
        f"(abs={abs_err:.3e}, ref_peak={denom:.3e})"
    )
    return rel_err


def assert_vtk_node_bijection(
    expected_coords: np.ndarray,
    vtu_points: np.ndarray,
    vtu_cells: np.ndarray,
    *,
    expected_cell_coords: np.ndarray | None = None,
    atol: float = 1e-12,
    label: str = "",
) -> None:
    """Verify exact point bijection and per-cell node ordering after VTU round-trip."""
    exp_pts = np.asarray(expected_coords, dtype=np.float64)
    pts = np.asarray(vtu_points, dtype=np.float64)
    cells = np.asarray(vtu_cells, dtype=np.int64)
    prefix = f"[{label}] " if label else ""
    assert pts.shape[0] == exp_pts.shape[0], (
        f"{prefix}Point count mismatch: expected {exp_pts.shape[0]}, got {pts.shape[0]}"
    )
    dim = exp_pts.shape[1]
    assert pts.shape[1] >= dim, f"{prefix}VTU points have {pts.shape[1]} cols < {dim}"
    coord_err = float(np.max(np.abs(pts[:, :dim] - exp_pts))) if exp_pts.size else 0.0
    assert coord_err <= atol, f"{prefix}VTU point coordinate error {coord_err:.3e} > {atol:.3e}"
    if expected_cell_coords is not None:
        exp_cc = np.asarray(expected_cell_coords, dtype=np.float64)
        got_cc = pts[cells, :dim]
        assert got_cc.shape == exp_cc.shape, (
            f"{prefix}Cell coordinate tensor shape mismatch: expected {exp_cc.shape}, got {got_cc.shape}"
        )
        cell_err = float(np.max(np.abs(got_cc - exp_cc))) if exp_cc.size else 0.0
        assert cell_err <= atol, (
            f"{prefix}VTU cell-node ordering error {cell_err:.3e} > {atol:.3e} "
            "(Gmsh-to-VTK node permutation mismatch)"
        )
