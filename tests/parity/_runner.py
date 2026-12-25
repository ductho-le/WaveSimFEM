"""Shared execution, synchronization, and parity assertion helpers for tests/parity/."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from wavesimfem.device import select_device
from wavesimfem.matrix_free import (
    matrix_free_gershgorin_bounds,
    matrix_free_gershgorin_bounds_3d,
    unstructured_hex3d_bounds,
)
from wavesimfem.sparse_ops import assemble_sparse_operators, coupled_bounds_from_sparse

HAS_GPU: bool = select_device("auto", log_func=None).is_gpu

try:
    import gmsh  # noqa: F401

    HAS_GMSH: bool = True
except ImportError:
    HAS_GMSH = False

#: Tracked PARITY-NN discrepancies (populated only for real confirmed bugs in src/).
#: Maps (scope, case_id) -> "PARITY-NN: short description".
XFAIL_FINDINGS: dict[tuple[str, str], str] = {
    (
        "reject",
        "rej_hex_fluid_bc_on_solid_only_face",
    ): "PARITY-01: UHex3D silently ignores fluid BC on solid-only face while UCSR raises ValueError",
    (
        "reject",
        "rej_hex_solid_bc_on_fluid_only_face",
    ): "PARITY-01: UHex3D silently ignores solid BC on fluid-only face while UCSR raises ValueError",
    (
        "reject",
        "rej_hex_unknown_free_or_rigid_bc_group",
    ): "PARITY-01: UHex3D skips Physical Group validation for 'free'/'rigid' BCs while UCSR raises ValueError",
}


def extract_histories(res: Any) -> list[np.ndarray]:
    """Extract sorted sensor history arrays from SolveResult or MatrixFreeAcousticResult."""
    if hasattr(res, "histories") and res.histories is not None:
        return [np.asarray(res.histories[k], dtype=np.float64) for k in sorted(res.histories)]
    out = [
        np.asarray(res.sensor_data_x, dtype=np.float64),
        np.asarray(res.sensor_data_y, dtype=np.float64),
    ]
    if getattr(res, "sensor_data_z", None) is not None:
        out.append(np.asarray(res.sensor_data_z, dtype=np.float64))
    return out


def compute_history_rel_error(ref: Any, cand: Any) -> tuple[float, float]:
    """Return ``(max_rel_err, ref_peak)`` across all recorded sensor history components."""
    ref_h = extract_histories(ref)
    cand_h = extract_histories(cand)
    assert len(ref_h) == len(cand_h), (
        f"History component count mismatch: {len(ref_h)} vs {len(cand_h)}"
    )
    for r_arr, c_arr in zip(ref_h, cand_h, strict=True):
        assert r_arr.shape == c_arr.shape, f"History shape mismatch: {r_arr.shape} vs {c_arr.shape}"
        assert np.isfinite(r_arr).all(), "Non-finite values in reference history"
        assert np.isfinite(c_arr).all(), "Non-finite values in candidate history"
    peak = max((float(np.max(np.abs(a))) for a in ref_h if a.size > 0), default=0.0)
    assert peak > 0.0, "Reference sensor signal is identically zero (vacuous parity check)"
    max_abs = max(
        (float(np.max(np.abs(c - r))) for r, c in zip(ref_h, cand_h, strict=True)), default=0.0
    )
    return max_abs / peak, peak


def assert_result_parity(
    ref: Any,
    cand: Any,
    *,
    rtol: float,
    label: str,
    check_times: bool = True,
    check_energy: bool = True,
) -> float:
    """Assert cross-engine sensor history (and optional fluid energy) parity within ``rtol``."""
    if check_times:
        assert cand.n_steps == ref.n_steps, (
            f"[{label}] n_steps mismatch: {cand.n_steps} vs {ref.n_steps}"
        )
        np.testing.assert_allclose(
            cand.times, ref.times, rtol=1e-13, atol=1e-18, err_msg=f"[{label}] times mismatch"
        )

    rel_err, peak = compute_history_rel_error(ref, cand)
    assert rel_err <= rtol, (
        f"[{label}] Sensor history parity error {rel_err:.3e} > rtol {rtol:.3e} (peak={peak:.3e})"
    )

    if (
        check_energy
        and getattr(ref, "fluid_energy", None) is not None
        and getattr(cand, "fluid_energy", None) is not None
    ):
        e_ref = np.asarray(ref.fluid_energy, dtype=np.float64)
        e_cand = np.asarray(cand.fluid_energy, dtype=np.float64)
        if e_ref.size > 0 and e_cand.size > 0:
            assert e_ref.shape == e_cand.shape, (
                f"[{label}] energy shape mismatch: {e_ref.shape} vs {e_cand.shape}"
            )
            assert np.isfinite(e_ref).all() and np.isfinite(e_cand).all(), (
                f"[{label}] non-finite fluid_energy"
            )
            e_peak = float(np.max(np.abs(e_ref)))
            if e_peak > 0.0:
                e_rel = float(np.max(np.abs(e_cand - e_ref))) / e_peak
                assert e_rel <= rtol, (
                    f"[{label}] fluid_energy parity error {e_rel:.3e} > rtol {rtol:.3e} (e_peak={e_peak:.3e})"
                )
    return rel_err


def assert_implicit_crosscheck(
    ref_explicit: Any,
    cand_implicit: Any,
    *,
    rtol: float,
    label: str,
) -> float:
    """Compare explicit and substepped implicit histories on their shared physical timestamps."""
    t_ref = np.asarray(ref_explicit.times, dtype=np.float64)
    t_imp = np.asarray(cand_implicit.times, dtype=np.float64)
    # Locate exact matching timestamps of t_ref inside t_imp (which may be substepped finer)
    idx = np.searchsorted(t_imp, t_ref)
    idx = np.clip(idx, 0, len(t_imp) - 1)
    # Check nearest neighbor in case of +/- 1e-16 rounding
    prev_idx = np.clip(idx - 1, 0, len(t_imp) - 1)
    idx = np.where(np.abs(t_imp[prev_idx] - t_ref) < np.abs(t_imp[idx] - t_ref), prev_idx, idx)
    scale_t = max(float(t_ref[-1]) if len(t_ref) else 1.0, 1e-30)
    assert float(np.max(np.abs(t_imp[idx] - t_ref))) <= 1e-11 * scale_t, (
        f"[{label}] Implicit timestamps do not cover explicit reference times"
    )

    ref_h = extract_histories(ref_explicit)
    imp_h = [arr[idx] for arr in extract_histories(cand_implicit)]
    assert len(ref_h) == len(imp_h)
    for r_arr, i_arr in zip(ref_h, imp_h, strict=True):
        assert r_arr.shape == i_arr.shape
        assert np.isfinite(r_arr).all() and np.isfinite(i_arr).all()
    peak = max((float(np.max(np.abs(a))) for a in ref_h if a.size > 0), default=0.0)
    assert peak > 0.0, f"[{label}] Reference signal is zero"
    max_abs = max(
        (float(np.max(np.abs(i - r))) for r, i in zip(ref_h, imp_h, strict=True)), default=0.0
    )
    rel_err = max_abs / peak
    assert rel_err <= rtol, (
        f"[{label}] Implicit cross-check error {rel_err:.3e} > rtol {rtol:.3e} (peak={peak:.3e})"
    )
    return rel_err


def synced_dt_and_duration_2d(
    model: Any, *, n_steps: int = 10, cfl: float = 0.45
) -> tuple[float, float, float]:
    """Compute a common explicit ``(dt, duration, sample_rate)`` safe for both MF and CSR 2D."""
    b_mf = matrix_free_gershgorin_bounds(model)
    dt_lim = float(b_mf["dt_limit"])
    if model.cfg.get("integrator", "rk4") == "rkl2_split":
        from wavesimfem.numerics import strang_split_dt_limit

        dt_lim = strang_split_dt_limit(
            b_mf["stiffness"], b_mf["coupling"] if model.field_layout else 0.0
        )
    dt = float(cfl * dt_lim)
    duration = float(n_steps * dt)
    sample_rate = float(1.0 / dt)
    return dt, duration, sample_rate


def synced_dt_and_duration_3d(
    model: Any,
    *,
    n_steps: int = 8,
    cfl: float = 0.45,
    extra_dt_limit: float | None = None,
) -> tuple[float, float, float]:
    """Compute a common explicit ``(dt, duration, sample_rate)`` safe across MF, CSR, MPI, and UHex."""
    b_mf = matrix_free_gershgorin_bounds_3d(model)
    dt_lim = float(b_mf["dt_limit"])
    if model.cfg.get("integrator", "rk4") == "rkl2_split":
        from wavesimfem.numerics import strang_split_dt_limit

        dt_lim = strang_split_dt_limit(
            b_mf["stiffness"], b_mf["coupling"] if model.field_layout else 0.0
        )
    if extra_dt_limit is not None:
        dt_lim = min(dt_lim, float(extra_dt_limit))
    dt = float(cfl * dt_lim)
    duration = float(n_steps * dt)
    sample_rate = float(1.0 / dt)
    return dt, duration, sample_rate


def synced_dt_and_duration_hex(
    uhex_model: Any,
    *,
    ucsr_model: Any | None = None,
    n_steps: int = 8,
    cfl: float = 0.45,
) -> tuple[float, float, float]:
    """Compute a common explicit ``(dt, duration, sample_rate)`` safe for UHex3D (and optional UCSR)."""
    b_uhex = unstructured_hex3d_bounds(uhex_model)
    integ = str(uhex_model.cfg.get("integrator", "rk4")).lower()
    if integ == "rkl2_split":
        from wavesimfem.numerics import strang_split_dt_limit

        dt_lim = strang_split_dt_limit(b_uhex["stiffness"], b_uhex["coupling"])
    else:
        dt_lim = float(b_uhex["dt_limit"])

    if ucsr_model is not None:
        from wavesimfem.unstructured_ops_3d import assemble_unstructured_operators_3d

        ops = assemble_unstructured_operators_3d(ucsr_model)
        b_csr = coupled_bounds_from_sparse(ops)
        if integ == "rkl2_split":
            from wavesimfem.numerics import strang_split_dt_limit

            dt_lim_csr = strang_split_dt_limit(b_csr["stiffness"], b_csr["coupling"])
        else:
            dt_lim_csr = float(b_csr["dt_limit"])
        dt_lim = min(dt_lim, dt_lim_csr)

    dt = float(cfl * dt_lim)
    duration = float(n_steps * dt)
    sample_rate = float(1.0 / dt)
    return dt, duration, sample_rate


def implicit_substep_dt(dt_explicit: float, f_center: float, *, max_sub: int = 8) -> float:
    """Return an integer divisor of ``dt_explicit`` keeping Newmark phase error small."""
    import math

    # Ensure f_center * dt_imp <= 0.035 (omega * dt_imp <= 0.22 rad) and at least 2x finer than explicit.
    # Add 1e-12 headroom so time_grid(n_steps * dt, dt_imp) always picks exact n_steps * sub steps.
    sub = max(2, math.ceil(dt_explicit * f_center / 0.035))
    sub = min(sub, max_sub)
    return float((dt_explicit / sub) * (1.0 + 1e-12))


def parity_rtol(precision: str) -> float:
    """Gate G1 cross-engine tolerance: FP64 1e-12, FP32 1e-5."""
    return 1e-5 if str(precision).lower() in ("single", "float32", "fp32") else 1e-12


def check_sparse_dt_limit_safe(model: Any, dt: float) -> bool:
    """Return True if ``dt`` is within CSR Gershgorin stability limit for ``model``."""
    ops = assemble_sparse_operators(model)
    b = coupled_bounds_from_sparse(ops)
    return dt <= float(b["dt_limit"]) * (1.0 + 1e-12)


def make_pytest_param(case: Any, *, scope: str, extra_marks: Sequence[Any] = ()) -> Any:
    """Build a ``pytest.param`` with ci / slow / gpu / tracked xfail markers attached."""
    import pytest

    marks: list[Any] = list(extra_marks)
    if getattr(case, "is_ci", False) and scope in ("2d_cpu", "3d_cpu", "hex_cpu", "reject"):
        marks.append(pytest.mark.ci)
    if getattr(case, "is_slow", False):
        marks.append(pytest.mark.slow)
    reason = XFAIL_FINDINGS.get((scope, case.case_id))
    if reason is not None:
        marks.append(pytest.mark.xfail(strict=True, reason=reason))
    return pytest.param(case, id=case.case_id, marks=marks)


def count_matrix_cases(
    cases_2d: Sequence[Any],
    cases_3d: Sequence[Any],
    cases_hex: Sequence[Any],
    cases_reject: Sequence[Any],
) -> Mapping[str, int]:
    """Return summary case counts across parity sub-matrices."""
    return {
        "2d": len(cases_2d),
        "3d": len(cases_3d),
        "hex3d": len(cases_hex),
        "rejection": len(cases_reject),
        "total": len(cases_2d) + len(cases_3d) + len(cases_hex) + len(cases_reject),
    }
