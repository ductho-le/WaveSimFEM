"""Structured 2D cross-engine parity tests (MF CPU/CUDA, CSR CPU/CUDA, Implicit cross-check)."""

from __future__ import annotations

from dataclasses import replace

import pytest
from tests.verification.parity._matrix import (
    STRUCTURED_2D_CASES,
    StructuredParityCase,
    build_structured_config,
)
from tests.verification.parity._runner import (
    HAS_GPU,
    assert_implicit_crosscheck,
    assert_result_parity,
    implicit_substep_dt,
    make_pytest_param,
    parity_rtol,
    synced_dt_and_duration_2d,
)

from wavesimfem.matrix_free import solve_matrix_free
from wavesimfem.solvers import (
    build_problem,
    solve_explicit_csr,
    solve_implicit,
)

# Documented looser tolerance for 2nd-order schemes (implicit Newmark-beta / central_diff)
# cross-checked against 4th-order RK4 at fine dt.
IMPLICIT_CROSSCHECK_RTOL = 0.06
CENTRAL_DIFF_VS_RK4_RTOL = 0.06


def _prepare_2d(case: StructuredParityCase):
    cfg0 = build_structured_config(case)
    m0 = build_problem(cfg0)
    n_steps = 8 if case.degree >= 4 else 10
    dt, dur, sr = synced_dt_and_duration_2d(m0, n_steps=n_steps, cfl=0.45)
    cfg = build_structured_config(case, dt=dt, duration=dur, sample_rate=sr)
    model = build_problem(cfg)
    return cfg, model, dt, dur, sr


@pytest.mark.parametrize(
    "case",
    [make_pytest_param(c, scope="2d_cpu") for c in STRUCTURED_2D_CASES],
)
def test_parity_2d_cpu(case: StructuredParityCase) -> None:
    """2D MF CPU == CSR CPU (FP64 1e-12, FP32 1e-5) + optional implicit cross-check at small dt."""
    _, model, dt, dur, _ = _prepare_2d(case)
    rtol = parity_rtol(case.precision)

    ref = solve_matrix_free(model, device="cpu", quiet=True)
    if case.integrator == "central_diff":
        # central_diff is a layered matrix-free integrator (CSR rejects it); cross-check
        # central_diff against RK4 on the same model at fine dt_fine = dt / 8 (O(dt^2) tol),
        # plus FP32 vs FP64 parity when precision == "single".
        if case.precision == "single":
            cfg_f64 = build_structured_config(
                replace(case, precision="double"), dt=dt, duration=dur, sample_rate=1.0 / dt
            )
            ref_f64 = solve_matrix_free(build_problem(cfg_f64), device="cpu", quiet=True)
            assert_result_parity(
                ref_f64, ref, rtol=rtol, label=f"{case.case_id} central_diff fp64 vs fp32"
            )
        dt_fine = (dt / 8.0) * (1.0 + 1e-12)
        cd_case = replace(case, precision="double")
        rk4_case = replace(case, precision="double", integrator="rk4")
        res_cd = solve_matrix_free(
            build_problem(
                build_structured_config(
                    cd_case, dt=dt_fine, duration=dur, sample_rate=1.0 / dt_fine
                )
            ),
            device="cpu",
            quiet=True,
        )
        res_rk4 = solve_matrix_free(
            build_problem(
                build_structured_config(
                    rk4_case, dt=dt_fine, duration=dur, sample_rate=1.0 / dt_fine
                )
            ),
            device="cpu",
            quiet=True,
        )
        assert_implicit_crosscheck(
            res_rk4,
            res_cd,
            rtol=CENTRAL_DIFF_VS_RK4_RTOL,
            label=f"{case.case_id} central_diff vs rk4",
        )
        return

    csr = solve_explicit_csr(model, device="cpu", quiet=True)
    assert_result_parity(ref, csr, rtol=rtol, label=f"{case.case_id} mf_cpu vs csr_cpu")

    if case.check_implicit and case.precision == "double" and case.integrator == "rk4":
        dt_imp = implicit_substep_dt(dt, float(model.cfg["f_center"]))
        cfg_imp = build_structured_config(
            case, dt=dt_imp, duration=dur, sample_rate=1.0 / dt_imp, solver_type="implicit"
        )
        m_imp = build_problem(cfg_imp)
        imp = solve_implicit(m_imp, device="cpu", quiet=True)
        assert_implicit_crosscheck(
            ref,
            imp,
            rtol=IMPLICIT_CROSSCHECK_RTOL,
            label=f"{case.case_id} mf_cpu vs implicit",
        )


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_GPU, reason="CUDA GPU required")
@pytest.mark.parametrize(
    "case",
    [make_pytest_param(c, scope="2d_gpu") for c in STRUCTURED_2D_CASES],
)
def test_parity_2d_gpu(case: StructuredParityCase) -> None:
    """2D MF CPU == MF CUDA == CSR CUDA (FP64 1e-12, FP32 1e-5)."""
    _, model, _, _, _ = _prepare_2d(case)
    rtol = parity_rtol(case.precision)

    ref = solve_matrix_free(model, device="cpu", quiet=True)
    mf_gpu = solve_matrix_free(model, device="cuda", quiet=True)
    assert_result_parity(ref, mf_gpu, rtol=rtol, label=f"{case.case_id} mf_cpu vs mf_cuda")

    if case.integrator != "central_diff":
        csr_gpu = solve_explicit_csr(model, device="cuda", quiet=True)
        assert_result_parity(ref, csr_gpu, rtol=rtol, label=f"{case.case_id} mf_cpu vs csr_cuda")
