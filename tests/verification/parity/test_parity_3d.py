"""Structured 3D cross-engine parity tests (MF CPU/CUDA, CSR CPU/CUDA, MPI 1x1/2x2/3x2, Flat UHex, Implicit)."""

from __future__ import annotations

from dataclasses import replace

import pytest
from tests.verification.parity._matrix import (
    STRUCTURED_3D_CASES,
    StructuredParityCase,
    build_flat_uhex_equiv,
    build_structured_config,
)
from tests.verification.parity._runner import (
    HAS_GPU,
    assert_implicit_crosscheck,
    assert_result_parity,
    make_pytest_param,
    parity_rtol,
    synced_dt_and_duration_3d,
)

from wavesimfem.geometry_spec import parse_irregular_spec
from wavesimfem.materials import structure_from_config
from wavesimfem.matrix_free import (
    build_unstructured_hex_model_3d,
    run_local_mpi_3d,
    solve_matrix_free,
    solve_unstructured_hex_3d,
    unstructured_hex3d_bounds,
)
from wavesimfem.solvers import build_problem, solve_explicit_csr, solve_implicit

# Documented looser tolerance for 2nd-order schemes (implicit Newmark-beta / central_diff)
# cross-checked against 4th-order RK4 at fine dt on 3D GLL grids.
IMPLICIT_CROSSCHECK_RTOL = 0.06
CENTRAL_DIFF_VS_RK4_RTOL = 0.06

# Curated GPU MPI subset covering high-risk features (multi-layer sensors, lateral pistons, periodic)
_GPU_MPI_CASES = tuple(
    c
    for c in STRUCTURED_3D_CASES
    if c.degree <= 3
    and c.integrator != "central_diff"
    and ("high_risk" in c.tags or c.precision == "single" or c.integrator == "rkl2_split")
)[:24]


def _prepare_3d(case: StructuredParityCase):
    cfg0 = build_structured_config(case)
    m0 = build_problem(cfg0)
    extra_lim = None
    if case.check_uhex_flat and case.degree <= 4:
        cfg_u0, mesh_u = build_flat_uhex_equiv(cfg0, m0)
        sum_u0 = structure_from_config(cfg_u0)
        spec_u0 = parse_irregular_spec(cfg_u0, list(sum_u0["all_regions"]))
        m_u0 = build_unstructured_hex_model_3d(cfg_u0, sum_u0, spec_u0, mesh_u)
        extra_lim = float(unstructured_hex3d_bounds(m_u0)["dt_limit"])
    n_steps = 4 if case.degree >= 3 else 5
    dt, dur, sr = synced_dt_and_duration_3d(m0, n_steps=n_steps, cfl=0.45, extra_dt_limit=extra_lim)
    cfg = build_structured_config(case, dt=dt, duration=dur, sample_rate=sr)
    model = build_problem(cfg)
    return cfg, model, dt, dur, sr


@pytest.mark.parametrize(
    "case",
    [make_pytest_param(c, scope="3d_cpu") for c in STRUCTURED_3D_CASES],
)
def test_parity_3d_cpu(case: StructuredParityCase) -> None:
    """3D MF CPU == CSR CPU (Q1-Q2) == MPI 1x1/2x2/3x2 == Flat UHex (compat) + Implicit cross-check."""
    cfg, model, dt, dur, _ = _prepare_3d(case)
    rtol = parity_rtol(case.precision)

    ref = solve_matrix_free(model, device="cpu", quiet=True)
    if case.integrator == "central_diff":
        # central_diff is a layered matrix-free integrator (CSR & MPI reject it); cross-check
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

    # 1. CSR CPU (3D CSR supports degree <= 2)
    if case.degree <= 2:
        csr = solve_explicit_csr(model, device="cpu", quiet=True)
        assert_result_parity(ref, csr, rtol=rtol, label=f"{case.case_id} mf_cpu vs csr_cpu")

    # 2. MPI LocalMPIComm 1x1, 2x2, and 3x2
    mpi_1x1 = run_local_mpi_3d(cfg, mpi_grid=(1, 1), device="cpu", quiet=True)
    assert_result_parity(ref, mpi_1x1, rtol=rtol, label=f"{case.case_id} mf_cpu vs mpi_1x1")

    mpi_2x2 = run_local_mpi_3d(cfg, mpi_grid=(2, 2), device="cpu", quiet=True)
    assert_result_parity(ref, mpi_2x2, rtol=rtol, label=f"{case.case_id} mf_cpu vs mpi_2x2")

    # Run 3x2 on all Q1-Q2 cases and deterministically across Q3-Q5 cases
    if case.degree <= 2 or (sum(ord(ch) for ch in case.case_id) % 3 == 0):
        mpi_3x2 = run_local_mpi_3d(cfg, mpi_grid=(3, 2), device="cpu", quiet=True)
        assert_result_parity(ref, mpi_3x2, rtol=rtol, label=f"{case.case_id} mf_cpu vs mpi_3x2")

    # 3. Flat-box curved-hex engine cross-check on compatible uniform non-periodic hex configs
    if case.check_uhex_flat and case.degree <= 4:
        cfg_u, mesh_u = build_flat_uhex_equiv(cfg, model)
        sum_u = structure_from_config(cfg_u)
        spec_u = parse_irregular_spec(cfg_u, list(sum_u["all_regions"]))
        m_u = build_unstructured_hex_model_3d(cfg_u, sum_u, spec_u, mesh_u)
        uhex = solve_unstructured_hex_3d(m_u, device="cpu", quiet=True)
        assert_result_parity(ref, uhex, rtol=rtol, label=f"{case.case_id} mf_cpu vs uhex_flat_cpu")

    # 4. Implicit Newmark cross-check at small dt (3D implicit supports degree <= 2).
    # Compare both explicit RK4 and implicit Newmark at the same fine dt_imp = dt / 8 so
    # leading-edge transient error is isolated cleanly to 2nd-order Newmark O((w*dt_imp)^2).
    if (
        case.check_implicit
        and case.degree <= 2
        and case.precision == "double"
        and case.integrator == "rk4"
    ):
        dt_imp = (dt / 8.0) * (1.0 + 1e-12)
        cfg_ref_fine = build_structured_config(
            case, dt=dt_imp, duration=dur, sample_rate=1.0 / dt_imp, solver_type="explicit"
        )
        cfg_imp = build_structured_config(
            case, dt=dt_imp, duration=dur, sample_rate=1.0 / dt_imp, solver_type="implicit"
        )
        ref_fine = solve_matrix_free(build_problem(cfg_ref_fine), device="cpu", quiet=True)
        imp = solve_implicit(build_problem(cfg_imp), device="cpu", quiet=True)
        assert_implicit_crosscheck(
            ref_fine,
            imp,
            rtol=IMPLICIT_CROSSCHECK_RTOL,
            label=f"{case.case_id} mf_cpu vs implicit",
        )


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_GPU, reason="CUDA GPU required")
@pytest.mark.parametrize(
    "case",
    [make_pytest_param(c, scope="3d_gpu") for c in STRUCTURED_3D_CASES],
)
def test_parity_3d_gpu(case: StructuredParityCase) -> None:
    """3D MF CPU == MF CUDA (Q1-Q5) == CSR CUDA (Q1-Q2) (FP64 1e-12, FP32 1e-5)."""
    _, model, _, _, _ = _prepare_3d(case)
    rtol = parity_rtol(case.precision)

    ref = solve_matrix_free(model, device="cpu", quiet=True)
    mf_gpu = solve_matrix_free(model, device="cuda", quiet=True)
    assert_result_parity(ref, mf_gpu, rtol=rtol, label=f"{case.case_id} mf_cpu vs mf_cuda")

    if case.degree <= 2 and case.integrator != "central_diff":
        csr_gpu = solve_explicit_csr(model, device="cuda", quiet=True)
        assert_result_parity(ref, csr_gpu, rtol=rtol, label=f"{case.case_id} mf_cpu vs csr_cuda")


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_GPU, reason="CUDA GPU required")
@pytest.mark.parametrize(
    "case",
    [make_pytest_param(c, scope="3d_mpi_gpu") for c in _GPU_MPI_CASES],
)
def test_parity_3d_mpi_gpu(case: StructuredParityCase) -> None:
    """3D MF CPU == MPI 2x2 CUDA on high-risk multi-layer, lateral-piston, and periodic cases."""
    cfg, model, _, _, _ = _prepare_3d(case)
    rtol = parity_rtol(case.precision)

    ref = solve_matrix_free(model, device="cpu", quiet=True)
    mpi_gpu = run_local_mpi_3d(cfg, mpi_grid=(2, 2), device="cuda", quiet=True)
    assert_result_parity(ref, mpi_gpu, rtol=rtol, label=f"{case.case_id} mf_cpu vs mpi_2x2_cuda")
