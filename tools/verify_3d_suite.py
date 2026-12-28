#!/usr/bin/env python3
"""Automated 3-tier 3D Verification & Validation (V&V) suite runner for WaveSimFEM v1.5.5.

Tiers
-----
  0 : Fast algebraic, geometric, property, compatibility, VTK permutation, and Faran
      unitarity invariants (< 10 s).
  1 : Cross-engine parity (CPU == CUDA Graphs, 3D structured, curved Hex3D, rejection),
      symmetry, Proposition 1/2 bounds, 3D implicit escalation, golden regression, and
      3D autograd/adjoint gradchecks.
  2 : Zero-free-parameter 3D analytical physics benchmarks, independent physics oracles,
      and shipped 3D examples (@pytest.mark.slow).
"""

from __future__ import annotations

import argparse
import subprocess
import sys

TIER_TARGETS: dict[str, list[str]] = {
    "0": [
        "tests/unit/test_3d_constitutive_config.py",
        "tests/solvers/test_3d_unstructured.py::test_v02_tet15_basis_curved_invariance_and_conical_quadrature",
        "tests/solvers/test_3d_unstructured.py::test_v03_3d_vtu_node_bijection_and_permutations",
        "tests/solvers/test_3d_scattering_faran.py::test_v04_faran_sphere_unitarity_and_small_ka_stability",
        "tests/solvers/test_3d_scattering_faran.py::test_v04_faran_sphere_rigid_limit_form_function_and_3d_baseline",
        "tests/verification/property/test_constitutive_bond.py",
        "tests/verification/property/test_coloring.py",
        "tests/verification/property/test_certified_bounds.py",
        "tests/verification/property/test_operator_symmetry_nullspace.py",
        "tests/verification/property/test_rk4_energy_scaling.py",
        "tests/verification/parity/test_matrix_coverage.py",
        "tests/verification/test_compat.py",
    ],
    "1": [
        "tests/solvers/test_3d_structured_sem.py",
        "tests/solvers/test_3d_unstructured.py",
        "tests/solvers/test_3d_unstructured_hex_mf.py",
        "tests/solvers/test_3d_implicit.py",
        "tests/solvers/test_3d_autograd.py",
        "tests/solvers/test_3d_mf_adjoint.py",
        "tests/solvers/test_3d_mpi.py",
        "tests/postprocess/test_3d_postprocessing.py",
        "tests/verification/parity/test_parity_3d.py",
        "tests/verification/parity/test_parity_hex3d.py",
        "tests/verification/parity/test_rejection_parity.py",
        "tests/verification/gradients/test_csr_3d_structured_gradients.py",
        "tests/verification/gradients/test_matrix_free_3d_gradients.py",
        "tests/verification/gradients/test_unstructured_gradients.py",
        "tests/verification/test_golden.py",
    ],
    "2": [
        "tests/solvers/test_3d_structured_sem.py",
        "tests/solvers/test_3d_unstructured.py",
        "tests/solvers/test_3d_scattering_faran.py",
        "tests/postprocess/test_3d_postprocessing.py",
        "tests/solvers/test_examples.py::test_shipped_3d_example_runs_end_to_end",
        "tests/verification/oracles/test_oracle_cavity_modes.py",
        "tests/verification/oracles/test_oracle_faran.py",
        "tests/verification/oracles/test_oracle_lamb_sh.py",
        "tests/verification/oracles/test_oracle_monopole_3d.py",
        "tests/verification/oracles/test_oracle_rayleigh.py",
        "tests/verification/test_independent_references.py",
    ],
}

TIER_BASE_MARKERS: dict[str, str | None] = {
    "0": None,
    "1": "not slow",
    "2": "slow",
}


def _extract_user_marker(extra_args: list[str]) -> tuple[str | None, list[str]]:
    """Extract and combine any ``-m <expr>`` / ``-m=<expr>`` options from ``extra_args``."""
    user_marks: list[str] = []
    remaining: list[str] = []
    i = 0
    while i < len(extra_args):
        arg = extra_args[i]
        if arg == "-m" and i + 1 < len(extra_args):
            user_marks.append(extra_args[i + 1])
            i += 2
        elif arg.startswith("-m="):
            user_marks.append(arg[3:])
            i += 1
        elif arg.startswith("-m") and len(arg) > 2:
            user_marks.append(arg[2:])
            i += 1
        else:
            remaining.append(arg)
            i += 1
    if not user_marks:
        return None, remaining
    combined = " and ".join(f"({expr})" for expr in user_marks)
    return combined, remaining


def build_tier_cmd(tier: str, extra_args: list[str]) -> list[str]:
    """Build the pytest command for ``tier``, composing any user ``-m`` filter safely."""
    if tier not in TIER_TARGETS:
        raise ValueError(f"Unknown tier {tier!r}")
    base_mark = TIER_BASE_MARKERS[tier]
    user_mark, passthrough = _extract_user_marker(extra_args)

    cmd = [sys.executable, "-m", "pytest", "-v"]
    if base_mark and user_mark:
        cmd.extend(["-m", f"({base_mark}) and ({user_mark})"])
    elif base_mark:
        cmd.extend(["-m", base_mark])
    elif user_mark:
        cmd.extend(["-m", user_mark])
    cmd.extend(TIER_TARGETS[tier])
    cmd.extend(passthrough)
    return cmd


def run_tier(tier: str, extra_args: list[str]) -> int:
    cmd = build_tier_cmd(tier, extra_args)
    print(f"\n=== Running WaveSimFEM 3D V&V Tier {tier} ===", flush=True)
    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tier",
        choices=["0", "1", "2", "all"],
        default="all",
        help="V&V tier to execute (default: all)",
    )
    args, extra = parser.parse_known_args(argv)
    tiers = ["0", "1", "2"] if args.tier == "all" else [args.tier]
    for t in tiers:
        rc = run_tier(t, extra)
        if rc != 0:
            return rc
    print("\nAll requested 3D V&V tiers PASSED.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
