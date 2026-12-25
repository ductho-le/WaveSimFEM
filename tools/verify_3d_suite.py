#!/usr/bin/env python3
"""Automated 3-tier 3D Verification & Validation (V&V) suite runner for WaveSimFEM v1.5.0.

Tiers
-----
  0 : Fast algebraic, geometric, VTK permutation, and Faran unitarity invariants (< 5 s).
  1 : Cross-engine parity (CPU == CUDA Graphs), symmetry, Proposition 1/2 bounds,
      3D implicit escalation, and 3D autograd gradchecks (< 2 min).
  2 : Zero-free-parameter 3D analytical physics benchmarks and shipped 3D examples
      (@pytest.mark.slow): cubic cavity superconvergence, 3D monopole Green's function,
      3D CFRP slowness, 3D Faran elastic sphere (Tet15 & O-grid Hex27), 3D spreading-
      compensated attenuation, and end-to-end 3D example CLI runs.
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
    ],
    "2": [
        "tests/solvers/test_3d_structured_sem.py",
        "tests/solvers/test_3d_unstructured.py",
        "tests/solvers/test_3d_scattering_faran.py",
        "tests/postprocess/test_3d_postprocessing.py",
        "tests/solvers/test_examples.py::test_shipped_3d_example_runs_end_to_end",
    ],
}


def run_tier(tier: str, extra_args: list[str]) -> int:
    cmd = [sys.executable, "-m", "pytest", "-v"]
    if tier == "0":
        cmd.extend(TIER_TARGETS["0"])
    elif tier == "1":
        cmd.extend(["-m", "not slow", *TIER_TARGETS["1"]])
    elif tier == "2":
        cmd.extend(["-m", "slow", *TIER_TARGETS["2"]])
    else:
        raise ValueError(f"Unknown tier {tier!r}")
    cmd.extend(extra_args)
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
