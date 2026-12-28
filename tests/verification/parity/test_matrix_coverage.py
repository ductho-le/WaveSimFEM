"""Meta-tests verifying pairwise covering-array completeness, independent validity, and helper soundness."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from tests.harness_3d import assert_convergence_order, assert_energy_monotone, assert_parity
from tests.verification.parity._matrix import (
    STRUCTURED_2D_CASES,
    STRUCTURED_3D_CASES,
    UNSTRUCTURED_HEX_CASES,
    StructuredParityCase,
    build_structured_config,
    is_valid_2d_combo,
    is_valid_3d_combo,
    is_valid_hex_combo,
)
from tests.verification.parity._runner import (
    assert_result_parity,
    compute_history_rel_error,
    synced_dt_and_duration_2d,
    synced_dt_and_duration_3d,
)
from tests.verification.parity.test_rejection_parity import REJECTION_CASES

# Independent phase/topology table (intentionally separate from _matrix._layer_stack_meta
# so pairwise validation is non-tautological).
_INDEP_LAYER_SPECS: dict[str, tuple[bool, bool, str, str, bool]] = {
    # layering: (has_solid, has_fluid, top_phase, bottom_phase, has_interface)
    "solid": (True, False, "solid", "solid", False),
    "fluid": (False, True, "fluid", "fluid", False),
    "coupled": (True, True, "fluid", "solid", True),
    "multi_solid_fluid": (True, True, "fluid", "solid", True),
    "multi_fluid_solid_fluid": (True, True, "fluid", "fluid", True),
}


def _indep_valid_2d(combo: Mapping[str, Any]) -> bool:
    has_s, has_f, top_p, bot_p, has_if = _INDEP_LAYER_SPECS[combo["layering"]]
    sk, face, obs, bc = combo["source_kind"], combo["face"], combo["observable"], combo["bc_set"]
    if (obs in ("displacement", "velocity") and not has_s) or (
        obs in ("pressure", "particle_velocity") and not has_f
    ):
        return False
    if sk == "acoustic_volume":
        if not has_f or face != "volume":
            return False
    elif sk == "traction":
        if not has_s or face == "volume":
            return False
        if (face == "top" and top_p != "solid") or (face == "bottom" and bot_p != "solid"):
            return False
        if face == "interface" and not has_if:
            return False
    else:
        if not has_f or face in ("volume", "interface"):
            return False
        if (face == "top" and top_p != "fluid") or (face == "bottom" and bot_p != "fluid"):
            return False
    return not (bc in ("fixed", "radiation") and not has_f)


def _indep_valid_3d(combo: Mapping[str, Any]) -> bool:
    has_s, has_f, top_p, bot_p, has_if = _INDEP_LAYER_SPECS[combo["layering"]]
    sk, face, prof = combo["source_kind"], combo["face"], combo["spatial_profile"]
    obs, bc = combo["observable"], combo["bc_set"]
    if (obs in ("displacement", "velocity") and not has_s) or (
        obs in ("pressure", "particle_velocity") and not has_f
    ):
        return False
    if sk == "acoustic_volume":
        if not has_f or face != "volume" or prof == "piston":
            return False
    elif sk == "traction":
        if not has_s or face == "volume":
            return False
        if (face == "top" and top_p != "solid") or (face == "bottom" and bot_p != "solid"):
            return False
        if face == "interface" and not has_if:
            return False
    else:
        if not has_f or face in ("volume", "interface"):
            return False
        if (face == "top" and top_p != "fluid") or (face == "bottom" and bot_p != "fluid"):
            return False
    if bc in ("periodic_x", "periodic_xz") and face in ("left", "right"):
        return False
    if bc in ("periodic_z", "periodic_xz") and face in ("back", "front"):
        return False
    if (bc == "roller" and not has_s) or (bc == "radiation" and not has_f):
        return False
    return not (
        combo["layering"] == "fluid"
        and sk == "acoustic_volume"
        and prof == "uniform"
        and obs == "particle_velocity"
        and bc in ("free", "periodic_x", "periodic_z", "periodic_xz")
    )


def _indep_valid_hex(combo: Mapping[str, Any]) -> bool:
    mk, sk, face = combo["mesh_kind"], combo["source_kind"], combo["face"]
    prof, obs, bc = combo["spatial_profile"], combo["observable"], combo["bc_set"]
    sphere = mk == "gmsh_sphere"
    has_s = mk not in ("warped_fluid", "warped_multi_fluid")
    has_f = mk not in ("warped_solid", "warped_multi_solid")
    if (obs in ("displacement", "velocity") and not has_s) or (
        obs in ("pressure", "particle_velocity") and not has_f
    ):
        return False
    if sk in ("body_force", "acoustic_volume"):
        if face != "volume" or prof == "piston":
            return False
        if (sk == "body_force" and not has_s) or (sk == "acoustic_volume" and not has_f):
            return False
    else:
        if face == "volume":
            return False
        if sphere:
            if face != "outer" or sk == "traction":
                return False
        else:
            if face == "outer":
                return False
            if sk == "traction":
                if not has_s:
                    return False
                if face == "top" and mk in ("warped_coupled", "gmsh_cavity", "warped_multi_fluid"):
                    return False
                if face == "bottom" and mk == "warped_multi_fluid":
                    return False
            else:
                if not has_f:
                    return False
                if face == "bottom" and mk in ("warped_coupled", "gmsh_cavity"):
                    return False
    if (bc == "roller" and not has_s) or (bc == "radiation" and not has_f):
        return False
    if sphere and bc in ("fixed", "roller"):
        return False
    return not (
        sphere and bc == "radiation" and sk in ("acoustic_pressure", "acoustic_normal_acceleration")
    )


def _assert_pairwise_coverage(
    factors: Sequence[tuple[str, Sequence[Any]]],
    is_valid: Callable[[dict[str, Any]], bool],
    indep_valid: Callable[[Mapping[str, Any]], bool],
    cases: Sequence[Any],
    extract: Callable[[Any], dict[str, Any]],
    *,
    label: str,
) -> None:
    names = [n for n, _ in factors]
    domains = [list(v) for _, v in factors]
    n_f = len(names)
    pair_indices = [(i, j) for i in range(n_f) for j in range(i + 1, n_f)]

    achievable: set[tuple[int, Any, int, Any]] = set()
    for tup in itertools.product(*domains):
        combo = dict(zip(names, tup, strict=True))
        v_mat = bool(is_valid(combo))
        v_ind = bool(indep_valid(combo))
        assert v_mat == v_ind, (
            f"[{label}] Independent validity mismatch on {combo}: matrix={v_mat} vs indep={v_ind}"
        )
        if v_ind:
            for i, j in pair_indices:
                achievable.add((i, tup[i], j, tup[j]))

    covered: set[tuple[int, Any, int, Any]] = set()
    for case in cases:
        d = extract(case)
        tup = tuple(d[n] for n in names)
        for i, j in pair_indices:
            covered.add((i, tup[i], j, tup[j]))

    missing = achievable - covered
    assert not missing, (
        f"[{label}] Missing {len(missing)}/{len(achievable)} achievable factor pairs"
    )


def test_pairwise_coverage_2d_3d_hex() -> None:
    """100% of achievable valid factor pairs are covered across 2D, 3D, and curved Hex3D catalogs."""
    _assert_pairwise_coverage(
        [
            (
                "layering",
                ["solid", "fluid", "coupled", "multi_solid_fluid", "multi_fluid_solid_fluid"],
            ),
            (
                "source_kind",
                [
                    "traction",
                    "acoustic_pressure",
                    "acoustic_normal_acceleration",
                    "acoustic_volume",
                ],
            ),
            ("face", ["top", "bottom", "left", "right", "interface", "volume"]),
            ("observable", ["displacement", "velocity", "pressure", "particle_velocity"]),
            ("bc_set", ["free", "fixed", "radiation"]),
            ("degree", [1, 2, 3, 4, 5]),
        ],
        is_valid_2d_combo,
        _indep_valid_2d,
        STRUCTURED_2D_CASES,
        lambda c: {
            "layering": c.layering,
            "source_kind": c.source_kind,
            "face": c.face,
            "observable": c.observable,
            "bc_set": c.bc_set,
            "degree": c.degree,
        },
        label="2D structured",
    )

    _assert_pairwise_coverage(
        [
            (
                "layering",
                ["solid", "fluid", "coupled", "multi_solid_fluid", "multi_fluid_solid_fluid"],
            ),
            (
                "source_kind",
                [
                    "traction",
                    "acoustic_pressure",
                    "acoustic_normal_acceleration",
                    "acoustic_volume",
                ],
            ),
            ("face", ["top", "bottom", "left", "right", "back", "front", "interface", "volume"]),
            ("spatial_profile", ["gaussian", "piston", "line_z", "uniform"]),
            ("observable", ["displacement", "velocity", "pressure", "particle_velocity"]),
            (
                "bc_set",
                ["free", "fixed", "roller", "periodic_x", "periodic_z", "periodic_xz", "radiation"],
            ),
            ("degree", [1, 2, 3, 4, 5]),
        ],
        is_valid_3d_combo,
        _indep_valid_3d,
        STRUCTURED_3D_CASES,
        lambda c: {
            "layering": c.layering,
            "source_kind": c.source_kind,
            "face": c.face,
            "spatial_profile": c.spatial_profile,
            "observable": c.observable,
            "bc_set": c.bc_set,
            "degree": c.degree,
        },
        label="3D structured",
    )

    _assert_pairwise_coverage(
        [
            (
                "mesh_kind",
                [
                    "warped_solid",
                    "warped_fluid",
                    "warped_coupled",
                    "warped_multi_solid",
                    "warped_multi_fluid",
                    "gmsh_cavity",
                    "gmsh_sphere",
                ],
            ),
            (
                "source_kind",
                [
                    "traction",
                    "body_force",
                    "acoustic_pressure",
                    "acoustic_normal_acceleration",
                    "acoustic_volume",
                ],
            ),
            ("face", ["top", "bottom", "left", "right", "back", "front", "outer", "volume"]),
            ("spatial_profile", ["gaussian", "piston", "uniform"]),
            ("observable", ["displacement", "velocity", "pressure", "particle_velocity"]),
            ("bc_set", ["free", "fixed", "roller", "radiation", "sponge"]),
            ("degree", [1, 2, 3, 4]),
        ],
        is_valid_hex_combo,
        _indep_valid_hex,
        UNSTRUCTURED_HEX_CASES,
        lambda c: {
            "mesh_kind": c.mesh_kind,
            "source_kind": c.source_kind,
            "face": c.face,
            "spatial_profile": c.spatial_profile,
            "observable": c.observable,
            "bc_set": c.bc_set,
            "degree": c.degree,
        },
        label="3D unstructured hex",
    )


def test_parity_matrix_size_and_slices() -> None:
    """Parity matrix meets target size (~600 cases), high-risk slice coverage, and CI budget."""
    total_unique = (
        len(STRUCTURED_2D_CASES)
        + len(STRUCTURED_3D_CASES)
        + len(UNSTRUCTURED_HEX_CASES)
        + len(REJECTION_CASES)
    )
    assert 550 <= total_unique <= 680, f"Unexpected total unique parity cases: {total_unique}"

    # Verify high-risk slices are substantially populated
    assert sum(1 for c in STRUCTURED_3D_CASES if "multilayer_sensors" in c.tags) >= 50
    assert sum(1 for c in STRUCTURED_3D_CASES if "lateral_piston" in c.tags) >= 70
    assert sum(1 for c in STRUCTURED_3D_CASES if "periodic" in c.tags) >= 60
    assert sum(1 for c in UNSTRUCTURED_HEX_CASES if c.source_region is not None) >= 20
    assert sum(1 for c in STRUCTURED_3D_CASES if c.check_uhex_flat) >= 12
    assert sum(1 for c in STRUCTURED_2D_CASES if c.step_bound == "certified") >= 3
    assert sum(1 for c in STRUCTURED_3D_CASES if c.step_bound == "certified") >= 10

    # Verify unique case IDs within every catalog
    for name, catalog in (
        ("2d", STRUCTURED_2D_CASES),
        ("3d", STRUCTURED_3D_CASES),
        ("hex", UNSTRUCTURED_HEX_CASES),
        ("reject", REJECTION_CASES),
    ):
        ids = [c.case_id for c in catalog]
        assert len(ids) == len(set(ids)), f"Duplicate case_id in {name} catalog"

    # Verify CI subset is strictly CPU-only (never slow) and ~40 cases
    ci_cases = [
        c
        for c in (
            *STRUCTURED_2D_CASES,
            *STRUCTURED_3D_CASES,
            *UNSTRUCTURED_HEX_CASES,
            *REJECTION_CASES,
        )
        if c.is_ci
    ]
    assert 35 <= len(ci_cases) <= 45, f"Expected ~40 CI parity cases, got {len(ci_cases)}"
    assert all(not c.is_slow for c in ci_cases), "CI parity cases must not be marked slow"


@pytest.mark.ci
def test_expanded_axes_pairwise_coverage_and_certified_subcycling() -> None:
    """Verify expanded catalog axes (precision, integrator, step_bound) and live certified/subcycling runs."""
    from wavesimfem.matrix_free import (
        matrix_free_certified_bounds_3d,
        matrix_free_gershgorin_bounds,
        matrix_free_gershgorin_bounds_3d,
        matrix_free_lanczos_bounds,
        run_local_mpi_3d,
        solve_matrix_free,
    )
    from wavesimfem.solvers import build_problem, solve_explicit_csr

    # Expanded axes presence in 2D and 3D catalogs
    assert {c.precision for c in STRUCTURED_2D_CASES} == {"double", "single"}
    assert {c.integrator for c in STRUCTURED_2D_CASES} == {"rk4", "rkl2_split", "central_diff"}
    assert {c.quadrature for c in STRUCTURED_2D_CASES} == {"exact", "gll"}
    assert {c.step_bound for c in STRUCTURED_2D_CASES} == {"gershgorin", "certified"}
    assert {c.precision for c in STRUCTURED_3D_CASES} == {"double", "single"}
    assert {c.integrator for c in STRUCTURED_3D_CASES} == {"rk4", "rkl2_split", "central_diff"}
    assert {c.step_bound for c in STRUCTURED_3D_CASES} == {"gershgorin", "certified"}

    # 1. Live 2D & 3D step_bound="certified" vs "gershgorin" parity + tighter stability bound
    case_2d_g = StructuredParityCase(
        case_id="cert_check_2d_g",
        dim=2,
        layering="coupled",
        source_kind="traction",
        face="bottom",
        spatial_profile="gaussian",
        observable="pressure",
        bc_set="radiation",
        degree=2,
        quadrature="gll",
        step_bound="gershgorin",
    )
    m2 = build_problem(build_structured_config(case_2d_g))
    b2_g = matrix_free_gershgorin_bounds(m2)
    b2_c = matrix_free_lanczos_bounds(m2)
    assert float(b2_c["dt_limit"]) >= float(b2_g["dt_limit"]) * (1.0 - 1e-9)
    dt2, dur2, sr2 = synced_dt_and_duration_2d(m2, n_steps=6, cfl=0.45)
    res2_g = solve_matrix_free(
        build_problem(build_structured_config(case_2d_g, dt=dt2, duration=dur2, sample_rate=sr2)),
        device="cpu",
        quiet=True,
    )
    case_2d_c = StructuredParityCase(
        case_id="cert_check_2d_c",
        dim=2,
        layering="coupled",
        source_kind="traction",
        face="bottom",
        spatial_profile="gaussian",
        observable="pressure",
        bc_set="radiation",
        degree=2,
        quadrature="gll",
        step_bound="certified",
    )
    res2_c = solve_matrix_free(
        build_problem(build_structured_config(case_2d_c, dt=dt2, duration=dur2, sample_rate=sr2)),
        device="cpu",
        quiet=True,
    )
    assert_result_parity(res2_g, res2_c, rtol=1e-12, label="2D certified vs gershgorin")

    case_3d_c = StructuredParityCase(
        case_id="cert_check_3d_c",
        dim=3,
        layering="coupled",
        source_kind="traction",
        face="bottom",
        spatial_profile="gaussian",
        observable="pressure",
        bc_set="free",
        degree=2,
        quadrature="gll",
        step_bound="certified",
    )
    m3 = build_problem(build_structured_config(case_3d_c))
    b3_g = matrix_free_gershgorin_bounds_3d(m3)
    b3_c = matrix_free_certified_bounds_3d(m3)
    assert float(b3_c["dt_limit"]) >= float(b3_g["dt_limit"]) * (1.0 - 1e-9)
    dt3, dur3, sr3 = synced_dt_and_duration_3d(m3, n_steps=4, cfl=0.45)
    cfg3_c = build_structured_config(case_3d_c, dt=dt3, duration=dur3, sample_rate=sr3)
    res3_mf = solve_matrix_free(build_problem(cfg3_c), device="cpu", quiet=True)
    res3_mpi = run_local_mpi_3d(cfg3_c, mpi_grid=(2, 2), device="cpu", quiet=True)
    assert_result_parity(res3_mf, res3_mpi, rtol=1e-12, label="3D certified mf vs mpi_2x2")

    # 2. Live subcycling wiring & execution via StructuredParityCase -> build_structured_config
    case_sub = StructuredParityCase(
        case_id="subcycle_check_2d",
        dim=2,
        layering="coupled",
        source_kind="traction",
        face="bottom",
        spatial_profile="gaussian",
        observable="displacement",
        bc_set="free",
        degree=2,
        quadrature="gll",
        subcycling=2,
    )
    cfg_sub = build_structured_config(case_sub, dt=dt2, duration=dur2, sample_rate=sr2)
    assert cfg_sub["subcycling"] == 2
    m_sub = build_problem(cfg_sub)
    res_sub_mf = solve_matrix_free(m_sub, device="cpu", quiet=True)
    res_sub_csr = solve_explicit_csr(m_sub, device="cpu", quiet=True)
    _, pk_mf = compute_history_rel_error(res_sub_mf, res_sub_mf)
    _, pk_csr = compute_history_rel_error(res_sub_csr, res_sub_csr)
    assert pk_mf > 0.0 and pk_csr > 0.0


@pytest.mark.ci
def test_comparison_helpers_reject_weak_flip_renames_and_degenerate_inputs() -> None:
    """QA-F004 regression: _runner and harness_3d reject sign flips, key renames, bad units, and vacuous inputs."""
    t = np.linspace(0.0, 1e-5, 16)
    strong = np.sin(np.linspace(0.1, 3.0, 16))[:, None]

    # 1. FP32 weak-component sign flip (4e-6 vs 1.0) must FAIL assert_result_parity(rtol=1e-5)
    weak_f32 = 4.0e-6 * strong
    ref_f32 = SimpleNamespace(
        n_steps=15,
        times=t,
        histories={"sensor_data_x": strong, "sensor_data_y": weak_f32},
        sensor_observable="displacement",
        sensor_units="m",
    )
    flip_f32 = SimpleNamespace(
        n_steps=15,
        times=t,
        histories={"sensor_data_x": strong, "sensor_data_y": -weak_f32},
        sensor_observable="displacement",
        sensor_units="m",
    )
    with pytest.raises(AssertionError, match="Per-channel parity failure"):
        assert_result_parity(ref_f32, flip_f32, rtol=1e-5, label="fp32_weak_flip")

    # 2. FP64 weak-component sign flip (4e-13 vs 1.0) must FAIL assert_result_parity(rtol=1e-12)
    weak_f64 = 4.0e-13 * strong
    ref_f64 = SimpleNamespace(
        n_steps=15,
        times=t,
        histories={"sensor_data_x": strong, "sensor_data_y": weak_f64},
        sensor_observable="displacement",
        sensor_units="m",
    )
    flip_f64 = SimpleNamespace(
        n_steps=15,
        times=t,
        histories={"sensor_data_x": strong, "sensor_data_y": -weak_f64},
        sensor_observable="displacement",
        sensor_units="m",
    )
    with pytest.raises(AssertionError, match="Per-channel parity failure"):
        assert_result_parity(ref_f64, flip_f64, rtol=1e-12, label="fp64_weak_flip")

    # 3. Genuine symmetry-zero channel with tiny machine-epsilon roundoff still PASSES
    sym_ref = SimpleNamespace(
        n_steps=15,
        times=t,
        histories={"sensor_data_x": strong, "sensor_data_z": np.zeros_like(strong)},
        sensor_observable="displacement",
        sensor_units="m",
    )
    sym_cand = SimpleNamespace(
        n_steps=15,
        times=t,
        histories={"sensor_data_x": strong, "sensor_data_z": 1e-15 * strong},
        sensor_observable="displacement",
        sensor_units="m",
    )
    assert assert_result_parity(sym_ref, sym_cand, rtol=1e-12, label="sym_zero_ok") <= 1e-12

    # 4. Renamed channel dict keys must FAIL
    renamed = SimpleNamespace(
        n_steps=15,
        times=t,
        histories={"sensor_data_a": strong, "sensor_data_b": weak_f64},
        sensor_observable="displacement",
        sensor_units="m",
    )
    with pytest.raises(AssertionError, match="History channel keys mismatch"):
        compute_history_rel_error(ref_f64, renamed)

    # 5. Mismatched sensor_units / sensor_observable metadata must FAIL
    bad_units = SimpleNamespace(
        n_steps=15,
        times=t,
        histories={"sensor_data_x": strong, "sensor_data_y": weak_f64},
        sensor_observable="displacement",
        sensor_units="m/s",
    )
    with pytest.raises(AssertionError, match="Sensor metadata mismatch"):
        assert_result_parity(ref_f64, bad_units, rtol=1e-12, label="bad_units")

    # 6. harness_3d: empty array, all-zero ref, negative energy, and 2-point convergence fit rejected
    with pytest.raises(AssertionError, match="Empty array"):
        assert_parity(np.array([]), np.array([]))
    with pytest.raises(AssertionError, match="identically zero"):
        assert_parity(np.zeros(4), np.zeros(4))
    assert assert_parity(np.zeros(4), np.zeros(4), allow_zero=True) == 0.0

    with pytest.raises(AssertionError, match="negative"):
        assert_energy_monotone([1.0, 0.5, -0.333])

    with pytest.raises(ValueError, match="length >= 3"):
        assert_convergence_order([0.5, 0.25], [1e-1, 2.5e-2], 2.0)
    with pytest.raises(AssertionError, match="max_final_err"):
        assert_convergence_order([0.5, 0.25, 0.125], [0.8, 0.2, 0.05], 2.0, max_final_err=1e-2)
