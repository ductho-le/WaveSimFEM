"""Meta-tests verifying pairwise covering-array completeness and parity matrix invariants."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import Any

from tests.verification.parity._matrix import (
    STRUCTURED_2D_CASES,
    STRUCTURED_3D_CASES,
    UNSTRUCTURED_HEX_CASES,
    is_valid_2d_combo,
    is_valid_3d_combo,
    is_valid_hex_combo,
)
from tests.verification.parity.test_rejection_parity import REJECTION_CASES


def _assert_pairwise_coverage(
    factors: Sequence[tuple[str, Sequence[Any]]],
    is_valid: Callable[[dict[str, Any]], bool],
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
        if is_valid(combo):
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
