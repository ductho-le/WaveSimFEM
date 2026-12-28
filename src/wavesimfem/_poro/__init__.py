"""Unified Biot poroelasticity package for WaveSimFEM (2D/3D, layered/unstructured, CPU/CUDA/implicit)."""

from __future__ import annotations

from wavesimfem._poro.physics import (
    PORO_MODEL_FIELDS,
    PORO_REGION_KEYS,
    BiotBulkSpeeds,
    JKDPoleFit,
    biot_high_freq_speeds,
    compute_biot_bulk_speeds,
    eval_graded_poro_at_s,
    eval_poro_params_at_coords,
    fit_jkd_poles,
    normalize_poroelastic_region,
    resolve_pore_interface_spec,
    validate_observable_compatibility,
    validate_poro_config,
)

__all__ = [
    "PORO_MODEL_FIELDS",
    "PORO_REGION_KEYS",
    "BiotBulkSpeeds",
    "JKDPoleFit",
    "biot_high_freq_speeds",
    "compute_biot_bulk_speeds",
    "eval_graded_poro_at_s",
    "eval_poro_params_at_coords",
    "fit_jkd_poles",
    "normalize_poroelastic_region",
    "resolve_pore_interface_spec",
    "validate_observable_compatibility",
    "validate_poro_config",
]
