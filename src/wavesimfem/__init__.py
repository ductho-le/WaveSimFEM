"""WaveSimFEM: A GPU-accelerated finite element framework for acoustic and elastic wave propagation in layered media.

Public symbols are resolved lazily so that ``import wavesimfem`` (and
lightweight modules such as :mod:`wavesimfem.config`) do not pull in
DOLFINx, PETSc, or MPI until a FEM feature is actually used.
"""

from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

try:
    __version__ = version("wavesimfem")
except PackageNotFoundError:  # pragma: no cover - source tree without installation
    __version__ = "0.0.0+unknown"

# Public name -> defining submodule
_EXPORTS: dict[str, str] = {
    # acoustics
    "AcousticProblem": "acoustics",
    "AcousticSolveResult": "acoustics",
    "build_acoustic_problem": "acoustics",
    "run_acoustic_simulation": "acoustics",
    "solve_acoustic": "acoustics",
    # analysis
    "plot_full_analysis": "analysis",
    "plot_quick_overview": "analysis",
    "bandpass_filter": "analysis",
    # characterisation
    "measure_packets": "characterisation",
    "write_characterisation": "characterisation",
    # config
    "dump_config": "config",
    "flatten_config": "config",
    "generate_template_config": "config",
    "load_config": "config",
    "parse_and_resolve_config": "config",
    "resolve_and_apply_config": "config",
    # device
    "DeviceInfo": "device",
    "DeviceUnavailableError": "device",
    "detect_available_devices": "device",
    "select_device": "device",
    # lamb
    "separate_fundamentals": "lamb",
    "write_lamb_report": "lamb",
    # materials
    "compute_rayleigh_speed": "materials",
    "preflight_estimate": "materials",
    "structure_from_config": "materials",
    # matrix_free
    "MatrixFreeAcousticResult": "matrix_free",
    "MatrixFreeSolveResult": "matrix_free",
    "StructuredWaveModel": "matrix_free",
    "build_matrix_free_model": "matrix_free",
    "matrix_free_gershgorin_bounds": "matrix_free",
    "matrix_free_lanczos_bounds": "matrix_free",
    "run_batched_sweep": "matrix_free",
    "run_matrix_free_simulation": "matrix_free",
    "solve_matrix_free": "matrix_free",
    # numerics
    "PetscRK4": "numerics",
    "PointSensors": "numerics",
    "RK4_STABILITY_RADIUS": "numerics",
    "dispersion_spectrum": "numerics",
    "operator_bound": "numerics",
    "rk4_step": "numerics",
    "time_grid": "numerics",
    "validate_tensor": "numerics",
    # parallel
    "limit_threads_per_rank": "parallel",
    # reporting
    "set_verbosity": "reporting",
    # sources
    "SOURCE_TYPES": "sources",
    "ricker": "sources",
    "source_signal": "sources",
    "tone_burst": "sources",
    # structure_analysis
    "reference_dispersion": "structure_analysis",
    "structure_profile": "structure_analysis",
    # units
    "parse_quantity": "units",
    # solvers
    "run_simulation": "solvers",
    "build_problem": "solvers",
    "solve_explicit": "solvers",
    "solve_implicit": "solvers",
    # solvers_gpu
    "build_sensor_interpolation_matrix": "solvers_gpu",
    "integrate_explicit_rk4": "solvers_gpu",
    "solve_explicit_rk4_device": "solvers_gpu",
    # wave_reports
    "write_structure_report": "wave_reports",
    # wave_spectra
    "phase_velocity_spectrum": "wave_spectra",
    "polarization_spectrum": "wave_spectra",
}

__all__ = [
    "RK4_STABILITY_RADIUS",
    "SOURCE_TYPES",
    "AcousticProblem",
    "AcousticSolveResult",
    "DeviceInfo",
    "DeviceUnavailableError",
    "MatrixFreeAcousticResult",
    "MatrixFreeSolveResult",
    "PetscRK4",
    "PointSensors",
    "StructuredWaveModel",
    "__version__",
    "bandpass_filter",
    "build_acoustic_problem",
    "build_matrix_free_model",
    "build_problem",
    "build_sensor_interpolation_matrix",
    "compute_rayleigh_speed",
    "detect_available_devices",
    "dispersion_spectrum",
    "dump_config",
    "flatten_config",
    "generate_template_config",
    "integrate_explicit_rk4",
    "limit_threads_per_rank",
    "load_config",
    "matrix_free_gershgorin_bounds",
    "matrix_free_lanczos_bounds",
    "measure_packets",
    "operator_bound",
    "parse_and_resolve_config",
    "parse_quantity",
    "phase_velocity_spectrum",
    "plot_full_analysis",
    "plot_quick_overview",
    "polarization_spectrum",
    "preflight_estimate",
    "reference_dispersion",
    "resolve_and_apply_config",
    "ricker",
    "rk4_step",
    "run_acoustic_simulation",
    "run_batched_sweep",
    "run_matrix_free_simulation",
    "run_simulation",
    "select_device",
    "separate_fundamentals",
    "set_verbosity",
    "solve_acoustic",
    "solve_explicit",
    "solve_explicit_rk4_device",
    "solve_implicit",
    "solve_matrix_free",
    "source_signal",
    "structure_from_config",
    "structure_profile",
    "time_grid",
    "tone_burst",
    "validate_tensor",
    "write_characterisation",
    "write_lamb_report",
    "write_structure_report",
]


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{module_name}"), name)
    globals()[name] = value  # cache for subsequent lookups
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


if TYPE_CHECKING:  # pragma: no cover - static analysers only
    from wavesimfem.acoustics import (
        AcousticProblem,
        AcousticSolveResult,
        build_acoustic_problem,
        run_acoustic_simulation,
        solve_acoustic,
    )
    from wavesimfem.analysis import bandpass_filter, plot_full_analysis, plot_quick_overview
    from wavesimfem.characterisation import measure_packets, write_characterisation
    from wavesimfem.config import (
        dump_config,
        flatten_config,
        generate_template_config,
        load_config,
        parse_and_resolve_config,
        resolve_and_apply_config,
    )
    from wavesimfem.device import (
        DeviceInfo,
        DeviceUnavailableError,
        detect_available_devices,
        select_device,
    )
    from wavesimfem.lamb import separate_fundamentals, write_lamb_report
    from wavesimfem.materials import (
        compute_rayleigh_speed,
        preflight_estimate,
        structure_from_config,
    )
    from wavesimfem.matrix_free import (
        MatrixFreeAcousticResult,
        MatrixFreeSolveResult,
        StructuredWaveModel,
        build_matrix_free_model,
        matrix_free_gershgorin_bounds,
        matrix_free_lanczos_bounds,
        run_batched_sweep,
        run_matrix_free_simulation,
        solve_matrix_free,
    )
    from wavesimfem.numerics import (
        RK4_STABILITY_RADIUS,
        PetscRK4,
        PointSensors,
        dispersion_spectrum,
        operator_bound,
        rk4_step,
        time_grid,
        validate_tensor,
    )
    from wavesimfem.parallel import limit_threads_per_rank
    from wavesimfem.reporting import set_verbosity
    from wavesimfem.solvers import build_problem, run_simulation, solve_explicit, solve_implicit
    from wavesimfem.solvers_gpu import (
        build_sensor_interpolation_matrix,
        integrate_explicit_rk4,
        solve_explicit_rk4_device,
    )
    from wavesimfem.sources import SOURCE_TYPES, ricker, source_signal, tone_burst
    from wavesimfem.structure_analysis import reference_dispersion, structure_profile
    from wavesimfem.units import parse_quantity
    from wavesimfem.wave_reports import write_structure_report
    from wavesimfem.wave_spectra import phase_velocity_spectrum, polarization_spectrum
