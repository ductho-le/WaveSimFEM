"""WaveSimFEM: A differentiable, GPU-accelerated finite and spectral element framework for coupled acoustic, viscoelastic, and poroelastic wave modeling.

Public symbols are resolved lazily so that ``import wavesimfem`` remains fast
and optional GPU / plotting dependencies (CuPy, Matplotlib) are loaded only
when requested.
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
    # analysis
    "plot_full_analysis": "analysis",
    "plot_quick_overview": "analysis",
    "bandpass_filter": "analysis",
    # autograd
    "DifferentiableWaveSolver": "autograd",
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
    # constitutive_3d
    "bond_matrix": "constitutive_3d",
    "bunge_zxz_rotation_matrix": "constitutive_3d",
    "christoffel_matrix_3d": "constitutive_3d",
    "christoffel_speeds_3d": "constitutive_3d",
    "isotropic_voigt_3d": "constitutive_3d",
    "lame_voigt_3d": "constitutive_3d",
    "mandel_speed_bounds_3d": "constitutive_3d",
    "parse_voigt_3d": "constitutive_3d",
    "rotate_voigt_3d": "constitutive_3d",
    "rotation_matrix_y": "constitutive_3d",
    # device
    "DeviceInfo": "device",
    "DeviceUnavailableError": "device",
    "detect_available_devices": "device",
    "select_device": "device",
    # errors
    "BackendUnavailableError": "errors",
    "ConfigError": "errors",
    "ConvergenceError": "errors",
    "MPIError": "errors",
    "MeshError": "errors",
    "NonFiniteStateError": "errors",
    "StabilityBoundError": "errors",
    "WaveSimFEMError": "errors",
    # implicit
    "ImplicitNewmarkStepper": "implicit",
    # lamb
    "separate_fundamentals": "lamb",
    "sh_dispersion_curves": "lamb",
    "sh_group_velocity": "lamb",
    "sh_phase_velocity": "lamb",
    "sh_wavenumber": "lamb",
    "write_lamb_report": "lamb",
    # lts
    "LTSPartition": "lts",
    # materials
    "compute_rayleigh_speed": "materials",
    "preflight_estimate": "materials",
    "structure_from_config": "materials",
    # matrix_free
    "CartesianDecomp3D": "matrix_free",
    "LocalMPIComm": "matrix_free",
    "MatrixFreeAcousticResult": "matrix_free",
    "MatrixFreeAdjoint3D": "matrix_free",
    "MatrixFreeCPUExecutor3D": "matrix_free",
    "MatrixFreeCUDAExecutor3D": "matrix_free",
    "MatrixFreeSolveResult": "matrix_free",
    "ParallelStructuredVTKWriter": "matrix_free",
    "StructuredWaveModel": "matrix_free",
    "StructuredWaveModel3D": "matrix_free",
    "UnstructuredHexModel3D": "matrix_free",
    "build_local_submodel_3d": "matrix_free",
    "build_matrix_free_model": "matrix_free",
    "build_matrix_free_model_3d": "matrix_free",
    "build_unstructured_hex_model_3d": "matrix_free",
    "matrix_free_certified_bounds_3d": "matrix_free",
    "matrix_free_gershgorin_bounds": "matrix_free",
    "matrix_free_gershgorin_bounds_3d": "matrix_free",
    "matrix_free_lanczos_bounds": "matrix_free",
    "run_batched_sweep": "matrix_free",
    "run_local_mpi_3d": "matrix_free",
    "run_matrix_free_simulation": "matrix_free",
    "solve_matrix_free": "matrix_free",
    "solve_matrix_free_mpi_3d": "matrix_free",
    "solve_unstructured_hex_3d": "matrix_free",
    "unstructured_hex3d_bounds": "matrix_free",
    # numerics
    "RK4_STABILITY_RADIUS": "numerics",
    "dispersion_spectrum": "numerics",
    "operator_bound": "numerics",
    "rk4_step": "numerics",
    "time_grid": "numerics",
    "validate_tensor": "numerics",
    # reporting
    "set_verbosity": "reporting",
    # solvers
    "AcousticSolveResult": "solvers",
    "SolveResult": "solvers",
    "build_problem": "solvers",
    "run_simulation": "solvers",
    "solve_explicit": "solvers",
    "solve_explicit_csr": "solvers",
    "solve_implicit": "solvers",
    # solvers_gpu
    "integrate_coupled_explicit_rk4": "solvers_gpu",
    "integrate_explicit_rk4": "solvers_gpu",
    "solve_explicit_rk4_device": "solvers_gpu",
    # sources
    "SOURCE_TYPES": "sources",
    "ricker": "sources",
    "source_signal": "sources",
    "tone_burst": "sources",
    # scattering
    "faran_cylinder_modal_coefficients": "scattering",
    "faran_form_function": "scattering",
    "faran_sphere_form_function": "scattering",
    "faran_sphere_modal_coefficients": "scattering",
    "faran_transient_monopole_pressure": "scattering",
    "faran_transient_sphere_monopole_pressure": "scattering",
    "polar_directivity": "scattering",
    "rigid_cylinder_modal_coefficients": "scattering",
    "rigid_sphere_modal_coefficients": "scattering",
    "subtract_baseline": "scattering",
    # sparse_ops
    "SparseWaveOperators": "sparse_ops",
    "assemble_sparse_operators": "sparse_ops",
    "coupled_bounds_from_sparse": "sparse_ops",
    "coupled_lanczos_bounds_from_sparse": "sparse_ops",
    "node_coordinates": "sparse_ops",
    # unstructured / irregular 2D & 3D domains
    "IrregularGeometrySpec": "geometry_spec",
    "UnstructuredMesh": "meshing",
    "UnstructuredWaveModel": "unstructured_ops",
    "assemble_unstructured_operators": "unstructured_ops",
    "assemble_unstructured_operators_3d": "unstructured_ops_3d",
    "build_cad_mesh": "meshing",
    "build_cylinder_in_fluid_mesh": "meshing",
    "build_irregular_cavity_3d_mesh": "meshing",
    "build_irregular_cavity_mesh": "meshing",
    "build_plate_with_defect_3d_mesh": "meshing",
    "build_plate_with_defect_mesh": "meshing",
    "build_sphere_in_fluid_mesh": "meshing",
    "build_unstructured_model": "unstructured_ops",
    "build_unstructured_model_3d": "unstructured_ops_3d",
    "inspect_mesh": "meshing",
    "load_msh": "meshing",
    # storage
    "ArchiveRecord": "storage",
    "read_archive": "storage",
    # structure_analysis
    "reference_dispersion": "structure_analysis",
    "structure_profile": "structure_analysis",
    # units
    "parse_quantity": "units",
    # vtk_export
    "StructuredVTKWriter": "vtk_export",
    "UnstructuredVTKWriter": "vtk_export",
    "read_vtr_file": "vtk_export",
    "read_vtu_file": "vtk_export",
    # wave_reports
    "write_structure_report": "wave_reports",
    # wave_spectra
    "phase_velocity_spectrum": "wave_spectra",
    "polarization_spectrum": "wave_spectra",
    "polarization_spectrum_3d": "wave_spectra",
    "slowness_spectrum_3d": "wave_spectra",
}

__all__ = [
    "RK4_STABILITY_RADIUS",
    "SOURCE_TYPES",
    "AcousticSolveResult",
    "ArchiveRecord",
    "BackendUnavailableError",
    "CartesianDecomp3D",
    "ConfigError",
    "ConvergenceError",
    "DeviceInfo",
    "DeviceUnavailableError",
    "DifferentiableWaveSolver",
    "ImplicitNewmarkStepper",
    "IrregularGeometrySpec",
    "LTSPartition",
    "LocalMPIComm",
    "MPIError",
    "MatrixFreeAcousticResult",
    "MatrixFreeAdjoint3D",
    "MatrixFreeCPUExecutor3D",
    "MatrixFreeCUDAExecutor3D",
    "MatrixFreeSolveResult",
    "MeshError",
    "NonFiniteStateError",
    "ParallelStructuredVTKWriter",
    "SolveResult",
    "SparseWaveOperators",
    "StabilityBoundError",
    "StructuredVTKWriter",
    "StructuredWaveModel",
    "StructuredWaveModel3D",
    "UnstructuredHexModel3D",
    "UnstructuredMesh",
    "UnstructuredVTKWriter",
    "UnstructuredWaveModel",
    "WaveSimFEMError",
    "__version__",
    "assemble_sparse_operators",
    "assemble_unstructured_operators",
    "assemble_unstructured_operators_3d",
    "bandpass_filter",
    "bond_matrix",
    "build_cad_mesh",
    "build_cylinder_in_fluid_mesh",
    "build_irregular_cavity_3d_mesh",
    "build_irregular_cavity_mesh",
    "build_local_submodel_3d",
    "build_matrix_free_model",
    "build_matrix_free_model_3d",
    "build_plate_with_defect_3d_mesh",
    "build_plate_with_defect_mesh",
    "build_problem",
    "build_sphere_in_fluid_mesh",
    "build_unstructured_hex_model_3d",
    "build_unstructured_model",
    "build_unstructured_model_3d",
    "bunge_zxz_rotation_matrix",
    "christoffel_matrix_3d",
    "christoffel_speeds_3d",
    "compute_rayleigh_speed",
    "coupled_bounds_from_sparse",
    "coupled_lanczos_bounds_from_sparse",
    "detect_available_devices",
    "dispersion_spectrum",
    "dump_config",
    "faran_cylinder_modal_coefficients",
    "faran_form_function",
    "faran_sphere_form_function",
    "faran_sphere_modal_coefficients",
    "faran_transient_monopole_pressure",
    "faran_transient_sphere_monopole_pressure",
    "flatten_config",
    "generate_template_config",
    "inspect_mesh",
    "integrate_coupled_explicit_rk4",
    "integrate_explicit_rk4",
    "isotropic_voigt_3d",
    "lame_voigt_3d",
    "load_config",
    "load_msh",
    "mandel_speed_bounds_3d",
    "matrix_free_certified_bounds_3d",
    "matrix_free_gershgorin_bounds",
    "matrix_free_gershgorin_bounds_3d",
    "matrix_free_lanczos_bounds",
    "measure_packets",
    "node_coordinates",
    "operator_bound",
    "parse_and_resolve_config",
    "parse_quantity",
    "parse_voigt_3d",
    "phase_velocity_spectrum",
    "plot_full_analysis",
    "plot_quick_overview",
    "polar_directivity",
    "polarization_spectrum",
    "polarization_spectrum_3d",
    "preflight_estimate",
    "read_archive",
    "read_vtr_file",
    "read_vtu_file",
    "reference_dispersion",
    "resolve_and_apply_config",
    "ricker",
    "rigid_cylinder_modal_coefficients",
    "rigid_sphere_modal_coefficients",
    "rk4_step",
    "rotate_voigt_3d",
    "rotation_matrix_y",
    "run_batched_sweep",
    "run_local_mpi_3d",
    "run_matrix_free_simulation",
    "run_simulation",
    "select_device",
    "separate_fundamentals",
    "set_verbosity",
    "sh_dispersion_curves",
    "sh_group_velocity",
    "sh_phase_velocity",
    "sh_wavenumber",
    "slowness_spectrum_3d",
    "solve_explicit",
    "solve_explicit_csr",
    "solve_explicit_rk4_device",
    "solve_implicit",
    "solve_matrix_free",
    "solve_matrix_free_mpi_3d",
    "solve_unstructured_hex_3d",
    "source_signal",
    "structure_from_config",
    "structure_profile",
    "subtract_baseline",
    "time_grid",
    "tone_burst",
    "unstructured_hex3d_bounds",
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
    from wavesimfem.analysis import bandpass_filter, plot_full_analysis, plot_quick_overview
    from wavesimfem.autograd import DifferentiableWaveSolver
    from wavesimfem.characterisation import measure_packets, write_characterisation
    from wavesimfem.config import (
        dump_config,
        flatten_config,
        generate_template_config,
        load_config,
        parse_and_resolve_config,
        resolve_and_apply_config,
    )
    from wavesimfem.constitutive_3d import (
        bond_matrix,
        bunge_zxz_rotation_matrix,
        christoffel_matrix_3d,
        christoffel_speeds_3d,
        isotropic_voigt_3d,
        lame_voigt_3d,
        mandel_speed_bounds_3d,
        parse_voigt_3d,
        rotate_voigt_3d,
        rotation_matrix_y,
    )
    from wavesimfem.device import (
        DeviceInfo,
        DeviceUnavailableError,
        detect_available_devices,
        select_device,
    )
    from wavesimfem.errors import (
        BackendUnavailableError,
        ConfigError,
        ConvergenceError,
        MeshError,
        MPIError,
        NonFiniteStateError,
        StabilityBoundError,
        WaveSimFEMError,
    )
    from wavesimfem.geometry_spec import IrregularGeometrySpec
    from wavesimfem.implicit import ImplicitNewmarkStepper
    from wavesimfem.lamb import (
        separate_fundamentals,
        sh_dispersion_curves,
        sh_group_velocity,
        sh_phase_velocity,
        sh_wavenumber,
        write_lamb_report,
    )
    from wavesimfem.lts import LTSPartition
    from wavesimfem.materials import (
        compute_rayleigh_speed,
        preflight_estimate,
        structure_from_config,
    )
    from wavesimfem.matrix_free import (
        CartesianDecomp3D,
        LocalMPIComm,
        MatrixFreeAcousticResult,
        MatrixFreeAdjoint3D,
        MatrixFreeCPUExecutor3D,
        MatrixFreeCUDAExecutor3D,
        MatrixFreeSolveResult,
        ParallelStructuredVTKWriter,
        StructuredWaveModel,
        StructuredWaveModel3D,
        UnstructuredHexModel3D,
        build_local_submodel_3d,
        build_matrix_free_model,
        build_matrix_free_model_3d,
        build_unstructured_hex_model_3d,
        matrix_free_certified_bounds_3d,
        matrix_free_gershgorin_bounds,
        matrix_free_gershgorin_bounds_3d,
        matrix_free_lanczos_bounds,
        run_batched_sweep,
        run_local_mpi_3d,
        run_matrix_free_simulation,
        solve_matrix_free,
        solve_matrix_free_mpi_3d,
        solve_unstructured_hex_3d,
        unstructured_hex3d_bounds,
    )
    from wavesimfem.meshing import (
        UnstructuredMesh,
        build_cad_mesh,
        build_cylinder_in_fluid_mesh,
        build_irregular_cavity_3d_mesh,
        build_irregular_cavity_mesh,
        build_plate_with_defect_3d_mesh,
        build_plate_with_defect_mesh,
        build_sphere_in_fluid_mesh,
        inspect_mesh,
        load_msh,
    )
    from wavesimfem.numerics import (
        RK4_STABILITY_RADIUS,
        dispersion_spectrum,
        operator_bound,
        rk4_step,
        time_grid,
        validate_tensor,
    )
    from wavesimfem.reporting import set_verbosity
    from wavesimfem.scattering import (
        faran_cylinder_modal_coefficients,
        faran_form_function,
        faran_sphere_form_function,
        faran_sphere_modal_coefficients,
        faran_transient_monopole_pressure,
        faran_transient_sphere_monopole_pressure,
        polar_directivity,
        rigid_cylinder_modal_coefficients,
        rigid_sphere_modal_coefficients,
        subtract_baseline,
    )
    from wavesimfem.solvers import (
        AcousticSolveResult,
        SolveResult,
        build_problem,
        run_simulation,
        solve_explicit,
        solve_explicit_csr,
        solve_implicit,
    )
    from wavesimfem.solvers_gpu import (
        integrate_coupled_explicit_rk4,
        integrate_explicit_rk4,
        solve_explicit_rk4_device,
    )
    from wavesimfem.sources import SOURCE_TYPES, ricker, source_signal, tone_burst
    from wavesimfem.sparse_ops import (
        SparseWaveOperators,
        assemble_sparse_operators,
        coupled_bounds_from_sparse,
        coupled_lanczos_bounds_from_sparse,
        node_coordinates,
    )
    from wavesimfem.storage import ArchiveRecord, read_archive
    from wavesimfem.structure_analysis import reference_dispersion, structure_profile
    from wavesimfem.units import parse_quantity
    from wavesimfem.unstructured_ops import (
        UnstructuredWaveModel,
        assemble_unstructured_operators,
        build_unstructured_model,
    )
    from wavesimfem.unstructured_ops_3d import (
        assemble_unstructured_operators_3d,
        build_unstructured_model_3d,
    )
    from wavesimfem.vtk_export import (
        StructuredVTKWriter,
        UnstructuredVTKWriter,
        read_vtr_file,
        read_vtu_file,
    )
    from wavesimfem.wave_reports import write_structure_report
    from wavesimfem.wave_spectra import (
        phase_velocity_spectrum,
        polarization_spectrum,
        polarization_spectrum_3d,
        slowness_spectrum_3d,
    )
