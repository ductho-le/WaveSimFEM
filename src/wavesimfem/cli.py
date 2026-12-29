"""Command-line interface and execution orchestration for WaveSimFEM."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from collections.abc import Sequence
from typing import Any, NoReturn

from wavesimfem import __version__
from wavesimfem.config import (
    generate_template_config,
    normalize_subcycling,
    parse_and_resolve_config,
)
from wavesimfem.device import DEVICE_CHOICES_HELP, DeviceUnavailableError
from wavesimfem.errors import WaveSimFEMError
from wavesimfem.materials import STRUCTURE_MODES, preflight_estimate
from wavesimfem.numerics import STEP_BOUNDS, normalize_step_bound
from wavesimfem.reporting import _scoped_verbosity, log, warn
from wavesimfem.units import parse_quantity


def __getattr__(name: str) -> Any:
    """Lazy accessors preserving ``cli.run_simulation``."""
    if name == "run_simulation":
        from wavesimfem.solvers import run_simulation as _run_simulation

        return _run_simulation
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_MISSING_CONFIG_MESSAGE = (
    "\n" + "=" * 70 + "\nERROR: Configuration file is required to run simulation.\n"
    "Please provide a YAML/TOML/JSON configuration file using:\n"
    "    wavesim -c configs/01_plate_aluminum_lamb.yaml\n\n"
    "Or generate a template configuration with:\n"
    "    wavesim --generate-config my_config.yaml\n" + "=" * 70 + "\n"
)

#: Exit status for invalid user input (unreadable or invalid configuration, missing files).
EXIT_USAGE = 2
#: Exit status when an explicitly requested compute device is unavailable.
EXIT_DEVICE_UNAVAILABLE = 3


def _exit_with_error(
    message: str,
    code: int,
    *,
    exc: BaseException | None = None,
    verbose: bool = False,
    mpi_comm: Any | None = None,
) -> NoReturn:
    """Report a user-facing error and exit; in verbose mode re-raise ``exc``."""
    if verbose and exc is not None:
        raise exc
    print(f"wavesim: error: {message}", file=sys.stderr)
    if mpi_comm is not None and int(mpi_comm.Get_size()) > 1:
        abort = getattr(mpi_comm, "Abort", None)
        if callable(abort):
            abort(code)
    sys.exit(code)


def _plotting_preflight_error(cfg: dict[str, Any]) -> str | None:
    """Check figure prerequisites before any solve."""
    if cfg["usetex"] is False:
        return None
    from wavesimfem.analysis import resolve_usetex

    try:
        resolve_usetex(cfg["usetex"])
    except (RuntimeError, ValueError) as exc:
        return str(exc)
    return None


def _frequency_arg(text: str) -> float:
    """Argparse type: SI number or quantity with a unit (``"2MHz"``), in Hz."""
    try:
        return parse_quantity(text, "frequency")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _normalized_choice(text: str) -> str:
    """Normalize hyphenated/mixed-case CLI choice values (e.g. ``matrix-free``)."""
    return text.lower().strip().replace("-", "_")


def _step_bound_choice(text: str) -> str:
    """Normalize ``--step-bound`` values, mapping the legacy ``lanczos`` alias to ``certified``."""
    try:
        return normalize_step_bound(text)
    except ValueError:
        return _normalized_choice(text)  # let argparse report the invalid choice


def _subcycling_arg(text: str) -> str | int:
    """Parse ``--subcycling`` values (``off``, ``auto``, or integer ``>= 2``)."""
    try:
        return normalize_subcycling(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def build_parser() -> argparse.ArgumentParser:
    """Construct the ``wavesim`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="wavesim",
        description=(
            "WaveSimFEM: A differentiable, GPU-accelerated finite and spectral element "
            "framework for coupled acoustic, viscoelastic, and poroelastic wave modeling"
        ),
        epilog="Options left unset fall back to the configuration file, then built-in defaults.",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Show program version and exit (combine with -v/--verbose for feature maturity status)",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default=None,
        help="Path to YAML, TOML, or JSON configuration file (REQUIRED to run simulation)",
    )
    parser.add_argument(
        "--generate-config",
        type=str,
        default=None,
        metavar="PATH",
        help="Generate a fully commented template YAML configuration file and exit",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow --generate-config to overwrite an existing file",
    )
    parser.add_argument(
        "--dimension",
        type=int,
        choices=[2, 3],
        default=None,
        help="Spatial dimension override (2 = plane-strain 2D, 3 = full 3D)",
    )
    parser.add_argument(
        "--solver",
        type=_normalized_choice,
        choices=["implicit", "explicit"],
        default=None,
        help="Time integration solver scheme override (explicit | implicit)",
    )
    parser.add_argument(
        "--implicit-solver",
        type=_normalized_choice,
        choices=["auto", "direct", "pcg", "minres", "gmres"],
        default=None,
        help="Implicit linear solver override (auto | direct | pcg | minres | gmres)",
    )
    parser.add_argument(
        "--implicit-precond",
        type=_normalized_choice,
        choices=["auto", "block_jacobi", "schur", "spilu", "amg"],
        default=None,
        help="Implicit preconditioner override (auto | block_jacobi | schur | spilu | amg)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help=f"Compute device for explicit and 3D implicit solvers ({DEVICE_CHOICES_HELP}). "
        "'auto' falls back to CPU; an explicit GPU request fails if unavailable",
    )
    parser.add_argument(
        "--precision",
        type=_normalized_choice,
        choices=["double", "single"],
        default=None,
        help="Floating point precision for the explicit solver (double | single)",
    )
    parser.add_argument(
        "--engine",
        type=_normalized_choice,
        choices=["auto", "matrix_free", "csr"],
        default=None,
        help="Explicit operator engine override (auto | matrix_free | csr)",
    )
    parser.add_argument(
        "--integrator",
        type=_normalized_choice,
        choices=["rk4", "central_diff", "rkl2_split"],
        default=None,
        help="Explicit time integrator override (rk4 | central_diff | rkl2_split)",
    )
    parser.add_argument(
        "--degree",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=None,
        help="Structured element polynomial degree override (1..5)",
    )
    parser.add_argument(
        "--quadrature",
        type=_normalized_choice,
        choices=["auto", "exact", "gll"],
        default=None,
        help="Structured element quadrature override (auto | exact | gll)",
    )
    parser.add_argument(
        "--rho-inf",
        type=float,
        default=None,
        help="Generalized-alpha spectral radius for implicit runs ([0, 1])",
    )
    parser.add_argument(
        "--step-bound",
        type=_step_bound_choice,
        choices=list(STEP_BOUNDS),
        default=None,
        help="Explicit stability bound method (gershgorin | certified; legacy alias: lanczos)",
    )
    parser.add_argument(
        "--record-energy",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable fluid energy diagnostics (overrides solver.record_energy)",
    )
    parser.add_argument(
        "--cuda-graphs",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable CUDA Graph capture on GPU matrix-free runs",
    )
    parser.add_argument(
        "--subcycling",
        type=_subcycling_arg,
        default=None,
        metavar="MODE",
        help="2-level LTS-RK4 local time stepping override (off | auto | N>=2)",
    )
    parser.add_argument(
        "--mpi",
        action="store_true",
        help="Run structured 3D explicit solve across MPI ranks (requires mpi4py; launch via mpiexec/mpirun)",
    )
    parser.add_argument(
        "--mpi-grid",
        type=str,
        default=None,
        metavar="GRID",
        help="3D MPI Cartesian decomposition override ('auto', 'PXxPZ', or 'PX,PZ')",
    )
    parser.add_argument(
        "--write-vtk",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Write native binary ParaView VTK (.vtr / .vtu / .pvd) wavefield snapshots",
    )
    parser.add_argument(
        "--vtk-mode",
        type=_normalized_choice,
        choices=["auto", "slices", "surface", "volume"],
        default=None,
        help="3D VTK output mode override (auto | slices | surface | volume)",
    )
    parser.add_argument(
        "--write-vtx",
        dest="write_vtx",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--structure-mode",
        choices=list(STRUCTURE_MODES),
        default=None,
        help="Structural configuration mode override",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory override for results and figures",
    )
    parser.add_argument(
        "--postprocess",
        type=str,
        default=None,
        metavar="NPZ",
        help="Path to existing sensor_data.npz file to run signal processing without simulation",
    )
    for flag, what, example in (
        ("--f-min", "minimum frequency", "0"),
        ("--f-max", "maximum frequency", "2MHz"),
        ("--k-min", "minimum wavenumber", "0"),
        ("--k-max", "maximum wavenumber", "3rad/mm"),
    ):
        parser.add_argument(
            flag,
            type=str,
            default=None,
            metavar="Q",
            help=f"Dispersion plot {what}; SI number (Hz, rad/m) or with a unit, e.g. {example}",
        )
    parser.add_argument(
        "--inspect-mesh",
        type=str,
        default=None,
        metavar="PATH",
        help="Inspect a 2D or 3D Gmsh .msh or CAD (.step/.iges/.brep) file and exit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print preflight mesh, DOF, time-step, and memory estimates, then exit "
        "(requires -c/--config)",
    )
    parser.add_argument(
        "--min-frequency",
        type=_frequency_arg,
        default=None,
        metavar="Q",
        help="Analysis/sizing lower frequency bound override; Hz or with a unit, e.g. 200kHz",
    )
    parser.add_argument(
        "--max-frequency",
        type=_frequency_arg,
        default=None,
        metavar="Q",
        help="Analysis/sampling band and implicit accuracy frequency; Hz or with a unit "
        "(defaults to 3*f_center; does not change the mesh)",
    )
    parser.add_argument(
        "--duration", type=float, default=None, help="Total simulation duration override [s]"
    )
    parser.add_argument("--dt", type=float, default=None, help="Maximum time-step override [s]")
    parser.add_argument(
        "--cfl", type=float, default=None, help="Courant-Friedrichs-Lewy (CFL) factor override"
    )
    parser.add_argument(
        "--no-postprocess",
        action="store_true",
        help="Disable automated post-processing and figure generation",
    )
    parser.add_argument(
        "--usetex",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable external LaTeX figure rendering (overrides output.usetex)",
    )
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument(
        "-q", "--quiet", action="store_true", help="Only print warnings and errors"
    )
    verbosity.add_argument(
        "-v", "--verbose", action="store_true", help="Print debug-level diagnostics"
    )
    return parser


def _format_verbose_version(prog: str) -> str:
    """Format version line plus feature maturity & optional-backend status table."""
    optional_pkgs = ("cupy", "torch", "gmsh", "mpi4py", "pyamg")
    present = [
        f"{pkg}={'yes' if importlib.util.find_spec(pkg) is not None else 'no'}"
        for pkg in optional_pkgs
    ]
    rows = [
        ("2D/3D structured layered explicit (Q1-Q5 MF & CSR, CPU/CUDA)", "Stable"),
        ("2D/3D unstructured irregular/CAD (Gmsh, CSR & curved-hex Q1-Q4 MF)", "Stable"),
        ("2D/3D Biot-JKD/JCA poroelasticity (layered & unstructured, CPU/CUDA)", "Stable"),
        ("Implicit Newmark / Generalized-alpha (SuperLU, PCG/MINRES, spilu, AMG)", "Stable"),
        (
            "Differentiable inverse / adjoint wave solvers (2D/3D elastic, acoustic & poro)",
            "Stable",
        ),
        ("LTS-RK4 subcycling & Strang RKL2-split damped explicit", "Stable"),
        ("Multi-GPU 3D domain-decomposed MPI (--mpi / CUDA-aware MPI)", "Experimental (HPC)"),
    ]
    lines = [
        f"{prog} {__version__}",
        "",
        "Feature Maturity Matrix:",
    ]
    col_w = max(len(name) for name, _ in rows)
    for name, status in rows:
        lines.append(f"  {name:<{col_w}}  {status}")
    lines.append("")
    lines.append("Optional backends: " + ", ".join(present))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """Parse command-line arguments and orchestrate simulation and post-processing."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        if args.verbose:
            print(_format_verbose_version(parser.prog))
        else:
            print(f"{parser.prog} {__version__}")
        sys.exit(0)
    scoped_level: str = "WARNING" if args.quiet else ("DEBUG" if args.verbose else "INFO")
    with _scoped_verbosity(scoped_level):
        if args.postprocess and args.no_postprocess:
            _exit_with_error(
                "--postprocess and --no-postprocess cannot be used together",
                EXIT_USAGE,
            )

        # Fast template generation path
        if args.generate_config:
            try:
                generate_template_config(args.generate_config, overwrite=args.force)
            except OSError as exc:
                _exit_with_error(
                    f"cannot write template configuration: {exc}",
                    EXIT_USAGE,
                    exc=exc,
                    verbose=args.verbose,
                )
            log(f"Template configuration file created: {args.generate_config}")
            return

        # Fast mesh/CAD inspection path
        if args.inspect_mesh:
            try:
                from wavesimfem.meshing import inspect_mesh

                info = inspect_mesh(args.inspect_mesh)
            except (ImportError, OSError, ValueError, RuntimeError) as exc:
                _exit_with_error(
                    f"cannot inspect mesh: {exc}", EXIT_USAGE, exc=exc, verbose=args.verbose
                )
            for k, v in info.items():
                log(f"  {k}: {v}")
            return

        # A configuration file is mandatory for simulation and dry runs
        if not args.config and (args.dry_run or not args.postprocess):
            if args.dry_run:
                parser.print_usage(sys.stderr)
                print("wavesim: error: --dry-run requires -c/--config", file=sys.stderr)
            else:
                parser.print_help()
                print(_MISSING_CONFIG_MESSAGE, file=sys.stderr)
            sys.exit(2 if args.dry_run else 1)

        if args.postprocess and args.dry_run:
            _exit_with_error(
                "--postprocess and --dry-run cannot be used together",
                EXIT_USAGE,
            )

        try:
            if args.config:
                cfg = parse_and_resolve_config(
                    config_path=args.config, args=args, validate_simulation=not args.postprocess
                )
            else:
                cfg = parse_and_resolve_config(custom_cfg={}, args=args, validate_simulation=False)
        except (OSError, ValueError, TypeError) as exc:
            _exit_with_error(
                f"invalid configuration: {exc}", EXIT_USAGE, exc=exc, verbose=args.verbose
            )

        will_postprocess = (
            bool(args.postprocess or cfg["run_postprocess"]) and not args.no_postprocess
        )
        is_layered = str(cfg.get("mesh_source", "layered")) == "layered"
        if will_postprocess and is_layered:
            error = _plotting_preflight_error(cfg)
            if error is not None:
                if not args.dry_run:
                    _exit_with_error(f"invalid configuration: {error}", EXIT_USAGE)
                warn(f"post-processing would fail on this machine: {error}")

        mpi_rank = 0
        mpi_comm = None
        if args.mpi:
            try:
                from mpi4py import MPI

                mpi_comm = MPI.COMM_WORLD
                mpi_rank = int(mpi_comm.Get_rank())
            except ImportError as exc:
                if not args.dry_run:
                    _exit_with_error(
                        "Multi-GPU MPI execution requires 'mpi4py' (install with `pip install 'wavesimfem[mpi]'`)",
                        EXIT_USAGE,
                        exc=exc,
                        verbose=args.verbose,
                    )
            if not args.postprocess:
                if (
                    int(cfg.get("dimension", 2)) != 3
                    or str(cfg.get("mesh_source", "layered")) != "layered"
                ):
                    _exit_with_error(
                        "invalid configuration: MPI execution (--mpi) supports structured 3D layered meshes only",
                        EXIT_USAGE,
                        mpi_comm=mpi_comm,
                    )
                if cfg.get("solver_type") != "explicit":
                    _exit_with_error(
                        "invalid configuration: MPI execution (--mpi) supports explicit time integration only",
                        EXIT_USAGE,
                        mpi_comm=mpi_comm,
                    )
                if cfg.get("integrator", "rk4") not in ("rk4", "rkl2_split"):
                    _exit_with_error(
                        f"invalid configuration: MPI execution (--mpi) supports integrator='rk4' or "
                        f"'rkl2_split', got {cfg.get('integrator')!r}",
                        EXIT_USAGE,
                        mpi_comm=mpi_comm,
                    )
                if normalize_subcycling(cfg.get("subcycling", "off")) != "off":
                    _exit_with_error(
                        "invalid configuration: MPI execution (--mpi) does not support solver.subcycling; "
                        "set subcycling='off'",
                        EXIT_USAGE,
                        mpi_comm=mpi_comm,
                    )
                if str(cfg.get("engine", "auto")).lower().strip().replace("-", "_") == "csr":
                    _exit_with_error(
                        "invalid configuration: MPI execution (--mpi) supports engine='auto' or "
                        "'matrix_free' only (not 'csr')",
                        EXIT_USAGE,
                        mpi_comm=mpi_comm,
                    )

        # Preflight dry-run path
        if args.dry_run:
            try:
                preflight_estimate(cfg, rank=mpi_rank)
            except (ValueError, TypeError) as exc:
                _exit_with_error(
                    f"invalid configuration: {exc}",
                    EXIT_USAGE,
                    exc=exc,
                    verbose=args.verbose,
                    mpi_comm=mpi_comm,
                )
            if mpi_rank == 0:
                log("\n  Dry run complete: preflight estimation finished successfully.")
                log("  Exiting without mesh generation or matrix assembly.\n")
            return

        # Step 1: Simulation (if not postprocess-only)
        if args.postprocess:
            if not os.path.isfile(args.postprocess):
                _exit_with_error(
                    f"sensor data file not found: {args.postprocess}",
                    EXIT_USAGE,
                    mpi_comm=mpi_comm,
                )
            sensor_data_file = args.postprocess
            out_dir = cfg["output_dir"] or os.path.dirname(sensor_data_file) or "."
        else:
            runner: Any = globals().get("run_simulation")
            if runner is None:
                from wavesimfem.solvers import run_simulation

                runner = run_simulation
            try:
                if args.mpi:
                    sensor_data_file, out_dir = runner(cfg=cfg, mpi=True)
                else:
                    sensor_data_file, out_dir = runner(cfg=cfg)
            except DeviceUnavailableError as exc:
                _exit_with_error(
                    str(exc),
                    EXIT_DEVICE_UNAVAILABLE,
                    exc=exc,
                    verbose=args.verbose,
                    mpi_comm=mpi_comm,
                )
            except (
                OSError,
                ValueError,
                TypeError,
                RuntimeError,
                FloatingPointError,
                WaveSimFEMError,
            ) as exc:
                _exit_with_error(
                    str(exc), EXIT_USAGE, exc=exc, verbose=args.verbose, mpi_comm=mpi_comm
                )

        # Release non-root ranks before rank-0-only post-processing so rank-0 I/O or
        # plotting failures can never deadlock peer ranks at a trailing barrier.
        if mpi_rank != 0:
            return

        # Step 2: Signal Processing
        if will_postprocess and str(cfg.get("mesh_source", "layered")) != "layered":
            log(
                "  Skipping layered 1D dispersion/Lamb post-processing for unstructured mesh; "
                "use wavesimfem.scattering for scattered-field and polar analysis."
            )
            will_postprocess = False

        if will_postprocess:
            try:
                from wavesimfem.analysis import plot_full_analysis

                limits = {
                    name: cfg[f"disp_{name}"] for name in ("f_min", "f_max", "k_min", "k_max")
                }
                plot_full_analysis(
                    sensor_data_file,
                    output_dir=out_dir,
                    **limits,
                    formats=cfg["figure_formats"],
                    usetex=cfg["usetex"],
                )
                if cfg["structure_analysis"]:
                    from wavesimfem.wave_reports import write_structure_report

                    write_structure_report(
                        sensor_data_file,
                        output_dir=out_dir,
                        **limits,
                        formats=cfg["figure_formats"],
                        usetex=cfg["usetex"],
                    )
                characterisation = cfg.get("wave_characterisation")
                if cfg.get("lamb_modes"):
                    from wavesimfem.lamb import write_lamb_report

                    write_lamb_report(
                        sensor_data_file,
                        output_dir=out_dir,
                        formats=cfg["figure_formats"],
                        usetex=cfg["usetex"],
                    )
                if characterisation and characterisation["enabled"]:
                    from wavesimfem.characterisation import write_characterisation

                    write_characterisation(
                        sensor_data_file,
                        output_dir=out_dir,
                        options=characterisation,
                        formats=cfg["figure_formats"],
                        usetex=cfg["usetex"],
                    )
            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
                RuntimeError,
                FloatingPointError,
                WaveSimFEMError,
            ) as exc:
                _exit_with_error(
                    str(exc), EXIT_USAGE, exc=exc, verbose=args.verbose, mpi_comm=mpi_comm
                )

        log(f"\n{'═' * 58}")
        log("  All tasks completed successfully!")
        log(f"  Output directory: {os.path.abspath(out_dir)}")
        log(f"{'═' * 58}\n")


if __name__ == "__main__":
    main()
