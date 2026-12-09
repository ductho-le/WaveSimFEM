"""Command-line interface and execution orchestration for WaveSimFEM."""

from __future__ import annotations

import argparse
import functools
import os
import sys
import time as pytime
from collections.abc import Callable, Sequence
from typing import Any, NoReturn

from wavesimfem import __version__
from wavesimfem.config import generate_template_config, parse_and_resolve_config
from wavesimfem.device import DEVICE_CHOICES_HELP, DeviceUnavailableError
from wavesimfem.materials import STRUCTURE_MODES, preflight_estimate
from wavesimfem.parallel import ranks_per_node, world_size
from wavesimfem.reporting import log, logger, set_verbosity, warn
from wavesimfem.units import parse_quantity


class _SerialComm:
    """Zero-dependency fallback communicator for single-rank CLI tasks without mpi4py."""

    rank = 0
    size = 1

    def Barrier(self) -> None:
        return None

    def bcast(self, value: Any, root: int = 0) -> Any:
        return value

    def Abort(self, errorcode: int = 1) -> NoReturn:
        sys.exit(errorcode)


_SERIAL_COMM = _SerialComm()


def _get_comm() -> Any:
    """Return MPI.COMM_WORLD when MPI is active or already loaded, else a serial stub."""
    if "mpi4py" in sys.modules or world_size() > 1 or ranks_per_node() > 1:
        from mpi4py import MPI

        return MPI.COMM_WORLD
    return _SERIAL_COMM


def _get_rank() -> int:
    return int(_get_comm().rank)


def mpi_fail_fast(function: Callable[..., Any]) -> Callable[..., Any]:
    """Abort the MPI job on a rank-local exception so peers never hang at collectives."""

    @functools.wraps(function)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        try:
            return function(*args, **kwargs)
        except BaseException as exc:
            successful_exit = isinstance(exc, SystemExit) and (
                exc.code is None or (isinstance(exc.code, int) and exc.code == 0)
            )
            active_comm = _get_comm()
            if active_comm.size > 1 and not successful_exit:
                import traceback

                if isinstance(exc, SystemExit) and isinstance(exc.code, int):
                    abort_code = exc.code
                else:
                    abort_code = 1
                    sys.stderr.write(traceback.format_exc())
                sys.stderr.flush()
                pytime.sleep(0.1)
                active_comm.Abort(abort_code)
            raise

    return wrapped


def __getattr__(name: str) -> Any:
    """Lazy accessors preserving ``cli.comm``, ``cli.rank``, and ``cli.run_simulation``."""
    if name == "comm":
        try:
            from mpi4py import MPI

            return MPI.COMM_WORLD
        except ImportError:
            return _SERIAL_COMM
    if name == "rank":
        return _get_rank()
    if name == "run_simulation":
        from wavesimfem.solvers import run_simulation as _run_simulation

        return _run_simulation
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class _RankAwareArgumentParser(argparse.ArgumentParser):
    """Emit argparse help, version, and usage messages on rank 0 only."""

    def _print_message(self, message: str, file: Any = None) -> None:
        if _get_rank() == 0:
            super()._print_message(message, file)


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
    message: str, code: int, *, exc: BaseException | None = None, verbose: bool = False
) -> NoReturn:
    """Report a user-facing error on rank 0 and exit; in verbose mode re-raise ``exc``."""
    if verbose and exc is not None:
        raise exc
    if _get_rank() == 0:
        print(f"wavesim: error: {message}", file=sys.stderr)
    sys.exit(code)


def _plotting_preflight_error(cfg: dict) -> str | None:
    """Check figure prerequisites before any solve; identical result on every rank.

    Only rank 0 plots, so only it imports Matplotlib; the verdict is broadcast so
    all ranks exit together instead of failing after a long simulation.
    """
    active_comm = _get_comm()
    error = None
    if active_comm.rank == 0:
        from wavesimfem.analysis import resolve_usetex

        try:
            resolve_usetex(cfg["usetex"])
        except (RuntimeError, ValueError) as exc:
            error = str(exc)
    return active_comm.bcast(error, root=0)


def _frequency_arg(text: str) -> float:
    """Argparse type: SI number or quantity with a unit (``"2MHz"``), in Hz."""
    try:
        return parse_quantity(text, "frequency")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _normalized_choice(text: str) -> str:
    """Normalize hyphenated/mixed-case CLI choice values (e.g. ``matrix-free``)."""
    return text.lower().strip().replace("-", "_")


def build_parser() -> argparse.ArgumentParser:
    """Construct the ``wavesim`` argument parser."""
    parser = _RankAwareArgumentParser(
        prog="wavesim",
        description="WaveSimFEM: A GPU-accelerated finite element framework for acoustic and elastic wave propagation in layered media",
        epilog="Options left unset fall back to the configuration file, then built-in defaults.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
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
        "--solver",
        choices=["implicit", "explicit"],
        default=None,
        help="Time integration solver scheme override",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help=f"Compute device for the explicit solver ({DEVICE_CHOICES_HELP}). "
        "'auto' falls back to CPU; an explicit GPU request fails if unavailable",
    )
    parser.add_argument(
        "--precision",
        type=_normalized_choice,
        choices=["double", "single"],
        default=None,
        help="Floating point precision for the single-process explicit engine",
    )
    parser.add_argument(
        "--engine",
        type=_normalized_choice,
        choices=["auto", "matrix_free", "csr", "petsc"],
        default=None,
        help="Explicit operator engine override (auto | matrix_free | csr | petsc)",
    )
    parser.add_argument(
        "--integrator",
        type=_normalized_choice,
        choices=["rk4", "central_diff"],
        default=None,
        help="Explicit time integrator override (rk4 | central_diff)",
    )
    parser.add_argument(
        "--step-bound",
        type=_normalized_choice,
        choices=["gershgorin", "lanczos"],
        default=None,
        help="Explicit stability bound method (gershgorin | lanczos)",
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


@mpi_fail_fast
def main(argv: Sequence[str] | None = None) -> None:
    """Parse command-line arguments and orchestrate simulation and post-processing."""
    parser = build_parser()
    args = parser.parse_args(argv)
    active_comm = _get_comm()
    active_rank = active_comm.rank
    previous_level = logger.level
    try:
        if args.quiet:
            set_verbosity("WARNING")
        elif args.verbose:
            set_verbosity("DEBUG")

        if args.postprocess and args.no_postprocess:
            _exit_with_error(
                "--postprocess and --no-postprocess cannot be used together",
                EXIT_USAGE,
            )

        # Fast template generation path
        if args.generate_config:
            if active_rank == 0:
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
            active_comm.Barrier()
            return

        # A configuration file is mandatory for simulation and dry runs
        if not args.config and (args.dry_run or not args.postprocess):
            if active_rank == 0:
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

        # Resolve Defaults -> File -> CLI overrides on each rank. Filesystem errors
        # may differ by rank; mpi_fail_fast handles unsuccessful CLI exits as well.
        try:
            if args.config:
                cfg = parse_and_resolve_config(
                    config_path=args.config, args=args, validate_simulation=not args.postprocess
                )
            else:  # postprocess-only: defaults + CLI overrides; unset plot limits come from the archive
                cfg = parse_and_resolve_config(custom_cfg={}, args=args, validate_simulation=False)
        except (OSError, ValueError, TypeError) as exc:
            _exit_with_error(
                f"invalid configuration: {exc}", EXIT_USAGE, exc=exc, verbose=args.verbose
            )

        will_postprocess = (
            bool(args.postprocess or cfg["run_postprocess"]) and not args.no_postprocess
        )
        if will_postprocess:
            error = _plotting_preflight_error(cfg)
            if error is not None:
                if not args.dry_run:
                    _exit_with_error(f"invalid configuration: {error}", EXIT_USAGE)
                if active_rank == 0:
                    # Dry runs are often made on a login node without the plotting
                    # toolchain, so report rather than fail.
                    warn(f"post-processing would fail on this machine: {error}")

        # Preflight dry-run path
        if args.dry_run:
            try:
                preflight_estimate(cfg, rank=active_rank)
            except (ValueError, TypeError) as exc:
                _exit_with_error(
                    f"invalid configuration: {exc}", EXIT_USAGE, exc=exc, verbose=args.verbose
                )
            if active_rank == 0:
                log("\n  Dry run complete: preflight estimation finished successfully.")
                log("  Exiting without mesh generation or FEM assembly.\n")
            active_comm.Barrier()
            return

        # Step 1: Simulation (if not postprocess-only)
        if args.postprocess:
            if not os.path.isfile(args.postprocess):
                _exit_with_error(f"sensor data file not found: {args.postprocess}", EXIT_USAGE)
            sensor_data_file = args.postprocess
            out_dir = cfg["output_dir"] or os.path.dirname(sensor_data_file) or "."
        else:
            runner = globals().get("run_simulation")
            if runner is None:
                # Fast-path single-rank explicit matrix-free runs without importing
                # DOLFINx, PETSc, or MPI (~1.5-2 s startup savings).
                use_fast_mf = False
                fast_device = None
                if (
                    active_comm.size == 1
                    and cfg["solver_type"] == "explicit"
                    and cfg["engine"] in ("auto", "matrix_free")
                ):
                    if cfg["engine"] == "matrix_free":
                        use_fast_mf = True
                    elif int(cfg["degree"]) in (1, 2) and not cfg.get("write_vtx", False):
                        from wavesimfem.device import CPU_DEVICE, select_device

                        try:
                            fast_device = (
                                CPU_DEVICE
                                if cfg["device"] == "cpu"
                                else select_device(cfg["device"])
                            )
                        except DeviceUnavailableError as exc:
                            _exit_with_error(
                                str(exc), EXIT_DEVICE_UNAVAILABLE, exc=exc, verbose=args.verbose
                            )
                        if (
                            fast_device.is_gpu
                            or cfg["step_bound"] == "lanczos"
                            or cfg["integrator"] == "central_diff"
                        ):
                            use_fast_mf = True
                if use_fast_mf:
                    from wavesimfem.matrix_free import run_matrix_free_simulation

                    def runner(_args: Any, cfg: dict[str, Any]) -> tuple[str, str]:
                        return run_matrix_free_simulation(cfg, device=fast_device)
                else:
                    from wavesimfem.solvers import run_simulation as runner
            try:
                sensor_data_file, out_dir = runner(args, cfg=cfg)
            except DeviceUnavailableError as exc:
                _exit_with_error(str(exc), EXIT_DEVICE_UNAVAILABLE, exc=exc, verbose=args.verbose)
            except (OSError, ValueError, TypeError) as exc:
                _exit_with_error(str(exc), EXIT_USAGE, exc=exc, verbose=args.verbose)
            # Refresh communicator after FEM execution so even launchers with
            # non-standard env vars never run rank-0 postprocessing on peers.
            active_comm = _get_comm()
            active_rank = active_comm.rank

        # Step 2: Signal Processing (Rank 0 only)
        if active_rank == 0:
            if will_postprocess:
                try:
                    from wavesimfem.analysis import plot_full_analysis

                    # SI limits (Hz, rad/m); None falls back to the archive's stored limits.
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
                except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
                    # RuntimeError covers plotting-tool failures (e.g. LaTeX).
                    _exit_with_error(str(exc), EXIT_USAGE, exc=exc, verbose=args.verbose)

            log(f"\n{'═' * 58}")
            log("  All tasks completed successfully!")
            log(f"  Output directory: {os.path.abspath(out_dir)}")
            log(f"{'═' * 58}\n")

        active_comm.Barrier()
    finally:
        set_verbosity(previous_level)


if __name__ == "__main__":
    from wavesimfem.parallel import apply_thread_policy

    apply_thread_policy()
    main()
