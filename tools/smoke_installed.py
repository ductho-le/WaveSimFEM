#!/usr/bin/env python3
"""Exercise an installed WaveSimFEM wheel or sdist from outside its source checkout."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from importlib.resources import files
from pathlib import Path

import numpy as np


def _check_not_from_checkout(package_file: Path) -> None:
    checkout = Path(__file__).resolve().parents[1]
    resolved = package_file.resolve()
    for forbidden in (checkout / "src", Path.cwd().resolve() / "src"):
        if forbidden in resolved.parents:
            raise RuntimeError(
                f"wavesimfem imported from source tree instead of installed package: {resolved}"
            )


def _mini_plate_cfg(
    out_dir: Path,
    *,
    solver_type: str = "explicit",
    device: str = "cpu",
    engine: str = "auto",
    write_vtk: bool = False,
    f_center: float = 500.0e3,
) -> dict:
    return {
        "solver": {
            "type": solver_type,
            "CFL": 0.6,
            "device": device,
            "engine": engine,
            "precision": "double",
            "duration": 2.0e-6,
            "steps_per_period": 20,
        },
        "geometry": {"sensing_length": 0.02, "absorb_length": 0.005},
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "Aluminium",
                "thickness": 1.0e-3,
                "material_model": "isotropic",
                "rho": 2700.0,
                "E": 70.0e9,
                "nu": 0.33,
            },
        },
        "excitation": {
            "source_type": "ricker",
            "f_center": f_center,
            "traction_max": 1.0e6,
            "excitation_width": 2.0e-3,
            "source_fx": 0.0,
            "source_fy": 1.0,
        },
        "mesh": {"nx": 12, "ny_per_region": [2], "degree": 2, "max_frequency": 1.0e6},
        "sensors": {
            "n_sensors": 5,
            "sensor_offset": 0.004,
            "sensor_pitch": 0.002,
            "sample_rate": "10 MHz",
        },
        "postprocess": {
            "run_postprocess": False,
            "structure_analysis": False,
            "lamb_modes": False,
            "wave_characterisation": {"enabled": False},
        },
        "output": {
            "output_dir": str(out_dir),
            "write_vtk": write_vtk,
            "target_snapshots": 3,
            "quick_plot": False,
            "usetex": False,
        },
    }


def _mini_plate_3d_cfg(
    out_dir: Path,
    *,
    device: str = "cpu",
    write_vtk: bool = False,
) -> dict:
    return {
        "solver": {
            "type": "explicit",
            "integrator": "rk4",
            "step_bound": "certified",
            "CFL": 0.6,
            "device": device,
            "engine": "matrix_free",
            "precision": "double",
            "duration": 0.5e-6,
        },
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.012,
            "absorb_length": 0.004,
            "sensing_width": 0.012,
            "absorb_width": 0.004,
        },
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "Aluminium",
                "thickness": 2.0e-3,
                "material_model": "isotropic",
                "rho": 2700.0,
                "E": 70.0e9,
                "nu": 0.33,
            },
        },
        "excitation": {
            "source_kind": "traction",
            "source_type": "ricker",
            "f_center": 500.0e3,
            "traction_max": 1.0e6,
            "excitation_width": 3.0e-3,
            "source_fx": 0.0,
            "source_fy": -1.0,
            "source_fz": 0.5,
            "source_boundary": "top",
        },
        "mesh": {
            "nx": 4,
            "nz": 4,
            "ny_per_region": [1],
            "degree": 2,
            "quadrature": "gll",
            "max_frequency": 1.0e6,
        },
        "sensors": {
            "observable": "displacement",
            "n_sensors": 3,
            "sensor_offset": 0.002,
            "sensor_pitch": 0.002,
            "sensor_y": 2.0e-3,
            "sensor_z": 0.010,
            "sample_rate": "10 MHz",
        },
        "postprocess": {
            "run_postprocess": False,
            "structure_analysis": False,
            "lamb_modes": False,
            "wave_characterisation": {"enabled": False},
        },
        "output": {
            "output_dir": str(out_dir),
            "write_vtk": write_vtk,
            "vtk_mode": "slices",
            "target_snapshots": 2,
            "quick_plot": False,
            "usetex": False,
        },
    }


def _check_python_api() -> str:
    import wavesimfem

    if not wavesimfem.__file__:
        raise RuntimeError("wavesimfem.__file__ is unexpectedly None")
    _check_not_from_checkout(Path(wavesimfem.__file__))

    if not wavesimfem.__version__ or wavesimfem.__version__ == "0.0.0+unknown":
        raise RuntimeError(f"Invalid installed package version: {wavesimfem.__version__!r}")

    if not files("wavesimfem").joinpath("py.typed").is_file():
        raise RuntimeError("Packaged wavesimfem/py.typed marker is missing")

    parsed_freq = wavesimfem.parse_quantity("2 MHz", "frequency")
    if parsed_freq != 2.0e6:
        raise RuntimeError(f"parse_quantity('2 MHz', 'frequency') returned {parsed_freq!r}")
    wavelet = wavesimfem.ricker(np.linspace(0.0, 2e-6, 32), 1.0e6, 1.0e-6)
    if wavelet.shape != (32,) or not np.all(np.isfinite(wavelet)):
        raise RuntimeError("ricker() returned unexpected waveform")

    has_cuda = any(d.is_gpu for d in wavesimfem.detect_available_devices())
    exec_device = "cuda" if has_cuda else "cpu"

    with tempfile.TemporaryDirectory(prefix="wavesim-smoke-") as tmp:
        tmp_path = Path(tmp)

        # 1. Template generation & resolution
        template_path = tmp_path / "template.yaml"
        wavesimfem.generate_template_config(str(template_path))
        cfg_tpl = wavesimfem.parse_and_resolve_config(str(template_path))
        if cfg_tpl["structure_mode"] != "1_layer":
            raise RuntimeError(f"Unexpected template structure_mode: {cfg_tpl['structure_mode']!r}")

        # 2. Explicit matrix-free simulation + VTK export (GPU if available, else CPU)
        exp_dir = tmp_path / "explicit_mf"
        cfg_exp = wavesimfem.parse_and_resolve_config(
            custom_cfg=_mini_plate_cfg(
                exp_dir,
                solver_type="explicit",
                device=exec_device,
                engine="matrix_free",
                write_vtk=True,
            )
        )
        archive_exp, _ = wavesimfem.run_simulation(cfg=cfg_exp)
        with np.load(archive_exp, allow_pickle=False) as d:
            if d["sensor_data_y"].size == 0 or not np.all(np.isfinite(d["sensor_data_y"])):
                raise RuntimeError("Explicit matrix-free smoke run produced invalid sensor data")
        pvd_files = list(exp_dir.glob("*.pvd"))
        vtr_files = list(exp_dir.rglob("*.vtr"))
        if not pvd_files or not vtr_files:
            raise RuntimeError(
                f"Expected .pvd and .vtr snapshots in {exp_dir}, found {pvd_files} / {vtr_files}"
            )

        # 3. Implicit pure-SciPy Newmark-beta simulation
        imp_dir = tmp_path / "implicit_newmark"
        cfg_imp = wavesimfem.parse_and_resolve_config(
            custom_cfg=_mini_plate_cfg(imp_dir, solver_type="implicit", device="cpu")
        )
        archive_imp, _ = wavesimfem.run_simulation(cfg=cfg_imp)
        with np.load(archive_imp, allow_pickle=False) as d:
            if d["sensor_data_y"].size == 0 or not np.all(np.isfinite(d["sensor_data_y"])):
                raise RuntimeError("Implicit Newmark smoke run produced invalid sensor data")

        # 4. Batched sweep (GPU 3D-grid if CUDA available, else CPU)
        sweep_cfgs = [
            wavesimfem.parse_and_resolve_config(
                custom_cfg=_mini_plate_cfg(
                    tmp_path / f"sweep_{i}",
                    solver_type="explicit",
                    device=exec_device,
                    engine="matrix_free",
                    f_center=f,
                )
            )
            for i, f in enumerate((400.0e3, 600.0e3))
        ]
        sweep_results = wavesimfem.run_batched_sweep(
            sweep_cfgs, device=exec_device, precision="double"
        )
        if len(sweep_results) != 2:
            raise RuntimeError(f"Expected 2 batched sweep results, got {len(sweep_results)}")
        for res in sweep_results:
            if res.sensor_data_y is None or not np.all(np.isfinite(res.sensor_data_y)):
                raise RuntimeError("Batched sweep produced invalid sensor output")

        # 5. 3D structured Q2 GLL explicit simulation + VTK export
        exp_3d_dir = tmp_path / "explicit_3d"
        cfg_3d = wavesimfem.parse_and_resolve_config(
            custom_cfg=_mini_plate_3d_cfg(exp_3d_dir, device="cpu", write_vtk=True)
        )
        archive_3d, _ = wavesimfem.run_simulation(cfg=cfg_3d)
        with np.load(archive_3d, allow_pickle=False) as d:
            if (
                int(d["dimension"]) != 3
                or d["sensor_coords"].shape != (3, 3)
                or d["sensor_data_y"].size == 0
                or not np.all(np.isfinite(d["sensor_data_y"]))
                or not np.all(np.isfinite(d["sensor_data_z"]))
            ):
                raise RuntimeError("3D structured Q2 smoke run produced invalid sensor data")
        if not list(exp_3d_dir.glob("*.pvd")) or not list(exp_3d_dir.rglob("*.vtr")):
            raise RuntimeError(f"Expected 3D .pvd and .vtr snapshots in {exp_3d_dir}")

        # 6. 2D Biot-JKD poroelastic explicit smoke run (darcy_velocity observable)
        poro_dir = tmp_path / "poro_2d"
        cfg_poro = wavesimfem.parse_and_resolve_config(
            custom_cfg={
                "solver": {
                    "type": "explicit",
                    "CFL": 0.7,
                    "device": exec_device,
                    "duration": 2.0e-6,
                },
                "geometry": {"sensing_length": 0.02, "absorb_length": 0.005},
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "bone",
                        "thickness": 0.006,
                        "material_model": "poroelastic",
                        "phi": 0.83,
                        "alpha": 1.05,
                        "Rf": 10000.0,
                        "Lv": 10.0e-6,
                        "eta": 1.0e-3,
                        "rho_s": 1960.0,
                        "rho_f": 1000.0,
                        "Kf": 2.28e9,
                        "Kb": 3.3e9,
                        "Ns": 2.6e9,
                    },
                },
                "pore_boundaries": {"top": "open", "bottom": "open"},
                "mesh": {"nx": 10, "ny_per_region": [2], "degree": 2},
                "excitation": {"f_center": 200.0e3, "source_boundary": "top"},
                "sensors": {
                    "observable": "darcy_velocity",
                    "n_sensors": 3,
                    "sensor_offset": 0.005,
                    "sensor_pitch": 0.003,
                    "sample_rate": "5 MHz",
                },
                "postprocess": {
                    "run_postprocess": False,
                    "structure_analysis": False,
                    "lamb_modes": False,
                    "wave_characterisation": {"enabled": False},
                },
                "output": {
                    "output_dir": str(poro_dir),
                    "write_vtk": False,
                    "quick_plot": False,
                    "usetex": False,
                },
            }
        )
        archive_poro, _ = wavesimfem.run_simulation(cfg=cfg_poro)
        with np.load(archive_poro, allow_pickle=False) as d:
            if (
                d["sensor_data_qy"].size == 0
                or not np.all(np.isfinite(d["sensor_data_qy"]))
                or not np.all(np.isfinite(d["sensor_data_qx"]))
            ):
                raise RuntimeError("2D poroelastic smoke run produced invalid Darcy velocity data")

        # Optional Gmsh installation must exercise the packaged irregular path,
        # not merely import its modules. The base wheel remains Gmsh-free.
        if importlib.util.find_spec("gmsh") is not None:
            _check_irregular(tmp_path / "irregular")

    return wavesimfem.__version__


def _check_irregular(out_dir: Path) -> None:
    import wavesimfem as ws

    cfg = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1e-6},
        "structure": {
            "mode": "custom_mesh",
            "regions": [{"name": "plate", "rho": 2700.0, "E": 70e9, "nu": 0.33}],
            "parametric": {
                "geometry": "plate_with_defect",
                "length": 0.02,
                "thickness": 0.004,
                "h_mesh": 0.003,
            },
        },
        "mesh": {"source": "parametric_defect", "degree": 1, "save_mesh": True},
        "excitation": {"f_center": 250e3},
        "sensors": {"observable": "displacement", "points": [[0.01, 0.002]]},
        "postprocess": {"run_postprocess": False},
        "output": {"output_dir": str(out_dir), "write_vtk": True, "quick_plot": False},
    }
    archive, _ = ws.run_simulation(cfg=cfg)
    with np.load(archive, allow_pickle=False) as data:
        if data["sensor_coords"].shape != (1, 2) or not np.isfinite(data["sensor_data_y"]).all():
            raise RuntimeError(
                "Installed irregular-domain simulation produced invalid receiver data"
            )
    if not (out_dir / "mesh.msh").is_file() or not list(out_dir.rglob("*.vtu")):
        raise RuntimeError("Installed irregular-domain simulation did not save mesh/VTU output")


def _check_cli(version: str) -> None:
    env = os.environ.copy()
    scripts_dir = sysconfig.get_path("scripts")
    if scripts_dir:
        env["PATH"] = f"{scripts_dir}{os.pathsep}{env.get('PATH', '')}"
    wavesim = shutil.which("wavesim", path=env["PATH"]) or "wavesim"

    for cmd in ([wavesim, "--version"], [sys.executable, "-m", "wavesimfem", "--version"]):
        result = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
        if version not in result.stdout:
            raise RuntimeError(f"{cmd} did not report version {version}: {result.stdout!r}")
    verb = subprocess.run(
        [wavesim, "--version", "--verbose"], check=True, capture_output=True, text=True, env=env
    )
    if version not in verb.stdout or "Optional backends" not in verb.stdout:
        raise RuntimeError(f"wavesim --version --verbose missing feature summary: {verb.stdout!r}")
    subprocess.run([wavesim, "--help"], check=True, capture_output=True, text=True, env=env)

    # Error exit-code contract: missing config must fail cleanly with non-zero exit code
    missing_proc = subprocess.run(
        [wavesim, "-c", "nonexistent_wavesim_smoke_config.yaml", "--dry-run"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    if missing_proc.returncode == 0:
        raise RuntimeError("wavesim unexpectedly exited 0 on nonexistent configuration file")

    with tempfile.TemporaryDirectory(prefix="wavesim-cli-") as tmp:
        tmp_path = Path(tmp)
        out_yaml = tmp_path / "generated.yaml"
        subprocess.run(
            [wavesim, "--generate-config", str(out_yaml)],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        if not out_yaml.is_file() or out_yaml.stat().st_size == 0:
            raise RuntimeError("wavesim --generate-config failed to create template file")

        # Unavailable device check: invalid CUDA ordinal on a valid config must fail cleanly
        bad_dev_proc = subprocess.run(
            [
                wavesim,
                "-c",
                str(out_yaml),
                "--device",
                "cuda:999",
                "--duration",
                "1e-7",
                "--no-postprocess",
            ],
            check=False,
            capture_output=True,
            text=True,
            env=env,
        )
        bad_dev_out = f"{bad_dev_proc.stdout}\n{bad_dev_proc.stderr}".lower()
        if bad_dev_proc.returncode == 0 or "cuda:999" not in bad_dev_out:
            raise RuntimeError(
                "wavesim did not reject invalid device cuda:999 cleanly "
                f"(rc={bad_dev_proc.returncode}, output={bad_dev_out.strip()!r})"
            )

        # Dry-run must work out-of-the-box with pure pip install
        subprocess.run(
            [wavesim, "-c", str(out_yaml), "--dry-run", "-q"],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )

        import yaml

        # 3D CLI --dry-run smoke check
        cli_3d_yaml = tmp_path / "mini_3d.yaml"
        cli_3d_yaml.write_text(
            yaml.safe_dump(_mini_plate_3d_cfg(tmp_path / "cli_3d_dry", device="cpu")),
            encoding="utf-8",
        )
        subprocess.run(
            [wavesim, "-c", str(cli_3d_yaml), "--dry-run", "-q"],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )

        # Short real CLI run with --write-vtk
        cli_cfg = _mini_plate_cfg(tmp_path / "cli_run", solver_type="explicit", device="cpu")
        cli_yaml = tmp_path / "mini.yaml"
        cli_yaml.write_text(yaml.safe_dump(cli_cfg), encoding="utf-8")
        subprocess.run(
            [
                wavesim,
                "-c",
                str(cli_yaml),
                "--write-vtk",
                "--no-postprocess",
                "-q",
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        if not (tmp_path / "cli_run" / "sensor_data.npz").is_file():
            raise RuntimeError("wavesim CLI run failed to produce sensor_data.npz")
        if not list((tmp_path / "cli_run").glob("*.pvd")):
            raise RuntimeError("wavesim CLI --write-vtk failed to produce .pvd file")


def main() -> None:
    version = _check_python_api()
    _check_cli(version)
    print(f"Smoke test passed for installed wavesimfem {version}")


if __name__ == "__main__":
    main()
