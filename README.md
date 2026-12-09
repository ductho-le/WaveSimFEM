<div align="center">

<img alt="WaveSimFEM" src="https://raw.githubusercontent.com/ductho-le/WaveSimFEM/main/assets/logo-banner.svg" width="580">

### A GPU-Accelerated Finite Element Framework for Acoustic and Elastic Wave Propagation in Layered Media

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg?style=plastic&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![NumPy / SciPy](https://img.shields.io/badge/CPU-NumPy%20%2F%20SciPy-013243.svg?style=plastic&logo=numpy&logoColor=white)](https://scipy.org/)
[![CUDA / CuPy](https://img.shields.io/badge/CUDA-CuPy-76B900.svg?style=plastic&logo=nvidia&logoColor=white)](https://cupy.dev/)
<br>
[![CI](https://img.shields.io/github/actions/workflow/status/ductho-le/WaveSimFEM/tests.yml?branch=main&style=plastic&logo=githubactions&logoColor=white&label=CI)](https://github.com/ductho-le/WaveSimFEM/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=plastic)](https://github.com/ductho-le/WaveSimFEM/blob/main/LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24423592-008080.svg?style=plastic)](https://doi.org/10.5281/zenodo.24423592)

[Quick Start](#-quick-start) •
[Examples](#-ready-to-run-examples) •
[Capabilities](#-what-you-can-simulate) •
[Configuration](#%EF%B8%8F-create-your-own-model) •
[Documentation](#-documentation) •
[Discussions](https://github.com/ductho-le/WaveSimFEM/discussions) •
[Citation](#-citation)

</div>

---

## 💡 What is WaveSimFEM?

**WaveSimFEM** lets you simulate how acoustic, ultrasonic, and seismic waves propagate, reflect, attenuate, and couple across layered media — **from Hz-scale earth structures to MHz-scale plates and tissues — without writing finite element code or installing heavy C++/MPI FEM stacks**.

Describe your layers, material properties, wave source, and virtual sensors in a plain YAML file, run one command, and obtain waveforms, B-scans, frequency–wavenumber ($f$–$k$) dispersion spectra, and optional 2D ParaView wavefield animations. WaveSimFEM is a **100% standalone, pure-`pip` Python framework** built directly on NumPy, SciPy, and CuPy — combining a **fused Q1/Q2 matrix-free CUDA/CPU explicit engine** (with CUDA Graphs and concurrent 3D-grid batched parameter sweeps), a **vectorized pure-SciPy sparse CSR engine**, a **consistent-mass implicit Newmark-$\beta$ solver**, and a **native binary VTK (`.vtr`/`.pvd`) exporter**.

```text
1. YAML Config  ──▶  2. Run `wavesim`   ──▶  3. Data (.npz) + Plots + 2D Wave Animations
  (your model)        (CUDA GPU / CPU)        (waveforms, B-scans, f–k, ParaView .vtr/.pvd)
```

### ✨ Why Use WaveSimFEM?

- **One-command pure-`pip` install**: Zero FEniCSx, PETSc, MPI, Conda, or Docker required — runs natively on Linux, macOS, and Windows.
- **No FEM boilerplate**: Define geometry, materials, sources, boundaries, and sensors in readable YAML files.
- **Multi-physics layered media**: Model isotropic metals, anisotropic/monoclinic composites, Kelvin–Voigt viscoelastic tissues, inviscid acoustic fluids, and coupled fluid–solid stacks (`1_layer`, `N_layers`, `halfspace`, `plate_on_halfspace`, `plate_in_halfspaces`).
- **Fast on any hardware**: Run on a laptop CPU or accelerate on NVIDIA GPUs with a zero-assembly Q1/Q2 matrix-free CUDA engine (CUDA Graphs, tight Lanczos step bounds, FP32/FP64 precision, opt-in 2nd-order `central_diff` leapfrog, and concurrent 3D-grid batched sweeps).
- **Safe defaults & preflight checks**: Preview mesh size, time step, and RAM/VRAM usage (`--dry-run`) before running, with rigorous coupling-inclusive stability certificates so explicit runs do not blow up.
- **Built-in signal analysis & wave animations**: Record virtual sensor arrays for waveforms, B-scans, and $f$–$k$ dispersion plots, and optionally export zlib-compressed binary VTK XML snapshots (`.vtr` + `.pvd`) for ParaView.

---

## 🚀 Quick Start

### Step 1 — Install (Pure `pip`, No Conda or Docker Required)

Install with NVIDIA GPU support (CUDA 12.x):

```bash
pip install "wavesimfem[cuda]"
```

Or CPU-only (works on Linux, macOS, and Windows):

```bash
pip install wavesimfem
```

From a local source checkout (including development and test tools):

```bash
git clone https://github.com/ductho-le/WaveSimFEM.git
cd WaveSimFEM
pip install -e ".[cuda]"    # or: pip install -e .  (CPU-only)
```

### Step 2 — Run Your First Simulation

Start with Example 01 (a 1 MHz Lamb wave in a 3 mm aluminum plate):

```bash
# 1. Check mesh size and estimated RAM/VRAM before running (~0.5 s)
wavesim -c configs/01_plate_aluminum_lamb.yaml --dry-run

# 2. Run on CPU (or pass --device cuda on an NVIDIA GPU)
wavesim -c configs/01_plate_aluminum_lamb.yaml
```

When it finishes, open `results_01_plate_aluminum_lamb/full_analysis.png` to inspect the recorded waveforms, B-scan, and $f$–$k$ dispersion plot.

> [!TIP]
> Accelerate on an NVIDIA GPU with the matrix-free CUDA engine:
> - **Exact RK4 · FP64 (machine-precision parity with CSR)**:
>   `wavesim -c configs/01_plate_aluminum_lamb.yaml --device cuda --step-bound lanczos`
> - **Exact RK4 · FP32 (high speed, `< 1e-4` waveform parity)**:
>   `wavesim -c configs/01_plate_aluminum_lamb.yaml --device cuda --step-bound lanczos --precision single`
> - **Maximum-throughput GPU sweeps (2nd-order leapfrog)**:
>   `wavesim -c configs/01_plate_aluminum_lamb.yaml --device cuda --integrator central_diff --step-bound lanczos --precision single`

### Step 3 — Replot or Load Results in Python

Change frequency/wavenumber plot limits anytime without re-running the solver:

```bash
wavesim --postprocess results_01_plate_aluminum_lamb/sensor_data.npz \
  --f-max "2 MHz" --k-max "3 rad/mm"
```

Or load the saved sensor data directly in Python:

```python
import numpy as np

with np.load("results_01_plate_aluminum_lamb/sensor_data.npz", allow_pickle=False) as data:
    times = data["times"]  # Time vector [s]
    sensor_x = data["sensor_x"]  # Sensor positions along x [m]
    u_y = data["sensor_data_y"]  # Vertical displacement [m] (fluid cases use sensor_data_pressure)

print(f"Recorded {u_y.shape[1]} sensors over {len(times)} time steps.")
```

> [!NOTE]
> Prefer a guided walkthrough? Open [`notebooks/quickstart.ipynb`](https://github.com/ductho-le/WaveSimFEM/blob/main/notebooks/quickstart.ipynb) for an interactive 5-minute demo.

---

## 📚 Ready-to-Run Examples

Pick the example closest to your application under [`configs/`](https://github.com/ductho-le/WaveSimFEM/blob/main/configs/README.md) and adapt it:

| Example | Structure | Physics & Application | Source |
| :--- | :--- | :--- | :--- |
| [`01 · Aluminum plate`](https://github.com/ductho-le/WaveSimFEM/blob/main/configs/01_plate_aluminum_lamb.yaml) | 3 mm isotropic plate | Lamb waves & NDE/SHM inspection | 1 MHz Ricker |
| [`02 · CFRP composite`](https://github.com/ductho-le/WaveSimFEM/blob/main/configs/02_plate_cfrp.yaml) | 8-ply `[0/90/0/90]_s` laminate | Anisotropic guided-wave dispersion | 1 MHz Ricker |
| [`03 · Steel halfspace`](https://github.com/ductho-le/WaveSimFEM/blob/main/configs/03_halfspace_steel_rayleigh.yaml) | Truncated elastic half-space | Rayleigh surface waves | 1 MHz Ricker |
| [`04 · Soil over bedrock`](https://github.com/ductho-le/WaveSimFEM/blob/main/configs/04_plate_on_halfspace_soil_bedrock.yaml) | 10 m soil layer on bedrock | Seismic surface-wave dispersion | 15 Hz Ricker |
| [`05 · Cortical bone`](https://github.com/ductho-le/WaveSimFEM/blob/main/configs/05_layers_bone_qus.yaml) | Soft tissue / bone / marrow | Viscoelastic axial-transmission ultrasound | 500 kHz Ricker |
| [`06 · Immersed plate`](https://github.com/ductho-le/WaveSimFEM/blob/main/configs/06_plate_in_halfspaces_immersed_water.yaml) | Aluminum plate in water | Leaky Lamb & Scholte waves | 1 MHz Ricker |
| [`07 · Water channel`](https://github.com/ductho-le/WaveSimFEM/blob/main/configs/07_fluid_acoustic.yaml) | Acoustic water cavity | Pure acoustic pressure waves | 1 MHz Ricker |
| [`08 · Coupled fluid–solid`](https://github.com/ductho-le/WaveSimFEM/blob/main/configs/08_fluid_solid_acoustic.yaml) | Aluminum plate on water | Fluid–structure interaction | 1 MHz Ricker |

---

## 🌍 What You Can Simulate

The 8 configs above are just starting points — mix any layer stack, material law, source, boundary, and sensor array to model wave physics from Hz-scale geophysics to MHz ultrasonics:

- **NDE & Composites**: Lamb modes ($A_0, S_0$, higher-order), narrowband tone-burst tuning, anisotropic/monoclinic CFRP dispersion, bonded/coated plates, and immersed leaky Lamb waves.
- **Acoustics & Fluid–Solid Coupling**: Pressure waveguides, cavity resonances, oblique fluid–solid reflection/transmission, and Scholte / quasi-Scholte interface waves.
- **Biomedical Ultrasound**: Axial-transmission guided waves in layered tissue/bone/marrow with Kelvin–Voigt viscoelastic attenuation.
- **Geophysics & Seismology**: Bulk $P$/$SV$ arrivals, Rayleigh surface waves, dispersive soil-over-bedrock profiles, and synthetic shot gathers.
- **Data Generation & Inversion**: High-throughput batched GPU parameter sweeps (`run_batched_sweep`) producing waveform, dispersion, and 2D wavefield datasets for inverse modeling and ML.

---

## 🛠️ Create Your Own Model

Generate a fully commented starter file with:

```bash
wavesim --generate-config my_model.yaml
```

All numeric inputs use standard SI units (`m`, `s`, `Hz`, `Pa`, `kg/m³`). Here is a complete, minimal example:

```yaml
solver:
  type: explicit
  CFL: 0.8

structure:
  mode: 1_layer
  single_layer:
    name: aluminum
    thickness: 3.0e-3          # 3 mm thick plate
    rho: 2700.0                # Density [kg/m^3]
    E: 70.0e9                  # Young's modulus [Pa]
    nu: 0.33                   # Poisson's ratio

geometry:
  sensing_length: 0.10         # 100 mm observation zone
  absorb_length: 0.03          # 30 mm absorbing edges to suppress reflections

mesh:
  nx: 320                      # Elements along x
  ny_per_region: [12]          # Elements through thickness (bottom-to-top)
  degree: 2                    # Quadratic (Q2) elements

excitation:
  source_type: ricker
  f_center: 1.0e6              # 1 MHz center frequency
  traction_max: 1.0e6
  source_fy: -1.0              # Downward normal force

sensors:
  n_sensors: 64
  sensor_offset: 5.0e-3        # Distance from source to first sensor [m]
  sensor_pitch: 1.0e-3         # 1 mm spacing between sensors

output:
  write_vtk: false             # Set true to export 2D VTK snapshots (.vtr/.pvd) for ParaView
  target_snapshots: 200        # Number of animation frames when write_vtk is true
```

*Need more options? See [`configs/template.yaml`](https://github.com/ductho-le/WaveSimFEM/blob/main/configs/template.yaml) for every available setting.*

---

## 📁 Output Artifacts

Every run saves a self-contained folder with data, settings, and plots:

- **`sensor_data.npz`**: Recorded waveforms, timestamps, sensor positions, units, and run metadata.
- **`simulation_config.yaml`**: Exact resolved settings and runtime provenance (mesh, $\Delta t$, versions).
- **`full_analysis.png`** / **`.pdf`**: Multi-panel summary with waveforms, B-scan, and $f$–$k$ dispersion.
- **`wave_physics/`**, **`lamb_modes/`**, **`characterisation/`** *(optional)*: Structure-specific dispersion references, $A_0$/$S_0$ Lamb mode separation, and packet velocity/attenuation reports.
- **`*.pvd` + `vtk_snapshots/`** *(optional, set `output.write_vtk: true` or pass `--write-vtk`)*: Native binary zlib-compressed VTK XML RectilinearGrid snapshots (`.vtr`) indexed by ParaView collection files (`solid_wavefield.pvd`, `fluid_pressure.pvd`) — works across matrix-free GPU/CPU, CSR explicit, and implicit Newmark runs with zero external I/O dependencies.

### 🎬 Creating 2D Wavefield Animations

To visualize the full 2D propagating wavefield (and export `.mp4` / `.gif` animations):

1. In your YAML config under `output:`, set `write_vtk: true` (or pass `--write-vtk` on the CLI) and choose the frame count with `target_snapshots` (default `200`).
2. Run `wavesim -c your_config.yaml` as usual — snapshots are saved to `solid_wavefield.pvd` and/or `fluid_pressure.pvd` (with compressed `.vtr` frames in `vtk_snapshots/`).
3. Open the `.pvd` file in **[ParaView](https://www.paraview.org/)**, click **Apply**, press **Play** to animate the wave propagation, or use **File → Save Animation** to export a video.

---

## ⚡ Matrix-Free GPU Engine

Explicit Q1/Q2 runs automatically dispatch to the structured **matrix-free CUDA engine** on NVIDIA GPUs (`engine: auto` on `cuda`, or `engine: matrix_free` on CPU/GPU). It evaluates exact tensor-product finite-element contractions on the fly—skipping sparse matrix assembly altogether—while matching assembled sparse CSR waveforms to `< 1e-13` in FP64 (`< 1e-4` in FP32).

Measured across Examples `01`, `02`, `06`, `08`, and a `2.72M`-DOF coupled stress mesh on a consumer **NVIDIA RTX 3060 Ti** (8 GB GDDR6, 1:64 throttled FP64):

| Mode (`engine: matrix_free`, CUDA Graphs, Lanczos) | Wall Speedup vs GPU CSR FP64 | Loop Speedup vs CPU CSR FP64 | Peak VRAM @ 2.72M DOFs | Waveform Parity vs RK4 FP64 |
| :--- | :---: | :---: | :---: | :---: |
| **Exact RK4 · FP64** *(default accuracy)* | **2.5× – 5.9×** | **43× – 57×** | **216 MB** *(9.3× less)* | `< 1e-13` *(exact)* |
| **Exact RK4 · FP32** *(matched CSR FP32: 11×–22×)* | **17.1× – 28.6×** | **263× – 380×** | **94 MB** *(21.3× less)* | `< 1e-4` |
| **`central_diff` · FP64** *(opt-in 2nd-order)* | **7.2× – 17.8×** | **131× – 195×** | **104 MB** *(19.2× less)* | $O(\Delta t^2)$ *(0.1%–0.5% $f$–$k$)* |
| **`central_diff` · FP32** *(high-throughput sweeps)* | **44.0× – 74.3×** | **941× – 1,471×** | **52 MB** *(38.2× less)* | $O(\Delta t^2)$ |

> [!NOTE]
> Consumer GeForce cards throttle FP64 to 1:64 of FP32 throughput; datacenter GPUs with full-rate 1:2 FP64 (A100/H100) shift FP64 matrix-free into the memory-bandwidth-bound regime for substantially larger FP64-vs-FP64 speedups over CSR. Reproduce these benchmarks and generate publication figures on any GPU or CPU with `python tools/benchmark_matrix_free.py`.

---

## ⚙️ Advanced Guides

<details>
<summary><b>CLI Flags & Execution Backends (CPU, GPU, Implicit, SLURM)</b></summary>

```bash
wavesim -c configs/01_plate_aluminum_lamb.yaml --device cpu              # CPU (pure NumPy/SciPy)
wavesim -c configs/01_plate_aluminum_lamb.yaml --device cuda             # NVIDIA GPU (matrix-free CUDA)
wavesim -c configs/08_fluid_solid_acoustic.yaml --device cuda \
  --step-bound lanczos --precision single --no-record-energy             # Fast FP32 exact RK4
wavesim -c configs/08_fluid_solid_acoustic.yaml --device cuda \
  --integrator central_diff --step-bound lanczos --precision single      # Maximum-throughput leapfrog
wavesim -c configs/01_plate_aluminum_lamb.yaml --solver implicit         # Pure-SciPy implicit Newmark-beta
wavesim -c configs/01_plate_aluminum_lamb.yaml --device cuda --write-vtk # Export ParaView .vtr/.pvd frames
```

| Flag | Description |
| :--- | :--- |
| `-c`, `--config PATH` | YAML, TOML, or JSON configuration file |
| `--generate-config PATH` | Create a commented starter YAML file (`--force` to overwrite) |
| `--dry-run` | Print mesh, DOF, $\Delta t$, and memory estimates without running |
| `--solver {explicit,implicit}` | Explicit lumped-mass solver (default) or implicit consistent-mass Newmark-$\beta$ |
| `--engine {auto,matrix_free,csr}` | Explicit backend (`auto` uses `matrix_free` on CUDA, Lanczos, or `central_diff`) |
| `--integrator {rk4,central_diff}` | Explicit integrator: 4th-order RK4 (default) or opt-in 2nd-order leapfrog |
| `--step-bound {gershgorin,lanczos}` | Explicit stability bound (`lanczos` gives tighter ~1.4×–2.0× larger $\Delta t$) |
| `--record-energy` / `--no-record-energy` | Toggle acoustic fluid energy diagnostic recording (default: enabled) |
| `--cuda-graphs` / `--no-cuda-graphs` | Toggle CUDA Graph capture on GPU matrix-free runs (default: enabled) |
| `--write-vtk` | Export binary zlib-compressed VTK `.vtr` + `.pvd` wavefield snapshots |
| `--structure-mode MODE` | Override structure layout (`1_layer`, `N_layers`, `halfspace`, `plate_on_halfspace`, `plate_in_halfspaces`) |
| `--device DEV` | `auto`, `cpu`, `cuda`, or `cuda:N` |
| `--precision {double,single}` | Precision for explicit integration (`implicit` always uses `float64`) |
| `--output DIR` | Custom output directory |
| `--postprocess NPZ` | Re-run analysis on an existing `sensor_data.npz` |
| `--no-postprocess` | Skip figure generation |
| `--min-frequency`, `--max-frequency Q` | Override mesh resolution frequency bounds (SI or unit string, e.g., `"2 MHz"`) |
| `--f-min`, `--f-max`, `--k-min`, `--k-max Q` | Dispersion plot limits (SI or unit string, e.g., `"2 MHz"`, `"3 rad/mm"`) |
| `--duration S`, `--dt S`, `--cfl F` | Override duration, max time step, or CFL factor |
| `--usetex` / `--no-usetex` | Enable or disable external LaTeX rendering (default: disabled) |
| `-q` / `-v` / `--version` | Quiet output, verbose debug logs, or print version |

**Minimal SLURM GPU script (standard Python venv):**

```bash
#!/bin/bash
#SBATCH --job-name=wavesim_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00

source ~/venvs/wavesim/bin/activate
wavesim -c configs/08_fluid_solid_acoustic.yaml --device cuda --no-usetex
```

</details>

<details>
<summary><b>Supported Physics, Materials & Boundaries</b></summary>

- **Layer layouts**: `1_layer`, `N_layers`, `halfspace`, `plate_on_halfspace`, `plate_in_halfspaces` (bottom-to-top).
- **Materials**: `isotropic`, `anisotropic` (`[C11, C12, C16, C22, C26, C66]`), `viscoelastic` (Kelvin–Voigt `C` and `Cv`), and inviscid acoustic `fluid` (`rho`, `c` or `K`).
- **Sources**: Solid `traction`, or fluid `acoustic_pressure`, `acoustic_normal_acceleration`, and `acoustic_volume`, using `ricker` or Hann-windowed `tone_burst` pulses.
- **Boundaries**: Absorbing sponges on lateral/half-space edges; `rigid`, `pressure_release`, or `radiation` conditions on exterior fluid faces.
- **Observables**: `displacement` / `velocity` in solids; `pressure` / `particle_velocity` in fluids (`auto` picks the natural observable).

</details>

<details>
<summary><b>Python API Quickstart</b></summary>

```python
import wavesimfem as ws

# 1. Load config & inspect preflight estimate
cfg = ws.parse_and_resolve_config("configs/01_plate_aluminum_lamb.yaml")
estimate = ws.preflight_estimate(cfg)
print(f"Estimated DOFs: {estimate['ndofs_est']:,} | Steps: {estimate['nsteps_est']:,}")

# 2. Run simulation (explicit GPU/CPU or implicit Newmark)
archive_path, out_dir = ws.run_simulation(cfg=cfg)

# 3. Generate figures and reports
ws.plot_full_analysis(archive_path, output_dir=out_dir, f_max=2.0e6, k_max=3000.0, usetex=False)
ws.write_structure_report(archive_path, output_dir=out_dir, usetex=False)

# 4. High-throughput concurrent 3D-grid GPU parameter sweep (auto-batches compatible meshes)
sweep_cfgs = [
    ws.parse_and_resolve_config(custom_cfg={**cfg, "f_center": f, "duration": 1.25e-4})
    for f in (0.5e6, 1.0e6, 1.5e6)
]
results = ws.run_batched_sweep(
    sweep_cfgs,
    device="cuda",
    precision="single",
    step_bound="lanczos",
    integrator="rk4",
    batch_size="auto",
)
```

</details>

<details>
<summary><b>Troubleshooting</b></summary>

- **Missing LaTeX error**: Pass `--no-usetex` (or set `output.usetex: false` in YAML) to use Matplotlib's built-in math fonts without installing TeX.
- **`--device cuda` fails**: Make sure `cupy-cuda12x` matches your NVIDIA driver/CUDA version; explicit `--device cuda` exits with code `3` instead of silently falling back to CPU.

</details>

<details>
<summary><b>Testing & Verification (for Developers)</b></summary>

WaveSimFEM is verified against analytical dispersion relations (Lamb, Rayleigh, Scholte modes), acoustic cavity resonances, oblique transmission benchmarks, and direct operator parity checks:

```bash
pip install -e ".[dev]"              # Add .[cuda,dev] on NVIDIA GPU hosts
python -m pytest                     # Full test suite (CPU + live CUDA if available)
python -m pytest -m "not slow"       # Fast subset
python tools/verify_acoustics.py --case all
python tools/benchmark_matrix_free.py --output bench_out  # Reproducible GPU/CPU benchmark + figures
```

Every push and PR runs pure-`pip` CI ([`tests.yml`](https://github.com/ductho-le/WaveSimFEM/blob/main/.github/workflows/tests.yml)): Ruff lint/format, the full CPU pytest matrix on Python 3.11 & 3.12 with coverage, and wheel/sdist build + isolated smoke tests (`tools/smoke_installed.py`).

</details>

---

## 🗂️ Project Structure

```text
WaveSimFEM/
├── src/wavesimfem/
│   ├── matrix_free/   # Standalone Q1/Q2 matrix-free engine (model, bounds, CPU, CUDA, batched, kernels/)
│   ├── sparse_ops.py  # Vectorized pure-SciPy Kronecker CSR operator assembly
│   ├── implicit.py    # Pure-SciPy consistent-mass implicit Newmark-beta solver
│   ├── solvers.py     # Unified solver orchestration & pure-SciPy/CuPy explicit CSR engine
│   ├── vtk_export.py  # Native binary zlib-compressed ParaView VTK (.vtr/.pvd) exporter
│   └── ...            # Config, materials, sources, CLI, dispersion/Lamb/characterisation analysis
├── configs/           # Annotated template.yaml and 8 flagship example configurations
├── notebooks/         # Interactive quickstart notebook
├── tools/             # Benchmarks, analytical acoustic verification, and release/packaging utilities
├── tests/             # Organized into unit/, solvers/, matrix_free/, and postprocess/ suites
├── pyproject.toml     # Pure-pip packaging, pytest, coverage, and Ruff configuration
├── CHANGELOG.md       # Semantic version history
└── CITATION.cff       # Machine-readable citation metadata
```

---

## 📖 Documentation

- [Configuration & Physics Guide](https://github.com/ductho-le/WaveSimFEM/blob/main/configs/README.md) — detailed discretization, material, and verification reference
- [Full YAML Template](https://github.com/ductho-le/WaveSimFEM/blob/main/configs/template.yaml) — every parameter documented inline
- [Quickstart Notebook](https://github.com/ductho-le/WaveSimFEM/blob/main/notebooks/quickstart.ipynb) — interactive end-to-end walkthrough
- [Changelog](https://github.com/ductho-le/WaveSimFEM/blob/main/CHANGELOG.md) · [Contributing](https://github.com/ductho-le/WaveSimFEM/blob/main/.github/CONTRIBUTING.md) · [Security Policy](https://github.com/ductho-le/WaveSimFEM/blob/main/.github/SECURITY.md)

---

## 📜 Citation

If you use WaveSimFEM in your research, please cite:

```bibtex
@software{le2026wavesimfem,
  author    = {Le, Ductho},
  title     = {{WaveSimFEM}: A standalone matrix-free {GPU} finite element framework for coupled acoustic and elastic wave propagation in layered media},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24423592},
  url       = {https://doi.org/10.5281/zenodo.24423592}
}
```

Or in APA format:
> Le, D. (2026). *WaveSimFEM: A standalone matrix-free GPU finite element framework for coupled acoustic and elastic wave propagation in layered media* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24423592

*Machine-readable citation metadata is available in [`CITATION.cff`](https://github.com/ductho-le/WaveSimFEM/blob/main/CITATION.cff).*

---

## 📄 License

Licensed under the [MIT License](https://github.com/ductho-le/WaveSimFEM/blob/main/LICENSE).

---

<div align="center">

**[Ductho Le](mailto:ductho.le@outlook.com)** · School of Biomedical Engineering, International University – VNU HCMC

[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--3073--1416-a6ce39?style=plastic&logo=orcid&logoColor=white)](https://orcid.org/0000-0002-3073-1416)
[![Google Scholar](https://img.shields.io/badge/Google_Scholar-4285F4?style=plastic&logo=google-scholar&logoColor=white)](https://scholar.google.ca/citations?user=OlwMr9AAAAAJ)
[![ResearchGate](https://img.shields.io/badge/ResearchGate-00CCBB?style=plastic&logo=researchgate&logoColor=white)](https://www.researchgate.net/profile/Ductho-Le)

</div>
