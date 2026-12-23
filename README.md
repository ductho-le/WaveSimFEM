<div align="center">

<img alt="WaveSimFEM" src="https://raw.githubusercontent.com/ductho-le/WaveSimFEM/main/assets/logo-banner.svg" width="580">

### A GPU-Accelerated Finite Element Framework for Coupled Acoustic–Elastic Wave Propagation and Scattering

**General 2D FEM · Fluid–solid coupling · Matrix-free CUDA · CAD & cracks**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg?style=plastic&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![NumPy / SciPy](https://img.shields.io/badge/CPU-NumPy%20%2F%20SciPy-013243.svg?style=plastic&logo=numpy&logoColor=white)](https://scipy.org/)
[![CUDA / CuPy](https://img.shields.io/badge/CUDA-CuPy-76B900.svg?style=plastic&logo=nvidia&logoColor=white)](https://cupy.dev/)
<br>
[![CI](https://img.shields.io/github/actions/workflow/status/ductho-le/WaveSimFEM/tests.yml?branch=main&style=plastic&logo=githubactions&logoColor=white&label=CI)](https://github.com/ductho-le/WaveSimFEM/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=plastic)](https://github.com/ductho-le/WaveSimFEM/blob/main/LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24423592-008080.svg?style=plastic)](https://doi.org/10.5281/zenodo.24423592)

[Install](#installation) · [First simulation](#your-first-simulation) · [Examples](#example-configurations) · [Irregular domains](#irregular-domains-cad-and-cracks) · [Results](#reading-and-visualizing-results) · [Troubleshooting](#troubleshooting)

</div>

## What is WaveSimFEM?

WaveSimFEM simulates how **coupled acoustic and elastic waves propagate, scatter,
and interact across general two-dimensional geometries**—from flat layered
waveguides to curved inclusions, planar CAD parts, and cracks. Describe your
geometry, materials, wave source, and virtual sensors in a YAML file, then run
`wavesim`—no finite element programming required.

Each simulation saves receiver waveforms and model settings. Layered models also
support built-in B-scans and frequency–wavenumber dispersion plots, while optional
ParaView snapshots let you watch the wavefield evolve in either type of domain.

Typical applications include ultrasonic inspection, guided waves in plates and
composites, surface waves in geophysics, biomedical ultrasound, and acoustic
scattering from elastic objects.

```text
Geometry + materials + source + sensors (YAML)
                       ↓
                wavesim -c model.yaml
                       ↓
           Receiver data + settings + optional plots/VTK
```

The core installs via `pip` using NumPy, SciPy,
Matplotlib, and PyYAML. NVIDIA acceleration uses optional CuPy; CAD and irregular
meshing use optional Gmsh.

### Choose the right workflow

| Your model | How to define it | Results |
| :-- | :-- | :-- |
| Flat plate, laminate, halfspace, or fluid–solid stack | Specify layers, thicknesses, and materials | Waveforms, B-scans, dispersion plots, and optional wavefield snapshots |
| Curved object, defect, crack, or imported geometry | Use a built-in geometry, Gmsh mesh, or planar CAD file | Waveforms, receiver coordinates, and optional wavefield snapshots |

Solids use **2D plane strain**; fluids use inviscid scalar-pressure acoustics.
Solid–fluid interfaces transmit normal traction and motion with tangential slip.
This is not a 3D solver, a nonlinear fracture solver, or a model of transducer mechanics.

## Installation

Python **3.11 or newer** is required. WaveSimFEM runs on Linux, macOS, and
Windows. Install it with `pip` in your preferred Python environment.

Choose the installation that matches your model and hardware:

| Installation | Command |
| :-- | :-- |
| CPU, layered models | `python -m pip install wavesimfem` |
| NVIDIA GPU, layered models | `python -m pip install "wavesimfem[cuda]"` |
| CPU, including CAD and irregular domains | `python -m pip install "wavesimfem[gmsh]"` |
| NVIDIA GPU, including CAD and irregular domains | `python -m pip install "wavesimfem[cuda,gmsh]"` |
| Differentiable inversion (`PyTorch` adjoint) | `python -m pip install "wavesimfem[cuda,gmsh,torch]"` |

- **NVIDIA:** install a driver compatible with the bundled CUDA 12.x libraries.
  Check the driver with `nvidia-smi`. The `cuda` extra installs
  `cupy-cuda12x[ctk]`; a separate system CUDA Toolkit normally is not necessary.
- **macOS / non-NVIDIA machines:** use the CPU installation. Apple Metal/MPS and
  AMD GPU execution are not supported.
- **Linux + Gmsh:** if importing Gmsh reports `libGLU.so.1` missing, install your
  distribution's GLU library; on Ubuntu/Debian: `sudo apt-get install libglu1-mesa`.

<details>
<summary><b>Optional: create an isolated Python environment</b></summary>

With Python's built-in virtual environments:

```sh
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS/Linux, or
`.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run an installation
command from the table above.

Alternatively, with Conda:

```sh
conda create -n wavesim python=3.11 pip -y
conda activate wavesim
```

</details>

### Check the installation

```sh
wavesim --version
wavesim --help
```

If the `wavesim` command is not available, activate the environment where you
installed the package, or use `python -m wavesimfem` instead of `wavesim`.

### Download the examples

The examples used below are in the repository's `configs/` directory; installing
the package does not download them into your working folder. Get them by cloning
the repository, or use **Code → Download ZIP** on GitHub and extract the archive:

```sh
git clone https://github.com/ductho-le/WaveSimFEM.git
cd WaveSimFEM
```

You can also download individual YAML files from the [example list](#example-configurations).
To start without downloading examples, generate a model with
`wavesim --generate-config my_model.yaml`.

<details>
<summary><b>Optional: install directly from the source repository</b></summary>

After cloning the repository, install from its root directory:

```sh
# CPU, including CAD and irregular meshing
python -m pip install ".[gmsh]"
```

```sh
# NVIDIA GPU, including CAD and irregular meshing
python -m pip install ".[cuda,gmsh]"
```

Omit the extras for a CPU-only installation of layered models:
`python -m pip install .`.

</details>

## Your first simulation

Open a terminal in the downloaded `WaveSimFEM` folder. Example 01 models a 1 MHz
excitation in a 3 mm aluminum plate, with virtual sensors recording guided waves
along the plate.

**1. Preview the model and resource estimates:**

```sh
wavesim -c configs/01_plate_aluminum_lamb.yaml --device cpu --dry-run
```

**2. Run on CPU:**

```sh
wavesim -c configs/01_plate_aluminum_lamb.yaml --device cpu --no-usetex
```

Or use an **NVIDIA GPU**:

```sh
wavesim -c configs/01_plate_aluminum_lamb.yaml --device cuda --no-usetex
```

**3. Open the results:**

- `results_01_plate_aluminum_lamb/full_analysis.png`: waveforms, B-scan, and dispersion summary.
- `results_01_plate_aluminum_lamb/sensor_data.npz`: numerical receiver data.
- `results_01_plate_aluminum_lamb/simulation_config.yaml`: resolved settings and runtime metadata.

A **B-scan** displays the waveforms across the sensor array; the **dispersion
plot** shows how wave content is distributed over frequency and wavenumber.

Use `--output results_my_case` to choose a different directory. Use a separate
directory for each case or resolution; repeated runs can replace previous outputs.

**Before a large study:** refine the mesh, reduce the time step, and enlarge the
domain/sponge to check convergence. A successful run or stable time step does not
by itself establish physical accuracy.

## Example configurations

| File | Model / intended use |
| :-- | :-- |
| [01 · Aluminum plate](configs/01_plate_aluminum_lamb.yaml) | Lamb waves in a 3 mm plate; ultrasonic NDE |
| [02 · CFRP laminate](configs/02_plate_cfrp.yaml) | Anisotropic guided waves in an eight-ply laminate |
| [03 · Steel halfspace](configs/03_halfspace_steel_rayleigh.yaml) | Rayleigh surface waves |
| [04 · Soil over bedrock](configs/04_plate_on_halfspace_soil_bedrock.yaml) | Seismic surface-wave propagation |
| [05 · Tissue / bone / marrow](configs/05_layers_bone_qus.yaml) | Viscoelastic quantitative ultrasound |
| [06 · Immersed plate](configs/06_plate_in_halfspaces_immersed_water.yaml) | Leaky guided waves and fluid–solid coupling |
| [07 · Water channel](configs/07_fluid_acoustic.yaml) | Pure acoustic pressure waves |
| [08 · Coupled fluid–solid stack](configs/08_fluid_solid_acoustic.yaml) | Elastic/acoustic interface propagation |
| [10 · Cylinder in water](configs/10_cylinder_faran_scattering.yaml) | Curved Q2 fluid–solid mesh, radial sponge, circular receivers; requires Gmsh |

Choose the example closest to your application and adapt its geometry and material
properties. The supplied material values are representative, not a substitute for
measurements of your specimen or site.

## Create a layered model

Generate a commented starter file:

```sh
wavesim --generate-config my_model.yaml
```

Edit it, then preview and run it:

```sh
wavesim -c my_model.yaml --dry-run
wavesim -c my_model.yaml --device cpu --no-usetex
```

The generated template starts with a layered model. The expanded reference is
[configs/template.yaml](configs/template.yaml); irregular examples are below.

### Configuration sections

| Section | What you specify |
| :-- | :-- |
| `solver` | Explicit/implicit integration, device, duration, time-step controls |
| `geometry` | Layered observation length and lateral sponge width |
| `structure` | Layer stack or custom regions and parametric geometry |
| `mesh` | Element counts for layers, or mesh source/file/size for irregular domains |
| `excitation` | Waveform, center frequency, amplitude, location, direction |
| `sensors` | Observable and receiver positions / array layout |
| `solid_boundaries` / `acoustic_boundaries` | Named boundary conditions |
| `absorbing_boundaries` | Sponge damping to reduce artificial reflections |
| `output` | Output folder, wavefield snapshots, storage and plotting options |
| `postprocess` | Layered analysis and plotting controls |

Numeric inputs use **SI units**: meters, seconds, hertz, pascals, and kg/m³.
Frequency/sampling and plot-limit fields also accept documented unit strings such
as `"2 MHz"`; other fields should use numeric SI values unless documented otherwise.
CLI overrides take precedence over file values. Unknown keys are rejected.

### Supported physics

- **Layer layouts:** `1_layer`, `N_layers`, `halfspace`, `plate_on_halfspace`,
  `plate_in_halfspaces`. List layers bottom-to-top. Halfspaces are finite truncations.
- **Materials:** isotropic (`rho`, `E`, `nu`), anisotropic (plane-strain stiffness),
  Kelvin–Voigt viscoelastic, and acoustic fluid (`rho` plus `c` or `K`).
- **Pulses:** broadband `ricker` or Hann-windowed `tone_burst` (`n_cycles`).
- **Sources:** solid `traction`; fluid `acoustic_pressure`,
  `acoustic_normal_acceleration`, or `acoustic_volume`. Custom meshes also support
  solid `body_force`. A uniform body force distributes the specified resultant
  (`traction_max` in N/m of out-of-plane depth) over the selected solid area.
  The normalized Gaussian body force can be truncated at the domain boundary.
- **Receivers:** solid `displacement` or `velocity`; fluid `pressure` or
  `particle_velocity`. Set the observable and material region explicitly in mixed models.

See the [configuration guide](configs/README.md) for layered conventions and
the [YAML reference](configs/template.yaml) for parameter details.

## Irregular domains, CAD, and cracks

Install the `gmsh` extra first. Use `structure.mode: custom_mesh` and choose a source:

| `mesh.source` | Input |
| :-- | :-- |
| `parametric_defect` | `structure.parametric.geometry`: `plate_with_defect`, `cylinder_in_fluid`, or `irregular_cavity` |
| `msh` | `mesh.file`: a conforming 2D Gmsh mesh with named Physical Groups |
| `cad` | `mesh.file`: a planar STEP/IGES/BREP model with explicit surface/curve mappings |

Use triangular or quadrilateral elements (`element_type: triangle` or `quad`),
with `degree: 1` or `2`. A mesh must use one supported element family: Tri3/Tri6/Tri7
or Quad4/Quad9. Use degree 2 for curved isoparametric edges and refine the mesh
to resolve both the geometry and the wavelengths of interest. Keep
`lumping: auto` unless you need a specific mass-lumping rule; set `lumping: cjt`
with `element_type: triangle` and `degree: 2` to enrich curved Tri6 cells with a
centroid bubble node (`Tri7`) for third-order accurate diagonal mass lumping on
triangles (exported natively as VTK cell type `34`).
For custom meshes, `--dry-run` validates the configuration but does not generate
the mesh: exact DOFs and the stability limit are computed during assembly.

<details>
<summary><b>Complete example: a plate with an internal crack</b></summary>

Save this as `cracked_plate.yaml`. It applies top traction to a plate with an
internal slit and records vertical/horizontal displacement at three receivers.

```yaml
solver:
  type: explicit
  device: cpu
  CFL: 0.5
  duration: 8.0e-6

structure:
  mode: custom_mesh
  regions:
    - name: plate
      material_model: isotropic
      rho: 2700.0
      E: 70.0e9
      nu: 0.33
  parametric:
    geometry: plate_with_defect
    length: 0.02
    thickness: 0.004
    h_mesh: 0.0005
    h_defect: 0.00025
  cracks:
    - name: slit
      endpoints: [[0.008, 0.002], [0.012, 0.002]]
      open_tips: auto

mesh:
  source: parametric_defect
  element_type: triangle
  degree: 2
  lumping: auto
  save_mesh: true

excitation:
  source_kind: traction
  source_physical_group: top
  source_type: ricker
  f_center: 250000.0
  traction_max: 1.0e6
  source_fy: -1.0
  source_center: [0.005, 0.004]
  excitation_width: 0.001

sensors:
  observable: displacement
  region: plate
  points: [[0.006, 0.003], [0.010, 0.003], [0.014, 0.003]]

output:
  output_dir: results_cracked_plate
  write_vtk: true
  target_snapshots: 40
  quick_plot: false

postprocess:
  run_postprocess: false
```

```sh
wavesim -c cracked_plate.yaml --device cpu
```

This short demonstration has reflecting outer boundaries. For a scattering
simulation with a radial absorbing region, use Example 10:

```sh
wavesim -c configs/10_cylinder_faran_scattering.yaml --device cpu --write-vtk
```

Example 10 provides a transient cylinder-in-water setup and analytical scattering
helpers are available in `wavesimfem.scattering`. It does **not** automatically
perform a Faran comparison or subtract an incident field. A quantitative
scattered-field study needs a matching background run and convergence checks.

</details>

### Import a mesh or CAD model

Inspect entity tags or mesh quality first:

```sh
wavesim --inspect-mesh specimen.msh
wavesim --inspect-mesh specimen.step
```

For **MSH files**, assign named 2D Physical Groups to material regions and named
1D Physical Groups to loaded/constrained boundaries in Gmsh. Match the surface
names in `structure.regions[].name`, or specify their `physical_tag` explicitly.

For **CAD files**, add mappings to the `mesh` section of a complete custom-mesh
configuration (the tags below are placeholders; use your inspected model's tags):

```yaml
mesh:
  source: cad
  file: specimen.step
  element_type: triangle
  degree: 2
  mesh_size: 0.0005
  cad_units: M
  region_surfaces: {plate: [1]}
  boundary_curves: {loaded: [2], clamped: [4]}

solid_boundaries:
  clamped: fixed

excitation:
  source_kind: traction
  source_physical_group: loaded
  f_center: 250000.0
  traction_max: 1.0e6
```

- Map **all surfaces exactly once**, without overlapping material assignments.
  `physical_tag` means a Physical Group tag, **not** a CAD surface entity tag.
- CAD input must lie in the x–y plane (`z = 0`). Use inspection and your CAD/Gmsh
  tools to identify the correct faces and edges.
- Verify coordinate units before solving. `cad_units` controls the OCC import
  target unit; `unit_scale` is an additional coordinate multiplier. Do not apply
  the same conversion twice.
- Select source and boundary groups on the appropriate solid or fluid region.
  Solid boundary conditions are `free`, `fixed`, `roller_x`, and `roller_y`; fluid conditions are
  `rigid`, `pressure_release`, and `radiation`.
- Boundary-source centers can be inferred on the selected edge. Interior Gaussian
  sources require `source_center: [x, y]` or both `source_x` and `source_y`.
- Imported MSH cracks require an **unsplit embedded curve Physical Group**.
  `open_tips: auto` preserves internal shared tips and opens exterior endpoints.
  Do not request splitting again when loading an already-split mesh: omit its
  `structure.cracks` entry. For fluid cracks, `fluid_bc: pressure_release` sets
  zero pressure on both crack faces; the default is rigid.

Use explicit `sensors.points` or `sensors.layout` (`line`, `circle`, or `arc`) on
custom meshes. Put receivers inside the intended phase; avoid placing them on a
crack or interface unless the side is unambiguous.

**Results for custom domains:** receiver data and optional wavefield snapshots
are saved, but layered B-scan, dispersion, and Lamb-mode postprocessing does not
apply. Analyze the `.npz` waveforms in Python or view the wavefield in ParaView;
these runs do not generate `full_analysis.png`.

## Solver and GPU options

Start with default precision (`double`) and RK4. Optimize only after validating
the model against a converged reference.

| Option | Layered models | Irregular models |
| :-- | :-- | :-- |
| Explicit RK4 (`type: explicit`) | CPU/GPU; matrix-free (`Q1–Q5`) or CSR | CPU/GPU CSR |
| Implicit Newmark / Generalized-α (`type: implicit`, `rho_inf`) | CPU, consistent mass (`rho_inf: null` or `[0, 1]`) | CPU, consistent mass |
| `engine: matrix_free` | `Q1–Q5` structured grids (`exact` for `Q1/Q2`, collocated `gll` for `Q3–Q5`) | Not supported |
| `integrator: rkl2_split` | Matrix-free & CSR (CPU/CUDA Graphs); lifts stiff damping CFL limits | CPU/GPU CSR CUDA Graphs |
| `integrator: central_diff` | Matrix-free only (`Q1–Q5`), second order without damping | Not supported |
| `step_bound: certified` | Certified local element and interface bounds capped by Gershgorin | Element, row-chunked sparse-product, and row-sum bounds |
| `subcycling: auto` or `<int>` | 2-level horizontal-slab `LTS-RK4` (`Q1–Q5`) on CPU/CUDA Graphs | 2-level CSR `LTS-RK4` on CPU/CUDA Graphs |
| CUDA Graphs / concurrent batched sweeps | Matrix-free CUDA Graphs (`Q1–Q5`) & 3D-grid batching (`Q1/Q2` RK4/CD2) | Fused sparse CUDA Graphs (single run) |

`engine: auto` selects the appropriate path. `--device cuda` explicitly requires
an available GPU; `--device auto` may choose CPU. Implicit solves use SciPy on CPU.

```sh
# Layered GPU run with high-order Q4 GLL spectral elements
wavesim -c configs/01_plate_aluminum_lamb.yaml --device cuda --degree 4 --step-bound certified

# Layered GPU run in single precision with certified local time stepping (LTS-RK4)
wavesim -c configs/08_fluid_solid_acoustic.yaml --device cuda --precision single --step-bound certified --subcycling auto

# Stiff viscoelastic / high-beta damping: Proposition 2 RKL2-split explicit integrator
wavesim -c configs/05_layers_bone_qus.yaml --device cuda --integrator rkl2_split --step-bound certified

# Layered matrix-free leapfrog: faster, but a different time discretization
wavesim -c configs/01_plate_aluminum_lamb.yaml --device cuda --integrator central_diff

# CPU implicit Generalized-alpha solve with tunable high-frequency dissipation (rho_inf in [0, 1])
wavesim -c configs/01_plate_aluminum_lamb.yaml --solver implicit --rho-inf 0.8 --device cpu
```

The default explicit stability bound is `gershgorin`. The alternative
`--step-bound certified` usually allows larger time steps. It takes the minimum
of certified local element spectra, an analytic (layered) or row-chunked sparse
(irregular) interface bound, and Gershgorin, without iterative Krylov matvecs,
so every step it approves is provably stable. The legacy spelling
`--step-bound lanczos` is still accepted as an alias. Check convergence in both
mesh size and time step: a stable step is not automatically an accurate one.

`central_diff` uses one force evaluation per step. Its damping force uses the
previous half-step velocity, which can reduce temporal accuracy to first order
with sponges, material damping, or radiation boundaries. Use RK4 and compare
successive time-step refinements when attenuation or phase accuracy matters.

`--max-frequency` changes the analysis/sampling band, not the mesh resolution.

## Reading and visualizing results

### Receiver and source metadata

For irregular meshes, `sensor_regions` in the NPZ file records the material
used for each receiver projection. The scalar `sensor_region` reads `multiple`
when the array spans several materials. Specify `sensors.region` to select
a side at a material interface. A material can use a different name from the
Gmsh surface group when its unique numeric `physical_tag` is supplied.

For `acoustic_volume`, the right-hand side of the pressure equation has units
s⁻². A custom mesh with a Gaussian profile and a specified width uses
`q = A s(t) exp(-r²/(2σ²)) / (2πσ²)`, where `σ = excitation_width / 3`.
Here `source_amplitude` is the integrated strength A in m²/s². Uniform and
layered volume profiles use amplitudes in s⁻². The archive records both
`source_units` for the equation and `source_amplitude_units` for the input.

### Files in the output directory

| File | Contents |
| :-- | :-- |
| `sensor_data.npz` | Receiver histories, times, coordinates, units, metadata |
| `simulation_config.yaml` | Resolved configuration and runtime provenance |
| `full_analysis.png` / `.pdf` | Layered analysis, when enabled |
| `wave_physics/`, `lamb_modes/`, `characterisation/` | Optional eligible layered reports |
| `solid_wavefield.pvd` / `fluid_pressure.pvd` | ParaView time collections, when VTK export is enabled |
| `vtk_snapshots/*.vtr` or `*.vtu` | Structured or unstructured wavefield frames |
| `mesh.msh` | Custom mesh when `mesh.save_mesh: true` |

Histories have shape **`(number_of_recorded_times, number_of_sensors)`**.
Recording can be decimated: the saved `times` are receiver sampling times, not
necessarily every solver step. Read the archive's observable and units before
interpreting a waveform.

```python
import numpy as np

with np.load("results_01_plate_aluminum_lamb/sensor_data.npz", allow_pickle=False) as data:
    times = data["times"]
    coordinates = data["sensor_coords"]  # (n_sensors, 2), in meters
    key = (
        "sensor_data_pressure"
        if "sensor_data_pressure" in data
        else "sensor_data_vy"
        if "sensor_data_vy" in data
        else "sensor_data_y"
    )
    waveforms = data[key]  # Pa for pressure; motion depends on observable

print(times.shape, coordinates.shape, waveforms.shape)
```

Solid displacement archives use `sensor_data_x` and `sensor_data_y`; solid velocity
and fluid particle-velocity archives use `sensor_data_vx` and `sensor_data_vy`;
pressure archives use `sensor_data_pressure`.

### ParaView animation

1. Set `output.write_vtk: true` or pass `--write-vtk` when running.
2. Open the generated `.pvd` file in [ParaView](https://www.paraview.org/).
3. Click **Apply**, select the displacement or pressure field, and press **Play**.
4. Use **File → Save Animation** to export a video.

Control the approximate frame count with `output.target_snapshots`. Snapshot
output can consume substantial disk space; it is disabled by default.

### Replot a layered run without solving again

```sh
wavesim --postprocess results_01_plate_aluminum_lamb/sensor_data.npz --f-max "2 MHz" --k-max "3 rad/mm" --no-usetex
```

### Python API

```python
import wavesimfem as ws

cfg = ws.parse_and_resolve_config("configs/01_plate_aluminum_lamb.yaml")
archive_path, output_dir = ws.run_simulation(cfg=cfg)

# Generate analysis plots for this layered model.
ws.plot_full_analysis(archive_path, output_dir=output_dir, usetex=False)
```

The same `run_simulation` entry point accepts custom-mesh configurations.
For parameter studies on compatible structured meshes, use `ws.run_batched_sweep`.

### Differentiable waveform inversion (`PyTorch`)

With the `torch` extra installed (`pip install "wavesimfem[torch]"`),
`ws.DifferentiableWaveSolver` exposes exact checkpointed discrete-RK4 gradients
over solid scalar/Voigt stiffness, solid density, Kelvin–Voigt damping, fluid
bulk/density scales, and source waveforms via zero-copy `DLPack` on CUDA (or
NumPy on CPU) with Proposition 1 stability validation on every trial step:

```python
import torch
import wavesimfem as ws

cfg = ws.parse_and_resolve_config("configs/02_plate_cfrp.yaml")
model = ws.build_problem(cfg)
solver = ws.DifferentiableWaveSolver(model, device="auto", precision="double")

scale = torch.ones(solver.n_solid_regions, dtype=torch.float64, requires_grad=True)
pred = solver(stiffness_scale=scale)  # (n_samples, n_sensors, 2)
pred.pow(2).mean().backward()  # exact discrete RK4 adjoint in scale.grad
```

## Troubleshooting

| Symptom | What to do |
| :-- | :-- |
| `wavesim` not found | Activate the correct environment, or run `python -m wavesimfem`. Check `python -c "import sys; print(sys.executable)"`. |
| Example config not found | Run from the repository root, download the example, or generate one with `--generate-config`. |
| Gmsh import fails on Linux | Install the missing system library, commonly `libglu1-mesa` on Ubuntu/Debian. |
| CUDA unavailable / DLL loading error | Check `nvidia-smi`, install the `cuda` extra in the active environment, and avoid multiple CuPy variants. Use `--device cpu` to isolate a GPU setup problem. |
| Unknown Physical Group / empty boundary | Inspect the mesh and verify group names, dimensions, CAD mappings, and the selected material region. |
| No plots after a custom-mesh run | Expected: layered postprocessing is skipped. Use receiver data and `.vtu`/`.pvd` wavefields. |
| LaTeX or font errors | Pass `--no-usetex`; external TeX is optional. |
| Reflections, weak signals, or inaccurate waves | Check source placement/amplitude, receiver phase, mesh/time convergence, boundary conditions, and sponge extent. |

If you need help, open a [discussion](https://github.com/ductho-le/WaveSimFEM/discussions)
or [issue](https://github.com/ductho-le/WaveSimFEM/issues) with your operating system,
WaveSimFEM version, configuration file, command, and error message.

## Documentation and support

- [Configuration guide](configs/README.md) and [annotated YAML reference](configs/template.yaml)
- [Interactive quickstart notebook](notebooks/quickstart.ipynb)
- [Changelog](CHANGELOG.md) · [Contributing](.github/CONTRIBUTING.md) · [Security policy](.github/SECURITY.md)
- [Discussions](https://github.com/ductho-le/WaveSimFEM/discussions) · [Issue tracker](https://github.com/ductho-le/WaveSimFEM/issues)

## Citation and license

If WaveSimFEM contributes to your research, cite the software record and report
the version used. Machine-readable metadata is in [CITATION.cff](CITATION.cff).

```bibtex
@software{le2026wavesimfem,
  author    = {Le, Ductho},
  title     = {{WaveSimFEM}: A {GPU}-accelerated finite element framework for coupled acoustic--elastic wave propagation and scattering},
  version   = {1.4.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24423592},
  url       = {https://doi.org/10.5281/zenodo.24423592}
}
```

Released under the [MIT License](LICENSE).

---

<div align="center">

**[Ductho Le](mailto:ductho.le@outlook.com)** · School of Biomedical Engineering, International University – VNU HCMC

[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--3073--1416-a6ce39?style=plastic&logo=orcid&logoColor=white)](https://orcid.org/0000-0002-3073-1416)
[![Google Scholar](https://img.shields.io/badge/Google_Scholar-4285F4?style=plastic&logo=google-scholar&logoColor=white)](https://scholar.google.ca/citations?user=OlwMr9AAAAAJ)
[![ResearchGate](https://img.shields.io/badge/ResearchGate-00CCBB?style=plastic&logo=researchgate&logoColor=white)](https://www.researchgate.net/profile/Ductho-Le)

</div>
