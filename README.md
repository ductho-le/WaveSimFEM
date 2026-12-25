<div align="center">

<img alt="WaveSimFEM" src="https://raw.githubusercontent.com/ductho-le/WaveSimFEM/main/assets/logo-banner.svg" width="580">

### A GPU-Accelerated Finite Element Framework for Coupled Acoustic-Elastic Wave Propagation and Scattering

**General FEM · Fluid-solid coupling · Matrix-free CUDA · CAD and cracks**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg?style=plastic&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![NumPy / SciPy](https://img.shields.io/badge/CPU-NumPy%20%2F%20SciPy-013243.svg?style=plastic&logo=numpy&logoColor=white)](https://scipy.org/)
[![CUDA / CuPy](https://img.shields.io/badge/CUDA-CuPy-76B900.svg?style=plastic&logo=nvidia&logoColor=white)](https://cupy.dev/)
<br>
[![CI](https://img.shields.io/github/actions/workflow/status/ductho-le/WaveSimFEM/tests.yml?branch=main&style=plastic&logo=githubactions&logoColor=white&label=CI)](https://github.com/ductho-le/WaveSimFEM/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=plastic)](https://github.com/ductho-le/WaveSimFEM/blob/main/LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24423592-008080.svg?style=plastic)](https://doi.org/10.5281/zenodo.24423592)

[Install](#installation) · [First simulation](#your-first-simulation) · [Examples](#example-configurations) · [Irregular domains](#irregular-domains-cad-and-cracks) · [Results](#reading-and-visualizing-results) · [Maturity & support](#feature-maturity-and-platform-support) · [Troubleshooting](#troubleshooting)

</div>

## What is WaveSimFEM?

WaveSimFEM simulates linear acoustic and elastic waves across general geometries. You can model flat layered plates, anisotropic laminates, curved inclusions, imported computer-aided design (CAD) parts, and zero-thickness cracks. Instead of writing finite element code, you describe the geometry, materials, wave source, and virtual sensors in a YAML file and run the `wavesim` command. Common applications include ultrasonic inspection, guided-wave testing in plates and composites, surface waves in geophysics, medical ultrasound, and acoustic scattering from elastic objects.

Every simulation saves receiver time histories and the exact resolved settings in one output folder. Layered runs can also produce B-scans, frequency-wavenumber dispersion maps, and mode reports automatically. Optional ParaView snapshots let you inspect the full wavefield over time in both layered and irregular domains. The core package installs with `pip` and relies only on NumPy, SciPy, Matplotlib, and PyYAML. Optional extras add NVIDIA GPU execution with CuPy, irregular meshing with Gmsh, differentiable inversion with PyTorch, algebraic multigrid preconditioning with PyAMG, and multi-GPU execution with `mpi4py`.

```text
Geometry + materials + source + sensors (YAML)
                       ↓
                wavesim -c model.yaml
                       ↓
           Receiver data + settings + optional plots/VTK
```

### Choose the right workflow

Two workflows cover the geometries supported by the package. Pick the layered workflow for flat stacks of plates, halfspaces, and fluid layers, because it uses fast structured grids and built-in dispersion analysis. Pick the irregular workflow for curved shapes, cavities, defects, cracks, or external meshes, because it builds conforming unstructured finite element grids.

| Your model | How to define it | Main outputs |
| :-- | :-- | :-- |
| Flat plate, laminate, halfspace, or fluid-solid stack | Set `geometry.dimension` (`2` or `3`), then list layers, thicknesses, and materials | Waveforms, B-scans, dispersion, SH and slowness reports, and `.vtr` or `.pvtr` snapshots |
| Curved object, defect, crack, or imported mesh | Choose a built-in shape, a Gmsh `.msh` file, or a STEP, IGES, or BREP file | Waveforms, receiver coordinates, and `.vtu` wavefield snapshots |

Solids use plane strain in 2D and full linear elasticity in 3D, with isotropic, anisotropic, and Kelvin-Voigt viscoelastic material models. In 3D, anisotropic solids accept full 6×6 Voigt stiffness tensors and optional Bond ply rotations about the vertical axis. Fluids use inviscid scalar-pressure acoustics without artificial shear. Solid-fluid interfaces transmit normal traction and normal motion while allowing free tangential slip. The solver models linear wave propagation only and does not include nonlinear fracture mechanics or electromechanical transducer models.

## Installation

WaveSimFEM requires Python 3.11 or newer and runs on Linux, macOS, and Windows. Install the package with `pip` inside your preferred Python environment using the option that matches your hardware and workflow.

| Target setup | Command |
| :-- | :-- |
| CPU only, layered models | `python -m pip install wavesimfem` |
| NVIDIA GPU, layered models | `python -m pip install "wavesimfem[cuda]"` |
| CPU only, with CAD and irregular domains | `python -m pip install "wavesimfem[gmsh]"` |
| NVIDIA GPU, with CAD and irregular domains | `python -m pip install "wavesimfem[cuda,gmsh]"` |
| Differentiable inversion with PyTorch | `python -m pip install "wavesimfem[cuda,gmsh,torch]"` |
| Implicit algebraic multigrid with PyAMG | `python -m pip install "wavesimfem[amg]"` |
| Multi-GPU and multi-rank MPI with `mpi4py` | `python -m pip install "wavesimfem[cuda,mpi]"` |

On NVIDIA systems, install a GPU driver that supports CUDA 12.x and verify it with `nvidia-smi`. The `cuda` extra installs `cupy-cuda12x[ctk]`, so a separate system CUDA Toolkit is normally unnecessary. On macOS and other machines without an NVIDIA GPU, install the CPU package because Apple Metal and AMD GPUs are not supported. On Linux systems using the `gmsh` extra, install the OpenGL GLU runtime library if Gmsh reports a missing `libGLU.so.1` file, for example by running `sudo apt-get install libglu1-mesa` on Ubuntu or Debian.

<details>
<summary><b>Optional: create an isolated Python environment</b></summary>

Create a clean virtual environment before installing so project dependencies stay separate from system packages. Activate it with `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\Activate.ps1` in Windows PowerShell, then run one installation command from the table above. Conda users can create a matching environment with `conda create -n wavesim python=3.11 pip -y` and `conda activate wavesim`.

```sh
python -m venv .venv
```

</details>

### Check the installation

Confirm that the command-line entry point works before running a simulation. If your shell cannot find the `wavesim` command, activate the Python environment where you installed the package or invoke `python -m wavesimfem` directly. Both commands accept identical options and produce the same outputs. Pass `--version --verbose` to inspect the feature maturity matrix and detected optional backends without importing heavy dependencies.

```sh
wavesim --version
wavesim --version --verbose
wavesim --help
```

### Download the examples

Installing the wheel from PyPI does not copy the example YAML files into your working folder. To run the examples below, clone the repository with Git or download and extract the ZIP archive from GitHub. You can also download individual configuration files from the example table or create a starter file directly with `wavesim --generate-config my_model.yaml`.

```sh
git clone https://github.com/ductho-le/WaveSimFEM.git
cd WaveSimFEM
```

<details>
<summary><b>Optional: install directly from the source repository</b></summary>

After cloning the repository, run `pip` from the repository root to install the local source tree. Use `python -m pip install .` for CPU-only layered simulations, `python -m pip install ".[gmsh]"` to add irregular meshing on CPU, or `python -m pip install ".[cuda,gmsh]"` to add both NVIDIA GPU acceleration and irregular meshing.

```sh
# CPU with CAD and irregular meshing
python -m pip install ".[gmsh]"

# NVIDIA GPU with CAD and irregular meshing
python -m pip install ".[cuda,gmsh]"
```

</details>

## Your first simulation

Open a terminal inside the `WaveSimFEM` repository folder to run your first benchmark. Example 01 models a 1 MHz surface pulse in a 3 mm aluminum plate and records guided Lamb waves along an array of receivers. Before running the solver, preview the mesh spacing, estimated degree-of-freedom count, and memory usage with `--dry-run`.

```sh
wavesim -c configs/01_plate_aluminum_lamb.yaml --device cpu --dry-run
```

Once the preflight numbers look reasonable for your machine, run the simulation on CPU or switch `--device cpu` to `--device cuda` on an NVIDIA GPU. Passing `--no-usetex` uses Matplotlib's built-in serif fonts so no external LaTeX installation is required.

```sh
wavesim -c configs/01_plate_aluminum_lamb.yaml --device cpu --no-usetex
```

```sh
wavesim -c configs/01_plate_aluminum_lamb.yaml --device cuda --no-usetex
```

The solver writes all outputs into `results_01_plate_aluminum_lamb/`. Open `full_analysis.png` to inspect the waveforms, the B-scan across all sensors, and the frequency-wavenumber dispersion spectrum. The numerical time histories live in `sensor_data.npz`, while `simulation_config.yaml` stores the resolved parameters and runtime metadata for reproducibility. Pass `--output results_my_case` to write into a separate folder for each test so new runs do not overwrite earlier results. Before trusting a new production model, refine the mesh, tighten the time step, and enlarge the absorbing boundaries to check convergence, because a stable run does not guarantee physical accuracy by itself.

## Example configurations

The `configs/` folder ships fourteen runnable examples covering guided waves, anisotropic laminates, halfspaces, viscoelastic media, fluid-solid coupling, scattering, and cracks. Pick the example closest to your application and adjust its dimensions and material values. The supplied material constants are representative starting values rather than calibrated laboratory measurements for a specific specimen.

| File | Model and intended use |
| :-- | :-- |
| [01 · Aluminum plate](configs/01_plate_aluminum_lamb.yaml) | Lamb waves in a 3 mm plate for ultrasonic inspection |
| [02 · CFRP laminate](configs/02_plate_cfrp.yaml) | Anisotropic guided waves in an eight-ply composite laminate |
| [03 · Steel halfspace](configs/03_halfspace_steel_rayleigh.yaml) | Rayleigh surface waves on a truncated elastic halfspace |
| [04 · Soil over bedrock](configs/04_plate_on_halfspace_soil_bedrock.yaml) | Seismic surface-wave propagation in layered ground |
| [05 · Tissue, bone, and marrow](configs/05_layers_bone_qus.yaml) | Viscoelastic axial-transmission ultrasound in layered tissue |
| [06 · Immersed plate](configs/06_plate_in_halfspaces_immersed_water.yaml) | Leaky guided waves in a water-loaded aluminum plate |
| [07 · Water channel](configs/07_fluid_acoustic.yaml) | Pure acoustic pressure waves with outgoing radiation boundaries |
| [08 · Coupled fluid-solid stack](configs/08_fluid_solid_acoustic.yaml) | Interface wave propagation across aluminum and water |
| [10 · Cylinder in water](configs/10_cylinder_faran_scattering.yaml) | 2D curved Q2 fluid-solid scattering mesh with radial sponge; requires Gmsh |
| [11 · 3D aluminum plate](configs/11_plate_3d_aluminum_lamb_sh.yaml) | 3D Q3 GLL plate supporting simultaneous Lamb and SH0 guided waves |
| [12 · 3D CFRP laminate](configs/12_plate_3d_cfrp_anisotropic.yaml) | 3D Bond-rotated composite laminate with 2D planar array for slowness imaging |
| [13 · 3D immersed plate](configs/13_immersed_plate_3d_water.yaml) | 3D water-loaded plate with six-face radiation and 3D absorbing sponges |
| [14 · 3D sphere in water](configs/14_sphere_3d_faran_scattering.yaml) | 3D curved Tet15-CJT Faran scattering mesh with Fibonacci array; requires Gmsh |
| [15 · 3D penny crack](configs/15_plate_3d_penny_crack.yaml) | 3D embedded delamination slit using Gmsh `Plugin(Crack)` and `LTS-RK4`; requires Gmsh |

## Create a layered model

Start a new layered study by generating an annotated template file, editing its geometry and materials, checking resource usage with `--dry-run`, and running the solver. The generated template matches the core layered structure, while [configs/template.yaml](configs/template.yaml) contains the full commented reference with alternative structures and optional solver controls.

```sh
wavesim --generate-config my_model.yaml
wavesim -c my_model.yaml --dry-run
wavesim -c my_model.yaml --device cpu --no-usetex
```

### Configuration sections

Every configuration file groups related inputs into named YAML sections so model changes stay easy to track and review. Numeric fields use SI units: meters, seconds, hertz, pascals, and kilograms per cubic meter. Frequency, sampling-rate, and dispersion plot-limit fields also accept readable unit strings such as `"2 MHz"` or `"3 rad/mm"`. Command-line flags override file settings, and unknown keys are rejected immediately so typos never fail silently.

| Section | What you specify |
| :-- | :-- |
| `solver` | Explicit or implicit scheme, compute device, duration, time-step controls, and optional MPI settings |
| `geometry` | Spatial dimension, observation length and width, and absorbing sponge dimensions |
| `structure` | Layer stack or custom regions, material constants, and parametric shapes |
| `mesh` | Explicit element counts for layered grids, or mesh source, element order, and sizes for irregular domains |
| `excitation` | Pulse waveform, center frequency, amplitude, location, spatial profile, and direction |
| `sensors` | Physical observable, material region, and receiver coordinates or array layout |
| `solid_boundaries` and `acoustic_boundaries` | Named boundary conditions on exterior faces or Gmsh groups |
| `absorbing_boundaries` | Sponge damping weights and spatial profiles to reduce artificial reflections |
| `output` | Output folder, VTK snapshot cadence, history storage, and figure options |
| `postprocess` | Layered dispersion, mode separation, and packet-characterisation settings |

### Supported physics

Layered structures support five canonical modes: `1_layer`, `N_layers`, `halfspace`, `plate_on_halfspace`, and `plate_in_halfspaces`. Regions are always listed from bottom to top, and halfspaces are modeled as finite truncated domains with absorbing sponges at their outer edges. Supported material models are isotropic elastic, anisotropic elastic, Kelvin-Voigt viscoelastic, and inviscid acoustic fluid. In 2D, anisotropic layers take six plane-strain Voigt stiffness entries; in 3D, they take full 6×6 Voigt tensors with optional `ply_angle_deg` Bond rotations about the vertical axis.

Sources can use either a broadband `ricker` pulse or a narrowband Hann-windowed `tone_burst` controlled by `n_cycles`. Solid domains accept boundary `traction` loads and, on irregular meshes, volumetric `body_force` loads. A uniform 2D body force distributes the specified resultant `traction_max` per unit out-of-plane depth over the chosen solid area, whereas a normalized Gaussian body force can truncate if placed too close to a boundary. Fluid domains accept `acoustic_pressure`, `acoustic_normal_acceleration`, and `acoustic_volume` excitations. Receivers record solid `displacement` or `velocity`, and fluid `pressure` or `particle_velocity`. In mixed fluid-solid models, set the observable and `sensors.region` explicitly whenever receivers sit on an interface. See the [configuration guide](configs/README.md) for detailed physics conventions and [configs/template.yaml](configs/template.yaml) for the complete schema.

## Irregular domains, CAD, and cracks

Irregular geometries require the optional `gmsh` extra. Set `structure.mode: custom_mesh` and choose one of three mesh sources in the `mesh` section depending on whether you want a built-in benchmark shape, an existing Gmsh file, or a CAD model.

| `mesh.source` | Input description |
| :-- | :-- |
| `parametric_defect` | Built-in 2D (`plate_with_defect`, `cylinder_in_fluid`, `irregular_cavity`) and 3D (`sphere_in_fluid`, `plate_with_defect_3d`, `irregular_cavity_3d`) builders |
| `msh` | Path in `mesh.file` to a conforming Gmsh mesh with named Physical Groups |
| `cad` | Path in `mesh.file` to a STEP, IGES, or BREP model mapped via `region_surfaces` or `region_volumes` |

Irregular 2D meshes support triangular elements `Tri3`, `Tri6`, and `Tri7`, as well as quadrilateral elements `Quad4` and `Quad9`, at polynomial degree 1 or 2. Irregular 3D meshes support tetrahedral elements `Tet4`, `Tet10`, and `Tet15`, and hexahedral elements `Hex8`, `Hex27`, `Hex64`, and `Hex125`. Hexahedral meshes in 3D accept degrees 1 through 4 and run on the curved matrix-free Gauss-Lobatto-Legendre (GLL) engine with exact VTK type 72 export. Setting `lumping: cjt` with `degree: 2` on triangles or tetrahedra adds interior bubble nodes to form curved `Tri7` or `Tet15` elements with strictly positive third-order diagonal mass lumping, exported as VTK cell type 34 (`Tri7`) and type 24 (`Tet15` 10-node curved quadratic trace). For custom meshes, `--dry-run` validates the configuration without running Gmsh, so exact degree-of-freedom counts and certified time steps are computed during mesh assembly.

<details>
<summary><b>Complete example: a plate with an internal crack</b></summary>

Save the YAML below as `cracked_plate.yaml`. It applies a top-surface traction pulse to a 2D aluminum plate containing an internal horizontal slit and records both displacement components at three receivers.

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

This compact example uses reflecting outer edges to keep runtime short. For an open scattering domain with a radial absorbing sponge, run Example 10 in 2D or Example 14 in 3D instead. Analytical Faran scattering helpers live in `wavesimfem.scattering`, but running the YAML example alone does not subtract an incident field or plot an analytical comparison. A quantitative scattered-field study requires a matching incident-field background run and mesh-convergence checks.

```sh
wavesim -c configs/10_cylinder_faran_scattering.yaml --device cpu --write-vtk
```

</details>

### Import a mesh or CAD model

Before writing a custom-mesh configuration, inspect the `.msh` or CAD file to list its Physical Groups, entity tags, bounding box, and coordinate scale.

```sh
wavesim --inspect-mesh specimen.msh
wavesim --inspect-mesh specimen.step
```

For Gmsh `.msh` files, assign named Physical Groups to every material subdomain and every loaded or constrained boundary: 2D surfaces and 1D curves for 2D models, or 3D volumes and 2D surfaces for 3D models. Match each region's Physical Group name in `structure.regions[].name`, or specify its numeric `physical_tag` explicitly. For CAD files, map entity tags in the `mesh` section using `region_surfaces` and `boundary_curves` in 2D, or `region_volumes` and `boundary_surfaces` in 3D. The snippet below shows a 2D CAD mapping using placeholder entity tags that you should replace with values from `--inspect-mesh`.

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

Map every material surface or volume exactly once without overlapping assignments, and note that `physical_tag` refers to a Gmsh Physical Group ID rather than a raw CAD entity tag. Two-dimensional CAD models must lie in the x-y plane at zero z coordinate, whereas 3D CAD models must consist of valid solid volumes. Always verify geometric units before running: `cad_units` sets the OpenCASCADE import unit, and `unit_scale` multiplies coordinates afterward, so never apply the same unit conversion twice.

Choose boundary and source groups that belong to the matching solid or fluid phase. Supported solid boundary conditions are `free`, `fixed`, `roller_x`, `roller_y`, and, in 3D, `roller_z`. Supported fluid boundary conditions are `rigid`, `pressure_release`, and `radiation`. Boundary-source centers can be inferred automatically along the selected boundary group, while interior Gaussian volume or body-force sources require explicit `source_center` coordinates. Imported cracks in `.msh` files require an unsplit embedded curve Physical Group in 2D or an unsplit embedded surface group in 3D. Setting `open_tips: auto` keeps internal crack tips closed while opening endpoints on exterior boundaries. If a mesh is already split along a crack, omit its `structure.cracks` entry so the solver does not attempt to split it twice. For cracks inside fluid regions, set `fluid_bc: pressure_release` to enforce zero pressure on both crack faces instead of the default rigid wall condition.

Place receivers with `sensors.points` or `sensors.layout` inside the target phase, and avoid sitting directly on a crack or interface unless the phase side is unambiguous. Custom meshes support `line`, `circle`, and `arc` layouts in 2D and 3D, plus `grid` and `sphere` layouts in 3D. Irregular simulations save receiver archives and optional `.vtu` wavefield snapshots, but layered B-scan, dispersion, and Lamb-mode figures do not apply and `full_analysis.png` is skipped. Analyze the saved `.npz` histories in Python or visualize the `.pvd` wavefield collection in ParaView.

## Solver and GPU options

Begin every new study with double precision and classical fourth-order Runge-Kutta (`rk4`) time integration. Switch to single precision, alternative integrators, or local time stepping only after checking accuracy against a converged reference solution.

| Option | Layered models | Irregular models |
| :-- | :-- | :-- |
| Explicit RK4 (`type: explicit`) | CPU and GPU matrix-free Q1–Q5 GLL or CSR | CPU and GPU fused sparse CSR CUDA Graphs, plus curved `Hex8`–`Hex125` matrix-free CUDA Graphs |
| Implicit Newmark and Generalized-α (`type: implicit`, `rho_inf`) | Direct solver, or adaptive CPU/GPU PCG, Schur MINRES, SPILU-GMRES, and optional AMG for degree 1 or 2 | Direct or adaptive CPU/GPU Krylov solvers with preconditioning for degree 1 or 2 |
| `engine: matrix_free` | Structured Q1–Q5 grids using exact Q1/Q2 in 2D or collocated GLL Q1–Q5 with colored CUDA Graphs | Curved hexahedra (`Hex8`, `Hex27`, `Hex64`, `Hex125`) with exact VTK 72 resampling |
| `integrator: rkl2_split` | Matrix-free and CSR on CPU and CUDA Graphs; lifts stiff damping step limits | CPU and GPU CSR, plus curved hex matrix-free CUDA Graphs |
| `integrator: central_diff` | Matrix-free Q1–Q5 on CPU and CUDA Graphs; second order when undamped | Not supported |
| `step_bound: certified` | Certified local element and interface spectral bounds capped by Gershgorin | Element, row-chunked sparse-product, and row-sum bounds |
| `subcycling: auto` or integer ≥ 2 | Two-level horizontal-slab `LTS-RK4` on CPU and CUDA Graphs | Two-level CSR `LTS-RK4` on CPU and CUDA Graphs |
| Multi-GPU MPI (`--mpi`) | 3D Cartesian `(Px, Pz)` slab/pencil decomposition for Q1–Q5 (`rk4` and `rkl2_split`, CUDA-aware MPI, `.pvtr` output) | Single-node only |
| CUDA Graphs and batched sweeps | Matrix-free CUDA Graphs, plus concurrent 2D Q1/Q2 batched sweeps | Fused sparse and curved hex CUDA Graphs for single runs |

Setting `engine: auto` chooses the appropriate fast path for the active mesh and device. Passing `--device cuda` requires a working NVIDIA GPU and fails clearly if none is found, whereas `--device auto` falls back to CPU. Implicit Krylov solvers selected through `--implicit-solver` run on either CPU with SciPy or GPU with CuPy. The commands below illustrate common GPU, multi-GPU, stiff-damping, and implicit workflows.

```sh
# 3D structured GPU run with Q3 collocated GLL spectral elements
wavesim -c configs/11_plate_3d_aluminum_lamb_sh.yaml --device cuda

# 3D curved Tet15-CJT Faran sphere scattering in water (requires gmsh)
wavesim -c configs/14_sphere_3d_faran_scattering.yaml --device cuda

# 3D multi-GPU MPI run with 2x2 Cartesian pencil decomposition (requires mpi4py)
mpiexec -n 4 wavesim -c configs/13_immersed_plate_3d_water.yaml --mpi --mpi-grid 2x2 --device cuda

# 3D adaptive implicit solve with automatic Krylov solver selection
wavesim -c configs/11_plate_3d_aluminum_lamb_sh.yaml --solver implicit --degree 2 --implicit-solver auto --device cuda

# 2D layered GPU run with Q4 GLL spectral elements
wavesim -c configs/01_plate_aluminum_lamb.yaml --device cuda --degree 4 --step-bound certified

# Coupled fluid-solid GPU run in single precision with local time stepping
wavesim -c configs/08_fluid_solid_acoustic.yaml --device cuda --precision single --step-bound certified --subcycling auto

# Stiff viscoelastic damping with Proposition 2 RKL2-split time integration
wavesim -c configs/05_layers_bone_qus.yaml --device cuda --integrator rkl2_split --step-bound certified

# Matrix-free central-difference leapfrog
wavesim -c configs/01_plate_aluminum_lamb.yaml --device cuda --integrator central_diff

# Implicit Generalized-alpha run with high-frequency numerical damping
wavesim -c configs/01_plate_aluminum_lamb.yaml --solver implicit --rho-inf 0.8 --device cpu
```

The default explicit stability limit uses a row-sum Gershgorin bound. Switching to `--step-bound certified` usually allows larger provably stable time steps by taking the minimum of local element spectral bounds, an exact interface coupling bound, and Gershgorin without iterative Lanczos loops. The legacy flag `--step-bound lanczos` remains accepted as an alias. Keep in mind that `--max-frequency` sets the analysis and sampling band rather than refining the mesh, and a stable time step still requires convergence testing. The `central_diff` integrator evaluates forces only once per step, but its lagged velocity damping can drop temporal accuracy to first order when sponges, viscoelastic losses, or radiation boundaries are active. Use `rk4` and compare refined time steps whenever phase or attenuation accuracy is critical.

## Reading and visualizing results

### Receiver and source metadata

Each saved `sensor_data.npz` archive records the physical observable, its units, and the material region assigned to each sensor. On irregular meshes, the `sensor_regions` array stores the region name per receiver, while the scalar `sensor_region` reads `multiple` when an array spans more than one material. Set `sensors.region` explicitly whenever receivers lie on a material interface and the choice of side matters. A region in YAML may also differ in name from its Gmsh Physical Group if you provide its unique numeric `physical_tag`.

For `acoustic_volume` sources, the pressure equation right-hand side carries units of inverse seconds squared. On an irregular 2D mesh with a Gaussian spatial profile, the source field uses `sigma = excitation_width / 3` and follows:

```text
q(x, y, t) = A * s(t) * exp(-r^2 / (2 * sigma^2)) / (2 * pi * sigma^2)
```

In this expression, `source_amplitude` supplies the integrated strength `A`, whereas uniform and layered volume profiles supply amplitudes directly in inverse seconds squared. Every archive stores both `source_units` for the governing equation and `source_amplitude_units` for the user input so postprocessing scripts can verify scaling unambiguously.

### Files in the output directory

Every run places its primary data archive, resolved settings, and optional plots or snapshots in the chosen output directory.

| File | Contents |
| :-- | :-- |
| `sensor_data.npz` | Receiver time histories, sample times, coordinates, units, and archive metadata |
| `simulation_config.yaml` | Resolved parameters and runtime metadata for reproducing the run |
| `full_analysis.png` and `.pdf` | Layered waveform, B-scan, and dispersion summary when postprocessing is enabled |
| `wave_physics/`, `lamb_modes/`, `characterisation/` | Optional structure-specific reports for eligible layered runs |
| `solid_wavefield.pvd` and `fluid_pressure.pvd` | ParaView time-series collections when VTK export is enabled |
| `vtk_snapshots/*.vtr`, `*.pvtr`, or `*.vtu` | Structured, parallel MPI, or unstructured wavefield snapshot frames |
| `mesh.msh` | Saved Gmsh mesh when `mesh.save_mesh: true` |

All recorded receiver arrays have two dimensions: rows index recorded time samples and columns index sensors. Because receiver recording can skip intermediate solver steps, always read the saved `times` vector instead of multiplying step indices by `dt`. Solid displacement runs store `sensor_data_x`, `sensor_data_y`, and, in 3D, `sensor_data_z`. Solid velocity and fluid particle-velocity runs store `sensor_data_vx`, `sensor_data_vy`, and, in 3D, `sensor_data_vz`. Fluid pressure runs store `sensor_data_pressure`. Three-dimensional archives record `dimension = 3` and store `sensor_coords` as a three-column coordinate matrix with one row per sensor.

```python
import numpy as np

with np.load("results_01_plate_aluminum_lamb/sensor_data.npz", allow_pickle=False) as data:
    times = data["times"]
    coordinates = data["sensor_coords"]  # (n_sensors, dim), in meters
    key = (
        "sensor_data_pressure"
        if "sensor_data_pressure" in data
        else "sensor_data_vy"
        if "sensor_data_vy" in data
        else "sensor_data_y"
    )
    waveforms = data[key]

print(times.shape, coordinates.shape, waveforms.shape)
```

### ParaView animation

To inspect full wavefields in [ParaView](https://www.paraview.org/), enable `output.write_vtk: true` in YAML or pass `--write-vtk` on the command line. After the run finishes, open `solid_wavefield.pvd` or `fluid_pressure.pvd` in ParaView, click **Apply**, select the displacement, velocity, or pressure field, and press **Play**. You can export a video from **File → Save Animation**. Adjust `output.target_snapshots` to control how many frames are written, and in 3D layered runs select `output.vtk_mode` (`slices`, `surface`, or `volume`) to keep snapshot disk usage manageable.

### Replot a layered run without solving again

You can regenerate dispersion plots with new frequency or wavenumber limits directly from an existing `.npz` archive without re-running the finite element solver.

```sh
wavesim --postprocess results_01_plate_aluminum_lamb/sensor_data.npz --f-max "2 MHz" --k-max "3 rad/mm" --no-usetex
```

### Python API

WaveSimFEM exposes a lazy top-level Python API so you can run simulations, sweep parameters, and generate plots directly from scripts or notebooks. The `run_simulation` entry point handles both layered and custom-mesh configurations, and `ws.run_batched_sweep` executes compatible 2D structured configurations concurrently on a single GPU. For distributed 3D runs from Python, `ws.solve_matrix_free_mpi_3d` accepts an `mpi4py` communicator directly.

```python
import wavesimfem as ws

cfg = ws.parse_and_resolve_config("configs/01_plate_aluminum_lamb.yaml")
archive_path, output_dir = ws.run_simulation(cfg=cfg)

ws.plot_full_analysis(archive_path, output_dir=output_dir, usetex=False)
```

### Differentiable waveform inversion with PyTorch

When the optional `torch` extra is installed with `pip install "wavesimfem[torch]"`, `ws.DifferentiableWaveSolver` computes exact checkpointed discrete-RK4 gradients through the forward solver. You can differentiate with respect to scalar, isotropic, or full 21-component Voigt solid stiffness, solid density, Kelvin-Voigt damping, fluid bulk modulus, fluid density, and source waveforms. CUDA runs exchange tensors with PyTorch via zero-copy DLPack, and every trial step checks Proposition 1 stability automatically. For structured 3D Q3–Q5 models, `backend="auto"` engages the zero-CSR matrix-free 3D GLL adjoint automatically, and `backend="matrix_free"` also works across Q1–Q5.

```python
import torch
import wavesimfem as ws

cfg = ws.parse_and_resolve_config("configs/02_plate_cfrp.yaml")
model = ws.build_problem(cfg)
solver = ws.DifferentiableWaveSolver(model, device="auto", precision="double")

scale = torch.ones(solver.n_solid_regions, dtype=torch.float64, requires_grad=True)
pred = solver(stiffness_scale=scale)
pred.pow(2).mean().backward()
```

## Feature maturity and platform support

WaveSimFEM targets Python 3.11+ across **Linux**, **Windows**, and **macOS** on CPU, and **Linux** and **Windows** with NVIDIA CUDA 12.x GPUs (`wavesimfem[cuda]`). On macOS, execution is CPU-only because Apple Metal and AMD GPUs are not supported. Multi-GPU / CUDA-aware MPI execution targets Linux HPC clusters with `mpi4py` and is validated on target hardware with `tools/hpc_validate.py` (see [`tools/hpc/README.md`](tools/hpc/README.md)). Run `wavesim --version --verbose` at any time to display the table below together with the optional backends detected in your environment.

| Capability | Maturity |
| :-- | :-- |
| 2D/3D structured layered explicit (`Q1`–`Q5` matrix-free & CSR, CPU/CUDA) | **Stable** |
| 2D/3D unstructured irregular/CAD (Gmsh, CSR & curved-hex `Q1`–`Q4` matrix-free) | **Stable** |
| Implicit Newmark / Generalized-α (SuperLU, PCG/MINRES, SPILU, optional AMG) | **Stable** |
| Differentiable inverse / adjoint wave solvers (2D CSR & 3D matrix-free) | **Stable** |
| `LTS-RK4` subcycling & Strang `RKL2`-split damped explicit | **Stable** |
| Multi-GPU 3D domain-decomposed MPI (`--mpi` / CUDA-aware MPI) | **Experimental (HPC)** |

### Verified quality and performance highlights

Metrics below are generated directly from the committed offline full-suite report ([`reports/full_suite/windows-desktop-dru3dd7.json`](reports/full_suite/windows-desktop-dru3dd7.json), Windows 10 x86_64, Python 3.11.15, NVIDIA GeForce RTX 3060 Ti 8 GB, via `python tools/gen_release_metrics.py`) and the 3D CUDA roofline study ([`reports/baseline/roofline_3d.md`](reports/baseline/roofline_3d.md)):

- **Automated verification & coverage:** **3,308 / 3,312 tests passed** (4 expected platform/TeX skips, 0 failures, 0 xfails), **93.39% line coverage** (`32,101 / 34,374`) and **84.94% branch coverage** (`10,652 / 12,540`) across all 132 `src/wavesimfem/` modules, with **0 `mypy` errors** (`py.typed` PEP 561 package), 55 bit-identical CPU FP64 golden regression archives, and runnable documentation/notebook verification.
- **Benchmark suite vs unmodified `v1.5.0` ([`benchmarks/baseline.json`](benchmarks/baseline.json)):** **34 / 34 benchmarks passed** (0 regressions, max delta `+4.90% <= 5.0%`), including **13.1× faster** 3D `Q4` CPU FP64 (`16.527 -> 1.264 ms/step`, `-92.35%`), **4.3× faster** 3D `Q2` CPU FP64 (`7.269 -> 1.689 ms/step`, `-76.77%`), **3.8× faster** curved 3D hex coloring (`0.0210 -> 0.0055 s`, `-73.64%`), **24.92% faster** 3D `Q3` CPU adjoint (`20.955 -> 15.733 ms/step`), and **19.12% faster** 2×2 MPI 3D GPU `Q3` (`73.562 -> 59.497 ms/step`).
- **3D `Q1`–`Q5` CUDA roofline ([`reports/baseline/roofline_3d.md`](reports/baseline/roofline_3d.md)):** **0 B local register spills** across all 20 solid and fluid FP64/FP32 kernels, sustaining **51.7%–65.9%** of RTX 3060 Ti FP64 compute roof on Solid `Q1`–`Q5` (`130.9–166.7 GFLOP/s`) and **98%–100%** occupancy on FP32 (`366.6–1,156.4 GFLOP/s`).

## Troubleshooting

Use the table below to diagnose the most frequent setup, meshing, and plotting issues. If a problem persists, open a [GitHub Discussion](https://github.com/ductho-le/WaveSimFEM/discussions) or [issue](https://github.com/ductho-le/WaveSimFEM/issues) and include your operating system, WaveSimFEM version, minimal configuration file, exact command, and full error message.

| Symptom | Recommended fix |
| :-- | :-- |
| `wavesim` command not found | Activate the environment where you installed the package, or run `python -m wavesimfem`. Confirm the active interpreter with `python -c "import sys; print(sys.executable)"`. |
| Example config file not found | Run from the cloned repository root, download the YAML file from `configs/`, or generate a starter file with `wavesim --generate-config`. |
| Gmsh fails to import on Linux | Install the OpenGL GLU library for your distribution, such as `libglu1-mesa` on Ubuntu or Debian. |
| CUDA unavailable or DLL error | Check `nvidia-smi`, install `wavesimfem[cuda]` in the active environment, and remove conflicting CuPy packages. Run with `--device cpu` to isolate GPU issues. |
| Unknown Physical Group or empty boundary | Run `wavesim --inspect-mesh` on the file and check group names, dimensions, CAD entity mappings, and material region selections. |
| No dispersion plots after a custom-mesh run | This is expected because layered 1D dispersion postprocessing does not apply to irregular domains. Inspect `sensor_data.npz` in Python or open `.pvd` snapshots in ParaView. |
| LaTeX or font rendering errors | Pass `--no-usetex` or set `output.usetex: false` so Matplotlib uses its built-in fonts without external TeX binaries. |
| Unexpected reflections or inaccurate arrivals | Check source placement and orientation, boundary conditions, sponge dimensions, and mesh and time-step convergence. |

## Documentation and support

Additional technical references and validation kits live inside the repository:

- **User guides & configuration:** [configuration guide](configs/README.md), [machine-generated configuration reference](docs/config_reference.md), [annotated YAML template](configs/template.yaml), and the [interactive quickstart notebook](notebooks/quickstart.ipynb).
- **Physics, guarantees & API contract:** [mathematical and sign conventions](docs/conventions.md), [test-backed numerical guarantees](docs/numerical_guarantees.md), and the [frozen public API surface](docs/api_surface.txt).
- **Performance & HPC validation:** [3D `Q1`–`Q5` CUDA roofline report](reports/baseline/roofline_3d.md) and the [multi-GPU / MPI HPC validation kit](tools/hpc/README.md).
- **Releases & community:** [Changelog](CHANGELOG.md), [contributing guide](.github/CONTRIBUTING.md), [security policy](.github/SECURITY.md), [GitHub Discussions](https://github.com/ductho-le/WaveSimFEM/discussions), and the [issue tracker](https://github.com/ductho-le/WaveSimFEM/issues).

## Citation and license

If WaveSimFEM helps your research, please cite the software record below and report the exact version you used. Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff). WaveSimFEM is distributed under the [MIT License](LICENSE).

```bibtex
@software{le2026wavesimfem,
  author    = {Le, Ductho},
  title     = {{WaveSimFEM}: A {GPU}-accelerated finite element framework for coupled acoustic--elastic wave propagation and scattering},
  version   = {1.5.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24423592},
  url       = {https://doi.org/10.5281/zenodo.24423592}
}
```

---

<div align="center">

**[Ductho Le](mailto:ductho.le@outlook.com)** · School of Biomedical Engineering, International University – VNU HCMC

[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--3073--1416-a6ce39?style=plastic&logo=orcid&logoColor=white)](https://orcid.org/0000-0002-3073-1416)
[![Google Scholar](https://img.shields.io/badge/Google_Scholar-4285F4?style=plastic&logo=google-scholar&logoColor=white)](https://scholar.google.ca/citations?user=OlwMr9AAAAAJ)
[![ResearchGate](https://img.shields.io/badge/ResearchGate-00CCBB?style=plastic&logo=researchgate&logoColor=white)](https://www.researchgate.net/profile/Ductho-Le)

</div>
