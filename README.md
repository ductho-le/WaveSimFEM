<div align="center">

<img alt="WaveSimFEM" src="https://raw.githubusercontent.com/ductho-le/WaveSimFEM/main/assets/logo-banner.svg" width="580">

### A differentiable, GPU-accelerated finite and spectral element framework for coupled acoustic, viscoelastic, and poroelastic wave modeling

**General 2D/3D geometries & defects · Multi-physics wave coupling · Spectral & unstructured FEM · PyTorch adjoints · Matrix-free CUDA**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg?style=plastic&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![NumPy / SciPy](https://img.shields.io/badge/CPU-NumPy%20%2F%20SciPy-013243.svg?style=plastic&logo=numpy&logoColor=white)](https://scipy.org/)
[![CUDA / CuPy](https://img.shields.io/badge/CUDA-CuPy-76B900.svg?style=plastic&logo=nvidia&logoColor=white)](https://cupy.dev/)
<br>
[![CI](https://img.shields.io/github/actions/workflow/status/ductho-le/WaveSimFEM/tests.yml?branch=main&style=plastic&logo=githubactions&logoColor=white&label=CI)](https://github.com/ductho-le/WaveSimFEM/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=plastic)](https://github.com/ductho-le/WaveSimFEM/blob/main/LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24423592-008080.svg?style=plastic)](https://doi.org/10.5281/zenodo.24423592)

[Install](#installation) · [First simulation](#your-first-simulation) · [Examples](#example-configurations) · [General geometries](#general-geometries-cad-and-defects) · [Results](#reading-and-visualizing-results) · [Platform support](#platform-support-and-feature-status) · [Troubleshooting](#troubleshooting)

</div>

## What is WaveSimFEM?

WaveSimFEM simulates linear acoustic, elastic, viscoelastic, and Biot poroelastic waves across general 2D and 3D domains using finite and spectral elements. Models combine arbitrary numbers of coupled solid, fluid, porous, or functionally graded subdomains in any conforming geometry. Representative cases include layered plates, anisotropic composites, porous bone or foams, curved scatterers, imported computer-aided design (CAD) parts, and structural defects such as voids, inclusions, cavities, or cracks. You specify the geometry, materials, excitation, and receivers in YAML, then launch the solver with `wavesim`. No custom finite element code is needed. Typical applications span non-destructive testing, guided-wave inspection, geophysics, biomedical ultrasound, and multi-physics scattering.

Every run saves receiver time histories and the exact resolved configuration in one output folder. Layered runs can generate B-scans, dispersion maps, Biot arrival-speed overlays, and mode reports automatically. ParaView export writes full-field snapshots over time in both layered and irregular domains. The core package installs with `pip` and needs only NumPy, SciPy, Matplotlib, and PyYAML. Optional extras add NVIDIA GPU acceleration with CuPy, unstructured meshing with Gmsh, differentiable inversion with PyTorch, algebraic multigrid preconditioning with PyAMG, and multi-GPU execution with `mpi4py`.

```text
Geometry + materials + source + sensors (YAML)
                       ↓
                wavesim -c model.yaml
                       ↓
           Receiver data + settings + optional plots/VTK
```

### Choose the right workflow

Two workflows handle the full range of geometries supported by the framework. Pick the layered workflow for planar multi-material stacks, plates, halfspaces, and fluid-loaded waveguides. It pairs fast structured spectral element grids with built-in dispersion and mode analysis. Pick the general unstructured workflow for arbitrary 2D or 3D shapes, multi-region assemblies, imported CAD parts, or local defects such as voids, inclusions, cavities, delaminations, and cracks.

| Your model | How to define it | Main outputs |
| :-- | :-- | :-- |
| Planar plate, multi-layer stack, halfspace, or fluid-loaded waveguide | Set `geometry.dimension` (`2` or `3`), then list regions, thicknesses, and material models | Waveforms, B-scans, dispersion, SH and slowness reports, and `.vtr` or `.pvtr` snapshots |
| Arbitrary geometry, heterogeneous assembly, defect, or imported mesh | Choose a built-in parametric shape, any Gmsh `.msh` file, or a STEP, IGES, or BREP CAD model | Waveforms, receiver coordinates, and `.vtu` wavefield snapshots |

Solids use plane strain in 2D and full linear elasticity in 3D. Supported constitutive models cover isotropic elasticity, full anisotropy, Kelvin-Voigt viscoelasticity, and Biot-JKD/JCA poroelasticity. Three-dimensional anisotropic solids accept full 6×6 Voigt stiffness tensors and optional Bond ply rotations about the vertical axis. Poroelastic media couple skeletal displacement, pore fluid pressure, and element-local Darcy velocity, with passive diffusive poles modeling Johnson-Koplik-Dashen (JKD) viscous tortuosity and Johnson-Champoux-Allard (JCA) thermal relaxation. Fluids solve inviscid scalar-pressure acoustics without artificial shear. Solid-fluid interfaces transmit normal traction and normal motion while allowing free tangential slip, and poroelastic interfaces enforce open, sealed, or imperfect Deresiewicz-Skalak pore drainage. WaveSimFEM models linear wave propagation only and excludes nonlinear fracture mechanics and transducer electronics.

## Installation

WaveSimFEM requires Python 3.11 or newer and runs on Linux, macOS, and Windows. Install it with `pip` inside your active Python environment using the option that fits your hardware. Core CPU installations have no compiled system dependencies beyond standard scientific Python wheels.

| Target setup | Command |
| :-- | :-- |
| CPU only, layered models | `python -m pip install wavesimfem` |
| NVIDIA GPU, layered models | `python -m pip install "wavesimfem[cuda]"` |
| CPU only, with CAD and irregular domains | `python -m pip install "wavesimfem[gmsh]"` |
| NVIDIA GPU, with CAD and irregular domains | `python -m pip install "wavesimfem[cuda,gmsh]"` |
| Differentiable inversion with PyTorch | `python -m pip install "wavesimfem[cuda,gmsh,torch]"` |
| Implicit algebraic multigrid with PyAMG | `python -m pip install "wavesimfem[amg]"` |
| Multi-GPU and multi-rank MPI with `mpi4py` | `python -m pip install "wavesimfem[cuda,mpi]"` |

On NVIDIA systems, install a GPU driver supporting CUDA 12.x and confirm it with `nvidia-smi`. The `cuda` extra installs `cupy-cuda12x[ctk]`, so a separate system CUDA Toolkit is rarely needed. On macOS and machines without an NVIDIA GPU, install the CPU package because Apple Metal and AMD GPUs are not supported. On Linux systems using the `gmsh` extra, install the OpenGL GLU runtime library if Gmsh reports a missing `libGLU.so.1` file. On Ubuntu or Debian, `sudo apt-get install libglu1-mesa` supplies that library.

<details>
<summary><b>Optional: create an isolated Python environment</b></summary>

Create a virtual environment before installing so project dependencies stay separate from system packages. Activate it with `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\Activate.ps1` in Windows PowerShell, then run one installation command from the table above. Conda setups can create a matching environment with `conda create -n wavesim python=3.11 pip -y` and `conda activate wavesim`.

```sh
python -m venv .venv
```

</details>

### Check the installation

Verify that the command-line entry point works before running a simulation. If your shell cannot locate `wavesim`, activate the target Python environment or call `python -m wavesimfem` directly instead. Both commands accept identical flags. Pass `--version --verbose` to inspect the full feature maturity matrix and detected optional packages without importing heavy solver backends.

```sh
wavesim --version
wavesim --version --verbose
wavesim --help
```

### Download the examples

Installing the wheel from PyPI does not copy the example YAML files into your working folder. Clone the repository with Git or download the ZIP archive from GitHub to run the bundled benchmarks. You can also download single files from the example table or write a starter file directly with `wavesim --generate-config my_model.yaml`.

```sh
git clone https://github.com/ductho-le/WaveSimFEM.git
cd WaveSimFEM
```

<details>
<summary><b>Optional: install directly from the source repository</b></summary>

After cloning the repository, run `pip` from the repository root to install the local source tree. Use `python -m pip install .` for CPU layered runs, or add `[gmsh]` for irregular meshing. Combine extras with `python -m pip install ".[cuda,gmsh]"` on NVIDIA GPU machines.

```sh
# CPU with CAD and irregular meshing
python -m pip install ".[gmsh]"

# NVIDIA GPU with CAD and irregular meshing
python -m pip install ".[cuda,gmsh]"
```

</details>

## Your first simulation

Open a terminal inside the `WaveSimFEM` repository folder to run the first benchmark. Example 01 drives a 1 MHz surface pulse on a 3 mm aluminum plate and records guided Lamb waves across an array of receivers. Preview the mesh spacing, estimated degree-of-freedom count, and memory usage with `--dry-run` first.

```sh
wavesim -c configs/01_plate_aluminum_lamb.yaml --device cpu --dry-run
```

Once the preflight numbers fit your machine, launch the simulation on CPU. Switch `--device cpu` to `--device cuda` to run on an NVIDIA GPU. Passing `--no-usetex` renders figures with Matplotlib's built-in serif fonts, so no external LaTeX installation is required.

```sh
wavesim -c configs/01_plate_aluminum_lamb.yaml --device cpu --no-usetex
```

```sh
wavesim -c configs/01_plate_aluminum_lamb.yaml --device cuda --no-usetex
```

All outputs land in `results_01_plate_aluminum_lamb/`. Open `full_analysis.png` to inspect the waveforms, the B-scan across all sensors, and the frequency-wavenumber dispersion map. Numerical time histories are stored in `sensor_data.npz`, while `simulation_config.yaml` records the resolved parameters and runtime metadata for exact reproduction. Pass `--output results_my_case` to isolate separate runs and avoid overwriting earlier archives. Before trusting any new production model, refine the mesh, halve the time step, and widen the absorbing boundaries to check convergence. Numerical stability alone never proves physical accuracy.

## Example configurations

The `configs/` folder ships fifteen representative examples spanning isotropic and anisotropic solids, viscoelastic media, Biot poroelastic bone, acoustic fluids, coupled stacks, curved scatterers, and embedded defects. These files are starting templates rather than limits on supported materials, geometries, or defect shapes. Pick the case closest to your problem and modify its regions, geometry, or material constants, noting that supplied constants are representative starting values rather than calibrated laboratory measurements.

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
| [09 · Poroelastic cancellous bone plate](configs/09_plate_poroelastic_bone.yaml) | 2D Biot-JKD poroelastic guided fast P1, slow P2, and shear modes with open pores |
| [10 · Cylinder in water](configs/10_cylinder_faran_scattering.yaml) | 2D curved Q2 fluid-solid scattering mesh with radial sponge; requires Gmsh |
| [11 · 3D aluminum plate](configs/11_plate_3d_aluminum_lamb_sh.yaml) | 3D Q3 GLL plate supporting simultaneous Lamb and SH0 guided waves |
| [12 · 3D CFRP laminate](configs/12_plate_3d_cfrp_anisotropic.yaml) | 3D Bond-rotated composite laminate with 2D planar array for slowness imaging |
| [13 · 3D immersed plate](configs/13_immersed_plate_3d_water.yaml) | 3D water-loaded plate with six-face radiation and 3D absorbing sponges |
| [14 · 3D sphere in water](configs/14_sphere_3d_faran_scattering.yaml) | 3D curved Tet15-CJT Faran scattering mesh with Fibonacci array; requires Gmsh |
| [15 · 3D penny crack](configs/15_plate_3d_penny_crack.yaml) | 3D embedded delamination slit using Gmsh `Plugin(Crack)` and `LTS-RK4`; requires Gmsh |

## Create a layered model

Start a new layered study by generating a starter template file and editing its geometry and materials. Check resource estimates with `--dry-run` before running the solver. The generated file matches the core layered structure, while [configs/template.yaml](configs/template.yaml) documents every alternative structure mode and optional solver control.

```sh
wavesim --generate-config my_model.yaml
wavesim -c my_model.yaml --dry-run
wavesim -c my_model.yaml --device cpu --no-usetex
```

### Configuration sections

Every configuration file groups inputs into named YAML sections so model changes stay transparent. All numeric values use SI units: meters, seconds, hertz, pascals, and kilograms per cubic meter. Frequency, sampling-rate, and plot-limit fields also accept readable unit strings such as `"2 MHz"` or `"3 rad/mm"`. Command-line flags override file values. Unknown keys fail immediately so typos never go unnoticed.

| Section | What you specify |
| :-- | :-- |
| `solver` | Explicit or implicit scheme, compute device, duration, time-step controls, and optional MPI settings |
| `geometry` | Spatial dimension, observation length and width, and absorbing sponge dimensions |
| `structure` | Layer stack or custom regions, material constants, and parametric shapes |
| `mesh` | Explicit element counts for layered grids, or mesh source, element order, and sizes for irregular domains |
| `excitation` | Pulse waveform, center frequency, amplitude, location, spatial profile, and direction |
| `sensors` | Physical observable, material region, and receiver coordinates or array layout |
| `solid_boundaries`, `acoustic_boundaries`, `pore_boundaries`, and `pore_interfaces` | Named exterior boundary conditions and Deresiewicz-Skalak pore interface transmission |
| `absorbing_boundaries` | Sponge damping weights and spatial profiles to reduce artificial reflections |
| `output` | Output folder, VTK snapshot cadence, history storage, and figure options |
| `postprocess` | Layered dispersion, mode separation, and packet-characterisation settings |

### Supported physics

Layered structures support five canonical modes: `1_layer`, `N_layers`, `halfspace`, `plate_on_halfspace`, and `plate_in_halfspaces`. Regions run from bottom to top, and halfspaces are finite truncated domains backed by absorbing sponges. Five material models are available: isotropic elastic, anisotropic elastic, Kelvin-Voigt viscoelastic, Biot-JKD/JCA poroelastic (`poroelastic`), and inviscid acoustic fluid. Anisotropic layers take six plane-strain Voigt entries in 2D or full 6×6 Voigt tensors with optional `ply_angle_deg` Bond rotations in 3D. Poroelastic regions accept isotropic, anisotropic, or functionally graded properties. Exterior pore faces take `sealed`, `open`, `radiation`, or 3D `periodic` conditions through `pore_boundaries`. Internal boundaries set `open`, `sealed`, or `imperfect` drainage with conductance `kappa_s` through `pore_interfaces`.

Excitations use either a broadband `ricker` pulse or a Hann-windowed `tone_burst` controlled by `n_cycles`. Solid regions accept boundary `traction` loads and, on irregular meshes, volumetric `body_force` loads. A uniform 2D body force spreads the resultant `traction_max` per unit out-of-plane depth over the chosen solid area, whereas a normalized Gaussian body force truncates if placed too close to a boundary. Fluid regions accept `acoustic_pressure`, `acoustic_normal_acceleration`, and `acoustic_volume` sources. Poroelastic regions add `pore_pressure`, `pore_flux`, and `pore_volume` drives. Receivers record `displacement` or `velocity` in solids, `pressure` or `particle_velocity` in fluids, and `displacement`, `velocity`, `pressure`, or `darcy_velocity` in poroelastic domains. Whenever sensors sit on a mixed interface, set both `sensors.observable` and `sensors.region` explicitly. See the [configuration guide](configs/README.md) for physical conventions and [configs/template.yaml](configs/template.yaml) for the complete schema.

## General geometries, CAD, and defects

General 2D and 3D domains outside planar stacks require the optional `gmsh` extra. Set `structure.mode: custom_mesh` and pick one of three mesh sources under `mesh`. Any conforming geometry, multi-material assembly, or structural defect such as a void, inclusion, cavity, notch, delamination, or crack can be meshed with elastic, viscoelastic, acoustic, or Biot poroelastic subdomains.

| `mesh.source` | Input description |
| :-- | :-- |
| `parametric_defect` | Representative built-in 2D (`plate_with_defect`, `cylinder_in_fluid`, `irregular_cavity`) and 3D (`sphere_in_fluid`, `plate_with_defect_3d`, `irregular_cavity_3d`) generators |
| `msh` | Path in `mesh.file` to any conforming Gmsh mesh with named Physical Groups |
| `cad` | Path in `mesh.file` to any STEP, IGES, or BREP CAD model mapped via `region_surfaces` or `region_volumes` |

Irregular 2D meshes support linear and quadratic triangles `Tri3`, `Tri6`, and `Tri7`, plus quadrilaterals `Quad4` and `Quad9`. Irregular 3D meshes support tetrahedral elements `Tet4`, `Tet10`, and `Tet15`. Hexahedral 3D elements cover `Hex8`, `Hex27`, `Hex64`, and `Hex125`. Curved 3D hexahedra up to degree 4 run on the matrix-free Gauss-Lobatto-Legendre (GLL) engine and export as VTK cell type 72. Setting `lumping: cjt` at degree 2 adds interior bubble nodes to form curved `Tri7` or `Tet15` elements with strictly positive diagonal mass matrices. Bubble-enriched meshes export as VTK cell type 34 in 2D and curved VTK cell type 24 in 3D. For custom meshes, `--dry-run` checks YAML validity without launching Gmsh, and exact degree-of-freedom counts are computed during assembly.

<details>
<summary><b>Representative custom-mesh example: a plate with an internal slit</b></summary>

Save the YAML below as `cracked_plate.yaml` to see one concrete custom-mesh workflow. This example models a 2D aluminum plate containing an internal horizontal slit driven by a top-surface traction pulse, and the same schema extends directly to voids, inclusions, multi-material CAD parts, or 3D defects. Both displacement components are recorded at three interior receivers.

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

This compact setup uses reflecting outer edges to keep runtime short. For an open scattering domain with a radial absorbing sponge, run Example 10 in 2D or Example 14 in 3D. Analytical Faran scattering helpers live in `wavesimfem.scattering`, though running the YAML example alone does not subtract an incident field. Quantitative scattered-field comparisons require a matching background incident run and mesh-convergence checks.

```sh
wavesim -c configs/10_cylinder_faran_scattering.yaml --device cpu --write-vtk
```

</details>

### Import a mesh or CAD model

Before writing a custom-mesh configuration, inspect the `.msh` or CAD file. Running `--inspect-mesh` lists every Physical Group, geometric entity tag, bounding box, and coordinate scale. This check prevents unit mismatches and missing boundary assignments before meshing begins.

```sh
wavesim --inspect-mesh specimen.msh
wavesim --inspect-mesh specimen.step
```

For Gmsh `.msh` files, assign named Physical Groups to every material subdomain and every loaded or constrained boundary. Two-dimensional models use surface groups for materials and curve groups for boundaries. Three-dimensional models use volume and surface groups instead. Match each region's Physical Group name in `structure.regions[].name`, or pass its numeric `physical_tag` directly. For CAD files, map entity tags under `mesh` using `region_surfaces` and `boundary_curves` in 2D, or `region_volumes` and `boundary_surfaces` in 3D. The YAML fragment below illustrates a 2D CAD mapping whose placeholder tags you replace with the exact entity numbers printed by `--inspect-mesh`.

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

Map every material surface or volume once without overlap. Remember that `physical_tag` refers to a Gmsh Physical Group ID rather than a raw CAD entity tag. Two-dimensional CAD parts must lie in the x-y plane at zero z coordinate, whereas 3D CAD parts must form valid solid volumes. Check geometric units carefully before running: `cad_units` sets the OpenCASCADE import unit, and `unit_scale` multiplies coordinates afterward, so never apply the same conversion twice.

Choose boundary and source groups that match the active solid, fluid, or poroelastic phase. Solid faces accept `free`, `fixed`, `roller_x`, `roller_y`, and 3D `roller_z`. Fluid faces accept `rigid`, `pressure_release`, and `radiation`, while poroelastic pore faces accept `sealed`, `open`, and `radiation`. Boundary-source centers can be inferred along the chosen boundary group, whereas interior Gaussian volume or body-force sources require explicit `source_center` coordinates. Imported cracks in `.msh` files require an unsplit embedded curve group in 2D or an unsplit embedded surface group in 3D. Setting `open_tips: auto` keeps internal tips closed while opening endpoints that reach exterior boundaries. Omit `structure.cracks` if a mesh is already split along the crack so the solver does not split it twice. For cracks inside fluid regions, set `fluid_bc: pressure_release` to enforce zero pressure on both faces instead of the default rigid wall condition.

Place receivers inside the target phase with `sensors.points` or `sensors.layout`, and avoid sitting on a crack or interface unless the chosen side is explicit. Custom meshes support `line`, `circle`, and `arc` layouts in 2D and 3D, plus `grid` and `sphere` layouts in 3D. Irregular runs save receiver archives and optional `.vtu` wavefield snapshots, so layered 1D dispersion and Lamb-mode plots are skipped. Inspect the saved `.npz` histories in Python or open the `.pvd` collection in ParaView.

## Solver and GPU options

Begin every new study in double precision with the default explicit scheme: `rk4` for elastic and acoustic models, or the automatic coupled damped leapfrog-Crank-Nicolson integrator (leave `solver.integrator` unset or `rk4`; recorded as `poro_leapfrog_cn` in runtime metadata) for Biot poroelastic models. Switch to single precision, alternative integrators, or local time stepping only after confirming accuracy against a converged reference. Preflight estimates and runtime diagnostics report the resolved engine, precision, and stability limits for every run.

| Option | Layered models | Irregular models |
| :-- | :-- | :-- |
| Explicit elastic / acoustic (`type: explicit`, `rk4`) | CPU and GPU matrix-free Q1–Q5 GLL or CSR | CPU and GPU fused sparse CSR CUDA Graphs, plus curved `Hex8`–`Hex125` matrix-free CUDA Graphs |
| Explicit poroelastic (`type: explicit`, automatic leapfrog-CN) | CPU and GPU matrix-free Q1–Q5 GLL or CSR with passive JKD/JCA poles and single/double precision | CPU and GPU sparse CSR (`Tri3`–`Tri7`, `Quad4`/`Quad9`, `Tet4`–`Tet15`, `Hex8`–`Hex125`) with positive HRZ facet lumping |
| Implicit Newmark and Chung-Hulbert Generalized-α (`type: implicit`, `rho_inf`) | Direct LU, or adaptive CPU/GPU PCG, Schur MINRES, SPILU-GMRES, and optional AMG (degree 1–2; direct/GMRES/MINRES for poroelastic) | Direct LU or adaptive preconditioned Krylov solvers for degree 1 or 2 |
| `engine: matrix_free` | Structured Q1–Q5 grids using exact Q1/Q2 in 2D or collocated GLL Q1–Q5 with colored CUDA Graphs | Curved hexahedra (`Hex8`, `Hex27`, `Hex64`, `Hex125`) with exact VTK 72 resampling |
| `integrator: rkl2_split` | Elastic and acoustic matrix-free or CSR on CPU and CUDA Graphs; lifts stiff damping limits | Elastic and acoustic CPU/GPU CSR and curved-hex matrix-free CUDA Graphs |
| `integrator: central_diff` | Elastic and acoustic matrix-free Q1–Q5 on CPU and CUDA Graphs; second order when undamped | Not supported |
| `step_bound: certified` | Certified local element and interface spectral bounds capped by Gershgorin; float64 `S_up`-symmetric power iteration for poroelasticity | Element, row-chunked sparse-product, and row-sum bounds |
| `subcycling: auto` or integer ≥ 2 | Two-level horizontal-slab `LTS-RK4` on CPU and CUDA Graphs (elastic and acoustic) | Two-level CSR `LTS-RK4` on CPU and CUDA Graphs (elastic and acoustic) |
| Multi-GPU MPI (`--mpi`) | 3D Cartesian `(Px, Pz)` decomposition for Q1–Q5 elastic, acoustic (`rk4`/`rkl2_split`, `.pvtr` VTK), and Biot poroelastic (`HistoryStore` disk support) | Single-node only |
| CUDA Graphs and batched sweeps | Matrix-free CUDA Graphs, plus concurrent 2D Q1/Q2 batched sweeps | Fused sparse and curved-hex CUDA Graphs for single runs |

Setting `engine: auto` selects the appropriate fast path for the active mesh, physics model, and device. Passing `--device cuda` requires a working NVIDIA GPU and raises a clear error if none is present, whereas `--device auto` falls back to CPU. Implicit Krylov solvers selected through `--implicit-solver` run on CPU with SciPy or on GPU with CuPy. The commands below illustrate common GPU, poroelastic, multi-GPU, stiff-damping, and implicit workflows.

```sh
# 2D Biot-JKD poroelastic cancellous bone plate on GPU
wavesim -c configs/09_plate_poroelastic_bone.yaml --device cuda

# 3D structured GPU run with Q3 collocated GLL spectral elements
wavesim -c configs/11_plate_3d_aluminum_lamb_sh.yaml --device cuda

# 3D curved Tet15-CJT Faran sphere scattering in water (requires gmsh)
wavesim -c configs/14_sphere_3d_faran_scattering.yaml --device cuda

# 3D multi-GPU MPI run with 2x2 Cartesian pencil decomposition (requires mpi4py)
mpiexec -n 4 wavesim -c configs/13_immersed_plate_3d_water.yaml --mpi --mpi-grid 2x2 --device cuda

# 3D adaptive implicit solve with automatic Krylov solver selection
wavesim -c configs/11_plate_3d_aluminum_lamb_sh.yaml --solver implicit --degree 2 --step-bound gershgorin --implicit-solver auto --device cuda

# 2D layered GPU run with Q4 GLL spectral elements
wavesim -c configs/01_plate_aluminum_lamb.yaml --device cuda --degree 4 --step-bound certified

# Coupled fluid-solid GPU run in single precision with local time stepping
wavesim -c configs/08_fluid_solid_acoustic.yaml --device cuda --precision single --step-bound certified --subcycling auto

# Strongly damped viscoelastic media with split RKL2 time integration
wavesim -c configs/05_layers_bone_qus.yaml --device cuda --integrator rkl2_split --step-bound certified

# Implicit Generalized-alpha run with high-frequency numerical damping
wavesim -c configs/01_plate_aluminum_lamb.yaml --solver implicit --rho-inf 0.8 --device cpu
```

The default elastic stability bound uses a row-sum Gershgorin estimate. Switching to `--step-bound certified` often permits larger provably stable steps by taking the minimum of local element spectral bounds, an exact interface coupling bound, and Gershgorin without iterative Lanczos loops. The legacy alias `--step-bound lanczos` remains accepted. Poroelastic models compute their stability limit automatically in float64 using symmetric power iteration even when solving in single precision. Remember that `--max-frequency` sets the analysis and sampling band rather than refining the mesh, and `central_diff` can drop to first-order temporal accuracy when sponges, viscoelasticity, or radiation boundaries are active. Use `rk4` (or the default poroelastic leapfrog-CN scheme) and test halved time steps whenever phase or attenuation accuracy matters.

## Reading and visualizing results

### Receiver and source metadata

Each saved `sensor_data.npz` archive records the physical observable, its units, and the material region assigned to each sensor. On irregular meshes, `sensor_regions` stores the region name per receiver, and the scalar `sensor_region` reads `multiple` when an array crosses more than one material. Set `sensors.region` explicitly whenever receivers lie on a material interface and the side matters. A YAML region name can also differ from its Gmsh Physical Group if you supply its unique numeric `physical_tag`.

For `acoustic_volume` sources, the pressure equation right-hand side carries units of inverse seconds squared. On an irregular 2D mesh with a Gaussian spatial profile, the source uses `sigma = excitation_width / 3` and evaluates:

```text
q(x, y, t) = A * s(t) * exp(-r^2 / (2 * sigma^2)) / (2 * pi * sigma^2)
```

In this expression, `source_amplitude` supplies the integrated strength `A`. Uniform and layered volume profiles supply amplitudes directly in inverse seconds squared. Every archive stores both `source_units` for the governing equation and `source_amplitude_units` for the user input so postprocessing scripts can check scaling unambiguously.

### Files in the output directory

Every completed run writes its primary data archive, resolved YAML settings, and optional plots or snapshots into one output folder. Keeping each run in its own directory preserves full provenance for figures and benchmarks. The table below summarizes the generated files.

| File | Contents |
| :-- | :-- |
| `sensor_data.npz` | Receiver time histories, sample times, coordinates, units, and archive metadata |
| `simulation_config.yaml` | Resolved parameters and runtime metadata for reproducing the run |
| `full_analysis.png` (plus configured `output.figure_formats`, e.g. `.pdf`) | Layered waveform, B-scan with Biot or Lamb arrival guides, and dispersion summary |
| `wave_physics/`, `lamb_modes/`, `characterisation/` | Optional structure-specific reports for eligible layered runs |
| `solid_wavefield.pvd` and `fluid_pressure.pvd` | ParaView time-series collections when VTK export is enabled |
| `vtk_snapshots/*.vtr`, `*.pvtr`, or `*.vtu` | Structured, parallel MPI, or unstructured wavefield snapshot frames |
| `mesh.msh` | Saved Gmsh mesh when `mesh.save_mesh: true` |

All recorded receiver arrays are two-dimensional: rows index stored time samples and columns index sensors. Because recording can stride over solver steps, always read the saved `times` vector instead of multiplying indices by `dt`. Solid displacement runs store `sensor_data_x`, `sensor_data_y`, and 3D `sensor_data_z`. Solid velocity and fluid particle-velocity runs store `sensor_data_vx`, `sensor_data_vy`, and 3D `sensor_data_vz`. Poroelastic Darcy-velocity runs store `sensor_data_qx`, `sensor_data_qy`, and 3D `sensor_data_qz`, while fluid or pore pressure runs store `sensor_data_pressure`. Three-dimensional archives record `dimension = 3` and store `sensor_coords` as a three-column coordinate matrix with one row per sensor.

```python
import numpy as np

with np.load("results_01_plate_aluminum_lamb/sensor_data.npz", allow_pickle=False) as data:
    times = data["times"]
    coordinates = data["sensor_coords"]  # (n_sensors, dim), in meters
    key = (
        "sensor_data_pressure"
        if "sensor_data_pressure" in data
        else "sensor_data_qy"
        if "sensor_data_qy" in data
        else "sensor_data_vy"
        if "sensor_data_vy" in data
        else "sensor_data_y"
    )
    waveforms = data[key]

print(times.shape, coordinates.shape, waveforms.shape)
```

### ParaView animation

To inspect full wavefields in [ParaView](https://www.paraview.org/), set `output.write_vtk: true` in YAML or pass `--write-vtk`. Open `solid_wavefield.pvd` or `fluid_pressure.pvd` in ParaView and click **Apply**. Pick the displacement, velocity, or pressure field, press **Play** to view propagation, and export a video from **File → Save Animation** if desired. Adjust `output.target_snapshots` to control frame count, and set `output.vtk_mode` to `slices`, `surface`, or `volume` in 3D layered runs to keep snapshot size manageable.

### Replot a layered run without solving again

Regenerate dispersion maps and B-scans with new frequency or wavenumber bounds directly from an existing `.npz` archive. This workflow skips the finite element solver completely. It works on elastic, acoustic, and Biot poroelastic layered archives alike.

```sh
wavesim --postprocess results_01_plate_aluminum_lamb/sensor_data.npz --f-max "2 MHz" --k-max "3 rad/mm" --no-usetex
```

### Python API

WaveSimFEM exposes a top-level Python API for scripted runs, parameter sweeps, archive loading, and figure generation. Both layered and custom-mesh configurations run through `ws.run_simulation`, and `ws.read_archive` returns a typed `ArchiveRecord` for 2D and 3D `sensor_data.npz` files. Compatible 2D structured sweeps run concurrently on one GPU with `ws.run_batched_sweep`, and distributed 3D models launch directly from Python with `ws.solve_matrix_free_mpi_3d`.

```python
import wavesimfem as ws

cfg = ws.parse_and_resolve_config("configs/01_plate_aluminum_lamb.yaml")
archive_path, output_dir = ws.run_simulation(cfg=cfg)

ws.plot_full_analysis(archive_path, output_dir=output_dir, usetex=False)
```

### Differentiable waveform inversion with PyTorch

When the optional `torch` extra is installed with `pip install "wavesimfem[torch]"`, `ws.DifferentiableWaveSolver` computes exact checkpointed gradients through the explicit solver. Solid runs differentiate with respect to scalar, isotropic, or full 21-component Voigt stiffness, density, Kelvin-Voigt damping, and source waveforms. Acoustic and Biot poroelastic runs add sensitivities to fluid bulk modulus, fluid density, `porosity_scale`, `tortuosity_scale`, and `grain_bulk_scale`, covering functionally graded media and radiation boundaries. CUDA runs share tensors with PyTorch without host copies, and every trial enforces explicit stability bounds automatically. On structured 3D cubic through quintic grids, `backend="auto"` selects the low-memory matrix-free 3D adjoint automatically, while `backend="matrix_free"` works across all degrees from 1 through 5.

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

## Platform support and feature status

WaveSimFEM requires Python 3.11 or newer. CPU execution works across Linux, Windows, and macOS. Single-GPU CUDA acceleration runs on Linux and Windows with NVIDIA CUDA 12.x drivers through the `wavesimfem[cuda]` extra, whereas macOS remains CPU-only because Apple Metal and AMD GPUs are unsupported. Multi-GPU distributed runs target Linux clusters with `mpi4py` and CUDA-aware MPI, with starter Slurm scripts in [tools/hpc/README.md](tools/hpc/README.md). Run `wavesim --version --verbose` to inspect the full status table and detected optional packages in your active environment.

| Capability | Status |
| :-- | :-- |
| 2D and 3D structured layered explicit solvers on CPU and CUDA | Stable |
| 2D and 3D general unstructured meshes, CAD import, arbitrary defects, and curved 3D hexahedra | Stable |
| 2D and 3D Biot-JKD/JCA poroelasticity (layered and unstructured, CPU and CUDA) | Stable |
| Implicit Newmark and Generalized-α solvers on CPU and CUDA | Stable |
| Differentiable inverse and adjoint wave solvers with PyTorch (elastic, acoustic, and poroelastic) | Stable |
| Local time stepping (`LTS-RK4`) and split damped explicit (`rkl2_split`) | Stable |
| Multi-GPU 3D domain-decomposed MPI (`--mpi` and CUDA-aware MPI) | Experimental (HPC) |

## Troubleshooting

Use the table below to resolve common installation, meshing, solver, and plotting errors. Most issues come from an inactive virtual environment, a missing system library for Gmsh, or mismatched boundary group names. If a problem persists, open a [GitHub Discussion](https://github.com/ductho-le/WaveSimFEM/discussions) or [issue](https://github.com/ductho-le/WaveSimFEM/issues) with your platform details, WaveSimFEM version, minimal YAML configuration, command, and full traceback.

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

## Resource limits, crash recovery, and rollback

Run `wavesim -c <config>.yaml --dry-run` before launching large 2D or 3D jobs to inspect estimated degrees of freedom, stability limits, host RAM, and GPU VRAM. When long runs with dense receiver arrays approach host memory limits, set `output.history_storage: disk` to spill receiver histories into temporary memory-mapped files. Switching to `solver.precision: single`, choosing `output.vtk_mode: slices`, or raising the snapshot interval lowers VRAM and disk usage further.

All archive and metadata writes use atomic temporary files through `os.replace`. A mid-run crash, full disk, or `NonFiniteStateError` therefore leaves any earlier `sensor_data.npz` intact without writing partial files. If postprocessing fails or you need updated figures after a solve finishes, re-run `wavesim --postprocess <output_dir>/sensor_data.npz` without repeating the solver. To roll back an environment to an earlier release, pin the prior version with `pip install --force-reinstall "wavesimfem==1.6.0"`. Configuration and archive schemas from `v1.4.0` through `v1.6.0` remain forward-compatible.

## Documentation and support

Additional user guides live directly in the repository. Read the [configuration guide](configs/README.md) and the [annotated YAML template](configs/template.yaml) for detailed material, boundary, and solver options, or step through the [interactive quickstart notebook](notebooks/quickstart.ipynb) in JupyterLab. Multi-GPU Slurm batch scripts live in [tools/hpc/README.md](tools/hpc/README.md). Release history is documented in the [Changelog](CHANGELOG.md), contributor instructions live in the [contributing guide](.github/CONTRIBUTING.md), security reports follow the [security policy](.github/SECURITY.md), and questions or bug reports are welcome in [GitHub Discussions](https://github.com/ductho-le/WaveSimFEM/discussions) and the [issue tracker](https://github.com/ductho-le/WaveSimFEM/issues).

## Citation and license

If WaveSimFEM supports your research, cite the software record below and note the exact version used. Machine-readable citation metadata lives in [CITATION.cff](CITATION.cff) with synchronized version and DOI fields. WaveSimFEM is released under the [MIT License](LICENSE).

```bibtex
@software{le2026wavesimfem,
  author    = {Le, Ductho},
  title     = {{WaveSimFEM}: A differentiable, {GPU}-accelerated finite and spectral element framework for coupled acoustic, viscoelastic, and poroelastic wave modeling},
  version   = {1.6.1},
  year      = {2027},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24423592},
  url       = {https://doi.org/10.5281/zenodo.24423592}
}
```

---

<div align="center">

**[Ductho Le](mailto:ductho.le@outlook.com)** · School of Biomedical Engineering, International University, VNU-HCM · Viet Nam National University Ho Chi Minh City

[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--3073--1416-a6ce39?style=plastic&logo=orcid&logoColor=white)](https://orcid.org/0000-0002-3073-1416)
[![Google Scholar](https://img.shields.io/badge/Google_Scholar-4285F4?style=plastic&logo=google-scholar&logoColor=white)](https://scholar.google.ca/citations?user=OlwMr9AAAAAJ)
[![ResearchGate](https://img.shields.io/badge/ResearchGate-00CCBB?style=plastic&logo=researchgate&logoColor=white)](https://www.researchgate.net/profile/Ductho-Le)

</div>
