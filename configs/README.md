# Simulation configurations

This directory contains fifteen representative application examples and a full parameter reference for WaveSimFEM. Each YAML file documents its physical model, numerical scope, units, and launch command. These bundled files illustrate common setups across different materials, geometries, and defects rather than restricting what the framework can model. Pick the example closest to your study as a starting point, then verify convergence in mesh spacing, time step, and absorbing boundaries for the quantities you need.

## Configuration catalogue

The bundled examples cover every layered structure mode, irregular meshing workflow, and all five material models: isotropic elastic, anisotropic elastic, Kelvin-Voigt viscoelastic, Biot-JKD/JCA poroelastic, and inviscid acoustic fluid. Every example uses explicit time integration by default. Elastic and acoustic cases run fourth-order Runge-Kutta (`rk4`), while poroelastic cases automatically dispatch to coupled damped leapfrog-Crank-Nicolson (leave `solver.integrator` unset or `rk4`; logged as `poro_leapfrog_cn` in runtime metadata). Implicit Newmark and Chung-Hulbert Generalized-α solvers remain available through `solver.type: implicit` or `--solver implicit`. Supplied material constants are representative starting values rather than calibrated laboratory measurements, and header comments cite physical background sources.

| Configuration | Model and application | Excitation | Sizing upper frequency |
| :-- | :-- | :-- | :-- |
| [`template.yaml`](template.yaml) | Complete parameter reference for a 1 mm free aluminum plate | Ricker, 500 kHz | 1 MHz |
| [`01_plate_aluminum_lamb.yaml`](01_plate_aluminum_lamb.yaml) | 3 mm aluminum plate for Lamb-wave inspection | Ricker, 1 MHz | 2 MHz |
| [`02_plate_cfrp.yaml`](02_plate_cfrp.yaml) | 1 mm eight-ply T300/914 CFRP cross-ply laminate `[0/90/0/90]_s` | Ricker, 1 MHz | 2 MHz |
| [`03_halfspace_steel_rayleigh.yaml`](03_halfspace_steel_rayleigh.yaml) | Truncated steel halfspace for Rayleigh surface waves | Ricker, 1 MHz | 2 MHz |
| [`04_plate_on_halfspace_soil_bedrock.yaml`](04_plate_on_halfspace_soil_bedrock.yaml) | 10 m soil layer over bedrock for seismic surface waves | Ricker, 15 Hz | 30 Hz |
| [`05_layers_bone_qus.yaml`](05_layers_bone_qus.yaml) | Marrow, cortical bone, and soft tissue for axial-transmission ultrasound | Ricker, 500 kHz | 1 MHz |
| [`06_plate_in_halfspaces_immersed_water.yaml`](06_plate_in_halfspaces_immersed_water.yaml) | 1.5 mm aluminum plate immersed between water halfspaces | Ricker, 1 MHz | 2 MHz |
| [`07_fluid_acoustic.yaml`](07_fluid_acoustic.yaml) | Pure water channel with scalar pressure and outgoing radiation | Ricker, 1 MHz | 2 MHz |
| [`08_fluid_solid_acoustic.yaml`](08_fluid_solid_acoustic.yaml) | Aluminum on a water halfspace with an 801-receiver pressure array | Ricker, 1 MHz | 2 MHz |
| [`09_plate_poroelastic_bone.yaml`](09_plate_poroelastic_bone.yaml) | 10 mm water-saturated cancellous bone plate with Biot-JKD poroelasticity and open pores | Ricker, 180 kHz | 400 kHz |
| [`10_cylinder_faran_scattering.yaml`](10_cylinder_faran_scattering.yaml) | 2D curved Q2 aluminum cylinder in water with radial sponge; requires `gmsh` | Ricker, 250 kHz | Set by explicit mesh sizes |
| [`11_plate_3d_aluminum_lamb_sh.yaml`](11_plate_3d_aluminum_lamb_sh.yaml) | 3D 2 mm aluminum plate with simultaneous Lamb and SH0 waves on Q3 GLL | Ricker, 500 kHz | 1 MHz |
| [`12_plate_3d_cfrp_anisotropic.yaml`](12_plate_3d_cfrp_anisotropic.yaml) | 3D eight-ply `[0/45/-45/90]_s` Bond-rotated CFRP laminate with 2D planar array | Ricker, 400 kHz | 800 kHz |
| [`13_immersed_plate_3d_water.yaml`](13_immersed_plate_3d_water.yaml) | 3D immersed aluminum plate in water with six-face radiation and 3D sponges | Ricker, 500 kHz | 1 MHz |
| [`14_sphere_3d_faran_scattering.yaml`](14_sphere_3d_faran_scattering.yaml) | 3D curved Tet15-CJT aluminum sphere in water with Fibonacci array; requires `gmsh` | Ricker, 200 kHz | Set by explicit mesh sizes |
| [`15_plate_3d_penny_crack.yaml`](15_plate_3d_penny_crack.yaml) | 3D plate with embedded zero-thickness penny crack and `LTS-RK4`; requires `gmsh` | Ricker, 400 kHz | Set by explicit mesh sizes |

### General unstructured geometries and defects

The layered benchmark suite uses structured spectral element grids, while Examples 10, 14, and 15 illustrate general unstructured meshing with Gmsh. Install the meshing extra with `python -m pip install "wavesimfem[gmsh]"`, or add CUDA support with `python -m pip install "wavesimfem[cuda,gmsh]"`. Custom models set `structure.mode: custom_mesh` and choose `mesh.source` to build arbitrary 2D or 3D multi-material domains and defects such as voids, inclusions, cavities, delaminations, or cracks. Pick `parametric_defect` for built-in parametric generators, `msh` for any conforming tagged Gmsh mesh, or `cad` for any STEP, IGES, or BREP assembly. Run `wavesim --inspect-mesh FILE` first to list Physical Groups or CAD entity tags. In CAD files, `mesh.region_surfaces` and `mesh.boundary_curves` map 2D entities, while `mesh.region_volumes` and `mesh.boundary_surfaces` map 3D entities; by contrast, `physical_tag` always refers to a Gmsh Physical Group ID.

```sh
wavesim -c configs/10_cylinder_faran_scattering.yaml --device cpu --write-vtk
wavesim -c configs/14_sphere_3d_faran_scattering.yaml --device cuda --write-vtk
```

Unstructured explicit runs use CPU or CuPy sparse operators with CUDA Graphs. Elastic and acoustic models also support split damped `rkl2_split` integration and two-level `LTS-RK4` subcycling under `rk4`. In 3D, curved unstructured hexahedra from degree 1 through 4 run on the curved matrix-free Gauss-Lobatto-Legendre (GLL) engine on CPU and GPU. Unstructured implicit runs support linear and quadratic elements with Newmark-beta or Chung-Hulbert Generalized-α. Two-dimensional implicit solves use direct factorizations, while 3D implicit solves choose automatically between direct LU and preconditioned Krylov solvers. Avoid row-sum mass lumping on `Tri6` or `Tet10`. Set `lumping: cjt` at degree 2 instead to form bubble-enriched `Tri7` or `Tet15` elements with positive diagonal mass matrices. Curved `Tet10` poroelastic facets apply positive HRZ boundary mass lumping automatically.

Place receivers with `sensors.points` or `sensors.layout` and read the saved `.npz` histories in Python. Custom 2D and 3D layouts include `line`, `circle`, and `arc`, with `grid` and `sphere` added in 3D. Layered 1D dispersion and Lamb-mode figures do not apply on irregular meshes. Wavefield snapshots write `.vtu` and `.pvd` files instead of `.vtr`. Examples 10 and 14 record total scattered-plus-incident fields without subtracting a background run, while exact cylinder and sphere Faran references live in `wavesimfem.scattering`. See the root [README](../README.md#general-geometries-cad-and-defects) for a representative custom-mesh YAML example and CAD tagging rules.

## Quick start

After installing WaveSimFEM, run the commands below from the repository root to preview a benchmark and solve it on CPU or GPU. Copy the template to start your own study file. Assign a distinct `output.output_dir` to each study and mesh resolution so saved waveforms, resolved settings, and runtime metadata never overwrite earlier results.

```sh
# Preview mesh spacing, DOF counts, and memory estimates without solving
wavesim -c configs/template.yaml --dry-run

# Run on CPU or NVIDIA GPU
wavesim -c configs/template.yaml
wavesim -c configs/template.yaml --device cuda

# Copy the template to start a new study
cp configs/template.yaml my_case.yaml
wavesim -c my_case.yaml --dry-run
```

### GPU, CPU, and multi-GPU execution

Pass `--device cuda` to run on an NVIDIA GPU using the matrix-free CUDA engine with CUDA Graphs enabled by default. Add `--step-bound certified` or `--precision single` for higher throughput after confirming accuracy in double precision. On CPU, `wavesim -c ...` runs directly with NumPy and SciPy. For large structured 3D elastic, acoustic, or Biot poroelastic models on multi-GPU nodes with `mpi4py`, pass `--mpi` and optional `--mpi-grid PXxPZ` under `mpiexec` to decompose the horizontal domain across ranks.

```sh
wavesim -c configs/03_halfspace_steel_rayleigh.yaml --device cuda

# Skip figure generation during batch parameter runs
wavesim -c configs/06_plate_in_halfspaces_immersed_water.yaml \
    --device cuda --no-postprocess --output results_immersed_gpu

# Distributed 3D run across four MPI ranks
mpiexec -n 4 wavesim -c configs/13_immersed_plate_3d_water.yaml --mpi --mpi-grid 2x2 --device cuda
```

## File structure and conventions

Every YAML configuration groups parameters into named top-level sections. All numeric fields use SI units: meters, seconds, hertz, pascals, and kilograms per cubic meter, with viscous stiffness `Cv` in pascal-seconds. Element counts, Poisson ratios, and CFL factors are dimensionless. Readable unit strings such as `"2 MHz"` or `"3 rad/mm"` work in `mesh.min_frequency`, `mesh.max_frequency`, `sensors.sample_rate`, and postprocessing plot limits. Setting a field to `null` requests its automatic rule rather than zero. Command-line flags always override YAML values, and unknown keys or invalid material fields fail before assembly. Refer to [`template.yaml`](template.yaml) for the complete annotated schema.

| Section | Purpose |
| :-- | :-- |
| `solver` | Integration scheme, time-step controls, duration, device, precision, and MPI options |
| `geometry` | Spatial dimension, observation length and width, and lateral sponge widths |
| `structure` | Subdomain stack or custom regions, thicknesses, and material constants |
| `absorbing_boundaries` | Mass- and stiffness-proportional damping weights and sponge profiles |
| `solid_boundaries` | Exterior 3D layered or custom-mesh solid boundary conditions |
| `acoustic_boundaries` | Exterior fluid boundary conditions (`rigid`, `pressure_release`, `radiation`, or 3D `periodic`) |
| `pore_boundaries` | Exterior poroelastic pore boundary conditions (`sealed`, `open`, `radiation`, or 3D `periodic`) |
| `pore_interfaces` | Deresiewicz-Skalak pore interface transmission (`open`, `sealed`, or `imperfect` with `kappa_s`) |
| `excitation` | Solid, acoustic, or poroelastic source type, waveform, frequency, amplitude, footprint, and direction |
| `mesh` | Element counts for layered grids, or mesh source, element order, and sizes for custom meshes |
| `sensors` | Observable, material side, coordinates or array layout, and storage sampling rate |
| `postprocess` | Layered dispersion, Lamb-mode, and wave-characterisation report controls |
| `output` | Output folder, history storage mode, VTK snapshot settings, and figure formats |

## Physical model

Examples `01` through `10` model linear 2D plane-strain elasticity, Biot poroelasticity, and inviscid scalar-pressure acoustics. The five 3D examples (`11` through `15`) extend the same framework to full 3D elasticity, acoustics, and poroelasticity. Layered stacks always run from bottom to top. Solid-solid interfaces enforce continuous displacement, and solid-fluid interfaces transfer normal traction and normal acceleration with free tangential slip. Poroelastic interfaces enforce Deresiewicz-Skalak `open` pore-pressure continuity, `sealed` zero relative flow, or `imperfect` drainage with conductance `kappa_s`. Solid drives apply traction or body forces, fluid drives apply pressure, normal acceleration, or volume injection, and poroelastic drives add pore pressure, pore flux, or volumetric pore-fluid injection without modeling transducer electronics.

### Geometry and absorbing regions

On structured layered grids, total propagation length equals `Lx = sensing_length + 2 * absorb_length`, placing one lateral sponge on each side of the observation region. Three-dimensional layered models define transverse span `Lz = sensing_width + 2 * absorb_width` the same way. For a halfspace, `thickness` is the full finite truncation depth including `absorb_depth`, leaving the remaining depth undamped.

Choose the undamped depth large enough for evanescent modal decay, and size sponges wide enough to damp outgoing waves across the active frequency band. Test a larger domain at fixed element spacing to separate boundary reflections from discretization error. Automatic sponge weights scale with center frequency, though reflection suppression still depends on wavelength, incidence angle, and sponge width.

### Materials

Isotropic solids require density `rho`, Young's modulus `E`, and Poisson ratio `nu`. Anisotropic 2D solids take six plane-strain Voigt entries ordered by global axes. Example 02 models eight carbon-fiber plies whose plane-strain stiffness tensors come from rotated 3D compliances.

```yaml
C: [C11, C12, C16, C22, C26, C66]
```

Three-dimensional anisotropic solids accept full 6×6 Voigt matrices or 21 upper-triangular stiffness entries under IEEE-176 conventions. An optional `ply_angle_deg` field applies an exact Bond rotation about the vertical y axis, as shown in Example 12. Viscoelastic solids supply both elastic stiffness `C` and viscous stiffness `Cv` in the same format, producing Kelvin-Voigt attenuation that grows with frequency as in Example 05.

Poroelastic regions set `material_model: poroelastic` to model two-phase Biot-JKD/JCA porous media. Core inputs supply porosity `phi`, tortuosity `alpha`, and flow resistivity `Rf` or permeability `k0` with viscosity `eta`. Density and stiffness entries specify `rho_s`, `rho_f`, fluid bulk modulus `Kf`, grain modulus `K_grain`, and drained stiffness through `Kb` and `Ns` or anisotropic `C`. Optional fields add frame damping `Cv`, viscous length `Lv`, and thermal JCA parameters `L_prime`, `gamma_gas`, and `Pr`. Isotropic, anisotropic, and functionally graded profiles are supported, with Example 09 modeling water-saturated cancellous bone at `Rf = 1e6 Pa·s/m²` and `Lv = 100 µm` (`M_JKD ≈ 1.0`). Acoustic fluids solve the scalar wave equation with `K = rho * c^2` and zero shear stiffness, configured through `rho` plus `c` (`c_fluid`), `K`, or `E` and `nu`.

### Fluid formulation and migration

Setting `material_model: fluid` defaults to `fluid_formulation: acoustic`, solving the inviscid scalar-pressure wave equation without artificial shear. Remove `fluid_shear_reg` from legacy files when moving to pressure acoustics. To reproduce an older regularized elastic fluid run for comparison, select `fluid_formulation: regularized_elastic` in each fluid region:

```yaml
material_model: fluid
rho: 1000.0
c: 1480.0
fluid_formulation: regularized_elastic
fluid_shear_reg: 1.0e-8       # Artificial shear modulus divided by bulk modulus
```

The legacy regularized formulation retains displacement unknowns, artificial shear waves, and tangential continuity across solid-fluid interfaces. It can match inviscid acoustics closely for converged normal-incidence longitudinal waves. Oblique and interface waves should always be checked against independent inviscid analytical references rather than this legacy approximation.

### Sources and boundary conditions

Every source sets `excitation.source_kind` and a matching physical amplitude multiplying the configured Ricker or tone-burst pulse. Acoustic Ricker pulses apply a smooth causal turn-on over the first `0.25 / f_center` seconds so pressure starts smoothly from rest. Later arrival times and Hann-windowed tone bursts keep their standard shapes.

| `excitation.source_kind` | Amplitude field | Physical meaning |
| :-- | :-- | :-- |
| `traction` | `traction_max` [Pa] | Boundary solid traction directed along `(source_fx, source_fy)` in 2D or `(source_fx, source_fy, source_fz)` in 3D |
| `body_force` | `traction_max` [N/m or N] | Volumetric solid force on irregular meshes |
| `acoustic_pressure` | `source_amplitude` [Pa] | Prescribed compression-positive pressure on an exterior fluid boundary |
| `acoustic_normal_acceleration` | `source_amplitude` [m/s²] | Normal boundary acceleration pointing into the fluid |
| `acoustic_volume` | `source_amplitude` [s⁻²] | Volume forcing term on the right-hand side of `(1/K) p_tt - div((1/rho) grad(p)) = q` |
| `pore_pressure` | `source_amplitude` [Pa] | Prescribed pore pressure on a sealed exterior poroelastic boundary |
| `pore_flux` | `source_amplitude` [m/s] | Prescribed inward Darcy volume flux on a sealed exterior poroelastic boundary |
| `pore_volume` | `source_amplitude` [s⁻¹] | Volumetric pore-fluid injection rate per unit volume inside a poroelastic region |

Volume sources require `source_region` to name a matching fluid or poroelastic region, where `q` is the time derivative of volumetric injection rate per unit volume. Boundary sources pick `source_boundary` from `top`, `bottom`, `left`, `right`, or `interface`, plus `back` and `front` in 3D. Solid interface traction uses `source_boundary: interface`, `source_y`, and a solid `source_region`. Lateral sources place `source_x` automatically at `0` or `Lx`, and a right-boundary source places the sensor array to its left in increasing x order. On horizontal and interface faces, Gaussian profiles follow a bell curve of width `sigma = excitation_width / 3` centered at `source_x`; 3D layered runs also support circular `piston`, `line_z`, and `uniform` profiles. An `acoustic_pressure` or `pore_pressure` drive prescribes pressure on every node of its face, whereas normal-acceleration and `pore_flux` faces stay rigid or sealed outside the pulse footprint.

Exterior fluid faces use `acoustic_boundaries` with `rigid` by default, `pressure_release`, `radiation`, or 3D `periodic` on paired opposite horizontal faces. Exterior poroelastic faces use `pore_boundaries` with `sealed` by default, `open`, `radiation`, or 3D `periodic`. Internal poroelastic boundaries use `pore_interfaces` in `open`, `sealed`, or `imperfect` mode with conductance `kappa_s`. Exterior 3D layered solid faces use `solid_boundaries` with `free`, `fixed`, `roller_x`, `roller_y`, `roller_z`, or `periodic`. Periodic 3D axes require even element counts, matching periodic faces across all active solid, acoustic, and poroelastic phases, and zero sponge width on the periodic axis. First-order `radiation` is exact for normal incidence in a homogeneous medium, so widen the domain for oblique waves. Setting `absorb_length: 0` or `absorb_width: 0` is permitted for acoustic cavities, pure poroelastic plates, radiation tests, and bounded or periodic 3D domains.

Set `sensors.observable` to `pressure` or `particle_velocity` in fluids, `displacement` or `velocity` in solids, or `displacement`, `velocity`, `pressure`, or `darcy_velocity` in poroelastic domains. Leaving `observable: auto` picks solid displacement or fluid pressure from the receiver region. At any mixed interface, specify `sensors.region` so the chosen material side is explicit. Pressure archives write `sensor_data_pressure`, solid displacement writes `sensor_data_x`, `sensor_data_y`, and 3D `sensor_data_z`, velocity writes `sensor_data_vx`, `sensor_data_vy`, and 3D `sensor_data_vz`, and Darcy velocity writes `sensor_data_qx`, `sensor_data_qy`, and 3D `sensor_data_qz`. Example 05 drives top-face pressure and records fluid particle velocity, while Example 06 loads the immersed plate and records solid displacement on the upper surface. Example 09 excites Biot fast P1, slow P2, and shear guided waves in cancellous bone. Examples [07](07_fluid_acoustic.yaml), [08](08_fluid_solid_acoustic.yaml), [09](09_plate_poroelastic_bone.yaml), and [13](13_immersed_plate_3d_water.yaml) provide starting points for coupled acoustic and poroelastic studies alongside `tools/verify_acoustics.py`.

### Excitation waveforms

The `ricker` wavelet excites a broad frequency band suited to dispersion and scattering studies. All bundled examples use it by default. By contrast, `tone_burst` generates a Hann-windowed sinusoid lasting `n_cycles / f_center`, such as a 5 µs narrowband pulse for five cycles at 1 MHz. Solid traction direction vectors are normalized internally so `traction_max` sets the resultant peak stress. Normal loads excite flexural and Rayleigh waves efficiently, whereas tangential loads couple more strongly into extensional and horizontal-shear (SH) modes.

## Numerical resolution

### Fundamental Lamb-mode report

For a free single isotropic plate, enabling `postprocess.lamb_modes: true` runs theory-guided A0 and S0 mode separation, as configured in Example 01. Figures are written in PNG and PDF formats under `lamb_modes/`. The `modal_separation` plot overlays Rayleigh-Lamb curves on separated propagation maps. Meanwhile, `modal_waveforms` compares tapered traces against A0, S0, and residual waves at three interior receivers, and `modal_resolution` plots spatial margins against Nyquist overlap. Numerical reconstructions are saved in `modal_signals.npz`, and `diagnostics.json` logs archived model parameters, mask width, and assigned frequency bins.

Mode separation applies a 10 percent Tukey taper in time and space, then applies compact cosine masks two wavenumber bins wide around the theoretical A0 and S0 branches in both propagation directions. Frequencies where the two masks overlap or approach spatial Nyquist remain unassigned. Adding A0, S0, and the residual reproduces the tapered input to machine precision. That residual contains higher modes, out-of-band energy, and unassigned bins rather than pure numerical noise. Because Fourier masking is nonlocal, finite-window ringing can introduce small pre-arrivals, so test window sensitivity before reporting modal amplitudes.

```sh
wavesim -c configs/01_plate_aluminum_lamb.yaml \
    --postprocess results_01_plate_aluminum_lamb/sensor_data.npz
```

### Spatial discretization

Structured 2D examples default to quadratic `Q2` elements. Structured 3D examples use cubic `Q3` collocated GLL spectral elements for lower dispersion at fewer degrees of freedom. Layered grids support polynomial degrees 1 through 5 (`Q1`–`Q5`) via `mesh.degree` or `--degree`, and `mesh.quadrature` accepts `auto`, `exact`, or `gll`. Under `auto`, 2D `Q1` and `Q2` use exact Gauss-Legendre quadrature while 2D `Q3`–`Q5`, all 3D grids, and poroelastic structured grids use collocated GLL quadrature. Element counts `nx`, `nz`, and `ny_per_region` cover the full domain including sponges and halfspace truncations from bottom to top.

| Case | Dimension and order | `nx` | `nz` | `ny_per_region` | Horizontal spacing `dx` |
| :-- | :-- | --: | --: | :-- | :-- |
| Template | 2D Q2 | 640 | — | `[6]` | 0.219 mm |
| 01 | 2D Q2 | 1440 | — | `[12]` | 0.236 mm |
| 02 | 2D Q2 | 3300 | — | `[2, 2, 2, 2, 2, 2, 2, 2]` | 0.121 mm |
| 03 | 2D Q2 | 960 | — | `[45]` | 0.3125 mm |
| 04 | 2D Q2 | 560 | — | `[25, 10]` | 1.0 m |
| 05 | 2D Q2 | 800 | — | `[4, 12, 4]` | 0.325 mm |
| 06 | 2D Q2 | 1200 | — | `[40, 4, 40]` | 0.217 mm |
| 07 | 2D Q2 | 1040 | — | `[10]` | 0.250 mm |
| 08 | 2D Q2 | 1625 | — | `[96, 4]` | 0.160 mm |
| 09 | 2D Q2 GLL | 260 | — | `[14]` | 0.692 mm |
| 11 | 3D Q3 GLL | 44 | 28 | `[2]` | 2.50 mm |
| 12 | 3D Q3 GLL | 32 | 32 | `[1, 1, 1, 1, 1, 1, 1, 1]` | 2.625 mm |
| 13 | 3D Q3 GLL | 32 | 24 | `[6, 2, 6]` | 2.313 mm |

A practical starting resolution for `Q2` is six to ten elements per shortest physical wavelength, paired with enough vertical rows to resolve through-thickness mode shapes. Cubic `Q3` and quartic `Q4` GLL elements need fewer elements per wavelength for comparable phase accuracy. Guided and interface waves can have shorter wavelengths than bulk waves, so compare mesh counts against an independent dispersion curve and refine along every axis. Element counts stay explicit: changing frequency, degree, or `mesh.min_wavelength` never refines the grid automatically.

### Time integration

Explicit elastic and acoustic examples use lumped-mass `rk4` with a CFL factor of 0.7 to 0.8 applied to the assembled spectral stability limit. Explicit poroelastic runs automatically use coupled damped leapfrog-Crank-Nicolson (leave `solver.integrator` unset or `rk4`; reported as `poro_leapfrog_cn` in runtime metadata) with float64 symmetric power-iteration bounds and reject `rkl2_split`, `central_diff`, and `subcycling >= 2`. Always halve `CFL` or `dt` to verify temporal convergence. When strong Kelvin-Voigt viscoelasticity or high sponge damping restricts elastic `rk4` steps, switch to `solver.integrator: rkl2_split` or `--integrator rkl2_split`. That scheme brackets an undamped `rk4` step with stabilized RKL2 damping half-steps to advance near the undamped wave-speed limit, and it cannot be combined with `solver.subcycling`.

Implicit integration uses consistent-mass Newmark-beta with average-acceleration defaults `beta: 0.25` and `gamma: 0.5`, or second-order Chung-Hulbert Generalized-α when `solver.rho_inf` lies between 0 and 1 with `beta` and `gamma` left `null`. Three-dimensional elastic and acoustic implicit runs support degrees 1 and 2 with automatic direct or Krylov selection on CPU or GPU. Poroelastic implicit runs support direct LU, `gmres`, and `minres` with consistent initial accelerations. Compare 40 and 80 steps per period in implicit studies because unconditional stability does not guarantee phase accuracy.

### Frequency band and duration

The sizing parameters `mesh.max_frequency` and `mesh.min_frequency` guide automatic time stepping, arrival-window estimates, and receiver sampling without filtering the source or signals. Postprocessing limits control figure axes only. Automatic recording duration combines pulse length, estimated travel time, and `solver.time_factor`. Free isotropic plates include an A0-aware speed estimate, whereas layered and fluid-loaded stacks use a reference speed that may not bound slow higher modes near cutoffs. Supply `solver.min_group_velocity` from a dispersion calculation or set `solver.duration` directly when tracking slow arrivals. Frequency spacing scales as `1 / T`, while longer windows add steps and can admit late boundary reflections.

## Receiver arrays and output

A uniform line array has aperture `(n_sensors - 1) * sensor_pitch`, setting wavenumber resolution near `2 * pi / aperture` that zero padding cannot improve physically. Preventing spatial aliasing requires `sensor_pitch` below half the shortest wavelength, and quarter-wavelength pitch gives comfortable margin. Check array pitch against the shortest excited wavelength because plot limits hide rather than remove aliased energy.

| Configuration group | Aperture | Receiver count | Pitch | Spatial Nyquist |
| :-- | :-- | --: | :-- | :-- |
| Template | 60 mm | 241 | 0.25 mm | 12.57 rad/mm |
| Examples 01, 03, 05, 07 | 200 mm | 401 | 0.50 mm | 6.28 rad/mm |
| Examples 02, 06, 08 | 200 mm | 801 | 0.25 mm | 12.57 rad/mm |
| Example 04 | 400 m | 401 | 1.00 m | 3.14 rad/m |
| Example 09 | 120 mm | 241 | 0.50 mm | 6.28 rad/mm |
| Example 11 | 50 mm | 41 | 1.25 mm | 2.51 rad/mm |
| Example 13 | 30 mm | 25 | 1.25 mm | 2.51 rad/mm |

Automatic receiver sampling stores at least ten samples per upper-band period, quantized to integer solver steps without an anti-aliasing filter. Full-field VTK export (`output.write_vtk`) is off by default. Set `output.history_storage: disk` when long receiver arrays approach host RAM limits, noting that FFT postprocessing still loads traces into memory. Figures default to 190 mm width and 10-point text with `output.usetex: false` so Matplotlib uses built-in fonts without external TeX binaries. Enable `--usetex` or `output.usetex: true` only when external `latex`, `dvipng`, and Ghostscript rendering is wanted. Any layered archive can also be replotted with updated axis bounds without rerunning the finite element solver:

```sh
wavesim --postprocess results_03_halfspace_steel_rayleigh/sensor_data.npz \
    --f-min "0.5 MHz" --f-max "1.5 MHz"
```

### Wave-characterisation reports

Examples 01 through 09 and Example 11 enable `postprocess.structure_analysis: true`, writing two four-panel reports under `wave_physics/` tailored to the archived structure with supporting CSV, JSON, and NPZ files. Examples 03 through 06 also enable `wave_characterisation` packet measurements, while Example 01 uses the Lamb-mode report and Example 02 uses dispersion reports. You can toggle `structure_analysis` and `wave_characterisation.enabled` independently. Three-dimensional waveguides also support `component: z` and geometric spreading compensation through `spreading_model` set to `none`, `2d_body`, `3d_guided`, or `3d_body`.

```yaml
postprocess:
  wave_characterisation:
    enabled: true
    component: y
    frequency_band: ["0.7 MHz", "1.3 MHz"]
    time_window: null
    min_relative_amplitude: 0.01
```

| Configuration | Default characterisation frequency band |
| :-- | :-- |
| Template | 0.3–0.8 MHz |
| 01 aluminum plate (disabled) | 0–2 MHz |
| 02 CFRP plate (disabled) | 0–2 MHz |
| 03 steel halfspace | 0.5–1.5 MHz |
| 04 soil over bedrock | 8–25 Hz |
| 05 cortical bone | 0.3–0.8 MHz |
| 06 immersed plate | 0.5–1.5 MHz |

These starting frequency bands aid quick inspection rather than isolating one guided mode automatically. Report filtering leaves the saved archive and standard dispersion plots untouched. Setting the band to `null` skips filtering; a zero lower bound applies a low-pass filter, and a positive lower bound applies a band-pass filter below the stored Nyquist frequency. Each trace has its mean removed before filtering, and optional `time_window` gating runs after filtering. Re-run reports on an existing archive with `wavesim -c my_case.yaml --postprocess results_case/sensor_data.npz`.

The `characterisation/` folder stores four figure sets covering arrival velocity, pulse evolution, particle motion, and time-frequency behavior, together with per-receiver tables in `receivers.csv` and fit summaries in `metrics.json`. Arrival times are interpolated from the Hilbert-envelope peak inside the gate, excluding weak, truncated, or split packets. Group velocity uses ordinary least squares when at least three valid receivers reach R-squared of at least 0.9 across a span of at least two stored samples. Apparent attenuation fits log peak amplitude along the array and reflects interference and geometric spreading unless corrected, not pure material loss. Reports require at least 32 uniform time samples, at least three increasing receiver positions, and gates of at least 16 samples. Failed fits write JSON `null`, and full material inversion or confidence intervals belong in dedicated analysis scripts.

## Resource planning

Run `--dry-run` whenever you change geometry, frequency, mesh counts, or receiver settings. Preflight estimates element spacing, degrees of freedom, duration, step count, history size, and memory before mesh assembly. Treat preflight memory as a planning guide rather than a strict ceiling, since sparse fill-in, runtime buffers, and FFT arrays also consume RAM. Measure true wall time and peak memory on your target hardware with the benchmark scripts below, always pointing to a fresh output folder and separating initial compilation from warm runs.

```sh
python tools/benchmark.py \
    -c configs/template.yaml --output results_template_benchmark

# Measure 3D GPU throughput on your hardware
python tools/benchmark_3d.py
```

## Verification workflow

Establish numerical accuracy systematically before publishing or calibrating simulation results. Start by defining explicit tolerances for target wave modes, frequency band, arrival window, phase velocity, waveform shape, and attenuation. To check temporal convergence, halve `solver.CFL` or double implicit `steps_per_period` while holding all physical parameters fixed. Next, verify spatial convergence by refining `nx`, `nz`, and each region entry in `ny_per_region` by a factor of 1.5 to 2 at the tighter time step without moving sources or receivers. Pay closest attention to the farthest sensor, where numerical phase drift accumulates most. For boundary checks, extend the recording window and widen sponges or halfspace depth at fixed mesh spacing so artificial reflections remain below tolerance. Close the validation loop by comparing converged observables against an independent analytical oracle such as Rayleigh-Lamb theory, SH dispersion, Christoffel or Biot bulk speeds, or Faran scattering, and archive the exact configuration and hardware metadata.

For quick 2D or 3D layered checks, `tools/compare_resolution.py` runs a baseline solve, a half-step solve, and a refined-mesh half-step solve over an early window. It compares waveforms across the first nine receivers without amplitude scaling or time shifting, supporting solid, acoustic, and Darcy velocity archives. Follow this quick diagnostic with full-aperture and full-window convergence studies for production work.

```sh
python tools/compare_resolution.py \
    --config configs/template.yaml \
    --output results_template_resolution_check \
    --duration 30e-6 --refinement-factor 1.5 --step-factor 0.5
```

## Compatibility

Structured meshes require explicit `mesh.nx`, `mesh.ny_per_region`, and 3D `mesh.nz`. Legacy automatic-count keys such as `elems_per_wavelength`, `min_elems_x`, and `min_elems_y` are rejected. Explicit runs always require `solver.CFL` even when `solver.dt` is specified. Use canonical postprocessing limits with unit strings instead of legacy MHz or rad/mm keys, and consult [`template.yaml`](template.yaml) for supported compatibility aliases.
