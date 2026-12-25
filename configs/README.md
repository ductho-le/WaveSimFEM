# Simulation configurations

This directory contains fourteen application examples and a complete parameter reference for WaveSimFEM. Each YAML file documents its physical model, numerical scope, units, and launch command. Choose the example closest to your problem as a starting point, then test mesh, time-step, and boundary convergence for the quantities required by your study.

## Configuration catalogue

The bundled examples cover all supported layered structure modes, irregular domains, and all four material models: isotropic, anisotropic, Kelvin-Voigt viscoelastic, and inviscid acoustic fluid. Every example uses explicit RK4 time integration by default, while implicit Newmark and Generalized-α solvers remain available through `solver.type: implicit` or the `--solver implicit` flag. Material constants in these files are representative starting values rather than calibrated specimen measurements, and references inside each header give physical background.

| Configuration | Model and application | Excitation | Sizing upper frequency |
| :-- | :-- | :-- | :-- |
| [`template.yaml`](template.yaml) | Complete parameter reference for a 1 mm free aluminium plate | Ricker, 500 kHz | 1 MHz |
| [`01_plate_aluminum_lamb.yaml`](01_plate_aluminum_lamb.yaml) | 3 mm aluminium plate for Lamb-wave inspection | Ricker, 1 MHz | 2 MHz |
| [`02_plate_cfrp.yaml`](02_plate_cfrp.yaml) | 1 mm eight-ply T300/914 CFRP cross-ply laminate `[0/90/0/90]_s` | Ricker, 1 MHz | 2 MHz |
| [`03_halfspace_steel_rayleigh.yaml`](03_halfspace_steel_rayleigh.yaml) | Truncated steel halfspace for Rayleigh surface waves | Ricker, 1 MHz | 2 MHz |
| [`04_plate_on_halfspace_soil_bedrock.yaml`](04_plate_on_halfspace_soil_bedrock.yaml) | 10 m soil layer over bedrock for seismic surface waves | Ricker, 15 Hz | 30 Hz |
| [`05_layers_bone_qus.yaml`](05_layers_bone_qus.yaml) | Marrow, cortical bone, and soft tissue for axial-transmission ultrasound | Ricker, 500 kHz | 1 MHz |
| [`06_plate_in_halfspaces_immersed_water.yaml`](06_plate_in_halfspaces_immersed_water.yaml) | 1.5 mm aluminium plate immersed between water halfspaces | Ricker, 1 MHz | 2 MHz |
| [`07_fluid_acoustic.yaml`](07_fluid_acoustic.yaml) | Pure water channel with scalar pressure and outgoing radiation | Ricker, 1 MHz | 2 MHz |
| [`08_fluid_solid_acoustic.yaml`](08_fluid_solid_acoustic.yaml) | Aluminium on a water halfspace with an 801-receiver pressure array | Ricker, 1 MHz | 2 MHz |
| [`10_cylinder_faran_scattering.yaml`](10_cylinder_faran_scattering.yaml) | 2D curved Q2 aluminium cylinder in water with radial sponge; requires `gmsh` | Ricker, 250 kHz | Set by explicit mesh sizes |
| [`11_plate_3d_aluminum_lamb_sh.yaml`](11_plate_3d_aluminum_lamb_sh.yaml) | 3D 2 mm aluminium plate with simultaneous Lamb and SH0 waves on Q3 GLL | Ricker, 500 kHz | 1 MHz |
| [`12_plate_3d_cfrp_anisotropic.yaml`](12_plate_3d_cfrp_anisotropic.yaml) | 3D eight-ply `[0/45/-45/90]_s` Bond-rotated CFRP laminate with 2D planar array | Ricker, 400 kHz | 800 kHz |
| [`13_immersed_plate_3d_water.yaml`](13_immersed_plate_3d_water.yaml) | 3D immersed aluminium plate in water with six-face radiation and 3D sponges | Ricker, 500 kHz | 1 MHz |
| [`14_sphere_3d_faran_scattering.yaml`](14_sphere_3d_faran_scattering.yaml) | 3D curved Tet15-CJT aluminium sphere in water with Fibonacci array; requires `gmsh` | Ricker, 200 kHz | Set by explicit mesh sizes |
| [`15_plate_3d_penny_crack.yaml`](15_plate_3d_penny_crack.yaml) | 3D plate with embedded zero-thickness penny crack and `LTS-RK4`; requires `gmsh` | Ricker, 400 kHz | Set by explicit mesh sizes |

### Irregular-domain workflow

The layered benchmark suite uses structured grids, while Examples 10, 14, and 15 use standalone unstructured meshes generated with Gmsh. Install the optional meshing dependency with `python -m pip install "wavesimfem[gmsh]"`, or install `python -m pip install -e ".[cuda,gmsh,torch,dev]"` for a full GPU development environment. Custom models set `structure.mode: custom_mesh` and select `mesh.source`. Choose `parametric_defect` for built-in shapes, `msh` for a conforming tagged Gmsh mesh, or `cad` for a STEP, IGES, or BREP file. Run `wavesim --inspect-mesh FILE` first to list Physical Groups or CAD entity tags. In CAD configurations, `mesh.region_surfaces` and `mesh.boundary_curves` map 2D entity tags, while `mesh.region_volumes` and `mesh.boundary_surfaces` map 3D entity tags; by contrast, `physical_tag` always refers to a Gmsh Physical Group identifier.

```sh
wavesim -c configs/10_cylinder_faran_scattering.yaml --device cpu --write-vtk
wavesim -c configs/14_sphere_3d_faran_scattering.yaml --device cuda --write-vtk
```

Unstructured explicit runs use CPU or CuPy CSR RK4 with fused sparse CUDA Graphs, optional Proposition 2 `rkl2_split` for stiff damping, and optional two-level `LTS-RK4` subcycling via `solver.subcycling` when using `rk4`. In 3D, curved unstructured hexahedral meshes from degree 1 to degree 4 also run on the curved matrix-free Gauss-Lobatto-Legendre (GLL) engine on CPU and CUDA Graphs. Unstructured implicit runs support linear and quadratic elements using Newmark-beta or Chung-Hulbert Generalized-α. Two-dimensional implicit solves use direct factorizations, while 3D implicit solves adapt automatically among direct LU, PCG, Schur MINRES, SPILU-GMRES, and optional AMG on CPU or GPU. Avoid row-sum mass lumping on `Tri6` or `Tet10`; instead, set `lumping: cjt` with `degree: 2` to form bubble-enriched `Tri7` or `Tet15` elements with strictly positive third-order diagonal mass lumping.

Place receivers with `sensors.points` or `sensors.layout` and inspect the saved `.npz` histories in Python. Supported custom layouts are `line`, `circle`, and `arc` in both dimensions, plus `grid` and `sphere` in 3D. Layered 1D dispersion and Lamb-mode plots are skipped for irregular meshes, and wavefield snapshots use `.vtu` and `.pvd` files rather than `.vtr`. Examples 10 and 14 produce transient scattered-plus-incident histories without automatically subtracting a background run; analytical cylinder and sphere Faran helpers live in `wavesimfem.scattering` as separate analysis calls. See the root [README](../README.md#irregular-domains-cad-and-cracks) for a full cracked-plate example and CAD tagging rules.

## Quick start

After installing WaveSimFEM, run the commands below from the repository root to preview a case, solve it on CPU or an NVIDIA GPU, and branch off your own study file. Assign a separate `output.output_dir` to each study and mesh resolution so archived waveforms, resolved settings, and runtime metadata never overwrite earlier results.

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

Pass `--device cuda` to run on an NVIDIA GPU using the matrix-free CUDA engine with CUDA Graphs enabled by default. Add `--step-bound certified` or `--precision single` when you want higher throughput after checking accuracy in double precision. On CPU, `wavesim -c ...` runs directly with NumPy and SciPy. For large structured 3D models on multi-GPU nodes with `mpi4py` installed, pass `--mpi` and optional `--mpi-grid PXxPZ` under `mpiexec` to decompose the horizontal domain across ranks and export `.pvtr` snapshots.

```sh
wavesim -c configs/03_halfspace_steel_rayleigh.yaml --device cuda

# Skip figure generation during batch parameter runs
wavesim -c configs/06_plate_in_halfspaces_immersed_water.yaml \
    --device cuda --no-postprocess --output results_immersed_gpu

# Distributed 3D run across four MPI ranks
mpiexec -n 4 wavesim -c configs/13_immersed_plate_3d_water.yaml --mpi --mpi-grid 2x2 --device cuda
```

## File structure and conventions

Every YAML configuration organizes parameters into clear top-level sections. All numeric values use SI units: meters, seconds, hertz, pascals, and kilograms per cubic meter, with viscous stiffness `Cv` in pascal-seconds. Element counts, Poisson ratios, and CFL factors are dimensionless. Readable unit strings such as `"2 MHz"` or `"3 rad/mm"` are accepted by `mesh.min_frequency`, `mesh.max_frequency`, `sensors.sample_rate`, and postprocessing plot limits. Setting a field to `null` requests its documented default or automatic rule rather than zero or disabled. Command-line flags always override values in the YAML file, and unknown keys or mismatched material fields are rejected before assembly. Refer to [`template.yaml`](template.yaml) for the complete annotated schema.

| Section | Purpose |
| :-- | :-- |
| `solver` | Integration scheme, time-step controls, duration, device, precision, and MPI options |
| `geometry` | Spatial dimension, observation length and width, and lateral sponge widths |
| `structure` | Subdomain stack or custom regions, thicknesses, and material constants |
| `absorbing_boundaries` | Mass- and stiffness-proportional damping weights and sponge profiles |
| `solid_boundaries` | Exterior 3D layered or custom-mesh solid boundary conditions |
| `acoustic_boundaries` | Exterior fluid boundary conditions (`rigid`, `pressure_release`, `radiation`, or 3D `periodic`) |
| `excitation` | Solid or acoustic source type, waveform, frequency, amplitude, footprint, and direction |
| `mesh` | Element counts for layered grids, or mesh source, element order, and sizes for custom meshes |
| `sensors` | Observable, material side, coordinates or array layout, and storage sampling rate |
| `postprocess` | Layered dispersion, Lamb-mode, and wave-characterisation report controls |
| `output` | Output folder, history storage mode, VTK snapshot settings, and figure formats |

## Physical model

The first nine examples (`01`–`08`, `10`) model linear 2D plane-strain elasticity coupled with inviscid scalar-pressure acoustics. The five 3D examples (`11`–`15`) model full linear 3D elasticity coupled with 3D acoustics. Layered stacks are always ordered from bottom to top. Solid-solid interfaces enforce continuous displacement, and solid-fluid interfaces transfer normal traction and normal acceleration while allowing free tangential slip. Solid excitations apply distributed traction or body forces, and fluid excitations apply prescribed pressure, normal acceleration, or volume injection without modeling transducer electronics.

### Geometry and absorbing regions

On structured layered grids, the total propagation length is `Lx = sensing_length + 2 * absorb_length`, with one lateral sponge on each side of the observation region. In 3D layered models, `sensing_width` and `absorb_width` define the transverse span `Lz = sensing_width + 2 * absorb_width` in the same way. For a halfspace, `thickness` is the total finite truncation depth and includes `absorb_depth`, leaving the remaining thickness undamped.

Choose the undamped depth large enough for evanescent modal decay, and make sponges wide enough to damp outgoing waves across the active frequency band. Always test a larger domain at fixed element spacing to separate boundary reflections from mesh discretization error. Automatic sponge weights scale with center frequency, but actual reflection suppression still depends on wavelength, incidence angle, and sponge width.

### Materials

Isotropic solids require density `rho`, Young's modulus `E`, and Poisson ratio `nu`. Anisotropic solids in 2D take six plane-strain Voigt stiffness components ordered by global axes:

```yaml
C: [C11, C12, C16, C22, C26, C66]
```

Example 02 models eight carbon-fiber plies whose plane-strain tensors are obtained from rotated 3D compliances. In 3D, anisotropic solids accept full 6×6 Voigt matrices or 21 upper-triangular stiffness entries following IEEE-176 conventions. An optional `ply_angle_deg` field applies an exact Bond rotation about the vertical y axis, as demonstrated in Example 12.

Viscoelastic solids provide both elastic stiffness `C` and viscous stiffness `Cv` in the same format, producing Kelvin-Voigt attenuation that grows with frequency. Example 05 uses anisotropic viscoelastic tensors for its cortical-bone layer. Acoustic fluids solve the scalar wave equation with bulk modulus `K = rho * c^2` and no shear stiffness. You may define a fluid using `rho` together with `c` (or `c_fluid`), `K`, or `E` and `nu` where the last pair sets the bulk modulus only.

### Fluid formulation and migration

Setting `material_model: fluid` defaults to `fluid_formulation: acoustic`, which solves the inviscid scalar-pressure wave equation without artificial shear. Remove `fluid_shear_reg` from legacy files when switching to pressure acoustics. To reproduce an older regularized elastic fluid run for comparison, select `fluid_formulation: regularized_elastic` explicitly in each fluid region:

```yaml
material_model: fluid
rho: 1000.0
c: 1480.0
fluid_formulation: regularized_elastic
fluid_shear_reg: 1.0e-8       # Artificial shear modulus divided by bulk modulus
```

The legacy regularized formulation keeps displacement unknowns, artificial shear waves, and tangential continuity across solid-fluid interfaces. It can agree closely with inviscid acoustics for converged normal-incidence longitudinal waves, but oblique and interface waves must be verified against independent inviscid analytical references rather than against the legacy approximation.

### Sources and boundary conditions

Every source specifies `excitation.source_kind` and a matching physical amplitude that multiplies the configured Ricker or tone-burst pulse. Acoustic Ricker pulses apply a smooth causal turn-on over the first `0.25 / f_center` seconds so pressure and its first two time derivatives start at zero from rest, while later times and Hann-windowed tone bursts keep their standard shapes.

| `excitation.source_kind` | Amplitude field | Physical meaning |
| :-- | :-- | :-- |
| `traction` | `traction_max` [Pa] | Boundary solid traction directed along `(source_fx, source_fy)` in 2D or `(source_fx, source_fy, source_fz)` in 3D |
| `body_force` | `traction_max` [N/m or N] | Volumetric solid force on irregular meshes |
| `acoustic_pressure` | `source_amplitude` [Pa] | Prescribed compression-positive pressure on an exterior fluid boundary |
| `acoustic_normal_acceleration` | `source_amplitude` [m/s²] | Normal boundary acceleration pointing into the fluid |
| `acoustic_volume` | `source_amplitude` [s⁻²] | Volume forcing term on the right-hand side of `(1/K) p_tt - div((1/rho) grad(p)) = q` |

Volume sources require `source_region` to name a fluid region, where `q` is the time derivative of volumetric injection rate per unit volume. Boundary sources choose `source_boundary` from `top`, `bottom`, `left`, `right`, or `interface`, plus `back` and `front` in 3D. Solid interface traction uses `source_boundary: interface`, `source_y`, and a solid `source_region`. Lateral sources place `source_x` automatically at `0` or `Lx`, and a right-boundary source automatically places the receiver array to its left in increasing x order. On horizontal and interface faces, Gaussian profiles follow `exp(-(x - source_x)^2 / (2 sigma^2))` with `sigma = excitation_width / 3`, and 3D layered models also support circular `piston`, `line_z`, and `uniform` profiles. An `acoustic_pressure` source prescribes pressure on every node of its driven face, so regions far from the pulse footprint behave as pressure release rather than rigid, whereas normal-acceleration faces stay rigid outside the footprint.

Exterior fluid faces are configured through `acoustic_boundaries` using `rigid` by default, `pressure_release`, `radiation`, or `periodic` on paired opposite horizontal faces in 3D. Exterior 3D layered solid faces are configured through `solid_boundaries` using `free`, `fixed`, `roller_x`, `roller_y`, `roller_z`, or `periodic`. Periodic axes in 3D require even element counts, matching periodic settings across opposite faces of every active phase, and zero sponge width along the periodic axis. First-order `radiation` is exact for normal incidence in a homogeneous medium, so enlarge the domain when testing oblique waves. Setting `absorb_length: 0` or `absorb_width: 0` is allowed for acoustic cavities, radiation benchmarks, and bounded or periodic 3D domains.

Set `sensors.observable` to `pressure` or `particle_velocity` in fluids, or `displacement` or `velocity` in solids. Leaving `observable: auto` picks solid displacement or fluid pressure according to the receiver region. At a solid-fluid interface, specify `sensors.region` to select the exact material side, especially for discontinuous particle velocity. Pressure archives store `sensor_data_pressure`, solid displacement stores `sensor_data_x`, `sensor_data_y`, and 3D `sensor_data_z`, and velocity or particle velocity stores `sensor_data_vx`, `sensor_data_vy`, and 3D `sensor_data_vz`. Example 05 drives pressure on the top tissue face and records fluid particle velocity, while Example 06 loads the immersed plate and records solid displacement on the upper plate surface. See Examples [07](07_fluid_acoustic.yaml), [08](08_fluid_solid_acoustic.yaml), and [13](13_immersed_plate_3d_water.yaml), together with `tools/verify_acoustics.py`, for coupled acoustic benchmarks.

### Excitation waveforms

The `ricker` wavelet excites a broad frequency band suited to dispersion and scattering studies, and all bundled examples use it by default. The `tone_burst` waveform produces a Hann-windowed sinusoid lasting `n_cycles / f_center`, such as a 5 µs narrowband pulse for five cycles at 1 MHz. For solid traction loads, the direction vector is normalized internally so `traction_max` sets the resultant peak stress. Normal loading excites flexural and Rayleigh modes effectively, whereas tangential loading increases coupling to extensional and horizontal-shear (SH) modes.

## Numerical resolution

### Fundamental Lamb-mode report

For a free single isotropic plate, enabling `postprocess.lamb_modes: true` runs theory-guided A0 and S0 mode separation, as configured in Example 01. The report writes PNG and PDF figures under `lamb_modes/`: `modal_separation` overlays theoretical Rayleigh-Lamb curves on separated propagation maps, `modal_waveforms` compares tapered input, A0, S0, and residual traces at three interior receivers, and `modal_resolution` plots spatial resolution margins and Nyquist overlap. Numerical reconstructions are saved in `modal_signals.npz`, and `diagnostics.json` records the archived model parameters, mask width, and assigned frequency bins directly from the archive metadata.

Mode separation applies a 10 percent Tukey taper in time and space, then applies compact cosine masks two wavenumber bins wide around the theoretical A0 and S0 branches in both propagation directions. Frequencies where the two masks overlap or approach spatial Nyquist remain unassigned. The sum of A0, S0, and the residual reproduces the tapered input to floating-point precision, and the residual contains higher modes, out-of-band energy, and unassigned bins rather than pure noise. Because Fourier masking is nonlocal, finite-window ringing can create small apparent pre-arrivals, so interpret interior packets carefully and test window sensitivity before reporting modal amplitudes.

```sh
wavesim -c configs/01_plate_aluminum_lamb.yaml \
    --postprocess results_01_plate_aluminum_lamb/sensor_data.npz
```

### Spatial discretisation

Structured 2D examples default to quadratic `Q2` elements, whereas the structured 3D examples use cubic `Q3` collocated GLL spectral elements for lower dispersion at fewer degrees of freedom. Structured layered grids support polynomial degrees 1 through 5 (`Q1`–`Q5`) via `mesh.degree` or `--degree`, and `mesh.quadrature` accepts `auto`, `exact`, or `gll`. Under `auto`, 2D `Q1` and `Q2` use exact Gauss-Legendre quadrature while 2D `Q3`–`Q5` and all 3D structured grids use collocated GLL quadrature. Element counts `nx`, `nz`, and `ny_per_region` always cover the full domain including sponges and halfspace truncations, listed bottom to top.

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
| 11 | 3D Q3 GLL | 44 | 28 | `[2]` | 2.50 mm |
| 12 | 3D Q3 GLL | 32 | 32 | `[1, 1, 1, 1, 1, 1, 1, 1]` | 2.625 mm |
| 13 | 3D Q3 GLL | 32 | 24 | `[6, 2, 6]` | 2.313 mm |

A practical starting resolution for `Q2` is six to ten elements per shortest retained physical wavelength, with enough vertical rows to resolve through-thickness mode shapes; cubic `Q3` and quartic `Q4` GLL elements typically need fewer elements per wavelength for the same phase accuracy. Guided and interface modes can have shorter wavelengths than bulk waves, so verify mesh counts against an independent dispersion curve and refine along every coordinate axis. Element counts are always explicit: changing frequency, degree, or `mesh.min_wavelength` never refines the mesh automatically.

### Time integration

Explicit examples use lumped-mass RK4 with a CFL factor of 0.7 to 0.8 applied to the assembled stiffness and damping stability certificate rather than a simple wave-speed ratio. Halve `CFL` or `dt` to verify temporal convergence. When stiff Kelvin-Voigt viscoelasticity or large `absorbing_boundaries.beta` damping restricts the RK4 step, switch to `solver.integrator: rkl2_split` or pass `--integrator rkl2_split`. This Proposition 2 splitting scheme brackets an undamped wave-RK4 core with RKL2 damping half-steps so the run advances at the undamped wave-speed limit. Note that `rkl2_split` cannot be combined with `solver.subcycling`.

Implicit integration uses consistent-mass Newmark-beta with average-acceleration defaults `beta: 0.25` and `gamma: 0.5`, or Chung-Hulbert Generalized-α when `solver.rho_inf` is set between 0 and 1 with `beta` and `gamma` left `null`. In 3D, implicit solves support polynomial degrees 1 and 2 and select automatically among direct, `PCG`, block-balanced `Schur MINRES`, `SPILU-GMRES`, and optional `AMG` solvers on CPU or GPU. Always compare 40 and 80 steps per period in implicit runs because unconditional stability does not guarantee phase accuracy.

### Frequency band and duration

The sizing parameters `mesh.max_frequency` and `mesh.min_frequency` guide automatic time stepping, arrival-window estimates, and receiver sampling rates without filtering the source or recorded signals. Postprocessing limits likewise control figure axes only. Automatic recording duration combines the source pulse length, estimated travel time, and `solver.time_factor`. Free isotropic plates include an A0-aware speed estimate, whereas layered and fluid-loaded structures use a reference speed that may not bound slow higher modes near cutoffs. Supply `solver.min_group_velocity` from a dispersion calculation or set `solver.duration` explicitly when tracking slow packets, noting that frequency spacing scales as `1 / T` while longer windows cost more steps and can admit late boundary reflections.

## Receiver arrays and output

A uniform line array has aperture equal to `(n_sensors - 1) * sensor_pitch`, giving an approximate wavenumber spacing of `2 * pi / aperture` that zero padding cannot improve physically. Preventing spatial aliasing requires `sensor_pitch` smaller than half the shortest wavelength, and a quarter-wavelength spacing provides extra safety. Verify your array pitch against the shortest excited wavelength because plot limits hide rather than remove aliased modes.

| Configuration group | Aperture | Receiver count | Pitch | Spatial Nyquist |
| :-- | :-- | --: | :-- | :-- |
| Template | 60 mm | 241 | 0.25 mm | 12.57 rad/mm |
| Examples 01, 03, 05, 07 | 200 mm | 401 | 0.50 mm | 6.28 rad/mm |
| Examples 02, 06, 08 | 200 mm | 801 | 0.25 mm | 12.57 rad/mm |
| Example 04 | 400 m | 401 | 1.00 m | 3.14 rad/m |
| Example 11 | 50 mm | 41 | 1.25 mm | 2.51 rad/mm |
| Example 13 | 30 mm | 25 | 1.25 mm | 2.51 rad/mm |

Automatic receiver sampling stores at least ten samples per upper-band period, quantized to integer solver steps without an anti-aliasing filter. Full-field VTK export (`output.write_vtk`) is disabled by default in the examples to keep disk usage small. Set `output.history_storage: disk` when long receiver histories exceed available RAM, keeping in mind that FFT postprocessing still requires memory. Figures use 190 mm width and 10-point text with `output.usetex: false` by default so Matplotlib renders cleanly with its built-in fonts without external LaTeX binaries. Pass `--usetex` or set `output.usetex: true` only when external `latex`, `dvipng`, and Ghostscript rendering is wanted. You can replot any layered archive with new display limits without rerunning the solver:

```sh
wavesim --postprocess results_03_halfspace_steel_rayleigh/sensor_data.npz \
    --f-min "0.5 MHz" --f-max "1.5 MHz"
```

### Wave-characterisation reports

Examples 01 through 08 enable `postprocess.structure_analysis: true`, writing two four-panel reports under `wave_physics/` tailored to the archived structure along with supporting CSV, JSON, and NPZ files. Examples 03 through 06 also enable `wave_characterisation` packet measurements, whereas Example 01 uses the dedicated Lamb-mode report and Example 02 uses dispersion reports. You can toggle `structure_analysis` and `wave_characterisation.enabled` independently, and in 3D waveguides `wave_characterisation` also supports `component: z` and geometric spreading compensation (`spreading_model`: `none`, `2d_body`, `3d_guided`, or `3d_body`).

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
| 01 aluminium plate (disabled) | 0–2 MHz |
| 02 CFRP plate (disabled) | 0–2 MHz |
| 03 steel halfspace | 0.5–1.5 MHz |
| 04 soil over bedrock | 8–25 Hz |
| 05 cortical bone | 0.3–0.8 MHz |
| 06 immersed plate | 0.5–1.5 MHz |

These starting frequency bands aid quick inspection rather than isolating a single guided mode automatically. Report filtering leaves the simulation archive and standard dispersion plots unchanged: setting the band to `null` skips filtering, a zero lower bound applies a low-pass filter, and a positive lower bound applies a band-pass filter strictly below the stored Nyquist frequency. The mean of each record is removed before filtering, and optional `time_window` gating runs after filtering. Re-run the report on an existing archive with `wavesim -c my_case.yaml --postprocess results_case/sensor_data.npz`.

The `characterisation/` folder stores four figure sets (`arrival_velocity`, `pulse_evolution`, `particle_motion`, and `time_frequency`), per-receiver measurements in `receivers.csv`, and fit summaries in `metrics.json`. Arrival times are interpolated from the Hilbert-envelope peak inside the gate, excluding weak, truncated, or split packets. Group velocity is fit by ordinary least squares when at least three valid receivers achieve R-squared of at least 0.9 across a span of at least two stored samples. Apparent attenuation fits log peak amplitude along the propagation direction and reflects interference and geometric spreading unless corrected, not pure material loss. Reports require at least 32 uniform time samples, at least three increasing receiver positions, and gates of at least 16 samples; failed fits are stored as JSON `null`, and full material inversion or confidence intervals belong in dedicated analysis scripts.

## Resource planning

Run `--dry-run` whenever you change geometry, frequency, mesh counts, or receiver settings. Preflight prints element spacing, estimated degrees of freedom, duration, step counts, history size, and memory based on a conservative element-level certificate, while the assembled operator sets the exact final step limit. Treat preflight memory as a planning guide rather than a strict ceiling because sparse fill-in, runtime buffers, and FFT arrays also consume RAM. Measure actual wall time and peak memory on your target hardware using the benchmark scripts:

```sh
python tools/benchmark.py \
    -c configs/template.yaml --output results_template_benchmark

# Tier 3 3D GPU kernel audit, leak check, and throughput gate
python tools/benchmark_3d.py
```

Always point benchmarks at a fresh output folder and separate cold JIT compilation from warm-cache timings.

## Verification workflow

Establish numerical accuracy systematically before publishing or calibrating simulation results. First, define clear acceptance criteria for your target wave modes, frequency band, arrival window, and error tolerances in phase velocity, waveform shape, or attenuation. Second, check temporal convergence by halving `solver.CFL` or doubling implicit `steps_per_period` while holding all physical parameters fixed. Third, refine `nx`, `nz`, and each region entry in `ny_per_region` by a factor of 1.5 to 2 at the tighter time step without moving sources or receivers, and verify errors at the farthest receiver where phase drift accumulates most. Fourth, extend the recording window and vary undamped halfspace depth and sponge widths at fixed mesh spacing to confirm boundary reflections remain below tolerance. Finally, compare converged observables against an independent analytical reference such as Rayleigh-Lamb theory, SH dispersion, Christoffel wave speeds, or Faran scattering, and archive the exact configuration and hardware metadata with your study.

For quick 2D layered checks, the resolution utility compares a refined mesh at half step, the baseline mesh at half step, and the baseline run over an early window across the first nine receivers without amplitude scaling or time shifting. Follow this quick check with full-aperture and full-window convergence tests for production studies.

```sh
python tools/compare_resolution.py \
    --config configs/template.yaml \
    --output results_template_resolution_check \
    --duration 30e-6 --refinement-factor 1.5 --step-factor 0.5
```

## Compatibility

Structured meshes require explicit `mesh.nx`, `mesh.ny_per_region`, and, in 3D, `mesh.nz`; legacy automatic-count keys (`elems_per_wavelength`, `min_elems_x`, and `min_elems_y`) are rejected. Explicit runs always require `solver.CFL` even when `solver.dt` is provided. Use canonical postprocessing limits with unit strings instead of legacy MHz or rad/mm keys. See [`template.yaml`](template.yaml) for supported compatibility aliases.
