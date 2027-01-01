# Changelog

All notable changes are documented here. Versions follow
[Semantic Versioning](https://semver.org/).

## [1.6.1] — 2027-01-01 — Pre-release audit hardening and solver/tooling fixes

### Changed

- **2D Q2 poroelastic CPU default engine (`materials.py`, `solvers.py`)**: `solver.engine: auto` on 2D structured layered poroelastic CPU simulations now resolves consistently to `matrix_free` across both `--dry-run` preflight estimation and live `run_simulation` execution, reducing host RAM by ~10× compared to CSR (with ~16%–20% higher CPU wall time from matrix-free spectral-bound setup). Explicit poroelastic preflight RAM estimates also include element-local Darcy `q` and JKD `zeta` buffers.
- **Exact JKD viscous frequency preservation and `cfg_09` golden refresh (`_poro/model.py`, `tests/golden/`)**: `_JKDRegistry` now retains exact `omega_v` for homogeneous poroelastic regions (up to `max_exact_groups=32`) while keeping 0.05-decade bucketing for graded or high-cardinality regions. Eliminating the +1.46% quantization bias on `configs/09_plate_poroelastic_bone.yaml` shifted the reference waveform by `4.86e-4` relative L-infinity (`< 1e-21` MF-vs-CSR parity); `tests/golden/data/cfg_09_plate_poroelastic_bone.npz` and `tests/golden/manifest.json` were updated accordingly.
- **Unified runtime archive schema, docs accuracy, and Gmsh Q2 reproducibility note (`_poro/{explicit,implicit,mpi_3d}.py`, `meshing.py`, `config_schema.py`, `README.md`, `configs/`)**: Explicit, implicit, and 3D MPI poroelastic solvers now emit `"steps"` (alongside `"n_steps"`) and `"fallbacks"` in `result.runtime` and archived config metadata, matching all non-poroelastic solvers. Documented Gmsh's Q2 `optimize("HighOrder")` run-to-run node nondeterminism (`~1e-12`–`1e-9` m on meshes requiring high-order patch optimization) and the `save_msh_path` / `load_msh` workflow for bit-identical replay (`meshing.py`, `_meshing/{session,extract}.py`). Regenerated `configs/template.yaml` with the unified v1.6 banner, aligned `configs/13_immersed_plate_3d_water.yaml` (`output.quick_plot: false`), updated `.github/SECURITY.md` to `1.6.x`, and clarified automatic poroelastic leapfrog-CN selection, `output.figure_formats`, Example 11, and 2D/3D `compare_resolution.py` across `README.md` and `configs/README.md`.

### Fixed

- **Poroelastic solvers, physics, MPI, and PyTorch autograd (`_poro/*`, `solvers.py`, `_materials/*`)**:
  - **Directional anisotropic-pore radiation admittance (`_poro/model.py`, `_poro/autograd.py`)**: replaced isotropic `1/sqrt(m_biot * M)` with exact directional `Y(n) = sqrt((n^T m^{-1} n) / M)` on 2D/3D structured faces and unstructured facets (isotropic pores stay bit-identical; normal-incidence spurious reflection drops from 32.6% to 0.73% on `alpha=[1, 4]` and from 12.0% to 1.25% on 45°-rotated 3D pores, with matching forward/adjoint parity).
  - **3D poroelastic `Cv` orientation and pore anisotropy detection (`_poro/physics.py`)**: resolved 3D `orientation_R` before rotating `Cv` on isotropic-frame poroelastic regions, added rotated pore-tensor mirror-symmetry checks, scale-invariant pore anisotropy / isotropic-Voigt detection, graded `Lv`/`m_pore` endpoint & omitted `k0`/`Rf` guards, and positional key priority in `resolve_pore_interface_spec` for duplicate layer names.
  - **CUDA cuBLAS crash, duplicate names, and fail-loud Cholesky (`_poro/autograd.py`)**: fixed deterministic CUDA `CUBLAS_STATUS_INVALID_VALUE` failure when CuPy initializes CUDA before PyTorch by replacing `torch.sparse.mm` backward and `torch.linalg.solve` with cuBLAS-free O(nnz)-backward `_SpMMVecFn` and batched `_cholesky_spd_t` (which raises `LinAlgError` loudly on non-SPD, singular, or non-finite inputs); switched layered solid/fluid/sensor/radiation maps to positional indexing for duplicate layer names and hardened delegate init, 1D waveform checks, 2D anisotropic SO(2)-invariant `Kb`/`alpha_B` parity, linear Voigt `Kb(x)` graded basis, and gas-JCA thermal group matching.
  - **MPI deadlocks, FP32 cancellation, VTK finiteness, and implicit/preflight hardening (`_poro/{explicit,implicit,mpi_3d,model}.py`, `solvers.py`, `_materials/*`)**: fixed 3D MPI deadlock on `px >= 3` or `pz >= 3` with edge-only stiffness sponges and synced post-halo seam forcing and FP32 errors across ranks; eliminated FP32 catastrophic cancellation in JKD and gas-JCA thermal Crank-Nicolson poles (`a_k`, `b_k` computed in float64), removed dead FP32 JKD pole casts, and added `_invert_spd_batch` SPD/FP32 checks, float64 membrane `wk` and spectral bounds, and strict `engine`/`CFL`/`dt`/`precision` guards; separated unstructured `pore_boundaries` vs `acoustic_boundaries` (stopping radiation `D_p_diag` double-counting), filtered unstructured traction `adj_s == -1`, added pre-VTK finiteness checks in explicit/implicit solvers, passed 3D `solid_coords` to AMG and skipped unnecessary GPU probing in poro implicit, and aligned preflight `pore_interfaces` / viscoelastic `Cv_mat` / GLL bounds.
- **2D/3D matrix-free, curved-hex, and MPI engines (`matrix_free/**`, `tools/hpc_validate.py`)**:
  - **Duplicate solid layer names (`matrix_free/model.py`, `matrix_free/model_3d.py`)**: replaced name-keyed region dicts with positional face-aware filtering so duplicate-name stacks (e.g. `[steel, core, steel]`) place boundary and interface tractions accurately.
  - Rejected Biot poroelastic configurations explicitly in 2D/3D structured, MPI, and curved-hex matrix-free builders; fixed `rkl2_split` phantom `+h0` forcing when `s_fluid=0` on damped fluids across 2D, 3D, and UHex3D CPU/CUDA; clamped `report_every <= 0` and `target_snapshots` across runners; added 2D/3D pre-VTK finiteness guards, 2D CUDA CD2 single-step finiteness checking, 2D CUDA GLL `device_context` guards, checked FP32 cast overflow guards, and 3D/UHex `cp.cuda.Device(device_id)` compile/lookup with post-H2D stream sync.
  - Fixed 3D matrix-free adjoint periodic `make_acoustic_point_load` seam wrapping, partial `load_u` override fallback, `has_pres_field` + `load_p0` rejection, per-face radiation detection from `model.rad_*_diag`, and init validation.
  - Hardened `LocalMPIComm` collective buffer isolation, NaN min/max, root checks, and C-contiguous `Gatherv` validation; moved real-MPI GPU selection and VTK `mkdir`/`__exit__` under abort guards; fixed `UCX_TLS` positive allow-lists and list-level negation parsing, `tools/hpc_validate.py` `--local-test` / `mpi4py` / `--abort-timeout`, curved-hex exact Nanson face signs, `p >= 3` shared-face mismatch and non-manifold interface `MeshError` guards, `region_name_to_tag` lookup, and MPI VTK float32 overflow / `compression_level` checks.
- **Core CSR, LTS, implicit, and unstructured operators (`gpu/*`, `_sparse/*`, `_unstructured/*`, `lts.py`, `implicit*.py`, `numerics.py`)**:
  - Fixed 2D stacked-fluid `particle_velocity` sensor fallback (`<` vs `<=` row ownership), per-row 3D multi-fluid radiation masking in `assemble_region_basis_3d`, `preconditioned_minres` singular breakdown (`gamma <= 1e-300`) NaN guard, CSR RKL2 `initial_p` validation + `s_p >= 3` `h0` gate + CUDA Graph `n_samples > 1` warmup, upfront FP32 source/prescribed table overflow checks across CSR RK4/RKL2/LTS, and `NaN` operator rejection in spectral-bound helpers plus float64 sliced `csr_row_abs_sums`.
  - Accepted canonical string `device` and rejected `dt=0.0` in `solve_implicit`, fixed false 2D implicit CPU fallback logs on CUDA, validated `subcycling` and mass positivity in `lts.py`/`csr_lts.py`, rejected nonconforming 3D P2+ facets and collapsed cells / degenerate 2D facets with `MeshError`, supported mixed host/device arrays in `check_arrays_finite_gpu`, enforced integer-only `validate_rkl2_stages`, and accepted `np.integer` (promoted to Python `int`) in `check_grid_index_bounds`.
- **Frontend, device, meshing, storage, and autograd (`device.py`, `config*.py`, `spec.py`, `geometry_spec.py`, `storage.py`, `sources.py`, `autograd.py`, `_meshing/*`, `_autograd/*`)**:
  - **CuPy first-initialization race and pip-wheel warning (`device.py`)**: serialized `is_cupy_available()` under `_CUPY_PROBE_LOCK` to prevent concurrent threads (e.g. `run_local_mpi_3d`) from raising spurious `DeviceUnavailableError` during first CUDA initialization, and narrowly filtered CuPy's Windows pip-wheel `"CUDA path could not be detected."` `UserWarning` only when `CUDA_PATH` is unset and pip-wheel DLL directories are registered.
  - Fixed 2D duplicate-layer sensor resolution by `(y_bot, y_top)` bounds, `.npy`/non-string YAML/bool archive guards in `storage.py`, atomic `.msh` writes in `_meshing/session.py`, parametric `null`/default-geometry/crack/3D-notch/dimension guards, Ricker large-finite-time overflow (`|x| > 28` cutoff), unstructured profile/orientation/observable validation, `_UnionCSRBuilder` duplicate CSR summation, and hoisted `DifferentiableWaveSolver` argument checks (covering poroelastic delegation) plus 3D `sp_g` zero-init and CUDA upload sync.
- **Postprocessing, scattering, and VTK (`structure_analysis.py`, `scattering.py`, `characterisation*.py`, `vtk_export.py`, `analysis.py`, `lamb.py`, `wave_reports.py`, `_plotting.py`, `_publishing.py`)**:
  - **Duplicate-name YAML replay and legend labels (`_publishing.py`, `structure_analysis.py`, `wave_reports.py`)**: preserved user `cfg["sensor_region"]` in `publish_simulation_result` (preventing replay failures on duplicate-name and 3D multi-region runs while keeping `archive["sensor_region"]`), preserved spatial `dimension` in `structure_analysis.py` for 3D configs, and emitted 1-based `region_index` on constituent curves so duplicate-layer legends label `(1)` vs `(3)` accurately.
  - Fixed subnormal pre-arrival envelope overflow in `characterisation.py:_peak_measurements` (`-inf` `metrics.json` crash on `configs/03_halfspace_steel_rayleigh.yaml`) and computed spreading-compensated attenuation in log space (`characterisation.py`, `characterisation_plots.py`).
  - Hardened 2D/3D Faran and rigid-sphere scattering with pole-free `(c, b)` elastic minors, 32-term continued-fraction Bessel ratios preserving exact `j_n` poles, unified exponentially scaled `jve`/`hankel1e` complex-frequency ratios, and empty `sensor_coords` validation.
  - Fixed zero-copy `_encode_zlib_base64` on multi-dimensional empty arrays, added O(1) float32 overflow and `compression_level` guards in `vtk_export.py`, serialized `save_figure` under `PLOT_LOCK`, added scale-invariant RMS/dB/component guards (`lamb.py`, `analysis.py`, `wave_reports.py`), guarded `times` uniformity in `_publishing.py`, and fixed empty/non-finite `robust_limit` in `_plotting.py`.
- **CI, packaging, and release tooling (`.github/workflows/*`, `tools/*`, `MANIFEST.in`, `pyproject.toml`, `.gitignore`, `.pre-commit-config.yaml`)**:
  - Fixed `tests.yml`/`release.yml` release-only job gating (`workflow_call.inputs.release`), PR-only concurrency cancellation, SBOM `env: RELEASE_VERSION`, and all four BLAS thread env pins (`OMP`, `OPENBLAS`, `MKL`, `NUMEXPR` = `1`) across CI jobs.
  - Fixed `tools/smoke_installed.py` to verify `--device cuda:999` against a real generated config, isolated notebook `TMP`/`TEMP`/`TMPDIR` and CRLF YAML regex in `tools/full_suite.py:run_docs_check`, fixed `tools/check_release.py` Gate G15 `pytest.failures` checking and added README BibTeX version synchronization, fixed `tools/benchmark_3d.py` `preflight_estimate(..., rank=1)` and `_compile_uhex_3d_module` import, updated `benchmark_matrix_free.py` `NullFormatter` and `compare_resolution.py` `Path` handling, added case `09` to `tools/preview_structure_reports.py`, added `.hypothesis/` hygiene and `MANIFEST.in` excludes, and scoped bare `mypy` to `src/wavesimfem`.

### Performance

- Replaced `torch.sparse.mm` with pre-coalesced `_CombinedSparseCOO` in `_poro/autograd.py:_SpMMVecFn` (`is_coalesced=True`), cutting sparse poroelastic autograd SpMV overhead by ~2.4×–3.6× alongside a ~25× CUDA VRAM reduction, and fused stiffness-sponge strain contraction (`eps_u + beta_sp * gsp * eps_v`) plus cached `_sensor_freg_t`, cutting 2D poroelastic stiffness-sponge autograd CPU time by **~20%** (`-19.8%`) and baseline 2D poroelastic CUDA autograd by ~7.6% (vs `v1.6.0`).
- Switched `vtk_export.py:_encode_zlib_base64` to zero-copy `uint8` memoryviews, hoisted homogeneous JKD/thermal registry lookups in `_poro/model.py`, skipped unused per-step velocity allocations in 3D CPU CD2, and removed dead `gamma_D` power-iteration spins when free-DOF damping vanishes.
- Interleaved A/B CPU/CUDA verification across 29 representative benchmarks against `v1.6.0` confirmed zero >3% hot-loop regressions.

### Tests

- Added regression coverage across every audited area (including `tests/solvers/test_poro_explicit_autograd_mpi.py`), expanded `-m ci` coverage for `lamb.py`, `matrix_free/_adjoint/cell_field.py`, `_mpi/vtk.py`, and `_uhex/{cpu,mesh}.py`, enforced strict distinct-`h` validation in `tests/verification/oracles/_helpers.py`, eliminated IEEE-754 duration-step rounding flakes in `tests/verification/parity/_runner.py`, and hardened CUDA test discovery (`ensure_cuda_dll_directories` / `DeviceUnavailableError`), `@pytest.mark.gpu` marker isolation, and `sys.modules` cleanup in `test_benchmark_tool.py`.

## [1.6.0] — 2026-12-28 — Biot-JKD/JCA poroelasticity and production audit hardening

### Added

**2D and 3D Biot-JKD/JCA poroelastic wave modeling.** WaveSimFEM now models coupled Biot poroelastic media (`material_model: poroelastic`) with elastic, anisotropic, Kelvin-Voigt viscoelastic, and inviscid acoustic subdomains. Structured layered grids support spectral elements from `Q1` through `Q5` on CPU and CUDA. Unstructured Gmsh and CAD meshes support linear and quadratic triangles, quadrilaterals, tetrahedra, and hexahedra up to `Hex125`, paired with implicit Newmark and Generalized-α solvers, multi-rank 3D MPI, and PyTorch inversion. Poroelastic regions accept isotropic, anisotropic, or functionally graded properties. Passive diffusive-pole expansions capture Johnson-Koplik-Dashen (JKD) viscous tortuosity and Johnson-Champoux-Allard (JCA) thermal relaxation across wide frequency bands.

**Pore boundaries, excitations, observables, and bone benchmark.** Exterior pore faces accept `sealed`, `open`, `radiation`, and 3D `periodic` settings through `pore_boundaries`. Internal interfaces enforce Deresiewicz-Skalak `open`, `sealed`, or `imperfect` drainage with conductance `kappa_s` through `pore_interfaces`. New source kinds add `pore_pressure`, `pore_flux`, and `pore_volume` drives, and receivers can record `darcy_velocity` in `sensor_data_qx`, `sensor_data_qy`, and `sensor_data_qz`. Public `DifferentiableWaveSolver.forward()` now exposes `porosity_scale`, `tortuosity_scale`, and `grain_bulk_scale` sensitivities. The bundled `configs/09_plate_poroelastic_bone.yaml` case models fast P1, slow P2, and shear guided waves in a 10 mm water-saturated cancellous bone plate, verified by the frozen `cfg_09_plate_poroelastic_bone.npz` golden archive.

### Changed

**Unified framework title and Tier-1 poroelastic speedups.** Package metadata, citation records, CLI help text, and documentation now share the title *"WaveSimFEM: A differentiable, GPU-accelerated finite and spectral element framework for coupled acoustic, viscoelastic, and poroelastic wave modeling"*. Inside the explicit poroelastic solver, single-pass effective strain assembly, a dedicated isotropic Lamé path, in-place JKD pole updates, and batched GPU sensor recording accelerate time stepping. On the baseline bone benchmark, single-thread CPU wall time drops by 2.18× while large-grid GPU VRAM drops by 24% to 40%. Unstructured PyTorch autograd replaces per-step GPU-to-CPU boolean syncs with host flags and pre-combined sparse Voigt operators, and 3D MPI exchanges use face-only solid halo slices with preallocated pressure scratch buffers.

### Fixed

**Poroelastic physics, discretization, and numerical stability hardening.** Fixed 3D `Tet15` face-centroid reference coordinates, added positive HRZ boundary mass lumping on curved `Tet10` facets, and implemented `Hex64` and `Hex125` nodal derivatives. Local per-vertex open-face splitting replaces global region-tag union-find so three-region cycles preserve sealed and imperfect pore interfaces without self-pairs. Corrected 3D periodic MPI seam sampling for Darcy velocity and periodic source wrapping, plus 3D `back` and `front` boundary excitations. Anisotropic Biot bulk-speed mode tracking now uses dimensionless energy partitions, and graded poroelastic regions evaluate `sensor_phi` and radiation admittance at true spatial coordinates. Stability bounds in `compute_stability_bounds()` run in float64 with `S_up`-symmetric power iteration, while scale-normalized block inverses prevent single-precision overflow and determinant underflow.

**Implicit Generalized-α, MPI storage, autograd parity, and publishing fixes.** Implemented full Chung-Hulbert `alpha_m` and `alpha_f` weighting, consistent initial accelerations, and iterative Krylov solver dispatch (`gmres` and `minres`) in `_poro/implicit.py`. Fixed 3D MPI crashes under ALID sponges and viscoelastic frame damping, and switched MPI `HistoryStore("disk")` reduction to chunked transfers that keep rank-0 memory maps intact. Imperfect membrane updates now project Dirichlet-constrained corners and solve multi-pair triple junctions consistently across explicit, MPI, and autograd engines. Resolved structured multi-group gas-JCA initialization, thermal mass partitioning, unstructured graded parity, differentiable radiation admittance, and stability-box guards in `_poro/autograd.py`. Publishing and postprocessing updates add `darcy_velocity` units, quick-plot selection, `q`-symbol labels, packet characterisation, and Biot arrival-speed guides in `plot_full_analysis`. Validation and tooling fixes harden 3D periodic pore boundaries, pore-source checks, explicit integrator and MPI VTK guards, Windows `os.chmod` and `WinDLL` calls, and GPU plus poroelastic smoke checks in `tools/smoke_installed.py`.

## [1.5.5] — 2026-12-27

### Added

**Clearer domain exceptions and typed data helpers.** WaveSimFEM now exports a dedicated exception hierarchy at the top level: `WaveSimFEMError`, `ConfigError`, `MeshError`, `StabilityBoundError`, `ConvergenceError`, `NonFiniteStateError`, `BackendUnavailableError`, and `MPIError`. Each class inherits from the standard Python exception it replaces, so existing `ValueError`, `RuntimeError`, `FloatingPointError`, and `ImportError` handlers continue to work without modification. Missing optional packages now report the exact `pip install "wavesimfem[...]"` command needed to enable them. For postprocessing and archive loading, `read_archive` and `ArchiveRecord` provide a single validated reader for both 2D and 3D `sensor_data.npz` files, and `measure_packets(..., as_record=True)` returns a typed `wavesimfem.characterisation.PacketRecord` instead of a variable-length tuple.

**CLI status inspection, 3D elasticity AMG, and runtime diagnostics.** Running `wavesim --version --verbose` prints the current feature status table together with the optional backends detected in the active environment. For large 3D implicit elasticity problems with `wavesimfem[amg]` installed, the preconditioner now uses block-sparse smoothed-aggregation algebraic multigrid with rigid-body near-nullspace modes to accelerate iterative solves. Every explicit, implicit, curved-hex, and MPI result also exposes `result.runtime["fallbacks"]` so any automatic solver escalation or CUDA Graph fallback is visible to callers rather than hidden. Distributed MPI runs now also support disk-backed receiver history storage via `history_store`.

### Changed

**Faster 3D CPU stepping, curved-hex bounds, and lower MPI memory.** Vectorizing the 3D structured matrix-free CPU kernels with cached tensor contraction tables speeds up quadratic CPU runs by roughly 4× and quartic CPU runs by more than 12×. On curved 3D hexahedral meshes, a compact corner-bitmask coloring algorithm reduces mesh coloring time and memory substantially, while local element Rayleigh-quotient bounds tighten automatic explicit time steps on curved geometries without sacrificing stability. Distributed 3D MPI runs now gather receiver histories onto rank 0 using typed buffer transfers instead of duplicating global histories across every rank. GPU sparse matrix-vector products now use a deterministic kernel so repeated GPU sparse simulations and gradient checks reproduce identically bit for bit.

**Stricter validation and documented physical conventions.** Existing valid configurations and archives from `v1.4.0` and `v1.5.0` remain compatible, while typos, out-of-range dimensions, non-finite inputs, and incompatible solver or boundary combinations now fail early with clear error messages before mesh assembly. In 3D anisotropic models, `orientation_deg` and `bunge_zxz_rotation_matrix` apply the active crystal-to-lab Bunge ZXZ convention, and stiffness tensors undergo scale-invariant symmetry and positive-definiteness checks. In 3D wave spectra, `polarization_spectrum_3d` separates real-part rectilinearity from complex degree of polarization and returns `NaN` in silent bins, while `slowness_spectrum_3d` returns `NaN` peaks on constant records and rejects zero-aperture arrays. Implicit iterative solvers now raise `ConvergenceError` when Krylov iterations fail to converge instead of silently accepting loose residuals.

### Deprecated

Several legacy option names and return shapes remain supported for backward compatibility and will be removed in a future minor release. YAML `output.write_vtx` and CLI `--write-vtx` emit a deprecation warning and map to `output.write_vtk` and `--write-vtk`. Calling `measure_packets` with a `uz` component and `as_record=False` emits a deprecation warning for its 6-tuple return; pass `as_record=True` to receive a `PacketRecord`. Legacy dispersion plot-limit keys including `f_min_disp_MHz`, `f_max_disp_MHz`, `k_min_disp`, and `k_max_disp` map to the unit-aware keys `f_min`, `f_max`, `k_min`, and `k_max`. The legacy alias `step_bound: lanczos` maps to `certified`, and `resolve_and_apply_config` remains an alias for `parse_and_resolve_config`.

### Fixed

**Solver stability, fault handling, and large-grid safety.** Coupled implicit Krylov solvers now floor block convergence tolerances above float64 roundoff so zero-forcing blocks do not trigger false stalls, and preconditioned conjugate gradient iterations guard against breakdown mid-loop. Dry-run configuration validation now rejects invalid 3D `acoustic_volume` piston sources and out-of-bounds lateral `source_y` positions up front. Curved-hex CUDA Graph capture enforces node limits, cleans up cleanly on capture errors, and logs a warning before falling back to direct kernel launches. Single-rank failures in multi-rank MPI runs now abort waiting peer ranks cleanly instead of hanging, while mid-run finiteness checks inside 3D MPI and 3D adjoint loops catch divergence early. Finally, 2D CUDA kernel linear offsets now use 64-bit indexing and host-side checks reject grids whose index products would overflow before memory allocation.

**Production audit remediation (meshing, physics, GPU determinism, postprocessing, and release hardening).** Fixed positional region assignment on 2D and 3D `plate_with_defect` inclusion meshes so materials always bind by region name, added interior Gauss-point Jacobian validation for curved high-order elements (including curved hexahedra), and added T-junction nonconforming mesh rejection. Unified `acoustic_volume` and `body_force` amplitude normalization and provenance units across structured, unstructured, and curved-hex builders while rejecting unsupported `piston` profiles consistently. Replaced cross-block `atomicAdd` reductions in GPU `fluid_energy` kernels with deterministic two-pass per-block reductions, fixed batched 2D GPU sweep quadrature compatibility and sequential fallback, hardened VTK snapshot export with atomic writes and pre-write finiteness checks, and fixed quiet-mode CUDA progress-loop synchronization storms. Fixed 3D `particle_motion` `component="z"` handling, 1D-array rejection in `slowness_spectrum_3d`, 2D Faran cylinder scattering parity with 3D safeguards, high-$kH$ conditioning in `tools/acoustic_reference.py`, and 3D support in `tools/compare_resolution.py`. Hardened release/QA tooling (`MANIFEST.in` sdist completeness, isolated CycloneDX SBOM generation, `.gitattributes` LF normalization, single-thread BLAS pinning in benchmark/golden harnesses, strict `@pytest.mark.gpu` marker isolation, and fail-closed Gate G6/G8/G15 checks).

## [1.5.0] — 2026-12-24 — Production 3D Coupled Acoustic-Elastic Wave Simulation

### Added

WaveSimFEM 1.5.0 adds full three-dimensional coupled acoustic-elastic wave simulation alongside all existing 2D workflows. Every 3D engine integrates directly into the standard YAML schema, Python API, and `wavesim` command-line interface without breaking 2D configurations or archives.

**3D elasticity, configuration schema, and Archive Schema v2.** The new `constitutive_3d.py` module implements full 6×6 Voigt linear elasticity and Kelvin-Voigt viscoelasticity following IEEE-176 conventions. It also provides exact Bond matrix rotations for anisotropic plies, analytical Mandel wave-speed bounds, mirror-symmetry checks, and a Christoffel wave-speed solver. Configuration and CLI updates in `config.py`, `cli.py`, and `_publishing.py` add `geometry.dimension: 3`, transverse `sensing_width` and `absorb_width`, and `mesh.nz`. They also add six-face solid and fluid boundaries including `roller_z` and even-element `periodic` axes, 3D sensor layouts, 3D preflight sizing, and Archive Schema v2 storing 3D coordinates and z-axis wavefield components.

**Structured 3D collocated GLL matrix-free engine.** New modules under `matrix_free/` (`model_3d.py`, `bounds_3d.py`, `cpu_3d.py`, `cuda_3d.py`, and `kernels/_sem_gll_3d.py`) solve coupled 3D layered waveguides across polynomial degrees 1 through 5. Supported integrators include certified Proposition 1 `rk4`, Jury-certified 3D `central_diff`, two-level horizontal-slab `LTS-RK4`, and Proposition 2 `rkl2_split`. Deterministic eight-color CUDA kernels run without atomics using multi-step CUDA Graphs in double and single precision. They match pure-NumPy CPU and 3D Kronecker CSR operators to better than 1e-12 while exporting native ParaView `.vtr` files in `slices`, `surface`, or `volume` mode.

**Unstructured 3D Gmsh, CAD, cracks, and curved high-order hex engine.** Extensions to `meshing.py`, `geometry_spec.py`, `unstructured_ops_3d.py`, and `vtk_export.py` add standalone 3D Gmsh meshing and 3D STEP, IGES, and BREP CAD import. They also support embedded zero-thickness penny and planar cracks through Gmsh `Plugin(Crack)` and parametric 3D builders for spheres in fluid, cracked plates, and cavities. Isoparametric 3D CSR assembly supports linear and quadratic tetrahedra and hexahedra plus bubble-enriched `Tet15` elements with closed-form Cohen-Joly-Tordjman mass lumping, together with spherical and box sponges, CSR `LTS-RK4`, fused sparse CUDA Graphs, and native `.vtu` export. In addition, `matrix_free/unstructured_hex3d.py` adds a curved matrix-free GLL CUDA and CPU engine for 3D hexahedra up to degree 4 with greedy vertex-disjoint coloring, CUDA Graphs for `rk4` and `rkl2_split`, and exact GLL-to-equidistant resampling for VTK cell type 72.

**Adaptive 3D implicit Newmark and Generalized-α solver.** New preconditioners in `implicit_precond.py` extend `implicit.py` and `solvers.py` to consistent-mass 3D implicit runs at degrees 1 and 2 on CPU and GPU. The solver chooses automatically among direct LU, nodal 3×3 block-Jacobi PCG for pure solids, and block-balanced Schur-complement MINRES for coupled fluid-solid problems. It escalates automatically to block-triangular SPILU-GMRES when Krylov iterations exceed 80, and supports optional algebraic multigrid via `wavesimfem[amg]`.

**3D differentiable wave solver and zero-CSR matrix-free 3D GLL adjoint.** `DifferentiableWaveSolver` in `autograd.py` now supports 3D structured and unstructured explicit RK4 models with scalar, isotropic, and full 21-component Voigt sensitivities on CPU and zero-copy CUDA DLPack. For structured 3D grids, `matrix_free/adjoint_3d.py` provides a zero-CSR matrix-free GLL adjoint across degrees 1 through 5 with custom zero-spill CUDA sensitivity kernels. Setting `backend="auto"` activates the matrix-free adjoint automatically for 3D Q3–Q5 models, keeping forward-plus-backward GPU memory under 512 MB beyond 500,000 DOFs.

**Multi-GPU CUDA-aware MPI 3D Cartesian decomposition.** The new `matrix_free/mpi_3d.py` engine decomposes structured 3D grids across horizontal process grids with strictly `O(N_global / P)` memory per rank, supporting both `rk4` and `rkl2_split` on CPU and CUDA. Exact shared-seam GLL masses and two-pass additive halo exchanges preserve `< 1e-12` single-rank parity across corner edges and periodic wrap boundaries, while `ParallelStructuredVTKWriter` exports native ParaView `.pvtr` and per-rank `.vtr` collections. CLI integration adds `--mpi`, `--mpi-grid`, `solver.mpi_grid`, `solver.cuda_aware_mpi`, and the `wavesimfem[mpi]` optional extra, alongside an in-process `LocalMPIComm` for single-node multi-rank verification.

**3D analytical oracles, postprocessing, examples, and V&V tooling.** Exact cancellation-free 3D Faran elastic and rigid sphere scattering functions were added to `scattering.py`. Postprocessing modules now include exact SH plate dispersion in `lamb.py`, 3D-FFT slowness beamforming and 3×3 polarization coherency in `wave_spectra.py`, and spreading-compensated 3D attenuation in `characterisation.py`. Five turnkey 3D examples from `configs/11` to `configs/15` ship alongside the automated verification harnesses `tools/verify_3d_suite.py` and `tools/benchmark_3d.py`.

### Fixed

O-grid `Hex27` sphere meshes in `meshing.py` now size tangential subdivisions against both the sphere boundary and the active fluid annulus so outer shells stay well resolved. Gmsh Bezier high-order optimization is restricted to degree 2 so curved `Hex64` and `Hex125` meshes build in roughly 0.1 s with verified positive Jacobians. Custom-mesh banners and labels in `reporting.py` and `structure_analysis.py` now report the true spatial dimension rather than assuming 2D.

### Verification

All release checks passed on Windows x86_64 with Python 3.11.15 and an NVIDIA GeForce RTX 3060 Ti GPU with 8 GB memory. The environment used NumPy 2.4.4, SciPy 1.17.1, Gmsh 4.15.2, CuPy 14.2.0, and PyTorch 2.11.0. Static checks (`ruff check` and `ruff format --check`), fresh-process submodule/export imports, wheel and sdist builds, `twine check --strict`, `tools/smoke_installed.py` (2D + 3D), and `tools/check_release.py --tag v1.5.0` all exited cleanly across 135 files.

| Verification Gate | Verified Result |
| :-- | :-- |
| Full 2D + 3D pytest suite (incl. slow & GPU) | 1,453 passed, 4 platform-skipped, 0 failed |
| Tier 0 3D algebraic, VTK, and Faran unitarity invariants | 28/28 passed (`< 1e-14` unitarity) |
| Tier 1 3D parity (structured, curved hex, implicit, adjoint, MPI, SH) | All passed (`< 1e-12` CPU/GPU/MPI parity) |
| Tier 2 slow analytical physics benchmarks & 3D examples | 14/14 passed (`< 1.5%` Faran `Tet15` & `Hex27`, `< 1%` CFRP slowness, `< 2%` attenuation) |
| Tier 3 GPU kernel audit (Q1–Q5 structured & adjoint, Q1–Q4 curved hex) | 0 B register spills, `<= 6.00 KB` FP64 shared memory |
| Tier 3 CUDA-Graph leak check (5,000 Q4 steps) | 0 B memory delta (2.68 s) |
| Tier 3 Q4 throughput (334,611 DOFs, RTX 3060 Ti) | 1.848 ms/RK4-step FP64 (18.9 MB VRAM); 0.484 ms/RK4-step FP32 (9.5 MB VRAM) |

## [1.4.0] — 2026-12-22 — High-order GLL spectral elements (Q1–Q5), Proposition 2 RKL2-split, Generalized-α

### Added

- **Structured collocated GLL spectral elements `Q1–Q5` (`mesh.degree: 1..5`, `mesh.quadrature: auto | exact | gll`, CLI `--degree`, `--quadrature`)**:
  - `quadrature: auto` preserves bit-identical exact Gauss–Legendre `Q1/Q2` behavior and activates collocated Gauss–Lobatto–Legendre (GLL) spectral quadrature for `Q3–Q5` (explicit `quadrature: gll` also supported on `Q1/Q2`).
  - Deterministic 4-color node-per-thread batched-cell CUDA kernels (`matrix_free/kernels/_sem_gll.py`) with full CUDA Graph capture for `rk4`, `central_diff`, horizontal-slab `LTS-RK4`, and `rkl2_split` across FP64 and FP32, matching pure-NumPy CPU and Kronecker CSR assembly (`sparse_ops.py`, including `assemble_region_basis`) to `< 1e-12`.
  - Exact non-equidistant GLL nodal coordinates propagated through `node_coordinates`, `pres_field` Dirichlet lifting, and ParaView `.vtr` export, together with exact GLL element/Gershgorin/Slab-LTS stability certification across all interior offsets `1..p-1`.
- **Proposition 2 monotonic pressure-impulse `Strang(RKL2, Wave-RK4, RKL2)` (`solver.integrator: rkl2_split`, CLI `--integrator rkl2_split`)**:
  - Decouples stiff Kelvin–Voigt viscoelastic and stiffness-proportional sponge damping from the wave-speed CFL limit via odd-stage ($s \ge 3$) Meyer–Balsara–Aslam RKL2 damping half-steps bracketing an undamped coupled pressure-impulse Wave-RK4 core (`numerics.py`).
  - Implemented across Matrix-Free CPU/CUDA Graphs (`exact` and `gll`) and CSR CPU/CUDA Graphs (structured and unstructured meshes), supporting all four `source_kind`s (with 4-point Gauss–Legendre half-step integrated fluid forcing), all four sensor observables, `fluid_energy`, and exact $\mathbf{H}_0$ initialization for nonzero `initial_p`.
- **Implicit Chung–Hulbert Generalized-$\alpha$ (`solver.rho_inf: null | [0, 1]`, CLI `--rho-inf`)**:
  - Adds tunable high-frequency numerical dissipation to `ImplicitNewmarkStepper` and `solve_implicit` while keeping `rho_inf: null` bit-identical (`0.0` diff) to classic consistent-mass Newmark-$\beta$, with symmetric equilibrated coupled factorization, exact $t + (1 - \alpha_f)\Delta t$ forcing, and exact nodal $t_{n+1}$ `acoustic_pressure` boundary evaluation.

### Fixed

- Guarded `DifferentiableWaveSolver` against non-`rk4` / implicit configurations with a clear `ValueError`, normalized `initial_p` inputs in Matrix-Free executors to accept both full-grid and free-DOF arrays with strict `free_p_mask` enforcement, and eliminated `__restrict__` pointer-aliasing UB on the final stage of GPU RKL2 kernels.

### Verification

- Verified locally on Windows x86_64 with NVIDIA RTX 3060 Ti (CuPy 14.2 + PyTorch + Gmsh): `ruff check` & `ruff format --check` clean (111 files), `tools/check_release.py --tag v1.4.0` clean, `python -m build` + `twine check --strict` clean, and full test suite green (`1,191 passed, 4 skipped, 0 failed`), including 57 new tests in `test_high_order_sem.py`, `test_rkl2_split.py`, and `test_generalized_alpha.py`.
- Local RTX 3060 Ti benchmarks confirmed 3.37× wall-time speedup and 4.8× DOF reduction for `Q4 GLL` vs `Q2 exact` at ~0.11% waveform error, 2.60× speedup for `Q4 GLL + Slab LTS` on Case-08-scale coupled fluid–solid models, 4–18× speedups for `rkl2_split` under stiff damping, and >1,200× Nyquist ringing suppression at `rho_inf=0.5`.

## [1.3.1] — 2026-12-22 — PyTorch 2.x / CuPy 14 CUDA stream compatibility

### Fixed

- **`DifferentiableWaveSolver` CUDA stream interoperability (`wavesimfem.autograd`)**: guard `cupy.cuda.Stream.from_external` on `hasattr(t_stream, "__cuda_stream__")` and fall back cleanly to `cupy.cuda.ExternalStream(int(t_stream.cuda_stream), device_id=...)` so CuPy 14 works seamlessly with PyTorch ≤ 2.9 streams (which expose `.cuda_stream` without the newer `__cuda_stream__` protocol).

### Verification

- Verified locally on Windows x86_64 with NVIDIA RTX 3060 Ti (CUDA/CuPy 14.2 + PyTorch 2.11): `ruff check` & `ruff format --check` clean, `test_autograd.py` (11/11 passed, including regression test for PyTorch ≤ 2.9 `ExternalStream` fallback and live CUDA DLPack round-trip), and `tools/check_release.py --tag v1.3.1` clean.

## [1.3.0] — 2026-12-22 — Tri7 CJT mass lumping, 2-level LTS-RK4 subcycling, PyTorch adjoint

### Added

- **Curved isoparametric `Tri7` (Cohen–Joly–Tordjman) mass lumping**: setting `mesh.lumping: cjt` on `element_type: triangle, degree: 2` enriches curved `Tri6` triangles with an interior centroid bubble node (`Tri7`), exact 12-point degree-6 Dunavant stiffness/damping quadrature, positive 7-node CJT nodal mass lumping (`1/20, 2/15, 9/20`), Proposition 1 element/sparse step certification, and native ParaView `VTK_BIQUADRATIC_TRIANGLE` (`34`) export.
- **Certified 2-level collar-only Grote–Mitkova `LTS-RK4` (`solver.subcycling`)**: opt-in local time stepping (`solver.subcycling: off | auto | <int>`, CLI `--subcycling`) decouples stiff/graded regions from coarser domains on both CSR meshes (CPU SciPy + fused sparse CUDA Graphs with 4-hop `[F_in | H | dC | C_in]` slow buffer) and structured layered Matrix-Free horizontal slabs (CPU + CUDA Graphs with fused collar-polynomial updates). Coarse and fine sub-step limits are certified separately via Proposition 1, and dual-rate `p_int` keeps `particle_velocity` and fluid energy synchronized.
- **Checkpointed PyTorch discrete RK4 adjoint (`DifferentiableWaveSolver`)**: installable via `pip install "wavesimfem[torch]"` and exported at top level (`wavesimfem.DifferentiableWaveSolver`). Assembles per-region and per-Voigt physical-coordinate operator bases (`assemble_region_basis`) across structured and unstructured (`Tri3`/`Tri6`/`Tri7`/`Quad4`/`Quad9`) models, wraps exact checkpointed RK4 reverse-mode sensitivities via zero-copy `DLPack` (CUDA) / NumPy (CPU) `torch.autograd.Function`, supports scalar/Voigt stiffness (`stiffness_scale`, `voigt_scale`, `voigt_C`), solid density, viscoelastic damping, fluid bulk/density scales (including multi-region `particle_velocity` and radiation impedance), and `source_waveform` gradients, and enforces Proposition 1 stability on every trial step.

### Verification

- Verified on Windows x86_64 with NVIDIA RTX 3060 Ti (CUDA/CuPy + PyTorch + Gmsh): `ruff check src tests` clean (0 errors), 27/27 targeted v1.3 + template tests passed, and full repository suite green (`1,133 passed, 4 skipped, 0 failed`), including `Tri7` curved Faran convergence, CSR & Matrix-Free `LTS-RK4` parity/speed tests, and `torch.autograd.gradcheck` (`rtol=1e-9, atol=1e-11`) plus L-BFGS orthotropic CFRP modulus recovery.

## [1.2.0] — 2026-12-18 — sparse CUDA Graphs, certified unstructured step bounds

### Added

- **Fused sparse CUDA Graph RK4 for irregular meshes**: unstructured (and layered CSR) explicit RK4 on CuPy now captures zero-allocation fused sub-warp CSR matrix–vector and RK4 update kernels in multi-step CUDA Graphs on a non-blocking stream (`cuda_graphs: true`, default). This removes the per-step host launch floor of the previous CSR path (≈0.64 ms/step on coupled meshes); `cuda_graphs: false` restores direct launches, and both paths agree to round-off.
- **Certified element-level step bounds on unstructured meshes**: assembly now records the largest local Rayleigh quotient `max_e λ_max(M_{e,L}^{-1/2} A_e M_{e,L}^{-1/2})` of every element stiffness and volume-damping matrix (radiation damping added by Weyl's inequality). The certified bound takes the minimum of these element bounds, the row-chunked sparse-product norm certificate, and Gershgorin, so graded, curved, and cracked meshes obtain larger provably stable steps without Krylov iterations.
- `step_bound: certified` (CLI `--step-bound certified`) is the documented name of the certified bound. The legacy spelling `lanczos` remains accepted as an alias and is normalized to `certified` in resolved configurations and run metadata.

### Changed

- The coupled RK4 radius now uses `γ = hypot(B_D, g_Γ)` in place of `B_D + g_Γ` (Proposition 1, shared helper `wavesimfem.numerics.coupled_spectral_radius`). This is tighter and remains rigorous; coupled damped models obtain slightly larger Gershgorin steps than in 1.1.3.
- Live `run_simulation` calls no longer print preflight-only explicit-`dt` caveats, because the assembled operator immediately computes and enforces the certified bound; `--dry-run` still reports them.
- Removed the obsolete Lanczos workspace term from preflight memory estimates.

### Verification

- CPU suite on Linux x86_64 (Python 3.15, NumPy 2.5, SciPy 1.18): all runnable tests pass; GPU tests and Gmsh-dependent tests require a CUDA host and system OpenGL libraries respectively. `ruff check` and `ruff format --check` clean.

## [1.1.3] — 2026-12-15 — certified element bounds, irregular mesh, scattering & validation fixes

### Fixed

- Replaced iterative matrix-free Lanczos estimation (single and batched) with certified local element spectra and an analytic interface-coupling bound capped by Gershgorin, removing setup overhead, GPU Lanczos buffer reservations, and short-iteration underestimates; time steps can be slightly smaller than in 1.1.2 on some meshes.
- Resolved Gmsh material names and numeric tags consistently across sources, sensors, and sponges; rejected duplicate assignments and nonconforming quadratic edges; serialized package Gmsh sessions, restored caller-owned options and active model on exit, and prevented MSH input overwrite.
- Corrected uniform solid body forces, bounded volume quadrature workspace (2,048 cells per block), and selected source facets by adjacent material; saved each receiver's material in `sensor_regions` and preserved unrestricted selections for replay.
- Distinguished acoustic volume source amplitude units (`source_amplitude_units`) from pressure equation units (`source_units`) in NPZ output; aligned irregular mesh frequency defaults (`3 * f_center`) and rejected non-default irregular-only inputs on layered meshes.
- Stabilized elastic cylinder Faran modal coefficients at small arguments via dimensionless minors, evaluated `polar_directivity` at the requested frequency without nearest-bin error, and prevented incompatible array broadcasting in `subtract_baseline`.
- Documented the accuracy loss from lagged damping in `central_diff` and aligned config-level Newmark parameter checks with `ImplicitNewmarkStepper`.
- Prevented cross-window benchmark speedups when duration metadata is absent and compared all refinement runs over their common recorded interval without spline extrapolation.

### Verification

- Verified locally on macOS arm64 (`wavesim`, Python 3.11.15, NumPy 2.4.3, SciPy 1.17.1, Gmsh 4.15.2) and Windows x86_64 with NVIDIA RTX 3060 Ti (SM 8.6, CuPy 14.2.0 / CUDA 12.9): `ruff check` and `ruff format --check` clean (102 files), `tools/verify_acoustics.py --case all` (8/8 pass), all 10 `configs/*.yaml` CLI `--dry-run` checks, 105/105 live CUDA tests (0 GPU skips), 1,095/1,095 runnable full-suite tests on Windows (4 non-GPU TeX/POSIX skips), 1,058/1,058 CPU tests on macOS, and GPU benchmark/accuracy runs on `01_alum_144k` and `08_acoustic_686k`.

## [1.1.2] — 2026-12-12 — audit hardening, CUDA/meshing/scattering fixes

### Fixed

- **Matrix-free CUDA & batched engines**:
  - Eliminated `__restrict__` pointer-aliasing undefined behavior in RK4 solid/fluid CUDA stages and consolidated shared two-pass stencil templates (`sp_active` sponge gating, register even-odd contractions, strict `dtype_name` validation).
  - Fixed CD2 CUDA Graph parity deadlock on odd-stride / small-ring configurations, enforced exact `save_every` cadence and step-0 export for CUDA VTK snapshots, synchronized CD2 VTK velocities, and added guaranteed stream synchronization plus host-side finiteness checks.
  - Guarded `matrix_free` models against non-layered meshes, fixed uncoupled (`g_coupling == 0`) stability radius and Lanczos nullspace fallback, freed transient GPU Lanczos buffers, and removed the unused legacy `_mf_cuda_kernels` shim.
- **Unstructured FEM, meshing & sparse operators**:
  - Used downward curve adjacencies (`gmsh.model.getAdjacencies`) in `_prepare_imported_cracks` so cracks meeting closed circular/elliptical hole rims split cleanly instead of cancelling seam vertices, and reused `_prepare_imported_cracks` in `build_plate_with_defect_mesh`.
  - Fixed `build_cad_mesh` `unit_scale` global mesh sizing, `ry > rx` elliptical holes/inclusions, 1D/2D Physical Group tag separation, overlapping 2D group rejection, and fluid-named unstructured regions.
  - Vectorized edge/facet adjacency, switched solid mass assembly to block-diagonal scalar with incremental chunked CSR reduction, filtered boundary facets by adjacent phase, derived tangent orientation from outward normals, added lazy bounding-box fallback for graded-mesh sensor lookup, and rejected `triangle+gll`, `tri6+row_sum`, non-finite coordinates, and conflicting acoustic source/BC combinations.
  - Fixed fluid–fluid interface lookup in `sparse_ops.py` and replaced unused CSR Lanczos with a density-guarded chunked $\|A^2\|_\infty$ certificate.
- **Scattering, solvers, config, storage & CLI**:
  - Restored the missing $\sqrt{2}$ prefactor in `faran_form_function`, fixed `faran_transient_monopole_pressure` `t0` shift, DC bin handling, and input guards, and stabilized small-$|ka|$ modal coefficients.
  - Added Jacobi-equilibrated CG with direct fallback in `ImplicitNewmarkStepper`, validated `integrate_coupled_explicit_rk4`, gated `p_int` allocation on actual need, and compacted forcing tables.
  - Fixed Windows `atomic_output` read-only temp-file leaks, `ricker(np.inf)` `NaN`, Greek `"μm"` unit parsing, `sensors.layout` with `n_sensors=None`, unstructured `source_units` archival, `1e-12` Newmark parameter tolerance, and eliminated double config resolution in the CLI.
- **Postprocessing & tools**:
  - Guarded `custom_mesh` archives in `structure_analysis.py` and `lamb.py`, fixed Windows Ghostscript detection in `latex_available()`, fixed Nyquist bin boundary tolerance in `wave_reports.py`, and shared uniform-axis / Christoffel / observable helpers.
  - Replaced the standalone fluid stepper in `tools/verify_acoustics.py` with production `MatrixFreeCPUExecutor`, fixed windowed CPU speedup math, zero-reference error handling, and `rc_context` cleanup in `tools/benchmark_matrix_free.py`, guarded `tools/clean_junk.py` against non-repo-root `build`/`dist` removal, and fixed `bytes` observable decoding in `tools/compare_resolution.py`.

### Verification

- Added focused regression tests across CUDA/batched matrix-free, unstructured meshing/cracks/FEM, Faran scattering, storage/CLI, postprocessing, and benchmark tools.
- Verified locally on Windows (Python 3.11, NVIDIA RTX 3060 Ti, SM 8.6): `ruff check` and `ruff format --check` clean (101 files), 176/176 NVRTC kernel builds with zero local-memory spill, all 10 `configs/*.yaml` CLI `--dry-run` checks passing, and 1,045/1,049 pytest tests passing (4 expected Windows POSIX-chmod / external TeX skips), including all 29 slow convergence/physics/example tests and all 20 GPU tests.

## [1.1.1] — 2026-12-11 — irregular domains and release hardening

### Added

- Standalone irregular 2D domains through the optional `gmsh` extra: Gmsh `.msh`
  loading, OpenCASCADE STEP/IGES/BREP import, and parametric plate defects,
  cylinder-in-fluid, and curved-interface cavity builders. No FEniCSx/PETSc/MPI is required.
- Isoparametric Tri3/Tri6 and Quad4/Quad9 sparse assembly for elastic, acoustic,
  and coupled models, with explicit CPU/CuPy RK4 and CPU implicit Newmark integration.
- Physical Group material and boundary mapping, solid constraints, embedded
  zero-thickness cracks, radial/box/region sponges, and point/line/circle/arc sensors.
- Binary compressed unstructured `.vtu` snapshots with ParaView `.pvd` collections,
  irregular mesh archive metadata, mesh inspection (`--inspect-mesh`), analytical
  cylinder-scattering helpers, and Example 10 (elastic cylinder in water).
- Regression tests for spectral certificates, crack topology, CAD/MSH import,
  boundary/source resolution, mesh saving, and CPU/GPU parity.

### Fixed

- Guard CSR Lanczos estimates with independent sparse norm certificates, falling
  back to Gershgorin when product fill would exceed the certification budget.
- Keep internal crack tips shared under `open_tips: auto`, open exterior endpoints,
  apply cracks to CAD/MSH inputs, and reject nonconforming or already-split requests.
- Apply pressure-release crack conditions and preserve CAD material/boundary
  mappings through fragmentation using explicit surface/curve mappings.
- Resolve omitted boundary-source centers on the selected edge, preserve explicit
  coordinates, require interior Gaussian source locations, and resolve `auto`
  consistently for prescribed acoustic pressure and forcing.
- Create mesh-save destination directories on first use; reject empty/wrong-phase
  boundary requests and zero global solid-source directions.
- Improve Windows discovery of CUDA DLL directories for pip-provided NVIDIA libraries.

### Documentation and verification

- Rewrite the README with environment setup, a first simulation, layered and
  irregular examples, mesh tagging, output interpretation, and troubleshooting.
- Add Gmsh-backed tests to CPU CI while keeping the base installation Gmsh-free.
- Verified locally: macOS CPU (988 passed, 39 GPU-related
  skips) and user-reported Windows/NVIDIA (1,021 passed, four expected platform/TeX
  skips). Windows validation used `py311`; local verification used `wavesim`.

## [1.1.0] — 2026-12-09 — standalone pure-pip matrix-free GPU framework

### Breaking changes

- **100% standalone pure-`pip` architecture (zero FEniCSx / DOLFINx / PETSc / MPI / Conda / Docker dependencies)**: WaveSimFEM now installs directly with `pip install wavesimfem` or `pip install "wavesimfem[cuda]"` on Linux, macOS, and Windows using only NumPy, SciPy, Matplotlib, PyYAML, and optional CuPy. Removed `acoustics.py`, `acoustic_time.py`, `parallel.py`, `environment.yml`, `pixi.toml`, `Dockerfile`, `.dockerignore`, `containers/`, `tools/run_cpu4.sh`, and `.github/workflows/containers.yml`.
- **Supported element orders & explicit engines**: `mesh.degree` supports Q1 (`1`) and Q2 (`2`) tensor-product quadrilaterals; `solver.engine` accepts `auto`, `matrix_free`, and `csr` (removed `petsc`).
- **Native VTK XML snapshot export (`output.write_vtk`)**: replaced ADIOS2 VTX (`.bp`) output with pure-NumPy binary zlib-compressed VTK XML RectilinearGrid (`.vtr`) + ParaView `.pvd` collections via `output.write_vtk` / `--write-vtk`. Legacy `output.write_vtx` / `--write-vtx` remain accepted as backward-compatible aliases with a deprecation warning.

### Added

- **Structured Q1/Q2 matrix-free CUDA/CPU explicit engine** (`wavesimfem.matrix_free`, `wavesimfem._mf_cuda_kernels`): zero-assembly tensor-product explicit time marching for all structured layered isotropic, anisotropic, Kelvin–Voigt viscoelastic, acoustic fluid, and coupled fluid–solid models on NVIDIA GPUs (CuPy `RawModule` + CUDA Graphs) and CPU (NumPy), matching assembled CSR waveforms to `< 1e-13` (FP64) / `< 1e-4` (FP32).
- **Vectorized pure-SciPy sparse operator assembler** (`wavesimfem.sparse_ops`): Kronecker-factored Q1/Q2 assembly (`assemble_sparse_operators`) for solid, fluid, interface coupling, consistent-mass Dirichlet lifting, and exact point sensors (`< 100 ms` on 150k Q2 DOFs) with `< 1e-14` operator parity against legacy DOLFINx UFL assembly.
- **Pure-SciPy consistent-mass symmetric implicit Newmark-$\beta$ solver** (`wavesimfem.implicit`): diagonally equilibrated coupled block solver using `scipy.sparse.linalg.splu` (with `gmres` + `spilu`/Jacobi fallback on `MemoryError`), exact trapezoidal pressure impulse, consistent fluid energy (`< 1e-13` closed-cavity energy drift), all 4 source kinds, all 4 sensor observables, and VTK export.
- **Pure-NumPy VTK XML RectilinearGrid writer & reader** (`wavesimfem.vtk_export`): zero-dependency zlib-compressed `.vtr` / `.pvd` snapshot writer supporting single- and multi-slab solid and fluid wavefields across matrix-free CUDA/CPU, explicit CSR, and implicit Newmark solvers.
- **Tight Lanczos step bounds, opt-in `central_diff` leapfrog, and solver controls**: added `solver.engine` (`auto` | `matrix_free` | `csr`), `solver.integrator` (`rk4` | `central_diff`), `solver.step_bound` (`gershgorin` | `lanczos` with GPU-native FP64/FP32 Lanczos and non-finite guard), `solver.record_energy`, and `solver.cuda_graphs`, together with matching CLI flags (`--engine`, `--integrator`, `--step-bound`, `--record-energy`/`--no-record-energy`, `--cuda-graphs`/`--no-cuda-graphs`, `--write-vtk`).
- **Batched GPU/CPU sweeps & reproducible paper benchmark kit**: exported `build_matrix_free_model`, `solve_matrix_free`, `run_matrix_free_simulation`, `run_batched_sweep`, `matrix_free_gershgorin_bounds`, `matrix_free_lanczos_bounds`, `assemble_sparse_operators`, `solve_implicit`, and `StructuredVTKWriter` from top-level `wavesimfem`; `run_batched_sweep(..., batch_size="auto")` packs topology-compatible configurations onto 3D CUDA grids (`blockIdx.z`) with batched GPU Lanczos bounds, VRAM-aware chunking, $\Delta t$-bucketing, and transparent single-run fallback; added `tools/benchmark_matrix_free.py` for isolated-subprocess CPU/GPU benchmarking, `central_diff` convergence checks, and publication-ready CSV/Markdown/PNG/PDF figure generation.

### Performance

- **Zero-spill fused CUDA matrix-free kernels**: sum-factorized even–odd Q1/Q2 basis contractions, 9-register Kronecker factoring, warp-shuffle (`__shfl_up_sync`) 2-color scatter, adaptive standard (256-thread) and thin-slab (`TILE_THIN=1`, 64-thread) tiles, single-bump CUDA Graphs with capture-time step/row offsets, compile-time physics specialization (`HAS_S_VISCO`/`GX`/`GY`/`MONO`, `HAS_F_DIR`/`RAD`, `HAS_IFACE`), stage-0 base-read deduplication, compact row-band forcing, dead-`P_int` skipping, and shared-memory warp-reduced consistent fluid energy — compiling with 0 NVRTC warnings and 0 B local-memory spills across all Q1/Q2 × FP64/FP32 variants.
- **Measured GPU acceleration & VRAM savings (RTX 3060 Ti, 144k–2.72M DOFs)**: `2.5×–5.9×` faster wall time for exact RK4 FP64 (`17.1×–28.6×` for exact RK4 FP32; `11.1×–21.8×` vs matched GPU CSR FP32) and `44.0×–74.3×` faster wall time for `central_diff` FP32 (`941×–1,471×` loop vs CPU CSR FP64); `3.1×–9.3×` lower peak GPU VRAM for RK4 FP64 (`216 MB` vs `2,004 MB` at 2.72M DOFs) and up to `38.2×` lower (`52.4 MB`) for `central_diff` FP32.

### Changed

- **Unified solver entry point & pure-`pip` CI**: unified `run_simulation(args=None, cfg=None)` across matrix-free CUDA/CPU, pure-SciPy/CuPy CSR, and pure-SciPy implicit Newmark; updated `preflight_estimate` (`--dry-run`) for Jury `central_diff` bounds and realistic matrix-free/SuperLU memory budgets; streamlined `.github/workflows/tests.yml` to run full pure-`pip` tests on Python 3.11 and 3.12 on every push and PR.

## [1.0.0] — 2026-12-05 — first major release

### Added

- **Containers & no-Conda packaging**: added multi-target `Dockerfile` (`cpu` default, `cuda` with self-contained `cupy-cuda12x[ctk]`), `.dockerignore`, non-root HPC-safe `containers/entrypoint.sh` (with private `0700` per-UID cache directories), Apptainer / Singularity definitions (`containers/Apptainer.def`, `containers/Apptainer.cuda.def`), native zero-Conda `pixi.toml` manifest, and SHA-pinned `.github/workflows/containers.yml` for automated verification and multi-arch GHCR publishing.
- **Public API ergonomics & multi-node MPI helpers**: added `sources.compile_source` for zero-overhead scalar hot-loop excitation evaluation and `parallel.world_size` for multi-node 1-rank-per-node MPI detection; accepted `os.PathLike` paths across `load_config`, `dump_config`, `generate_template_config`, `parse_and_resolve_config`, and `output.output_dir`; made `run_acoustic_simulation(cfg, summary=None)` self-contained when called directly with raw or sectioned configurations.

### Changed

- **Runtime & precision schema**: unified explicit acoustic `runtime` metadata with the elastic solver (`engine`, `precision: "float32"|"float64"`, and coupled operator/damping bounds); single-precision acoustic runs now allocate `float32` sensor histories.
- **Examples & documentation**: set `output.usetex: false` in `configs/01_plate_aluminum_lamb.yaml` to match the other examples and quickstart instructions; aligned `wavesim --generate-config` and `configs/template.yaml` headers, documented unit-string support for `mesh.min_frequency`/`mesh.max_frequency`, aligned `environment.yml` lower bounds with `pyproject.toml`, added `BLIS_NUM_THREADS=1` to `tools/run_cpu4.sh`, and moved the `clean-junk` pre-commit hook to `stages: [manual]`.

### Performance

- **Explicit & implicit time-marching**: skip empty damping SpMVs and redundant sign-flip/scratch vector passes in `PetscRK4`, `CoupledRK4`, `CoupledNewmark`, and elastic `solve_implicit`; evaluate RK4 midpoint sources once for Stages 2 and 3; use `compile_source` in solid time loops and pre-bound waveform evaluators in `acoustics.py`; reuse `g_prev` across steps in `solve_acoustic` boundary integration; avoid redundant host CSR copies in `solvers_gpu.py`; use non-destructive `Mat.transpose(out=...)` and direct flat-vector scaling in `CoupledNewmark`.
- **Memory & device execution**: release redundant PETSc/SciPy `K`, `C`, and `stacked` copies before explicit RK4 integration; skip unused GPU scratch vectors when the backend provides fused kernels; keep `_DeviceAcousticRecorder` active when `write_vtx: true`; skip host-to-device forcing uploads when `CoupledArrayRK4` is unforced (`forcing=None`); eliminate redundant `DG` `scatter_forward()` calls and serial self-`Gatherv` / duplicate disk memmaps; defer `CoupledNewmark` Nest scratch vectors to the iterative fallback only.
- **Spectral post-processing**: accelerated `dispersion_spectrum` on real arrays using `rfft` + `fft` without `fftshift` copies (~4× lower peak memory) and hoisted velocity-block phase divisions out of the frequency loop in `phase_velocity_spectrum`.
- **Implicit solvers**: skip unused `t=0` mass LU factorizations and free block/nest matrices after monolithic LU in `CoupledNewmark`; eagerly configure PETSc preconditioners via options prefixes and upgrade the parallel coupled iterative fallback to SPD block-diagonal `GAMG`; combine UFL damping assembly and avoid duplicate `structure_from_config` validation calls.

### Fixed

- **Physics & numerics**: stabilized `lamb.s0_wavenumber` near the $\nu \approx 0$ Lamé crossing and high-frequency overflow regime while enforcing $c_L > \frac{2}{\sqrt{3}} c_T$ across Lamb/Rayleigh helpers; added upper-bracket expansion guard in `materials.a0_wavenumber`; filtered acoustic radiation BCs strictly to fluid regions touching each face; masked out-of-window `tone_burst` evaluations to eliminate `RuntimeWarning` on infinite inputs; handled empty point sets cleanly in `PointSensors`; verified layered mesh cell-tag completeness; fixed `lamb.py` $2\pi$ wavenumber unit, DC removal, and $k=0$ overlap diagnostics; fixed `plot_full_analysis` so 2D FFT dispersion uses unfiltered baseline-removed signals and anisotropic/viscoelastic top layers use axial Christoffel speeds (`c_qP`/`c_qSV`) instead of Kelvin sizing bounds; fixed `validate_tensor` PSD tolerance scaling and exact-divisible `time_grid` rounding.
- **MPI, CLI & validation**: switched `solvers.py` from global `MPI.COMM_WORLD` to `problem.domain.comm`; detected multi-node 1-rank-per-node MPI runs in `cli._get_comm()` and refreshed active rank after simulation execution so peer ranks never run rank-0 post-processing; guarded `build_sensor_interpolation_matrix` to single-rank meshes and hardened `PointSensors.gather` against collective error deadlocks and `int32` count overflow; deferred heavy FEM imports in `cli.py` for `--help`/`--version`/`--generate-config`/`--postprocess` and suppressed duplicate rank > 0 argparse output; honored `output.output_dir` in `--postprocess -c`; used `os.fchmod` in `atomic_output` and ensured `out_dir` exists in `_publish_results`; normalized `-0.0` in unit formatters and raised `ValueError` on unknown `parse_quantity` kinds; guarded IEEE-754 cancellation on right-boundary automatic sensor offsets; fixed `wave_reports.py` byte-string provenance decoding and `analysis._latex_text` typographic escaping (`–`, `—`, `·`, `₀`); fixed `HistoryStore` post-close checks, `parallel.py` `SLURM_CPUS_PER_TASK` thread budgeting, `element_operator_bounds` zero-sponge handling, Nyquist dispersion preflight checks, and legacy halfspace/scalar-archive edge cases.
- **Tooling & verification**: hardened `tools/clean_junk.py` against non-Git/Git-error deletion and protected `manuscript/` and nested `results_*`; synced `tools/verify_acoustics.py` with equilibrated coupled linear solves, lateral-harmonic filtering, and expanded boundary checks; strengthened `tools/check_release.py` and expanded the automated test suite to 1,025 unit, physics, MPI, container, and regression tests.

## [0.5.1] — 2026-11-22

### Changed

- **Documentation**: add PyPI badge and `pip install --no-deps wavesimfem` installation instructions to `README.md`.

### Fixed

- **CI & release gating**: evaluate `inputs.full_tests` directly inside reusable `.github/workflows/tests.yml` so release tags always run the full Python 3.11/3.12 DOLFINx + MPI + LaTeX verification matrix.
- **Tests**: scale the velocity zero-crossing `atol` to peak amplitude (`1e-12 * peak`) in the SciPy-vs-PETSc acoustic solver parity test for deterministic floating-point comparisons across platforms.

## [0.5.0] — 2026-11-21 — public release & performance hardening

### Added

- **Public API & quickstart**: lazily export acoustic solver and report APIs (`build_acoustic_problem`, `solve_acoustic`, `run_acoustic_simulation`, `write_structure_report`, `write_lamb_report`, `write_characterisation`, `structure_profile`, `reference_dispersion`, `phase_velocity_spectrum`, `polarization_spectrum`) from top-level `wavesimfem`; add interactive `notebooks/quickstart.ipynb`; print `conda-forge` setup guidance when `wavesim` is invoked without DOLFINx/MPI.
- **Release automation & community governance**: add automated tag-driven release workflow (`.github/workflows/release.yml`) with OIDC PyPI publishing and GitHub Releases, release validation (`tools/check_release.py`), isolated wheel/sdist smoke checks (`tools/smoke_installed.py`), weekly full DOLFINx/MPI CI runs, and `.github/` governance docs (`CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, issue/PR templates).

### Changed

- **CLI & units**: `--generate-config` requires `--force` to overwrite; `--min-frequency` / `--max-frequency` accept unit strings; ambiguous `"mhz"`/`"mHZ"` spellings are rejected; `--postprocess` combined with `--dry-run` exits with a usage error.
- **Fail-fast validation**: incompatible `lamb_modes` / `wave_characterisation` options, missing LaTeX when `usetex: true` (warn-only on `--dry-run`), and acoustic source/boundary/interface/shared-corner conflicts fail during config resolution before mesh assembly. Explicit `sensor_sample_rate` below Nyquist is raised automatically.
- **Outputs & examples**: elastic archives write `schema_version: 1`; atomic outputs preserve existing file modes or honour the umask; report READMEs reflect the active `usetex` typography mode; Examples 03–08 standardize on broadband Ricker excitation (`1 MHz` for 06–08) and consistent receiver apertures; CI expands the lightweight pure-Python/array-backend test job.

### Performance

- **On-device acoustic recording**: serial explicit runs (`CoupledArrayRK4`) evaluate sensors (`pressure`, `displacement`, `velocity`, including prescribed boundary lifting) and quadratic fluid energy on-device in a chunked ring buffer with zero per-step host syncs; `particle_velocity` interpolates only over probe cells.
- **Array & GPU kernels**: fused CuPy `ElementwiseKernel` updates (38 → 17 vector launches per RK4 step), FP32-preserving scalar casts, zero-forcing fast paths, and Stage-4 in-place accumulation across `solvers_gpu`, `CoupledArrayRK4`, and `PetscRK4`.
- **Assembly & sampling**: cached sparse `point_evaluation_matrix` (O(`n_sensors`) DOF clearing) replaces per-step `Function.eval`; `fem.Constant` form scalars allow JIT kernel reuse across sweeps; coupled Newmark factorises the monolithic operator once (MUMPS direct, field-split GMRES / CG+BJacobi/ICC fallback).

### Fixed

- **Solvers & numerics**: set `atol=0.0` in iterative PETSc KSP solvers for scale invariance on small right-hand sides; perform acoustic GLL mass lumping before Dirichlet elimination (omitting `Mp_fD` lifting for explicit prescribed pressure); build layered mesh interfaces directly from `y_bot`/`y_top`; check velocity finiteness in PETSc explicit runs; use explicit `float32`/`float64` CuPy kernel types with single-precision GPU test coverage.
- **Resource & MPI safety**: release PETSc temporaries and `HistoryStore` scratch directories on exception paths; avoid reporting `"single rank"` in `describe_thread_state` under unrecognized multi-rank launchers; report the first validation error in `PointSensors.gather`; enforce spec-compliant, linear-time YAML 1.1 merge precedence in `_UniqueSafeLoader` (working around PyYAML 6.0.4's `flatten_mapping` regression).
- **Post-processing & timing**: compute scalar pressure colourbar limits without stacking placeholder zeros; read sectioned `mesh` frequency bands, handle `max_frequency < f_center / 5`, and tolerate missing metadata in Lamb reports; tolerate ULP rounding on characterisation `time_window` bounds; align elastic snapshot timestamps to completed steps and share mesh-based interface tolerances.

## [0.4.0] — 2026-10-10 — acoustic fluids

### Breaking changes

- **Explicit meshes & CFL**: `mesh.nx` and `mesh.ny_per_region` (bottom-to-top) are required; removed `elems_per_wavelength`, `min_elems_x`, and `min_elems_y`. Explicit runs require `solver.CFL` in `(0, 1]`; preflight reports actual cell sizes (`h_x`, `h_y_per_region`).
- **Acoustic fluid default**: `material_model: fluid` defaults to inviscid scalar-pressure acoustics (`fluid_formulation: acoustic`, normal coupling with tangential slip) and rejects `fluid_shear_reg` (use `fluid_formulation: regularized_elastic` for legacy runs). Field-aware archives use `schema_version: 2` with explicit `sensor_observable`, `sensor_units`, and observable-specific keys.

### Added

- Acoustic sources (`acoustic_pressure`, `acoustic_normal_acceleration`, `acoustic_volume`), `source_boundary`/`source_y`/`source_region`, `acoustic_boundaries` (`rigid`, `pressure_release`, `radiation`), and `sensors.observable`/`sensors.region`.
- Coupled PETSc RK4/Newmark integrators (serial & MPI), serial SciPy/CuPy `CoupledArrayRK4`, `SeparableForcing`, coupling-inclusive explicit stability bounds, continuum verification suite (`tools/verify_acoustics.py`), and Examples 07–08.
- Structure-aware multi-panel reports (`wave_physics/`) with JSON/CSV/NPZ exports and synthetic preview tools (`tools/preview_structure_reports.py`, `tools/preview_postprocessing.py`).

### Performance & Fixed

- Coupled RK4 reuses end-of-step acceleration (4 instead of 5 evaluations/step), downloads host mirrors lazily, and evaluates fluid energy via preassembled quadratic forms.
- Aligned field-aware Gaussian source footprint to `exp(-(x - x0)² / (2σ²))` (`σ = excitation_width / 3`), matching the elastic solver; rejected mismatched `source_y` on exterior faces.
- Replaced Example 02 with an 8-ply T300/914 CFRP laminate; renamed CLI executable to `wavesim`; standardized 190 mm / 10 pt figures with `output.usetex: false` default; hardened Lamb, dispersion, and packet-characterisation reports (JSON schema v2, atomic exports).

## [0.3.0] — 2026-10-03 — production hardening

### Breaking changes

- **Strict devices & schema**: explicit `cuda`/`cuda:N` raises `DeviceUnavailableError` (exit code 3) instead of falling back; unknown/duplicate/ignored config keys and multi-layer `1_layer` definitions are rejected; `absorb_depth` applies only to halfspaces; legacy backend wrappers removed.
- **SI units & adaptive defaults**: public API, CLI flags (`--f-min`/`--f-max`/`--k-min`/`--k-max`), and `postprocess` keys use SI or unit strings; sponge damping, source/sensor layout, and duration default to wavelength/frequency-scaled values; implicit Newmark uses `solver.steps_per_period` (default 40); sensor histories are decimated (`sensors.sample_rate`); default `absorb_beta` lowered to `1e-9 s` at 1 MHz.

### Added

- Hann-windowed `tone_burst` excitation; scale-adaptive units (`wavesimfem.units`); unified SciPy/CuPy explicit RK4 engine with chunked device-resident sensor ring buffer; `logging` output (`-q`, `-v`, `--version`); `output.compress_output`/`figure_formats`/`usetex`; `substrate`/`superstrate` aliases; `tools/clean_junk.py` pre-commit hooks; curated Examples 01–06.

### Changed & Fixed

- **Solvers**: RK4 stability radius `R = 2.6` (2.6× larger rigorous step) with matching element-level preflight bounds; once-assembled implicit Newmark operator (2.1× faster, GAMG rigid-body near-nullspace); allocation-free `PetscRK4` with zero-dropped damping; vectorized `operator_bound` (~100× faster); MPI `Gatherv` sensor collection; lazy top-level imports.
- **Runtime & plotting**: automatic BLAS/OpenMP thread capping per MPI rank (`wavesimfem.parallel`); relative fluid-layer threshold (`c_T < 0.01 c_L`); isolated Matplotlib `rcParams` and clean no-TeX fallbacks; clean exit-code-2 CLI errors; hardened CI and SPDX packaging.

## [0.2.0] — numerical robustness update

- Replaced damped Verlet with fourth-order explicit RK4 using conservative assembled stability bounds and drift-free integer time stepping.
- Added exact FE point-sensor evaluation with rank-owned histories, Hann-tapered/padded dispersion FFTs, and corrected B-scan extents.
- Added preflight resource estimation (`--dry-run`), CLI numerical overrides (`--max-frequency`, `--duration`, `--dt`, `--cfl`, `--no-postprocess`), strict input validation, PETSc convergence checks, and MPI fail-fast diagnostics.
- Reorganized codebase into the `src/wavesimfem/` package with an installable CLI, regression tests, and CI.
