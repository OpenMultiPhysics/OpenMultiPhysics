# Changelog

All notable changes to OpenMultiPhysics are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.7.4] - 2026-12-30

### Added
* **Full-wave RF electromagnetics (`omp-core/src/rf/`, `omp/tests/rf/`, `omp/tests/cross_solver/rf_benchmarks.rs`):** FDTD with CPML, DGTD, 2D/3D FEM, Floquet periodic boundaries, MoM/BEM/PO far-field and RCS, transmission lines, Touchstone/vector-fitting networks, RF-thermal multiphysics, 6 new RF examples, and an interactive RF viewer (`rf_view.rs`).
* **PINO neural operator & inverse problems (`omp-core/src/rom/pino.rs`, `omp-core/src/opt/inverse.rs`, `omp/src/mcp/inverse.rs`):** Pure-Rust Physics-Informed Neural Operator (`PinoModel`) with zero-shot super-resolution and test-time optimization, inverse boundary/initial-condition estimation from sensor observations with credible intervals and identifiability diagnostics, 5 new MCP/CLI/`pyomp` operations (`168` MCP tools total), dedicated PINO and Inverse GUI viewers, and 3 new examples (`pino_heat_conduction_operator`, `inverse_heat_wall_flux`, `inverse_thermal_initial_cond`), plus `electric_ion_thruster_3d`.
* **3D involute gears & compliant TVMS coupling (`omp-core/src/gears/mesh3d.rs`, `omp/bridge/omp_links.cpp`):** 3D involute gear geometry, compliant time-varying mesh stiffness (TVMS) / backlash / transmission error in the Chrono bridge, configurable triangle-mesh collision swept-sphere radius, and `internal_gear_contact` demo.
* **PCB & GUI viewers (`omp-core/src/pcb/`, `omp/src/app/`):** IPC-2581 Rev B/C import and PCB cavity optimization, dedicated PCB and waterfall viewers, shared viewer layout/availability helpers, and color-coded 3D orientation gizmo stems in embedded SolidCraft (`b528abe38f`).
* **Reference-manifest anti-tampering suite (`omp/tests/meta/`):** Automated ratchet and integrity checks for scorecard formulas, expected values, and cross-solver datasets.

### Fixed
* **macOS 11+ `pyomp` wheel platform tag (`scripts/repair_pyomp_wheel.py`):** Normalize minor version to `0` (`macosx_<major>_0_<arch>`) for macOS 11+ so `pip` accepts repaired wheels regardless of bundled dylib minor `minos` versions.
* **CI builds (`.github/workflows/build.yml`):** Switch Linux oneMKL from Intel's broken APT mirror to `conda-forge` `mkl-devel=2026.*` via micromamba, and disable `RUSTC_WRAPPER=sccache` on Windows to avoid the 32 KB `CreateProcess` command-line limit while keeping `sccache` for C/C++ bridge builds and Linux/macOS Rust builds.

## [0.7.3] - 2026-12-28

### Added
* **Out-of-process external CLI meshers (`omp-core/src/fe/external.rs`, `omp-env`):** Gmsh, TetGen, and custom CLI mesher backends executed strictly out-of-process via temporary-directory file interchange, with per-asset `MeshBackendOverride`, cached B-rep export, environment variables (`OMP_MESHER`, `OMP_GMSH_PATH`, `OMP_TETGEN_PATH`, `OMP_MESHER_PATH`), and Preferences / Geometry Inspector configuration.
* **Persisted engineering workflows (`omp-core/src/model.rs`, `omp-demos`, `omp/src/app`):** `WorkflowKind` (`Analysis`, `Live`, `Optimize`, `Lifecycle`, `ROM / PINN`, `Integrate`) saved with models and automatically inferred/assigned for examples, paired with a refreshed ribbon, workspace chrome, and aligned embedded SolidCraft CAD icons, right-drag pan, feature warnings, and ribbon tab hooks.
* **CI incremental caching (`.github/workflows/build.yml`, `scripts/restore_git_mtimes.py`):** `sccache` (Rust + C++ bridge) backed by WarpBuild cache, deterministic git-blob mtime restoration across shallow checkouts and submodules, a dedicated `omp-bridge-v1` C++ bridge cache, and `need_rust_build` gating to skip Rust caches on packaging-only runs.

### Changed
* **2D/3D FE meshing & preflight (`omp-core/src/fe`, `omp-core/src/geom`, `omp-core/src/preflight.rs`):** Faster 2D/3D meshing, thin-wall hexahedral sizing, and expanded geometry/import preflight statistics.

### Fixed
* **Mobile welded rigid-body self-collision (`omp/bridge/omp_chrono.cpp`):** Cull unphysical internal self-collision within mobile rigid-body clusters joined by active 6-DOF fixed joints or fully fixed supports using unused collision families `[1, 13]` with a broadphase callback fallback (`welded_mobile_collision`).
* **Optimization convergence order (`omp-core/src/opt/engine.rs`):** Sort candidates by evaluation `id` before computing best-so-far convergence traces when parallel evaluations finish out of order.
* **CAD smooth shading (`omp-render/src/scene.rs`):** Weld coincident CAD surface vertices before computing smooth vertex normals.

## [0.7.2] - 2026-12-24

### Added
* **Lattice Boltzmann accuracy options, on by default (`lbm/`, `cfd_domain`):** interpolated bounce-back walls with a per-object wall option and mass-conserving curved-wall links; factor-two grid refinement levels (`refine`, `refine_target`, `refine_margin`, `refine_budget`) that hold static, moving and turning objects, run through the startup ramp, and follow a single translating body by whole cells ('Refinement travel' keeps a fixed box instead); flow probes interpolated between cell centres (`probe_sampling`); a subgrid model choice that stays off in resolved 3D flow and stabilizes 2D lattices near $\tau = 1/2$, with the speed regime in the run log. The model check warns when one of them is switched off.
* **Free-slip faces of the fluid domain:** `bc_x` / `bc_y` / `bc_z` take 'Free-slip walls' (symmetry planes). Objects may touch or cross the plane; a body cut in half by it has half the drag of the whole body (measured 4e-8 apart for a cylinder at Re = 20).
* **Automatic startup ramp for inlet/outlet channels:** a channel with a velocity inlet and a pressure outlet is ramped over two periods of its quarter-wave acoustic mode, capped at a tenth of the run; the model check warns when the ramp is switched off.
* **Operation registry (`omp-core/src/ops`):** one table of operations behind the MCP tools, the `omp-cli` commands and the `pyomp` methods, with per-command help, a machine-readable operation list, `omp-cli call`, `omp-cli ops`, a capabilities report in `omp-cli info`, and `--out` on every call.
* **MCP server:** background jobs for long operations, named model sessions (closing a session cancels its jobs), paged `get_results` replies, an environment operation, and periodic checkpoints of background runs (`checkpoint_every_s`, `checkpoint_path`, off by default) with `resume_from` for transient studies with a fixed step.
* **`omp-cli`:** `conformance` and `env` commands, an environment-variable registry, and the `mcp`, `server`, `worker` and `stream` tools as subcommands.
* **`pyomp`:** every operation is a method of `Model`, and `Model.fork` copies a model.
* **Examples:** `opt_formula_porpoising_suspension` now computes its aerodynamics with the 3D lattice, and the new `opt_formula_2d_aero_porpoising` optimises floor, wings and suspension of a 2D ground-effect car against porpoising.
* **Physics and viewers:** Rankine / ORC cycles and hydraulic turbine networks in the refrigerant domain, rotordynamics and a coupling lint in mechanics, new FEA and gear interfaces of the Chrono bridge, a faster DFSPH solver with GPU pressure projection, and expanded engine, flow, CFD, field, sensor and timing viewers.
* **Release engineering:** macOS Developer ID signing and notarization; a website telemetry collector with its recorded V&V run data under `benchmarks/`.

### Changed
* **`omp-cli` exit codes and help (breaking for scripts):** the export, `reliability` and `plc` commands run through the operation registry, so their options and help text come from the operation schema and their exit codes follow one table: 0 done, 1 failed, 2 usage, 3 not found or I/O, 4 model invalid.
* **Environment variables:** renamed variables are read through `omp-env`; an old name is ignored with one warning at start and in the build scripts.
* **Shared kernels:** small vector, matrix, interpolation, disjoint-set and interface-net helpers that were repeated across domains now come from one module each; results are unchanged.
* **CFD defaults:** round bodies are tessellated to a chord sagitta of 0.005 cells, and precise (interpolated) walls are the default, so drag and lift of existing CFD models change slightly towards their grid-converged values.

### Fixed
* **Moving bodies on the lattice:** the moving-wall term was counted twice on staircase walls and on covered and refilled cells; the force on a moving curved-wall body is now Galilean invariant (a towed cylinder against a fixed one in a stream: within 2 %, 8 % before).
* **Mass conservation:** curved-wall links, refinement level faces and curved walls next to a second solid node no longer gain or lose mass.
* **Heated bodies:** the approach flow of a heat-transfer correlation is sampled around the body's shape; the compressible lattice receives its viscosity in the helper's convention.
* **Solver and tools:** one symbolic-factorization lock shared with the bridge, bounded MKL threads, `OMP_SPARSE_NO_MKL` honoured in the `omp-core` and `omp-fmu` build scripts, runtime hooks registered before a scorecard or diff run, NaN values in stored acoustic fields, under-resolved WBM patches rejected, and the MPM Coulomb dissipation aligned between CPU and GPU.

## [0.7.1] - 2026-12-20

### Added
* **4-wavelength hero spectral PBR renderer (`omp-render/src/spectral.rs`, `pt_spectral.wgsl`):** Stratified hero-wavelength sampling across 380–780 nm, AM0/D65 solar spectra, Planck blackbody emission, Wyman–Sloan–Shirley (2013) CIE 1931 CMFs, Cauchy dispersion, thin-film iridescence, and Hapke planetary regolith BRDF (plus `pbr_lunar_south_pole_lander` demo).
* **Compressible ideal-gas GPU LBM & precision CFD boundaries (`lbm/`):** `comp=1` shock-capturing ideal-gas Navier–Stokes–Fourier solver (`cfd_hypersonic_cylinder_2d`, `cfd_supersonic_wedge_2d`, `cfd_transonic_airfoil_2d`), Latt–Chopard (2006) regularized open boundaries, opt-in Bouzidi (2001) curved-wall interpolated bounce-back (`IBB`), and Kang & Hassan (2011) multi-direct-forcing (`MDF`) immersed boundaries.
* **3-DOF solid & mixed-DOF Craig–Bampton CMS (`gearbox_housing_cms_nvh`):** Generalized `ChCmsAssembly` reduction, spin/gyroscopic modal options, Zienkiewicz–Zhu SPR nodal stress recovery, and Simo (1992) multiplicative finite-strain $J_2$ Johnson–Cook plasticity (`omp/bridge/omp_fea_ext.cpp`).
* **Cross-domain physics & boundary upgrades:** Kader (1981) thermal wall function and Jasak (1996) non-orthogonal diffusion correction in 2D FVM; Riemann mirror walls and ghost LSQ in quasi-1D nozzle FV; accelerated/Boussinesq Adami–Hu–Adams wall extrapolation in SPH; Wilton/Newman analytic near-field Rankine integrals and CHIEF suppression in 3D BEM; concentration-dependent electrolyte transport in DFN P2D batteries; complex permeability and motional eddy-current advection in magnetics.
* **CI & packaging safeguards:** `OMP_REQUIRE_EXACT_CHRONO=1` prebuilt Chrono commit parity check in `scripts/fetch_chrono.sh` and `.github/workflows/build.yml`, paired with `CHRONO_COMMIT` stamping in `build_options.txt`.

### Fixed
* **Modal & psychoacoustics scorecard precision:** Consistent cubic-Hermitian Euler–Bernoulli beam mass reduces `cantilever_modal` error from `0.1274%` to **`0.0000%`**; ISO 532-1:2017 filter-bank pre-warming and 240-bin loudness synthesis reduce `iso_532_1` error from `1.77%` to **`0.0137%`**; `cantera_psr` now meets at **`0.0000%`** (19/19 scorecard in `2.19 s` on M4 Max).
* **Anti-flash non-raster 3D playback:** Eliminated temporal/accumulator flashing during playback across Enhanced, Ray-Traced, and Path-Traced render presets.
* **Thermal buckling subspace rank-drop:** Refills dropped $\ker(K_G)$ subspace columns in `omp-core/src/topopt/eval_solid/thermal_buckling.rs`.
* **Layering & safety hygiene:** Eliminated upward layer references in `omp-core/src/{exec,geom,migrate,model,robotics}`, added `// SAFETY:` comments across new FFI call sites in `omp-core/src/chrono.rs`, and ordered WGSL functions top-down in `pt_spectral.wgsl`.

## [0.7.0] - 2026-12-19

### Added
* SolidCraft v0.66.0 CAD workspace integration, unified `omp-gpu` helper binary, Windows `.def` symbol exports for `omp_chrono`, 16 MiB Windows main-thread stack reserve, and expanded `cross_solver` comparison suite across 36 integration test modules.

### Changed
* Bumped workspace version to `0.7.0` and updated platform-specific Chrono::Sensor shader checks and Windows conda MKL DLL filtering.

### Fixed
* Improved power-bond residual warning summarization, low-temperature (< 500 K) combustion handling, orthogonal joint axis B support, and slim `omp-fmu` CAD-optional builds.

## [0.6.3] - 2026-12-15

### Added
* Shared-memory LBM transport, GPU thermal/filter kernels, and gather VOF redistribution in the CFD engine.
* Expanded Chrono FEA, solver, link, Apple Accelerate, and Cantera C++ bridge bindings.
* Expanded MCP tools for topology optimization, CAD validation, and result export, plus GUI 3D viewport, optimization, topology optimization, table, and icon improvements.
* Multi-call binary packaging and standalone OpenUSD assets archive in release builds.

### Changed
* Split the monolithic `omp` crate into `omp-core` (headless solvers/runtime), `omp-demos` (built-in example library), `omp-render` (`wgpu` path tracer and GPU solver backends), `omp` (facade, GUI, CLI, MCP, single-user server), and `omp-shim` (Windows launcher).
* Updated the `chrono/` submodule to `d268103ef9`.

### Performance
* Accelerated WBM finite-element assembly, sparse solves, and cancellation handling.

### Fixed
* Refined MPM CPU/GPU wall boundary handling and material models.
* Ignored coincident hole-bridge vertices in 2D CAD ear clipping.
* Hardened CI download retries, pre-installed `wasm-opt`, and exported `OMP_BRIDGE_DIR` after unified builds.

## [0.6.2] - 2026-12-13

### Added
* Manufacturing workcell capabilities: weld element birth, 3D solid contact, PLC runtime and GUI view, localization, vision, and workcell example demos.
* CAD routing, simulation-ready prep, asset kits, optional FabKit OpenUSD cache integration, and USD crate support.
* Topology optimization CAD geometry extraction and model-map workflow driver.
* Renderer HUD compositor, path-tracer/denoiser improvements, and SolidCraft CAD/kit GUI integration.
* Expanded MCP tools for CAD, geometry, materials, and post-processing, plus `pyomp` CAD builder API.
* Developer workflow CLI (`scripts/dev.py`), [`ARCHITECTURE.md`](ARCHITECTURE.md), GitHub templates, and centralized workspace dependency metadata.

### Changed
* Split `omp/bridge/omp_chrono.cpp` by domain and moved `omp/assets/` to repository root `assets/`.
* Advanced `chrono/` to `8c38966000` and `solidcraft/` to `bcad0e18bd`.

### Fixed
* Collapsed `trace_bounce` calls to a single site in `omp-render/src/shaders/pt_main.wgsl`.
* Preserved conda-forge license texts inside cached `build/cantera` trees.

## [0.6.1] - 2026-12-12

### Added
* Robotics, tendon, MPM, VBD, cloth, and sensor example demos, plus continuum, SPH, robotics/tendon, and topology optimization perturbation tests.
* Compact stdio tool schema mode (`--compact`) for `omp-mcp`.
* Expanded `pyomp` Python SDK bindings and simulation API.

### Changed
* Unified WCAG-AA visual theme across desktop GUI (`omp`) and single-user web front end (`omp-web`), split property panels, and added robotics/sensor UI.
* Upgraded GPU/CPU MLS-MPM, VBD, DFSPH/WCSPH, Featherstone robotics/IK/OSC, hydroelastic, tendon, topology optimization (MMA/implicit geometry), path tracer, volume renderer, and HTML3D packer.
* Advanced `chrono/` submodule to `0698e3d391`.

### Fixed
* Refreshed `OmpLoadBody` forces in implicit residual evaluation and hardened C++ bridge runtime checks.

## [0.6.0] - 2026-12-11

### Added
* GPU/CPU Material Point Method (`mpm/` / `omp-mpm`), GPU/CPU Vertex Block Descent (`vbd/` / `omp-vbd`), and Lagrangian DFSPH/delta-WCSPH fluid solver.
* Multiphysics topology optimization (with GUI view), RF PDE with UPML, PCB stackup and KiCad/IPC-2581 SI/PI/thermal analysis, Featherstone robotics/IK/OSC/trajectory optimization, and additive manufacturing, bioheat, electrochemistry, gears, impact, MHD, and STOP optics modules.
* `pyomp` Rayon-parallel `VecEnv`, zero-copy DLPack perception buffers, and topology optimization API.
* Perturbation V&V suite (`omp/tests/perturbation/`, `scripts/perturbation_study.py`), [`BENCHMARKS.md`](BENCHMARKS.md), [`BIBLIOGRAPHY.md`](BIBLIOGRAPHY.md), and domain physics guides.

### Fixed
* Exported all remaining FMI 3.0 standard C API symbols and emitted independent time variable and `InitialUnknowns` in `omp-fmu`.
* Fixed `omp-web` borrow issue in `poll_run` and hardened cross-platform `pyomp` wheel repair and packaging checks.

## [0.5.0] - 2026-12-10

### Added
* Baseline public release of OpenMultiPhysics (`MIT OR Apache-2.0`): desktop GUI (`omp`), headless CLI (`omp-cli`), MCP server (`omp-mcp`), live streaming (`omp-stream`), remote worker (`omp-worker`), single-user web server (`omp-server`) and browser portal (`omp-web`), FMI 2.0/3.0 co-simulation (`omp-fmu`), Python SDK (`pyomp`), CubeCL GPU LBM (`omp-lbm`), WBM acoustics (`wbm`), embedded SolidCraft CAD (`omp-cad`), Project Chrono multibody/FEA bridge, and Cantera v3.2 chemical kinetics bridge.

[Unreleased]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/compare/v0.7.2...HEAD
[0.7.2]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/compare/v0.6.3...v0.7.0
[0.6.3]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/compare/v0.6.2...v0.6.3
[0.6.2]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/releases/tag/v0.5.0
