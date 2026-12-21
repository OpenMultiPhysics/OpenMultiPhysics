# Changelog

All notable changes to OpenMultiPhysics are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/compare/v0.7.1...HEAD
[0.7.1]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/compare/v0.6.3...v0.7.0
[0.6.3]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/compare/v0.6.2...v0.6.3
[0.6.2]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/releases/tag/v0.5.0
