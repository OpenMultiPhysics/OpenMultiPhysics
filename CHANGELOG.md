# Changelog

All notable changes to OpenMultiPhysics are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
* Repository governance and contributor documentation: [`SECURITY.md`](SECURITY.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), [`CHANGELOG.md`](CHANGELOG.md), and dedicated crate READMEs for [`omp-core`](omp-core/README.md), [`omp-demos`](omp-demos/README.md), and [`omp-render`](omp-render/README.md).
* Extension decision table and runtime hook guide ("Extending OpenMultiPhysics without a fork") in [`CONTRIBUTING.md`](CONTRIBUTING.md).

### Changed
* Updated documentation paths across [`ARCHITECTURE.md`](ARCHITECTURE.md), [`BIBLIOGRAPHY.md`](BIBLIOGRAPHY.md), [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), [`README.md`](README.md), [`validation_perturbation.md`](validation_perturbation.md), and crate READMEs to match the split `omp-core`, `omp-demos`, and `omp-render` workspace layout.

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

[Unreleased]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/compare/v0.6.3...HEAD
[0.6.3]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/compare/v0.6.2...v0.6.3
[0.6.2]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/OpenMultiPhysics/OpenMultiPhysics/releases/tag/v0.5.0
