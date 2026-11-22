# OpenMultiPhysics

OpenMultiPhysics is a desktop application for building, solving and post-processing
multibody and multiphysics models. You place components on a 2D **model map** — rigid bodies,
finite element parts, joints, springs, motors, power-train shafts, loads and supports,
vehicles, acoustic domains — wire them together, and run a study. All structural and
multibody physics is computed by [Project Chrono](https://projectchrono.org); steady-state
acoustics is computed by the wave based method (WBM) crate in this repository.

It is written in Rust (egui GUI, headless CLI) on top of a thin C++ bridge to Chrono, and is
packaged as self-contained archives for Linux, Windows and macOS.

## What it does

| Area | Highlights |
|---|---|
| **Model map** | Drag components from a library (0D / 1D / 2D / 3D × rigid bodies, flexible bodies, connections, boundary conditions, analyses, plus a vehicle group). Connect them by dragging between boxes or in **Edit connections** mode (click one component, then another); lines attach to the facing sides of the boxes and ports are chosen automatically or in a popup when several fit. Live model check, undo / redo, 3D preview of the assembled model. |
| **Studies** | **Transient** (Chrono time steppers: Euler implicit, HHT, Newmark), **static** equilibrium (linear / Newton), **modal** analysis (Chrono::Modal, undamped and damped), and **steady state (frequency domain)**: the response to harmonic loads over a frequency sweep, from Chrono's linearized mass, damping, stiffness and constraint matrices. Parametric **cases** run in parallel. |
| **Rigid & multibody** | Bodies from primitives, convex hulls or meshes; all Chrono joints, motors, springs, bushings, gears, belts; SMC or NSC contact; conveyors, particle clouds, granular material. Large contact models run on **Chrono::Multicore** automatically. |
| **Finite elements** | FE line / shell / solid parts exposing every Chrono::FEA element (Euler, IGA, Timoshenko, ANCF beams and shells, corotational and ANCF bricks, tetrahedra), multiphysics (thermal, thermo-elastic, Neo-Hookean, electrostatics), CSG geometry and CAD / STL / mesh import, graded tetrahedral meshing with boundary-quality checks, connection areas, Craig-Bampton reduction, peridynamics. |
| **Vehicles** | 19 predefined Chrono::Vehicle models, JSON vehicles, vehicles assembled from subsystem templates, tracked vehicles, rigid and SCM terrains, drivers and vehicle performance metrics. |
| **Acoustics** | WBM acoustics as an additional analysis: sound radiated by a vibrating rigid body *or flexible FE Solid Part* (from a transient or a frequency-domain study), acoustic models built on the map (fluid domains, obstacles, walls, sources, plane waves, microphone arrays), or any model of the WBM application. Hybrid FE–wave based solver with native sparse solvers (Apple Accelerate, Intel oneMKL Pardiso) and parallel frequency sweeps. |
| **Results** | Time histories or FFT plots, frequency-response and acoustic spectra, 3D animation colored by displacement / stress / temperature / named scalar fields, force and moment vectors, mode shapes and operating deflection shapes, 3D pressure-field viewer, metrics, CSV export, models saved together with their results. |

## Repository layout

| Path | Contents |
|---|---|
| [`omp/`](omp/README.md) | **OpenMultiPhysics** application: GUI (`omp`), CLI (`omp-cli`), model, assembly, studies, component library, examples (`src/demos`, WBM examples in `src/demos/wbm`), the Chrono bridge (`bridge/`, C++), integration tests (`tests/`, one test per file). Full user documentation: [`omp/README.md`](omp/README.md). |
| [`wbm/`](wbm/README.md) | **WBM acoustics** crate: wave based method solver for 2D / 3D steady-state acoustics (Pluymers 2006, Bergen 2010) with hybrid FE–WB, its own GUI (`wbm`) and CLI (`wbm-cli`), validation tests and models. Documentation: [`wbm/README.md`](wbm/README.md). |
| `chrono/` | Project Chrono sources (git submodule, `keonjoe/chrono` `develop`), with a few fixes marked "OpenMultiPhysics fix". Its own CI builds the prebuilt release packages that OpenMultiPhysics consumes. |
| `scripts/` | `build_chrono.sh` (local Chrono build), `fetch_chrono.sh` (prebuilt Chrono packages), `fetch_thrust.sh` (Thrust headers for Chrono::Multicore), `fetch_occt_windows.sh`, `package.sh` (portable archive). |
| `.github/workflows/` | Cross-platform build and packaging of OpenMultiPhysics. |

```
Rust GUI / CLI (omp)  ──►  model map · run & case setup · results
        │
        ▼
validate.rs (model rules) · fe/ (geometry, meshing, areas) · assemble.rs (port network → Chrono objects)
        │  C ABI
        ▼
bridge/*.cpp ──► Chrono::Core / FEA / Modal / Multicore / Vehicle / Peridynamics (+ PardisoMKL, MUMPS)
        │
        ▼
run.rs: transient · static · modal · frequency-domain study ──► additional analyses (wbm crate: acoustics)
```

## Getting started

Requirements: Rust (stable), CMake, a C++17 compiler, Eigen3, and for Chrono::Multicore an
OpenMP runtime (macOS: `brew install cmake ninja eigen libomp`; Debian / Ubuntu:
`sudo apt install cmake ninja-build libeigen3-dev`). OpenCASCADE is optional (CAD import).

```bash
git clone --recursive https://github.com/keonjoe/OpenMultiPhysics
cd OpenMultiPhysics
scripts/fetch_chrono.sh        # prebuilt Chrono package for this platform (or:)
scripts/build_chrono.sh        # build the bundled Chrono (core, modal, vehicle, peridynamics, multicore)
cargo run --release -p omp                         # GUI
cargo run --release -p omp --bin omp-cli -- list   # examples
cargo run --release -p omp --bin omp-cli -- run slider_crank
cargo run --release -p wbm --bin wbm               # standalone WBM acoustics application
```

The GUI opens with the **Example library** (141 models: Chrono demo ports, the Nami scooter / steering-column study, analytical
validation cases, frequency-response and vibro-acoustic models, the WBM acoustics examples).

## Tests

```bash
cargo test --release -p omp -p wbm          # all tests
OMP_SKIP_SLOW=1 cargo test --release -p omp # skip the vehicle / acoustic example runs
cargo test --release -p omp --test frequency_response_sdof   # one test
```

Each integration test is its own file in `omp/tests/` and `wbm/tests/` (shared helpers in
`tests/common/`). They compare OpenMultiPhysics results with closed-form solutions — free
fall, compound pendulum, damped oscillator, sliding and rolling on a slope, cantilever
deflection for every beam / shell / solid element, the large-deflection elastica, simply
supported beam modes, single-DOF and beam frequency responses, the exact radiation of an
oscillating sphere, WBM scattering and radiation references — and mirror Chrono's
`benchmark_tests` (pendulum chains, mixer NSC, ANCF beams / shells / bricks, HHT, FEA contact,
sparse solvers, Chrono::Multicore settling, HMMWV double lane change; the M113 acceleration mirror is marked ignored: it exposes a known issue). See
the validation tables in [`omp/README.md`](omp/README.md#validation-cargo-test---release--p-omp)
and [`wbm/README.md`](wbm/README.md#validation-wbm-cli-validate).

## Continuous integration and packages

`chrono/.github/workflows/build-releases.yml` builds Project Chrono (with Chrono::Multicore,
Thrust headers, and PardisoMKL on Linux / Windows) and publishes prebuilt packages.
`.github/workflows/build.yml` fetches those packages, builds OpenMultiPhysics on Linux x86_64,
Windows x86_64 and macOS arm64, verifies that CAD import, Chrono::Multicore and the sparse
direct solvers are enabled, and uploads self-contained archives (`scripts/package.sh`); tags
`v*` publish a release.

## References

* Project Chrono: <https://projectchrono.org>, A. Tasora et al., *Chrono: An open source
  multi-physics dynamics engine*, 2016.
* B. Pluymers, *Wave based modelling methods for steady-state vibro-acoustics*, PhD thesis,
  KU Leuven, 2006; B. Bergen, *Wave based modelling techniques for unbounded acoustic
  problems*, PhD thesis, KU Leuven, 2010.
