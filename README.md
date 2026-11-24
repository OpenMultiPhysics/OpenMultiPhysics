# OpenMultiPhysics

OpenMultiPhysics is a desktop application for building, solving and post-processing
multibody and multiphysics models. You place components on a 2D **model map** — rigid bodies,
finite element parts, joints, springs, motors, power-train shafts, loads and supports,
vehicles, acoustic domains, electrical circuits, power converters and electric drives, lumped
thermal networks, gas dynamics and combustion networks (engine cylinders, intake and exhaust
systems, mufflers, gas turbines, detonation engines) — wire them together, and run a study. All structural and multibody physics is
computed by [Project Chrono](https://projectchrono.org); steady-state acoustics is computed by
the wave based method (WBM) crate in this repository; circuits, drives and heat networks are
solved by a pure-Rust engine co-simulated with Chrono; gas dynamics, engines and exhaust
acoustics by a pure-Rust finite-volume network with chemistry, thermodynamics and transport from
[Cantera](https://cantera.org).

It is written in Rust (egui GUI, headless CLI, MCP server) on top of a thin C++ bridge to
Chrono, can be driven by a language model (built-in assistant or any MCP client), and is
packaged as self-contained archives for Linux, Windows and macOS.

## What it does

| Area | Highlights |
|---|---|
| **Model map** | Drag components from a library (0D / 1D / 2D / 3D × rigid bodies, flexible bodies, connections, boundary conditions, analyses, plus a vehicle group). Connect them by dragging between boxes or in **Edit connections** mode (click one component, then another); lines attach to the facing sides of the boxes and ports are chosen automatically or in a popup when several fit. A **physics filter** (Acoustics · Electric · Fluids & combustion · Mechanics · Thermal) narrows the library tree. Live model check, undo / redo, 3D preview of the assembled model. |
| **Studies** | **Transient** (Chrono time steppers: Euler implicit, HHT, Newmark), **static** equilibrium (linear / Newton), **modal** analysis (Chrono::Modal, undamped and damped), and **steady state (frequency domain)**: the response to harmonic loads over a frequency sweep, from Chrono's linearized mass, damping, stiffness and constraint matrices. Circuits use the same studies (transient co-simulation, DC operating point, AC sweep). Parametric **cases** run in parallel. |
| **Rigid & multibody** | Bodies from primitives, convex hulls or meshes; all Chrono joints, motors, springs, bushings, gears, belts; SMC or NSC contact; conveyors, particle clouds, granular material. Large contact models run on **Chrono::Multicore** automatically. |
| **Finite elements** | FE line / shell / solid parts exposing every Chrono::FEA element (Euler, IGA, Timoshenko, ANCF beams and shells, corotational and ANCF bricks, tetrahedra), multiphysics (thermal, thermo-elastic, Neo-Hookean, electrostatics), CSG geometry and CAD / STL / mesh import, graded tetrahedral meshing with boundary-quality checks, connection areas, Craig-Bampton reduction, peridynamics. |
| **Electrical & drives** | Pure-Rust circuit engine (modified nodal analysis, TR-BDF2 / trapezoidal / BDF2 / backward Euler with adaptive steps and located switching instants, switches and diodes iterated to consistency, Newton for Shockley diodes, AC small-signal sweep): R / L / C, transformers, sources, controlled sources, diodes, MOSFETs, IGBTs with loss and junction-temperature models, half / H-bridges and three-phase inverters, PMSM / induction / DC machines with FOC, V/Hz and DC-drive controllers, meters, impedance probes and engineering calculators. A motor's shaft port wired to a Chrono shaft co-simulates the drive with the mechanics. |
| **Heat transfer** | Lumped thermal network (thermal masses, conduction, convection, radiation, coolant flow with pump, fixed temperatures, heat sources); electrical components carry a heat port and heat themselves; heat ports wire to painted surfaces of thermal FE parts to couple the network with the finite element temperature field. |
| **Vehicles** | 19 predefined Chrono::Vehicle models, JSON vehicles, vehicles assembled from subsystem templates, tracked vehicles, rigid and SCM terrains, drivers and vehicle performance metrics. |
| **Gas dynamics & combustion** | Cantera mechanisms (thermodynamics, equilibrium, detailed kinetics, flame speeds) or calibrated global chemistry; 0D volumes, plenums and combustors; quasi-1D shock-capturing pipes (tapered, conical, horn, tabulated), mufflers, Helmholtz / quarter-wave resonators; valves, orifices, nozzles with thrust, turbo compressors (surge) and turbines; **engine cylinders** (Wiebe or Cantera kinetics, direct injection, Woschni / Hohenberg) driving Chrono crank shafts or 3D pistons; reactive annuli for rotating detonation engines; exhaust noise at microphones and plane-wave transmission loss in the frequency domain. |
| **Acoustics** | WBM acoustics as an additional analysis: sound radiated by a vibrating rigid body *or flexible FE Solid Part* (from a transient or a frequency-domain study), acoustic models built on the map (fluid domains, obstacles, walls, sources, plane waves, microphone arrays), or any model of the WBM application. Hybrid FE–wave based solver with native sparse solvers (Apple Accelerate, Intel oneMKL Pardiso) and parallel frequency sweeps. |
| **AI assistant & MCP** | A built-in chat **assistant** (Anthropic, or any OpenAI-compatible endpoint including local Ollama / LM Studio) and an **MCP server** (`omp-mcp`) for Claude Desktop, Claude Code, Cursor and other MCP clients: both build, edit, run and inspect models through the same tool layer, working live in the open window with undo. |
| **Results** | Time histories or FFT plots, frequency-response and acoustic spectra, 3D animation colored by displacement / stress / temperature / named scalar fields, force and moment vectors, mode shapes and operating deflection shapes, 3D pressure-field viewer, metrics, CSV export, models saved together with their results. |

## Repository layout

| Path | Contents |
|---|---|
| [`omp/`](omp/README.md) | **OpenMultiPhysics** application: GUI (`omp`), CLI (`omp-cli`), MCP server (`omp-mcp`), model, assembly, studies, component library, circuit engine (`src/circuit`), lumped thermal network (`src/thermal_net.rs`), AI assistant and MCP tool layer (`src/mcp`), examples (`src/demos`, WBM examples in `src/demos/wbm`), the Chrono bridge (`bridge/`, C++), integration tests (`tests/`, one test per file). Full user documentation: [`omp/README.md`](omp/README.md). |
| [`wbm/`](wbm/README.md) | **WBM acoustics** crate: wave based method solver for 2D / 3D steady-state acoustics (Pluymers 2006, Bergen 2010) with hybrid FE–WB, its own GUI (`wbm`) and CLI (`wbm-cli`), validation tests and models. Documentation: [`wbm/README.md`](wbm/README.md). |
| `cantera/` | [Cantera](https://github.com/Cantera/cantera) v3.2.0 sources (git submodule), optional chemistry of the gas dynamics network: `scripts/fetch_cantera.sh` downloads the prebuilt conda-forge package into `build/cantera` (used by CI), `scripts/build_cantera.sh` builds these sources there instead. |
| `chrono/` | Project Chrono sources (git submodule, `keonjoe/chrono` `develop`), with a few fixes marked "OpenMultiPhysics fix". Its own CI builds the prebuilt release packages that OpenMultiPhysics consumes. |
| `scripts/` | `fetch_cantera.sh` (prebuilt Cantera), `build_cantera.sh` (Cantera from source), `build_chrono.sh` (local Chrono build), `fetch_chrono.sh` (prebuilt Chrono packages), `fetch_thrust.sh` (Thrust headers for Chrono::Multicore), `fetch_occt_windows.sh`, `package.sh` (portable archive). |
| `.github/workflows/` | Cross-platform build and packaging of OpenMultiPhysics. |

```
Rust GUI / CLI (omp)  ──►  model map · run & case setup · results
        │
        ▼
validate.rs (model rules) · fe/ (geometry, meshing, areas) · assemble.rs (port network → Chrono objects)
        │                                   circuit/ (electrical, drives) · thermal_net.rs (heat network)
        │  C ABI
        ▼
bridge/*.cpp ──► Chrono::Core / FEA / Modal / Multicore / Vehicle / Peridynamics (+ PardisoMKL, MUMPS)
        │
        ▼
run.rs: transient · static · modal · frequency-domain study ──► additional analyses (wbm crate: acoustics)

mcp/ (tool layer) ◄── in-app assistant (Anthropic / OpenAI-compatible)  ·  omp-mcp (MCP clients)
```

## Getting started

Requirements: Rust (stable), CMake, a C++17 compiler, Eigen3, and for Chrono::Multicore an
OpenMP runtime (macOS: `brew install cmake ninja eigen libomp`; Debian / Ubuntu:
`sudo apt install cmake ninja-build libeigen3-dev`; the GUI also needs the usual X11 / Wayland and
OpenGL development packages, see `.github/workflows/build.yml`). OpenCASCADE is optional (CAD import).

```bash
git clone --recursive https://github.com/keonjoe/OpenMultiPhysics
cd OpenMultiPhysics
scripts/fetch_chrono.sh        # prebuilt Chrono package for this platform (or:)
scripts/build_chrono.sh        # build the bundled Chrono (core, modal, vehicle, peridynamics, multicore)
scripts/fetch_cantera.sh       # optional: prebuilt Cantera chemistry (or scripts/build_cantera.sh: from source, needs Boost headers)
cargo run --release -p omp                         # GUI
cargo run --release -p omp --bin omp-cli -- list   # examples
cargo run --release -p omp --bin omp-cli -- run slider_crank
cargo run --release -p omp --bin omp-mcp           # MCP server on stdio (see omp/README.md)
cargo run --release -p wbm --bin wbm               # standalone WBM acoustics application
```

The GUI opens with the **Example library** (161 models: Chrono demo ports, the Nami scooter / steering-column study, analytical
validation cases, frequency-response and vibro-acoustic models, electrical circuits and drives,
heat transfer, gas dynamics, engines, exhaust acoustics and propulsion, the WBM acoustics examples).
The **🤖 Assistant** button opens the chat window; its **ⓘ Info** tab shows how to connect
Claude Desktop, Claude Code or Cursor to `omp-mcp`.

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
oscillating sphere, RC / RLC step responses and AC sweeps, buck / boost converters, DC / PMSM /
induction drives against steady-state formulas, lumped heat networks and electro-thermal
self-heating against exponential and steady-state solutions, WBM scattering and radiation
references — and mirror Chrono's
`benchmark_tests` (pendulum chains, mixer NSC, ANCF beams / shells / bricks, HHT, FEA contact,
sparse solvers, Chrono::Multicore settling, HMMWV double lane change; the M113 acceleration mirror is marked ignored: it exposes a known issue). See
the validation tables in [`omp/README.md`](omp/README.md#validation-cargo-test---release--p-omp)
and [`wbm/README.md`](wbm/README.md#validation-wbm-cli-validate).

## Continuous integration and packages

`chrono/.github/workflows/build-releases.yml` builds Project Chrono (with Chrono::Multicore,
Thrust headers, and PardisoMKL on Linux / Windows) and publishes prebuilt packages.
`.github/workflows/build.yml` fetches those packages, builds OpenMultiPhysics on Linux x86_64,
Windows x86_64 and macOS arm64, verifies that CAD import, Chrono::Multicore and the sparse
direct solvers are enabled, and uploads self-contained archives (`scripts/package.sh`: `omp`,
`omp-cli`, `omp-mcp` (macOS: `OpenMultiPhysics.app` plus the two command line tools), the shared libraries
grouped below `lib/` (`omp`, `chrono`, `cantera`, `mkl`, `occt`, `runtime`), Chrono vehicle data, the Cantera
mechanisms and the READMEs; the packaged CLI is smoke-tested against only the bundled libraries, and a package
without a working Cantera is an error: CI sets `OMP_REQUIRE_CANTERA=1`); tags `v*` publish a release.

## References

* Project Chrono: <https://projectchrono.org>, A. Tasora et al., *Chrono: An open source
  multi-physics dynamics engine*, 2016.
* Cantera: D. G. Goodwin, H. K. Moffat, I. Schoegl, R. L. Speth, B. W. Weber, *Cantera: An
  object-oriented software toolkit for chemical kinetics, thermodynamics, and transport
  processes*, <https://www.cantera.org> (v3.2). Engine and gas-dynamics models follow
  J. B. Heywood, *Internal Combustion Engine Fundamentals* (Wiebe, Woschni, valve flow),
  E. F. Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics* (HLLC, MUSCL),
  Moore & Greitzer (compressor characteristic and surge), Westbrook & Dryer (1981, global
  kinetics), M. L. Munjal, *Acoustics of Ducts and Mufflers*.
* Circuit, semiconductor and drive models follow the approaches of
  [PESLite](https://github.com/lonaparte/PESLite), [transistordatabase](https://github.com/upb-lea/transistordatabase)
  and [motulator](https://github.com/Aalto-Electric-Drives/motulator); the circuit calculators follow
  <https://ajengineering.github.io/circuit-calcs/calc.html>. The Nami scooter example is a port of
  [Nami-Simulator](https://github.com/keonjoe/Nami-Simulator).
* B. Pluymers, *Wave based modelling methods for steady-state vibro-acoustics*, PhD thesis,
  KU Leuven, 2006; B. Bergen, *Wave based modelling techniques for unbounded acoustic
  problems*, PhD thesis, KU Leuven, 2010.
