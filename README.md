<p align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="omp/assets/logo-wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="omp/assets/logo-wordmark-light.svg">
    <img alt="OpenMultiPhysics" src="omp/assets/logo-wordmark-light.svg" height="72">
  </picture>
</p>

OpenMultiPhysics is a desktop application for building, solving and post-processing
multibody and multiphysics models. You place components on a 2D **model map** — rigid bodies,
finite element parts, joints, springs, motors, power-train shafts, loads and supports,
vehicles, acoustic domains, electrical circuits (power converters, electric drives, compact transistors, analog/mixed-signal & digital ICs), magnetic networks and finite-element domains, lumped
thermal networks, gas dynamics and combustion networks (engine cylinders, intake and exhaust
systems, mufflers, gas turbines, detonation engines), refrigeration and heat pump cycles with real refrigerants, CFD flow domains with immersed bodies and propellers — wire them together, and run a study. All structural and multibody physics is
computed by [Project Chrono](https://projectchrono.org); steady-state acoustics is computed by
the wave based method (WBM) crate in this repository; circuits, drives and heat networks are
solved by a pure-Rust engine co-simulated with Chrono; magnetics (0D reluctance networks and 2D/3D FEM) by a pure-Rust solver using `faer` sparse direct algebra; gas dynamics, engines and exhaust
acoustics by a pure-Rust finite-volume network with chemistry, thermodynamics and transport from
[Cantera](https://cantera.org); vapor-compression refrigeration cycles by a dynamic finite-volume solver (and a quasi-steady cycle solver) on Cantera's real-fluid equations of state; 2D / 3D fluid flow by the pure-Rust lattice Boltzmann engine
[`omp-lbm`](lbm/PROTOCOL.md) on the GPU (CubeCL `wgpu` on Metal/Vulkan/DX12 and optional CUDA driver runtime), co-simulated with the mechanics and heat transfer.

It is written in Rust (egui GUI, headless CLI, MCP server) on top of a thin C++ bridge to
Chrono, can be driven by a language model (built-in assistant or any MCP client), and is
packaged as self-contained archives for Linux, Windows and macOS.

## What it does

| Area | Highlights |
|---|---|
| **Model map** | Drag components from a library (0D / 1D / 2D / 3D × rigid bodies, flexible bodies, connections, boundary conditions, analyses, plus a vehicle group). Connect them by dragging between boxes or in **Edit connections** mode (click one component, then another); lines attach to the facing sides of the boxes and interfaces are chosen automatically or in a popup when several fit. A **physics filter** (Acoustics · CFD · Chemistry · Electrical · Fluids & combustion · Magnetics · Mechanics · Thermal) narrows the library tree. Live model check, undo / redo, 3D preview of the assembled model. |
| **Studies** | **Transient** (Chrono time steppers: Euler implicit, HHT, Newmark), **static** equilibrium (linear / Newton), **modal** analysis (Chrono::Modal, undamped and damped), **steady state (frequency domain)** (linearized Chrono response, circuit AC sweep, time-harmonic MQS magnetics, gas acoustics, WBM), and **DC sweep** (`DcSweep`: 1D linear/log and nested 2D circuit parametric sweeps). Parametric **cases** run in parallel. |
| **Rigid & multibody** | Bodies from primitives, convex hulls or meshes; all Chrono joints, motors, springs, bushings, gears, belts; SMC or NSC contact; conveyors, particle clouds, granular material. Large contact models run on **Chrono::Multicore** automatically. |
| **Finite elements** | FE line / shell / solid parts exposing every Chrono::FEA element (Euler, IGA, Timoshenko, ANCF beams and shells, corotational and ANCF bricks, tetrahedra), multiphysics (thermal, thermo-elastic, Neo-Hookean, electrostatics), CSG geometry and CAD / STL / mesh import (with surface patches: B-rep faces, groups or smooth regions that areas and loads can select), graded tetrahedral and uniform hexahedral meshing with boundary-quality checks, connection areas, Craig-Bampton reduction, peridynamics. |
| **Electrical, transistors & logic** | Pure-Rust MNA circuit engine (TR-BDF2 / trapezoidal / BDF2 / backward Euler, adaptive LTE, located switching events, Newton step-halving down to `1e-15 s`, `dc_op` Gmin/source/pseudo-transient continuation, dense LU switching to `faer` sparse LU at `sparse_threshold`, DC sweep, AC small-signal sweep): passives, saturable inductors and electromechanical solenoids, transformers, controlled sources, Shockley and PWL diodes, power MOSFETs/IGBTs, EKV v2.6 NMOS/PMOS and Gummel–Poon NPN/PNP BJTs (`omp-device/v1` JSON import + optional standalone `scripts/import_tdb.py`), behavioral op-amps, comparators, Schmitt triggers, CMOS/tri-state logic gates, DFF/D-latch, clock/pattern sources, N-bit ADC/DAC, converters, PMSM/induction/DC drives with FOC/V/Hz/DC controllers, batteries, Peltier, PV, thermostats, and voice-coil transducers ([details](omp/README.md#electrical-circuits-power-electronics-and-drives)). |
| **Magnetics** | Pure-Rust 0D, 2D planar/axisymmetric, and 3D magnetic solver suite (`mag_*`): 0D MMNA reluctance networks (fringing, PCHIP $B(H)$, Steinmetz/iGSE/Bertotti core loss, scalar Jiles–Atherton hysteresis, PM demagnetization), 2D planar $A_z$ and singularity-free axisymmetric $u = r A_\phi$ FEM (`Tri3`/`Tri6`, circular/linear fixed-topology sliding-band mortar, Arkkio/MST/virtual-work torque and force, nodal FE load mapping), and 3D `Tet4`/`Tet10` scalar ($\phi_m/\phi_r$/two-potential + analytic Biot–Savart coils) and `Tet4` $H(\mathrm{curl})$ $\mathbf{A}$–$V$ Whitney edge elements (tree-cotree gauge), coupled to electrical circuits, thermal networks, `ctl_pid`, and Chrono mechanics ([details](omp/README.md#magnetics-mag_)). |
| **Heat transfer** | Lumped thermal network (thermal masses, conduction, convection, radiation, coolant flow with pump, fixed temperatures, heat sources, exothermic reactions with Arrhenius kinetics, heat pipes with a capillary limit, shaft-driven coolant pumps); electrical components carry a heat interface and heat themselves; heat interfaces wire to painted surfaces of thermal FE parts to couple the network with the finite element temperature field. A cross-domain **PID controller** measures any result channel and drives a heat source, pump speed (through a speed motor on its shaft), fan film coefficient, fixed temperature, electrical source, drive reference, Chrono motor / torque set-point, valve opening or compressor speed (battery cooling, thermoelectric fridge, liquid-cooled power electronics, cruise control). Gas volumes, pipes and engine cylinders have heat interfaces to the same network. |
| **Vehicles** | 19 predefined Chrono::Vehicle models, JSON vehicles, vehicles assembled from subsystem templates, tracked vehicles, rigid and SCM terrains, drivers and vehicle performance metrics. |
| **Gas dynamics & combustion** | Cantera mechanisms (thermodynamics, equilibrium, detailed kinetics, flame speeds) or calibrated global chemistry; 0D volumes, plenums and combustors; quasi-1D shock-capturing pipes (tapered, conical, horn, tabulated), mufflers, Helmholtz / quarter-wave resonators; valves, orifices, nozzles with thrust, turbo compressors (surge) and turbines; **engine cylinders** (Wiebe or Cantera kinetics, direct injection, Woschni / Hohenberg) driving Chrono crank shafts or 3D pistons; reactive annuli for rotating detonation engines; exhaust noise at microphones and plane-wave transmission loss in the frequency domain. Stand-alone **chemistry** studies (equilibrium, properties, transport, ignition delay, flame speed) and a reactor time history whose wall can exchange heat with a thermal network, with reaction-path diagrams of the results. |
| **Refrigeration & heat pumps** | Vapor-compression loops with phase change in R-134a, R-744 (CO2, sub- and transcritical), R-718 (water), R-50 (methane) and the cryogens nitrogen, oxygen and hydrogen, properties tabulated from Cantera's pure-fluid equations of state; compressors (volumetric / isentropic efficiency; speed, thermostat or Chrono-shaft drive), segmented ε-NTU condensers / gas coolers and evaporators (air or water streams in cross / counter / parallel flow, or walls), thermostatic, capillary / orifice and high-pressure control valves, receivers, suction accumulators, internal heat exchangers; subcooling or refrigerant-charge closures; dynamic transients with refrigerant mass and energy storage, pressure drops, pressure equalization and refrigerant migration while a compressor stands (or quasi-steady); coupled to the thermal network (cold rooms, cabinets, cascade exchangers) and to motors; p–h and T–s diagrams. |
| **CFD (lattice Boltzmann)** | Pure-Rust GPU engine [`omp-lbm`](lbm/PROTOCOL.md) (CubeCL `wgpu` on Metal / Vulkan / DX12 + optional CUDA driver runtime): 2D (`D2Q9`) and 3D (`D3Q19` / `D3Q27`, `FP32` or `FP16S` storage, Smagorinsky–Lilly LES, multi-GPU and intra-GPU sub-domains) fluid domains with far-field / periodic / wall faces, single-phase VOF free surface (`cfd_liquid`), Lagrangian point particles (`cfd_particles`), an optional temperature field with buoyancy or a passive one, and transported gas species; **gas inlets** that feed the exhaust of a gas network (mass, enthalpy, composition conserved) into the box; **immersed bodies** that move with Chrono bodies (fluid force and torque back on them) and exchange heat with the thermal network (convection correlation from the local flow, or the resolved temperature field); **propellers and fans** (actuator disks with blade element theory, or resolved blades) spun by Chrono shafts (aerodynamic torque on the shaft, thrust on the mount, C_T / C_P / figure of merit, tonal rotor noise as the source of a wave based acoustic model); flow probes; domains that follow a flying body; a CFD result view of the flow field. |
| **Acoustics** | WBM acoustics as an additional analysis: sound radiated by a vibrating rigid body *or flexible FE Solid Part* (from a transient or a frequency-domain study), acoustic models built on the map (fluid domains, obstacles, walls, sources, plane waves, microphone arrays), or any model of the WBM application; CFD rotors act as tonal sources of a wave based model. Hybrid FE–wave based solver with native sparse solvers (Apple Accelerate, Intel oneMKL Pardiso) and parallel frequency sweeps. |
| **Optimization, surrogates & UQ** | Pure-Rust `omp/src/opt/` subsystem: DOE (`MaximinLhs`, `Sobol`, `Halton`, `Ccd`), `BayesianOpt` (Matérn-5/2 ARD GP), active IPOP-`CmaEs`, `Nsga2`, `Bobyqa`, `NelderMead`, `LbfgsB` (`slsqp_penalty`), `MultiFidelity` (`CoKriging` & surrogate screening), pure-Rust `MlpPinn` / `Rbf` / `Pce` surrogates, forward AD (`Dual64`, `DualC64`) + Tier-A discrete adjoints, and correlated `GaussianCopula` Monte Carlo UQ (Sobol indices, $P_f$, $\beta$, $C_p/C_{pk}$). |
| **AI assistant & MCP** | A built-in chat **assistant** (signed-in ACP agents — Claude Code, Codex, Antigravity — or Anthropic / OpenAI-compatible APIs including local Ollama / LM Studio) and an **MCP server** (`omp-mcp`) for Claude Desktop, Claude Code, Antigravity, Cursor and other MCP clients: both build, edit, run and inspect models through the same tool layer, working live in the open window with undo. Screenshots and files can be attached to a chat message ([details](omp/README.md#ai-assistant-and-mcp)). |
| **3D rendering** | Every 3D view has a render preset: Raster, Enhanced (ray-traced shadows, ambient occlusion and reflections, denoised) and Path traced (progressive, with refraction), on the application's own `wgpu` device (Metal, Vulkan, DX12) with a compute-shader BVH tracer and hardware ray queries where the adapter has them. Data-faithful colors that follow the legend, CFD and 3D magnetics volumes, free-surface water, glass, emission and texture materials, HDR environments, shadow catcher. **Render export** and `omp-cli render` write PNG, 16-bit PNG and OpenEXR (with albedo, normal, depth and field-value layers) stills, sequences along orbit, keyframe or follow camera paths, GIF and MP4 videos, with optional Intel Open Image Denoise; `.usda` (OpenUSD) and glTF export for other renderers. See [3D rendering](omp/README.md#3d-rendering). |
| **Results** | Time histories or FFT plots, frequency-response and acoustic spectra, 3D animation colored by displacement / stress / temperature / named scalar fields, force and moment vectors, mode shapes and operating deflection shapes, 3D pressure-field viewer, engine indicator diagrams (p–V, heat release, IMEP per cycle), reaction-path diagrams, metrics, CSV export, PNG / GIF / MP4 export of animations, models saved together with their results. |

## Repository layout

| Path | Contents |
|---|---|
| [`omp/`](omp/README.md) | **OpenMultiPhysics** application: GUI (`omp`), CLI (`omp-cli`), MCP server (`omp-mcp`), model, assembly, studies, component library, circuit engine (`src/circuit`), magnetics (`src/mag`), lumped thermal network (`src/thermal_net.rs`), optimization / surrogates / PINNs / UQ (`src/opt`), AI assistant and MCP tool layer (`src/mcp`), examples (`src/demos`, WBM examples in `src/demos/wbm`), the Chrono bridge (`bridge/`, C++), integration tests (`tests/`, one test per file). Full user documentation: [`omp/README.md`](omp/README.md). |
| [`wbm/`](wbm/README.md) | **WBM acoustics** crate: wave based method solver for 2D / 3D steady-state acoustics (Pluymers 2006, Bergen 2010) with hybrid FE–WB, its own GUI (`wbm`) and CLI (`wbm-cli`), validation tests and models. Documentation: [`wbm/README.md`](wbm/README.md). |
| `cantera/` | [Cantera](https://github.com/Cantera/cantera) v3.2.0 sources (git submodule), optional chemistry of the gas dynamics network: `scripts/fetch_cantera.sh` downloads the prebuilt conda-forge package into `build/cantera` (used by CI), `scripts/build_cantera.sh` builds these sources there instead. |
| [`lbm/`](lbm/PROTOCOL.md) | **Lattice Boltzmann CFD engine** (`omp-lbm`, MIT OR Apache-2.0): an independent implementation from the published lattice Boltzmann literature: pure-Rust GPU solver on CubeCL (`wgpu` for Metal/Vulkan/DX12 + optional CUDA driver runtime), supporting `D2Q9` / `D3Q19` / `D3Q27`, `FP32` / `FP16S`, Smagorinsky–Lilly LES, thermal advection–diffusion (`D2Q5` / `D3Q7`), transported species and Arrhenius reactions, moving solids and immersed-boundary coupling, VOF free surface, Lagrangian particles, and multi-GPU / intra-GPU sub-domains. Protocol specification: [`lbm/PROTOCOL.md`](lbm/PROTOCOL.md). |
| `chrono/` | Project Chrono sources (git submodule, `OpenMultiPhysics/chrono` `develop`), with upstream-targeted physics and solver fixes. Its own CI builds the prebuilt release packages that OpenMultiPhysics consumes. |
| `solidcraft/` | The embedded parametric CAD engine of the geometry editor: a reduced, modified copy of [SolidCraft](https://github.com/tangency-labs/solidcraft) (git submodule, [`keonjoe/solidcraft-embedded`](https://github.com/keonjoe/solidcraft-embedded)) with its own license files (see [License](#license)). The OpenMultiPhysics editor is based on SolidCraft and is not endorsed by its maintainers. |
| `scripts/` | `fetch_cantera.sh` (prebuilt Cantera), `build_cantera.sh` (Cantera from source), `build_chrono.sh` (local Chrono build, with the Chrono unit tests unless `OMP_CHRONO_TESTS=OFF`; run them with `ctest --test-dir build/chrono -R <name>`), `fetch_chrono.sh` (prebuilt Chrono packages), `fetch_thrust.sh` (Thrust headers for Chrono::Multicore), `fetch_occt_windows.sh`, `import_tdb.py` (optional standalone stdlib converter from local `transistordatabase` JSON to `omp-device/v1`), `package.sh` (portable archive). |
| `.github/workflows/` | Cross-platform build and packaging of OpenMultiPhysics. |
| `LICENSE-MIT`, `LICENSE-APACHE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, `licenses/` | License of OpenMultiPhysics (MIT or Apache 2.0, at your option), copyright notice, acknowledgements of the software it builds on, and their license texts (see [License](#license)). |

```
Rust GUI / CLI (omp)  ──►  model map · run & case setup · results
        │
        ▼
validate.rs (model rules) · fe/ (geometry, meshing, areas) · assemble.rs (interface network → Chrono objects)
        │                     circuit/ (MNA, EKV/BJT/logic, drives) · mag/ (0D MMNA, 2D/3D FEM) · thermal_net.rs
        │  C ABI
        ▼
bridge/*.cpp ──► Chrono::Core / FEA / Modal / Multicore / Vehicle / Peridynamics (+ PardisoMKL, MUMPS)
cfd/ ──pipe──► omp-lbm (pure-Rust CubeCL lattice Boltzmann on wgpu / CUDA)
        │
        ▼
run.rs: transient · static · modal · frequency-domain · DC sweep study ──► additional analyses (wbm crate: acoustics)
        ▲
opt/ (DOE · BayesianOpt · CMA-ES · NSGA-II · L-BFGS-B · Co-Kriging · MlpPinn · forward AD · Monte Carlo UQ)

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
cargo build --release -p lbm --bin omp-lbm             # pure-Rust GPU CFD engine (wgpu + optional CUDA driver runtime)
cargo run --release -p lbm --bin omp-lbm -- --selftest # optional: run GPU kernel self-tests on all compute devices
cargo run --release -p omp                             # GUI
cargo run --release -p omp --bin omp-cli -- list   # examples
cargo run --release -p omp --bin omp-cli -- info --require-lbm   # verify omp-lbm availability
cargo run --release -p omp --bin omp-cli -- cfd-devices          # list wgpu / CUDA devices for CFD
cargo run --release -p omp --bin omp-cli -- run slider_crank
cargo run --release -p omp --bin omp-cli -- render slider_crank --out slider_crank.png --preset pt   # 3D scene to an image
cargo run --release -p omp --bin omp-cli -- opt opt_spring_mass_tuning --out opt.ompr
cargo run --release -p omp --bin omp-cli -- mc  mc_tolerance_stackup_circuit_thermal --out mc.ompr
cargo run --release -p omp --bin omp-mcp           # MCP server on stdio (see omp/README.md)
cargo run --release -p wbm --bin wbm               # standalone WBM acoustics application
```

`--release` is the development profile: incremental, without link-time optimization, and with `opt-level = 1`
for the workspace crates (dependencies and the `wbm` / `omp-cad` numerics crates keep `opt-level = 3`), so an
edit rebuilds quickly. The packages are built with the `dist` profile (`opt-level = 3`, thin LTO, output in
`target/dist`): use `cargo build --profile dist -p omp --bins` (and `-p lbm --bin omp-lbm`) for the fastest
executables, for example to measure run times, and `scripts/package.sh` to assemble a package from them.

The GUI's home view (🏠: Start, Recent and Examples pages) holds the **Example library** (237 models: Chrono demo ports, the Nami scooter / steering-column study, application examples (wind-turbine drivetrain, elevator hoist, washing machine), analytical
validation cases, frequency-response and vibro-acoustic models, electrical circuits and drives,
robotics, heat transfer, gas dynamics, engines, exhaust acoustics and propulsion (including a rocket nozzle), refrigeration and heat pumps, cold room and engine-cooling systems, a micro-turbine genset, CFD flow and fluid–structure interaction, chemistry studies, the WBM acoustics examples).
The **🤖 Assistant** button opens the chat window; its **ⓘ Info** tab shows how to connect
Claude Desktop, Claude Code, Antigravity or Cursor to `omp-mcp`.

## Tests

```bash
cargo test --release -p omp --test thermal                                 # one physics module
cargo test --release -p omp --test mechanics -- frequency_response_sdof    # one test in a module
cargo test --release -p omp -p wbm                                         # all tests
OMP_SKIP_SLOW=1 cargo test --release -p omp                                # skip the vehicle / acoustic example runs
```

Integration tests in `omp/tests/` are grouped into per-physics-module binaries (`omp/tests/<module>/main.rs`:
`acoustics`, `cfd`, `circuit`, `contact`, `control`, `core`, `daq`, `demos`, `electrostatics`, `fea`, `fluids`,
`fmi`, `gas`, `hydraulics`, `life`, `magnetics`, `mechanics`, `mesh`, `opt`, `pde`, `platform`, `post3d`, `refrig`,
`rom`, `solver`, `stream`, `thermal`, `valvetrain`, `vehicle`; shared helpers in
`omp/tests/common/`), so individual domains compile and run without building the entire suite.
`wbm/tests/` uses one file per test. They compare OpenMultiPhysics results with closed-form solutions — free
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
mechanisms, the READMEs and the license files (see [License](#license)); the packaged CLI is smoke-tested against only the bundled libraries, and a package
without a working Cantera is an error: CI sets `OMP_REQUIRE_CANTERA=1`); tags `v*` publish a release.

## License

OpenMultiPhysics (the code of this repository: `omp/`, `lbm/`, `wbm/`, `cad/`, `omp-fmu/`, `pyomp/`, `web/`,
`scripts/`) is licensed under either of

* the [Apache License, Version 2.0](LICENSE-APACHE), or
* the [MIT License](LICENSE-MIT),

at your option (SPDX: `MIT OR Apache-2.0`). Both are permissive, non-copyleft licenses; the Apache License
also includes an express patent license from contributors.

The libraries it builds on keep their own licenses: see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the texts in [licenses/](licenses). The main ones:

| Component | License |
|---|---|
| Project Chrono, Cantera, SUNDIALS | BSD 3-Clause |
| Rust crates (`omp`, `lbm` / CubeCL, `wbm`, egui and others), yaml-cpp, fmt | mostly MIT / Apache 2.0 |
| `wasmi` WebAssembly interpreter (user-code plugins), with `wasmparser` / `wat` | MIT or Apache 2.0 (`wasmparser` / `wat`: Apache 2.0 with LLVM exception, Apache 2.0 or MIT) |
| Eigen, Spectra | MPL 2.0 (file-level copyleft: applies to their files only) |
| `smartstring`, `buildid` (Rust crates, through `rhai` and CubeCL) | MPL 2.0, used unmodified; source on crates.io (https://crates.io/crates/smartstring, https://crates.io/crates/buildid) |
| GCC runtime libraries (`libstdc++`, `libgcc_s`, `libgomp`, `libgfortran`, `libatomic`; Linux packages) | GPL 3 with the GCC Runtime Library Exception 3.1, which permits distribution with programs under other licenses; texts in `licenses/gcc-runtime/` |
| Open CASCADE (CAD import), FFmpeg in its Windows build | LGPL 2.1, linked as replaceable shared libraries |
| `ffmpeg` program (MP4 export, `lib/ffmpeg`) | LGPL 2.1 / 3 build without GPL or nonfree parts, run as a separate, replaceable program (source: `lib/ffmpeg/SOURCE.txt`) |
| Intel oneMKL (Linux / Windows packages) | Intel Simplified Software License (binary redistribution) |
| Intel Open Image Denoise (optional denoiser of the 3D renderer; not in the packages, downloaded on request by `omp-cli oidn-install`) | Apache 2.0 (its third-party notices are downloaded with it) |
| `obvhs` (BVH construction of the path tracer), `exr` (OpenEXR files) | `obvhs`: MIT or Apache 2.0; `exr`: BSD 3-Clause |
| Embedded CAD engine (`solidcraft/`, "based on SolidCraft"), `cadmpeg` file readers | SolidCraft: MIT or Apache 2.0; its `solidcore` geometry kernel (a port of NVIDIA USD BRep) and `cadmpeg`: Apache 2.0; two embedded fonts: SIL OFL 1.1 |
| Four 1k HDR environment maps (Poly Haven, in `omp/assets/hdri/`) | CC0 1.0 Universal (public domain dedication) |

Parts that are not covered by this license:

* `chrono/` and `cantera/` are git submodules with their own license files.
* `solidcraft/` is a git submodule (a modified copy of SolidCraft) with its own license files: the code is
  MIT OR Apache-2.0 (`LICENSE-MIT`, `LICENSE-APACHE`), the vendored `solidcore` kernel is Apache-2.0 only
  (`solidcore/LICENSE`, `solidcore/NOTICE`), and the SolidCraft name, logo and icon artwork are under the
  SolidCraft Brand Licence (`LICENSE-BRAND`), which gives no right to use them outside SolidCraft. Copies of
  its license texts are in [licenses/solidcraft](licenses/solidcraft) and [licenses/solidcore](licenses/solidcore).

Trademarks: the SolidCraft name and logo belong to the SolidCraft maintainers; the CAD editor of
OpenMultiPhysics is based on SolidCraft and is not affiliated with or endorsed by them. The Chrono vehicle
data (`data/vehicle`) contains models named after real vehicles (for example Gator, Unimog, G-Class, Polaris,
HMMWV); these names are trademarks of their owners, used for identification only.

`scripts/package.sh` puts `LICENSE-MIT`, `LICENSE-APACHE`, `NOTICE`, the third-party notices, every license text, the licenses of all Rust crates, and
an inventory of the bundled libraries into each package, and stops if a
GPL library would be shipped (release builds also stop if a library has no license text). The same
information is in the application (**? → Licenses and acknowledgements**, `omp-cli licenses`).

The Python wheels of `pyomp` and the FMUs exported by OpenMultiPhysics carry the same texts: `LICENSE-MIT`,
`LICENSE-APACHE`, `THIRD_PARTY_NOTICES.md` and `licenses/` (in a wheel under `<dist-info>/licenses`, in an FMU
under `documentation/`). An FMU exported from a plain `cargo build` has no license texts, and its export notes say
so. The `omp-web` artifact ships the license files and `RUST_CRATES.txt`. Packages do not embed paths of the
build machine. `scripts/fetch_ffmpeg.sh` downloads a pinned BtbN FFmpeg release and checks its SHA-256.

Product and company names (Abaqus, Nastran, MATLAB, Simulink, SolidCraft, NVIDIA, Omniverse, CUDA, OpenUSD,
Khronos, glTF, Houdini, NI, LabVIEW, TDMS, ASAM, MDF, Tektronix, Keysight, Rigol, ParaView, Blender, Anthropic,
Claude, OpenAI, Codex, Cursor, Google, Antigravity, Kubernetes, Slurm, Modelica, and the vehicle names in Chrono's
vehicle models) are trademarks of their owners, used for identification only. OpenMultiPhysics is not affiliated
with, sponsored by or endorsed by them. The names "OpenMultiPhysics" and "OMP" and the logo are covered by
[TRADEMARKS.md](TRADEMARKS.md).

Contributions: see [CONTRIBUTING.md](CONTRIBUTING.md) (MIT OR Apache-2.0, Developer Certificate of Origin sign-off).

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this repository
by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or
conditions.

## References

* Project Chrono: <https://projectchrono.org>, A. Tasora et al., *Chrono: An open source
  multi-physics dynamics engine*, 2016.
* Lattice Boltzmann CFD (`omp-lbm`, MIT OR Apache-2.0): pure-Rust CubeCL solver using Esoteric Pull in-place streaming
  and FP16S shifted 16-bit storage after M. Lehmann et al.,
  *Accuracy and performance of the lattice Boltzmann method with 64-bit, 32-bit, and customized 16-bit number formats*,
  Phys. Rev. E 106, 015308, 2022, and M. Lehmann, *Esoteric Pull and Esoteric Push: Two Simple In-Place Streaming Schemes
  for the Lattice Boltzmann Method on GPUs*, Computation 10(6), 92, 2022.
  Rotor noise follows L. Gutin (1936) / M. E. Goldstein,
  *Aeroacoustics* (1976); convection correlations Churchill & Bernstein (1977), Ranz & Marshall (1952), Churchill & Chu (1975);
  moving-boundary forces after Wen et al., *J. Comput. Phys.* 266 (2014); battery decomposition kinetics after
  Hatchard et al., *J. Electrochem. Soc.* 148 (2001).
* Cantera: D. G. Goodwin, H. K. Moffat, I. Schoegl, R. L. Speth, B. W. Weber, *Cantera: An
  object-oriented software toolkit for chemical kinetics, thermodynamics, and transport
  processes*, <https://www.cantera.org> (v3.2). Engine and gas-dynamics models follow
  J. B. Heywood, *Internal Combustion Engine Fundamentals* (Wiebe, Woschni, valve flow),
  E. F. Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics* (HLLC, MUSCL),
  Moore & Greitzer (compressor characteristic and surge), Westbrook & Dryer (1981, global
  kinetics), M. L. Munjal, *Acoustics of Ducts and Mufflers*.
* Circuit, semiconductor and drive models follow the approaches of
  [PESLite](https://github.com/lonaparte/PESLite), [transistordatabase](https://github.com/upb-lea/transistordatabase)
  (methodology reference only; zero GPLv3 code or data is bundled, with generic presets from open sources, cited in the code,
  `omp-device/v1` JSON import, and optional standalone `scripts/import_tdb.py`)
  and [motulator](https://github.com/Aalto-Electric-Drives/motulator); the circuit calculators follow
  <https://ajengineering.github.io/circuit-calcs/calc.html>. Compact transistor models follow
  C. C. Enz, F. Krummenacher, E. A. Vittoz (EKV v2.6 MOSFET, *Analog Integr. Circuits Signal Process.* 8, 1995)
  and H. K. Gummel, H. C. Poon (*Bell Syst. Tech. J.* 49, 1970). The Nami scooter example is a port of
  [Nami-Simulator](https://github.com/keonjoe/Nami-Simulator).
* Magnetics solvers and material/loss models: F. N. Fritsch & R. E. Carlson (1980, monotone PCHIP $B(H)$);
  C. P. Steinmetz (1892), K. Venkatachalam et al. (PESC 2002, iGSE), G. Bertotti (*IEEE Trans. Magn.* 24, 1988),
  D. C. Jiles & D. L. Atherton (*J. Magn. Magn. Mater.* 61, 1986); A. Arkkio (1987, air-gap torque),
  J.-L. Coulomb & G. Meunier (*IEEE Trans. Magn.* 20, 1984, virtual work); O. Biro & K. Preis (*IEEE Trans. Magn.* 25, 1989)
  and J. B. Manges & Z. J. Cendes (*IEEE Trans. Magn.* 31, 1995, tree-cotree gauge & $H(\mathrm{curl})$ $\mathbf{A}$–$V$);
  J. D. Hanson & S. P. Hirshman (*Phys. Plasmas* 9, 2002, Biot–Savart straight segments).
* B. Pluymers, *Wave based modelling methods for steady-state vibro-acoustics*, PhD thesis,
  KU Leuven, 2006; B. Bergen, *Wave based modelling techniques for unbounded acoustic
  problems*, PhD thesis, KU Leuven, 2010.
