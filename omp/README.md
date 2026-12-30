# OpenMultiPhysics (`omp`) — Application User Manual & Documentation Index

OpenMultiPhysics is a desktop, CLI, Python (`pyomp`), real-time streaming (`omp-stream`),
single-user web (`omp-server` / `omp-web`), and AI/MCP-driven multiphysics modeling and
post-processing environment written in Rust. It ships **392 library components**, **773 built-in
examples**, and **168 MCP tools** spanning multibody dynamics, finite elements, GPU continuum
solvers, electromagnetics, circuits, PCB SI/PI, heat transfer, CFD, gas dynamics & combustion,
chemistry, refrigeration, hydraulics, acoustics, robotics, and design-space optimization / UQ.

You author shared 1D/2D/3D parametric geometry in the embedded CAD engine (`solidcraft/`), place
components on a 2D **model map**, wire their typed domain interfaces together, set case parameters,
and run transient, static, modal, buckling, steady-state frequency-domain, or DC-sweep studies.
Structural and multibody dynamics run on [Project Chrono](https://projectchrono.org) (Core, FEA,
Modal, Multicore, Vehicle, Peridynamics, Sensor, FSI-TDPF in `../chrono`); GPU fluid and continuum
physics run on pure-Rust CubeCL helpers (`omp-lbm`, `omp-mpm`, `omp-vbd`); steady-state acoustics
runs on the wave based method (`../wbm`); gas and chemical kinetics use [Cantera](https://cantera.org);
and electrical, magnetic, thermal, hydraulic, refrigeration, control, robotics, and optimization
solvers run in pure Rust and co-simulate on the same map. Results open in a **results view** with
time/FFT plots, frequency and acoustic spectra, 3D GPU/path-traced rendering, schematic result
views, and exports to CSV, VTU, VTKHDF, Touchstone, SPICE, glTF, offline WebGL2 HTML, animated
OpenUSD (`.usda`), and Co-Simulation FMUs (FMI 2.0 / 3.0).

```
Rust GUI (egui) · omp-cli · omp-mcp (168 tools) · pyomp · omp-stream · omp-server / omp-web (single-user)
      │
      ▼
validate.rs (model rules)   geom/ + solidcraft/ (parametric CAD, OCCT/SDF eval, sync)
      │                     fe/ (single & multi-region meshers, selection, electrostatics, solid_*, topopt)
      ▼
assemble.rs: resolves the interface network into coupled solver graphs
      │
      ├──► bridge/omp_chrono.cpp, omp_vehicle.cpp (C ABI) ──► Project Chrono (Core/FEA/Modal/Multicore/Vehicle/Peridynamics/Sensor/FSI-TDPF)
      ├──► cfd/ · mpm/ · vbd/ (IPC)                       ──► omp-lbm · omp-mpm · omp-vbd (pure-Rust CubeCL GPU: wgpu / CUDA)
      ├──► wbm/link.rs                                    ──► wbm crate (2D/3D hybrid FE–WBM acoustics)
      ├──► circuit/ · pcb/ · electrochem/ · mag/ · mhd/   ──► pure-Rust MNA, EKV/BJT/logic, PCB SI/PI, 0D/2D/3D magnetics, RF & STOP optics
      ├──► thermal_net.rs · radiation.rs · am/ · biomed/  ──► lumped heat, S2S radiation, PCM, DELPHI/data center, AM & bioheat
      ├──► gas/ · chem/ · refrig/ · hyd/                  ──► 0D/1D gas & engines (Cantera), chemistry, real-fluid refrigeration, hydraulics
      ├──► robotics/ · control_blocks.rs · fmi/ · usercode/──► trajopt, vectorized RL, signal graph, FMI 2.0/3.0, WASM plugins
      └──► opt/ · rom/ · assimilate/ · attest/ · post3d/  ──► DOE, BO, CMA-ES, NSGA-II, PINNs, AD/adjoints, UQ, ROM, KF/EnKF, attest
```

## Physics Domain Guides

Detailed physics equations, component reference tables, assumptions, validity ranges, solver
settings, and domain-specific example catalogs live in the subdirectory guides below:

| Physics Domain | Guide | Companion Protocols / References |
|---|---|---|
| **Finite Elements, Composites, Fracture, Life & Topology Optimization** | [`../omp-core/src/fe/README_fea.md`](../omp-core/src/fe/README_fea.md) | — |
| **Multibody Dynamics, Contact, Vehicles, Bearings, Gears, Valvetrain, Hydrodynamics, Sensors & Control** | [`bridge/README_mechanics.md`](bridge/README_mechanics.md) | — |
| **GPU Material Point Method (`omp-mpm`)** | [`../mpm/README_mpm.md`](../mpm/README_mpm.md) | [`../mpm/PROTOCOL.md`](../mpm/PROTOCOL.md) |
| **GPU Vertex Block Descent (`omp-vbd`)** | [`../vbd/README_vbd.md`](../vbd/README_vbd.md) | [`../vbd/PROTOCOL.md`](../vbd/PROTOCOL.md) |
| **Robotics, Trajectory Optimization & Vectorized RL** | [`../omp-core/src/robotics/README_robotics.md`](../omp-core/src/robotics/README_robotics.md) | — |
| **Electrical Circuits, Semiconductors, Drives, PCB SI/PI & Electrochemistry** | [`../omp-core/src/circuit/README_electrical.md`](../omp-core/src/circuit/README_electrical.md) | — |
| **Magnetics (0D/2D/3D), MHD, STOP Optics & RF Waveguides** | [`../omp-core/src/mag/README_magnetics.md`](../omp-core/src/mag/README_magnetics.md) | — |
| **Heat Transfer, Radiation, Electronics Thermal, PCM, AM & Bioheat** | [`README_thermal.md`](README_thermal.md) | — |
| **CFD (GPU LBM `omp-lbm`, SPH, 2D FVM, Droplets & Flutter)** | [`../omp-core/src/cfd/README_cfd.md`](../omp-core/src/cfd/README_cfd.md) | [`../lbm/PROTOCOL.md`](../lbm/PROTOCOL.md) |
| **Gas Dynamics, Combustion, IC Engines & Propulsion** | [`../omp-core/src/gas/README_gas.md`](../omp-core/src/gas/README_gas.md) | — |
| **Chemistry & Cantera Studies** | [`../omp-core/src/chem/README_chemistry.md`](../omp-core/src/chem/README_chemistry.md) | — |
| **Refrigeration, Real-Fluid EOS & Heat Pumps** | [`../omp-core/src/refrig/README_refrigeration.md`](../omp-core/src/refrig/README_refrigeration.md) | — |
| **Liquid Hydraulics & Coolant Loops** | [`../omp-core/src/hyd/README_hydraulics.md`](../omp-core/src/hyd/README_hydraulics.md) | — |
| **Acoustics (WBM, 1D Ducts, Vibro-Acoustics, Audio & Psychoacoustics)** | [`../omp-core/src/wbm/README_acoustics.md`](../omp-core/src/wbm/README_acoustics.md) | [`../wbm/README.md`](../wbm/README.md) |
| **Optimization, Surrogates, PINNs, Adjoints, UQ, ROM & Data Assimilation** | [`../omp-core/src/opt/README_optimization.md`](../omp-core/src/opt/README_optimization.md) | — |

Cross-cutting references:
* **Verification & Benchmark Scorecard**: [`../BENCHMARKS.md`](../BENCHMARKS.md)
* **Literature Bibliography**: [`../BIBLIOGRAPHY.md`](../BIBLIOGRAPHY.md)
* **Python SDK (`pyomp`)**: [`../pyomp/README.md`](../pyomp/README.md)
* **Single-User Web Front End (`omp-web`)**: [`../web/README.md`](../web/README.md)
* **User-Code WASM / Native Plugin SDK**: [`../omp-core/src/usercode/sdk/README.md`](../omp-core/src/usercode/sdk/README.md)

## Building

For platform prerequisites and quick-start setup, see [`../README.md#building-from-source`](../README.md#building-from-source).
Developer build commands and environment overrides:

```bash
scripts/build_chrono.sh          # once: Chrono core + modal + vehicle (+ vehicle models) into build/chrono
cargo build --release -p omp-gpu                     # unified GPU helper (LBM, MLS-MPM, VBD; wgpu + optional CUDA)
cargo run --release -p omp-gpu -- lbm --selftest     # run LBM GPU kernel self-tests on all enumerated devices (also `mpm`, `vbd`, or omit subcommand for all)
cargo run --release -p omp       # GUI
cargo run --release -p omp --bin omp-cli -- list
cargo run --release -p omp --bin omp-cli -- info --require-lbm   # verify omp-lbm availability
cargo run --release -p omp --bin omp-cli -- cfd-devices          # list compute devices for CFD
cargo run --release -p omp --bin omp-cli -- run slider_crank     # run an example headless (number or id)
cargo run --release -p omp --bin omp-cli -- check model.json     # model check only
cargo run --release -p omp --bin omp-cli -- run slider_crank --save out.ompr   # run and save model + results
cargo run --release -p omp --bin omp-cli -- doe model.json --out doe.ompr --json   # DOE sampling
cargo run --release -p omp --bin omp-cli -- opt model.json --out opt.ompr          # parametric optimization
cargo run --release -p omp --bin omp-cli -- mc  model.json --out mc.ompr           # Monte Carlo UQ
cargo run --release -p omp --bin omp-cli -- show out.ompr        # summarize a saved model with results
cargo run --release -p omp --bin omp-cli -- export slider_crank model.json     # write an example as a model file
cargo run --release -p omp --bin omp-cli -- mcp                  # MCP server on stdio (see "AI assistant and MCP")
cargo test --release -p omp      # end-to-end checks against closed-form solutions, mesher checks
```

Requirements: CMake, a C++17 compiler, Eigen3 and an OpenMP runtime
(`brew install cmake ninja eigen libomp`). `build.rs` compiles the C++ bridge with CMake against
the Chrono build tree (on macOS it points CMake at Homebrew's libomp, or `OMP_LIBOMP_DIR`). Set
`OMP_CHRONO_DIR` to use another Chrono build or install (with the Modal and Vehicle modules;
Multicore, PardisoMKL and MUMPS are used when present). `scripts/fetch_chrono.sh` downloads the
prebuilt Chrono package of this platform instead of building it.

`scripts/build_chrono.sh` builds **Chrono::Multicore** with OpenMP and the header-only Thrust
1.17.2 library (fetched by `scripts/fetch_thrust.sh`, OpenMP back end, no CUDA); set
`OMP_NO_MULTICORE=1` to build without it.

`scripts/build_chrono.sh` also builds **Chrono::Peridynamics**, and **Chrono::PardisoMKL** /
**Chrono::MUMPS** when `MKLROOT` (Intel oneMKL) / `MUMPS_DIR` are set. oneMKL does not exist for
Apple Silicon: there the Pardiso choice uses **Apple Accelerate**'s multithreaded sparse QR
(a `ChDirectSolverLS` in `bridge/omp_accel.cpp`), which gives the same results as SparseLU. Without
MUMPS the MUMPS choice falls back to SparseLU (the model check says so).

Prebuilt Project Chrono packages from `OpenMultiPhysics/chrono` include the Core, FEA, Modal,
Multicore, Vehicle, Peridynamics, Sensor, and FSI-TDPF modules (with double-precision Bullet
collision); `scripts/fetch_chrono.sh` verifies exact commit parity when `OMP_REQUIRE_EXACT_CHRONO=1`.

Optional: **Cantera** (v3.2) for chemical kinetics, equilibrium, transport and flame speeds of the gas
dynamics network. Two ways to get it, both into `build/cantera` (or any prefix named by `OMP_CANTERA_DIR`):
`scripts/fetch_cantera.sh` downloads the **prebuilt** conda-forge package `libcantera-devel` with its
dependencies (fmt, yaml-cpp, SUNDIALS, HDF5, OpenBLAS; installed with micromamba, conda or mamba, a
micromamba binary is downloaded when none is installed; this is what CI uses, Cantera's own releases only
contain sources), or `scripts/build_cantera.sh` builds the git submodule `../cantera` from source with SCons
(in a private Python virtual environment; needs the Boost headers: `brew install boost`,
`apt install libboost-dev`, or `BOOST_ROOT`). `build.rs` finds it there and links it into a separate
`omp_cantera` library, with Cantera's static archive hidden so that its Eigen cannot be merged with Chrono's
(they must not share one image); the prebuilt flavour also links the shared fmt / yaml-cpp / SUNDIALS /
HDF5 / BLAS libraries of the prefix, which `scripts/package.sh` bundles into the packages (yaml-cpp 0.8 is the
version Chrono ships as well; fmt is versioned and Chrono does not use it). If the prebuilt archive does not
link with the host toolchain, CMake disables Cantera (warning, with the compiler / linker output of every candidate
library in `omp_cantera_check.log`) instead of failing the build, unless `OMP_REQUIRE_CANTERA=1` is set (CI and the
release packages): then a missing or non-linking Cantera stops the build with that output. Without Cantera the
gas network still runs: thermodynamics come from the mechanism files themselves, equilibrium falls
back to complete combustion and detailed kinetics to a global one-step rate (the model check
says so). Mechanism files are looked up in `OMP_CANTERA_DATA`, `<exe>/data/cantera` (packages; older ones: `<exe>/cantera-data`) and
the Cantera data directories; `gri30.yaml` and `h2o2.yaml` are also embedded in the binary.

Optional: **OpenCASCADE** for CAD import (STEP / IGES / BREP), e.g. `brew install opencascade`.
CMake finds it automatically (or set `OMP_OCC_DIR=<occt>/lib/cmake/opencascade`); without it the
bridge builds normally and the model check explains that CAD files need OpenCASCADE.

## Portable packages (CI)

`.github/workflows/build.yml` builds Chrono, the bridge and both executables for Linux (x86_64),
Windows (x86_64) and macOS (arm64) on every push and uploads one archive per platform
as a workflow artifact; pushing a tag `v*` also publishes them as a GitHub Release. Each archive is
self-contained: `omp` / `omp-cli` / `omp-mcp` (macOS: `OpenMultiPhysics.app` for the GUI, so Finder does not open a
Terminal, next to `omp-cli` and `omp-mcp`; Linux: also `OpenMultiPhysics.desktop`, and
`data/linux/install-desktop.sh` adds the menu entry), `lib/` and `data/`, plus these READMEs, the WBM models, `LICENSE-MIT`, `LICENSE-APACHE`, `THIRD_PARTY_NOTICES.md`, and `licenses/` (all
license texts, `INVENTORY.txt`, the Rust crates; `scripts/collect_licenses.py`).
`lib/` has one folder per library: `omp` (the C bridges), `gpu` (the unified `omp-gpu` helper covering LBM/MPM/VBD), `chrono`, `cantera` (with fmt, yaml-cpp, SUNDIALS, HDF5,
BLAS), `mkl` (oneMKL, Linux / Windows), `occt` (OpenCASCADE) and `runtime` (C++ / OpenMP runtimes, the rest).
Linux and macOS find them through relative rpaths; Windows has none, so the executables delay-load their DLLs and
`omp::platform::init()` puts every `lib/<folder>` on `PATH` first (the executables use the static C runtime, so the
package root has no DLL). `data/` holds the Chrono vehicle data and `data/cantera` (mechanisms). The packaged CLI is
smoke-tested with only the bundled libraries (`omp-cli list`, `omp-cli info --require-cantera --require-lbm`,
`omp-cli cfd-devices`; `info` prints the Chrono, Cantera, and `omp-lbm` status and paths). `scripts/package.sh` assembles the package locally after `scripts/fetch_chrono.sh` (or
`scripts/build_chrono.sh`) and `cargo build --profile dist -p omp --bins` (the `dist` profile: `opt-level = 3`, thin
LTO; `OMP_PROFILE=release` packages a development build instead). The data folders are found next to the
executable (`OMP_CHRONO_DATA` / `OMP_CANTERA_DATA` override them). The application icon is generated by
`scripts/make_icon.py` into `assets/` (`icon.png` is the window icon, `omp.ico` is embedded into `omp.exe`,
macOS builds the `.icns` at package time).

## Workflow

The **workflow selector** at the left of the ribbon (**Analysis**, **Live**, **Optimize**, **Lifecycle**, **ROM / PINN**, **Inverse**, **Integrate**) decides which workspace tabs are shown, for example **Geometry**, **Model**, **Study**, **Case setup** and **Results** for Analysis. It is stored with the model, but changing it does not count as a change of the model. In **Optimize**, **Lifecycle**, **ROM / PINN** and **Inverse**, the ribbon leaves out commands that do not fit the physics of the model, and disables those that still need a setup or a result, with the reason in the tooltip; the command palette lists both. The workspaces are flanked by a left **Project Tree** (Model), a single right **Inspector** (**Selection**, **Library**, **Assistant**, **Model info**), and a bottom status bar with a collapsible **Model check / Log / Jobs / Open models** drawer. Secondary editors (**Materials**, **Tables**, **PLC and code**, **Export**, **Preferences**, **Manual**) open as inline sheets with a **Pop out** button to detach into a separate window.

| Shortcut | Action |
|---|---|
| `Cmd/Ctrl+1` … `Cmd/Ctrl+6` | Switch to the 1st … 6th visible workspace tab |
| `Cmd/Ctrl+K` | Open Command Palette and quick insert |
| `Cmd/Ctrl+F` | Expand Project Tree and focus project filter |
| `F5` | Run active study |
| `Cmd/Ctrl+Z` / `Cmd/Ctrl+Shift+Z` (`Cmd/Ctrl+Y`) | Undo / Redo |
| `F` / `Space` | Fit Model Map to view / Play or pause Results animation (and Live session) |
| `Esc` | Dismiss in order: Command Palette → Dialog → Sheet → Home → active tool |

| View | Purpose |
|---|---|
| **3D views** | Models, previews, thumbnails and results are drawn by a GPU rasterizer (exact occlusion, smooth shading; a z-buffered software rasterizer when there is no GPU path, or with `OMP_SOFTWARE_3D=1`), with labels, arrows and legends drawn on top. A preset selector at the top left of each view switches to ray-traced shadows (Enhanced) or progressive path tracing (Path traced): see [3D rendering](#3d-rendering). Floors and vehicle terrains are drawn (SCM soil with its ruts: tiles around the vehicle are sampled every frame and kept, so the animation shows the whole deformed patch up to the shown frame); the "ground" checkbox hides them. |
| **Model** | Switch between **Map**, **Split** (side-by-side map and 3D), and **3D** sub-views in the ribbon; open **Components** (`Library`) or **Model info** in the right inspector, or click a component/connection to inspect its attributes. **Drag a library item onto the map** (or click it, then click the map). **Connecting:** drag from an interface (generous pick radius) or from the border of a box and release anywhere on another box — the line attaches where you drew it, on any side of either box; drop on an interface to choose that interface. In **Edit routes** mode, click a component and then another one (or drag between them): the line attaches to the facing sides of the two boxes (shortest line, kept facing when the boxes move). The interfaces are chosen automatically when the pair is clear (e.g. the next free end of a joint), otherwise a popup asks for them. Click a line to edit it in the attribute panel: the interface on each component (only compatible interfaces are offered), the sides it attaches to, bend points. **Auto-connect** attaches every line to facing sides. Drag an interface onto a side of its own box to move it; drag a box's bottom-right corner to resize it; right-click → Set image… to show your own PNG / JPEG in the box. Drag a line to add a bend point, double-click a bend point to remove it. Right-click for duplicate / delete / straighten / reset interfaces / notes. **Cmd/Ctrl+Z** undo, **Cmd/Ctrl+Shift+Z** or **Cmd/Ctrl+Y** redo. |
| **Geometry** | Shared 1D, 2D and 3D `GeometryAsset`s live at the project level and are authored in the **Geometry** workspace (**Design**, **Physics setup**, **Interfaces and regions** and **Mesh** stages, or detached via **Edit geometry…**). **Step 1 (Setup):** build primitives, 2D sketches (`Line`, `Arc`, `Quad`, `Cubic`, `Spline`, NACA 4-digit airfoils), extrusions/revolutions, boolean `Union` / `Subtract` / `Intersect` / multi-region `Partition`, `Transform`, `Fillet` / `Chamfer` (when OpenCASCADE is available), and CAD/mesh imports (STEP / IGES / BREP, STL / OBJ, Gmsh / Abaqus / TetGen, CSV points, with embedded payloads and `[param]` expressions), then define named `Face`, `Line`, `Point` and `Volume` interfaces via topological/geometric selectors. **Step 2 (Optional meshing & node editing):** generate 1D/2D/3D meshes (including multi-region conforming meshes) only when enabled or required by a meshed consumer (e.g. FE parts), inspect quality diagnostics, and add/remove nodes directly on any interface (`NodeOverride`s persist across remeshes). Components bind a `GeometryAsset` independently of physics attributes so coupled solvers share one exact geometry. |
| **Model check** | Validation rules run while you edit: issues are badges on the map and listed in the bottom drawer; a connection that would create an error is refused with the reason. Runs are blocked while errors remain. |
| **Example Library** | **773 examples**, chosen in two tiers — physics group (Acoustics, CFD, Chemistry, Electrical, Fluids & combustion, Magnetics, Mechanics, Thermal; derived from the components, so a model belongs to every physics it simulates) then problem type (topic), picked from a menu (the menu button shows the current selection and lists *All* and the problem types of the chosen physics in alphabetical order with their example counts; the clear button next to it clears the filter) — with 3D thumbnails (model-map sketches for 0D models), complexity tiers (*Simple*, *Intermediate*, *Advanced*, *Flagship*), and search. See the [Physics Domain Guides](#physics-domain-guides) for domain-specific example catalogs. |
| **Tests** | The models that the integration tests run, grouped by physics module, with search and a module filter. The details name the test and show what it checks and against which theory or data; **Open model** opens the model in a new tab, on the case that the test runs. |
| **AI Assistant** | The **Assistant** application bar toggle opens the chat assistant in the right inspector (with a **Pop out** button for a standalone window) to edit, run and explain the open model; its **Info** tab shows how to connect external MCP clients. See [AI assistant and MCP](#ai-assistant-and-mcp). |
| **Help** | Hover any Study or attribute label for its meaning, formula, and solver mapping. **Component documentation** in the attribute editor opens the reference page of the component; **Help → Documentation** opens the manual with the full component reference. |
| **Study — Cases** | Parametric cases, optimization setup and Monte Carlo UQ (`Cases`, `Optimization`, and `Monte Carlo` sub-tabs; see [`../omp-core/src/opt/README_optimization.md`](../omp-core/src/opt/README_optimization.md)). Click `[ ]` (or `▾`) next to any numeric or vector attribute to turn it into a case parameter `[name]` or promote it directly to a `DesignVar` or `UncertainVar`; each column in `Cases` is a case. Active cases run in parallel: up to the smaller of the number of cases and the number of cores run at once, the others wait in line in column order (with a fixed *Threads* value in Solver and time, up to cores / threads cases run at once), and an automatic OpenMP thread count is shared among the running cases. Models with a CFD domain run their cases one after another when they share one compute device; with two or more GPUs (`omp-cli cfd-devices` lists them) the cases run at the same time instead, as many as the GPUs hold lattices (80 % of each GPU's memory over the largest lattice, at least one per GPU), and each case's domains that leave *Compute device* at -1 get the GPU with the smallest share of its memory taken when the case starts (a device named in a domain is never changed; the log of the first case says how the cases are spread). `OMP_CFD_DEVICES=0,1` lists the device ids to use (default: the GPUs with at least half the memory of the largest). The environment variable `OMP_MAX_PARALLEL_CASES=N` sets the limit instead (1 = serial). The application, `omp-cli` and the assistant use the same plan, and the log of the first case starts with it (cases at a time, OpenMP threads each, CFD devices). Frequency sweeps (steady-state studies, WBM acoustics) split their frequencies into chunks of the threads a case may use: all cores for a case that runs alone, its share of them when cases run at the same time. While the `omp-lbm` helper of a case starts (GPU shader/kernel initialization, lattice allocation), the other cases can assemble their models. A case that fails is reported as an error and the others continue; cases still waiting when a run is cancelled end as stopped. The wall time shown for each case includes the contention of the cases running beside it, and with an automatic thread count a case can differ from a serial run in the last digits (it gets fewer OpenMP threads). `omp-cli run` and `omp-cli audio` run their cases in parallel too and print the results in case order (the log lines appear while the cases run, tagged with the case name). A parameter field also accepts an expression of the parameters (`-speed_kph/3.6`, `if(eq(shape, 1), 0.2, -5)`: `+ - * / ^`, `pi`, `sqrt abs sin cos tan atan atan2 exp ln min max pow eq lt gt if`), and a vector attribute three of them separated by `;`. |
| **Study — Solver and time** | Three sections. **Study settings**: study type (transient / static / modal / steady state (frequency domain) / random vibration / DC sweep / buckling) with its time range and step, number of modes, damped modes, frequency sweep (range, number of points, linear or logarithmic, structural loss factor), static pre-load, and DC sweep source/attribute grid (plus optional nested secondary parameter family). Numbers can be typed in scientific notation (`1e-6`, `2.5×10^3`); the Chrono time step and output interval must be at least 1e-8 s (the circuit engine's step floor is `1e-15 s`). **Integrator & solver settings**: Chrono integrator (Euler implicit linearized, Euler implicit, HHT, Newmark), solver (SparseQR, SparseLU, Pardiso MKL / Apple Accelerate, MUMPS, ADMM, Barzilai-Borwein, APGD, PSOR), Chrono::Multicore (Auto / On / Off, with the system the model will run on) and OpenMP threads. **Global physics settings**: gravity, contact method and SMC contact model, collision envelope and margin. |
| **Optimize** | Design exploration, optimization, and uncertainty workspace: **Problem** (design variables, objectives, constraints), **Topology** (SIMP / level-set structural topology optimization), **Designs** (Pareto scatter, 3D candidate, parallel coordinates), **Compare**, **Response surface** (surrogate / ROM explorer), **Convergence**, **Sensitivity**, **Pair matrix**, **Uncertainty** (Monte Carlo UQ), plus **Calibrate** and **Reliability** tools. |
| **ROM / PINN** | Physics-Informed Neural Operator (**PINO**, Li et al. 2021) training with zero-shot super-resolution & test-time optimization, **PINN** & DOE surrogate training, cross-validated MOP surrogate tournament, and interactive 3D field ROM / POD / DMD / OpInf explorer. |
| **Inverse** | Dedicated inverse-problem analysis workflow: define point, channel, or spatial sensor measurements (or import DAQ/CSV/`meas_*` tables), declare unknown boundary conditions, initial conditions, profiles, or parameters with priors and Tikhonov / Sobolev $H^1$ regularization, solve via **PINN**, **PINO**, **Tier-A adjoint**, **MAP Gauss–Newton (LM)**, or **ES-MDA**, inspect 95% credible intervals, Morozov discrepancy, and SVD identifiability, and apply recovered BCs/ICs back to the model (`omp-cli inverse`). |
| **Results** | Contextual viewer ribbon (**Plots**, **3D view**, **CFD 3D**, **Nozzle**, **Fields**, **Modes**, **Spectra**, **Curves**, **RF**, **Flow**, **Engine**, **PDE**, **Magnetics**, **Circuit**, **Timing**, **PLC**, **Motor**, **Mechanics**, **Thermal**, **Chemistry**, **Vehicle**, **Sensors**, **Audio**, **Summary**, **Log**); plots grouped by unit (time histories or FFT), cases overlaid; 3D animation colored by a quantity chosen in the right inspector's collapsible filter cards (**Field & display**, **Slices**, **Particles**, **Iso-surface & volume**, **Streamlines**, **Vectors**, **Section cut**, **Deformation**, **Render mode**, **Parts tree**) with Viridis / Coolwarm automatic colormaps, studio backdrop, bottom-center or right-vertical colorbar legend, and a shared bottom transport bar; **force and moment vectors** at every joint and contact (auto-scaled, scale factor, full vector or x / y / z component); mode table and mode-shape animation; acoustic spectra; dedicated **RF** viewer (RF KPI strip for `|S11|`, `|S21|`, isolation, passivity peak, `f0`, `Q`, `Z0`, peak directivity and HPBW; interactive Smith chart with hover readout; polar radiation / RCS pattern with E-/H-plane overlay; S-parameter magnitude preview); **3D field viewer** (Fields); **flow view** of gas networks (Flow); **audio clips** of acoustic results (Audio); summary with metrics; log; CSV export. **Number format:** every number on screen (tooltips, read-outs, legends, tables, tick labels) has at most two decimals (1.23, 1234.57); values below 0.01 and from 1e5 use scientific notation with a two-digit fraction (3.4e-3, 1.23e5), so small values do not show as 0; times show in s, ms, µs or ns and lengths in m, mm, µm or nm, whichever keeps the number readable (12.5 ms). **Export…** (ribbon, **Share** group, or **File**) opens the Export sheet with every result and model file; its **Image / video** kind opens the render export, which renders at any size with any preset (see [3D rendering](#3d-rendering)). When the renderer fails, the dialog offers a screen capture instead, which writes PNG frames, a GIF (written by the program, no ffmpeg needed) or an MP4 (needs ffmpeg, bundled in `lib/ffmpeg`; H.264 from the platform encoder — VideoToolbox, Media Foundation, VAAPI / NVENC — otherwise MPEG-4 part 2, which is what Linux packages usually write, because the bundled LGPL build has no libx264); the harmonic-response, field-phase and mode-shape animations, which repeat one cycle, export **one cycle in N images** (4 to 360). The screen capture grabs the viewer window frame by frame. The software 3D renderer smooths the edges of surfaces and spheres (where the component, depth or color jumps between neighboring pixels, the pixel is sampled again at 2 × 2 positions; picking and the lines are unaffected). |
| **Live** | Interactive real-time simulation workspace with pause/resume (`Space`), reset, recording to Results, live actuator controls, gamepad and autonomous driver inputs, chase camera, live telemetry plots, sensor overlays, and force vectors. |
| **Files** | Models are JSON (`.omp.json`); **File → Save with results** writes the model, its case results, and any `OptimizationResult` / `MonteCarloResult` archives to one compressed `.ompr` file (`save_file_full` / `load_file_full`), which File → Open restores. Unsaved changes are confirmed before New / Open / example / quit. |

### Library organisation

Each dimension (0D, 1D, 2D, 3D) is split into **Rigid bodies**, **Flexible bodies**,
**Connections**, **Boundary conditions**, **Additional analysis**, **Vehicle systems**,
**Electrical circuits, power electronics, drives**, **Magnetics (0D reluctance, 2D / 3D FEA)**,
**Heat transfer (lumped thermal network)**, **Gas dynamics, combustion & engines (Cantera)**,
**Refrigeration & heat pumps**, **Chemistry (Cantera)** and **CFD (Lattice Boltzmann, `omp-lbm`)**.
The electrical, thermal, gas, refrigeration and chemistry components are listed under 0D (and
magnetics span 0D reluctance networks and 2D/3D FE domains), and so is the cross-domain **PID
Controller** (`ctl_pid`, library folder *Electrical*, also under 3D); the CFD components are under
3D. Components that apply to several dimensions (supports, loads, joints) are listed in each.
The **physics filter** above the tree (All · Acoustics · CFD (Lattice Boltzmann) · Chemistry ·
Electrical · Fluids & combustion · Magnetics · Mechanics · Thermal; several can be combined) narrows
the tree to the components of those physics types; FE Solid Parts count for mechanics, thermal and
electric (their physics attribute), electro-mechanical machines for electric and mechanics, and the
refrigeration components for fluids and thermal.

### Boundary conditions come from components

Objects never carry supports or loads in their own attributes. Supports, imposed motions,
forces and moments, pressures, temperatures, heat fluxes, convection, radiation, heat sources
and electric potentials are boundary-condition components wired to the body, beam end, edge,
face or connection area they act on. Every time history (functions of time) can be imported
from a CSV / TXT / DAT file (column choice, scale, reload).

### Connection rules
* Interfaces are **owners** (square: a body frame, shaft, beam end, plate edge or surface, FE
  connection area, vehicle chassis) or **connectors** (circle: joints, springs, gears, motors,
  boundary conditions, probes).
* Interfaces wired together form a node. Connectors act on the node's owner. Several owners in one
  node are welded together: a fixed joint between bodies, node-to-body attachments, node welds,
  a unit-ratio gear for shafts; several node sets without a body are tied by a rigid spider
  frame at their centroid.
* Joints wired to node sets (faces, areas) act through an automatic rigid spider frame.
* An unconnected joint interface is attached to ground; an unconnected boundary condition is an error.
* Domains (an interface connects only to interfaces of its own domain): **3D mechanical** (blue), **1D shaft**
  (orange), **vehicle system** (green), **acoustic model** (purple), **electrical pin** (red),
  **magnetic flux** (teal), **control signal** (grey), **heat** (orange-red), **gas flow** (cyan),
  **CFD flow domain** (blue), **refrigerant line** (teal) and **valvetrain motion chain** (tan). One
  exception: a heat interface also wires to a painted connection area of a thermal FE part.
* A component with interfaces in two domains is a **bridge** between physics (next section). The model check
  refuses a connection between domains and says why; the assistant's `connect` also names the bridging
  components.

### Bridging physics: which component joins what

| From → to | Use | Interface(s) |
|---|---|---|
| Shaft (power train) ↔ 3D body | *Shaft–Body Rotation* (`shaft_body`), *Shaft–Body Translation* (`shaft_body_trans`) | `shaft` + `body` |
| Shaft gearbox ↔ 3D housing | *Gearbox on Housing* (`gearbox`) | `in`, `out` + `housing` |
| Shaft line ↔ 3D revolute / prismatic joint | *Driveline motor* (`motor_driveline`, `motor_driveline_lin`) | `rotor` / `stator` (+ shafts) |
| Circuit ↔ shaft | *PMSM*, *Induction Motor*, *DC Motor* (`el_pmsm`, `el_induction`, `el_dc_motor`) | `shaft` (a Shaft Inertia carries the rotor inertia) |
| Controller ↔ converter ↔ machine | *FOC*, *V/Hz*, *DC drive* controllers | `cmd` → converter `cmd`, `meas` → machine `sense` (control signal) |
| Circuit ↔ heat network / thermal FE surface | `heat` interface of resistors, inductors, diodes, MOSFETs, IGBTs, NMOS/PMOS, NPN/PNP BJTs, op-amps, logic cells, saturable inductors, solenoids, motors, batteries, PV modules, voice coils | `heat` |
| Magnetics ↔ circuit / heat / mechanics | *Winding / MMF Source* (`mag_mmf`), *FE Winding / Coil* (`mag_winding`), *Air Gap / Reluctance* (`mag_reluctance`), *Magnetic–Mechanical Motion Link* (`mag_motion_link`), *Saturable Magnetic Core* (`mag_core`), *Permanent Magnet* (`mag_pm`, `mag_magnet`), *Magnetic Domains* (`mag_domain_*`) | `p`/`n`, `heat`, `mech`/`body`/`shaft`/`fe_part` |
| Gas network ↔ shaft / piston body | *Engine Cylinder* (`crank`, `piston`), *Valve* (`crank`), *Turbo Compressor* / *Turbine* (`shaft`), *Nozzle* (`mount` body) | see the component |
| Valvetrain ↔ camshaft / engine cylinder | *Cam* (`vt_cam`) `shaft` to a camshaft Shaft (cam torque back into the shaft); *Valve* (`vt_valve`) `lift` to the `intake_valve` / `exhaust_valve` interface of an *Engine Cylinder* (the simulated lift replaces the cylinder's lift profile) | `shaft`, `lift` |
| Refrigerant ↔ shaft / heat | *Refrigerant Compressor* (`shaft`, `sensor`), *Condenser* / *Evaporator* (`heat`) | `shaft`, `heat` |
| Gas network → CFD domain | *CFD Gas Inlet* (`cfd_inlet`): the gas network's outlet (orifice, valve, pipe end, combustor, reactor) feeds mass, enthalpy and species into the box | `gas` + `domain` |
| CFD domain ↔ body / shaft / heat | *CFD Immersed Body* (`body`, `heat`), *CFD Rotor* (`shaft`, `mount`), *CFD Fluid Domain* (`follow`) | see the component |
| Chemistry reactor ↔ thermal network | *Reactor Time History* (`chem_reactor`): the wall of the reactor takes the temperature of the node on its `heat` interface and the heat the gas loses flows into it (Transient study) | `heat` |
| Heat network ↔ thermal FE part | any heat interface wired to a connection area of a multiphysics thermal part | `heat` ↔ area |
| Machine, engine or compressor ↔ the body that carries it | the optional **`housing`** interface (with `housing_axis`, the shaft axis in the housing body's frame) of `el_pmsm`, `el_induction`, `el_dc_motor`, `gas_compressor`, `gas_turbine`, `ref_compressor`; the `housing` interface of `gas_cylinder` (axis `housing_axis`); the `mount` body of `cfd_rotor`, which takes the yaw reaction of the aerodynamic torque (with a shaft wired, through the driving motor's `housing` interface) | `housing` / `mount` — unwired, the reaction goes to ground |
| Gas network ↔ thermal network | `heat` interface of *Volume / Plenum* (`gas_volume`), *Combustor* (`gas_combustor`), *Pipe / Duct* (`gas_pipe`) and *Engine Cylinder* (`gas_cylinder`): the wall takes the temperature of the node and its heat flows into it | `heat` |
| Thermal node → circuit switch | *Thermostat / Thermal Switch* (`el_thermostat`) senses the node on its `heat` interface | `heat` |
| Circuit ↔ two heat nodes | *Thermoelectric Module* (`el_peltier`): Peltier, Joule and conduction heat between its cold and hot sides | `cold`, `hot` |
| Circuit ↔ moving mass | *Voice Coil / Moving-Coil Actuator* (`el_voice_coil`): wire `shaft` through a Shaft–Body Translation to a cone / slider body | `shaft` |
| Shaft ↔ coolant stream | *Coolant Pump / Fan (shaft)* (`th_pump`): a motor, belt or turbine drives the pump through a Shaft; its flow follows the speed | `shaft` + `in`, `out` |
| Any result channel → an input of the heat, circuit or refrigerant domain | *PID Controller* (`ctl_pid`): no interfaces, it names the measured channel and the driven input in its attributes (see [Control blocks](bridge/README_mechanics.md#control-blocks-ctl_)) | — |

`describe_component` (assistant / MCP) prints a *couples* line for these kinds, and the reference page of
every component lists each interface with its domain.

**A motor that drives a body** takes: a source and ground, a converter (*Three-Phase Inverter* or
*H-Bridge*) with its controller, the machine, a *Shaft Inertia* wired to the machine's `shaft` interface
(the machine's own rotor inertia `j` is used only while no shaft is wired), an optional *Gear Pair*, a
*Shaft–Body Rotation* wired to the body, and a joint to ground (examples *PMSM servo swinging a robot
arm*, *DC motor lifting an arm*).

### Subassemblies
A **subassembly** groups components and their connections into one block on the model map, so that a large
model stays readable and a repeated unit (a cylinder, a wheel corner, a motor + inverter + controller drive) is
defined once and used several times.
* **Create:** select several components (Shift-click or a rubber band) and choose *Create subassembly*. Every
  connection that leaves the group becomes a **port** of the block (any domain: mechanical, shaft, electrical,
  heat, gas, refrigerant, control, CFD), named after the inner interface; ports can be renamed, moved to another
  side or removed in the properties panel.
* **Edit inside:** double-click the block. A breadcrumb shows the open levels (Back, or click a level to return).
  Inside, right-click an interface and choose *Expose as port*, or use the expose button of an attribute to make
  it an **exposed parameter** of the block (default, label, one or several target attributes). Edits inside a
  definition apply to every instance of it.
* **Instances:** each instance has its own values of the exposed parameters, which may refer to case
  parameters (`[name]`). Definitions can contain instances of other definitions (nesting; cycles are refused).
* **Explode** puts the inner components back on the current level. *Insert subassembly* lists the definitions of
  the model, the user library and files; an instance can be saved to the user library or to a `.ompsub.json`
  file (with its nested definitions and the case parameters it uses).
* **Running:** the model is flattened before the model check and the run, so the solvers see the same flat
  model as one built by hand. Inner components are named by their path (`Pair A/Branch 2/C`) in result channels
  and messages; a model-check issue inside a block is shown on the block of the open level.
* Model files with subassemblies use format 2 (`subs`: the definitions), and format 3 adds project-level shared geometries (`geometries`); older files load unchanged and migrate automatically. Example:
  *Subassemblies: bank of three RC branches*.

### Joint locations
Joints, motors, rotational springs, bushings and screws have a **Location** mode:
* **Auto (between parts)** — at the FEA node if a beam / shell node is connected, otherwise at
  the center of the overlap of the two parts' bounding boxes (or the midpoint of their closest
  points), or at the body origin when the other side is ground;
* **Relative to A / B** — an offset in the part's own frame (moves with the part);
* **Absolute**.
The axis can be given absolutely or in either part's frame. The resolved location is shown in
the attribute editor, and the 3D preview draws every joint with its axis, highlighting the
selected joint together with the parts it connects.

## Steady state (frequency domain)

The **Steady State (Frequency Domain)** study computes the response to harmonic loads at each
frequency of a sweep. The model is linearized at its initial state (or at the static equilibrium
with *Static pre-load*): Chrono's mass, damping and stiffness matrices M, R, K (springs and
dampers contribute their Jacobians) and the constraint Jacobian Cq give, at ω = 2πf,

    [K(1 + iη) + iωR − ω²M   Cqᵀ] [x]   [F]
    [Cq                       0 ] [λ] = [0]

with the structural loss factor η of the Run Setup (a resonance then has a damping ratio ≈ η/2).
The frequencies are independent and are solved in parallel (complex sparse LU, one symbolic
analysis per thread).

* **Inputs.** In this study the loads are harmonic: Force / Moment (its vector is the amplitude
  vector), Pressure (amplitude), Torque Source and Applied Torque (amplitude) take a **phase**;
  their time histories are hidden. Imposed motions are held at their initial state, contact is not
  linearized (the model check says so).
* **Results.** For every displacement, velocity and angle output: amplitude and phase spectra, and
  acceleration amplitude (ω²|x|) for displacements (Spectra tab). The **Animation** tab shows the
  3D response at every frequency of the sweep: the shape x0 + s·Re(X e^{jωt}) animated over one
  period (automatic or manual deformation scale), colored by the real / imaginary part, amplitude
  or phase of the displacement (magnitude or x / y / z), linearized von Mises stress, temperature
  or scalar field, with the dynamic part of the force vectors.
* **Acoustics.** An Acoustics (WBM) analysis runs at exactly the study's sweep frequencies (its own
  frequency attributes apply only in a transient study and are hidden here) and stores its
  pressure fields at every one of them. In radiation mode it uses the complex surface velocities
  of the connected rigid body or FE Solid Part (no Fourier transform). Every frequency of a
  radiation analysis solves a hybrid FE–WB model (a sparse factorization of the fluid mesh around
  the part, seconds each for a large part): with many sweep frequencies the acoustic analysis
  dominates the run time — the log reports how many frequencies it runs. An acoustic-only model
  (no structural parts) runs as a frequency-domain study whose sweep is the acoustic frequencies.
* Examples: *Harmonic response of a clamped plate*, *Tuned vibration absorber*, *Engine block
  radiation*, *Ribbed gearbox housing*.

## Additional analyses and outputs

* **Acoustic models on the map**: Acoustic Fluid Domain (2D / 3D, unbounded or cavity),
  obstacles and blocks (shaped by bound 2D/3D Geometry Assets, including boolean cut-outs) and walls (wired to projected face/edge interfaces) with rigid / soft /
  impedance / velocity / absorbing conditions, point sources, an incident plane wave and
  microphones; the WBM examples built from them reproduce the WBM application's models
  (regression test).
* **Acoustics (WBM)**: sound radiated by the part wired to its *body* interface — a **rigid body** (the
  body surface is split into patches with velocity v + ω × r) or a **flexible FE Solid Part** (any
  of its connection areas: the boundary surface of its mesh, outward oriented, split into patches
  with the area-averaged velocity of its nodes) — from a transient study (velocity histories
  Fourier transformed) or a frequency-domain study (complex velocity amplitudes); solved with the
  hybrid FE–WB method, where each voxel face of the surface takes the patch velocity projected
  on its own normal. Or any WBM example / model file swept over frequency. Frequencies are solved
  in parallel; the acoustic mesh is built once per sweep.
  **Frequencies:** in a transient study the component sets its own range (lowest / highest
  frequency, number, spacing) and the **Fourier window** of the transient signals (*Fourier
  transform from* t₀ to skip start-up, rectangular or Hann window, mean removed); in every other
  study it uses the Run Setup frequency sweep.
  **Excitations from the transient run:** the normal velocity of vibrating obstacles / walls, the
  strength of point sources and the amplitude of an incident plane wave take *Amplitude from*:
  a constant, the Fourier transform of a **time history**, or the Fourier transform of a **study
  output channel** (`Component | channel`, e.g. a body velocity or a load). Each analysis frequency
  then gets the complex amplitude (magnitude and phase) of the signal at that frequency.
* **Rotor noise as a source of a wave based model.** Wire the `acoustic` interface of a *CFD Rotor / Propeller* to the
  `boundaries` interface of a 3D Acoustic Fluid Domain (several rotors may share one domain) and use the Acoustics (WBM) mode
  *Acoustic model built on the map* in a Transient study. The rotor is the source,
  there is no separate source component. At the end of the run each rotor's steady blade loads (annulus loads of the actuator
  disk) and shaft speed, averaged over the second half of the run (for a rotor at constant speed), give one equivalent
  point-source set per blade passing harmonic f_m = m·B·Ω/2π, m = 1 … `harmonics`, inside the lowest to highest frequency of the
  analysis component (no sweep): ring sources for the thickness monopoles and loading dipoles of the compact
  Ffowcs Williams–Hawkings model, with the speed of sound and density of the acoustic domain (set it to the values of the CFD
  domain). The model is solved at the tones only. Results per tone (spectra with one point per tone): `SPL at (x, y, z), rotor
  tones` per microphone, the `FW-H direct SPL ...` of the rotor alone with the baffle as a mirror plane for comparison (the effect of
  scatterers is the difference), the harmonic number, and the pressure field of each tone in the Fields tab. The tones are
  independent solves, so only the levels are meaningful, not the phases between tones. The rotor loads are quasi-steady and the
  rotor model has no broadband or unsteady-load noise. **Memory guard:** before the first solve the unknowns and the memory (about four dense
  complex n × n matrices, 64·n² bytes) are estimated per tone and the run stops with an error that names them when they exceed
  `OMP_WBM_MAX_GB` (default 16 GB); keep obstacles compact and a few wavelengths across (k·a ≲ 10 at the highest tone). With
  a box obstacle the center of the domain must lie inside it (the model check reports it; a sphere has no such rule). The tone-level checks are
  expected values until `tests/cfd/cfd_rotor_wbm_tones.rs` has run: the WBM free field within 0.5 dB of the direct FW-H harmonics, the on-axis
  level more than 40 dB below the level at 100°.
* **Microphones**: one point, a typed list of points, a line array or a circular arc array per
  Microphone component (one SPL spectrum per point).
  Results: SPL at microphones, radiated power and sound power level, and complex pressure fields
  on cut planes (80 × 80 points per plane by default) and boundary surfaces at every analysis
  frequency (*Store pressure fields*). The **Fields** tab (after the WBM
  application's 3D view) shows them as Re / Im / magnitude / SPL / phase with colormaps, automatic
  or manual range and a time-harmonic animation; it is generic for any complex field on a mesh.
  Fields computed in the current session keep their solutions, so slices can be added, removed and
  moved (normal to x, y or z, any position and in-plane center, square or circular, any size and
  resolution); they are evaluated in the background per frequency. Results opened from a file
  show their stored cut planes.
* **Point probe**, **relative motion probe**, **energy monitor**, **beam stress monitor** (peak axial + bending stress of the IGA beam parts, from the cut force and moment of every element).
* Channels include body pose (position, Euler angles, quaternion), velocities, accelerations,
  angular accelerations, contact forces and torques, kinetic and potential energy; joint
  reactions (components and magnitudes) and relative displacements / rotations; spring,
  motor, actuator and power-train outputs; FE node-set mean and maximum displacements,
  temperatures and scalar fields, von Mises stress; vehicle states, driver inputs, engine,
  gear and per-wheel tire forces, moments and slips (for every tire model, rigid and FEA tires
  included).
* **Scientific, EDA & 3D interchange export**: `omp-cli export --format <csv|vtu|hdf5|touchstone|spice|glb|html3d|json> --input <model|results.ompr> --output <path>` (or `omp-cli run ... --export <path> --export-format <fmt>`, GUI Results export, and MCP `export_results`) exports tabular CSV/JSON, VTK Unstructured Grid (`.vtu` + ParaView `.pvd` series), VTKHDF (`.vtkhdf` / `.h5` with `/VTKHDF/Steps`), Touchstone v1.1/v2.0 S/Y/Z parameters (`.s1p–.s4p` v1.1 and `.s5p–.s9p` / `.sNp` v2.0, emitted natively from complex S-parameter spectra of `rf_waveguide_2d`, `rf_cavity_3d`, `rf_fdtd_3d`, and `rf_tline` as well as `el_zprobe`/AC sweeps), SPICE netlists (`.cir`), glTF 2.0 binary (`.glb`), and standalone offline WebGL2 HTML3D viewers (`.html`). Animated OpenUSD (`.usda`) is written by `omp-cli export-usd` and `export_results` (see [Interchange: OpenUSD and glTF](#interchange-openusd-and-gltf)). For acoustic audio synthesis and psychoacoustics, see [`../omp-core/src/wbm/README_acoustics.md`](../omp-core/src/wbm/README_acoustics.md).

## FMI (Functional Mock-up Units)

A model can leave the program as a Co-Simulation FMU (FMI 2.0 or 3.0), and an FMU from any tool can run inside a model. The in-app manual has the same chapter (*FMI: FMU export and import*).

**Export.** `omp-cli export-fmu <example | model.json> [<out.fmu>] [--fmi 2|3] [--case N] [--inputs a;b] [--outputs a;b] [--params a;b] [--id <name>] [--binary <lib>] [--bundle <lib>] [--require-binary] [--author <text>]`, the MCP tool `export_fmu` (arguments `path`, `version`, `case`, `inputs`, `outputs`, `params`, `model_identifier`) and `Model.export_fmu` of the `pyomp` package write the same archive. The model needs a Transient study; its study step is the internal step of the FMU, so a master must use communication steps that are multiples of it.

| FMU variable | Comes from |
|---|---|
| inputs (`Float64` / `Real`, held over a communication step) | the live controls of the model, the same ones as the real-time mode (heat sources, voltage and current sources, drive references, set-points, motors, valves, ...), named `Component \| label`; `--inputs` selects, default all |
| outputs | result channels, named `Component \| channel` as in the Plots tab; `--outputs` selects, default all up to 1000 |
| parameters (fixed) | the case parameters of `--case`; numbers are Real parameters, drop-down parameters are String parameters (setting one switches a model variant before the initialization mode is left) |

`--fmi` defaults to 2 and the file name to `<model identifier>.fmu`. The archive holds `modelDescription.xml`, `resources/model.json` (the model), `resources/omp_fmu.json` (the interface), `documentation/index.html` and the `omp-fmu` shared library in `binaries/<platform>/`. The library is the crate `omp-fmu` (`cargo build --release -p omp-fmu`, a cdylib with the `fmi2*` and `fmi3*` C API); the exporter finds it through `--binary`, `OMP_FMU_LIB`, next to `omp-cli`, or in `lib/fmu` of a package. Without it the archive holds the description and resources only and cannot be simulated; the command says so, and `--require-binary` turns that into an error (exit code 3). When the library comes from a package or from the pyomp wheel, the Chrono, Cantera, math and runtime libraries around it are packed next to it, so the FMU needs neither the application nor a build tree (`OMP_FMU_NO_BUNDLE=1` packs the library alone, `--bundle` adds libraries).

Supported: Co-Simulation with a variable communication step, Real / `Float64` inputs, outputs and parameters, String parameters. Not supported (the functions return an error): Model Exchange, FMU state get / set / serialization, directional derivatives, Integer / Boolean variables, asynchronous `doStep`. The Chrono system keeps process-wide collision settings, so an FMU can be instantiated once per process (`canBeInstantiatedOnlyOncePerProcess`).

**Import.** The control block [`ctl_fmu`](bridge/README_mechanics.md#control-blocks-ctl_) (FMU, Co-Simulation) runs an FMU in the signal graph: up to six wired inputs set Real variables, up to six outputs return Real variables, the start values and string parameters are given as `name=value; name=value`. At every sample the block gives the FMU the inputs of that instant, advances it by the time since the previous sample and returns the outputs at the new time; *Communication step* > 0 steps it less often. The loader is pure Rust (no FMI Library). A relative file name is looked up in the working folder and in `OMP_FMU_DIR`; `builtin:lag1` is a built-in first-order lag for trying the block out. Example: `ctl_fmu_actuator_lag` (analytic check). Python: [`../pyomp/README.md`](../pyomp/README.md).

## User code and WebAssembly

A *user-code module* extends the program without recompiling it: a control law, a material property law, a friction or heat transfer correlation, a source term or a result KPI. The module exports a small function table (plugin ABI version 1); every entry point takes two `f64` slices and returns a status (0 = success).

| Entry | Input | Output | Used by |
|---|---|---|---|
| `omp_init` | parameters (any number) | - | called once after loading, with the numbers of the *Parameters* attribute |
| `omp_step` | `[t, dt, u1 .. un]` | `[y1 .. ym]` | control block `ctl_wasm`, once per signal-graph sample |
| `omp_property` | `[T, freq, H, strain, strain_rate, wavelength_nm]` | `[value]` | a material property law *User code (WASM)* (density, Young's modulus, conductivity, specific heat, ..., in the SI unit of the property) |
| `omp_friction` | `[Re, rel_roughness]` | `[f]` | Darcy friction factor of `hyd_pipe` (*Friction factor* = *User code*, *Friction module*, *Friction module parameters*) |
| `omp_htc` | `[Re, Pr, k_fluid, D, L/D, mu_ratio]` | `[h]` in W/(m²·K) | film coefficient of `hyd_pipe` (*Film coefficient* = *User code*; *Heat transfer multiplier* still scales it) |
| `omp_source` | `[t, x, y, z, T]` | `[S]` | source term of `pde_field_2d` (`f_module`, `f_params`) |
| `omp_kpi` | `[n, t_0 .. t_n-1, y_0 .. y_n-1]` | `[value]` | the KPI function `user_kpi(channel, "module", p1, p2, ...)` of the measurement expressions; no unit, not differentiable (use derivative-free or finite-difference methods) |

A WebAssembly module must export `memory`, `omp_abi_version` (returns 1) and `omp_alloc(n)` (8-byte aligned address with room for `n` doubles, 0 to refuse), plus the entry points it implements; its state lives in its own memory. A module is a `.wasm` file, WAT text (`.wat`, no toolchain needed), or a built-in: `builtin:pi` (PI controller with parameters `kp, ki, u_min, u_max`, inputs set-point and measurement) and `builtin:physics` (Arrhenius property law, Dittus-Boelter `h`, Blasius / laminar friction, Gaussian source, RMS KPI; the header of `omp-core/src/usercode/examples/physics.wat` lists its parameters). A relative path is looked up in the working folder, then in `OMP_USERCODE_DIR`. The guest-side SDK (Rust `no_std` template, C header) and a how-to are in [`../omp-core/src/usercode/sdk/README.md`](../omp-core/src/usercode/sdk/README.md).

**Sandbox.** The WebAssembly backend (the pure-Rust `wasmi` interpreter) gives a module no host functions at all: no files, network, clock or environment, and a module that imports anything is rejected at load. Limits per instance: fuel (about one unit per executed instruction) of 10 million per call by default (`ctl_wasm`: *Fuel per step*; a runaway loop ends with a "fuel exhausted" error, the same model always stops at the same instruction), 16 MiB of linear memory, at most 2^20 doubles per call. Traps (out-of-bounds access, division by zero, `unreachable`, stack overflow), non-zero statuses and non-finite results stop the run with a message naming the module and the entry point. Every instance has its own store, so cases that run in parallel share no state. The model check loads the modules of material laws and correlations and reports modules that cannot be loaded or return non-finite or non-positive values.

**Native plugins.** A shared library (`.so` / `.dylib` / `.dll`) with the same entry points and real `double *` pointers (no `omp_alloc`) runs with the privileges of the process: it is not sandboxed and the fuel and memory limits do not apply. It is only loaded with `OMP_ALLOW_NATIVE_USERCODE=1`.

**Custom friction and heat transfer correlations (hydraulic pipe).** A `hyd_pipe` takes its Darcy friction factor and its film coefficient from a module. Set *Friction factor* (`corr`) to *User code (omp_friction)* and name the module in *Friction module* (`friction_module`): `omp_friction` gets `[Re, ε/D]` and returns `f`; it replaces the correlation at every Reynolds number, so it must also return 64/Re in the laminar regime. Set *Film coefficient* (`htc_model`) to *User code (omp_htc)* and name the module in *Heat transfer module* (`htc_module`): `omp_htc` gets `[Re, Pr, k, D, L/D, μ_bulk/μ_wall]` (SI) and returns `h` in W/(m²·K), replacing Nu·k/D (*Heat transfer multiplier* `h_mult` still scales it). `friction_params` and `htc_params` are the numbers passed to `omp_init`; `builtin:physics` supplies a Blasius friction factor and a Dittus-Boelter `h` as examples. The module is checked when the model is validated (it must load and return finite, positive values over Re = 1 ... 10⁶); a module that fails during the run stops it with the error of the module.

Example: `ctl_wasm_pi_thermal` (a WASM PI controller against the analytic response of a thermal mass).

## 3D rendering

Every 3D view (model preview, results animation, CFD and 3D magnetics fields) draws one scene: the surfaces, spheres, line segments and field colors of the model or of a stored frame, in world coordinates. The **render presets** decide how that scene becomes an image. The same renderer produces the live view, the stills and videos of the render export, `omp-cli render`, and the assistant tools `render_view` / `render_animation`.

### Presets

| Preset | `--preset` | Image | Where |
|---|---|---|---|
| **Raster** (default) | `raster` | Shaded surfaces, slices, isosurfaces, arrows and point clouds with labels and legends on top. The GUI draws it on the GPU (4x multisampling when the adapter supports it) and falls back to the software z-buffer rasterizer; `omp-cli render` and the MCP tools always use the software rasterizer, so they need no GPU | live view, export, CLI, MCP |
| **Enhanced** | `enhanced` | The path tracer with 2 path vertices (direct light, traced shadows, ambient occlusion and reflections, one bounce) at a fixed sample count (default 16) and the built-in edge-avoiding à-trous denoiser (Dammertz et al. 2010) with a temporal average (Nehab et al. 2007) | live view, export, CLI, MCP |
| **Path traced** | `pt` | Progressive compute-shader path tracer with 6 path vertices (default 64 samples per pixel): soft shadows, reflections, refraction, volumes | live view, export, CLI, MCP |
| **Offline** | `offline` | The same path tracer with 16 path vertices (default 256 samples per pixel) and an optional time budget per image | export, CLI, MCP (not the live view) |

Enhanced, Path traced and Offline need a graphics adapter with compute shaders; Raster does not. The path tracer runs on the application's own `wgpu` device (Metal, Vulkan or DX12), with no extra library. A software adapter (lavapipe, WARP) is used only when `OMP_RENDER_ALLOW_CPU_ADAPTER=1`.

Colors have three modes:

* **data** (the default for results with a field): the path tracer looks the field value up in the colormap of the legend at every hit and shades it with Lambert lighting normalized to 1 for the best-lit face, with an identity tone curve, so the colors follow the legend.
* **flat**: the legend color on every face, unshaded.
* **cinematic**: the AgX view transform with an exposure in EV (the default for scenes without a field). Its colors are not calibrated to the legend, so use it for figures of models without a field.

### The live 3D view

The preset dropdown and the ⚙ button are at the top right of every 3D view. The status line below them shows the preset, the tracing tier (`T1` compute BVH, `T2` hardware ray queries), the geometry path (`MS` mesh shaders, `CX` compute and indirect draw, `CPU`), the samples per pixel, the frame time, the resolution scale and `converged`. When the traced path cannot run, the view draws with the raster and shows the reason in orange.

| ⚙ setting | Meaning (default) |
|---|---|
| adaptive quality, target frame time | Holds the target (33 ms) while the camera moves: the resolution steps down to 0.75 and 0.5 and the samples per frame drop, then the image refines at rest |
| resolution scale, max samples / px | Fraction of the window the image is traced at (1); the image stops refining at this sample count (256) |
| denoise | The built-in denoiser: temporal accumulation with reprojection and an edge-aware filter guided by normal, depth, albedo and field value (on). Volumes are not denoised |
| colors, exposure | data / flat / cinematic (data), exposure in EV for cinematic |
| shadows, ambient occlusion, reflections | Traced terms of the Enhanced preset (on) |
| Environment | Lighting, see below |

The settings are remembered for your user, not per model, in `render_live.json` in the configuration folder (macOS `~/Library/Application Support/OpenMultiPhysics`, Windows `%APPDATA%\OpenMultiPhysics`, Linux `$XDG_CONFIG_HOME/openmultiphysics` or `~/.config/openmultiphysics`; `OMP_CONFIG_DIR` overrides it). The volume of a result is not remembered. Picking still uses the raster identifier pass, so clicking selects the component with every preset; with a traced preset the hover read-out of flow and field values is off. Labels, legends, value tags and axes are drawn on top and never traced.

### Volumes and free-surface water

With a traced preset, the **volume rendering** checkbox of the CFD and 3D magnetics panels draws a scalar field as an emitting and absorbing medium (emission-absorption with one scattering event, delta-tracked (Woodcock) transmittance) using the colormap of the legend:

* CFD quantities: speed, vorticity, Q criterion, temperature, pressure, and the extra fields of the domain (species, `phi` for the fill fraction).
* 3D magnetics: |B|, |H| and |J|, resampled from the tetrahedral mesh onto a grid.

The value range is taken from the data (magnitudes from 0 to the 99.5th percentile, signed quantities symmetric about zero) unless you fix it. The opacity over the range is a piecewise-linear curve: drag its points, double-click to add one, right-click to remove one. An opacity scale multiplies the density, and **volume casts shadows** makes the volume attenuate secondary rays. The free surface of a VOF liquid domain (`cfd_liquid`) is drawn as water: an isosurface of the fill fraction 0.5 with refraction index 1.333 and the absorption of pure water (Pope & Fry, *Appl. Opt.* 36, 1997). The Raster preset keeps showing the slices, isosurfaces and point clouds of the panels. The grid of a CFD frame is uploaded whole (64 MiB at 256³).

### Environments

Traced presets take their light from an environment (the Raster preset ignores it):

| Setting | Values |
|---|---|
| Lighting | `default` (the key light and sky of the viewer, bit for bit the image of before), `studio` (a soft studio map plus a soft key light from the viewer's light direction), a bundled HDR image `hdri:studio`, `hdri:overcast`, `hdri:sunny`, `hdri:industrial`, or `hdri:<file.hdr | file.exr>` (equirectangular, z up, relative to the model file) |
| intensity | Multiplier of the environment radiance at the exposure of intensity 1 (default 1) |
| rotation | Turns an HDRI about the vertical axis, degrees |
| sun | On by default. Off clips the sun peak of an HDRI map (texels above 100 times the mean luminance) or removes the key light |
| ground | `none`, `plane` (a gray diffuse plane under the model that receives shadows and bounces light) or `catcher` (a shadow catcher: only the shadows over the background, whose opacity is stored in the alpha channel of an EXR) |

The four bundled maps are 1k Radiance HDR images from Poly Haven (CC0): `studio_small_09`, `kloofendal_overcast_puresky`, `qwantani_noon_puresky`, `industrial_workshop_foundry`. A 1k map looks soft as a visible background at wide fields of view.

### Materials and textures

The materials editor (**Materials** in the title bar) sets the appearance the path tracer uses, next to the physical properties of a material:

* color, metallic, roughness, opacity;
* **transmission** (0 to 1) with an **index of refraction** (1 to 3; presets glass 1.5, water 1.333, PMMA 1.49, polycarbonate 1.585, diamond 2.42): a rough dielectric (Walter et al., *Proc. EGSR*, 2007) with energy compensation; solids only (no thin walls). The built-in glasses, PMMA, PC, water, coolant and oil carry values;
* **emission**: color and strength; emission is counted on BSDF hits only, so emissive surfaces light the scene through the path tracer without next-event sampling;
* **texture maps**: base color, normal, roughness / metallic and opacity (PNG, JPEG, HDR or EXR; a path inside the model folder is stored relative to it);
* **UV mapping**: *Auto* (the UVs of the mesh when it has them, otherwise triplanar), *Triplanar* (box mapping along the dominant normal axis in the object frame, tile size `uv_scale`, 0.1 m by default) or *Mesh UVs*. No importer reads UVs yet, so Auto is triplanar today.

A preview sphere, traced with the path tracer (64 samples), shows the material while you edit it; without a GPU it shows a flat swatch. Old model and material files keep loading; the material library format is 5. Not implemented yet: next-event sampling of emissive triangles, thin-walled transmission, absorption inside solids, opacity maps in shadow rays, mipmaps.

### Rendering stills, sequences and videos

**Export… → Image / video → Open render export…** opens a background job with progress, an estimate and **Cancel** (a cancel keeps the images written so far):

| Field | Choices |
|---|---|
| Preset, size | Raster, Enhanced, Path traced, Offline; 1080p, 1440p, 4K or any size (up to 16384 px) |
| Quality | Samples per pixel, or a time per frame (the samples are the upper limit) |
| Color, environment | As in the live view |
| Format | PNG (8 bit), PNG 16-bit, OpenEXR (32-bit float, linear) with optional layers albedo, normal, depth and field value |
| Frames | Current, all, or a range with a step |
| Camera | The current view, an orbit (one turn over the frames), keyframes added from the view, or follow a body |
| Video | GIF (needs nothing) or MP4 (needs ffmpeg) |
| Denoise | OIDN (path traced and offline only) |

With several frames the frame number is added to the file name. When the renderer fails, the dialog offers a screen capture of the viewer window instead.

The same job from the command line, without a window:

```bash
omp-cli render <example | model.json | results.ompr> --out img.png [options]
```

| Option | Meaning (default) |
|---|---|
| `--preset raster\|enhanced\|pt\|offline` | Preset (`raster`) |
| `--size WxH` | Image size (1280x720) |
| `--spp N` | Samples per pixel (enhanced 16, pt 64, offline 256; ignored by raster) |
| `--time-budget <s>` | Stop adding samples after this time (pt and offline; `--spp` is still the limit) |
| `--max-depth N`, `--seed N` | Path vertices (enhanced 2, pt 6, offline 16) and random seed (1) |
| `--frame N`, `--all-frames`, `--frames first:last[:step]` | Frame of a results file (the last); the sequence is written to `<out>_0000.<ext>`, ... |
| `--run` | Run case 0 first when the model has no results; without it, a model file is drawn in its initial state |
| `--camera <file.json \| '{...}'>` | `eye`, `target`, `up` [m], `fov` [deg of the smaller image side], `ortho`, or an orbit `yaw`, `pitch` [deg], `dist` [m]; default: the thumbnail view of the whole model. `--baseline-cam 0\|1` selects one of the two fixed reference cameras |
| `--camera-path orbit[:turns[:elevation]] \| keys.json \| follow:<body>[:dx,dy,dz]` | Moves the camera over a sequence: a turntable (whole turns loop), a spline through keyframes `[{t, cam: {...}}]` (`t` in simulation seconds), or a camera that follows a body, mesh or particle cloud |
| `--repeat-frame N` | Repeats the single frame of a model without results N times, for a turntable of a static model (`--camera-path orbit --all-frames`) |
| `--format png\|png16\|exr` | Image format (`png`). EXR holds the scene-referred radiance before the tone curve with pt and offline, and a transparent background |
| `--aovs albedo,normal,depth,value\|all` | Layers of an EXR from a traced preset: `albedo.R/G/B`, `normal.X/Y/Z` (world), `depth.Z` (camera distance in m, `inf` where nothing is hit) and `value.V` (the field in the units of the legend, NaN where there is none). They come from one sample per pixel, so their edges are aliased |
| `--video mp4\|gif`, `--fps N`, `--crf N` | Encode the sequence (30 frames/s; CRF 18, MP4 only). The images are kept. GIF is written by the program (a 256-color palette, at most 960 px wide); MP4 needs ffmpeg (bundled in `lib/ffmpeg` of the packages, otherwise found on the `PATH`; H.264 from the platform encoder where there is one) |
| `--oidn` | Denoise pt and offline images with Intel Open Image Denoise, guided by albedo and normal; warns and does not denoise when it is not installed |
| `--color-mode data\|flat\|cinematic`, `--exposure <EV>` | Colors (data with a field, otherwise cinematic) and exposure for cinematic (0) |
| `--volume auto\|none\|speed\|vorticity\|qcrit\|temperature\|pressure\|<extra>\|bmag\|hmag\|jmag\|<json>`, `--volume-opacity k` | Volume of CFD or 3D magnetics results. `auto` is the vorticity of the flow domains and the water surface of free-surface domains; JSON keys: `field`, `opacity`, `tf` (`colormap`, `range`, `opacity` `[[u, alpha], ...]`, `unit_distance`, `density_scale`, `albedo`, `emission`, `anisotropy`), `liquid`, `liquid_absorption`, `shadows` |
| `--env default\|studio\|hdri:<id\|file>[,intensity=k][,rot=deg][,sun=on\|off][,ground=none\|plane\|catcher]` | Environment (traced presets; raster warns and ignores it). Also inline JSON `{preset, intensity, rotation_deg, sun, ground}` |
| `--mag3d <surface,slice,vectors,streamlines,isosurface \| json \| none>` | Display of the 3D magnetics domains of a results file (surface, slice and vectors) |

Every image gets a sidecar `<image>.json` with the preset, backend, size, samples, camera, adapter, triangle / sphere / segment counts, environment, times and the warnings of the render. The materials of the model (transmission, IOR, emission, textures) are used by the traced presets.

#### Optional denoiser: Intel Open Image Denoise

[Intel Open Image Denoise](https://www.openimagedenoise.org) (OIDN, Apache License 2.0) is not part of the packages. `omp-cli oidn-install` downloads the pinned release (version 2.5.1, about 50 MB, the CPU device only, SHA-256 checked) into the configuration folder with its license and third-party notices, and `omp-cli info` shows the line `Open Image Denoise: <version> (<path>)` or `not installed`. The program loads it at run time, searching `OMP_OIDN_LIB`, `lib/oidn` of the package, the downloaded copy and the system, in this order. The live view always uses the built-in denoiser.

### Interchange: OpenUSD and glTF

* **OpenUSD**: `omp-cli export-usd <example | model.json | results.ompr> --out scene.usda [--frames all|last|N|first:last[:step]] [--size WxH] [--camera ...] [--fps N] [--no-lights] [--run]`, or the MCP tool `export_results` with `format: "usda"`; the command is the alias of the operation `export_usd` (not on the tool list, callable by name or through `omp_call`; `--physics` adds the UsdPhysics prims, `--physics-only` writes only those). The command reads texture files from any path; a call through the MCP server or the app reads them only from the model folder and names the rule in a warning. The text file (Z up, 1 unit = 1 m) holds the scene the renderer draws: meshes with time-sampled points, normals and vertex colors (`primvars:field` in the units of the legend), spheres, points and line segments as curves, `UsdPreviewSurface` materials with `UsdUVTexture` textures (copied to `textures/`), a camera, and a dome and a distant light. It opens in Omniverse, Blender, Houdini and other USD tools, which gives you their renderers. Not exported: CFD volumes and liquid surfaces; transmission is approximated by opacity (the true values are stored as custom data). The writer is pure Rust and needs no USD library.
* **glTF / GLB** (`export_results` `glb`, `omp-cli export --format glb`, results export): the materials carry `KHR_materials_transmission`, `KHR_materials_ior` and `KHR_materials_emissive_strength`, with embedded PNG / JPEG textures (a box-projected `TEXCOORD_0` where a mesh has no UVs; the opacity map is folded into the base color alpha).

### Assistant tools

`render_view` renders the open model or its stored results (`source`: `auto`, `model` or `results`; `case`; `frame`) to one image and returns its path and sidecar. `render_animation` renders `frames` (`all`, `last`, an index or `{first, last, step}`) along a fixed camera, an `orbit` (`turns`, `elevation_deg`, and `frames`, the image count of a turntable of a model without results, default 72) or `follow` (`body`, `offset`), and optionally an `mp4` (needs ffmpeg) or `gif` video (`fps`, `crf`; 30 frames/s and CRF 18 by default, as `omp-cli render`). Both take `preset`, `width` / `height` (16 to 4096 px, default 1600 x 900), `spp` (up to 8192), `camera` (`fit`, `baseline0`, `baseline1` or an object as above), `color_mode`, `env`, `volume`, `format` (`png`, `png16`, `exr`) and `out` (default: a `renders/` folder next to the model). A frame series is bounded: at most 200 000 frames times samples per pixel for a traced preset, 5000 frames, and `max_seconds` of wall time (default 600, at most 3600), after which the job stops and returns the files written so far. Models without 3D geometry give an error. `export_results` with `usda` writes the OpenUSD scene described above (frames, camera, `width` / `height` for its aspect, `fps`, `lights`).

### Graphics requirements, fallbacks and checks

The renderer chooses by what the adapter reports, not by vendor. `omp-cli render-caps` prints the adapters as JSON with the geometry path, the tracing tier, the mesh and storage limits and the adapter that would be used.

* **Tracing tier**: `T2` hardware ray queries where the adapter reports them (Vulkan; Apple silicon under Metal also reports them); `T1`, a compute-shader BVH traversal (any adapter with compute shaders), otherwise. Both share all shading code, and `T2` is used automatically only for scenes of at least 10 000 triangles that have 4 times more triangles than spheres and segments. Any error of a `T2` render discards the image and repeats it on `T1`. `OMP_RENDER_NO_RQ=1` forces `T1`.
* **Geometry path**: `MS` (task and mesh shaders, where reported), else `CX` (compute pass and indirect draw), else `CPU` projection. `OMP_RENDER_NO_MS=1`, `OMP_RENDER_NO_CX=1` and `OMP_RENDER_GEOM=ms|cx|cpu` select one; a path the device cannot run falls back along MS, CX, CPU.
* **Software raster**: `OMP_SOFTWARE_3D=1` (the 3D views) or `OMP_RASTER=cpu` (headless raster) use the CPU rasterizer. `OMP_RENDERER=glow` selects the OpenGL renderer, which has no compute shaders: only the raster is available. `OMP_RENDERER=wgpu|dx12|vulkan|gl` chooses the graphics backend (the default on Windows is DX12, because Vulkan flickers on many setups).
* **Volume memory**: a CFD or magnetics volume larger than `OMP_RENDER_VOLUME_MB` (default 512 MiB, fractions allowed) or 2048 cells on an axis is rendered at half resolution (repeatedly, until it fits), with a warning; cells without data are left out of the averages.
* **Backends**: Metal, Vulkan and DX12. Mesh shaders and ray queries are optional features and every path has a compute fallback. DX12 offers no hardware ray queries, so it traces on `T1`; its mesh shaders need passthrough shaders, and `render-caps` shows which geometry path the adapter gets. Everything has been measured on Apple silicon (Metal) so far; the Vulkan and DX12 paths run the same code but are not yet measured on NVIDIA, AMD or Intel adapters.

Developer checks (JSON on stdout, exit code 3 for `render-check` and 1 for `geom-check` when a check fails):

* `omp-cli render-check [--out <dir>] [--only furnace|lambert|bvh|crack|determinism|colormap|hdri|g3|volume|denoise|refit|export|materials|usd|all] [--quick]` runs the path tracer against analytic values: a white furnace, a Lambert plane under a sun, BVH traversal against brute force, watertight hits, determinism, colormap fidelity, environment-map sampling, a Gaussian blob and a slab volume with analytic transmittance, the denoiser, BVH refit, the export formats, the materials (glass furnace, an IOR 1 sphere is invisible, texture lookup, emission, a shadow catcher equals the background where nothing shadows it), the agreement of `T1` and `T2` (`g3`) and a structural check of the `.usda` writer (`usd`; `all` runs everything except `g3` and `usd`).
* `omp-cli geom-check [<out_dir>]` compares the mesh-shader, compute and CPU geometry paths (images and frame times) and the GPU isosurface with the CPU one.

The path tracer and the geometry paths have been measured on Apple silicon (Metal) only so far (see Backends above). The checks above are verification aids; they are not a certification or qualification of the packages for any use.

## 3D field post-processing (`post3d`)

Pure-Rust tools on `.vtu` files (an export of the results, or any tetrahedral mesh with point data), also available as the MCP tools `map_field`, `field_calculator`, `vortex_cores`, `probe_line`, `diff_cases` and as `omp-cli post3d <map|calc|vortex|probe|diff|demo> key=value ...` (the keys are the tool arguments).

* **map**: nodal fields between two non-matching meshes: `nearest`, `consistent` (shape functions, exact for linear fields), `conservative_l2` (default) and `conservative_lumped` (exact tet-tet intersection volumes through a supermesh, so the integral is conserved to round-off, about 1e-14 relative) and `rbf` (Wendland C2 with a linear polynomial). Reports the integrals before and after, the conservation error and uncovered volumes.
* **calc**: expressions over the fields, `+ - * / ^`, `grad`, `div`, `curl`, `laplacian`, `mag`, `dot`, `cross`, component access (`u.x`, `T.xy`), `trace`, `det`, `sym`, `dev`, `vonmises`, `eig1..3`, `qcrit`, `lambda2`, with statistics and an optional output `.vtu`.
* **vortex**: Q criterion and lambda-2 from the velocity gradient of a `.vtu`, or from the 3D volume frame of a CFD domain of the last results (`source=cfd`, solid cells ignored): ranges, vorticity, core volume and fraction.
* **probe**: samples a field along a line and its exact piecewise-linear line integral. **diff**: the difference of two cases on the mesh of the first (L1, L2, Linf, relative L2 and the location of the maximum per field; the second is mapped first when the meshes differ).
* **demo**: thermal-to-structural workflow on a steel bar: the temperature field is mapped to a structural mesh and converted to equivalent nodal thermal loads (the sum of the loads is zero to round-off).

SI units; tetrahedral meshes with P1 fields; vectors are `[x, y, z]`, tensors row-major.

## Measurement files (DAQ import)

`omp-cli daq <file>` and the MCP tool `import_daq` read a measurement file (the format is detected from the content) and list its groups and channels with unit, sample count, time span, minimum, maximum and mean. Formats: NI LabVIEW / DAQmx `.tdms` (TDMS 2.0, interleaved and contiguous data, DAQmx scalers), ASAM MDF4 `.mf4` (sorted and unsorted data groups, compressed blocks, linear / rational / table conversions), HDF5 `.h5` (one group per channel group, 1-D numeric datasets) and CSV (Tektronix, Keysight / Agilent and Rigol oscilloscope headers, generic delimited text). Times are in seconds; units are kept as the text found in the file. The readers feed the calibration bench (`omp-cli calibrate`, MCP `calibrate_model`: fits case parameters to measured channels with 95 % confidence intervals; `--data project` uses 1-D project tables named `meas_<channel>`) and the report templates (`omp-cli report`).

## Conformance run (`omp-cli conformance`)

`omp-cli conformance run` checks this build on this machine and writes one JSON result file (schema `omp-conformance-v1`) that also holds the capabilities report, so that two machines or two builds can be compared item by item. Each item meets its criterion, does not meet it, or is skipped with the reason; wall times are stored as information and are never part of a criterion.

```
omp-cli conformance run [--profile quick|package] [--out <file>|-] [--budget-min N] [--no-gpu] [--no-timing] [--slow] [--only <text>] [--note <text>]
omp-cli conformance profiles
```

| Profile | Contents | Time |
|---|---|---|
| `quick` | capabilities report and the open V&V scorecard | seconds |
| `package` (default) | `quick`, the GPU helper self-tests, a timing set of five examples, and the analytic or published values stated for the examples of the library | minutes, within `--budget-min` (default 20) |

Every model run is bounded to 5 minutes. `--slow` adds the long-running examples, `--only` keeps the examples whose id contains the text, `--no-gpu` and `--no-timing` leave those sections out (they are then listed under "not run"). Exit codes: 0 no item fails its criterion, 1 at least one does, 2 usage, 3 the result file cannot be written. The report is a verification and validation benchmark report, not a regulatory certification or a substitute for independent physical testing and sign-off by a Professional Engineer.

## Environment variables (`omp-cli env`)

Every `OMP_*` and `WBM_*` environment variable that the tools, build scripts and tests read is listed in one table (crate `omp-env`).

```
omp-cli env list [--json] [--scope run|build|script|test|ci|internal] [--set-only]
omp-cli env check [--json]
```

`env list` prints each variable with its scope, kind, description and current state; the value of a secret is never printed, only whether it is set. `env check` compares the variables that are set in this shell with the table: it names an unknown variable together with the nearest known name, an old name together with the name to use, and a name that this version does not read yet together with the names to use for now. Exit codes: 0 nothing to report, 1 an unknown, old or not yet read name is set, 2 usage.

A variable that was renamed is read by its current name only. When its old name is set, the value is ignored and the program prints one warning on standard error that names the variable to use (`omp: OMP_THREADS_OVERRIDE is an old name and its value is ignored; use OMP_THREADS`); a build prints the same as a build warning for the old names of build variables.

## Evidence packs (`omp-cli attest`)

`omp-cli attest` runs a named check set on the results of a model and bundles the model, the results, tool versions and the checker report into a folder (or a ZIP, `--zip`) with a SHA-256 manifest and an Ed25519 signature. The report states, for every criterion, whether the result is "meets criterion" or "outside criterion" against the limit of the check set; it never issues a regulatory verdict.

```
omp-cli attest list
omp-cli attest keygen [--out omp-attest-key.json] [--label text]
omp-cli attest run <model|example|results.ompr> --check <set[,set]|all> [--out <dir>] [--zip] [--key key.json] [--set key=value]... [--opts options.json] [--case N] [--evidence file]... [--name text] [--no-run] [--json]
omp-cli attest check <pack dir | pack.zip> [--public-key <hex | key file>] [--json]
```

| Check set | Content |
|---|---|
| `basic` (default of the MCP tool `attest_model` and of the spec key `verification.check_set`) | Tool identification, physics audit and a repeat run of the model; needs no options and applies to every model |
| `ul9540a` | Thermal runaway propagation, cell to cell (criteria of UL 9540A, ANSI/CAN/UL 9540A) |
| `ipc2152` | PCB trace current and temperature rise (IPC-2152 / IPC-2221 trace heating) |
| `en14825` | Seasonal coefficient of performance (SCOP) of heat pumps (EN 14825); the temperature bins are those of Regulation (EU) No 813/2013, Annex III, Table 5, unless `bins_file` names your own |
| `ieee1547` | Voltage and frequency ride-through (IEEE Std 1547-2018); no ride-through tables are built in, so `envelope=<file.json>` with the regions you design for is required |

Set-specific options are given with `--set key=value` (`omp-cli attest --help` lists them; channels are `Component|name` as printed by `omp-cli run`). `run` exits with code 2 when a result is outside its criterion; `--no-run` uses stored results. The key comes from `--key` or from the file named by `OMP_ATTEST_KEY` (the old name `OMP_CERTIFY_KEY` is ignored with a warning); `keygen` writes `omp-attest-key.json` by default. Without `--out`, the pack folder is `<model name>.attest`, and the MCP tool writes `<stem>.attest-<tag>` next to the model. A pack holds `manifest.json` (format `omp-attest-1`, files with SHA-256 and size, tree hash, verdicts, signature), `model.omp.json`, `results.ompr`, `results/case_N.json`, `report.json`, `report.md`, `versions.txt`, `checks/<id>/...` and the `evidence/` files attached with `--evidence`. `check` recomputes every hash, rejects files that are missing, changed or not listed, recomputes the tree hash and checks the signature, and exits with code 2 on any difference; with `--public-key` a pack signed by another key fails. Packs of format `omp-certify-1` still verify. Keep the key file private.

From the assistant, the MCP tool `attest_model` writes the pack (`certify_model` is a deprecated alias), and `synthesize_from_spec` takes the argument `attest` and the spec key `verification.attest`. On the command line, `omp-cli certify` is a deprecated alias of `attest` (`certify verify` maps to `attest check`).

Every report and pack carries this statement: *Verification & validation benchmark report only; not a regulatory certification or substitute for independent physical testing and Professional Engineer (PE) sign-off.* A pack is evidence of what was run and checked with the stated criteria, not a certificate issued by a standards body, and it does not qualify a tool or a design for any use. The tables of the standards are not reproduced: where a check needs one, you supply it.

## Periodic steady state, restart and checkpoints

* **Automatic stop at periodic steady state** (Run Setup, Transient study): *Stop at periodic steady state* with the *Cycle period T* (`periodic_period`), the *Cycle-to-cycle tolerance* (`periodic_tol`, default 1e-3; must be positive, a value of 1 or more accepts any run as periodic) and the *Minimum cycles* (`periodic_min_cycles`, default 3, never fewer than 2). At the end of every cycle T the run compares, for every result channel that is an instantaneous quantity (cumulative integrals such as heat or energy delivered, solver diagnostics and quaternions are excluded), the value at the end of the cycle and the rms over the cycle with those of the previous cycle; the run ends when the largest relative change is within the tolerance after at least the minimum number of cycles. Use it for thermal, circuit, gas and refrigerant cycles with a periodic drive. The end time must cover at least the minimum number of cycles; the model check warns otherwise.
* **Restart and checkpoint**: `omp-cli run <example | model.json> [--case N] [--restart state.omps] [--checkpoint state.omps]` (Run Setup: *Restart from* / *Save checkpoint to*; study attributes `restart_file`, `save_checkpoint_file`). A successful run writes its final state to the checkpoint file; a later run starts from it: the final temperatures of heat masses, capacitor voltages, inductor currents, battery SOC, gas volume states and shaft speeds replace the initial conditions of the matching components (matched by name). With several cases every case writes the same file, so select one with `--case N` to keep its state.

## Result quantities

Besides the displacements, velocities, reactions and stresses of earlier versions, runs report:

* **FE line parts**: signed peaks over the part of the section resultants *N*, *Vy*, *Vz*, *T*, *My*,
  *Mz* (beams, ANCF beams included: all six; cables: N and the bending moments; bars: N and the **axial stress**; springs:
  the spring force) — `section axial force N (peak)`, `section shear force Vy (peak)`, … , `axial stress (peak)`.
* **FE solid and shell parts** (multiphysics solids too, with their stress colour map): von Mises (max, mean), **max / min principal stress** and the
  **hydrostatic stress** (peak); shells and plates (BST, Reissner, plate component) report the stress at
  the critical surface of the shell, so a plate under pressure gives the bending stress 6·M/h².
* **FE nodes and connection areas**: a Point Probe on a node or connection area records position,
  velocity, acceleration and displacement (average over the area's nodes).
* **Supports**: reaction forces *and moments* of a clamped (all six DOF) support, also on shell edges.
* **Modal studies**: the run log lists the **effective modal mass** of every mode (also of Craig-Bampton reduced parts) (x / y / z, in % of the
  total mass, and cumulative).
* **Energy probe**: kinetic energy of bodies and shafts, gravitational potential energy, number of
  contacts, **elastic energy (springs)**, and a *total mechanical energy* that includes the elastic
  energy and particle clouds. It also carries the system diagnostics: **Newton iterations per step**
  (implicit integrators), iterative **solver iterations and residual**, **wall time per step** and
  **real-time factor** (the run log prints their mean / max), the largest **constraint violation**
  over all links (the log warns when it exceeds 1e-3 of the model size at the end of a run), and
  **contact statistics**: deepest penetration, largest and summed normal contact force. Every joint
  has a *constraint violation* channel and every body a *number of contacts* channel (next to its
  resultant contact force and torque).
* **CFD**: for immersed bodies *Strouhal number f·L/U∞* and *lift frequency (second half)* (from the
  lift signal), the moment coefficient *C_m*, and for resolved or correlation heat transfer the
  *Nusselt number h·L/k*.
* **Gas engines**: *indicated efficiency* (per fuel energy supplied, with *fuel energy supplied per
  cycle*), *indicated efficiency (per energy released)* and the cylinder's *wall heat loss (step mean)*.
* **Refrigerant compressors**: *power input (shaft)* of a shaft-driven compressor (*electrical power*
  for the speed and thermostat drives).
* **Control blocks**: setpoint, measurement, error, output and integral term of each PID Controller.

### Model files and renamed inputs

Models are saved with a `format` version (currently 3) and write the wiring as `interface` (connections),
`interface_places` (box sides moved on the model map) and shared project geometries (`geometries`). Older files
(format 0, 1 and 2) load unchanged: they are migrated once on load (`omp-core/src/migrate.rs`), the load message
lists what changed, and the next save writes the current format.

* **Format 2 → 3 (unified geometry migration)**: inline `fe` parts (`Component::legacy_fe`), `ParamKind::Geom2D`
  JSON attributes on `gas_rocket_nozzle`, retired `beam` / `cable` / `plate` components (converted to `fe_line` /
  `fe_shell`), `ac_cutout` components (folded as `Subtract` features onto sibling `ac_obstacle` assets), and
  inline shape attributes on `body`, `floor`, `conveyor`, `peri_solid`, `particle_cloud`, `granular`, `ac_*`,
  `cfd_*` and `vehicle_terrain` are extracted losslessly into `Project::geometries` with `Component::geom`
  bindings and projected interfaces (`sync_geometries`).
* **Format 0 → 1 renames**: the migration also renames the following inputs and converts the values that changed unit.

* **Temperatures** are `T_…` (a lower-case `t_…` is a time): `T_wall` (Volume / Plenum, Combustor, Engine Cylinder,
  Pipe / Duct, Duct and the Chemistry reactor), `T_in` (Refrigerant Condenser and Evaporator), `T_cut_in` and `T_cut_out`
  (Refrigerant Compressor thermostat), `T_min` and `T_max` (Heat Pipe), `T_hi` and `T_lo` (Thermostat), `T_rated`
  (Peltier module), `T_cell` (PV module) and `T_ref` (the reference temperature of the resistance models of resistors,
  inductors, batteries, voice coils and machines).
* **Chemistry pressures** (`p0`, and `p_a`, `p_b` of the pressure sweeps) are in Pa; files from before the change stored bar,
  and the values are multiplied by 1e5 on load.
* **Voice Coil**: the moving mass is `mms` (was `j`; `j` is the inertia of the machines). **FE Solid Part**: the specific heat is `cp`
  in J/(kg·K) (was `c`).
* **Engine Cylinder**: the interface that takes the reaction on the engine block is `housing`, as on the other machines (was
  `block`), and both combustion models use one Wiebe pair, `wiebe_a` and `wiebe_m` (the spark-ignition copies
  `wiebe_a_si` and `wiebe_m_si` are folded into it).
* **Single-ended gas components** (Ambient / Open End, Injector, Source, Helmholtz Resonator, Quarter-Wave Resonator, Fuel
  Injector, Microphone) name their one interface `node` (was `port`).
* **Choices**: the options of the valve and throttle control, the compressor drive and the heat-exchanger wall now say
  "interface" where they said "port" (for example *ECU (cmd interface)*).
* **Display names**: the FE surface components are *Convection (FE surface)* and *Radiation (FE surface)*, the lumped network ones
  *Convection (heat network)* and *Radiation (heat network)*.
* **Channels**: the Engine Control Unit's speed channel is *engine speed (rpm)* (a PID Controller measuring *ECU | engine speed* is
  updated), and the beam stress monitor reports *max. beam stress (axial + bending)* in Pa (was MPa).

The AI assistant's tools follow the same rename: `connect`, `disconnect` and `add_component` take `interface_a`,
`interface_b`, `interface` and `connect_interface`, `update_case` and `remove_case` take `case`, and `run_study` takes
`query` to filter channels. The old `port_*`, `index` and `channels` names are still accepted.

## Numerical notes and changes

Behaviour that changed with the bundled Chrono and this application, and that results depend on:

* **Damping is no longer counted twice.** With the default *Euler implicit, linearized* integrator the
  damping supplied through Jacobians (FE Rayleigh damping, bushings, shaft torsional dampers) was
  included both in the Jacobian and in the residual, so damped transient models were damped twice. This is
  fixed in the bundled Chrono: damped transient results now show the damping as specified (ζ = β·ω/2
  for stiffness-proportional β, c/(2·√(k·m)) for a bushing; the integrator's own numerical damping
  ω·h/2 is still present with this integrator, use HHT to avoid it).
* **Integrator switch.** Models with NSC contact or joint limits run with the linearized Euler integrator
  automatically; the model check says so. Tracked vehicles run with the linearized rule or with HHT-α (with its
  iterative solver, each HHT step starts its Newton iteration from zero multipliers; about eight times slower);
  Euler implicit (Newton) and Newmark are switched to the linearized rule for them, because they still diverge on
  the track contacts. Wheeled vehicles run with any integrator (the velocity
  prediction of the Newton integrators carries the shaft speeds that Chrono::Vehicle sets before each step).
* **Linearized Euler and fast rotation.** The linearized rule drops the centripetal part of a finite rotation
  within a step, so a fast-rotating flexible part is strained and loses spin (a free steel ring at 20 rad/s:
  25 % in 0.02 s at a 1 ms step, 0.1 % at 0.1 ms; more with stiffness-proportional damping). Use HHT-α for
  rotors and spinning beams. Deformable vehicle tires (ANCF, Reissner, corotational) lose wheel spin with the
  linearized rule (HMMWV with ANCF tires off the ground: 21.40 → 21.24 rad/s in 5 ms, still falling); with HHT-α,
  dt ≤ 0.5 ms and the default SparseQR solver (Accelerate or Pardiso LU) they keep it (21.42 rad/s) for about
  35 % more solver time (about 1.5 s per 0.5 ms step for a full HMMWV). The model check warns about both.
* **Default direct solver (SparseQR).** Eigen's rank-revealing `SparseQR` is a left-looking factorization
  without supernodes: on solid meshes it was two to three orders of magnitude slower than a sparse LU
  (tetrahedral solid, 10k unknowns: 160 s for the factorization; 38k: not done after 30 minutes). The default solver now equilibrates the system (symmetric
  Ruiz scaling of rows and columns, so that stiff elements next to unit constraint rows no longer make it
  badly scaled), factorizes it with the fast sparse solver of the build (Intel oneMKL Pardiso, Apple
  Accelerate LDLᵀ with threshold pivoting / LU, or Eigen SparseLU), estimates its condition by two steps of
  inverse iteration and refines each solution iteratively. Redundant constraint rows are found by a
  rank-revealing QR of the constraint Jacobian alone (small next to the whole matrix) and left out: their
  multipliers are 0 and the equivalent constraints that stay carry the reaction (a valid, deterministic
  split; a support applied twice reports the whole reaction on one of the two). Only a matrix that stays
  singular (condition estimate above 1e10 or a failed factorization: motions a static analysis leaves
  free), redundant constraints that contradict each other (least-squares solution), or a solution whose
  backward error stays above 1e-10 go to sparse QR, as before; the run log names the factorization used,
  the redundant rows left out and the reason for a QR fallback. A 225k-unknown solid with every support
  applied twice takes about 13 s instead of not finishing. Modal reduction uses the same solver for its
  static modes (Chrono's default there was the unscaled `ChSolverSparseQR`), and the SparseLU choice hands
  a system it cannot factorize to it instead of failing at every step. Free motions: the singularity test
  yields one such motion, and the run log names the FE nodes / bodies it moves, their centre and main
  directions ("free motion: 120 FE nodes around (0.5, 0.1, 0.1), mostly along y and z"); systems with free
  motions above 6000 unknowns are not given to sparse QR (minutes to hours) but stop with that message.
  Free motions and contradicting redundant constraints are reported as run warnings. The frequency-domain
  study and the iterative (Krylov-Schur) modal solutions leave redundant constraint rows out as well
  (before, the frequency study stopped with "the linearized system is singular"). Before, scaling rows and columns once
  by 1/√(row max) had fixed supports being silently dropped on stiff models, but left the constraint rows
  at ~1/√H (condition ~1e11 for a steel solid, close to the QR rank threshold); the equilibrated matrix
  of the same model has a condition of ~1e6. Apple Accelerate's symbolic LU factorization is not re-entrant
  (parallel cases crashed inside it), so concurrent runs take turns for that one call. Timings and checks:
  `static_solver_large_model`, `parallel_static_solves`.
* **Elements and loads.** The stiffness of the 20-node hexahedra is corrected. ANCF beams: section
  orientation (rectangular `wy` × `wz` sections bend about the right axis) and an equivalent circular
  section for `d`; pins (Fixed Support with released rotations) work on ANCF nodes. Pressure on quadratic
  faces uses consistent nodal loads (patch test exact for every element). Fixed-support reactions are
  reported on the part with world-axis DOF masks (a partial support fixes the absolute axes also on a
  rotated body); Prescribed Motion uses world axes; linear motors act along their set axis.
* **CFD.** Cells a moving body leaves are refilled at the density of their neighbours; thermal
  diffusivity and the resolved heat measure follow the lattice → SI scaling; stability warnings in
  the log and a stop on NaN; `GFORCE` (gravity) for domains that follow a body; the yaw reaction of a
  rotor reaches its mount.
* **Drives.** The FOC rotates its voltage with the rotor angle in the middle of the PWM period (angle
  advance, no steady-state decoupling error); Static studies apply the DC motor torque (stall current
  V/R_a) to the shaft.
* **NSC contact restitution** follows Newton's law for e < 1 (rebound speed e·v): the bundled Chrono tested the
  bounce against the rebound speed, so a contact closing within the step was settled first and the effective
  restitution was about e/(2 − e). Restitution help: a contact pair uses the smaller value of its two surfaces;
  with SMC the Hertz / Hooke damping is set to give the restitution.
* **Rolling and spinning friction** (Contact group of rigid bodies, floors, particle clouds, granular beds and FE
  contact surfaces: `rolling_friction` / `spinning_friction`, `contact_rolling_friction` / `contact_spinning_friction`
  on FE parts). Both are lengths in m (0 = off, typical 1e-4 … 1e-3 m): the contact resists rolling (relative rotation
  about an axis in the contact plane) or spinning (about the contact normal) with a torque of at most coefficient × normal
  force (`ChContactMaterial::SetRollingFriction` / `SetSpinningFriction`, NSC and SMC). A solid sphere that rolls without
  slipping on a plane then decelerates at a = 5·μ_r·g / (7·R). A contact pair uses the smaller coefficient of its two
  surfaces, so both need a nonzero value. With SMC the torque acts on rigid partners; FE contact surfaces count as non-rotating
  there (Chrono's SMC contact computes the rolling and spinning torques for rigid bodies only). With NSC, the PSOR and Jacobi solvers of an unpatched Chrono overestimate the resistance, the more so the more iterations they take; the bundled Chrono contains the fix (to be proposed upstream). Conveyor belts, peridynamic boundary particles and Chrono::Vehicle terrain and
  tires keep their own materials without these coefficients.
* **FE parts in contact.** Multiphysics solid parts (hyperelastic, thermo-elastic) with a contact surface use a lumped (row-sum)
  mass automatically: the smooth contact forces are explicit, and the consistent mass diverges at the usual steps. They
  honour `contact_restitution` like the other FE contact surfaces (default 0.2; a pair uses the smaller value of its two
  surfaces, and the Hertz / Hooke damping is set to give it).
* **Collision margin and envelope.** The *collision margin* rounds the edges of the Bullet GJK shapes (convex hulls,
  cylinders, rounded shapes; not box-box contact), so the supported footprint of a filleted shape is its half dimension
  minus the margin: with Chrono's 0.01 m a 5 cm hull cube keeps only 0.015 of its 0.025 m half width. With the setting at
  0 (automatic) each body gets a margin of 2 % of its smallest half dimension (at most 0.01 m, at least 0.1 mm), and with
  NSC an envelope (the distance at which contacts are created; it no longer inflates the shapes) of half of it (at most
  0.03 m, at least 1 mm); SMC has no envelope. A value above 0 is applied to every body as given and switches the
  automatic rule off for that quantity; the model check warns when a given margin exceeds 5 % of the smallest half
  dimension of a collide-enabled hull or cylinder. Chrono::Multicore has its own envelope and no margin. FE contact
  surfaces and Chrono::Vehicle models keep their own settings. In single precision, GJK loses accuracy when a convex
  shape is much longer than the contact region (several % of the penetration at length / radius 8 and more), so a
  cylinder with length / diameter above 4, and a box with length / width above 4 when curved shapes are in the model,
  collide as a compound of equal abutting segments (length / thickness of at most 2); mass, inertia and the drawn shape
  stay those of the original. Slender hulls and meshes cannot be split: the model check notes it for hulls.
* **SMC contact restitution and size.** The coefficient of restitution entered is the restitution obtained (Hooke,
  Hertz; 0.01 lower limit; an e below 0.135 means an overdamped contact that separates slowly). The effective radius
  of curvature of curved contacts is computed from the shapes, so the Hertz stiffness scales with size. **Stiff
  contact** includes the contact Jacobians in the implicit integration: stable for stiff contacts at large steps,
  for direct solvers only (the iterative VI solvers ignore stiffness blocks; the model check notes it), and impacts
  lose restitution through numerical damping at coarse steps.
* **NSC contact friction is relaxed.** Non-smooth contact (NSC) solves Coulomb friction through a convexified friction
  cone (Anitescu-Tasora). At a sliding contact this relaxation produces a normal separation speed μ·|v_slip|. In
  steady sliding it only opens a gap of μ·|v_slip|·h. When sliding starts from contact, for example a ball launched
  sliding on a floor or a sliding body that lands, the body leaves the surface with v_n = μ·v₀/(1 + 3.5·μ²) for a solid
  sphere. It then hops ballistically to a height v_n²/(2g): 1, 14 and 32 mm for μ = 0.05, 0.2 and 0.6 at v₀ = 3 m/s.
  Neither the time step nor the VI solver changes this (APGD, BB and converged PSOR give the same result). It matters
  when μ·v₀ is large; use SMC contact when the sliding phase must follow Coulomb's law exactly.
* **Multiphysics Tet4 elements** had an inverted node order (negative mass and stiffness: the loads acted in
  the reverse direction); fixed.
* **Other fixes in the bundled Chrono** (read from its log): the linearized Euler damping correction above;
  `ChLinkLockPulley` keeps the belt length; the APGD solver uses the right gradient in its line search and restart
  test; loads on fixed or sleeping `ChShaft`s are no longer written at another shaft's offset (a torsional
  spring-damper to a fixed shaft).
* **CFD limitations.** The default lattice uses interpolated walls and grid refinement (see
  [CFD lattice accuracy options](#cfd-lattice-accuracy-options)); statements below marked "staircase walls" describe
  the half-way bounce-back wall that remains for 'Precise walls' off, for an object set to 'Voxel staircase', and for
  free-surface and compressible lattices. Moving voxelized bodies with the simplified coupling give a drag about 2 % low
  at 16 cells per diameter (−1.6 % in the Galilean-invariance test at Re = 40, default walls, no refinement box;
  re-placements are now mass- and momentum-conservative; before, −8 % and −19 % with re-voxelization every step; the
  detailed immersed-boundary coupling is about 3 % high). With staircase walls, spheres read low: −3.7 % / −1.9 % /
  −0.6 % of the Stokes drag with 8 / 12 / 16 cells across at τ ≈ 0.93 (the sphere test, which runs with the default
  settings, keeps a 3 % limit at 12 cells across). The single-relaxation-time half-way bounce-back walls (staircase
  walls) depend on τ (sphere with 8 cells across: +1 % at τ = 0.7, −13 % at τ = 1.5; the run log warns above τ = 1.2):
  slow viscous flows need a small lattice velocity (now down to 0.0001; FP16 storage there changes the Stokes drag by
  0.2 %); the τ dependence of interpolated walls has not been measured here. The two-relaxation-time operator would
  remove most of that τ dependence but is not more accurate near τ ≈ 0.93 for the
  examples (natural convection, fan thrust): SRT is kept (evidence in [`../lbm/PROTOCOL.md`](../lbm/PROTOCOL.md)). Moving bodies now cross
  periodic faces (placed as their periodic images), leave walls and far-field faces intact, and an adiabatic moving
  body keeps the heat of a closed box (the temperature DDFs got a moving-wall term; before, the temperature field of a
  body moving through fluid at a uniform temperature grew without bound). A grid refinement box follows one moving
  body that is alone in it (it shifts by whole cells with the body); a body in a fixed box, which an explicit
  'Refinement travel' or a second object in the box gives, moves inside a box sized by that travel, and leaving it
  switches the refinement off. Resolved-blade rotors need ≥ 100 cells across
  the diameter and ≥ 10 across the blade chord: at 30 across the diameter the torque came out 20 times the
  blade-element value, and the model check now warns before the run with the cells, memory and run time needed (use
  the actuator disk on coarse lattices, the immersed-boundary blades for thin blades with ≥ 4–8 cells across the chord).
  Any number of moving bodies may now share one of the four object markers (the helper owns the solid cells per
  object); before, a fifth body or two bodies on one rigid body could release or count each other's cells. The
  automatic reference speed of an actuator disk (0.6·n·D, a lightly loaded rotor) can be far below the slipstream of a
  high-solidity fan: the heat-sink example's 7-blade fan reaches ≈ 9 m/s at the disk, so it sets 'Reference speed'
  to 3.6 m/s (before, the 4000 rpm case exceeded the lattice velocity limit of 0.3 at the start). Thin FE parts with the
  simplified coupling are thickened by the voxel staircase (the flexible wing example: drag 3.4 N instead of 1.0 N with the
  detailed coupling). The natural-convection reference for the
  resolved heat transfer is Morgan's correlation: at Ra ≈ 3100 it differs from Churchill–Chu by 15 %.
* **Model-check rules added.** Circuits: node voltages undefined by current-source cut-sets or (in a DC
  operating point) by capacitors; circuit components in a modal or frequency study of a mechanical
  model; machines on shafts without inertia; the stability of the explicit motor ↔ shaft coupling
  (the Run Setup step against J·R_a/k² for a DC motor). Heat network: a heated group of nodes without
  a sink in a Static study, coolant streams that do not leave the volume they enter (mass balance).
  Gas: open pipe ends. Machines: the `housing` wiring. CFD: compute device and lattice memory, and the accuracy options 'Precise walls' and 'Grid refinement' when switched off. All models: unknown attribute keys (typos in hand-edited files) are reported with a suggestion.

### CFD lattice accuracy options

The fluid domain (`cfd_domain`, group Numerics) has five accuracy options. All are on by default, and turning
one off gives a model-check warning or a line in the run log, so that a less accurate run is never a silent one. Each
needs a current `omp-lbm` helper (an older one falls back to the previous behaviour and the run log says so). The
attribute help in the application has the full text; the choices:

| Option (key) | Default | What it does | When to change it |
|---|---|---|---|
| Precise walls (`precise_walls`) | on | Voxelized solids (bodies, resolved rotor blades) get their wall at its true position inside the cell: linear interpolated bounce-back of Bouzidi, Firdaouss and Lallemand (*Phys. Fluids* 13, 2001), second order, instead of the half-way voxel staircase (first order). The per-object choice 'Wall' of `cfd_body` and `cfd_rotor` can switch one object back to the staircase ('Voxel staircase'); a domain switch that is off wins over an object that asks for 'Precise (interpolated)' (the run warns). | Keep on. Staircase walls are exact in mass and are the comparison for convergence studies. Not available with free surface or the compressible lattice (they keep staircase walls, the log says so), not for immersed-boundary objects (their markers are the wall), and the wall temperature of heat transfer stays staircase. |
| Grid refinement (`refine`, with `refine_target` 40 cells, `refine_margin` 0.5 object sizes, `refine_budget` 2) | on | One box of the lattice runs at half the cell size and half the time step, coupled to the lattice around it (second order). An object gets a box when it spans fewer base cells than 'Refinement target' (a rotor: its diameter) or when its own 'Refinement' says 'Refine' ('No refinement' never; 'Domain setting' is the default; the domain switch off wins). A probe gets a box only when its own 'Refinement' says 'Refine'. | Raise the target to refine larger objects, lower the budget to bound the cost: when the merged box needs more fine cells than the budget (fine cells as a multiple of the base cells), the box of the largest object is dropped first, with a log line; 0 allows no box. |
| Free-slip faces (`bc_x`, `bc_y`, `bc_z` = 'Free-slip walls') | off (the faces default to far field) | A face of an axis becomes a symmetry plane: no flow through it and no shear, half a cell outside the last fluid layer, so a half domain can be cut by a symmetry plane and lateral faces add no wall friction. Both faces of the axis take the choice. A Re = 20 cylinder in a box 16 diameters high gives C_D 2.208 with free-slip lateral faces against 2.201 with far-field ones (0.3 % apart). A probe within half a cell of the face reads zero-gradient values. | Not with a free surface, the compressible lattice, particle sets or several devices (model-check errors naming the two attributes). An object may touch or cross the face: pose a symmetric body whole and centred on the plane (one cell inside the face of the domain box) or as its half; the force is that on the part in the domain, half the drag of the whole body. |
| Probe sampling (`probe_sampling`) | Interpolated | Flow probes (and the approach-flow samples of heat transfer correlations, actuator-disk rings, inlet back pressure and particle drag) interpolate linearly between the 4 (2D) or 8 (3D) cell centres around the point, second order in the cell size and aware of walls; a point within half a cell of a wall returns the value of the first fluid cell centre. 'Nearest cell' reads the cell that contains the point (first order). | Nearest cell only to reproduce older results. |
| Subgrid model (`subgrid`) | Automatic | Smagorinsky–Lilly eddy viscosity of the incompressible lattice. Automatic: in 3D off when the cell Reynolds number U_ref·Δx/ν (= 3·u_lat/(τ − 1/2)) is at most 10, where the flow is resolved and the model only adds numerical viscosity, on above it; in 2D on only as a stabilizer when τ − 1/2 < 0.005. Free surface, heat transfer, compressible flow and non-Newtonian fluids keep it on. The run log states the choice and the cell Reynolds number. | 'On' for under-resolved turbulent flow. 'Off' on a lattice with τ − 1/2 < 0.005 is unstable (model-check warning). |
| Smooth speed-regime transition (`regime_blend`) | on | A 2D lattice with τ − 1/2 < 0.005 switches the subgrid stabilizer on, and the run log states the speed regime (incompressible below Ma 0.30, compressible above, the reference Mach number and which object sets it) and warns within ±0.03 of the two switches (Ma 0.30 and 1.20), where a small change of the speed changes the solver. Per object, 'Sets the speed regime' can leave a fast object out of that Mach number. | Off: the solver switches abruptly at Ma 0.30 and 2D lattices near τ = 1/2 are not stabilized (model-check warning). |

**Refinement boxes.** One box per lattice: several boxes are merged into their bounding box, and the box grows to
hold any further solid it would cut. It keeps 4 cells from a closed domain face (3 from a periodic one). Objects that
stand still stand inside the box. A body that follows a moving rigid body, and a turning rotor, move and turn inside
the box with the current helper. When one such object alone asks for the box, that object may translate and its
'Refinement travel' (`refine_travel`) is −1 (automatic), the box follows it: the helper shifts it by whole cells with
the object, the box holds the sphere (2D: circle) the object can turn in about its origin plus the margin of the domain
and needs no room for the path, and the run log says "the box follows ...". The object must be the only one in the box
and within 3 cells of nothing else; the box cannot cross a periodic face or come within 4 cells of a closed one, and
where it stops following (one warning in the run log with the time and the reason) it stays where it is. Otherwise
(another object in the box, a probe or a second object that asks for a box, an older helper, or a 'Refinement travel' of
zero or more, which is the way to switch the following off) the box does not follow: it holds the sphere plus
'Refinement travel' in every direction and the margin of the domain. Travel −1 there is one characteristic length of
the body (one rotor diameter for a rotor on a moving mount) and none for an object that stands still or turns about
its shaft only. An object that comes within 3 base cells of a face of a box that does not follow switches the
refinement of the whole domain off, with one warning in the run log that names the object and the time (the result
channel 'refinement levels' falls from 1 to 0, and the run goes on on the base lattice), so give the travel generously;
a larger box costs fine cells. The run log says why no box was sent when something asked for
one: the lattice has no refinement (older helper), a free surface, the compressible lattice, heat transfer on the
lattice, transported species, reactions or a passive temperature, a non-Newtonian fluid, magnetohydrodynamic forcing,
gas jet inlets, immersed boundaries, porous or fan zones, particles, droplets or clouds, actuator disks, frozen flow,
a bulk viscosity other than BGK, flexible structures, or several devices. With a helper older than the one that holds
objects on a level, a lattice with a startup ramp or a hydrostatic start, or a moving or turning solid, is refined
around probes only or not at all.

**Measured effect** (the headers of `omp/tests/cfd/` have the setups):

* Cylinder at Re = 100 in the tunnel of the example `cfd_cylinder_2d` (1/16 blockage): with 16 cells per diameter and the
  default box (32 × 33 base cells, 1.03 times the cells of the plain lattice) St = 0.1698 and mean C_d = 1.408, against
  0.1700 and 1.408 for 32 cells per diameter everywhere; without the box 0.1689 and 1.418. With staircase walls the
  error against the grid-converged values is St −1.6 / −1.0 / −0.6 % and C_d +3.5 / +2.7 / +1.5 % at 16 / 24 / 32
  cells per diameter (first order), about four times the interpolated wall's +0.9 % in C_d at 16.
* Schäfer–Turek benchmark 2D-1 (Re = 20): 20 cells per diameter, C_D +0.6 % from the benchmark value with the box and
  +1.1 % without (40 cells per diameter everywhere: +0.5 %).
* Plane Poiseuille flow, velocity read at a probe: interpolated sampling errs by 2.5 × 10⁻³ and 6.4 × 10⁻⁴ of the
  centre velocity with 16 and 32 rows (second order); the nearest cell by 2.9 × 10⁻² and 1.5 × 10⁻² (first order).
* Subgrid model on a resolved 3D flow (cell Reynolds number about 6): the model would shift St by −0.4 % and the drag by
  +0.5 % of the Re = 100 cylinder at 16 cells per diameter; Automatic leaves it off.
* Spring-mounted cylinder (Re = 100, m* = 10, U* = 6): amplitude A/D 0.395 with the default box, f/f_n 0.997; the
  grid-converged amplitude of the model is 0.412 (interpolated walls; staircase walls give 0.44 to 0.45 without a trend
  over the resolution).

## Notes on solvers

* Direct solvers (SparseQR / SparseLU) treat clutch, brake and freewheel friction limits as
  rigid (no slip). Use ChSolverBB / APGD / PSOR (rigid and shaft systems; torsion springs are
  then explicit) for slipping clutches; the model check warns about this.
* Run Setup also offers ChSolverPardisoMKL (Apple Accelerate on Apple Silicon) / ChSolverMumps,
  the **contact method** — SMC (smooth penalty; stiff contact (contact Jacobians, direct solvers) and Hertz / Hooke / Flores / plain
  Coulomb force models) or NSC (non-smooth complementarity, as in demo_MBS_bricks / friction /
  conveyor / feeder / collisionNSC and demo_FEA_contacts_NSC; needs ChSolverBB / APGD / PSOR, or
  ADMM with FEA) — and the collision envelope / margin.
* Wheeled Chrono::Vehicle models contain redundant constraints: use SparseQR (enforced by the model
  check). Tracked vehicles use the Barzilai-Borwein solver with the linearized Euler rule at dt ≤ 0.5 ms
  (a direct solver treats the lock clutches of the differential steering as rigid, so the vehicle cannot steer).
* The default SparseQR choice factorizes the equilibrated system with Pardiso MKL / Apple Accelerate
  LDLᵀ or LU / Eigen SparseLU, leaves redundant constraint rows out, and uses the rank-revealing sparse QR
  only for free motions in a static analysis or contradicting redundant constraints, which keeps it robust
  and makes large FE models fast; see *Default direct solver* in the numerical notes.
* Chrono 11 requires a one-time `ChSystem::Initialize()` before modal or static analysis so
  that FEA elements record their reference configuration. The bridge exposes the protected
  method through a small `ChSystemSMC` subclass.
* The undamped modal solve repeats the steps of `ChModalSolverUndamped::Solve(assembly)` without
  merging repeated frequencies; systems with fewer than 40 DOF use a dense QZ solve.

## AI assistant and MCP

OpenMultiPhysics can be driven by a language model in two ways. Both use the same tool layer
(`src/mcp/`), which is generic over the component library, so new components are available to the
assistant without any change.

* **Built-in assistant**: the **🤖 Assistant** button in the toolbar opens a chat window (resizable;
  collapsed tool steps, **■ Stop**, **🗑 Clear**). On its **Settings** tab choose the provider:
  **Anthropic** (Messages API; default model `claude-sonnet-5-5`, also `claude-opus-5-5` and
  `claude-haiku-5-5`, `claude-fable-5-2`) or an **OpenAI-compatible** endpoint (OpenAI, **Ollama** `http://localhost:11434/v1`,
  **LM Studio** `http://localhost:1234/v1`, OpenRouter, vLLM, ...; the model must support tool calls), the
  model name, base URL and API key. With the key field empty the environment variables
  `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` (or `OMP_LLM_API_KEY`) are used; local servers need no key.
  The third provider, **Signed-in agent (ACP)**, needs no key at all: the app is an
  [Agent Client Protocol](https://agentclientprotocol.com) client and starts a coding agent
  (**Claude Code**, **Codex**, **Antigravity**, or any ACP agent via a custom command) that uses
  the account you are already signed in with (sign in once in a terminal: `claude` / `codex login` /
  `agy` or `agy acp --login`). The agent gets `omp-mcp` as its MCP server, so it edits the open model through the
  same tools (the MCP endpoint must be on; the chat offers to turn it on) and its tool calls show in
  the chat. One agent process serves a conversation (**🗑 Clear** ends it). The app answers the agent's
  permission requests itself: OpenMultiPhysics tools are allowed, anything else (shell, files) is
  refused. Defaults: `npx -y @zed-industries/claude-agent-acp`, `npx -y @zed-industries/codex-acp`,
  `agy acp` (editable; Node.js is needed for `npx`). "Use the signed-in account"
  hides the agent's API-key environment variables so its login, not a key, pays for the requests.
  Settings (and a stored key, readable by your user only) live in the user config folder
  (`~/Library/Application Support/OpenMultiPhysics/assistant.json` on macOS,
  `~/.config/openmultiphysics/` on Linux, `%APPDATA%\OpenMultiPhysics\` on Windows; `OMP_CONFIG_DIR`
  moves it), never in model files.
  **Model settings.** The top of the **Chat** tab picks the model and its **thinking** level (the effort
  levels the Anthropic model accepts; `low` / `medium` / `high` as `reasoning_effort` for an
  OpenAI-compatible endpoint; "default" sends none). Under **Model settings** are the reply token limit
  (thinking included), the most tool round trips per message and, for OpenAI-compatible endpoints, the
  temperature. With a signed-in agent, **Load models** starts it and lists the model and thinking options
  it offers over ACP; they are changed in the running conversation. The button is colored while the list is
  missing or left from an earlier run. Claude Code starts with a Sonnet model (when it lists one) and medium
  thinking. If Claude Code offers no thinking
  level, a thinking budget (`MAX_THINKING_TOKENS`) can be picked instead, which restarts the agent.
  The assistant runs its tool loop on a background thread; every edit
  is applied on the UI thread as an ordinary model change, so it shows on the map at once and **Undo
  (⌘/Ctrl+Z) reverts it**. A study run by the assistant also opens in the Results view.
  **Attachments.** Paste a screenshot (Ctrl/Cmd+V), drop files on the chat window or use the **Attach**
  button; images show as thumbnails and other files as chips with name and size, each with a remove button.
  At most 5 attachments per message, 10 MB per file and 20 MB in total; images are scaled to at most 1568 px. With an API
  key, images go to Anthropic as image blocks and to OpenAI-compatible endpoints as `image_url` data URIs,
  PDFs go to Anthropic as documents (and as file parts to api.openai.com), and text, code and data files
  are sent inline (cut at 200 kB); other binary files are only mentioned by name, type and size. A signed-in
  agent (ACP) gets inline image blocks or embedded resources when it advertises `image` / `embeddedContext`;
  otherwise the file is saved under `<config folder>/acp/attachments/` and the agent receives a link to it
  (the app lets the agent read files in that folder only). An OMP model file (`.json` or `.ompr`) is not
  sent as text: it is saved the same way and the assistant is told its path so it can load it with
  `open_model`; a later plain `save_model` then writes to that saved copy, not to your original file.
  Copying a file in Finder or Explorer and pasting it is not supported: drop it or use Attach.
  **Layout.** The system prompt of the assistant and the instructions of `omp-mcp` carry the same
  model-map layout rules (components sized by importance, flow from left to right, one physics domain per
  lane, grid alignment, few crossings and overlaps, `arrange_layout` as the last step), so signed-in agents
  follow them too.
* **MCP server `omp-mcp`**: a [Model Context Protocol](https://modelcontextprotocol.io) server over
  stdio (JSON-RPC 2.0; protocol revisions 2025-11-25, 2025-06-18, 2025-03-26, 2024-11-05; `initialize`,
  `tools/list`, `tools/call`, `ping`; `notifications/cancelled` stops a running study). It is built with
  the other binaries (`cargo build --release -p omp --bins`; it is the `mcp` subcommand of `omp-cli`) and shipped next to `omp` in the packages.

### Connecting an MCP client

Replace `/path/to/omp-mcp` by the real path (the **ⓘ Info** tab of the assistant window shows the
configuration for your installation with copy buttons; `omp-mcp --print-config` prints it too).

```bash
# Claude Code
claude mcp add --scope user openmultiphysics -- /path/to/omp-mcp

# Antigravity CLI (agy)
agy mcp add openmultiphysics /path/to/omp-mcp
```

```jsonc
// Claude Desktop: claude_desktop_config.json (Settings > Developer > Edit Config; restart afterwards)
//   macOS: ~/Library/Application Support/Claude/   Windows: %APPDATA%\Claude\
// Antigravity (App, IDE, CLI): ~/.gemini/config/mcp_config.json (or .agents/mcp_config.json)
// Cursor: ~/.cursor/mcp.json (all projects) or .cursor/mcp.json (one project)
{
  "mcpServers": {
    "openmultiphysics": { "command": "/path/to/omp-mcp", "args": [] }
  }
}
```

Any other MCP client: transport stdio, command `/path/to/omp-mcp`, no arguments.

**Working on the open model.** The running app hosts a localhost-only endpoint (default port 27879, the
next free one when taken; switch it off or change the port in the assistant's Settings tab). It writes
its port and a fresh random token, readable by your user only, to `<config folder>/control/`. `omp-mcp`
looks for the app on every tool call, so the start order does not matter: with the app running, the
client's edits happen in the open window (visible live, undoable); without it they work on an in-memory
model (`open_model` / `save_model` move it to and from `.json` / `.ompr` files) and the tool results
begin with a note saying so. Options: `--headless` (never connect), `--connect PORT`; environment
`OMP_MCP_PORT`, `OMP_MCP_TOKEN`, `OMP_CONFIG_DIR`. With several app windows running, the one started last
is found; use `--connect`.

### Tools

The tool layer exposes **168 MCP tools** covering core model authoring, subassemblies, 3D rendering
and export, DAQ import and calibration, optimization/surrogates/UQ, PINO neural operators (`train_pino`, `predict_pino`), inverse boundary/initial condition estimation (`define_inverse`, `run_inverse`, `apply_inverse`) (see
[`../omp-core/src/opt/README_optimization.md`](../omp-core/src/opt/README_optimization.md)), PCB layout/SI/PI, topology
optimization, and evidence-pack attestation (`attest_model`). Key tool groups:

| Tool | What it does |
|---|---|
| `list_components`, `describe_component` | search the component library (by dimension, category, physics, words); interfaces (domain, owner / connector), what a bridging kind couples, the result channels it produces, and attributes (type, unit, choices, default, full help) of a kind |
| `model_summary`, `get_component`, `validate_model` | compact model overview (study, cases, components with non-default attributes, connections); one component in full; model-check issues |
| `add_component`, `remove_component`, `rename_component` | place a component (with attributes and an optional connection in the same call), delete, rename |
| `set_params`, `set_param` | set attributes: numbers, vectors, booleans, choices (case-insensitive), `"[param]"` case-parameter references, functions (`"sine(1, 5)"`, `{"type":"step",...}`, tables); values (and numbers with a unit, such as `"20 mm"`) are checked against the library before anything changes |
| `connect`, `disconnect` | wire interfaces (chosen automatically when unambiguous; domains and model rules checked; a refusal names the rule, or the components that bridge two domains) |
| `set_study`, `set_model_info` | study kind, time range, integrator, solver, gravity, modal and frequency-sweep settings, contact settings |
| `set_case_param`, `remove_case_param`, `add_case`, `update_case`, `remove_case` | parametric cases |
| `arrange_layout` | tidy the model map; the result lists what remains: overlapping boxes, connection lines through boxes, line crossings and label collisions |
| `run_study`, `get_results` | run the active cases (cancellable); compact results: channel final / min / max (taken in turns from every component), modes, spectrum peaks, metrics, the model-check warnings, errors and log tail; time series on request; `get_results` pages a long reply with `offset` / `limit` |
| `job_status`, `job_result`, `job_cancel` | background jobs: any operation that runs a study or simulation and can be stopped (`run_study`, `run_doe`, `run_optimization`, `run_monte_carlo`, `run_reliability`, `run_mop`, `train_surrogate`, `promote_and_verify`, `calibrate_model`, `synthesize_from_spec`, `run_topopt_workflow`, and the other run tools; a call to any other operation with `background: true` names the list) called with `background: true` returns a job id at once; `job_status` lists the jobs or reports one (state, progress, exit code), `job_result` returns the same text the direct call gives (optionally waiting `wait_s`, in pages; a run that stopped at its own time limit answers with its partial report as an error), `job_cancel` stops a running job or removes a queued one; one job runs at a time (`OMP_MCP_MAX_JOBS`, 1 to 4), four more wait in a queue. While a job is queued or running the model of its session is busy: calls that edit, replace or run the model are refused with the job's id, while read-only calls, the job tools and further `background: true` calls still work. In the app, edits made by hand in the window while a job runs are not detected. Jobs belong to the server process that started them and are stopped (with a few seconds' grace) when the MCP client disconnects. Checkpoints: `run_study`, `run_doe` and `run_optimization` take the optional arguments `checkpoint_every_s` (at least 5 s; off when absent; 60 s when only `checkpoint_path` is given) and `checkpoint_path` (a `.ompr` file; default a file of `<temp>/omp-checkpoints/`, removed when the run finishes or its job is dropped and swept after 7 days; a file you name is never removed). While the run goes on, the job layer rewrites that file atomically from the live stream of the run (model, channels and samples so far, metrics and log, no frames; the finished candidates of a DOE / optimization), doubles the interval when a write costs more than 5 % of it, and writes a last one when the run is cancelled, stopped by `timeout_s`, or its session is closed. `job_status` and `job_result` name the file and the time reached; opening it (`open_model`, `omp-cli show`) says it is partial (time done of time end, why it was written). `run_reliability`, `run_mop` and `run_monte_carlo` accept the arguments but write no file (the engines report progress only), as do study kinds that are not time series. `run_study` with `resume_from` (a checkpoint file or the id of a job that wrote one) continues a transient run: the model must be the one the checkpoint was taken from and hold only thermal masses and circuit parts (resistors, capacitors, inductors, batteries, sources), and the study must use the fixed step (stepping_mode fixed) with the same dt; the clock starts at the time of the checkpoint, so time-dependent inputs see the true time, and the result is the checkpoint's series followed by the continued samples (cumulative channels continue from their value at the checkpoint). A model with rigid bodies, finite elements, CFD, chemistry, refrigerant or other components whose state is not stored is refused with their names: run it again from t = 0 |
| `environment` (by name or through `omp_call`; not on the tool list) | what this machine and build can do, before a CFD, chemistry or rendering run is planned: platform, compute devices, Cantera, render back ends and denoiser, helpers, versions, and what is missing with what that disables; read-only, also while a background job runs; arguments `section` (`host`, `gpu`, `chemistry`, `render`, `helpers`, `versions`, `missing`), `json` (the `omp-capabilities-v1` report of `omp-cli info --json`; the whole report only when it fits the reply limit, otherwise per section), `probe_helpers` (starts the CFD helper once to list its devices, as `info --probe-helpers`; by default no process is started) |
| `open_session`, `list_sessions`, `close_session` | named model sessions of the server: `open_session` starts an empty model, an example, a model file or (`fork_default`) a copy of the default model (the open model of the app when connected); the returned id is passed as the reserved argument `session` to any other tool, which then works on the model, results, optimization results, PCB board and reduced-order models of that session. Calls without `session` work on the default model as before; sessions are in-memory models of the server process, never the document of the app, and there is no merge back (`save_model` from the session, then `open_model` on the default). Limits: 8 sessions (`OMP_MCP_MAX_SESSIONS`, at most 32), 2 GB (`OMP_MCP_SESSION_MB`), idle sessions without a job are closed after 2 h (`OMP_MCP_SESSION_TTL_S`). `list_sessions` shows sizes, idle time and active jobs; `close_session` cancels the queued and running jobs of the session (waiting up to 5 s for them to stop), lists them in its reply, and then closes the session; a job that has not stopped by then ends on its own and its record stays readable with `job_status` / `job_result`. A background job belongs to its session: a job in one session does not block edits in another. `session` and `background` are not in the tool schemas, to save context (`omp-cli mcp --schema-envelope` lists them); with more than one session open, replies of `model_summary` and of edits start with a `session:` line, so that a forgotten argument is visible |
| `list_examples`, `load_example`, `new_model`, `open_model`, `save_model` | example models and model files |
| `render_view`, `render_animation` | figures of the model or of its stored results: one image, or numbered frames along a fixed, orbit or follow camera with an optional GIF / MP4; presets, environment, volume and color mode as in [3D rendering](#3d-rendering) |
| `export_results` | CSV, VTU, VTKHDF, Touchstone, SPICE, glTF binary (`glb`), offline WebGL2 viewer (`html3d`) and animated OpenUSD (`usda`) files |
| `list_subassemblies`, `create_subassembly`, `add_subassembly_instance`, `enter_subassembly`, `exit_subassembly`, `expose_port`, `expose_param`, `unexpose`, `explode_subassembly`, `save_subassembly`, `load_subassembly`, `delete_subassembly` | subassemblies: group components into a block with ports and exposed parameters, add instances, open a level, ungroup, save to / load from the user library |
| `define_optimization`, `define_monte_carlo` | configure or update `OptSetup` (`vars`, `objectives`, `constraints`, `settings`, optional auto-creation of missing `CaseParam`s) or `McSetup` (`vars` with 8 marginal distribution families, `correlations`, `outputs` with optional `lsl`/`usl`, `constraints`, `settings`); validates `MeasurementExpr`s and correlation matrices |
| `run_doe`, `run_optimization`, `run_monte_carlo` | run DOE (`maximin_lhs`, `sobol`, `halton`, `ccd`), parametric optimization (`auto`, `bayesian_opt`, `cma_es`, `nsga2`, `bobyqa`, `nelder_mead`, `lbfgsb`, `multi_fidelity`), or Monte Carlo UQ (`plain`, `lhs`, `sobol`) with compact JSON summaries (`best_candidate`, `pareto_front`, `pf`, `reliability_beta`, `top_sensitivities`) |
| `train_surrogate`, `screen_surrogate` | fit `gp_matern52`, `pce`, `rbf`, or `mlp_pinn` surrogates on verified candidates (reporting LOO $Q^2$ and NRMSE); read-only `screen_surrogate` screens up to 50,000 QMC samples + L-BFGS-B/NSGA-II polish and returns candidates with `verified: false` and `pred_std` |
| `get_design_space_summary`, `promote_and_verify`, `apply_design` | paginate/filter candidates, Pareto front, surrogate diagnostics, MC summary, and the Engineering Design Log; verify candidate IDs or surrogate parameter vectors against the true physics solver (`eval_mode`: `full` or `kpi_only`, setting `verified: true`); write a verified design into `project.cases` (`update_case` or `add_case`, converting `DesignVar` units) |
| `import_pcb`, `review_pcb`, `evaluate_pcb`, `pcb_kpis`, `explain_kpi`, `optimize_pcb`, `export_pcb_changes`, `pcb_to_thermal_model` | PCB layout and SI/PI/thermal workflow: import KiCad 7–9 (`.kicad_pcb`), open XML IPC-2581 (`.xml`/`.cvg`), or built-in `sample_mixed_signal` boards; run L0–L3 severity-ranked physics reviews with incremental geometry-hash caching; inspect KPI equations and open references; optimize decaps (`decap`), trace fabrication yield (`trace_yield`), or key-part placement (`placement`); export targeted KiCad moves, rotations, and value changes (never full re-routing); and bridge the board into lumped thermal-network components (`th_mass`, `th_heat_source`, `th_conduction`, `th_convection`). Also available one-shot from the CLI via `omp-cli pcb [<board>] [--fidelity L0..L3] [--board-type T] [--nets a,b] [--json] [--out <file>]` and interactively in the desktop GUI **PCB Review** sheet (ribbon / `Cmd+K`). |

**Design-space tool guardrails (`omp/src/mcp/opt.rs`):**
* Always call `validate_model` before running DOE, optimization, or Monte Carlo studies.
* Never treat `verified: false` predictions from `screen_surrogate` as ground-truth physics results; always call `promote_and_verify` before `apply_design` (`apply_design` refuses unverified candidates unless `allow_unverified: true` is explicitly passed).
* Hard execution and payload caps protect interactive sessions: `run_doe` $\le 500$ samples; `run_optimization` default cap $1000$ evals (hard cap $2000$); `run_monte_carlo` $\le 2000$ direct or $\le 50{,}000$ surrogate samples ($\le 500$ training samples); `screen_surrogate` $\le 50{,}000$ QMC samples (`top_k <= 50`); `promote_and_verify` $\le 25$ candidates per call; wall time $\le 300\text{ s}$; tool JSON responses are compacted to $\le 13{,}000$ bytes.

Results are kept short on purpose (constant channels are counted, not listed; long output is clipped).
Geometry assets and meshes are edited in the app's Geometry Editor.

### Example prompts

* "Load the slider-crank example, run it, and tell me the piston's maximum velocity."
* "Build a 2 kg mass on a 5000 N/m spring and a 20 N·s/m damper, released from 0.1 m. Run 2 s and report the oscillation frequency."
* "Make the damping a case parameter with 10, 20 and 40 N·s/m as three cases, run them and compare the peak displacement."
* "Find the first five natural frequencies of a 1 m steel cantilever beam, 20 mm square (modal study)."
* "Check my model for errors and fix them."
* "Drive a 2 kg·m² flywheel with a 48 V PMSM drive, run 2 s and give the peak winding temperature." (circuit, shaft and heat bridges)
* "Build a household refrigerator loop with R-134a and report the COP."
* "Load the CFD cylinder example and tell me the shedding frequency." (needs a compute device)

## Validation (`cargo test --release -p omp`)

| Check | Chrono result | Reference |
|---|---|---|
| 3-DOF torsional system | 12.8648 / 31.9231 / 50.0940 Hz | eigenvalues of J⁻¹K, matches to 1e-6 |
| Cantilever Euler beam, weak/strong axis | 0.0709 / 0.4252 Hz | Euler-Bernoulli 0.0709 / 0.4254 Hz |
| Craig-Bampton reduced beam (6 modes) | 0.1615 / 0.3230 Hz | Euler-Bernoulli 0.1615 / 0.3230 Hz |
| Clamped Reissner plate | 9.46 Hz | Kirchhoff cantilever plate ≈ 9.2 Hz |
| Hexahedral bar (2×2 cross-section) | degenerate pair kept, 22–27 Hz | beam theory 22.8 Hz (coarse mesh is stiffer) |
| Tetrahedral cantilever (static) | within 50–105 % | δ = FL³/3EI |
| Planetary, ring braked | ω_c = ω_s / 3.5 | Willis formula |
| Slider-crank | stroke 0.4 m, ω = 2π | kinematics; auto joint location at the overlap (0.2, 0, 0) |
| Spring-mass cases | period within 5 % | 2π√(m/k) |
| Thermo-elastic bar | within 25 % | α·ΔT_mean·L |
| Meshers | positive volumes, area/volume within 3 %, graded sizes | exact geometry |
| Model rules | invalid connections refused, demos valid, legacy files migrate | — |
| Free fall, compound pendulum, damped oscillator | z(t), period, log decrement | closed form (≤ 0.5 %) |
| Sliding / rolling on a slope (SMC contact) | acceleration | g(sin θ − μ cos θ), 5/7 g sin θ (≤ 3 %) |
| Cantilever, tip load, every beam / shell / solid element | tip deflection | PL³/3EI (+ shear) |
| Large-deflection cantilever (ANCF 3333 / 3243, Euler, IGA) | δ/L, Δ/L at PL²/EI = 2 | exact elastica (shooting) |
| Pinned-pinned Euler beam | first two bending frequencies | (n²π/2L²)√(EI/ρA) (≤ 1 %) |
| Frequency domain: SDOF, cantilever | amplitude, phase, static limit, first peak | exact receptance (≤ 0.1 %), PL³/3EI, f₁ |
| Oscillating rigid sphere (WBM radiation) | SPL on and off axis | exact dipole ρcU·|h₁(kr)|/|h₁′(ka)| (≤ 1 dB) |
| Stiff free FE box vs rigid box (radiation) | SPL | same (≤ 1.5 dB) |
| Chrono benchmark mirrors | pendulum chain, mixer NSC, ANCF / sparse solvers, FEA contact, multicore settling, HMMWV DLC (M113 acceleration: ignored, known issue — the M113 does not propel itself) | constraints / energy, solvers agree, settled bed, path tracking |
| RC / RLC step response (circuit engine) | v_C(t), overshoot, ringing frequency | closed form (≤ 0.5 %) |
| RLC filter AC sweep, impedance probe | amplitude, phase, resonance, \|Z\| | analytic transfer function (≤ 1e-6) |
| Buck / boost converters, inverter with R-L load, rectifier | V_out, ripple, fundamental current, drops | D·V_in, ΔI_L = (V_in − V_out)·D/(L f), m·V_dc/2 / \|Z\| (a few %) |
| DC motor, PMSM FOC, induction V/Hz (+ Chrono shafts) | steady speed, hold torque, slip | k·V/R, m·g·L/2 / gear, synchronous speed minus slip |
| Lumped heat network: source → C → R → fixed T | T(τ), steady state, heat flows; static study | T_a + P·R·(1 − e^(−t/RC)), T_a + P·R (≤ 1 %) |
| Convection + radiation to open ends; two masses coupled by G | energy balance; common temperature | P = hA(T − T_f) + εσA(T⁴ − T_env⁴) (1e-6), mass-weighted mean |
| Circuit losses into a heat interface | resistor temperature, heat flow | 10 V on 10 Ω through 1 K/W → 310 K, 10 W |
| Resistor self-heating (with and without R(T)) | T(t), steady state | C·dT/dt = P − (T − T_amb)/R_th (≤ 0.05 K); ΔT·(1 + α·ΔT) = V²·R_th/R₀ |
| Resistor heating an FE plate (lumped ↔ FE coupling) | pad heat flow, plate and face temperatures | pad carries the resistor losses (≤ 5 %), resistor > pad > top face |
| Scientific-notation input, time-step limits | parsed values, rejected inputs | `1e-6`, `2.5×10^3`; step ≥ 1e-8 s, never negative |
| Meshing a plate with a hole too coarsely | surface nodes on the surface | jagged boundary removed / reported |
| Sod shock tube (gas pipes joined, HLLC / MUSCL, 2 × 200 cells) | plateau pressure, contact velocity | exact Riemann solution 30 313 Pa, 293 m/s (≤ 0.1 %) |
| Closed–closed pipe (organ pipe), acoustic burst | ringing period 5.815 ms | 2L/c = 5.815 ms |
| Helmholtz resonator (2 L cavity, 0.2 m × 20 mm neck, open end) | ringing at 48.6 Hz | c/(2π)·√(A/(V·L)) = 48.9 Hz (47.2 Hz with end corrections) |
| Tank blowdown through a choked orifice | mass flow, tank temperature | C_d·A·p₀·√(γ/RT₀)·(2/(γ+1))^((γ+1)/(2(γ−1))) (≤ 0.1 %), isentropic T |
| Expansion chamber muffler (frequency domain, m = 9) | transmission loss | 10·log10(1 + ¼(m − 1/m)²·sin²kL) (≤ 0.3 dB with viscothermal losses) |
| Motored cylinder (adiabatic, valves closed, CR 10) | peak / initial pressure 24.2, net IMEP ≈ 0 | CR^γ = 24.6, no net work |
| SI engine: 3D slider-crank piston body vs crank-shaft (0D) cylinder | peak pressure, IMEP | same (≤ 1 %) |
| H2–air constant-volume ignition (Cantera gri30, 1100 K, 10 bar) | ignition ≈ 0.84 ms, 3135 K | Cantera kinetics; UV equilibrium temperature |
| Converging / con-di nozzle, 5 → 1 bar | choked mass flow, exit Mach, thrust | isentropic nozzle theory (≤ 0.1 %) |
| Rotating detonation engine (H2–air annulus, calibrated one-step) | steady single wave, 1800 m/s, 55–60 bar | 0.86 × Chapman–Jouguet speed (2084 m/s) |
| Joint limits (direct and VI solvers); chain of pendulum links under VI solvers | end stop carries the weight; joint reactions | direct-solver result |
| Springs in static / modal studies; modal studies of larger models | sag m·g/k and √(k/m)/2π; requested number of modes | closed form; chain of shafts and torsion springs |
| Exothermic reaction on a thermal mass (Semenov) | runaway above, bounded below the critical cooling conductance | G_c = e·Q·k(T₀)·T_a/T₀² |
| CFD: cylinder at Re = 100, spring-mounted cylinder, natural convection, actuator-disk rotor (skipped without `omp-lbm` and a compute device) | Strouhal number and C_d, added-mass frequency, Nusselt number, induced velocity | St = 0.1700 and C_d = 1.405 (grid-converged, 1/16 blockage), f_n·√(m/(m + m_a)), Churchill–Chu, momentum theory v_i = √(T/2ρA) |
| Tool layer (assistant / MCP) and model-check messages | channel and coupling descriptions, error texts, warnings in run results | `mcp_tools`, `model_check_*`, `demo_registry_*` tests |

### Test index (`omp/tests/<module>/`, grouped by physics module)

Every integration test, grouped by domain, with the numeric tolerance(s) its assertions use (the main ones where a test has several; "structural" tests assert that something exists or has a given text, not a number). CFD tests are skipped without `omp-lbm` and a compute device. This index does not report results: rows marked *not yet verified by a run* have not been confirmed by a test run yet.

Some tests keep the correct analytic assertion for a behaviour that scratch runs showed to disagree with theory. They
are expected to fail until the cause is fixed or the convention is settled, and are marked **expected to fail** in the
rows below:

| Test | Observed in scratch runs | Suspected cause |
|---|---|---|
| `gearbox_housing_reaction_angled`, `gearbox_angled_corotation_is_torque_free` | bevel gearbox: housing reaction (−2.5, +5, 0) instead of (+2.5, −5, 0); a freely co-rotating housing loses 6 % of its energy | body Jacobian sign in `ChShaftsGearboxAngled::LoadConstraintJacobians` / `GetTorqueReactionOnBody` (Chrono) |
| `shaft_body_rotation_reaction_on_shaft_sign`, `shaft_body_trans_reaction_on_shaft_sign` | "reaction torque / force on shaft" has the opposite sign of the load on the shaft (+4 N·m, +20 N instead of −4, −20) | `ChShaftBodyRotation` / `ChShaftBodyTranslation` store `torque_react = −λ`, the gear classes `+λ` |
| `motor_driveline_inertia`, `motor_driveline_lin_inertia` | rotor and stator accelerate as if each had 1 kg·m² (1 kg) more inertia | the bridge leaves the inertia of the motor's inner shafts at Chrono's default of 1 |
| `lock_joint_rotational_dofs` (orthogonal cases) | the `orthogonal` mate blocks an arbitrary rotation instead of the spin about the common normal | the generic mate `Initialize` leaves `m_reldir1` / `m_reldir2` at zero, and `ChLinkMateOrthogonal::Update` rebuilds its frames from them |
| `ancf_beam_support_reaction_carries_the_full_weight` | ANCF support reaction is m·g·(1 − 1/(2·nodes)) (5 % low with 10 elements); Euler, IGA and Timoshenko give m·g | the weight of the fixed node is not in the reported reaction |
| `compressor_temperature_ratio_follows_reported_pressure_ratio_and_efficiency` | plenum T2/T1 = 1.236 where the reported PR = 1.655 and η = 0.746 give 1.207 | shaft power is sized from the full isentropic rise, the plenum receives it minus the duct dynamic head ¼ρv\|v\|, and the reported η is not recomputed |

Other observations from writing these tests, not asserted: `beam_stress` under-reports the peak stress at a clamped
root under a tip load (−20 % / −10 % at h = 0.1 / 0.05 m on an IGA beam; the section moment channel is correct);
`beam_sleeve` gives a mesh-dependent reaction in nonlinear Static studies (transient runs are exact); an IGA beam
solved by a linear Static study reports wrong section forces without a warning; with a free guide body,
`motor_driveline_lin` shaft speeds drift from the body speeds by 0.6 m/s; a static refrigerant loop with a suction
accumulator plus an orifice or TXV keeps only the last of the low-side residuals set in `refrig/cycle.rs::eval`.

**Rigid bodies, joints, springs, contact**

| Test file | What | Reference | Tolerance |
|---|---|---|---|
| `free_fall_kinematics` | free fall and projectile motion | z(t) = z0 − g·t²/2 | 2e-3 m (z); 1e-6 m (x) |
| `compound_pendulum_period` | rod pendulum small-amplitude period (Chrono btest_CH_pendulums) | T = 2π·√(I_O/(m·g·d)) | 0.5 % |
| `pendulum_chain` | chain of five hinged links, HHT (btest_CH_pendulums) | joints stay connected, energy conserved | energy drift < 3 % |
| `damped_oscillator` | mass on a spring-damper | ω_d = ω_n·√(1 − ζ²), log decrement 2πζ/√(1 − ζ²) | 0.5 % (period), 3 % (decrement) |
| `spring_mass_cases_have_expected_periods` | spring–mass example, three cases | 2π√(m/k) | 5 % |
| `spring_energy_conservation` | undamped mass on a spring under gravity: energy monitor | kinetic + gravitational + elastic ½·k·(l − l0)² constant | energy drift < 0.5 %; peak elastic energy 1 % |
| `slider_crank_kinematics` | slider-crank example | stroke and crank speed (kinematics) | 1e-6 rad/s; stroke ±5 mm |
| `fourbar_grashof_limits` | Grashof crank-rocker limit positions | cos ψ = (|O–J2|² − g² − r²)/(2·g·r) | rocker range ±0.3°; crank speed 1e-3 |
| `belt_pulley_ratio` | belt pulley of the gear-train example | ω_C = (r_B/r_C)·ω_B | 1e-3 |
| `gear_pair_kinematics` | gear pair on hinged bodies | ω_B = −(r_A/r_B)·ω_A, energy conserved | 0.5 % |
| `rack_pinion_kinematics` | rack and pinion driven by a speed motor | v = ω·R | 0.5 % (speed); 1 % (travel) |
| `screw_joint_lead` | screw joint under gravity | Δz = pitch·Δθ/2π | 1e-3 |
| `cardan_joint_speed` | universal joint at β = 30° | ω2 = ω1·cos β/(1 − sin²β·sin²θ1) | 0.5 % |
| `heavy_top_precession` | heavy symmetric top on a ball joint | Ω = m·g·l/(I3·ω3) | 1 % (rate); nutation < 1 % of l |
| `torque_free_precession` | torque-free symmetric body | energy conserved, precession |H|/I1 | energy drift < 0.5 %; rate 1 % |
| `joint_limits` | joint end stops, direct and VI solvers | rests on the stop, stop carries the weight | 1e-3 (rest position); 1 % (reaction) |
| `joint_auto_location` | automatic joint location | location at the overlap of the parts | 1e-9 m |
| `linear_motor_axis` | linear motors along their set axis | x(t) = f(t); F·t²/(2m) | 1e-3 (position motor); 1 % (force motor) |
| `prescribed_motion_world_axes` | Prescribed Motion in world axes, rotated body | reaction amplitude m·A·ω² | 1e-6 m; 1 % (reaction) |
| `support_reaction_sign` | support reactions on bodies and FE parts | Fz = +m·g (force on the part) | 1e-3 |
| `support_reaction_sign_roller` | roller (partial support) on the translational nodes of an FE part: Warren truss (`truss`), pin at one end, roller at the other, 10 kN at mid-span | both supports exert Fz = +F/2 = 5 kN on the truss (force on the part); Σ Fz = F | 1e-3 of the load |
| `mesh_body_local_force` | mesh body with COM offset, body-fixed force | a_COM = F/m, α = J⁻¹·((p_ref − p_COM) × F) | 1e-3 of the acceleration magnitude |
| `brake_stopping_time` | shaft brake and 3D joint brake | constant deceleration T/J | 1 % (shaft brake), 2 % (joint brake) |
| `freewheel_one_way` | freewheel driven by an oscillating input | output never turns backward | no backward speed beyond 1e-3 of the peak; torque < 1e-2 N·m while overrunning |
| `planetary_reduction` | planetary gear set, ring braked | ω_c = ω_s/3.5 (Willis) | 1e-3 of ω_s |
| `geared_two_inertia_modes` | torsional modes through a gear | eigenvalues of K, M with J2' = J2 + n²·J3 | 0.5 % |
| `torsional_modes_match_eigenvalues` | 3-DOF torsional system modes | eigenvalues of J⁻¹K (1e-6) | 1e-6 |
| `torsion_spring_phase_vi` | torsion spring with a rest phase, VI solvers | J·φ'' + c·φ' + k·(φ − φ0) = 0 | 1e-3 (rest angle) |
| `torsional_damper_decay` | shaft against a torsional damper, direct and VI solvers | ω(t) = ω0·exp(−c·t/J) | 1 % |
| `bushing_static_deflection` | generic bushing under weight and moment | sag m·g/k_z, turn T/k_rz | 1 % |
| `bushing_damping_decay` | damped bushing oscillation | ω = √(k/m), ζ = c/(2·√(k·m)) | 3 % |
| `spring_static_modal` | springs in static and modal studies | sag m·g/k, √(k/m)/2π | 1e-3 |
| `vi_solver_joint_chain` | pendulum chain, iterative VI solvers vs direct | same joint reactions | 1 % |
| `solver_diagnostics` | pendulum: Newton iterations, iterative solver iterations / residual, wall time, real-time factor channels of the Energy Monitor, run-log summary | ≥ 1 Newton iteration per step (≤ 20), PSOR iterations ≥ 1, direct solver 0; RTF = wall time / step | RTF vs wall time / dt 1e-6 relative |
| `joint_constraint_violation` | pendulum hinge, linearized Euler: constraint violation channel vs the all-links maximum; HHT | drift per step ½·ω²·r·dt² (ω² = m·g·L/I from energy): worst violation ∝ dt², peak at the bottom of the swing; HHT closed to round-off | worst violation within ¼–1 × ½·ω²·L·dt²; ×3.5–4.5 for doubled dt; channel = system maximum 1e-9 relative; HHT < 1e-9 m |
| `contact_statistics` | box resting on the floor (SMC): contacts, summed / largest normal force, penetration, per-body contact count | summed normal force = m·g; four equal corner contacts; Hertz δ ∝ F^(2/3) | 1 % (weight); 2 % (equal contacts); 3 % (penetration ratio) |
| `cube_tipping_force` | 5 cm cube on the floor (μ = 0.8), horizontal force at the top face, NSC and SMC | tips when F·h > m·g·b/2 (F_tip = m·g/2 for h = b); contact points on the true faces whatever the collision margin | stays at 0.95·F_tip, tips at 1.05·F_tip |
| `sparse_solvers_agree` | every direct sparse solver (btest_FEA_sparse_solver) | same response | 1e-6 + 1e-5 relative |
| `rolling_sphere` | sphere rolling down a slope | a = (5/7)·g·sin θ | 3 % |
| `rolling_friction_sphere_decel_nsc` | sphere rolling on a floor with rolling friction μ_r = 5 mm (NSC rolling friction cone with the PSOR solver) | a = 5·μ_r·g/(7·R), s = 7·R·v0²/(10·μ_r·g) | 3 % |
| `rolling_friction_sphere_decel_smc` | the same sphere with smooth contact (SMC rolling / spinning resistance torque) | a = 5·μ_r·g/(7·R), s = 7·R·v0²/(10·μ_r·g) | 3 % |
| `sliding_to_rolling` | sphere sliding then rolling (NSC) | t* = 2·v0/(7·μ·g), v = 5·v0/7 | 1 % |
| `sliding_block_friction` | box on a slope, Coulomb friction (SMC) | a = g·(sin θ − μ·cos θ) | 3 % |
| `incline_stick_slip` | stick / slip threshold (NSC) | tan θ < μ sticks | drift < 1e-4 m (stick); 2 % (slide) |
| `ellipsoid_floor_contact` | prolate, oblate and triaxial ellipsoids (3 cm and 30 cm, two generic tilts, off the floor center) released on the floor (SMC), rotational damper | center height = support function \|S·Rᵀ·e_z\| while in contact; rest at the smallest semi-axis; contact force = m·g, m = ρ·4/3·π·a·b·c | 1 % of the smallest semi-axis (height in contact); 0.6 % (rest height); 2 % (force) |
| `ellipsoid_mass_inertia` | ellipsoid kinetic energy (translation, spins about the axes, rotated body); torque-free precession (HHT); the same spin with the default linearized Euler integrator | ½·m·v², ½·ωᵀ·R·J·Rᵀ·ω with I_x = m·(b² + c²)/5; Ω_p = \|L\|/I₁ | 1e-6 (energies); 1 % (precession rate); \|ω\| drift 1e-3 |
| `ellipsoid_multicore_contact` | ellipsoids (oblate, triaxial, prolate lying; 3 cm and 30 cm) placed flat on a floor, SMC and NSC on Chrono::Multicore (skipped without it); tilted starts (SMC) | rest at the smallest semi-axis less the Hertz penetration (R_eff of the ellipsoid, a·b·c/h²), contact force = m·g on the body and the floor; energy never above its initial value, no tunneling | 5 % of δ_Hertz + 1e-5·smin (SMC height), 5e-4·smin (NSC); 0.5 % (SMC force), 5 % (NSC); energy gain 1 % of m·g·smin |
| `ellipsoid_pair_contact` | ellipsoid pairs (3 cm and 30 cm, SMC and NSC): flat stack, yawed stack, mirrored tilted pairs under load, tips along x; flat ellipsoid on a fixed sphere and across a fixed cylinder | rest center distance d = c_A + c_B (stack, tips) or 2·\|S·Rᵀ·e\| (mirrored pair), R + c (sphere, cylinder), less the Hertz penetration (R_eff from the radii of curvature at the contact); force on B = m·g + load = −force on A | 15 % of δ_Hertz + 5e-4·d (SMC), 5e-4·d (NSC); 0.5 % (SMC force), 5 % (NSC); 1e-3 (action = reaction) |
| `collision_restitution` | central collision of two spheres (NSC) | momentum; elastic formulas for e = 1 | momentum 1e-3; velocities 2 % of the approach speed; rebound height 2 % |
| `collision_envelope_applied` | assembly of bodies of different size on a floor, NSC and SMC, with and without study values; a 10 m cylinder | the collision envelope / margin the bridge reports per body: study values as given, 0 = automatic (margin min(0.01, 2 % of the smallest half dimension), NSC envelope min(0.03, 50 %)); long cylinders are split into segments | exact |
| `collision_margin_automatic` | automatic collision margin and envelope per body; long cylinders and slender boxes stay one collision shape | margin min(0.01 m, max(2 % of the smallest half dimension, 1e-4 m)); NSC envelope min(0.03 m, max(50 % of it, 1 mm)); values read from the bridge | exact |
| `collision_segment_seams` | sphere rolling along the top of a fixed 10 m cylinder and a 10 m box (SMC): long shapes are not split into segments | constant height and speed (no friction work in pure rolling, v = 1 m/s) | 1e-6 m (height); 1e-4 m/s (speed) |
| `smc_restitution_hooke_hertz` | sphere hitting a floor at 4.2 m/s with gravity off, SMC Hooke and Hertz, e = 0.1 / 0.2 / 0.5 / 0.8 | rebound speed e·v (definition of the coefficient of restitution) | 1 % |
| `bouncing_balls_rebound_peaks` | the `bouncing_balls` example: three spheres (e = 0.8 / 0.2 / 0.6) rebounding from a floor (SMC Hertz) | first rebound peak of the centre r + e²·h₀, less the weight during the 12 ms soft impact: 0.673 / 0.129 / 0.418 m | ±5 mm |
| `friction_sliding_to_rolling_smc` | the `friction` example: spheres sliding on a floor, μ = 0.05 / 0.2 / 0.6 (SMC Hertz) | t* = 2·v0/(7·μ·g), v = 5·v0/7, no lift-off | 2 % (t*); 0.1 % (v); 1 mm (lift-off) |
| `hertz_static_indentation` | spheres of radius 0.03 and 0.3 m resting on a floor (SMC Hertz, E = 1 MPa) | δ = (9·F²/(16·E*²·R))^(1/3) with E* = E/(2(1 − ν²)) | 1 % |
| `mixer_nsc` | paddle stirring bodies in a bin with overlapping welded walls (after btest_CH_mixerNSC; paddle short enough that no object can jam against a wall), projected SOR, APGD and Barzilai-Borwein | no object escapes, motor holds speed | paddle speed rms over t > 0.5 s and final value: 1e-6 rad/s for each solver; bodies stay inside the bin (2 cm) and on the floor (3 cm) |
| `multicore_settling` | spheres settling on Chrono::Multicore (btest_MCORE_settling) | settled bed, height agrees with the standard system | bed height within 10 % of the standard system; mean speed < 0.01 m/s |
| `fea_contact_settles` | soft FE blocks falling on a floor (btest_FEA_contact) | bottom faces end at the floor height | floor height ±5 mm; motion < 5e-4 m |
| `fea_contact_no_energy_gain` | soft tetrahedral block (E = 2 MPa, SMC surface contact, e = 0.2) dropped 0.25 m onto a floor | a contact creates no energy: the block never rises above its release height (rigid rebound e²·h = 10 mm), then rests on the floor | 50 mm (rebound bound: elastic vibration) |
| `hmmwv_double_lane_change` | HMMWV double lane change (btest_VEH_hmmwvDLC) | holds speed, lane offset reached and left | excursion ±25 % of the lane offset; final lane ±0.5 m; speed ±1 m/s |
| `vehicle_aero_drag` | HMMWV coast-down from 20 m/s in three runs: no drag, Cd = 1.2, no drag plus a 600 N force at the center of mass | drag channel = ½·ρ·Cd·A·v_x² (center-of-mass velocity along the chassis x axis); (a_free − a_drag)·m_eff = ½·ρ·Cd·A·v² at 13, 15, 17 m/s with m_eff = F₀/(a_free − a_pull) (static mass + rotating wheels < m_eff < 1.25·m); drag ∝ v² | 1e-3 (channel); 1 % (decelerations over ±1 m/s windows); 1 % (m_eff vs speed); 2 % (v² ratio) |
| `vehicle_extra_channels` | HMMWV roll / pitch rate, tire camber and deflection, torque converter | camber < 0.1 rad; Fz / deflection in 0.1–3 MN/m; slippage = 1 − output / engine speed | 0.05 (slippage) |
| `vehicle_scm_sinkage` | HMMWV on SCM soil: sinkage under each wheel, soft vs stiff soil, none on rigid terrain | sinkage > 0.1 mm and < tire radius (0.47 m); stiffer soil sinks less | structural + monotonic |
| `vehicle_track_tension` | M113 at rest: maximum track shoe tension of each track | pre-tensioned, left ≈ right | > 1 kN; L / R within a factor 3 |
| `m113_acceleration` | M113 acceleration after demo_VEH_M113 (simple-map engine and transmission, braked differential steering, full throttle behind a path follower, 4 s, dt 0.5 ms, linearized Euler, Barzilai-Borwein) | drives straight, speed rises monotonically (reference runs OMP / pure Chrono: 1.79 / 1.94 m/s at 2 s, 4.07 / 3.89 m/s at 4 s, 7.4 / 7.6 m travelled) | speed 1.3–2.4 m/s at 2 s and 3.3–4.6 m/s at 4 s; rising every 0.5 s; distance 6–9 m; lateral drift < 0.15 m; heading change < 0.03 rad |
| `marder_acceleration` | Marder from rest (simple-map engine and transmission, simple driveline, full throttle behind a path follower, 3 s, dt 0.5 ms, linearized Euler, Barzilai-Borwein) | the model is slow (about 33 t, first gear 0.17, 3.7 kN·m at the sprockets: 0.4 m/s²), not stuck; reference 1.2 m/s and 1.9 m after 3 s | distance 1–3.5 m; speed 0.5–2 m/s at 3 s and rising; lateral drift < 0.2 m; heading change < 0.03 rad |
| `hydraulic_cylinder_hold` | hydraulic cylinder holding a 500 kg mass | p1·A1 − p2·A2 = m·g, no motion | 1 % (force, pressure balance); drift < 1e-3 m |
| `shaft_body_trans_force_energy` | Shaft–body translation: force on a shaft mass moves a free body along an unnormalized axis | a = F/(M + m_s) along (0.6, 0.8, 0), work = KE (21 J) | 1e-3 (0.3 % displacement) *(not yet verified by a run)* |
| `shaft_body_trans_gear_ratio` | Rack and pinion from shafts: rotary drive, gear τ, translational shaft, body | a = τT/(J + τ²(M + m_s)); R₁ω₁ + R₂ω₂ = 0; work = KE | 1e-3 *(not yet verified by a run)* |
| `shaft_body_trans_force_is_torque_over_ratio` | Negligible shaft inertias: force on the body from the input torque | F = T/τ (virtual work) | 1 % *(not yet verified by a run)* |
| `shaft_body_rotation_reaction_on_shaft_sign` | Shaft–body rotation: sign of the reaction torque on the shaft — **expected to fail**: the channel has the opposite sign | J_s·α = T + R, R = −J_b·α = −4 N·m | 1e-3 *(not yet verified by a run)* |
| `shaft_body_trans_reaction_on_shaft_sign` | Shaft–body translation: sign of the reaction force on the shaft — **expected to fail**: the channel has the opposite sign | m_s·a = F + R, R = −M·a = −20 N | 1e-3 *(not yet verified by a run)* |
| `gearbox_housing_reaction_parallel` | Gearbox on a welded housing, τ = −0.25 and 0.5: shaft torques, housing reaction, power | R₂ = −T_L, R₁ = τ·T_L, housing = T_L(1 − τ), R₁ω₁ + R₂ω₂ = 0 | 1e-3 *(not yet verified by a run)* |
| `gearbox_housing_reaction_angled` | Bevel gearbox on a welded housing — **expected to fail**: housing reaction has the wrong sign | housing = −(R₁d₁ + R₂d₂) = (−τT_L, T_L, 0) | 1e-3 *(not yet verified by a run)* |
| `gearbox_parallel_corotation_is_torque_free` | Free housing spinning with its shafts at gear-consistent speeds | rigid rotation is a null mode: speeds constant, torques zero | 1e-6 *(not yet verified by a run)* |
| `gearbox_angled_corotation_is_torque_free` | Same for the bevel gearbox — **expected to fail**: body Jacobian sign of `ChShaftsGearboxAngled` | rigid rotation is a null mode | 1e-6 *(not yet verified by a run)* |
| `torque_converter_curve` | Torque converter at stall, SR = 0.6 and 0.9 with piecewise-linear K and TR curves | T_in = −(ω/K)², T_out = TR·\|T_in\|, η = TR·SR < 1 | 1e-3 *(not yet verified by a run)* |
| `rsda_damped_oscillation` | Hinged body on a rotational spring-damper | ω_d = √(k/J − (c/2J)²), peak ratio e^(ζω_nπ/ω_d), T = −kθ − cθ̇, energy loss = ∫cθ̇² dt | 0.5 % period, 1 % peaks, 0.5 % energy *(not yet verified by a run)* |
| `elastic_gear_mesh_frequency` | Free pinion and wheel on compliant teeth | ω_m² = k(r_A²/J_A + r_B²/J_B), F_max = k·r_A·ω₀/ω_m, energy and torque ratio conserved | 0.2 % *(not yet verified by a run)* |
| `added_mass_lowers_spring_frequency` | Added mass on a guided spring–mass | ω = √(k/(M + m_a)), amplitude v₀/ω | 0.1 % period, 0.5 % amplitude *(not yet verified by a run)* |
| `added_moment_of_inertia_lowers_torsional_frequency` | Added moment of inertia on a hinged body with an rsda | ω = √(k/(J + J_a)), amplitude θ̇₀/ω | 0.1 % period, 0.5 % amplitude *(not yet verified by a run)* |
| `motor_driveline_inertia` | Rotary driveline motor between free rotor and stator — **expected to fail**: hidden 1 kg·m² inner-shaft inertia | α_r = T/(J_r + j_r), α_s = −T/(J_s + j_s), zero angular momentum | 1e-3 *(not yet verified by a run)* |
| `motor_driveline_lin_inertia` | Linear driveline motor with the guide on ground — **expected to fail**: hidden 1 kg inner-shaft mass | a = F/(M + m_s), motor force M·a | 1e-3 *(not yet verified by a run)* |
| `lock_joint_translational_dofs` | point_plane, point_line, oldham, align, rev_prismatic, distance_z, parallel, orthogonal under gravity (2, 3, 5) | free axes ½gt², constrained axes fixed, reaction = m·g on constrained axes | 3e-3 free, 1e-6 locked *(not yet verified by a run)* |
| `lock_joint_rotational_dofs` | Locked and free rotations of the same joints from ω₀ = (0.4, 0.3, 0.2) — orthogonal cases **expected to fail**: joint initialized without its directions | locked components → 0, free ones persist | 1e-6 *(not yet verified by a run)* |
| `rev_sph_link_invariants` | Revolute–spherical link (example `rev_sph`) | rod length 0.6 m, pendulum stays at y = 0, energy conserved | 5e-4 m, 1e-9 m, 0.5 % *(not yet verified by a run)* |
| `rev_trans_reduced_pendulum` | Revolute–translational link (example `rev_trans`) vs the reduced Lagrange pendulum | (I + mr²sin²φ)φ̈ + mr²sinφcosφφ̇² + mgr·sinφ = 0 (RK4), x_cm constant, F_z = −m(g + z̈) | 0.1°, 1e-4 m, 0.3 N *(not yet verified by a run)* |
| `lin_actuator_prescribed_distance` | Lock linear actuator (example `lock_links`) | z = 0.5 − 0.15·sin 2πt, F_z = −m(g + z̈) | 1e-3 m, 2 % *(not yet verified by a run)* |
| `relative_probe_spinning_point` | Relative probe between a spinning body point and a translating body | relative position, velocity v + ω × r, distance and rate | 1e-4 *(not yet verified by a run)* |
| `applied_torque_inertia_energy` | Applied sine torque on a shaft | ω = T₀/(JΩ)·(1 − cos Ωt), θ, work = ½Jω² | 0.015 rad/s, 0.01 rad, 1 % energy *(not yet verified by a run)* |
| `hydro_added_mass_oscillator` | Hydrodynamic added mass lowers the spring–mass frequency, per axis, absolute and body frames | x(t) = 1 + 0.1·cos(ωt), ω = √(k/(m + m_a)) | 1e-3 m on all samples over 4 s *(not yet verified by a run)* |
| `particle_cloud_free_fall_and_weight` | Particle cloud: free-fall kinetic energy, energy conservation, no floor force before impact, weight on the floor at rest | KE = ½·m·(g·t)²; mean floor force = m·g = 44.379 N | 1e-3 KE, 5e-3 total energy, 2 % weight *(not yet verified by a run)* |

**Finite elements and meshing**

| Test file | What | Reference | Tolerance |
|---|---|---|---|
| `beam_static_tip_load` | cantilever tip load, every beam element | δ = P·L³/(3·E·I) | 1 % |
| `beam_large_deflection_elastica` | ANCF cantilevers at P·L²/EI = 2 (btest_FEA_ANCFbeam) | exact elastica | 0.01 of L in δ/L and Δ/L |
| `elastica_reference` | the elastica reference itself | Bisshopp & Drucker: δ/L = 0.3017, Δ/L = 0.0564 | 5e-4 (table values) |
| `beam_simply_supported_modes` | pinned-pinned Euler beam modes | f_n = (n²π/(2L²))·√(EI/ρA) | 1 % |
| `cantilever_beam_first_modes` | cantilever first modes | Euler–Bernoulli frequencies | 1 % |
| `prestressed_beam_modes` | pre-loaded pinned-pinned beam | f_n = f_n0·√(1 + N·L²/(n²π²EI)) | 2 % |
| `axial_bar_modes` | fixed-free bar axial and torsional modes | f_n = (2n − 1)/(4L)·√(E/ρ) and √(G/ρ) | 1 % |
| `beam_rect_section_orientation` | rectangular and circular beam sections | P·L³/(3·E·I) about the right axis; 64·P·L³/(3π·E·d⁴) | 2 % (ANCF 3 %) |
| `timoshenko_deep_beam` | deep cantilever, shear deformation | P·L/(κ·G·A) added to the bending part | 0.5 % |
| `shaft_torsion_twist` | torque and end moment on a cantilever shaft | θ = T·L/(G·J); Roark's constant for rectangles | 1 % |
| `ancf_pinned_beam` | pinned ANCF beam under a mid-span load | δ = P·L³/(48·E·I) | 2 % |
| `rayleigh_damping_decay` | Rayleigh damping, default integrator and HHT | ζ1 = β·ω1/2, α/(2·ω1) | 3 % |
| `shell_cantilever_tip_load` | ANCF shell strip (btest_FEA_ANCFshell_3443 / 3833) | δ = P·L³/(3·E·b·t³/12) | 3 % |
| `plate_uniform_pressure` | clamped Reissner plate under pressure | w = 0.00126·q·a⁴/D (Timoshenko, Table 35) | 3 % |
| `clamped_plate_first_mode` | clamped plate first mode | Kirchhoff plate frequency | 6 % |
| `clamped_circular_plate_mode` | circular plate clamped on an unstructured quad mesh: first mode and static centre deflection | f01 = 10.2158/(2π·a²)·√(D/(ρh)) (Leissa); w = q·a⁴/(64·D) | 3 % (frequency); 5 % (deflection) |
| `thick_cylinder_lame` | thick-walled cylinder under internal pressure (quarter ring, CSG, quadratic tetrahedra), pressure on the painted bore | u(ri) = (p·ri/E)·((ro² + ri²)/(ro² − ri²) + ν) (Lamé); pressure resultant p·ri·l | u(ri) 1 %; resultant 1e-4 |
| `hex_mesh_thick_cylinder_lame` | the same quarter ring meshed with linear hexahedra (boundary-layer mesher, h = 5 mm), pressure on the painted bore | Lamé u(ri); pressure resultant p·ri·l | u(ri) 3 %; resultant 1e-4 |
| `mesh_curved_face_load_equilibrium` | block with a bore (CSG, Tet10) clamped on one end, total force on the bore faces; nonlinear and linear static | sum of the support reactions = − applied force | 1e-8 relative |
| `shell_circular_plate_convergence` | circular plate (R/10, R/20, R/40, boundary nodes on the circle): Reissner quads and BST triangles, clamped and simply supported | clamped w0 = q·R⁴/(64·D); simply supported (Reissner soft support, and BST) (5 + ν)/(1 + ν)·w0 | 1 % (clamped, error at R/40 < 1/6 of R/10: second order); 2 % (simply supported, both elements) |
| `hanging_cable_catenary` | slack ANCF cable between two pins | L = 2a·sinh(S/2a), sag = a·(cosh(S/2a) − 1) | 2 % (sag) — not yet verified by a run |
| `bst_plate_bending_stress` | simply supported square BST plate under pressure (element size a/25): centre deflection and surface stress | w = 0.00406·q·a⁴/D; 6·M/h², M = 0.0479·q·a² (Timoshenko, Table 8) | 2 % |
| `bst_plate_support_reaction_balances_load` | BST simply supported square plate (one support on all edges) under a uniform pressure | support reaction = applied load | 1e-6 |
| `bst_plate_clamped_square` | BST square plate clamped on its four edges (a/25) | w = 0.00126·q·a⁴/D; reaction = q·a² | 3 %; 1e-6 (reaction) |
| `bst_plate_clamped_circular` | BST circular plate clamped along its edge (R/40, boundary nodes on the circle) | w = q·R⁴/(64·D) | 1.5 % |
| `bst_plate_cantilever_strip` | BST cantilever strip with a tip load | δ = P·L³/(3·D·b) | 3 % |
| `reissner_plate_bending_stress` | Reissner plate surface stress | 6·M/h², M = 0.0479·q·a² | 5 % |
| `solid_cantilever_tip_load` | brick cantilever (btest_FEA_ANCFhexa_3843) | Timoshenko beam deflection | 3 % (ANCF brick), 10 % (Hexa 20), 6 % (Hexa 8), 5 % (Tetra 10) |
| `solid_patch_test` | patch test of the solid elements under pressure | uniform uniaxial stress, exact with consistent nodal loads | 1e-3 |
| `static_solver_large_model` | default direct solver: steel tetrahedral bar on symmetry rollers in tension: a roller applied twice (redundant rows left out), badly scaled (E = 1e18 Pa), only the x = 0 roller (free motions: sparse QR), and ~55k unknowns with the rollers once and twice | uniaxial stress: ux = σ·L/E, lateral −ν·σ·W/E, roller reaction σ·W² (shared by duplicated rollers) | 1e-6 (1e-4 at E = 1e18: position round-off); x = 0 face stays at ux = 0; each large run < 120 s; log names the fast factorization, the left-out redundant rows or the QR fallback |
| `parallel_static_solves` | default direct solver used by 8 threads at once: BST plate (sparse LU) and tetrahedral bar on rollers (LDLᵀ), 3 solves each | the same model solved alone | 1e-9 relative; no crash |
| `parallel_cases_match_serial_cases` | transient cases run at the same time (`run_cases`) against the same cases run one after the other (spring–mass example, 3 cases); plan line logged once | every channel equal | 1e-9 of the channel range |
| `case_plan_follows_cores_threads_and_limit` | `CasePlan` of a model without CFD: workers and threads per case from the cores, the study thread count and the user limit | 8 cores: 3 cases → 3 workers × 2 threads, 20 cases → 8 × 1, limit 1 → 1 worker, 4 fixed threads → 2 workers | exact (integers) |
| `case_plan_spreads_cfd_cases_over_devices` | `CasePlan::with_devices` of a model with CFD domains: cases over the compute devices | none / one device: serial; two big devices: all cases at once; two tiny devices: 2 at a time; user limit and named device keep one worker | exact (integers) |
| `frequency_redundant_constraints` | steel tetrahedral bar on symmetry rollers, with and without the x = 0 and y = 0 rollers applied twice: frequency response of the end displacement, and the first 6 modes (dense and Krylov-Schur solutions) | the same model without the duplicates; response peak near c/(4L) | 1e-8 (response), 1e-6 (modes); peak within 6 % of c/(4L) |
| `static_tet_beam_deflection` | tetrahedral cantilever, static | within 50–105 % of FL³/3EI | 0.5–1.05 of PL³/3EI |
| `elastic_block_keeps_degenerate_bending_pairs` | elastic block modes | degenerate pairs kept | pair split < 1e-6; first mode 22–27 Hz |
| `fe_section_forces` | section resultants of FE line parts | |Vz| = P, |My| = P·L; N = P, σ = P/A | 1 % |
| `fe_principal_stress` | stress outputs of solids | σ1 = p, σ2 = 0, hydrostatic p/3, von Mises p | 1 % (principal, von Mises); 3 % (hydrostatic) |
| `fe_node_kinematics` | velocity and acceleration of FE nodes in free fall | v_z = −g·t, a_z = −g | 2 % |
| `clamped_support_reaction_moment` | reaction force and moment of a clamped shell edge | Fz = P, My = −P·(L + u_x) | 1e-3 (Fz); 1 % (My); Mx, Mz < 1e-3·P·L |
| `modal_effective_mass` | effective modal mass of a clamped-free beam | 61.3 % in the first mode | 2 % (0.613); 1e-6 (off-axis) |
| `modal_effective_mass_reduced` | effective modal mass of Craig-Bampton reduced parts | agrees with the unreduced part; sum ≤ beam mass | 2 % (frequency, effective mass); sum ≤ 1.0001 × mass |
| `modal_requests` | modal studies of larger models | requested number of modes returned | 1e-3 Hz (rigid mode); 1e-4 (frequency); 1e-4 (damping ratio) |
| `multiphysics_gravity` | self weight of the multiphysics solids | reaction m·g·(1 − 1/(2·nz)) | 1 % (Fz); 1e-3 of the weight (Fx, Fy) |
| `block_drop_corotational` | soft block dropped 5 cm onto the floor (SMC): corotational tetrahedra | no energy gain (the block never rises above its start height), floor force at rest = m·g, finite results | 0.1 mm (rise), 3 % (rest force), 5 mm (drop) |
| `block_drop_neo_hookean_multiphysics` | the same block as multiphysics Neo-Hookean solid, tetrahedra and hexahedra | no energy gain, floor force at rest = m·g, finite results | 0.1 mm (rise), 3 % (rest force), 5 mm (drop) |
| `block_drop_thermo_elastic_multiphysics` | the same block as multiphysics thermo-elastic solid, tetrahedra and hexahedra | no energy gain, floor force at rest = m·g, finite results | 0.1 mm (rise), 3 % (rest force), 5 mm (drop) |
| `thermal_expansion_magnitude` | free thermal expansion of a bar | ΔL = α·ΔT·L | 2 % (α·ΔT·L); 25 % (estimate) |
| `thermal_stress_constrained_bar` | constrained thermo-elastic bar | |N| = E·α·ΔT·A | 3 % (|N| away from the ends) |
| `conduction_1d_exact` | 1D heat conduction in FE parts | T(L) = T0 + q·L/k; convecting end | 0.5 % of the temperature rise |
| `fe_radiation_exact` | conducting bar (multiphysics thermal part) radiating from its end face, hot bar in a cold enclosure and cold bar in a hot one | k·(T0 − T_L)/L = ε·σ·(T_L⁴ − T_env⁴): 1038.26 K and 511.31 K; heat flow k·A·(T_L − T0)/L | 0.05 K, 0.5 % |
| `electrostatics_parallel_plate` | electrostatics between plane electrodes | φ(x) = V·(1 − x/d) | 1e-3 of V |
| `cad_step_import` | mesher: STEP import | — | > 100 triangles; bounding diagonal 0.01–100 m |
| `graded_line_mesh` | mesher: graded line mesh | — | smallest element < 0.02; largest ≤ 0.1 |
| `quadratic_and_hex_meshes` | mesher: quadratic and hex meshes | — | structural (node counts per element) |
| `shell_with_hole_meshes_quickly` | mesher: shell with a hole | — | area 3 %; meshing time < 5 s |
| `tet_mesh_of_csg_is_valid` | mesher: tetrahedral mesh of CSG geometry | positive volumes, area / volume within 3 % | volume 3 %; boundary nodes within 0.006 of the surface |
| `mesh_boundary_not_jagged` | mesher: plate with a hole as large as the elements (no refinement needed), a hole narrower than the elements (found and refined automatically), hexahedra (too thin a plate refused with the reason; finer: nodes on the surface) | surface nodes on the true surface; analytic volume | nodes within 1e-9 m of the surface; jagged fraction ≤ JAGGED_FRACTION; volume error < 25 % of the hole volume |
| `tet_mesh_curved_boundary_on_surface` | mesher: plate with a through hole (Tet4, graded Tet4, Tet10), sphere (Tet4, Tet10), block with a spherical pocket and a rounded edge (Tet10) | exact surfaces and analytic volumes | boundary nodes (corner and mid) within 1e-9 m of the surface; no face across a sharp edge; tet quality > 0.1; Tet10 det J > 0.05 of the straight element; volume 0.01 % (Tet10) to 2 % (coarse Tet4) |
| `tet_mesh_bore_area_selection` | mesher and face-aware selection: painted bore of a quarter ring (Tet4 and Tet10, h = 7.5, 5, 3.5 mm, brushes of 0.2, 1 and 2 element sizes) | exactly the bore faces and nodes; vector area ri·l; curved area π/2·ri·l | no missed or foreign face or node; vector area 1e-9; curved area 1e-5; flat area converging |
| `hex_mesh_curved_boundary` | mesher (hexahedra, boundary layer on a grid core): quarter ring, sphere, plate with a hole, block with a round and a pocket | exact surfaces and analytic volumes | nodes within 1e-9 m of the surface; volume 0.3 % (sphere: 4 %, flat faces); ring and sphere: det J > 0 at all Gauss points, no face across an edge; plate and block: fewer than 40 defects, reported |
| `mesh2d_outline_conforming` | mesher (shells): disc (Tri3, Quad4, Quad8 at R/5 … R/20), plate with a hole, rounded corner; brush on the hole edge | exact outline; analytic area | nodes (mid-side nodes included) within 1e-12 of the outline; no inverted element; every boundary edge on one piece of the outline; area error second order (R/20 below a tenth of R/5), 0.5 %; exactly the hole edges and nodes |
| `mesh_line_on_curve` | mesher (lines): arc and helix, 2- and 3-node elements | nodes on the curve | 1e-12; element lengths within 0.1 %; mid nodes halfway |
| `beam_stress_monitor_section_stress` | `beam_stress` on an IGA cantilever: pure tension N/A, pure end moment M·c/I (both signs), error shrinks with the mesh | N/A = 1.0e7 Pa, M·c/I = 3.0e7 Pa | 1e-3 axial; 2 % at h = 0.025 m and error falls ≥ 30 % per halving (Gauss-point overshoot, first order in h) *(not yet verified by a run)* |
| `node_face_tie_axial_stack` | Node-to-face tie of two non-matching tet blocks under uniform axial pull: interface and top displacement, clamp reaction | u_z = F·z/(A·E) = 4.0e-4 / 7.0e-4 m, \|F_z\| = 400 N (uniform stress, ν = 0) | 1 % displacement, 1e-3 reaction *(not yet verified by a run)* |
| `tied_blocks_example_transmits_load` | `tied_blocks` example: clamp carries the 200 N push, tied interface moves as one | equilibrium; continuity of mean u_x across the tie | 1 % *(not yet verified by a run)* |
| `slope_clamp_holds_cable_slope_under_tip_load` | ANCF cable, pin + slope clamp under a tip load: deflection and root force | δ = P·L³/(3EI) = 0.01 m, F_z = P | 1 % *(not yet verified by a run)* |
| `slope_clamp_absolute_direction_rotates_the_cable` | Slope clamp with an absolute direction at 5°, no load: the straight cable rotated about the pin | tip = (L(cos θ − 1), L·sin θ) | 0.5 % (z), 5e-5 m (x) *(not yet verified by a run)* |
| `beam_sleeve_carries_the_weight_of_a_balanced_beam` | Beam sleeve at the centre of a symmetric IGA beam under gravity (transient): sleeve force = weight, no horizontal force or moment | \|F\| = m·g = 30.607 N | 1 % *(not yet verified by a run)* |
| `beam_sleeve_lets_the_beam_slide_freely` | Beam launched axially through a sleeve without gravity slides freely | mean x = v·t = 0.02 m | 0.5 % *(not yet verified by a run)* |
| `fe_beam_rigid_body_load_path` | Rigid hub welded to an FE beam tip (Euler, IGA, Timoshenko), static: root force and moment, deflection, hub = tip | F_z = m·g, M_y = −m·g·L, δ = m·g·L³/(3EI) | 1e-3 reaction / moment, 1 % deflection, 1e-6 m weld *(not yet verified by a run)* |
| `beam_gravity_support_reaction` | Self weight of Euler, IGA and Timoshenko cantilevers: support force and moment | F_z = m·g, M_y = −m·g·L/2 | 1e-3 *(not yet verified by a run)* |
| `ancf_beam_support_reaction_carries_the_full_weight` | ANCF beam 3243 support carries the full self weight — **expected to fail**: a scratch run gave 5 % low, = 1/(2·nodes), the fixed node's own weight is missing | F_z = m·g | 1 % *(not yet verified by a run)* |
| `newmark_beam_hub_conserves_energy` | FE beam + heavy hub, undamped step response under Newmark: amplitude, period and peak speed constant over 10 periods | 2F/k, T = 2π√(m_eff/k), m_eff = m_hub + 33/140·m_beam | 1 % amplitude and period, 1.5 % peak speed *(not yet verified by a run)* |
| `default_integrator_numerical_damping_matches_backward_euler` | Default integrator (linearized implicit Euler) on the beam + hub oscillator damps as backward Euler predicts | peaks x_s·(1 + e^(−ω²·dt·t/2)) | 0.5 % first peak, 1 % late peak *(not yet verified by a run)* |
| `fe_static_matches_damped_transient` | Damped FE cantilever under a step tip load settles on the static deflection (Euler / IGA, default integrator / HHT) | δ = P·L³/(3EI) = 0.0125 m | 0.5 %, overshoot > 1.05·δ *(not yet verified by a run)* |
| `electrostatics_space_charge_slab_gauss` | Gauss law and Q+ / Q0 / free charge of a uniformly charged gap (`space_charge`) | Poisson: Q± = ±C·V0 − ρAd/2, Q+ + Q0 = −ρAd | 1e-6 (exact for linear tets) *(not yet verified by a run)* |
| `electrostatics_space_charge_superposition` | Superposition of charges and energies (V only, ρ only, both); W = ½CV0² and ρ²Ad³/(24ε) | linearity; cross term vanishes for P1 | 1e-6; 3 % on ρ²Ad³/(24ε) (midpoint error (h/d)²) *(not yet verified by a run)* |
| `electrostatics_surface_charge_gauss` | `surface_charge` on a free face: induced charge, uniform field, energy | Q_gnd = −σ_s·A, \|E\| = σ_s/ε, W = σ_s²Ad/(2ε) | 1e-6 (exact for P1) *(not yet verified by a run)* |
| `electrostatics_series_dielectrics_capacitance` | Static two-layer capacitor: C, Q, W, E_max, E_mean | C = A/(d1/ε1 + d2/ε2), D continuous, E_mean = V/d | 1e-5 (interface on a node plane) *(not yet verified by a run)* |

**Frequency domain and acoustics**

| Test file | What | Reference | Tolerance |
|---|---|---|---|
| `frequency_response_sdof` | SDOF frequency response | exact receptance X = F/(k(1 + iη) − mω² + icω) | 1e-3 (amplitude); 0.2° (phase) |
| `frequency_response_cantilever` | cantilever frequency response | P·L³/3EI at low frequency, peak at f1 | 1 % (static limit and f1) |
| `oscillating_sphere_radiation` | WBM radiation of an oscillating sphere | exact dipole ρc·U·|h1(kr)|/|h1′(ka)| | 1 dB |
| `loudspeaker_radiated_spl` | loudspeaker in a baffle: amplifier to radiated SPL | baffled small piston; Thiele–Small sensitivity | 1.5 dB (baffled piston and Thiele–Small) |
| `pulsating_sphere_power` | sound power of a pulsating sphere | W = ½ρc·4πa²·v²·(ka)²/(1 + (ka)²) | 2 % (W); 0.1 dB |
| `flexible_radiation_matches_rigid` | stiff FE box vs rigid box radiation | same SPL | 1.5 dB |
| `map_built_wbm_models_match_the_originals` | WBM models built on the map | same results as the originals | 1e-3 (exact references), 2 dB otherwise |
| `wbm_examples_are_built_from_components` | the WBM examples (`wbm_*`) | each is a model map of ≥ 4 physics components (domain, obstacles, walls, sources, microphones wired), none runs a hardcoded model; ≥ 36 examples | structural |
| `pulsating_sphere_spl_spreading` | Pulsating sphere SPL for 3 radii, 20–1000 Hz, mics at 0.5–4 m; 6.02 dB per doubling of distance | \|p\| = ρcv·ka/√(1 + (ka)²)·a/r | 0.01 dB *(not yet verified by a run)* |
| `pulsating_sphere_power_equals_intensity_flux` | Radiated power = 4πr²·p_rms²/(ρc) from the SPL at four radii; sound power level | monopole intensity \|p\|²/(2ρc) at every r | 0.5 %; 1e-3 dB *(not yet verified by a run)* |
| `wbm_reciprocity_rigid_sphere` | Source and mic swapped around a rigid sphere give the same level | acoustic reciprocity G(A, B) = G(B, A) | 0.01 dB *(not yet verified by a run)* |
| `wbm_monopole_source_strength` (2 tests) | Point source as amplitude (Pa at 1 m) and as volume velocity (m³/s), hybrid FE–WB domain | \|p\| = A/d; \|p\| = ρωQ/(4πd) | 0.1 dB (≈ 1 % FE accuracy) *(not yet verified by a run)* |
| `oscillating_sphere_radiation_scaling` | Body → WBM radiation is linear in the force and in 1/mass | +6.0206 dB for 2F and for ρ_s/2 | 0.01 dB *(not yet verified by a run)* |

**Electrical circuits and drives**

| Test file | What | Reference | Tolerance |
|---|---|---|---|
| `circuit_rc_step_response` | RC step | V·(1 − exp(−t/RC)) | ±0.01 V; energy 0.5 % |
| `circuit_rlc_step_response` | series RLC step, ζ = 0.5 | closed form | ±0.05 V; overshoot 0.01; period 3 % |
| `circuit_rlc_ac_sweep` | series RLC AC sweep | analytic transfer function | 1e-6 (amplitude, impedance); 1e-3 deg (phase) |
| `circuit_sallen_key_ac` | Sallen–Key low-pass | |H| = 1/|1 − ω²R²C1C2 + jω·2R·C2| | 1e-3 |
| `circuit_lc_energy` | lossless LC tank | energy ½Cv² + ½Li² exchanged at 2·f0 | energy 1e-4 (trapezoidal), 5 % (TR-BDF2); frequency 0.2 % |
| `circuit_bridge_operating_point` | Wheatstone bridge and Shockley diode | 10·(1.1/2.1 − 1/2); V_d = V_T·ln(1 + I/I_s) | 1e-6 (diode voltage 1e-4 V) |
| `circuit_inverting_amp_finite_gain` | op-amp as VCVS | G = −(R2/R1)/(1 + (1 + R2/R1)/A) | 1e-6 |
| `circuit_transformer` | ideal and coupled transformers | v2 = v1/n; V2/V1 with M = k·√(L1·L2) | 1e-6 (ideal); 1e-3 (coupled windings) |
| `circuit_buck_converter` | buck converter | V_out = D·V_in, ripple ΔI | V_out 11.4–12.0 V; ripple 35 %; efficiency 0.90–0.99 |
| `circuit_boost_converter` | boost converter | V_out = V_in/(1 − D) | V_out 22.5–24.2 V; inductor current 6 %; ripple 0.05–0.3 V |
| `circuit_bridge_rectifier_average` | single-phase diode bridge | V_avg formula, ripple I/(2fC) | 0.3 % (resistive); 1 % (with capacitor) |
| `circuit_three_phase_rectifier` | six-pulse rectifier | V_avg = R/(R + 2r_d)·(3√3·V_m/π − 2V_f) | 0.3 % |
| `circuit_inverter_rl_fundamental` | three-phase inverter into R-L | m·V_dc/2/|R + jωL| | 8 % |
| `circuit_mosfet_conduction_loss` | MOSFET and diode on-state | I²·R_ds,on; V_f + r_d·I | 1e-3 |
| `circuit_calculators` | circuit calculators | hand calculations | 1e-3 … 1e-12 absolute on each hand-calculated value |
| `circuit_model_checks` | model rules of circuits | demos valid; no ground, short, source loop refused | structural (messages present) |
| `circuit_validation_rules` | cut-sets, modal / frequency studies, machine data, explicit coupling step | Δt < J·R_a/k² | structural (messages present) |
| `circuit_dc_motor_steady_state` | DC motor steady state | ω = (V − R·T_L/k)/(k + R·B/k) | 0.5 % (speed), 1 % (current), 3 % at τ, 1e-6 (stall current) |
| `circuit_dc_motor_step_response` | DC motor start | two-pole closed form | 1 % (speed and current) |
| `circuit_dc_motor_arm_holds` | DC drive holding an arm | T = m·g·(L/2)·cos θ/20 | arm angle ±0.03 rad; hold torque 3 %; gear ratio 1e-3 |
| `circuit_dc_generator_braking` | DC generator braking a flywheel | τ = J·(R_a + R_L)/k² | 1 % of ω0; load energy 2 % |
| `coupled_dc_motor_gearbox_time_constant` | DC motor, 10:1 gear, loaded shaft | τ ≈ J·R/(k² + R·B) | 1 % of ω∞ (trajectory); 0.5 % (final) |
| `circuit_induction_torque_slip` | induction machine torque against slip | inverse-Γ equivalent circuit | 1 % |
| `circuit_induction_vhz_startup` | induction V/Hz with a fan load | synchronous speed minus slip | slip 0.5–6 %; torque 3 %; voltage 1e-3; power balance 3 % |
| `circuit_pmsm_back_emf` | PMSM no-load voltage | √3·p·ω·ψ_f | 0.5 % (amplitude), 0.2 % (frequency) |
| `circuit_pmsm_foc_speed` | PMSM FOC speed control with a flywheel | 1500 rpm reached | 0.5 % (speed); current amplitude < 12.5 A; flywheel energy 2 % |
| `circuit_pmsm_load_step` | FOC load step and reversal | back to 1000 rpm, regenerative braking | speed ±2 rpm; torque ±0.2 N·m; reversal ±5 rpm |
| `circuit_pmsm_torque_mode` | FOC torque mode | ω = T·Δt/J | 1 % (speed); torque ±0.05 N·m |
| `circuit_foc_decoupling` | FOC voltage timing | v_d = R_s·i_d − ωe·L_q·i_q, v_q = … | torque 1 %; dq voltages within 1.5 V |
| `circuit_foc_speed_antiwindup` | FOC speed-loop anti-windup | small overshoot, torque within the current limit | speed 0.2 %; overshoot < 3 %; torque reference ≤ 1.03× realizable |
| `circuit_foc_locked_rotor_torque_steps` | FOC current loop, locked-rotor steps 5/10/20/30 N·m and 40 N·m (above the 12 A limit) | exact sampled-data loop (ZOH plant, vector limit, realizable-reference anti-windup); 40 N·m: MTPA point on the 12 A circle (30.866 N·m) | 0.5 % at 3 ms (5–30 N·m), 0.05 % at 10 ms; settles at the model's sample ±1, not before the volt-second bound ‖Δψ‖/v_max (40 N·m: 3.2 ms); 1 % vs the model; amplitude 10⁻⁶ A, flag set |
| `circuit_foc_field_weakening` | FOC field weakening 0 → 4000 rpm (3.6× base speed) | torque–speed envelope of the current circle and the 0.95·v_max voltage ellipse; zero speed error; smooth i_d reference | 0.5 % (torque vs envelope); 0.05 rpm; second difference of i_d,ref < 2·10⁻³ A; voltage 0.94–0.96 of the limit |
| `circuit_afe_voltage_limit_step` | AFE DC-link reference step 850 → 740 V that saturates the converter voltage | averaged sampled-data model (undershoot 733.1 V); power balance i_d = (P + 1.5·R·i_d²)/(1.5·E) | 1.5 V (undershoot); 0.2 V after 80 ms; 0.5 % (i_d) |
| `circuit_dc_drive_current_step` | DC drive locked-rotor current step to the 8 A limit (voltage-limited for 2 samples) | exact sampled-data loop: 7.494 / 7.998 / 8.000 A at 1 / 3 / 10 ms; u = R_a·i | 0.1 % of the limit; voltage 1 mV |
| `circuit_drive_limit_channels` | limitation channels of the FOC (held 1500 rpm, 30 N·m, voltage-limited) and the V/Hz controller | modulation index = ‖v‖·√3/V_dc (0.95 at the limit); realizable torque = delivered torque (10.30 N·m); V/Hz 0.9428 at 50 Hz | identities 10⁻⁹; 1 % / 3 %; channel order fixed |
| `circuit_battery_ecm` | battery under constant-current discharge | SOC, terminal voltage and heat in closed form | SOC 1e-4; voltage 0.5 %; heat 1e-3 |
| `circuit_pv_iv_curve` | photovoltaic module I–V sweep | implicit single-diode solution: I_sc, V_oc, MPP, fill factor | 0.5 % (I_sc, V_oc, MPP, fill factor); curve 0.5 % of I_sc |
| `circuit_peltier_module` | thermoelectric module | ΔT_max = Z·T_c²/2; matched-load (α·ΔT)²/(4R) | 1 % (ΔT, T_c, Q_c); 1e-4 (Q_h, V); 1e-6 (generator) |
| `circuit_thermostat_cycling` | thermostat holding a heated mass | duty = G·(T̄ − T_a)/P | limits −0.2…+0.5 K; duty 3 %; ≥ 4 cycles |
| `circuit_voice_coil` | loudspeaker driver, Thiele–Small | f_s, |Z|max = R_e + Bl²/R_ms, Q_ms, Q_es, Q_ts | 1 % (f_s, Z_max, Q_ms, Q_ts); 1e-6 (force); 0.5 % (displacement) |
| `circuit_self_heating_exponential` | electro-thermal self-heating of a resistor without temperature feedback | C·dT/dt = P − (T − T_amb)/R_th: T = T_amb + P·R_th·(1 − e^(−t/τ)) | ±0.05 K |
| `circuit_self_heating_fixed_point` | self-heating with R(T) = R0·(1 + α·ΔT), two thermal resistances | steady state ΔT·(1 + α·ΔT) = V²·R_th/R0 | 0.5 % (resistance); ±0.5 K |
| `circuit_thermal_examples_ntc_motor` | NTC inrush limiter and DC motor duty cycle with a thermal winding model; model check of the heater example | resistance falls below 70 % of the cold value; switch-on current ≈ 325 V / 10 Ω; hot load current 325 V / (330 Ω + R_NTC); winding heats, cools, heats again | 0.2 % (load current); limits |
| `motor_copper_loss_heats_mass` | motor copper loss into a thermal mass | ΔT(t) = ΔT∞·(1 − e^(−t/τ)) | 1 % of ΔT∞; 0.01 K (winding); 1e-9 (resistance) |
| `thermal_device_loss_energy_audit` | heat of a switching device equals its reported loss | energy conservation | 1e-4 |
| `energy_audit_motor_flywheel` | motor, flywheel and winding heat | ∫V·i dt = ½Jω² + … (0.5 %) | 0.5 % (balance, heat); 1 % (friction) |
| `static_motor_holds_load` | Static study with a DC motor | θ = 20·k·V/(R_a·K) | 1e-6 (stall torque); 1 % (angle, static vs transient) |
| `housing_reaction_angular_momentum` | reaction of drives on their housing | ω_body = −J_f·ω_f/J_b | 1e-3 (angular momentum, frame rates) |
| `open_circuit_voltage_ratios_follow_the_mutual_inductance` | Coupled inductors with secondary or primary open: v2/v1 = M/L1, v1/v2 = M/L2, ratio product k² (L1 = 10 mH, L2 = 40 mH, k = 0.8) | inductance-matrix equations, M = k·√(L1·L2) | 1e-3 of the amplitude *(not yet verified by a run)* |
| `shorted_secondary_shows_the_leakage_inductance` | Coupled inductors, secondary shorted, 1 kHz sine: i1 = V(1 − cos ωt)/(ω·L1(1 − k²)), i2 = −(M/L2)·i1, energy ½·L_sc·i1² | flux linkage, leakage inductance L1(1 − k²) | 1e-3 of peak current, 2e-3 energy *(not yet verified by a run)* |
| `controlled_sources_have_the_right_signs_and_balance_power` | DC values and signs of VCVS, VCCS, CCVS, CCCS; KCL at the source node; Tellegen sum of branch powers = 0 | SPICE element definitions, hand-solved network (92 mW) | 1e-4 rel. *(not yet verified by a run)* |
| `igbt_conduction_reverse_diode_and_blocking` | IGBT V_ce0 + r_ce·I drop and loss, free-wheeling diode with gate off, blocking below V_th, saturation above | piecewise-linear device model (V_ce0 = 0.9 V, r_ce = 20 mΩ) | 1e-3 rel., 1e-4 blocking voltage *(not yet verified by a run)* |
| `averaged_half_bridge_charges_the_inductor_exponentially` | Averaged half-bridge leg (D = 0.3) into R–L: i(t) = D·V_dc/R·(1 − e^(−t/τ)), leg output voltage 30 V | exact RL step response | 1e-3 of the final current *(not yet verified by a run)* |
| `switching_half_bridge_mean_current_follows_volt_second_balance` | Ideal-switch half bridge at 10 kHz: mean inductor current D·V_dc/(R + R_on), triangular ripple | inductor volt-second balance (Erickson & Maksimović ch. 2) | 2e-3 (mean), ripple within 0.8–1.05 × D(1 − D)V_dc/(L·f_sw) *(not yet verified by a run)* |
| `pwm_mean_equals_duty_for_every_carrier` | `el_pwm` mean lo + D·(hi − lo) for trailing / leading sawtooth, triangle and a carrier phase, via an RC low-pass | zero mean capacitor current in periodic steady state | 5 mV *(not yet verified by a run)* |
| `dc_ladder_meters_kirchhoff_and_tellegen` | Voltmeter / ammeter readings, KCL, KVL, Tellegen, ammeter power and energy on a resistive ladder | hand-solved ladder (54.545 mA, 6.5455 V) | 1e-6; 2e-3 integrated power *(not yet verified by a run)* |
| `sine_ladder_running_rms_mean_and_average_power` | Running RMS, mean and average power of the meters, 50 Hz sine over 5 periods | V/√2, ½·V·I | 1e-3 *(not yet verified by a run)* |
| `series_rlc_obeys_kirchhoff_and_tellegen` | Series RLC on a 500 Hz sine: KCL, KVL, Tellegen at every sample, closed energy balance | circuit laws, energy conservation | 1e-5 algebraic, 1e-4 power sum, 2e-3 energy *(not yet verified by a run)* |
| `pmsm_generator_on_a_chrono_shaft_conserves_power` | PMSM driven as a generator on a Chrono shaft into a 3-phase resistive load: phasor current, Tellegen, p_el = p_cu + T_e·ω, signs, whole-run energy audit | dq phasor solution I = E/\|Z\|; energy balance with W_mag = 1.5·(½L_d i_d² + ½L_q i_q²) | 5e-3 current, 1e-4 Tellegen, 1e-2 power split, 1.5e-2 energy *(not yet verified by a run)* |
| `overdriven_dc_motor_returns_power_to_the_source` | DC motor on a 24 V source with the flywheel above no-load speed: decay to V/k, negative current, power back into the source, returned energy V·(J/k)·Δω | J·ω′ = k·(V − k·ω)/R_a, τ = J·R_a/k² | 1 % of the excursion, 2 % power split, 1.5 % energy *(not yet verified by a run)* |

**Heat transfer, control, refrigeration**

| Test file | What | Reference | Tolerance |
|---|---|---|---|
| `thermal_rc_network_time_constant` | lumped thermal network: source → node C → resistance R → fixed temperature | T = T_a + P·R·(1 − e^(−t/τ)), τ = R·C; heat flow = P at steady state; Static study | 1 % of P·R (time constant); 0.01 K; 1e-3 (flows) |
| `thermal_radiation_convection_steady_state` | node cooled by convection and radiation | P = h·A·(T − T_f) + ε·σ·A·(T⁴ − T_env⁴) | 1e-6 |
| `thermal_isolated_masses_energy` | two isolated thermal masses joined by a conduction | both settle at (C1·T1 + C2·T2)/(C1 + C2) (energy conservation) | 0.05 K |
| `thermal_circuit_loss_into_network` | circuit losses on a heat interface flowing into a heat network | T = 300 K + P·R_th = 310 K | 0.05 K; 0.2 % (heat flow) |
| `thermal_heat_examples_connection_rules` | heat examples (`th_resistor_heatsink`, `th_fe_heatsink_plate`) and the connection rules of heat interfaces | model check passes; sink 48.7 °C, resistor 59.3 °C; heat flows carry the resistor power; rules name "multiphysics thermal" | ±1.5 K; 2 % |
| `thermal_fe_plate_resistor_heating` | FE plate heated by a resistor through a thermal pad (`th_fe_heatsink_plate`) | pad heat flow = resistor power; temperature drops monotonically along the path | 5 % (energy balance) |
| `thermal_coolant_flow_downstream` | coolant flow carrying heat downstream of a heated mass | T_ss = T_in + P/(ṁ·c_p), τ = C/(ṁ·c_p) | 1 % of P/G; 0.01 K; 1e-6 K (static) |
| `thermal_fin_tanh` | pin fin as a lumped chain | q = √(h·P·k·A)·θ_b·tanh(m·L) | 2e-3 |
| `thermal_heat_pipe_limit` | heat pipe between fixed temperatures (Static) | Q = min(G·ΔT, Q_max); G_off outside the range | 1e-9 |
| `thermal_pump_motor` | shaft-driven coolant pump on a DC motor | k·(V − k·ω)/R_a = P_rated·ω²/ω_rated³; flow ∝ speed | 1 % (speed, flow); 3 % (shaft power) |
| `battery_runaway_propagation` | thermal runaway propagation, touching vs spaced cells | Semenov criterion | touching: conversion > 0.99 and peak > 773 K; spacer: conversion < 1e-3 and peak < 373 K; released heat 1e-3 |
| `thermal_reaction_semenov` | Semenov thermal explosion | G_c = e·Q·k(T0)·T_a/T0² | runaway: peak > T0 + 300 K, conversion > 0.99, heat 1e-6; stable: end ±5 K |
| `thermal_flow_mass_balance_rule` | coolant mass balance and sink rules | model-check messages | structural (messages present) |
| `control_pid_thermal` | PI control of a thermal plant | analytic second-order response, no steady-state error | 2 % of the step (deviation); steady error < 1e-3 K |
| `control_pid_speed_p_steady_state_error` | P-only PID on a torque source driving an inertia with viscous drag | ω → K_p·r/(b + K_p), error r/(1 + K_p/b), time constant J/(b + K_p) | 2 % of the final value; 1e-3 (steady state) |
| `control_pid_speed_integral_antiwindup` | PI speed loop; output limit below b·r | PI: zero error, T → b·r; limit: clamp exact, speed lim/b, integral 0 | 0.1 % (speed); 0.5 % (torque); limit exact |
| `control_pid_rotary_motor_servo` | P-only position servo on a Rotary Motor in speed mode | θ = r·(1 − e^(−K_p·t)) | 0.01 rad |
| `control_pid_linear_actuator_cruise` | cruise control through a Linear Actuator in force mode | v → K_p·r/(c + K_p), F = c·v_ss | 2 % of the final value |
| `control_pid_motor_target_check` | model check of the PID targets (angle-controlled Rotary Motor, non-drivable target) | refusals name the trajectory / the valid targets | exact texts |
| `control_pid_drive_reference` | PID on the FOC torque reference (`ctl_pid` → `el_foc` ref, set-point 5 rad/s: a 10 N·m step) driving a flywheel with viscous drag | sampled-data loop J·ω' = T − b·ω, τ_c·T' = T_ref − T (τ_c = 1/(2π·α_c)); final ω = K_p·r/(b + K_p), T = b·ω | 1 % of the final value (vs the loop model; 4 % vs the ideal first-order form); 1 % (speed); 2 % (torque) |
| `control_pid_convection_film_coefficient` | PID fan cooling (`th_convection` h) of a heated thermal mass | steady balance h = Q/(A·(T_sp − T_a)) | ±0.01 K (setpoint); 0.5 % (h, heat flow) |
| `control_pid_convection_at_maximum` | the same fan at its maximum h | T = T_a + Q/(A·h_max) | ±0.05 K (clamped) |
| `control_pid_cutoff_hold_minimum` | PID *Hold minimum* below the minimum output: fan cooling (reverse) of a thermal mass | T settles at T_f + Q/(h_min·A), integral frozen by the anti-windup, `enabled` stays 1 | 0.01 K |
| `control_pid_cutoff_relay_period` | PID *Switch off* below the minimum output: fan cooling (reverse) of a thermal mass | relay with hysteresis on a first-order plant: t_on = τ·ln((T_on − T_∞)/(T_off − T_∞)) = 115.2 s, t_off = C·ΔT/Q = 300 s, 19 switchings | ±1 s (durations); ±0.02 K (thresholds); 0.005 (duty); 2 % (mean heat flow = load) |
| `control_pid_cutoff_min_on_off_times` | minimum on / off times of the switched-off fan | fixed-point cycle of the timers: T_s − T_inf = Q·t_off/(C·(1 − e^(−t_on/τ))), 302.27 K at a restart, 297.77 K at a stop | one step (durations); ±0.05 K |
| `control_pid_cutoff_integral_centres_cycle` | PID with K_i > 0 and *Switch off* | zero mean error over a cycle, bounded integral, no run shorter than 100 s | 0.02 K (extremes, mean T) |
| `control_pid_cutoff_direct_action_heater` | direct-action heater (Heat Flow Source) with *Switch off* | t_on = 101.9 s, t_off = 378.3 s, switchings as counted analytically, heater power 0 when off | ±1 s (durations); ±1 switching |
| `control_pid_ref_valve_superheat` | PID on the expansion valve opening (dynamic R-134a loop) | superheat settles on the setpoint with zero error; valve opening = command | ±0.1 K (superheat); 0.01 (opening) |
| `control_pid_gas_orifice` | PID on a gas orifice opening holding a tank pressure | ṁ_out = ṁ_in; opening = ṁ / choked flow at the setpoint | 0.5 % (pressure); 1 % (flow); 2 % (opening) |
| `control_pid_pump_speed_cooling` | the example `ctl_pump_flow_cooling` (PID → Speed Motor → pump shaft) | ring energy balance T_plate = T_amb + (Q + P_pump)/UA + (Q + P_pump)/(ṁ·c_p) + Q/G gives the pump speed at 2 kW and the idle temperature at 0.6 kW | 0.5 % (pump speed, flow); 0.02 K (plate set-point); 0.05 K (idle plate) |
| `control_pid_cruise_control_slope` | the example `ctl_cruise_control` (PID → Linear Actuator, force mode, slope and drag, cases PI / P only) | F = m·g·sin θ + c·v; P-only v = (K_p·r − F_grade)/(K_p + c); speed dip after the grade step from the poles of m·s² + (c + K_p)·s + K_i | 0.5 % (forces); 1e-3 (P-only speed); 0.03 m/s (dip); limits and held integrator exact |
| `circuit_dc_drive_enable` | `enable` input of the DC drive controller | zero current and motor at rest before the enable instant; reference reached afterwards | exact zero (references); 0.5 rpm (speed); 2 % (3000 rpm plateau) |
| `circuit_vhz_drive_enable` | `enable` input of the V/Hz controller | zero voltage and frequency before the enable instant; the 50 Hz ramp restarts from zero | exact zero; 0.5 rpm; 0.5 Hz |
| `refrig_saturation_properties` | refrigerant tables | NIST saturation data | 1.5 % (psat); ±0.5 K (boiling point); 0.5 % (h_v); 1 % (critical pressure) |
| `refrig_ideal_cycle_cengel` | ideal R-134a cycle (Çengel Example 11-1) | h1 = 239.16, h2 = 275.39, h3 = 95.47 kJ/kg | 1.5 % (q_L); 3 % (work); 2 % (COP); ±1.5 K (T2) |
| `refrig_pid_room_balance` | PID-controlled variable-speed air conditioner | Q_evap = UA·(T_out − T_room) + Q_load | setpoint ±0.05 K; 2 % (cooling capacity) |
| `refrig_cycle_energy_balance` | steady R-134a cycle | Q_cond = Q_evap + P_shaft; Carnot bound | 1e-4 (Q_cond); 1e-3 (secondary streams); 0.5 % (ṁ, shaft power); 0.05 K (superheat, subcooling) |
| `refrig_dynamic_charge` | dynamic refrigerator loop | charge conserved to round-off | charge drift < 1e-4 of the charge; pressure difference halves within two minutes |
| `refrig_fridge_cycle_points` | household refrigerator example (dynamic loop, thermostat cycling) | CoolProp 8.1 cycle at −19 / 44.5 °C (q_L = 132.76, w_s = 45.73 kJ/kg, COP 1.604, T2 = 63.0 °C); ∫Q_cond = ∫Q_evap + (1 − f_loss)·∫P_shaft; state points recomputed per frame; Carnot bound | 1 % (p, q_L, density); 1.5 % (w_s, COP); ±1 K (T2); 1 % (run energy balance); per frame 0.5 % (shaft power), ±0.2 K (discharge), 1.5 % (COP); evaporating −16 … −24 °C, condensing 38 … 48 °C, mean COP 1.4 … 1.7 |
| `refrig_shaft_power` | A/C compressor on a shaft | torque·ω = ṁ·(h2s − h1)/η_is | 1 % (torque·ω); 3 % (motor power) |
| `refrigerator_pulldown_balance` | refrigerant loop cooling a thermal mass | C·dT/dt = UA·(T_a − T) − Q_evap | 1 % of the cooling power; 1e-6 (COP·P); ±0.5 K (transient vs static); 1 % (leak) |
| `thermal_conduction_series_parallel_static` | Static ladder of conductions (geometry k·A/L, R and G modes, series + parallel) between 400 K and 300 K: temperatures, branch flows, Hot/Cold flows balance | electrical analogy: R = 40/3 K/W, Q = 7.5 W, T1 = 362.5 K, T2 = 337.5 K | 1e-5 K, 1e-6 rel. *(not yet verified by a run)* |
| `thermal_two_node_eigenmodes` | Two coupled heat capacities (mass × c_p mode, geometry conduction): full trajectory and slow decay rate | closed form of the 2×2 system, λ = −0.0670 and −0.00298 1/s, ΔT_ss = 10 K | 0.03 K (backward-Euler error ≈ 6e-3 K), 0.5 % on the slow rate *(not yet verified by a run)* |
| `heat_source_ramp_response` | Heat Flow Source with a Ramp function on an RC node | x = R·s·(t − τ + τ·e^(−t/τ)) | 0.05 K (backward-Euler start-up error ≤ 0.018 K) *(not yet verified by a run)* |
| `heat_source_sine_frequency_response` | Sine source: amplitude, phase lag and mean of the node temperature | first-order low-pass, A = R·P1/√(1+(ωτ)²) = 13.81 K, φ = atan(ωτ) | 0.5 %, 0.01 rad, 0.05 K *(not yet verified by a run)* |
| `thermal_network_energy_audit` | Closed network (sine source, conduction, convection, radiation, coolant stream): stored heat = integrated sources − losses | discrete energy balance of backward Euler with the "heat transferred" channels | 1e-5 of the supplied energy *(not yet verified by a run)* |
| `thermal_coolant_chain_enthalpy_ordering` | Series coolant loop: stream enthalpy flow, downstream-only heat transport, leader speed 0.5 followed by the sections | T = T_in + ΣP/(ṁ·c_p): 302 / 303 K (304 / 306 K at half speed); enthalpy steps = P1, P2; drain + inlet flows = 1200 W | 1e-6 *(not yet verified by a run)* |
| `thermal_pump_shaft_power_heats_fluid` | Pump on a large inertia: fluid heating by heat_frac, shaft energy, torque × speed | ΔT = heat_frac·P/(ṁ·c_p) = 0.09 K; ½J(ω0² − ω²) = Σ P·dt; τ·ω = P | 1e-3 (ΔT), 2e-3 (energy), 1e-9 (τ·ω) *(not yet verified by a run)* |
| `thermal_radiation_two_node_exchange` | Radiation with its env interface wired to a node: Static closed form, ε·F symmetry, transient end state | T_e = 325 K, T_s = (T_e⁴ + P/(ε·F·σ·A))^¼ = 427.2 K | 1e-3 K; 1e-9 K (ε·F) *(not yet verified by a run)* |
| `reaction_order_two_closed_form` | Reaction n = 2, initial conversion 0.3, adiabatic mass | X = 1 − 0.7/(1 + 0.7·k·t), T = T0 + Q/C·(X − X0) | 1e-9 (X), 1e-6 K *(not yet verified by a run)* |
| `reaction_order_half_burns_out_in_finite_time` | Reaction n = 0.5: burn-out at a finite time | √(1−X) = √0.7 − k·t/2, t* = 167.3 s, then X = 1 | 1e-9 (X), 1e-6 K *(not yet verified by a run)* |
| `thermal_fe_lumped_link_flux_conservation` | Source → mass → conduction → FE bar (far face fixed): network flux = FE boundary flux | T_face = 340 K, T_node = 348 K, Q = P = k·A·ΔT/L = 4 W | 0.05 K, 0.5 % *(not yet verified by a run)* |
| `fe_direct_fixed_temperature_and_heat_source_slab` | Fixed Temperature and Heat Flow Source wired directly to FE faces: steady 1D slab | T(L) = T0 + P·L/(k·A) = 340 K, linear profile, part flux = P | 0.02 K, 0.5 % *(not yet verified by a run)* |
| `fe_direct_heat_source_pulse_conserves_energy` | Pulse source (400 J) into an insulated FE bar: heat content conserved across the link | T_end = T0 + E/(ρ·c_p·V) = 350 K | 1e-2 K *(not yet verified by a run)* |
| `pid_drives_a_current_source_with_direct_and_reverse_action` | `ctl_pid` → `el_isource` into R ∥ C with direct and reverse action (steady states +5 V and −5 V) | exact sampled-data map of the RC node | 2 mV per step, 1e-3 final *(not yet verified by a run)* |
| `bias_and_derivative_action_follow_the_closed_form` | Output bias and derivative-on-measurement on a shaft speed loop: ω_ss = (K_p·r + bias)/(K_p + b), τ = (J + K_d)/(K_p + b) | closed-form first-order loop | 2 % of ω_ss, 0.05 N·m on the control law *(not yet verified by a run)* |
| `sampling_time_holds_the_output_between_samples` | `ts` = 100 steps: zero-order hold of the output, speed follows the exact discrete map, 13–15 output changes in 1.5 s | ZOH map ω_(k+1) = u/b + (ω_k − u/b)·e^(−b·ts/J) | 0.01 rad/s per sample, 1e-3 final *(not yet verified by a run)* |
| `ihx_balances_both_streams_and_follows_the_effectiveness` | CO2 90 bar IHX, ε = 0 / 0.5 / 0.8: hot ṁΔh = cold ṁΔh = heat flow, Q = ε·Q_max, second law, COP rises with ε | Q = ε·Q_max (Incropera), first law, Kim et al. 2004 | 5e-3 of Q *(not yet verified by a run)* |
| `co2_components_balance_their_refrigerant_and_secondary_sides` | CO2 gas cooler, valve, accumulator, evaporator, compressor: refrigerant ṁΔh = secondary ṁc_pΔT, isenthalpic valve, saturated accumulator outlet, loop first law with f_loss | Q = ṁΔh, h_in = h_out, Q_gc = Q_evap + (1 − f)·P | 5e-3 of the duty; valve 1e-3 of the latent heat *(not yet verified by a run)* |
| `orifice_flow_and_isenthalpic_expansion` | R-134a capillary: ṁ = C_d·A·√(2ρΔp), set area returned, isenthalpic expansion | orifice equation, h_in = h_out | 1 % (ṁ), 1e-3 of the latent heat (h) *(not yet verified by a run)* |
| `receiver_valve_and_exchangers_balance_on_the_refrigerant_side` | R-134a receiver + TXV, f_loss = 0.2: saturated receiver outlet, isenthalpic valve, ṁΔh of evaporator / compressor / condenser vs secondary streams and shaft power | steady-flow first law (Çengel & Boles) | 5e-3 of each duty *(not yet verified by a run)* |
| `condenser_duty_heats_the_node` | Heat-pump condenser into a thermal tank: C·dT/dt = Q_cond − G·ΔT per step and integrated, stream inlet = node temperature | first law of the thermal node | 1 % of Q per step, 0.5 % integral, 0.05 K *(not yet verified by a run)* |
| `flywheel_energy_loss_is_the_compressor_shaft_work` | Free Chrono flywheel loaded by a shaft-driven compressor: ½J(ω0² − ω²) = ∫P dt, speed channel follows the shaft, torque·ω = P | d/dt(½Jω²) = −P | 1 % of the energy lost, 0.5 % speed, 1e-3 τ·ω *(not yet verified by a run)* |

**Gas dynamics and combustion**

| Test file | What | Reference | Tolerance |
|---|---|---|---|
| `gas_shock_tube` | Sod shock tube | p* = 30313 Pa, u* = 293 m/s | 1 % (p*); 2 % (velocity) |
| `gas_reflected_shock` | reflected shock in a pipe | Rankine–Hugoniot | 1.5 % (pressure); wall gas at rest < 5 m/s |
| `gas_organ_pipe` | closed–closed pipe | c/(2L) | 2.5 % |
| `gas_helmholtz` | Helmholtz resonator | c/(2π)·√(A/(V·L_eff)) | 6 % |
| `gas_orifice_helmholtz_freq` | frequency-domain Helmholtz resonator and quarter-wave tube | c/(2π)·√(A/(V·l_eff)) | 2 % (resonator); 0.5 % (quarter-wave tube) |
| `gas_muffler_tl` | expansion chamber transmission loss | 10·log10(1 + ¼(m − 1/m)²·sin²kL) | 0.5 dB below 450 Hz; peak ±0.6 dB; minimum ±12 Hz |
| `gas_blowdown` | tank blowdown through a choked orifice | C_d·A·p0·√(γ/RT0)·(2/(γ+1))^((γ+1)/(2(γ−1))) | 2 % (flow), 3 % (initial flow), 1 % (temperature) |
| `gas_tank_filling` | tank filling | m·e(T) = m0·e(T0) + (m − m0)·h_in | 0.3 % (temperature); 1e-6 (state equation); 1 % (final pressure) |
| `gas_pipe_friction_flow` | friction flow in a pipe | Δp = (f·L/D + 1)·½ρu² | 3 % (mass flow); 0.5 % (end to end) |
| `gas_volume_mixing` | mixing of two vessels | mass, species and energy conserved | 1e-6 (mass); 1e-4 (species, energy); 1e-3 (pressures) |
| `gas_wall_heat_interface` | gas vessel with a thermal mass on the heat interface | m·e(T_g0) + C·T_w0 = m·e(T_f) + C·T_f | 1e-3 (heat exchanged); 1 % (final temperature); 0.5 K (settled) |
| `gas_combustor_wall_heat_interface` | closed unfuelled combustor (20 bar, 600 K, 10 L, frozen) with a thermal mass on the heat interface | m·e(T_g0) + C·T_w0 = m·e(T_f) + C·T_f; gas heat lost = node heat gained at every output | 1e-3 (energy bookkeeping); 1 % (final temperature); 0.5 K (settled) |
| `gas_nozzle_converging_choked_thrust` | converging nozzle choked by the pressure ratio | isentropic relations: choked ṁ, sonic exit velocity, F = ṁ·u* + (p* − p_b)·A_t, Mach 1 | 2 % (mass flow, exit velocity); 3 % (thrust); 1 % (Mach 1) |
| `gas_nozzle_converging_diverging_design` | converging-diverging nozzle at its design area ratio | isentropic relations: M_e, A_e/A_t, ṁ, thrust | 2 % (mass flow, exit velocity); 3 % (thrust); 1 % (Mach) |
| `rocket_nozzle_ideal` | rocket nozzle example (H2/O2, O/F = 6, ε = 40) at 30 km altitude | throat and exit mass flow = injected 5.824 kg/s; c* and C_F of the transient run against the steady shifting-equilibrium values and ideal-rocket equations (Sutton & Biblarz: c* ≈ 2316 m/s frozen, ≈ 2360 m/s equilibrium; C_F ≈ 1.93); supersonic exit | 1 % (mass flows); 1.5 % (c*); 2 % (chamber pressure); 3 % (C_F) |
| `rocket_nozzle_2d_divergence_loss` | 2D axisymmetric finite-volume nozzle (H2/O2, 80 % Rao bell, ε = 40, 7 MPa, 1.2 kPa, frozen, steady start, 80×12 cells) | divergence factor ½(1 + cos θ_e) = 0.9935 of the 9.24° exit wall angle (Sutton & Biblarz §3.4); ideal-rocket C_F = 1.8795 (γ = 1.198); thrust over the hardware = thrust over the exit plane; quasi-1D steady c* and exit Mach number | C_F ratio to quasi-1D between λ − 1 % and 1 (0.9871 measured); 0.2 % (exit momentum efficiency); 0.3 % (hardware vs exit-plane thrust); 4 % (C_F vs constant-γ ideal rocket); 1.5 % (c*); 2 % (exit Mach number) |
| `rocket_nozzle_3d_matches_2d` | 3D finite-volume nozzle without asymmetry against the 2D axisymmetric one (48×8×12 and 48×8 cells, 1 ms) | axisymmetric exact solution: zero side force and moment | 0.5 % (C_F, Isp, c*, chamber pressure); 0.2 % (exit momentum efficiency); side force and moment < 1e-6 of thrust (round-off: 1e-11 N measured) |
| `rocket_nozzle_fv_mass_balance` | 2D finite-volume nozzle start-up from rest (N2 fill leaves, propellant ramped over 0.5 ms, 3 ms) | injected mass ṁ(t − t_ramp/2) = Δ chamber + Δ nozzle + ∫ exit flow; solver mass balance metric | 1e-6 (solver balance, 1e-15 measured); 0.1 % (nozzle inlet − exit − held mass); 1 % (whole network) |
| `rocket_nozzle_fv_chemistry_ordering` | 2D finite-volume nozzle with frozen, finite-rate and shifting-equilibrium chemistry (60×10 cells) | Isp frozen < finite rate < equilibrium (Sutton & Biblarz ch. 5); quasi-1D steady Isp 439.95 / 467.36 s | ordering strict; finite-rate gain ≥ half of the equilibrium gain; 1.5 % (Isp vs quasi-1D, below it); 0.5 % (equilibrium / frozen Isp gain vs quasi-1D) |
| `rocket_nozzle_fv_kinetics_vs_cantera` | native finite-rate kinetics of the 2D / 3D nozzle solver (h2o2.yaml, 29 reactions) from the chamber gas quenched to 2517 K, 1 kg/m³, 20 µs | Cantera constant-volume reactor (final T 3111.9 K) | 1 K (temperature); 1e-5 (mass fractions, 5.6e-7 measured); skipped without Cantera |
| `rocket_nozzle_external_cross_flow_side_load` | 3D finite-volume nozzle with external region at 5 bar, steady start, without and with a 150 m/s cross flow (40×6×12 + 12×4 cells, 1.2 ms) | symmetry (no side force without cross flow; no force normal to the cross-flow plane); scale q A_e = 5.1 kN of the cross flow on the exit area; mass conservation | side force < 1e-6 of thrust without cross flow; ≥ 10× that and 0.01 q A_e … p_b A_e with it; normal component < 1e-6; mass balance 1e-6 |
| `gas_cv_ignition` | H2–air constant-volume ignition (Cantera) | UV equilibrium temperature | 2 % (final temperature); pressure ratio 2–3.2 |
| `chem_cj_speed` | Chapman–Jouguet speed and flame temperature | 1968 m/s; ≈ 2330 K | CJ speed 2 %; flame temperature 1 % (complete combustion) and ±15 K (equilibrium) |
| `chem_reactor_heat_interface` | Reactor Time History (closed constant-volume air reactor, 800 K, 5 bar, 1 L, frozen composition) on the heat interface of a thermal mass | m·u(T_g0) + C·T_w0 = m·u(T_f) + C·T_f; gas heat lost = node heat gained; Y_O2 = 32 / (32 + 3.76·28.014) = 0.2330; start heat flow h·A·(T_w − T_g) | 2e-3 (energy bookkeeping); 1 % (final temperature); 10 % (start heat flow); 2e-3 (mass fraction); skipped without Cantera |
| `stirred_reactor_energy_balance` | hydrogen–air perfectly stirred reactor (Cantera GRI-Mech, gas part of `cfd_chem_reactor_wall_3d`) with a wall at fixed temperature | ṁ·(h_burned(T) − h_feed) + h·A·(T − T_w) = 0; enthalpy flow out = −wall heat flow; heat release rate = ṁ·y_H2·LHV | 1.5 % (reactor temperature); 5 % (wall heat); 0.95 … 1.02 (heat release rate / ṁ·y_H2·LHV); 3 % (enthalpy flow); 1 % (outflow temperature); skipped without Cantera |
| `gas_cylinder_motoring` | motored cylinder | CR^γ, zero net work | 5 % (pressure ratio); IMEP < 0.05 bar; 1 % (end pressure) |
| `gas_fuel_air_otto` | fuel–air Otto cycle | W = m·[e_u(T1) − e_u(T2) + e_b(T3) − e_b(T4)] | 2 % (work, peak temperature) |
| `gas_spring_piston_frequency` | gas spring on a Chrono piston | ω = √(γ·p·A²/(m·V)) | 2 % |
| `gas_engine_3d` | 3D slider-crank engine vs 0D kinematics | same cylinder pressure | 5 % (peak pressure, IMEP, swept volume); peak angle ±3° |
| `gas_engine_single` | single-cylinder SI engine example | plausible IMEP, efficiency, peak pressure | IMEP 5–14 bar; efficiency 0.25–Otto; power 8–20 kW; peak pressure 30–90 bar |
| `gas_hcci` | HCCI example | auto-ignition with GRI-Mech 3.0 | peak temperature > 1500 K; IMEP 0–12 bar; peak pressure 55–200 bar |
| `gas_turbojet` | turbojet on a thrust stand | pressure ratio and thrust of a small turbojet | speed 5e4–2e5 rpm, steady within 3 %; thrust 50–400 N; load cell 5 %; mass flow 5 % |
| `gas_turbojet_power_balance` | turbojet spool power balance | P_turbine = P_compressor | 3 % |
| `gas_rde` | rotating detonation engine | wave at the Chapman–Jouguet speed | CJ 1800–2300 m/s; wave speed 0.7–1.3 × CJ; peak > 1 MPa |
| `industry_demos_gas_ref` | engine cooling, micro-turbine genset, cold room | headline energy balances | 5 % (heat balances); 3 % (turbine power); 5 % (room energy); coolant 330–380 K |
| `industry_demos_mech` | wind turbine, elevator hoist, washing machine | two-inertia frequency, torque balance, forced response (within 3 %) | 3 % (frequency, torques); 2 % (tub amplitude); 1e-4 m (car drift on the brake) |
| `turbine_power_balances_the_shaft_and_the_enthalpy_flows` | `gas_turbine` on a Chrono shaft: choked flow, efficiency island, P = ṁ·η·Δh_s, shaft energy and J·ω·α = P, reservoir enthalpy flows add up to P | choked nozzle flow; component island; first law | 3e-3 ṁ, 1e-3 η, 5e-3 P, 1e-2 energy balances (torque exchanged once per step) *(not yet verified by a run)* |
| `compressor_power_is_the_enthalpy_rise_and_the_load_of_the_shaft` | `gas_compressor` on a speed-held shaft: P = ṁΔh, motor torque > 0 and torque·ω = P, PR, φ and η island | first law with NASA polynomials; component formulas | 5e-3 P, 2e-3 τ·ω, 1e-3 PR, φ, η *(not yet verified by a run)* |
| `compressor_temperature_ratio_follows_reported_pressure_ratio_and_efficiency` | Plenum T2 from T1 + Δh_s(PR)/η — **expected to fail**: the delivered rise loses ¼ρv\|v\| of duct dynamic head, so the reported (PR, η) under-predicts T2/T1 by 2.4 % | isentropic-efficiency definition at the delivered PR | 5e-3 *(not yet verified by a run)* |
| `quarter_wave_branch_blocks_the_duct_at_c_over_4l` | Transmission-loss notches of a closed side branch at c/(4L) and 3c/(4L); half the length doubles f | quarter-wave side branch (Kinsler) | 1.5 % frequency (viscothermal shift), TL > 20 dB *(not yet verified by a run)* |
| `helmholtz_frequency_with_and_without_neck_end_corrections` | `gas_helmholtz` ringing with and without the 1.46·r neck end correction, finite receiver | f = c/(2π)·√(A/L_eff·(1/V + 1/V_R)) | 2 % each, 1.5 % on f_off/f_on = √(L_eff/L) *(not yet verified by a run)* |
| `throttle_area_and_mass_flow_follow_the_plate_geometry` | Butterfly throttle area, plate angle, subsonic and choked flow at 0–100 % | A = (πd²/4)(1 − cos θ/cos θ0) + bypass; ṁ = C_d·A·p0/√(RT)·ψ | 1e-6 geometry, 3e-3 ṁ *(not yet verified by a run)* |
| `cam_valve_follows_the_profile_and_check_valve_blocks_reverse_flow` | Valve opening over the Chrono crank angle (choked, triangular cam, 2 cycles) and the check option | ṁ = f(θ)·ṁ_choked; check valve blocks reverse flow | 3 % of full flow (1.2° per step), 0.3 % reverse flow *(not yet verified by a run)* |
| `volume_velocity_source_fills_a_closed_volume_exponentially` | `gas_source` (ρq at node enthalpy) into a rigid volume: m, p, T growth | m ∝ e^(qt/V), p ∝ e^(γqt/V), T ∝ e^((γ−1)qt/V) | 1e-3 m, 3e-3 p and T *(not yet verified by a run)* |
| `injector_fills_a_closed_volume_with_the_energy_balance_of_its_stream` | CO2 at 400 K injected into air in a rigid volume: mass, X_CO2, T, p | U_end = U_air + m_inj·h_CO2(400 K) | 1e-3 T, p, X_CO2; 1e-6 mass *(not yet verified by a run)* |
| `duct_fill_through_the_injector_slot_follows_the_choked_rate_and_first_law` | `gas_duct` fed through its injector slot from a plenum: choked rate and closed-volume T, p | choked flow; m·e(T) = m0·e0 + ṁt·h | 2e-3 *(not yet verified by a run)* |
| `microphone_radiates_a_monopole_with_the_1_over_r_law_ground_image_and_delay` | `gas_mic` monopole amplitude, 1/r law, half-space factor 2, retarded time | p = ρ0·q̇(t − r/c)/(4πr) | 1 % amplitude, 0.5 % ratios, 0.02 ms relative delay *(not yet verified by a run)* |
| `motored_cylinder_shaft_energy_is_the_pv_work_and_balances_heat_loss_and_internal_energy` | Motored `gas_cylinder` on a held crank shaft over one cycle: motor energy = −∮p dV = Q_loss + ΔU | first law of the closed charge | 1 % of the compression work, 3 % of E_motor *(not yet verified by a run)* |
| `ecu_fuel_command_pulse_width_and_pulse_timing_follow_speed_density_and_the_injector_rate` | ECU speed-density fuel, injector pulse width, pulse start / end in crank angle, dose per pulse, spark advance link | m_f from speed density; pulse = m/ṁ·ω ending at EOI | 1e-3 fuel, 1e-6 width, 1° timing, 1.5 % dose *(not yet verified by a run)* |
| `spark_advance_moves_ca50_one_for_one_and_imep_peaks_at_mbt` | Spark sweep (6 cases): CA50 shifts 10° per 10°, peak pressure rises, IMEP maximum with CA50 5–13° ATDC at MBT | Heywood ch. 9 trends | 1° CA50 shift, strict monotonic trends, MBT window *(not yet verified by a run)* |
| `methane_air_equilibrium_flame_temperature_curve_matches_textbook_and_conserves_elements_and_energy` | `chem_equilibrium` CH4–air HP sweep: T_ad(φ = 1), T_max, unimodal, H/C and O/N balance, enthalpy closure (needs Cantera) | Turns: 2226 K, max ≈ 2230 K near φ = 1.05 | ±10 K, 2e-4 element ratios, 200 J/kg *(not yet verified by a run)* |
| `frozen_air_properties_match_the_tables_and_thermodynamic_identities` | `chem_properties` frozen air 300–1000 K vs the ideal-gas table and identities | Çengel Table A-2(b), a(300 K) = 347.2 m/s, ideal-gas relations | 0.5 % c_p, 0.3 % γ and a, 1e-6 identities *(not yet verified by a run)* |
| `air_transport_properties_match_the_table_and_the_prandtl_identity` | `chem_transport` air μ, λ, Pr vs table, ν/α = Pr, μ ∝ T^0.7 (needs Cantera) | Incropera Table A.4 | 2 % μ, 5 % λ and Pr, 1e-6 identity *(not yet verified by a run)* |
| `ignition_study_reactor_and_equilibrium_agree` | H2–air at 1100 K: `chem_ignition` vs `chem_reactor` delay, CV < CP, reactor end temperature vs HP equilibrium (needs Cantera) | same ignition criterion; enthalpy conservation | 2 % delay, 0.5 K *(not yet verified by a run)* |

**Valve trains (`--test valvetrain`)**

| Test file | What | Reference | Tolerance |
|---|---|---|---|
| `valve_lift_and_force_follow_the_rocker_ratio` | Quasi-static cam at 60 rpm, rocker ratio 1.6 and 1.0: lift = r·h_cam, F_in = r·F_tip | lever kinematics, moment balance | 0.02 mm; 1 % *(not yet verified by a run)* |
| `pushrod_compression_and_buckling_load` | Pushrod compression = F/(EA/L) (17 884 N/mm); utilization × π²EI/L² = peak force | k = EA/L, Euler P_cr = 3847 N | 0.5 % *(not yet verified by a run)* |
| `gas_force_loads_the_seat_and_opens_the_valve_on_the_spring` | Gas force Δp·A below the preload: seat force F0 − ΔpA; above it: static lift (ΔpA − F0)/k and ringing at the damped natural frequency | static equilibrium, damped SDOF with m_eff = m_v + m_s/3 | 0.2 % static, 1 % half period *(not yet verified by a run)* |
| `actuator_force_is_the_pressure_difference_times_the_piston_area` | Camless actuator: force (p_s − p_r)·A, chamber at supply pressure, lift (F − F0)/k, then closes and drains | hydraulic piston against a linear spring | 0.5 % *(not yet verified by a run)* |
| `camshaft_work_to_peak_lift_is_the_spring_energy` | ∫T·ω dt from base circle to peak lift = F0·x + ½kx² | energy balance of a quasi-static train | 1 % *(not yet verified by a run)* |
| `camshaft_kinetic_energy_loss_is_the_cam_work` | Free Chrono camshaft driving one valve train: ½J(ω0² − ω²) = ∫T·ω dt at every sample | rigid-rotor power balance (cam torque ↔ Chrono shaft link) | 3 % of the largest energy exchanged *(not yet verified by a run)* |

**CFD (skipped without `omp-lbm` and a compute device)**

| Test file | What | Reference | Tolerance |
|---|---|---|---|
| `cfd_cylinder_strouhal` | cylinder at Re = 100 (tunnel of the example, 1/16 blockage; 2D and 3D lattice): grid convergence with interpolated walls at 16 / 24 / 32 cells/D, unconfined run in a 64 D tunnel, staircase walls, the default refinement box, D3Q27 against D2Q9 | grid-converged St = 0.1700, C_d = 1.405 (32 cells/D); unconfined band St 0.1624–0.1661, C_d 1.3698–1.3894 (Behr et al., *Comput. Methods Appl. Mech. Eng.* 123, 1995, A = 24 … 32 D); box at 16 cells/D = 32 cells/D everywhere | St 1.5 / 1 / 1 %, C_d 2 / 1.5 / 1.5 % (16 / 24 / 32 cells/D; observed ≤ 0.6 % and 0.9 %); unconfined band widened by 1.5 % (observed St 0.1667, C_d 1.3745); staircase St 3 %, C_d 6 % (observed +3.5 % at 16 cells/D); box vs uniform 32 cells/D: St 0.5 %, C_d 0.3 % (observed −0.13 %, −0.03 %); 2D vs 3D lattice 0.3 % (observed 1e-4) |
| `cfd_free_decay_added_mass` | spring-mounted cylinder in still air | f_n·√(m/(m + m_a)) ≈ 2.38 Hz | frequency 5 %; initial amplitude < 4 mm; amplitude falls below 0.8× |
| `cfd_natural_convection` | heated cylinder (D = 10 mm, 30 K, Ra ≈ 3100), correlation body and resolved body (20 cells across) | Churchill–Chu (correlation body); Morgan Nu = 0.850·Ra^0.188 (resolved, converges from above: h 11.38 and 10.39 W/(m²·K) at 20 and 40 cells/D, Morgan 9.9) | correlation h within 0.2 % of Churchill–Chu, approach temperature rise < 0.3 K; resolved h 0.95–1.20 × Morgan; plume rises > 0.02 m/s |
| `cfd_actuator_disk_momentum` | hovering propeller | v_i = √(T/(2ρA)) | inflow within 15 % of momentum theory; thrust 2–4.5 N; figure of merit 0.4–0.95 |
| `cfd_buoyancy_still_water` | bodies in still water | buoyancy ρ·g·V; a = g/3 | buoyancy 0.2 %; flow force < 2 % of buoyancy; pressure difference 1 %; sinking velocity 5 % and not faster than g·t/3 (measured −3.9 %, −3.1 % with a following domain, 20 cells across the radius; the viscous history force accounts for ≈ −4.1 %) |
| `cfd_conduction_shape_factor` | conduction from a cylinder in a box | Q' = 2π·k·ΔT/ln(1.08·W/D) | 5 % (steady to 1 %) |
| `cfd_sphere_stokes_drag` | creeping flow past a fixed sphere (Re = 0.03, 12 cells across, 8 D far-field box) | F = 3πμDU·(1 + 3Re/16)·K (Oseen, Haberman–Sayre wall factor of the equal-volume sphere) | 3 % (measured −1.9 %) |
| `cfd_motor_drives_rotor` | DC motor spinning an actuator-disk propeller | k·i = Q(ω); V·i = Q·ω + R·i² | 3 % |
| `cfd_moving_vs_fixed_cylinder` | Galilean invariance at Re = 40 (three lattices with their default refinement boxes; the box of the moving cylinder follows it over 30 diameters) | same mean drag; C_d ≈ 1.5–1.6 (Tritton 1959; Dennis & Chang 1970) | fixed C_d 1.4–1.9 (measured 1.653); moving within 3 % (measured −1.7 %; −7.9 % before the re-placements were made conservative); followed within 2 % (measured −0.2 %) |
| `cfd_viv_lock_in` | vortex-induced vibration of the spring-mounted cylinder example (Re = 100, m* = 10, ζ = 0.01, U* = 6; default refinement box, which follows the cylinder) | lock-in f/f_n ≈ 1; grid-converged A/D = 0.412 of this model (interpolated walls, 16 / 24 / 32 cells/D: 0.397 / 0.405 / 0.408, second order); 2D laminar computations A/D about 0.5–0.6 at the peak (Prasanth & Mittal 2008; Placzek, Sigrist & Hamdouni 2009) | A/D within 6 % of 0.412 (measured −3.8 %) and inside 0.35–0.62; f/f_n 2 % (measured −0.3 %); mean C_d > 1.8 (measured 1.91) |
| `cfd_moving_body_mass_conservation` | re-voxelized cylinder moving through a closed periodic box (helper protocol; revox 1 and 4, crossing a periodic face) | pool (fluid + DDFs inside solid cells) and fluid-cell mass and momentum balance | pool mass < 0.02 (measured ≤ 0.002), pool momentum vs force impulse 0.1 % (measured 0.002 %); fluid cells < 0.01 per cell travelled and 1 % (measured ≤ 0.002 and ≤ 0.7 %) |
| `cfd_moving_body_wall_intact` | the cylinder moving along a no-slip wall | wall cells intact | solid cells unchanged within 10 % of the body (measured 818 → 818, before 818 → 698) |
| `cfd_moving_body_adiabatic_heat_pool` | adiabatic cylinder moving through warm fluid (thermal lattice) | heat pool and fluid heat balance, temperature bounds | heat pool < 0.05 (measured +0.003), fluid heat 2 % (measured 0.4 %), T within 0.95 … 1.5 (measured 0.98 … 1.11) |
| `cfd_moving_bodies_shared_marker_cells` | five moving bodies, two of which share a marker and a velocity with overlapping bounding boxes | solid cells = staircase of the five circles at their current positions; pool momentum balance | within 2 cells (measured 0 off, 1002 … 1040 cells; before 24 missing at the start), pool momentum 0.1 % (measured 0.0014 %, before +61 %) |
| `cfd_rotor_yaw_reaction` | yaw reaction of a propeller on its mount | I_zz·dω_z/dt = −Q | 5 % |
| `cfd_rotor_noise_gutin` | tonal rotor noise of the propeller example (10 × 4.5 in, 2 blades, 6000 rpm, actuator disk) | rotor Gutin channel = Gutin formula with the reported thrust and torque; blade-element FW-H level near Gutin; efficiency 0 at J = 0; power loading T/P | 0.05 dB (Gutin channel); 3 dB (FW-H against Gutin); > 12 dB fall to BPF2; 1e-6 (power loading); skipped without `omp-lbm` |
| `cfd_rotor_wbm_tones` | rotor tones as the source of a wave based acoustic model (rigid sphere, free field and rigid floor); rotor tones given directly, no CFD run | wave based level = direct FW-H level at the four blade passing harmonics; axis > 40 dB below 100°; BPF1 at 1 m, 100° = Gutin 57.6 dB; a thin plate model is refused with a memory estimate | 0.5 dB; 40 dB; 2 dB |
| `cfd_species_inlet_balance` | CFD Gas Inlet (0.2 g/s CO2 / H2O / O2 / N2, 600 K) in a 3D duct cross-flow with transported species and a passive temperature | species mass flows out of the box = ṁ·Y_k; heat flow out = ṁ·(h(600 K) − h(T0)) = 66.5 W | 2 % (balances); skipped without `omp-lbm` |
| `cfd_reaction_plug_flow` | global one-step hydrogen reaction in the lattice (plug flow, Da = 1.05) | isothermal conversion 1 − e^(−Da) = 0.650; adiabatic conversion 0.806 (plug-flow ODE); heat release = heat out = 10.27 W; H2 burned = −H2 out, H2O = 8.936 × H2 burned | 0.01 (conversion); 2 % (balances); skipped without `omp-lbm` |
| `cfd_inlet_gas_network_balance` | Gas network → `cfd_inlet`: mass, enthalpy and composition arrive and leave through the outlet | ṁ = injector flow; ṁ·(h(600 K) − h(T0)); Y_CO2 = 0.4024 | 1 % / 0.5 % / 1 % / 0.1 %, 2 % on the outflow *(not yet verified by a run)* |
| `cfd_body_heat_node_energy_conservation` | Resolved-heat `cfd_body` ↔ thermal node: node heat paid + pending = fluid heat content = ∫Q dt; sign | energy conservation in a closed periodic box | 3 % / 4 % of the transferred heat *(not yet verified by a run)* |
| `cfd_rotor_shaft_torque_balance` | `cfd_rotor` ↔ Chrono shaft: angular impulse, energy, steady torque balance, P = Q·ω | Jω = τt − ∫Q dt; ½Jω² = ∫τω dt − ∫P dt | 2 % / 3 % / 3 % / 1e-6 *(not yet verified by a run)* |
| `cfd_body_force_impulse_on_rigid_body` | `cfd_body` force reaches the rigid body: m·v_x = ∫F_x dt | Newton's second / third law at the interface | 3 % *(not yet verified by a run)* |
| `cfd_refine_defaults_and_warning` | grid refinement options of `cfd_domain`, `cfd_body`, `cfd_rotor`, `cfd_probe`; probe sampling and subgrid defaults; model-check rules (no run for the first three) | defaults `refine` on, target 40, margin 0.5, budget 2, per-object 'Domain setting', 'Interpolated', 'Automatic' | exact; one warning when `refine` is off, one error per negative number (0 allowed); the runs of a body, probe and rotor with each choice finish with finite drag |
| `cfd_refine_moving_body` | refinement box around a cylinder that coasts at 0.06 m/s (D = 16 cells, 96 cells/s): a fixed box sized by 'Refinement travel', a box that follows the body (automatic travel), and what the run log says when either can no longer hold the body | fixed box 2·(8 + L/Δx + 8) cells (L = 30 mm: 128 cells); following box 2·(8 + 8) = 32 cells, one shift per cell of path (144 in 1.5 s); a following box stops 4 cells from a far-field face (body 20 cells from it, 2.125 s); 'refinement levels' falls from 1 to 0 when the body is within 3 cells of the box face | boxes within 4 cells of the formula; level kept to the end for L = 30 mm and for the following box (shifts within 2 of 144, measured 144); stop line between 2.0 and 2.2 s (measured 2.135 s) and one switch-off line after it; with L = 5 mm one run-log warning near 0.14 s (limits 0.12–0.2 s); 'No refinement' sends no box |
| `cfd_free_slip_faces` | 'Free-slip walls' of the fluid domain (symmetry planes): a uniform stream between two free-slip faces (2D, 160 × 40 cells) and along the edge of two (3D, 32³ cells); a cylinder at Re = 20 in a box 16 D high with free-slip against far-field lateral faces; the same cylinder cut in half by a free-slip plane; model check | the stream stays uniform up to the face (no boundary layer; a no-slip wall gives δ ≈ 5·√(ν·x/U), more than the half height); C_d ≈ 2.0–2.1 at Re = 20 unbounded (Tritton 1959; Dennis & Chang 1970), more with the blockage D/H = 1/16, and the two lateral conditions differ by a fraction of it; the half domain is the mirror problem, so the half cylinder has half the drag | speed 2.5 cells from the face and on the centreline within 0.1 % of U (measured +0.0005 %), 3D edge within 0.1 % (measured −0.02 %), cross flow below 0.1 % of U; near a no-slip wall below 0.8 U (measured 0.28 U); C_d inside 1.9–2.4 and within 1 % of each other (measured 2.208 and 2.201, 0.28 %); twice the half cylinder's drag within 1e-4 of the whole cylinder's (measured 4e-8); free surface or several devices with free-slip faces: one error each |
| `cfd_channel_startup_ramp` | automatic startup ramp of a channel with a velocity inlet and a pressure outlet (160 × 40 cells), a quarter-wave resonator with the period T = 4·L/c_s | ramp of two periods (the quintic smooth step leaves 0.029 of the mode after two periods, 0.46 after one); capped at a tenth of the run; one model-check warning with the ramp off | ramp 2·T within 1 % (measured 1.8475 s); one cap line in a 2 s run; ringing below 0.15 of the impulsive start (measured 0.055); centreline speed 1.5·U_mean within 2 % |
| `cfd_probe_sampling_poiseuille` | `probe_sampling` in body-force driven plane Poiseuille flow at τ = 0.933 (lattice profile exact at the cell centres), 16 and 32 rows | parabola 4·U_cl·s(1 − s), U_cl = 1.5 U_mean; closed-form chord error 0.64·U_cl/n² | interpolated error 2.5e-3 and 6.4e-4 U_cl, second order (nearest cell 2.9e-2 and 1.5e-2, first order); at a cell centre both modes agree to 1e-6 U_cl; interpolated error below nearest |
| `cfd_subgrid_option` | `subgrid` Automatic / On / Off: run-log line for 2D and 3D at cell Reynolds numbers 6, 15 and 60; Poiseuille flow with and without the model; model check | Smagorinsky–Lilly closed form: centre velocity 0.98 % lower with the model (Hou et al. 1996 constant C_s = 0.1) | Automatic = Off to 1e-6 in 3D at cell Reynolds number 6; 3D = 2D channel 5e-4; model lowers the centre velocity by 0.98 % ± 0.25 points (observed −0.92 % in 3D, −0.96 % in 2D); warning for Off only at τ − 1/2 < 0.005 |
| `cfd_wall_option_per_object` | per-object 'Wall' of `cfd_body` and `cfd_rotor` against the domain switch `precise_walls`; two cylinders in one domain; resolved-blade rotor | link counts (0 for a staircase object, 156 per cylinder) and drag of the precise and staircase walls (1.2496 against 1.3041, 4.2 % apart) | a model that must reproduce another within 1e-3; each cylinder within 0.5 % of the run with its own wall mode; domain switch off wins with a warning; rotor 7535 links by default, 0 for the staircase |
| `cfd_split_matches_single` | 2D cylinder flow on one domain and on two sub-domains of one GPU (`devices` "0,0") | identical results | drag, lift, wake velocity and pressure, maximum speed within 1e-5 |
| `cfd_correlation_body_heat_balance` | correlation-cooled cylinder (D = 18 mm) on a thermal mass heated by 2 W in a 2D air channel (0.3 m/s) | first law: P·dt − C·dT = ∫Q dt; heat flow out of the box = heat flow of the body; node excess = P/(h·A) | 1 % (node balance); 5 % (outflow vs body); 3 % (steady heat flow vs source); 5 % (node excess) |
| `cfd_added_mass_warning` | added-mass instability warning of the staggered coupling: spring-mounted cylinder at mass ratio 0.3, 10 and with 8 coupling iterations | added mass ρπR² per unit span (Causin, Gerbeau & Nobile, *Comput. Methods Appl. Mech. Eng.* 194, 2005) | estimate 2 % of ρπR²/m; warning at mass ratio 0.3, none at 10, a note with 8 iterations |
| `cfd_strong_coupling_light_cylinder` | spring-mounted cylinder three times lighter than the air it displaces (detailed coupling, strong coupling with Aitken relaxation) | Stokes 1851: f_d ≈ 0.89 Hz in the continuum, 0.83 Hz at 16 cells across (measured 0.81 Hz) | frequency 0.74–0.95 Hz; amplitude < 2 mm in the first second and decaying; mean coupling iterations ≤ 5 |
| `cfd_strong_coupling_matches_staggered` | heavy spring-mounted cylinder (mass ratio 10), strong against staggered coupling, free decay | same frequency; decay rate difference = added-mass lag damping m_a·Δt·ω²/(2(m_s + m_a)) | frequency 1 %; decay-rate difference 10 % of that (observed 1.2 %); mean coupling iterations ≤ 3 |
| `cfd_enclosed_fluid_momentum_conservation` | free neutrally buoyant immersed-boundary cylinder in a periodic 96 × 96 box (helper protocol, also across a periodic face) | m_s·v + M_pool − P_enc constant (Kempe & Fröhlich, *J. Comput. Phys.* 231, 2012) | 1e-4 relative (observed ≤ 1.3e-5) |
| `cfd_enclosed_fluid_neutral_cylinder` | neutrally buoyant spring-mounted cylinder with detailed coupling and enclosed-fluid momentum | stable; oscillation frequency of a cylinder in a viscous fluid (Stokes 1851: 1.48 Hz damped; 1.41 Hz expected for the diffuse boundary, measured 1.35 Hz) | amplitude < 1.5 mm in the first second and decaying |
| `cfd_flexible_beam_fsi_static_load` | clamped plate across a 2D air stream (detailed coupling, mean over 3 … 6 s) | clamp reaction = −drag; tip deflection of a cantilever under uniform load F·L³/(8·E·I) | clamp 0.2 % (measured 0.06 %); tip 5 % (measured −3.1 %); linear range δ/L < 5e-3 |
| `cfd_flex_load_transfer_conservation` | marker forces to the nodes of a flexible FE part (cube in hydrostatic pressure, arbitrary traction, rectangular beam; no GPU) | force and moment preserved; Archimedes buoyancy ρ·g·V | 1e-10 relative |
| `cfd_flex_examples_model_check` | the flag and flexible-wing examples: wiring of the flexible part, body and domain; model check (no GPU) | detailed coupling applies, lattice dimension matches, free surface off | no model-check error or coupling warning |
| `cfd_frozen_flow_thermal` | frozen flow after 0.6 s with the cylinder wall stepped from 300 to 350 K (2D, Re_D = 1.25) | velocity stays stationary; maximum principle; forced convection with the unfrozen flow as reference | velocity change < 1e-5 m/s; wake warms by > 5 K inside [T₀ − 0.1, T_wall + 0.1]; ΔT within 5 % of the unfrozen run |
| `cfd_fs_hydrostatic_rest` | free-surface tank at rest (2D, σ = 0) | Δp = ρ·g·Δy | 5 %; residual lattice velocity < 1e-4; mass 1e-5 |
| `cfd_fs_laplace_droplet` | free-surface 2D droplet (R = 14 mm = 14 cells, σ = 0.05 N/m, no gravity) | Young–Laplace Δp = σ/R = 3.57 Pa | 5 %; spurious lattice velocity < 5e-4; mass 1e-5 |
| `cfd_fs_capillary_wave` | standing capillary wave (λ = 64 mm, 128 cells per wavelength, A = 2.5 mm, ν = 1.5e-4 m²/s) | Prosperetti (1981) damped frequency 30.02 rad/s (Lamb 1932 inviscid 30.46 rad/s) | 4 %; mass 1e-5 |
| `cfd_fs_dam_break_front` | dam break of water (H/a = 2, a = 57.15 mm; 3D periodic slab, 48 cells across the column) | surge front X/a = 1.45 / 2.65 / 3.28 at τ = 1 / 2 / 2.5 (Martin & Moyce, *Phil. Trans. R. Soc. A* 244, 1952) | 12 %; front advances monotonically; mass 1e-4 |
| `cfd_fs_mass_conservation` | sloshing and wave collapse in a 64 × 48 free-surface tank, one domain and two sub-domains | conservation of liquid mass; single = split | mass 1e-5; single against split 1e-4 |
| `cfd_vof_fe_wall_pressure_force` | free-surface wall pressure mapped to FE nodal loads (vertical wall of 2 m water depth, sample scaling, closed cubes; no GPU) | F = ρ·g·h²·w/2 = 19620 N; zero net force of a closed cube in uniform pressure; buoyancy ρ·g·V | 1e-4 relative (peak pressure 2 %) |
| `cfd_vof_fe_hydrostatic_wall_load` | water column of 0.10 m on an aluminium FE slab (floor of a free-surface tank) | slab load ρ·g·h·A = 39.2 N, wall pressure ρ·g·h = 979 Pa | force 6 %; peak pressure 8 %; clamp reaction 10 % |
| `cfd_vof_floating_body_stability` | re-voxelized floating body in a free-surface tank at 4 ms and 0.5 ms steps, ν = 0.003 (damped pressure modes, added-mass partitioning) | bounded force oscillation (Dellar, *Phys. Rev. E* 64, 2001; Banks, Henshaw, Schwendeman & Tang, *J. Comput. Phys.* 330, 2017) | period-2 force below 4 cell forces; oscillation does not grow by more than 1.25 ×; force deviation < 25 % of the weight |
| `cfd_slosh_tank_reaction` | half-filled sloshing tank on a spring rail (0.5 kg, 40 N/m) | linear potential-flow model with the impulsive mass and the first three modes (Housner 1957; Abramson 1966); Newton impulse balance | tank position 3 % of its peak (observed 1.25 %); wall impulse 15 % of its peak (observed 9.8 %); impulse balance 3 % |
| `cfd_rheology_contact_and_wave` | Carreau–Yasuda shear-thinning duct; contact angle 45° against 135° with a wave maker; floating body (2 way) | Newtonian Poiseuille 1.5·U_mean, 0.75·U_cl at H/4, Δp = 12·μ·U·Δx/H²; exact 1D Carreau–Yasuda profile | 5 % (Newtonian); 8 % (Carreau–Yasuda centre speed); meniscus higher at 45° than at 135° |
| `cfd_porous_darcy_forchheimer` | porous slab (K = 4e-3 m², C₂ = 5 1/m) and axial fan zone in a 2D channel | Δp = ρ·ν·U·L/K + ρ·C₂·U²·L (Darcy 1856; Forchheimer 1901); fan curve Δp₀ − k·U² | 5 % (both); Δp > 1.3 × the Darcy part |
| `cfd_probe_pair_hydrostatic` | pressure difference of a probe pair in a free-surface tank (0.11 m apart) | ρ·g·Δh = 1079 Pa counted once (not 2158 Pa) | 5 % |
| `cfd_species_danckwerts_inflow` | dilute hydrogen plug-flow reactor with large diffusivity (Pe = 3.92, Da = 2.058) | axial-dispersion reactor with Danckwerts boundary conditions (Danckwerts 1953; Wehner & Wilhelm 1956): conversion 0.7919 | 1.5 % (hydrogen burned); 0.01 (conversions) |
| `cfd_reaction_competing_fuels` | methane and hydrogen competing for too little oxygen (isothermal 1100 K plug flow) | all O₂ burns: 3.989·CH₄ + 7.936·H₂ burned = O₂ in; result independent of the order of the fuels | 2 % (balances, 3 % for CO₂); 0.2 % (order of the fuels) |
| `cfd_gas_inlet_backflow_conservation` | gas network → CFD inlet across a pressure reversal (hot plenum, receiver, closed adiabatic box) | closed system: mass and enthalpy conserved; no flow back into the network | 5 % (forward mass: box against network) |
| `cfd_sph_liquid_network_inlet` | hydraulic network feeding an SPH liquid emitter and a CFD inlet (orifice flow) | Q = C_d·A·√(2Δp/ρ); delivered mass; back-pressure throttles the flow | SPH mass 15 %; CFD ṁ 2 %; step halving 0.5 % |
| `cfd_live_dep_mhd_fields` | live magnetic field of a 2D electromagnet braking a Hartmann channel; live electrostatic field driving dielectrophoretic drift | B_y ∝ coil current; transient channel flow with Lorentz damping rate σ·B²/ρ (series solution) | B_y 2 % (8 ×); sampled k 0.5 %; step halving 2 % (flow) and 5 % (drift) |
| `cfd_particles_momentum_balance` | two-way coupled particle in a periodic 32 × 32 box; single domain and two sub-domains | P_fluid + m_p·v = m_p·v₀ | 1 %; single against split 1e-4 |
| `cfd_particles_two_way_momentum` | 16 spheres in a closed periodic 3D box of moving fluid (CFD-DEM) | fluid momentum loss = drag impulse | 5 % (staggered lag < 2 % of the impulse) |
| `cfd_particles_passive_follow_poiseuille` | passive tracers in a periodic Poiseuille channel (Re_H = 3.75) | U_cl = 1.5·U_mean; parabolic profile | 5 % (centreline); 3 % (tracers); tracers do not perturb the fluid (1e-6) |
| `cfd_particles_stokes_settling` | two-way coupled sphere settling in a closed 3D tank | Stokes / Schiller–Naumann terminal velocity V_t ≈ 8.28e-4 m/s | 5 % |
| `cfd_particles_viz_metadata` | diameter and density of a particle set travel with the result record (older results still load) | the model's own inputs | 1e-12 relative |
| `cfd_spray_d2_law_lifetime` | droplet evaporation in quiescent dry air (no lattice) | d² = d₀² − K·t with the Spalding number (water in air at 300 K: K = 6.16e-9 m²/s); wet-bulb temperature 279.93 K | 1e-6 (lifetime); 1e-9 (d² at half life); 0.1 K and 3 % (lumped droplet) |
| `cfd_spray_droplet_d2_law_in_domain` | 30 µm water droplet at 350 K co-simulated with the lattice (d²-law) | closed-form K ≈ 8.6e-8 m²/s, lifetime ≈ 10.5 ms | 1e-3 of d₀² at mid life; evaporated at the predicted output time |
| `cfd_spray_two_way_evap` | two-way evaporating spray in a hot chamber; two-way particles with a free surface | evaporated mass enters the lattice; latent and sensible cooling; drag reaction on the gas | step halving 5 %; chamber cooler than one way; liquid mass drift < 1e-4 |
| `cfd_spray_stokes_number_limits` | droplets on a frozen velocity field: step response, tracer limit St → 0, ballistic limit, terminal settling | closed forms of the Stokes response and the stagnation flow; Schiller–Naumann drag | 1 % (step response); 1.5 % (stagnation flow); 2.5–3.6 % speed loss (ballistic); 0.5 % (settling) |
| `cfd_spray_finnie_erosion_angle` | angle dependence of the erosion model and its map (no lattice) | Finnie (1960): maximum at 16.85°, peak 0.15139; Oka et al. (2005): maximum near 31.5°, g_max = 1.488 | 0.1° / 1e-5 (Finnie); 1 % (Oka); map volume 1e-12 |
| `cfd_spray_finnie_erosion_in_domain` | 8 steel parcels hitting the floor at 30° in still air | V = m·v²·cos²α/(6·p·ψ) per parcel (Finnie 1960) | 4 % |
| `cfd_fwh_monopole_far_field` | permeable-surface Ffowcs Williams–Hawkings far field of a pulsating monopole (ka = 0.3, 1, 2.5) | p′ = ρ₀·Q̇(t − r/c₀)/(4πr) | 3e-3 relative rms |
| `cfd_fwh_dipole_far_field` | the same for a compact dipole (loading terms, ka = 1.5) | p = −∂_z[F(t − r/c₀)/(4πr)] | 3e-3 relative rms; equatorial observer below 1e-3 of the on-axis amplitude |
| `cfd_fwh_moving_monopole_doppler` | surface moving with the source at M = 0.3 | Liénard–Wiechert field (Doppler amplitude and frequency) | 3e-3 relative rms |
| `cfd_fwh_decay_and_retarded_time` | Gaussian monopole pulse at 30 m and 60 m | retarded time r/c₀; amplitude; 1/r decay | 0.15 time steps; 0.5 % (amplitude); 0.3 % (peak ratio 2) |
| `cfd_fwh_stream_causal_monopole_dipole` | causal streaming FW-H evaluator (monopole, dipole, steady loading with mean removal) | closed-form free-field solutions | 6e-3 relative rms; 4e-2 with steady loading and mean removal |
| `cfd_fwh_probe_quiescent_silent` | `cfd_probe` mode 'FW-H surface' in a quiescent 3D box | no sound | \|p′\| < 1e-4 Pa; observer channels exist |
| `cfd_model_check_rules` | model-check rules of the CFD components (no lattice run) | each bad model gives the stated issue, the valid neighbour none | text match |
| `options_cfd` | options no other test selects: eroding wall faces, lumped droplet temperature, seed region from a Geometry Asset, detailed coupling of a flexible plate, Cantera-calibrated reaction, clockwise rotor, resolved-blade models | Finnie (1960); d²-law with Spalding transfer number (Sirignano 2010); cantilever F·L³/(8·E·I); Rankine–Froude bound FM ≤ 1 | 1 % (erosion); 0.06 K (droplet temperature) |
| `pd_flutter_indicator_and_damping` | Roots rotor and scroll geometry, chamber p–V indicator diagram, flutter damping ratio (log decrement, Hilbert envelope) | exact Roots compression work; isentropic internal compression work | 1e-10 (geometry) |
| `lbm_lid_cavity_ghia` | lid-driven cavity at Re = 100, 400, 1000 (128 × 128) | Ghia, Ghia & Shin (*J. Comput. Phys.* 48, 1982), Tables I and II | 2 % of the lid speed on every centreline point (observed ≤ 1.24 %) |
| `lbm_de_vahl_davis_cavity` | differentially heated cavity (Pr = 0.71, Ra = 1e3, 1e4, 1e5) | mean Nu 1.118 / 2.243 / 4.519 (de Vahl Davis, *Int. J. Numer. Methods Fluids* 3, 1983) | 3 % (observed +0.7 / +2.0 / +2.2 %); heat balance 1 % |
| `rayleigh_benard_onset` | onset of Rayleigh–Bénard convection between rigid isothermal plates (periodic box of width 2H) | Ra_c = 1707.76 (Pellew & Southwell 1940; Chandrasekhar 1961); 1707.94 in the box | 3 % |
| `lbm_hartmann_mhd` | Hartmann channel at Ha = 5 and 10 (short-circuit and insulated side walls) | u(y) = u₀[1 − cosh(Ha·y/L)/cosh Ha]; Hartmann pressure-drop law (Hartmann 1937) | profile 1.5 % L₂ (short-circuit), 2.5 % (insulated); pressure drop 1.5 % / 2.5 % |
| `lbm_dep_particle_drift` | dielectrophoretic Stokes drift of a particle in a quiescent box (passive and two-way, positive and negative DEP) | v = F_DEP/(6πμr) (Pohl 1978; Jones 1995) | 1e-4 (passive); 6 % (two-way) |
| `womersley_channel` | oscillating pressure-gradient channel flow at α = 2.5 and 5 (finite-volume and lattice solvers) | Womersley (1955) profile, Û(y) = (G/iω)[1 − cosh(α√i·y/h)/cosh(α√i)] | 2 % amplitude; 2° phase |
| `schaefer_turek_2d1` | benchmark 2D-1 (Re = 20): finite-volume solver, `fvm_flow_2d` component and lattice (parabolic inlet, 20 and 40 cells/D, 20 cells/D with the default box) | C_D 5.5795, C_L 0.01062, Δp 0.1175 Pa (Schäfer & Turek 1996; John & Matthies 2001) | lattice 40 cells/D: C_D 1.2 %, C_L 2 %, Δp 1.5 % (observed +0.5, −0.1, −0.1 %); 20 cells/D: 2 / 6 / 3.5 % (observed +1.1 %, with the box +0.6 %); finite volume 1.5 % |
| `schaefer_turek_2d2` | benchmark 2D-2 (Re = 100) unsteady shedding: lattice (40 cells/D, immersed-boundary cylinder) and finite-volume solver | C_D,max 3.23, C_L,max 1.00, St 0.300 (Schäfer & Turek 1996) | 5 % |
| `turek_hron_csm_fsi` | Turek–Hron (2006) structure tests CSM1–3, CFD1, FSI1 and FSI3 | CSM1 tip u_y −66.10 mm; CSM3 frequency 1.0995 Hz; CFD1 drag 14.29 N/m; FSI3 tip frequency 10.9 Hz (x) / 5.3 Hz (y) | 2 % (CSM); 5 % (CFD1, FSI1; 15 % on the 0.0227 mm tip u_x); 10 % (FSI3) |

**Optimization, surrogates, AD and Monte Carlo UQ (`--test opt`)**

| Test file | What | Reference | Tolerance |
|---|---|---|---|
| `opt_analytic_benchmarks` | Branin-Hoo (`BayesianOpt`, `CmaEs`), Rosenbrock 2D/4D/10D (`LbfgsB`, `Bobyqa`, `NelderMead`), constrained quadratic, ZDT1 (`Nsga2`) | exact minima $f^* = 0.397887$ (Branin), $0$ (Rosenbrock), $2$ at $(1, 1)$ (KKT); ZDT1 HV $= 0.876667$ | 0.01 (Branin BO), 1e-4 (Branin CMA-ES); 1e-8 (10D L-BFGS-B), 1e-3 (BOBYQA), 1e-4 (NM); HV $> 0.85$ |
| `opt_kpi_and_runner` | `MeasurementExpr` units/NaNs/spectra/constraints, `CaseSetup::with_overrides`, `validate`, `EvalMode::KpiOnly` vs `Full`, Chrono spring-mass opt & RDO | closed-form values, exact `Full` trajectories & metrics, RDO target $k^* \approx 3270$ N/m | 1e-12 (KPI & `KpiOnly` vs `Full`); $k \in [2500, 4500]$ N/m, $\mu + 2\sigma < 0.01$ |
| `mc_copula_and_surrogate_uq` | Gaussian/Nataf copula & PSD repair, Clopper–Pearson 95% CI, Hasofer–Lind $\beta$, $C_p/C_{pk}$, percentile bands, `Pce`/`GpMatern52` MC vs direct MC | Kruskal Spearman $\rho_S = \frac{6}{\pi}\arcsin(R/2)$, `beta_inc`, exact bands, analytic $T_j = T_{\text{amb}} + I^2 R R_{\text{th}}$ | 0.03 (copula $\rho_S$), 1e-10 (Nataf / CI / $\beta$), 0.01 ($C_p/C_{pk}$), 0.05 (PCE quantiles), 0.5 (GP quantiles) |
| `mc_ishigami_sobol` | Ishigami function Sobol indices via degree-11 Legendre `Pce` and QMC `sobol_saltelli` | exact analytical moments ($E[f] = 3.5$) & Sobol indices ($S_1 = 0.3139$, $S_2 = 0.4424$, $S_3 = 0$, $S_{T3} = 0.2437$) | 1e-3 (PCE Sobol & mean, $Q^2 > 0.99$); 0.02 (Saltelli QMC Sobol at $N_b = 4096$) |
| `opt_pinn_and_surrogates` | `Dual64`/`DualC64`, `MlpPinn` 1D steady conduction, `RbfSurrogate` Rippa LOO & grad, Forrester `CoKriging` & `optimize_fn_multifidelity`, `screen_surrogate`, `optimize_fn_grad` 10D Rosenbrock | central FD, exact $u(x) = x(1-x)$, Forrester $f^* = -6.02074$, Rosenbrock $f^* = 0$ | 1e-9 (`Dual64`/`DualC64`), 1e-2 (`SteadyHeat1D`), 1e-8 (RBF grad), 1e-7 (`CoKriging` grad), 0.25 (MFBO), 1e-8 (10D grad) |
| `opt_pinn_examples` | `MlpPinn` damped oscillator IVP & mixed Dirichlet/Neumann conduction (`ConservationSpec::NeumannBc`), plus end-to-end runs of all 4 `pinn_*` demos | Rao damped oscillator IVP ($\omega_n = 2, \zeta = 0.25$); Incropera $T(x) = 2x - x^2$; demo validation & layout | rel. $L^2 < 0.02$ (oscillator), $L^2 < 0.01$ & $\|T'(1)\| < 0.02$ (mixed BC); finite `MlpPinn` $Q^2$ & 512 MC samples |
| `opt_wbm_adjoint_grad` | 2D WBM cavity discrete adjoint (`solve_with_adjoint`, `spl_grad_w`, `face_bc_sensitivity`, `source_sensitivity`, `spl_source_explicit`) | central FD of `SPL(p(mic))` across velocity, impedance, pressure BCs & monopole source | 1e-6 (relative error) |
| `opt_thermal_net_ad` | lumped thermal network `steady_param_grads` & `transient_param_grads` (10 backward-Euler steps) | central FD for `link_g`, `link_rad`, `link_adv`, `source_p`, `fixed_t` | 1e-8 (relative error) |
| `opt_circuit_dc_ac_ad` | nonlinear DC MNA (`Diode`) `dc_param_grads` & AC RLC `ac_solve_with_adjoint` | central FD & exact RLC phasor transfer function | 1e-8 (relative error) |
| `opt_gas_acoustic_ad` | frequency-domain viscothermal gas acoustic network (`solve_freq_adjoint`) | central FD across `duct_len`, `duct_area`, `volume`, `neck_r`, `neck_l`, `neck_area`, `source_q` | 1e-7 (relative error) |
| `opt_mcp_workflow` | 10-tool MCP loop (`define_optimization` → `run_doe` → `train_surrogate` → `screen_surrogate` → `apply_design` refusal → `promote_and_verify` → `apply_design`) & correlated PCE MC | `spring_mass_cases` equilibrium $mg/k$; DC divider $\mu = 5.0$ V, $\sigma \approx 0.2681$ V, $C_{pk} \approx 0.746$, $P_f \approx 0.0678$, $\beta \approx 1.492$ | `< MAX_OUT`; $|\mu - 5.0| < 0.08$ V, $|\sigma - 0.2681| < 0.05$ V, $S_1(V_s) > 0.70$ |

**Application, model files and tooling**

| Test file | What | Reference | Tolerance |
|---|---|---|---|
| `all_demos_are_valid` | every example | no errors; only the listed warnings | errors: none; warnings: only the listed whitelist |
| `all_demos_run` | every example runs | finite results (CFD examples with OMP_RUN_CFD=1) | ≥ 2 samples (or a curve), every value finite |
| `demo_registry_entries_are_unique` | example registry | unique ids / titles, topics, dims, physics groups | structural (unique ids, topics, dims) |
| `demo_registry_descriptions` | example descriptions | every example has a description, a physics group and components | structural |
| `demo_registry_files_are_registered` | example source files | every file in `omp-demos/src` is registered | structural |
| `json_roundtrip` | model save / load | — | exact (model equality) |
| `save_and_open_with_results` | `.ompr` files with results | — | exact (equality of channels, frames, model) |
| `legacy_models_migrate` | old files migrate | — | structural |
| `migrate_renamed_inputs` | format-0 models with the old attribute, interface and choice names | renamed keys (`t_…` → `T_…`, `port` → `node`, `block` → `housing`, `j` → `mms`, `c` → `cp`), chemistry bar → Pa, Wiebe parameters, ECU speed channel; migrating twice changes nothing | exact |
| `base64_roundtrip` | base64 helper | — | exact |
| `scientific_notation_input` | scientific-notation input of numbers | parse / print round trip | 1e-12 (parsing); exact texts |
| `time_step_limits` | time-step limits of the model check | step ≥ 1e-8 s, output interval and circuit step | exact |
| `connection_interface_choice` | automatic interface choice | clear pairs chosen, ambiguous pairs left to the user | structural (≥ 2 valid pairs) |
| `validation_refuses_bad_connections` | connections refused by the model check | — | structural |
| `model_check_unknown_attribute_suggestion` | general model-check messages: unknown attributes | warning names the component and suggests the nearest key | structural (message texts) |
| `model_check_connection_issues_name_both_ends` | general model-check messages: bad connections | both ends and the bridging kind named | structural (message texts) |
| `model_check_hints_say_how_to_fix` | general model-check messages: empty model, open probe | names and fix hints | structural (message texts) |
| `model_check_circuit_keeps_harmonic_load_warning` | general model-check messages: frequency study without a harmonic load | warning stays with a circuit next to the mechanics | structural (message texts) |
| `mcp_tools` | assistant / MCP tool layer | channel, coupling and error texts | structural (texts present) |
| `stop_run` | Stop button | transient keeps computed steps | structural (2–19 samples after a stop) |

## Schematic result views

In addition to time/FFT plots and 3D animations, the Results view provides physics-specific
interactive schematic tabs rendered directly on the model-map layout (sharing playback, pan/zoom,
hover read-outs, and click-to-plot controls): **⚡ Circuit** (voltage-colored wires, animated
current dots, switch/semiconductor states, and AC phasors) and **🌀 Motor** (stator/rotor
cross-section, dq/αβ vectors, torque–speed operating curve, and power balance — see
[`../omp-core/src/circuit/README_electrical.md`](../omp-core/src/circuit/README_electrical.md#schematic-result-views-circuit-and-motor));
**♨ Thermal** (temperature-colored thermal network, animated coolant loops, and heat-flow arrows —
see [`README_thermal.md`](README_thermal.md#thermal-schematic-result-view)); **⚙ Mechanics**
(animated shafts, springs, gears, clutches, reactions, and power-flow arrows) and **🚗 Vehicle**
(plan view, wheel load/force/slip overlays, dashboard, and subsystem plots — see
[`bridge/README_mechanics.md`](bridge/README_mechanics.md)); and **Flow** (gas-network wave
propagation and x–t diagrams — see [`../omp-core/src/gas/README_gas.md`](../omp-core/src/gas/README_gas.md)).

`OMP_RESULTS_TAB=<plots|animation|flow|circuit|motor|mechanics|thermal|spectra|…>` opens a tab at start
for scripted screenshots (together with `OMP_OPEN`, `OMP_VIEW=results`, `OMP_FRAME`,
`OMP_SCREENSHOT`). A pure circuit transient without 3D parts opens on Circuit, a drive with a
machine on Motor.

## License

OpenMultiPhysics is licensed under the [MIT License](../LICENSE-MIT) or the [Apache License 2.0](../LICENSE-APACHE), at your option (SPDX: `MIT OR Apache-2.0`; copyright notice in [`NOTICE`](../NOTICE), trademark policy in [`TRADEMARKS.md`](../TRADEMARKS.md)). The libraries it uses keep their own licenses
([third-party notices](../THIRD_PARTY_NOTICES.md), texts in [`licenses/`](../licenses)). In the application: **? → Licenses and
acknowledgements**; on the command line: `omp-cli licenses`.

